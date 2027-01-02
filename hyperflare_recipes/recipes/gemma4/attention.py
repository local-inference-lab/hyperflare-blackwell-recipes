# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 sliding-window, full-context, and KV-shared paged attention."""

import math
from typing import NamedTuple
import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.image_sliding_attention import PreparedImageSlidingAttention
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.wide_paged_decode import PreparedWidePagedDecode
from hyperflare_recipes.components.window_attention import PreparedWindowAttention, commit_circular_kv
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy


def prepare_projection(source, weight, output, *, session, name, workspace=None):
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name)
    if isinstance(weight, TensorFP8Weight):
        return TensorFP8Projection(source, weight, output, session=session, name=name)
    return QuantizedProjection(
        source, weight, output, activation_mode="auto", session=session, workspace=workspace, name=name
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(variance + eps) * weight.float()).to(x.dtype)


def rms_norm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(variance + eps)).to(x.dtype)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x * cos[:, None, :]) + (rotated * sin[:, None, :])


class CacheBindings(NamedTuple):
    slots: torch.Tensor
    lengths: torch.Tensor


def cache_bindings(metadata):
    from .config import PAGE_TOKENS

    m = metadata
    columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
    rows = torch.arange(m.positions.numel(), device=m.positions.device)
    pages = m.token_page_table[rows, columns]
    slots = torch.where((m.positions >= 0) & (pages >= 0),
        pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS), -1)
    lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
    return CacheBindings(slots, lengths)


def _mixed_staged_pages(prompt_row, batch, long_pages, short_pages):
    """Index the prompt region first and skip its request when numbering decode slots."""
    pr = prompt_row.clamp(0, batch - 1)
    rows = torch.arange(batch, device=pr.device, dtype=torch.int32)[:, None]
    columns = torch.arange(long_pages, device=pr.device, dtype=torch.int32)[None, :]
    slots = rows - (rows > pr).int()
    decode_pages = long_pages + slots * short_pages + columns.clamp_max(short_pages - 1)
    return torch.where(rows == pr, columns, decode_pages)


class PreparedAttention:
    nvfp4 = False

    def __init__(
        self,
        layer: int,
        weights: dict,
        config,
        source: torch.Tensor,
        metadata,
        pool,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        runtime=None,
        coordinator=None,
        mode: str,
        session,
        name: str,
        workspace,
        examples,
        cache_metadata,
        unit_scale: torch.Tensor,
        k_descale: torch.Tensor,
        frozen_kv: bool = False,
        image_token: int | None = None,
    ):
        self.layer = layer
        self.config = config
        self.mode = mode
        self.frozen_kv = frozen_kv
        self.eps = config.rms_norm_eps
        self.is_sliding = config.is_sliding(layer)
        self.shared_kv = config.is_kv_shared(layer)
        self.is_sliding_donor = self.is_sliding and not self.shared_kv and layer == config.sliding_donor_layer
        self.window = config.sliding_window
        self.heads = config.local_heads(shard)
        self.kv_heads = config.local_kv_heads(layer, shard)
        self.dim = config.layer_head_dim(layer)
        tokens = source.shape[0]

        batch = metadata.lengths.numel()
        if mode not in ("prefill", "extend") and tokens % batch != 0:
            raise ValueError("Gemma 4 decode/verify attention requires tokens divisible by batch")
        width = 1 if mode in ("prefill", "extend") else tokens // batch

        def zeros(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "attention." + role, shape, dtype, source.device)

        self.q_norm = weights["q_norm"]
        self.q_raw = zeros("q_raw", (tokens, self.heads * self.dim))
        self.q = zeros("q", (tokens, self.heads, self.dim))
        self.attended = zeros("attended", (tokens, self.heads * self.dim))
        self.partial_output = zeros("partial_output", (tokens, config.hidden))
        self.output = zeros("output", (tokens, config.hidden))
        self.q_proj = prepare_projection(
            source, weights["q_proj"], self.q_raw, session=session, name=name + ".q_proj", workspace=workspace
        )
        self.o_proj = prepare_projection(
            self.attended,
            weights["o_proj"],
            self.partial_output,
            session=session,
            name=name + ".o_proj",
            workspace=workspace,
        )
        self.reduce = PreparedAllReduce(
            self.partial_output,
            self.output,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".reduce",
        )

        self.k_proj = None
        self.v_proj = None
        if not self.shared_kv:
            self.k_norm = weights["k_norm"]
            self.k_raw = zeros("k_raw", (tokens, self.kv_heads * self.dim))
            self.key = zeros("key", (tokens, self.kv_heads, self.dim))
            self.k_proj = prepare_projection(
                source, weights["k_proj"], self.k_raw, session=session, name=name + ".k_proj", workspace=workspace
            )
            if "v_proj" in weights:
                self.v_raw = zeros("v_raw", (tokens, self.kv_heads * self.dim))
                self.v_proj = prepare_projection(
                    source, weights["v_proj"], self.v_raw, session=session, name=name + ".v_proj", workspace=workspace
                )
            else:
                self.v_raw = self.k_raw
        self.staging = None
        self.staged_pages = None
        self.history_key = None
        self.history_value = None
        kv_dtype = pool.kv_dtype
        is_bf16_kv = kv_dtype == torch.bfloat16
        k_descale_arg = None if is_bf16_kv else k_descale
        unit_scale_arg = None if is_bf16_kv else unit_scale
        self.prefill_query_scale = math.sqrt(self.dim) if is_bf16_kv else None
        self.image_attention = None
        self.nvfp4 = not self.is_sliding and pool.has_packed_kv(layer, config)
        if self.nvfp4:
            key, k_scales, value, v_scales = pool.attention(layer, config, shard)
            if not self.shared_kv:
                self.writer = PreparedPagedKVWriter(
                    self.key, zeros("value", self.key.shape), key, value, cache_metadata.slots,
                    session=session, name=name + ".cache_write", k_scales=k_scales, v_scales=v_scales,
                    caller_owned_placeholders=True,
                )
            # Packed KV covers paged global layers only; one reader serves the full 512-wide V.
            self.attention = PreparedPagedAttention(
                self.q, key, value, metadata.page_table, cache_metadata.lengths, metadata.query_start_loc,
                self.attended.view(tokens, self.heads, self.dim), mode=mode, width=width, window=-1,
                k_scales=k_scales, v_scales=v_scales, nvfp4_softmax_scale=1.0,
                session=session, name=name + ".attention", workspace=workspace,
                caller_owned_placeholders=True, tuning_page_count=int(pool.memory_capacity[1].item()),
            )
            for projection in (self.q_proj, self.o_proj, self.k_proj, self.v_proj):
                if projection is not None:
                    projection.functional(session=session)
            self._finalize(session)
            return

        if self.is_sliding:
            history_key, history_value = pool.attention(layer, config, shard=shard)
            self.history_key, self.history_value = history_key, history_value
            if mode in ("prefill", "extend"):
                from .config import PAGE_TOKENS

                long_q = min(tokens, int(metadata.max_query_tokens))
                if long_q <= 0:
                    raise ValueError("Gemma 4 sliding attention requires positive per-request query capacity")
                short_q = long_q
                if mode == "extend" and batch > 1 and metadata.mixed_decode_width is not None:
                    short_q = min(tokens, int(metadata.mixed_decode_width))
                long_pages = (long_q + self.window + PAGE_TOKENS - 1) // PAGE_TOKENS
                self.short_pages = None
                if long_q > short_q:
                    self.short_pages = (short_q + self.window + PAGE_TOKENS - 1) // PAGE_TOKENS
                    total_pages = long_pages + (batch - 1) * self.short_pages
                    self.staged_pages = _mixed_staged_pages(
                        torch.zeros((), device=source.device, dtype=torch.int64), batch, long_pages, self.short_pages
                    )
                else:
                    total_pages = batch * long_pages
                    self.staged_pages = persistent_copy(
                        torch.arange(total_pages, dtype=torch.int32, device=source.device).view(batch, long_pages)
                    )
                staged_shape = (total_pages, PAGE_TOKENS, self.kv_heads, self.dim)
                staged_key = zeros("staged_key", staged_shape, dtype=kv_dtype)
                staged_value = zeros("staged_value", staged_shape, dtype=kv_dtype)
                staged_lengths = zeros("staged_lengths", (batch,), dtype=torch.int32)
                if not self.shared_kv:
                    self.value = zeros("value", (tokens, self.kv_heads, self.dim))
                    self.staging = PreparedWindowStaging(
                        history_key,
                        history_value,
                        self.key,
                        self.value,
                        staged_key,
                        staged_value,
                        metadata,
                        zero_pad=image_token is not None,
                        short_capacity=None if self.short_pages is None else self.short_pages * PAGE_TOKENS,
                        session=session,
                        name=name + ".window_stage",
                    )
                self.attention = PreparedPagedAttention(
                    self.q,
                    staged_key,
                    staged_value,
                    self.staged_pages,
                    staged_lengths,
                    metadata.query_start_loc,
                    self.attended.view(tokens, self.heads, self.dim),
                    mode="prefill",
                    window=self.window - 1,
                    width=1,
                    session=session,
                    name=name + ".attention",
                    workspace=workspace,
                    caller_owned_placeholders=True,
                    tuning_page_count=total_pages,
                    k_descale=k_descale_arg,
                    v_descale=unit_scale_arg,
                )
                if mode == "prefill" and image_token is not None:
                    self.image_span_end = zeros("image_span_end", (tokens,), dtype=torch.int32)
                    self.row_request = zeros("row_request", (tokens,), dtype=torch.int32)
                    self.image_attention = PreparedImageSlidingAttention(
                        self.q,
                        staged_key,
                        staged_value,
                        self.staged_pages,
                        metadata.positions,
                        self.image_span_end,
                        self.row_request,
                        self.attended.view(tokens, self.heads, self.dim),
                        window=self.window,
                        k_descale=k_descale_arg,
                        v_descale=unit_scale_arg,
                        softmax_scale=1.0 if is_bf16_kv else None,
                        session=session,
                        workspace=workspace,
                        name=name + ".image_attention",
                    )
            elif mode in ("decode", "verify"):
                if not self.shared_kv:
                    self.value = zeros("value", (tokens, self.kv_heads, self.dim))
                    key_decl, value_decl = self.key, self.value
                else:
                    shared_key = zeros("shared_key", (tokens, self.kv_heads, self.dim))
                    shared_value = zeros("shared_value", (tokens, self.kv_heads, self.dim))
                    key_decl, value_decl = shared_key, shared_value
                self.attention = PreparedWindowAttention(
                    self.q,
                    key_decl,
                    value_decl,
                    history_key,
                    history_value,
                    metadata,
                    self.attended.view(tokens, self.heads, self.dim),
                    softmax_scale=1.0,
                    session=session,
                    workspace=workspace,
                    name=name + ".attention",
                )
            else:
                raise ValueError(f"Gemma 4 circular sliding attention does not support mode={mode!r}")
        else:
            key_cache, value_lo_cache, value_hi_cache = pool.attention(layer, config, shard=shard)
            half_dim = self.dim // 2
            self.writer_v = None
            self.writer_k = None
            if not self.shared_kv:
                self.value_lo = zeros("value_lo", (tokens, self.kv_heads, half_dim))
                self.value_hi = zeros("value_hi", (tokens, self.kv_heads, half_dim))
                self.writer_v = PreparedPagedKVWriter(
                    self.value_lo,
                    self.value_hi,
                    value_lo_cache,
                    value_hi_cache,
                    cache_metadata.slots,
                    session=session,
                    name=name + ".cache_write_v",
                    k_scale=unit_scale_arg,
                    v_scale=unit_scale_arg,
                    caller_owned_placeholders=True,
                )
                self.writer_k = PreparedPagedKVWriter(
                    self.key,
                    self.value_hi,
                    key_cache,
                    value_hi_cache,
                    cache_metadata.slots,
                    session=session,
                    name=name + ".cache_write_k",
                    k_scale=unit_scale_arg,
                    v_scale=unit_scale_arg,
                    caller_owned_placeholders=True,
                )
            self.attention = None
            self.attention_lo = None
            self.attention_hi = None
            if mode in ("prefill", "extend"):
                self.attended_lo = zeros("attended_lo", (tokens, self.heads, half_dim))
                self.attended_hi = zeros("attended_hi", (tokens, self.heads, half_dim))
                self.attention_lo = PreparedPagedAttention(
                    self.q,
                    key_cache,
                    value_lo_cache,
                    metadata.page_table,
                    cache_metadata.lengths,
                    metadata.query_start_loc,
                    self.attended_lo,
                    mode="prefill",
                    window=-1,
                    width=1,
                    session=session,
                    name=name + ".attention_lo",
                    workspace=workspace,
                    caller_owned_placeholders=True,
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                    k_descale=k_descale_arg,
                    v_descale=unit_scale_arg,
                )
                self.attention_hi = PreparedPagedAttention(
                    self.q,
                    key_cache,
                    value_hi_cache,
                    metadata.page_table,
                    cache_metadata.lengths,
                    metadata.query_start_loc,
                    self.attended_hi,
                    mode="prefill",
                    window=-1,
                    width=1,
                    session=session,
                    name=name + ".attention_hi",
                    workspace=workspace,
                    caller_owned_placeholders=True,
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                    k_descale=k_descale_arg,
                    v_descale=unit_scale_arg,
                )
            else:
                self.attention = PreparedWidePagedDecode(
                    self.q,
                    key_cache,
                    value_lo_cache,
                    value_hi_cache,
                    metadata.page_table,
                    cache_metadata.lengths,
                    metadata.query_start_loc,
                    self.attended.view(tokens, self.heads, self.dim),
                    width=width,
                    k_descale=k_descale_arg,
                    v_descale=unit_scale_arg,
                    softmax_scale=1.0 if is_bf16_kv else None,
                    session=session,
                    workspace=workspace,
                    name=name + ".attention",
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                )

        for projection in (self.q_proj, self.o_proj, self.k_proj, self.v_proj):
            if projection is not None:
                projection.functional(session=session)
        self._finalize(session)

    def _finalize(self, session):
        self.reduce.functional(session=session)
        if self.staging is not None:
            self.staging = self.staging.functional(session=session)
        for field in ("writer", "writer_v", "writer_k"):
            operation = getattr(self, field, None)
            if operation is not None:
                setattr(self, field, operation.functional())
        if getattr(self, "attention", None) is not None:
            if isinstance(self.attention, PreparedWindowAttention):
                self.attention = self.attention.functional(session=session)
            elif self.is_sliding:
                self.attention = self.attention.functional(
                    session=session,
                    k_cache=None,
                    v_cache=None,
                    page_table=None,
                    cache_seqlens=None,
                    cu_seqlens_q=None,
                )
            else:
                self.attention = self.attention.functional(
                    session=session,
                    page_table=None,
                    cache_seqlens=None,
                    cu_seqlens_q=None,
                )
        if self.image_attention is not None:
            self.image_attention = self.image_attention.functional(session=session, k_cache=None, v_cache=None)
        for field in ("attention_lo", "attention_hi"):
            operation = getattr(self, field, None)
            if operation is not None:
                setattr(self, field, operation.functional(session=session, page_table=None,
                    cache_seqlens=None, cu_seqlens_q=None))
        for field in ("q_raw", "q", "attended", "partial_output", "output", "k_raw", "key",
                      "v_raw", "value", "value_lo", "value_hi",
                      "attended_lo", "attended_hi", "image_span_end", "row_request"):
            if hasattr(self, field):
                setattr(self, field, None)

    def _project_kv(self, source, cos, sin, tokens):
        k_raw = self.k_proj(source)
        v_raw = k_raw if self.v_proj is None else self.v_proj(source)
        k = rms_norm(k_raw.view(tokens, self.kv_heads, self.dim), self.k_norm, self.eps)
        key = apply_rotary_pos_emb(k, cos, sin)
        value = rms_norm_no_scale(v_raw.view(tokens, self.kv_heads, self.dim), self.eps)
        return key, value

    def __call__(
        self,
        source,
        cos,
        sin,
        *,
        metadata,
        cache_metadata,
        sliding_donor=None,
        deferred_sliding=None,
        staged_positions=None,
        image_span_end=None,
        row_request=None,
    ):
        tokens = source.shape[0]
        raw = self.q_proj(source)
        q = rms_norm(raw.view(tokens, self.heads, self.dim), self.q_norm, self.eps)
        query = apply_rotary_pos_emb(q, cos, sin)
        if self.nvfp4:
            if not self.shared_kv:
                key, value = self._project_kv(source, cos, sin, tokens)
                self.writer(key, value, cache_metadata.slots)
            attended = self.attention(
                query, page_table=metadata.page_table,
                cache_seqlens=cache_metadata.lengths, cu_seqlens_q=metadata.query_start_loc,
            )
            return self.reduce(self.o_proj(attended.reshape(tokens, -1)))
        if self.is_sliding:
            if self.mode in ("prefill", "extend"):
                if not self.shared_kv:
                    key, value = self._project_kv(source, cos, sin, tokens)
                    staged_key, staged_value = self.staging(key, value, metadata=metadata)
                else:
                    staged_key, staged_value = sliding_donor[0], sliding_donor[1]
                staged_pages = self.staged_pages
                if self.short_pages is not None:
                    batch, long_pages = staged_pages.shape
                    staged_pages = _mixed_staged_pages(metadata.mixed_prompt_row, batch, long_pages, self.short_pages)
                staged_lengths = torch.where(
                    metadata.lengths > 0, metadata.starts.clamp(max=self.window).int() + metadata.lengths, 0
                )
                paged_query = query if self.prefill_query_scale is None else query * self.prefill_query_scale
                attended = self.attention(
                    paged_query,
                    k_cache=staged_key,
                    v_cache=staged_value,
                    page_table=staged_pages,
                    cache_seqlens=staged_lengths,
                    cu_seqlens_q=metadata.query_start_loc,
                )
                if self.image_attention is not None:
                    attended = self.image_attention(
                        query,
                        attended,
                        k_cache=staged_key,
                        v_cache=staged_value,
                        page_table=staged_pages,
                        positions=staged_positions,
                        image_span_end=image_span_end,
                        row_request=row_request,
                    )
                if self.is_sliding_donor and sliding_donor is not None:
                    sliding_donor[:] = [staged_key, staged_value]
            else:
                if not self.shared_kv:
                    key, value = self._project_kv(source, cos, sin, tokens)
                elif self.frozen_kv:
                    key = torch.empty((tokens, self.kv_heads, self.dim), dtype=query.dtype, device=query.device)
                    value = key
                else:
                    key, value = sliding_donor[0], sliding_donor[1]
                attended = self.attention(query, key, value, metadata)
                if self.is_sliding_donor and sliding_donor is not None:
                    sliding_donor[:] = [key, value]
            if not self.shared_kv:
                if deferred_sliding is not None:
                    deferred_sliding.append((self.history_key, self.history_value, key, value))
                else:
                    commit_circular_kv(key, value, self.history_key, self.history_value, metadata, metadata.lengths)
        else:
            if not self.shared_kv:
                key, value = self._project_kv(source, cos, sin, tokens)
                half_dim = self.dim // 2
                lo, hi = value[:, :, :half_dim].contiguous(), value[:, :, half_dim:].contiguous()
                self.writer_v(lo, hi, cache_metadata.slots)
                self.writer_k(key, hi, cache_metadata.slots)
            arguments = dict(page_table=metadata.page_table, cache_seqlens=cache_metadata.lengths,
                             cu_seqlens_q=metadata.query_start_loc)
            if self.attention is not None:
                attended = self.attention(query, **arguments)
            else:
                paged_query = query if self.prefill_query_scale is None else query * self.prefill_query_scale
                lo = self.attention_lo(paged_query, **arguments)
                hi = self.attention_hi(paged_query, **arguments)
                attended = torch.cat((lo, hi), dim=-1)
        return self.reduce(self.o_proj(attended.reshape(tokens, -1)))


def attention_descales(config, device):
    unit = torch.ones(1, dtype=torch.float32, device=device)
    sliding_descale = torch.tensor([math.sqrt(config.text["head_dim"])], dtype=torch.float32, device=device)
    full_descale = torch.tensor([math.sqrt(config.text["global_head_dim"])], dtype=torch.float32, device=device)
    return tuple(persistent_copy(value) for value in (unit, sliding_descale, full_descale))
