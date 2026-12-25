# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GQA DFlash2 context injection and parallel block proposals."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, rotate_half

from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.dflash2_geometry import conv_channels, conv_geometry
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.grouped_convolution import (
    PreparedGroupedConvolution, can_qwen3_rmsnorm, qwen3_rmsnorm,
)
from hyperflare_recipes.components.head_norm_rope import (
    can_context_kv_qwen3_norm_rope_scatter,
    can_qkv_qwen3_norm_rope,
    context_kv_qwen3_norm_rope_scatter,
    qkv_qwen3_norm_rope,
    rotary_cos_sin as _rotary_cos_sin,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import (
    PreparedPagedAttention,
    PreparedPagedKVWriter,
    _FunctionalPagedKVWriter,
)
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.shortlist_topk import (
    can_shortlist_topk, shortlist_topk, shortlist_topk_merge, shortlist_topk_pack,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.examples import declaration_tensor
from hyperflare_recipes.components.linear import (
    projection_activation_mode as _projection_activation_mode,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.components.window_staging import PreparedWindowStaging

PAGE_TOKENS = 128


def _norm(weight, eps):
    with torch.device("meta"):
        module = Qwen3RMSNorm(weight.numel(), eps=eps)
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return module.eval()


def _inverse(geometry, device):
    return persistent_copy(1.0 / geometry.theta ** (
        torch.arange(0, geometry.rotary_dim, 2, dtype=torch.float32, device=device) / geometry.rotary_dim
    ))


def _rotary(values, positions, inverse):
    """Rotate with one position per token, or the temporal axis of per-axis positions.

    The draft has one rotary axis. Per-axis positions carry the temporal position
    in their first column, which is the position the draft rotates at.
    """
    if positions.ndim == 2:
        positions = positions[:, 0]
    frequencies = positions.clamp_min(0).float()[:, None] * inverse[None]
    angles = torch.cat((frequencies, frequencies), -1)
    cos, sin = angles.cos().to(values.dtype), angles.sin().to(values.dtype)
    return values * cos[:, None] + rotate_half(values) * sin[:, None]


class PreparedContextCapture:
    """Capture target features that can survive in a draft context ring.

    Compact prefill accepts every live input row. Verification retains all rows
    until its accepted prefix is known.
    """

    def __init__(self, metadata, columns, window, *, compact_prefill=False):
        rows = metadata.positions.numel()
        compact = compact_prefill and window is not None and metadata.starts.numel() == 1 and rows > window
        if compact:
            rows = window
        self.shape = (rows, columns)
        self.device = metadata.positions.device
        self.compact = compact

    def functional(self):
        return self

    def _indices(self, metadata=None):
        if self.compact:
            m = metadata
            if m is None:
                raise ValueError("functional context capture requires runtime metadata")
            offsets = torch.arange(self.shape[0], device=m.positions.device)
            count = m.lengths[0].long()
            kept = count.clamp(max=self.shape[0])
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(
                0, m.positions.numel() - 1)
            live = (offsets < kept) & (m.positions[indices] >= 0)
            return indices, live
        return None, None

    def begin(self, metadata=None):
        return torch.empty(self.shape, dtype=torch.bfloat16, device=self.device), *self._indices(metadata)

    def __call__(self, state, hidden, column):
        output, indices, live = state
        values = hidden if indices is None else torch.where(live[:, None], hidden[indices], 0)
        output[:, column:column + hidden.shape[-1]].copy_(values)
        return state

    def write_selected(self, state, values, column):
        output, _, live = state
        if live is not None:
            values = torch.where(live[:, None], values, 0)
        output[:, column:column + values.shape[-1]].copy_(values)
        return state




def _local_hidden(config, shard) -> int:
    if hasattr(config, "local_hidden"):
        return config.local_hidden(shard)
    hidden = config.text["hidden_size"]
    if hidden % shard.world_size == 0:
        return hidden // shard.world_size
    first, last = shard.padded_partition(hidden, alignment=64)
    return last - first


def _local_intermediate(config, shard) -> int:
    if hasattr(config, "local_intermediate"):
        return config.local_intermediate(shard)
    inter = config.text["intermediate_size"]
    if inter % shard.world_size == 0:
        return inter // shard.world_size
    first, last = shard.padded_partition(inter, alignment=128)
    return last - first


class PreparedContext:
    """Write accepted target features into independent draft KV rings.

    Projection and staged key/value tensors are local to the traced forward.
    Compact prefill consumes a suffix captured from all live input rows; counts
    must equal the metadata lengths used by PreparedContextCapture.
    """

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 runtime, coordinator, compact_prefill=False, examples=None):
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window
        if compact:
            if tokens != self.window:
                raise ValueError("compact prefill context requires one retained window of auxiliary rows")
        self.compact = compact
        self.hidden_size = hidden
        body_shard = getattr(weights, "draft_shard", None) or weights.shard
        ctx_runtime = None if body_shard.world_size == 1 else runtime
        _, kv_heads = a.local(body_shard)
        self.kv_heads, self.key_dim, self.value_dim = kv_heads, a.key_dim, a.value_dim
        self.inverse = _inverse(a, auxiliary.device)
        local_hidden = _local_hidden(c, body_shard)
        gathered_hidden = local_hidden * body_shard.world_size
        local = declaration_tensor(examples, "dflash.context.local",
            (tokens, local_hidden), torch.bfloat16, auxiliary.device)
        gathered_ex = declaration_tensor(examples, "dflash.context.gathered",
            (tokens, gathered_hidden), torch.bfloat16, auxiliary.device)
        projected = declaration_tensor(examples, "dflash.context.projected", (tokens, hidden), torch.bfloat16, auxiliary.device)
        self.project = prepare_projection(auxiliary, weights.draft.projection, local,
            session=session, name=name + ".project", workspace=workspace,
            activation_mode=_projection_activation_mode(weights.draft.projection)).functional(session=session)
        self.gather = PreparedChunkedAllGather(local, gathered_ex, runtime=ctx_runtime,
            coordinator=coordinator, session=session, name=name + ".gather")
        self.gather.functional(session=session)
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv_shape = (tokens, c.layers * kv_heads * (a.key_dim + a.value_dim))
        kv = declaration_tensor(examples, "dflash.context.kv", kv_shape, torch.bfloat16, auxiliary.device)
        context_kv = weights.draft.context_kv
        staging = None
        if isinstance(context_kv, GroupedLinearWeights):
            # Each packed projection requires a contiguous example before functional tracing.
            staging = declaration_tensor(examples, "dflash.context.kv_part",
                (tokens, max(context_kv.widths)), kv.dtype, auxiliary.device)
        self.project_kv = prepare_projection(projected, context_kv, kv, staging=staging,
            session=session, name=name + ".kv", workspace=workspace,
            activation_mode=_projection_activation_mode(context_kv)).functional(session=session)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            key = declaration_tensor(examples, "dflash.context.key", (tokens, kv_heads, a.key_dim), torch.bfloat16, auxiliary.device)
            value = declaration_tensor(examples, "dflash.context.value", (tokens, kv_heads, a.value_dim), torch.bfloat16, auxiliary.device)
            slots = torch.full((tokens,), -1, dtype=torch.int64, device=auxiliary.device)
            writer = PreparedPagedKVWriter(key, value,
                pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value"),
                slots, session=session, name=f"{name}.{index}.write",
                caller_owned_placeholders=True).functional()
            self.layers.append((norm, writer))
        self._fused_scatter = self._prepare_fused_scatter(pool)

    def _prepare_fused_scatter(self, pool):
        if not self.layers or self.value_dim != self.key_dim:
            return None
        base = getattr(pool, "reserved_backing", None)
        if base is None:
            base = getattr(pool, "backing", None)
        if (not isinstance(base, torch.Tensor) or not base.is_cuda or base.dtype != torch.uint8
                or base.ndim != 2 or base.shape[0] <= 0 or base.shape[1] <= 0
                or base.stride(0) <= 0 or base.stride(1) != 1):
            return None
        first_norm = self.layers[0][0]
        if not isinstance(first_norm, Qwen3RMSNorm):
            return None
        eps = first_norm.variance_epsilon
        base_ptr, storage_ptr = base.data_ptr(), base.untyped_storage().data_ptr()
        expected_shape = (base.shape[0], self.window, self.kv_heads, self.key_dim)
        tok_stride = head_stride = None
        cache_dtype = None
        k_weights_list, offset_pairs = [], []
        for norm, writer in self.layers:
            if (not isinstance(norm, Qwen3RMSNorm) or norm.variance_epsilon != eps
                    or not norm.weight.is_cuda or norm.weight.device != base.device
                    or norm.weight.dtype != torch.bfloat16 or norm.weight.shape != (self.key_dim,)
                    or not norm.weight.is_contiguous() or type(writer) is not _FunctionalPagedKVWriter):
                return None
            for scale_name in ("k_scale", "v_scale"):
                scale = writer.arguments.get(scale_name)
                if scale is not None and (scale.numel() != 1 or float(scale.item()) != 1.0):
                    return None
            k_cache, v_cache = writer.arguments.get("k_cache"), writer.arguments.get("v_cache")
            if k_cache is None or v_cache is None:
                return None
            pair = []
            for cache in (k_cache, v_cache):
                if (not cache.is_cuda or cache.device != base.device
                        or cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
                        or cache.shape != expected_shape
                        or cache.stride(0) * cache.element_size() != base.stride(0)
                        or cache.stride(3) != 1 or cache.stride(1) < 0 or cache.stride(2) < 0
                        or cache.untyped_storage().data_ptr() != storage_ptr):
                    return None
                if cache_dtype is None:
                    cache_dtype = cache.dtype
                elif cache.dtype != cache_dtype:
                    return None
                if tok_stride is None:
                    tok_stride, head_stride = cache.stride(1), cache.stride(2)
                elif (cache.stride(1), cache.stride(2)) != (tok_stride, head_stride):
                    return None
                ring_span_bytes = (
                    (self.window - 1) * tok_stride + (self.kv_heads - 1) * head_stride + self.key_dim
                ) * cache.element_size()
                offset = cache.data_ptr() - base_ptr
                if offset < 0 or offset + ring_span_bytes > base.shape[1] or offset % cache.element_size() != 0:
                    return None
                pair.append(offset)
            k_weights_list.append(norm.weight)
            offset_pairs.append(pair)
        k_weights = persistent_copy(torch.stack(k_weights_list, dim=0).contiguous())
        kv_offsets = persistent_copy(torch.tensor(offset_pairs, dtype=torch.int64, device=base.device))
        return (base, k_weights, kv_offsets, tok_stride, head_stride, eps, cache_dtype,
                tuple(norm for norm, _ in self.layers), tuple(writer for _, writer in self.layers))

    def _try_fused_kv_scatter(self, kv, rope, slots) -> bool:
        fused = getattr(self, "_fused_scatter", None)
        if (fused is None or not kv.is_cuda or kv.dtype != torch.bfloat16
                or self.inverse.ndim != 1 or self.inverse.numel() * 2 != self.key_dim
                or rope.device != kv.device or self.inverse.device != kv.device
                or rope.ndim not in (1, 2) or rope.shape[0] != kv.shape[0]):
            return False
        cache_base, k_weights, kv_offsets, tok_stride, head_stride, eps, cache_dtype, orig_norms, orig_writers = fused
        if len(self.layers) != len(orig_norms):
            return False
        for (norm, writer), orig_norm, orig_writer in zip(self.layers, orig_norms, orig_writers, strict=True):
            if norm is not orig_norm or writer is not orig_writer or not isinstance(norm, Qwen3RMSNorm):
                return False
        if not can_context_kv_qwen3_norm_rope_scatter(
            kv, k_weights, None, slots, cache_base, kv_offsets,
            kv_heads=self.kv_heads, head_dim=self.key_dim, window=self.window,
            cache_tok_stride=tok_stride, cache_head_stride=head_stride, value_dim=self.value_dim,
            eps=eps, cache_dtype=cache_dtype,
        ):
            return False
        cos_sin = _rotary_cos_sin(rope, self.inverse, kv.dtype)
        context_kv_qwen3_norm_rope_scatter(
            kv, k_weights, cos_sin, slots, cache_base, kv_offsets,
            kv_heads=self.kv_heads, head_dim=self.key_dim, window=self.window,
            cache_tok_stride=tok_stride, cache_head_stride=head_stride,
            eps=eps, cache_dtype=cache_dtype,
        )
        return True

    def functional(self):
        return self

    def project_local(self, auxiliary):
        """Run the rank-local ``fc`` projection with zero collective communication."""
        return self.project(auxiliary)

    def finish_projection(self, local):
        """All-gather projected context rows, apply ``hidden_norm``, and project layer KV."""
        gathered = self.gather(local)
        hidden_size = getattr(self, "hidden_size", None)
        if hidden_size is not None and gathered.shape[-1] != hidden_size:
            gathered = gathered[:, :hidden_size]
        if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(gathered, self.norm.weight):
            projected = qwen3_rmsnorm(gathered, self.norm.weight, self.norm.variance_epsilon)
        else:
            projected = self.norm(gathered)
        return self.project_kv(projected)

    def scatter(self, kv, counts, metadata):
        """Apply K-norm, NeoX RoPE, and scatter accepted rows into the DFlash2 KV rings."""
        m = metadata
        rows = kv.shape[0]
        if not self.compact:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            valid = (positions >= 0) & (offset >= 0) & (offset < count)
            valid &= offset >= (count - self.window).clamp_min(0)
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            offsets = torch.arange(rows, device=kv.device)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(
                0, m.positions.numel() - 1)
            positions = m.positions[indices]
            valid = (offsets < kept) & (positions >= 0)
            states = m.state_rows[0]
        rope, axes = positions, rotary_positions(m)
        if axes is not m.positions:
            # Metadata of a pool with a rotary offset region carries per-axis positions.
            rope = axes[indices] if self.compact else axes
        slots = torch.where(valid, states * self.window + positions.remainder(self.window), -1)
        if self._try_fused_kv_scatter(kv, rope, slots):
            return
        key_shape = (rows, self.kv_heads, self.key_dim)
        width = self.kv_heads * self.key_dim
        chunks = kv.view(rows, len(self.layers), width + self.kv_heads * self.value_dim)
        for index, (norm, writer) in enumerate(self.layers):
            key = _rotary(norm(chunks[:, index, :width].view(key_shape)), rope, self.inverse)
            value = chunks[:, index, width:].view(rows, self.kv_heads, self.value_dim).contiguous()
            writer(key, value, slots)

    def __call__(self, auxiliary, counts, metadata):
        kv = self.finish_projection(self.project_local(auxiliary))
        self.scatter(kv, counts, metadata)

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    tokens: int
    hidden_size: int
    local_hidden_size: int
    local_vocabulary_size: int
    vocabulary_size: int
    block_size: int
    window: int

    @classmethod
    def allocate(cls, config, shard, tokens, device=None, *, block_size=None, body_shard=None):
        block_size = config.block_size if block_size is None else block_size
        if tokens <= 0 or tokens % block_size:
            raise ValueError("DFlash2 scratch requires complete proposal blocks")
        b_shard = shard if body_shard is None else body_shard
        c, a = config.text, config.attention
        vocab_width = ((c["vocab_size"] + shard.world_size - 1) // shard.world_size + 63) // 64 * 64
        return cls(tokens, c["hidden_size"], _local_hidden(config, b_shard),
            vocab_width, c["vocab_size"], block_size, a.window)

    def rows(self, tokens, samples):
        if not 0 < tokens <= self.tokens or samples != tokens or tokens % self.block_size:
            raise ValueError("DFlash2 scratch requires complete proposal blocks")
        return type(self)(tokens, self.hidden_size, self.local_hidden_size, self.local_vocabulary_size,
                          self.vocabulary_size, self.block_size, self.window)

    @property
    def logit_shape(self):
        return self.tokens, self.vocabulary_size

    def scratch_tensors(self):
        return ()


def _draft_templates(config, shard, scratch, device, *, examples=None, head_shard=None,
                     kv_dtype=torch.float8_e4m3fn, embed_local_hidden=None, embed_gathered_hidden=None):
    attention, text = config.attention, config.text
    h_shard = shard if head_shard is None else head_shard
    tokens, hidden, block = scratch.tokens, scratch.hidden_size, scratch.block_size
    coefficients_width = conv_channels(config)
    heads, kv_heads = attention.local(shard)
    local_inter = _local_intermediate(config, shard)
    e_local = scratch.local_hidden_size if embed_local_hidden is None else embed_local_hidden
    e_gathered = hidden if embed_gathered_hidden is None else embed_gathered_hidden
    rows = tokens // block
    pages = rows * ((attention.window + block + PAGE_TOKENS - 1) // PAGE_TOKENS)

    def empty(role, shape, dtype=torch.bfloat16):
        return declaration_tensor(examples, "dflash.draft." + role, shape, dtype, device)

    return SimpleNamespace(
        block_size=block,
        local_embedding=empty("local_embedding", (tokens, e_local)),
        embedding=empty("embedding", (tokens, e_gathered)),
        normalized=empty("normalized", (tokens, hidden)),
        qkv=empty("qkv", (tokens, heads * attention.key_dim + kv_heads * (attention.key_dim + attention.value_dim))),
        query=empty("query", (tokens, heads, attention.key_dim)),
        key=empty("key", (tokens, kv_heads, attention.key_dim)),
        value=empty("value", (tokens, kv_heads, attention.value_dim)),
        attended=empty("attended", (tokens, heads, attention.value_dim)),
        partial=empty("partial", (tokens, hidden)),
        output=empty("output", (tokens, hidden)),
        window_key=empty("window_key", (pages, PAGE_TOKENS, kv_heads, attention.key_dim), kv_dtype),
        window_value=empty("window_value", (pages, PAGE_TOKENS, kv_heads, attention.value_dim), kv_dtype),
        mlp=SimpleNamespace(
            gate_up=empty("mlp.gate_up", (tokens, 2 * local_inter)),
            intermediate=empty("mlp.intermediate", (tokens, local_inter)),
            output=empty("mlp.output", (tokens, hidden)),
        ),
        hidden=empty("hidden", (tokens, hidden)),
        local_logits=empty("local_logits", (tokens, scratch.local_vocabulary_size)),
        gathered_logits=empty("gathered_logits", (tokens, scratch.local_vocabulary_size * h_shard.world_size)),
        convolution={
            "coefficients": empty("convolution.coefficients", (tokens, coefficients_width)),
            "before": empty("convolution.before", (tokens, hidden)),
            "after": empty("convolution.after", (tokens, hidden)),
        },
    )


class DraftAttention:
    """GQA over accepted context followed by a parallel proposal block (causality driven by config.is_causal)."""

    def __init__(self, index, weights, source, config, shard, scratch, metadata, pool, *,
                 runtime, coordinator, session, name, workspace, inverse=None):
        a, self.window = config.attention, config.attention.window
        self.block_size = scratch.block_size
        self.qkv = prepare_projection(source, weights.qkv, scratch.qkv,
            session=session, name=name + ".qkv", workspace=workspace,
            activation_mode=_projection_activation_mode(weights.qkv)).functional(session=session)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device) if inverse is None else inverse
        self.history_key, self.history_value = (pool.reserved_region(f"draft{index}.{kind}")
                                               for kind in ("key", "value"))
        rows = metadata.lengths.numel()
        count = (a.window + self.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        self.staging = PreparedWindowStaging(self.history_key, self.history_value, scratch.key, scratch.value,
            scratch.window_key[:rows * count], scratch.window_value[:rows * count], metadata,
            zero_pad=False, session=session, name=name + ".staging").functional(session=session)
        self.pages = persistent_copy(
            torch.arange(rows * count, device=source.device, dtype=torch.int32).view(rows, count))
        staged_key = scratch.window_key[:rows * count]
        staged_value = scratch.window_value[:rows * count]
        self.attention = PreparedPagedAttention(scratch.query, staged_key,
            staged_value, self.pages, metadata.lengths, metadata.query_start_loc,
            scratch.attended, mode="verify", width=self.block_size, window=a.window - 1, causal=bool(getattr(config, "is_causal", False)),
            session=session, workspace=workspace, name=name + ".attention",
            caller_owned_placeholders=True).functional(session=session,
                k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None)
        self.output = prepare_projection(scratch.attended.flatten(1), weights.output, scratch.partial,
            session=session, name=name + ".output", workspace=workspace,
            activation_mode=_projection_activation_mode(weights.output)).functional(session=session)
        self.reduce = PreparedAllReduce(scratch.partial, scratch.output, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".reduce").functional(session=session)
        self.hidden_size = config.text["hidden_size"]
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)

    def functional(self):
        return self

    def project(self, source, metadata, *, rotary_cos_sin=None):
        m = metadata
        q_heads, key_dim = self.query_shape[1], self.query_shape[2]
        kv_heads, value_dim = self.key_shape[1], self.value_shape[2]
        q_width = q_heads * key_dim
        kv_width = kv_heads * key_dim
        projected = self.qkv(source)
        if (isinstance(self.q_norm, Qwen3RMSNorm) and isinstance(self.k_norm, Qwen3RMSNorm)
                and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
                and projected.shape[0] == self.query_shape[0]
                and self.key_shape[2] == key_dim and self.value_shape[1] == kv_heads
                and self.inverse.ndim == 1 and self.inverse.numel() * 2 == key_dim
                and projected.is_cuda and projected.dtype == torch.bfloat16):
            cos_sin = rotary_cos_sin
            if cos_sin is None:
                rope_pos = rotary_positions(m)
                if (rope_pos.device == projected.device and self.inverse.device == projected.device
                        and rope_pos.ndim in (1, 2) and rope_pos.shape[0] == projected.shape[0]):
                    cos_sin = _rotary_cos_sin(rope_pos, self.inverse, projected.dtype)
            if cos_sin is not None and can_qkv_qwen3_norm_rope(
                projected, self.q_norm.weight, self.k_norm.weight, cos_sin,
                q_heads=q_heads, kv_heads=kv_heads, head_dim=key_dim, value_dim=value_dim,
                eps=self.q_norm.variance_epsilon,
            ):
                query, key, value = qkv_qwen3_norm_rope(
                    projected, self.q_norm.weight, self.k_norm.weight, cos_sin,
                    q_heads=q_heads, kv_heads=kv_heads, head_dim=key_dim,
                    eps=self.q_norm.variance_epsilon,
                )
                return projected, query, key, value
        q, k, v = projected.split((q_width, kv_width, kv_heads * value_dim), -1)
        query = _rotary(self.q_norm(q.view(self.query_shape)), rotary_positions(m), self.inverse)
        key = _rotary(self.k_norm(k.view(self.key_shape)), rotary_positions(m), self.inverse)
        value = v.view(self.value_shape).contiguous()
        return projected, query, key, value

    def attend(self, query, key, value, metadata):
        m = metadata
        staged_key, staged_value = self.staging(key, value, metadata=m)
        lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window) + m.lengths, 0).int()
        return self.attention(query, k_cache=staged_key, v_cache=staged_value,
                              cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)

    def __call__(self, source, metadata, *, rotary_cos_sin=None):
        _, query, key, value = self.project(source, metadata, rotary_cos_sin=rotary_cos_sin)
        attended = self.attend(query, key, value, metadata)
        return self.reduce(self.output(attended.flatten(1)))


class PreparedDraft:
    logit_slice = None
    logit_pre_sliced = False
    selector_pre_sliced = False
    embedding_norm = None

    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime, embedding_runtime,
                 coordinator, session, name, workspace, embedding, head,
                 output_multiplier, final_logit_softcapping, examples=None,
                 convolution_runtime=None, templates=None, attention_factory=DraftAttention,
                 shortlist_only=False, shortlist_runtime=None, shortlist_top_k=None,
                 logit_slice: tuple[int, int] | None = None,
                 selector_softcap_mode="before_correction", valid_vocabulary=None,
                 embedding_norm_weight=None, head_activation_mode="a16"):
        if selector_softcap_mode not in ("before_correction", "after_correction"):
            raise ValueError(f"unsupported DFlash2 selector softcap mode: {selector_softcap_mode!r}")
        rows = metadata.starts.numel()
        if rows <= 0 or scratch.tokens != rows * scratch.block_size:
            raise ValueError("DFlash2 draft requires complete proposal blocks for every batch row")
        if logit_slice is not None:
            if metadata.sample_indices.numel() != scratch.tokens:
                raise ValueError("draft logit_slice requires sample indices covering every block position")
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not 0 <= start < stop <= scratch.block_size:
                raise ValueError(
                    f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {scratch.block_size}"
                )
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            self.selector_pre_sliced = True
            output_positions = stop - start
        else:
            output_positions = scratch.block_size
        head_rows = rows * output_positions
        valid_vocab = scratch.vocabulary_size if valid_vocabulary is None else valid_vocabulary
        self.logit_shape = (head_rows, valid_vocab)
        self.logit_dtype, self.local_logit_dtype = torch.float32, torch.bfloat16
        self.local_logit_shape = (head_rows, scratch.local_vocabulary_size)
        c = weights.config.draft
        body_shard = getattr(weights, "draft_shard", None) or weights.shard
        head_shard = weights.shard
        body_runtime = None if body_shard.world_size == 1 else runtime
        embed_sharded = int(embedding.shape[1]) != scratch.hidden_size
        embed_runtime = embedding_runtime if embed_sharded else None
        embed_local_hidden = int(embedding.shape[1])
        embed_gathered_hidden = embed_local_hidden * head_shard.world_size if embed_sharded else scratch.hidden_size
        if templates is None:
            kv_dtype = (
                pool.reserved_region("draft0.key").dtype
                if (pool is not None and weights.draft.layers)
                else torch.float8_e4m3fn
            )
            s = _draft_templates(weights.config.draft, body_shard, scratch, embedding.device,
                                 examples=examples, head_shard=head_shard, kv_dtype=kv_dtype,
                                 embed_local_hidden=embed_local_hidden,
                                 embed_gathered_hidden=embed_gathered_hidden)
        else:
            s = templates
        self.embedding = PreparedShardedEmbedding(embedding, metadata.token_ids, s.local_embedding, s.embedding,
            runtime=embed_runtime, coordinator=coordinator, session=session, name=name + ".embedding",
            num_rows=metadata.live_counts[:1]).functional(session=session, dynamic_inputs=True)
        self.layers = []
        _, conv_group = conv_geometry(c)
        shared_inverse = (_inverse(c.attention, embedding.device)
                          if attention_factory is DraftAttention and weights.draft.layers else None)
        for index, layer in enumerate(weights.draft.layers):
            prefix = f"{name}.layer{index}"
            attention_source, mlp_source = s.convolution["before"], s.convolution["before"]
            conv = {kind: PreparedGroupedConvolution(s.normalized, getattr(layer, kind), block_size=scratch.block_size,
                group_size=conv_group, session=session, name=prefix + "." + kind, buffers=s.convolution,
                token_capacity=s.convolution["before"].shape[0], runtime=convolution_runtime,
                coordinator=coordinator, workspace=workspace) for kind in ("attention_conv", "mlp_conv")}
            for operation in conv.values():
                operation.functional(session=session)
            attention_kwargs = {"inverse": shared_inverse} if shared_inverse is not None else {}
            attention = attention_factory(index, layer, attention_source, c, body_shard, s, metadata, pool,
                runtime=body_runtime, coordinator=coordinator, session=session, name=prefix + ".attention",
                workspace=workspace, **attention_kwargs)
            mlp_mode = (
                "a16"
                if _projection_activation_mode(layer.mlp.gate_up) == "a16"
                or _projection_activation_mode(layer.mlp.down) == "a16"
                else "auto"
            )
            mlp = PreparedMLP(mlp_source, layer.mlp, s.mlp.gate_up, s.mlp.intermediate, s.mlp.output,
                session=session, name=prefix + ".mlp", workspace=workspace,
                activation_mode=mlp_mode).functional(session=session)
            reduction = PreparedAllReduce(s.mlp.output, s.output, runtime=body_runtime, coordinator=coordinator,
                session=session, name=prefix + ".mlp.reduce").functional(session=session)
            self.layers.append((_norm(layer.input_norm, c.text["rms_norm_eps"]), conv["attention_conv"], attention,
                _norm(layer.post_attention_norm, c.text["rms_norm_eps"]), conv["mlp_conv"], mlp, reduction))
        self.norm = _norm(weights.draft.norm, c.text["rms_norm_eps"])
        from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES

        self.embedding_norm = (None if embedding_norm_weight is None
                               else _norm(embedding_norm_weight, c.text["rms_norm_eps"]))
        self.top_k = c.text["dflash_config"]["selector_top_k"] if shortlist_top_k is None else int(shortlist_top_k)
        if not 1 <= self.top_k <= DRAFT_CANDIDATES:
            raise ValueError(
                f"DFlash2 shortlist top_k must be in [1, {DRAFT_CANDIDATES}], got {self.top_k}"
            )
        self.world_size = weights.shard.world_size
        self.shortlist_output = bool(shortlist_only)
        head_hidden = s.hidden[:head_rows]
        head_local_logits = s.local_logits[:head_rows]
        head_gathered_logits = s.gathered_logits[:head_rows]
        if self.shortlist_output:
            if self.world_size > 1 and shortlist_runtime is None:
                raise ValueError("distributed DFlash2 shortlist selection requires shortlist_runtime")
            self.head = PreparedVocabularyProjection(head_hidden, head, head_local_logits, head_local_logits,
                runtime=None, coordinator=coordinator, session=session, name=name + ".head",
                activation_mode=head_activation_mode, workspace=workspace, gather=False).functional(session=session)
            self.vocab_offset = persistent_copy(torch.tensor(
                weights.shard.rank * scratch.local_vocabulary_size, dtype=torch.int32, device=embedding.device))
            if self.world_size > 1:
                self.shortlist_cols = ((self.top_k * 4 + 63) // 64) * 64
                send = declaration_tensor(examples, "dflash.draft.shortlist_send",
                    (head_rows, self.shortlist_cols), torch.bfloat16, embedding.device)
                gathered = declaration_tensor(examples, "dflash.draft.shortlist_gathered",
                    (head_rows, self.shortlist_cols * self.world_size), torch.bfloat16, embedding.device)
                self.shortlist_gather = PreparedAllGather(send, gathered, runtime=shortlist_runtime,
                    coordinator=coordinator, session=session, name=name + ".shortlist_gather").functional(session=session)
            else:
                self.shortlist_cols = 0
                self.shortlist_gather = None
        else:
            self.head = PreparedVocabularyProjection(head_hidden, head, head_local_logits, head_gathered_logits,
                runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
                activation_mode=head_activation_mode, workspace=workspace).functional(session=session)
            self.vocab_offset = None
            self.shortlist_cols = 0
            self.shortlist_gather = None
        post_softcap = final_logit_softcapping if selector_softcap_mode == "after_correction" else None
        selector_kwargs = {"workspace": workspace} if workspace is not None else {}
        self.selector = PreparedCandidateSelector(head_hidden.view(rows, output_positions, s.hidden.shape[-1]),
            weights.draft.selector, top_k=self.top_k, session=session,
            name=name + ".selector", **selector_kwargs,
            post_softcap=post_softcap, valid_vocabulary=valid_vocab).functional(session=session)
        self.block_size = scratch.block_size
        self.hidden_size = scratch.hidden_size
        self.vocabulary_size = valid_vocab
        self.multiplier = output_multiplier
        self.softcap = final_logit_softcapping if selector_softcap_mode == "before_correction" else None

    @property
    def _output_positions(self) -> int:
        return self.block_size if self.logit_slice is None else self.logit_slice[1] - self.logit_slice[0]

    def release_outputs(self):
        return self

    def _shortlist_from_local_logits(self, local_logits):
        local_vocab = local_logits.shape[-1]
        padded = local_vocab * self.world_size != self.vocabulary_size
        monotonic = self.multiplier > 0 and (self.softcap is None or self.softcap > 0)
        if monotonic and can_shortlist_topk(
            local_logits, self.vocab_offset, top_k=self.top_k,
            vocabulary_size=self.vocabulary_size, world_size=self.world_size,
            shortlist_cols=self.shortlist_cols if self.shortlist_gather is not None else 0,
        ):
            if self.shortlist_gather is not None:
                packet = shortlist_topk_pack(
                    local_logits, self.vocab_offset, top_k=self.top_k,
                    vocabulary_size=self.vocabulary_size,
                    multiplier=self.multiplier, softcap=self.softcap,
                    padded=padded, shortlist_cols=self.shortlist_cols,
                )
                gathered = self.shortlist_gather(packet)
                unary, ids = shortlist_topk_merge(
                    gathered, top_k=self.top_k,
                    world_size=self.world_size, shortlist_cols=self.shortlist_cols,
                )
            else:
                unary, ids = shortlist_topk(
                    local_logits, self.vocab_offset, top_k=self.top_k,
                    vocabulary_size=self.vocabulary_size,
                    multiplier=self.multiplier, softcap=self.softcap,
                    padded=padded,
                )
            positions = self._output_positions
            return unary.view(-1, positions, self.top_k), ids.view(-1, positions, self.top_k)
        valid_col = None
        if padded:
            col_ids = torch.arange(local_vocab, device=local_logits.device, dtype=torch.int32) + self.vocab_offset
            valid_col = col_ids < self.vocabulary_size
        if monotonic:
            if padded:
                local_logits = torch.where(valid_col[None, :], local_logits, -torch.inf)
            local_vals, local_pos = local_logits.topk(self.top_k, dim=-1, sorted=False)
            ids = local_pos.to(torch.int32) + self.vocab_offset
            unary = local_vals.float() * self.multiplier
            if self.softcap is not None:
                unary = (unary / self.softcap).tanh() * self.softcap
                if padded:
                    unary = torch.where(ids < self.vocabulary_size, unary, -torch.inf)
        else:
            scores = local_logits.float() * self.multiplier
            if self.softcap is not None:
                scores = (scores / self.softcap).tanh() * self.softcap
            if padded:
                scores = torch.where(valid_col[None, :], scores, -torch.inf)
            unary, local_pos = scores.topk(self.top_k, dim=-1, sorted=False)
            ids = local_pos.to(torch.int32) + self.vocab_offset
        if self.shortlist_gather is not None:
            words_per_rank = self.shortlist_cols // 2
            if words_per_rank == 2 * self.top_k:
                packet = torch.cat((unary.view(torch.int32), ids), dim=-1).view(torch.bfloat16)
            else:
                pad = torch.zeros((local_logits.shape[0], words_per_rank - 2 * self.top_k),
                                  dtype=torch.int32, device=local_logits.device)
                packet = torch.cat((unary.view(torch.int32), ids, pad), dim=-1).view(torch.bfloat16)
            gathered = self.shortlist_gather(packet)
            g_words = gathered.view(torch.int32).view(local_logits.shape[0], self.world_size, words_per_rank)
            all_vals = g_words[:, :, :self.top_k].reshape(local_logits.shape[0], self.world_size * self.top_k).view(torch.float32)
            all_ids = g_words[:, :, self.top_k:2 * self.top_k].reshape(local_logits.shape[0], self.world_size * self.top_k)
            unary, best = all_vals.topk(self.top_k, dim=-1, sorted=False)
            ids = all_ids.gather(-1, best)
        positions = self._output_positions
        return unary.view(-1, positions, self.top_k), ids.long().view(-1, positions, self.top_k)

    def forward(self, metadata):
        m = metadata
        embedding = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        if embedding.shape[-1] != self.hidden_size:
            embedding = embedding[:, :self.hidden_size].contiguous()
        if self.embedding_norm is not None:
            embedding = self.embedding_norm(embedding)
        sample_indices = m.sample_indices
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            sample_indices = sample_indices.view(-1, self.block_size)[:, start:stop].reshape(-1)
        num_layers = len(self.layers)
        if num_layers == 0:
            if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(
                embedding, self.norm.weight, indices=sample_indices
            ):
                hidden = qwen3_rmsnorm(
                    embedding, self.norm.weight, self.norm.variance_epsilon, indices=sample_indices
                )
            else:
                hidden = self.norm(embedding[sample_indices])
        else:
            first_norm = self.layers[0][0]
            if isinstance(first_norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(embedding, first_norm.weight):
                normalized = qwen3_rmsnorm(embedding, first_norm.weight, first_norm.variance_epsilon)
            else:
                normalized = first_norm(embedding)
            cached_inverse = None
            cached_cos_sin = None
            rope_pos = None
            for layer_index, (_, conv, attention, post_norm, mlp_conv, mlp, reduce) in enumerate(self.layers):
                attention_input, attention_coefficients = conv.prepare(normalized)
                if type(attention) is DraftAttention:
                    inv = attention.inverse
                    if inv is cached_inverse:
                        cos_sin = cached_cos_sin
                    else:
                        cos_sin = None
                        if (isinstance(attention.q_norm, Qwen3RMSNorm)
                                and isinstance(attention.k_norm, Qwen3RMSNorm)
                                and inv.is_cuda and inv.ndim == 1
                                and attention_input.is_cuda and attention_input.dtype == torch.bfloat16):
                            if rope_pos is None:
                                rope_pos = rotary_positions(m)
                            if (rope_pos.device == inv.device and rope_pos.ndim in (1, 2)
                                    and rope_pos.shape[0] == attention_input.shape[0]):
                                cos_sin = _rotary_cos_sin(rope_pos, inv, attention_input.dtype)
                                cached_inverse = inv
                                cached_cos_sin = cos_sin
                    attention_output = attention(attention_input, metadata=m, rotary_cos_sin=cos_sin)
                else:
                    attention_output = attention(attention_input, metadata=m)
                if (isinstance(conv, PreparedGroupedConvolution) and isinstance(post_norm, Qwen3RMSNorm)
                        and conv.can_fuse_residual_norm(
                            attention_output, attention_coefficients, embedding, post_norm.weight
                        )):
                    embedding, normalized = conv.finish_residual_norm(
                        attention_output, attention_coefficients, embedding,
                        post_norm.weight, post_norm.variance_epsilon,
                    )
                else:
                    embedding = embedding + conv.finish(attention_output, attention_coefficients)
                    normalized = post_norm(embedding)
                mlp_input, mlp_coefficients = mlp_conv.prepare(normalized)
                mlp_output = reduce(mlp(mlp_input))
                if layer_index + 1 < num_layers:
                    next_norm = self.layers[layer_index + 1][0]
                    if (isinstance(mlp_conv, PreparedGroupedConvolution) and isinstance(next_norm, Qwen3RMSNorm)
                            and mlp_conv.can_fuse_residual_norm(
                                mlp_output, mlp_coefficients, embedding, next_norm.weight
                            )):
                        embedding, normalized = mlp_conv.finish_residual_norm(
                            mlp_output, mlp_coefficients, embedding,
                            next_norm.weight, next_norm.variance_epsilon,
                        )
                    else:
                        embedding = embedding + mlp_conv.finish(mlp_output, mlp_coefficients)
                        normalized = next_norm(embedding)
                else:
                    if (isinstance(mlp_conv, PreparedGroupedConvolution) and isinstance(self.norm, Qwen3RMSNorm)
                            and mlp_conv.can_fuse_residual_norm(
                                mlp_output, mlp_coefficients, embedding, self.norm.weight, indices=sample_indices
                            )):
                        hidden = mlp_conv.finish_residual_norm(
                            mlp_output, mlp_coefficients, embedding,
                            self.norm.weight, self.norm.variance_epsilon, indices=sample_indices,
                        )
                    else:
                        embedding = embedding + mlp_conv.finish(mlp_output, mlp_coefficients)
                        hidden = self.norm(embedding[sample_indices])
        positions = self._output_positions
        if self.shortlist_output:
            local_logits = self.head(hidden)
            shortlist = self._shortlist_from_local_logits(local_logits)
            selector_features = self.selector.prepare_features(hidden.view(-1, positions, self.hidden_size))
            return hidden, shortlist, selector_features
        logits = self.head(hidden)
        unary = logits[:, :self.vocabulary_size].float() * self.multiplier
        logits = unary if self.softcap is None else (unary / self.softcap).tanh() * self.softcap
        selector_features = self.selector.prepare_features(hidden.view(-1, positions, self.hidden_size))
        return hidden, logits, selector_features

    def __call__(self, metadata):
        hidden, logits, selector_features = self.forward(metadata)
        return logits, selector_features, {"head_hidden": hidden.view(-1, self._output_positions, self.hidden_size)}

    def scratch_tensors(self):
        return ()



@dataclass(frozen=True)
class PooledDraftScratch:
    local_embedding: torch.Tensor
    embedding: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    gathered_logits: torch.Tensor
    logits: torch.Tensor
    convolution: dict
    retained: list = field(default_factory=list)
    selectors: dict = field(default_factory=dict)
    block_size: int = 8

    @classmethod
    def allocate(cls, config, shard, tokens, device, *, buffers, block_size=None):
        block_size = config.block_size if block_size is None else block_size
        if tokens <= 0 or tokens % block_size:
            raise ValueError("DFlash2 scratch requires complete proposal blocks")
        s = buffers.fork()
        a, c = config.attention, config.text
        heads, kv_heads = a.local(shard)
        rows = tokens // block_size
        pages = rows * ((a.window + block_size + PAGE_TOKENS - 1) // PAGE_TOKENS)
        hidden = c["hidden_size"]
        if hidden % shard.world_size != 0 or c["intermediate_size"] % shard.world_size != 0:
            raise ValueError(
                "PooledDraftScratch requires hidden_size and intermediate_size divisible by shard.world_size"
            )
        vocab_width = ((c["vocab_size"] + shard.world_size - 1) // shard.world_size + 63) // 64 * 64
        def zeros(*shape, dtype=torch.bfloat16):
            return s.zeros(shape, dtype)
        convolution = dict(coefficients=zeros(tokens, 2 * 2 * hidden // 16),
                           before=zeros(tokens, hidden), after=zeros(tokens, hidden))
        return cls(zeros(tokens, hidden // shard.world_size), zeros(tokens, hidden), zeros(tokens, hidden),
            zeros(tokens, heads * a.key_dim + kv_heads * (a.key_dim + a.value_dim)),
            zeros(tokens, heads, a.key_dim), zeros(tokens, kv_heads, a.key_dim),
            zeros(tokens, kv_heads, a.value_dim), zeros(tokens, heads, a.value_dim),
            zeros(tokens, hidden), zeros(tokens, hidden),
            zeros(pages, PAGE_TOKENS, kv_heads, a.key_dim, dtype=torch.float8_e4m3fn),
            zeros(pages, PAGE_TOKENS, kv_heads, a.value_dim, dtype=torch.float8_e4m3fn),
            MLPScratch.allocate(tokens, hidden, c["intermediate_size"] // shard.world_size, device, buffers=s),
            zeros(tokens, hidden), zeros(tokens, vocab_width), zeros(tokens, vocab_width * shard.world_size),
            zeros(tokens, c["vocab_size"], dtype=torch.float32), convolution, block_size=block_size)

    def rows(self, tokens, samples):
        if (not 0 < tokens <= self.embedding.shape[0] or samples != tokens
                or tokens % self.block_size):
            raise ValueError("DFlash2 scratch requires complete proposal blocks")
        return type(self)(*(getattr(self, name) if name in
            ("window_key", "window_value", "convolution", "retained", "selectors", "block_size") else self.mlp.rows(tokens) if name == "mlp"
            else getattr(self, name)[:tokens] for name in self.__dataclass_fields__))

    def scratch_tensors(self):
        return tuple(getattr(self, name) for name in self.__dataclass_fields__ if name not in ("selectors", "block_size"))


class PooledDraftAttention:
    """GQA over accepted context followed by a private eight-token block (causality driven by config.is_causal)."""

    def __init__(self, index, weights, source, config, shard, scratch, metadata, pool, *,
                 runtime, coordinator, session, name, workspace, buffers):
        self.scratch, self.metadata = scratch, metadata
        a, self.window = config.attention, config.attention.window
        self.qkv = prepare_projection(source, weights.qkv, scratch.qkv, session=session, name=name + ".qkv", workspace=workspace)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device)
        self.history_key, self.history_value = (pool.reserved_region(f"draft{index}.{kind}")
                                               for kind in ("key", "value"))
        rows = metadata.lengths.numel()
        block_size = scratch.block_size
        count = (a.window + block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        self.staged_key, self.staged_value = scratch.window_key[:rows * count], scratch.window_value[:rows * count]
        self.staging = PreparedWindowStaging(self.history_key, self.history_value, scratch.key, scratch.value,
            self.staged_key, self.staged_value, metadata, zero_pad=False, session=session, name=name + ".staging")
        self.pages = torch.arange(rows * count, device=source.device, dtype=torch.int32).view(rows, count)
        self.lengths = buffers.zeros(metadata.lengths.shape, metadata.lengths.dtype)
        self.attention = PreparedPagedAttention(scratch.query, self.staged_key, self.staged_value,
            self.pages, self.lengths, metadata.query_start_loc, scratch.attended,
            mode="verify", width=scratch.block_size, window=a.window - 1, causal=bool(getattr(config, "is_causal", False)),
            session=session, workspace=workspace, name=name + ".attention")
        self.output = prepare_projection(scratch.attended.flatten(1), weights.output, scratch.partial,
            session=session, name=name + ".output", workspace=workspace)
        self.reduce = PreparedAllReduce(scratch.partial, scratch.output, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".reduce")

    def __call__(self, source):
        s, m = self.scratch, self.metadata
        q, k, v = self.qkv(source).split((s.query[0].numel(), s.key[0].numel(), s.value[0].numel()), -1)
        s.query.copy_(_rotary(self.q_norm(q.view_as(s.query)), m.positions, self.inverse))
        s.key.copy_(_rotary(self.k_norm(k.view_as(s.key)), m.positions, self.inverse))
        s.value.copy_(v.view_as(s.value))
        self.staging()
        self.lengths.copy_(torch.where(m.lengths > 0, m.starts.clamp(max=self.window) + m.lengths, 0).int())
        self.attention()
        return self.reduce(self.output(s.attended.flatten(1)))


class PooledPreparedDraft:
    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime, embedding_runtime,
                 coordinator, session, name, workspace, buffers, embedding, head,
                 output_multiplier, final_logit_softcapping, attention_factory=PooledDraftAttention,
                 convolution_runtime=None):
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        c, s = weights.config.draft, scratch
        stages = buffers.fork()
        self.embedding = PreparedShardedEmbedding(embedding, metadata.token_ids, s.local_embedding, s.embedding,
            runtime=embedding_runtime, coordinator=coordinator, session=session, name=name + ".embedding",
            num_rows=metadata.live_counts[:1])
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            prefix = f"{name}.layer{index}"
            conv = {kind: PreparedGroupedConvolution(s.normalized, getattr(layer, kind), block_size=s.block_size,
                group_size=16, session=session, name=prefix + "." + kind, buffers=s.convolution,
                token_capacity=s.convolution["before"].shape[0], runtime=convolution_runtime,
                coordinator=coordinator) for kind in ("attention_conv", "mlp_conv")}
            attention = attention_factory(index, layer, conv["attention_conv"].before, c, weights.shard, s, metadata, pool,
                runtime=runtime, coordinator=coordinator, session=session, name=prefix + ".attention",
                workspace=workspace, buffers=stages)
            mlp = PreparedMLP(conv["mlp_conv"].before, layer.mlp, s.mlp.gate_up, s.mlp.intermediate, s.mlp.output,
                session=session, name=prefix + ".mlp", workspace=workspace)
            reduction = PreparedAllReduce(s.mlp.output, s.output, runtime=runtime, coordinator=coordinator,
                session=session, name=prefix + ".mlp.reduce")
            self.layers.append((_norm(layer.input_norm, c.text["rms_norm_eps"]), conv["attention_conv"], attention,
                _norm(layer.post_attention_norm, c.text["rms_norm_eps"]), conv["mlp_conv"], mlp, reduction))
        self.norm = _norm(weights.draft.norm, c.text["rms_norm_eps"])
        self.head = PreparedVocabularyProjection(s.hidden, head, s.local_logits, s.gathered_logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
            activation_mode="a16", workspace=workspace)
        selector_key = (s.hidden.shape[0], id(weights.draft.selector))
        if selector_key not in s.selectors:
            selector = PreparedCandidateSelector(s.hidden.view(-1, s.block_size, s.hidden.shape[-1]),
                weights.draft.selector, top_k=c.text["dflash_config"]["selector_top_k"], session=session,
                name=name + ".selector")
            s.selectors[selector_key] = selector
            s.retained.append(selector.projected)
        self.selector = s.selectors[selector_key]
        self.multiplier = output_multiplier
        self.softcap = final_logit_softcapping

    def __call__(self):
        s, c = self.scratch, self.weights.config.draft
        self.embedding()
        for norm, conv, attention, post_norm, mlp_conv, mlp, reduce in self.layers:
            s.normalized.copy_(norm(s.embedding))
            s.embedding.add_(conv.finish(attention(conv.prepare(s.normalized))))
            s.normalized.copy_(post_norm(s.embedding))
            s.embedding.add_(mlp_conv.finish(reduce(mlp(mlp_conv.prepare(s.normalized)))))
        s.hidden.copy_(self.norm(s.embedding[self.metadata.sample_indices]))
        self.head(s.hidden)
        # The unary transform consumes the head result in FP32.
        unary = s.gathered_logits[:, :c.text["vocab_size"]].float() * self.multiplier
        s.logits.copy_(unary if self.softcap is None else (unary / self.softcap).tanh() * self.softcap)
        self.selector.prepare(s.hidden.view(-1, s.block_size, s.hidden.shape[-1]))

    def scratch_tensors(self):
        return self.scratch.scratch_tensors(), self.selector.projected



class PooledPreparedContext:
    """Write accepted target features into independent draft KV rings.

    The supplied cursor is dedicated to context scratch. Each graph variant forks
    its starting position; target auxiliary features must occupy disjoint storage.
    Compact prefill consumes a suffix captured from all live input rows; counts
    must equal the metadata lengths used by PreparedContextCapture.
    """

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 runtime, coordinator, buffers, compact_prefill=False):
        self.metadata = metadata
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        if hidden % weights.shard.world_size != 0:
            raise ValueError("PooledPreparedContext requires hidden_size divisible by shard.world_size")
        scratch = buffers.fork()
        self.compact_offsets = self.compact_positions = None
        if compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window:
            if tokens != self.window:
                raise ValueError("compact prefill context requires one retained window of auxiliary rows")
            self.compact_offsets = torch.arange(tokens, device=auxiliary.device)
            self.compact_positions = scratch.full((tokens,), -1, metadata.positions.dtype)
        self.local = scratch.zeros((tokens, hidden // weights.shard.world_size), torch.bfloat16)
        self.projected = scratch.zeros((tokens, hidden), torch.bfloat16)
        _, kv_heads = a.local(weights.shard)
        self.kv = scratch.zeros((tokens, c.layers * kv_heads * (a.key_dim + a.value_dim)), torch.bfloat16)
        self.key = scratch.zeros((tokens, kv_heads, a.key_dim), torch.bfloat16)
        self.value = scratch.zeros((tokens, kv_heads, a.value_dim), torch.bfloat16)
        self.slots = scratch.full((tokens,), -1, torch.int64)
        self.inverse = _inverse(a, auxiliary.device)
        self.project = prepare_projection(auxiliary, weights.draft.projection, self.local,
            session=session, name=name + ".project", workspace=workspace)
        self.gather = PreparedChunkedAllGather(self.local, self.projected, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".gather")
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        self.project_kv = prepare_projection(self.projected, weights.draft.context_kv, self.kv,
            session=session, name=name + ".kv", workspace=workspace)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            writer = PreparedPagedKVWriter(self.key, self.value,
                pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value"),
                self.slots, session=session, name=f"{name}.{index}.write")
            self.layers.append((norm, writer))

    def __call__(self, auxiliary, counts):
        m = self.metadata
        if self.compact_positions is None:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            valid = (positions >= 0) & (offset >= 0) & (offset < count)
            valid &= offset >= (count - self.window).clamp_min(0)
            states = m.state_rows[m.requests]
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            indices = (m.query_start_loc[0] + count - kept + self.compact_offsets).clamp(
                0, m.positions.numel() - 1)
            positions = m.positions[indices]
            valid = (self.compact_offsets < kept) & (positions >= 0)
            self.compact_positions.copy_(torch.where(valid, positions, -1))
            positions = self.compact_positions
            states = m.state_rows[0]
        self.slots.copy_(torch.where(valid,
            states * self.window + positions.remainder(self.window), -1))
        self.projected.copy_(self.norm(self.gather(self.project(auxiliary))))
        self.project_kv(self.projected)
        width = self.key.shape[1] * self.key.shape[2]
        chunks = self.kv.view(self.kv.shape[0], len(self.layers), 2 * width)
        for index, (norm, writer) in enumerate(self.layers):
            key = norm(chunks[:, index, :width].view_as(self.key))
            self.key.copy_(_rotary(key, positions, self.inverse))
            self.value.copy_(chunks[:, index, width:].view_as(self.value))
            writer()

    def scratch_tensors(self):
        tensors = self.local, self.projected, self.kv, self.key, self.value, self.slots
        return tensors if self.compact_positions is None else (*tensors, self.compact_positions)
