# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel target execution with complete accepted-state commits.

Ranks on one host reduce FP32 partial sums. Ranks on separate hosts reduce through RoCEnante,
which carries BF16: each rank rounds its partial sum to BF16 before the reduction.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution, batched_commit_inplace
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedChunkedAllReduce, _roce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.row_shards import (
    PreparedRouteGather,
    RowShardCollectives,
    RowShards,
    row_sharding_fits,
)
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import LayerCache, PreparedAttention, VerifyBatchSlabs, batched_retain_kv_fp8
from .experts import DEFAULT_PREFILL_A16_MAX_TOKENS
from .pool import KV_DTYPE
from .residual import PreparedResidualMix
from .vocabulary import PreparedLogits, embedding_rows, head_rows

SHARDED_PREFILL_ROWS = 2048


def expert_activation_mode(*, mode: str, tokens: int, prefill_a16_max_tokens: int = DEFAULT_PREFILL_A16_MAX_TOKENS) -> str:
    """Select the routed-expert activation mode for one Inkling 2 graph variant.

    Decode and speculative verification graphs always run W4A16 ("a16"),
    preserving full A16 precision on packed verification shapes such as 128
    tokens even when the prefill cutoff is 64. Prefill graphs use "a16" up to
    ``prefill_a16_max_tokens`` and calibrated "a4" above it.
    """
    if type(tokens) is not int or tokens < 0:
        raise ValueError("tokens must be a non-negative integer")
    if type(prefill_a16_max_tokens) is not int or prefill_a16_max_tokens < 0:
        raise ValueError("prefill_a16_max_tokens must be a non-negative integer")
    if mode != "prefill" or tokens <= prefill_a16_max_tokens:
        return "a16"
    return "a4"


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device):
        first, last = shard.padded_partition(config.text.vocabulary, alignment=64)
        return cls(torch.zeros((samples, config.text.valid_vocabulary), dtype=torch.float32, device=device),
                   torch.zeros((samples, last - first), dtype=torch.float32, device=device), tokens)

    def rows(self, tokens, samples):
        return type(self)(self.logits[:samples], self.local_logits[:samples], tokens)


def reduction_dtype(runtime):
    """Element type of cross-rank hidden reductions: BF16 over RoCEnante, FP32 on one host."""
    return torch.bfloat16 if _roce(runtime) else torch.float32


@dataclass(frozen=True)
class ResidualState:
    blocks: tuple[torch.Tensor, ...]
    partial: torch.Tensor


@dataclass(frozen=True)
class VerifyBatchPlan:
    """Compile-time reserved-backing offset tables and layer layout for batched verify commit."""

    tokens: int
    kv_channels: int
    hidden: int
    n_convs: int
    n_local: int
    ring: int
    row_bytes: int
    row_stride_bf16: int
    retain_w: int
    kv_conv_offsets: torch.Tensor
    hidden_conv_offsets: torch.Tensor
    local_k_offsets: torch.Tensor | None
    local_v_offsets: torch.Tensor | None
    local_indices: tuple[int, ...]


class PreparedLayer(torch.nn.Module):
    def __init__(self, layer, weights, text, pool, metadata, reduction, reduction_dtype, *, mode, tokens,
                 session, workspace, name, examples=None, cache_layer=None, rows=None, route_gather=None):
        super().__init__()
        self.layer, self.weights, self.text, self.mode = layer, weights, text, mode
        self.reduction, self.reduction_dtype = reduction, reduction_dtype
        self.rows, self.route_gather = rows, route_gather
        cache_layer = layer if cache_layer is None else cache_layer
        self.cache_layer = cache_layer
        attn_out_dtype = torch.bfloat16 if reduction is None else reduction_dtype
        self.attention = PreparedAttention(layer, weights.attention, text, LayerCache.of(pool, cache_layer), metadata,
            mode=mode, tokens=tokens, session=session, workspace=workspace, name=name + ".attention", examples=examples,
            output_dtype=attn_out_dtype,
            tuning_page_count=((int(pool.memory_capacity[0].item()) - 1) * pool.ring_row_pages + pool.geometry.ring // 128
                               if text.local(layer) else int(pool.memory_capacity[1].item())))
        device = weights.router.device
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.mlp." + role, shape, dtype, device)
        local_tokens = tokens if rows is None else rows.shards.rows
        full_source = example("source", (tokens, text.hidden))
        local_source = full_source if rows is None else example("local_source", (local_tokens, text.hidden))
        local_routes = self._build_router(local_source, weights, text, metadata, tokens=local_tokens,
            session=session, name=name, example=example, examples=examples)
        full_routes = (local_routes if rows is None
                       else RouterScratch.allocate(tokens, device, experts=text.experts, top_k=text.experts_per_token))
        self.experts = self._build_experts(full_source, weights, full_routes, tokens=tokens, mode=mode,
            session=session, workspace=workspace, name=name, example=example)
        self.attention_convolution = PreparedCausalConvolution(weights.attention_convolution,
            pool.history(cache_layer, "attention_convolution"))
        self.mlp_convolution = PreparedCausalConvolution(weights.mlp_convolution, pool.history(cache_layer, "mlp_convolution"))
        blocks = (layer + text.residual_block - 1) // text.residual_block
        self.input_mix = (None if weights.attention_query is None else PreparedResidualMix(local_source,
            weights.attention_query, weights.input_norms, sources=blocks + 1, eps=text.eps,
            session=session, name=name + ".attention_input", examples=examples))
        self.input_norms = (() if self.input_mix is not None else tuple(PreparedTorchRMSNorm(local_source, norm,
            example(f"input_norm{index}", local_source.shape), eps=text.eps, session=session, name=f"{name}.input_norm{index}").functional(session=session)
            for index, norm in enumerate(weights.input_norms)))
        self.mlp_mix = PreparedResidualMix(local_source, weights.mlp_query, (weights.mlp_norm,),
            sources=blocks + (2 if layer % text.residual_block == 0 else 1), eps=text.eps,
            session=session, name=name + ".mlp_input", addend=layer % text.residual_block != 0, examples=examples)

    def _build_router(self, source, weights, text, metadata, *, tokens, session, name, example, examples=None):
        del examples
        device = weights.router.device
        logits = example("router_logits", (tokens, text.experts), torch.float32)
        self.router_dtype = weights.router.dtype
        self.router_projection = UnquantizedProjection(example("router_source", source.shape, self.router_dtype),
            weights.router, logits, session=session, name=name + ".router").functional(session=session)
        routes = RouterScratch.allocate(tokens, device, experts=text.experts, top_k=text.experts_per_token)
        self.router = PreparedRouter(logits, routes, session=session, name=name + ".routing", score_func="sigmoid",
            renormalize=True, routed_scaling_factor=text.route_scale, correction_bias=weights.correction,
            num_valid_tokens=metadata.live_counts[:1]).functional(session=session)
        return routes

    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        plan = getattr(weights.experts, "plan", None)
        activation = getattr(plan, "activation", None)
        if getattr(activation, "mode", None) == "a8":
            activation_mode = None
        else:
            a16_max_tokens = getattr(activation, "a16_max_tokens", None)
            cutoff = DEFAULT_PREFILL_A16_MAX_TOKENS if a16_max_tokens is None else int(a16_max_tokens)
            activation_mode = expert_activation_mode(
                mode=mode, tokens=tokens, prefill_a16_max_tokens=cutoff
            )
        return PreparedRoutedExperts(source, weights.experts, routes.ids, routes.weights,
            example("partial", source.shape), session=session, name=name + ".experts",
            workspace=workspace, activation_mode=activation_mode).functional(session=session)

    def _reduce_hidden(self, partial):
        if self.reduction is None:
            return partial if partial.dtype == torch.bfloat16 else partial.to(torch.bfloat16)
        reduced = self.reduction(partial if partial.dtype == self.reduction_dtype else partial.to(self.reduction_dtype))
        return reduced if reduced.dtype == torch.bfloat16 else reduced.to(torch.bfloat16)

    def _apply_hidden_conv(self, conv, raw, metadata, *, fused_decode, verify_batch, slot_offset,
                           addend0=None, addend1=None):
        if verify_batch is not None:
            return conv.forward_save_raw(
                raw, metadata, verify_batch.hidden_raw, verify_batch.conv_slot + slot_offset,
                addend0=addend0, addend1=addend1,
            ), None
        if fused_decode:
            return conv.forward_and_commit(raw, metadata, addend0=addend0, addend1=addend1), None
        return conv(raw, metadata, addend0=addend0, addend1=addend1)

    def _route(self, mlp_input, metadata):
        return self.router(
            self.router_projection(mlp_input.to(self.router_dtype)),
            num_valid_tokens=metadata.live_counts[:1],
        )

    def _finish_mlp_layer(self, state, mlp_input, attention, attention_raw, attention_previous,
                          attention_values, metadata, *, fused_decode, verify_batch):
        t, m = self.text, metadata
        routes = self._route(mlp_input, m)
        expert_partial = self.experts(mlp_input, routes.ids, routes.weights)
        mlp_raw = self._reduce_hidden(expert_partial)
        if self.layer % t.residual_block == 0:
            next_partial, mlp_previous = self._apply_hidden_conv(
                self.mlp_convolution, mlp_raw, m,
                fused_decode=fused_decode, verify_batch=verify_batch, slot_offset=1, addend0=attention,
            )
            state = ResidualState((*state.blocks, state.partial), next_partial)
        else:
            next_partial, mlp_previous = self._apply_hidden_conv(
                self.mlp_convolution, mlp_raw, m,
                fused_decode=fused_decode, verify_batch=verify_batch, slot_offset=1,
                addend0=state.partial, addend1=attention,
            )
            state = ResidualState(state.blocks, next_partial)
        if verify_batch is not None:
            return state, None
        if not fused_decode and self.mode != "verify":
            self.attention_convolution.commit(attention_previous, attention_raw, m)
            self.mlp_convolution.commit(mlp_previous, mlp_raw, m)
        return state, (attention_values, attention_previous, attention_raw, mlp_previous, mlp_raw)

    def forward(self, state, metadata, shard=None, *, verify_batch=None):
        t, m = self.text, metadata
        streams = (tuple(norm(state.partial) for norm in self.input_norms) if self.input_mix is None
                   else self.input_mix((*state.blocks, state.partial)))
        if self.rows is not None:
            streams = tuple(self.rows.gather(stream) for stream in streams)
            _, attention_partial, _ = self.attention.attend(streams, m)
            attention_ext, attention_tail = self.rows.reduce(
                attention_partial if attention_partial.dtype == self.reduction_dtype else attention_partial.to(self.reduction_dtype),
                shard,
            )
            attention_conv, attention_previous = self.attention_convolution(attention_ext, shard.convolution)
            attention = attention_conv[self.rows.shards.halo:]
            if self.layer % t.residual_block == 0:
                mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
            else:
                mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
            routes = self.router(self.router_projection(mlp_input.to(self.router_dtype)),
                                 num_valid_tokens=shard.live_count)
            route_ids, route_weights = self.route_gather(routes.ids, routes.weights)
            expert_partial = self.experts(self.rows.gather(mlp_input), route_ids, route_weights)
            mlp_ext, mlp_tail = self.rows.reduce(
                expert_partial if expert_partial.dtype == self.reduction_dtype else expert_partial.to(self.reduction_dtype),
                shard,
            )
            mlp_conv, mlp_previous = self.mlp_convolution(mlp_ext, shard.convolution)
            mlp = mlp_conv[self.rows.shards.halo:]
            self.attention_convolution.commit(attention_previous, attention_tail, shard.tail)
            self.mlp_convolution.commit(mlp_previous, mlp_tail, shard.tail)
            if self.layer % t.residual_block == 0:
                state = ResidualState((*state.blocks, state.partial), (attention.float() + mlp.float()).to(torch.bfloat16))
            else:
                state = ResidualState(state.blocks, (state.partial.float() + attention.float() + mlp.float()).to(torch.bfloat16))
            return state, None

        _, attention_partial, attention_values = self.attention.attend(streams, m, verify_batch=verify_batch)
        attention_raw = self._reduce_hidden(attention_partial)
        fused_decode = self.mode == "decode" and attention_raw.shape[0] == m.state_rows.numel()
        attention, attention_previous = self._apply_hidden_conv(
            self.attention_convolution, attention_raw, m,
            fused_decode=fused_decode, verify_batch=verify_batch, slot_offset=0,
        )
        if self.layer % t.residual_block == 0:
            mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
        else:
            mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
        return self._finish_mlp_layer(
            state, mlp_input, attention, attention_raw, attention_previous, attention_values, m,
            fused_decode=fused_decode, verify_batch=verify_batch,
        )

    def commit(self, records, counts, metadata):
        if self.mode != "verify":
            raise ValueError("deferred commit is only valid in verify mode")
        values, attention_previous, attention_raw, mlp_previous, mlp_raw = records
        self.attention.commit(values, counts, metadata)
        self.attention_convolution.commit(attention_previous, attention_raw, metadata, counts=counts)
        self.mlp_convolution.commit(mlp_previous, mlp_raw, metadata, counts=counts)


class PreparedDecoder:
    _verify_batch: VerifyBatchPlan | None = None

    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime, vocabulary_runtime, coordinator, examples=None, vision_state=None,
                 vocabulary_parallel=False, compact_logits=False, sample=True, row_shard_prefill=False, **kwargs):
        del tables, kwargs
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Inkling 2 compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("non-sampling decoders require prefill")
        self.weights, self.pool, self.mode, self.scratch = weights, pool, mode, scratch
        self.vision_state, self.vocabulary_parallel = vision_state, vocabulary_parallel
        self.compact_logits = bool(compact_logits)
        self.sample = bool(sample)
        self.need_output = self.sample or weights.draft is not None
        text, tokens, samples = weights.config.text, scratch.tokens, scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.decoder." + role, shape, dtype, device)
        # Traced forwards read this attribute, never the runtime, which compile workers see as a placeholder.
        self.reduction_dtype = reduction_dtype(runtime)
        partial = example("partial", (tokens, text.hidden), self.reduction_dtype)
        self.reduce = (None if runtime is None else PreparedChunkedAllReduce(partial,
            example("reduced", partial.shape, self.reduction_dtype),
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduction").functional(session=session))
        rows = route_gather = None
        halo = text.convolution_width - 1
        if (mode == "prefill" and row_shard_prefill
                and row_sharding_fits(runtime, partial, halo=halo, minimum_rows=SHARDED_PREFILL_ROWS,
                                      requests=metadata.lengths.numel(), top_k=text.experts_per_token)):
            shards = RowShards.of(weights.rank, weights.world, tokens, device, halo=halo)
            collectives = dict(runtime=runtime, session=session, coordinator=coordinator, examples=examples)
            rows = RowShardCollectives(shards, text.hidden, requests=metadata.lengths.numel(),
                                       name=name + ".rows", **collectives)
            route_gather = PreparedRouteGather(shards, text.experts_per_token, name=name + ".route_gather", **collectives)
        self.rows = rows
        self.layers = [PreparedLayer(index, layer, text, pool, metadata, self.reduce, self.reduction_dtype, mode=mode, tokens=tokens,
            session=session, workspace=workspace, name=f"{name}.layer{index}", examples=examples,
            rows=rows, route_gather=route_gather)
            for index, layer in enumerate(weights.layers)]
        head_cols = head_rows(weights.head)
        if self.sample:
            logit_tokens = tokens if self.compact_logits else samples
            self.logits = PreparedLogits(weights.head, text, weights.rank, tokens=logit_tokens,
                                         session=session, name=name + ".logits", workspace=workspace, examples=examples)
            local = example("local_logits", (logit_tokens, head_cols), torch.float32)
            gathered = example("gathered_logits", (logit_tokens, head_cols * weights.world), torch.float32)
            self.gather = (None if vocabulary_runtime is None else PreparedAllGather(local.view(torch.bfloat16),
                gathered.view(torch.bfloat16), runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                name=name + ".logit_gather").functional(session=session))
            self.head = SimpleNamespace(gather=SimpleNamespace(runtime=vocabulary_runtime))
        else:
            self.logits = self.gather = self.head = None
        self.first_token = torch.full((1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device)
        self.auxiliary = (example("auxiliary", (tokens, len(weights.config.draft.taps), text.hidden))
                          if weights.draft is not None else None)
        self.local_logits = scratch.local_logits[:tokens] if self.compact_logits else scratch.local_logits
        embedded = example("embedded", (tokens, text.hidden))
        self.embedding_norm = PreparedTorchRMSNorm(embedded, weights.embedding_norm, example("normalized_embedding", embedded.shape),
            eps=text.eps, session=session, name=name + ".embedding_norm").functional(session=session)
        output_source = embedded if rows is None else example("output_source", (rows.shards.rows, text.hidden))
        self.output_mix = (
            PreparedResidualMix(output_source, weights.output_query, (weights.final_norm,),
                sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps, session=session, name=name + ".output_mix", examples=examples)
            if self.need_output else None
        )
        self._verify_batch = self._init_batched_verify_commit(pool, text, metadata, tokens, device, examples)

    def _init_batched_verify_commit(self, pool, text, metadata, tokens, device, examples=None):
        """Build compile-time offset tables for 3-launch batched verify commit in pool.reserved_backing."""
        if (self.mode != "verify" or device.type != "cuda" or not self.layers
                or text.convolution_width != 4 or KV_DTYPE.itemsize != 1
                or pool.reserved_backing.ndim != 2 or not pool.reserved_backing.is_contiguous()
                or pool.reserved_backing.shape[1] != pool.layout.row_bytes
                or pool.layout.row_bytes % 2 != 0):
            return None
        kv_ch = self.layers[0].attention.kv_heads * self.layers[0].attention.dim
        hid_ch = text.hidden
        ring = pool.geometry.ring
        kv_offs, hid_offs, lk_offs, lv_offs, local_indices = [], [], [], [], []
        local_idx = 0
        for layer_obj in self.layers:
            if layer_obj.attention.kv_heads * layer_obj.attention.dim != kv_ch:
                return None
            cl = layer_obj.cache_layer
            r_kc = pool.layout.region(f"layer{cl}.key_convolution")
            r_vc = pool.layout.region(f"layer{cl}.value_convolution")
            r_ac = pool.layout.region(f"layer{cl}.attention_convolution")
            r_mc = pool.layout.region(f"layer{cl}.mlp_convolution")
            if r_kc.offset % 2 or r_vc.offset % 2 or r_ac.offset % 2 or r_mc.offset % 2:
                return None
            kv_offs.extend((r_kc.offset // 2, r_vc.offset // 2))
            hid_offs.extend((r_ac.offset // 2, r_mc.offset // 2))
            if layer_obj.attention.local:
                r_k = pool.layout.region(f"layer{cl}.key")
                r_v = pool.layout.region(f"layer{cl}.value")
                lk_offs.append(r_k.offset)
                lv_offs.append(r_v.offset)
                local_indices.append(local_idx)
                local_idx += 1
            else:
                local_indices.append(-1)
        cache_key = ("inkling.decoder.verify_batch_offsets", id(pool.layout), len(self.layers), device)
        cached = None if examples is None else examples.get(cache_key)
        if cached is not None and cached[0] is pool.layout:
            kv_t, hid_t, lk_t, lv_t = cached[1]
        else:
            kv_t = persistent_copy(torch.tensor(kv_offs, dtype=torch.int64, device=device))
            hid_t = persistent_copy(torch.tensor(hid_offs, dtype=torch.int64, device=device))
            record_numeric_tensor(kv_t)
            record_numeric_tensor(hid_t)
            if local_idx:
                lk_t = persistent_copy(torch.tensor(lk_offs, dtype=torch.int64, device=device))
                lv_t = persistent_copy(torch.tensor(lv_offs, dtype=torch.int64, device=device))
                record_numeric_tensor(lk_t)
                record_numeric_tensor(lv_t)
            else:
                lk_t = lv_t = None
            if examples is not None:
                examples[cache_key] = (pool.layout, (kv_t, hid_t, lk_t, lv_t))
        return VerifyBatchPlan(
            tokens=tokens,
            kv_channels=kv_ch,
            hidden=hid_ch,
            n_convs=2 * len(self.layers),
            n_local=local_idx,
            ring=ring,
            row_bytes=pool.layout.row_bytes,
            row_stride_bf16=pool.layout.row_bytes // 2,
            retain_w=min(metadata.max_query_tokens, ring),
            kv_conv_offsets=kv_t,
            hidden_conv_offsets=hid_t,
            local_k_offsets=lk_t,
            local_v_offsets=lv_t,
            local_indices=tuple(local_indices),
        )

    def _alloc_verify_slabs(self, device):
        vb = self._verify_batch
        if vb is None:
            return None
        kv_raw = torch.empty((vb.n_convs, vb.tokens, vb.kv_channels), dtype=torch.bfloat16, device=device)
        hid_raw = torch.empty((vb.n_convs, vb.tokens, vb.hidden), dtype=torch.bfloat16, device=device)
        lk_fp8 = (torch.empty((vb.n_local, vb.tokens, vb.kv_channels), dtype=KV_DTYPE, device=device)
                  if vb.n_local else None)
        lv_fp8 = (torch.empty((vb.n_local, vb.tokens, vb.kv_channels), dtype=KV_DTYPE, device=device)
                  if vb.n_local else None)
        return VerifyBatchSlabs(kv_raw=kv_raw, hidden_raw=hid_raw, local_k_fp8=lk_fp8, local_v_fp8=lv_fp8)

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        if self.reduce is None:
            hidden = embedded
        else:
            hidden = self.reduce(embedded if embedded.dtype == self.reduction_dtype else embedded.to(self.reduction_dtype))
            if hidden.dtype != torch.bfloat16:
                hidden = hidden.to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        shard = None
        if self.rows is not None:
            shard = self.rows.shards.metadata(m)
            state = ResidualState((), hidden.index_select(0, self.rows.shards.own_rows))
        else:
            state = ResidualState((), hidden)
        records, taps = [], []
        slabs = self._alloc_verify_slabs(hidden.device)
        for index, layer in enumerate(self.layers):
            if w.draft is not None and index in w.config.draft.taps:
                taps.append(state.partial if self.rows is None else self.rows.gather(state.partial))
            if slabs is not None:
                state, _ = layer(state, m, verify_batch=slabs.for_layer(index, self._verify_batch.local_indices[index]))
            else:
                state, record = layer(state, m, shard)
                if self.mode == "verify":
                    records.append(record)
                del record
        commit_records = slabs if slabs is not None else tuple(records)
        if not self.need_output:
            return None, None, None, commit_records
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if self.rows is not None:
            normalized = self.rows.gather(normalized)
        if w.draft is not None:
            taps.append(normalized)
        auxiliary = torch.stack(taps, dim=1) if taps else None
        if not self.sample:
            return None, None, auxiliary, commit_records
        if self.compact_logits:
            local = self.logits(normalized)
            return normalized, local, auxiliary, commit_records
        sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        if self.vocabulary_parallel:
            logits = local
        elif self.gather is None:
            logits = local[:, :t.valid_vocabulary].contiguous()
        else:
            logits = self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, :t.valid_vocabulary].contiguous()
        return sampled_hidden, logits, auxiliary, commit_records

    def commit(self, counts, records, metadata):
        if self.mode != "verify":
            raise ValueError("deferred commit is only valid in verify mode")
        vb = self._verify_batch
        if vb is not None:
            backing_bf16 = self.pool.reserved_backing.view(torch.bfloat16)
            batched_commit_inplace(
                records.kv_raw, backing_bf16, vb.kv_conv_offsets, metadata, counts,
                row_stride_elems=vb.row_stride_bf16,
            )
            batched_commit_inplace(
                records.hidden_raw, backing_bf16, vb.hidden_conv_offsets, metadata, counts,
                row_stride_elems=vb.row_stride_bf16,
            )
            if vb.n_local:
                batched_retain_kv_fp8(
                    records.local_k_fp8, records.local_v_fp8, self.pool.reserved_backing.view(KV_DTYPE),
                    vb.local_k_offsets, vb.local_v_offsets, counts, metadata,
                    ring_len=vb.ring, ring_row_stride=vb.row_bytes, retain_w=vb.retain_w,
                )
            return
        for layer, record in zip(self.layers, records, strict=True):
            layer.commit(record, counts, metadata)
