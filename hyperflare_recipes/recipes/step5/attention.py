# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated GQA over sliding continuations and selected eight-token cache regions."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.gated_compression import commit_gated
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.qk_norm_rope import PreparedQKNormRoPE
from hyperflare_recipes.components.region_selection import PreparedRegionSelection
from hyperflare_recipes.components.selected_attention import PreparedSelectedAttention
from hyperflare_recipes.components.window_attention import PreparedWindowAttention
from ignition.preparation.persistent import persistent_copy

from .compression import compress
from .model import rotary_inverse


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    projected_output: torch.Tensor
    index_query: torch.Tensor
    index_key: torch.Tensor
    index_gate: torch.Tensor
    index_weight: torch.Tensor
    selected: torch.Tensor
    selected_tokens: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, context, device, *, requests=1):
        del context, requests
        a = config.attention(0)
        heads, groups = a.local(shard)
        ih = config.sparse["sparse_indexer_num_heads"] // config.sparse["num_provider_groups"]

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        index_width = (groups * ih + 2) * 256 + groups * ih
        return cls(
            zeros(tokens, (heads + 2 * groups) * a.dimension + heads + index_width),
            zeros(tokens, heads, a.dimension), zeros(tokens, groups, a.dimension), zeros(tokens, groups, a.dimension),
            zeros(tokens, heads, a.dimension), zeros(tokens, config.hidden, dtype=torch.float32),
            zeros(tokens, config.hidden, dtype=torch.float32), zeros(tokens, config.hidden),
            zeros(tokens, groups, ih, 256, dtype=torch.float8_e4m3fn), zeros(tokens, 256), zeros(tokens, 256),
            zeros(tokens, groups, ih, dtype=torch.float32),
            zeros(tokens, groups, config.sparse["topk"], dtype=torch.int32),
            zeros(tokens, groups, (config.sparse["topk"] + 1) * 8, dtype=torch.int32),
        )

    def rows(self, tokens):
        return type(self)(*(getattr(self, field)[:tokens]
                           for field in self.__dataclass_fields__))


class PreparedAttention(torch.nn.Module):
    def __init__(self, layer, weights, config, shard, source, scratch, metadata, pool, *, mode,
                 runtime, coordinator, session, name, workspace, first_position=0, reduce_output=True):
        super().__init__()
        del shard
        self.mode = mode
        self.geometry = a = config.attention(layer)
        self.first_position = first_position
        self.retain = mode == "verify"
        projected = scratch.projected.flatten()[:source.shape[0] * weights.qkvg.shape[0]].view(
            source.shape[0], weights.qkvg.shape[0])
        self.projection = UnquantizedProjection(
            source, weights.qkvg, projected, session=session, name=name + ".qkvg"
        ).functional(session=session)
        self.heads, self.groups = scratch.query.shape[1], scratch.key.shape[1]
        self.gate_offset = (self.heads + 2 * self.groups) * a.dimension
        self.main_width = self.gate_offset + self.heads
        gate = projected[:, self.gate_offset:self.main_width]
        self.output_projection = UnquantizedProjection(
            scratch.attended.flatten(1), weights.output, scratch.projected_output,
            session=session, name=name + ".output",
        ).functional(session=session)
        self.reduction = (
            PreparedAllReduce(
                scratch.partial, scratch.output, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".reduce",
            ).functional(session=session)
            if reduce_output else None
        )
        scaling = config.text.get("rope_scaling") if a.window < 0 else None
        self.inverse = persistent_copy(rotary_inverse(a.rotary, a.theta, scaling, source.device))
        self.key, self.value = pool.cache(layer, "key"), pool.cache(layer, "value")
        self.prepare_qkv = PreparedQKNormRoPE(
            projected, weights.q_norm, weights.k_norm, self.inverse, metadata,
            scratch.query, scratch.key, value=scratch.value,
            key_cache=self.key if a.window < 0 else None,
            value_cache=self.value if a.window < 0 else None,
            epsilon=config.text["rms_norm_eps"], session=session, name=name + ".qk_norm_rope",
        ).functional(session=session)
        self.indexer = a.window < 0
        if self.indexer:
            self.index_query_shape = tuple(scratch.index_query.shape)
            self.index_weight_shape = tuple(scratch.index_weight.shape)
            self.index_inverse = persistent_copy(
                rotary_inverse(config.sparse["sparse_indexer_rope_dim"], a.theta, scaling, source.device)
            )
            self.prepare_index = PreparedQKNormRoPE(
                projected[:, self.main_width:], weights.indexer["q_norm"], weights.indexer["k_norm"],
                self.index_inverse, metadata, scratch.index_query.flatten(1, 2), scratch.index_key[:, None],
                bias=weights.indexer["k_bias"], epsilon=config.text["rms_norm_eps"],
                session=session, name=name + ".index_norm_rope",
            ).functional(session=session)
            self.summaries = pool.cache(layer, "index")
            self.pending_key, self.pending_gate = pool.cache(layer, "pending_key"), pool.cache(layer, "pending_gate")
            self.selection = PreparedRegionSelection(
                scratch.index_query, scratch.index_weight, self.summaries, metadata, scratch.selected,
                ratio=8, session=session, workspace=workspace, name=name + ".selection",
            ).functional(session=session)
            self.attention = PreparedSelectedAttention(
                scratch.query, self.key, self.value, metadata.page_table, metadata.requests,
                metadata.positions, scratch.selected_tokens, scratch.attended, output_gate=gate,
                session=session, workspace=workspace, name=name + ".attention",
            ).functional(session=session)
        else:
            self.attention = PreparedWindowAttention(
                scratch.query, scratch.key, scratch.value, self.key, self.value, metadata,
                scratch.attended, first_position=first_position, output_gate=gate,
                session=session, workspace=workspace, name=name + ".attention",
            ).functional(session=session)

    def forward(self, hidden, metadata, *, cache_only=False, proposal=None):
        a = self.geometry
        projected = self.projection(hidden)
        query, key, value = self.prepare_qkv(projected, metadata)
        if cache_only:
            if proposal is None:
                commit_gated(key.flatten(1), value.flatten(1), self.key, self.value, metadata, metadata.lengths)
            else:
                keys, values, step = proposal
                keys[:, step].copy_(key)
                values[:, step].copy_(value)
            return None, None
        gate = projected[:, self.gate_offset:self.main_width]
        index_key = index_gate = None
        if self.indexer:
            index = projected[:, self.main_width:]
            index_heads = self.index_weight_shape[1] * self.index_weight_shape[2]
            _, _, iz, iw = index.split((index_heads * 256, 256, 256, index_heads), -1)
            index_query, index_key, _ = self.prepare_index(index, metadata)
            index_query = index_query.view(self.index_query_shape)
            index_key = index_key[:, 0]
            index_gate = iz.contiguous()
            index_weight = iw.reshape(self.index_weight_shape).float() * (self.index_weight_shape[2] ** -0.5)
            compress(index_key, index_gate, self.pending_key, self.pending_gate, metadata, self.summaries)
            selected = self.selection(index_query, index_weight, metadata)
            current_region = (metadata.positions // 8).to(torch.int32)[:, None, None].expand(-1, selected.shape[1], 1)
            regions = torch.cat((selected, current_region), -1)
            offsets = torch.arange(8, dtype=torch.int32, device=regions.device)
            selected_tokens = torch.where(regions[..., None] >= 0, regions[..., None] * 8 + offsets, -1).flatten(2)
            attended = self.attention(
                query, metadata.page_table, metadata.requests, metadata.positions, selected_tokens, output_gate=gate
            )
        else:
            attended = self.attention(query, key, value, metadata, output_gate=gate, proposal=proposal)
        record = None
        if self.retain:
            record = (key, value) if a.window > 0 else (index_key, index_gate)
        elif proposal is None:
            self.commit(metadata.lengths, (key, value) if a.window > 0 else (index_key, index_gate), metadata)
        projected = self.output_projection(attended.flatten(1))
        if self.reduction is None:
            return projected, record
        return self.reduction(projected.float()).bfloat16(), record

    def commit(self, counts, record, metadata):
        if self.geometry.window > 0:
            key, value = record
            commit_gated(key.flatten(1), value.flatten(1), self.key, self.value, metadata, counts)
        else:
            key, gate = record
            commit_gated(key, gate, self.pending_key, self.pending_gate, metadata, counts)
