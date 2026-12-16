# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-H heterogeneous residual blocks and vocabulary projection."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.dflash2 import PreparedContextCapture
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.mamba_speculation import PreparedMambaReplay
from hyperflare_recipes.components.recurrent import DeltaMetadata, _commit_convolution
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.examples import declaration_tensor

from .attention import PreparedAttention
from .config import PAGE_TOKENS
from .mamba import PreparedMamba
from .moe import PreparedLatentMoE
from .pool import REPLAY_RING


@triton.jit
def _residual_add2_rmsnorm_kernel(
    Residual, AddA, AddB, Weight, Out,
    res_stride, a_stride, b_stride, out_stride,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    r = tl.load(Residual + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(AddA + row * a_stride + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(AddB + row * b_stride + cols, mask=mask, other=0.0).to(tl.float32)
    ab = (a + b).to(tl.bfloat16).to(tl.float32)
    updated = (r + ab).to(tl.bfloat16)
    tl.store(Residual + row * res_stride + cols, updated, mask=mask)
    x = updated.to(tl.float32)
    w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
    tl.store(Out + row * out_stride + cols, (x * inv * w).to(tl.bfloat16), mask=mask)


def _residual_add2_rmsnorm(residual: torch.Tensor, add_a: torch.Tensor, add_b: torch.Tensor,
                           weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = torch.empty_like(residual)
    hidden = residual.shape[1]
    block = triton.next_power_of_2(hidden)
    torch.library.wrap_triton(_residual_add2_rmsnorm_kernel)[(residual.shape[0],)](
        residual, add_a, add_b, weight, out,
        residual.stride(0), add_a.stride(0), add_b.stride(0), out.stride(0),
        HIDDEN=hidden, EPS=float(eps), BLOCK=block, num_warps=8, enable_fp_fusion=False,
    )
    return out


@triton.jit
def _split_live_counts_kernel(live_counts_ptr, live_tokens_ptr, live_seqs_ptr):
    tl.store(live_tokens_ptr, tl.load(live_counts_ptr))
    tl.store(live_seqs_ptr, tl.load(live_counts_ptr + 1))


def _split_live_counts(live_counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not live_counts.is_cuda:
        return live_counts[:1], live_counts[1:]
    live_tokens = torch.empty((1,), dtype=live_counts.dtype, device=live_counts.device)
    live_seqs = torch.empty((1,), dtype=live_counts.dtype, device=live_counts.device)
    torch.library.wrap_triton(_split_live_counts_kernel)[(1,)](
        live_counts, live_tokens, live_seqs
    )
    return live_tokens, live_seqs


def mamba_metadata(metadata, *, live_tokens=None, live_seqs=None):
    rows, device = metadata.state_rows.numel(), metadata.state_rows.device
    indices = torch.zeros((rows, metadata.max_query_tokens), dtype=torch.int64, device=device)
    indices[:, 0].copy_(metadata.state_rows)
    seqs = metadata.live_counts[1:] if live_seqs is None else live_seqs
    tokens = metadata.live_counts[:1] if live_tokens is None else live_tokens
    return DeltaMetadata(metadata.query_start_loc,
        torch.where(metadata.lengths > 0, metadata.state_rows, -1), metadata.starts == 0,
        torch.ones_like(metadata.lengths), indices,
        torch.where(metadata.starts > 0, metadata.state_rows, 0), metadata.state_rows,
        torch.full_like(metadata.state_rows, -1), torch.zeros_like(metadata.lengths),
        seqs, tokens)


@dataclass(frozen=True)
class Scratch:
    activations: torch.Tensor
    normalized: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, tokens, rows, config, device, *, shard=None, examples=None, role="nemotron.target"):
        def empty(field, shape):
            return declaration_tensor(examples, role + "." + field, shape, torch.bfloat16, device)
        world = 1 if shard is None else shard.world_size
        return cls(empty("activations", (tokens, config.hidden)), empty("normalized", (tokens, config.hidden)),
            empty("hidden", (rows, config.hidden)), empty("local_logits", (rows, config.vocabulary // world)),
            empty("logits", (rows, config.vocabulary)))

    def rows(self, tokens, rows):
        return type(self)(self.activations[:tokens], self.normalized[:tokens], self.hidden[:rows],
                          self.local_logits[:rows], self.logits[:rows])


class PreparedDecoder:
    sample: bool = True

    def __init__(self, weights, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime=None, coordinator=None, vocabulary_runtime=None, vision_state=None, scoring=None, examples=None,
                 sample=True, tree_mode=False, compact_logits=False):
        if not sample and mode != "prefill":
            raise ValueError("Nemotron-H non-sampling decoder requires prefill mode")
        self.weights, self.scratch, self.pool, self.session = weights, scratch, pool, session
        self.sample = bool(sample)
        self.tree_mode = bool(tree_mode)
        self.compact_logits = bool(compact_logits)
        self.vision_state = vision_state if mode == "prefill" else None
        config, shard, source = weights.config, getattr(weights, "shard", None), scratch.normalized
        self.attention_layer_indices = tuple(i for i, kind in enumerate(config.layers) if kind == "attention")
        self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, scratch.activations,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding")
        self.mode = mode
        self.kv_scale = persistent_copy(torch.ones(1, device=source.device, dtype=torch.float32))
        self.target_layers = () if weights.draft is None else config.draft.target_layers
        self.context_capture = (
            None
            if not self.target_layers
            else PreparedContextCapture(
                metadata,
                len(self.target_layers) * config.hidden,
                config.draft.text["sliding_window"],
                compact_prefill=(mode == "prefill"),
            )
        )
        self.auxiliary = None if self.context_capture is None else declaration_tensor(
            examples, "nemotron.target.auxiliary", self.context_capture.shape, torch.bfloat16, source.device
        )
        self.width = metadata.max_query_tokens if mode == "verify" else 1
        self.replay = None
        if weights.draft is not None:
            indices = tuple(i for i, kind in enumerate(config.layers) if kind == "mamba")
            regions = [tuple(pool.layout.region(f"layer{i}.{field}") for field in
                             ("recurrent", "replay_x", "replay_b", "replay_dt")) for i in indices]
            self.replay = PreparedMambaReplay(pool.reserved_backing, pool.layout, regions,
                persistent_copy(torch.stack([weights.layers[i]["A"] for i in indices])),
                ring_region=pool.layout.region("mamba_ring_start"), count_region=pool.layout.region("mamba_pending_count"),
                ring_length=REPLAY_RING)
            convolutions = [pool.layout.region(f"layer{i}.convolution") for i in indices]
            self.convolution_offsets = persistent_copy(torch.tensor([r.offset // 2 for r in convolutions], dtype=torch.int64, device=source.device))
            self.convolution_shape = convolutions[0].shape
        self.eps = float(config.text["layer_norm_epsilon"])
        self.attn_token_rows = (
            persistent_copy(torch.arange(metadata.positions.numel(), device=source.device))
            if any(kind == "attention" for kind in config.layers)
            else None
        )
        self.layers = []
        previous = None
        previous_returns_pair = False
        for index, w in enumerate(weights.layers):
            prefix, kind = f"{name}.layer{index}", config.layers[index]
            norm = (
                None
                if previous_returns_pair
                else PreparedRMSNorm(scratch.activations, w["norm"], source,
                    eps=config.text["layer_norm_epsilon"], residual=previous, session=session, name=prefix + ".norm")
            )
            kwargs = dict(session=session, name=prefix, workspace=workspace, shard=shard,
                runtime=runtime, coordinator=coordinator, examples=examples)
            records = pool.replay_records(index) if mode == "verify" and kind == "mamba" else None
            if kind == "mamba":
                block = PreparedMamba(w, source, pool.recurrent(index), mamba_metadata(metadata), config, mode=mode,
                    replay=self.replay, records=records,
                    verification_width=self.width, tree_mode=self.tree_mode, **kwargs)
            elif kind == "attention":
                key, value = pool.attention(index, config, shard=shard)
                key_scales, value_scales = pool.attention_scales(index, config, shard=shard)
                block = PreparedAttention(w, source, metadata, key, value, config, mode=mode,
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                    key_scale=None if key_scales is not None else self.kv_scale,
                    value_scale=None if value_scales is not None else self.kv_scale,
                    key_scales=key_scales, value_scales=value_scales,
                    tree_mode=self.tree_mode, **kwargs)
            else:
                block = PreparedLatentMoE(w, source, config, index,
                    num_valid_tokens=metadata.live_counts[:1],
                    return_pair=(runtime is None), **kwargs)
            # Every mixer returns a contiguous hidden-width matrix consumed by the following norm,
            # except TP1 unfused MoE blocks which return (routed, shared) for _residual_add2_rmsnorm.
            previous = source
            previous_returns_pair = isinstance(block, PreparedLatentMoE) and block.return_pair and not block.fuse_up_add
            self.layers.append((norm, w["norm"], block, index, kind, records))
        self.final = (
            None
            if previous_returns_pair
            else PreparedRMSNorm(scratch.activations, weights.norm, source,
                eps=config.text["layer_norm_epsilon"], residual=previous, session=session, name=name + ".norm_f")
        )
        self.final_norm_weight = weights.norm
        self.scoring = None if scoring is None else scoring.prepare(scratch.normalized, weights.head,
            vocabulary=weights.config.text["vocab_size"], session=session, coordinator=coordinator,
            name=name + ".prompt")
        self.head = (
            PreparedVocabularyProjection(scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
                runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head", activation_mode="auto", workspace=workspace)
            if self.sample
            else None
        )

    def release_outputs(self):
        self.embedding.functional(session=self.session, dynamic_inputs=True)
        self.layers = tuple((None if norm is None else norm.functional(), norm_weight, block.functional(session=self.session), index, kind, records)
                            for norm, norm_weight, block, index, kind, records in self.layers)
        self.final = None if self.final is None else self.final.functional()
        if self.head is not None:
            self.head.functional(session=self.session)
        self.scratch = None
        self.auxiliary = None

    def commit(self, counts, records, metadata, *, tree_path=None):
        if tree_path is not None:
            from .litetree import _commit_tree_convolution_kernel, compact_paged_kv_layer

            shard = getattr(self.weights, "shard", None)
            for layer_index in self.attention_layer_indices:
                key, value = self.pool.attention(layer_index, self.weights.config, shard=shard)
                compact_paged_kv_layer(key, metadata.page_table, metadata.starts, counts, tree_path, page_tokens=PAGE_TOKENS)
                compact_paged_kv_layer(value, metadata.page_table, metadata.starts, counts, tree_path, page_tokens=PAGE_TOKENS)
                key_scales, value_scales = self.pool.attention_scales(layer_index, self.weights.config, shard=shard)
                if key_scales is not None:
                    compact_paged_kv_layer(key_scales, metadata.page_table, metadata.starts, counts, tree_path, page_tokens=PAGE_TOKENS)
                    compact_paged_kv_layer(value_scales, metadata.page_table, metadata.starts, counts, tree_path, page_tokens=PAGE_TOKENS)
            if self.replay is not None:
                self.replay.compact_tree(counts, tree_path, metadata.state_rows, metadata.lengths, width=self.width)
                ring_start, pending_count = records["mamba_ring"]
                self.replay.commit(counts, metadata.state_rows, metadata.lengths, ring_start, pending_count,
                                   width=self.width)
            channels, columns = self.convolution_shape
            torch.library.wrap_triton(_commit_tree_convolution_kernel)[
                (self.convolution_offsets.numel(), counts.numel(), triton.cdiv(channels, 128))](
                self.pool.backing.view(torch.bfloat16), self.convolution_offsets, metadata.state_rows, counts, tree_path,
                self.pool.layout.row_bytes // 2, channels, columns, self.width, 128)
            return
        if self.replay is not None:
            ring_start, pending_count = records["mamba_ring"]
            self.replay.commit(counts, metadata.state_rows, metadata.lengths, ring_start, pending_count,
                               width=self.width)
        channels, columns = self.convolution_shape
        torch.library.wrap_triton(_commit_convolution)[
            (self.convolution_offsets.numel(), counts.numel(), triton.cdiv(channels, 128))](
            self.pool.backing.view(torch.bfloat16), self.convolution_offsets, metadata.state_rows, counts,
            self.pool.layout.row_bytes // 2, channels, columns, 128)

    def __call__(self, metadata, *, tree_parent=None, tree_mask=None):
        m = metadata
        replay_state = None
        records = {}
        live_tokens, live_seqs = _split_live_counts(m.live_counts)
        recurrent_metadata = mamba_metadata(m, live_tokens=live_tokens, live_seqs=live_seqs)
        if self.replay is not None:
            replay_state = self.replay.prepare(m.state_rows, m.lengths, width=self.width)
            records["mamba_ring"] = replay_state
        residual, output = self.embedding(token_ids=m.token_ids, num_rows=live_tokens), None
        aux_state = self.context_capture.begin(m) if self.context_capture is not None else None
        if self.vision_state is not None:
            self.vision_state.inject(m, residual)
        attn_slots = attn_lengths = None
        if self.attn_token_rows is not None:
            positions = m.positions
            columns = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            pages = m.token_page_table[self.attn_token_rows, columns]
            attn_slots = torch.where((positions >= 0) & (pages >= 0),
                pages.long() * PAGE_TOKENS + positions.remainder(PAGE_TOKENS), -1)
            attn_lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
        for index, (norm, norm_weight, block, layer_index, kind, layer_records) in enumerate(self.layers):
            if isinstance(output, tuple):
                normalized = _residual_add2_rmsnorm(residual, output[0], output[1], norm_weight, self.eps)
            else:
                normalized = norm(residual, output)
            if index - 1 in self.target_layers:
                offset = self.target_layers.index(index - 1) * residual.shape[1]
                aux_state = self.context_capture(aux_state, residual, offset)
            if kind == "mamba":
                state = self.pool.recurrent(layer_index)
                recurrent_records = None if layer_records is None else layer_records
                output = block(normalized, recurrent_metadata, state, records=recurrent_records,
                               replay_state=replay_state, tree_parent=tree_parent, tree_mask=tree_mask)
            elif kind == "attention":
                shard = getattr(self.weights, "shard", None)
                key, value = self.pool.attention(layer_index, self.weights.config, shard=shard)
                key_scales, value_scales = self.pool.attention_scales(layer_index, self.weights.config, shard=shard)
                output = block(normalized, m, key, value, key_scales=key_scales, value_scales=value_scales,
                               slots=attn_slots, lengths=attn_lengths, tree_mask=tree_mask)
            else:
                output = block(normalized, m, live_tokens=live_tokens)
        if isinstance(output, tuple):
            normalized = _residual_add2_rmsnorm(residual, output[0], output[1], self.final_norm_weight, self.eps)
        else:
            normalized = self.final(residual, output)
        if len(self.layers) - 1 in self.target_layers:
            offset = self.target_layers.index(len(self.layers) - 1) * residual.shape[1]
            aux_state = self.context_capture(aux_state, residual, offset)
        auxiliary = None if aux_state is None else aux_state[0]
        if self.scoring is not None:
            self.scoring(normalized)
        if not self.sample:
            return None, None, auxiliary, records
        hidden = normalized if self.compact_logits else normalized[m.sample_indices]
        logits = self.head(hidden)
        return hidden, logits, auxiliary, records
