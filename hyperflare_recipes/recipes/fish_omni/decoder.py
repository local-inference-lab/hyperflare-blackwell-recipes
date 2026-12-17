# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FishOmni heterogeneous GDN + GQA + NVFP4-MoE decoder and vocabulary projection."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.gated_delta import GDNScratch, PreparedGDN
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from .attention import PreparedFishAttention
from .config import FishOmniConfig, PAGE_TOKENS
from .moe import PreparedFishMoE
from .weights import FishOmniWeights, GDNLayerWeights


@triton.jit
def _zero_centered_rmsnorm_kernel(
    Residual, Delta, Weight, Out,
    res_stride, del_stride, out_stride,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr, HAS_DELTA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    r = tl.load(Residual + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_DELTA:
        d = tl.load(Delta + row * del_stride + cols, mask=mask, other=0.0).to(tl.float32)
        updated = (r + d).to(tl.bfloat16)
        tl.store(Residual + row * res_stride + cols, updated, mask=mask)
        x = updated.to(tl.float32)
    else:
        x = r
    w = tl.load(Weight + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
    tl.store(Out + row * out_stride + cols, (x * inv * (1.0 + w)).to(tl.bfloat16), mask=mask)


def _zero_centered_rmsnorm(residual: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor,
                           out: torch.Tensor, eps: float) -> torch.Tensor:
    hidden = residual.shape[1]
    block = triton.next_power_of_2(hidden)
    dummy = residual if delta is None else delta
    torch.library.wrap_triton(_zero_centered_rmsnorm_kernel)[(residual.shape[0],)](
        residual, dummy, weight, out,
        residual.stride(0), dummy.stride(0), out.stride(0),
        HIDDEN=hidden, EPS=float(eps), BLOCK=block, HAS_DELTA=(delta is not None),
        num_warps=8, enable_fp_fusion=False,
    )
    return out


def _gdn_module_adapter(w: GDNLayerWeights, config: FishOmniConfig, shard) -> SimpleNamespace:
    k_heads = config.local_gdn_k_heads(shard)
    v_heads = config.local_gdn_v_heads(shard)
    conv_dim = config.local_gdn_conv_dim(shard)
    return SimpleNamespace(
        num_k_heads=k_heads,
        num_v_heads=v_heads,
        head_k_dim=int(config.text["linear_key_head_dim"]),
        head_v_dim=int(config.text["linear_value_head_dim"]),
        conv_dim=conv_dim,
        conv_kernel_size=int(config.text["linear_conv_kernel_dim"]),
        activation="silu",
        hidden_size=config.hidden,
        conv1d=SimpleNamespace(weight=w.conv1d_weight, bias=None),
        A_log=w.A_log,
        dt_bias=w.dt_bias,
        norm=SimpleNamespace(weight=w.norm_weight, variance_epsilon=config.rms_norm_eps, activation="silu"),
    )


def _gdn_metadata(metadata) -> DeltaMetadata:
    rows, device = metadata.state_rows.numel(), metadata.state_rows.device
    indices = torch.zeros((rows, metadata.max_query_tokens), dtype=torch.int64, device=device)
    indices[:, 0].copy_(metadata.state_rows)
    return DeltaMetadata(
        metadata.query_start_loc,
        torch.where(metadata.lengths > 0, metadata.state_rows, -1),
        metadata.starts == 0,
        torch.ones_like(metadata.lengths),
        indices,
        torch.where(metadata.starts > 0, metadata.state_rows, 0),
        metadata.state_rows,
        torch.full_like(metadata.state_rows, -1),
        torch.zeros_like(metadata.lengths),
        metadata.live_counts[1:],
        metadata.live_counts[:1],
    )


@dataclass(frozen=True)
class Scratch:
    activations: torch.Tensor
    normalized: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    gdn: GDNScratch

    @classmethod
    def allocate(cls, config: FishOmniConfig, shard, tokens: int, rows: int, device, *, buffers=None):
        world = 1 if shard is None else shard.world_size
        local_vocab = config.vocab_size // world
        gdn = GDNScratch.allocate(
            tokens, device,
            world_size=world,
            hidden_size=config.hidden,
            key_heads=int(config.text["linear_num_key_heads"]),
            value_heads=int(config.text["linear_num_value_heads"]),
            buffers=buffers,
        )
        return cls(
            activations=torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device),
            normalized=torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device),
            hidden=torch.zeros((rows, config.hidden), dtype=torch.bfloat16, device=device),
            local_logits=torch.zeros((rows, local_vocab), dtype=torch.bfloat16, device=device),
            logits=torch.zeros((rows, config.vocab_size), dtype=torch.bfloat16, device=device),
            gdn=gdn,
        )

    def rows(self, tokens: int, rows: int) -> "Scratch":
        return Scratch(
            self.activations[:tokens], self.normalized[:tokens], self.hidden[:rows],
            self.local_logits[:rows], self.logits[:rows], self.gdn.rows(tokens),
        )


class PreparedDecoder:
    sample: bool = True

    def __init__(self, weights: FishOmniWeights, scratch: Scratch, metadata, pool, *,
                 mode: str, session, name: str, workspace, shard=None,
                 runtime=None, vocabulary_runtime=None, coordinator=None,
                 audio_state=None, buffers=None):
        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.session = session
        self.mode = mode
        self.shard = shard
        self.audio_state = audio_state if mode == "prefill" else None
        config = weights.config
        source = scratch.normalized
        self.eps = config.rms_norm_eps
        self.kv_scale = persistent_copy(torch.ones(1, device=source.device, dtype=torch.float32))
        self.attn_token_rows = persistent_copy(torch.arange(metadata.positions.numel(), device=source.device))

        self.embed_reduce = None if runtime is None else PreparedAllReduce(
            scratch.activations, scratch.activations,
            runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.embed_reduce",
        )

        self.layers = []
        gdn_meta = self._gdn_meta = _gdn_metadata(metadata)
        for index, (kind, attn_w, moe_w) in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            if kind == "linear_attention":
                mod = _gdn_module_adapter(attn_w, config, shard)
                projs = {
                    "in_proj_qkvz": attn_w.in_proj_qkvz,
                    "in_proj_ba": attn_w.in_proj_ba,
                    "out_proj": attn_w.out_proj,
                }
                mixer = PreparedGDN(
                    mod, projs, source, scratch.gdn, pool.gdn(index), gdn_meta,
                    mode=mode, session=session, name=f"{prefix}.gdn",
                    workspace=workspace, projection_workspace=workspace,
                )
                mixer_reduce = None if runtime is None else PreparedAllReduce(
                    scratch.gdn.output, scratch.gdn.output,
                    runtime=runtime, coordinator=coordinator, session=session, name=f"{prefix}.gdn_reduce",
                )
            else:
                key, value = pool.attention(index, config, shard=shard)
                key_scales, value_scales = pool.attention_scales(index, config, shard=shard)
                mixer = PreparedFishAttention(
                    attn_w, source, metadata, key, value, config, mode=mode,
                    session=session, name=f"{prefix}.qsa", workspace=workspace,
                    shard=shard, runtime=runtime, coordinator=coordinator,
                    key_scale=None if key_scales is not None else self.kv_scale,
                    value_scale=None if value_scales is not None else self.kv_scale,
                    key_scales=key_scales, value_scales=value_scales,
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                )
                mixer_reduce = None

            moe = PreparedFishMoE(
                moe_w, source, config, mode=mode, session=session, name=f"{prefix}.moe",
                workspace=workspace, num_valid_tokens=metadata.live_counts[:1],
                shard=shard, runtime=runtime, coordinator=coordinator,
            )
            self.layers.append((index, kind, attn_w.input_layernorm, attn_w.post_attention_layernorm, mixer, mixer_reduce, moe))

        self.head = PreparedVocabularyProjection(
            scratch.hidden, weights.lm_head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            name=f"{name}.head", activation_mode="auto", workspace=workspace,
        )

    def _embed_sharded(self, token_ids: torch.Tensor) -> torch.Tensor:
        w = self.weights.embed_tokens
        v0 = self.weights.embed_row_offset
        local_n = w.shape[0]
        local_ids = token_ids.long() - v0
        in_range = (local_ids >= 0) & (local_ids < local_n)
        safe_ids = torch.where(in_range, local_ids, 0)
        out = w[safe_ids]
        out = torch.where(in_range.unsqueeze(-1), out, torch.zeros_like(out))
        self.scratch.activations.copy_(out)
        if self.embed_reduce is not None:
            self.embed_reduce(self.scratch.activations)
        return self.scratch.activations

    def __call__(self, metadata):
        m = metadata
        residual = self._embed_sharded(m.token_ids)
        if self.audio_state is not None:
            self.audio_state.inject(m, residual)

        positions = m.positions
        columns = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
        pages = m.token_page_table[self.attn_token_rows, columns]
        attn_slots = torch.where((positions >= 0) & (pages >= 0),
                                 pages.long() * PAGE_TOKENS + positions.remainder(PAGE_TOKENS), -1)
        attn_lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
        gm = self._gdn_meta
        gm.query_start_loc.copy_(m.query_start_loc)
        gm.convolution_slots.copy_(torch.where(m.lengths > 0, m.state_rows, -1))
        gm.fresh.copy_(m.starts == 0)
        gm.state_indices[:, 0].copy_(m.state_rows)
        gm.initial_state_indices.copy_(torch.where(m.starts > 0, m.state_rows, 0))
        gm.final_state_indices.copy_(m.state_rows)
        gm.num_seqs.copy_(m.live_counts[1:])
        gm.num_tokens.copy_(m.live_counts[:1])

        delta = None
        for index, kind, in_ln, post_ln, mixer, mixer_reduce, moe in self.layers:
            normed = _zero_centered_rmsnorm(residual, delta, in_ln, self.scratch.normalized, self.eps)
            if kind == "linear_attention":
                out = mixer(normed)
                if mixer_reduce is not None:
                    out = mixer_reduce(out)
            else:
                key, value = self.pool.attention(index, self.weights.config, shard=self.shard)
                out = mixer(normed, m, key, value, slots=attn_slots, lengths=attn_lengths)
            normed = _zero_centered_rmsnorm(residual, out, post_ln, self.scratch.normalized, self.eps)
            delta = moe(normed)

        normed = _zero_centered_rmsnorm(residual, delta, self.weights.norm_weight, self.scratch.normalized, self.eps)
        # Gather last-token hidden states for active rows
        last_indices = (m.query_start_loc[1:] - 1).clamp(0, normed.shape[0] - 1).long()
        self.scratch.hidden.copy_(normed[last_indices])
        logits = self.head(self.scratch.hidden)
        return self.scratch.hidden, logits, None, None

    def release_outputs(self) -> None:
        pass
