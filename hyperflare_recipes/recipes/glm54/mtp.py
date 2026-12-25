# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 MTP layer-78 drafter, IndexShare reuse across draft steps, and cache absorption."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .contract import PAGE_RECORDS, VOCABULARY
from .indexer import IndexMetadata
from .mla import HIDDEN_SIZE, MLAScratch, PreparedGlm54MLA, _output_width, _projection_activation_mode
from .model import Glm54Attention, Glm54Config, Glm54MoE, Glm54TextConfig
from .moe import SUPPORTED_WORLD_SIZES, MoeScratch, PreparedGlm54Moe
from .parallel import local_attention_heads
from .state import MLAState

JOINED_WIDTH = 2 * HIDDEN_SIZE
VOCAB_SIZE = VOCABULARY
DEFAULT_RMS_NORM_EPS = 1e-5


def _resolve_text_config(weights) -> Glm54TextConfig:
    config = getattr(weights, "config", None)
    if config is None and getattr(weights, "tree", None) is not None:
        config = weights.tree.config
    if isinstance(config, Glm54Config):
        return config.text_config
    if isinstance(config, Glm54TextConfig):
        return config
    raise TypeError("GLM-5.4 MTP weights must expose a Glm54Config or Glm54TextConfig")


def _validate_page_tokens(page_tokens: int) -> int:
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % PAGE_RECORDS != 0:
        raise ValueError(f"GLM-5.4 MTP page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}")
    return page_tokens


@dataclass(frozen=True)
class MTPScratch:
    """Caller-owned intermediates for GLM-5.4 MTP drafting and cache absorption."""

    embedded: torch.Tensor
    joined: torch.Tensor
    residual: torch.Tensor
    normalized: torch.Tensor
    attention_output: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    attention: MLAScratch
    moe: MoeScratch | None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        world_size: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        moe: bool = True,
        empty: bool = False,
    ) -> MTPScratch:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"GLM-5.4 MTP requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size!r}")
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 MTP scratch requires positive token capacity, got {tokens!r}")
        _validate_page_tokens(page_tokens)
        alloc = torch.empty if empty else torch.zeros

        def buf(width: int) -> torch.Tensor:
            return alloc((tokens, width), dtype=torch.bfloat16, device=device)

        return cls(
            embedded=buf(HIDDEN_SIZE),
            joined=buf(JOINED_WIDTH),
            residual=buf(HIDDEN_SIZE),
            normalized=buf(HIDDEN_SIZE),
            attention_output=buf(HIDDEN_SIZE),
            mlp_output=buf(HIDDEN_SIZE),
            hidden=buf(HIDDEN_SIZE),
            attention=MLAScratch.allocate(
                tokens,
                local_attention_heads(world_size),
                blocks,
                mode,
                device,
                page_tokens=page_tokens,
                has_indexer=True,
                has_swa=False,
                empty=empty,
            ),
            moe=MoeScratch.allocate(tokens, world_size, device) if moe else None,
        )

    @classmethod
    def absorbing(cls, decoder) -> MTPScratch:
        """Build absorption scratch views over idle decoder prefill buffers.

        Target-feedback absorption runs after the target decoder finishes, when
        the decoder's activation buffers are no longer live. Absorption requires
        neither MoE nor vocabulary scratch. Because GLM-5.4 decoder scratch
        holds a single-lane ``[tokens, 6144]`` residual buffer, ``joined``
        allocates a dedicated ``[tokens, 12288]`` declaration buffer that is
        released when ``functional()`` runs.
        """
        tokens = int(decoder.embedding.shape[0])
        joined = torch.zeros(
            (tokens, JOINED_WIDTH),
            dtype=decoder.embedding.dtype,
            device=decoder.embedding.device,
        )
        return cls(
            embedded=decoder.embedding,
            joined=joined,
            residual=decoder.attention_output,
            normalized=decoder.mlp_output,
            attention_output=decoder.attention_output,
            mlp_output=decoder.mlp_output,
            hidden=decoder.embedding,
            attention=decoder.mla,
            moe=None,
        )

    def rows(self, tokens: int, mode: str) -> MTPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.hidden.shape[0]:
            raise ValueError("GLM-5.4 MTP rows exceed scratch capacity")
        return MTPScratch(
            embedded=self.embedded[:tokens],
            joined=self.joined[:tokens],
            residual=self.residual[:tokens],
            normalized=self.normalized[:tokens],
            attention_output=self.attention_output[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:tokens],
            attention=self.attention.rows(tokens, mode),
            moe=None if self.moe is None else self.moe.rows(tokens),
        )


@dataclass(init=False)
class DraftMetadata:
    """Packed token IDs, previous hidden states, MRoPE coordinates, and draft cache slots."""

    indexed: IndexMetadata
    token_ids: torch.Tensor
    hidden: torch.Tensor
    indices: torch.Tensor
    output_indices: torch.Tensor
    num_tokens: torch.Tensor
    page_tokens: int

    def __init__(
        self,
        tokens: int,
        rows: int,
        blocks: int,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        hidden: torch.Tensor | None = None,
    ) -> None:
        _validate_page_tokens(page_tokens)
        self.page_tokens = page_tokens
        self.indexed = IndexMetadata.allocate(tokens, rows, blocks, device, swa_blocks=1)
        self.token_ids = torch.zeros(tokens, dtype=torch.int64, device=device)
        if hidden is None:
            hidden = torch.zeros((tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        if (
            hidden.shape != (tokens, HIDDEN_SIZE)
            or hidden.dtype != torch.bfloat16
            or hidden.device != self.token_ids.device
            or not hidden.is_contiguous()
        ):
            raise ValueError(
                f"GLM-5.4 draft hidden storage must be contiguous BF16 [{tokens}, {HIDDEN_SIZE}] on {device}"
            )
        self.hidden = hidden
        self.indices = torch.arange(tokens, dtype=torch.int64, device=device)
        self.output_indices = torch.zeros(rows, dtype=torch.int64, device=device)
        self.num_tokens = torch.zeros(1, dtype=torch.int32, device=device)

    @classmethod
    def pack(
        cls,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        starts: torch.Tensor,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        tables: torch.Tensor,
        *,
        capacity: int,
        state_rows: torch.Tensor,
        page_tokens: int = PAGE_RECORDS,
        mrope_delta: torch.Tensor | None = None,
        mrope_positions: torch.Tensor | None = None,
    ) -> DraftMetadata:
        metadata = cls(
            int(lengths.numel()) * capacity,
            int(lengths.numel()),
            int(tables.shape[1]),
            tokens.device,
            page_tokens=page_tokens,
        )
        metadata.set(
            slots,
            lengths,
            starts,
            tokens,
            hidden,
            tables,
            capacity=capacity,
            state_rows=state_rows,
            mrope_delta=mrope_delta,
            mrope_positions=mrope_positions,
        )
        return metadata

    def set(
        self,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        starts: torch.Tensor,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        tables: torch.Tensor,
        *,
        capacity: int,
        state_rows: torch.Tensor,
        mrope_delta: torch.Tensor | None = None,
        mrope_positions: torch.Tensor | None = None,
    ) -> None:
        """Populate packed draft tokens, hidden states, positions, MRoPE coordinates, and cache slots."""
        m = self.indexed
        requests = int(lengths.numel())
        total_rows = int(self.indices.numel())
        blocks = int(tables.shape[1])
        if (
            total_rows != requests * capacity
            or m.block_table.shape != (requests, blocks)
            or tokens.numel() != total_rows
            or hidden.numel() != total_rows * HIDDEN_SIZE
        ):
            raise ValueError("GLM-5.4 draft metadata requires [requests, capacity] tokens, hidden states, and tables")

        lengths_i64 = lengths.to(torch.int64)
        ends = lengths_i64.cumsum(0)
        begins = ends - lengths_i64
        self.output_indices.copy_((ends - 1).clamp(0, total_rows - 1))
        row = (self.indices[:, None] >= ends[None]).sum(1).clamp_max(requests - 1)
        local = self.indices - begins[row]
        active = (self.indices < ends[-1]) & (lengths_i64[row] > 0)
        source = (row * capacity + local).clamp(0, total_rows - 1)

        self.token_ids.copy_(tokens.reshape(-1)[source])
        self.hidden.copy_(hidden.reshape(-1, HIDDEN_SIZE)[source])
        self.hidden.masked_fill_(~active[:, None], 0)

        live_total = ends[-1:].to(torch.int32)
        self.num_tokens.copy_(live_total)
        m.num_tokens.copy_(live_total)
        m.num_seqs.copy_((lengths_i64 > 0).sum().reshape(1).to(torch.int32))
        m.query_start_loc[0].zero_()
        m.query_start_loc[1:].copy_(ends.to(torch.int32))

        safe_slots = slots.to(torch.int64).clamp(0, tables.shape[0] - 1)
        state_col = state_rows[safe_slots, 0] if state_rows.ndim == 2 else state_rows[safe_slots]
        m.state_slots.copy_(torch.where(lengths_i64 > 0, state_col, -1))
        m.requests.copy_(torch.where(active, row, 0).to(torch.int32))

        position = starts.to(torch.int64)[row] + local
        resolved_pos = torch.where(active, position, -1)
        m.positions.copy_(resolved_pos)
        if mrope_positions is not None:
            if mrope_positions.shape != (3, total_rows):
                raise ValueError(
                    f"mrope_positions must have shape (3, {total_rows}), got {tuple(mrope_positions.shape)}"
                )
            m.mrope_positions.copy_(torch.where(active[None, :], mrope_positions.to(torch.int64), -1))
        else:
            if mrope_delta is None:
                mrope_1d = resolved_pos
            else:
                delta_row = mrope_delta.reshape(-1).to(torch.int64)[row]
                mrope_1d = torch.where(active, position + delta_row, -1)
            m.mrope_positions.copy_(mrope_1d.unsqueeze(0).expand(3, -1))

        m.block_table.copy_(tables[safe_slots])
        col = (position // self.page_tokens).clamp(0, blocks - 1)
        page = m.block_table[row, col].to(torch.int64)
        live = active & (position >= 0) & (page >= 0)
        m.token_slots.copy_(torch.where(live, page * self.page_tokens + (position % self.page_tokens), -1))


def _draft_inputs(
    embedded: torch.Tensor,
    prev_hidden: torch.Tensor,
    positions: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    mask_position_zero: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize token embeddings and previous hidden states and concatenate into [tokens, 12288]."""
    if mask_position_zero:
        embedded = embedded.masked_fill((positions == 0)[:, None], 0)
    if out is None:
        enorm_out = torch.empty_like(embedded)
        hnorm_out = torch.empty_like(prev_hidden)
        rms_norm(embedded, enorm_weight, enorm_out, eps, round_before_weight=True)
        rms_norm(prev_hidden, hnorm_weight, hnorm_out, eps, round_before_weight=True)
        return torch.cat((enorm_out, hnorm_out), dim=-1)
    rms_norm(embedded, enorm_weight, out[:, :HIDDEN_SIZE], eps, round_before_weight=True)
    rms_norm(prev_hidden, hnorm_weight, out[:, HIDDEN_SIZE:], eps, round_before_weight=True)
    return out


class PreparedGlm54MTP:
    """GLM-5.4 MTP layer-78 predictor and target-feedback cache absorber.

    Executes the standard pre-norm MTP layer-78 dataflow:
      1. Token embedding lookup (GPU ``PreparedEmbedding`` or mapped-host
         ``HostRowGather``), optional position-zero embedding masking,
         independent RMSNorm via ``enorm`` and ``hnorm``, concatenation into
         ``[tokens, 12288]``, and ``eh_proj`` into ``[tokens, 6144]``.
      2. Pre-norm single-bank full-indexer ``PreparedGlm54MLA`` with optional
         ``reuse_topk=(topk_indices, selected_lengths)`` for multi-step
         ``index_share_for_mtp_iteration=True`` drafting, followed by
         tensor-parallel all-reduce and residual addition.
      3. Pre-norm ``PreparedGlm54Moe`` (supporting NVFP4 W4A16+CSF and BF16
         routed experts), followed by tensor-parallel all-reduce, residual
         addition, and ``shared_head.norm``.
      4. Vocabulary projection through ``draft_head`` (NVFP4/MXFP8) or the
         target ``lm_head``, honoring 64-row-aligned padded TP8 shards.

    Target-feedback absorption via ``absorb(...)`` (or ``cache_only=True``)
    writes accepted token KV latents (with 3D MRoPE) and unpooled FP8 index
    keys into layer 78's draft cache without running attention, MoE, or
    vocabulary projections.
    """

    def __init__(
        self,
        weights,
        state: MLAState,
        metadata: DraftMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        cache_only: bool = False,
        max_cache_pages: int | None = None,
        page_tokens: int = PAGE_RECORDS,
        scratch: MTPScratch | None = None,
        vocabulary_parallel: bool = False,
        position_axes: int = 3,
        inv_freq: torch.Tensor | None = None,
        mask_position_zero: bool = True,
        embedding_runtime=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MTP mode must be 'decode' or 'prefill', got {mode!r}")
        if weights.mtp is None:
            raise ValueError("GLM-5.4 MTP requires weights.mtp to be loaded")
        _validate_page_tokens(page_tokens)

        text_config = _resolve_text_config(weights)
        if text_config.hidden_size != HIDDEN_SIZE or text_config.vocab_size != VOCAB_SIZE:
            raise ValueError(
                f"GLM-5.4 MTP requires hidden_size={HIDDEN_SIZE} and vocab_size={VOCAB_SIZE}, "
                f"got ({text_config.hidden_size}, {text_config.vocab_size})"
            )
        world_size = int(weights.shard.world_size)
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"GLM-5.4 MTP requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size!r}")

        with torch.device("meta"):
            attention_module = Glm54Attention(
                text_config,
                text_config.num_hidden_layers,
                full_indexer=True,
            ).eval()
            moe_module = Glm54MoE(text_config).eval()

        self.metadata: DraftMetadata | None = metadata
        self.weights = weights.mtp
        self.cache_only = bool(cache_only)
        self.mode = mode
        self.eps = float(text_config.rms_norm_eps)
        self.index_share_for_mtp_iteration = bool(text_config.index_share_for_mtp_iteration)
        self.mask_position_zero = bool(mask_position_zero)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self._functional = False

        rows = int(metadata.token_ids.numel())
        device = metadata.hidden.device
        blocks = int(metadata.indexed.block_table.shape[1])

        tensors = weights.mtp.tensors
        for norm_key in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm"):
            norm_weight = tensors.get(norm_key)
            if norm_weight is not None:
                record_numeric_tensor(norm_weight)
        self.enorm_weight: torch.Tensor = tensors["enorm"]
        self.hnorm_weight: torch.Tensor = tensors["hnorm"]
        self.input_layernorm_weight: torch.Tensor = tensors["input_layernorm"]
        self.post_attention_layernorm_weight: torch.Tensor | None = tensors.get("post_attention_layernorm")
        self.shared_head_norm_weight: torch.Tensor | None = tensors.get("shared_head.norm")

        if scratch is None:
            scratch = MTPScratch.allocate(
                rows,
                world_size,
                blocks,
                mode,
                device,
                page_tokens=page_tokens,
                moe=not cache_only,
            )
        self.scratch: MTPScratch | None = scratch
        self.embedded: torch.Tensor | None = scratch.embedded
        self.joined: torch.Tensor | None = scratch.joined
        self.residual: torch.Tensor | None = scratch.residual
        self.normalized: torch.Tensor | None = scratch.normalized
        self.attention_output: torch.Tensor | None = scratch.attention_output
        self.mlp_output: torch.Tensor | None = scratch.mlp_output
        self.hidden: torch.Tensor | None = scratch.hidden

        if getattr(weights, "host_embedding", False):
            self.host_embedding = weights.embedding_gather(rows=rows)
            self.embedding = None
        elif getattr(weights, "embedding_sharded", False):
            if embedding_runtime is None and weights.shard.world_size > 1:
                raise ValueError("column-sharded GLM-5.4 MTP embedding requires embedding_runtime")
            self.host_embedding = None
            local_embed_width = int(weights.embedding.shape[1])
            gathered_embed_width = local_embed_width * weights.shard.world_size
            local_embed_ex = torch.empty(
                (rows, local_embed_width), dtype=scratch.embedded.dtype, device=device
            )
            gathered_embed_ex = (
                scratch.embedded
                if gathered_embed_width == HIDDEN_SIZE
                else torch.empty((rows, gathered_embed_width), dtype=scratch.embedded.dtype, device=device)
            )
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                local_embed_ex,
                gathered_embed_ex,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.embedding",
                num_rows=metadata.num_tokens,
            )
        else:
            self.host_embedding = None
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedded,
                num_rows=metadata.num_tokens,
                session=session,
                name=f"{name}.embedding",
            )

        eh_proj = tensors["eh_proj"]
        self.projection = prepare_projection(
            scratch.joined,
            eh_proj,
            scratch.residual,
            session=session,
            name=f"{name}.eh_proj",
            activation_mode=_projection_activation_mode(eh_proj),
            workspace=workspace,
        )

        self.attention = PreparedGlm54MLA(
            attention_module,
            weights.mtp.attention,
            scratch.normalized,
            scratch.attention,
            state,
            metadata.indexed,
            mode=mode,
            session=session,
            name=f"{name}.mla",
            workspace=workspace,
            page_tokens=page_tokens,
            max_cache_pages=max_cache_pages,
            dual_bank=False,
            cache_only=cache_only,
            position_axes=position_axes,
            inv_freq=inv_freq,
        )

        self.fused_attention_reduce = False
        self.fused_mlp_reduce = False
        self.attention_reduce = None
        self.moe: PreparedGlm54Moe | None = None
        self.mlp_reduce = None
        self.local_logits: torch.Tensor | None = None
        self.logits: torch.Tensor | None = None
        self.head: PreparedVocabularyProjection | None = None

        if cache_only:
            return

        if self.post_attention_layernorm_weight is None or self.shared_head_norm_weight is None:
            raise ValueError("GLM-5.4 MTP drafting requires post_attention_layernorm and shared_head.norm weights")
        if scratch.moe is None:
            raise ValueError("GLM-5.4 MTP drafting requires scratch.moe to be allocated")

        self.fused_attention_reduce = PreparedAllReduceRMSNorm.fits(runtime, scratch.attention.output)
        if self.fused_attention_reduce:
            self.attention_reduce = PreparedAllReduceRMSNorm(
                scratch.attention.output,
                scratch.residual,
                self.post_attention_layernorm_weight,
                scratch.normalized,
                eps=self.eps,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce_norm",
            )
        else:
            self.attention_reduce = PreparedAllReduce(
                scratch.attention.output,
                scratch.attention_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.attention_reduce",
            )

        self.moe = PreparedGlm54Moe(
            moe_module,
            scratch.normalized,
            weights.mtp.mlp,
            scratch.moe,
            session=session,
            name=f"{name}.moe",
            workspace=workspace,
            prefill=mode == "prefill",
            world_size=world_size,
            num_valid_tokens=metadata.num_tokens,
        )

        self.fused_mlp_reduce = PreparedAllReduceRMSNorm.fits(runtime, scratch.moe.routed)
        if self.fused_mlp_reduce:
            self.mlp_reduce = PreparedAllReduceRMSNorm(
                scratch.moe.routed,
                scratch.residual,
                self.shared_head_norm_weight,
                scratch.hidden,
                eps=self.eps,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp_reduce_norm",
                input_addend=scratch.moe.shared.output,
            )
        else:
            self.mlp_reduce = PreparedAllReduce(
                scratch.moe.routed,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp_reduce",
                has_addend=True,
            )
        if hasattr(self.moe, "set_schedule_combine_output"):
            self.moe.set_schedule_combine_output(
                session,
                combine_output=not (
                    self.fused_mlp_reduce or getattr(self.mlp_reduce, "fused_addend", False)
                ),
            )

        head = weights.mtp.draft_head if weights.mtp.draft_head is not None else weights.head
        local_vocab = _output_width(head)
        self.local_logits = torch.zeros((rows, local_vocab), dtype=torch.bfloat16, device=device)
        self.logits = (
            self.local_logits
            if vocabulary_parallel
            else torch.zeros((rows, VOCAB_SIZE), dtype=torch.bfloat16, device=device)
        )
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            head,
            self.local_logits,
            self.logits,
            gather=not vocabulary_parallel,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.lm_head",
            activation_mode=_projection_activation_mode(head),
            workspace=workspace,
        )

    def rebind_cache(self, cache: torch.Tensor) -> None:
        """Rebind layer-78 draft latent cache storage before CUDA graph capture."""
        self.attention.rebind_cache(cache)

    def rebind_pages(self) -> None:
        """Rebind layer-78 latent and index caches after a KV pool resize."""
        self.attention.rebind_pages()

    def functional(self, *, session) -> PreparedGlm54MTP:
        """Release declaration scratch so forward invocations allocate intermediates locally."""
        if self._functional:
            return self
        if self.embedding is not None:
            self.embedding.functional(session=session, dynamic_inputs=True)
        self.projection.functional(session=session)
        self.attention.functional(session=session)
        if not self.cache_only:
            assert self.attention_reduce is not None and self.moe is not None
            assert self.mlp_reduce is not None and self.head is not None
            self.attention_reduce.functional(session=session)
            self.moe.functional(session=session)
            self.mlp_reduce.functional(session=session)
            self.head.functional(session=session)
            self.local_logits = None
            self.logits = None
        self.metadata = None
        self.scratch = None
        self.embedded = None
        self.joined = None
        self.residual = None
        self.normalized = None
        self.attention_output = None
        self.mlp_output = None
        self.hidden = None
        self._functional = True
        return self

    def _embed_and_project(self, metadata: DraftMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """Run embedding lookup, enorm/hnorm concatenation, eh_proj, and input_layernorm."""
        if self._functional:
            if self.host_embedding is not None:
                embedded = self.host_embedding(metadata.token_ids, metadata.num_tokens)
            else:
                assert self.embedding is not None
                embedded = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.num_tokens)
                if embedded.shape[-1] != HIDDEN_SIZE:
                    embedded = embedded[:, :HIDDEN_SIZE].contiguous()
            joined = _draft_inputs(
                embedded,
                metadata.hidden,
                metadata.indexed.positions,
                self.enorm_weight,
                self.hnorm_weight,
                self.eps,
                mask_position_zero=self.mask_position_zero,
            )
            residual = self.projection(joined)
            normalized = torch.empty_like(residual)
            rms_norm(residual, self.input_layernorm_weight, normalized, self.eps, round_before_weight=True)
            return residual, normalized

        assert self.embedded is not None and self.joined is not None
        assert self.residual is not None and self.normalized is not None
        if self.host_embedding is not None:
            embedded = self.host_embedding.run_into(metadata.token_ids, metadata.num_tokens, self.embedded)
        else:
            assert self.embedding is not None
            embedded = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.num_tokens)
            if embedded.shape[-1] != HIDDEN_SIZE:
                embedded = embedded[:, :HIDDEN_SIZE].contiguous()
        joined = _draft_inputs(
            embedded,
            metadata.hidden,
            metadata.indexed.positions,
            self.enorm_weight,
            self.hnorm_weight,
            self.eps,
            mask_position_zero=self.mask_position_zero,
            out=self.joined,
        )
        residual = self.projection(joined)
        if residual is not self.residual:
            self.residual.copy_(residual)
        rms_norm(self.residual, self.input_layernorm_weight, self.normalized, self.eps, round_before_weight=True)
        return self.residual, self.normalized

    def absorb(self, metadata: DraftMetadata) -> None:
        """Write accepted target-feedback KV latents and index keys into layer 78's draft cache."""
        _, normalized = self._embed_and_project(metadata)
        self.attention.absorb(normalized, metadata.indexed)

    def __call__(
        self,
        metadata: DraftMetadata,
        *,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_topk: bool = False,
    ):
        return self.forward(metadata, reuse_topk=reuse_topk, return_topk=return_topk)

    def forward(
        self,
        metadata: DraftMetadata,
        *,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_topk: bool = False,
    ):
        """Run one MTP layer-78 draft step, or cache absorption when ``cache_only=True``."""
        if self.cache_only:
            self.absorb(metadata)
            return None

        assert self.attention_reduce is not None and self.moe is not None
        assert self.mlp_reduce is not None and self.head is not None
        assert self.post_attention_layernorm_weight is not None and self.shared_head_norm_weight is not None

        residual, normalized = self._embed_and_project(metadata)
        attn_out, topk_indices, selected_lengths = self.attention(
            normalized,
            metadata.indexed,
            reuse_topk=reuse_topk,
        )

        if self._functional:
            if self.fused_attention_reduce:
                normalized = self.attention_reduce(attn_out, residual)
            else:
                attended = self.attention_reduce(attn_out)
                residual = residual + attended
                normalized = torch.empty_like(residual)
                rms_norm(
                    residual,
                    self.post_attention_layernorm_weight,
                    normalized,
                    self.eps,
                    round_before_weight=True,
                )

            if self.fused_mlp_reduce:
                routed, shared = self.moe(normalized, num_valid_tokens=metadata.num_tokens, combine_output=False)
                hidden = self.mlp_reduce(routed, residual, input_addend=shared)
            elif getattr(self.mlp_reduce, "fused_addend", False):
                routed, shared = self.moe(normalized, num_valid_tokens=metadata.num_tokens, combine_output=False)
                mlp = self.mlp_reduce(routed, addend=shared)
                residual = residual + mlp
                hidden = torch.empty_like(residual)
                rms_norm(residual, self.shared_head_norm_weight, hidden, self.eps, round_before_weight=True)
            else:
                mlp = self.mlp_reduce(self.moe(normalized, num_valid_tokens=metadata.num_tokens))
                residual = residual + mlp
                hidden = torch.empty_like(residual)
                rms_norm(residual, self.shared_head_norm_weight, hidden, self.eps, round_before_weight=True)

            logits = self.head(hidden)
        else:
            assert self.normalized is not None and self.hidden is not None
            if self.fused_attention_reduce:
                normalized = self.attention_reduce(attn_out, residual)
            else:
                attended = self.attention_reduce(attn_out)
                residual.add_(attended)
                rms_norm(
                    residual,
                    self.post_attention_layernorm_weight,
                    self.normalized,
                    self.eps,
                    round_before_weight=True,
                )
                normalized = self.normalized

            if self.fused_mlp_reduce:
                routed, shared = self.moe(normalized, num_valid_tokens=metadata.num_tokens, combine_output=False)
                hidden = self.mlp_reduce(routed, residual, input_addend=shared)
            elif getattr(self.mlp_reduce, "fused_addend", False):
                routed, shared = self.moe(normalized, num_valid_tokens=metadata.num_tokens, combine_output=False)
                mlp = self.mlp_reduce(routed, addend=shared)
                residual.add_(mlp)
                rms_norm(residual, self.shared_head_norm_weight, self.hidden, self.eps, round_before_weight=True)
                hidden = self.hidden
            else:
                mlp = self.mlp_reduce(self.moe(normalized, num_valid_tokens=metadata.num_tokens))
                residual.add_(mlp)
                rms_norm(residual, self.shared_head_norm_weight, self.hidden, self.eps, round_before_weight=True)
                hidden = self.hidden

            logits = self.head(hidden)

        if return_topk:
            return hidden, logits, (topk_indices, selected_lengths)
        return hidden, logits


__all__ = [
    "DEFAULT_RMS_NORM_EPS",
    "HIDDEN_SIZE",
    "JOINED_WIDTH",
    "VOCAB_SIZE",
    "DraftMetadata",
    "MTPScratch",
    "PreparedGlm54MTP",
]
