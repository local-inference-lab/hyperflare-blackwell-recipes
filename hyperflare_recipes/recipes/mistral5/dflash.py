# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 Nano target feature capture and state commits for shared DFlash2-v12 rounds."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.dflash2 import PreparedContext
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation

from .decoder import Mistral5Metadata, PreparedMistral5Decoder
from .gdp import GDPMultiLayerRecords
from .pool import PAGE_TOKENS
from .speculative_state import ConvSpeculativeState


@dataclass(frozen=True)
class CaptureMetadata:
    """Target capture metadata consumed by ``PreparedContextCapture`` and ``PreparedContext``."""

    positions: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor


class _TargetScratchAdapter:
    """Adapt Mistral 5 ``DecoderScratch.rows(tokens, logit_rows=...)`` to DFlash2's ``(tokens, samples)``."""

    def __init__(self, scratch):
        self._scratch = scratch
        self.local_logits = scratch.local_logits

    def rows(self, tokens, samples):
        return self._scratch.rows(tokens, logit_rows=samples)


def draft_embedding(embedding: torch.Tensor, shard) -> torch.Tensor:
    """Return this rank's draft embedding columns in contiguous zero-offset storage.

    Tensor-parallel ranks share one AOT-compiled draft forward whose guards include
    storage offsets. A column slice of the replicated target embedding starts at a
    rank-dependent offset, so each rank receives a contiguous copy of its partition.
    """
    first, last = shard.partition(embedding.shape[1], alignment=64)
    return embedding[:, first:last].contiguous()


class PreparedTarget:
    """Expose Mistral 5 Nano's target forward, GDP commit, and short-conv rollback to DFlash2."""

    def __init__(
        self,
        owner: SpeculativePreparation,
        scratch,
        metadata,
        *,
        session,
        name: str,
        workspace,
        mode: str,
        **collectives,
    ) -> None:
        del mode
        self.owner = owner
        self.session = session
        self.tokens = int(metadata.token_ids.numel())
        self.rows = int(metadata.starts.numel())
        self.blocks = int(metadata.page_table.shape[1])
        self.width = int(metadata.max_query_tokens)
        if self.width > 8:
            raise ValueError(
                f"Mistral 5 DFlash2 target verification supports width at most 8, got {self.width}"
            )
        device = metadata.token_ids.device
        wide = self.width > 1
        self.target_meta = Mistral5Metadata.allocate(
            self.tokens,
            self.rows,
            self.blocks,
            device,
            use_local_positions=owner.context is not None,
            logit_rows=int(metadata.sample_indices.numel()),
            steering=getattr(owner.target_weights, "steering", None) is not None,
        )
        self.gdp_records = (
            owner.gdp_records_for(self.rows, self.width) if wide else None
        )
        self.conv_state = (
            owner.conv_state_for_batch(self.rows, self.width) if wide else None
        )
        self.decoder = PreparedMistral5Decoder(
            owner.target_weights,
            owner.pool,
            self.target_meta,
            mode="verify" if wide else "decode",
            session=session,
            workspace=workspace,
            moe_workspace=owner.moe_workspace,
            scratch=scratch,
            name=name,
            max_width=self.width,
            gdp_records=self.gdp_records,
            stream_overlap=owner.stream_overlap,
            runtime=collectives.get("runtime"),
            vocabulary_runtime=collectives.get("vocabulary_runtime"),
            coordinator=collectives.get("coordinator"),
            context=owner.context,
            gather_logits=not owner.vocabulary_parallel,
        )
        self.decoder.capture_context(metadata, owner.weights.config.draft, examples=owner.examples)
        self.auxiliary = self.decoder.auxiliary
        self.decoder.auxiliary = None
        self._populated_in_forward = False
        self.scratch = SimpleNamespace(
            logits=self.decoder.scratch.logits,
            hidden=self.decoder.scratch.final_hidden,
        )
        owner.decoders.append(self.decoder)

    def rebind_pages(self) -> None:
        return None

    def close(self) -> None:
        self.decoder.close()

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None

    def _populate_target_metadata(self, m) -> None:
        tm = self.target_meta
        active = m.lengths > 0
        valid = m.positions >= 0
        req_rows = m.requests.clamp(0, self.rows - 1)
        is_fresh = active & (m.starts == 0)
        tm.token_ids.copy_(torch.where(valid, m.token_ids, 0).to(torch.int32))
        if tm.logit_row_indices is not None:
            tm.logit_row_indices.copy_(m.sample_indices.to(torch.int64))
        tm.gdp.query_start_loc.copy_(m.query_start_loc.to(torch.int32))
        tm.gdp.state_slot_ids.copy_(torch.where(active, m.state_rows, -1))
        tm.gdp.state_is_fresh.copy_(is_fresh)
        tm.gdp.num_accepted_tokens.fill_(1)
        tm.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, m.state_rows, 0))
        tm.gdp.final_state_indices.copy_(torch.where(active, m.state_rows, 0))
        tm.gdp.num_seqs.copy_(m.live_counts[1:].to(torch.int32))
        tm.gdp.num_tokens.copy_(m.live_counts[:1].to(torch.int32))

        tm.sparse_mqa.page_table.copy_(m.page_table)
        tm.sparse_mqa.token_page_table.copy_(m.page_table[req_rows])
        tm.sparse_mqa.request_ids.copy_(torch.where(valid, m.requests.to(torch.int32), 0))
        if owner_shards := self.owner.shards:
            global_pos = torch.where(valid, m.positions, -1)
            tm.sparse_mqa.positions.copy_(global_pos)
            tm.sparse_mqa.slots.copy_(
                owner_shards.token_slots(global_pos, tm.sparse_mqa.token_page_table)
            )
            local_lens = torch.where(
                valid,
                owner_shards.local_tokens(m.positions + 1).to(torch.int32),
                0,
            )
            tm.sparse_mqa.cache_lengths.copy_(local_lens)
            if tm.sparse_mqa.local_positions is not None:
                tm.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)
        else:
            page_col = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(0, self.blocks - 1)
            phys_page = tm.sparse_mqa.token_page_table.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
            live = valid & (phys_page >= 0)
            global_pos = torch.where(live, m.positions, -1)
            tm.sparse_mqa.positions.copy_(global_pos)
            tm.sparse_mqa.slots.copy_(
                torch.where(live, phys_page * PAGE_TOKENS + (m.positions % PAGE_TOKENS), -1)
            )
            tm.sparse_mqa.cache_lengths.copy_(torch.where(live, (m.positions + 1).to(torch.int32), 0))
            if tm.sparse_mqa.local_positions is not None:
                tm.sparse_mqa.local_positions.copy_(global_pos)
        if tm.steering_scale is not None:
            steering = getattr(m, "steering_scale", None)
            if steering is not None:
                tm.steering_scale.copy_(steering)
            else:
                tm.steering_scale.fill_(0.0)

    def __call__(self, metadata):
        self._populate_target_metadata(metadata)
        self._populated_in_forward = True
        if self.conv_state is not None:
            self.conv_state.snapshot_history(
                self.target_meta.gdp.initial_state_indices,
                self.target_meta.gdp.num_seqs,
            )
        logits, hidden, auxiliary = self.decoder(
            self.target_meta.token_ids,
            metadata=self.target_meta,
            gdp_records=self.gdp_records,
            capture_metadata=metadata,
            return_auxiliary=True,
        )
        return hidden, logits, auxiliary, self.gdp_records

    def commit(self, counts, records=None, metadata=None) -> None:
        if self.conv_state is None:
            return
        if metadata is not None and not self._populated_in_forward:
            self._populate_target_metadata(metadata)
        self._populated_in_forward = False
        emitted = counts.to(torch.int32)
        self.decoder.commit_gdp_speculation(
            source_state_indices=self.target_meta.gdp.initial_state_indices,
            accepted_lens=emitted,
            num_seqs=self.target_meta.gdp.num_seqs,
            records=self.gdp_records if records is None else records,
            final_state_indices=self.target_meta.gdp.final_state_indices,
        )
        self.conv_state.rollback_speculative_tail(
            self.target_meta.gdp.initial_state_indices,
            emitted,
            self.target_meta.gdp.num_seqs,
            final_state_indices=self.target_meta.gdp.final_state_indices,
        )


class PreparedMistral5ContextAbsorption:
    """Absorb prefill target features into DFlash2 draft KV rings after a Mistral 5 prefill forward."""

    def __init__(self, generation, context: PreparedContext) -> None:
        self.generation = generation
        self.context = context.functional()
        self.compilation_variant = getattr(generation, "compilation_variant", "shared")

    def rebind_pages(self, _pages=None) -> None:
        return None

    def __call__(self) -> None:
        b = self.generation.batch
        meta = b.metadata

        def _build_capture(before: torch.Tensor) -> CaptureMetadata:
            lengths = meta.gdp.num_tokens.to(torch.int32).clamp(0, b.tokens)
            return CaptureMetadata(
                positions=meta.sparse_mqa.positions,
                starts=before,
                lengths=lengths,
                requests=meta.sparse_mqa.request_ids.long(),
                state_rows=meta.gdp.final_state_indices,
                query_start_loc=meta.gdp.query_start_loc,
            )

        *_rest, auxiliary, capture = self.generation.forward(capture_context=_build_capture)
        self.context(auxiliary, capture.lengths, capture)


class SpeculativePreparation(DFlash2Preparation):
    """DFlash2-v12 speculative preparation for Mistral 5 Nano with GDP commit and conv rollback."""

    def __init__(
        self,
        *,
        weights,
        draft_weights,
        draft_config,
        draft_embedding,
        pool,
        requests,
        inputs,
        scratch,
        workspace,
        moe_workspace=None,
        session,
        completion,
        frame,
        sequence,
        page_tokens: int,
        stream_overlap: bool = False,
        vocabulary_parallel: bool = False,
        draft_head=None,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        verification_width: int = 8,
        gather_runtime=None,
        result_runtime=None,
        shortlist_runtime=None,
        context=None,
        block_proposal_broadcast: bool = True,
        shortlist_only: bool = True,
        shortlist_top_k: int | None = None,
        examples=None,
    ) -> None:
        self.target_weights = weights
        self.shortlist_runtime = shortlist_runtime
        self.requests_capacity = max(1, int(requests.capacity))
        self.max_width = int(verification_width)
        if pool.speculative_tokens < self.max_width - 1:
            raise ValueError(
                f"DFlash2 verification_width={self.max_width} requires pool.speculative_tokens "
                f">= {self.max_width - 1}, got {pool.speculative_tokens}"
            )
        if self.max_width > 8:
            raise ValueError(f"Mistral 5 DFlash2 verification_width must be <= 8, got {self.max_width}")
        self.moe_workspace = workspace if moe_workspace is None else moe_workspace
        self.stream_overlap = bool(stream_overlap)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.context = context
        self.shards = None if context is None else context.shards
        self.decoders: list[PreparedMistral5Decoder] = []
        self.draft_tables = None
        self.conv_states_by_batch: dict[int, ConvSpeculativeState] = {}
        self._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())
        cfg = weights.config
        device = pool.backing.device
        max_records = self.requests_capacity * self.max_width
        self.shared_gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            max_records,
            cfg.local_gdp_v_heads(weights.shard),
            1,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        conv_dim = cfg.gdp.conv_dim // weights.shard.world_size
        self.shared_conv_snapshot = torch.zeros(
            (cfg.num_gdp_blocks, max(1, int(requests.capacity)), cfg.gdp.conv_kernel_size - 1, conv_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        facade = SimpleNamespace(
            config=SimpleNamespace(
                text={"hidden_size": cfg.dim, "vocab_size": cfg.vocab_size},
                draft=draft_config,
            ),
            draft=draft_weights,
            shard=weights.shard,
        )

        def decoder(weights, tables, scratch, metadata, pool, **kwargs):
            return PreparedTarget(self, scratch, metadata, **kwargs)

        head = weights.lm_head if draft_head is None else draft_head
        super().__init__(
            facade,
            pool,
            requests,
            inputs,
            _TargetScratchAdapter(scratch),
            decoder=decoder,
            embedding=draft_embedding,
            head=head,
            page_tokens=page_tokens,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=workspace,
            verification_width=self.max_width,
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
            block_size=draft_config.block_size,
            gather_runtime=gather_runtime,
            result_runtime=result_runtime,
            shortlist_runtime=shortlist_runtime,
            block_proposal_broadcast=block_proposal_broadcast,
            shortlist_only=shortlist_only,
            shortlist_top_k=shortlist_top_k,
            examples=examples,
        )

    def gdp_records_for(self, batch: int, width: int) -> GDPMultiLayerRecords:
        if not 1 <= int(batch) <= self.requests_capacity:
            raise ValueError(
                f"DFlash2 batch={batch} outside [1, {self.requests_capacity}]"
            )
        return self.shared_gdp_records.view(batch, width)

    def conv_state_for_batch(self, batch: int, max_width: int) -> ConvSpeculativeState:
        if not 1 <= int(batch) <= self.requests_capacity:
            raise ValueError(
                f"DFlash2 batch={batch} outside [1, {self.requests_capacity}]"
            )
        existing = self.conv_states_by_batch.get(batch)
        if existing is not None:
            return existing
        cfg = self.target_weights.config
        conv_dim = cfg.gdp.conv_dim // self.target_weights.shard.world_size
        state = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=conv_dim,
            device=self.pool.backing.device,
            max_width=max(max_width, self.max_width),
            null_state_index=0,
            allocate_verify_inputs=False,
            snapshot=self.shared_conv_snapshot[:, :batch],
        )
        state.bind_conv_states(self._gdp_conv_views, index_dtype=torch.int64)
        self.conv_states_by_batch[batch] = state
        return state

    def prepare_prefill_context(self, decoder: PreparedMistral5Decoder, metadata, name: str) -> PreparedContext:
        """Bind DFlash2 feature capture and context writer for a Mistral 5 prefill decoder."""
        device = metadata.token_ids.device
        capture_meta = CaptureMetadata(
            positions=metadata.sparse_mqa.positions,
            starts=torch.zeros(1, dtype=torch.int64, device=device),
            lengths=torch.zeros(1, dtype=torch.int32, device=device),
            requests=metadata.sparse_mqa.request_ids.long(),
            state_rows=metadata.gdp.final_state_indices,
            query_start_loc=metadata.gdp.query_start_loc,
        )
        decoder.capture_context(
            capture_meta,
            self.weights.config.draft,
            compact_prefill=True,
            examples=self.examples,
        )
        template = decoder.auxiliary
        decoder.auxiliary = None
        return PreparedContext(
            self.weights,
            template,
            capture_meta,
            self.pool,
            session=self.session,
            name=name + ".context",
            workspace=self.workspace,
            runtime=self.gather_runtime,
            coordinator=self.collectives["coordinator"],
            compact_prefill=True,
            examples=self.examples,
        )

    def wrap_prefill(self, generation, context: PreparedContext) -> PreparedMistral5ContextAbsorption:
        operation = PreparedMistral5ContextAbsorption(generation, context)
        self.owners.append(operation)
        return operation

    def release_examples(self) -> None:
        super().release_examples()
        self.shared_gdp_records = None


__all__ = [
    "CaptureMetadata",
    "PreparedMistral5ContextAbsorption",
    "PreparedTarget",
    "SpeculativePreparation",
    "draft_embedding",
]
