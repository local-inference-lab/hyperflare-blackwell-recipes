# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 target feature capture and state commits for shared DFlash2 rounds."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import triton
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from hyperflare_recipes.components.dflash2 import PreparedContext
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.recurrent import DeltaMetadata

from .dcp import ContextShards
from .indexer import IndexMetadata
from .kda import KDARecords
from .speculative import PreparedKDACommit, _shift_convolution, convolution_regions, delta_layers
from .stack import PreparedDecoder
from .state import DecoderMetadata


@dataclass(frozen=True)
class CaptureMetadata:
    positions: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor


class _TargetScratchAdapter:
    """Adapt GLM DecoderScratch.rows(tokens, mode, *, sample_rows) to DFlash2's (tokens, samples) interface."""

    def __init__(self, scratch):
        self._scratch = scratch
        self.local_logits = scratch.local_logits

    def rows(self, tokens, samples):
        return self._scratch.rows(tokens, "decode", sample_rows=samples)


def draft_embedding(embedding, shard):
    """Return this rank's draft embedding columns in contiguous zero-offset storage.

    Tensor-parallel ranks share one AOT-compiled forward whose guards include storage
    offsets. A column slice of the replicated target embedding starts at a rank-dependent
    offset, so each tensor-parallel rank receives a contiguous copy of its partition.
    """
    first, last = shard.partition(embedding.shape[1], alignment=64)
    return embedding[:, first:last].contiguous()


class PreparedTarget:
    """Expose GLM-5.3's target forward and KDA commit to the shared DFlash2 round."""

    def __init__(self, owner, scratch, metadata, *, session, name, workspace, mode, **collectives):
        del mode
        self.owner, self.session = owner, session
        self.tokens = metadata.token_ids.numel()
        self.rows = metadata.starts.numel()
        self.blocks = metadata.page_table.shape[1]
        self.width = metadata.max_query_tokens
        if self.width > 8:
            raise ValueError(f"GLM-5.3 DFlash2 target verification supports width at most 8, got {self.width}")
        self.verification_columns = 8 if self.width > 1 else 1
        device = metadata.token_ids.device
        target_meta = DecoderMetadata.allocate(
            self.tokens, self.rows, self.blocks, device,
            samples=metadata.sample_indices.numel(),
            verification_columns=self.verification_columns,
            steering=getattr(owner.target_weights, "steering", None) is not None,
        )
        wide = self.width > 1
        self.decoder = PreparedDecoder(
            owner.target_weights, scratch, owner.pool.decoder, target_meta,
            mode="decode", session=session, name=name, workspace=workspace,
            max_cache_pages=owner.max_cache_pages, context=owner.context,
            kda_records=owner.kda_records if wide else None,
            **collectives,
        )
        self.decoder.capture_context(metadata, owner.weights.config.draft)
        self.auxiliary = self.decoder.auxiliary
        self.scratch = SimpleNamespace(
            logits=self.decoder.scratch.logits,
            hidden=self.decoder.scratch.hidden,
        )
        self.kda_commit = None
        self.convolution_regions = owner.convolution
        if wide:
            first = self.decoder.layers[owner.kda_records.layers[0]].attention
            self.kda_commit = PreparedKDACommit(
                owner.pool, owner.kda_records, first.recurrent_plan,
                target_meta.recurrent.state_indices[:, 0], target_meta.recurrent.num_seqs,
                session=session, workspace=workspace,
            )
        owner.decoders.append(self.decoder)

    def rebind_pages(self):
        self.decoder.rebind_pages()

    def release_outputs(self):
        self.decoder.functional(session=self.session)
        self.scratch = self.auxiliary = None

    def _target_metadata(self, m):
        active = m.lengths > 0
        valid = m.positions >= 0
        device = m.token_ids.device
        state_indices = torch.zeros((self.rows, self.verification_columns), dtype=torch.int64, device=device)
        state_indices[:, 0].copy_(torch.where(active, m.state_rows, 0))
        live_state = torch.where(active, m.state_rows, 0)
        g = DeltaMetadata(
            m.query_start_loc,
            torch.where(active, m.state_rows, -1),
            torch.zeros_like(active),
            torch.ones_like(m.lengths),
            state_indices,
            live_state,
            live_state,
            torch.zeros_like(m.state_rows),
            torch.zeros_like(m.lengths),
            m.live_counts[1:],
            m.live_counts[:1],
        )
        req_rows = m.requests.clamp(0, self.rows - 1)
        token_slots = torch.where(
            valid, self.owner.shards.token_slots(m.positions, m.page_table[req_rows]), -1
        )
        index = IndexMetadata(
            m.positions,
            token_slots,
            torch.where(valid, m.requests.to(torch.int32), 0),
            g.convolution_slots,
            m.query_start_loc,
            m.page_table,
        )
        return DecoderMetadata(
            m.token_ids, m.sample_indices, g, index,
            steering_scale=getattr(m, "steering_scale", None),
        )

    def __call__(self, metadata):
        records = self.owner.records() if self.kda_commit is not None else None
        target_meta = self._target_metadata(metadata)
        hidden, logits, auxiliary, records = self.decoder(target_meta, records=records, capture_metadata=metadata)
        return hidden, logits, auxiliary, records

    def commit(self, counts, records=None, metadata=None):
        if self.kda_commit is None:
            return
        o = self.owner
        target_meta = self._target_metadata(metadata)
        self.kda_commit(counts, records, target_meta.recurrent)
        backing = o.pool.backing
        halves, channels, columns = self.convolution_regions
        slots = o.inputs.row_slot_ids[:self.rows].long()
        args = (
            backing.view(torch.bfloat16), slots, counts, o.inputs.request_state_rows, halves,
            backing.shape[1] // 2, channels, columns, 128,
        )
        grid = (halves.numel(), self.rows, triton.cdiv(channels, 128))
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            torch.library.wrap_triton(_shift_convolution)[grid](*args, num_warps=4)
        else:
            _shift_convolution[grid](*args, num_warps=4)


class PreparedGlmContextAbsorption:
    """Absorb prefill target features into DFlash2 draft KV rings after a GLM prefill forward."""

    def __init__(self, generation, context, *, inputs, requests):
        self.generation, self.context = generation, context.functional()
        self.inputs, self.requests = inputs, requests
        self.compilation_variant = getattr(generation, "compilation_variant", "shared")

    def rebind_pages(self, pages):
        self.generation.rebind_pages(pages)

    def __call__(self):
        g = self.generation
        slot = self.inputs.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        before = self.requests.consumed_tokens[slot].clone()
        validation_input, present = g.batch.validate()
        metadata = g.batch.begin(g.validation(validation_input), present)
        g._publish_grammar_proposals()
        lengths = metadata.recurrent.num_tokens.to(torch.int32)
        capture = CaptureMetadata(
            positions=metadata.indexed.positions,
            starts=before,
            lengths=lengths,
            requests=metadata.indexed.requests.long(),
            state_rows=metadata.indexed.state_slots,
            query_start_loc=metadata.indexed.query_start_loc,
        )
        hidden, logits, auxiliary, _ = g.decoder(metadata, capture_metadata=capture)
        g._finish_step(metadata, hidden, logits)
        self.context(auxiliary, lengths, capture)


class SpeculativePreparation(DFlash2Preparation):
    """DFlash2 speculative preparation for GLM-5.3-Flash with KDA commit and DCP support."""

    def __init__(self, *, weights, draft_weights, draft_config, draft_embedding, pool, requests, inputs, scratch,
                 workspace, session, completion, frame, sequence, page_tokens, max_cache_pages=None,
                 draft_head=None, runtime=None, vocabulary_runtime=None, coordinator=None,
                 verification_width=8, gather_runtime=None, result_runtime=None, shortlist_runtime=None,
                 context=None, block_proposal_broadcast=True, shortlist_only=True, shortlist_top_k=None,
                 examples=None):
        self.target_weights = weights
        self.max_cache_pages, self.context = max_cache_pages, context
        self.shards = ContextShards() if context is None else context.shards
        self.decoders = []
        self.draft_tables = None
        device = pool.backing.device
        layers = delta_layers(pool)
        recurrent = pool.decoder.layers[layers[0]].recurrent
        self.kda_records = KDARecords.allocate(
            {i: weights.layers[i].attention for i in layers},
            recurrent.shape[0], recurrent.shape[1], device,
        )
        self.record_layouts = tuple(
            (tuple(t.shape), t.dtype)
            for t in (self.kda_records.corrections, self.kda_records.keys_and_gates)
        )
        self.record_weights = self.kda_records.A_log, self.kda_records.dt_bias
        self.record_layers = tuple(layers)
        self.convolution = convolution_regions(pool)
        facade = SimpleNamespace(
            config=SimpleNamespace(text={"hidden_size": 4096, "vocab_size": 154880}, draft=draft_config),
            draft=draft_weights,
            shard=weights.shard,
        )

        def decoder(weights, tables, scratch, metadata, pool, **kwargs):
            return PreparedTarget(self, scratch, metadata, **kwargs)

        head = weights.head if draft_head is None else draft_head
        super().__init__(
            facade, pool, requests, inputs, _TargetScratchAdapter(scratch), decoder=decoder,
            embedding=draft_embedding, head=head, page_tokens=page_tokens,
            completion=completion, frame=frame, sequence=sequence,
            session=session, workspace=workspace, verification_width=verification_width,
            runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator,
            block_size=draft_config.block_size, gather_runtime=gather_runtime,
            result_runtime=result_runtime, shortlist_runtime=shortlist_runtime,
            block_proposal_broadcast=block_proposal_broadcast, shortlist_only=shortlist_only,
            shortlist_top_k=shortlist_top_k,
            examples=examples,
        )

    def records(self):
        device = self.pool.backing.device
        planes = [torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in self.record_layouts]
        return KDARecords(self.record_layers, *planes, *self.record_weights)

    def prepare_prefill_context(self, decoder, metadata, name):
        """Bind DFlash2 feature capture and context writer before the decoder is functionalized."""
        capture_meta = CaptureMetadata(
            positions=metadata.indexed.positions,
            starts=torch.zeros(1, dtype=torch.int64, device=metadata.token_ids.device),
            lengths=torch.zeros(1, dtype=torch.int32, device=metadata.token_ids.device),
            requests=metadata.indexed.requests.long(),
            state_rows=metadata.indexed.state_slots,
            query_start_loc=metadata.indexed.query_start_loc,
        )
        decoder.capture_context(capture_meta, self.weights.config.draft, compact_prefill=True)
        return PreparedContext(
            self.weights, decoder.auxiliary, capture_meta, self.pool,
            session=self.session, name=name + ".context", workspace=self.workspace,
            runtime=self.gather_runtime, coordinator=self.collectives["coordinator"],
            compact_prefill=True, examples=self.examples,
        )

    def wrap_prefill(self, generation, context):
        operation = PreparedGlmContextAbsorption(
            generation, context, inputs=self.inputs, requests=self.requests,
        )
        self.owners.append(operation)
        return operation

    def release_examples(self):
        super().release_examples()
        self.kda_records = None
