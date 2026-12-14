# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One captured proposal, bounded causal allocation, and target commit.

The host supplies immutable per-request prefix ceilings and reserves their cache
extents before submission. Only the admitted lengths are device-owned; the
cohort, physical target capacity, page tables, and request epochs cannot change
inside the round.
"""

from dataclasses import dataclass, field, replace

import torch
import triton
import triton.language as tl

from .causal_prefix import PreparedCausalPrefixAllocation
from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedBroadcast
from .parallel_draft import DraftProposalState
from .split_draft import PreparedDraftConfidence


def _validate_prefix_limits(owner, batch: int, prefix_limits: torch.Tensor) -> torch.Tensor:
    if (prefix_limits.shape != (owner.requests.capacity,) or prefix_limits.dtype != torch.int32
            or prefix_limits.device != owner.pool.backing.device or not prefix_limits.is_contiguous()):
        raise ValueError("prefix limits must be contiguous int32 values for every request lane")
    query_lengths = owner.inputs.query_lengths[:batch]
    prefix_begin, query_begin = prefix_limits.data_ptr(), query_lengths.data_ptr()
    if (prefix_begin < query_begin + query_lengths.numel() * query_lengths.element_size()
            and query_begin < prefix_begin + prefix_limits.numel() * prefix_limits.element_size()):
        raise ValueError("host prefix limits must not overlap device-owned query lengths")
    return query_lengths


def _validate_confidence_output(owner, width: int, confidence_output: torch.Tensor) -> None:
    if (confidence_output.ndim != 3 or confidence_output.shape[0] != 2
            or confidence_output.shape[1] != owner.requests.capacity or confidence_output.shape[2] < width - 1
            or confidence_output.dtype != torch.float32 or confidence_output.device != owner.pool.backing.device
            or not confidence_output.is_contiguous()):
        raise ValueError("confidence output requires two contiguous FP32 request frames covering draft depth")


class PreparedPackedSpeculativeRound:
    """Compose proposal and target tensors within one captured round."""

    def __init__(self, source, target, prefix_limits, confidence_output, *, name):
        s, t = source, target
        if (s.batch != t.batch or s.owner.inputs is not t.owner.inputs
                or s.owner.requests is not t.owner.requests or not 1 < s.width <= t.width):
            raise ValueError("packed rounds require matching proposal and target inputs")
        if (getattr(s, "probability_dtype", torch.float32) != getattr(t, "probability_dtype", torch.float32)
                or (getattr(s, "probability_scale_shape", None) is not None)
                != (getattr(t, "probability_scale_shape", None) is not None)):
            raise ValueError("packed rounds require matching proposal and target probability contracts")
        o, b = s.owner, s.batch
        query_lengths = _validate_prefix_limits(o, b, prefix_limits)
        _validate_confidence_output(o, s.width, confidence_output)
        self.source, self.target, self.prefix_limits = s, t, prefix_limits
        self.confidence_output = confidence_output
        device = o.pool.backing.device
        confidence = torch.empty((b, s.width - 1), dtype=torch.float32, device=device)
        if getattr(o.weights.draft, "confidence_head", None) is not None:
            self.confidence_head = PreparedDraftConfidence(s, o.weights.draft.confidence_head, confidence,
                name=name + ".confidence_head", bias=getattr(o.weights.draft, "confidence_bias", None))
        else:
            if not getattr(s, "distribution_confidence", False):
                raise ValueError("packed GPU verification without a confidence head requires vocabulary-parallel distribution confidence")
            self.confidence_head = None
        validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
        self.validation_shape = tuple(validation_input.shape)
        self.validation = PreparedAllReduce(validation_input, torch.empty_like(validation_input),
            runtime=o.collectives["runtime"], coordinator=o.collectives["coordinator"],
            session=o.session, name=name + ".allocation_validation").functional(session=o.session)
        self.world = (
            1
            if getattr(self.validation, "single", o.collectives["runtime"] is None)
            else o.weights.shard.world_size
        )
        slots = torch.empty((b,), dtype=torch.int64, device=device)
        submitted, source_valid, admitted = (torch.empty((b,), dtype=torch.bool, device=device) for _ in range(3))
        self.allocator = PreparedCausalPrefixAllocation(confidence, slots, submitted, source_valid,
            prefix_limits[:b], query_lengths, admitted, token_capacity=t.target_token_capacity,
            request_capacity=o.requests.capacity).functional()
        if self.confidence_head is not None:
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            self.broadcast = PreparedBroadcast((confidence,), runtime=runtime, session=o.session,
                coordinator=o.collectives["coordinator"], name=name + ".confidence").functional(session=o.session)
        else:
            # Vocabulary-parallel distribution confidence is reduced identically on every rank
            # from the gathered softmax summary records, so no rank-0 broadcast is needed.
            self.broadcast = None
        self._can_defer_early_prefetch = callable(getattr(s, "run_deferred_early_embed_prefetch", None))

    def __call__(self):
        s, t = self.source, self.target
        o, batch = s.owner, s.batch
        slots = o.inputs.row_slot_ids[:batch].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        finished = ((slots >= 0) & (slots < o.requests.capacity)
            & (o.inputs.row_generations[:batch] == o.requests.generation[safe]) & (o.requests.status[safe] == 2))
        submitted = (torch.arange(batch, device=slots.device) < o.inputs.live_rows) & ~finished
        o.inputs.query_lengths[:batch].copy_(self.prefix_limits[:batch])
        prob_dtype = getattr(s, "probability_dtype", torch.float32)
        probabilities = torch.empty(s.probability_shape, dtype=prob_dtype, device=slots.device)
        can_defer = bool(getattr(self, "_can_defer_early_prefetch", False))
        if can_defer:
            proposal = s.propose(advance_rng=False, probabilities=probabilities, defer_early_embed_prefetch=True)
        else:
            proposal = s.propose(advance_rng=False, probabilities=probabilities)
        s.commit_draft_rng(proposal=proposal)
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        source_valid = (proposal.active & torch.isfinite(confidence).all(1)
                        & (confidence >= 0).all(1) & (confidence <= 1).all(1))
        if self.broadcast is not None:
            self.broadcast((confidence,))
        confidence = confidence.masked_fill(~submitted[:, None], 0.)
        self.confidence_output.index_copy_(0, o.frame.to(torch.int64),
            torch.nn.functional.pad(confidence, (0, self.confidence_output.shape[2] - confidence.shape[1],
                0, self.confidence_output.shape[1] - batch)).unsqueeze(0))
        admitted = self.allocator(confidence, slots, submitted, source_valid,
            self.prefix_limits[:batch], o.inputs.query_lengths[:batch])
        early_prefetched = bool(getattr(proposal, "early_embed_prefetched", False))
        if can_defer:
            admitted_lengths = torch.where(admitted & proposal.active, o.inputs.query_lengths[:batch], 0)
            early_prefetched = bool(
                s.run_deferred_early_embed_prefetch(
                    proposal,
                    confidence=confidence,
                    query_lengths=admitted_lengths,
                )
            )
        validation = torch.zeros(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
        validation[0, :batch].copy_(admitted)
        agreement = self.validation(validation)
        admitted = admitted & (~submitted | (agreement[0, :batch] == self.world)).all()
        o.inputs.query_lengths[:batch].copy_(torch.where(admitted, o.inputs.query_lengths[:batch], 0))
        pad = t.width - s.width
        if pad:
            tile_masses = (None if proposal.tile_masses is None
                           else torch.nn.functional.pad(proposal.tile_masses, (0, 0, 0, pad)))
            prob_block_scales = (
                None
                if getattr(proposal, "probability_block_scales", None) is None
                else torch.nn.functional.pad(proposal.probability_block_scales, (0, 0, 0, pad))
            )
            conf_padded = torch.nn.functional.pad(confidence, (0, pad))
            proposal = replace(proposal, active=proposal.active & admitted,
                candidates=torch.nn.functional.pad(proposal.candidates, (0, pad)),
                drafts=torch.nn.functional.pad(proposal.drafts, (0, pad)),
                valid=torch.nn.functional.pad(proposal.valid, (0, pad)),
                tile_masses=tile_masses,
                confidence=conf_padded,
                early_embed_prefetched=early_prefetched,
                probability_block_scales=prob_block_scales)
            probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, pad))
        else:
            proposal = replace(
                proposal,
                active=proposal.active & admitted,
                confidence=confidence,
                early_embed_prefetched=early_prefetched,
            )
        return t.verify(admitted, probabilities=probabilities, proposal=proposal)


@dataclass(frozen=True)
class SplitProposalStorage:
    """Persistent zero-initialized device tensors shared between split proposal and verify graphs.

    Allocated outside per-graph TorchInductor scratch pools so a captured `packed-verify` graph
    reads the outputs written by the immediately preceding `packed-proposal` graph.
    """

    probabilities: torch.Tensor
    candidates: torch.Tensor
    drafts: torch.Tensor
    valid: torch.Tensor
    before: torch.Tensor
    active: torch.Tensor
    confidence: torch.Tensor
    slots: torch.Tensor
    generations: torch.Tensor
    submitted: torch.Tensor
    source_valid: torch.Tensor
    live_rows: torch.Tensor
    proposal_batch: torch.Tensor
    tile_masses: torch.Tensor | None = None
    rotary_offsets: torch.Tensor | None = None
    # FP32 per-block scales [max_batch, depth, scale_blocks] for block-scaled BF16 probabilities.
    # Inactive steps and invalid rows zero scales without zeroing BF16 mantissas in `probabilities`;
    # consumers only treat mantissas as meaningful where `probability_block_scales` is nonzero.
    probability_block_scales: torch.Tensor | None = None
    # Sibling proposal_batch stamps sharing aliased probability/scale backing storage; excluded
    # from `tensors`/`nbytes` because each sibling owns its own stamp tensor.
    aliased_proposal_batches: list[torch.Tensor] = field(default_factory=list, repr=False, compare=False)

    def register_alias(self, other: "SplitProposalStorage") -> None:
        """Link two storages sharing aliased buffers so either proposal invalidates the sibling."""
        if self is other:
            return
        if not any(t is other.proposal_batch for t in self.aliased_proposal_batches):
            self.aliased_proposal_batches.append(other.proposal_batch)
        if not any(t is self.proposal_batch for t in other.aliased_proposal_batches):
            other.aliased_proposal_batches.append(self.proposal_batch)

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        """All allocated persistent device tensors in this split proposal storage."""
        return tuple(
            tensor
            for tensor in (
                self.probabilities,
                self.candidates,
                self.drafts,
                self.valid,
                self.before,
                self.active,
                self.confidence,
                self.slots,
                self.generations,
                self.submitted,
                self.source_valid,
                self.live_rows,
                self.proposal_batch,
                self.tile_masses,
                self.rotary_offsets,
                self.probability_block_scales,
            )
            if tensor is not None
        )

    @property
    def nbytes(self) -> int:
        """Total device bytes across all persistent split proposal tensors."""
        return sum(tensor.nbytes for tensor in self.tensors)

    @classmethod
    def allocate(
        cls,
        max_batch: int,
        max_width: int,
        vocab_shard: int,
        *,
        device,
        mass_blocks: int | None = None,
        has_rotary_offsets: bool = False,
        probability_dtype: torch.dtype = torch.float32,
        scale_blocks: int | None = None,
        probabilities: torch.Tensor | None = None,
        probability_block_scales: torch.Tensor | None = None,
    ) -> "SplitProposalStorage":
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("split proposal storage requires a positive maximum batch capacity")
        if type(max_width) is not int or max_width < 2:
            raise ValueError("split proposal storage requires a verification width of at least two")
        if type(vocab_shard) is not int or vocab_shard < 1:
            raise ValueError("split proposal storage requires a positive vocabulary shard width")
        if mass_blocks is not None and (type(mass_blocks) is not int or mass_blocks < 1):
            raise ValueError("split proposal storage tile mass block count must be positive")
        if probability_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("split proposal storage probabilities must be float32 or bfloat16")
        if scale_blocks is not None and (type(scale_blocks) is not int or scale_blocks < 1):
            raise ValueError("split proposal storage scale block count must be positive")
        if (probability_dtype == torch.bfloat16) != (scale_blocks is not None):
            raise ValueError("bfloat16 split proposal storage requires scale_blocks and vice versa")
        if scale_blocks is not None and mass_blocks is not None:
            raise ValueError("block-scaled split proposal storage cannot be combined with tile masses")
        depth = max_width - 1
        target_device = torch.device(device)
        if probabilities is not None:
            if (
                tuple(probabilities.shape) != (max_batch, depth, vocab_shard)
                or probabilities.dtype != probability_dtype
                or probabilities.device != target_device
                or not probabilities.is_contiguous()
            ):
                raise ValueError("aliased split proposal probabilities must match shape, dtype, device, and contiguity")
            probs_tensor = probabilities
        else:
            probs_tensor = torch.zeros((max_batch, depth, vocab_shard), dtype=probability_dtype, device=target_device)
        if scale_blocks is None:
            if probability_block_scales is not None:
                raise ValueError("aliased probability_block_scales requires scale_blocks")
            scales_tensor = None
        elif probability_block_scales is not None:
            if (
                tuple(probability_block_scales.shape) != (max_batch, depth, scale_blocks)
                or probability_block_scales.dtype != torch.float32
                or probability_block_scales.device != target_device
                or not probability_block_scales.is_contiguous()
            ):
                raise ValueError("aliased split proposal block scales must match shape, dtype, device, and contiguity")
            scales_tensor = probability_block_scales
        else:
            scales_tensor = torch.zeros((max_batch, depth, scale_blocks), dtype=torch.float32, device=target_device)
        return cls(
            probabilities=probs_tensor,
            candidates=torch.zeros((max_batch, max_width), dtype=torch.int64, device=target_device),
            drafts=torch.zeros((max_batch, depth), dtype=torch.int64, device=target_device),
            valid=torch.zeros((max_batch, depth), dtype=torch.bool, device=target_device),
            before=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            active=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            confidence=torch.zeros((max_batch, depth), dtype=torch.float32, device=target_device),
            slots=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            generations=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            submitted=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            source_valid=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            live_rows=torch.zeros((1,), dtype=torch.int32, device=target_device),
            proposal_batch=torch.zeros((1,), dtype=torch.int32, device=target_device),
            tile_masses=(
                None
                if mass_blocks is None
                else torch.zeros((max_batch, depth, mass_blocks), dtype=torch.float32, device=target_device)
            ),
            rotary_offsets=(
                torch.zeros((max_batch,), dtype=torch.int64, device=target_device)
                if has_rotary_offsets
                else None
            ),
            probability_block_scales=scales_tensor,
        )


_PUBLISH_DRAFTS_BLOCK = 256


@triton.jit
def _publish_packed_grammar_drafts(Drafts, VerifyDrafts, HostDrafts, count, BLOCK: tl.constexpr):
    """Write identical drafted token IDs to device verification storage and the mapped host buffer."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(Drafts + i, i < count, other=0)
    tl.store(VerifyDrafts + i, token, i < count)
    tl.store(HostDrafts + i, token.to(tl.int32), i < count)


def _validate_split_cohort_storage(storage: SplitProposalStorage, batch: int, device) -> None:
    for tensor, dtype in (
        (storage.slots, torch.int64),
        (storage.generations, torch.int64),
        (storage.submitted, torch.bool),
        (storage.source_valid, torch.bool),
    ):
        if (tensor.ndim != 1 or tensor.shape[0] < batch or tensor.dtype != dtype
                or tensor.device != device or not tensor.is_contiguous()):
            raise ValueError("split storage cohort vectors must cover batch on device")
    for scalar in (storage.live_rows, storage.proposal_batch):
        if (scalar.shape != (1,) or scalar.dtype != torch.int32
                or scalar.device != device or not scalar.is_contiguous()):
            raise ValueError("split storage replay stamps must be contiguous int32[1] on device")


class PreparedSplitProposalRound:
    """Proposal graph for split speculation: draft tokens, publish confidence, and retain state."""

    def __init__(self, source, prefix_limits, confidence_output, storage, *, name, packed_grammar_drafts=None):
        s = source
        o, b = s.owner, s.batch
        if s.width <= 1:
            raise ValueError("split proposal rounds require positive draft depth")
        if getattr(s, "sparse_verification", False):
            raise ValueError("split proposal rounds do not support sparse verification storage")
        _validate_prefix_limits(o, b, prefix_limits)
        _validate_confidence_output(o, s.width, confidence_output)
        device = o.pool.backing.device
        if (storage.candidates.shape[0] < b or storage.candidates.shape[1] < s.width
                or storage.probabilities.shape[0] < b or storage.probabilities.shape[1] < s.width - 1
                or storage.drafts.shape[0] < b or storage.drafts.shape[1] < s.width - 1):
            raise ValueError("split proposal storage must cover batch and proposal width")
        expected_prob_dtype = getattr(s, "probability_dtype", torch.float32)
        expected_scale_shape = getattr(s, "probability_scale_shape", None)
        if storage.probabilities.dtype != expected_prob_dtype:
            raise ValueError("split proposal storage probabilities dtype must match proposal source")
        if (storage.probability_block_scales is not None) != (expected_scale_shape is not None):
            raise ValueError("split proposal storage block scales must match proposal source")
        if expected_scale_shape is not None:
            bs = storage.probability_block_scales
            if (bs.ndim != 3 or bs.shape[0] < b or bs.shape[1] < s.width - 1
                    or bs.shape[2] != expected_scale_shape[2] or bs.dtype != torch.float32
                    or bs.device != device or not bs.is_contiguous()):
                raise ValueError("split proposal storage block scales must cover batch and proposal width")
        _validate_split_cohort_storage(storage, b, device)
        if packed_grammar_drafts is not None and (
                packed_grammar_drafts.shape != (b, s.width - 1)
                or packed_grammar_drafts.dtype != torch.int32
                or packed_grammar_drafts.device != prefix_limits.device
                or not packed_grammar_drafts.is_contiguous()
                or storage.drafts.shape[1] != s.width - 1
                or not storage.drafts.is_contiguous()
                or storage.drafts.dtype != torch.int64):
            raise ValueError("split grammar output must be contiguous int32[batch, proposal depth]")
        self.packed_grammar_drafts = packed_grammar_drafts
        self.source, self.prefix_limits = s, prefix_limits
        self.confidence_output, self.storage = confidence_output, storage
        confidence = torch.empty((b, s.width - 1), dtype=torch.float32, device=device)
        if getattr(o.weights.draft, "confidence_head", None) is not None:
            self.confidence_head = PreparedDraftConfidence(s, o.weights.draft.confidence_head, confidence,
                name=name + ".confidence_head", bias=getattr(o.weights.draft, "confidence_bias", None))
        else:
            if not getattr(s, "distribution_confidence", False):
                raise ValueError("split GPU proposal without a confidence head requires vocabulary-parallel distribution confidence")
            self.confidence_head = None
        if self.confidence_head is not None:
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            self.broadcast = PreparedBroadcast((confidence,), runtime=runtime, session=o.session,
                coordinator=o.collectives["coordinator"], name=name + ".confidence").functional(session=o.session)
        else:
            self.broadcast = None
        self._can_defer_early_prefetch = callable(getattr(s, "run_deferred_early_embed_prefetch", None))

    def __call__(self):
        s, st = self.source, self.storage
        o, batch, width, depth = s.owner, s.batch, s.width, s.width - 1
        slots = o.inputs.row_slot_ids[:batch].long()
        generations = o.inputs.row_generations[:batch]
        live_rows = o.inputs.live_rows.reshape(1)
        safe = slots.clamp(0, o.requests.capacity - 1)
        finished = ((slots >= 0) & (slots < o.requests.capacity)
            & (generations == o.requests.generation[safe]) & (o.requests.status[safe] == 2))
        submitted = (torch.arange(batch, device=slots.device) < live_rows) & ~finished
        o.inputs.query_lengths[:batch].copy_(self.prefix_limits[:batch])
        prob_dtype = getattr(s, "probability_dtype", torch.float32)
        scale_shape = getattr(s, "probability_scale_shape", None)
        write_direct = (
            st.probabilities.shape[1] == depth
            and st.probabilities.is_contiguous()
            and st.probabilities.dtype == prob_dtype
        )
        probabilities = (
            st.probabilities[:batch]
            if write_direct
            else torch.empty(s.probability_shape, dtype=prob_dtype, device=slots.device)
        )
        write_scales_direct = (
            scale_shape is not None
            and st.probability_block_scales is not None
            and st.probability_block_scales.shape[1] == depth
            and st.probability_block_scales.is_contiguous()
        )
        scale_kwargs = {}
        if scale_shape is not None:
            scale_kwargs["probability_block_scales"] = (
                st.probability_block_scales[:batch]
                if write_scales_direct
                else torch.empty(scale_shape, dtype=torch.float32, device=slots.device)
            )
        if getattr(self, "_can_defer_early_prefetch", False):
            proposal = s.propose(
                advance_rng=False,
                probabilities=probabilities,
                defer_early_embed_prefetch=True,
                **scale_kwargs,
            )
        else:
            proposal = s.propose(advance_rng=False, probabilities=probabilities, **scale_kwargs)
        s.commit_draft_rng(proposal=proposal)
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        source_valid = (proposal.active & torch.isfinite(confidence).all(1)
                        & (confidence >= 0).all(1) & (confidence <= 1).all(1))
        if self.broadcast is not None:
            self.broadcast((confidence,))
        confidence = confidence.masked_fill(~submitted[:, None], 0.)
        self.confidence_output.index_copy_(0, o.frame.to(torch.int64),
            torch.nn.functional.pad(confidence, (0, self.confidence_output.shape[2] - confidence.shape[1],
                0, self.confidence_output.shape[1] - batch)).unsqueeze(0))
        if not write_direct:
            st.probabilities[:batch, :depth].copy_(probabilities)
        if (st.probability_block_scales is not None
                and getattr(proposal, "probability_block_scales", None) is not None
                and not write_scales_direct):
            st.probability_block_scales[:batch, :depth].copy_(proposal.probability_block_scales)
        st.candidates[:batch, :width].copy_(proposal.candidates)
        if self.packed_grammar_drafts is None:
            st.drafts[:batch, :depth].copy_(proposal.drafts)
        else:
            count = batch * depth
            torch.library.wrap_triton(_publish_packed_grammar_drafts)[
                (triton.cdiv(count, _PUBLISH_DRAFTS_BLOCK),)
            ](
                proposal.drafts.contiguous(),
                st.drafts,
                self.packed_grammar_drafts,
                count,
                BLOCK=_PUBLISH_DRAFTS_BLOCK,
                num_warps=4,
            )
        st.valid[:batch, :depth].copy_(proposal.valid)
        st.before[:batch].copy_(proposal.before)
        st.active[:batch].copy_(proposal.active)
        st.confidence[:batch, :depth].copy_(confidence)
        st.slots[:batch].copy_(slots)
        st.generations[:batch].copy_(generations)
        st.submitted[:batch].copy_(submitted)
        st.source_valid[:batch].copy_(source_valid)
        st.live_rows.copy_(live_rows)
        # Invalidate any sibling catalog storage that aliases probabilities/scales so
        # cross-catalog interleaving cannot consume overwritten bytes.
        for sibling_batch in st.aliased_proposal_batches:
            sibling_batch.zero_()
        st.proposal_batch.fill_(batch)
        if st.tile_masses is not None and proposal.tile_masses is not None:
            st.tile_masses[:batch, :depth].copy_(proposal.tile_masses)
        if st.rotary_offsets is not None and proposal.rotary_offsets is not None:
            st.rotary_offsets[:batch].copy_(proposal.rotary_offsets)


class PreparedSplitVerifyRound:
    """Verification graph for split speculation: allocate causal prefixes and run target verify and commit."""

    def __init__(self, target, prefix_limits, storage, *, proposal_width, name):
        t = target
        o, b = t.owner, t.batch
        if proposal_width <= 1 or t.width <= 1:
            raise ValueError("split verify rounds require positive draft depth")
        if getattr(t, "sparse_verification", False):
            raise ValueError("split verify rounds do not support sparse verification storage")
        query_lengths = _validate_prefix_limits(o, b, prefix_limits)
        device = o.pool.backing.device
        if t.width > proposal_width:
            raise ValueError("split verify target width must not exceed proposal width")
        prop_d = proposal_width - 1
        if (storage.candidates.shape[0] < b or storage.candidates.shape[1] < proposal_width
                or storage.probabilities.shape[0] < b or storage.probabilities.shape[1] < prop_d
                or storage.drafts.shape[0] < b or storage.drafts.shape[1] < prop_d
                or storage.confidence.ndim != 2 or storage.confidence.shape[0] < b
                or storage.confidence.shape[1] < prop_d or storage.confidence.dtype != torch.float32
                or storage.confidence.device != device or storage.confidence.stride(0) <= 0
                or storage.confidence.stride(1) != 1):
            raise ValueError("split verify storage must cover batch and proposal width")
        expected_prob_dtype = getattr(t, "probability_dtype", torch.float32)
        expected_scale_shape = getattr(t, "probability_scale_shape", None)
        if storage.probabilities.dtype != expected_prob_dtype:
            raise ValueError("split verify storage probabilities dtype must match target")
        if (storage.probability_block_scales is not None) != (expected_scale_shape is not None):
            raise ValueError("split verify storage block scales must match target")
        if expected_scale_shape is not None:
            bs = storage.probability_block_scales
            if (bs.ndim != 3 or bs.shape[0] < b or bs.shape[1] < prop_d
                    or bs.shape[2] != expected_scale_shape[2] or bs.dtype != torch.float32
                    or bs.device != device or not bs.is_contiguous()):
                raise ValueError("split verify storage block scales must cover batch and proposal width")
        _validate_split_cohort_storage(storage, b, device)
        self.target, self.prefix_limits, self.storage = t, prefix_limits, storage
        self.proposal_width = proposal_width
        validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
        self.validation_shape = tuple(validation_input.shape)
        self.validation = PreparedAllReduce(validation_input, torch.empty_like(validation_input),
            runtime=o.collectives["runtime"], coordinator=o.collectives["coordinator"],
            session=o.session, name=name + ".allocation_validation").functional(session=o.session)
        self.world = (
            1
            if getattr(self.validation, "single", o.collectives["runtime"] is None)
            else o.weights.shard.world_size
        )
        admitted = torch.empty((b,), dtype=torch.bool, device=device)
        self.allocator = PreparedCausalPrefixAllocation(
            storage.confidence[:b, :prop_d],
            storage.slots[:b],
            storage.submitted[:b],
            storage.source_valid[:b],
            prefix_limits[:b],
            query_lengths,
            admitted,
            token_capacity=t.target_token_capacity,
            request_capacity=o.requests.capacity,
        ).functional()

    def __call__(self):
        t, st = self.target, self.storage
        o, batch, prop_d = t.owner, t.batch, self.proposal_width - 1
        cur_slots = o.inputs.row_slot_ids[:batch].long()
        cur_generations = o.inputs.row_generations[:batch]
        cur_live = o.inputs.live_rows.reshape(1)
        active_rows = torch.arange(batch, device=cur_slots.device) < cur_live
        safe = cur_slots.clamp(0, o.requests.capacity - 1)
        finished = ((cur_slots >= 0) & (cur_slots < o.requests.capacity)
            & (cur_generations == o.requests.generation[safe]) & (o.requests.status[safe] == 2))
        cur_submitted = active_rows & ~finished
        # Fail closed unless this verify launch consumes an immediately preceding proposal for the same cohort.
        cohort_match = (
            (st.proposal_batch == batch).all()
            & (st.live_rows == cur_live).all()
            & (st.submitted[:batch] == cur_submitted).all()
            & (
                ~active_rows
                | ((st.slots[:batch] == cur_slots) & (st.generations[:batch] == cur_generations))
            ).all()
        )
        st.proposal_batch.zero_()
        confidence = st.confidence[:batch, :prop_d]
        slots = cur_slots
        submitted = cur_submitted
        source_valid = st.source_valid[:batch] & cohort_match
        admitted = self.allocator(confidence, slots, submitted, source_valid,
            self.prefix_limits[:batch], o.inputs.query_lengths[:batch])
        validation = torch.zeros(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
        validation[0, :batch].copy_(admitted)
        agreement = self.validation(validation)
        admitted = admitted & (~submitted | (agreement[0, :batch] == self.world)).all()
        o.inputs.query_lengths[:batch].copy_(torch.where(admitted, o.inputs.query_lengths[:batch], 0))
        eff_w, eff_d = t.width, t.width - 1
        candidates = st.candidates[:batch, :eff_w].contiguous()
        drafts = st.drafts[:batch, :eff_d].contiguous()
        valid = st.valid[:batch, :eff_d].contiguous()
        probabilities = st.probabilities[:batch, :eff_d].contiguous()
        tile_masses = None if st.tile_masses is None else st.tile_masses[:batch, :eff_d].contiguous()
        prob_block_scales = (
            None
            if st.probability_block_scales is None
            else st.probability_block_scales[:batch, :eff_d].contiguous()
        )
        proposal_confidence = confidence[:, :eff_d].contiguous()
        rotary_offsets = None if st.rotary_offsets is None else st.rotary_offsets[:batch]
        proposal = DraftProposalState(
            before=st.before[:batch],
            active=st.active[:batch] & admitted,
            candidates=candidates,
            drafts=drafts,
            valid=valid,
            base_offset=None,
            metadata=None,
            features=None,
            rotary_offsets=rotary_offsets,
            tile_masses=tile_masses,
            confidence=proposal_confidence,
            probability_block_scales=prob_block_scales,
        )
        return t.verify(admitted, probabilities=probabilities, proposal=proposal)
