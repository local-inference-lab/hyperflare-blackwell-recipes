# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Parallel draft proposals, stochastic target verification and accepted-state commits."""

from collections.abc import Mapping
from dataclasses import dataclass
import inspect

import torch

from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
from hyperflare_recipes.components.collectives import PreparedAllReduce
from .draft_sampling import (
    DRAFT_CANDIDATES,
    PreparedDraftBlockBroadcast,
    PreparedDraftDistribution,
    can_fused_lattice_draft_walk,
    can_fused_selector_draft_walk,
    can_prepare_fused_selector_walk,
    fused_lattice_draft_walk,
    fused_selector_draft_walk,
)
from .paged_batch import Metadata, prepare_batch, row_rotary_offsets
from .speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
)
from ignition.components.state import save_hidden


def _supports_compact_logits(decoder_factory) -> bool:
    try:
        return "compact_logits" in inspect.signature(decoder_factory).parameters
    except (TypeError, ValueError):
        return False


def _accepts_head_chunk_rows(decoder_factory) -> bool:
    try:
        return "head_chunk_rows" in inspect.signature(decoder_factory).parameters
    except (TypeError, ValueError):
        return False


def _dense_head_chunk_batch(batch: int, width: int) -> int | None:
    """Choose a batch chunk size for dense full-vocab verification (0-ULP bit-exact >=128 rows)."""
    total = batch * width
    if total <= 256 or batch <= 1:
        return None
    target_rows = 512 if total >= 1536 else 256
    best = None
    for cb in range(1, batch):
        if batch % cb == 0:
            rows = cb * width
            if 128 <= rows <= target_rows:
                best = cb
    return best


def _speculative_filter_batch(rows: int, width: int, *, compact: bool) -> int | None:
    """Bound speculative probability-filter workspace rows to <= 256 without slicing below 1."""
    if compact:
        return 256 if rows > 256 else None
    return max(1, 256 // width) if rows * width > 256 else None


def _draft_accepts_param(draft_factory, param_name: str) -> bool:
    try:
        return param_name in inspect.signature(draft_factory).parameters
    except (TypeError, ValueError):
        return False


def _draft_survival_table(
    confidence: torch.Tensor | None,
    *,
    batch: int,
    max_depth: int | None = None,
) -> torch.Tensor | None:
    if confidence is None or confidence.ndim != 2 or confidence.shape[0] != batch:
        return None
    conf = confidence if max_depth is None else confidence[:, :max_depth]
    ones = torch.ones((batch, 1), dtype=torch.float32, device=confidence.device)
    cum = torch.cumprod(conf.float().clamp(0.0, 1.0), dim=1)
    return torch.cat((ones, 0.75 + 0.25 * cum), dim=1)


def align_proposal_draft_surv(
    confidence: torch.Tensor | None,
    *,
    batch: int,
    width: int,
    active: torch.Tensor | None = None,
    query_lengths: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Build per-token confidence-prioritized survival weights for propose()-stage early prefetch.

    Every admitted token executes in MoE verification (cannot be starved below threshold without
    causing a synchronous demand stall), so admitted positions receive ``0.75 + 0.25 * cum_conf``
    (exact ``1.0`` at position 0, priority-ordered by live draft confidence across draft depths)
    while inactive or unadmitted positions receive ``0.0``.
    """
    if width <= 1 or batch * width > 8:
        return None
    weights = _draft_survival_table(confidence, batch=batch, max_depth=width - 1)
    if weights is None:
        return None
    if weights.shape[1] < width:
        weights = torch.nn.functional.pad(weights, (0, width - weights.shape[1]), value=0.0)
    if active is not None:
        weights = torch.where(active[:, None], weights, weights.new_zeros(()))
    if query_lengths is not None:
        cols = torch.arange(width, device=weights.device, dtype=torch.int64)[None, :]
        admitted_col = cols < query_lengths[:batch].to(torch.int64)[:, None]
        weights = torch.where(admitted_col, weights, weights.new_zeros(()))
    return weights.reshape(batch * width).contiguous()


def gather_packed_draft_surv(
    confidence: torch.Tensor | None,
    metadata: Metadata,
    *,
    batch: int,
) -> torch.Tensor | None:
    """Gather packed per-token confidence-prioritized survival weights aligned with ``metadata``."""
    t_pack = int(metadata.positions.shape[0])
    if t_pack <= 0 or t_pack > 8:
        return None
    surv_table = _draft_survival_table(confidence, batch=batch)
    if surv_table is None:
        return None
    req = metadata.requests.long().clamp(0, batch - 1)
    col = (
        torch.arange(t_pack, device=surv_table.device, dtype=torch.int64)
        - metadata.query_start_loc[req].long()
    ).clamp(0, surv_table.shape[1] - 1)
    gathered = surv_table[req, col]
    valid = metadata.positions >= 0
    return torch.where(valid, gathered, gathered.new_zeros(())).contiguous()


def _head_hidden_3d(
    features: Mapping[str, torch.Tensor] | None,
    *,
    batch: int,
) -> torch.Tensor | None:
    if not isinstance(features, Mapping):
        return None
    hh = features.get("head_hidden")
    if hh is None:
        return None
    if hh.ndim == 2:
        if hh.shape[0] % batch != 0:
            return None
        return hh.view(batch, -1, hh.shape[-1])
    if hh.ndim == 3 and hh.shape[0] == batch:
        return hh
    return None


def align_proposal_draft_ctx(
    features: Mapping[str, torch.Tensor] | None,
    *,
    batch: int,
    width: int,
    logit_offset: int,
    active: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Align proposal ``head_hidden`` to dense ``(batch * width, hidden)`` verification columns."""
    hh = _head_hidden_3d(features, batch=batch)
    if hh is None:
        return None
    cols = torch.arange(width, device=hh.device, dtype=torch.int64)
    src_col = (cols - 1 + logit_offset).clamp(0, hh.shape[1] - 1)
    aligned = hh[:, src_col]
    if active is not None:
        aligned = torch.where(active[:, None, None], aligned, aligned.new_zeros(()))
    return aligned.reshape(batch * width, hh.shape[-1]).contiguous()


def gather_packed_draft_ctx(
    features: Mapping[str, torch.Tensor] | None,
    metadata: Metadata,
    *,
    batch: int,
    logit_offset: int,
) -> torch.Tensor | None:
    """Gather packed verification draft context rows aligned with ``metadata``."""
    hh = _head_hidden_3d(features, batch=batch)
    if hh is None:
        return None
    t_pack = int(metadata.positions.shape[0])
    req = metadata.requests.long()
    col = torch.arange(t_pack, device=hh.device, dtype=torch.int64) - metadata.query_start_loc[req].long()
    src_col = (col - 1 + logit_offset).clamp(0, hh.shape[1] - 1)
    gathered = hh[req, src_col]
    valid = metadata.positions >= 0
    return torch.where(valid[:, None], gathered, gathered.new_zeros(()))


def prepare_sampling_broadcasts(proposals, verification, *, collectives, session, name, result_runtime=None):
    """Synchronize proposals before dependent work and acceptance before state commits."""
    operations = [(f"proposal{index}", proposal) for index, proposal in enumerate(proposals)]
    if verification is not None:
        operations.append(("acceptance", verification))
    runtime = collectives["vocabulary_runtime"] if result_runtime is None else result_runtime
    for suffix, operation in operations:
        operation.prepare_broadcast(runtime=runtime, session=session,
            coordinator=collectives["coordinator"], name=f"{name}.{suffix}")


def _can_fuse_markov_proposals(
    owner,
    batch: int,
    width: int,
    *,
    sparse_verification: bool,
    vocabulary_parallel: bool,
    selector=None,
    has_markov: bool = True,
) -> bool:
    """Return True when full-vocabulary Markov proposals can run in fused Triton kernels."""
    from .markov_sampling import RowScaledFP8MarkovWeight

    draft_weights = getattr(getattr(owner, "weights", None), "draft", None)
    head = getattr(draft_weights, "markov_head", None)
    return bool(
        not sparse_verification
        and not vocabulary_parallel
        and (batch == 1 or batch % 2 == 0)
        and width > 1
        and getattr(owner, "block_proposal_broadcast", False)
        and getattr(owner, "markov_runtime", None) is None
        and selector is None
        and has_markov
        and (
            (isinstance(head, torch.Tensor) and head.dtype == torch.bfloat16 and head.is_contiguous())
            or isinstance(head, RowScaledFP8MarkovWeight)
        )
    )


@dataclass(frozen=True)
class DraftProposalState:
    before: torch.Tensor
    active: torch.Tensor
    candidates: torch.Tensor
    drafts: torch.Tensor
    valid: torch.Tensor
    base_offset: torch.Tensor | None = None
    metadata: Metadata | None = None
    features: dict[str, torch.Tensor] | None = None
    # Each row's rotary offset from its token index, for a pool that declares the region.
    rotary_offsets: torch.Tensor | None = None
    tile_masses: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    support_ids: torch.Tensor | None = None
    support_probabilities: torch.Tensor | None = None
    early_embed_prefetched: bool = False
    probability_block_scales: torch.Tensor | None = None


class PreparedParallelDraftRound:
    """Prepare verification and optionally its draft generator.

    A target-only forward receives proposals from its enclosing captured round;
    it allocates no draft decoder, Markov projection, or proposal samplers.
    """

    sparse_verification = False
    use_compact_target_logits: bool = False

    def __init__(self, owner, batch, width, name, *, generate_proposals=True, proposal_only=False,
                 target_token_capacity=None, forwards=None, verification_dummy=None, draft_backbone=None,
                 reported_verification_width=None, packed_grammar_mask=None):
        self.owner, self.batch, self.width = owner, batch, width
        self.vocabulary_parallel = getattr(owner, "vocabulary_parallel_sampling", False)
        vocabulary_top_k = getattr(owner, "vocabulary_top_k", None)
        if vocabulary_top_k is not None:
            if self.vocabulary_parallel:
                raise ValueError("vocabulary_top_k and vocabulary_parallel_sampling are mutually exclusive")
            if type(vocabulary_top_k) is not int or not 1 <= vocabulary_top_k <= 64:
                raise ValueError("vocabulary_top_k must be an integer in [1, 64]")
        self.vocabulary_top_k = vocabulary_top_k
        self.sparse_verification = vocabulary_top_k is not None
        if packed_grammar_mask is not None and (self.sparse_verification or generate_proposals or proposal_only):
            raise ValueError(
                "packed grammar masks require a full-vocabulary or vocabulary-parallel verification-only round"
            )
        self.packed_grammar_mask = packed_grammar_mask
        self.name = name
        self.verification_dummy = verification_dummy
        tokens = batch * width if target_token_capacity is None else target_token_capacity
        if (type(tokens) is not int or not batch <= tokens <= batch * width
                or (proposal_only and target_token_capacity is not None)):
            raise ValueError("packed verification capacity must cover the request batch within its prefix bounds")
        if reported_verification_width is not None and (
            type(reported_verification_width) is not int
            or reported_verification_width < width
            or proposal_only
        ):
            raise ValueError("reported_verification_width must be an integer >= width on target rounds")
        self.reported_verification_width = reported_verification_width
        self.target_token_capacity = tokens
        self.generate_proposals = generate_proposals
        self.proposal_only = proposal_only
        o, b, w = owner, batch, width
        device, blocks = o.pool.backing.device, o.inputs.page_tables.shape[1]
        forwards = o.forwards if forwards is None else forwards
        self.rows = torch.arange(b, device=device)
        self.draft_positions = torch.arange(w - 1, device=device) if self.vocabulary_parallel else None
        self.metadata = Metadata.allocate(
            tokens, b, blocks, device, samples=b * w, max_query_tokens=w,
            steering=getattr(o.inputs, "steering_scales", None) is not None,
        )
        from .parallel import TensorParallelShard

        batch_shard = TensorParallelShard(0, 1) if o.collectives["runtime"] is None else o.weights.shard
        self.validator = prepare_batch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device),
            mode="decode",
            shard=batch_shard,
            pool=o.pool,
            verification_width=w,
            target_token_capacity=tokens,
            page_tokens=o.page_tokens,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            session=o.session,
            name=name + ".validation",
        )
        local_full_vocab = (
            not self.vocabulary_parallel
            and not self.sparse_verification
            and o.collectives.get("runtime") is None
            and o.collectives.get("vocabulary_runtime") is None
        )
        request_compact_target_logits = (
            not proposal_only
            and not self.sparse_verification
            and tokens < b * w
            and _supports_compact_logits(forwards.decoder)
        )
        self.target_chunk_batch = (
            _dense_head_chunk_batch(b, w)
            if (
                local_full_vocab
                and getattr(o, "result_runtime", None) is None
                and not proposal_only
                and not request_compact_target_logits
                and tokens == b * w
                and device.type == "cuda"
                and _accepts_head_chunk_rows(forwards.decoder)
            )
            else None
        )
        self.use_inplace_compact_target = False
        self.staged_logprobs = None
        self.decoder = None if proposal_only else forwards.decoder(
            o.weights,
            o.tables,
            o.scratch.rows(tokens, b * w),
            self.metadata,
            o.pool,
            mode="decode" if w == 1 else "verify",
            session=o.session,
            name=name + ".target",
            workspace=o.workspace,
            **o.collectives,
            **({"vocabulary_parallel": True} if (self.vocabulary_parallel or self.sparse_verification) else {}),
            **({"compact_logits": True} if request_compact_target_logits else {}),
            **({"head_chunk_rows": self.target_chunk_batch * w} if self.target_chunk_batch is not None else {}),
        )
        self.use_compact_target_logits = bool(not proposal_only and getattr(self.decoder, "compact_logits", False))
        self.use_compact_target_probs = False
        self.context = None if proposal_only else forwards.context(
            o.weights,
            self.decoder.auxiliary,
            self.metadata,
            o.pool,
            session=o.session,
            name=name + ".context",
            workspace=o.workspace,
        )
        block = o.block_size
        self.draft_metadata = Metadata.allocate(b * block, b, blocks, device, samples=b * block)
        if w == 1 or not generate_proposals:
            self.draft = None
        else:
            draft_extra = {}
            if _draft_accepts_param(forwards.draft, "logit_slice"):
                draft_extra["logit_slice"] = (o.logit_offset, o.logit_offset + w - 1)
            if draft_backbone is not None and _draft_accepts_param(forwards.draft, "backbone"):
                draft_extra["backbone"] = draft_backbone
            self.draft = forwards.draft(
                o.weights,
                o.draft_scratch.rows(b * block, b * block),
                self.draft_metadata,
                o.pool,
                session=o.session,
                name=name + ".draft",
                workspace=o.workspace,
                **o.collectives,
                **({"vocabulary_parallel": True} if self.vocabulary_parallel else {}),
                **draft_extra,
            )
        self.selector = getattr(self.draft, "selector", None)
        self.draft_inputs = torch.full(
            (b, block), o.weights.config.draft.noise_token, dtype=torch.int64, device=device
        )
        self.markov_token = torch.zeros(b, dtype=torch.int64, device=device)
        self.markov = (
            None
            if self.draft is None or o.forwards.markov is None or self.vocabulary_parallel
            else o.forwards.markov(
                o.weights,
                self.markov_token,
                runtime=o.markov_runtime,
                coordinator=o.collectives["coordinator"],
                session=o.session,
                name=name + ".markov",
            )
        )
        self.recurrent = getattr(self.draft, "recurrent", None)
        if self.draft is not None and self.vocabulary_parallel and self.recurrent is None:
            from .dspark import PreparedMarkovEmbedding

            self.markov = PreparedMarkovEmbedding(o.weights, self.markov_token,
                                                  session=o.session, name=name + ".markov")
        self.shortlisted_selector = (self.selector if self.markov is None
            and callable(getattr(self.selector, "prepare_shortlists", None)) else None)
        pre_sliced = bool(getattr(self.draft, "logit_pre_sliced", False))
        selector_pre_sliced = bool(getattr(self.draft, "selector_pre_sliced", False))
        if selector_pre_sliced and not pre_sliced:
            raise ValueError("pre-sliced selector features require pre-sliced draft logits")
        if pre_sliced and (
            ((self.selector is not None or self.shortlisted_selector is not None) and not selector_pre_sliced)
            or (getattr(self.draft, "shortlist_output", False)
                and (self.shortlisted_selector is None or not selector_pre_sliced))
        ):
            raise ValueError("pre-sliced draft logits cannot be combined with unsliced proposal selectors or shortlists")
        self.before = torch.zeros(b, dtype=torch.int64, device=device)
        self.active = torch.zeros(b, dtype=torch.bool, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)

        from .markov_sampling import MARKOV_SCALE_BLOCK

        local_vocab = o.scratch.local_logits.shape[-1] if self.vocabulary_parallel else o.requests.vocab_size
        can_fuse_markov = self._can_fuse_markov()
        self.block_scaled_probabilities = bool(
            getattr(o, "block_scaled_probabilities", False) and can_fuse_markov
        )
        self.probability_dtype = torch.bfloat16 if self.block_scaled_probabilities else torch.float32
        self.probability_scale_shape = (
            (b, w - 1, (local_vocab + MARKOV_SCALE_BLOCK - 1) // MARKOV_SCALE_BLOCK)
            if self.block_scaled_probabilities
            else None
        )
        self.probability_shape = (b, w - 1, local_vocab)
        self.draft_mass_shape = (b, w - 1, (local_vocab + 255) // 256)
        self.target_mass_shape = (b, w, (local_vocab + 255) // 256)
        self.logits = (torch.zeros((b, 1, local_vocab), dtype=torch.float32, device=device)
                       if generate_proposals and not self.vocabulary_parallel else None)
        self.probabilities = (None if self.sparse_verification
                              else torch.zeros(self.probability_shape, dtype=self.probability_dtype, device=device))
        self.probability_block_scales = (
            torch.zeros(self.probability_scale_shape, dtype=torch.float32, device=device)
            if self.block_scaled_probabilities
            else None
        )
        self.draft_tile_masses = (torch.zeros(self.draft_mass_shape, dtype=torch.float32, device=device)
                                  if self.vocabulary_parallel else None)
        self.distribution_confidence = (self.vocabulary_parallel and self.draft is not None
                                        and getattr(o.weights.draft, "confidence_head", None) is None)
        self.draft_confidence = (torch.zeros((b, w - 1), dtype=torch.float32, device=device)
                                 if self.distribution_confidence else None)
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.seed, self.offset, self.base_offset, self.sampled = (
            torch.zeros_like(self.before) for _ in range(4)
        )
        self.operations = None
        self.proposal_block = None
        self.full_proposal = None

    def _can_fuse_markov(self) -> bool:
        """Return whether this round (or its paired proposal round) fuses Markov proposals."""
        return _can_fuse_markov_proposals(
            self.owner,
            self.batch,
            self.width,
            sparse_verification=self.sparse_verification,
            vocabulary_parallel=self.vocabulary_parallel,
            selector=self.selector if self.generate_proposals else None,
            has_markov=(
                self.markov is not None
                if self.generate_proposals
                else getattr(getattr(self.owner, "forwards", None), "markov", None) is not None
            ),
        )

    def prepare(self):
        if self.operations is not None:
            return
        o, b, w = self.owner, self.batch, self.width
        if self.vocabulary_parallel:
            self._prepare_vocabulary_parallel()
            return
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        device = o.requests.histogram.device
        sparse_verification = self.sparse_verification
        compact_target = self.use_compact_target_logits
        compact_target_probs = False
        compact_target_logits = None
        if self.proposal_only:
            target = None
        elif sparse_verification:
            from .vocabulary_topk import PreparedVocabularyTopKDistributions

            target_local_logits = self.decoder.local_logits.view(b, w, -1)
            local_v = target_local_logits.shape[-1]
            start = o.weights.shard.rank * local_v
            topk_runtime = getattr(o, "target_topk_runtime", None)
            if o.weights.shard.world_size > 1 and topk_runtime is None:
                raise ValueError("distributed vocabulary_top_k verification requires target_topk_runtime")
            target = PreparedVocabularyTopKDistributions(
                target_local_logits,
                *args,
                self.drafts,
                start=start,
                runtime=topk_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=self.name + ".target",
                max_top_k=self.vocabulary_top_k,
                token_limits=o.inputs.query_lengths[:b],
                workspace=None,
            )
        else:
            local_logits = getattr(self.decoder, "local_logits", None)
            compact_target_probs = bool(
                compact_target
                and local_logits is not None
                and local_logits.ndim == 2
                and tuple(local_logits.shape) == (self.target_token_capacity, o.requests.vocab_size)
            )
            self.use_compact_target_probs = compact_target_probs
            chunk_batch = getattr(self, "target_chunk_batch", None)
            if (
                compact_target
                or chunk_batch is None
                or getattr(self.decoder, "head_chunk_rows", None) != chunk_batch * w
                or local_logits is None
                or tuple(local_logits.shape) != (chunk_batch * w, o.requests.vocab_size)
                or local_logits.dtype != torch.float32
            ):
                chunk_batch = None
            self.target_chunk_batch = chunk_batch
            self.use_inplace_compact_target = False
            self.staged_logprobs = None
            if compact_target_probs:
                compact_target_logits = local_logits
                private_check = getattr(o, "study_width", None) is not None
                head_weight = getattr(self.decoder, "head_weight", None)
                use_inplace_compact = bool(
                    device.type == "cuda"
                    and compact_target_logits.dtype == torch.float32
                    and (
                        private_check
                        or (
                            isinstance(head_weight, torch.Tensor)
                            and head_weight.dtype == torch.bfloat16
                            and head_weight.is_contiguous()
                        )
                    )
                )
                self.use_inplace_compact_target = use_inplace_compact
                filter_batch = _speculative_filter_batch(self.target_token_capacity, w, compact=True)
                target = PreparedSpeculativeDistributions(
                    compact_target_logits, *args, self.drafts,
                    packed_grammar_mask=self.packed_grammar_mask,
                    token_limits=o.inputs.query_lengths[:b],
                    workspace=None,
                    filter_batch=filter_batch,
                    compact_batch=b,
                    compact_width=w,
                    token_requests=self.metadata.requests,
                    query_start_loc=self.metadata.query_start_loc,
                    sample_indices=self.metadata.sample_indices,
                    sample_limits=self.metadata.lengths,
                    inplace_probabilities=use_inplace_compact,
                )
            elif compact_target:
                filter_batch = _speculative_filter_batch(b, w, compact=False)
                target = PreparedSpeculativeDistributions(
                    self.decoder.scratch.logits, *args, self.drafts,
                    packed_grammar_mask=self.packed_grammar_mask,
                    token_limits=o.inputs.query_lengths[:b],
                    sample_indices=self.metadata.sample_indices,
                    batch=b, width=w,
                    workspace=None,
                    filter_batch=filter_batch,
                )
            elif chunk_batch is not None:
                filter_batch = _speculative_filter_batch(chunk_batch, w, compact=False)
                target = PreparedSpeculativeDistributions(
                    local_logits.view(chunk_batch, w, -1), *args, self.drafts,
                    packed_grammar_mask=self.packed_grammar_mask,
                    token_limits=o.inputs.query_lengths[:b],
                    workspace=None,
                    filter_batch=filter_batch,
                    chunk_batch=chunk_batch,
                )
            else:
                filter_batch = _speculative_filter_batch(b, w, compact=False)
                target = PreparedSpeculativeDistributions(
                    self.decoder.scratch.logits.view(b, w, -1), *args, self.drafts,
                    packed_grammar_mask=self.packed_grammar_mask,
                    token_limits=o.inputs.query_lengths[:b],
                    workspace=None,
                    filter_batch=filter_batch,
                )
        head = getattr(getattr(o.weights, "draft", None), "markov_head", None)

        # Full-vocabulary transition fusion shares transition weight loads across b=1 and even batches.
        fuse_markov = self.generate_proposals and self._can_fuse_markov()
        use_block_scaled = bool(getattr(self, "block_scaled_probabilities", False))
        use_compact_walk = (
            sparse_verification and not self.proposal_only and w > 1 and self.generate_proposals
            and not fuse_markov and getattr(o, "block_proposal_broadcast", False)
            and o.markov_runtime is None and self.markov is None and self.draft is not None
            and getattr(self.draft, "shortlist_output", False)
            and type(self.shortlisted_selector) is PreparedCandidateSelector
            and can_prepare_fused_selector_walk(self.shortlisted_selector, b, w - 1, o.requests)
        )
        proposal_count = (
            min(w - 1, self.target_token_capacity - 1)
            if not self.proposal_only and self.target_token_capacity < b * w
            else w - 1
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.logits, *args, self.drafts, prefix_offset=i,
                seed=self.seed, offset=self.offset, sampled=self.sampled, workspace=None,
            )
            for i in range(proposal_count if self.generate_proposals and not fuse_markov and not use_compact_walk else 0)
        )
        if target is not None:
            target.prepare()
        draft_logits_example = None
        shortlist_example = None
        shortlist_scores_example = None
        direct_shortlist = (self.shortlisted_selector is not None
                            and self.shortlisted_selector.top_k <= DRAFT_CANDIDATES
                            and callable(getattr(self.shortlisted_selector, "score_shortlist", None)))
        pre_sliced = bool(getattr(self.draft, "logit_pre_sliced", False))
        if self.draft is not None and (proposals or fuse_markov):
            if getattr(self.draft, "shortlist_output", False):
                if not direct_shortlist or fuse_markov:
                    raise ValueError("shortlist-only draft output requires direct shortlist proposal scoring")
            else:
                draft_logits_example = torch.empty(self.draft.logit_shape, dtype=self.draft.logit_dtype,
                                                   device=self.owner.requests.histogram.device)
            if self.shortlisted_selector is not None:
                device = self.owner.requests.histogram.device
                shortlist_positions = w - 1 if pre_sliced else self.draft_inputs.shape[1]
                shortlist_example = torch.empty((b, shortlist_positions, self.shortlisted_selector.top_k),
                                                dtype=torch.int64, device=device)
                if direct_shortlist:
                    shortlist_scores_example = torch.empty(
                        (b, self.shortlisted_selector.top_k),
                        dtype=torch.float32, device=device)
        markov_bias_example = None
        if proposals and self.markov is not None and self.draft is not None and self.selector is None:
            markov_dtype = getattr(self.markov, "logit_dtype", None)
            if markov_dtype is None:
                markov_logits = getattr(self.markov, "logits", None)
                markov_dtype = torch.float32 if markov_logits is None else markov_logits.dtype
            markov_bias_example = torch.empty((b, o.requests.vocab_size),
                dtype=markov_dtype, device=self.owner.requests.histogram.device)
        for index, proposal in enumerate(proposals):
            step_index = index if pre_sliced else index + o.logit_offset
            if direct_shortlist:
                proposal.bind_shortlist_scores(shortlist_scores_example,
                                               shortlist_example[:, step_index])
            elif self.shortlisted_selector is not None and self.shortlisted_selector.top_k <= DRAFT_CANDIDATES:
                proposal.bind_shortlist(shortlist_example[:, step_index])
            elif self.draft is not None and self.selector is None:
                if pre_sliced:
                    proposal.bind_logits(draft_logits_example.view(b, w - 1, -1)[:, index], markov_bias_example)
                else:
                    block = self.draft_inputs.shape[1]
                    proposal.bind_logits(draft_logits_example.view(b, block, -1)[:, index + o.logit_offset],
                        markov_bias_example)
            proposal.prepare()
        if fuse_markov:
            from .markov_sampling import PreparedMarkovProposals, PreparedDraftTokenBroadcast

            if getattr(self.draft, "logit_pre_sliced", False):
                base = draft_logits_example.view(b, w - 1, -1)
            else:
                base = draft_logits_example.view(b, -1, draft_logits_example.shape[-1])[:, o.logit_offset:o.logit_offset + w - 1]
            markov_kwargs = (
                {"block_scales": self.probability_block_scales}
                if use_block_scaled
                else {}
            )
            self.full_proposal = PreparedMarkovProposals(base, o.weights.draft.markov_embedding, head,
                self.markov_token, self.drafts, self.probabilities, self.valid, o.requests,
                o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows,
                self.seed, self.base_offset, workspace=None,
                proposal_capacity=min(w - 1, self.target_token_capacity - 1),
                **markov_kwargs)
            self.full_proposal.prepare()
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            self.proposal_block = PreparedDraftTokenBroadcast(self.drafts, self.valid, self.sampled,
                runtime=runtime, session=o.session, coordinator=o.collectives["coordinator"],
                name=self.name + ".proposal_tokens")
        broadcast_proposals = proposals
        if (proposals or use_compact_walk) and getattr(o, "block_proposal_broadcast", False):
            if o.markov_runtime is not None:
                raise ValueError("block proposal broadcast requires replicated proposal work")
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            support_width = self.shortlisted_selector.top_k if use_compact_walk else DRAFT_CANDIDATES
            self.proposal_block = PreparedDraftBlockBroadcast(
                proposals, self.drafts, self.probabilities, self.valid, self.sampled,
                runtime=runtime, session=o.session, coordinator=o.collectives["coordinator"],
                name=self.name + ".proposal_block",
                write_dense=not sparse_verification,
                support_width=support_width,
                compact=use_compact_walk)
            broadcast_proposals = ()
        elif (proposals or use_compact_walk) and sparse_verification:
            raise ValueError("vocabulary_top_k verification with proposals requires block_proposal_broadcast")
        if self.proposal_only:
            prepare_sampling_broadcasts(broadcast_proposals, None, collectives=o.collectives, session=o.session,
                                        name=self.name,
                                        result_runtime=getattr(o, "result_runtime", None))
            self.operations = None, proposals, None, None
            self._release_examples()
            return
        from .speculation import PreparedSpeculativeStateCommit

        private = getattr(o, "study_width", None) is not None
        commit_type = PreparedSpeculativeStateCommit if private else PreparedSpeculativeCommit
        if sparse_verification:
            from .vocabulary_logprobs import PreparedVocabularyParallelLogprobs
            from .vocabulary_topk import PreparedSparseChainVerification

            draft_support_width = (
                self.proposal_block.support_width if self.proposal_block is not None else DRAFT_CANDIDATES
            )
            draft_support_ids_ex = torch.zeros((b, w - 1, draft_support_width), dtype=torch.int64, device=device)
            draft_support_probs_ex = torch.zeros((b, w - 1, draft_support_width), dtype=torch.float32, device=device)
            verify = PreparedSparseChainVerification(
                draft_support_ids_ex,
                draft_support_probs_ex,
                self.drafts,
                target.ids,
                target.probabilities,
                *args,
                rng=o.rng,
                draft_valid=self.valid,
                target_valid=target.valid,
                token_limits=o.inputs.query_lengths[:b],
                workspace=None,
            )
            verify.prepare()
            logprobs = None
            if not private:
                logprob_runtime = getattr(o, "logprob_runtime", None)
                if o.weights.shard.world_size > 1 and logprob_runtime is None:
                    raise ValueError("distributed vocabulary_top_k verification requires logprob_runtime")
                logprobs = PreparedVocabularyParallelLogprobs(
                    target_local_logits,
                    o.completion,
                    o.inputs.row_slot_ids[:b],
                    o.inputs.row_generations[:b],
                    o.inputs.live_rows,
                    o.frame,
                    vocabulary=o.requests.vocab_size,
                    offset=start,
                    runtime=logprob_runtime,
                    session=o.session,
                    coordinator=o.collectives["coordinator"],
                    name=self.name + ".logprobs",
                )
            commit_logits = None
            commit_logprobs = logprobs
        else:
            chunk_batch = getattr(self, "target_chunk_batch", None)
            use_inplace_compact = bool(getattr(self, "use_inplace_compact_target", False))
            verify_index_kwargs = (
                dict(sample_indices=self.metadata.sample_indices, sample_limits=self.metadata.lengths)
                if compact_target_probs else ({} if chunk_batch is None else dict(chunk_batch=chunk_batch))
            )
            if use_block_scaled:
                verify_index_kwargs["draft_block_scales"] = self.probability_block_scales
            verify = PreparedStochasticVerification(
                self.probabilities,
                self.drafts,
                target.probabilities,
                *args,
                rng=o.rng,
                draft_valid=self.valid,
                target_valid=target.valid,
                token_limits=o.inputs.query_lengths[:b],
                workspace=None,
                dummy=self.verification_dummy,
                **verify_index_kwargs,
            )
            verify.prepare()
            prepare_sampling_broadcasts(broadcast_proposals, verify, collectives=o.collectives, session=o.session,
                name=self.name, result_runtime=getattr(o, "result_runtime", None))
            if private:
                commit_logits = None
                commit_logprobs = None
            elif chunk_batch is not None:
                from .vocabulary_logprobs import PreparedStagedLogprobs

                commit_logits = None
                commit_logprobs = None
                self.staged_logprobs = PreparedStagedLogprobs(
                    o.completion,
                    o.inputs.row_slot_ids[:b],
                    o.inputs.row_generations[:b],
                    o.inputs.live_rows,
                    o.frame,
                    batch=b,
                    width=w,
                    vocabulary=o.requests.vocab_size,
                    chunk_batch=chunk_batch,
                )
            elif compact_target_probs and use_inplace_compact:
                from .vocabulary_logprobs import PreparedStagedLogprobs

                head_weight = getattr(self.decoder, "head_weight", None)
                commit_logits = None
                commit_logprobs = None
                self.staged_logprobs = PreparedStagedLogprobs(
                    o.completion,
                    o.inputs.row_slot_ids[:b],
                    o.inputs.row_generations[:b],
                    o.inputs.live_rows,
                    o.frame,
                    batch=b,
                    width=w,
                    vocabulary=o.requests.vocab_size,
                    compact_rows=self.target_token_capacity,
                    hidden_dim=int(head_weight.shape[1]),
                )
            elif compact_target_probs:
                from .vocabulary_logprobs import PreparedVocabularyParallelLogprobs

                commit_logits = None
                commit_logprobs = PreparedVocabularyParallelLogprobs(
                    compact_target_logits,
                    o.completion,
                    o.inputs.row_slot_ids[:b],
                    o.inputs.row_generations[:b],
                    o.inputs.live_rows,
                    o.frame,
                    vocabulary=o.requests.vocab_size,
                    offset=0,
                    runtime=None,
                    session=o.session,
                    coordinator=o.collectives["coordinator"],
                    name=self.name + ".logprobs",
                    sample_indices=self.metadata.sample_indices,
                    batch=b,
                    width=w,
                )
            elif compact_target:
                commit_logits = self.decoder.scratch.logits
                commit_logprobs = None
            else:
                commit_logits = self.decoder.scratch.logits.view(b, w, -1)
                commit_logprobs = None
        commit = commit_type(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            None if private else o.completion,
            o.frame,
            o.sequence,
            logits=commit_logits,
            logprobs=commit_logprobs,
            compact_logits=compact_target and not compact_target_probs and not private and not sparse_verification,
            rng=o.rng,
            draft_context_lag=0,
            token_limits=o.inputs.query_lengths[:b],
            verification_width=None if private else self.reported_verification_width,
            **({"external_logprobs": True} if (not private and getattr(self, "staged_logprobs", None) is not None) else {}),
        )
        commit.prepare()
        if not sparse_verification and not compact_target and commit.logprobs is not None:
            commit.logprobs.release_logits()
        self.decoder.release_outputs()
        self.operations = target, proposals, verify, commit
        self._release_examples()

    def _release_examples(self):
        self.validator.functional()
        self.validation.functional(session=self.owner.session)
        if self.draft is not None:
            self.draft.release_outputs()
        if self.context is not None:
            self.context.functional()
        target, proposals, verify, commit = self.operations
        for operation in (target, *proposals, verify, commit):
            if operation is not None:
                operation.functional(session=self.owner.session)
        if self.full_proposal is not None:
            self.full_proposal.functional(session=self.owner.session)
        if getattr(self, "staged_logprobs", None) is not None:
            self.staged_logprobs.functional(session=self.owner.session)
        self.metadata = self.draft_metadata = None
        self.rows = self.draft_positions = None
        for name in ("draft_inputs", "markov_token", "before", "active", "candidates", "drafts",
                     "valid", "seed", "offset", "base_offset", "sampled", "logits", "probabilities",
                     "probability_block_scales", "draft_tile_masses", "draft_confidence"):
            setattr(self, name, None)

    def _prepare_vocabulary_parallel(self):
        from .vocabulary_sampling import PreparedVocabularySoftmax, PreparedVocabularyBlockVerification

        o, b, w = self.owner, self.batch, self.width
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        start = o.weights.shard.rank * self.probability_shape[-1]
        options = dict(start=start, runtime=o.sampling_runtime, session=o.session,
                       coordinator=o.collectives["coordinator"])
        if self.draft is not None:
            if getattr(self.draft, "recurrent_only", False):
                base = torch.empty((b, w - 1, self.probability_shape[-1]), dtype=self.draft.local_logit_dtype,
                                   device=o.requests.histogram.device)
            elif getattr(self.draft, "logit_pre_sliced", False):
                base = torch.empty(self.draft.local_logit_shape, dtype=self.draft.local_logit_dtype,
                                   device=o.requests.histogram.device).view(b, w - 1, -1)
            else:
                local = torch.empty(self.draft.local_logit_shape, dtype=self.draft.local_logit_dtype,
                                    device=o.requests.histogram.device).view(b, o.block_size, -1)
                base = local[:, o.logit_offset:o.logit_offset + w - 1]
            transition = ({} if self.recurrent is not None else dict(
                embedding=o.weights.draft.markov_embedding, head=o.weights.draft.markov_head))
            active_steps = (
                min(w - 1, self.target_token_capacity - 1)
                if not self.proposal_only and self.target_token_capacity < b * w
                else None
            )
            self.full_proposal = PreparedVocabularySoftmax(base, self.probabilities, self.valid, *args,
                self.drafts, **options, name=self.name + ".proposal", workspace=None,
                **transition,
                pending=self.markov_token, seeds=self.seed, offsets=self.base_offset, tokens=self.drafts,
                tile_masses=self.draft_tile_masses, token_limits=o.inputs.query_lengths[:b],
                confidence=self.draft_confidence, active_steps=active_steps)
            self.full_proposal.prepare()
        if self.proposal_only:
            self.operations = None, (), None, None
            self._release_examples()
            return
        compact_target = self.use_compact_target_logits
        self.overlap_context = bool(
            self.context is not None
            and getattr(self.context, "can_overlap_with", None) is not None
            and self.context.can_overlap_with(o.sampling_runtime, o.logprob_runtime, o.result_runtime)
        )
        self.overlap_context_main = bool(
            not self.overlap_context
            and self.context is not None
            and getattr(self.context, "can_overlap_main", None) is not None
            and self.context.can_overlap_main()
        )
        logits = self.decoder.local_logits if compact_target else self.decoder.local_logits.view(b, w, -1)
        from ignition.preparation.scratch import bind_scratch

        retained = bind_scratch(dict(probabilities=(tuple(logits.shape), torch.float32),
            valid=((b, w), torch.bool),
            tile_masses=(self.target_mass_shape, torch.float32)), device=logits.device, workspace=None)
        index_kwargs = (
            dict(sample_indices=self.metadata.sample_indices, sample_limits=self.metadata.lengths)
            if compact_target else {}
        )
        target = PreparedVocabularySoftmax(logits, retained["probabilities"], retained["valid"], *args,
            self.drafts, **options, name=self.name + ".target", workspace=None,
            packed_grammar_mask=self.packed_grammar_mask,
            tile_masses=retained["tile_masses"], token_limits=o.inputs.query_lengths[:b], **index_kwargs)
        target.prepare()
        verify = PreparedVocabularyBlockVerification(self.probabilities, self.drafts, target.probabilities, *args,
            **options, name=self.name + ".verification", rng=o.rng, draft_valid=self.valid,
            target_valid=target.valid, token_limits=o.inputs.query_lengths[:b], workspace=None,
            draft_tile_masses=self.draft_tile_masses, target_tile_masses=retained["tile_masses"], **index_kwargs)
        verify.prepare()
        from .vocabulary_logprobs import PreparedVocabularyParallelLogprobs

        logprobs_kwargs = (
            dict(sample_indices=self.metadata.sample_indices, batch=b, width=w)
            if compact_target else {}
        )
        logprobs = PreparedVocabularyParallelLogprobs(logits, o.completion,
            o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows, o.frame,
            vocabulary=o.requests.vocab_size, offset=start, runtime=o.logprob_runtime, session=o.session,
            coordinator=o.collectives["coordinator"], name=self.name + ".logprobs", **logprobs_kwargs)
        commit = PreparedSpeculativeCommit(o.requests, verify.output, self.candidates,
            o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows,
            o.completion, o.frame, o.sequence, rng=o.rng, draft_context_lag=0,
            token_limits=o.inputs.query_lengths[:b], logprobs=logprobs,
            verification_width=self.reported_verification_width)
        commit.prepare()
        self.operations = target, (), verify, commit
        self.decoder.release_outputs()
        self._release_examples()

    @property
    def _early_embed_prefetcher(self):
        if self.width <= 1 or self.batch * self.width > 8:
            return None
        decoder = getattr(self, "decoder", None)
        if decoder is not None:
            if getattr(decoder, "supports_early_embed_prefetch", False) and callable(
                getattr(decoder, "prefetch_early_from_draft", None)
            ):
                accepts_surv = bool(getattr(decoder, "accepts_draft_surv", False))
                return lambda cands, ctx, surv: bool(
                    decoder.prefetch_early_from_draft(
                        cands,
                        ctx,
                        spec_width=self.width,
                        **({"draft_surv": surv} if accepts_surv and surv is not None else {}),
                    )
                )
            return None
        if not getattr(self, "proposal_only", False):
            return None
        owner = getattr(self, "owner", None)
        weights = getattr(owner, "target_weights", None) or getattr(owner, "weights", None)
        if weights is None:
            return None
        emb_weight = getattr(weights, "embedding", None)
        if not isinstance(emb_weight, torch.Tensor):
            emb_weight = getattr(getattr(getattr(weights, "tree", None), "embed_tokens", None), "weight", None)
        if not isinstance(emb_weight, torch.Tensor):
            return None
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

        rt = TieredMoeRuntime.from_weights(weights)
        if rt is not None and getattr(rt, "supports_early_embed_prefetch", False):
            return lambda cands, ctx, surv: bool(
                rt.prefetch_early_from_tokens(
                    cands,
                    emb_weight,
                    draft_ctx=ctx,
                    spec_width=self.width,
                    **({"draft_surv": surv} if surv is not None else {}),
                )
            )
        return None

    def _maybe_early_embed_prefetch(
        self,
        candidates: torch.Tensor,
        features: Mapping[str, torch.Tensor] | None,
        *,
        active: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        query_lengths: torch.Tensor | None = None,
    ) -> bool:
        prefetcher = self._early_embed_prefetcher
        if features is None or prefetcher is None:
            return False
        ctx_offset = 0 if getattr(getattr(self, "draft", None), "logit_pre_sliced", False) else self.owner.logit_offset
        ctx_aligned = align_proposal_draft_ctx(
            features,
            batch=self.batch,
            width=self.width,
            logit_offset=ctx_offset,
            active=active,
        )
        if ctx_aligned is None:
            return False
        surv_aligned = align_proposal_draft_surv(
            confidence,
            batch=self.batch,
            width=self.width,
            active=active,
            query_lengths=query_lengths,
        )
        return prefetcher(candidates, ctx_aligned, surv_aligned)

    def run_deferred_early_embed_prefetch(
        self,
        proposal: DraftProposalState,
        *,
        confidence: torch.Tensor | None = None,
        query_lengths: torch.Tensor | None = None,
    ) -> bool:
        """Run deferred early ``embed_prefetch`` once live draft confidence & admitted lengths are known."""
        return self._maybe_early_embed_prefetch(
            proposal.candidates,
            proposal.features,
            active=proposal.active,
            confidence=confidence,
            query_lengths=query_lengths,
        )

    def _round(self):
        prob_dtype = getattr(self, "probability_dtype", torch.float32)
        probabilities = (
            None
            if self.sparse_verification
            else torch.empty(
                self.probability_shape,
                dtype=prob_dtype,
                device=self.owner.requests.histogram.device,
            )
        )
        proposal = self.propose(probabilities=probabilities)
        result = self.verify(probabilities=probabilities, proposal=proposal)
        return proposal, result

    def __call__(self):
        self._round()

    def observe(self):
        """Execute one round and return its metadata and acceptance for diagnostics."""
        proposal, result = self._round()
        metadata, acceptance, committed = result
        draft_metadata = proposal.metadata
        values = {}
        for prefix, item in (("target", metadata), ("draft", draft_metadata)):
            if item is not None:
                for field in ("live_counts", "starts", "lengths", "query_start_loc"):
                    values[f"{prefix}.{field}"] = getattr(item, field)
        for field in ("offered_drafts", "accepted_drafts", "survival", "valid"):
            values[f"acceptance.{field}"] = getattr(acceptance, field)
        for field in ("accepted_drafts", "emitted_count", "emitted_ids"):
            values[f"commit.{field}"] = getattr(committed, field)
        return values

    def propose(
        self,
        advance_rng=True,
        allowed=None,
        *,
        probabilities,
        probability_block_scales=None,
        defer_early_embed_prefetch=False,
    ):
        if not self.generate_proposals:
            raise RuntimeError("verification-only preparation cannot generate proposals")
        o, b, w = self.owner, self.batch, self.width
        _, proposals, _, _ = self.operations
        device = o.requests.histogram.device
        use_block_scaled = bool(getattr(self, "block_scaled_probabilities", False))
        if probability_block_scales is not None and not use_block_scaled:
            raise ValueError("probability_block_scales requires block_scaled_probabilities")
        draft_block_scales = (
            None
            if not use_block_scaled
            else (
                torch.empty(self.probability_scale_shape, dtype=torch.float32, device=device)
                if probability_block_scales is None
                else probability_block_scales
            )
        )
        from hyperflare_recipes.components.paged_batch import RotaryBatch
        from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

        seams = loaded_if_ready(device)
        use_fused_setup = (
            seams is not None
            and o.weights.shard.world_size == 1
            and not isinstance(self.validator, RotaryBatch)
            and b <= 64
            and o.requests.capacity <= 64
            and w <= 16
        )
        compact_walk = bool(getattr(self.proposal_block, "compact", False))
        fused_draft_inputs = fused_draft_lengths = fused_markov_token = None
        if use_fused_setup:
            active = torch.empty((b,), dtype=torch.bool, device=device)
            before = torch.empty((b,), dtype=torch.int64, device=device)
            limits = torch.empty((b,), dtype=torch.int32, device=device)
            states = torch.empty((b,), dtype=torch.int64, device=device)
            candidates = torch.empty((b, w), dtype=torch.int64, device=device)
            drafts = torch.empty((b, w - 1), dtype=torch.int64, device=device)
            valid = torch.empty((b, w - 1), dtype=torch.bool, device=device)
            base_offset = torch.empty((b,), dtype=torch.int64, device=device)
            seed = torch.empty((b,), dtype=torch.int64, device=device)
            sampled = torch.empty((b,), dtype=torch.int64, device=device)
            if self.draft is not None:
                fused_draft_inputs = torch.empty((b, o.block_size), dtype=torch.int64, device=device)
                fused_draft_lengths = torch.empty((b,), dtype=torch.int32, device=device)
                fused_markov_token = torch.empty((b,), dtype=torch.int64, device=device)
            seams.launch_fused_decode_propose_setup_pdl(
                o.inputs.row_slot_ids[:b].contiguous(),
                o.inputs.row_generations[:b].contiguous(),
                o.inputs.live_rows.contiguous(),
                o.inputs.query_lengths[:b].contiguous(),
                o.inputs.page_tables,
                o.inputs.request_state_rows,
                o.requests.generation,
                o.requests.status,
                o.requests.error_code,
                o.requests.consumed_tokens,
                o.requests.pending_token,
                o.requests.seed.view(torch.int64),
                o.generation,
                o.offset,
                None if allowed is None else allowed.contiguous(),
                active,
                before,
                limits,
                states,
                candidates,
                drafts,
                valid,
                base_offset,
                seed,
                sampled,
                fused_draft_inputs,
                fused_draft_lengths,
                fused_markov_token,
                int(self.target_token_capacity),
                int(self.validator.page_tokens),
                o.pool.memory_capacity,
                int(o.requests.vocab_size),
                int(o.weights.config.draft.noise_token) if self.draft is not None else 0,
            )
            offsets = None
            safe = o.inputs.row_slot_ids[:b].long().clamp(0, o.requests.capacity - 1)
        else:
            validation_input, present = self.validator.validate()
            validated = self.validator.begin(self.validation(validation_input), present=present)
            active = validated.lengths > 0
            offsets = row_rotary_offsets(validated)
            if allowed is not None:
                active = active & allowed
            slots = o.inputs.row_slot_ids[:b].long()
            safe = slots.clamp(0, o.requests.capacity - 1)
            before = o.requests.consumed_tokens[safe]
            limits = torch.where(active, o.inputs.query_lengths[:b], 0)
            states = o.inputs.request_state_rows[safe, 0]
            candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
            alloc = torch.empty if compact_walk else torch.zeros
            drafts = alloc((b, w - 1), dtype=torch.int64, device=device)
            valid = alloc((b, w - 1), dtype=torch.bool, device=device)
            candidates[:, 0].copy_(o.requests.pending_token[safe])
            base_offset = torch.where(o.generation[safe] == o.requests.generation[safe], o.offset[safe], 0)
            seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
            sampled = torch.zeros(b, dtype=torch.int64, device=device)
        draft_metadata = features = None
        draft_support_ids = draft_support_probs = None
        draft_tile_masses = (torch.empty(self.draft_mass_shape, dtype=torch.float32, device=device)
                             if self.vocabulary_parallel else None)
        draft_confidence = (torch.zeros((b, w - 1), dtype=torch.float32, device=device)
                            if getattr(self, "distribution_confidence", False) else None)
        if self.draft is not None:
            block = o.block_size
            if fused_draft_inputs is not None:
                draft_inputs = fused_draft_inputs
                draft_lengths = fused_draft_lengths
            else:
                draft_inputs = torch.full((b, block), o.weights.config.draft.noise_token, dtype=torch.int64, device=device)
                draft_inputs[:, 0].copy_(candidates[:, 0])
                draft_lengths = active.int() * block
            draft_metadata = Metadata.pack(before, draft_lengths, states,
                o.inputs.page_tables[safe], draft_inputs, o.inputs.live_rows,
                token_capacity=b * block, sample_count=b * block, rotary_offset=offsets)
            result = self.draft(draft_metadata)
            draft_output, selector_features = result[:2]
            features = result[2] if len(result) == 3 else None
            unary = shortlist_ids = draft_logits = None
            recurrent_only = getattr(self.draft, "recurrent_only", False)
            if getattr(self.draft, "shortlist_output", False):
                unary, shortlist_ids = draft_output
            elif not recurrent_only:
                draft_logits = draft_output.view(b, -1, draft_output.shape[-1])
                if self.shortlisted_selector is not None:
                    unary, shortlist_ids = self.shortlisted_selector.prepare_shortlists(draft_logits, features=selector_features)
            markov_token = fused_markov_token if fused_markov_token is not None else torch.where(active, candidates[:, 0], 0)
            block_state = None
            if self.full_proposal is not None:
                conf_kw = {"confidence": draft_confidence} if self.distribution_confidence else {}
                if self.vocabulary_parallel and self.recurrent is not None:
                    hidden = features["hidden"].view(b, block, -1)
                    context = features["recurrent_context"]
                    state = self.recurrent.begin(context)
                    if recurrent_only:
                        base = None
                        scores = torch.empty((b, w - 1, self.probability_shape[-1]),
                            dtype=self.draft.local_logit_dtype, device=device)
                    elif getattr(self.draft, "logit_pre_sliced", False):
                        base = draft_logits
                        scores = torch.empty_like(draft_logits)
                    else:
                        base = draft_logits[:, o.logit_offset:o.logit_offset + w - 1]
                        scores = torch.empty_like(draft_logits)[:, o.logit_offset:o.logit_offset + w - 1]
                    step_gates = (
                        self.full_proposal.prepare_proposal_step_gates(
                            limits, valid=valid, tokens=drafts, **conf_kw
                        )
                        if getattr(self.full_proposal, "step_gated", False)
                        else None
                    )
                    step_gate_kwargs = {"step_gates": step_gates} if step_gates is not None else {}
                    proposal_steps = getattr(self.full_proposal, "active_steps", w - 1)
                    precompute = getattr(self.recurrent, "precompute_hidden", None)
                    hid_proj_all = (
                        precompute(hidden[:, o.logit_offset:o.logit_offset + proposal_steps].transpose(0, 1).contiguous())
                        if precompute is not None and proposal_steps > 0
                        else None
                    )
                    precompute_ctx = getattr(self.recurrent, "precompute_context", None)
                    ctx_proj = (
                        precompute_ctx(context)
                        if precompute_ctx is not None and proposal_steps > 0
                        else None
                    )
                    for index in range(proposal_steps):
                        target_scores = scores[:, index]
                        if hid_proj_all is not None or ctx_proj is not None:
                            step_kwargs = {"out": target_scores}
                            if hid_proj_all is not None:
                                step_kwargs["hid_proj"] = hid_proj_all[index]
                            if ctx_proj is not None:
                                step_kwargs["ctx_proj"] = ctx_proj
                            state, logits = self.recurrent.step(
                                state, markov_token,
                                hidden[:, index + o.logit_offset].contiguous(), context,
                                None if base is None else base[:, index],
                                **step_kwargs,
                            )
                        else:
                            state, logits = self.recurrent.step(
                                state, markov_token,
                                hidden[:, index + o.logit_offset].contiguous(), context,
                                None if base is None else base[:, index],
                            )
                        if logits is not target_scores:
                            target_scores.copy_(logits)
                        self.full_proposal.run_step(index, scores, drafts, pending=markov_token,
                            seeds=seed, offsets=base_offset, probabilities=probabilities, valid=valid,
                            tokens=drafts, tile_masses=draft_tile_masses, token_limits=limits,
                            **conf_kw, **step_gate_kwargs)
                        markov_token = drafts[:, index].clone()
                elif self.vocabulary_parallel:
                    base = (draft_logits if getattr(self.draft, "logit_pre_sliced", False)
                            else draft_logits[:, o.logit_offset:o.logit_offset + w - 1])
                    self.full_proposal.run(base, drafts, pending=markov_token, seeds=seed, offsets=base_offset,
                        probabilities=probabilities, valid=valid, tokens=drafts,
                        tile_masses=draft_tile_masses, token_limits=limits, **conf_kw)
                else:
                    base = (draft_logits if getattr(self.draft, "logit_pre_sliced", False)
                            else draft_logits[:, o.logit_offset:o.logit_offset + w - 1])
                    if use_block_scaled:
                        self.full_proposal.run(
                            base, markov_token, drafts, probabilities, valid, seed, base_offset,
                            block_scales=draft_block_scales,
                        )
                    else:
                        self.full_proposal.run(base, markov_token, drafts, probabilities, valid, seed, base_offset)
                positions = torch.arange(w - 1, device=device)
                valid = valid & active[:, None] & (positions[None, :] < limits[:, None] - 1)
                sampled = drafts[:, -1]
                markov_token = sampled
            if self.full_proposal is None and self.proposal_block is not None:
                block_state = (
                    self.proposal_block.begin(device, drafts=drafts, valid=valid)
                    if compact_walk else self.proposal_block.begin(device)
                )
            pre_sliced = bool(getattr(self.draft, "logit_pre_sliced", False))
            selector_pre_sliced = bool(getattr(self.draft, "selector_pre_sliced", False))
            fused_walk = compact_walk or (
                block_state is not None and bool(proposals) and self.markov is None
                and type(self.shortlisted_selector) is PreparedCandidateSelector
                and unary is not None and shortlist_ids is not None and selector_features is not None
                and all(getattr(sampler, "has_shortlist_scores", False) for sampler in proposals)
            )
            fused_lattice = (
                not fused_walk and block_state is not None and bool(proposals) and self.markov is None
                and self.shortlisted_selector is not None
                and shortlist_ids is not None
                and isinstance(selector_features, tuple) and len(selector_features) == 3
                and isinstance(selector_features[0], torch.Tensor) and selector_features[0].ndim == 4
                and all(getattr(sampler, "has_shortlist_scores", False) for sampler in proposals)
            )
            if fused_walk:
                step_depth = w - 1 if compact_walk else len(proposals)
                sl = slice(0, step_depth) if selector_pre_sliced else slice(o.logit_offset, o.logit_offset + step_depth)
                step_features = None if selector_features is None else selector_features[:, sl]
                step_unary = None if unary is None else unary[:, sl]
                step_ids = None if shortlist_ids is None else shortlist_ids[:, sl]
                walk_kwargs = dict(active=active, limits=limits, compact=True) if compact_walk else {}
                walk_args = (
                    self.shortlisted_selector.weights, step_features, step_unary, step_ids, markov_token,
                    o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b],
                    o.inputs.live_rows, seed, base_offset, block_state,
                )
                fused_walk = can_fused_selector_draft_walk(
                    *walk_args, **walk_kwargs,
                    post_softcap=self.shortlisted_selector.post_softcap,
                    valid_vocabulary=getattr(self.shortlisted_selector, "valid_vocabulary", None),
                )
                if compact_walk and not fused_walk:
                    raise ValueError("compact fused draft walk operands violate the prepared contract")
            if fused_lattice:
                step_depth = len(proposals)
                start = 0 if selector_pre_sliced else o.logit_offset
                step_scores = selector_features[0][:, :step_depth]
                step_ids = shortlist_ids[:, start:start + step_depth]
                lattice_args = (
                    step_scores, step_ids, markov_token,
                    o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b],
                    o.inputs.live_rows, seed, base_offset, block_state,
                )
                fused_lattice = can_fused_lattice_draft_walk(*lattice_args)
            if fused_walk:
                fused_selector_draft_walk(
                    *walk_args, **walk_kwargs,
                    valid_vocabulary=getattr(self.shortlisted_selector, "valid_vocabulary", None),
                )
            elif fused_lattice:
                fused_lattice_draft_walk(*lattice_args)
            else:
                for i, sampler in enumerate(proposals):
                    position = i + o.logit_offset
                    step_position = i if selector_pre_sliced else position
                    bias = self.markov(markov_token) if self.markov is not None else None
                    shortlist_scores = None
                    source_logits = None if draft_logits is None else draft_logits[:, i if pre_sliced else position]
                    if getattr(sampler, "has_shortlist_scores", False):
                        proposal_logits = None
                        shortlist_scores = self.shortlisted_selector.score_shortlist(
                            markov_token, step_position, selector_features, unary, shortlist_ids)
                    elif sampler.has_source_logits:
                        proposal_logits = torch.empty((b, 1, o.requests.vocab_size), dtype=torch.float32, device=device)
                    else:
                        proposal_logits = source_logits.float()
                        if bias is not None:
                            proposal_logits = proposal_logits + bias
                        if self.shortlisted_selector is not None:
                            proposal_logits = self.shortlisted_selector.apply_shortlist(
                                proposal_logits, markov_token, step_position, selector_features, unary, shortlist_ids)
                        elif self.selector is not None:
                            proposal_logits = self.selector.apply(proposal_logits, markov_token, step_position, selector_features)
                        proposal_logits = proposal_logits.contiguous().view(b, 1, -1)
                    scratch = {name: torch.empty(shape, dtype=dtype, device=device)
                               for name, (shape, dtype) in sampler.layout.items()}
                    if block_state is not None:
                        scratch["support_ids"] = block_state["support_ids"][i]
                        scratch["support_probabilities"] = block_state["support_probabilities"][i]
                    proposal_probabilities = sampler.run(scratch, proposal_logits,
                        source_logits=source_logits if sampler.has_source_logits else None,
                        shortlist_ids=None if shortlist_ids is None else shortlist_ids[:, step_position],
                        candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
                        **({"shortlist_scores": shortlist_scores} if shortlist_scores is not None else {}),
                        **({"source_bias": bias} if sampler.has_source_logits and bias is not None else {}))
                    drafts[:, i].copy_(sampled)
                    if block_state is None:
                        probabilities[:, i].copy_(proposal_probabilities[:, 0])
                        valid[:, i].copy_(scratch["valid"][:, 0] & active & (i < limits - 1))
                    else:
                        self.proposal_block.retain(block_state, i, scratch, sampled)
                    markov_token = sampled.clone()
            if self.proposal_block is not None:
                if self.full_proposal is not None:
                    drafts, valid, sampled = self.proposal_block.finish(drafts, valid, active, limits)
                else:
                    sparse_support = self.proposal_block.finish(
                        block_state, drafts, probabilities, valid, sampled, active, limits
                    )
                    if sparse_support is not None:
                        draft_support_ids, draft_support_probs = sparse_support
            elif self.sparse_verification and w > 1 and draft_support_ids is None:
                support_shape = (b, w - 1, DRAFT_CANDIDATES)
                draft_support_ids = torch.zeros(support_shape, dtype=torch.int64, device=device)
                draft_support_probs = torch.zeros(support_shape, dtype=torch.float32, device=device)
                draft_support_probs[:, :, 0] = 1.0
        fused_commit = (
            advance_rng
            and self.draft is not None
            and seams is not None
            and b <= 64
            and o.requests.capacity <= 64
        )
        if fused_commit:
            seams.launch_fused_commit_draft_rng_pdl(
                o.inputs.row_slot_ids[:b].contiguous(),
                active.contiguous(),
                base_offset.contiguous(),
                o.requests.generation,
                o.offset,
                o.generation,
                drafts.contiguous(),
                candidates,
                int(w - 1),
            )
        else:
            candidates[:, 1:].copy_(drafts)
        early_embed_prefetched = (
            False
            if defer_early_embed_prefetch
            else self._maybe_early_embed_prefetch(candidates, features, active=active, confidence=draft_confidence)
        )
        proposal = DraftProposalState(
            before, active, candidates, drafts, valid, base_offset, draft_metadata, features,
            offsets, draft_tile_masses, confidence=draft_confidence,
            support_ids=draft_support_ids, support_probabilities=draft_support_probs,
            early_embed_prefetched=early_embed_prefetched,
            probability_block_scales=draft_block_scales,
        )
        if advance_rng and self.draft is not None and not fused_commit:
            self.commit_draft_rng(proposal=proposal)
        return proposal

    def commit_draft_rng(self, drafts=None, *, proposal):
        o, b, w = self.owner, self.batch, self.width
        drafts = w - 1 if drafts is None else drafts
        from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

        seams = loaded_if_ready(o.offset.device)
        if seams is not None and b <= 64 and o.requests.capacity <= 64:
            seams.launch_fused_commit_draft_rng_pdl(
                o.inputs.row_slot_ids[:b].contiguous(),
                proposal.active.contiguous(),
                proposal.base_offset.contiguous(),
                o.requests.generation,
                o.offset,
                o.generation,
                None,
                None,
                int(drafts),
            )
            return
        slots = o.inputs.row_slot_ids[:b].long()
        slot_ids = torch.arange(o.requests.capacity, device=slots.device)
        matches = proposal.active[None, :] & (slots[None, :] == slot_ids[:, None])
        base = torch.where(matches, proposal.base_offset[None, :], 0).sum(1)
        o.offset.copy_(torch.where(matches.any(1), base + 4 * drafts, o.offset))
        o.generation.copy_(torch.where(matches.any(1), o.requests.generation, o.generation))

    def verify(self, proposal_valid=None, *, probabilities, proposal, token_limits=None):
        o, b, w = self.owner, self.batch, self.width
        target, _, verify, commit = self.operations
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        active = proposal.active if proposal_valid is None else proposal.active & proposal_valid
        query_limits = o.inputs.query_lengths[:b] if token_limits is None else token_limits
        limits = torch.where(active, query_limits, 0)
        states = o.inputs.request_state_rows[safe, 0]
        metadata = Metadata.pack(proposal.before, limits, states, o.inputs.page_tables[safe],
            proposal.candidates, o.inputs.live_rows, token_capacity=self.target_token_capacity,
            sample_count=b * w, max_query_tokens=w, rotary_offset=proposal.rotary_offsets,
            steering_scales=getattr(o.inputs, "steering_scales", None))
        if getattr(self.decoder, "accepts_draft_ctx", False):
            ctx_offset = 0 if getattr(getattr(self, "draft", None), "logit_pre_sliced", False) else o.logit_offset
            draft_ctx = gather_packed_draft_ctx(proposal.features, metadata, batch=b, logit_offset=ctx_offset)
        else:
            draft_ctx = None
        draft_surv = (
            gather_packed_draft_surv(proposal.confidence, metadata, batch=b)
            if getattr(self.decoder, "accepts_draft_surv", False)
            else None
        )
        skip_embed_prefetch = (
            bool(proposal.early_embed_prefetched)
            and bool(getattr(self.decoder, "supports_early_embed_prefetch", False))
        )
        decoder_kw = {}
        if draft_ctx is not None:
            decoder_kw["draft_ctx"] = draft_ctx
        if draft_surv is not None:
            decoder_kw["draft_surv"] = draft_surv
        if skip_embed_prefetch:
            decoder_kw["skip_embed_prefetch"] = True
        chunk_batch = getattr(self, "target_chunk_batch", None)
        inplace_compact = bool(getattr(self, "use_inplace_compact_target", False))
        staged_logprobs = getattr(self, "staged_logprobs", None)
        if chunk_batch is not None:
            decoder_kw["defer_head"] = True
        if decoder_kw:
            hidden, logits, auxiliary, records = self.decoder(metadata, **decoder_kw)
        else:
            hidden, logits, auxiliary, records = self.decoder(metadata)
        pending_context = None
        use_compact = self.use_compact_target_logits
        if getattr(self, "overlap_context", False):
            pending_context = self.context.start_prepare(auxiliary, metadata, anchors=(logits,))
        elif getattr(self, "overlap_context_main", False):
            pending_context = self.context.start_prepare_main(auxiliary, anchors=(logits,))
        limit_kwargs = {} if token_limits is None else {"token_limits": query_limits}
        draft_scale_kwargs = (
            {"draft_block_scales": proposal.probability_block_scales}
            if getattr(proposal, "probability_block_scales", None) is not None
            else {}
        )
        committed = None
        if self.vocabulary_parallel:
            target_tile_masses = torch.empty(self.target_mass_shape, dtype=torch.float32, device=logits.device)
            if use_compact:
                target_probabilities, target_valid, _ = target.run(logits, proposal.drafts,
                    tile_masses=target_tile_masses, token_limits=query_limits,
                    packed_grammar_mask=self.packed_grammar_mask,
                    sample_indices=metadata.sample_indices, sample_limits=metadata.lengths)
            else:
                target_probabilities, target_valid, _ = target.run(logits.view(b, w, -1), proposal.drafts,
                    tile_masses=target_tile_masses, token_limits=query_limits,
                    packed_grammar_mask=self.packed_grammar_mask)
            if proposal.tile_masses is None:
                if w > 1:
                    raise ValueError(
                        "vocabulary-parallel verification requires proposal.tile_masses when width > 1"
                    )
                draft_masses = torch.empty(self.draft_mass_shape, dtype=torch.float32, device=logits.device)
            else:
                draft_masses = proposal.tile_masses
            if use_compact:
                acceptance = verify.run(probabilities, proposal.drafts, target_probabilities, proposal.valid, target_valid,
                    token_limits=query_limits, draft_tile_masses=draft_masses, target_tile_masses=target_tile_masses,
                    sample_indices=metadata.sample_indices, sample_limits=metadata.lengths)
            else:
                acceptance = verify.run(probabilities, proposal.drafts, target_probabilities, proposal.valid, target_valid,
                    token_limits=query_limits, draft_tile_masses=draft_masses, target_tile_masses=target_tile_masses)
        elif self.sparse_verification:
            target_ids, target_probs, target_valid = target.run(
                logits.view(b, w, -1), proposal.drafts, **limit_kwargs
            )
            acceptance = verify.run(
                proposal.support_ids,
                proposal.support_probabilities,
                proposal.drafts,
                target_ids,
                target_probs,
                draft_valid=proposal.valid,
                target_valid=target_valid,
                **limit_kwargs,
            )
        elif chunk_batch is not None:
            vocab = o.requests.vocab_size
            chunk_logits = torch.empty((chunk_batch, w, vocab), dtype=torch.float32, device=hidden.device)
            target_scratch = {name: torch.empty(shape, dtype=dtype, device=hidden.device)
                              for name, (shape, dtype) in target.layout.items()}
            verify_scratch = {name: torch.empty(shape, dtype=dtype, device=hidden.device)
                              for name, (shape, dtype) in verify.layout.items()}
            acceptance = SpeculativeAcceptance.allocate(b, w, hidden.device)
            if staged_logprobs is not None:
                staged = staged_logprobs.allocate_staging(hidden.device)
                lp_scratch = staged_logprobs.allocate_chunk_scratch(hidden.device)
            else:
                staged = lp_scratch = None
            for b0 in range(0, b, chunk_batch):
                self.decoder.project_head(
                    hidden[b0 * w:(b0 + chunk_batch) * w],
                    output=chunk_logits.view(-1, vocab),
                )
                target.run_chunk(
                    target_scratch, chunk_logits, b0, candidates=proposal.drafts, **limit_kwargs,
                )
                acc_slice = verify.run_chunk(
                    verify_scratch, probabilities, target_scratch["probabilities"], target_scratch["valid"],
                    row_offset=b0, out=acceptance, drafts=proposal.drafts, draft_valid=proposal.valid,
                    **draft_scale_kwargs, **limit_kwargs,
                )
                if staged_logprobs is not None:
                    staged_logprobs.stage_chunk(chunk_logits, acc_slice.token_ids, b0, staged, lp_scratch)
            if proposal_valid is not None:
                acceptance.valid.logical_and_(proposal_valid)
            committed = commit(None, acceptance=acceptance, inputs=proposal.candidates, **limit_kwargs)
            if staged_logprobs is not None:
                staged_logprobs.finalize(staged, gate=lp_scratch[3])
        elif getattr(self, "use_compact_target_probs", False) and inplace_compact:
            if staged_logprobs is not None:
                staged, lse_out, draft_logits_out = staged_logprobs.allocate_staging(logits.device)
                lp_scratch = staged_logprobs.allocate_chunk_scratch(logits.device)
                staged_logprobs.stage_compact(
                    logits, proposal.drafts, metadata.sample_indices, staged, lse_out, draft_logits_out, lp_scratch,
                )
            else:
                staged = lse_out = draft_logits_out = lp_scratch = None
            target_scratch = {name: torch.empty(shape, dtype=dtype, device=logits.device)
                              for name, (shape, dtype) in target.layout.items()}
            consume_inputs = isinstance(verify, PreparedStochasticVerification)
            verify_scratch = {
                name: torch.empty(shape, dtype=dtype, device=logits.device)
                for name, (shape, dtype) in verify.layout.items()
                if not (consume_inputs and name == "safe_draft_probs")
            }
            target.run(
                target_scratch, logits, candidates=proposal.drafts,
                token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
                sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                probabilities_out=logits, **limit_kwargs,
            )
            verify_kwargs = {
                "sample_indices": metadata.sample_indices,
                "sample_limits": metadata.lengths,
                **({"consume_inputs": True} if consume_inputs else {}),
                **draft_scale_kwargs,
            }
            acceptance = verify.run(
                verify_scratch, probabilities, logits, target_scratch["valid"],
                disjoint=True, drafts=proposal.drafts, draft_valid=proposal.valid,
                **verify_kwargs, **limit_kwargs,
            )
            if proposal_valid is not None:
                acceptance.valid.logical_and_(proposal_valid)
            committed = commit(None, acceptance=acceptance, inputs=proposal.candidates, **limit_kwargs)
            if staged_logprobs is not None:
                staged_logprobs.finalize(
                    staged, gate=lp_scratch[3], lse_out=lse_out, drafts=proposal.drafts,
                    draft_logits_out=draft_logits_out, hidden=hidden,
                    head_weight=self.decoder.head_weight, sample_indices=metadata.sample_indices,
                )
        else:
            target_scratch = {name: torch.empty(shape, dtype=dtype, device=logits.device)
                              for name, (shape, dtype) in target.layout.items()}
            use_compact_probs = bool(getattr(self, "use_compact_target_probs", False))
            consume_inputs = isinstance(verify, PreparedStochasticVerification)
            verify_scratch = {
                name: torch.empty(shape, dtype=dtype, device=logits.device)
                for name, (shape, dtype) in verify.layout.items()
                if not (consume_inputs and (name == "safe_draft_probs" or (name == "safe_target_probs" and not use_compact_probs)))
            }
            if use_compact_probs:
                target.run(
                    target_scratch, logits, candidates=proposal.drafts,
                    token_requests=metadata.requests, query_start_loc=metadata.query_start_loc,
                    sample_indices=metadata.sample_indices, sample_limits=metadata.lengths,
                    **limit_kwargs,
                )
                verify_kwargs = {
                    "sample_indices": metadata.sample_indices,
                    "sample_limits": metadata.lengths,
                    **({"consume_inputs": True} if consume_inputs else {}),
                    **draft_scale_kwargs,
                }
            elif use_compact:
                target.run(target_scratch, logits, candidates=proposal.drafts,
                    sample_indices=metadata.sample_indices, **limit_kwargs)
                verify_kwargs = {
                    **({"consume_inputs": True} if consume_inputs else {}),
                    **draft_scale_kwargs,
                }
            else:
                target.run(target_scratch, logits.view(b, w, -1), candidates=proposal.drafts, **limit_kwargs)
                verify_kwargs = {
                    **({"consume_inputs": True} if consume_inputs else {}),
                    **draft_scale_kwargs,
                }
            acceptance = verify.run(verify_scratch, probabilities, target_scratch["probabilities"],
                target_scratch["valid"], disjoint=True, drafts=proposal.drafts, draft_valid=proposal.valid,
                **verify_kwargs, **limit_kwargs)
        if committed is None:
            if proposal_valid is not None:
                acceptance.valid.logical_and_(proposal_valid)
            commit_logits = logits if use_compact else logits.view(b, w, -1)
            commit_compact_kwargs = {"sample_indices": metadata.sample_indices} if use_compact else {}
            committed = commit(commit_logits, acceptance=acceptance, inputs=proposal.candidates,
                               **commit_compact_kwargs, **limit_kwargs)
        counts = committed.emitted_count
        if w > 1:
            self.decoder.commit(counts, records, metadata)
        from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

        seams = loaded_if_ready(hidden.device)
        if (
            not use_compact
            and seams is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and o.pool.last_hidden.dtype == torch.bfloat16
            and (o.pool.last_hidden.shape[1] % 8) == 0
            and (o.pool.last_hidden.stride(0) % 8) == 0
        ):
            seams.launch_fused_save_last_hidden_pdl(
                hidden.contiguous(),
                o.pool.last_hidden,
                metadata.state_rows.contiguous(),
                counts.contiguous(),
                int(b),
                int(w),
            )
        else:
            rows = torch.arange(b, device=hidden.device)
            if use_compact:
                last_indices = metadata.sample_indices.view(b, w)[rows, (counts - 1).long().clamp_min(0)]
                last_indices = torch.where(counts > 0, last_indices, 0).clamp(0, hidden.shape[0] - 1)
                hidden = hidden[last_indices]
            else:
                hidden = hidden.view(b, w, o.weights.config.text["hidden_size"])[rows, (counts - 1).long().clamp_min(0)]
            save_hidden(hidden, o.pool.last_hidden, metadata.state_rows, counts > 0)
        if pending_context is not None:
            if getattr(self, "overlap_context_main", False):
                deps = (o.pool.last_hidden,) if o.completion is None else (o.completion.logprobs, o.pool.last_hidden)
                self.context.commit_prepared_main(pending_context, counts, metadata, dependencies=deps)
            else:
                self.context.commit_prepared(pending_context, counts, metadata)
        elif self.context is not None:
            self.context(auxiliary, counts, metadata)
        return metadata, acceptance, committed
