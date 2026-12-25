# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP-sharded body + vocab-parallel verification DFlash2 speculative decoding for GLM-5.4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dflash2 import (
    DraftScratch,
    PreparedContext,
    PreparedContextCapture,
    PreparedDraft,
)
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.components.draft_sampling import (
    DRAFT_CANDIDATES,
    PreparedDraftBlockBroadcast,
    PreparedDraftDistribution,
    can_fused_selector_draft_walk,
    fused_selector_draft_walk,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.state import scatter_rows
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton

from .batch import PreparedBatch, gather_mrope_delta, pack_speculative_metadata
from .contract import LOOP_SWA_WINDOW
from .mla import HIDDEN_SIZE, _projection_activation_mode
from .stack import PreparedGlm54Stack
from .state import MROPE_DELTA_REGION, DecoderMetadata

DFLASH_WEIGHT_BYTES = 3_842_893_808
DFLASH_WEIGHT_BYTES_TP9 = 811_190_768  # TP9 sharded body (16Q/2KV, MLP 1408, fc 704) + replicated conv/selector
DFLASH_STATE_ROW_BYTES = 5 * 2 * 2048 * 2 * 64 * 2  # 5,242,880 B (pure BF16 KV rings, 2 KV heads/rank on TP9)


@triton.jit
def _scatter_sharded_draft_probs_kernel(
    SupportIds,
    SupportProbs,
    OutProbs,
    OutTileMasses,
    VocabStartPtr,
    vocab_size,
    LOCAL_VOCAB: tl.constexpr,
    SUPPORT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    MASS_BLOCKS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Scatter canonical sparse draft support into one rank's local vocab shard and tile masses."""
    row = tl.program_id(0).to(tl.int64)
    vocab_start = tl.load(VocabStartPtr).to(tl.int32)
    s = tl.arange(0, BLOCK_S)
    s_mask = s < SUPPORT
    ids = tl.load(SupportIds + row * SUPPORT + s, mask=s_mask, other=-1).to(tl.int32)
    probs = tl.load(SupportProbs + row * SUPPORT + s, mask=s_mask, other=0.0).to(tl.float32)

    shard_end = tl.minimum(vocab_size, vocab_start + LOCAL_VOCAB)
    in_shard = s_mask & (ids >= vocab_start) & (ids < shard_end)
    local_ids = tl.where(in_shard, ids - vocab_start, 0).to(tl.int64)
    write_mask = in_shard & (probs != 0.0)
    tl.store(OutProbs + row * LOCAL_VOCAB + local_ids, probs, mask=write_mask)

    shard_mass = tl.sum(tl.where(in_shard, probs, 0.0), axis=0)
    t_base = tl.arange(0, BLOCK_T)
    for tb in range(0, MASS_BLOCKS, BLOCK_T):
        t = tb + t_base
        tl.store(
            OutTileMasses + row * MASS_BLOCKS + t,
            tl.where(t == 0, shard_mass, 0.0),
            mask=t < MASS_BLOCKS,
        )


@torch.library.custom_op(
    "flare::glm54_scatter_sharded_draft_probs",
    mutates_args=("out_probs", "out_tile_masses"),
)
def _scatter_sharded_draft_probs_op(
    support_ids: torch.Tensor,
    support_probs: torch.Tensor,
    out_probs: torch.Tensor,
    out_tile_masses: torch.Tensor,
    vocab_start: torch.Tensor,
    vocab_size: int,
) -> None:
    rows = int(support_ids.shape[0] * support_ids.shape[1])
    if rows <= 0:
        return
    support = int(support_ids.shape[2])
    local_vocab = int(out_probs.shape[2])
    mass_blocks = int(out_tile_masses.shape[2])
    block_s = max(16, triton.next_power_of_2(support))
    block_t = min(128, max(16, triton.next_power_of_2(mass_blocks)))
    _scatter_sharded_draft_probs_kernel[(rows,)](
        support_ids,
        support_probs,
        out_probs,
        out_tile_masses,
        vocab_start,
        int(vocab_size),
        LOCAL_VOCAB=local_vocab,
        SUPPORT=support,
        BLOCK_S=block_s,
        MASS_BLOCKS=mass_blocks,
        BLOCK_T=block_t,
        num_warps=2,
        enable_fp_fusion=False,
    )


@_scatter_sharded_draft_probs_op.register_fake
def _scatter_sharded_draft_probs_fake(
    support_ids: torch.Tensor,
    support_probs: torch.Tensor,
    out_probs: torch.Tensor,
    out_tile_masses: torch.Tensor,
    vocab_start: torch.Tensor,
    vocab_size: int,
) -> None:
    return None


def _warmup_scatter_sharded_draft_probs(
    device: torch.device,
    *,
    local_vocab: int,
    support: int,
    mass_blocks: int,
) -> None:
    ids = torch.zeros((1, 1, support), dtype=torch.int64, device=device)
    probs = torch.zeros((1, 1, support), dtype=torch.float32, device=device)
    out = torch.zeros((1, 1, local_vocab), dtype=torch.float32, device=device)
    masses = torch.zeros((1, 1, mass_blocks), dtype=torch.float32, device=device)
    vstart = torch.zeros((1,), dtype=torch.int32, device=device)
    block_s = max(16, triton.next_power_of_2(support))
    block_t = min(128, max(16, triton.next_power_of_2(mass_blocks)))
    warmup_triton(
        _scatter_sharded_draft_probs_kernel,
        (ids, probs, out, masses, vstart, local_vocab),
        (1,),
        LOCAL_VOCAB=local_vocab,
        SUPPORT=support,
        BLOCK_S=block_s,
        MASS_BLOCKS=mass_blocks,
        BLOCK_T=block_t,
        num_warps=2,
        enable_fp_fusion=False,
    )

DFLASH_EXPECTED = dict(
    hidden_size=6144,
    intermediate_size=12288,
    num_hidden_layers=5,
    num_attention_heads=96,
    num_key_value_heads=12,
    head_dim=64,
    vocab_size=154880,
    num_target_layers=106,
    rms_norm_eps=1e-5,
    sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=8000000.0),
    dflash_config=dict(
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        mask_token_id=154856,
        target_layer_ids=[82, 88, 94, 100, 106],
    ),
)


def load_dflash_config(snapshot: str | Path, target_text) -> DFlash2Config:
    """Load and validate a GLM-5.4 DFlash2 checkpoint config (Speculators v0.10 or native format)."""
    raw = json.loads((Path(snapshot) / "config.json").read_text())
    target_layers = (
        target_text.loop_prelude_layers
        + target_text.loop_cycles * target_text.loop_layers
        + target_text.loop_coda_layers
    )
    if "transformer_layer_config" in raw:
        base = dict(raw["transformer_layer_config"])
        base["architectures"] = list(raw.get("architectures", ["DFlash2DraftModel"]))
        base["dtype"] = raw.get("dtype", "bfloat16")
        base["is_causal"] = not bool(raw.get("sliding_window_non_causal", True))
        base["num_target_layers"] = int(target_layers)
        base["dflash_config"] = {
            "block_size": int(raw["block_size"]),
            "conv_kernel_size": int(raw["conv_kernel_size"]),
            "conv_group_size": int(raw["conv_group_size"]),
            "selector_rank": int(raw["selector_rank"]),
            "selector_top_k": int(raw["selector_top_k"]),
            "mask_token_id": int(raw["mask_token_id"]),
            "target_layer_ids": [int(x) for x in raw["aux_hidden_state_layer_ids"]],
        }
        normalized = base
    else:
        normalized = raw
    return DFlash2Config.from_dict(
        normalized,
        target_hidden=int(target_text.hidden_size),
        target_vocabulary=int(target_text.vocab_size),
        target_layers=int(target_layers),
        expected=DFLASH_EXPECTED,
        allow_final_norm_tap=True,
    )


class _ContextMetadata(NamedTuple):
    positions: torch.Tensor
    starts: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor
    rotary_positions: torch.Tensor


def _context_meta(indexed, starts: torch.Tensor) -> _ContextMetadata:
    return _ContextMetadata(
        positions=indexed.positions,
        starts=starts,
        requests=indexed.requests,
        state_rows=indexed.state_slots,
        query_start_loc=indexed.query_start_loc,
        rotary_positions=indexed.mrope_positions[0],
    )


class DFlashSpeculativePreparation:
    """Shared resources, TP-sharded DFlash2 scratch, vocab-parallel collectives, and RNG state."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        scratch,
        *,
        session,
        workspace,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        runtime,
        vocabulary_runtime,
        coordinator,
        shortlist_runtime=None,
        result_runtime=None,
        sampling_runtime=None,
        logprob_runtime=None,
        embedding_runtime=None,
        sampling_defaults=None,
        max_cache_pages: int | None = None,
        dcp=None,
    ) -> None:
        if weights.draft is None or weights.config.draft is None:
            raise ValueError("GLM-5.4 DFlash2 preparation requires loaded DFlash2 weights and config")
        self.weights = weights
        self.dcp = dcp
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.scratch = scratch
        self.session = session
        self.workspace = workspace
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.max_cache_pages = max_cache_pages
        self.page_tokens = pool.page_tokens
        first_loop = next(iter(pool.decoder.loop_layers.values()), None)
        self.loop_swa_window = LOOP_SWA_WINDOW if first_loop is None else int(first_loop.window_tokens)
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.shortlist_runtime = shortlist_runtime
        self.result_runtime = result_runtime if result_runtime is not None else vocabulary_runtime
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.embedding_runtime = embedding_runtime
        self.vocabulary_parallel = sampling_runtime is not None
        self.sampling_defaults = sampling_defaults
        self.draft_tables = None
        self.examples: dict = {}

        device = pool.backing.device
        draft_cfg = weights.config.draft
        self.block_size = int(draft_cfg.block_size)
        self.logit_offset = 1
        self.draft_scratch = DraftScratch.allocate(
            draft_cfg,
            weights.shard,
            requests.capacity * self.block_size,
            device,
            block_size=self.block_size,
            body_shard=weights.draft_shard,
        )
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

    def release_examples(self) -> None:
        self.scratch = None
        self.draft_scratch = None
        self.examples.clear()


class PreparedDFlashPrefill:
    """Run target prefill with auxiliary tap capture and write trailing context into DFlash2 KV rings."""

    def __init__(self, owner: DFlashSpeculativePreparation, generation, name: str, *, metadata) -> None:
        self.owner = owner
        self.generation = generation
        self.compilation_variant = getattr(generation, "compilation_variant", "shared")
        decoder = generation.decoder
        if decoder.context_capture is None:
            raise ValueError("DFlash2 prefill absorption requires a decoder prepared with context_capture")
        device = owner.inputs.token_ids.device
        aux_rows, aux_cols = decoder.context_capture.shape
        auxiliary_ex = torch.empty((aux_rows, aux_cols), dtype=torch.bfloat16, device=device)
        starts_ex = torch.zeros((1,), dtype=torch.int64, device=device)
        ctx_meta_ex = _context_meta(metadata.indexed, starts_ex)
        self.context = PreparedContext(
            owner.weights,
            auxiliary_ex,
            ctx_meta_ex,
            owner.pool,
            session=owner.session,
            name=f"{name}.dflash_ctx",
            workspace=owner.workspace,
            runtime=owner.embedding_runtime,
            coordinator=owner.collectives["coordinator"],
            compact_prefill=True,
            examples=owner.examples,
        ).functional()

    def rebind_pages(self, pages=None) -> None:
        self.generation.rebind_pages(pages)

    def __call__(self) -> None:
        self.forward()

    def forward(self):
        o, g = self.owner, self.generation
        slot = o.inputs.row_slot_ids[:1].to(torch.int64).clamp(0, o.requests.capacity - 1)
        before = o.requests.consumed_tokens[slot].clone()
        target = g.forward()
        auxiliary = target.feedback
        if auxiliary is None:
            raise RuntimeError("DFlash2 prefill absorption requires captured auxiliary features")
        indexed = target.metadata.indexed
        counts = (indexed.query_start_loc[1:] - indexed.query_start_loc[:-1]).to(torch.int64)
        ctx_meta = _context_meta(indexed, before)
        self.context(auxiliary, counts, ctx_meta)
        return target


class PreparedDFlashSpeculativeDecode:
    """Execute replicated-body DFlash2 block proposals, target verification, SWA commit, and context update."""

    def __init__(
        self,
        owner: DFlashSpeculativePreparation,
        batch: int,
        width: int,
        name: str,
    ) -> None:
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name

        o, b, w = owner, batch, width
        device = o.pool.backing.device
        draft_cfg = o.weights.config.draft
        block = o.block_size
        if w > block:
            raise ValueError(f"DFlash2 verification width {w} exceeds block_size {block}")
        blocks = int(o.inputs.page_tables.shape[1])
        self.swa_blocks = blocks if o.pool.paged_swa else 1
        self.vocab_size = int(o.requests.vocab_size)
        self.vocabulary_parallel = o.vocabulary_parallel
        self.columns = (
            int(o.scratch.local_logits.shape[1])
            if self.vocabulary_parallel
            else self.vocab_size
        )
        vocab_start_val = o.weights.shard.rank * self.columns if self.vocabulary_parallel else 0
        self._vocab_start_tensor = persistent_copy(
            torch.tensor([vocab_start_val], dtype=torch.int32, device=device)
        )
        self.taps = tuple(draft_cfg.target_layers)
        self.window = int(draft_cfg.attention.window)
        self.noise_token = int(draft_cfg.noise_token)

        self.sampling_layouts = (
            {}
            if self.vocabulary_parallel
            else {
                "target": PreparedSpeculativeDistributions.scratch_layout(b, w, self.vocab_size),
                "verify": PreparedStochasticVerification.scratch_layout(b, w, self.vocab_size),
            }
        )
        self.sampling_scratch = self._sampling_scratch(device)

        has_steering = o.inputs.steering_scales is not None
        self.metadata = DecoderMetadata.allocate(
            b * w,
            b,
            blocks,
            device,
            samples=b * w,
            swa_blocks=self.swa_blocks,
            steering=has_steering,
        )
        self.metadata = DecoderMetadata(
            token_ids=self.metadata.token_ids,
            sample_indices=torch.arange(b * w, dtype=torch.int64, device=device),
            indexed=self.metadata.indexed,
            steering_scale=self.metadata.steering_scale,
        )
        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            self.metadata,
            mode="speculative",
            shard=o.weights.shard,
            pool=o.pool,
            verification_width=w,
        )
        validation = torch.empty(
            (1, max(8, 2 * o.requests.capacity)), dtype=torch.bfloat16, device=device
        )
        self.validation = PreparedAllReduce(
            validation,
            torch.empty_like(validation),
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            session=o.session,
            name=f"{name}.validation",
        )

        ctx_starts_ex = torch.zeros((b,), dtype=torch.int64, device=device)
        ctx_meta_ex = _context_meta(self.metadata.indexed, ctx_starts_ex)
        self.context_capture = PreparedContextCapture(
            ctx_meta_ex,
            len(self.taps) * HIDDEN_SIZE,
            self.window,
            compact_prefill=False,
        )
        self.decoder = PreparedGlm54Stack(
            o.weights,
            o.scratch.rows(b * w, "decode", sample_rows=b * w),
            o.pool.decoder,
            self.metadata,
            mode="decode",
            session=o.session,
            name=f"{name}.target",
            workspace=o.workspace,
            page_tokens=o.page_tokens,
            max_cache_pages=o.max_cache_pages,
            vocabulary_parallel=self.vocabulary_parallel,
            record_swa=bool(w > 1 and not o.pool.paged_swa),
            verification_width=w,
            memory_capacity=o.pool.memory_capacity,
            context_capture=self.context_capture,
            aux_taps=self.taps,
            embedding_runtime=o.embedding_runtime,
            dcp=o.dcp,
            **o.collectives,
        )
        aux_ex = torch.empty(self.context_capture.shape, dtype=torch.bfloat16, device=device)
        self.context = PreparedContext(
            o.weights,
            aux_ex,
            ctx_meta_ex,
            o.pool,
            session=o.session,
            name=f"{name}.dflash_ctx",
            workspace=o.workspace,
            runtime=o.embedding_runtime,
            coordinator=o.collectives["coordinator"],
            compact_prefill=False,
            examples=o.examples,
        ).functional()

        self.draft = None
        if w > 1:
            draft_meta_ex = Metadata.allocate(b * block, b, blocks, device, samples=b * block)
            self.draft = PreparedDraft(
                o.weights,
                o.draft_scratch.rows(b * block, b * block),
                draft_meta_ex,
                o.pool,
                runtime=o.collectives["runtime"],
                vocabulary_runtime=o.collectives["vocabulary_runtime"],
                embedding_runtime=o.embedding_runtime,
                coordinator=o.collectives["coordinator"],
                session=o.session,
                name=f"{name}.draft",
                workspace=o.workspace,
                embedding=o.weights.embedding,
                head=o.weights.head,
                output_multiplier=1.0,
                final_logit_softcapping=None,
                examples=o.examples,
                shortlist_only=True,
                shortlist_runtime=o.shortlist_runtime,
                logit_slice=(1, w),
                valid_vocabulary=self.vocab_size,
                head_activation_mode=_projection_activation_mode(o.weights.head),
            )

        self.before = torch.zeros(b, dtype=torch.int64, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.seed, self.offset, self.base_offset, self.sampled = (
            torch.zeros_like(self.before) for _ in range(4)
        )
        self.proposal_block = None
        self.operations = None
        self.compilation_variant = "shared"

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def _prepare_proposals(self, args, device: torch.device, *, write_dense: bool):
        o, b, w = self.owner, self.batch, self.width
        proposals = ()
        if w > 1:
            assert self.draft is not None
            top_k = self.draft.top_k
            dummy_logits = torch.zeros((b, 1, self.vocab_size), dtype=torch.float32, device=device)
            shortlist_ids_ex = torch.zeros((b, w - 1, top_k), dtype=torch.int64, device=device)
            shortlist_scores_ex = torch.zeros((b, top_k), dtype=torch.float32, device=device)
            proposals = tuple(
                PreparedDraftDistribution(
                    dummy_logits,
                    *args,
                    self.drafts,
                    prefix_offset=i,
                    seed=self.seed,
                    offset=self.offset,
                    sampled=self.sampled,
                    workspace=None,
                )
                for i in range(w - 1)
            )
            for i, proposal in enumerate(proposals):
                proposal.bind_shortlist_scores(shortlist_scores_ex, shortlist_ids_ex[:, i])
                proposal.prepare()
            self.proposal_block = PreparedDraftBlockBroadcast(
                proposals,
                self.drafts,
                self.probabilities if write_dense else None,
                self.valid,
                self.sampled,
                runtime=o.result_runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=f"{self.name}.proposal_block",
                write_dense=write_dense,
                support_width=DRAFT_CANDIDATES,
                compact=False,
            )
        return proposals

    def _prepare_sharded_sampling(self, args, device: torch.device):
        from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
        from hyperflare_recipes.components.vocabulary_sampling import (
            PreparedVocabularyBlockVerification,
            PreparedVocabularySoftmax,
            sampling_policy_uses_filters,
        )

        o, b, w = self.owner, self.batch, self.width
        rows = (o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        limits = o.inputs.query_lengths[:b]
        start = o.weights.shard.rank * self.columns if self.vocabulary_parallel else 0
        shared = dict(session=o.session, coordinator=o.collectives["coordinator"])
        options = dict(start=start, runtime=o.sampling_runtime, token_limits=limits, **shared)
        assert self.decoder.scratch is not None
        logits = self.decoder.scratch.local_logits.view(b, w, -1)
        blocks = triton.cdiv(self.columns, 256)
        draft_tile_masses = torch.zeros((b, w - 1, blocks), dtype=torch.float32, device=device)
        target_tile_masses = torch.empty((b, w, blocks), dtype=torch.float32, device=device)

        proposals = self._prepare_proposals(args, device, write_dense=False)
        if w > 1:
            _warmup_scatter_sharded_draft_probs(
                device,
                local_vocab=self.columns,
                support=DRAFT_CANDIDATES,
                mass_blocks=blocks,
            )

        row_offsets = (
            self.metadata.indexed.query_start_loc[:b]
            if getattr(o.requests, "grammar_delivery", None) is not None
            else None
        )
        apply_filters = (
            True
            if o.sampling_defaults is None
            else sampling_policy_uses_filters(o.sampling_defaults)
        )
        target = PreparedVocabularySoftmax(
            logits,
            torch.empty_like(logits, dtype=torch.float32),
            torch.empty((b, w), dtype=torch.bool, device=device),
            o.requests,
            *rows,
            self.drafts,
            apply_filters=apply_filters,
            tile_masses=target_tile_masses,
            row_offsets=row_offsets,
            name=f"{self.name}.target",
            **options,
        )
        target.prepare()
        verify = PreparedVocabularyBlockVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            o.requests,
            *rows,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            name=f"{self.name}.verification",
            **options,
        )
        verify.prepare()
        logprobs = PreparedVocabularyParallelLogprobs(
            logits,
            o.completion,
            *rows,
            o.frame,
            vocabulary=self.vocab_size,
            offset=start,
            runtime=o.logprob_runtime,
            name=f"{self.name}.logprobs",
            **shared,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            *rows,
            o.completion,
            o.frame,
            o.sequence,
            logprobs=logprobs,
            rng=o.rng,
            draft_context_lag=0,
            token_limits=limits,
        )
        return target, proposals, verify, commit

    def _prepare_replicated_sampling(self, args, device: torch.device):
        o, b, w = self.owner, self.batch, self.width
        assert self.decoder.scratch is not None
        target_logits = self.decoder.scratch.logits.view(b, w, -1)
        target = PreparedSpeculativeDistributions(
            target_logits,
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            row_offsets=self.metadata.indexed.query_start_loc[:b],
            workspace=self.sampling_scratch["target"],
        )
        target.prepare()
        proposals = self._prepare_proposals(args, device, write_dense=True)
        verify = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["verify"],
        )
        verify.prepare()
        prepare_sampling_broadcasts(
            (),
            verify,
            collectives=o.collectives,
            session=o.session,
            name=self.name,
            result_runtime=o.result_runtime,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits,
            rng=o.rng,
            draft_context_lag=0,
            token_limits=o.inputs.query_lengths[:b],
        )
        return target, proposals, verify, commit

    def prepare(self) -> None:
        if self.operations is not None:
            return
        o, b = self.owner, self.batch
        device = o.pool.backing.device
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        target, proposals, verify, commit = (
            self._prepare_sharded_sampling(args, device)
            if self.vocabulary_parallel
            else self._prepare_replicated_sampling(args, device)
        )
        commit.prepare()
        if commit.logprobs is not None and hasattr(commit.logprobs, "release_logits"):
            commit.logprobs.release_logits()

        self.operations = (target, proposals, verify, commit)
        self.compilation_variant = (
            "grammar"
            if getattr(target, "grammar_delivery", None) is not None
            or getattr(commit, "grammar_delivery", None) is not None
            else "shared"
        )
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()
        self.decoder.functional(session=o.session)
        if self.draft is not None:
            self.draft.release_outputs()
        for attr in (
            "sampling_scratch",
            "metadata",
            "before",
            "candidates",
            "drafts",
            "probabilities",
            "valid",
            "seed",
            "offset",
            "base_offset",
            "sampled",
        ):
            setattr(self, attr, None)

    def rebind_pages(self, pages=None) -> None:
        del pages
        self.decoder.rebind_pages()
        self.validator.rebind_pages()

    def commit_state(
        self,
        slots: torch.Tensor,
        counts: torch.Tensor,
        swa_records: tuple[torch.Tensor, ...] | None,
        metadata: DecoderMetadata,
        hidden: torch.Tensor,
    ) -> None:
        o, w = self.owner, self.width
        self.decoder.commit_swa_records(swa_records, counts, metadata)
        safe = slots.clamp(0, o.requests.capacity - 1)
        state_rows = o.inputs.request_state_rows[safe, 0].to(torch.int64)
        live = torch.where(counts > 0, state_rows, 0)
        rows = torch.arange(self.batch, device=slots.device)
        selected_hidden = hidden.view(self.batch, w, HIDDEN_SIZE)[
            rows, (counts - 1).clamp_min(0).to(torch.int64)
        ]
        scatter_rows(
            selected_hidden,
            live,
            o.pool.reserved_region("last_hidden"),
            (counts > 0).to(torch.int32),
            memory_capacity=o.pool.memory_capacity,
        )

    def __call__(self) -> None:
        self.forward()

    def step(self):
        return self.forward()

    def forward(self):
        if self.operations is None:
            raise RuntimeError("PreparedDFlashSpeculativeDecode.prepare() must complete before execution")
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device
        scratch = self._sampling_scratch(device)

        slots = o.inputs.row_slot_ids[:b].to(torch.int64)
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]
        slot_ids = torch.arange(o.requests.capacity, device=device)

        validation_input, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation_input), present)
        active = validated.indexed.state_slots > 0

        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]
        state_rows = o.inputs.request_state_rows[safe, 0].to(torch.int64)
        mrope_delta = gather_mrope_delta(
            o.pool.reserved_region(MROPE_DELTA_REGION),
            validated.indexed.state_slots,
        )

        base_offset = torch.where(
            o.draft_generation[safe] == o.requests.generation[safe],
            o.draft_offset[safe],
            0,
        )
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        blocks = triton.cdiv(self.columns, 256) if self.vocabulary_parallel else 0
        draft_tile_masses = (
            torch.zeros((b, w - 1, blocks), dtype=torch.float32, device=device)
            if self.vocabulary_parallel
            else None
        )
        sampled = torch.zeros_like(before)

        if w > 1:
            assert self.draft is not None and self.proposal_block is not None
            block = o.block_size
            draft_inputs = torch.full((b, block), self.noise_token, dtype=torch.int64, device=device)
            draft_inputs[:, 0].copy_(pending)
            draft_lengths = active.to(torch.int32) * block
            draft_meta = Metadata.pack(
                before,
                draft_lengths,
                state_rows,
                o.inputs.page_tables,
                draft_inputs,
                o.inputs.live_rows,
                token_capacity=b * block,
                sample_count=b * block,
                rotary_offset=mrope_delta,
                page_row_indices=safe,
            )
            (unary, shortlist_ids), selector_features, _ = self.draft(draft_meta)
            block_state = self.proposal_block.begin(device)
            markov_token = torch.where(active, pending, 0)
            walk_args = (
                self.draft.selector.weights,
                selector_features,
                unary,
                shortlist_ids,
                markov_token,
                o.requests,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                seed,
                base_offset,
                block_state,
            )
            if can_fused_selector_draft_walk(*walk_args, valid_vocabulary=self.vocab_size):
                fused_selector_draft_walk(*walk_args, valid_vocabulary=self.vocab_size)
            else:
                for i, sampler in enumerate(proposals):
                    shortlist_scores = self.draft.selector.score_shortlist(
                        markov_token, i, selector_features, unary, shortlist_ids
                    )
                    p_scratch = {
                        k: torch.empty(sh, dtype=dt, device=device)
                        for k, (sh, dt) in sampler.layout.items()
                    }
                    p_scratch["support_ids"] = block_state["support_ids"][i]
                    p_scratch["support_probabilities"] = block_state["support_probabilities"][i]
                    sampler.run(
                        p_scratch,
                        None,
                        shortlist_ids=shortlist_ids[:, i],
                        shortlist_scores=shortlist_scores,
                        candidates=drafts,
                        seed=seed,
                        offset=base_offset + 4 * i,
                        sampled=sampled,
                    )
                    drafts[:, i].copy_(sampled)
                    self.proposal_block.retain(block_state, i, p_scratch, sampled)
                    markov_token = sampled.clone()
            sparse_support = self.proposal_block.finish(
                block_state, drafts, probabilities, valid, sampled, active, limits
            )
            if self.vocabulary_parallel:
                assert sparse_support is not None and draft_tile_masses is not None
                support_ids, support_probs = sparse_support
                _scatter_sharded_draft_probs_op(
                    support_ids,
                    support_probs,
                    probabilities,
                    draft_tile_masses,
                    self._vocab_start_tensor,
                    self.vocab_size,
                )

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        metadata = pack_speculative_metadata(
            o.inputs.row_slot_ids[:b],
            limits,
            active,
            before,
            candidates,
            o.inputs,
            mrope_delta=o.pool.reserved_region(MROPE_DELTA_REGION),
            page_tokens=o.page_tokens,
            loop_swa_window=o.loop_swa_window,
            paged_swa=o.pool.paged_swa,
            swa_blocks=self.swa_blocks,
            dcp_rank=0 if o.dcp is None else o.dcp.rank_tensor,
            dcp_size=1 if o.dcp is None else o.dcp.dcp_size,
        )
        gd = getattr(target, "grammar_delivery", None)
        cu_i32 = metadata.indexed.query_start_loc[:b]
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            row_counts = metadata.indexed.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                o.inputs.live_rows,
                metadata.indexed.num_tokens,
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        hidden, logits, auxiliary, swa_records = self.decoder(metadata)
        assert hidden is not None and logits is not None and auxiliary is not None
        # V3: run pure-local fc projection (zero collective) before sampling/verify/commit so
        # no DCP_REGION collective ever overlaps with sampling_runtime or logprob_runtime.
        ctx_local = self.context.project_local(auxiliary)
        if self.vocabulary_parallel:
            local = logits.view(b, w, -1)
            target_tile_masses = torch.empty((b, w, blocks), dtype=torch.float32, device=device)
            p, target_valid, _ = target.run(
                local,
                drafts,
                tile_masses=target_tile_masses,
                token_limits=limits,
                **({"row_offsets": cu_i32} if gd is not None else {}),
            )
            acceptance = verify.run(
                probabilities,
                drafts,
                p,
                valid,
                target_valid,
                token_limits=limits,
                draft_tile_masses=draft_tile_masses,
                target_tile_masses=target_tile_masses,
            )
            committed = commit(local, acceptance=acceptance, inputs=candidates)
        else:
            logits_3d = logits.view(b, w, -1)
            target.run(
                scratch["target"],
                logits_3d,
                candidates=drafts,
                **({"row_offsets": cu_i32} if gd is not None else {}),
            )
            acceptance = verify.run(
                scratch["verify"],
                probabilities,
                scratch["target"]["probabilities"],
                scratch["target"]["valid"],
                drafts=drafts,
                draft_valid=valid,
            )
            committed = commit(logits_3d, acceptance=acceptance, inputs=candidates)
        ctx_kv = self.context.finish_projection(ctx_local)
        self.commit_state(slots, committed.emitted_count, swa_records, metadata, hidden)
        ctx_meta = _context_meta(metadata.indexed, before)
        self.context.scatter(ctx_kv, committed.emitted_count.to(torch.int64), ctx_meta)
        return committed


__all__ = [
    "DFLASH_STATE_ROW_BYTES",
    "DFLASH_WEIGHT_BYTES",
    "DFLASH_WEIGHT_BYTES_TP9",
    "DFlashSpeculativePreparation",
    "PreparedDFlashPrefill",
    "PreparedDFlashSpeculativeDecode",
    "load_dflash_config",
]
