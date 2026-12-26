# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-allocation Helios text prefill, decode, and resume wrappers for GLM-5.4 SM103."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery
from hyperflare_recipes.components.paged_batch import (
    Metadata,
    gather_rotary_offset,
    prepare_batch,
)
from hyperflare_recipes.components.prompt_logprobs import (
    BLOCK_ROWS as PROMPT_SCORING_BLOCK_ROWS,
    PreparedPromptReduction,
    PromptScoring,
)
from hyperflare_recipes.components.resume import PreparedResumeState
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import Glm54Config, PAGE_TOKENS, VOCAB_SIZE
from .decoder import PreparedGlm54Decoder
from .linear import run_linear_into, swizzled_mxfp8_scale_bytes
from .mtp import PreparedGlm54Mtp
from .pool import ContinuationPool
from .weights import Glm54ModelWeights


# ---------------------------------------------------------------------------
# Zero-alloc Triton metadata packers (Metadata -> Glm54 MLA / MTP inputs)
# ---------------------------------------------------------------------------


@triton.jit
def _pack_mla_inputs_kernel(
    PositionsPtr,
    RequestsPtr,
    StateRowsPtr,
    StartsPtr,
    LengthsPtr,
    PageTablePtr,
    RotaryPosPtr,
    SeqPosOutPtr,
    ReqOutPtr,
    SlotMapOutPtr,
    StateSlotOutPtr,
    SeqLensOutPtr,
    PosOutPtr,
    NUM_TOKENS,
    NUM_ROWS,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    IS_3D: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
):
    """Pack ``Metadata`` into GLM-5.4 MLA int32 indices + contiguous ``[3, M]`` / ``[M]`` positions."""
    pid = tl.program_id(0)
    if pid < NUM_ROWS:
        st = tl.load(StartsPtr + pid).to(tl.int64)
        ln = tl.load(LengthsPtr + pid).to(tl.int64)
        seq_len = tl.where(ln > 0, st + ln, 0).to(tl.int32)
        tl.store(SeqLensOutPtr + pid, seq_len)

    if pid >= NUM_TOKENS:
        return

    pos = tl.load(PositionsPtr + pid).to(tl.int64)
    req = tl.load(RequestsPtr + pid).to(tl.int64)
    valid = (pos >= 0) & (req >= 0) & (req < NUM_ROWS)
    tl.store(SeqPosOutPtr + pid, tl.where(valid, pos, -1).to(tl.int32))
    tl.store(ReqOutPtr + pid, tl.where(valid, req, 0).to(tl.int32))

    state_row = tl.load(StateRowsPtr + req, mask=valid, other=-1).to(tl.int32)
    tl.store(StateSlotOutPtr + pid, tl.where(valid, state_row, -1))

    lpage = pos // PAGE_SIZE
    in_table = valid & (lpage < TABLE_WIDTH)
    phys_page = tl.load(PageTablePtr + req * TABLE_WIDTH + lpage, mask=in_table, other=-1).to(tl.int64)
    slot_ok = in_table & (phys_page >= 0)
    slot = tl.where(slot_ok, phys_page * PAGE_SIZE + (pos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(SlotMapOutPtr + pid, slot)

    if IS_3D:
        for axis in tl.static_range(3):
            rp = tl.load(RotaryPosPtr + pid.to(tl.int64) * 3 + axis, mask=valid, other=0).to(tl.int64)
            rp = tl.where(valid & (rp >= 0), rp, 0)
            tl.store(PosOutPtr + axis * NUM_TOKENS + pid, rp)
    else:
        if HAS_ROTARY:
            rp = tl.load(RotaryPosPtr + pid, mask=valid, other=0).to(tl.int64)
            rp = tl.where(valid & (rp >= 0), rp, 0)
        else:
            rp = tl.where(valid, pos, 0)
        tl.store(PosOutPtr + pid, rp)


@triton.jit
def _pack_prefill_mtp_absorb_kernel(
    TokenIdsPtr,
    RotaryPosPtr,
    StartsPtr,
    LengthsPtr,
    StateRowsPtr,
    PrevRotaryOffsetPtr,
    DraftPageTablePtr,
    DraftTokOutPtr,
    DraftSrcHiddenIdxPtr,
    DraftUsePrevMaskPtr,
    DraftSeqPosOutPtr,
    DraftSlotMapOutPtr,
    DraftStateSlotOutPtr,
    DraftReqOutPtr,
    DraftPos3dOutPtr,
    DraftSeqLenOutPtr,
    NUM_TOKENS,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Build shifted ``(tok[j+skip], hidden[j+skip-1])`` inputs for single-request prefill MTP absorption."""
    pid = tl.program_id(0)
    before = tl.load(StartsPtr + 0).to(tl.int64)
    length = tl.load(LengthsPtr + 0).to(tl.int64)
    state_row = tl.load(StateRowsPtr + 0).to(tl.int32)
    prev_delta = tl.load(PrevRotaryOffsetPtr + 0).to(tl.int64)

    skip = tl.where(before == 0, 1, 0)
    draft_len = tl.maximum(length - skip, 0)
    start_pos = tl.maximum(before - 1, 0)

    if pid == 0:
        tl.store(DraftSeqLenOutPtr + 0, tl.where(draft_len > 0, start_pos + draft_len, 0).to(tl.int32))

    if pid >= NUM_TOKENS:
        return

    live = pid < draft_len
    src_tok_idx = tl.minimum(pid + skip, NUM_TOKENS - 1)
    tok_id = tl.load(TokenIdsPtr + src_tok_idx, mask=live, other=0).to(tl.int64)
    tl.store(DraftTokOutPtr + pid, tl.where(live, tok_id, 0))

    use_prev = live & (pid == 0) & (before > 0)
    src_h_idx = tl.maximum(src_tok_idx - 1, 0)
    tl.store(DraftSrcHiddenIdxPtr + pid, src_h_idx.to(tl.int64))
    tl.store(DraftUsePrevMaskPtr + pid, use_prev.to(tl.int8))

    dpos = start_pos + pid
    tl.store(DraftSeqPosOutPtr + pid, tl.where(live, dpos, -1).to(tl.int32))
    tl.store(DraftStateSlotOutPtr + pid, tl.where(live, state_row, -1))
    tl.store(DraftReqOutPtr + pid, tl.full([], 0, tl.int32))

    lpage = dpos // PAGE_SIZE
    in_table = live & (lpage < TABLE_WIDTH)
    phys_page = tl.load(DraftPageTablePtr + lpage, mask=in_table, other=-1).to(tl.int64)
    slot_ok = in_table & (phys_page >= 0)
    slot = tl.where(slot_ok, phys_page * PAGE_SIZE + (dpos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(DraftSlotMapOutPtr + pid, slot)

    for axis in tl.static_range(3):
        prev_rp = tl.maximum(before - 1 + prev_delta, 0)
        tab_rp = tl.load(RotaryPosPtr + src_h_idx.to(tl.int64) * 3 + axis, mask=live & ~use_prev, other=0).to(tl.int64)
        rp = tl.where(use_prev, prev_rp, tab_rp)
        rp = tl.where(live & (rp >= 0), rp, 0)
        tl.store(DraftPos3dOutPtr + axis * NUM_TOKENS + pid, rp)


@dataclass(frozen=True)
class Glm54LmHeadScratch:
    """Shared preallocated scratch for GLM-5.4 LM head projection (BF16 or MXFP8)."""

    max_rows: int
    sample_hidden: torch.Tensor  # [max_rows, 6144] bf16
    logits: torch.Tensor  # [max_rows, 154880] bf16
    act_q: torch.Tensor
    act_sf: torch.Tensor
    out_pad: torch.Tensor
    workspace: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_rows: int,
        config: Glm54Config,
        device: torch.device,
        *,
        workspace: torch.Tensor,
    ) -> Glm54LmHeadScratch:
        r = int(max_rows)
        h = config.hidden_size
        v = config.vocab_size
        return cls(
            max_rows=r,
            sample_hidden=torch.empty((r, h), dtype=torch.bfloat16, device=device),
            logits=torch.empty((r, v), dtype=torch.bfloat16, device=device),
            act_q=torch.empty((r * h,), dtype=torch.uint8, device=device),
            act_sf=torch.empty((swizzled_mxfp8_scale_bytes(r, h),), dtype=torch.uint8, device=device),
            out_pad=torch.empty((r * v,), dtype=torch.bfloat16, device=device),
            workspace=workspace,
        )

    def project(
        self,
        hidden: torch.Tensor,
        lm_head,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = int(hidden.shape[0])
        dst = self.logits[:rows] if out is None else out
        run_linear_into(
            hidden,
            lm_head,
            dst,
            act_q=self.act_q,
            act_sf=self.act_sf,
            out_pad_buf=self.out_pad,
            workspace=self.workspace,
        )
        return dst


@dataclass(frozen=True)
class Glm54GenerationScratch:
    """Shared zero-alloc embedding + packed MLA metadata buffers for one capacity."""

    tok_idx: torch.Tensor  # [M] int64
    embeds: torch.Tensor  # [M, 6144] bf16
    normed_hidden: torch.Tensor  # [M, 6144] bf16
    seq_positions: torch.Tensor  # [M] int32
    requests: torch.Tensor  # [M] int32
    slot_mapping: torch.Tensor  # [M] int32
    state_slots: torch.Tensor  # [M] int32
    seq_lens: torch.Tensor  # [R] int32
    block_table: torch.Tensor  # [R, blocks] int32 (stable address for KV staging)
    pos_3d: torch.Tensor | None  # [3, M] int64 (prefill)
    pos_1d: torch.Tensor  # [M] int64 (decode)
    # Optional prefill MTP absorption scratch (shared across prefill capacities)
    previous_hidden: torch.Tensor | None = None  # [1, 6144] bf16
    draft_tok: torch.Tensor | None = None  # [M] int64
    draft_src_h_idx: torch.Tensor | None = None  # [M] int64
    draft_use_prev: torch.Tensor | None = None  # [M] int8
    draft_prev_h: torch.Tensor | None = None  # [M, 6144] bf16
    draft_seq_pos: torch.Tensor | None = None  # [M] int32
    draft_slot_map: torch.Tensor | None = None  # [M] int32
    draft_state_slots: torch.Tensor | None = None  # [M] int32
    draft_req: torch.Tensor | None = None  # [M] int32
    draft_pos_3d: torch.Tensor | None = None  # [3, M] int64
    draft_seq_len: torch.Tensor | None = None  # [1] int32

    @classmethod
    def allocate(
        cls,
        num_tokens: int,
        rows: int,
        blocks: int,
        config: Glm54Config,
        device: torch.device,
        *,
        is_prefill: bool,
        with_mtp_absorb: bool = False,
    ) -> Glm54GenerationScratch:
        m = int(num_tokens)
        r = int(rows)
        h = config.hidden_size
        extra = {}
        if with_mtp_absorb:
            extra = dict(
                previous_hidden=torch.empty((1, h), dtype=torch.bfloat16, device=device),
                draft_tok=torch.empty((m,), dtype=torch.int64, device=device),
                draft_src_h_idx=torch.empty((m,), dtype=torch.int64, device=device),
                draft_use_prev=torch.empty((m,), dtype=torch.int8, device=device),
                draft_prev_h=torch.empty((m, h), dtype=torch.bfloat16, device=device),
                draft_seq_pos=torch.empty((m,), dtype=torch.int32, device=device),
                draft_slot_map=torch.empty((m,), dtype=torch.int32, device=device),
                draft_state_slots=torch.empty((m,), dtype=torch.int32, device=device),
                draft_req=torch.zeros((m,), dtype=torch.int32, device=device),
                draft_pos_3d=torch.empty((3, m), dtype=torch.int64, device=device),
                draft_seq_len=torch.zeros((1,), dtype=torch.int32, device=device),
            )
        return cls(
            tok_idx=torch.empty((m,), dtype=torch.int64, device=device),
            embeds=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            normed_hidden=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            seq_positions=torch.empty((m,), dtype=torch.int32, device=device),
            requests=torch.empty((m,), dtype=torch.int32, device=device),
            slot_mapping=torch.empty((m,), dtype=torch.int32, device=device),
            state_slots=torch.empty((m,), dtype=torch.int32, device=device),
            seq_lens=torch.empty((r,), dtype=torch.int32, device=device),
            block_table=torch.full((r, int(blocks)), -1, dtype=torch.int32, device=device),
            pos_3d=torch.empty((3, m), dtype=torch.int64, device=device) if is_prefill else None,
            pos_1d=torch.empty((m,), dtype=torch.int64, device=device),
            **extra,
        )

    def slice(self, num_tokens: int, rows: int) -> Glm54GenerationScratch:
        m, r = int(num_tokens), int(rows)
        return Glm54GenerationScratch(
            tok_idx=self.tok_idx[:m],
            embeds=self.embeds[:m],
            normed_hidden=self.normed_hidden[:m],
            seq_positions=self.seq_positions[:m],
            requests=self.requests[:m],
            slot_mapping=self.slot_mapping[:m],
            state_slots=self.state_slots[:m],
            seq_lens=self.seq_lens[:r],
            block_table=self.block_table[:r],
            pos_3d=None if self.pos_3d is None else self.pos_3d[:, :m].contiguous() if m != self.pos_3d.shape[1] else self.pos_3d,
            pos_1d=self.pos_1d[:m],
            previous_hidden=self.previous_hidden,
            draft_tok=None if self.draft_tok is None else self.draft_tok[:m],
            draft_src_h_idx=None if self.draft_src_h_idx is None else self.draft_src_h_idx[:m],
            draft_use_prev=None if self.draft_use_prev is None else self.draft_use_prev[:m],
            draft_prev_h=None if self.draft_prev_h is None else self.draft_prev_h[:m],
            draft_seq_pos=None if self.draft_seq_pos is None else self.draft_seq_pos[:m],
            draft_slot_map=None if self.draft_slot_map is None else self.draft_slot_map[:m],
            draft_state_slots=None if self.draft_state_slots is None else self.draft_state_slots[:m],
            draft_req=None if self.draft_req is None else self.draft_req[:m],
            draft_pos_3d=(
                None
                if self.draft_pos_3d is None
                else (self.draft_pos_3d[:, :m].contiguous() if m != self.draft_pos_3d.shape[1] else self.draft_pos_3d)
            ),
            draft_seq_len=self.draft_seq_len,
        )


def pack_mla_inputs_from_metadata(
    metadata: Metadata,
    gen_scratch: Glm54GenerationScratch,
    *,
    is_prefill: bool,
) -> torch.Tensor:
    """Populate ``gen_scratch`` int32 MLA index tensors from ``metadata`` and return RoPE positions."""
    m = int(metadata.token_ids.shape[0])
    rows = int(metadata.starts.shape[0])
    has_rotary = metadata.rotary_positions is not None
    is_3d = is_prefill and has_rotary and metadata.rotary_positions.ndim == 2 and metadata.rotary_positions.shape[1] == 3
    if is_3d:
        assert gen_scratch.pos_3d is not None
        pos_out = gen_scratch.pos_3d
        rotary_ptr = metadata.rotary_positions.contiguous()
    else:
        pos_out = gen_scratch.pos_1d
        rotary_ptr = (
            metadata.rotary_positions.reshape(-1).contiguous()
            if has_rotary
            else metadata.positions
        )
    grid = (max(m, rows),)
    _pack_mla_inputs_kernel[grid](
        metadata.positions,
        metadata.requests,
        metadata.state_rows,
        metadata.starts,
        metadata.lengths,
        metadata.page_table,
        rotary_ptr,
        gen_scratch.seq_positions,
        gen_scratch.requests,
        gen_scratch.slot_mapping,
        gen_scratch.state_slots,
        gen_scratch.seq_lens,
        pos_out,
        m,
        rows,
        TABLE_WIDTH=int(metadata.page_table.shape[1]),
        PAGE_SIZE=PAGE_TOKENS,
        IS_3D=is_3d,
        HAS_ROTARY=has_rotary,
        num_warps=4,
    )
    return pos_out


class PreparedGlm54PromptScoring:
    """Blocked ``BLOCK_ROWS=64`` prompt-logprobs scorer reusing GLM-5.4's BF16/MXFP8 ``lm_head``."""

    def __init__(
        self,
        tokens: int,
        lm_head,
        lm_head_scratch: Glm54LmHeadScratch,
        scoring: PromptScoring,
        *,
        vocabulary: int,
        session,
        name: str,
        device: torch.device,
        core_storage=None,
    ) -> None:
        total_tokens = int(tokens)
        rows = min(PROMPT_SCORING_BLOCK_ROWS, total_tokens)
        if total_tokens <= 0:
            raise ValueError(f"PreparedGlm54PromptScoring requires positive tokens, got {total_tokens}")
        if lm_head_scratch.max_rows < rows:
            raise ValueError(
                f"lm_head_scratch.max_rows={lm_head_scratch.max_rows} must be >= {rows} for prompt scoring"
            )
        self.tokens = total_tokens
        self.lm_head = lm_head
        self.lm_head_scratch = lm_head_scratch
        self.offset = persistent_copy(torch.tensor([0], dtype=torch.int32, device=device))
        record_numeric_tensor(self.offset)
        parts = []
        with transient_storage_context(core_storage):
            for start in range(0, total_tokens, rows):
                count = min(rows, total_tokens - start)
                reduction = PreparedPromptReduction(
                    lm_head_scratch.logits[:count],
                    scoring.outputs.targets,
                    scoring.outputs.values,
                    scoring.frame,
                    start=start,
                    vocabulary=vocabulary,
                    offset=self.offset,
                    runtime=scoring.runtime,
                    session=session,
                    coordinator=None,
                    name=f"{name}.reduce{start}",
                ).functional(session=session)
                parts.append((start, count, reduction))
        self.parts = tuple(parts)

    def __call__(self, normed_hidden: torch.Tensor) -> None:
        for start, count, reduction in self.parts:
            logits = self.lm_head_scratch.project(
                normed_hidden[start : start + count],
                self.lm_head,
            )
            reduction(logits)


class PreparedGlm54Generation:
    """CUDA-graph-capturable single-GPU GLM-5.4 prefill or decode step with optional vision & MTP absorb."""

    def __init__(
        self,
        decoder: PreparedGlm54Decoder,
        pool: ContinuationPool,
        inputs,
        requests,
        completion,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        *,
        mode: str,
        tokens: int,
        rows: int,
        blocks: int,
        shard,
        session,
        name: str,
        gen_scratch: Glm54GenerationScratch,
        lm_head_scratch: Glm54LmHeadScratch,
        vision_state=None,
        sample: bool = True,
        scoring: PromptScoring | None = None,
        core_storage=None,
        mtp_absorb: PreparedGlm54Mtp | None = None,
        draft_tables: torch.Tensor | None = None,
        dflash_context=None,
    ) -> None:
        self.decoder = decoder
        self.weights = decoder.weights
        self.config = decoder.config
        self.pool = pool
        self.inputs = inputs
        self.requests = requests
        self.sequence = submission_sequence
        self.mode = mode
        self.tokens = int(tokens)
        self.rows = int(rows)
        self.sample = bool(sample)
        self.gen_scratch = gen_scratch
        self.lm_head_scratch = lm_head_scratch
        self.vision_state = vision_state if mode == "prefill" else None
        self.mtp_absorb = mtp_absorb
        self.draft_tables = draft_tables
        self.dflash_context = dflash_context if mode == "prefill" else None

        device = pool.backing.device
        meta_template = Metadata.allocate(
            self.tokens,
            self.rows,
            blocks,
            device,
            max_query_tokens=self.tokens if mode == "prefill" else 1,
        )
        self.batch = prepare_batch(
            inputs,
            requests,
            meta_template,
            mode=mode,
            shard=shard,
            pool=pool,
            page_tokens=PAGE_TOKENS,
            validate_prefill=(
                self.vision_state.validate_prefill
                if self.vision_state is not None
                else None
            ),
        )
        self.validation = PreparedAllReduce(
            self.batch.validation_input,
            self.batch.validation_sum,
            runtime=None,
            coordinator=None,
            session=session,
            name=f"{name}.validation",
        )
        args = (
            requests,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            completion,
            frame_index,
            submission_sequence,
        )
        self.completion = PreparedSampling(
            lm_head_scratch.logits[: self.rows],
            *args,
            sample_enabled=inputs.sample_enabled[: self.rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.validation.functional(session=session)
        self.batch.functional()
        self.prompt_scoring = (
            PreparedGlm54PromptScoring(
                self.tokens,
                self.weights.lm_head,
                lm_head_scratch,
                scoring,
                vocabulary=self.config.vocab_size,
                session=session,
                name=f"{name}.prompt_scoring",
                device=device,
                core_storage=core_storage,
            )
            if scoring is not None
            else None
        )

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> None:
        s = self.gen_scratch
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)

        prev_rotary_offset = None
        if self.mtp_absorb is not None:
            assert s.previous_hidden is not None
            gather_rows(self.pool.last_hidden, metadata.state_rows[:1], s.previous_hidden)
            prev_rotary_offset = gather_rotary_offset(self.pool.rotary_offset, metadata.state_rows[:1])

        if self.sample:
            publish_single_token_grammar_proposals(
                self.requests,
                self.inputs.row_slot_ids[: self.rows],
                self.inputs.row_generations[: self.rows],
                self.inputs.live_rows,
                self.sequence,
            )

        # 1. Embed tokens (+ inject visual image/video features on prefill)
        s.tok_idx.copy_(metadata.token_ids)
        s.tok_idx.clamp_(0, self.config.vocab_size - 1)
        torch.index_select(self.weights.embedding, 0, s.tok_idx, out=s.embeds)
        if self.vision_state is not None:
            self.vision_state.inject(metadata, s.embeds)

        # 2. Pack metadata -> GLM-5.4 MLA indices + 3D/1D MRoPE positions
        s.block_table.copy_(metadata.page_table)
        rope_positions = pack_mla_inputs_from_metadata(metadata, s, is_prefill=(self.mode == "prefill"))

        dflash_aux = dflash_src_idx = dflash_live_mask = None
        dflash_out_rows = 0
        if self.dflash_context is not None:
            dflash_aux, dflash_src_idx, dflash_live_mask, dflash_out_rows = (
                self.dflash_context.prepare_prefill_capture(metadata, num_tokens=self.tokens)
            )

        # 3. 106-effective-layer LoopLM forward
        self.decoder.forward(
            s.embeds,
            self.pool,
            positions=rope_positions,
            seq_positions=s.seq_positions,
            slot_mapping=s.slot_mapping,
            block_table=s.block_table,
            requests=s.requests,
            state_slots=s.state_slots,
            seq_lens=s.seq_lens,
            num_live_tokens=metadata.live_counts[:1],
            out_hidden=s.normed_hidden,
            apply_final_norm=True,
            dflash_aux=dflash_aux,
            dflash_tap_ids=(
                self.dflash_context.config.target_layers if self.dflash_context is not None else ()
            ),
            dflash_src_indices=dflash_src_idx,
            dflash_live_mask=dflash_live_mask,
        )

        # 3b. Optional prompt-logprobs scoring over all M post-norm hidden rows in BLOCK_ROWS=64 chunks
        if self.prompt_scoring is not None:
            self.prompt_scoring(s.normed_hidden)

        # 4. Save final normalized hidden state into continuation pool & commit batch state
        sample_h = self.lm_head_scratch.sample_hidden[: self.rows]
        torch.index_select(s.normed_hidden, 0, metadata.sample_indices, out=sample_h)
        save_hidden(sample_h, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        self.batch.finish(metadata)

        # 5. Sample next token (or record non-terminal prefill completion)
        if self.sample:
            logits = self.lm_head_scratch.project(sample_h, self.weights.lm_head)
            self.completion.run(logits)
        else:
            self.completion.record_completion()

        # 6a. Prefill DFlash2 context absorption (trailing compact window <= 2048 tokens)
        if self.dflash_context is not None:
            self.dflash_context.absorb_prefill(dflash_out_rows)

        # 6b. Prefill Layer-78 MTP draft KV + index cache absorption (cache_only=True)
        if self.mtp_absorb is not None:
            assert (
                self.draft_tables is not None
                and s.previous_hidden is not None
                and s.draft_tok is not None
                and s.draft_src_h_idx is not None
                and s.draft_use_prev is not None
                and s.draft_prev_h is not None
                and s.draft_seq_pos is not None
                and s.draft_slot_map is not None
                and s.draft_state_slots is not None
                and s.draft_req is not None
                and s.draft_pos_3d is not None
                and s.draft_seq_len is not None
                and prev_rotary_offset is not None
            )
            slot = self.inputs.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
            draft_table_row = self.draft_tables[slot]
            rotary_in = (
                metadata.rotary_positions.contiguous()
                if (metadata.rotary_positions is not None and metadata.rotary_positions.ndim == 2 and metadata.rotary_positions.shape[1] == 3)
                else metadata.positions[:, None].expand(self.tokens, 3).contiguous()
            )
            _pack_prefill_mtp_absorb_kernel[(self.tokens,)](
                metadata.token_ids,
                rotary_in,
                metadata.starts,
                metadata.lengths,
                metadata.state_rows,
                prev_rotary_offset,
                draft_table_row,
                s.draft_tok,
                s.draft_src_h_idx,
                s.draft_use_prev,
                s.draft_seq_pos,
                s.draft_slot_map,
                s.draft_state_slots,
                s.draft_req,
                s.draft_pos_3d,
                s.draft_seq_len,
                self.tokens,
                TABLE_WIDTH=int(draft_table_row.shape[1]),
                PAGE_SIZE=PAGE_TOKENS,
                num_warps=4,
            )
            torch.index_select(s.normed_hidden, 0, s.draft_src_h_idx, out=s.draft_prev_h)
            use_prev_mask = s.draft_use_prev.bool()[:, None]
            s.draft_prev_h.copy_(torch.where(use_prev_mask, s.previous_hidden, s.draft_prev_h))
            self.mtp_absorb.forward(
                s.draft_tok,
                s.draft_prev_h,
                self.pool,
                positions=s.draft_pos_3d,
                seq_positions=s.draft_seq_pos,
                slot_mapping=s.draft_slot_map,
                block_table=draft_table_row,
                requests=s.draft_req,
                state_slots=s.draft_state_slots,
                seq_lens=s.draft_seq_len,
                cache_only=True,
            )


class PreparedGlm54Resume:
    """CUDA-graph-capturable single-GPU resume sampling from ``pool.last_hidden`` via BF16/MXFP8 ``lm_head``."""

    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")

    def __init__(
        self,
        weights: Glm54ModelWeights,
        requests,
        pool: ContinuationPool,
        inputs,
        records,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        rows: int,
        session,
        name: str,
        lm_head_scratch: Glm54LmHeadScratch,
        grammar_delivery=None,
    ) -> None:
        self.weights = weights
        self.requests = requests
        self.inputs = inputs
        self.sequence = sequence
        self._rows = int(rows)
        self.lm_head_scratch = lm_head_scratch
        self.grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery)

        self.state = PreparedResumeState(
            requests,
            pool.last_hidden,
            inputs.row_slot_ids[: self._rows],
            inputs.row_generations[: self._rows],
            inputs.live_rows,
            world_size=1,
            state_rows=inputs.request_state_rows,
        )
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=None,
            coordinator=None,
            session=session,
            name=f"{name}.validation",
        )
        args = (
            requests,
            inputs.row_slot_ids[: self._rows],
            inputs.row_generations[: self._rows],
            inputs.live_rows,
            records,
            frame,
            sequence,
        )
        self.completion = PreparedSampling(
            lm_head_scratch.logits[: self._rows],
            *args,
            grammar_delivery=False if self.grammar_delivery is None else self.grammar_delivery,
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.validation.functional(session=session)
        self.state.functional()

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> None:
        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        if self.grammar_delivery is not None:
            publish_single_token_grammar_proposals(
                self.requests,
                self.inputs.row_slot_ids[: self._rows],
                self.inputs.row_generations[: self._rows],
                self.inputs.live_rows,
                self.sequence,
                grammar_delivery=self.grammar_delivery,
            )
        logits = self.lm_head_scratch.project(hidden, self.weights.lm_head)
        self.completion.run(logits)


__all__ = [
    "Glm54GenerationScratch",
    "Glm54LmHeadScratch",
    "PreparedGlm54Generation",
    "PreparedGlm54Resume",
    "pack_mla_inputs_from_metadata",
]
