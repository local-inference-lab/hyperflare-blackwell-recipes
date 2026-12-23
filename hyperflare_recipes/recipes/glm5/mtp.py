# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GlmMoeDsa L=78 NextN MTP draft proposal, target-feedback absorption, and speculative rounds."""

from __future__ import annotations

import torch
from flashinfer.triton.norm import rms_norm, rms_norm_add_residual

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.three_tier_moe import (
    ParallaxPrefillStager,
    PreparedThreeTierMoE,
    PreparedTrtllmTierRunner,
    get_or_create_trtllm_runner,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.sampling import PreparedSampling, RUNNING
from ignition.components.state import gather_rows, save_hidden, scatter_rows
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import bind_scratch

from .attention import PreparedGlm5Attention, token_slots_from_pages
from .config import PAGE_TOKENS
from .decoder import Glm5Scratch, PreparedGlm5Decoder
from .pool import ContinuationPool
from .weights import Rank0ModelWeights


def prepare_draft_logical_topk(
    saved_logical: torch.Tensor,
    saved_lengths: torch.Tensor,
    positions: torch.Tensor,
    *,
    step_idx: int,
    topk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare deduplicated logical top-k positions for L=78 MTP draft proposal at ``step_idx``.

    Returns logical ``(selected_indices [rows, topk], selected_lengths [rows])``;
    ``PreparedGlm5Attention`` maps logical positions through ``draft_page_tables`` inside MLA kernels.
    """
    rows = saved_logical.shape[0]
    device = saved_logical.device
    logical = saved_logical.clone()
    lengths = saved_lengths.reshape(rows).to(torch.int32).clone()

    vis_len = (positions + 1).clamp_min(0).to(torch.int32)
    short = (positions >= 0) & (vis_len <= topk)
    seq_range = torch.arange(topk, dtype=torch.int32, device=device)[None, :].expand(rows, -1)
    short_logical = torch.where(seq_range < vis_len[:, None], seq_range, -1)
    logical = torch.where(short[:, None], short_logical, logical)
    lengths = torch.where(short, vis_len, lengths)

    # When history > topk, ensure base_pos (= before - 1) and any newly proposed draft positions
    # (before .. before - 1 + step_idx) are present without duplicating base_pos.
    if step_idx >= 0:
        long_active = (positions >= 0) & (vis_len > topk)
        kept = topk - step_idx
        base_pos = positions.to(torch.int32) - int(step_idx)
        has_base = (logical[:, :kept] == base_pos[:, None]).any(dim=1)
        need_base = long_active & (~has_base)
        logical[:, kept - 1] = torch.where(need_base, base_pos, logical[:, kept - 1])
        if step_idx > 0:
            new_offsets = torch.arange(1, step_idx + 1, dtype=torch.int32, device=device)
            new_pos = base_pos[:, None] + new_offsets[None, :]
            logical[:, kept:] = torch.where(long_active[:, None], new_pos, logical[:, kept:])
        lengths = torch.where(long_active, torch.full_like(lengths, topk), lengths)

    valid = (positions[:, None] >= 0) & (logical >= 0) & (logical <= positions[:, None])
    final_logical = torch.where(valid, logical, -1).to(torch.int32)
    final_len = torch.where(positions >= 0, lengths.clamp(0, topk), 0).to(torch.int32)
    return final_logical.contiguous(), final_len.contiguous()


class PreparedGlm5MTP:
    """Prepared ``model.layers.78`` NextN MTP module (draft proposal or ``cache_only`` absorption)."""

    def __init__(
        self,
        weights: Rank0ModelWeights,
        pool: ContinuationPool,
        token_ids_ex: torch.Tensor,
        hidden_ex: torch.Tensor,
        page_table_ex: torch.Tensor,
        num_rows_ex: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        mode: str,
        cache_only: bool,
        moe_step_idx: int = 0,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        body_arena: torch.Tensor | None = None,
        trtllm_runner_cache: dict[tuple, PreparedTrtllmTierRunner] | None = None,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        if weights.mtp is None:
            raise ValueError("PreparedGlm5MTP requires loaded L=78 MTP weights")
        cfg = weights.config
        mtp_w = weights.mtp
        rows = token_ids_ex.numel()
        device = hidden_ex.device
        self.config = cfg
        self.mtp_weights = mtp_w
        self.pool = pool
        self.cache_only = bool(cache_only)
        self.eps = float(cfg.rms_norm_eps)
        self._session = session

        embed_ex = declaration_tensor(examples, "glm5.mtp.embed_ex", (rows, cfg.hidden_size), torch.bfloat16, device)
        joined_ex = declaration_tensor(examples, "glm5.mtp.joined_ex", (rows, 2 * cfg.hidden_size), torch.bfloat16, device)
        resid_ex = declaration_tensor(examples, "glm5.mtp.resid_ex", (rows, cfg.hidden_size), torch.bfloat16, device)
        norm_ex = declaration_tensor(examples, "glm5.mtp.norm_ex", (rows, cfg.hidden_size), torch.bfloat16, device)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            token_ids_ex,
            embed_ex,
            num_rows=num_rows_ex,
            session=session,
            name=f"{name}.embed",
        ).functional(session=session, dynamic_inputs=True)

        self.eh_proj = UnquantizedProjection(
            joined_ex,
            mtp_w.tensors["eh_proj"],
            resid_ex,
            session=session,
            name=f"{name}.eh_proj",
        ).functional(session=session)

        schedule = cfg.schedule_for(
            mtp=True,
            index_share_for_mtp_iteration=pool.index_share_for_mtp_iteration,
        )
        is_full_indexer = schedule.mtp_type == "full"
        self.is_full_indexer = is_full_indexer
        self.attention = PreparedGlm5Attention(
            cfg.mtp_layer_index,
            mtp_w.attention,
            norm_ex,
            pool,
            page_table_ex,
            inv_freq,
            config=cfg,
            mode=mode,
            is_full_indexer=is_full_indexer,
            cache_only=self.cache_only,
            session=session,
            name=f"{name}.attn",
            workspace=workspace,
            examples=examples,
        )

        self.moe = None
        self.head = None
        self.logit_shape = (rows, cfg.vocab_size)
        self.logit_dtype = torch.float32 if isinstance(weights.head, torch.Tensor) else torch.bfloat16
        if not self.cache_only:
            runner_cache = {} if trtllm_runner_cache is None else trtllm_runner_cache
            hbm_runner = None
            grace_direct_runner = None
            is_preformatted = bool(
                mtp_w.mlp.tier3_grace is not None
                and getattr(mtp_w.mlp.tier3_grace, "grace_preformatted_trtllm", False)
            )
            if is_preformatted and isinstance(mtp_w.mlp.tier1_hbm, TrtllmNvfp4Experts):
                hbm_w = mtp_w.mlp.tier1_hbm
                hbm_runner = get_or_create_trtllm_runner(
                    runner_cache,
                    role="hbm",
                    num_tokens=rows,
                    num_local_experts=hbm_w.num_experts,
                    hidden_size=cfg.hidden_size,
                    intermediate_size=cfg.moe_intermediate_size,
                    top_k=cfg.num_experts_per_tok,
                    device=device,
                    template_weights=(hbm_w.w13, hbm_w.w13_scale, hbm_w.w2, hbm_w.w2_scale, hbm_w.output1_scale),
                    body_arena=body_arena,
                )
                if mtp_w.mlp.tier3_grace is not None and mtp_w.mlp.tier3_grace.trtllm is not None:
                    t3_w = mtp_w.mlp.tier3_grace.trtllm
                    grace_direct_runner = get_or_create_trtllm_runner(
                        runner_cache,
                        role="cold_direct",
                        num_tokens=rows,
                        num_local_experts=t3_w.num_experts,
                        hidden_size=cfg.hidden_size,
                        intermediate_size=cfg.moe_intermediate_size,
                        top_k=cfg.num_experts_per_tok,
                        device=device,
                        template_weights=(t3_w.w13, t3_w.w13_scale, t3_w.w2, t3_w.w2_scale, t3_w.output1_scale),
                        body_arena=body_arena,
                    )
            self.moe = PreparedThreeTierMoE(
                layer_idx=cfg.mtp_layer_index,
                moe_step_idx=moe_step_idx,
                source=norm_ex,
                weights=mtp_w.mlp,
                parallax_stager=None,
                mega_runtime=mega_runtime,
                mega_lane_clusters=mega_lane_clusters,
                mega_steal=mega_steal,
                trtllm_hbm_runner=hbm_runner,
                trtllm_grace_direct_runner=grace_direct_runner,
                routed_scaling_factor=cfg.routed_scaling_factor,
                top_k=cfg.num_experts_per_tok,
                num_experts=cfg.n_routed_experts,
                session=session,
                name=f"{name}.moe",
                workspace=workspace,
                examples=examples,
            )
            local_logits_ex = declaration_tensor(examples, "glm5.mtp.local_logits", (rows, cfg.vocab_size), self.logit_dtype, device)
            logits_ex = declaration_tensor(examples, "glm5.mtp.logits", (rows, cfg.vocab_size), self.logit_dtype, device)
            head_activation_mode = "a16" if isinstance(weights.head, torch.Tensor) else "auto"
            self.head = PreparedVocabularyProjection(
                norm_ex,
                weights.head,
                local_logits_ex,
                logits_ex,
                runtime=None,
                coordinator=None,
                session=session,
                name=f"{name}.lm_head",
                activation_mode=head_activation_mode,
                workspace=workspace,
            ).functional(session=session)

    def _fuse_inputs(
        self,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        num_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.mtp_weights.tensors
        rows = token_ids.numel()
        hdim = self.config.hidden_size
        safe_tokens = torch.where(positions >= 0, token_ids, 0).clamp(0, self.config.vocab_size - 1)
        embedded = self.embedding(token_ids=safe_tokens, num_rows=num_rows.clamp(0, rows))
        embedded = embedded.masked_fill((positions <= 0)[:, None], 0)
        safe_hidden = target_hidden.masked_fill((positions < 0)[:, None], 0)

        joined = torch.empty((rows, 2 * hdim), dtype=torch.bfloat16, device=embedded.device)
        rms_norm(embedded, w["enorm"], joined[:, :hdim], self.eps, round_before_weight=True)
        rms_norm(safe_hidden, w["hnorm"], joined[:, hdim:], self.eps, round_before_weight=True)
        residual = self.eh_proj(joined)
        normalized = torch.empty_like(residual)
        rms_norm(residual, w["input_layernorm"], normalized, self.eps, round_before_weight=True)
        return residual, normalized

    def absorb(
        self,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        num_rows: torch.Tensor,
    ) -> None:
        _, normalized = self._fuse_inputs(token_ids, target_hidden, positions, num_rows)
        token_slots = token_slots_from_pages(positions, token_page_table)
        visible_lengths = torch.where(positions >= 0, positions + 1, 0).to(torch.int32)
        self.attention.write_cache_only(
            normalized,
            positions,
            token_slots,
            token_page_table,
            visible_lengths,
        )

    def propose(
        self,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        num_rows: torch.Tensor,
        *,
        shared_selection: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.mtp_weights.tensors
        residual, normalized = self._fuse_inputs(token_ids, target_hidden, positions, num_rows)
        valid_mask = positions >= 0
        token_slots = token_slots_from_pages(positions, token_page_table)
        visible_lengths = torch.where(valid_mask, positions + 1, 0).to(torch.int32)

        attn_out, _ = self.attention(
            normalized,
            positions,
            token_slots,
            token_page_table,
            visible_lengths,
            shared_selection=shared_selection,
        )
        ffn_in = torch.empty_like(residual)
        rms_norm_add_residual(attn_out, residual, w["post_attention_layernorm"], self.eps, x_out=ffn_in)
        mlp_out = self.moe(ffn_in, valid_mask=valid_mask)
        hidden_out = torch.empty_like(residual)
        rms_norm_add_residual(mlp_out, residual, w["shared_head.norm"], self.eps, x_out=hidden_out)
        logits = self.head(hidden_out)
        return hidden_out, logits


class SpeculativePreparation:
    """Rank-0 state and factory owner for GlmMoeDsa L=78 speculative execution."""

    def __init__(
        self,
        weights: Rank0ModelWeights,
        pool: ContinuationPool,
        requests,
        inputs,
        inv_freq: torch.Tensor,
        *,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        body_arena: torch.Tensor | None = None,
        trtllm_runner_cache: dict[tuple, PreparedTrtllmTierRunner] | None = None,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session,
        workspace,
        examples=None,
    ):
        device = pool.backing.device
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.inv_freq = inv_freq
        self.parallax_stager = parallax_stager
        self.mega_runtime = mega_runtime
        self.mega_lane_clusters = int(mega_lane_clusters)
        self.mega_steal = bool(mega_steal)
        self.body_arena = body_arena
        self.trtllm_runner_cache = trtllm_runner_cache
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.workspace = workspace
        self.examples = examples

        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (t.data_ptr(), t.numel() * t.element_size())
            for t in (self.rng.generation, self.rng.target_offset, self.draft_tables, self.draft_generation, self.draft_offset)
        )


class PreparedSpeculativePrefill:
    """Rank-0 prefill graph with L=78 MTP KV absorption and shared top-k endpoint capture."""

    def __init__(
        self,
        owner: SpeculativePreparation,
        decoder: PreparedGlm5Decoder,
        batch: PreparedBatch,
        *,
        name: str,
    ):
        self.owner = owner
        self.decoder = decoder
        self.batch = batch
        self.tokens = batch.tokens
        self.compilation_variant = f"primary_sm103_spec_prefill_{self.tokens}"

        device = owner.pool.backing.device
        self.validation = PreparedAllReduce(
            batch.validation_input,
            batch.validation_sum,
            runtime=None,
            coordinator=None,
            session=owner.session,
            name=f"{name}.validation",
        ).functional(session=owner.session)

        b = batch.inputs
        self.sampling = PreparedSampling(
            decoder.scratch.logits,
            batch.requests,
            b.row_slot_ids[:1],
            b.row_generations[:1],
            b.live_rows,
            owner.completion,
            owner.frame,
            owner.sequence,
            sample_enabled=b.sample_enabled[:1],
        )
        self.sampling.prepare()
        self.sampling.functional(session=owner.session)

        tok_ex = declaration_tensor(owner.examples, "glm5.spref.tok", (self.tokens,), torch.int64, device)
        hid_ex = declaration_tensor(owner.examples, "glm5.spref.hid", (self.tokens, owner.weights.config.hidden_size), torch.bfloat16, device)
        tbl_ex = owner.draft_tables[:1].expand(self.tokens, -1)
        num_ex = declaration_tensor(owner.examples, "glm5.spref.num", (1,), torch.int32, device)
        self.absorb = PreparedGlm5MTP(
            owner.weights,
            owner.pool,
            tok_ex,
            hid_ex,
            tbl_ex,
            num_ex,
            owner.inv_freq,
            mode="prefill",
            cache_only=True,
            session=owner.session,
            name=f"{name}.absorb",
            workspace=owner.workspace,
            examples=owner.examples,
        )

        self.decoder.release_outputs()
        self.batch.functional()

    def __call__(self):
        o = self.owner
        device = o.pool.backing.device
        hdim = o.weights.config.hidden_size

        slot = o.inputs.row_slot_ids[:1].long().clamp(0, o.requests.capacity - 1)
        state_row = o.inputs.request_state_rows[slot, 0]
        before = o.requests.consumed_tokens[slot].clone()
        previous = torch.empty((1, hdim), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.last_hidden, state_row, previous)

        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        sampled_hidden, logits, last_selection, normed_all = self.decoder(metadata)

        active = metadata.lengths > 0
        save_hidden(sampled_hidden, o.pool.last_hidden, metadata.state_rows, active)
        self.batch.finish(metadata)
        new_consumed = o.requests.consumed_tokens[slot]
        scatter_rows(new_consumed[:, None], metadata.state_rows, o.pool.consumed_tokens, active)
        self.sampling.run(logits)

        # Save endpoint logical top-k when index_share_for_mtp_iteration=True.
        if o.pool.draft_topk_positions is not None and last_selection is not None:
            sel_logical, sel_lens = last_selection
            end_idx = metadata.sample_indices[:1]
            end_logical = sel_logical.index_select(0, end_idx)
            end_len = sel_lens.index_select(0, end_idx)
            logical_topk = torch.where(active[:, None], end_logical, -1).to(torch.int32)
            logical_len = torch.where(active, end_len.clamp(0, o.weights.config.index_topk), 0).to(torch.int32)
            scatter_rows(logical_topk, metadata.state_rows, o.pool.draft_topk_positions, active)
            scatter_rows(logical_len[:, None], metadata.state_rows, o.pool.draft_topk_lengths, active)

        # Absorb (token[t+1], target_hidden[t]) pairs into L=78 draft KV at position t.
        length = metadata.lengths[:1].to(torch.int64)
        skip = (before == 0).to(torch.int64)
        draft_len = torch.where(active, (length - skip).clamp_min(0), 0)
        start_pos = (before - 1).clamp_min(0)

        rows = torch.arange(self.tokens, device=device)
        live_draft = (rows < draft_len[0]) & (draft_len[0] > 0)
        tok_idx = (rows + skip[0]).clamp(0, self.tokens - 1)
        draft_tokens = metadata.token_ids.index_select(0, tok_idx)
        prev_idx = (tok_idx - 1).clamp(0, self.tokens - 1)
        draft_hidden = normed_all.index_select(0, prev_idx)
        draft_hidden = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, draft_hidden)
        draft_positions = torch.where(live_draft, start_pos[0] + rows, -1)
        draft_table = torch.where(active[:, None], o.draft_tables[slot], -1).expand(self.tokens, -1)
        self.absorb.absorb(
            draft_tokens,
            draft_hidden,
            draft_positions,
            draft_table,
            draft_len.to(torch.int32),
        )


class PreparedSpeculativeRound:
    """Rank-0 lockstep speculative round: ``w - 1`` L=78 proposals + target verify + commit + absorb."""

    def __init__(self, owner: SpeculativePreparation, batch: int, width: int, name: str):
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.name = name
        self.compilation_variant = f"primary_sm103_spec_round_{batch}x{width}"

        b, w = self.batch, self.width
        device = owner.pool.backing.device
        blocks = owner.inputs.page_tables.shape[1]
        cfg = owner.weights.config
        self.blocks = blocks

        self.validator = PreparedBatch(
            owner.inputs,
            owner.requests,
            Metadata.allocate(b, b, blocks, device),
            mode="decode",
            shard=owner.weights.shard,
            pool=owner.pool,
            verification_width=w,
            page_tokens=PAGE_TOKENS,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=None,
            coordinator=None,
            session=owner.session,
            name=f"{name}.validation",
        ).functional(session=owner.session)

        self.target_meta_ex = Metadata.allocate(b * w, b, blocks, device, samples=b * w)
        target_logits_dtype = torch.float32 if isinstance(owner.weights.head, torch.Tensor) else torch.bfloat16
        target_scratch = Glm5Scratch.allocate(b * w, cfg.vocab_size, device, logits_dtype=target_logits_dtype)
        self.decoder = PreparedGlm5Decoder(
            owner.weights,
            target_scratch,
            owner.pool,
            self.target_meta_ex,
            owner.inv_freq,
            mode="decode",
            parallax_stager=owner.parallax_stager,
            mega_runtime=owner.mega_runtime,
            mega_lane_clusters=owner.mega_lane_clusters,
            mega_steal=owner.mega_steal,
            body_arena=owner.body_arena,
            trtllm_runner_cache=owner.trtllm_runner_cache,
            moe_step_offset=0,
            session=owner.session,
            name=f"{name}.target",
            workspace=owner.workspace,
            examples=owner.examples,
        )

        # Prepare w - 1 sequential draft proposal instances (step_id = 0 .. w - 2).
        draft_tok_ex = declaration_tensor(owner.examples, "glm5.sround.dtok", (b,), torch.int64, device)
        draft_hid_ex = declaration_tensor(owner.examples, "glm5.sround.dhid", (b, cfg.hidden_size), torch.bfloat16, device)
        draft_tbl_ex = declaration_tensor(owner.examples, "glm5.sround.dtbl", (b, blocks), torch.int32, device)
        draft_num_ex = declaration_tensor(owner.examples, "glm5.sround.dnum", (1,), torch.int32, device)
        self.draft_steps = tuple(
            PreparedGlm5MTP(
                owner.weights,
                owner.pool,
                draft_tok_ex,
                draft_hid_ex,
                draft_tbl_ex,
                draft_num_ex,
                owner.inv_freq,
                mode="decode",
                cache_only=False,
                moe_step_idx=step_i,
                mega_runtime=owner.mega_runtime,
                mega_lane_clusters=owner.mega_lane_clusters,
                mega_steal=owner.mega_steal,
                body_arena=owner.body_arena,
                trtllm_runner_cache=owner.trtllm_runner_cache,
                session=owner.session,
                name=f"{name}.draft{step_i}",
                workspace=owner.workspace,
                examples=owner.examples,
            )
            for step_i in range(max(0, w - 1))
        )

        abs_tok_ex = declaration_tensor(owner.examples, "glm5.sround.atok", (b * w,), torch.int64, device)
        abs_hid_ex = declaration_tensor(owner.examples, "glm5.sround.ahid", (b * w, cfg.hidden_size), torch.bfloat16, device)
        abs_tbl_ex = declaration_tensor(owner.examples, "glm5.sround.atbl", (b * w, blocks), torch.int32, device)
        abs_num_ex = declaration_tensor(owner.examples, "glm5.sround.anum", (1,), torch.int32, device)
        self.absorb = PreparedGlm5MTP(
            owner.weights,
            owner.pool,
            abs_tok_ex,
            abs_hid_ex,
            abs_tbl_ex,
            abs_num_ex,
            owner.inv_freq,
            mode="decode",
            cache_only=True,
            session=owner.session,
            name=f"{name}.absorb",
            workspace=owner.workspace,
            examples=owner.examples,
        )

        layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(b, w, owner.requests.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(b, w, owner.requests.vocab_size),
        }
        if w > 1:
            layouts["proposal"] = PreparedDraftDistribution.scratch_layout(b, 1, owner.requests.vocab_size)
        self.sampling_scratch = {stage: bind_scratch(layout, device=device) for stage, layout in layouts.items()}
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, max(0, w - 1)), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((b, max(0, w - 1), owner.requests.vocab_size), dtype=torch.float32, device=device)
        self.valid = torch.zeros((b, max(0, w - 1)), dtype=torch.bool, device=device)
        self.seed = torch.zeros((b,), dtype=torch.int64, device=device)
        self.offset = torch.zeros((b,), dtype=torch.int64, device=device)
        self.sampled = torch.zeros((b,), dtype=torch.int64, device=device)
        self.operations = None

    def prepare(self):
        if self.operations is not None:
            return
        o, b, w = self.owner, self.batch, self.width
        device = o.pool.backing.device
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        target = PreparedSpeculativeDistributions(
            self.decoder.scratch.logits.view(b, w, -1),
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["target"],
        )
        draft_logit_dtype = (
            self.draft_steps[0].logit_dtype
            if self.draft_steps
            else (torch.float32 if isinstance(o.weights.head, torch.Tensor) else torch.bfloat16)
        )
        draft_logits_ex = torch.empty((b, 1, o.requests.vocab_size), dtype=draft_logit_dtype, device=device)
        proposals = tuple(
            PreparedDraftDistribution(
                draft_logits_ex,
                *args,
                self.drafts,
                prefix_offset=i,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for i in range(max(0, w - 1))
        )
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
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
            logits=self.decoder.scratch.logits.view(b, w, -1),
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
            draft_context_lag=1,
        )
        commit.prepare()

        self.sampling_layout = {
            stage: {k: (tuple(v.shape), v.dtype) for k, v in values.items()}
            for stage, values in self.sampling_scratch.items()
        }
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validator.functional()
        self.decoder.release_outputs()

        for attr in ("target_meta_ex", "sampling_scratch", "candidates", "drafts", "probabilities", "valid", "seed", "offset", "sampled"):
            setattr(self, attr, None)
        self.operations = (target, proposals, verify, commit)

    def __call__(self):
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations
        device = o.pool.backing.device
        hdim = o.weights.config.hidden_size

        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]
        validation, present = self.validator.validate()

        # Validate draft_page_tables bounds only for submitted, resident RUNNING rows.
        row_ids = torch.arange(b, device=device)
        submitted = row_ids < o.inputs.live_rows
        resident = (
            submitted
            & (slots >= 0)
            & (slots < o.requests.capacity)
            & (o.inputs.row_generations[:b] == o.requests.generation[safe])
            & (o.requests.status[safe] == RUNNING)
        )
        before_raw = o.requests.consumed_tokens[safe]
        draft_end = (before_raw - 1).clamp_min(0) + limits.clamp_min(0)
        draft_pages_raw = o.draft_tables[safe]
        block_ids = torch.arange(self.blocks, device=device)
        req_draft_blocks = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad_draft = resident & (
            req_draft_blocks & ((draft_pages_raw < 0) | (draft_pages_raw >= o.pool.memory_capacity[1]))
        ).any(1)
        slot_ids = torch.arange(o.requests.capacity, device=device)
        bad_draft_slots = ((slot_ids[:, None] == slots[None, :]) & bad_draft[None, :]).any(1)
        validation[0, : o.requests.capacity].add_(bad_draft_slots.to(validation.dtype))

        validated = self.validator.begin(self.validation(validation), present=present)
        active = validated.lengths > 0
        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]
        states = torch.where(active, o.inputs.request_state_rows[safe, 0], 0)
        eff_limits = torch.where(active, limits, 0)

        previous = torch.empty((b, hdim), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.last_hidden, states, previous)

        saved_logical = saved_lengths = None
        if o.pool.draft_topk_positions is not None:
            saved_logical = torch.empty((b, o.weights.config.index_topk), dtype=torch.int32, device=device)
            saved_lengths = torch.empty((b, 1), dtype=torch.int32, device=device)
            gather_rows(o.pool.draft_topk_positions, states, saved_logical)
            gather_rows(o.pool.draft_topk_lengths, states, saved_lengths)

        base_offset = torch.where(o.draft_generation[safe] == o.requests.generation[safe], o.draft_offset[safe], 0)
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, max(0, w - 1)), dtype=torch.int64, device=device)
        probabilities = torch.empty((b, max(0, w - 1), o.requests.vocab_size), dtype=torch.float32, device=device)
        valid = torch.zeros((b, max(0, w - 1)), dtype=torch.bool, device=device)
        scratch = {
            stage: {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in values.items()}
            for stage, values in self.sampling_layout.items()
        }

        row_draft_tables = torch.where(active[:, None], o.draft_tables[safe], -1)
        num_b = torch.full((1,), b, dtype=torch.int32, device=device)
        draft_hidden = previous

        for i, (draft_step, proposal) in enumerate(zip(self.draft_steps, proposals, strict=True)):
            tok_i = pending if i == 0 else drafts[:, i - 1]
            proposing = active & (i < eff_limits - 1) & ((before - 1 + i) >= 0)
            pos_i = torch.where(proposing, before - 1 + i, -1)
            shared_sel = None
            if saved_logical is not None:
                shared_sel = prepare_draft_logical_topk(
                    saved_logical,
                    saved_lengths,
                    pos_i,
                    step_idx=i,
                    topk=o.weights.config.index_topk,
                )
            draft_hidden, draft_logits = draft_step.propose(
                tok_i,
                draft_hidden,
                pos_i,
                row_draft_tables,
                num_b,
                shared_selection=shared_sel,
            )
            sampled = torch.empty((b,), dtype=torch.int64, device=device)
            proposal.run(
                scratch["proposal"],
                draft_logits.view(b, 1, -1),
                candidates=drafts,
                seed=seed,
                offset=base_offset + 4 * i,
                sampled=sampled,
            )
            drafts[:, i].copy_(sampled)
            probabilities[:, i].copy_(scratch["proposal"]["probabilities"][:, 0])
            valid[:, i].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        if w > 1:
            matches = active[None, :] & (slots[None, :] == slot_ids[:, None])
            base = torch.where(matches, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matches.any(1), base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matches.any(1), o.requests.generation, o.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1) if w > 1 else pending[:, None].clone()
        target_meta = Metadata.pack(
            before,
            eff_limits,
            states,
            torch.where(active[:, None], o.inputs.page_tables[safe], -1),
            candidates,
            o.inputs.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
        )
        sampled_hidden, logits, last_selection, _ = self.decoder(target_meta)

        p_target = target.run(scratch["target"], logits.view(b, w, -1), candidates=drafts)
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            p_target,
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
            disjoint=True,
        )
        committed = commit(logits.view(b, w, -1), acceptance=acceptance, inputs=candidates)
        counts = committed.emitted_count
        committed_active = active & (counts > 0)

        rows = torch.arange(b, device=device)
        acc_col = (counts - 1).to(torch.int64).clamp(0, w - 1)
        endpoint_hidden = sampled_hidden.view(b, w, hdim)[rows, acc_col]
        save_hidden(endpoint_hidden, o.pool.last_hidden, states, committed_active)
        new_consumed = o.requests.consumed_tokens[safe]
        scatter_rows(new_consumed[:, None], states, o.pool.consumed_tokens, committed_active)

        if o.pool.draft_topk_positions is not None and last_selection is not None:
            sel_logical, sel_lens = last_selection
            packed_starts = target_meta.query_start_loc[:-1].to(torch.int64)
            end_packed_idx = (packed_starts + acc_col).clamp(0, b * w - 1)
            end_logical = sel_logical.index_select(0, end_packed_idx)
            end_len = sel_lens.index_select(0, end_packed_idx)
            logical_topk = torch.where(committed_active[:, None], end_logical, -1).to(torch.int32)
            logical_len = torch.where(committed_active, end_len.clamp(0, o.weights.config.index_topk), 0).to(torch.int32)
            scatter_rows(logical_topk, states, o.pool.draft_topk_positions, committed_active)
            scatter_rows(logical_len[:, None], states, o.pool.draft_topk_lengths, committed_active)

        # Absorb accepted (candidates[0..counts-1], context_hidden[0..counts-1]) into L=78 draft KV!
        context_hidden = (
            torch.cat((previous[:, None, :], sampled_hidden.view(b, w, hdim)[:, :-1, :]), dim=1)
            if w > 1
            else previous[:, None, :]
        )
        abs_lengths = torch.where(committed_active, counts, 0)
        abs_ends = abs_lengths.cumsum(0, dtype=torch.int32)
        abs_begins = abs_ends - abs_lengths
        offs = torch.arange(b * w, device=device)
        req_r = (offs[:, None] >= abs_ends[None, :]).sum(1).clamp(max=b - 1)
        col_c = offs - abs_begins[req_r]
        abs_live = (offs < abs_ends[-1]) & ((before[req_r] - 1 + col_c) >= 0)
        flat_idx = (req_r * w + col_c).clamp(0, b * w - 1)
        abs_tokens = torch.where(abs_live, candidates.reshape(-1)[flat_idx], 0)
        abs_hidden = context_hidden.reshape(b * w, hdim).index_select(0, flat_idx)
        abs_pos = torch.where(abs_live, before[req_r] - 1 + col_c, -1)
        abs_tables = row_draft_tables.index_select(0, req_r)
        self.absorb.absorb(abs_tokens, abs_hidden, abs_pos, abs_tables, abs_ends[-1:])
