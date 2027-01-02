# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable per-layer and split-tail staged compilation for Qwen-3.8 serving graphs."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, GDNRecords
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedStochasticVerification,
)
from hyperflare_recipes.components.tiered_moe_offload import TIERED_MOE_NAMESPACE_KEYS
from ignition.components.grammar_delivery import (
    publish_grammar_proposals,
    publish_single_token_grammar_proposals,
)
from ignition.components.state import gather_rows
from ignition.preparation.aot import CompiledStage, StageTensorSpec, rebase_view
from ignition.preparation.scratch import bind_scratch

from .attention import QSAMetadata
from .decoder_state import DecoderRuntime
from .draft_state import DRAFT_RAW_FIELDS
from .ple import PLEMetadata


def _flatten_gdn(gdn: DeltaMetadata) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    shared = (gdn.query_start_loc, gdn.accepted_tokens, gdn.num_tokens)
    only = (
        gdn.convolution_slots,
        gdn.fresh,
        gdn.state_indices,
        gdn.initial_state_indices,
        gdn.final_state_indices,
        gdn.checkpoint_state_indices,
        gdn.checkpoint_offsets,
        gdn.num_seqs,
    )
    return shared, only


def _rebuild_gdn(shared: tuple[torch.Tensor, ...], only: tuple[torch.Tensor, ...]) -> DeltaMetadata:
    return DeltaMetadata(
        shared[0],
        only[0],
        only[1],
        shared[1],
        only[2],
        only[3],
        only[4],
        only[5],
        only[6],
        only[7],
        shared[2],
    )


def _flatten_qsa(qsa: QSAMetadata) -> tuple[torch.Tensor, ...]:
    return (
        qsa.main_block_table,
        qsa.raw_state_slot_ids,
        qsa.request_ids,
        qsa.query_positions,
        qsa.rope_positions,
        qsa.sequence_lengths,
        qsa.is_prefilling,
        qsa.slot_mapping,
    )


def _rebuild_qsa(gdn_shared: tuple[torch.Tensor, ...], qsa_t: tuple[torch.Tensor, ...]) -> QSAMetadata:
    return QSAMetadata(
        qsa_t[0],
        qsa_t[0],
        qsa_t[1],
        qsa_t[2],
        qsa_t[3],
        qsa_t[4],
        qsa_t[5],
        gdn_shared[0],
        gdn_shared[1],
        qsa_t[6],
        qsa_t[7],
    )


def _rebuild_ple(
    token_ids: torch.Tensor,
    history: torch.Tensor | None,
    gdn_shared: tuple[torch.Tensor, ...],
    gdn_only: tuple[torch.Tensor, ...],
) -> PLEMetadata:
    return PLEMetadata(
        token_ids,
        gdn_shared[0],
        history,
        gdn_only[0],
        gdn_only[1],
        gdn_shared[1],
        gdn_only[7],
        gdn_shared[2],
    )


def _rebuild_runtime(
    state,
    gdn_shared: tuple[torch.Tensor, ...],
    gdn_only: tuple[torch.Tensor, ...],
    qsa_t: tuple[torch.Tensor, ...],
    token_ids: torch.Tensor,
    pending_tokens: torch.Tensor,
    positions: torch.Tensor,
    history: torch.Tensor | None,
    active: torch.Tensor,
    *,
    candidates: torch.Tensor | None = None,
) -> DecoderRuntime:
    gdn = _rebuild_gdn(gdn_shared, gdn_only)
    qsa = _rebuild_qsa(gdn_shared, qsa_t)
    ple = _rebuild_ple(token_ids, history, gdn_shared, gdn_only)
    inputs = state.inputs
    values = {f"gdn.{name}": getattr(gdn, name) for name in gdn.__dataclass_fields__}
    values.update({f"qsa.{name}": getattr(qsa, name) for name in qsa.__dataclass_fields__})
    values.update(pending_tokens=pending_tokens, positions=positions, history=history, active=active)
    if candidates is not None:
        values.update(
            token_ids=token_ids,
            candidates=candidates,
            token_limits=inputs.query_lengths[:state.rows],
        )
        for name in ("row_slot_ids", "row_generations", "live_rows"):
            values[f"input.{name}"] = getattr(inputs, name)
    else:
        input_names = ("row_slot_ids", "row_generations", "live_rows", "query_lengths", "token_ids",
                       *(("prefill_positions",)
                         if state.mode == "prefill" and inputs.prefill_positions is not None else ()))
        for name in input_names:
            values[f"input.{name}"] = getattr(inputs, name)
    return DecoderRuntime(gdn, qsa, ple, values, inputs)


def _ensure_rebased_gdn_state(attention) -> None:
    state = getattr(attention, "state", None)
    if state is not None:
        conv = rebase_view(state.convolution)
        rec = rebase_view(state.recurrent)
        if conv is not state.convolution or rec is not state.recurrent:
            attention.state = GDNState(conv, rec)
    recovered = getattr(attention, "recovered", None)
    if recovered is not None:
        persistent = getattr(recovered, "persistent", None)
        if persistent is not None and len(persistent) > 2:
            rebased_rec = rebase_view(persistent[2])
            if rebased_rec is not persistent[2]:
                recovered.persistent = (persistent[0], persistent[1], rebased_rec, *persistent[3:])
        conv_ops = getattr(recovered, "convolution_operands", None)
        if conv_ops is not None and len(conv_ops) > 1:
            rebased_conv = rebase_view(conv_ops[1])
            if rebased_conv is not conv_ops[1]:
                recovered.convolution_operands = (conv_ops[0], rebased_conv, *conv_ops[2:])
    chunked = getattr(attention, "chunked", None)
    if chunked is not None and hasattr(chunked, "state"):
        rebased_chunked = rebase_view(chunked.state)
        if rebased_chunked is not chunked.state:
            chunked.state = rebased_chunked


def _moe_produces_pred(moe, tiered_moe) -> bool:
    if tiered_moe is None or moe is None:
        return False
    exp = moe.experts
    if not getattr(exp, "_is_tiered_routed_experts", False):
        return False
    if exp.is_tiled_prefill:
        return False
    use_direct_pool = bool(getattr(exp, "_use_direct_pool_decode", False))
    skip_single_tok_pred = use_direct_pool and exp.tokens == 1 and exp._slab_bytes < (8 << 20)
    return bool(
        exp.runtime.config.predictor_mode != "none"
        and not skip_single_tok_pred
        and exp._has_tl_dma
    )


def _moe_structural_tag(moe, tiered_moe) -> tuple:
    if moe is None:
        return ("none",)
    exp = moe.experts
    is_tiered = bool(getattr(exp, "_is_tiered_routed_experts", False))
    has_concurrent = moe.concurrent_shared is not None
    conc_defer = bool(getattr(moe.concurrent_shared, "defer_launch", False)) if has_concurrent else False
    reduces_into = bool(getattr(exp, "reduces_into_shared", False))
    packed_router_gate = bool(getattr(moe, "_packed_router_gate", False))
    schedule = getattr(moe, "shared_expert_schedule", None)
    if not is_tiered:
        binding_impl = getattr(getattr(exp, "binding", None), "implementation", None)
        precision = getattr(exp, "precision", None)
        a4_prefill = precision.get("a4_prefill") if hasattr(precision, "get") else None
        return (
            "resident",
            has_concurrent,
            conc_defer,
            reduces_into,
            packed_router_gate,
            binding_impl,
            schedule,
            getattr(exp, "workspace_nbytes", None),
            getattr(exp, "scale_layouts", None),
            getattr(exp, "output_layout", None),
            a4_prefill,
        )
    pred_shapes = tuple(None if t is None else tuple(t.shape) for t in exp._pred_weights_list)
    staged = getattr(exp, "staged", None)
    return (
        "tiered",
        has_concurrent,
        conc_defer,
        packed_router_gate,
        exp.is_tiled_prefill,
        exp._use_direct_pool_decode,
        exp._use_direct_pool_prefill,
        getattr(exp, "_csf_resident", False),
        getattr(exp, "_is_layer_zero", False),
        exp._direct_pool_prefill_share_a1,
        exp._direct_pool_prefill_k_max,
        exp._has_tl_dma,
        exp._w_router_nvme is not None,
        exp._bias_dma is not None,
        exp._bias_nvme is not None,
        exp.runtime.config.predictor_mode,
        pred_shapes,
        schedule,
        getattr(exp, "workspace_nbytes", None),
        getattr(staged, "workspace_nbytes", None),
        getattr(staged, "scale_layouts", None),
    )


def _layer_exit_kind(mlp_hc, has_reductions: bool) -> str:
    if not has_reductions and mlp_hc.has_combine_mix_mlp:
        return "mix"
    if not has_reductions and getattr(mlp_hc, "_triton_combine_norm_mlp", None) is not None:
        return "norm"
    if mlp_hc.has_combine_mix:
        return "mix"
    return "norm"


def _hc_structural_tag(attn_hc, mlp_hc) -> tuple:
    return (
        attn_hc.has_combine_mix,
        getattr(attn_hc, "_pdl_decode_combine_mix", None) is not None,
        getattr(attn_hc, "_triton_combine_norm", None) is not None,
        mlp_hc.has_combine_mix,
        mlp_hc.has_combine_mix_mlp,
        getattr(mlp_hc, "_pdl_decode_combine_mix", None) is not None,
        getattr(mlp_hc, "_pdl_decode_combine_mix_mlp", None) is not None,
        getattr(mlp_hc, "_triton_combine_norm", None) is not None,
        getattr(mlp_hc, "_triton_combine_norm_mlp", None) is not None,
    )


def _attn_structural_tag(attention, *, is_qsa: bool) -> tuple:
    if is_qsa:
        sharded_mode = None if attention.sharded is None else (attention.sharded.mode, attention.sharded.overlap)
        return (
            "qsa",
            attention.cache_only,
            attention.concurrent is not None,
            attention.sparse is not None,
            sharded_mode,
            attention.parallel_projections is not None,
        )
    return (
        "gdn",
        attention.mode,
        getattr(attention, "fused_verify", None) is not None,
        attention.recovered is not None,
        attention.chunked is not None,
        attention.conv_plan is not None,
        bool(attention.encoding_layout),
        attention.fused_qkvzba,
        attention.fused_qkvz,
        attention.parallel_projections is not None,
    )


def _gdn_specs(rows: int, state_cols: int, device: torch.device) -> tuple[tuple, tuple]:
    shared = (
        StageTensorSpec((rows + 1,), torch.int32, device),
        StageTensorSpec((rows,), torch.int32, device),
        StageTensorSpec((1,), torch.int32, device),
    )
    only = (
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.bool, device),
        StageTensorSpec((rows, state_cols), torch.int64, device),
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.int32, device),
        StageTensorSpec((1,), torch.int32, device),
    )
    return shared, only


def _qsa_specs(tokens: int, rows: int, pages: int, device: torch.device) -> tuple:
    return (
        StageTensorSpec((rows, pages), torch.int32, device),
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((tokens,), torch.int64, device),
        StageTensorSpec((tokens,), torch.int64, device),
        StageTensorSpec((tokens, 3), torch.int64, device),
        StageTensorSpec((rows,), torch.int32, device),
        StageTensorSpec((rows,), torch.bool, device),
        StageTensorSpec((tokens,), torch.int64, device),
    )


def _carry_specs(kind: str, tokens: int, hidden_size: int, residual_width: int, device: torch.device) -> tuple:
    res = StageTensorSpec((tokens, residual_width), torch.bfloat16, device)
    if kind == "res":
        return (res,)
    if kind == "norm":
        return (res, StageTensorSpec((tokens, residual_width), torch.bfloat16, device))
    if kind == "mix":
        return (
            res,
            StageTensorSpec((tokens, hidden_size), torch.bfloat16, device),
            StageTensorSpec((tokens, 4), torch.bfloat16, device),
        )
    raise ValueError(f"unknown carry kind: {kind!r}")


def _pred_specs(tokens: int, hidden_size: int, top_k: int, device: torch.device) -> tuple:
    return (
        StageTensorSpec((tokens, hidden_size), torch.bfloat16, device),
        StageTensorSpec((tokens, top_k), torch.int32, device),
        StageTensorSpec((tokens, top_k), torch.float32, device),
    )


def _gdn_record_slice_specs(record_layout: tuple, device: torch.device) -> tuple:
    _, rows, key_heads, value_heads, width = record_layout
    return (
        StageTensorSpec((rows, value_heads, width, 128), torch.float32, device),
        StageTensorSpec((rows, key_heads, width, 128), torch.float32, device),
        StageTensorSpec((rows, value_heads, width), torch.float32, device),
    )


def _gdn_record_full_specs(record_layout: tuple, device: torch.device) -> tuple:
    layers, rows, key_heads, value_heads, width = record_layout
    count = len(layers)
    return (
        StageTensorSpec((count, rows, value_heads, width, 128), torch.float32, device),
        StageTensorSpec((count, rows, key_heads, width, 128), torch.float32, device),
        StageTensorSpec((count, rows, value_heads, width), torch.float32, device),
    )


def _run_layer_body(
    attn_hc,
    attention,
    mlp_hc,
    moe,
    reductions_pair,
    tiered_moe,
    *,
    is_qsa: bool,
    enter_kind: str,
    exit_kind: str,
    use_combine_only: bool,
    is_single_row_tail: bool,
    tokens: int,
    gdn: DeltaMetadata | None,
    qsa: QSAMetadata | None,
    num_tokens: torch.Tensor,
    layer_records: GDNRecords | None,
    carry: tuple[torch.Tensor, ...],
    incoming_pred: tuple[torch.Tensor, ...] | None,
    want_outgoing_pred: bool,
    in_place_carry: bool = False,
):
    residual_in = None
    normalized_in = None
    if enter_kind == "mix":
        residual, mixed, injection = carry
    elif enter_kind == "norm":
        residual, normalized = carry
        residual_in, normalized_in = residual, normalized
        mixed, injection = attn_hc.mix_runtime(residual, normalized)
    else:
        (residual,) = carry
        mixed, injection = attn_hc.mix_runtime(residual, None)

    pending = None if incoming_pred is None else (incoming_pred[0], incoming_pred[1], incoming_pred[2], None)
    if mlp_hc is None:
        if pending is not None:
            tiered_moe.join_pending_predict(pending, mixed)
        attention(mixed, qsa)
        return (residual,), None

    if not is_qsa:
        block = attention(mixed, records=layer_records, metadata=gdn, partitions=None)
    else:
        block = attention(mixed, qsa)

    if is_single_row_tail:
        last_idx = (gdn.query_start_loc[1:2] - 1).clamp(0, tokens - 1).to(torch.int64)
        residual = torch.index_select(residual, 0, last_idx)
        block = torch.index_select(block, 0, last_idx)
        injection = torch.index_select(injection, 0, last_idx)

    if reductions_pair is not None:
        block = reductions_pair[0](block)

    reuse_norm = normalized_in if (normalized_in is not None and not is_single_row_tail) else None
    if attn_hc.has_combine_mix:
        residual, mixed, injection = attn_hc.combine_mix_runtime(residual, block, injection)
    else:
        residual, normalized = attn_hc.combine_norm_runtime(
            residual, block, injection, out_normalized=reuse_norm,
        )
        mixed, injection = mlp_hc.mix_runtime(residual, normalized)

    if pending is not None:
        tiered_moe.join_pending_predict(pending, mixed)

    defer_pred = [None] if want_outgoing_pred else None
    moe_valid = None if is_single_row_tail else num_tokens
    out_res = residual_in if in_place_carry else None
    out_norm = normalized_in if in_place_carry else None
    if reductions_pair is None and not use_combine_only and mlp_hc.has_combine_mix_mlp:
        routed, shared_projected, shared_gate = moe.parts_runtime(
            mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
        )
        residual, next_mixed, next_inj = mlp_hc.combine_mix_mlp_runtime(
            residual, routed, shared_projected, shared_gate, injection,
        )
        carry_out = (residual, next_mixed, next_inj)
    elif reductions_pair is None and not use_combine_only and getattr(mlp_hc, "_triton_combine_norm_mlp", None) is not None:
        routed, shared_projected, shared_gate = moe.parts_runtime(
            mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
        )
        residual, normalized = mlp_hc.combine_norm_mlp_runtime(
            residual, routed, shared_projected, shared_gate, injection,
            out_combined=out_res, out_normalized=out_norm,
        )
        carry_out = (residual, normalized)
    else:
        if (
            reductions_pair is not None
            and getattr(reductions_pair[1], "fused_addend", False)
            and not getattr(moe.experts, "reduces_into_shared", False)
        ):
            routed, shared = moe(
                mixed, num_valid_tokens=moe_valid, combine_output=False, pending_pred_out=defer_pred,
            )
            block = reductions_pair[1](routed, addend=shared)
        else:
            block = moe(mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred)
            if reductions_pair is not None:
                block = reductions_pair[1](block)
        if use_combine_only:
            residual = mlp_hc.combine_runtime(residual, block, injection)
            carry_out = (residual,)
        elif mlp_hc.has_combine_mix:
            residual, next_mixed, next_inj = mlp_hc.combine_mix_runtime(residual, block, injection)
            carry_out = (residual, next_mixed, next_inj)
        else:
            residual, normalized = mlp_hc.combine_norm_runtime(
                residual, block, injection, out_combined=out_res, out_normalized=out_norm,
            )
            carry_out = (residual, normalized)

    out_pred = None
    if want_outgoing_pred:
        pred_tuple = defer_pred[0]
        if pred_tuple is None:
            raise RuntimeError("expected deferred tiered MoE prediction from layer")
        out_pred = (pred_tuple[0], pred_tuple[1], pred_tuple[2])
    return carry_out, out_pred


class _DecoderBeginStage:
    """Stage 0 for PreparedDecoderForward and PreparedPrefillAbsorption."""

    def __init__(
        self,
        state,
        embedding_injection,
        *,
        pre_begin=None,
        absorption_owner=None,
        grammar_delivery=None,
        submission_sequence=None,
    ):
        self.state = state
        self.embedding_injection = embedding_injection
        self.pre_begin = pre_begin
        self.grammar_delivery = grammar_delivery
        self.submission_sequence = submission_sequence
        if absorption_owner is not None:
            self.has_absorption = True
            self.abs_inputs = absorption_owner.inputs
            self.abs_requests = absorption_owner.requests
            self.abs_residual_width = absorption_owner.residual_width
            self.abs_target_residual = absorption_owner.pool.region("target_residual")
            self.abs_target_residual_position = absorption_owner.pool.region("target_residual_position")
        else:
            self.has_absorption = False
            self.abs_inputs = None
            self.abs_requests = None
            self.abs_residual_width = 0
            self.abs_target_residual = None
            self.abs_target_residual_position = None

    def __call__(self):
        if self.pre_begin is not None:
            self.pre_begin()
        abs_extra = ()
        if self.has_absorption:
            slots = self.abs_inputs.row_slot_ids[:1]
            safe = slots.long().clamp(0, self.abs_requests.capacity - 1)
            before = self.abs_requests.consumed_tokens[safe]
            previous = torch.empty((1, self.abs_residual_width), dtype=torch.bfloat16, device=slots.device)
            previous_rope = torch.empty((1, 3), dtype=torch.int64, device=slots.device)
            state_rows = self.abs_inputs.request_state_rows[safe, 0]
            gather_rows(self.abs_target_residual, state_rows, previous)
            gather_rows(self.abs_target_residual_position, state_rows, previous_rope)
            abs_extra = (before, previous, previous_rope)
        errors = None if self.embedding_injection is None else self.embedding_injection.validate()
        runtime = self.state.begin_runtime()
        if self.grammar_delivery is not None:
            inputs = self.state.inputs
            rows = self.state.rows
            publish_single_token_grammar_proposals(
                self.state.requests,
                inputs.row_slot_ids[:rows],
                inputs.row_generations[:rows],
                inputs.live_rows,
                self.submission_sequence,
                grammar_delivery=self.grammar_delivery,
            )
        gdn_shared, gdn_only = _flatten_gdn(runtime.gdn)
        qsa_flat = _flatten_qsa(runtime.qsa)
        ple_flat = (
            (runtime.ple.committed_history,)
            if errors is None
            else (runtime.ple.committed_history, errors)
        )
        tail_meta = (
            runtime.values["pending_tokens"],
            runtime.values["positions"],
            runtime.values["active"],
            *abs_extra,
        )
        return (*gdn_shared, *gdn_only, *qsa_flat, *ple_flat, *tail_meta)


class _SpeculativeBeginStage:
    """Stage 0 for PreparedSpeculativeRound: draft loop, verification metadata, and GDN records."""

    def __init__(self, spec_round):
        o = spec_round.owner
        mtp_layer_idx = getattr(o, "mtp_layer_idx", 48)
        self.batch = spec_round.batch
        self.width = spec_round.width
        self.effective_width = spec_round.effective_width
        self.inputs = o.inputs
        self.requests = o.requests
        self.residual_width = getattr(o, "residual_width", 10240)
        self.target_residual = o.pool.region("target_residual")
        self.target_residual_position = o.pool.region("target_residual_position")
        self.rope_delta = o.pool.rope_delta
        self.mtp_cache = o.cache[mtp_layer_idx]
        self.draft_tables = o.draft_tables
        self.draft_rng_generation = o.draft_rng_generation
        self.draft_rng_offset = o.draft_rng_offset
        self.proposals = spec_round.operations[1]
        self.draft = spec_round.draft
        self.draft_metadata = spec_round.draft_metadata
        self.state = spec_round.state
        self.record_layout = spec_round.decoder.record_layout
        self.grammar_delivery = getattr(spec_round, "grammar_delivery", None)
        self.sequence = getattr(o, "sequence", None)

    def __call__(self):
        b, ew = self.batch, self.effective_width
        inputs = self.inputs
        requests = self.requests
        token_limits = inputs.query_lengths[:b]
        slots = inputs.row_slot_ids[:b]
        safe = slots.long().clamp(0, requests.capacity - 1)
        rows, columns = torch.arange(b, device=slots.device), torch.arange(ew, device=slots.device)
        active = (
            (rows < inputs.live_rows[0])
            & (slots >= 0)
            & (slots < requests.capacity)
            & (requests.generation[safe] == inputs.row_generations[:b])
            & (requests.status[safe] == 1)
        )
        before, pending = requests.consumed_tokens[safe], requests.pending_token[safe]
        previous = torch.empty((b, self.residual_width), dtype=torch.bfloat16, device=slots.device)
        previous_rope = torch.empty((b, 3), dtype=torch.int64, device=slots.device)
        rope_delta = torch.empty((b,), dtype=torch.int64, device=slots.device)
        gather_rows(self.target_residual, inputs.request_state_rows[safe, 0], previous)
        gather_rows(self.target_residual_position, inputs.request_state_rows[safe, 0], previous_rope)
        delta = gather_rows(self.rope_delta, inputs.request_state_rows[safe, 0], rope_delta)
        raw_backup = tuple(getattr(self.mtp_cache, name).clone() for name in DRAFT_RAW_FIELDS)
        drafts = torch.zeros((b, ew - 1), dtype=torch.int64, device=slots.device)
        draft_valid = torch.zeros((b, ew - 1), dtype=torch.bool, device=slots.device)
        draft_probabilities = torch.empty((b, ew - 1, requests.vocab_size), dtype=torch.float32, device=slots.device)
        base_offset = torch.where(
            self.draft_rng_generation[safe] == requests.generation[safe],
            self.draft_rng_offset[safe],
            0,
        )
        seed = requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        draft_result = draft_metadata = None
        for index, proposal in enumerate(self.proposals):
            hidden = previous if index == 0 else draft_result.residual[draft_metadata.output_indices]
            tokens = pending if index == 0 else drafts[:, index - 1]
            rope = previous_rope if index == 0 else (before + index - 1 + delta)[:, None].expand(-1, 3)
            draft_active = active if token_limits is None else active & (index < token_limits - 1)
            draft_metadata = self.draft_metadata.set(
                slots, draft_active.long(), before - 1 + index, tokens, hidden, rope, self.draft_tables, capacity=1
            )
            draft_result = self.draft(
                draft_metadata.token_ids, draft_metadata.hidden, draft_metadata.qsa, draft_metadata.output_indices
            )
            sampled = torch.empty((b,), dtype=torch.int64, device=slots.device)
            proposal_scratch = bind_scratch(proposal.layout, device=slots.device)
            probabilities = proposal.run(
                proposal_scratch,
                draft_result.logits.view(b, 1, -1),
                candidates=drafts,
                seed=seed,
                offset=base_offset + 4 * index,
                sampled=sampled,
                slots=slots,
                generations=inputs.row_generations[:b],
                live_rows=inputs.live_rows,
            )
            draft_probabilities[:, index].copy_(probabilities[:, 0])
            drafts[:, index].copy_(sampled)
            draft_valid[:, index].copy_(proposal_scratch["valid"][:, 0])
        if ew > 1:
            slot_ids = torch.arange(requests.capacity, device=slots.device)
            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_rng_offset.copy_(torch.where(matched, base + 4 * (ew - 1), self.draft_rng_offset))
            self.draft_rng_generation.copy_(torch.where(matched, requests.generation, self.draft_rng_generation))
        if token_limits is not None:
            drafts.masked_fill_(columns[None, :-1] >= token_limits[:, None] - 1, 0)
        candidates = torch.zeros((b, 8), dtype=torch.int64, device=slots.device)
        candidates[:, 0].copy_(pending)
        candidates[:, 1:ew].copy_(drafts)
        runtime = self.state.begin_runtime(candidates, inputs)
        if self.grammar_delivery is not None:
            gd = self.grammar_delivery
            cu_i32 = runtime.gdn.query_start_loc[:b]
            row_counts = runtime.gdn.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                slots,
                inputs.row_generations[:b],
                cu_i32,
                row_counts,
                inputs.live_rows,
                runtime.gdn.num_tokens,
                drafts,
                requests.generation,
                requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                self.sequence,
            )
        gdn_shared, gdn_only = _flatten_gdn(runtime.gdn)
        qsa_flat = _flatten_qsa(runtime.qsa)
        spec_tokens = (runtime.ple.token_ids,)
        ple_flat = (runtime.ple.committed_history,)
        tail_meta = (
            runtime.values["pending_tokens"],
            runtime.values["positions"],
            runtime.values["active"],
        )
        spec_tail = (before, previous, previous_rope, drafts, draft_valid, draft_probabilities, candidates, *raw_backup)
        record_tensors = ()
        if self.record_layout is not None:
            r_layers, r_rows, r_kh, r_vh, r_w = self.record_layout
            records = GDNLayerRecords.allocate(
                r_layers, r_rows, slots.device, key_heads=r_kh, value_heads=r_vh, width=r_w,
            )
            record_tensors = (records.delta, records.keys, records.decay)
        return (*gdn_shared, *gdn_only, *qsa_flat, *spec_tokens, *ple_flat, *tail_meta, *spec_tail, *record_tensors)


class _StemLayer0PleStage:
    """Stage 1: embedding, optional vision injection, Layer 0, and Layer 1 PLE add."""

    def __init__(
        self,
        *,
        embedding,
        ple,
        embedding_injection,
        tiered_moe,
        layer0,
        reductions0,
        tokens: int,
        hidden_size: int,
        residual_width: int,
        token_ids_source: torch.Tensor | None,
        has_gdn_records: bool,
        want_outgoing_pred: bool,
        tether_ple_inactive=None,
    ):
        self.embedding = embedding
        self.ple = ple
        self.tether_ple_inactive = tether_ple_inactive
        self.embedding_injection = embedding_injection
        self.tiered_moe = tiered_moe
        self.attn_hc, self.attention, self.mlp_hc, self.moe = layer0
        self.reductions0 = reductions0
        self.tokens = tokens
        self.hidden_size = hidden_size
        self.residual_width = residual_width
        self.token_ids_source = token_ids_source
        self.has_gdn_records = has_gdn_records
        self.want_outgoing_pred = want_outgoing_pred

    def __call__(self, *args):
        gdn_shared = args[0:3]
        gdn_only = args[3:11]
        pos = 11
        if self.token_ids_source is None:
            token_ids = args[pos]
            pos += 1
        else:
            token_ids = self.token_ids_source[:self.tokens]
        history = args[pos]
        pos += 1
        injection_errors = None
        if self.embedding_injection is not None:
            injection_errors = args[pos]
            pos += 1
        layer_records = None
        if self.has_gdn_records:
            layer_records = GDNRecords(args[pos], args[pos + 1], args[pos + 2])
            pos += 3

        gdn = _rebuild_gdn(gdn_shared, gdn_only)
        ple_meta = _rebuild_ple(token_ids, history, gdn_shared, gdn_only)
        self.ple.publish_lookahead(ple_meta)
        self.ple.embedding_lookup.publish(ple_meta)
        if self.tether_ple_inactive is not None:
            self.tether_ple_inactive.publish(self.tokens)
        embedding = self.embedding(token_ids=ple_meta.token_ids, num_rows=gdn.num_tokens)
        if self.tiered_moe is not None:
            self.tiered_moe.embed_prefetch(embedding, gdn.num_tokens)
        if self.embedding_injection is not None:
            self.embedding_injection.inject(embedding, injection_errors)
        residual = torch.empty((embedding.shape[0], self.residual_width), dtype=embedding.dtype, device=embedding.device)
        residual.view(-1, 4, self.hidden_size).copy_(embedding[:, None, :])

        carry_out, out_pred = _run_layer_body(
            self.attn_hc,
            self.attention,
            self.mlp_hc,
            self.moe,
            self.reductions0,
            self.tiered_moe,
            is_qsa=False,
            enter_kind="res",
            exit_kind="res",
            use_combine_only=True,
            is_single_row_tail=False,
            tokens=self.tokens,
            gdn=gdn,
            qsa=None,
            num_tokens=gdn.num_tokens,
            layer_records=layer_records,
            carry=(residual,),
            incoming_pred=None,
            want_outgoing_pred=self.want_outgoing_pred,
        )
        (residual,) = carry_out
        if self.tether_ple_inactive is not None:
            self.tether_ple_inactive.wait_ready(residual)
        if hasattr(self.ple, "add_to_residual"):
            residual, normalized = self.ple.add_to_residual(residual, ple_meta, None)
        else:
            residual.add_(self.ple(residual, ple_meta, None))
            normalized = None
        ple_out = (residual,) if normalized is None else (residual, normalized)
        if out_pred is not None:
            return (*ple_out, *out_pred)
        return ple_out


class _DecoderLayerStage:
    """Reusable single-layer stage shared across homogeneous GDN or QSA layers 1..46."""

    def __init__(
        self,
        layer,
        reductions_pair,
        tiered_moe,
        *,
        is_qsa: bool,
        enter_kind: str,
        exit_kind: str,
        tokens: int,
        has_gdn_records: bool,
        incoming_pred: bool,
        want_outgoing_pred: bool,
        in_place_carry: bool = False,
    ):
        self.attn_hc, self.attention, self.mlp_hc, self.moe = layer
        self.reductions_pair = reductions_pair
        self.tiered_moe = tiered_moe
        self.is_qsa = is_qsa
        self.enter_kind = enter_kind
        self.exit_kind = exit_kind
        self.tokens = tokens
        self.has_gdn_records = has_gdn_records
        self.incoming_pred = incoming_pred
        self.want_outgoing_pred = want_outgoing_pred
        self.in_place_carry = in_place_carry
        self._carry_len = 3 if enter_kind == "mix" else (2 if enter_kind == "norm" else 1)

    def __call__(self, *args):
        gdn_shared = args[0:3]
        pos = 3
        gdn = None
        qsa = None
        if not self.is_qsa:
            gdn_only = args[pos : pos + 8]
            pos += 8
            gdn = _rebuild_gdn(gdn_shared, gdn_only)
        else:
            qsa_t = args[pos : pos + 8]
            pos += 8
            qsa = _rebuild_qsa(gdn_shared, qsa_t)
        carry = args[pos : pos + self._carry_len]
        pos += self._carry_len
        layer_records = None
        if self.has_gdn_records:
            layer_records = GDNRecords(args[pos], args[pos + 1], args[pos + 2])
            pos += 3
        pred = None
        if self.incoming_pred:
            pred = args[pos : pos + 3]
            pos += 3

        carry_out, out_pred = _run_layer_body(
            self.attn_hc,
            self.attention,
            self.mlp_hc,
            self.moe,
            self.reductions_pair,
            self.tiered_moe,
            is_qsa=self.is_qsa,
            enter_kind=self.enter_kind,
            exit_kind=self.exit_kind,
            use_combine_only=False,
            is_single_row_tail=False,
            tokens=self.tokens,
            gdn=gdn,
            qsa=qsa,
            num_tokens=gdn_shared[2],
            layer_records=layer_records,
            carry=carry,
            incoming_pred=pred,
            want_outgoing_pred=self.want_outgoing_pred,
            in_place_carry=self.in_place_carry,
        )
        if self.in_place_carry:
            return out_pred
        if out_pred is not None:
            return (*carry_out, *out_pred)
        return carry_out


class _DecoderTailStage:
    """Final stage for PreparedDecoderForward and PreparedPrefillAbsorption: Layer 47 + head/sampler/absorb."""

    def __init__(
        self,
        decoder,
        *,
        enter_kind: str,
        incoming_pred: bool,
        absorption=None,
        keep_tiered_moe: bool = True,
    ):
        self.state = decoder.state
        self.tokens = decoder.tokens
        self.sample = decoder.sample
        self.last_layer_single_row_tail = decoder.last_layer_single_row_tail
        self.single_row_final_mixer = decoder._single_row_final_mixer
        self.completion_recorder = decoder.completion_recorder
        self.final_mixer = decoder.final_mixer
        self.scoring = decoder.scoring
        self.lm_head = decoder.lm_head
        self.sampler = decoder.sampler
        self.last_layer = decoder.layers[-1]
        self.last_reductions = decoder.reductions[-1] if decoder.reductions else None
        self.has_reductions = bool(decoder.reductions)
        self.tiered_moe = decoder._tiered_moe if keep_tiered_moe else None
        self.enter_kind = enter_kind
        self.incoming_pred = incoming_pred
        if absorption is not None:
            self.has_absorption = True
            self.abs_inputs = absorption.owner.inputs
            self.abs_draft_tables = absorption.owner.draft_tables
            self.abs_metadata = absorption.metadata
            self.abs_mtp = absorption.mtp
        else:
            self.has_absorption = False
            self.abs_inputs = None
            self.abs_draft_tables = None
            self.abs_metadata = None
            self.abs_mtp = None
        self._carry_len = 3 if enter_kind == "mix" else (2 if enter_kind == "norm" else 1)
        self._tail_meta_len = 6 if absorption is not None else 3

    def __call__(self, *args):
        gdn_shared = args[0:3]
        gdn_only = args[3:11]
        qsa_t = args[11:19]
        tail_meta = args[19 : 19 + self._tail_meta_len]
        pos = 19 + self._tail_meta_len
        carry = args[pos : pos + self._carry_len]
        pos += self._carry_len
        pred = args[pos : pos + 3] if self.incoming_pred else None

        token_ids = self.state.inputs.token_ids[:self.tokens]
        runtime = _rebuild_runtime(
            self.state,
            gdn_shared,
            gdn_only,
            qsa_t,
            token_ids,
            tail_meta[0],
            tail_meta[1],
            None,
            tail_meta[2],
        )

        attn_hc, attention, mlp_hc, moe = self.last_layer
        is_single_row_tail = self.last_layer_single_row_tail
        use_combine_only = (not self.sample) or self.single_row_final_mixer
        want_out_pred = _moe_produces_pred(moe, self.tiered_moe)
        carry_out, out_pred = _run_layer_body(
            attn_hc,
            attention,
            mlp_hc,
            moe,
            self.last_reductions,
            self.tiered_moe,
            is_qsa=True,
            enter_kind=self.enter_kind,
            exit_kind="res" if use_combine_only or mlp_hc is None else _layer_exit_kind(mlp_hc, self.has_reductions),
            use_combine_only=use_combine_only,
            is_single_row_tail=is_single_row_tail,
            tokens=self.tokens,
            gdn=runtime.gdn,
            qsa=runtime.qsa,
            num_tokens=gdn_shared[2],
            layer_records=None,
            carry=carry,
            incoming_pred=pred,
            want_outgoing_pred=want_out_pred,
        )
        if len(carry_out) == 3:
            residual, next_mixed, next_inj = carry_out
            prefetched_mix = (next_mixed, next_inj)
            normalized = None
        elif len(carry_out) == 2:
            residual, normalized = carry_out
            prefetched_mix = None
        else:
            (residual,) = carry_out
            normalized = None
            prefetched_mix = None
        if out_pred is not None:
            self.tiered_moe.join_pending_predict((out_pred[0], out_pred[1], out_pred[2], None), residual)

        if not self.sample:
            self.state.finish_runtime(runtime, None, residual)
            if self.completion_recorder is not None:
                self.completion_recorder()
        else:
            if self.single_row_final_mixer:
                if self.last_layer_single_row_tail:
                    last_res = residual
                else:
                    row_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                    last_res = torch.index_select(residual, 0, row_idx)
                hidden, _ = self.final_mixer.mix_runtime(last_res, None)
            elif prefetched_mix is not None:
                hidden, _ = prefetched_mix
            else:
                hidden, _ = self.final_mixer.mix_runtime(residual, normalized)
            if self.scoring is not None:
                self.scoring(hidden)
            sample = self.state.finish_runtime(runtime, hidden, residual)
            logits = self.lm_head(sample)
            if self.sampler is not None:
                self.sampler.run(logits)

        if self.has_absorption:
            before, previous, previous_rope = tail_meta[3], tail_meta[4], tail_meta[5]
            slots = self.abs_inputs.row_slot_ids[:1]
            active = runtime.values["active"].bool()
            length = (runtime.gdn.query_start_loc[1:] - runtime.gdn.query_start_loc[:-1]).long()
            indices = torch.arange(runtime.ple.token_ids.shape[0], device=slots.device)
            shift = (before == 0).long()
            indices = (indices + shift[0]).clamp_max(indices.numel() - 1)
            hidden = residual[(indices - 1).clamp_min(0)]
            rope = runtime.qsa.rope_positions[(indices - 1).clamp_min(0)]
            first = (torch.arange(runtime.ple.token_ids.shape[0], device=slots.device) == 0) & (before[0] > 0)
            hidden = torch.where(first[:, None], previous, hidden)
            rope = torch.where(first[:, None], previous_rope, rope)
            lengths = torch.where(active, (length - shift).clamp_min(0), 0)
            metadata = self.abs_metadata.set(
                slots, lengths, (before - 1).clamp_min(0),
                runtime.ple.token_ids[indices], hidden, rope, self.abs_draft_tables, capacity=indices.numel(),
            )
            self.abs_mtp(metadata.token_ids, metadata.hidden, metadata.qsa, metadata.output_indices)


class _SpeculativeTailStage:
    """Final stage for PreparedSpeculativeRound: Layer 47, head, verify, commit, and absorb."""

    def __init__(self, spec_round, *, enter_kind: str, incoming_pred: bool, has_gdn_records: bool):
        o = spec_round.owner
        d = spec_round.decoder
        mtp_layer_idx = getattr(o, "mtp_layer_idx", 48)
        self.batch = spec_round.batch
        self.width = spec_round.width
        self.effective_width = spec_round.effective_width
        self.use_compact_logits = spec_round.use_compact_logits
        self.inputs = o.inputs
        self.requests = o.requests
        self.residual_width = getattr(o, "residual_width", 10240)
        self.mtp_cache = o.cache[mtp_layer_idx]
        self.draft_tables = o.draft_tables
        self.target, _, self.verify, self.commit = spec_round.operations
        self.spec_state = spec_round.state
        self.gdn_commit = spec_round.gdn_commit
        self.absorb = spec_round.absorb
        self.absorb_metadata = spec_round.absorb_metadata
        self.decoder_state = d.state
        self.tokens = d.tokens
        self.sample = d.sample
        self.single_row_final_mixer = d._single_row_final_mixer
        self.final_mixer = d.final_mixer
        self.lm_head = d.lm_head
        self.last_layer = d.layers[-1]
        self.last_reductions = d.reductions[-1] if d.reductions else None
        self.has_reductions = bool(d.reductions)
        self.tiered_moe = d._tiered_moe
        self.record_layers = None if d.record_layout is None else d.record_layout[0]
        self.enter_kind = enter_kind
        self.incoming_pred = incoming_pred
        self.has_gdn_records = has_gdn_records
        self.grammar_delivery = getattr(spec_round, "grammar_delivery", None)
        self.sequence = getattr(o, "sequence", None)
        self._carry_len = 3 if enter_kind == "mix" else (2 if enter_kind == "norm" else 1)
        self._raw_field_count = len(DRAFT_RAW_FIELDS)

    def __call__(self, *args):
        b, ew = self.batch, self.effective_width
        gdn_shared = args[0:3]
        gdn_only = args[3:11]
        qsa_t = args[11:19]
        token_ids = args[19]
        tail_meta = args[20:23]
        pos = 23
        spec_tail_len = 7 + self._raw_field_count
        spec_tail = args[pos : pos + spec_tail_len]
        pos += spec_tail_len
        carry = args[pos : pos + self._carry_len]
        pos += self._carry_len
        records = None
        if self.has_gdn_records:
            records = GDNLayerRecords(self.record_layers, args[pos], args[pos + 1], args[pos + 2])
            pos += 3
        pred = args[pos : pos + 3] if self.incoming_pred else None

        before, previous, previous_rope, drafts, draft_valid, draft_probabilities, candidates = spec_tail[:7]
        raw_backup = spec_tail[7:]
        runtime = _rebuild_runtime(
            self.spec_state,
            gdn_shared,
            gdn_only,
            qsa_t,
            token_ids,
            tail_meta[0],
            tail_meta[1],
            None,
            tail_meta[2],
            candidates=candidates,
        )

        attn_hc, attention, mlp_hc, moe = self.last_layer
        use_combine_only = (not self.sample) or self.single_row_final_mixer
        want_out_pred = _moe_produces_pred(moe, self.tiered_moe)
        carry_out, out_pred = _run_layer_body(
            attn_hc,
            attention,
            mlp_hc,
            moe,
            self.last_reductions,
            self.tiered_moe,
            is_qsa=True,
            enter_kind=self.enter_kind,
            exit_kind="res" if use_combine_only else _layer_exit_kind(mlp_hc, self.has_reductions),
            use_combine_only=use_combine_only,
            is_single_row_tail=False,
            tokens=self.tokens,
            gdn=runtime.gdn,
            qsa=runtime.qsa,
            num_tokens=gdn_shared[2],
            layer_records=None,
            carry=carry,
            incoming_pred=pred,
            want_outgoing_pred=want_out_pred,
        )
        if len(carry_out) == 3:
            residual, next_mixed, next_inj = carry_out
            prefetched_mix = (next_mixed, next_inj)
            normalized = None
        elif len(carry_out) == 2:
            residual, normalized = carry_out
            prefetched_mix = None
        else:
            (residual,) = carry_out
            normalized = None
            prefetched_mix = None
        if out_pred is not None:
            self.tiered_moe.join_pending_predict((out_pred[0], out_pred[1], out_pred[2], None), residual)

        if prefetched_mix is not None:
            hidden, _ = prefetched_mix
        else:
            hidden, _ = self.final_mixer.mix_runtime(residual, normalized)
        sample = self.decoder_state.finish_runtime(runtime, hidden, residual)
        logits = self.lm_head(sample)

        inputs = self.inputs
        token_limits = inputs.query_lengths[:b]
        slots = inputs.row_slot_ids[:b]
        cols = torch.arange(ew, device=slots.device)
        cu_i32 = runtime.gdn.query_start_loc[:b]
        cu = cu_i32.long()
        raw_idx = cu[:, None] + cols[None, :]
        idx = raw_idx.clamp(0, self.tokens - 1)
        tokens_bw = runtime.ple.token_ids[idx]
        target_scratch = bind_scratch(self.target.layout, device=slots.device)
        target_logits = logits if self.use_compact_logits else logits.view(b, ew, -1)
        sample_indices = raw_idx.reshape(-1) if self.use_compact_logits else None
        target_probs = self.target.run(
            target_scratch,
            target_logits,
            candidates=drafts,
            slots=slots,
            generations=inputs.row_generations[:b],
            live_rows=inputs.live_rows,
            token_limits=token_limits,
            sample_indices=sample_indices,
            **({"row_offsets": cu_i32} if self.grammar_delivery is not None else {}),
        )
        verify_scratch = bind_scratch(
            PreparedStochasticVerification.scratch_layout(b, ew, self.requests.vocab_size, consume_inputs=True),
            device=slots.device,
        )
        acceptance = self.verify.run(
            verify_scratch,
            draft_probabilities,
            target_probs,
            target_scratch["valid"],
            consume_inputs=True,
            drafts=drafts,
            draft_valid=draft_valid,
            slots=slots,
            generations=inputs.row_generations[:b],
            live_rows=inputs.live_rows,
            token_limits=token_limits,
        )
        committed = self.commit(
            target_logits,
            acceptance=acceptance,
            inputs=tokens_bw,
            slots=slots,
            generations=inputs.row_generations[:b],
            live_rows=inputs.live_rows,
            token_limits=token_limits,
            sample_indices=sample_indices,
        )
        self.spec_state.commit_runtime(runtime, sample, residual, committed.emitted_count)
        if self.gdn_commit is not None:
            self.gdn_commit(committed.emitted_count, records=records, metadata=runtime.gdn)
        for field_name, backup in zip(DRAFT_RAW_FIELDS, raw_backup, strict=True):
            getattr(self.mtp_cache, field_name).copy_(backup)
        residual_bw = residual[idx]
        rope_bw = runtime.qsa.rope_positions[idx]
        absorb_hidden = torch.cat((previous[:, None, :], residual_bw[:, :-1]), dim=1)
        absorb_rope = torch.cat((previous_rope[:, None, :], rope_bw[:, :-1]), dim=1)
        metadata = self.absorb_metadata.set(
            slots,
            committed.emitted_count.long(),
            before - 1,
            tokens_bw,
            absorb_hidden,
            absorb_rope,
            self.draft_tables,
            capacity=ew,
        )
        self.absorb(metadata.token_ids, metadata.hidden, metadata.qsa, metadata.output_indices)


def _decoder_can_stage(decoder) -> bool:
    return (
        getattr(decoder, "_functional_requested", False)
        and not decoder.row_shard_dma
        and not decoder.pipelined_prefill
        and decoder.layer_outputs is None
        and decoder.context_capture is None
        and getattr(decoder.state, "gdn_partitions", None) is None
        and getattr(decoder.state, "ple_partitions", None) is None
        and getattr(decoder.state, "inputs", None) is not None
        and decoder.weights.steering is None
        and not any(
            getattr(getattr(hc, "gate", None), "outputs_mxfp8", False)
            for attn_hc, _attn, mlp_hc, _moe in decoder.layers
            for hc in (attn_hc, mlp_hc)
            if hc is not None
        )
        and len(decoder.layers) >= 4
    )


def _build_body_stages(
    decoder,
    *,
    device: torch.device,
    state_cols: int,
    pages: int,
    dynamic_token_ids: bool,
    has_gdn_records: bool,
    gdn_shared_specs: tuple,
    gdn_only_specs: tuple,
    qsa_specs: tuple,
    ple_specs: tuple,
):
    g = decoder.geometry
    tokens = decoder.tokens
    rows = decoder.state.rows
    mode = decoder.state.mode
    has_reductions = bool(decoder.reductions)
    tiered_moe = decoder._tiered_moe
    record_layout = decoder.record_layout if has_gdn_records else None
    record_layers = () if record_layout is None else tuple(record_layout[0])
    rec_slice_specs = _gdn_record_slice_specs(record_layout, device) if record_layout is not None else ()
    pred_specs = _pred_specs(tokens, g.hidden_size, g.num_experts_per_tok, device)

    stages = []

    # Stage 1: embedding + optional vision injection + Layer 0 + Layer 1 PLE add.
    layer0 = decoder.layers[0]
    _ensure_rebased_gdn_state(layer0[1])
    l0_out_pred = _moe_produces_pred(layer0[3], tiered_moe)
    ple_emits_norm = (
        hasattr(decoder.ple, "add_to_residual")
        and getattr(decoder.ple, "_fused_triton", False)
        and getattr(decoder.ple, "_next_norm_gain", None) is not None
    )
    stem_exit_kind = "norm" if ple_emits_norm else "res"
    stem_carry_len = 2 if ple_emits_norm else 1
    stem_reads = (
        ("gdn_shared", "gdn_only", "spec_tokens", "ple")
        if dynamic_token_ids
        else ("gdn_shared", "gdn_only", "ple")
    ) + ((("gdn_records", 0),) if has_gdn_records else ())
    stem_args = gdn_shared_specs + gdn_only_specs + ple_specs + (rec_slice_specs if has_gdn_records else ())
    stem_writes = (("carry", stem_carry_len), ("pred", 3)) if l0_out_pred else "carry"
    stem_sig = (
        mode,
        tokens,
        rows,
        state_cols,
        dynamic_token_ids,
        decoder.embedding_injection is not None,
        getattr(decoder.ple, "lookahead_inputs", None) is not None,
        getattr(decoder.ple, "_fused_triton", False),
        ple_emits_norm,
        has_gdn_records,
        has_reductions,
        l0_out_pred,
        decoder.tether_ple_inactive is not None,
        _attn_structural_tag(layer0[1], is_qsa=False),
        _hc_structural_tag(layer0[0], layer0[2]),
        _moe_structural_tag(layer0[3], tiered_moe),
    )
    stem_stage = _StemLayer0PleStage(
        embedding=decoder.embedding,
        ple=decoder.ple,
        embedding_injection=decoder.embedding_injection,
        tiered_moe=tiered_moe,
        layer0=layer0,
        reductions0=decoder.reductions[0] if has_reductions else None,
        tokens=tokens,
        hidden_size=g.hidden_size,
        residual_width=g.residual_width,
        token_ids_source=None if dynamic_token_ids else decoder.state.inputs.token_ids,
        has_gdn_records=has_gdn_records,
        want_outgoing_pred=l0_out_pred,
        tether_ple_inactive=decoder.tether_ple_inactive,
    )
    stages.append(
        CompiledStage(
            key=f"qwen38.stem.{mode}.t{tokens}.r{rows}",
            forward=stem_stage,
            example_args=stem_args,
            variant="shared",
            signature=stem_sig,
            reads=stem_reads,
            writes=stem_writes,
            drop_slots=("ple",),
        )
    )

    prev_kind = stem_exit_kind
    prev_pred = l0_out_pred

    # Layers 1..46: reusable per-layer GDN and QSA templates.
    for index in range(1, len(decoder.layers) - 1):
        layer = decoder.layers[index]
        is_qsa = index % 4 == 3
        if not is_qsa:
            _ensure_rebased_gdn_state(layer[1])
        exit_kind = _layer_exit_kind(layer[2], has_reductions)
        out_pred = _moe_produces_pred(layer[3], tiered_moe)
        layer_has_rec = (not is_qsa) and has_gdn_records and (index in record_layers)
        carry_specs = _carry_specs(prev_kind, tokens, g.hidden_size, g.residual_width, device)

        if not is_qsa:
            reads = ("gdn_shared", "gdn_only", "carry")
            ex_args = gdn_shared_specs + gdn_only_specs + carry_specs
            if layer_has_rec:
                reads = reads + (("gdn_records", record_layers.index(index)),)
                ex_args = ex_args + rec_slice_specs
        else:
            reads = ("gdn_shared", "qsa", "carry")
            ex_args = gdn_shared_specs + qsa_specs + carry_specs

        if prev_pred:
            reads = reads + ("pred",)
            ex_args = ex_args + pred_specs

        in_place_carry = (
            prev_kind == "norm"
            and exit_kind == "norm"
            and not layer[0].has_combine_mix
        )
        out_carry_len = 3 if exit_kind == "mix" else (2 if exit_kind == "norm" else 1)
        if in_place_carry:
            if out_pred:
                writes = (("pred", 3),)
                drop = ()
            else:
                writes = ()
                drop = ("pred",) if prev_pred else ()
        elif out_pred:
            writes = (("carry", out_carry_len), ("pred", 3))
            drop = ()
        else:
            writes = "carry"
            drop = ("pred",) if prev_pred else ()

        layer_kind = "qsa" if is_qsa else "gdn"
        layer_sig = (
            layer_kind,
            mode,
            tokens,
            rows,
            state_cols if not is_qsa else pages,
            prev_kind,
            exit_kind,
            in_place_carry,
            layer_has_rec,
            prev_pred,
            out_pred,
            has_reductions,
            _attn_structural_tag(layer[1], is_qsa=is_qsa),
            _hc_structural_tag(layer[0], layer[2]),
            _moe_structural_tag(layer[3], tiered_moe),
        )
        stage_fwd = _DecoderLayerStage(
            layer,
            decoder.reductions[index] if has_reductions else None,
            tiered_moe,
            is_qsa=is_qsa,
            enter_kind=prev_kind,
            exit_kind=exit_kind,
            tokens=tokens,
            has_gdn_records=layer_has_rec,
            incoming_pred=prev_pred,
            want_outgoing_pred=out_pred,
            in_place_carry=in_place_carry,
        )
        stages.append(
            CompiledStage(
                key=f"qwen38.{layer_kind}.{mode}.t{tokens}.r{rows}.{prev_kind}->{exit_kind}",
                forward=stage_fwd,
                example_args=ex_args,
                variant="shared",
                signature=layer_sig,
                reads=reads,
                writes=writes,
                drop_slots=drop,
            )
        )
        prev_kind = exit_kind
        prev_pred = out_pred

    return stages, prev_kind, prev_pred


def build_decoder_stages(decoder, *, pre_begin=None, absorption=None, variant: str = "shared"):
    """Build reusable CompiledStages for PreparedDecoderForward, PreparedPrefillAbsorption, or PreparedScoredPrefill."""
    if not _decoder_can_stage(decoder):
        return None
    state = decoder.state
    device = state.inputs.token_ids.device
    g = decoder.geometry
    tokens = decoder.tokens
    rows = state.rows
    pages = state.inputs.page_tables.shape[1]
    has_inj = decoder.embedding_injection is not None
    has_abs = absorption is not None
    has_score = pre_begin is not None

    gdn_shared_specs, gdn_only_specs = _gdn_specs(rows, 1, device)
    qsa_specs = _qsa_specs(tokens, rows, pages, device)
    ple_specs = (StageTensorSpec((rows, 2), torch.int64, device),) + (
        (StageTensorSpec((1,), torch.int32, device),) if has_inj else ()
    )
    tail_meta_specs = (
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.int64, device),
        StageTensorSpec((rows,), torch.int32, device),
    )
    if has_abs:
        o = absorption.owner
        tail_meta_specs = tail_meta_specs + (
            StageTensorSpec((1,), o.requests.consumed_tokens.dtype, device),
            StageTensorSpec((1, o.residual_width), torch.bfloat16, device),
            StageTensorSpec((1, 3), torch.int64, device),
        )

    begin_writes = (
        ("gdn_shared", 3),
        ("gdn_only", 8),
        ("qsa", 8),
        ("ple", len(ple_specs)),
        ("tail_meta", len(tail_meta_specs)),
    )
    has_grammar = getattr(decoder, "grammar_delivery", None) is not None
    begin_variant = "shared.g" if has_grammar else "shared"
    tail_variant = f"{variant}.g" if has_grammar and not variant.endswith(".g") else variant
    begin_sig = (state.mode, tokens, rows, pages, decoder.sample, has_inj, has_abs, has_score)
    begin_stage = CompiledStage(
        key=f"qwen38.begin.{state.mode}.t{tokens}.r{rows}",
        forward=_DecoderBeginStage(
            state,
            decoder.embedding_injection,
            pre_begin=pre_begin,
            absorption_owner=None if absorption is None else absorption.owner,
            grammar_delivery=getattr(decoder, "grammar_delivery", None),
            submission_sequence=getattr(decoder, "_submission_sequence", None),
        ),
        example_args=None,
        variant=begin_variant,
        namespace_exclude=TIERED_MOE_NAMESPACE_KEYS,
        signature=begin_sig,
        writes=begin_writes,
    )

    body_stages, prev_kind, prev_pred = _build_body_stages(
        decoder,
        device=device,
        state_cols=1,
        pages=pages,
        dynamic_token_ids=False,
        has_gdn_records=False,
        gdn_shared_specs=gdn_shared_specs,
        gdn_only_specs=gdn_only_specs,
        qsa_specs=qsa_specs,
        ple_specs=ple_specs,
    )

    carry_specs = _carry_specs(prev_kind, tokens, g.hidden_size, g.residual_width, device)
    pred_specs = _pred_specs(tokens, g.hidden_size, g.num_experts_per_tok, device)
    tail_reads = ("gdn_shared", "gdn_only", "qsa", "tail_meta", "carry") + (("pred",) if prev_pred else ())
    tail_args = gdn_shared_specs + gdn_only_specs + qsa_specs + tail_meta_specs + carry_specs + (
        pred_specs if prev_pred else ()
    )
    last_layer = decoder.layers[-1]
    tail_has_moe = last_layer[3] is not None
    tail_depends_on_tiered = tail_has_moe or prev_pred
    tail_sig = (
        decoder._name,
        state.mode,
        tokens,
        rows,
        pages,
        decoder.sample,
        decoder.last_layer_cache_only,
        decoder.last_layer_single_row_tail,
        decoder._single_row_final_mixer,
        decoder.scoring is not None,
        has_abs,
        prev_kind,
        prev_pred,
        _moe_structural_tag(last_layer[3], decoder._tiered_moe),
    )
    tail_stage = CompiledStage(
        key=f"qwen38.tail.{decoder._name}",
        forward=_DecoderTailStage(
            decoder,
            enter_kind=prev_kind,
            incoming_pred=prev_pred,
            absorption=absorption,
            keep_tiered_moe=tail_depends_on_tiered,
        ),
        example_args=tail_args,
        variant=tail_variant,
        namespace_exclude=() if tail_depends_on_tiered else TIERED_MOE_NAMESPACE_KEYS,
        signature=tail_sig,
        reads=tail_reads,
        writes=None,
    )

    return (begin_stage, *body_stages, tail_stage)


def build_speculative_stages(spec_round, *, variant: str = "shared"):
    """Build reusable CompiledStages for PreparedSpeculativeRound."""
    decoder = spec_round.decoder
    if not _decoder_can_stage(decoder) or spec_round.state.inputs is None:
        return None
    o, b, w = spec_round.owner, spec_round.batch, spec_round.width
    ew = spec_round.effective_width
    device = o.inputs.token_ids.device
    g = decoder.geometry
    tokens = decoder.tokens
    pages = o.inputs.page_tables.shape[1]
    has_gdn_records = decoder.record_layout is not None
    mtp_layer_idx = getattr(o, "mtp_layer_idx", 48)
    residual_width = getattr(o, "residual_width", g.residual_width)

    gdn_shared_specs, gdn_only_specs = _gdn_specs(b, 8, device)
    qsa_specs = _qsa_specs(tokens, b, pages, device)
    spec_token_specs = (StageTensorSpec((tokens,), torch.int64, device),)
    ple_specs = (StageTensorSpec((b, 2), torch.int64, device),)
    tail_meta_specs = (
        StageTensorSpec((b,), torch.int64, device),
        StageTensorSpec((b,), torch.int64, device),
        StageTensorSpec((b,), torch.int32, device),
    )
    raw_backup_specs = tuple(
        StageTensorSpec(tuple(t.shape), t.dtype, device)
        for name in DRAFT_RAW_FIELDS
        for t in (getattr(o.cache[mtp_layer_idx], name),)
    )
    spec_tail_specs = (
        StageTensorSpec((b,), o.requests.consumed_tokens.dtype, device),
        StageTensorSpec((b, residual_width), torch.bfloat16, device),
        StageTensorSpec((b, 3), torch.int64, device),
        StageTensorSpec((b, ew - 1), torch.int64, device),
        StageTensorSpec((b, ew - 1), torch.bool, device),
        StageTensorSpec((b, ew - 1, o.requests.vocab_size), torch.float32, device),
        StageTensorSpec((b, 8), torch.int64, device),
        *raw_backup_specs,
    )
    rec_full_specs = _gdn_record_full_specs(decoder.record_layout, device) if has_gdn_records else ()

    begin_writes = (
        ("gdn_shared", 3),
        ("gdn_only", 8),
        ("qsa", 8),
        ("spec_tokens", 1),
        ("ple", len(ple_specs)),
        ("tail_meta", len(tail_meta_specs)),
        ("spec_tail", len(spec_tail_specs)),
    ) + ((("gdn_records", 3),) if has_gdn_records else ())
    draft_steps = len(spec_round.operations[1])
    has_grammar = getattr(spec_round, "grammar_delivery", None) is not None
    spec_variant = f"{variant}.g" if has_grammar and not variant.endswith(".g") else variant
    begin_sig = ("spec_begin", spec_round.name, b, w, tokens, draft_steps, pages, has_gdn_records)
    begin_stage = CompiledStage(
        key=f"qwen38.spec_begin.b{b}.w{w}.p{tokens}",
        forward=_SpeculativeBeginStage(spec_round),
        example_args=None,
        variant=spec_variant,
        namespace_exclude=TIERED_MOE_NAMESPACE_KEYS,
        signature=begin_sig,
        writes=begin_writes,
    )

    body_stages, prev_kind, prev_pred = _build_body_stages(
        decoder,
        device=device,
        state_cols=8,
        pages=pages,
        dynamic_token_ids=True,
        has_gdn_records=has_gdn_records,
        gdn_shared_specs=gdn_shared_specs,
        gdn_only_specs=gdn_only_specs,
        qsa_specs=qsa_specs,
        ple_specs=spec_token_specs + ple_specs,
    )

    carry_specs = _carry_specs(prev_kind, tokens, g.hidden_size, g.residual_width, device)
    pred_specs = _pred_specs(tokens, g.hidden_size, g.num_experts_per_tok, device)
    tail_reads = (
        ("gdn_shared", "gdn_only", "qsa", "spec_tokens", "tail_meta", "spec_tail", "carry")
        + (("gdn_records",) if has_gdn_records else ())
        + (("pred",) if prev_pred else ())
    )
    tail_args = (
        gdn_shared_specs
        + gdn_only_specs
        + qsa_specs
        + spec_token_specs
        + tail_meta_specs
        + spec_tail_specs
        + carry_specs
        + rec_full_specs
        + (pred_specs if prev_pred else ())
    )
    last_layer = decoder.layers[-1]
    tail_sig = (
        "spec_tail",
        spec_round.name,
        b,
        w,
        tokens,
        pages,
        has_gdn_records,
        prev_kind,
        prev_pred,
        _moe_structural_tag(last_layer[3], decoder._tiered_moe),
    )
    tail_stage = CompiledStage(
        key=f"qwen38.spec_tail.{spec_round.name}",
        forward=_SpeculativeTailStage(
            spec_round,
            enter_kind=prev_kind,
            incoming_pred=prev_pred,
            has_gdn_records=has_gdn_records,
        ),
        example_args=tail_args,
        variant=spec_variant,
        signature=tail_sig,
        reads=tail_reads,
        writes=None,
    )

    return (begin_stage, *body_stages, tail_stage)
