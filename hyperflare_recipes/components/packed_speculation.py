# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# Checked the CPU policy for measured single-rank replay.

"""One captured proposal, bounded causal allocation, and target commit.

The host supplies immutable per-request prefix ceilings and reserves their cache
extents before submission. Only the admitted lengths are device-owned; the
cohort, physical target capacity, page tables, and request epochs cannot change
inside the round.
"""

from collections.abc import Callable
from dataclasses import replace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedAllReduce,
    PreparedBroadcast,
    _roce,
    packed_broadcast_layout,
)
from .adaptive_pricing import _finish, price_features, price_limits
from .causal_prefix import PreparedCausalPrefixAllocation
from .draft_row_pricing import _finish_price_sample, _start_price_sample
from .paged_batch import pack_engram_metadata
from .split_draft import PreparedDraftConfidence

_MISSING = object()


@triton.jit
def _packed_round_prologue_kernel(
    RowSlotIds,
    RowGenerations,
    LiveRows,
    ReqGeneration,
    ReqStatus,
    PrefixLimits,
    SlotsOut,
    SubmittedOut,
    QueryLengthsOut,
    B: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-CTA fused packed-round prologue (0 B SM120 stack)."""
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    slot = tl.load(RowSlotIds + row, mask=in_b, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    in_cap = (slot >= 0) & (slot < CAPACITY)
    row_gen = tl.load(RowGenerations + row, mask=in_b, other=0)
    req_gen = tl.load(ReqGeneration + safe, mask=in_b & in_cap, other=-1)
    req_st = tl.load(ReqStatus + safe, mask=in_b & in_cap, other=0)
    finished = in_cap & (row_gen == req_gen) & (req_st == 2)
    live = tl.load(LiveRows).to(tl.int64)
    submitted = (row.to(tl.int64) < live) & (~finished)
    prefix_lim = tl.load(PrefixLimits + row, mask=in_b, other=0)
    tl.store(SlotsOut + row, slot, mask=in_b)
    tl.store(SubmittedOut + row, submitted, mask=in_b)
    tl.store(QueryLengthsOut + row, prefix_lim, mask=in_b)


@triton.jit
def _build_validation_buf_kernel(
    Admitted,
    Out,
    B: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
):
    """Single-warp build of [2, CAP] BF16 validation buffer (replaces memset + copy_, 0 B stack)."""
    col = tl.arange(0, BLOCK_CAP)
    in_cap = col < CAP
    in_b = col < B
    adm = tl.load(Admitted + col, mask=in_b, other=0) != 0
    val0 = tl.where(in_b & adm, 1.0, 0.0).to(tl.bfloat16)
    z = tl.full((BLOCK_CAP,), 0.0, tl.bfloat16)
    tl.store(Out + col, val0, mask=in_cap)
    tl.store(Out + CAP + col, z, mask=in_cap)


@triton.jit
def _apply_validation_agreement_kernel(
    AdmittedIn,
    Submitted,
    AgreementRow,
    QueryLengths,
    AdmittedOut,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-CTA fused validation agreement & query_lengths mask (0 B SM120 stack)."""
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    adm = tl.load(AdmittedIn + row, mask=in_b, other=0) != 0
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    agr = tl.load(AgreementRow + row, mask=in_b, other=0.0).to(tl.float32)
    bad = in_b & sub & (agr != float(WORLD))
    all_ok = tl.sum(bad.to(tl.int32), 0) == 0
    new_adm = adm & all_ok
    qlen = tl.load(QueryLengths + row, mask=in_b, other=0)
    tl.store(AdmittedOut + row, new_adm, mask=in_b)
    tl.store(QueryLengths + row, tl.where(new_adm, qlen, 0), mask=in_b)


@triton.jit
def _pack_confidence_and_valid_kernel(
    Conf,
    Active,
    Slots,
    PrefixLimits,
    Submitted,
    Send,
    CONF_STRIDE,
    B: tl.constexpr,
    D: tl.constexpr,
    SLOT_OFFSET: tl.constexpr,
    PL_OFFSET: tl.constexpr,
    SV_OFFSET: tl.constexpr,
    SUB_OFFSET: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    ok = tl.load(Active + row, mask=in_b, other=0) != 0
    send_f32 = Send.to(tl.pointer_type(tl.float32))
    for c in tl.static_range(D):
        v = tl.load(Conf + row * CONF_STRIDE + c, mask=in_b, other=0.0)
        ok &= (v >= 0.0) & (v <= 1.0)
        tl.store(send_f32 + row * D + c, v, mask=in_b)
    slot = tl.load(Slots + row, mask=in_b, other=-1).to(tl.int64)
    send_i64 = Send.to(tl.pointer_type(tl.int64))
    tl.store(send_i64 + (SLOT_OFFSET // 8) + row, slot, mask=in_b)
    pl = tl.load(PrefixLimits + row, mask=in_b, other=0).to(tl.int32)
    send_i32 = Send.to(tl.pointer_type(tl.int32))
    tl.store(send_i32 + (PL_OFFSET // 4) + row, pl, mask=in_b)
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    tl.store(Send + SV_OFFSET + row, ok.to(tl.uint8), mask=in_b)
    tl.store(Send + SUB_OFFSET + row, sub.to(tl.uint8), mask=in_b)


@triton.jit
def _unpack_and_publish_confidence_kernel(
    Received,
    Submitted,
    Frame,
    ConfOut,
    ValidOut,
    ConfFrameOut,
    B: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    OUT_D: tl.constexpr,
    SLOT_OFFSET: tl.constexpr,
    PL_OFFSET: tl.constexpr,
    SV_OFFSET: tl.constexpr,
    SUB_OFFSET: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
):
    row = tl.arange(0, BLOCK_CAP)
    in_cap = row < CAP
    in_b = row < B
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    frame = tl.load(Frame).to(tl.int64)
    frame_base = ConfFrameOut + frame * (CAP * OUT_D)
    recv_f32 = Received.to(tl.pointer_type(tl.float32))
    recv_i64 = Received.to(tl.pointer_type(tl.int64))
    recv_i32 = Received.to(tl.pointer_type(tl.int32))
    ROW_FLOATS: tl.constexpr = ROW_BYTES // 4
    ROW_I64: tl.constexpr = ROW_BYTES // 8
    ROW_I32: tl.constexpr = ROW_BYTES // 4
    for c in tl.static_range(OUT_D):
        if c < D:
            f_off = row * D + c
            f_idx = (f_off // ROW_FLOATS) * (ROW_FLOATS * WORLD) + (f_off % ROW_FLOATS)
            val = tl.load(recv_f32 + f_idx, mask=in_b, other=0.0)
            masked = tl.where(sub, val, 0.0)
            tl.store(ConfOut + row * D + c, masked, mask=in_b)
            tl.store(frame_base + row * OUT_D + c, tl.where(in_b, masked, 0.0), mask=in_cap)
        else:
            tl.store(frame_base + row * OUT_D + c, 0.0, mask=in_cap)
    # Rank 0 baseline for cohort agreement across slots, prefix_limits, and submitted.
    slot_off = (SLOT_OFFSET // 8) + row
    slot_idx0 = (slot_off // ROW_I64) * (ROW_I64 * WORLD) + (slot_off % ROW_I64)
    slot0 = tl.load(recv_i64 + slot_idx0, mask=in_b, other=-1)
    pl_off = (PL_OFFSET // 4) + row
    pl_idx0 = (pl_off // ROW_I32) * (ROW_I32 * WORLD) + (pl_off % ROW_I32)
    pl0 = tl.load(recv_i32 + pl_idx0, mask=in_b, other=0)
    sub_off = SUB_OFFSET + row
    sub_idx0 = (sub_off // ROW_BYTES) * (ROW_BYTES * WORLD) + (sub_off % ROW_BYTES)
    sub0 = tl.load(Received + sub_idx0, mask=in_b, other=0) != 0
    sv_acc = tl.full((BLOCK_CAP,), 1, tl.int32)
    mismatch = tl.zeros((BLOCK_CAP,), dtype=tl.int32)
    for r in tl.static_range(WORLD):
        b_off = SV_OFFSET + row
        b_idx = (b_off // ROW_BYTES) * (ROW_BYTES * WORLD) + r * ROW_BYTES + (b_off % ROW_BYTES)
        sv_r = tl.load(Received + b_idx, mask=in_b, other=0)
        sv_acc &= (sv_r != 0).to(tl.int32)
        sub_idx_r = (sub_off // ROW_BYTES) * (ROW_BYTES * WORLD) + r * ROW_BYTES + (sub_off % ROW_BYTES)
        sub_r = tl.load(Received + sub_idx_r, mask=in_b, other=0) != 0
        pl_idx_r = (pl_off // ROW_I32) * (ROW_I32 * WORLD) + r * ROW_I32 + (pl_off % ROW_I32)
        pl_r = tl.load(recv_i32 + pl_idx_r, mask=in_b, other=0)
        slot_idx_r = (slot_off // ROW_I64) * (ROW_I64 * WORLD) + r * ROW_I64 + (slot_off % ROW_I64)
        slot_r = tl.load(recv_i64 + slot_idx_r, mask=in_b, other=-1)
        row_bad = in_b & ((sub_r != sub0) | (sub0 & ((pl_r != pl0) | (slot_r != slot0))))
        mismatch |= row_bad.to(tl.int32)
    all_agree = tl.sum(mismatch, 0) == 0
    tl.store(ValidOut + row, (sv_acc != 0) & all_agree, mask=in_b)


@triton.jit
def _mask_and_publish_confidence_kernel(
    ConfIn,
    Active,
    Submitted,
    Frame,
    ConfOut,
    ValidOut,
    ConfFrameOut,
    CONF_STRIDE,
    B: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    OUT_D: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    COMPUTE_VALID: tl.constexpr,
):
    row = tl.arange(0, BLOCK_CAP)
    in_cap = row < CAP
    in_b = row < B
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    ok = tl.load(Active + row, mask=in_b, other=0) != 0
    frame = tl.load(Frame).to(tl.int64)
    frame_base = ConfFrameOut + frame * (CAP * OUT_D)
    for c in tl.static_range(OUT_D):
        if c < D:
            val = tl.load(ConfIn + row * CONF_STRIDE + c, mask=in_b, other=0.0)
            if COMPUTE_VALID:
                ok &= (val >= 0.0) & (val <= 1.0)
            masked = tl.where(sub, val, 0.0)
            tl.store(ConfOut + row * D + c, masked, mask=in_b)
            tl.store(frame_base + row * OUT_D + c, tl.where(in_b, masked, 0.0), mask=in_cap)
        else:
            tl.store(frame_base + row * OUT_D + c, 0.0, mask=in_cap)
    if COMPUTE_VALID:
        tl.store(ValidOut + row, ok, mask=in_b)


def cap_proposal_lengths(probabilities, drafts, valid, limits, cutoff):
    """Limit later positions using q of already offered tokens, including the crossing token."""
    depth = drafts.shape[1]
    indices = drafts.clamp(0, probabilities.shape[2] - 1).unsqueeze(-1)
    selected = probabilities.gather(2, indices).squeeze(-1)
    survival = torch.ones_like(limits, dtype=torch.float64)
    result = limits
    for i in range(depth - 1):
        survival = survival * selected[:, i].double()
        stop = valid[:, i] & (survival < cutoff) & (result > i + 2)
        result = torch.where(stop, i + 2, result)
    # Invalid host limits must still reach cohort validation.
    return torch.where(limits <= depth + 1, result, limits)


class PreparedPackedSpeculativeRound:
    """Compose proposal and target tensors within one captured round."""

    def __init__(
        self,
        source,
        target,
        prefix_limits,
        confidence_output,
        *,
        name,
        on_tokens_ready: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        fuse_decode_prologue: bool | None = None,
        early_engram_publish: bool | None = None,
        price_state: torch.Tensor | None = None,
        adaptive: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        latency_profile: bool = False,
    ):
        s, t = source, target
        if (
            s.batch != t.batch
            or s.owner.inputs is not t.owner.inputs
            or s.owner.requests is not t.owner.requests
            or not 1 < s.width <= t.width
        ):
            raise ValueError("packed rounds require matching proposal and target inputs")
        o, b = s.owner, s.batch
        if (
            prefix_limits.shape != (o.requests.capacity,)
            or prefix_limits.dtype != torch.int32
            or prefix_limits.device != o.pool.backing.device
            or not prefix_limits.is_contiguous()
        ):
            raise ValueError("prefix limits must be contiguous int32 values for every request lane")
        if (
            confidence_output.ndim != 3
            or confidence_output.shape[0] != 2
            or confidence_output.shape[1] != o.requests.capacity
            or confidence_output.shape[2] < s.width - 1
            or confidence_output.dtype != torch.float32
            or confidence_output.device != o.pool.backing.device
            or not confidence_output.is_contiguous()
        ):
            raise ValueError("confidence output requires two contiguous FP32 request frames covering draft depth")
        query_lengths = o.inputs.query_lengths[:b]
        prefix_begin, query_begin = prefix_limits.data_ptr(), query_lengths.data_ptr()
        if (
            prefix_begin < query_begin + query_lengths.numel() * query_lengths.element_size()
            and query_begin < prefix_begin + prefix_limits.numel() * prefix_limits.element_size()
        ):
            raise ValueError("host prefix limits must not overlap device-owned query lengths")
        self.source, self.target, self.prefix_limits = s, t, prefix_limits
        self.confidence_cutoff = getattr(getattr(s, "draft", None), "confidence_cutoff", 0.0)
        if self.confidence_cutoff and (s.vocabulary_parallel or s.sparse_verification):
            raise ValueError("draft confidence cutoff requires complete proposal probabilities")
        self.compilation_variant = getattr(t, "compilation_variant", "shared")
        self.confidence_output = confidence_output
        device = o.pool.backing.device
        depth = s.width - 1
        confidence = torch.empty((b, depth), dtype=torch.float32, device=device)
        if getattr(o.weights.draft, "confidence_head", None) is not None:
            self.confidence_head = PreparedDraftConfidence(
                s,
                o.weights.draft.confidence_head,
                confidence,
                name=name + ".confidence_head",
                bias=getattr(o.weights.draft, "confidence_bias", None),
            )
        else:
            if not getattr(s, "distribution_confidence", False):
                raise ValueError(
                    "packed GPU verification without a confidence head requires vocabulary-parallel distribution confidence"
                )
            self.confidence_head = None
        self.world = o.weights.shard.world_size
        if price_state is not None and self.world != 1:
            raise ValueError("independent replay clocks cannot choose lengths across ranks")
        self.price_state = price_state
        if adaptive is not None:
            if (price_state is not None or self.world != 1
                    or s.point_mass_proposal or s.sparse_verification or self.confidence_head is None
                    or self.confidence_cutoff or depth > 7):
                raise ValueError("adaptive pricing requires an exclusive TP1 DSpark confidence head and full law")
            for tensor, shape, dtype in zip(adaptive, ((9, 9), (s.probability_shape[-1],), (5323,)),
                                            (torch.float64, torch.float32, torch.float32), strict=True):
                if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != device
                        or not tensor.is_contiguous()):
                    raise ValueError("adaptive pricing state does not match the packed graph")
        if getattr(t, "priced_limits", None) is not None:
            begin = t.priced_limits.data_ptr()
            end = begin + t.priced_limits.numel() * t.priced_limits.element_size()
            alias = (begin < prefix_begin + prefix_limits.numel() * prefix_limits.element_size()
                     and prefix_begin < end)
            if (adaptive is None or not 1 <= b <= 8 or t.width != s.width
                    or tuple(t.priced_limits.shape) != (b,) or alias != (b == 1)
                    or (b == 1 and begin != prefix_begin)
                    or (begin < query_begin + query_lengths.numel() * query_lengths.element_size()
                        and query_begin < end)):
                raise ValueError("draw pricing requires matching depth and separate multi-request scratch")
        if latency_profile and adaptive is None:
            raise ValueError("latency profile requires adaptive pricing")
        self.latency_profile = latency_profile
        self.adaptive = adaptive
        decode_pol = getattr(getattr(o, "policy", None), "decode", None)
        default_fuse_decode_prologue = bool(getattr(decode_pol, "fuse_decode_prologue", False))
        self.fuse_decode_prologue = (
            bool(fuse_decode_prologue)
            if fuse_decode_prologue is not None
            else default_fuse_decode_prologue
        )
        self.early_engram_publish = (
            bool(early_engram_publish)
            if early_engram_publish is not None
            else default_fuse_decode_prologue
        )
        self.on_tokens_ready = on_tokens_ready
        can_defer_early_prefetch = callable(getattr(s, "run_deferred_early_embed_prefetch", None))
        if can_defer_early_prefetch:
            prefetcher = getattr(s, "_early_embed_prefetcher", _MISSING)
            if prefetcher is not _MISSING:
                can_defer_early_prefetch = prefetcher is not None
        self._can_defer_early_prefetch = can_defer_early_prefetch
        slots = torch.empty((b,), dtype=torch.int64, device=device)
        submitted, source_valid, admitted = (torch.empty((b,), dtype=torch.bool, device=device) for _ in range(3))
        self.allocator = PreparedCausalPrefixAllocation(
            confidence,
            slots,
            submitted,
            source_valid,
            prefix_limits[:b],
            query_lengths,
            admitted,
            token_capacity=t.target_token_capacity,
            request_capacity=o.requests.capacity,
            price_state=price_state,
        ).functional()
        runtime = getattr(o, "result_runtime", None)
        if runtime is None:
            runtime = o.collectives["vocabulary_runtime"]
        self.fused_gather = False
        self.gather = None
        self.broadcast = None
        self.validation = None
        self.validation_shape = None
        if self.confidence_head is None:
            # Vocabulary-parallel distribution confidence is reduced identically on every rank
            # from the gathered softmax summary records, so no rank-0 broadcast is needed.
            if o.collectives.get("runtime") is not None:
                validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
                self.validation_shape = tuple(validation_input.shape)
                self.validation = PreparedAllReduce(
                    validation_input,
                    torch.empty_like(validation_input),
                    runtime=o.collectives["runtime"],
                    coordinator=o.collectives["coordinator"],
                    session=o.session,
                    name=name + ".allocation_validation",
                ).functional(session=o.session)
        elif runtime is not None and device.type == "cuda" and not self._can_defer_early_prefetch:
            offsets, size = packed_broadcast_layout(
                (
                    ((b, depth), torch.float32),
                    ((b,), torch.int64),
                    ((b,), torch.int32),
                    ((b,), torch.bool),
                    ((b,), torch.bool),
                )
            )
            columns = (
                (size + 15) // 16 * 8
                if _roce(runtime)
                else runtime.heads_per_rank * runtime.query_head_dim
            )
            row_bytes = columns * 2
            rows = (size + row_bytes - 1) // row_bytes
            fits = (rows * row_bytes <= runtime.max_gather_bytes) if _roce(runtime) else (rows <= runtime.max_batch_size)
            if fits and row_bytes % 8 == 0:
                self.fused_gather = True
                self.send_shape = (rows, row_bytes)
                self.slot_offset = offsets[1]
                self.pl_offset = offsets[2]
                self.sv_offset = offsets[3]
                self.sub_offset = offsets[4]
                self.row_bytes = row_bytes
                send = torch.zeros(self.send_shape, dtype=torch.uint8, device=device)
                received = torch.zeros((rows, row_bytes * runtime.world_size), dtype=torch.uint8, device=device)
                self.gather = PreparedAllGather(
                    send.view(torch.bfloat16),
                    received.view(torch.bfloat16),
                    runtime=runtime,
                    session=o.session,
                    coordinator=o.collectives["coordinator"],
                    name=name + ".confidence",
                ).functional(session=o.session)
            else:
                validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
                self.validation_shape = tuple(validation_input.shape)
                self.validation = PreparedAllReduce(
                    validation_input,
                    torch.empty_like(validation_input),
                    runtime=o.collectives["runtime"],
                    coordinator=o.collectives["coordinator"],
                    session=o.session,
                    name=name + ".allocation_validation",
                ).functional(session=o.session)
                self.broadcast = PreparedBroadcast(
                    (confidence,),
                    runtime=runtime,
                    session=o.session,
                    coordinator=o.collectives["coordinator"],
                    name=name + ".confidence",
                ).functional(session=o.session)
        else:
            validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
            self.validation_shape = tuple(validation_input.shape)
            self.validation = PreparedAllReduce(
                validation_input,
                torch.empty_like(validation_input),
                runtime=o.collectives["runtime"],
                coordinator=o.collectives["coordinator"],
                session=o.session,
                name=name + ".allocation_validation",
            ).functional(session=o.session)
            self.broadcast = PreparedBroadcast(
                (confidence,),
                runtime=runtime,
                session=o.session,
                coordinator=o.collectives["coordinator"],
                name=name + ".confidence",
            ).functional(session=o.session)

    def _maybe_publish_early_engram(self, proposal, admitted, row_slots, q_lengths):
        if not getattr(self, "early_engram_publish", False):
            return None
        t = self.target
        if not getattr(t, "supports_early_engram_publish", False):
            return None
        decoder = getattr(t, "decoder", None)
        table_requests = None if decoder is None else getattr(decoder, "table_requests", None)
        if table_requests is None:
            return None
        o = self.source.owner
        early_meta = pack_engram_metadata(
            row_slots,
            proposal.active,
            admitted,
            q_lengths,
            o.inputs.request_state_rows,
            proposal.before,
            proposal.candidates,
            o.inputs.live_rows,
            token_capacity=t.target_token_capacity,
            capacity=o.requests.capacity,
            fuse_decode_prologue=bool(getattr(self, "fuse_decode_prologue", False)),
        )
        if getattr(decoder, "defer_l15_engram_publish", False) and hasattr(table_requests, "publish_first_layer"):
            return table_requests.publish_first_layer(early_meta)
        return table_requests(early_meta)

    def __call__(self, *, on_tokens_ready: Callable[[torch.Tensor, torch.Tensor], None] | None = None):
        s, t = self.source, self.target
        o, batch = s.owner, s.batch
        row_slots = o.inputs.row_slot_ids[:batch]
        row_gens = o.inputs.row_generations[:batch]
        prefix_lim = self.prefix_limits[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        can_fuse_prologue = bool(
            getattr(self, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < batch <= 64
            and row_slots.is_contiguous()
            and row_gens.is_contiguous()
            and prefix_lim.is_contiguous()
            and q_lengths.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
        )
        block_b = max(16, triton.next_power_of_2(batch))
        if can_fuse_prologue:
            slots = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            submitted = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            torch.library.wrap_triton(_packed_round_prologue_kernel)[(1,)](
                row_slots,
                row_gens,
                o.inputs.live_rows,
                o.requests.generation,
                o.requests.status,
                prefix_lim,
                slots,
                submitted,
                q_lengths,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                num_warps=1,
            )
        else:
            slots = row_slots.long()
            safe = slots.clamp(0, o.requests.capacity - 1)
            finished = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (row_gens == o.requests.generation[safe])
                & (o.requests.status[safe] == 2)
            )
            submitted = (torch.arange(batch, device=slots.device) < o.inputs.live_rows) & ~finished
            q_lengths.copy_(prefix_lim)
        price_state = getattr(self, "price_state", None)
        if price_state is not None:
            started = torch.empty((1,), device=slots.device, dtype=torch.int64)
            torch.library.wrap_triton(_start_price_sample)[(1,)](started, num_warps=1)
        probabilities = torch.empty(s.probability_shape, dtype=torch.float32, device=slots.device)
        can_defer = bool(getattr(self, "_can_defer_early_prefetch", False))
        if can_defer:
            proposal = s.propose(advance_rng=False, probabilities=probabilities, defer_early_embed_prefetch=True)
        else:
            proposal = s.propose(advance_rng=False, probabilities=probabilities)
        s.commit_draft_rng(proposal=proposal)
        if getattr(self, "confidence_cutoff", 0.0):
            prefix_lim = cap_proposal_lengths(
                probabilities, proposal.drafts, proposal.valid, prefix_lim, self.confidence_cutoff,
            )
        tokens_hook = getattr(self, "on_tokens_ready", None) if on_tokens_ready is None else on_tokens_ready
        if tokens_hook is not None:
            tokens_hook(proposal.candidates, slots)
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        depth = confidence.shape[1]
        adaptive = getattr(self, "adaptive", None)
        adaptive_args = ()
        if adaptive is not None:
            # The host schedules from the head's own confidence. Only the
            # allocator and row survival estimates use the calibrated copy.
            draw_limits = t.priced_limits if batch > 1 else None
            if draw_limits is not None:
                price_limits(slots, submitted, o.requests.seed, prefix_lim, draw_limits)
            adjusted, costs = price_features(
                adaptive, proposal, probabilities, confidence, submitted, self.confidence_head.offset,
                realized=t.priced_limits is not None, draw_limits=draw_limits,
            )
            expected = torch.empty((batch,), device=slots.device, dtype=torch.float64)
            started = torch.empty((1,), device=slots.device, dtype=torch.int64)
            torch.library.wrap_triton(_start_price_sample)[(1,)](started, num_warps=1)
            adaptive_args = (adaptive[0], costs, expected)
            if getattr(self, "latency_profile", False):
                adaptive_args += (True,)
            paid_candidates = proposal.candidates.contiguous()
        cap, out_d = self.confidence_output.shape[1], self.confidence_output.shape[2]
        block_cap = triton.next_power_of_2(cap)
        prepublished_raw_history = None
        early_prefetched = bool(getattr(proposal, "early_embed_prefetched", False))

        def _publish_confidence_eager(conf):
            masked = conf.masked_fill(~submitted[:, None], 0.0)
            self.confidence_output.index_copy_(
                0,
                o.frame.to(torch.int64),
                torch.nn.functional.pad(
                    masked,
                    (0, out_d - masked.shape[1], 0, cap - batch),
                ).unsqueeze(0),
            )
            return masked

        def _run_validation(adm):
            if getattr(self, "validation", None) is None:
                return adm
            if can_fuse_prologue and self.validation_shape == (2, cap) and adm.is_contiguous():
                validation = torch.empty(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
                torch.library.wrap_triton(_build_validation_buf_kernel)[(1,)](
                    adm, validation, B=batch, CAP=cap, BLOCK_CAP=max(16, block_cap), num_warps=1
                )
            else:
                validation = torch.zeros(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
                validation[0, :batch].copy_(adm)
            agreement = self.validation(validation)
            agr_row = agreement[0, :batch]
            if can_fuse_prologue and agr_row.is_contiguous():
                new_admitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_apply_validation_agreement_kernel)[(1,)](
                    adm, submitted, agr_row, q_lengths, new_admitted, B=batch, WORLD=self.world, BLOCK_B=block_b, num_warps=1
                )
                return new_admitted
            new_adm = adm & (~submitted | (agr_row == self.world)).all()
            q_lengths.copy_(torch.where(new_adm, q_lengths, 0))
            return new_adm

        if self.fused_gather and slots.is_cuda:
            send = torch.empty(self.send_shape, dtype=torch.uint8, device=slots.device)
            torch.library.wrap_triton(_pack_confidence_and_valid_kernel)[(1,)](
                confidence,
                proposal.active,
                slots,
                prefix_lim,
                submitted,
                send,
                confidence.stride(0),
                B=batch,
                D=depth,
                SLOT_OFFSET=self.slot_offset,
                PL_OFFSET=self.pl_offset,
                SV_OFFSET=self.sv_offset,
                SUB_OFFSET=self.sub_offset,
                BLOCK_B=triton.next_power_of_2(batch),
                num_warps=4,
            )
            received = self.gather(send.view(torch.bfloat16)).view(torch.uint8)
            masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
            source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_unpack_and_publish_confidence_kernel)[(1,)](
                received,
                submitted,
                o.frame,
                masked_conf,
                source_valid,
                self.confidence_output,
                B=batch,
                D=depth,
                CAP=cap,
                OUT_D=out_d,
                SLOT_OFFSET=self.slot_offset,
                PL_OFFSET=self.pl_offset,
                SV_OFFSET=self.sv_offset,
                SUB_OFFSET=self.sub_offset,
                ROW_BYTES=self.row_bytes,
                WORLD=self.world,
                BLOCK_CAP=block_cap,
                num_warps=4,
            )
            confidence = adjusted if adaptive is not None else masked_conf
            admitted = self.allocator(
                confidence, slots, submitted, source_valid, prefix_lim, o.inputs.query_lengths[:batch], *adaptive_args
            )
            prepublished_raw_history = self._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths)
        elif self.broadcast is None:
            if slots.is_cuda and can_fuse_prologue:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=block_cap,
                    COMPUTE_VALID=True,
                    num_warps=4,
                )
                confidence = masked_conf
            else:
                source_valid = (
                    proposal.active
                    & torch.isfinite(confidence).all(1)
                    & (confidence >= 0).all(1)
                    & (confidence <= 1).all(1)
                )
                confidence = _publish_confidence_eager(confidence)
            if adaptive is not None:
                confidence = adjusted
            admitted = self.allocator(
                confidence, slots, submitted, source_valid, prefix_lim, o.inputs.query_lengths[:batch], *adaptive_args
            )
            if can_defer:
                admitted_lengths = torch.where(admitted & proposal.active, o.inputs.query_lengths[:batch], 0)
                early_prefetched = bool(
                    s.run_deferred_early_embed_prefetch(
                        proposal, confidence=confidence, query_lengths=admitted_lengths
                    )
                )
            if getattr(self, "validation", None) is not None:
                admitted = _run_validation(admitted)
                prepublished_raw_history = self._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths)
        else:
            source_valid = (
                proposal.active
                & torch.isfinite(confidence).all(1)
                & (confidence >= 0).all(1)
                & (confidence <= 1).all(1)
            )
            self.broadcast((confidence,))
            if slots.is_cuda and can_fuse_prologue:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=block_cap,
                    COMPUTE_VALID=False,
                    num_warps=4,
                )
                confidence = masked_conf
            else:
                confidence = _publish_confidence_eager(confidence)
            if adaptive is not None:
                confidence = adjusted
            admitted = self.allocator(
                confidence, slots, submitted, source_valid, prefix_lim, o.inputs.query_lengths[:batch], *adaptive_args
            )
            if can_defer:
                admitted_lengths = torch.where(admitted & proposal.active, o.inputs.query_lengths[:batch], 0)
                early_prefetched = bool(
                    s.run_deferred_early_embed_prefetch(
                        proposal, confidence=confidence, query_lengths=admitted_lengths
                    )
                )
            admitted = _run_validation(admitted)
            prepublished_raw_history = self._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths)

        pad = t.width - s.width
        extra_fields: dict = {}
        if hasattr(proposal, "confidence"):
            extra_fields["confidence"] = torch.nn.functional.pad(confidence, (0, pad)) if pad > 0 else confidence
        if hasattr(proposal, "early_embed_prefetched"):
            extra_fields["early_embed_prefetched"] = early_prefetched
        if hasattr(proposal, "norm_stats"):
            ns = proposal.norm_stats
            extra_fields["norm_stats"] = (
                None if ns is None else (torch.nn.functional.pad(ns, (0, 0, 0, pad)) if pad > 0 else ns)
            )
        if pad > 0:
            tile_masses = (
                None
                if proposal.tile_masses is None
                else torch.nn.functional.pad(proposal.tile_masses, (0, 0, 0, pad))
            )
            proposal = replace(
                proposal,
                active=proposal.active & admitted,
                candidates=torch.nn.functional.pad(proposal.candidates, (0, pad)),
                drafts=torch.nn.functional.pad(proposal.drafts, (0, pad)),
                valid=torch.nn.functional.pad(proposal.valid, (0, pad)),
                tile_masses=tile_masses,
                **extra_fields,
            )
            probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, pad))
        else:
            proposal = replace(proposal, active=proposal.active & admitted, **extra_fields)
        if prepublished_raw_history is not None:
            result = t.verify(
                admitted,
                probabilities=probabilities,
                proposal=proposal,
                prepublished_raw_history=prepublished_raw_history,
            )
        else:
            result = t.verify(admitted, probabilities=probabilities, proposal=proposal)
        if adaptive is not None:
            torch.library.wrap_triton(_finish)[(1,)](
                started, adaptive[0], adaptive[1], submitted, prefix_lim, q_lengths, result[2].emitted_count,
                paid_candidates, expected, batch, depth, adaptive[1].numel(), block_b,
                triton.next_power_of_2(batch * (depth + 1)), num_warps=4,
            )
        if price_state is not None:
            torch.library.wrap_triton(_finish_price_sample)[(1,)](
                started, price_state, submitted, prefix_lim, q_lengths, result[2].emitted_count,
                B=batch, P=t.target_token_capacity, BLOCK=block_b, num_warps=1,
            )
        return result
