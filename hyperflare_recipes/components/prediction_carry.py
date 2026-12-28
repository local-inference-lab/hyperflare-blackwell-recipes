# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-slot top-k soft verifier prediction carry for speculative draft blocks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.disposable import storage_ranges
from ignition.preparation.persistent import persistent_zeros

from .vp_tree_verifier import DEFAULT_MASK_TOKEN_ID

DSPARK_NOISE_TOKEN_ID = DEFAULT_MASK_TOKEN_ID
DEFAULT_CARRY_TOPK = 8


@triton.jit
def _update_carry_from_topk_kernel(
    TopIds,
    TopProbs,
    CommittedCount,
    CarrySrcRows,
    VerifyTokens,
    BonusTokens,
    Starts,
    AcceptedCounts,
    RowSlotIds,
    RowGenerations,
    Active,
    CarryIds,
    CarryProbs,
    CarryValid,
    CarryGeneration,
    CarryExpectedStart,
    top_batch_stride,
    top_row_stride,
    src_row_stride,
    verify_tok_stride,
    carry_slot_stride,
    carry_pos_stride,
    CAPACITY: tl.constexpr,
    VERIFY_W: tl.constexpr,
    MAX_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MASK_ID: tl.constexpr,
    HAS_CARRY_ROWS: tl.constexpr,
    HAS_VERIFY_TOKENS: tl.constexpr,
    ALLOW_UNVERIFIED_LINEAR: tl.constexpr,
):
    """Shift verified uncommitted top-k distributions into per-slot carry storage."""
    req = tl.program_id(0).to(tl.int64)
    pos = tl.program_id(1).to(tl.int64)

    act = tl.load(Active + req) != 0
    slot = tl.load(RowSlotIds + req).to(tl.int64)
    in_bounds = act & (slot >= 0) & (slot < CAPACITY)
    if not in_bounds:
        return

    gen = tl.load(RowGenerations + req).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    km = k < TOPK
    dst_base = slot * carry_slot_stride + pos * carry_pos_stride

    if pos == 0:
        bonus = tl.load(BonusTokens + req).to(tl.int32)
        start = tl.load(Starts + req).to(tl.int64)
        acc = tl.load(AcceptedCounts + req).to(tl.int64)
        out_ids = tl.where(k == 0, bonus, tl.full((BLOCK_K,), MASK_ID, tl.int32))
        out_probs = tl.where(k == 0, 1.0, 0.0).to(tl.float16)
        tl.store(CarryIds + dst_base + k, out_ids, mask=km)
        tl.store(CarryProbs + dst_base + k, out_probs, mask=km)
        tl.store(CarryValid + slot, True)
        tl.store(CarryGeneration + slot, gen)
        tl.store(CarryExpectedStart + slot, start + acc)
        return

    bonus64 = tl.load(BonusTokens + req).to(tl.int64)
    if HAS_CARRY_ROWS:
        src_row = tl.load(CarrySrcRows + req * src_row_stride + pos).to(tl.int64)
        carried = (src_row >= 0) & (src_row < VERIFY_W)
        if HAS_VERIFY_TOKENS:
            row1_src = tl.load(CarrySrcRows + req * src_row_stride + 1).to(tl.int64)
            row1_in = (row1_src >= 0) & (row1_src < VERIFY_W)
            safe_r1 = tl.minimum(tl.maximum(row1_src, 0), VERIFY_W - 1)
            tok1 = tl.load(
                VerifyTokens + req * verify_tok_stride + safe_r1, mask=row1_in, other=-1
            ).to(tl.int64)
            carried = carried & row1_in & (tok1 == bonus64)
    else:
        nc = tl.load(CommittedCount + req).to(tl.int64)
        src_row = nc + pos - 1
        carried = (src_row >= 0) & (src_row < VERIFY_W)
        if HAS_VERIFY_TOKENS:
            row1_in = (nc >= 0) & (nc < VERIFY_W)
            safe_r1 = tl.minimum(tl.maximum(nc, 0), VERIFY_W - 1)
            tok1 = tl.load(
                VerifyTokens + req * verify_tok_stride + safe_r1, mask=row1_in, other=-1
            ).to(tl.int64)
            carried = carried & row1_in & (tok1 == bonus64)
        elif not ALLOW_UNVERIFIED_LINEAR:
            carried = tl.full((), False, tl.int1)

    safe_row = tl.minimum(tl.maximum(src_row, 0), VERIFY_W - 1)
    src_base = req * top_batch_stride + safe_row * top_row_stride
    raw_ids = tl.load(TopIds + src_base + k, mask=km & carried, other=MASK_ID).to(
        tl.int32
    )
    raw_probs = tl.load(TopProbs + src_base + k, mask=km & carried, other=0.0).to(
        tl.float32
    )

    cleaned = tl.where(km & (raw_ids != MASK_ID) & (raw_probs > 0.0), raw_probs, 0.0)
    total = tl.sum(cleaned, axis=0)
    has_mass = carried & (total > 1e-9)
    norm_probs = cleaned / tl.where(total > 1e-9, total, 1.0)

    fallback_ids = tl.full((BLOCK_K,), MASK_ID, tl.int32)
    fallback_probs = tl.where(k == 0, 1.0, 0.0)
    out_ids = tl.where(has_mass, raw_ids, fallback_ids)
    out_probs = tl.where(has_mass, norm_probs, fallback_probs).to(tl.float16)

    tl.store(CarryIds + dst_base + k, out_ids, mask=km)
    tl.store(CarryProbs + dst_base + k, out_probs, mask=km)


@triton.jit
def _blend_carry_embeddings_kernel(
    EmbedWeight,
    CarryIds,
    CarryProbs,
    CarryValid,
    CarryGeneration,
    CarryExpectedStart,
    RowSlotIds,
    RowGenerations,
    PendingTokens,
    Starts,
    Active,
    Out,
    embed_row_stride,
    carry_slot_stride,
    carry_pos_stride,
    out_row_stride,
    CAPACITY: tl.constexpr,
    VOCAB: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    MASK_ID: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    """Blend carried top-k embeddings for active draft positions, filling tails with noise tokens."""
    row_id = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    req = row_id // BLOCK_LEN
    pos = row_id - req * BLOCK_LEN

    h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h < HIDDEN
    out_ptr = Out + row_id * out_row_stride + h

    act = tl.load(Active + req) != 0
    if not act:
        tl.store(out_ptr, tl.zeros((BLOCK_H,), dtype=Out.dtype.element_ty), mask=hm)
        return

    if pos == 0:
        tok = tl.load(PendingTokens + req).to(tl.int64)
        safe_tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
        val = tl.load(EmbedWeight + safe_tok * embed_row_stride + h, mask=hm, other=0.0)
        tl.store(out_ptr, val.to(Out.dtype.element_ty), mask=hm)
        return

    slot = tl.load(RowSlotIds + req).to(tl.int64)
    slot_ok = (slot >= 0) & (slot < CAPACITY)
    safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    valid = slot_ok & (tl.load(CarryValid + safe_slot) != 0)
    gen = tl.load(RowGenerations + req).to(tl.int64)
    cgen = tl.load(CarryGeneration + safe_slot).to(tl.int64)
    start = tl.load(Starts + req).to(tl.int64)
    cstart = tl.load(CarryExpectedStart + safe_slot).to(tl.int64)
    pend = tl.load(PendingTokens + req).to(tl.int64)
    cpend = tl.load(CarryIds + safe_slot * carry_slot_stride).to(tl.int64)
    use_carry = valid & (cgen == gen) & (cstart == start) & (cpend == pend)

    if not use_carry:
        safe_mask = tl.minimum(tl.maximum(tl.full((), MASK_ID, tl.int64), 0), VOCAB - 1)
        val = tl.load(
            EmbedWeight + safe_mask * embed_row_stride + h, mask=hm, other=0.0
        )
        tl.store(out_ptr, val.to(Out.dtype.element_ty), mask=hm)
        return

    src_base = safe_slot * carry_slot_stride + pos * carry_pos_stride
    if ACCUMULATE_FP32:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_H,), dtype=Out.dtype.element_ty)
    total_p = tl.full((), 0.0, tl.float32)
    for k_i in tl.range(0, TOPK, num_stages=1):
        p_k = tl.load(CarryProbs + src_base + k_i).to(tl.float32)
        if p_k > 0.0:
            tok_k = tl.load(CarryIds + src_base + k_i).to(tl.int64)
            safe_k = tl.minimum(tl.maximum(tok_k, 0), VOCAB - 1)
            emb_raw = tl.load(
                EmbedWeight + safe_k * embed_row_stride + h, mask=hm, other=0.0
            )
            if ACCUMULATE_FP32:
                acc += emb_raw.to(tl.float32) * p_k
            else:
                acc += emb_raw.to(Out.dtype.element_ty) * p_k.to(Out.dtype.element_ty)
            total_p += p_k
    if total_p <= 0.0:
        safe_mask = tl.minimum(tl.maximum(tl.full((), MASK_ID, tl.int64), 0), VOCAB - 1)
        val = tl.load(
            EmbedWeight + safe_mask * embed_row_stride + h, mask=hm, other=0.0
        )
        tl.store(out_ptr, val.to(Out.dtype.element_ty), mask=hm)
    else:
        tl.store(out_ptr, acc.to(Out.dtype.element_ty), mask=hm)


@triton.jit
def _invalidate_carry_slots_kernel(
    RowSlotIds,
    Active,
    CarryValid,
    CarryExpectedStart,
    CAPACITY: tl.constexpr,
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    act = tl.load(Active + row, mask=in_b, other=0) != 0
    slot = tl.load(RowSlotIds + row, mask=in_b, other=-1).to(tl.int64)
    ok = in_b & act & (slot >= 0) & (slot < CAPACITY)
    tl.store(CarryValid + slot, False, mask=ok)
    tl.store(CarryExpectedStart + slot, tl.zeros((BLOCK_B,), dtype=tl.int64), mask=ok)


def _filter_mask_from_sorted_topk(
    vals: torch.Tensor,
    ids: torch.Tensor,
    *,
    k: int,
    mask_i: int,
    has_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop at most one ``mask_i`` entry from sorted top-(k+1) or top-k tensors without cloning [B, W, V]."""
    if not has_mask:
        return vals[..., :k], ids[..., :k]
    if vals.shape[-1] == k:
        neg_inf = torch.full(
            (*vals.shape[:-1], 1),
            -float("inf"),
            dtype=vals.dtype,
            device=vals.device,
        )
        mask_fill = torch.full(
            (*ids.shape[:-1], 1),
            mask_i,
            dtype=ids.dtype,
            device=ids.device,
        )
        vals = torch.cat([vals, neg_inf], dim=-1)
        ids = torch.cat([ids, mask_fill], dim=-1)
    shift = (ids[..., :k] == mask_i).cumsum(dim=-1) > 0
    out_vals = torch.where(shift, vals[..., 1 : k + 1], vals[..., :k])
    out_ids = torch.where(shift, ids[..., 1 : k + 1], ids[..., :k])
    return out_vals, out_ids


def extract_topk_carry_from_logits(
    verify_logits: torch.Tensor,
    *,
    topk: int = DEFAULT_CARRY_TOPK,
    temperature: float | torch.Tensor = 1.0,
    mask_id: int = DEFAULT_MASK_TOKEN_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized top-k verifier token IDs and probabilities without materializing full softmax.

    Accepts either a scalar float or a per-request 1D ``[B]`` (or 0D scalar) tensor for
    ``temperature``. Rows with ``temperature <= 0.0`` produce a greedy one-hot carry distribution
    over the highest-logit non-mask token (or zero probability mass if every non-mask logit is
    non-finite), without host synchronization on tensor inputs.
    """
    if verify_logits.ndim != 3:
        raise ValueError(
            f"verify_logits must have shape [B, W, V], got {tuple(verify_logits.shape)}"
        )
    batch = int(verify_logits.shape[0])
    k = int(topk)
    vocab = int(verify_logits.shape[-1])
    if k < 1 or k > vocab:
        raise ValueError(f"topk must be in [1, {vocab}], got {topk!r}")
    mask_i = int(mask_id)
    has_mask = 0 <= mask_i < vocab
    k_fetch = min(k + (1 if has_mask else 0), vocab)

    if isinstance(temperature, torch.Tensor):
        if temperature.ndim == 0:
            temp_b = temperature.to(
                device=verify_logits.device, dtype=torch.float32
            ).reshape(1, 1, 1)
        elif temperature.ndim == 1 and int(temperature.shape[0]) == batch:
            temp_b = temperature.to(
                device=verify_logits.device, dtype=torch.float32
            ).reshape(batch, 1, 1)
        else:
            raise ValueError(
                f"tensor temperature must be 0D or 1D [{batch}], got {tuple(temperature.shape)}"
            )
        logits_f = verify_logits.float()
        is_greedy = temp_b <= 0.0
        safe_temp = torch.where(is_greedy, torch.ones_like(temp_b), temp_b)
        scaled = logits_f / safe_temp
        lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
        # On greedy rows safe_temp == 1.0, so scaled == logits_f bit-for-bit; fetch
        # top-(k+1) once and drop mask_i on the small slice instead of cloning [B, W, V].
        vals, ids = torch.topk(scaled, k=k_fetch, dim=-1)
        soft_vals = vals[..., :k]
        soft_ids = ids[..., :k]
        soft_probs = torch.exp(soft_vals - lse)
        soft_probs = torch.where(
            soft_ids != mask_i, soft_probs, torch.zeros_like(soft_probs)
        )
        denom = soft_probs.sum(dim=-1, keepdim=True)
        has_mass = denom > 1e-9
        soft_probs = torch.where(
            has_mass, soft_probs / denom.clamp_min(1e-9), torch.zeros_like(soft_probs)
        )

        greedy_vals, greedy_ids = _filter_mask_from_sorted_topk(
            vals, ids, k=k, mask_i=mask_i, has_mask=has_mask
        )
        has_valid = torch.isfinite(greedy_vals[..., 0]) & (greedy_ids[..., 0] != mask_i)
        k_zero = torch.arange(k, device=logits_f.device) == 0
        greedy_probs = torch.where(
            k_zero & has_valid.unsqueeze(-1),
            torch.ones_like(greedy_vals, dtype=torch.float32),
            torch.zeros_like(greedy_vals, dtype=torch.float32),
        )

        top_ids = torch.where(is_greedy, greedy_ids, soft_ids)
        top_probs = torch.where(is_greedy, greedy_probs, soft_probs)
        return top_ids.to(torch.int32).contiguous(), top_probs.to(
            torch.float32
        ).contiguous()

    temp = float(temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature!r}")
    if temp == 0.0:
        logits_f = verify_logits.float()
        vals, ids = torch.topk(logits_f, k=k_fetch, dim=-1)
        top_vals, top_ids = _filter_mask_from_sorted_topk(
            vals, ids, k=k, mask_i=mask_i, has_mask=has_mask
        )
        top_probs = torch.zeros_like(top_vals, dtype=torch.float32)
        has_valid = torch.isfinite(top_vals[..., 0]) & (top_ids[..., 0] != mask_i)
        top_probs[..., 0] = torch.where(
            has_valid,
            torch.ones_like(top_probs[..., 0]),
            torch.zeros_like(top_probs[..., 0]),
        )
        return top_ids.to(torch.int32).contiguous(), top_probs.to(
            torch.float32
        ).contiguous()
    scaled = verify_logits.float() if temp == 1.0 else (verify_logits.float() / temp)
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
    top_vals, top_ids = torch.topk(scaled, k=k, dim=-1)
    top_probs = torch.exp(top_vals - lse)
    top_probs = torch.where(top_ids != mask_i, top_probs, torch.zeros_like(top_probs))
    denom = top_probs.sum(dim=-1, keepdim=True)
    has_mass = denom > 1e-9
    top_probs = torch.where(
        has_mass, top_probs / denom.clamp_min(1e-9), torch.zeros_like(top_probs)
    )
    return top_ids.to(torch.int32).contiguous(), top_probs.to(
        torch.float32
    ).contiguous()


@dataclass(frozen=True)
class PredictionCarryState:
    """Persistent per-slot top-k soft verifier prediction carry buffers.

    Storage footprint for 64 slots, block width 16, top-8 carry:
    ``ids`` int32 ``[64, 16, 8]`` (32 KiB) + ``probs`` float16 ``[64, 16, 8]`` (16 KiB)
    + ``valid`` bool ``[64]`` + ``generation`` int64 ``[64]`` + ``expected_start`` int64 ``[64]``
    (50,240 bytes < 50 KiB total).
    """

    ids: torch.Tensor
    probs: torch.Tensor
    valid: torch.Tensor
    generation: torch.Tensor
    expected_start: torch.Tensor
    mask_id: int = DEFAULT_MASK_TOKEN_ID

    @classmethod
    def allocate(
        cls,
        slots: int,
        max_block: int,
        device: torch.device | str,
        *,
        topk: int = DEFAULT_CARRY_TOPK,
        mask_id: int = DEFAULT_MASK_TOKEN_ID,
    ) -> "PredictionCarryState":
        if type(slots) is not int or slots < 1:
            raise ValueError(f"slots must be a positive integer, got {slots!r}")
        if type(max_block) is not int or max_block < 1:
            raise ValueError(f"max_block must be a positive integer, got {max_block!r}")
        if type(topk) is not int or not 1 <= topk <= 32:
            raise ValueError(f"topk must be an integer in [1, 32], got {topk!r}")
        dev = torch.device(device)
        ids = persistent_zeros((slots, max_block, topk), torch.int32, dev)
        ids.fill_(int(mask_id))
        probs = persistent_zeros((slots, max_block, topk), torch.float16, dev)
        probs[..., 0].fill_(1.0)
        valid = persistent_zeros((slots,), torch.bool, dev)
        generation = persistent_zeros((slots,), torch.int64, dev)
        expected_start = persistent_zeros((slots,), torch.int64, dev)
        return cls(
            ids=ids,
            probs=probs,
            valid=valid,
            generation=generation,
            expected_start=expected_start,
            mask_id=int(mask_id),
        )

    @property
    def capacity(self) -> int:
        return int(self.ids.shape[0])

    @property
    def max_block(self) -> int:
        return int(self.ids.shape[1])

    @property
    def topk(self) -> int:
        return int(self.ids.shape[2])

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes
            for t in (
                self.ids,
                self.probs,
                self.valid,
                self.generation,
                self.expected_start,
            )
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "prediction_carry_ids": self.ids,
            "prediction_carry_probs": self.probs,
            "prediction_carry_valid": self.valid,
            "prediction_carry_generation": self.generation,
            "prediction_carry_expected_start": self.expected_start,
        }

    def zero_ranges(self):
        return storage_ranges([self.buffers()])

    def reset(self) -> None:
        self.ids.fill_(self.mask_id)
        self.probs.zero_()
        self.probs[..., 0].fill_(1.0)
        self.valid.zero_()
        self.generation.zero_()
        self.expected_start.zero_()

    def invalidate(self, row_slot_ids: torch.Tensor, active: torch.Tensor) -> None:
        batch = int(row_slot_ids.shape[0])
        if self.valid.is_cuda and row_slot_ids.is_cuda:
            torch.library.wrap_triton(_invalidate_carry_slots_kernel)[(1,)](
                row_slot_ids.contiguous(),
                active.contiguous(),
                self.valid,
                self.expected_start,
                CAPACITY=self.capacity,
                B=batch,
                BLOCK_B=max(16, triton.next_power_of_2(batch)),
                num_warps=1,
            )
            return
        safe = row_slot_ids.long().clamp(0, self.capacity - 1)
        ok = active.bool() & (row_slot_ids >= 0) & (row_slot_ids < self.capacity)
        self.valid.scatter_(
            0, safe, torch.where(ok, torch.zeros_like(ok), self.valid[safe])
        )
        self.expected_start.scatter_(
            0,
            safe,
            torch.where(
                ok,
                torch.zeros_like(self.expected_start[safe]),
                self.expected_start[safe],
            ),
        )

    def update(
        self,
        top_ids: torch.Tensor,
        top_probs: torch.Tensor,
        bonus_tokens: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        active: torch.Tensor,
        *,
        starts: torch.Tensor,
        accepted_counts: torch.Tensor | None = None,
        committed_count: torch.Tensor | None = None,
        carry_src_rows: torch.Tensor | None = None,
        verify_tokens: torch.Tensor | None = None,
        allow_unverified_linear_shift: bool = False,
    ) -> None:
        """Update per-slot carry distributions from verifier top-k outputs (CUDA-graph safe).

        Records ``expected_start[slot] = starts[req] + accepted_counts[req]`` alongside the
        expected next pending token in ``ids[slot, 0, 0]`` so intervening non-tree steps or
        restores that change ``starts`` or ``pending_tokens`` invalidate carry automatically.
        When ``verify_tokens`` (shape ``[B, W]``) is supplied, row 1 (and all subsequent carry
        positions) are gated on ``verify_tokens[b, row1_src] == bonus_tokens[b]`` so verifier
        logits conditioned on a rejected token can never be spliced into the next draft block.
        In linear ``committed_count`` mode without ``verify_tokens``, row ``nc`` is rejected in
        speculative verification and therefore defaults to noise fallback unless
        ``allow_unverified_linear_shift=True``.
        """
        if top_ids.ndim != 3 or top_probs.shape != top_ids.shape:
            raise ValueError("top_ids and top_probs must have matching shape [B, W, K]")
        batch, verify_w, topk = (int(x) for x in top_ids.shape)
        if topk != self.topk:
            raise ValueError(f"top_ids K={topk} does not match carry topk={self.topk}")
        if starts.ndim != 1 or int(starts.shape[0]) != batch:
            raise ValueError(
                f"starts must have shape ({batch},), got {tuple(starts.shape)}"
            )
        if (committed_count is None) == (carry_src_rows is None):
            raise ValueError("provide exactly one of committed_count or carry_src_rows")
        has_rows = carry_src_rows is not None
        if has_rows:
            if carry_src_rows.shape != (batch, self.max_block):
                raise ValueError(
                    f"carry_src_rows must have shape {(batch, self.max_block)}, got {tuple(carry_src_rows.shape)}"
                )
            if accepted_counts is None:
                raise ValueError(
                    "accepted_counts is required when carry_src_rows is provided"
                )
            if accepted_counts.ndim != 1 or int(accepted_counts.shape[0]) != batch:
                raise ValueError(
                    f"accepted_counts must have shape ({batch},), got {tuple(accepted_counts.shape)}"
                )
            src_rows_t = carry_src_rows.contiguous()
            committed_t = row_slot_ids.contiguous()
            accepted_t = accepted_counts.contiguous()
            src_row_stride = src_rows_t.stride(0)
        else:
            assert committed_count is not None
            committed_t = committed_count.contiguous()
            acc_src = committed_count if accepted_counts is None else accepted_counts
            if acc_src.ndim != 1 or int(acc_src.shape[0]) != batch:
                raise ValueError(
                    f"accepted_counts must have shape ({batch},), got {tuple(acc_src.shape)}"
                )
            accepted_t = acc_src.contiguous()
            src_rows_t = row_slot_ids.contiguous()
            src_row_stride = 1
        has_verify_tokens = verify_tokens is not None
        if has_verify_tokens:
            if tuple(verify_tokens.shape) != (batch, verify_w):
                raise ValueError(
                    f"verify_tokens must have shape {(batch, verify_w)}, got {tuple(verify_tokens.shape)}"
                )
            verify_tok_t = verify_tokens.to(torch.int64).contiguous()
            verify_tok_stride = verify_tok_t.stride(0)
        else:
            verify_tok_t = bonus_tokens.to(torch.int64).contiguous()
            verify_tok_stride = 1

        if self.ids.is_cuda and top_ids.is_cuda:
            top_ids_c = top_ids.contiguous()
            top_probs_c = top_probs.contiguous()
            torch.library.wrap_triton(_update_carry_from_topk_kernel)[
                (batch, self.max_block)
            ](
                top_ids_c,
                top_probs_c,
                committed_t,
                src_rows_t,
                verify_tok_t,
                bonus_tokens.contiguous(),
                starts.contiguous(),
                accepted_t,
                row_slot_ids.contiguous(),
                row_generations.contiguous(),
                active.contiguous(),
                self.ids,
                self.probs,
                self.valid,
                self.generation,
                self.expected_start,
                top_ids_c.stride(0),
                top_ids_c.stride(1),
                src_row_stride,
                verify_tok_stride,
                self.ids.stride(0),
                self.ids.stride(1),
                CAPACITY=self.capacity,
                VERIFY_W=verify_w,
                MAX_BLOCK=self.max_block,
                TOPK=self.topk,
                BLOCK_K=max(16, triton.next_power_of_2(self.topk)),
                MASK_ID=self.mask_id,
                HAS_CARRY_ROWS=has_rows,
                HAS_VERIFY_TOKENS=has_verify_tokens,
                ALLOW_UNVERIFIED_LINEAR=bool(allow_unverified_linear_shift),
                num_warps=1,
            )
            return

        self._update_torch(
            top_ids,
            top_probs,
            bonus_tokens,
            row_slot_ids,
            row_generations,
            active,
            starts=starts,
            accepted_counts=accepted_t,
            committed_count=committed_count,
            carry_src_rows=carry_src_rows,
            verify_tokens=verify_tokens,
            allow_unverified_linear_shift=allow_unverified_linear_shift,
        )

    def _update_torch(
        self,
        top_ids: torch.Tensor,
        top_probs: torch.Tensor,
        bonus_tokens: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        active: torch.Tensor,
        *,
        starts: torch.Tensor,
        accepted_counts: torch.Tensor,
        committed_count: torch.Tensor | None,
        carry_src_rows: torch.Tensor | None,
        verify_tokens: torch.Tensor | None = None,
        allow_unverified_linear_shift: bool = False,
    ) -> None:
        batch, verify_w, topk = top_ids.shape
        device = self.ids.device
        pos = torch.arange(self.max_block, device=device, dtype=torch.int64)[None, :]
        bonus64 = bonus_tokens.to(torch.int64)
        if carry_src_rows is not None:
            src_row = carry_src_rows.to(torch.int64)
            carried = (pos >= 1) & (src_row >= 0) & (src_row < verify_w)
            if verify_tokens is not None and self.max_block > 1:
                row1_src = src_row[:, 1]
                row1_in = (row1_src >= 0) & (row1_src < verify_w)
                tok1 = (
                    verify_tokens.to(torch.int64)
                    .gather(1, row1_src.clamp(0, verify_w - 1)[:, None])
                    .squeeze(1)
                )
                carried = carried & (row1_in & (tok1 == bonus64))[:, None]
        else:
            nc = committed_count.to(torch.int64)
            src_row = nc[:, None] + pos - 1
            carried = (pos >= 1) & (src_row >= 0) & (src_row < verify_w)
            if verify_tokens is not None:
                row1_in = (nc >= 0) & (nc < verify_w)
                tok1 = (
                    verify_tokens.to(torch.int64)
                    .gather(1, nc.clamp(0, verify_w - 1)[:, None])
                    .squeeze(1)
                )
                carried = carried & (row1_in & (tok1 == bonus64))[:, None]
            elif not allow_unverified_linear_shift:
                carried = torch.zeros_like(carried)
        safe_row = (
            src_row.clamp(0, verify_w - 1)
            .unsqueeze(-1)
            .expand(batch, self.max_block, topk)
        )
        g_ids = top_ids.to(torch.int32).gather(1, safe_row)
        g_probs = top_probs.to(torch.float32).gather(1, safe_row)
        cleaned = torch.where(
            (g_ids != self.mask_id) & (g_probs > 0.0),
            g_probs,
            torch.zeros_like(g_probs),
        )
        denom = cleaned.sum(dim=-1, keepdim=True)
        has_mass = carried.unsqueeze(-1) & (denom > 1e-9)
        norm_p = cleaned / denom.clamp_min(1e-9)

        k_idx = torch.arange(topk, device=device)[None, None, :]
        fb_ids = torch.full_like(g_ids, self.mask_id)
        fb_probs = torch.where(k_idx == 0, 1.0, 0.0).expand_as(g_probs)
        new_ids = torch.where(has_mass, g_ids, fb_ids)
        new_probs = torch.where(has_mass, norm_p, fb_probs)

        new_ids[:, 0, :] = self.mask_id
        new_ids[:, 0, 0] = bonus_tokens.to(torch.int32)
        new_probs[:, 0, :] = 0.0
        new_probs[:, 0, 0] = 1.0

        for b in range(batch):
            if not bool(active[b].item()):
                continue
            slot = int(row_slot_ids[b].item())
            if 0 <= slot < self.capacity:
                self.ids[slot].copy_(new_ids[b])
                self.probs[slot].copy_(new_probs[b].to(torch.float16))
                self.valid[slot] = True
                self.generation[slot] = row_generations[b].to(torch.int64)
                self.expected_start[slot] = starts[b].to(torch.int64) + accepted_counts[
                    b
                ].to(torch.int64)

    def update_from_logits(
        self,
        verify_logits: torch.Tensor,
        bonus_tokens: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        active: torch.Tensor,
        *,
        starts: torch.Tensor,
        accepted_counts: torch.Tensor | None = None,
        committed_count: torch.Tensor | None = None,
        carry_src_rows: torch.Tensor | None = None,
        verify_tokens: torch.Tensor | None = None,
        allow_unverified_linear_shift: bool = False,
        temperature: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_ids, top_probs = extract_topk_carry_from_logits(
            verify_logits,
            topk=self.topk,
            temperature=temperature,
            mask_id=self.mask_id,
        )
        self.update(
            top_ids,
            top_probs,
            bonus_tokens,
            row_slot_ids,
            row_generations,
            active,
            starts=starts,
            accepted_counts=accepted_counts,
            committed_count=committed_count,
            carry_src_rows=carry_src_rows,
            verify_tokens=verify_tokens,
            allow_unverified_linear_shift=allow_unverified_linear_shift,
        )
        return top_ids, top_probs

    def blend_embeddings(
        self,
        embed_weight: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        active: torch.Tensor,
        *,
        starts: torch.Tensor,
        block_size: int,
        accumulate_fp32: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Blend per-slot top-k carry distributions into draft input embeddings ``[B * block_size, H]``."""
        if embed_weight.ndim != 2:
            raise ValueError(
                f"embed_weight must be [V, H], got {tuple(embed_weight.shape)}"
            )
        if type(block_size) is not int or not 1 <= block_size <= self.max_block:
            raise ValueError(
                f"block_size must be in [1, {self.max_block}], got {block_size!r}"
            )
        batch = int(row_slot_ids.shape[0])
        if starts.ndim != 1 or int(starts.shape[0]) != batch:
            raise ValueError(
                f"starts must have shape ({batch},), got {tuple(starts.shape)}"
            )
        vocab, hidden = int(embed_weight.shape[0]), int(embed_weight.shape[1])
        total_rows = batch * block_size
        if out is None:
            out = torch.empty(
                (total_rows, hidden),
                dtype=embed_weight.dtype,
                device=embed_weight.device,
            )
        elif (
            tuple(out.shape) != (total_rows, hidden) or out.dtype != embed_weight.dtype
        ):
            raise ValueError("blend_embeddings out buffer shape/dtype mismatch")

        if embed_weight.is_cuda and self.ids.is_cuda:
            block_h = 256
            grid = (total_rows, triton.cdiv(hidden, block_h))
            torch.library.wrap_triton(_blend_carry_embeddings_kernel)[grid](
                embed_weight,
                self.ids,
                self.probs,
                self.valid,
                self.generation,
                self.expected_start,
                row_slot_ids.contiguous(),
                row_generations.contiguous(),
                pending_tokens.contiguous(),
                starts.contiguous(),
                active.contiguous(),
                out,
                embed_weight.stride(0),
                self.ids.stride(0),
                self.ids.stride(1),
                out.stride(0),
                CAPACITY=self.capacity,
                VOCAB=vocab,
                HIDDEN=hidden,
                BLOCK_LEN=block_size,
                TOPK=self.topk,
                MASK_ID=self.mask_id,
                BLOCK_H=block_h,
                ACCUMULATE_FP32=bool(accumulate_fp32),
                num_warps=4,
            )
            return out

        return self._blend_torch(
            embed_weight,
            row_slot_ids,
            row_generations,
            pending_tokens,
            active,
            starts=starts,
            block_size=block_size,
            accumulate_fp32=accumulate_fp32,
            out=out,
        )

    def _blend_torch(
        self,
        embed_weight: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        pending_tokens: torch.Tensor,
        active: torch.Tensor,
        *,
        starts: torch.Tensor,
        block_size: int,
        accumulate_fp32: bool,
        out: torch.Tensor,
    ) -> torch.Tensor:
        batch = int(row_slot_ids.shape[0])
        vocab, hidden = embed_weight.shape
        device = embed_weight.device
        safe_slot = row_slot_ids.long().clamp(0, self.capacity - 1)
        slot_ok = (row_slot_ids >= 0) & (row_slot_ids < self.capacity)
        use_carry = (
            active.bool()
            & slot_ok
            & self.valid[safe_slot]
            & (self.generation[safe_slot] == row_generations.to(torch.int64))
            & (self.expected_start[safe_slot] == starts.to(torch.int64))
            & (
                self.ids[safe_slot, 0, 0].to(torch.int64)
                == pending_tokens.to(torch.int64)
            )
        )
        c_ids = self.ids[safe_slot, :block_size].long().clamp(0, vocab - 1)
        c_probs = self.probs[safe_slot, :block_size]
        emb_k = F.embedding(c_ids, embed_weight)
        if accumulate_fp32:
            blended = (
                (emb_k.float() * c_probs.float().unsqueeze(-1))
                .sum(dim=-2)
                .to(embed_weight.dtype)
            )
        else:
            blended = (emb_k * c_probs.to(embed_weight.dtype).unsqueeze(-1)).sum(dim=-2)

        mask_tok = torch.full(
            (batch, block_size),
            min(max(self.mask_id, 0), vocab - 1),
            dtype=torch.long,
            device=device,
        )
        fallback = F.embedding(mask_tok, embed_weight)
        has_mass = c_probs.float().sum(dim=-1) > 0.0
        result = torch.where(
            (use_carry[:, None] & has_mass).unsqueeze(-1), blended, fallback
        )
        root_emb = F.embedding(pending_tokens.long().clamp(0, vocab - 1), embed_weight)
        result[:, 0] = root_emb
        result = torch.where(
            active.bool()[:, None, None], result, torch.zeros_like(result)
        )
        out.copy_(result.reshape(batch * block_size, hidden))
        return out


__all__ = [
    "DEFAULT_CARRY_TOPK",
    "DEFAULT_MASK_TOKEN_ID",
    "DSPARK_NOISE_TOKEN_ID",
    "PredictionCarryState",
    "extract_topk_carry_from_logits",
]
