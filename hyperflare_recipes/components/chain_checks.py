# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Validation, masking and acceptance kernels in Triton, with checks.

"""Validate both sides of a fixed-width FlashInfer chain before consuming them.

Each request owns K draft and K+1 target distributions. A token limit of n
uses n-1 draft columns and n target columns. A bad live column invalidates
the entire request; unused columns cannot invalidate it. Masking runs only
after every block has contributed to the decision.
"""

import torch
import triton
import triton.language as tl

from ignition.components.flashinfer_sampling import verify_chain
from ignition.components.sampling import RUNNING


@triton.jit
def _blocks(Q, P, Limits, Entries, Mass,
            K: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    index = tl.program_id(0)
    block = tl.program_id(1)
    row = index // (2 * K + 1)
    col = index % (2 * K + 1)
    limit = tl.load(Limits + row)
    used = tl.where(col < K, col + 1, col - K) < limit
    dest = index * BLOCKS + block
    if not used:
        tl.store(Entries + dest, 1)
        tl.store(Mass + dest, (block == 0).to(tl.float32))
        return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    draft = row.to(tl.int64) * K + col
    target = row.to(tl.int64) * (K + 1) + col - K
    src = tl.where(col < K, Q + draft * V, P + target * V)
    value = tl.load(src + token, mask=inside, other=0.0)
    finite_nonneg = (value == value) & (value < float("inf")) & (value >= 0.0)
    tl.store(Entries + dest, tl.min(tl.where(inside, finite_nonneg.to(tl.int32), 1), 0))
    tl.store(Mass + dest, tl.sum(tl.where(inside, value, 0.0), 0))


@triton.jit
def _prepare(Entries, Mass, Slots, Generations, Live, Limits,
             Epoch, Status, Seeds, RngEpoch, Offsets, Drafts, DraftValid, TargetValid,
             Valid, SafeIds, SeedBits, Offset, Accepted, Emitted,
             K: tl.constexpr, V: tl.constexpr, BATCH: tl.constexpr, CAPACITY: tl.constexpr,
             ROWS: tl.constexpr, BLOCKS: tl.constexpr, PARTS: tl.constexpr,
             RUNNING_STATUS: tl.constexpr, DOMAIN: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    safe = tl.maximum(0, tl.minimum(slot, CAPACITY - 1))
    generation = tl.load(Generations + row)
    live = tl.load(Live)
    limit = tl.load(Limits + row)
    # An equal slot is a duplicate only if it names the same live generation.
    peer = tl.arange(0, ROWS)
    present = (peer < BATCH) & (peer < live)
    same = (tl.load(Slots + peer, present, other=-1) == slot)
    same = same & (tl.load(Generations + peer, present, other=0) == generation)
    ok = (row < live) & (live <= BATCH) & (slot == safe)
    ok = ok & (tl.load(Epoch + safe) == generation) & (tl.load(Status + safe) == RUNNING_STATUS)
    ok = ok & (tl.sum((same & present).to(tl.int32), 0) == 1)
    ok = ok & (limit >= 1) & (limit <= K + 1)
    part = tl.arange(0, PARTS)
    for col in tl.static_range(2 * K + 1):
        base = (row * (2 * K + 1) + col) * BLOCKS + part
        entries = tl.load(Entries + base, part < BLOCKS, other=1)
        total = tl.sum(tl.load(Mass + base, part < BLOCKS, other=0.0), 0)
        mass_ok = (total == total) & (tl.abs(total) < float("inf")) & (tl.abs(total - 1.0) <= 1e-4)
        ok = ok & (tl.min(entries, 0) != 0) & mass_ok
    for col in tl.static_range(K):
        token = tl.load(Drafts + row * K + col)
        valid = tl.load(DraftValid + row * K + col) & (token >= 0) & (token < V)
        ok = ok & ((col + 1 >= limit) | valid)
    for col in tl.static_range(K + 1):
        valid = tl.load(TargetValid + row * (K + 1) + col)
        ok = ok & ((col >= limit) | valid)
    tl.store(Valid + row, ok)
    for col in tl.static_range(K):
        token = tl.load(Drafts + row * K + col)
        tl.store(SafeIds + row * K + col, tl.where(ok & (col + 1 < limit), token, 0))
    tl.store(SeedBits + row, tl.load(Seeds + safe) ^ DOMAIN)
    offset = tl.where(tl.load(RngEpoch + safe) == generation, tl.load(Offsets + safe), 0)
    tl.store(Offset + row, offset)
    tl.store(Accepted + row, 0)
    tl.store(Emitted + row, 0)


@triton.jit
def _mask(Q, P, Limits, Valid, K: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0)
    row = index // (2 * K + 1)
    col = index % (2 * K + 1)
    limit = tl.load(Limits + row)
    used = tl.where(col < K, col + 1, col - K) < limit
    if tl.load(Valid + row) & used:
        return
    token = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dummy = (token == 0).to(tl.float32)
    if col < K:
        tl.store(Q + (row.to(tl.int64) * K + col) * V + token, dummy, token < V)
    else:
        tl.store(P + (row.to(tl.int64) * (K + 1) + col - K) * V + token, dummy, token < V)


@triton.jit
def _finish(Q, P, SafeIds, Limits, Valid, Tokens, Emitted,
            Offered, Accepted, Proposed, Increment, Output, Survival,
            K: tl.constexpr, V: tl.constexpr, DRAWS: tl.constexpr):
    row = tl.program_id(0)
    ok = tl.load(Valid + row)
    offered = tl.maximum(0, tl.minimum(tl.load(Limits + row) - 1, K))
    accepted = tl.minimum(tl.load(Emitted + row), offered)
    tl.store(Offered + row, offered)
    tl.store(Accepted + row, tl.where(ok, accepted, 0))
    tl.store(Proposed + row, tl.where(ok, accepted + 1, 0))
    tl.store(Increment + row, tl.where(ok, DRAWS, 0))
    for col in tl.static_range(K + 1):
        i = row * (K + 1) + col
        tl.store(Output + i, tl.where(ok, tl.load(Tokens + i), -1))
    # A serial product preserves monotonicity at unit ratios. The commit
    # reads only the offered prefix, but all K values are observable.
    prefix = 1.0
    for col in tl.static_range(K):
        i = row * K + col
        token = tl.load(SafeIds + i)
        q = tl.load(Q + i.to(tl.int64) * V + token)
        p = tl.load(P + (i + row).to(tl.int64) * V + token)
        ratio = tl.where(q > 0.0, tl.minimum(p / q, 1.0), (p > 0.0).to(tl.float32))
        prefix = prefix * ratio
        tl.store(Survival + i, tl.where(ok, prefix, -1.0))


def check_chain(state, rng, slots, generations, live, limits, drafts, draft_valid,
                target_valid, q, p, scratch, out, draws, domain, block):
    """Consume disjoint FP32 inputs; leave the seed table and offsets untouched."""
    batch, width, vocab = p.shape
    k = width - 1
    blocks = triton.cdiv(vocab, block)
    grid = (batch * (2 * k + 1), blocks)
    entries = torch.empty(grid, dtype=torch.int32, device=p.device)
    mass = torch.empty(grid, dtype=torch.float32, device=p.device)
    ids = scratch["safe_ids"]
    accepted, emitted = scratch["independent_accepted"], scratch["emitted_drafts"]
    seeds, offsets = scratch["seed_bits"], scratch["offset"]
    if not all(t.is_contiguous() for t in (q, p, ids, accepted, emitted, seeds, offsets)):
        raise ValueError("chain verification requires contiguous probability and scratch buffers")
    # The kernels index by row or slot. A request field may be a column
    # in a wider table, and functional callers may supply sliced limits.
    limits = limits.contiguous()
    torch.library.wrap_triton(_blocks)[grid](
        q, p, limits, entries, mass, K=k, V=vocab, BLOCK=block, BLOCKS=blocks,
        enable_fp_fusion=False,
    )
    torch.library.wrap_triton(_prepare)[(batch,)](
        entries, mass, slots.contiguous(), generations.contiguous(), live, limits,
        state.generation.contiguous(), state.status.contiguous(), state.seed.contiguous().view(torch.int64),
        rng.generation.contiguous(), rng.target_offset.contiguous(),
        drafts.contiguous(), draft_valid.contiguous(), target_valid.contiguous(),
        out.valid, ids, seeds, offsets, accepted, emitted,
        K=k, V=vocab, BATCH=batch, CAPACITY=state.capacity,
        ROWS=max(16, triton.next_power_of_2(batch)), BLOCKS=blocks,
        PARTS=max(16, triton.next_power_of_2(blocks)),
        RUNNING_STATUS=RUNNING, DOMAIN=domain, enable_fp_fusion=False,
    )
    torch.library.wrap_triton(_mask)[grid](q, p, limits, out.valid, K=k, V=vocab, BLOCK=block)
    tokens, _, _ = verify_chain(q, ids, p, accepted, emitted, seed=seeds, offset=offsets)
    torch.library.wrap_triton(_finish)[(batch,)](
        q, p, ids, limits, out.valid, tokens, emitted, out.offered_drafts,
        out.accepted_drafts, out.proposed_count, out.rng_increment, out.token_ids, out.survival,
        K=k, V=vocab, DRAWS=draws, num_warps=1, enable_fp_fusion=False,
    )
