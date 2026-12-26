# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Online verification cost for serialized TP1 DSpark rounds.

A verifier that tests the last inspected draw may charge
its learned cost directly. Other rounds use the proposal mean, since the
decision to test a draft must precede any inspection of its value.
"""

import torch
import triton
import triton.language as tl

from .draft_row_pricing import _now_ns
from .speculation import DRAFT_RNG_DOMAIN, TARGET_RNG_DOMAIN


# The request key stays unchanged. Adaptive pricing retains information about
# prior samples, so two generations using that key need disjoint speculative
# draws even after slot reuse, a cache hit or preemption. Bucket collisions
# spend an extra range without sharing a draw. Range zero remains available
# to ordinary sampling, even for keys separated by the target domain mask.
STREAM_BUCKETS = 1 << 16
STREAM_SPAN = 1 << 25
STREAM_LIMIT = (1 << 36) - 1


@triton.jit
def _admit_streams(Totals, Slots, Epochs, Seeds, Counts, DraftEpoch, DraftOffset,
                   TargetEpoch, TargetOffset, N: tl.constexpr, SPAN: tl.constexpr, LIMIT: tl.constexpr, WORLD: tl.constexpr):
    # Every rank receives the same admission records and validation sums.
    # Count peers in logical admission order before committing any changes.
    row = tl.arange(0, N)
    active = (tl.load(Totals + row) == 0.) & (tl.load(Totals + N + row) == WORLD)
    key = tl.load(Seeds + row, active, other=0).to(tl.uint64)
    folded = key ^ (key >> 32)
    bucket = ((folded ^ (folded >> 16)) & 65535).to(tl.int32)
    before = tl.load(Counts + bucket, active, other=0)
    peers = active[:, None] & active[None, :] & (bucket[:, None] == bucket[None, :])
    rank = tl.sum((peers & (row[:, None] >= row[None, :])).to(tl.int32), 1)
    last = active & (rank == tl.sum(peers.to(tl.int32), 1))
    ordinal = before + rank
    # Every reader in this admission must see the same initial count.
    tl.debug_barrier()
    tl.store(Counts + bucket, tl.minimum(ordinal, LIMIT), last)
    overflow = active & (ordinal > LIMIT)
    tl.store(Totals + row, 1., overflow)
    live = active & ~overflow
    slot = tl.load(Slots + row, live, other=0)
    epoch = tl.load(Epochs + row, live, other=0)
    start = tl.where(live, ordinal, 0) * SPAN
    tl.store(DraftEpoch + slot, epoch, live)
    # Scalar fallback draws and target tests can have matching keys for
    # different request seeds. Keep their block indices disjoint as well.
    tl.store(DraftOffset + slot, start + (1 << 61), live)
    tl.store(TargetEpoch + slot, epoch, live)
    tl.store(TargetOffset + slot, start, live)


class AdaptiveStreams:
    """Assign fresh speculative offsets on serialized admissions and restores.

    Each successful round emits at least one token. Its proposal walk
    reserves at most 4 * 7 offsets and verification reserves at most 8 blocks.
    Even the last block times four fits a signed FlashInfer scalar offset.
    """

    def __init__(self, admission, speculation, counts, *, context, drafts):
        self.world = speculation.weights.shard.world_size
        if (self.world not in (1, 2) or not 1 <= drafts <= 7
                or not 0 < context <= 1 << 20 or counts.shape != (STREAM_BUCKETS,)
                or counts.dtype != torch.int64 or not counts.is_contiguous()):
            raise ValueError("speculative streams require TP1 or TP2 64-bit draft sampling within the context bound")
        self.args = (admission.admission_slots, admission.admission_generations, admission.admission_seed_bits,
                     counts, speculation.generation, speculation.offset,
                     speculation.rng.generation, speculation.rng.target_offset)
        self.slots = speculation.requests.capacity

    def __call__(self, totals):
        torch.library.wrap_triton(_admit_streams)[(1,)](
            totals, *self.args, self.slots, STREAM_SPAN, STREAM_LIMIT, self.world, num_warps=1)


@triton.jit
def _price_limits(Slots, Submitted, Seeds, Cap, Out, B: tl.constexpr, N: tl.constexpr,
                  CAPACITY: tl.constexpr, PAIR_XOR: tl.constexpr):
    # Shared seeds with different counter offsets can still alias in later
    # steps. Reject reused keys without making assumptions about offsets.
    i = tl.arange(0, N)
    live = tl.load(Submitted + i, i < B, other=False)
    slot = tl.load(Slots + i, live, other=-1)
    valid = live & (slot >= 0) & (slot < CAPACITY)
    key = tl.load(Seeds + slot, valid, other=0).to(tl.int64)
    xor = key[:, None] ^ key[None, :]
    pair = valid[:, None] & valid[None, :] & (i[:, None] < i[None, :])
    clash = pair & ((xor == 0) | (xor == PAIR_XOR))
    invalid = tl.sum((live & ~valid).to(tl.int32), 0)
    shared = (tl.sum(tl.sum(clash.to(tl.int32), 1), 0) + invalid) > 0
    limit = tl.load(Cap + i, valid, other=0)
    # Negative original caps request the proposal mean and ordinary
    # verification throughout the cohort. Zero belongs to inactive lanes.
    tl.store(Out + i, tl.where(shared, -limit, limit), i < B)


def price_limits(slots, submitted, seeds, cap, out):
    b = submitted.numel()
    if (not 1 < b <= 8 or seeds.ndim != 1 or not seeds.is_contiguous()
            or seeds.dtype not in (torch.int64, torch.uint64) or seeds.device != cap.device):
        raise ValueError("multi-request pricing requires per-request 64-bit seeds")
    torch.library.wrap_triton(_price_limits)[(1,)](
        slots, submitted, seeds, cap, out, b, triton.next_power_of_2(b), seeds.numel(),
        DRAFT_RNG_DOMAIN ^ TARGET_RNG_DOMAIN, num_warps=1)


@triton.jit
def _law(Scores, Norm, pos, token, mask, V: tl.constexpr):
    score = tl.load(Scores + pos * V + token, mask, other=0.)
    if Norm is not None:
        # Deferred TP1 normalization: same score origin, denominator and
        # greedy sentinel as the vocabulary-parallel verifier.
        origin = tl.load(Norm + pos * 4)
        total = tl.load(Norm + pos * 4 + 1)
        winner = tl.load(Norm + pos * 4 + 3)
        prob = tl.math.div_rn(tl.exp(score - origin), tl.maximum(total, 1.e-30))
        score = tl.where(winner >= 0., (token == winner.to(tl.int32)).to(tl.float32), prob)
    return tl.where(mask & (score >= 0.) & (score <= 1.), score, 0.)


@triton.jit
def _moments(Scores, Norm, Prices, Partial, V: tl.constexpr, TILE: tl.constexpr):
    pos, part = tl.program_id(0), tl.program_id(1)
    token = part * TILE + tl.arange(0, TILE)
    p = _law(Scores, Norm, pos, token, token < V, V)
    delta = tl.load(Prices + token, token < V, other=0.) if Prices is not None else 0.
    dst = Partial + (pos * tl.num_programs(1) + part) * 3
    tl.store(dst, tl.sum(p * delta, 0))
    tl.store(dst + 1, tl.max(p, 0))
    tl.store(dst + 2, -tl.sum(p * tl.log(tl.maximum(p, 1.e-30)), 0))


@triton.jit
def _logit(p):
    x = tl.minimum(tl.maximum(p, .001), .999)
    return tl.log(x / (1. - x))


@triton.jit
def _features(Scores, Norm, Drafts, Hidden, Coeff, Partial, Submitted, Raw, Out, Cost,
              B: tl.constexpr, D: tl.constexpr, V: tl.constexpr, PARTS: tl.constexpr,
              HROW: tl.constexpr, HCOL: tl.constexpr, N: tl.constexpr, T: tl.constexpr,
              Realized=None, DrawLimits=None):
    q = tl.program_id(0)
    lane, i = q // D, q % D
    rows = tl.arange(0, N)
    live = tl.load(Submitted + rows, rows < B, other=False)
    count = tl.sum(live.to(tl.int32), 0)
    raw = tl.load(Raw + q)
    pieces = tl.arange(0, T)
    src = Partial + (q * PARTS + pieces) * 3
    if Realized is not None:
        take = True
        if DrawLimits is not None:
            take = tl.load(DrawLimits + lane) > 0
        candidate = tl.load(Drafts + q, take, other=-1)
        cost = 1. + tl.load(Realized + candidate, (candidate >= 0) & (candidate < V), other=0.)
        if DrawLimits is not None:
            # A later Markov score can reveal a peer's unverified draw
            # on a shared stream. Freeze both bids at the pre-draw inputs.
            first = lane * D
            baseline = Partial + (first * PARTS + pieces) * 3
            mean = 1. + tl.sum(tl.load(baseline, pieces < PARTS, other=0.), 0)
            raw = tl.where(take, raw, tl.load(Raw + first))
            cost = tl.where(take, cost, mean)
    else:
        cost = 1. + tl.sum(tl.load(src, pieces < PARTS, other=0.), 0)
    tl.store(Cost + q, tl.where(count <= 8, tl.maximum(.15, cost), 1.))
    # The calibration was fitted to the single-writer distribution.
    if (count == 1) & tl.load(Submitted + lane) & (raw >= 0.) & (raw <= 1.):
        peak = tl.max(tl.load(src + 1, pieces < PARTS, other=0.), 0)
        entropy = tl.sum(tl.load(src + 2, pieces < PARTS, other=0.), 0)
        prev = tl.maximum(q - 1, 0)
        token = tl.load(Drafts + prev, i > 0, other=0)
        p = _law(Scores, Norm, prev, token, (i > 0) & (token >= 0) & (token < V), V)
        last = tl.where(i > 0, tl.log(tl.maximum(p, .001)), 0.)
        j = tl.arange(0, 8192)
        h = tl.load(Hidden + lane * HROW + i * HCOL + j, j < 5120, other=0.).to(tl.float32)
        w = tl.load(Coeff + j, j < 5120, other=0.)
        projection = tl.sum(h * w, 0) * tl.rsqrt(tl.sum(h * h, 0) + 5.12e-17)
        a, b = _logit(raw), _logit(peak)
        k = tl.arange(0, 16)
        weights = Coeff + 5120 + 4 * k
        z = (a * tl.load(weights) + b * tl.load(weights + 1)
             + entropy * tl.load(weights + 2) + last * tl.load(weights + 3)
             + tl.load(Coeff + 5184 + 16 * i + k))
        residual = tl.sum((2. * tl.sigmoid(2. * z) - 1.) * tl.load(Coeff + 5296 + k), 0)
        linear = (a * tl.load(Coeff + 5312) + b * tl.load(Coeff + 5313)
                  + entropy * tl.load(Coeff + 5314) + last * tl.load(Coeff + 5315))
        calibrated = tl.sigmoid(a + linear + projection + residual + tl.load(Coeff + 5316 + i))
        raw = tl.where((calibrated >= 0.) & (calibrated <= 1.), calibrated, raw)
    tl.store(Out + q, tl.where(tl.load(Submitted + lane), raw, 0.))


def price_features(state, proposal, scores, confidence, submitted, offset, *, realized=False, draw_limits=None):
    _, prices, coeff = state
    b, d, v = scores.shape
    hidden = proposal.features["head_hidden"][:, offset:offset + d]
    if (hidden.shape != (b, d, 5120) or hidden.stride(2) != 1 or coeff.numel() != 5323
            or v != prices.numel() or not 1 <= d <= 7 or not scores.is_contiguous()):
        raise ValueError("adaptive pricing requires TP1 DSpark scores and matching 5120-wide hidden states")
    if (realized and b > 1) != (draw_limits is not None):
        raise ValueError("multi-request draw pricing requires the independent stream check")
    parts = triton.cdiv(v, 2048)
    scratch = scores.new_empty((b * d, parts, 3))
    adjusted = scores.new_empty((b, d))
    costs = torch.empty_like(adjusted)
    torch.library.wrap_triton(_moments)[(b * d, parts)](
        scores, proposal.norm_stats, None if realized and draw_limits is None else prices, scratch, v, 2048, num_warps=4)
    torch.library.wrap_triton(_features)[(b * d,)](
        scores, proposal.norm_stats, proposal.drafts.contiguous(), hidden, coeff,
        scratch, submitted, confidence.contiguous(), adjusted, costs, b, d, v, parts,
        hidden.stride(0), hidden.stride(1), triton.next_power_of_2(b),
        triton.next_power_of_2(parts),
        prices if realized else None, draw_limits, num_warps=8)
    return adjusted, costs


@triton.jit
def _line(base, count):
    # Eight prior steps at x=4 with variance 4. Columns 0..4 are the
    # fading sums of (1, x, x*x, ms, x*ms); x excludes mandatory row units.
    weight = tl.load(base)
    cold = weight == 0.
    prior = 26. + 5.2 * count.to(tl.float64)
    w = tl.where(cold, 8., weight)
    x = tl.where(cold, 32., tl.load(base + 1))
    xx = tl.where(cold, 160., tl.load(base + 2))
    y = tl.where(cold, 8. * prior, tl.load(base + 3))
    xy = tl.where(cold, 8. * (4. * prior + 18.), tl.load(base + 4))
    det = w * xx - x * x
    slope = tl.where(det > 1.e-9, (w * xy - x * y) / tl.maximum(det, 1.e-9), 5.)
    slope = tl.maximum(1., tl.minimum(15., slope))
    tokens = tl.where(tl.load(base + 6) > 0., tl.load(base + 5), 12. * count.to(tl.float64))
    cycle = tl.where(tl.load(base + 6) > 0., tl.load(base + 6), 8. * prior)
    return w, x, xx, y, xy, slope, tokens, cycle


@triton.jit
def _threshold(History, count, LATENCY: tl.constexpr = False):
    base = History + 9 * tl.minimum(8, tl.maximum(1, count))
    w, x, xx, y, xy, slope, tokens, cycle = _line(base, count)
    marginal = .8 * slope
    if LATENCY:
        # A single request has no other frontier to fill unused rows.
        marginal = tl.where(count == 1, .64 * slope, .8 * slope)
    threshold = tl.minimum(1.3, tl.maximum(.2, marginal * tokens / cycle))
    # If the price rejects every offered row for 16 consecutive packed
    # rounds, buy one observation. Never extend the host's prefix limits.
    probe = (count <= 8) & (tl.load(base + 8) >= 16.)
    return tl.where(count <= 8, threshold, .8), probe


@triton.jit
def _learn(start, end, History, Prices, Submitted, Limits, Lengths, Emitted, Candidates, Expected,
           B: tl.constexpr, D: tl.constexpr, V: tl.constexpr, N: tl.constexpr, R: tl.constexpr):
    lanes = tl.arange(0, N)
    live = tl.load(Submitted + lanes, lanes < B, other=False) != 0
    count = tl.sum(live.to(tl.int32), 0)
    if (count < 1) | (count > 8) | (end <= start):
        return
    lengths = tl.load(Lengths + lanes, live, other=0)
    limits = tl.load(Limits + lanes, live, other=0)
    emitted = tl.load(Emitted + lanes, live, other=0)
    rows = tl.sum(lengths, 0)
    bad = live & ((emitted < 1) | (emitted > lengths) | (lengths > limits) | (lengths > D + 1))
    if tl.sum(bad.to(tl.int32), 0) != 0:
        return
    slots = tl.arange(0, R)
    lane = slots // (D + 1)
    active = (lane < B) & tl.load(Submitted + lane, lane < B, other=False)
    paid = slots % (D + 1) < tl.load(Lengths + lane, active, other=0)
    ids = tl.load(Candidates + slots, paid, other=0)
    if tl.sum((paid & ((ids < 0) | (ids >= V))).to(tl.int32), 0) != 0:
        return
    prior = tl.load(Prices + ids, paid, other=0.)
    amount = (rows - count).to(tl.float64) + tl.sum(prior.to(tl.float64), 0)
    ms = (end - start).to(tl.float64) * 1.e-6
    base = History + 9 * count
    w, x, xx, y, xy, slope, tokens, cycle = _line(base, count)
    prediction = (y - x * slope) / w + slope * amount
    if (ms > 2.) & (ms < 3. * tl.maximum(5., prediction)):
        error = tl.minimum(6., tl.maximum(-6., (ms - prediction) / slope))
        correction = (error * .48 / (rows + 10)).to(tl.float32)
        tl.store(base, w * .998046875 + 1.)
        tl.store(base + 1, x * .998046875 + amount)
        tl.store(base + 2, xx * .998046875 + amount * amount)
        tl.store(base + 3, y * .998046875 + ms)
        tl.store(base + 4, xy * .998046875 + amount * ms)
        tl.store(base + 7, tl.load(base + 7) + 1.)
        # Repeated tokens receive one residual per occurrence, all against
        # the same price at entry.
        tl.debug_barrier()
        tl.atomic_add(Prices + ids, correction - .003 * prior, paid)
    stalled = (rows == count) & (tl.sum(limits, 0) > count)
    tl.store(base + 8, tl.where(stalled, tl.load(base + 8) + 1., 0.))

    # Row zero holds the previous cohort, finish time, elapsed time, expected
    # output and smoothed gap. A pause must not price a token as idle time.
    previous = tl.load(History).to(tl.int32)
    last = tl.load(History + 1)
    elapsed = tl.load(History + 2)
    if (previous >= 1) & (previous <= 8) & (elapsed < 500.) & (start > last):
        prev = History + 9 * previous
        raw = (start.to(tl.float64) - last) * 1.e-6
        mean = tl.load(History + 4)
        gap = tl.where(raw < 15., raw, tl.where(mean > 0., mean, 5.))
        if raw < 15.:
            tl.store(History + 4, tl.where(mean > 0., .98 * mean + .02 * raw, raw))
        cold = tl.load(prev + 6) == 0.
        expected = tl.where(cold, 12. * previous.to(tl.float64), tl.load(prev + 5))
        cost = tl.where(cold, 8. * (26. + 5.2 * previous.to(tl.float64)), tl.load(prev + 6))
        tl.store(prev + 5, expected * .998046875 + tl.load(History + 3))
        tl.store(prev + 6, cost * .998046875 + elapsed + gap)
    tl.store(History, count.to(tl.float64))
    tl.store(History + 1, end.to(tl.float64))
    tl.store(History + 2, ms)
    tl.store(History + 3, tl.sum(tl.load(Expected + lanes, live, other=0.), 0))


@triton.jit
def _finish(Started, History, Prices, Submitted, Limits, Lengths, Emitted, Candidates, Expected,
            B: tl.constexpr, D: tl.constexpr, V: tl.constexpr, N: tl.constexpr, R: tl.constexpr):
    _learn(tl.load(Started), _now_ns(), History, Prices, Submitted, Limits, Lengths, Emitted,
           Candidates, Expected, B, D, V, N, R)
