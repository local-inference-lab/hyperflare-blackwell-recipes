"""Vocabulary-shard summaries preserve every token and survival position."""

import math
import os
from pathlib import Path
import subprocess
import sys

import torch


def test_vocabulary_completion_kernels_with_cpu_interpreter():
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "abi"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_block_verification_survival_matches_monte_carlo_acceptance():
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "survival"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_block_completion_preserves_unit_and_near_threshold_decisions():
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "thresholds"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def threshold_cases():
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN
    from hyperflare_recipes.components import vocabulary_sampling as v

    v._TARGET_DOMAIN = TARGET_RNG_DOMAIN
    # The second draft has zero target probability. The first decision is
    # therefore observable without conditioning on a longer accepted prefix.
    # The draws below are the first Philox values for each seed at offset 0.
    tiny = 3 * 2.0 ** -24
    low, low_q = 67132840 / 2**28, 4866465 / 2**28
    high, high_q = 0.5000001788139343, 0.11749780178070068
    cases = (
        (9, 0.836560070514679, [1, 0, 0, 0], [1, 0, 0, 0], [1 - tiny, tiny, 0, 0]),
        (81, 0.05588959902524948, [low, .5, .5 - low, 0], [.25, 0, .75, 0],
         [low_q, .0625, .875, .0625 - low_q]),
        (1, 0.20948909223079681, [high, 1 - high, 0, 0], [.5, 0, .5, 0],
         [high_q, .25, .5, .25 - high_q]),
    )
    drafts = torch.tensor([[0, 1]])
    draft_valid = torch.ones((1, 2), dtype=torch.bool)
    target_valid = torch.ones((1, 3), dtype=torch.bool)
    limits = torch.tensor([3], dtype=torch.int32)
    zero = torch.zeros(1, dtype=torch.int64)
    one = torch.ones(1, dtype=torch.int32)
    common = dict(WIDTH=3, WORLD=1, RANK_PAD=1, CAPACITY=1, BATCH=1, VOCAB=4,
                  WORDS=32, RESERVATION=4, SURVIVAL=2, HAS_LIMITS=True)
    results = {}
    expected = {}
    for seed, draw, p0, p1, q1 in cases:
        # The first proposal and the bonus target put all their mass on token 0.
        assert sum(p0) == sum(p1) == sum(q1) == 1.0
        rho = p0[0]
        mass = sum(max(0.0, rho * p - q) for p, q in zip(p1, q1, strict=True))
        threshold = mass / (mass + (1.0 - rho))
        accepted = int(draw <= threshold)
        tokens = [[0, 0, -1]] if accepted else [[1, -1, -1]]

        # Supply the same one-rank summaries in the two completion layouts.
        # The correction token is 1 for an empty prefix, 0 after draft 0.
        selected = torch.zeros((4, 8))
        selected[0, :2] = torch.tensor([rho, p1[1]])
        selected[1, :2] = torch.tensor([1, q1[1]])
        selected[2, :3] = selected[3, :2] = 1
        gathered = torch.zeros((4, 8))
        gathered[0, :3] = torch.tensor([1 - rho, mass, 1])
        gathered[1, :3] = gathered[0, :3].log()
        by_position = torch.zeros((3, 32))
        by_position[:, :2] = gathered[:2, :3].T
        by_position[0, 2] = 1
        gathered[2, 0] = torch.tensor(1, dtype=torch.int32).view(torch.float32)
        state = (zero.int(), zero, one, zero, one, torch.tensor([seed]), zero, zero)
        for layout in ("gathered", "by_position"):
            out = SpeculativeAcceptance.allocate(1, 3, "cpu")
            outputs = (out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts,
                       out.valid, out.rng_increment, out.survival)
            if layout == "gathered":
                v._verify_stage3_complete_kernel[(1,)](
                    selected, gathered, drafts, draft_valid, target_valid, limits, None, None,
                    *state, *outputs, POS_PAD=4, PLANE=8, RUNNING_STATE=1, HAS_INDICES=False, **common)
            else:
                v._complete_block[(1,)](
                    selected, by_position, drafts, draft_valid, target_valid, limits,
                    *state, *outputs, POSITIONS=4, RUNNING=1, **common)
            results[seed, layout] = (out.valid.item(), out.accepted_drafts.item(), out.token_ids.tolist(),
                                     out.proposed_count.item(), out.rng_increment.item(), out.survival[0, 0].item())
            expected[seed, layout] = (True, accepted, tokens, accepted + 1, 4,
                                      torch.tensor(threshold, dtype=torch.float32).item())
    assert results == expected, (results, expected)


def kernel_cases():
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN
    from hyperflare_recipes.components import vocabulary_sampling as v

    # Triton's CPU interpreter cannot combine tensor wrappers with global constexpr wrappers.
    v._TARGET_DOMAIN = TARGET_RNG_DOMAIN
    for width in (1, 8, 13, 16, 32):
        batch, vocabulary, words = 2, 64, max(32, 4 * (1 << (width - 1).bit_length()))
        p = torch.zeros((batch, width, vocabulary))
        q = torch.zeros((batch, width - 1, vocabulary))
        for column in range(width):
            p[:, column, column + 1] = 1
            if column < width - 1:
                q[:, column, column + 1] = 1
        drafts = torch.arange(1, width).repeat(batch, 1)
        offset = torch.zeros(1, dtype=torch.int32)
        partials = torch.full((batch, width, 3, 1), -77.)
        selected = torch.full((batch, words), -88.)
        v._distribution_masses[(1, batch * width)](p, q, partials, None,
            LOCAL=vocabulary, WIDTH=width, BLOCKS=1, BLOCK=64)
        v._selected_records[(batch,)](offset, p, q, drafts, partials, None, None, selected, None, None, None,
            LOCAL=vocabulary, WIDTH=width, BLOCKS=1, PAD=1, WORDS=words)
        plane = words // 4
        assert selected[:, 2 * plane:2 * plane + width].eq(1).all()
        assert selected[:, :width - 1].eq(1).all()
        assert selected[:, plane:plane + width - 1].eq(1).all()
        assert selected[:, 3 * plane:3 * plane + width - 1].eq(1).all()

        # Verify HAS_LIMITS=True masks inactive and bonus-step q/qmass slots (even when poisoned with NaN).
        for limit in sorted({1, min(9, width), width}):
            lim_vec = torch.tensor([limit, 0], dtype=torch.int32)
            p_lim = torch.full((batch, width, vocabulary), float("nan"))
            q_lim = torch.full((batch, width - 1, vocabulary), float("nan"))
            pmass_lim = torch.full((batch, width, 1), float("nan"))
            qmass_lim = torch.full((batch, width - 1, 1), float("nan"))
            for col in range(limit):
                p_lim[0, col].zero_()
                p_lim[0, col, col + 1] = 1.0
                pmass_lim[0, col, 0] = 1.0
                if col < limit - 1:
                    q_lim[0, col].zero_()
                    q_lim[0, col, col + 1] = 1.0
                    qmass_lim[0, col, 0] = 1.0
            partials_lim = torch.full((batch, width, 3, 1), -77.0)
            v._distribution_masses[(1, batch * width)](
                p_lim, q_lim, partials_lim, lim_vec,
                LOCAL=vocabulary, WIDTH=width, BLOCKS=1, BLOCK=64, HAS_LIMITS=True,
            )
            for precomputed in (False, True):
                selected_lim = torch.full((batch, words), -88.0)
                v._selected_records[(batch,)](
                    offset, p_lim, q_lim, drafts, partials_lim,
                    pmass_lim if precomputed else None,
                    qmass_lim if precomputed else None,
                    selected_lim, lim_vec, None, None,
                    LOCAL=vocabulary, WIDTH=width, BLOCKS=1, PAD=1, WORDS=words,
                    PRECOMPUTED_MASSES=precomputed, HAS_LIMITS=True,
                )
                assert torch.isfinite(selected_lim).all()
                assert selected_lim[0, 2 * plane:2 * plane + limit].eq(1).all()
                assert selected_lim[0, 2 * plane + limit:2 * plane + width].eq(0).all()
                assert selected_lim[0, :limit - 1].eq(1).all()
                assert selected_lim[0, limit - 1:width].eq(0).all()
                assert selected_lim[0, plane:plane + limit - 1].eq(1).all()
                assert selected_lim[0, plane + limit - 1:plane + width].eq(0).all()
                assert selected_lim[0, 3 * plane:3 * plane + limit - 1].eq(1).all()
                assert selected_lim[0, 3 * plane + limit - 1:3 * plane + width].eq(0).all()
                assert selected_lim[1].eq(0).all()

        residual = torch.zeros((batch, width, words))
        residual[:, :, 1] = 0
        residual[:, :, 2] = torch.arange(1, width + 1)
        slots = torch.tensor([3, 1], dtype=torch.int32)
        epochs = torch.full((batch,), 7, dtype=torch.int64)
        live = torch.tensor([1], dtype=torch.int32)
        generation = torch.full((4,), 7, dtype=torch.int64)
        status = torch.ones(4, dtype=torch.int32)
        seeds = torch.arange(4, dtype=torch.int64)
        rng_offset = torch.zeros(4, dtype=torch.int64)
        draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
        target_valid = torch.ones((batch, width), dtype=torch.bool)
        for limit in sorted({1, min(9, width), width}):
            limits = torch.full((batch,), limit, dtype=torch.int32)
            output = SpeculativeAcceptance.allocate(batch, width, "cpu")
            output.survival.fill_(-88.)
            v._complete_block[(batch,)](selected, residual, drafts, draft_valid, target_valid,
                limits, slots, epochs, live, generation, status, seeds, generation, rng_offset,
                output.token_ids, output.proposed_count, output.accepted_drafts,
                output.offered_drafts, output.valid, output.rng_increment, output.survival,
                WIDTH=width, WORLD=1, RANK_PAD=1, CAPACITY=4, BATCH=batch,
                VOCAB=vocabulary, RUNNING=1, RESERVATION=20, HAS_LIMITS=True, WORDS=words, SURVIVAL=width - 1,
                POSITIONS=1 << (width - 1).bit_length())
            assert output.valid.tolist() == [True, False]
            assert output.proposed_count.tolist() == [limit, 0]
            assert output.accepted_drafts.tolist() == [limit - 1, 0]
            assert output.token_ids[0, :limit].tolist() == list(range(1, limit + 1))
            assert output.token_ids[0, limit:].eq(-1).all()
            assert output.token_ids[1].eq(-1).all()
            assert output.rng_increment.tolist() == [20, 0]
            assert output.survival[0, :limit - 1].eq(1).all()
            assert output.survival[0, limit - 1:].eq(-1).all()
            assert output.survival[1].eq(-1).all()


def _run_block_pipeline(p, q, drafts, limit, *, draws):
    """Run _distribution_masses, _selected_records, and _complete_block across `draws` RNG offsets."""
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN
    from hyperflare_recipes.components import vocabulary_sampling as v

    v._TARGET_DOMAIN = TARGET_RNG_DOMAIN
    width, vocabulary = p.shape
    words = max(32, 4 * (1 << (width - 1).bit_length()))
    positions = 1 << (width - 1).bit_length()
    offset = torch.zeros(1, dtype=torch.int32)
    p1 = p.unsqueeze(0).contiguous()
    q1 = q.unsqueeze(0).contiguous()
    d1 = drafts.unsqueeze(0).contiguous()
    lim1 = torch.tensor([limit], dtype=torch.int32)
    partials = torch.zeros((1, width, 3, 1), dtype=torch.float32)
    selected = torch.zeros((1, words), dtype=torch.float32)
    v._distribution_masses[(1, width)](
        p1, q1, partials, lim1, LOCAL=vocabulary, WIDTH=width, BLOCKS=1, BLOCK=vocabulary, HAS_LIMITS=True
    )
    v._selected_records[(1,)](
        offset, p1, q1, d1, partials, None, None, selected, lim1, None, None,
        LOCAL=vocabulary, WIDTH=width, BLOCKS=1, PAD=1, WORDS=words, HAS_LIMITS=True,
    )
    # Build residual records matching _correction_tiles/_correction_records (libdevice.log1p is
    # unsupported in Triton's CPU interpreter, while _complete_block runs in full on CPU).
    residual = torch.zeros((1, width, words), dtype=torch.float32)
    log_prefix = 0.0
    for pos in range(limit):
        prefix = math.exp(log_prefix)
        if pos < limit - 1:
            correction = torch.clamp(prefix * p[pos] - q[pos], min=0.0)
            tok = int(drafts[pos])
            p_tok, q_tok = float(p[pos, tok]), float(q[pos, tok])
            log_prefix = min(log_prefix + (math.log(p_tok) if p_tok > 0.0 else -math.inf) - math.log(q_tok), 0.0)
        else:
            correction = p[pos]
        residual[0, pos, 0] = float(correction.sum())
        residual[0, pos, 1] = 0.0
        residual[0, pos, 2] = float(pos + 1)

    # Evaluate _complete_block across `draws` independent Philox offsets in batch-64 chunks.
    batch = 64
    assert draws % batch == 0
    sel_batch = selected.expand(batch, words).contiguous()
    res_batch = residual.expand(batch, width, words).contiguous()
    drafts_batch = d1.expand(batch, width - 1).contiguous()
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    limits = torch.full((batch,), limit, dtype=torch.int32)
    slots = torch.arange(batch, dtype=torch.int32)
    epochs = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    generation = torch.full((batch,), 7, dtype=torch.int64)
    status = torch.ones(batch, dtype=torch.int32)
    seeds = torch.full((batch,), 7351, dtype=torch.int64)
    rng_offset = torch.arange(batch, dtype=torch.int64) * 32
    output = SpeculativeAcceptance.allocate(batch, width, "cpu")
    accepted_chunks = []
    survival_ref = None
    for _ in range(draws // batch):
        v._complete_block[(batch,)](
            sel_batch, res_batch, drafts_batch, draft_valid, target_valid,
            limits, slots, epochs, live, generation, status, seeds, generation, rng_offset,
            output.token_ids, output.proposed_count, output.accepted_drafts,
            output.offered_drafts, output.valid, output.rng_increment, output.survival,
            WIDTH=width, WORLD=1, RANK_PAD=1, CAPACITY=batch, BATCH=batch,
            VOCAB=vocabulary, RUNNING=1, RESERVATION=32, HAS_LIMITS=True, WORDS=words,
            SURVIVAL=width - 1, POSITIONS=positions,
        )
        assert output.valid.all()
        if survival_ref is None:
            survival_ref = output.survival[0].clone()
        assert torch.equal(output.survival, survival_ref.unsqueeze(0).expand_as(output.survival))
        accepted_chunks.append(output.accepted_drafts.clone())
        rng_offset.add_(32 * batch)
    return torch.cat(accepted_chunks), survival_ref


def _exact_block_survival(p, q, drafts, limit):
    """Exact conditional survival P(accepted >= s + 1 | drafts) for Sun et al. block verification."""
    offered = limit - 1
    prefix = 1.0
    h = []
    for step in range(offered):
        tok = int(drafts[step])
        prefix = min(prefix * float(p[step, tok]) / float(q[step, tok]), 1.0)
        if step < offered - 1:
            mass = float(torch.clamp(prefix * p[step + 1] - q[step + 1], min=0.0).sum())
            denom = mass + 1.0 - prefix
            h.append(mass / denom if denom > 0.0 else 1.0)
        else:
            h.append(prefix)
    survivals = [0.0] * offered
    suffix = 0.0
    for step in range(offered - 1, -1, -1):
        suffix = suffix + h[step] * (1.0 - suffix)
        survivals[step] = suffix
    return survivals


def survival_cases():
    # Case 1: Full rescue (p0/q0 = 0.5, p1/q1 = 2.0 => prefix1 = 1.0, accepted == 2 always).
    p_rescue = torch.tensor([
        [0.25, 0.75, 0.0, 0.0],
        [0.80, 0.20, 0.0, 0.0],
        [0.50, 0.50, 0.0, 0.0],
    ], dtype=torch.float32)
    q_rescue = torch.tensor([
        [0.50, 0.50, 0.0, 0.0],
        [0.40, 0.60, 0.0, 0.0],
    ], dtype=torch.float32)
    d_rescue = torch.tensor([0, 0], dtype=torch.int64)
    accepted, survival = _run_block_pipeline(p_rescue, q_rescue, d_rescue, 3, draws=64)
    assert (accepted == 2).all()
    torch.testing.assert_close(survival, torch.tensor([1.0, 1.0]), rtol=0.0, atol=1e-6)

    # Case 2: Width-6 oscillating ratios with full (limit=6) and truncated (limit=4) blocks.
    # Ratios at draft token 0: [0.4, 2.0, 0.5, 1.8, 0.6] -> later positions rescue earlier ones.
    draws = 1024
    p_osc = torch.tensor([
        [0.20, 0.50, 0.20, 0.10],
        [0.60, 0.15, 0.15, 0.10],
        [0.25, 0.40, 0.25, 0.10],
        [0.54, 0.16, 0.20, 0.10],
        [0.30, 0.30, 0.25, 0.15],
        [0.25, 0.25, 0.25, 0.25],
    ], dtype=torch.float32)
    q_osc = torch.tensor([
        [0.50, 0.20, 0.20, 0.10],
        [0.30, 0.40, 0.20, 0.10],
        [0.50, 0.20, 0.20, 0.10],
        [0.30, 0.40, 0.20, 0.10],
        [0.50, 0.20, 0.20, 0.10],
    ], dtype=torch.float32)
    d_osc = torch.zeros(5, dtype=torch.int64)
    bound = math.sqrt(math.log(2 * 8 / 1e-6) / (2 * draws))
    for limit in (6, 4):
        accepted, survival = _run_block_pipeline(p_osc, q_osc, d_osc, limit, draws=draws)
        offered = limit - 1
        expected = torch.tensor(_exact_block_survival(p_osc, q_osc, d_osc, limit), dtype=torch.float32)
        reported = survival[:offered]
        torch.testing.assert_close(reported, expected, rtol=1e-5, atol=1e-6)
        assert survival[offered:].eq(-1.0).all()
        assert (reported[1:] <= reported[:-1]).all()
        # Verify strict improvement over the token-by-token lower bound prod(min(p/q, 1)).
        lower_bound = torch.cumprod(torch.clamp(p_osc[:offered, 0] / q_osc[:offered, 0], max=1.0), dim=0)
        assert float((reported - lower_bound).min()) > 0.15
        # Verify Monte Carlo empirical P(accepted >= s + 1 | drafts) matches reported survival.
        empirical = torch.tensor(
            [float((accepted >= s + 1).float().mean()) for s in range(offered)],
            dtype=torch.float32,
        )
        max_err = float((empirical - reported).abs().max())
        assert max_err < bound, f"limit={limit}: empirical={empirical.tolist()} reported={reported.tolist()} bound={bound}"

    # Case 3: Zero target probability at step 1 suppresses acceptance at step 0 when residual mass m_1 = 0.
    p_zero = torch.tensor([
        [0.30, 0.70, 0.0, 0.0],
        [0.00, 1.00, 0.0, 0.0],
        [0.50, 0.50, 0.0, 0.0],
    ], dtype=torch.float32)
    q_zero = torch.tensor([
        [0.50, 0.50, 0.0, 0.0],
        [0.20, 0.80, 0.0, 0.0],
    ], dtype=torch.float32)
    d_zero = torch.tensor([0, 0], dtype=torch.int64)
    accepted, survival = _run_block_pipeline(p_zero, q_zero, d_zero, 3, draws=64)
    assert (accepted == 0).all()
    torch.testing.assert_close(survival, torch.tensor([0.0, 0.0]), rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "abi"
    if mode == "abi":
        kernel_cases()
    elif mode == "thresholds":
        threshold_cases()
    elif mode == "survival":
        survival_cases()
    else:
        raise SystemExit(f"unknown mode: {mode}")
