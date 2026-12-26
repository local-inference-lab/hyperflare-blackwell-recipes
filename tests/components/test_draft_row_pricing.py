# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the packed allocator and its price update together in Triton's CPU interpreter."""

import json
import math
import os
import subprocess
import sys


def test_price_calibration():
    subprocess.run([sys.executable, "-m", __name__], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True)


def calibration():
    import torch
    import triton

    from hyperflare_recipes.components.causal_prefix import _allocate
    from hyperflare_recipes.components.draft_budget import (
        allocate_draft_budget,
        measured_cost_rows,
    )
    from hyperflare_recipes.components.draft_row_pricing import _record_price_sample

    actual, reference = [], []
    cases = []
    for batch, count, capacity, slope in (
        (1, 1, 8, 5000),
        (8, 5, 17, 5000),
        (16, 8, 32, 5000),
        (16, 16, 64, 5000),
        (64, 31, 64, 5000),
        (16, 8, 64, 0),
        (16, 8, 64, -100),
    ):
        slots = torch.arange(batch)
        live = slots < count
        confidence = (torch.arange(batch * 7).reshape(batch, 7) % 7 + 1).float() / 8
        limits = torch.full((batch,), 8, dtype=torch.int32)
        lengths = torch.empty_like(limits)
        valid = torch.empty_like(live)
        state = torch.zeros(batch + 1, 4, dtype=torch.int64)
        block = triton.next_power_of_2(batch)
        extra = min(count * 8, capacity) - count
        counters = [0, 0, 0, 0]
        rows = []
        for i, arm in enumerate("ABBAABBAP"):
            _allocate[(1,)](
                confidence,
                slots,
                live,
                live,
                limits,
                lengths,
                valid,
                state,
                7,
                1,
                batch,
                7,
                capacity,
                batch,
                block,
                None,
            )
            assert torch.equal(valid, live)
            price = measured_cost_rows(count, *counters) if arm == "P" else None
            allocation = allocate_draft_budget(
                confidence[:count].tolist(), 0 if arm == "B" else extra, fixed_cost_rows=price
            )
            expected = [1 + n for n in allocation] + [0] * (batch - count)
            rows.append(int(lengths.sum()))
            actual.extend(lengths.tolist())
            reference.extend(expected)
            elapsed = 100000 + 4 * i + (slope * extra if arm == "A" else 0)
            if i == 0:
                for duration, emitted in ((0, live.int()), (elapsed, torch.zeros_like(limits))):
                    _record_price_sample[(1,)](duration, state, live, limits, lengths, emitted, batch, capacity, block)
                    assert not state.any()
            _record_price_sample[(1,)](elapsed, state, live, limits, lengths, live.int(), batch, capacity, block)
            if arm != "P":
                counters[0] += 1
                counters[1 if arm == "A" else 2] += elapsed
                counters[3] += extra if arm == "A" else 0
            assert state[count].tolist() == counters
            assert not state[:count].any() and not state[count + 1 :].any()
        cases.append({"batch": batch, "count": count, "capacity": capacity, "slope_ns": slope, "rows": rows})
    diff = [x - y for x, y in zip(actual, reference, strict=True)]
    print(
        json.dumps(
            {
                "cases": cases,
                "max_abs_err": max(map(abs, diff)),
                "rel_err": math.hypot(*diff) / math.hypot(*reference),
                "cosine": math.sumprod(actual, reference)
                / math.sqrt(math.sumprod(actual, actual) * math.sumprod(reference, reference)),
                "mismatches": [(i, x, y) for i, (x, y) in enumerate(zip(actual, reference)) if x != y],
            }
        )
    )
    assert actual == reference


if __name__ == "__main__":
    calibration()
