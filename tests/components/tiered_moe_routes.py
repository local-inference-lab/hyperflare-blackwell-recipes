# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference checks for TrellisMX variable-rate bindings."""

import torch


def check_order(ids, valid, experts, count, active, *, saved=False):
    # Ties follow the first route through sixteen rows with saved victims
    # and through eight otherwise. Wider requests visit experts in ID order.
    first = []
    for e in ids[:valid].flatten().tolist():
        if 0 <= e < experts and e not in first:
            first.append(e)
    if ids.shape[0] > (16 if saved else 8):
        first.sort()
    assert count == len(first)
    assert active == first + [-1] * (len(active) - count)


def check_partition(parts, ids, weights, valid, disk):
    expected = (ids >= 0) & (ids < len(disk))
    expected[valid:] = False
    seen = torch.zeros_like(expected)
    bindings = {}
    for actual, scores, slabs in parts:
        mask = actual >= 0
        assert not (mask & seen).any()
        assert torch.equal(actual, torch.where(mask, ids, -1))
        assert torch.equal(scores, torch.where(mask, weights, 0.0))
        assert set(slabs) == set(actual[mask].tolist())
        assert not bindings.keys() & slabs.keys()
        for e, slab in slabs.items():
            assert torch.equal(slab, disk[e]), e
        bindings.update(slabs)
        seen |= mask
    assert torch.equal(seen, expected)
    return bindings
