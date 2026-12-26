# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical expert coverage for explicit HBM and mapped-host weight rows."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrefillExpertStaging:
    """Prepared row threshold and preceding-call cold demand for temporary copies."""

    min_rows: int = 1024
    min_cold_experts: int = 8

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in (self.min_rows, self.min_cold_experts)):
            raise ValueError("prefill expert staging thresholds must be positive integers")

    def to_dict(self):
        return dict(min_rows=self.min_rows, min_cold_experts=self.min_cold_experts)


@dataclass(frozen=True)
class ExpertPlacement:
    """Physical row order; an HBM copy overrides the same expert's host copy."""

    experts: int
    host: tuple[int, ...]
    hbm: tuple[int, ...]

    def __post_init__(self):
        if (type(self.experts) is not int or self.experts <= 0
                or not isinstance(self.host, tuple) or not isinstance(self.hbm, tuple)
                or not self.hbm
                or any(type(i) is not int or not 0 <= i < self.experts for i in self.host + self.hbm)
                or any(len(set(rows)) != len(rows) for rows in (self.host, self.hbm))
                or set(self.host + self.hbm) != set(range(self.experts))):
            raise ValueError("expert placement requires complete canonical coverage and unique rows in each tier, with nonempty HBM")

    @property
    def physical_rows(self):
        return len(self.host) + len(self.hbm)

    def to_dict(self):
        return dict(experts=self.experts, host=list(self.host), hbm=list(self.hbm))


def plan_knapsack_layer_placements(
    layer_route_counts: Mapping[str, Sequence[int | float]],
    *,
    total_hbm_slots: int,
    min_slots_per_layer: int = 1,
    min_slots_by_layer: Mapping[str, int] | None = None,
    spare_slots: int = 2,
    all_movable: bool = True,
    layer_slot_weights: Mapping[str, int] | None = None,
    pinned_full_layers: Sequence[str] = (),
    require_dynamic_layer: bool = False,
) -> tuple[tuple[str, ExpertPlacement], ...]:
    """Allocate per-layer HBM expert slots to maximize calibrated hit count per unit HBM cost.

    Each dynamic layer consumes ``active_slots + spare_slots`` physical HBM slots; promoting a
    layer to full HBM (``host=()``) consumes ``experts`` physical HBM slots with zero spares and
    zero misses. When ``layer_slot_weights`` is provided, ``total_hbm_slots`` is measured in
    weighted slot units (such as bytes or MiB), enabling heterogeneous precision layers.
    """
    if not layer_route_counts:
        raise ValueError("knapsack expert placement requires at least one layer")
    if type(total_hbm_slots) is not int or total_hbm_slots <= 0:
        raise ValueError("total_hbm_slots must be a positive integer")
    if type(min_slots_per_layer) is not int or min_slots_per_layer < 1:
        raise ValueError("min_slots_per_layer must be a positive integer")
    if type(spare_slots) is not int or spare_slots < 0:
        raise ValueError("spare_slots must be a nonnegative integer")
    if type(all_movable) is not bool or type(require_dynamic_layer) is not bool:
        raise ValueError("all_movable and require_dynamic_layer must be booleans")

    names = tuple(layer_route_counts.keys())
    pinned_set = set(pinned_full_layers)
    unknown_pinned = pinned_set - set(names)
    if unknown_pinned:
        raise ValueError(f"pinned_full_layers contains unknown layers: {sorted(unknown_pinned)}")
    if min_slots_by_layer is not None:
        unknown_min = set(min_slots_by_layer) - set(names)
        if unknown_min:
            raise ValueError(f"min_slots_by_layer contains unknown layers: {sorted(unknown_min)}")
        for name, floor in min_slots_by_layer.items():
            if type(floor) is not int or floor < 1:
                raise ValueError(f"{name}: min_slots_by_layer entries must be positive integers")

    ranked_experts: list[tuple[int, ...]] = []
    sorted_counts: list[tuple[float, ...]] = []
    prefix_sums: list[tuple[float, ...]] = []
    expert_counts: list[int] = []
    slot_costs: list[int] = []

    for name in names:
        raw = layer_route_counts[name]
        if not raw:
            raise ValueError(f"{name}: layer route counts must be nonempty")
        vals = []
        for idx, val in enumerate(raw):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name}: route count at expert {idx} must be finite and nonnegative")
            vals.append(float(val))
        order = tuple(sorted(range(len(vals)), key=lambda e: (-vals[e], e)))
        ordered_vals = tuple(vals[e] for e in order)
        pref = [0.0]
        acc = 0.0
        for v in ordered_vals:
            acc += v
            pref.append(acc)
        ranked_experts.append(order)
        sorted_counts.append(ordered_vals)
        prefix_sums.append(tuple(pref))
        expert_counts.append(len(vals))
        weight = 1 if layer_slot_weights is None else layer_slot_weights.get(name)
        if weight is None or isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            raise ValueError(f"{name}: layer_slot_weights must map every layer to a positive integer")
        slot_costs.append(weight)

    n_layers = len(names)
    if require_dynamic_layer and len(pinned_set) >= n_layers:
        raise ValueError("require_dynamic_layer cannot be satisfied when every layer is pinned full-HBM")

    active: list[int] = []
    used_budget = 0
    for i, name in enumerate(names):
        e_cnt = expert_counts[i]
        cost = slot_costs[i]
        layer_min = (
            max(min_slots_per_layer, min_slots_by_layer[name])
            if min_slots_by_layer is not None and name in min_slots_by_layer
            else min_slots_per_layer
        )
        if name in pinned_set or layer_min + spare_slots >= e_cnt:
            active.append(e_cnt)
            used_budget += e_cnt * cost
        else:
            active.append(layer_min)
            used_budget += (layer_min + spare_slots) * cost

    if used_budget > total_hbm_slots:
        raise ValueError(
            f"minimum per-layer HBM requirement ({used_budget}) exceeds total_hbm_slots ({total_hbm_slots})"
        )

    dynamic_count = sum(1 for i in range(n_layers) if active[i] < expert_counts[i])
    if require_dynamic_layer and dynamic_count == 0:
        raise ValueError("require_dynamic_layer cannot be satisfied with the given min_slots_per_layer and spare_slots")

    remaining = total_hbm_slots - used_budget

    # Greedy concave marginal-gain allocation with exact full-HBM promotion comparison.
    # For each dynamic layer at active count k, the only non-concave jump is promoting
    # directly to full-HBM (k -> E), which reclaims spare_slots and removes all tail misses.
    while remaining > 0:
        best_action: tuple[float, float, int, int, int] | None = None
        for i in range(n_layers):
            k = active[i]
            e_cnt = expert_counts[i]
            if k >= e_cnt:
                continue
            cost = slot_costs[i]
            # Option A: add one active dynamic slot (must leave room for spare_slots; k + spare_slots == E is full-HBM).
            if k + 1 + spare_slots < e_cnt and cost <= remaining:
                gain = sorted_counts[i][k]
                density = gain / cost
                cand = (density, gain, -i, k + 1, cost)
                if best_action is None or cand > best_action:
                    best_action = cand
            # Option B: promote directly to full HBM (reclaiming spare_slots).
            can_promote = (not require_dynamic_layer) or (dynamic_count > 1)
            if can_promote:
                extra_slots = max(0, e_cnt - (k + spare_slots))
                promote_cost = extra_slots * cost
                if promote_cost <= remaining:
                    gain = prefix_sums[i][e_cnt] - prefix_sums[i][k]
                    density = math.inf if promote_cost == 0 else (gain / promote_cost)
                    cand = (density, gain, -i, e_cnt, promote_cost)
                    if best_action is None or cand > best_action:
                        best_action = cand
        if best_action is None:
            break
        _, _, neg_i, target_k, step_cost = best_action
        idx = -neg_i
        was_dynamic = active[idx] < expert_counts[idx]
        active[idx] = target_k
        remaining -= step_cost
        if was_dynamic and target_k == expert_counts[idx]:
            dynamic_count -= 1

    result: list[tuple[str, ExpertPlacement]] = []
    for i, name in enumerate(names):
        e_cnt = expert_counts[i]
        k = active[i]
        if k == e_cnt:
            placement = ExpertPlacement(e_cnt, (), tuple(range(e_cnt)))
        else:
            order = ranked_experts[i]
            hbm = order[:k]
            host = tuple(range(e_cnt)) if all_movable else order[k:]
            placement = ExpertPlacement(e_cnt, host, hbm)
        result.append((name, placement))
    return tuple(result)


def estimate_placement_hit_rate(
    placements: Sequence[tuple[str, ExpertPlacement]] | Mapping[str, ExpertPlacement],
    layer_route_counts: Mapping[str, Sequence[int | float]],
) -> float:
    """Return weighted static hit rate of ``placements`` against ``layer_route_counts``."""
    items = placements.items() if isinstance(placements, Mapping) else placements
    hits = 0.0
    total = 0.0
    for name, placement in items:
        counts = layer_route_counts.get(name)
        if counts is None:
            continue
        if len(counts) != placement.experts:
            raise ValueError(f"{name}: route count length {len(counts)} does not match {placement.experts} experts")
        hbm_set = set(placement.hbm)
        for e, c in enumerate(counts):
            val = float(c)
            total += val
            if e in hbm_set:
                hits += val
    return 1.0 if total == 0.0 else (hits / total)
