# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Expert placement from recorded routes, and coverage of explicit HBM and mapped-host weight rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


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
    """Allocate per-layer HBM expert slots to maximize calibrated hit count within ``total_hbm_slots``.

    Each dynamic layer consumes ``active_slots + spare_slots`` physical HBM slots; promoting a
    layer to full HBM (``host=()``) consumes ``experts`` physical HBM slots with zero spares and
    zero misses. When ``layer_slot_weights`` is provided, ``total_hbm_slots`` is measured in
    weighted slot units (such as bytes or MiB), enabling heterogeneous precision layers.

    Uses exact multiple-choice knapsack dynamic programming (after GCD-scaling layer weights)
    whenever the DP state-transition count fits within ``_EXACT_DP_WORK_LIMIT``, guaranteeing
    globally optimal weighted hit counts (including heterogeneous costs and full-HBM spare
    reclamation). For very large budgets exceeding that work bound, falls back to a concave
    marginal-density greedy heuristic with full-HBM promotion comparison.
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

    # Exact multiple-choice knapsack DP after GCD-scaling layer slot weights.
    cost_gcd = math.gcd(*slot_costs)
    scaled_costs = [c // cost_gcd for c in slot_costs]
    scaled_rem = remaining // cost_gcd
    exact_dp_work_limit = 2_000_000

    layer_choices: list[list[tuple[int, int, float, bool]]] = []
    # Each choice tuple is (target_k, extra_scaled_cost, gain_above_base, is_dynamic).
    for i in range(n_layers):
        k0 = active[i]
        e_cnt = expert_counts[i]
        sc = scaled_costs[i]
        base_gain = prefix_sums[i][k0]
        if k0 == e_cnt:
            layer_choices.append([(e_cnt, 0, 0.0, False)])
            continue
        choices: list[tuple[int, int, float, bool]] = [(k0, 0, 0.0, True)]
        max_dyn_k = e_cnt - spare_slots - 1
        for k in range(k0 + 1, max_dyn_k + 1):
            extra_c = (k - k0) * sc
            if extra_c > scaled_rem:
                break
            # Skip zero-gain dynamic expansions that cannot improve hits.
            if sorted_counts[i][k - 1] <= 0.0:
                break
            choices.append((k, extra_c, prefix_sums[i][k] - base_gain, True))
        extra_promote_slots = max(0, e_cnt - (k0 + spare_slots))
        promote_c = extra_promote_slots * sc
        if promote_c <= scaled_rem:
            choices.append((e_cnt, promote_c, prefix_sums[i][e_cnt] - base_gain, False))
        layer_choices.append(choices)

    dp_work = sum(len(ch) for ch in layer_choices) * (scaled_rem + 1)
    if scaled_rem > 0 and dp_work <= exact_dp_work_limit:
        neg_inf = -math.inf
        if require_dynamic_layer:
            # Track two DP lanes per budget: 0 = no dynamic layer chosen yet, 1 = >= 1 dynamic layer chosen.
            dp0 = [neg_inf] * (scaled_rem + 1)
            dp1 = [neg_inf] * (scaled_rem + 1)
            dp0[0] = 0.0
            back0: list[list[tuple[int, int, int]]] = []
            back1: list[list[tuple[int, int, int]]] = []
            for i in range(n_layers):
                ndp0 = [neg_inf] * (scaled_rem + 1)
                ndp1 = [neg_inf] * (scaled_rem + 1)
                bt0: list[tuple[int, int, int]] = [(-1, -1, -1)] * (scaled_rem + 1)
                bt1: list[tuple[int, int, int]] = [(-1, -1, -1)] * (scaled_rem + 1)
                for target_k, c_extra, gain, is_dyn in layer_choices[i]:
                    for b in range(scaled_rem - c_extra + 1):
                        nb = b + c_extra
                        v0 = dp0[b]
                        if v0 > neg_inf:
                            cand = v0 + gain
                            if is_dyn:
                                if cand > ndp1[nb]:
                                    ndp1[nb] = cand
                                    bt1[nb] = (b, 0, target_k)
                            else:
                                if cand > ndp0[nb]:
                                    ndp0[nb] = cand
                                    bt0[nb] = (b, 0, target_k)
                        v1 = dp1[b]
                        if v1 > neg_inf:
                            cand = v1 + gain
                            if cand > ndp1[nb]:
                                ndp1[nb] = cand
                                bt1[nb] = (b, 1, target_k)
                dp0, dp1 = ndp0, ndp1
                back0.append(bt0)
                back1.append(bt1)
            best_b = max(range(scaled_rem + 1), key=lambda b: (dp1[b], -b))
            cur_b, cur_lane = best_b, 1
            for i in range(n_layers - 1, -1, -1):
                prev_b, prev_lane, chosen_k = (back1[i][cur_b] if cur_lane == 1 else back0[i][cur_b])
                active[i] = chosen_k
                cur_b, cur_lane = prev_b, prev_lane
        else:
            dp = [neg_inf] * (scaled_rem + 1)
            dp[0] = 0.0
            back: list[list[tuple[int, int]]] = []
            for i in range(n_layers):
                ndp = [neg_inf] * (scaled_rem + 1)
                bt: list[tuple[int, int]] = [(-1, -1)] * (scaled_rem + 1)
                for target_k, c_extra, gain, _ in layer_choices[i]:
                    for b in range(scaled_rem - c_extra + 1):
                        v = dp[b]
                        if v > neg_inf:
                            cand = v + gain
                            nb = b + c_extra
                            if cand > ndp[nb]:
                                ndp[nb] = cand
                                bt[nb] = (b, target_k)
                dp = ndp
                back.append(bt)
            best_b = max(range(scaled_rem + 1), key=lambda b: (dp[b], -b))
            cur_b = best_b
            for i in range(n_layers - 1, -1, -1):
                prev_b, chosen_k = back[i][cur_b]
                active[i] = chosen_k
                cur_b = prev_b
    else:
        # Fallback for very large budgets: greedy concave marginal-gain allocation with exact full-HBM promotion comparison.
        while remaining > 0:
            best_action: tuple[float, float, int, int, int] | None = None
            for i in range(n_layers):
                k = active[i]
                e_cnt = expert_counts[i]
                if k >= e_cnt:
                    continue
                cost = slot_costs[i]
                if k + 1 + spare_slots < e_cnt and cost <= remaining:
                    gain = sorted_counts[i][k]
                    density = gain / cost
                    cand = (density, gain, -i, k + 1, cost)
                    if best_action is None or cand > best_action:
                        best_action = cand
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


def count_expert_steps(steps: Iterable[tuple[torch.Tensor, int]], *, num_experts: int) -> torch.Tensor:
    """Count the steps that request each expert, as an int64 tensor shaped ``[layers, num_experts]``.

    Each step supplies CPU routed expert IDs shaped ``[layers, rows, top_k]`` in packed layer order and
    the number of leading rows that are valid. Several rows of a step can share one copy of an expert,
    so a step adds at most one to each count. Exclude shared experts.
    """
    import torch

    if type(num_experts) is not int or num_experts <= 0:
        raise ValueError("num_experts must be a positive integer")
    counts = None
    for step, (ids, valid_rows) in enumerate(steps):
        if not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"step {step} requires CPU int32 or int64 routed expert IDs")
        if ids.ndim != 3 or not ids.shape[0] or not ids.shape[2]:
            raise ValueError(f"step {step} requires IDs shaped [layers, rows, top_k]")
        layers, rows, _ = ids.shape
        if type(valid_rows) is not int or not 0 <= valid_rows <= rows:
            raise ValueError(f"step {step} has an invalid row count")
        if counts is None:
            counts = torch.zeros((layers, num_experts), dtype=torch.int64, device="cpu")
            used = torch.empty_like(counts, dtype=torch.bool)
        elif layers != counts.shape[0]:
            raise ValueError(f"step {step} has a different layer count")
        if not valid_rows:
            continue
        active = ids[:, :valid_rows].flatten(1).long()
        if active.min() < 0 or active.max() >= num_experts:
            raise ValueError(f"step {step} has an out-of-range routed expert ID")
        used.zero_().scatter_(1, active, True)
        counts.add_(used)
    if counts is None or not counts.any():
        raise ValueError("expected at least one valid row")
    return counts


def write_offload_placement(
    path: str | Path, counts: torch.Tensor, *, predictor: str | Path | None = None,
) -> None:
    """Write the startup placement that ``--offload-predictor-weights`` reads, ranked by ``counts``.

    Keeping an expert resident avoids its size in transfers for every step that requests it, so the bytes
    avoided per resident byte are that step count. The ranking therefore holds for experts of any size.
    Each layer's share of the pool is its share of all counts and does not depend on expert sizes.
    ``predictor`` names a learned predictor checkpoint whose other tensors are copied unchanged.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    if (
        not isinstance(counts, torch.Tensor) or counts.ndim != 2 or counts.dtype not in (torch.int32, torch.int64)
        or counts.numel() == 0 or counts.min() < 0 or not counts.any(dim=1).all()
    ):
        raise ValueError("expected int32 or int64 counts shaped [layers, experts], nonnegative with demand in every layer")
    path = Path(path)
    # Exports record the table by path, so different contents need a different path.
    if path.exists():
        raise FileExistsError(f"offload placement already exists: {path}")
    tensors, metadata = {}, {}
    if predictor is not None:
        with safe_open(str(predictor), framework="pt", device="cpu") as checkpoint:
            metadata = dict(checkpoint.metadata() or {})
            tensors = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
        # This digest ties the replaced table to one set of expert sizes.
        metadata.pop("rate_sha256", None)
    demand = counts.cpu().double().sum(dim=1)
    tensors["knapsack.layer_weights"] = (demand / demand.sum()).float()
    # A stable sort ranks the lower expert ID first when counts are equal.
    tensors["knapsack.priority_order"] = (
        counts.cpu().sort(dim=1, descending=True, stable=True).indices.to(torch.int32).contiguous()
    )
    save_file(tensors, str(path), metadata=metadata)
