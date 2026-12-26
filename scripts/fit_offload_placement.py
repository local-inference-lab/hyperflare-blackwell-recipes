# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fit TrellisMX startup placement and score static misses on disjoint routing statistics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperflare_recipes.components.offload_placement import PlacementProfile, rate_digest


def read_extents(directory):
    manifest = json.loads((directory / "extents_manifest.json").read_bytes())
    world = manifest["world_size"]
    atoms = manifest.get("atoms_per_expert", 1)
    if world not in (1, 2) or (world == 2 and atoms != 1) or manifest["format"] not in (
        "canonical_trellismx_v1", "trellismx_p8_rate_grouped",
    ):
        raise ValueError("expected TP1 TrellisMX extents or one extent per expert on a TP2 rank")
    shape = manifest["num_layers"], manifest["num_experts"]
    sizes = manifest["rate_bytes"]
    if len(set(sizes)) != len(sizes) or any(type(n) is not int or n <= 0 or n % 4096 for n in sizes):
        raise ValueError("expected distinct positive 4 KiB aligned rate sizes")
    records = struct.iter_unpack("<IIQQ", (directory / "directory.bin").read_bytes())
    lengths = np.array([r[3] for r in records], dtype=np.int64).reshape(*shape, atoms)
    if np.any(lengths != lengths[:, :, :1]) or int(lengths.sum()) != manifest["total_model_bytes"]:
        raise ValueError("extent lengths disagree with the TrellisMX manifest")
    expert_bytes = lengths.sum(axis=2)
    rates = [[sizes.index(n) for n in row] for row in expert_bytes.tolist()]
    # The profile describes full experts. Both the pool budget and transfer costs are per rank.
    digest = rate_digest([world * size for size in sizes], rates)
    return expert_bytes, digest, manifest["sidecar_manifest_sha256"], max(sizes)


def read_stats(path, sizes, sidecar):
    counts = np.zeros_like(sizes)
    tokens = 0
    prompts = set()
    bound = np.iinfo(np.int64).max // int(sizes.sum())
    with path.open() as records:
        for line in records:
            row = json.loads(line)
            if row["sidecar_manifest_sha256"] != sidecar or not re.fullmatch("[0-9a-f]{64}", sidecar):
                raise ValueError("routing statistics must come from the same sidecar")
            hashes = row["prompt_sha256"]
            if not isinstance(hashes, list) or not hashes or any(
                not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes
            ):
                raise ValueError("expected SHA-256 of every source prompt")
            prompts.update(hashes)
            if type(row["tokens"]) is not int or row["tokens"] <= 0:
                raise ValueError("expected a positive emitted token count")
            tokens += row["tokens"]
            block = np.asarray(row["counts"], dtype=object)
            if block.shape != sizes.shape or any(type(n) is not int or n < 0 for n in block.flat):
                raise ValueError("expected nonnegative integer counts for each layer and expert")
            if np.any(block > bound - counts):
                raise ValueError("counts too large for 64-bit byte totals")
            counts += block.astype(np.int64)
    if not counts.any():
        raise ValueError("empty routing statistics")
    return counts, tokens, prompts


def select_experts(sizes, counts, budget):
    """Maximize static training bytes covered. For each size, only frequency prefixes matter."""
    classes = np.unique(sizes)
    unit = math.gcd(*map(int, classes))
    cap = budget // unit
    scores = np.zeros(cap + 1, dtype=np.int64)
    choices = []
    for size in classes:
        indices = np.flatnonzero(sizes == size)
        ranked = indices[np.argsort(-counts.flat[indices], kind="stable")]
        step = int(size) // unit
        take = np.zeros(cap + 1, dtype=np.int32)
        previous = scores.copy()
        saved = 0
        for n, index in enumerate(ranked[:cap // step], 1):
            saved += size * counts.flat[index]
            cost = n * step
            candidate = previous[:-cost] + saved
            better = candidate > scores[cost:]
            np.copyto(scores[cost:], candidate, where=better)
            np.copyto(take[cost:], n, where=better)
        choices.append((step, ranked, take))

    mask = np.zeros_like(counts, dtype=bool)
    for step, ranked, take in reversed(choices):
        n = int(take[cap])
        mask.flat[ranked[:n]] = True
        cap -= n * step
    return mask


def startup(sizes, weights, order, budget):
    """Replay directory_init.cu's VRAM budget and slack passes before RAM placement."""
    total = np.cumsum(weights, dtype=np.float32)[-1]
    limits = (np.asarray(weights, np.float32) / total).astype(np.float64) * budget
    resident = np.zeros_like(sizes, dtype=bool)
    left = budget
    for sweep in range(5):
        for layer, row in enumerate(order):
            remaining = int(limits[layer]) if not sweep else left
            for expert in row:
                size = int(sizes[layer, expert])
                if not resident[layer, expert] and size <= min(left, remaining):
                    resident[layer, expert] = True
                    remaining -= size
                    left -= size
                    if sweep:
                        break
    return resident


def fit(extents, train, heldout, pool_bytes, bypass_slots, output, predictor=None, shares_only=False):
    sizes, digest, sidecar, largest = read_extents(extents)
    budget = pool_bytes - largest * bypass_slots
    if bypass_slots <= 0 or budget < int(sizes.min()) or pool_bytes >= sizes.sum():
        raise ValueError("expected a partially resident pool with space for persistent experts and bypass slots")
    counts, _, training = read_stats(train, sizes, sidecar)
    validation, tokens, testing = read_stats(heldout, sizes, sidecar)
    if training & testing:
        raise ValueError("prompt overlap between training and validation")

    selected = select_experts(sizes, counts, budget)
    payload = {
        "format": "trellismx-placement-v1",
        "rate_sha256": digest,
        "layer_weights": np.maximum(1, (selected * sizes).sum(axis=1)).tolist(),
        "priority_order": np.lexsort((-counts, ~selected)).tolist(),
    }
    layers, experts = sizes.shape
    base_weights = np.full(layers, 1 / layers, np.float32)
    base_order = np.tile(np.arange(experts), (layers, 1))
    if predictor is not None:
        from safetensors import safe_open

        with safe_open(predictor, framework="np") as source:
            base_weights = source.get_tensor("knapsack.layer_weights").astype(np.float32)
            base_order = source.get_tensor("knapsack.priority_order")
        if (base_weights.shape != (layers,) or not np.isfinite(base_weights).all() or np.any(base_weights <= 0)
                or base_order.dtype.kind not in "iu" or base_order.shape != sizes.shape
                or not np.all(np.sort(base_order) == np.arange(experts))):
            raise ValueError("invalid predictor placement")
    if shares_only:
        payload["priority_order"] = base_order.tolist()

    with output.open("x") as dest:
        json.dump(payload, dest, separators=(",", ":"))
    profile = PlacementProfile.read(output)

    def score(weights, order):
        mask = startup(sizes, weights, order, budget)
        return {
            "slots": int(mask.sum()),
            "layer_bytes": (mask * sizes).sum(axis=1).tolist(),
            "training_miss_bytes": int((counts * sizes)[~mask].sum()),
            "heldout_miss_bytes": int((validation * sizes)[~mask].sum()),
        }

    return {
        "profile_sha256": profile.sha256,
        "rate_sha256": digest,
        "persistent_bytes": budget,
        "training_prompts": len(training),
        "heldout_prompts": len(testing),
        "heldout_tokens": tokens,
        "static_training_min_miss_bytes": int((counts * sizes)[~selected].sum()),
        "baseline": "predictor" if predictor else "uniform-identity",
        "baseline_static": score(base_weights, base_order),
        "shares_static": score(profile.layer_weights, base_order),
        "fit_static": score(profile.layer_weights, profile.priority_order),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extents", "train", "heldout", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pool-bytes", required=True, type=int, help="mapped pool per rank including bypass")
    parser.add_argument("--bypass-slots", type=int, default=128)
    parser.add_argument("--predictor", type=Path, help="published safetensors baseline; default: uniform and identity")
    parser.add_argument("--shares-only", action="store_true",
                        help="use global knapsack layer shares with the baseline expert order")
    print(json.dumps(fit(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
