# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Validated startup tables for variable-size expert offload."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct


def rate_digest(rate_bytes: Sequence[int], expert_rates: Sequence[Sequence[int]]) -> str:
    """Hash the ordered byte sizes and the packer's local rate indices, in layer order."""
    payload = json.dumps([rate_bytes, expert_rates], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class PlacementProfile:
    sha256: str
    rate_sha256: str
    layer_weights: tuple[float, ...]
    priority_order: tuple[tuple[int, ...], ...]

    @classmethod
    def read(cls, path: str | Path) -> PlacementProfile:
        raw = Path(path).expanduser().read_bytes()
        obj = json.loads(raw)
        if not isinstance(obj, dict) or obj.keys() != {"format", "rate_sha256", "layer_weights", "priority_order"}:
            raise ValueError("expected format, rate_sha256, layer_weights and priority_order")
        if obj["format"] != "trellismx-placement-v1":
            raise ValueError("unsupported placement format")
        digest = obj["rate_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid rate_sha256")
        weights = obj["layer_weights"]
        if not isinstance(weights, list) or not weights or any(
            type(w) not in (int, float) or not 0 < w < math.inf for w in weights
        ):
            raise ValueError("layer_weights must be finite and positive")
        try:
            total = math.fsum(weights)
        except OverflowError as exc:
            raise ValueError("layer_weights sum overflows") from exc
        normalized = tuple(struct.unpack("<f", struct.pack("<f", w / total))[0] for w in weights)
        if min(normalized) <= 0:
            raise ValueError("layer_weights must remain positive in FP32")
        order = obj["priority_order"]
        if not isinstance(order, list) or len(order) != len(weights) or not isinstance(order[0], list):
            raise ValueError("expected one priority_order per layer")
        expected = list(range(len(order[0])))
        if not expected or any(
            not isinstance(row, list) or any(type(e) is not int for e in row) or sorted(row) != expected
            for row in order
        ):
            raise ValueError("each priority_order row must be a permutation of the expert IDs")
        return cls(hashlib.sha256(raw).hexdigest(), digest, normalized, tuple(map(tuple, order)))

    def check_rates(
        self, rate_bytes: Sequence[int], expert_rates: Sequence[Sequence[int]], *, world_size: int = 1,
    ) -> None:
        """Match full expert sizes in the profile against equal intermediate slices on each rank."""
        if len(expert_rates) != len(self.layer_weights) or any(
            len(row) != len(self.priority_order[0]) for row in expert_rates
        ):
            raise ValueError("placement dimensions do not match the packed experts")
        if rate_digest(tuple(size * world_size for size in rate_bytes), expert_rates) != self.rate_sha256:
            raise ValueError("placement rate_sha256 does not match the packed experts")
