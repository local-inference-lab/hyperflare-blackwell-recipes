# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Routed experts split between GPU memory and mapped host memory, for layers that are always addressable."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from ignition.preparation.rebuild_manifest import weight_container


def select_resident_experts(counts: torch.Tensor, resident: int, *, top_k: int) -> tuple[tuple[int, ...], ...]:
    """Return each layer's most requested experts, ``resident`` in total, as ascending expert IDs.

    ``counts`` holds how often each expert was requested, shaped ``[layers, experts]``. All layers
    compete in one ranking, because every expert here has the same size. Equal counts keep the lower
    layer and then the lower ID. Both sides of a split layer need at least ``top_k`` experts.
    """
    if (not isinstance(counts, torch.Tensor) or counts.ndim != 2 or counts.numel() == 0
            or counts.dtype not in (torch.int32, torch.int64) or bool((counts < 0).any())):
        raise ValueError("expert counts must be nonnegative int32 or int64 values shaped [layers, experts]")
    layers, experts = counts.shape
    if type(resident) is not int or not 0 < resident < layers * experts:
        raise ValueError(f"resident experts must be between 1 and {layers * experts - 1}")
    if not bool(counts.any(dim=1).all()):
        raise ValueError("expert counts need at least one request in every layer")
    order = counts.cpu().long().flatten().sort(descending=True, stable=True).indices[:resident].tolist()
    selected = [[] for _ in range(layers)]
    for index in sorted(order):
        selected[index // experts].append(index % experts)
    for layer, kept in enumerate(selected):
        if len(kept) < top_k or 0 < experts - len(kept) < top_k:
            raise ValueError(
                f"layer {layer} would keep {len(kept)} of {experts} experts on the GPU; "
                f"keep all of them, or leave at least {top_k} on each side"
            )
    return tuple(map(tuple, selected))


def load_expert_counts(path) -> torch.Tensor:
    """Read the ``expert_counts`` tensor, shaped ``[layers, experts]``, from a safetensors file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if "expert_counts" not in handle.keys():
            raise ValueError("the file has no expert_counts tensor")
        return handle.get_tensor("expert_counts")


def bank_order(resident: Sequence[int], experts: int) -> tuple[int, ...]:
    """Return expert IDs with the resident ones first and the host-mapped ones after them."""
    kept = set(resident)
    if len(kept) != len(resident) or not kept or not kept <= set(range(experts)):
        raise ValueError("resident experts must be unique IDs within the layer")
    return (*resident, *(i for i in range(experts) if i not in kept))


@weight_container(("resident", "host"))
@dataclass(frozen=True)
class SplitExperts:
    """Two prepared expert banks. Routed IDs below ``resident.num_experts`` select the GPU bank."""

    resident: object
    host: object

    @property
    def num_experts(self) -> int:
        return self.resident.num_experts + self.host.num_experts


class PreparedSplitRoutedExperts:
    """Run both banks of a split layer with the same routes and add their outputs.

    A bank skips every route whose ID is outside its own range, so the host bank reads no weights
    unless a route selects one of its experts. The router must emit IDs in ``bank_order``.
    """

    def __init__(self, source, experts: SplitExperts, ids, weights, output, *, name: str, **kwargs):
        from hyperflare_recipes.components.moe import PreparedRoutedExperts

        if any(kwargs.get(key) is not None for key in ("router", "route_output", "a_scales")):
            raise ValueError("split experts require separate routing, weighted outputs and unquantized inputs")
        self.experts = experts
        self.boundary = experts.resident.num_experts
        self.num_experts = experts.num_experts
        self.banks = (
            PreparedRoutedExperts(source, experts.resident, ids, weights, output, name=name, **kwargs),
            PreparedRoutedExperts(source, experts.host, ids, weights, output, name=name + ".host",
                                  host_mapped_weights=True, **kwargs),
        )

    @property
    def plan(self):
        return self.banks[0].plan

    @property
    def bank_plans(self):
        """Every plan that runs on the caller's stream."""
        return tuple(p for bank in self.banks for p in (bank.plan, bank.scale_plan) if p is not None)

    @property
    def output_layout(self):
        return self.banks[0].output_layout

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        return all(getattr(bank, "accepts_prequant_mxfp8", False) for bank in self.banks)

    def functional(self, *, session):
        for bank in self.banks:
            bank.functional(session=session)
        return self

    def __call__(self, source, ids, weights, *, router_logits=None, selected_logits=None, image_mask=None,
                 prequant_a_values=None, prequant_a_scales=None):
        if any(bank.output is not None for bank in self.banks):
            raise RuntimeError("split experts run only after functional preparation")
        inputs = dict(prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales)
        resident, host = self.banks
        # Resident IDs turn negative for the host bank, and padding IDs stay negative.
        return torch.add(resident(source, ids, weights, **inputs), host(source, ids - self.boundary, weights, **inputs))
