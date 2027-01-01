# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared per-step sampling grammar bindings for exported serving contracts."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS

SAMPLING_GRAMMAR_MASK_BUFFER = "sampling_grammar_mask"
SAMPLING_GRAMMAR_ENABLED_BUFFER = "sampling_grammar_enabled"
SAMPLING_GRAMMAR_INPUTS = (
    SAMPLING_GRAMMAR_MASK_BUFFER,
    SAMPLING_GRAMMAR_ENABLED_BUFFER,
)
SAMPLING_GRAMMAR_GRAPH_KINDS = TEXT_FORWARD_GRAPH_KINDS


def bind_sampling_grammar_contract(inputs: dict[str, dict[str, dict]]) -> None:
    """Attach per-step `ValueSource::GRAMMAR_ENABLED` bindings to every sampling graph kind."""
    for kind, kind_inputs in inputs.items():
        if kind in SAMPLING_GRAMMAR_GRAPH_KINDS:
            kind_inputs[SAMPLING_GRAMMAR_ENABLED_BUFFER] = c.binding(
                SAMPLING_GRAMMAR_ENABLED_BUFFER,
                p.GRAMMAR_ENABLED,
                p.REQUEST_ROW,
            )
