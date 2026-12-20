# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for QuantizedProjection bias numeric metadata recording."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import linear
from ignition.preparation.tensor_metadata import NumericStorage


@dataclass(frozen=True)
class _FakeQuery:
    workspace_form: str = "provided"
    workspace_nbytes: int | None = None


def test_quantized_projection_records_bias_as_numeric(monkeypatch):
    bias = torch.zeros(16, dtype=torch.bfloat16)
    source = torch.zeros((4, 32), dtype=torch.bfloat16)
    output = torch.zeros((4, 16), dtype=torch.bfloat16)
    weight = SimpleNamespace(out_features=16, in_features=32, activation_global_scale=None)

    fake_plan = SimpleNamespace(
        request=lambda **kwargs: SimpleNamespace(**kwargs),
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
    )
    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda device: False)
    monkeypatch.setattr(linear.blockscaled, "query_from_call", lambda *args, **kwargs: _FakeQuery())
    monkeypatch.setattr(linear.blockscaled, "plan", lambda query: fake_plan)
    monkeypatch.setattr(linear.blockscaled, "validate_bias", lambda *args, **kwargs: None)
    monkeypatch.setattr(linear.blockscaled, "weight_parts", lambda w: (torch.zeros(1), torch.zeros(1), None, None))
    monkeypatch.setattr(linear, "declare", lambda session, requests: None)
    monkeypatch.setattr(linear, "register_finalizer", lambda *args, **kwargs: None)

    with NumericStorage() as storage:
        linear.QuantizedProjection(
            source,
            weight,
            output,
            session=SimpleNamespace(native_dense_activations=False),
            name="vision.fc1",
            workspace=None,
            activation_mode="a16",
            bias=bias,
        )
        ranges = storage.ranges()
    assert any(start <= bias.data_ptr() and bias.data_ptr() + bias.nbytes <= end for start, end in ranges)


def test_quantized_projection_rejected_bias_does_not_record_numeric(monkeypatch):
    bias = torch.zeros(8, dtype=torch.bfloat16)
    source = torch.zeros((4, 32), dtype=torch.bfloat16)
    output = torch.zeros((4, 16), dtype=torch.bfloat16)
    weight = SimpleNamespace(out_features=16, in_features=32, activation_global_scale=None)

    def _reject_bias(*args, **kwargs):
        raise ValueError("bias shape mismatch")

    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda device: False)
    monkeypatch.setattr(linear.blockscaled, "validate_bias", _reject_bias)

    with NumericStorage() as storage:
        with pytest.raises(ValueError, match="bias shape mismatch"):
            linear.QuantizedProjection(
                source,
                weight,
                output,
                session=SimpleNamespace(native_dense_activations=False),
                name="vision.fc1",
                workspace=None,
                activation_mode="a16",
                bias=bias,
            )
        ranges = storage.ranges()
    assert not any(start <= bias.data_ptr() and bias.data_ptr() + bias.nbytes <= end for start, end in ranges)
