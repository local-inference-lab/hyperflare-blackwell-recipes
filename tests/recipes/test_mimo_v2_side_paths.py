# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo's resume, maintenance, and vision paths satisfy the prepared-forward contract."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.recipes.mimo_v2.vision import FEATURES
from hyperflare_recipes.recipes.mimo_v2.vision_state import PreparedVisionGeneration


def test_resume_owns_its_lifecycle_without_decoder_state():
    """The shared resume samples saved hidden rows, not decoder per-call outputs."""
    # Resume reads the continuation pool's saved hidden rows, so it exposes no
    # release_outputs protocol; its lifecycle is the shared component's own.
    assert not hasattr(PreparedResume, "release_outputs")


def test_maintenance_owns_its_lifecycle_without_decoder_state():
    """The shared maintenance transfers state through the pool layout alone."""
    assert not hasattr(PreparedMaintenance, "release_outputs")


def test_vision_generation_carries_only_native_uploads():
    """The wrapper's call reads no packed request metadata and owns no decoder lifecycle."""
    call = inspect.signature(PreparedVisionGeneration.__call__).parameters
    assert set(call) <= {"self"}
    assert not hasattr(PreparedVisionGeneration, "release_outputs")
    init = inspect.signature(PreparedVisionGeneration.__init__)
    for parameter in ("encoder", "state", "completion", "frame", "sequence"):
        assert parameter in init.parameters, parameter


class RecordingPublication:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def __call__(self, output, num_features, errors):
        self.calls.append((output, num_features, errors))


class FakeEncoder:
    def __init__(self, capacity, features):
        self.capacity = capacity
        self.inputs = SimpleNamespace(
            vision_slot=torch.zeros(1, dtype=torch.int32),
            vision_num_patches=torch.tensor((capacity,)),
            vision_num_features=torch.tensor((features,)),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32),
            vision_generation=torch.zeros(1, dtype=torch.int64),
            vision_cu_seqlens=torch.tensor((0, capacity), dtype=torch.int32),
            vision_column_indices=torch.arange(features, dtype=torch.int32),
            vision_row_indices=torch.arange(features, dtype=torch.int32),
            vision_pixel_values=torch.randn((capacity, 1536)),
            vision_position_ids=torch.arange(capacity)[:, None].repeat(1, 2))
        self.received = []

    def __call__(self, patches, positions, columns, rows, cu):
        self.received.append((patches, positions, columns, rows, cu))
        # The encoder emits one feature row per four patches.
        return torch.zeros((patches.shape[0] // 4, FEATURES))


def vision_generation(monkeypatch, *, features=2, capacity=8):
    state = SimpleNamespace(
        requests=SimpleNamespace(capacity=4, generation=torch.zeros(4, dtype=torch.int64),
                                 status=torch.ones(4, dtype=torch.int32)),
        generation=torch.zeros(4, dtype=torch.int64), count=torch.zeros(4, dtype=torch.int32),
        feature_slot=torch.zeros(1, dtype=torch.int64), arena=torch.zeros((4, FEATURES)))
    encoder = FakeEncoder(capacity, features)
    completion = SimpleNamespace(records=torch.zeros(1, dtype=torch.int32))
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr("hyperflare_recipes.recipes.mimo_v2.vision_state.PreparedFeaturePublication",
                        RecordingPublication)
        wrapper = PreparedVisionGeneration(encoder, state, completion, None, None)
    return wrapper, encoder, state


def test_vision_generation_validates_uploads_copies_them_and_publishes(monkeypatch):
    """Valid uploads reach the functional encoder per call and publish without retained buffers."""
    wrapper, encoder, state = vision_generation(monkeypatch)
    assert not hasattr(wrapper, "errors")
    wrapper()
    assert len(encoder.received) == 1 and not wrapper.publish.calls[0][2].any()
    patches, positions, columns, rows, cu = encoder.received[0]
    assert patches.dtype == torch.bfloat16
    assert torch.equal(patches, encoder.inputs.vision_pixel_values.to(torch.bfloat16))
    assert torch.equal(positions, encoder.inputs.vision_position_ids)
    assert torch.equal(columns, encoder.inputs.vision_column_indices)
    assert torch.equal(rows, encoder.inputs.vision_row_indices)
    assert torch.equal(cu, encoder.inputs.vision_cu_seqlens)
    # The publication receives invocation-local output, feature count, and error flag.
    output, num_features, errors = wrapper.publish.calls[0]
    assert output.shape == (2, FEATURES)
    assert num_features.item() == 2 and errors.item() == 0 and errors.dtype == torch.int32


def test_vision_generation_flags_inconsistent_upload_counts(monkeypatch):
    """An upload whose patch count does not match its feature count sets the error flag."""
    wrapper, encoder, state = vision_generation(monkeypatch, features=2)
    encoder.inputs.vision_num_features.fill_(3)
    wrapper()
    assert len(encoder.received) == 1
    patches, positions, _, _, cu = encoder.received[0]
    output, num_features, errors = wrapper.publish.calls[0]
    assert errors.item() == 1
    # The encoder receives zeroed patches/positions/cu and zero feature count for the invalid upload.
    assert not patches.any() and not positions.any() and not cu.any() and num_features.item() == 0
