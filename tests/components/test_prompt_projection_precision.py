# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prompt-scoring vocabulary tiles honor the caller's output precision."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prompt_projection_and_reduction_share_requested_dtype(monkeypatch, dtype):
    observed = []

    class Projection:
        def __init__(self, source, weight, output, **kwargs):
            assert weight.dtype == torch.bfloat16
            observed.append(("projection", output.dtype))
            self.shape, self.dtype = tuple(output.shape), output.dtype

        def functional(self, *, session):
            return self

        def __call__(self, source):
            assert source.dtype == torch.bfloat16
            return torch.zeros(self.shape, dtype=self.dtype)

    class Reduction:
        def __init__(self, logits, *args, **kwargs):
            observed.append(("reduction", logits.dtype))
            self.dtype = logits.dtype

        def functional(self, *, session):
            return self

        def __call__(self, logits):
            assert logits.dtype == self.dtype

    monkeypatch.setattr(prompt_logprobs, "UnquantizedProjection", Projection)
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", Reduction)
    owner = SimpleNamespace(
        outputs=SimpleNamespace(
            targets=torch.zeros(9, dtype=torch.int32),
            values=torch.zeros(9, 4),
        ),
        frame=torch.zeros(1, dtype=torch.int32),
        rank=0,
        runtime=None,
    )
    source = torch.zeros(9, 128, dtype=torch.bfloat16)
    weight = torch.zeros(64, 128, dtype=torch.bfloat16)
    operation = prompt_logprobs.PromptScoring.prepare(
        owner,
        source,
        weight,
        vocabulary=64,
        session=None,
        coordinator=None,
        name="prompt-head",
        logits_dtype=dtype,
    )
    operation(source)
    assert observed == [("projection", dtype), ("reduction", dtype)]


@pytest.mark.parametrize(
    "has_activation_scale,expected_mode",
    [(False, "a16"), (True, "auto")],
)
def test_prompt_scoring_selects_a16_only_for_uncalibrated_nvfp4_head(
    monkeypatch, has_activation_scale, expected_mode
):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components import linear

    seen_modes = []

    class Projection:
        def __init__(self, source, weight, output, *, activation_mode, **kwargs):
            seen_modes.append(activation_mode)
            self.shape, self.dtype = tuple(output.shape), output.dtype

        def functional(self, *, session):
            return self

        def __call__(self, source):
            return torch.zeros(self.shape, dtype=self.dtype)

    class Reduction:
        def __init__(self, logits, *args, **kwargs):
            self.dtype = logits.dtype

        def functional(self, *, session):
            return self

        def __call__(self, logits):
            pass

    monkeypatch.setattr(prompt_logprobs, "QuantizedProjection", Projection)
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", Reduction)
    owner = SimpleNamespace(
        outputs=SimpleNamespace(
            targets=torch.zeros(9, dtype=torch.int32),
            values=torch.zeros(9, 4),
        ),
        frame=torch.zeros(1, dtype=torch.int32),
        rank=0,
        runtime=None,
    )
    source = torch.zeros(9, 128, dtype=torch.bfloat16)
    weight = NVFP4LinearWeight(
        values=torch.zeros((64, 64), dtype=torch.uint8),
        scale_mma=torch.ones((64, 8), dtype=torch.float8_e4m3fn),
        global_scale=torch.ones(1, dtype=torch.float32),
        global_scale_kind="multiplier",
        in_features=128,
        out_features=64,
        activation_global_scale=torch.ones(1, dtype=torch.float32) if has_activation_scale else None,
    )
    prompt_logprobs.PromptScoring.prepare(
        owner,
        source,
        weight,
        vocabulary=64,
        session=SimpleNamespace(native_dense_activations=True),
        coordinator=None,
        name="prompt-head",
    )
    assert seen_modes == [expected_mode]

    # Direct QuantizedProjection(activation_mode="auto") still rejects uncalibrated NVFP4 under
    # native_dense_activations rather than silently overriding explicit caller behavior.
    if not has_activation_scale:
        with pytest.raises(ValueError, match="native NVFP4 dense activations require an activation global scale"):
            linear.QuantizedProjection(
                source,
                weight,
                torch.zeros(9, 64, dtype=torch.bfloat16),
                session=SimpleNamespace(native_dense_activations=True),
                name="direct-head",
                activation_mode="auto",
            )
