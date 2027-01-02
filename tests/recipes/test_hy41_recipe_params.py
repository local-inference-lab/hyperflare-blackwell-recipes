# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash compile-option and sampling-range contracts (CPU only)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.recipes.hy41 import bootstrap
from hyperflare_recipes.recipes.hy41.recipe import RECIPE


def test_capture_forwards_gets_same_stream_pdl_compile_options(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))

    calls = []

    def fake_capture_forwards(forwards, signatures, **kwargs):
        calls.append((forwards, signatures, kwargs))
        return {"decode": "graph"}, {"decode": "compiled"}

    monkeypatch.setattr(bootstrap, "capture_forwards", fake_capture_forwards)
    config = SimpleNamespace(
        compile_decoder=True, kernel_cache=None, retain_graphs=True,
    )
    device = torch.device("cuda", 0)
    graphs, compiled = bootstrap._capture_forwards(
        {"decode": "fn"}, {"decode": "sig"},
        session="session", device=device, stream="stream", pool=42, config=config,
        materialize="materialize", core_storage="core", progress="progress",
    )
    assert graphs == {"decode": "graph"} and compiled == {"decode": "compiled"}
    assert len(calls) == 1
    forwards, signatures, kwargs = calls[0]
    assert forwards == {"decode": "fn"} and signatures == {"decode": "sig"}
    # PDL on CC >= 9, and max_autotune disabled: Inductor's max_autotune raises
    # NoValidChoicesError (0/34 template choices) on the real hy41 prefill graph.
    assert kwargs["compile_options"] == pdl_compile_options(
        device, base={"max_autotune": False}) == {
            "max_autotune": False, "triton.enable_pdl": True}
    assert kwargs["compile_decoder"] is True
    assert kwargs["collective"] is None and kwargs["coordinator"] is None
    assert kwargs["compile_kinds"] == (
        "prefill", "terminal_prefill", "decode", "resume", "init", "restore",
        "snapshot", "speculative", "vision")


def test_capture_forwards_omits_pdl_options_below_cc90(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 7))

    calls = []

    def fake_capture_forwards(forwards, signatures, **kwargs):
        calls.append(kwargs)
        return {}, {}

    monkeypatch.setattr(bootstrap, "capture_forwards", fake_capture_forwards)
    config = SimpleNamespace(compile_decoder=False, kernel_cache=None, retain_graphs=False)
    bootstrap._capture_forwards(
        {}, {}, session=None, device=torch.device("cuda", 0), stream=None, pool=None,
        config=config, materialize=None, core_storage=None,
    )
    # below CC 9 PDL is omitted, but max_autotune stays off on every device
    assert calls[0]["compile_options"] == {"max_autotune": False}


def test_recipe_declares_sampling_ranges_containing_defaults():
    defaults = RECIPE.sampling_defaults
    assert defaults.temperature == 0.9 and defaults.top_p == 1.0 and defaults.top_k == -1
    ranges = defaults.as_dict()["ranges"]
    assert ranges == {
        "temperature": {"min": 0.01, "max": 2.0},
        "top_p": {"min": 0.01, "max": 1.0},
    }
    # Every default sits inside its declared range (SamplingDefaults enforces this too).
    for name, bounds in ranges.items():
        assert bounds["min"] <= getattr(defaults, name) <= bounds["max"]


def test_direct_server_sampling_accepts_requested_values_within_ranges():
    from ignition.direct.server import _sampling

    defaults = RECIPE.sampling_defaults.as_dict()
    requested = _sampling({"temperature": 0.5, "top_p": 0.7}, defaults)
    assert requested.temperature == 0.5 and requested.top_p == 0.7
    clamped = _sampling({"temperature": 9.0, "top_p": 0.0}, defaults)
    assert clamped.temperature == 2.0 and clamped.top_p == 0.01


def test_vision_is_gated_off_when_the_engine_lacks_row_newline(monkeypatch, tmp_path):
    """Vision falls back to --language-model-only when the engine has no row_newline profile.

    The profile is submitted in NVIDIA/hyperflare-inference#1698; on the pinned
    ignition revision the default export must succeed text-only instead of failing
    closed inside image_processor_spec().
    """
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.errors import UsageError

    from hyperflare_recipes.recipes import _resolve
    from hyperflare_recipes.recipes.hy41 import recipe as hy41_recipe
    from hyperflare_recipes.recipes.hy41 import vision as hy41_vision

    only = (hy41_recipe.RECIPE,)
    model = _resolve("hy4.1-flash-exl3", None, recipes=only)
    cfg = tmp_path / "flare.toml"
    cfg.write_text("")
    configuration = Configuration.load(cfg)

    # 1) Engine without the profile: the default (vision declared, no explicit flag)
    #    resolves to language_model_only and no image slots.
    monkeypatch.setattr(hy41_vision, "engine_supports_row_newline", lambda: False)
    args = parse_args(["export", "hy4.1-flash-exl3"], recipes=only)
    params = preparation.resolve_parameters(model, args, configuration)
    assert params.vision is not None
    assert params.vision.language_model_only is True
    assert params.vision.image_concurrency is None

    # 2) An explicit --image-concurrency on such an engine is a usage error, not a
    #    silent downgrade.
    args = parse_args(["export", "hy4.1-flash-exl3", "--image-concurrency", "2"],
                      recipes=only)
    with pytest.raises(UsageError, match="row_newline"):
        preparation.resolve_parameters(model, args, configuration)

    # 3) With the profile present the vision group is left untouched.
    monkeypatch.setattr(hy41_vision, "engine_supports_row_newline", lambda: True)
    args = parse_args(["export", "hy4.1-flash-exl3"], recipes=only)
    params = preparation.resolve_parameters(model, args, configuration)
    assert params.vision is not None
    assert params.vision.language_model_only is False
    # The recipe object itself keeps the declared vision group (not mutated).
    assert hy41_recipe.RECIPE.parameters.vision is not None
