# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The --record-draft-experts option and its attachment to every prepared DSpark drafter."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext
from ignition.planning import UsageError

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41 import bootstrap


def _parameters(command, *flags):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    args = parse_args([command, alias, "--mtp-draft-tokens", "7", *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    return params, ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint, command=command, world_size=1, root=params,
        defaults=model.recipe.parameters,
    )


def test_option_is_off_by_default_and_limited_to_uncompiled_debug_serve(tmp_path):
    path = str(tmp_path / "counts.safetensors")
    params, context = _parameters("debug-serve", "--no-compile", "--record-draft-experts", path)
    params.validate(context)
    assert params.record_draft_experts == path
    assert params.without_speculation().record_draft_experts is None
    assert _parameters("debug-serve")[0].record_draft_experts is None

    with pytest.raises(UsageError, match="debug-serve"):
        params.validate(replace(context, command="export"))
    with pytest.raises(UsageError, match="--no-compile"):
        replace(params, compiled_forwards=True).validate(context)
    with pytest.raises(UsageError, match="no such folder"):
        replace(params, record_draft_experts=str(tmp_path / "missing" / "x")).validate(context)
    for speculation in (None, replace(params.speculation, method="dfly2")):
        with pytest.raises(UsageError, match="DSpark"):
            replace(params, speculation=speculation).validate(context)


def test_every_prepared_drafter_is_recorded_only_when_asked(monkeypatch):
    monkeypatch.setattr(bootstrap, "PreparedDraft", lambda *a, **k: SimpleNamespace(layers=("layer",), kwargs=k))
    attached = []
    recorder = SimpleNamespace(attach=attached.append)
    draft = bootstrap._prepare_draft(draft_vocabulary_runtime="runtime", recorder=recorder)
    assert attached == [("layer",)] and "recorder" not in draft.kwargs
    bootstrap._prepare_draft(draft_vocabulary_runtime="runtime")
    assert len(attached) == 1
