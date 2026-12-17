# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the FishOmni recipe frontend, token geometry, and registration."""

from __future__ import annotations

import hashlib
import pytest

from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.fish_omni.config import (
    AUDIO_FRAME_CAPACITIES,
    AUDIO_FEATURES_PER_REQUEST,
    AUDIO_MEL_BINS,
    AUDIO_PAD_TOKEN_ID,
    fish_omni_output_tokens,
)
from hyperflare_recipes.recipes.fish_omni.frontend import (
    FISH_OMNI_AUDIO_SETTINGS,
    FRONTEND,
    _fish_template_asset,
)


_SAMPLE_TEMPLATE = """\
{%- if messages[0].role == 'system' -%}
<|im_start|>system
{{ messages[0].content }}<|im_end|>
{%- endif -%}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages %}
    {%- if message.content is iterable %}
        {%- for item in message.content %}
            {%- if 'image' in item %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- endif %}
"""


@pytest.mark.parametrize(
    ("num_frames", "expected_tokens"),
    [
        (0, 0),
        (1, 1),
        (2, 1),
        (8, 1),
        (9, 2),
        (97, 13),
        (99, 13),
        (100, 13),
        (101, 14),
        (199, 26),
        (200, 26),
        (201, 27),
        (500, 65),
        (3000, 390),
    ],
)
def test_fish_omni_output_tokens_matches_chunked_conv2d_geometry(num_frames: int, expected_tokens: int):
    assert fish_omni_output_tokens(num_frames) == expected_tokens


def test_fish_omni_frame_bucket_capacities_fit_feature_budget():
    assert AUDIO_FRAME_CAPACITIES == (100, 500, 3000)
    assert [fish_omni_output_tokens(cap) for cap in AUDIO_FRAME_CAPACITIES] == [13, 65, 390]
    assert fish_omni_output_tokens(AUDIO_FRAME_CAPACITIES[-1]) == AUDIO_FEATURES_PER_REQUEST


def test_fish_template_asset_injects_audio_branch_and_marks():
    asset = _fish_template_asset(_SAMPLE_TEMPLATE.encode("utf-8"))
    rendered = asset["text"]
    assert hashlib.sha256(rendered.encode("utf-8")).hexdigest() == asset["sha256"]
    assert "<|audio_start|><|audio_pad|><|audio_end|>" in rendered
    assert rendered.index("<|audio_pad|>") < rendered.index("{%- elif 'text' in item %}")
    assert rendered.count("{%- mark -%}") == 2
    assert "{%- mark -%}{%- set ns = namespace(multi_step_tool=true" in rendered
    assert "{%- mark -%}{%- endfor %}\n{%- if add_generation_prompt %}" in rendered

    # Idempotent when already annotated
    second = _fish_template_asset(rendered.encode("utf-8"))
    assert second == asset


def test_fish_template_asset_rejects_drifted_template():
    with pytest.raises(ValueError, match="text content branch"):
        _fish_template_asset(b"{%- for message in messages %}{%- endfor %}")
    missing_sys = _SAMPLE_TEMPLATE.replace("{%- set ns = namespace(multi_step_tool=true", "{%- set x = 1")
    with pytest.raises(ValueError, match="post-system anchor"):
        _fish_template_asset(missing_sys.encode("utf-8"))


def test_fish_omni_frontend_contract_and_registration():
    assert any(recipe.name == "fish_omni" for recipe in recipes())
    cfg = FISH_OMNI_AUDIO_SETTINGS["fish_omni"]
    assert cfg["sample_rate_hz"] == 16000
    assert cfg["n_mels"] == AUDIO_MEL_BINS == 128
    assert cfg["max_audio_tokens"] == AUDIO_FEATURES_PER_REQUEST == 390
    assert FRONTEND["audio_tokens"] == {"feature_token": AUDIO_PAD_TOKEN_ID}
