# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 chat template reasoning_effort mapping and think-off prefill."""

import json
from pathlib import Path

import jinja2
import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template


TEMPLATE = Path(__file__).resolve().parents[2] / "hyperflare_recipes/recipes/mistral5/assets/chat_template.jinja"


def _render(**kwargs) -> list[dict]:
    template = _compile_jinja_template(TEMPLATE.read_text().replace("{%- mark ns.segments | length -%}", ""))
    template.environment.filters.setdefault("fromjson", json.loads)
    return json.loads(template.render(**kwargs))


def _settings(segments: list[dict]) -> dict:
    for i, seg in enumerate(segments):
        if seg.get("allow_special") and seg.get("text") == "[MODEL_SETTINGS]":
            return json.loads(segments[i + 1]["text"])
    raise AssertionError("[MODEL_SETTINGS] segment not found")


def test_enable_thinking_false_prefills_empty_think_block():
    msgs = [{"role": "user", "content": "Reply with PONG."}]
    segments = _render(messages=msgs, enable_thinking=False, add_generation_prompt=True)
    assert _settings(segments)["reasoning_effort"] == "low"
    assert segments[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]


def test_reasoning_effort_none_prefills_empty_think_block():
    msgs = [{"role": "user", "content": "Reply with PONG."}]
    segments = _render(messages=msgs, reasoning_effort="none", add_generation_prompt=True)
    assert _settings(segments)["reasoning_effort"] == "low"
    assert segments[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]


def test_think_off_skips_prefill_when_add_generation_prompt_is_false():
    msgs = [{"role": "user", "content": "Reply with PONG."}]
    segments = _render(messages=msgs, enable_thinking=False, add_generation_prompt=False)
    assert _settings(segments)["reasoning_effort"] == "low"
    assert segments[-1] == {"text": "[/INST]", "allow_special": True}


def test_think_off_skips_prefill_when_add_generation_prompt_is_omitted():
    msgs = [{"role": "user", "content": "Reply with PONG."}]
    segments = _render(messages=msgs, enable_thinking=False)
    assert _settings(segments)["reasoning_effort"] == "low"
    assert segments[-1] == {"text": "[/INST]", "allow_special": True}


def test_think_off_skips_prefill_after_closed_assistant_or_trailing_system_turn():
    closed_assistant = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
    ]
    seg_asst = _render(messages=closed_assistant, enable_thinking=False, add_generation_prompt=True)
    assert seg_asst[-1] == {"text": "</s>", "allow_special": True}

    trailing_system = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "system", "content": "Stay brief."},
    ]
    seg_sys = _render(messages=trailing_system, enable_thinking=False, add_generation_prompt=True)
    assert seg_sys[-1] == {"text": "[/SYSTEM_PROMPT]", "allow_special": True}


def test_think_off_prefills_after_tool_result_turn():
    msgs = [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "22C"},
    ]
    segments = _render(messages=msgs, enable_thinking=False, add_generation_prompt=True)
    assert segments[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ],
)
def test_reasoning_effort_mapping_does_not_suppress_thinking(requested: str, expected: str):
    msgs = [{"role": "user", "content": "What is 17*19?"}]
    segments = _render(messages=msgs, reasoning_effort=requested, add_generation_prompt=True)
    assert _settings(segments)["reasoning_effort"] == expected
    assert segments[-1] == {"text": "[/INST]", "allow_special": True}


def test_default_reasoning_effort_is_high():
    msgs = [{"role": "user", "content": "Hello"}]
    segments = _render(messages=msgs, add_generation_prompt=True)
    assert _settings(segments)["reasoning_effort"] == "high"
    assert segments[-1] == {"text": "[/INST]", "allow_special": True}


def test_invalid_reasoning_effort_raises():
    msgs = [{"role": "user", "content": "Hello"}]
    with pytest.raises(jinja2.TemplateError, match="reasoning_effort must be one of"):
        _render(messages=msgs, reasoning_effort="ultra", add_generation_prompt=True)
