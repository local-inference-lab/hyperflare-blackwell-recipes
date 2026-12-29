# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi tool results retain their call names alongside standalone messages."""

import json
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template


@pytest.mark.parametrize("recipe", ["kimi3", "kimi31"])
@pytest.mark.parametrize("order", ["xa", "bax"])
def test_mixed_tool_results_keep_matched_names(recipe, order):
    path = Path(__file__).resolve().parents[2] / "hyperflare_recipes/recipes" / recipe / "assets/chat_template.jinja"
    template = _compile_jinja_template(path.read_text().replace("{%- mark ns.segments | length -%}", ""))
    calls = [{"id": key, "function": {"name": name, "arguments": {}}}
             for key, name in [("a", "crop"), ("b", "resize")] if key in order]
    results = {
        "a": {"role": "tool", "tool_call_id": "a", "content": "Cropped"},
        "b": {"role": "tool", "tool_call_id": "b", "content": "Resized"},
        "x": {"role": "tool", "name": "inbox", "content": "Delivery"},
    }
    messages = [{"role": "assistant", "content": "", "tool_calls": calls}, *(results[key] for key in order)]
    segments = json.loads(template.render(messages=messages, add_generation_prompt=True))
    text = "".join(segment["text"] for segment in segments)
    names = {"a": "crop", "b": "resize", "x": "inbox"}
    for index, key in enumerate(order, 1):
        assert f'tool="{names[key]}" index="{index}"<|sep|>{results[key]["content"]}' in text
