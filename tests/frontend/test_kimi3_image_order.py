# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 image segments identify their sources even when tool results move."""

import json
from pathlib import Path

from transformers.utils.chat_template_utils import _compile_jinja_template


TEMPLATE = Path(__file__).resolve().parents[2] / "hyperflare_recipes/recipes/kimi3/assets/chat_template.jinja"


def test_images_follow_tool_results_in_call_order():
    # Helios numbers images before rendering. Its boundary marks emit no text.
    template = _compile_jinja_template(TEMPLATE.read_text().replace("{%- mark ns.segments | length -%}", ""))
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Original"}, {"type": "image", "image_index": 0}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "crop", "arguments": {}}},
            {"id": "b", "function": {"name": "resize", "arguments": {}}},
        ]},
        {"role": "tool", "tool_call_id": "b", "content": [
            {"type": "text", "text": "Resized"}, {"type": "image", "image_index": 1}]},
        {"role": "tool", "tool_call_id": "a", "content": [
            {"type": "text", "text": "Cropped"}, {"type": "image", "image_index": 2}]},
    ]
    segments = json.loads(template.render(messages=messages, add_generation_prompt=True))
    images = [(segments[i - 1]["text"], segment.get("image_index"))
              for i, segment in enumerate(segments) if segment["allow_special"] and segment["text"] == "<|media_pad|>"]
    assert images == [("Original", 0), ("Cropped", 2), ("Resized", 1)]
