# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Frontend tokenizer verification and inline runtime assets for LLaDA3.0-Live Thinker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hyperflare_recipes.components.frontend_assets import verified_text_asset
from ignition.preparation.frontend import tokenizer_settings

from .config import LLaDA3LiveConfig, resolve_thinker_dir

DEFAULT_CHAT_TEMPLATE = """\
{%- macro content_text(content, role="user") -%}
{%- if content is string -%}{{- content.replace('<audio>', '<|audio_start|><|audio_pad|><|audio_end|>') if role == 'user' else content -}}
{%- elif content is not none -%}
{%- for block in content -%}
{%- if block is string -%}{{- block.replace('<audio>', '<|audio_start|><|audio_pad|><|audio_end|>') if role == 'user' else block -}}
{%- elif block.type == 'audio' or 'audio' in block or 'audio_url' in block -%}{{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
{%- elif block.type == 'image' or 'image' in block or 'image_url' in block -%}{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
{%- elif block.type == 'video' or 'video' in block -%}{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
{%- elif block.type == 'text' -%}{%- set text = block.text if block.text is defined else block.value -%}{{- text.replace('<audio>', '<|audio_start|><|audio_pad|><|audio_end|>') if role == 'user' else text -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
{%- set thinking = enable_thinking if enable_thinking is defined else false -%}
{%- if tools -%}
{{- '<|im_start|>system\\n' -}}
{%- if messages and messages[0].role == 'system' -%}{{- content_text(messages[0].content, "system") -}}{%- endif -%}
{{- '\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>' -}}
{%- for tool in tools -%}{{- '\\n' + (tool | tojson) -}}{%- endfor -%}
{{- '\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{"name": <function-name>, "arguments": <args-json-object>}\\n</tool_call><|im_end|>\\n' -}}
{%- endif -%}
{%- mark -%}
{%- for message in messages -%}
{%- if not (tools and loop.first and message.role == 'system') -%}
{%- set content = content_text(message.content, message.role) -%}
{%- if message.role == 'tool' -%}
{%- if loop.first or messages[loop.index0-1].role != 'tool' -%}{{- '<|im_start|>user\\n' -}}{%- else -%}{{- '\\n' -}}{%- endif -%}
{{- '<tool_response>\\n' + content + '\\n</tool_response>' -}}
{%- if loop.last or messages[loop.index0+1].role != 'tool' -%}{{- '<|im_end|>\\n' -}}{%- endif -%}
{%- elif message.role == 'assistant' -%}
{{- '<|im_start|>assistant\\n' -}}
{%- set reason = message.reasoning_content if message.reasoning_content is defined and message.reasoning_content is string else '' -%}
{%- if '</think>' in content -%}
{%- if not reason -%}{%- set reason = content.split('</think>')[0].split('<think>')[-1].strip('\\n') -%}{%- endif -%}
{%- set content = content.split('</think>',1)[-1].lstrip('\\n') -%}
{%- endif -%}
{%- if reason -%}{{- '<think>\\n' + reason + '\\n</think>\\n\\n' -}}{%- endif -%}
{{- content -}}
{%- if message.tool_calls -%}
{%- for call in message.tool_calls -%}
{%- if (loop.first and content) or not loop.first -%}{{- '\\n' -}}{%- endif -%}
{%- set call = call.function if call.function is defined else call -%}
{{- '<tool_call>\\n{"name": ' + (call.name | tojson) + ', "arguments": ' -}}
{%- set arguments = call.arguments if call.arguments is defined else {} -%}
{{- arguments if arguments is string else (arguments | tojson) -}}
{{- '}\\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- elif message.role in ['system','user'] -%}
{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' -}}
{%- else -%}{{- raise_exception('Unsupported role: ' + message.role) -}}
{%- endif -%}
{%- endif -%}
{%- mark -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n' -}}
{%- if thinking -%}{{- '<think>\\n' -}}{%- endif -%}
{%- endif -%}
"""


def chat_template_text(thinker_dir: Path) -> str:
    """Read ``chat_template.jinja`` from the Thinker checkpoint directory, stripping ``{% generation %}`` tags and annotating Helios message-boundary marks."""
    tpl_path = thinker_dir / "chat_template.jinja"
    if not tpl_path.is_file():
        return DEFAULT_CHAT_TEMPLATE
    raw = tpl_path.read_text(encoding="utf-8")
    cleaned = raw.replace("{% generation %}", "").replace("{% endgeneration %}", "")
    if "{%- mark -%}" not in cleaned and "{% mark %}" not in cleaned:
        loop_hdr = "{%- for message in messages -%}"
        loop_ftr = "{%- endfor -%}\n{%- if add_generation_prompt -%}"
        if loop_hdr not in cleaned or loop_ftr not in cleaned:
            raise ValueError("unexpected LLaDA3.0-Live Thinker chat_template.jinja structure for mark annotation")
        cleaned = cleaned.replace(loop_hdr, "{%- mark -%}" + loop_hdr, 1)
        cleaned = cleaned.replace(loop_ftr, "{%- mark -%}" + loop_ftr, 1)
    return cleaned


def prepare_frontend_settings(
    snapshot: str | Path,
    config: LLaDA3LiveConfig,
) -> dict[str, Any]:
    """Build Helios ``FrontendSettings`` from ``thinker/tokenizer_config.json``."""
    thinker_dir = resolve_thinker_dir(snapshot)
    tok_cfg_path = thinker_dir / "tokenizer_config.json"
    tok_cfg = (
        json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if tok_cfg_path.is_file()
        else {
            "bos_token": "<|startoftext|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
        }
    )
    return {
        "tokenizer": tokenizer_settings(tok_cfg),
        "eos_token_ids": list(config.eos_token_ids),
    }


def runtime_assets(
    snapshot: str | Path,
    config: LLaDA3LiveConfig,
) -> dict[str, dict[str, Any]]:
    """Return verified inline ``tokenizer`` and ``chat_template`` assets for Helios export."""
    from tokenizers import Tokenizer

    thinker_dir = resolve_thinker_dir(snapshot)
    tok_path = thinker_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing Thinker tokenizer.json at {tok_path}")
    tok_text = tok_path.read_text(encoding="utf-8")
    tok = Tokenizer.from_str(tok_text)
    audio_id = tok.token_to_id("<|audio_pad|>")
    if audio_id != config.audio_token_id:
        raise ValueError(
            f"Thinker tokenizer <|audio_pad|> ID {audio_id!r} disagrees with config audio_token_id={config.audio_token_id}"
        )
    for required in ("<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<think>", "</think>"):
        if tok.token_to_id(required) is None:
            raise ValueError(f"Thinker tokenizer is missing required control token {required!r}")
    return {
        "tokenizer": verified_text_asset(tok_text),
        "chat_template": verified_text_asset(chat_template_text(thinker_dir)),
    }


def resolve_rejected_visual_tokens(snapshot: str | Path, vocab_size: int) -> list[int]:
    """Return unsupported image/video placeholder token IDs present in ``tokenizer.json``."""
    from tokenizers import Tokenizer

    thinker_dir = resolve_thinker_dir(snapshot)
    tok_path = thinker_dir / "tokenizer.json"
    if not tok_path.is_file():
        return []
    tok = Tokenizer.from_file(str(tok_path))
    rejected: list[int] = []
    for name in (
        "<|image_pad|>",
        "<|video_start|>",
        "<|video_end|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ):
        tid = tok.token_to_id(name)
        if tid is not None and 0 <= tid < vocab_size:
            rejected.append(int(tid))
    return sorted(set(rejected))
