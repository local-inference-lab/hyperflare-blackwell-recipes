# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Voxtral frontend settings, Tekken v7 tokenizer verification, and inline runtime assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperflare_recipes.components.frontend_assets import verified_text_asset
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import tokenizer_settings

from .config import AUDIO_TOKEN_ID, BEGIN_AUDIO_TOKEN_ID, TRANSCRIBE_TOKEN_ID
from .tokenizer import VOCABULARY, convert_with_config

EOS_TOKEN_IDS: tuple[int, ...] = (2,)

CONTROL_TOKEN_IDS: dict[str, int] = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "[INST]": 3,
    "[/INST]": 4,
    "<pad>": 11,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[AUDIO]": AUDIO_TOKEN_ID,
    "[BEGIN_AUDIO]": BEGIN_AUDIO_TOKEN_ID,
    "[TRANSCRIBE]": TRANSCRIBE_TOKEN_ID,
}

_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "chat_template.jinja"


def chat_template_text() -> str:
    """Return the TokenSegments chat template body with leading SPDX comment headers removed."""
    raw = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    text = raw.lstrip()
    while text.startswith("{#"):
        end = text.find("#}")
        if end < 0:
            raise ValueError(f"{_CHAT_TEMPLATE_PATH}: unterminated leading Jinja comment")
        text = text[end + 2 :].lstrip("\r\n")
    if not text:
        raise ValueError(f"{_CHAT_TEMPLATE_PATH}: chat template body is empty")
    return text


def verify_tokenizer(tokenizer) -> None:
    """Verify Tekken v7 converted tokenizer vocabulary size and required control token IDs."""
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    if vocab_size != VOCABULARY:
        raise ValueError(f"Voxtral tokenizer vocabulary size must be {VOCABULARY}, got {vocab_size}")
    for token_str, expected_id in CONTROL_TOKEN_IDS.items():
        actual_id = tokenizer.token_to_id(token_str)
        if actual_id != expected_id:
            raise ValueError(
                f"Voxtral control token {token_str!r} must map to ID {expected_id}, got {actual_id!r}"
            )


def prepare(
    snapshot: str | Path,
    *,
    converted: tuple[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build verified Helios FrontendSettings from ``tekken.json``."""
    snapshot_path = Path(snapshot)
    tokenizer, tok_config = convert_with_config(snapshot_path) if converted is None else converted
    verify_tokenizer(tokenizer)
    return {
        "tokenizer": tokenizer_settings(tok_config),
        "eos_token_ids": list(EOS_TOKEN_IDS),
        "template_encoding": int(p.TEMPLATE_TOKEN_SEGMENTS),
    }


def runtime_assets(
    snapshot: str | Path,
    *,
    tokenizer: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return verified inline ``tokenizer`` and ``chat_template`` assets for Helios export."""
    snapshot_path = Path(snapshot)
    if tokenizer is None:
        tokenizer, _ = convert_with_config(snapshot_path)
    verify_tokenizer(tokenizer)
    return {
        "tokenizer": verified_text_asset(tokenizer.to_str(pretty=False)),
        "chat_template": verified_text_asset(chat_template_text()),
    }
