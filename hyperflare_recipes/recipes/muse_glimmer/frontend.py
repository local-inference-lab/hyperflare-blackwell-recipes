# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipient-header prompt syntax, reasoning_effort template patching, and ATEM tools for Muse-Glimmer."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    annotated_template_asset,
    prepare_frontend as _prepare_frontend,
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset

FRONTEND = c.frontend(
    tools=p.ATEM,
    assistant_marker="<|start|>assistant",
    message_end_markers=["<|eom|>", "<|eot|>"],
    prefix_boundary=None,
)
FRONTEND["reasoning"] = dict(
    kind=p.RECIPIENT_HEADERS,
    open="<|start|>assistant to=self<|message|>",
    close="<|eom|>",
    wrapping_newlines=0,
    terminal_markers=[],
)

_REQUIRED_TOKENS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|start|>": 200022,
    "<|message|>": 200023,
}


def prepare_frontend(snapshot: str | Path, *, eos_token_ids) -> dict:
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for marker, expected in _REQUIRED_TOKENS.items():
        if tokenizer.token_to_id(marker) != expected:
            raise ValueError(f"Muse-Glimmer requires {marker} token ID {expected}")
    eos_ids = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if 200007 in eos_ids:
        raise ValueError("Muse-Glimmer <|eom|> is an internal message boundary")
    return _prepare_frontend(snapshot, eos_token_ids=list(dict.fromkeys([*eos_ids, 200001, 200008])))


def template_asset(snapshot: str | Path) -> dict:
    """Replace training-only generation spans for MiniJinja and apply verified message marks."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    opening, closing = b"{%- generation %}", b"{%- endgeneration %}"
    if source.count(opening) != 1 or source.count(closing) != 1:
        raise ValueError("Muse-Glimmer chat template must contain one assistant generation span")
    stripped = source.replace(opening, b"{%- if true %}").replace(closing, b"{%- endif %}")
    return annotated_template_asset(
        stripped,
        Path(__file__).with_name("assets") / "chat_template.patch.json",
    )


def runtime_assets(snapshot: str | Path) -> dict:
    snapshot = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": template_asset(snapshot),
    }
