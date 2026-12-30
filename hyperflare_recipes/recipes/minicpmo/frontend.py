# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verified tokenizer, end-of-sequence IDs, and message-boundary chat template assets for MiniCPM-o 5.5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset

PATCH_PATH = Path(__file__).with_name("assets") / "chat_template.patch.json"


def chat_template_patch(source: bytes) -> Path:
    """Return the bundled boundary patch matching the checkpoint template SHA-256."""
    digest = hashlib.sha256(source).hexdigest()
    expected = json.loads(PATCH_PATH.read_text(encoding="utf-8"))["source_sha256"]
    if digest != expected:
        raise ValueError(
            f"checkpoint chat template does not match bundled MiniCPM-o 5.5 patch (sha256={digest})"
        )
    return PATCH_PATH


def chat_template_asset(snapshot: Path) -> dict[str, str]:
    """Load and annotate ``chat_template.jinja`` with root-level closed-turn boundary marks."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotated_template_asset(source, chat_template_patch(source))


def runtime_assets(snapshot: Path) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for Helios."""
    snapshot_dir = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot_dir / "tokenizer.json"),
        "chat_template": chat_template_asset(snapshot_dir),
    }


def resolve_eos_token_ids(snapshot: Path, model_config) -> list[int]:
    """Collect deduplicated end-of-sequence token IDs across model, generation, and tokenizer configs."""
    from tokenizers import Tokenizer

    snapshot_dir = Path(snapshot)
    collected: list[int] = []

    def append_ids(raw_value) -> None:
        if raw_value is None:
            return
        values = raw_value if isinstance(raw_value, (list, tuple)) else [raw_value]
        for entry in values:
            if type(entry) is int and entry >= 0 and entry not in collected:
                collected.append(entry)

    append_ids(model_config.text.get("eos_token_id"))
    gen_config_path = snapshot_dir / "generation_config.json"
    if gen_config_path.is_file():
        gen_raw = json.loads(gen_config_path.read_text(encoding="utf-8"))
        if isinstance(gen_raw, dict):
            append_ids(gen_raw.get("eos_token_id"))

    tok_path = snapshot_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.is_file() else None
    tok_config_path = snapshot_dir / "tokenizer_config.json"
    if tok_config_path.is_file() and tokenizer is not None:
        tok_raw = json.loads(tok_config_path.read_text(encoding="utf-8"))
        eos_text = tok_raw.get("eos_token") if isinstance(tok_raw, dict) else None
        if isinstance(eos_text, dict):
            eos_text = eos_text.get("content")
        if isinstance(eos_text, str) and eos_text:
            token_id = tokenizer.token_to_id(eos_text)
            if token_id is not None:
                append_ids(int(token_id))
    # MiniCPM-o terminates audio-conditioned and spoken assistant turns on `<|tts_eos|>`
    # alongside `<|im_end|>` and `<|endoftext|>` (`MiniCPMOPreTrainedModel.terminators`).
    if tokenizer is not None:
        tts_eos_id = tokenizer.token_to_id("<|tts_eos|>")
        if tts_eos_id is not None:
            append_ids(int(tts_eos_id))

    if not collected:
        raise ValueError(f"no end-of-sequence token IDs declared in {snapshot_dir}")
    return collected
