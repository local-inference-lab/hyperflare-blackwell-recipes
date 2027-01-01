# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verified frontend asset descriptors shared by model recipes."""

import hashlib
from pathlib import Path


def verified_file_asset(path: str | Path) -> dict[str, str]:
    """Describe a frontend asset file with its absolute path and SHA-256."""
    if isinstance(path, str) and not path:
        raise ValueError("frontend asset path must be nonempty")
    candidate = Path(path)
    absolute = candidate if candidate.is_absolute() else candidate.absolute()
    with absolute.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(absolute), "sha256": digest}


def verified_text_asset(text: str) -> dict[str, str]:
    """Describe an inline UTF-8 frontend asset with its SHA-256."""
    if not isinstance(text, str):
        raise TypeError("frontend asset text must be a string")
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def verified_chat_template_patch(source: bytes, patch_path: Path, *, label: str) -> Path:
    """Return ``patch_path`` when ``source`` matches its ``source_sha256`` digest."""
    import json

    digest = hashlib.sha256(source).hexdigest()
    expected = json.loads(patch_path.read_text(encoding="utf-8"))["source_sha256"]
    if digest != expected:
        raise ValueError(
            f"checkpoint chat template does not match bundled {label} patch (sha256={digest})"
        )
    return patch_path


def verified_chat_template_asset(snapshot: Path, patch_path: Path, *, label: str) -> dict[str, str]:
    """Load ``chat_template.jinja`` from ``snapshot`` and annotate closed-turn boundary marks."""
    from ignition.preparation.frontend import annotated_template_asset

    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotated_template_asset(
        source,
        verified_chat_template_patch(source, patch_path, label=label),
    )


def resolve_snapshot_eos_token_ids(
    snapshot: Path,
    raw_eos_token_id: object,
    *,
    extra_eos_tokens: tuple[str, ...] = (),
) -> list[int]:
    """Collect deduplicated end-of-sequence token IDs across model, generation, and tokenizer configs."""
    import json
    from tokenizers import Tokenizer

    snapshot_dir = Path(snapshot)
    collected: list[int] = []

    def append_ids(raw_value: object) -> None:
        if raw_value is None:
            return
        values = raw_value if isinstance(raw_value, (list, tuple)) else [raw_value]
        for entry in values:
            if type(entry) is int and entry >= 0 and entry not in collected:
                collected.append(entry)

    append_ids(raw_eos_token_id)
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

    if tokenizer is not None:
        for marker in extra_eos_tokens:
            token_id = tokenizer.token_to_id(marker)
            if token_id is not None:
                append_ids(int(token_id))

    if not collected:
        raise ValueError(f"no end-of-sequence token IDs declared in {snapshot_dir}")
    return collected
