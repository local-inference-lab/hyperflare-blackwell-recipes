# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Convert NemoChonk's Tekken v15 vocabulary into a Hugging Face BPE tokenizer."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .config import VOCAB_SIZE

TEKKEN_VERSION = "v15"
NUM_SPECIAL_TOKENS = 1000

# Control tokens referenced by the Mistral v15 chat template and Helios frontend contract.
REQUIRED_CONTROL_TOKENS: dict[int, str] = {
    0: "<unk>",
    1: "<s>",
    2: "</s>",
    3: "[INST]",
    4: "[/INST]",
    5: "[AVAILABLE_TOOLS]",
    6: "[/AVAILABLE_TOOLS]",
    7: "[TOOL_RESULTS]",
    8: "[/TOOL_RESULTS]",
    9: "[TOOL_CALLS]",
    10: "[IMG]",
    11: "<pad>",
    12: "[IMG_BREAK]",
    13: "[IMG_END]",
    17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]",
    32: "[ARGS]",
    34: "[THINK]",
    35: "[/THINK]",
    36: "[MODEL_SETTINGS]",
    37: "[/MODEL_SETTINGS]",
}


def _bytes_to_unicode() -> dict[int, str]:
    """Return the bijective GPT-2 byte-to-Unicode lookup table for ByteLevel BPE."""
    visible = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = visible[:]
    offset = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(256 + offset)
            offset += 1
    return dict(zip(visible, (chr(code) for code in codepoints)))


def _resolve_tekken_path(snapshot: str | Path) -> Path:
    path = Path(snapshot)
    return path if path.is_file() else path / "tekken.json"


def load_tekken(snapshot: str | Path) -> dict[str, Any]:
    """Load the Tekken JSON definition from a checkpoint directory or file path."""
    path = _resolve_tekken_path(snapshot)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Tekken definition must be a JSON object")
    return data


def validate_tekken_metadata(
    data: Mapping[str, Any],
    *,
    expected_vocab_size: int | None = VOCAB_SIZE,
    expected_num_special: int | None = NUM_SPECIAL_TOKENS,
) -> tuple[str, int, int, list[tuple[int, str]]]:
    """Validate Tekken v15 configuration and control token assignments.

    Returns ``(pattern, vocab_size, num_special, ordered_special_tokens)`` where
    ``ordered_special_tokens`` lists ``(rank, token_str)`` in ascending rank order.
    """
    config = data.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Tekken definition is missing a config object")

    version = config.get("version")
    if version != TEKKEN_VERSION:
        raise ValueError(
            f"NemoChonk requires Tekken {TEKKEN_VERSION!r}, got {version!r}"
        )

    pattern = config.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Tekken configuration requires a nonempty regex pattern")

    vocab_size = config.get("default_vocab_size")
    num_special = config.get("default_num_special_tokens")
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"invalid Tekken default_vocab_size: {vocab_size!r}")
    if type(num_special) is not int or num_special <= 0 or num_special >= vocab_size:
        raise ValueError(
            f"invalid Tekken default_num_special_tokens: {num_special!r}"
        )

    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(
            f"NemoChonk requires vocabulary size {expected_vocab_size}, got {vocab_size}"
        )
    if expected_num_special is not None and num_special != expected_num_special:
        raise ValueError(
            f"NemoChonk requires {expected_num_special} special tokens, got {num_special}"
        )

    special_entries = data.get("special_tokens")
    if not isinstance(special_entries, list) or len(special_entries) != num_special:
        raise ValueError(
            f"Tekken special_tokens must contain {num_special} entries"
        )

    special_by_rank: dict[int, str] = {}
    seen_special_strs: set[str] = set()
    for entry in special_entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Tekken special_tokens entries must be objects")
        rank = entry.get("rank")
        token_str = entry.get("token_str")
        if type(rank) is not int or not 0 <= rank < num_special:
            raise ValueError(f"Tekken special token rank out of range: {rank!r}")
        if not isinstance(token_str, str) or not token_str:
            raise ValueError(
                f"Tekken special token at rank {rank} requires a nonempty token_str"
            )
        if rank in special_by_rank:
            raise ValueError(f"duplicate Tekken special token rank: {rank}")
        if token_str in seen_special_strs:
            raise ValueError(f"duplicate Tekken special token string: {token_str!r}")
        special_by_rank[rank] = token_str
        seen_special_strs.add(token_str)

    if len(special_by_rank) != num_special:
        raise ValueError("Tekken special token ranks must be contiguous from 0")

    for required_id, required_token in REQUIRED_CONTROL_TOKENS.items():
        actual = special_by_rank.get(required_id)
        if actual != required_token:
            raise ValueError(
                f"Tekken control token ID {required_id} must be {required_token!r}, "
                f"got {actual!r}"
            )

    ordered_special = [(rank, special_by_rank[rank]) for rank in range(num_special)]
    return pattern, vocab_size, num_special, ordered_special


def convert_tekken(
    data: Mapping[str, Any],
    *,
    expected_vocab_size: int | None = VOCAB_SIZE,
    expected_num_special: int | None = NUM_SPECIAL_TOKENS,
) -> Tokenizer:
    """Build a ByteLevel BPE Hugging Face Tokenizer from parsed Tekken v15 JSON.

    Every special token is placed in both ``model.vocab`` and ``added_tokens`` at
    its Tekken rank (``0..num_special - 1``) with ``special=True`` and
    ``normalized=False``. BPE merges include every valid binary split of each
    multi-byte vocabulary entry in ascending result-rank order, with
    ``ignore_merges=True``, so BPE encoding matches tiktoken rank-ordered merges.
    """
    pattern, vocab_size, num_special, ordered_special = validate_tekken_metadata(
        data,
        expected_vocab_size=expected_vocab_size,
        expected_num_special=expected_num_special,
    )
    inner_vocab_size = vocab_size - num_special

    raw_vocab = data.get("vocab")
    if not isinstance(raw_vocab, list) or len(raw_vocab) < inner_vocab_size:
        raise ValueError(
            f"Tekken vocab must contain at least {inner_vocab_size} BPE entries"
        )

    mergeable_ranks: dict[bytes, int] = {}
    bytes_by_rank: list[bytes | None] = [None] * inner_vocab_size
    for entry in raw_vocab[:inner_vocab_size]:
        if not isinstance(entry, Mapping):
            raise ValueError("Tekken vocab entries must be objects")
        rank = entry.get("rank")
        encoded_bytes = entry.get("token_bytes")
        if type(rank) is not int or not 0 <= rank < inner_vocab_size:
            raise ValueError(f"Tekken vocab rank out of range: {rank!r}")
        if not isinstance(encoded_bytes, str):
            raise ValueError(f"Tekken vocab rank {rank} is missing base64 token_bytes")
        token_bytes = base64.b64decode(encoded_bytes, validate=True)
        if not token_bytes:
            raise ValueError(f"Tekken vocab rank {rank} decodes to empty bytes")
        if bytes_by_rank[rank] is not None:
            raise ValueError(f"duplicate Tekken vocab rank: {rank}")
        if token_bytes in mergeable_ranks:
            raise ValueError(f"duplicate Tekken vocab bytes at rank {rank}")
        bytes_by_rank[rank] = token_bytes
        mergeable_ranks[token_bytes] = rank

    ordered_bytes: list[bytes] = []
    for rank, item in enumerate(bytes_by_rank):
        if item is None:
            raise ValueError(f"missing Tekken vocab rank {rank}")
        ordered_bytes.append(item)

    for byte in range(256):
        if bytes([byte]) not in mergeable_ranks:
            raise ValueError(
                f"Tekken vocab must contain all 256 single-byte tokens (missing byte {byte})"
            )

    byte_encoder = _bytes_to_unicode()
    encoded_pieces: dict[bytes, str] = {
        token_bytes: "".join(byte_encoder[b] for b in token_bytes)
        for token_bytes in ordered_bytes
    }

    vocab: dict[str, int] = {}
    for rank, token_str in ordered_special:
        vocab[token_str] = rank

    for rank, token_bytes in enumerate(ordered_bytes):
        piece = encoded_pieces[token_bytes]
        if piece in vocab:
            raise ValueError(
                f"Tekken BPE token at rank {rank} collides with existing vocabulary entry {piece!r}"
            )
        vocab[piece] = rank + num_special

    # Emit every valid binary split per vocabulary entry in ascending result-rank
    # order so Hugging Face BPE reproduces tiktoken's merge priority regardless of
    # the intermediate tokenization path taken by surrounding characters.
    merges: list[list[str]] = []
    for token_bytes in ordered_bytes:
        if len(token_bytes) == 1:
            continue
        local_splits: list[tuple[bytes, bytes]] = []
        for split_at in range(1, len(token_bytes)):
            left = token_bytes[:split_at]
            right = token_bytes[split_at:]
            if left in mergeable_ranks and right in mergeable_ranks:
                local_splits.append((left, right))
        local_splits.sort(
            key=lambda pair: (mergeable_ranks[pair[0]], mergeable_ranks[pair[1]])
        )
        for left, right in local_splits:
            merges.append([encoded_pieces[left], encoded_pieces[right]])

    added_tokens = [
        {
            "id": rank,
            "content": token_str,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for rank, token_str in ordered_special
    ]

    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    tokenizer_payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                byte_level,
            ],
        },
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }

    tokenizer = Tokenizer.from_str(json.dumps(tokenizer_payload, ensure_ascii=False))

    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise ValueError(
            f"converted tokenizer vocab size with added tokens is "
            f"{tokenizer.get_vocab_size(with_added_tokens=True)}, expected {vocab_size}"
        )
    if tokenizer.get_vocab_size(with_added_tokens=False) != vocab_size:
        raise ValueError(
            f"converted tokenizer base vocab size is "
            f"{tokenizer.get_vocab_size(with_added_tokens=False)}, expected {vocab_size}"
        )

    for token_id, token_str in REQUIRED_CONTROL_TOKENS.items():
        if tokenizer.token_to_id(token_str) != token_id:
            raise ValueError(
                f"converted tokenizer maps {token_str!r} to "
                f"{tokenizer.token_to_id(token_str)}, expected {token_id}"
            )
        if tokenizer.id_to_token(token_id) != token_str:
            raise ValueError(
                f"converted tokenizer maps ID {token_id} to "
                f"{tokenizer.id_to_token(token_id)!r}, expected {token_str!r}"
            )
        encoded_ids = tokenizer.encode(token_str, add_special_tokens=False).ids
        if encoded_ids != [token_id]:
            raise ValueError(
                f"converted tokenizer encodes {token_str!r} as {encoded_ids}, "
                f"expected [{token_id}]"
            )

    return tokenizer


def convert(snapshot: str | Path) -> Tokenizer:
    """Convert ``tekken.json`` from a NemoChonk checkpoint into a 262,144-vocab Tokenizer."""
    return convert_tekken(
        load_tekken(snapshot),
        expected_vocab_size=VOCAB_SIZE,
        expected_num_special=NUM_SPECIAL_TOKENS,
    )
