# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline Tekken v7 to Hugging Face ``tokenizer.json`` converter for Voxtral."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, processors
from tokenizers.models import BPE

from .config import DEFAULT_CONTEXT

VOCABULARY = 131_072
EXPECTED_NUM_SPECIAL_TOKENS = 1_000


def _bytes_to_unicode() -> dict[int, str]:
    """Return the canonical GPT-2 invertible bijection from bytes 0..255 to Unicode."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    offset = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + offset)
            offset += 1
    return {byte: chr(code) for byte, code in zip(bs, cs, strict=True)}


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()


def _encode_token_bytes(raw: bytes) -> str:
    return "".join(_BYTE_ENCODER[b] for b in raw)


def _resolve_tekken_path(snapshot: str | Path) -> Path:
    path = Path(snapshot)
    return path / "tekken.json" if path.is_dir() else path


def _load_tekken_payload(snapshot: str | Path) -> dict[str, Any]:
    tekken_path = _resolve_tekken_path(snapshot)
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{tekken_path}: expected a JSON object")
    for key in ("config", "vocab", "special_tokens"):
        if key not in data:
            raise ValueError(f"{tekken_path}: missing required key {key!r}")
    return data


def _parse_tekken_v7_tables(
    data: Mapping[str, Any],
) -> tuple[str, int, int, list[dict[str, Any]], dict[bytes, int]]:
    cfg = data["config"]
    if not isinstance(cfg, Mapping):
        raise ValueError("Tekken config must be a JSON object")
    version = cfg.get("version")
    if version != "v7":
        raise ValueError(f"Voxtral requires Tekken v7 tokenizer, got version={version!r}")
    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Tekken v7 config requires a nonempty regex pattern")
    vocab_size = int(cfg["default_vocab_size"])
    num_special = int(cfg["default_num_special_tokens"])
    if vocab_size != VOCABULARY or num_special != EXPECTED_NUM_SPECIAL_TOKENS:
        raise ValueError(
            f"Voxtral Tekken v7 expects default_vocab_size={VOCABULARY} and "
            f"default_num_special_tokens={EXPECTED_NUM_SPECIAL_TOKENS}, got {vocab_size} and {num_special}"
        )

    special_tokens = list(data["special_tokens"])
    if len(special_tokens) < num_special:
        raise ValueError(
            f"Tekken v7 special_tokens count {len(special_tokens)} is smaller than "
            f"default_num_special_tokens={num_special}"
        )
    special_tokens = sorted(special_tokens, key=lambda entry: int(entry["rank"]))[:num_special]
    seen_special: set[str] = set()
    for expected_rank, entry in enumerate(special_tokens):
        rank = int(entry["rank"])
        token_str = entry.get("token_str")
        if rank != expected_rank or not isinstance(token_str, str) or not token_str:
            raise ValueError(f"Invalid or non-contiguous Tekken v7 special token entry: {entry!r}")
        if token_str in seen_special:
            raise ValueError(f"Duplicate Tekken v7 special token {token_str!r}")
        seen_special.add(token_str)

    # Tekken v7 stores 150,000 BPE entries; mistral_common truncates to default_vocab_size - num_special (130,072).
    expected_bpe = vocab_size - num_special
    raw_vocab = data["vocab"]
    if len(raw_vocab) < expected_bpe:
        raise ValueError(
            f"Tekken v7 vocab count {len(raw_vocab)} is smaller than vocab_size - num_special ({expected_bpe})"
        )
    bpe_ranks: dict[bytes, int] = {}
    for expected_rank, entry in enumerate(raw_vocab[:expected_bpe]):
        rank = int(entry["rank"])
        if rank != expected_rank:
            raise ValueError(
                f"Tekken v7 BPE vocabulary ranks must be contiguous; expected {expected_rank}, got {rank}"
            )
        token_bytes = base64.b64decode(entry["token_bytes"], validate=True)
        if token_bytes in bpe_ranks:
            raise ValueError(f"Duplicate Tekken v7 BPE byte sequence at rank {rank}")
        if rank < 256 and token_bytes != bytes([rank]):
            raise ValueError(f"Tekken v7 base byte rank {rank} must map to byte 0x{rank:02x}")
        bpe_ranks[token_bytes] = rank
    return pattern, vocab_size, num_special, special_tokens, bpe_ranks


def build_tokenizer_config(
    data: Mapping[str, Any],
    *,
    model_max_length: int = DEFAULT_CONTEXT,
) -> dict[str, Any]:
    """Build a Hugging Face ``tokenizer_config.json`` dictionary for Tekken v7."""
    _, _, _, special_tokens, _ = _parse_tekken_v7_tables(data)
    added_tokens_decoder: dict[str, dict[str, Any]] = {}
    for entry in special_tokens:
        rank = int(entry["rank"])
        added_tokens_decoder[str(rank)] = {
            "content": entry["token_str"],
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": bool(entry.get("is_control", True)),
        }
    return {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": special_tokens[1]["token_str"],
        "eos_token": special_tokens[2]["token_str"],
        "unk_token": special_tokens[0]["token_str"],
        "pad_token": special_tokens[11]["token_str"],
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": int(model_max_length),
        "tekken_version": data["config"].get("version"),
        "added_tokens_decoder": added_tokens_decoder,
    }


def convert_with_config(
    snapshot: str | Path,
    *,
    model_max_length: int = DEFAULT_CONTEXT,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Convert Voxtral ``tekken.json`` (Tekken v7) into a native Hugging Face ``Tokenizer`` and config dict.

    Special tokens retain IDs ``0..999`` and the first ``130,072`` Tekken BPE
    ranks map to IDs ``1000..131071`` matching ``mistral_common``.
    """
    data = _load_tekken_payload(snapshot)
    pattern, vocab_size, num_special, special_tokens, bpe_ranks = _parse_tekken_v7_tables(data)

    vocab: dict[str, int] = {}
    for entry in special_tokens:
        vocab[entry["token_str"]] = int(entry["rank"])

    merges_ranked: list[tuple[bytes, bytes, int]] = []
    for raw_bytes, rank in bpe_ranks.items():
        encoded = _encode_token_bytes(raw_bytes)
        if encoded in vocab:
            raise ValueError(f"Tekken v7 BPE token {encoded!r} collides with special token ID {vocab[encoded]}")
        vocab[encoded] = rank + num_special
        if len(raw_bytes) == 1:
            continue
        local_splits: list[tuple[bytes, bytes, int]] = []
        for split in range(1, len(raw_bytes)):
            left, right = raw_bytes[:split], raw_bytes[split:]
            if left in bpe_ranks and right in bpe_ranks:
                local_splits.append((left, right, rank))
        local_splits.sort(key=lambda item: (bpe_ranks[item[0]], bpe_ranks[item[1]]))
        merges_ranked.extend(local_splits)

    merges_ranked.sort(key=lambda item: item[2])
    merges = [(_encode_token_bytes(left), _encode_token_bytes(right)) for left, right, _ in merges_ranked]

    tokenizer = Tokenizer(BPE(vocab, merges, fuse_unk=False, ignore_merges=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.add_tokens(
        [
            AddedToken(
                entry["token_str"],
                normalized=False,
                special=bool(entry.get("is_control", True)),
            )
            for entry in special_tokens
        ]
    )

    if tokenizer.get_vocab_size(with_added_tokens=True) != vocab_size:
        raise ValueError(
            f"Converted Voxtral tokenizer vocab size {tokenizer.get_vocab_size(with_added_tokens=True)} "
            f"differs from expected {vocab_size}"
        )
    for entry in special_tokens:
        rank = int(entry["rank"])
        if tokenizer.token_to_id(entry["token_str"]) != rank:
            raise ValueError(f"Converted Voxtral tokenizer failed to preserve special token ID {rank}")
    for byte in range(256):
        encoded_byte = _BYTE_ENCODER[byte]
        if tokenizer.token_to_id(encoded_byte) != num_special + byte:
            raise ValueError(f"Converted Voxtral tokenizer failed to preserve raw byte token ID {num_special + byte}")

    return tokenizer, build_tokenizer_config(data, model_max_length=model_max_length)


def convert(snapshot: str | Path) -> Tokenizer:
    """Convert Voxtral ``tekken.json`` into a native Hugging Face ``Tokenizer``."""
    tokenizer, _ = convert_with_config(snapshot)
    return tokenizer
