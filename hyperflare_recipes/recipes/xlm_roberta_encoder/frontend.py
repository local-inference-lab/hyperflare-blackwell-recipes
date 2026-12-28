# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios EncodeFrontend contract and tokenizer assets for XLM-RoBERTa-Large."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation import contract as c
from ignition.preparation.frontend import PromptEncoder, prepare_frontend

from .config import XlmrEncoderConfig


def frontend_contract(cfg: XlmrEncoderConfig) -> dict:
    """Declarative EncodeFrontend framing matching HF XLMRobertaTokenizer bit-for-bit."""
    if cfg.mode == "embed":
        return c.encode_frontend(
            single_prefix_tokens=(cfg.bos_token_id,),
            single_suffix_tokens=(cfg.eos_token_id,),
            allow_pretokenized=True,
        )
    # HF XLMRobertaTokenizer(query, doc) -> <s> query </s></s> doc </s>
    return c.encode_frontend(
        pair_prefix_tokens=(cfg.bos_token_id,),
        pair_query_prefix_tokens=(),
        pair_doc_prefix_tokens=(cfg.eos_token_id, cfg.eos_token_id),
        pair_suffix_tokens=(cfg.eos_token_id,),
        default_instruction="",
        allow_pretokenized=False,
    )


def runtime_assets(snapshot: Path) -> dict[str, dict]:
    """Bundle verified tokenizer.json from snapshot."""
    tok_path = Path(snapshot) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {snapshot}")
    return {"tokenizer": verified_file_asset(tok_path)}


def prepare(snapshot: Path) -> dict:
    """Build serialized Helios FrontendSettings for raw-text encode-only tokenization."""
    return prepare_frontend(
        snapshot,
        eos_token_ids=(),
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=True,
    )
