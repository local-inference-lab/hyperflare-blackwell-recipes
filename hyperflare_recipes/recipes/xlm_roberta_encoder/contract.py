# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios ServingContract declaration for stateless XLM-RoBERTa-Large ENCODE cores."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import XlmrEncoderConfig
from .frontend import frontend_contract


def prepare(signatures, cfg: XlmrEncoderConfig) -> dict:
    """Declare stateless zero-KV ModelContract for XLM-R embedder or cross-encoder reranker."""
    enc_inputs = c.encode_inputs()
    # XLM-RoBERTa pads tokens with pad_token_id (1) and offsets positions by pad_token_id + 1 (2).
    enc_inputs["token_ids"] = c.binding(
        "token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN, padding=cfg.pad_token_id
    )
    enc_inputs["prompt_positions"] = c.binding(
        "prompt_positions", p.PROMPT_POSITION, p.PACKED_TOKEN, offset=cfg.pad_token_id + 1, padding=0
    )
    enc_inputs["query_lengths"] = c.binding(
        "query_lengths", p.QUERY_LENGTH, p.SUBMISSION_ROW, padding=0
    )
    enc_inputs["row_generations"] = c.binding(
        "row_generations", p.REQUEST_GENERATION, p.SUBMISSION_ROW, padding=0
    )

    out_kind = p.EMBEDDING_F32 if cfg.mode == "embed" else p.SCORE_F32
    outputs = {
        name: [c.output_binding(sig.output_bindings[0].buffer_name, out_kind)]
        for name, sig in signatures.items()
    }
    graphs = c.graph_contracts(
        signatures,
        {"encode": enc_inputs},
        continuation=None,
        outputs=outputs,
    )
    return c.model_contract(
        vocabulary=0,
        input_vocabulary=cfg.vocab_size,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graphs,
        frontend=frontend_contract(cfg),
    )
