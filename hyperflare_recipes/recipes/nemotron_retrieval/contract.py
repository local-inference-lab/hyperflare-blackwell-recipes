# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Helios ServingContract declaration for multimodal Nemotron-3.5 ENCODE + VISION cores."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    NemotronRetrievalConfig,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
)
from .frontend import frontend_contract


def prepare(
    signatures,
    cfg: NemotronRetrievalConfig,
    *,
    feature_slots: int,
    vision_caps: tuple[int, ...] = VISION_PATCH_CAPACITIES,
) -> dict:
    """Declare stateless zero-KV ModelContract with both ENCODE and VISION graphs."""
    enc_inputs = c.encode_inputs()
    enc_inputs["token_ids"] = c.binding(
        "token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN, padding=cfg.pad_token_id
    )
    enc_inputs["prompt_positions"] = c.binding(
        "prompt_positions", p.PROMPT_POSITION, p.PACKED_TOKEN, offset=0, padding=0
    )
    enc_inputs["query_lengths"] = c.binding(
        "query_lengths", p.QUERY_LENGTH, p.SUBMISSION_ROW, padding=0
    )
    enc_inputs["row_generations"] = c.binding(
        "row_generations", p.REQUEST_GENERATION, p.SUBMISSION_ROW, padding=0
    )
    enc_inputs["vision_feature_slots"] = c.binding(
        "vision_feature_slots", p.IMAGE_FEATURE_SLOT, p.SUBMISSION_ROW, padding=-1
    )

    vision_fields = {
        field
        for sig in signatures.values()
        if sig.kind == "vision"
        for field in sig.inputs
    }
    vis_inputs = c.vision_inputs(vision_fields)

    out_kind = p.EMBEDDING_F32 if cfg.mode == "embed" else p.SCORE_F32
    outputs = {
        name: [c.output_binding(sig.output_bindings[0].buffer_name, out_kind)]
        for name, sig in signatures.items()
        if sig.kind == "encode"
    }
    graphs = c.graph_contracts(
        signatures,
        {"encode": enc_inputs, "vision": vis_inputs},
        continuation=None,
        outputs=outputs,
    )
    vision = dict(
        features_per_request=VISION_FEATURES_PER_REQUEST,
        max_images=VISION_MAX_IMAGES,
        patches_per_feature=cfg.vision.patches_per_feature,
        patch_capacities=list(vision_caps),
        patch_features=cfg.vision.patch_features,
        feature_slots=feature_slots,
    )
    return c.model_contract(
        vocabulary=0,
        input_vocabulary=cfg.vocab_size,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graphs,
        vision=vision,
        frontend=frontend_contract(cfg),
    )
