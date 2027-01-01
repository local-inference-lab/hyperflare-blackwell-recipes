# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, and frontend syntax."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.sampling_grammar import bind_sampling_grammar_contract

from hyperflare_recipes.components.steering import bind_steering_contract

VOCABULARY = 248320
INPUT_VOCABULARY = 248320
FEATURE_TOKEN = 248056
VIDEO_FEATURE_TOKEN = 248057
PATCH_CAPACITIES = (256, 1024, 4096, 16384)
VISION = {'features_per_request': 16384, 'max_images': 4, 'patches_per_feature': 4,
          'patch_capacities': list(PATCH_CAPACITIES)}


def frontend(vision=True):
    """Qwen chat markers; with ``vision``, Qwen image preparation and feature placement."""
    images = {}
    if vision:
        images = dict(
            image_tokens=dict(
                feature_token=FEATURE_TOKEN,
                video_feature_token=VIDEO_FEATURE_TOKEN,
                span=None,
            ),
            image_preparation=p.QWEN_IMAGE_PREPARATION,
            image_layout=p.QWEN_IMAGE_LAYOUT,
        )
    return c.frontend(tools=p.QWEN_CODER, wrapping_newlines=1, terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n", message_end_markers=["<|im_end|>"],
        prefix_boundary=c.prefix_boundary(["system", "developer"], append_role="user", minimum_messages=0,
            required_start="<|im_start|>system\n", required_marker="<|im_end|>"),
        position_dimensions=3 if vision else 0, **images)


FRONTEND = frontend(vision=True)


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for one contiguous Qwen3.8 checkpoint field."""
    if name.endswith((".main_k_cache", ".main_v_cache")) and str(dtype) == "torch.float8_e4m3fn" and tuple(shape) == (64, 2, 256):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, image_slots=4, page_tokens, draft_lag, rows=1, embedding_tables=(),
            regions=(), steering=False):
    vision_enabled = image_slots > 0
    kinds = {s.kind for s in signatures.values()}
    if "vision" in kinds and not vision_enabled:
        raise ValueError("vision graphs require the image frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    bind_sampling_grammar_contract(inputs)
    core_parameters = bind_steering_contract(inputs, enabled=steering)
    if vision_enabled:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    else:
        for values in inputs.values():
            for field in ("prefill_positions", "vision_token_indices", "vision_feature_slot",
                          "vision_left", "vision_right"):
                values.pop(field, None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(state=c.state_view("state_pool", pool.layout.row_bytes,
        offset=consumed.offset, nbytes=consumed.nbytes), lag_tokens=draft_lag)
    pending = c.state_view("request_pending_token", 8)
    for kind, values in inputs.items():
        if kind in ("decode", "speculative"):
            values.pop("token_ids", None)
        if kind == "mixed":
            values["token_ids"] = c.binding("token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN)
        if kind == "resume":
            values["sample_enabled"] = c.binding("sample_enabled", p.SAMPLE_ENABLED)
            values["page_tables"] = c.binding("page_tables", p.PAGE_TABLE, p.REQUEST_ROW)
            values["draft_page_tables"] = c.binding("draft_page_tables", p.PAGE_TABLE, p.REQUEST_ROW)
        if kind in ("init", "restore", "snapshot"):
            values["state_source_slots"] = c.binding("state_source_slots",
                p.PREFIX_STATE_ROW if kind == "restore" else p.LIVE_STATE_ROW)
            values["state_destination_slots"]["padding"] = 0
            values["state_qsa_slots"] = c.binding("state_qsa_slots", p.CONSTANT if kind == "snapshot" else p.REQUEST_SLOT,
                offset=-1 if kind == "snapshot" else 1, padding=-1)
            values["state_accepted_tokens"] = c.binding("state_accepted_tokens", p.CONSTANT, offset=int(kind != "snapshot"))
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending,
        cursor=cursor, rows=rows, embedding_tables=embedding_tables)
    return c.model_contract(vocabulary=VOCABULARY, input_vocabulary=INPUT_VOCABULARY,
        page_tokens=page_tokens, page_tables=[dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else [])],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=graphs,
        vision={**VISION, "feature_slots": image_slots} if vision_enabled else None,
        frontend=FRONTEND if vision_enabled else frontend(vision=False),
        core_parameters=core_parameters)
