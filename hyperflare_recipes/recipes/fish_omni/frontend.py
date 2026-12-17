# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ChatML + FishOmni Slaney log-mel audio frontend contract."""

from pathlib import Path

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import prepare_frontend as _prepare_frontend
from hyperflare_recipes.components.frontend_assets import verified_file_asset

from .config import AUDIO_FEATURES_PER_REQUEST, AUDIO_MEL_BINS, AUDIO_PAD_TOKEN_ID

FISH_OMNI_AUDIO_SETTINGS = {
    "fish_omni": {
        "sample_rate_hz": 16000,
        "frame_length": 400,
        "hop_length": 160,
        "fft_length": 400,
        "n_mels": AUDIO_MEL_BINS,
        "pad_multiple": 640,
        "dynamic_range": 8.0,
        "norm_offset": 4.0,
        "norm_scale": 4.0,
        "max_audio_tokens": AUDIO_FEATURES_PER_REQUEST,
    }
}

FRONTEND = c.frontend(
    tools=p.QWEN_CODER,
    terminal_markers=["<tool_call>"],
    assistant_marker="<|im_start|>assistant\n",
    message_end_markers=["<|im_end|>"],
    prefix_boundary=c.prefix_boundary(
        ["system", "developer"],
        append_role="user",
        minimum_messages=0,
        required_start="<|im_start|>system\n",
        required_marker="<|im_end|>",
    ),
)
FRONTEND["tools"]["wrapping_newlines"] = 1
FRONTEND["audio_tokens"] = dict(feature_token=AUDIO_PAD_TOKEN_ID)
FRONTEND["audio_preparation"] = p.FISH_OMNI_AUDIO_PREPARATION
FRONTEND["reasoning"] = dict(
    kind=p.THINK_TAGS,
    open="<think>",
    close="</think>",
    wrapping_newlines=1,
    terminal_markers=[],
)


def prepare_frontend(snapshot, *, eos_token_ids):
    snapshot = Path(snapshot)
    eos = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    settings = _prepare_frontend(snapshot, eos_token_ids=list(dict.fromkeys(eos)))
    settings["audio"] = FISH_OMNI_AUDIO_SETTINGS
    return settings


def runtime_assets(snapshot):
    snapshot = Path(snapshot)
    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    ct = snapshot / "chat_template.jinja"
    if ct.exists():
        assets["chat_template"] = verified_file_asset(ct)
    return assets
