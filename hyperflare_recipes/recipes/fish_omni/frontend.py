# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ChatML + FishOmni Slaney log-mel audio frontend contract."""

import hashlib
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


def _fish_template_asset(source: bytes) -> dict[str, str]:
    """Annotate FishOmni ChatML template with audio placeholder rendering and Helios turn marks."""
    text = source.decode("utf-8")
    audio_branch = (
        "            {%- elif 'audio' in item or item.type == 'audio' %}\n"
        "                {{- '<|audio_start|><|audio_pad|><|audio_end|>' }}\n"
    )
    text_branch = "            {%- elif 'text' in item %}"
    if "<|audio_pad|>" not in text:
        if text_branch not in text:
            raise ValueError("FishOmni chat template missing text content branch")
        text = text.replace(text_branch, audio_branch + text_branch, 1)

    if "{%- mark -%}" not in text and "{% mark %}" not in text:
        sys_end_anchor = "{%- set ns = namespace(multi_step_tool=true"
        if sys_end_anchor not in text:
            raise ValueError("FishOmni chat template missing post-system anchor")
        text = text.replace(sys_end_anchor, "{%- mark -%}" + sys_end_anchor, 1)

        loop_anchor = "{%- for message in messages %}"
        add_gen_anchor = "{%- if add_generation_prompt %}"
        loop_start = text.index(loop_anchor)
        add_gen_pos = text.index(add_gen_anchor, loop_start)
        endfor = "{%- endfor %}"
        endfor_pos = text.rindex(endfor, loop_start, add_gen_pos)
        text = text[:endfor_pos] + "{%- mark -%}" + text[endfor_pos:]

    encoded = text.encode("utf-8")
    return {"text": text, "sha256": hashlib.sha256(encoded).hexdigest()}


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
        assets["chat_template"] = _fish_template_asset(ct.read_bytes())
    return assets
