# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural checkpoint configuration for the Qwen3.5 dense architecture."""

from dataclasses import dataclass
import json
from pathlib import Path

from ignition.preparation.quantization import quantized_layers

from hyperflare_recipes.recipes.qwen38.geometry import SUPPORTED_VISION_GEOMETRIES

MODEL_ID = "nvidia/Qwen3.8-27B-NVFP4"
REVISION = "482ca0f3832238542f8f5295dde86b5f22711d80"
TEXT_PREFIX = "model.language_model"
PAGE_TOKENS = 128

DEFAULT_SECTIONS = (11, 11, 10)
SUPPORTED_VISION_MODEL_TYPES = ("qwen3_5_vision", "qwen3_5")


def rotary_sections(rotary):
    """Declared position sections, defaulting to the reference's split."""
    sections = rotary.get("mrope_section", DEFAULT_SECTIONS)
    if not isinstance(sections, (list, tuple)):
        raise ValueError("Qwen dense rotary geometry requires three position sections")
    sections = tuple(sections)
    if len(sections) != 3 or any(type(size) is not int or size <= 0 for size in sections):
        raise ValueError("Qwen dense rotary geometry requires three position sections")
    return sections


def rotary_axes(rotary, pairs):
    """Axis index for each rotary frequency pair of a three-axis checkpoint.

    The reference assigns every pair to the temporal axis, then overwrites the
    height and width sections in three-pair strides. Section sizes count pairs,
    and the interleaved layout places each section's pairs at the same offsets.
    """
    import torch

    sections = rotary_sections(rotary)
    if sum(sections) != pairs:
        raise ValueError("Qwen dense rotary sections must cover every frequency pair")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis:size * 3:3] = axis
    return axes


def _parse_quantization(raw):
    """Parse declared ModelOpt mixed-precision layers, returning empty for plain BF16 checkpoints."""
    quant = raw.get("quantization_config")
    if quant is None:
        return {}
    return dict(quantized_layers(raw))


def _resolve_tie_word_embeddings(raw, text):
    """Resolve tied-embedding intent from text_config and top-level config.json."""
    top_tie = raw.get("tie_word_embeddings")
    text_tie = text.get("tie_word_embeddings")
    if top_tie is not None and type(top_tie) is not bool:
        raise ValueError(f"unsupported Qwen dense tie_word_embeddings: {top_tie!r}")
    if text_tie is not None and type(text_tie) is not bool:
        raise ValueError(f"unsupported Qwen dense tie_word_embeddings: {text_tie!r}")
    if top_tie is not None and text_tie is not None and top_tie != text_tie:
        raise ValueError("conflicting top-level and text_config tie_word_embeddings declarations")
    if text_tie is not None:
        return text_tie
    if top_tie is not None:
        return top_tie
    return False


def validate_vision_config(raw, text):
    """Validate vision tower configuration and rotary section coverage against text_config."""
    rope = text.get("rope_parameters", {})
    if rope.get("mrope_interleaved", True) is not True:
        raise ValueError("Qwen dense preparation implements interleaved position sections only")
    pairs = int(text["head_dim"] * rope["partial_rotary_factor"]) // 2
    if sum(rotary_sections(rope)) != pairs:
        raise ValueError("Qwen dense rotary sections must cover every frequency pair")
    vision_config = raw.get("vision_config")
    if not isinstance(vision_config, dict) or vision_config.get("model_type") not in SUPPORTED_VISION_MODEL_TYPES:
        raise ValueError("Qwen dense vision configuration requires the qwen3_5_vision or qwen3_5 family")
    for name in ("hidden_size", "num_heads", "intermediate_size", "depth",
                 "out_hidden_size", "num_position_embeddings"):
        if type(vision_config.get(name)) is not int or vision_config[name] <= 0:
            raise ValueError(f"Qwen dense vision requires a positive {name}")
    geometry = (
        vision_config["hidden_size"],
        vision_config["num_heads"],
        vision_config["intermediate_size"],
        vision_config["depth"],
    )
    if geometry not in SUPPORTED_VISION_GEOMETRIES:
        raise ValueError(f"unsupported Qwen dense vision geometry: {geometry!r}")
    if vision_config.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise ValueError(f"unsupported Qwen dense vision hidden_act: {vision_config.get('hidden_act')!r}")
    if vision_config["num_position_embeddings"] != 2304:
        raise ValueError("Qwen dense vision requires 2,304 learned position embeddings")
    for name, expected in (("patch_size", 16), ("temporal_patch_size", 2),
                           ("spatial_merge_size", 2), ("in_channels", 3)):
        if vision_config.get(name, expected) != expected:
            raise ValueError(f"Qwen dense vision requires {name}={expected}")
    if vision_config["out_hidden_size"] != text["hidden_size"]:
        raise ValueError("Qwen dense vision features must match the language-model width")
    return vision_config


def supports_vision_config(raw, text) -> bool:
    """Return whether raw checkpoint metadata declares a supported Qwen dense vision tower."""
    try:
        validate_vision_config(raw, text)
    except ValueError:
        return False
    return True


def vision_tower_bytes(vision_config) -> int:
    """Exact BF16 parameter bytes under model.visual.* for a validated Qwen dense vision tower."""
    hidden = vision_config["hidden_size"]
    depth = vision_config["depth"]
    intermediate = vision_config["intermediate_size"]
    out_hidden = vision_config["out_hidden_size"]
    pos_embed = vision_config["num_position_embeddings"]
    patch_size = vision_config.get("patch_size", 16)
    temporal_patch = vision_config.get("temporal_patch_size", 2)
    in_channels = vision_config.get("in_channels", 3)
    merge_size = vision_config.get("spatial_merge_size", 2)
    patch_in = in_channels * temporal_patch * patch_size * patch_size
    merger_in = hidden * (merge_size ** 2)
    per_block = (
        4 * hidden
        + (3 * hidden * hidden + 3 * hidden)
        + (hidden * hidden + hidden)
        + (intermediate * hidden + intermediate)
        + (hidden * intermediate + hidden)
    )
    params = (
        (hidden * patch_in + hidden)
        + (pos_embed * hidden)
        + depth * per_block
        + (2 * hidden)
        + (merger_in * merger_in + merger_in)
        + (out_hidden * merger_in + out_hidden)
    )
    return params * 2


def kv_page_bytes(config, *, mtp: bool = False, draft_page_bytes: int = 0) -> int:
    """FP8 KV cache bytes for one physical page across all full-attention target and draft layers."""
    full_layers = sum(1 for kind in config.layers if kind == "full_attention")
    target_bytes = full_layers * 2 * PAGE_TOKENS * config.text["num_key_value_heads"] * config.text["head_dim"]
    return target_bytes + (draft_page_bytes if mtp else 0)


def state_row_bytes(config, *, mtp: bool = False, verification_width: int = 16,
                    rotary_offset: bool = False, draft_region_bytes: tuple[int, ...] = ()) -> int:
    """256-byte-aligned continuation row size matching StateLayout.from_specs without PyTorch."""
    def align256(value: int) -> int:
        return (value + 255) // 256 * 256

    conv_bytes = config.gdn_conv_dim * (2 + verification_width if mtp else 3) * 2
    recurrent_bytes = config.gdn_value_heads * 128 * 128 * 4
    page_field_bytes = PAGE_TOKENS * config.text["num_key_value_heads"] * config.text["head_dim"]
    regions: list[int] = []
    for kind in config.layers:
        if kind == "linear_attention":
            regions.extend((conv_bytes, recurrent_bytes))
    for kind in config.layers:
        if kind == "full_attention":
            regions.extend((page_field_bytes, page_field_bytes))
    if mtp:
        regions.extend(draft_region_bytes)
    regions.extend((config.hidden * 2, 8))
    if rotary_offset:
        regions.append(8)
    offset = 0
    for nbytes in regions:
        offset = align256(offset) + nbytes
    return align256(offset)


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    draft: object = None
    vision: dict | None = None
    kv_cache_dtype: str = "fp8"

    @classmethod
    def from_dict(cls, raw, *, vision=False):
        """Validate structural configuration from a parsed config.json mapping.

        A text-only preparation rotates every token at its index and loads no
        vision tensors, so it reads neither the position sections nor
        ``vision_config``. A preparation with image slots requires interleaved
        sections that cover every frequency pair and a supported Qwen dense
        vision encoder matching the language-model width.
        """
        if not isinstance(raw, dict):
            raise ValueError("Qwen dense configuration must be a JSON object")
        if raw.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
            raise ValueError("Qwen dense preparation requires Qwen3_5ForConditionalGeneration")
        raw_text = raw.get("text_config", {})
        if not isinstance(raw_text, dict):
            raise ValueError("Qwen dense preparation requires a text_config object")
        tie_word_embeddings = _resolve_tie_word_embeddings(raw, raw_text)
        text = {**raw_text, "tie_word_embeddings": tie_word_embeddings}
        required = {"model_type": "qwen3_5_text", "hidden_act": "silu", "attention_bias": False,
                    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128, "head_dim": 256}
        for name, expected in required.items():
            if text.get(name) != expected:
                raise ValueError(f"unsupported Qwen dense {name}: {text.get(name)!r}")
        tied = text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
        if type(tied) is not bool:
            raise ValueError(f"unsupported Qwen dense tie_word_embeddings: {tied!r}")
        if "tie_word_embeddings" not in text and tied:
            text = {**text, "tie_word_embeddings": True}
        for name in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "linear_num_key_heads",
                     "linear_num_value_heads", "max_position_embeddings"):
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"Qwen dense requires a positive {name}")
        layers = text.get("layer_types", ())
        if (len(layers) != text["num_hidden_layers"]
                or any(kind not in ("linear_attention", "full_attention") for kind in layers)):
            raise ValueError("Qwen dense layer types must describe every attention layer")
        if (text["num_attention_heads"] % text["num_key_value_heads"]
                or text["linear_num_value_heads"] % text["linear_num_key_heads"]):
            raise ValueError("Qwen query and value head counts must divide their key head counts")
        if text["linear_num_value_heads"] // text["linear_num_key_heads"] not in (1, 2, 3):
            raise ValueError("unsupported Qwen dense linear_num_value_heads/linear_num_key_heads ratio")
        rope = text.get("rope_parameters", {})
        if rope.get("rope_type") != "default" or rope.get("partial_rotary_factor") != .25:
            raise ValueError("Qwen dense preparation requires default partial rotary embeddings")
        if not 0 < float(rope.get("rope_theta", 0)) or not 0 < float(text.get("rms_norm_eps", 0)):
            raise ValueError("Qwen rotary frequency base and normalization epsilon must be positive")
        vision_config = validate_vision_config(raw, text) if vision else None
        return cls(text, _parse_quantization(raw), vision=vision_config)

    @classmethod
    def load(cls, snapshot, *, vision=False):
        """Load structural configuration from a checkpoint snapshot directory."""
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), vision=vision)

    @property
    def layers(self):
        return tuple(self.text["layer_types"])

    @property
    def hidden(self):
        return self.text["hidden_size"]

    @property
    def vocabulary(self):
        return self.text["vocab_size"]

    @property
    def gdn_key_heads(self):
        return int(self.text.get("linear_num_key_heads", 16))

    @property
    def gdn_value_heads(self):
        return int(self.text.get("linear_num_value_heads", 48))

    @property
    def linear_key_heads(self):
        return self.gdn_key_heads

    @property
    def linear_value_heads(self):
        return self.gdn_value_heads

    @property
    def gdn_conv_dim(self):
        return (2 * self.gdn_key_heads + self.gdn_value_heads) * 128

    @property
    def gdn_value_dim(self):
        return self.gdn_value_heads * 128

    @property
    def tie_word_embeddings(self):
        return bool(self.text.get("tie_word_embeddings", False))

    @property
    def pack_gdn_inputs(self):
        from ignition.preparation.quantization import linear_format

        names = tuple(f"{TEXT_PREFIX}.layers.{index}.linear_attn.in_proj_{part}"
                      for index, kind in enumerate(self.layers) if kind == "linear_attention"
                      for part in ("qkv", "z", "b", "a"))
        return bool(names) and all(name in self.quantization
                                   and linear_format(self.quantization, name) == "mxfp8"
                                   for name in names)
