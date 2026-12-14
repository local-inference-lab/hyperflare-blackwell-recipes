# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and source ownership for DeepSeek V4.1 Flash."""

import json
from dataclasses import dataclass
from pathlib import Path

from hyperflare_recipes.parameters import mxfp8_packed_bytes


@dataclass(frozen=True)
class CacheSource:
    layer: int
    ratio: int

    def records(self, tokens):
        if tokens % self.ratio:
            raise ValueError("cache page tokens must be divisible by the compression ratio")
        return tokens // self.ratio


DRAFT_DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class DSparkConfig:
    layers: int
    block_size: int
    noise_token: int
    target_layers: tuple[int, ...]
    markov_rank: int
    experts: int
    top_k: int

    @classmethod
    def from_text(cls, text):
        result = cls(text["num_nextn_predict_layers"], text["dspark_block_size"],
            text["dspark_noise_token_id"], tuple(text["dspark_target_layer_ids"]),
            text["dspark_markov_rank"], text["dspark_n_routed_experts"],
            text["dspark_num_experts_per_tok"])
        if (result.layers != 3 or result.block_size < 1 or result.markov_rank != 256
                or result.experts != 128 or result.top_k != DRAFT_DEFAULT_TOP_K
                or not 0 <= result.noise_token < text["vocab_size"]
                or not result.target_layers or tuple(sorted(set(result.target_layers))) != result.target_layers
                or any(not 0 <= i < text["num_hidden_layers"] for i in result.target_layers)):
            raise ValueError("unsupported DeepSeek V4.1 Flash DSpark geometry")
        start = text["num_hidden_layers"]
        if text["compress_ratios"][start:start + result.layers] != [0] * result.layers:
            raise ValueError("DSpark stages require uncompressed sliding-window attention")
        return result


TEXT_GEOMETRY = {
    "hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 64,
    "num_key_value_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
    "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
    "vocab_size": 129280, "moe_intermediate_size": 2304, "n_routed_experts": 384,
    "n_shared_experts": 1, "num_experts_per_tok": 6, "scoring_func": "sqrtsoftplus",
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4,
    "sliding_window": 128, "engram_max_ngram_size": 4, "engram_n_heads": 8,
    "engram_head_dim": 256,
}

QUALIFIED_ENCODER_SCHEDULE = {
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "candidate_source_layer_id": 20,
}


def full_attention_encoder_layers(config):
    """Encoder layers without global KV compression or sparse indexing (`pipelined_attn == 'full'`)."""
    stop = config.decoder_start
    if stop is None:
        return ()
    kv_sources = set(config.text["kv_source_layer_ids"])
    index_sources = set(config.text["index_source_layer_ids"])
    return tuple(i for i in range(stop) if i not in kv_sources and i not in index_sources)


def row_shard_attention_encoder_layers(config):
    """Encoder layers prior to `decoder_start` when candidate selection begins at or after the boundary."""
    stop = config.decoder_start
    if stop is None or config.text["candidate_source_layer_id"] < stop:
        return ()
    return tuple(range(stop))


def replicated_attention_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's replicated MXFP8 projections and FP32 sinks.

    Accounts for FP8 weight values plus both retained MXFP8 scale layouts (`scale_rows` and
    `scale_mma`, 1 byte per 32 elements each) across `wq_b`, `wo_a`, and `wo_b`, plus the
    FP32 `attn_sink` vector (44,564,480 + 80,216,064 + 256 = 124,780,800 bytes).
    """
    heads_dim = text["num_attention_heads"] * text["head_dim"]
    groups_rank = text["o_groups"] * text["o_lora_rank"]
    group_width = heads_dim // text["o_groups"]
    q_b_bytes = mxfp8_packed_bytes(heads_dim, text["q_lora_rank"])
    wo_a_bytes = mxfp8_packed_bytes(groups_rank, group_width)
    wo_b_bytes = mxfp8_packed_bytes(text["hidden_size"], groups_rank)
    sink_bytes = text["num_attention_heads"] * 4
    return q_b_bytes + wo_a_bytes + wo_b_bytes + sink_bytes


def replicated_attention_bytes(world_size, *, prompt_logprobs=False, mtp_only=False, config=None) -> int:
    """Per-rank device weight bytes replicated beside decode partitions for row-sharded attention."""
    del prompt_logprobs, mtp_only
    if world_size < 2:
        return 0
    if config is None:
        config = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
    layers = row_shard_attention_encoder_layers(config)
    if not layers:
        return 0
    return len(layers) * replicated_attention_layer_bytes(config.text)


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _shared_mlp_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's full MXFP8 shared MLP (`w1`, `w3`, `w2`)."""
    return 3 * mxfp8_packed_bytes(text["moe_intermediate_size"], text["hidden_size"])


def dp_ep_replicated_weights_bytes(
    world_size: int,
    *,
    speculation: bool = True,
    text=TEXT_GEOMETRY,
) -> int:
    """Additional per-rank weight bytes replicated under DP-Attention + EP-MoE relative to TP."""
    if world_size < 2:
        return 0
    layer_bytes = replicated_attention_layer_bytes(text) + _shared_mlp_layer_bytes(text)
    head_bytes = text["vocab_size"] * text["hidden_size"] * 2
    total_replicated = text["num_hidden_layers"] * layer_bytes + head_bytes
    if speculation:
        draft_layers = 3
        main_proj_bytes = mxfp8_packed_bytes(text["hidden_size"], text["hidden_size"])
        total_replicated += draft_layers * layer_bytes + main_proj_bytes
    return ((world_size - 1) * total_replicated + world_size - 1) // world_size


EP_NUM_BANKS = 2
EP_MAX_LOCAL_TOKENS = 4096


def _ep_channel_bytes(
    world_size: int,
    *,
    max_local_tokens: int,
    hidden_size: int,
    topk: int,
    dispatch_codec: str,
    combine_codec: str,
    num_banks: int = EP_NUM_BANKS,
) -> int:
    """Persistent per-rank IPC slab and unpacked EP buffer bytes for one `EpAllToAll` runtime."""
    if world_size < 2 or max_local_tokens <= 0:
        return 0
    route_words = _align_up(topk, 4)
    route_bytes = route_words * 4
    if dispatch_codec == "mxfp8":
        d_val = hidden_size
        d_sc = _align_up(hidden_size // 32, 16)
    else:
        d_val = hidden_size * 2
        d_sc = 0
    d_rec = _align_up(d_val + d_sc + route_bytes, 16)
    if combine_codec == "mxfp8":
        c_val = hidden_size
        c_sc = _align_up(hidden_size // 32, 16)
    else:
        c_val = hidden_size * 2
        c_sc = 0
    c_rec = _align_up(c_val + c_sc, 16)
    dispatch_recv = _align_up(world_size * max_local_tokens * d_rec, 256)
    combine_recv = _align_up(world_size * max_local_tokens * c_rec, 256)
    flags_bytes = _align_up(2 * world_size * 8, 256)
    slab_bytes = num_banks * (dispatch_recv + combine_recv + flags_bytes)
    max_ep = world_size * max_local_tokens
    unpacked_bytes = (
        max_ep * (d_val + (hidden_size // 32 if dispatch_codec == "mxfp8" else 0) + topk * 8)
        + world_size * max_local_tokens * route_bytes
        + max_local_tokens * world_size * 4
    )
    return slab_bytes + unpacked_bytes


def draft_ep_max_local_tokens(request_capacity: int, draft_tokens: int) -> int:
    """Return local token capacity for the DSpark draft EP channel, or 0 when draft depth is 0."""
    if draft_tokens <= 0:
        return 0
    return min(max(1, request_capacity * draft_tokens), EP_MAX_LOCAL_TOKENS)


def can_alias_draft_ep_collective(
    *,
    max_local_tokens: int,
    draft_max_local_tokens: int,
    target_topk: int = TEXT_GEOMETRY["num_experts_per_tok"],
    draft_topk: int = DRAFT_DEFAULT_TOP_K,
    alias_supported: bool = False,
) -> bool:
    """Return True when the DSpark draft EP A2A channel fits inside the target channel.

    Shared gate for both VRAM planning (`dp_ep_collective_bytes`) and runtime
    instantiation (`prepare_rank`) so alias eligibility cannot drift if draft
    geometry changes. Current DSpark checkpoints pin `draft.top_k == 3` against
    target `num_experts_per_tok == 6`; the `draft_topk <= target_topk` guard is
    forward-looking defense against future draft geometries.
    """
    return (
        bool(alias_supported)
        and draft_max_local_tokens > 0
        and draft_max_local_tokens <= max_local_tokens
        and draft_topk <= target_topk
    )


def dp_ep_collective_bytes(
    world_size: int,
    *,
    max_local_tokens: int,
    draft_max_local_tokens: int = 0,
    dispatch_codec: str = "mxfp8",
    combine_codec: str = "bf16",
    num_banks: int = EP_NUM_BANKS,
    text=TEXT_GEOMETRY,
    draft_topk: int = DRAFT_DEFAULT_TOP_K,
    alias_draft: bool = False,
) -> int:
    """Persistent per-rank device bytes for target (and optional DSpark draft) EP All-to-All runtimes.

    Defaults conservatively to ``alias_draft=False`` (standalone draft channel
    budget). Callers pass ``alias_draft=ep_all_to_all_supports_alias()`` to
    account for aliasing when ``can_alias_draft_ep_collective(...)`` holds
    (``draft_max_local_tokens <= max_local_tokens`` and ``draft_topk <=
    text['num_experts_per_tok']``), in which case the draft runtime aliases the
    target runtime's IPC slab and local scratch buffers via
    ``EpAllToAll(..., alias_from=ep_collective, alias_scratch=True)`` at zero
    additional VRAM.
    """
    if world_size < 2:
        return 0
    hidden_size = text["hidden_size"]
    target_topk = text["num_experts_per_tok"]
    total = _ep_channel_bytes(
        world_size,
        max_local_tokens=max_local_tokens,
        hidden_size=hidden_size,
        topk=target_topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
        num_banks=num_banks,
    )
    can_alias_draft = can_alias_draft_ep_collective(
        max_local_tokens=max_local_tokens,
        draft_max_local_tokens=draft_max_local_tokens,
        target_topk=target_topk,
        draft_topk=draft_topk,
        alias_supported=alias_draft,
    )
    if draft_max_local_tokens > 0 and not can_alias_draft:
        total += _ep_channel_bytes(
            world_size,
            max_local_tokens=draft_max_local_tokens,
            hidden_size=hidden_size,
            topk=draft_topk,
            dispatch_codec=dispatch_codec,
            combine_codec=combine_codec,
            num_banks=num_banks,
        )
    return total


DFLY2_REPOSITORY = "AngelSlim/DS-V4.1-Flash-DFly2-B6"
DFLY2_REVISION = "d08e55a6897b1974307ea9771038838de5986e66"
DFLY2_DRAFT_DIRECTORY = "dfly2"
DFLY2_ALLOW_PATTERNS = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)


@dataclass(frozen=True)
class DFly2Config:
    layers: int
    block_size: int
    noise_token: int
    target_kv_layers: tuple[int, ...]
    target_index_layers: tuple[int, ...]
    index_topk: int
    experts: int
    top_k: int
    correction_intermediate: int
    mtp_fusion: str
    max_block_slots: int

    @property
    def target_layers(self):
        return self.target_index_layers

    @classmethod
    def load(cls, checkpoint, target_config):
        raw = json.loads((Path(checkpoint) / "config.json").read_text())
        if raw.get("architectures") != ["DFlyDeepseekV41DraftModel"] or "dfly_config" not in raw:
            raise ValueError("DeepSeek V4.1 DFly2 checkpoint requires DFlyDeepseekV41DraftModel with dfly_config")
        dfly = raw["dfly_config"]
        text = raw.get("text_config", target_config.text)
        target_text = target_config.text
        kv_layers = tuple(int(i) for i in dfly["target_kv_layers"])
        index_layers = tuple(int(i) for i in dfly["target_index_layers"])
        hc = dfly.get("hidden_correction") or {}
        ac = dfly.get("attentive_correction") or {}
        rope = dfly.get("rope") or {}
        result = cls(
            layers=len(kv_layers),
            block_size=int(dfly["block_size"]),
            noise_token=int(dfly["mask_token_id"]),
            target_kv_layers=kv_layers,
            target_index_layers=index_layers,
            index_topk=int(dfly.get("index_topk", target_text["index_topk"])),
            experts=128,
            top_k=3,
            correction_intermediate=int(hc.get("intermediate_size", target_text["hidden_size"])),
            mtp_fusion=str(dfly.get("mtp_fusion", "slot0")),
            max_block_slots=int(ac.get("max_block_slots", 16)),
        )
        if (result.layers != 3 or result.block_size != 6 or kv_layers != index_layers
                or result.index_topk != target_text["index_topk"]
                or not 0 <= result.noise_token < target_text["vocab_size"]
                or result.mtp_fusion != "slot0"
                or ac.get("source_layer") != -1 or not ac.get("block_keys")
                or ac.get("block_mode") != "gated" or ac.get("block_kv_in") != "hidden_embed"
                or bool(dfly.get("causal_block", False))
                or float(rope.get("theta", 0.0)) != float(target_text["compress_rope_theta"])
                or any(not 0 <= i < target_config.layers or target_text["compress_ratios"][i] != 1
                       or i not in target_text["index_source_layer_ids"] for i in kv_layers)
                or int(text.get("hidden_size", 0)) != target_text["hidden_size"]):
            raise ValueError("unsupported DeepSeek V4.1 Flash DFly2 geometry")
        return result


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    vision: dict | None = None
    draft_override: object | None = None

    @classmethod
    def load(cls, snapshot):
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, config):
        if (config.get("model_type") != "deepseek_v41"
                or config.get("architectures") != ["DeepseekV41ForCausalLM"]):
            raise ValueError("DeepSeek V4.1 requires DeepseekV41ForCausalLM")
        text, quant = config["text_config"], config["quantization_config"]
        for name, value in TEXT_GEOMETRY.items():
            if text.get(name) != value:
                raise ValueError(f"DeepSeek V4.1 Flash {name} requires {value}, got {text.get(name)}")
        method = quant.get("quant_method")
        if method == "mxfp4_csf" and (type(quant.get("format_version")) is not int
                or quant["format_version"] != 1 or quant.get("weight_scale_encoding") != "csf"):
            raise ValueError("DeepSeek V4.1 MXFP4-CSF requires format version 1 and CSF scale encoding")
        if (method not in ("fp8", "mxfp4_csf") or quant.get("weight_block_size") != [32, 32]
                or quant.get("scale_fmt") != "ue8m0" or quant.get("expert_dtype") != "fp4"
                or quant.get("activation_scheme") != "dynamic"):
            raise ValueError("DeepSeek V4.1 requires block-32 FP8 weights and native or lossless-CSF MXFP4 experts")
        vision = config.get("vision_config")
        if vision is not None:
            for key, expected in {"num_hidden_layers": 32, "hidden_size": 1024,
                    "num_attention_heads": 16, "intermediate_size": 2816, "patch_size": 14,
                    "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024,
                    "min_pixels": 295936, "max_wh_ratio": None}.items():
                if vision.get(key) != expected:
                    raise ValueError(f"unsupported DeepSeek V4.1 vision {key}: {vision.get(key)}")
            if config.get("image_token_id") != 129264:
                raise ValueError("DeepSeek V4.1 image placeholder requires token 129264")
        result = cls(text, quant, vision)
        ratios = text["compress_ratios"]
        if len(ratios) < result.layers or any(r not in (0, 1, 2) for r in ratios):
            raise ValueError("unsupported DeepSeek compression schedule")
        for name in ("kv_source_layer_ids", "index_source_layer_ids"):
            ids = text[name]
            if not ids or ids != sorted(set(ids)) or any(not 0 <= i < result.layers for i in ids):
                raise ValueError(f"{name} must be ordered unique backbone layers")
        if not set(text["kv_source_layer_ids"]) <= set(text["index_source_layer_ids"]):
            raise ValueError("KV source layers must produce index keys")
        for layer in range(result.layers):
            source = result.source(layer)
            if ratios[layer] and (source is None or source.ratio != ratios[layer]):
                raise ValueError("shared KV consumers must match their source's compression ratio")
            if layer in text["kv_source_layer_ids"] and not ratios[layer]:
                raise ValueError("KV sources require compressed attention")
        candidate = text["candidate_source_layer_id"]
        if candidate not in text["index_source_layer_ids"]:
            raise ValueError("candidate selection must belong to an index source")
        if any(result.source(i) != result.source(candidate)
               for i in text["index_source_layer_ids"] if i > candidate):
            raise ValueError("candidate consumers must use the candidate source's KV history")
        return result

    @property
    def layers(self):
        return self.text["num_hidden_layers"]

    @property
    def draft(self):
        return self.draft_override if self.draft_override is not None else DSparkConfig.from_text(self.text)

    @property
    def sources(self):
        return tuple(CacheSource(i, self.text["compress_ratios"][i])
                     for i in self.text["kv_source_layer_ids"])

    @property
    def decoder_start(self):
        ratios = self.text["compress_ratios"]
        return next((source.layer for source in self.sources if source.ratio == 1
                     and any(ratio > 1 for ratio in ratios[:source.layer])), None)

    def source(self, layer):
        if not self.text["compress_ratios"][layer]:
            return None
        return next((source for source in reversed(self.sources) if source.layer <= layer), None)

    def index_source(self, layer):
        if self.source(layer) is None:
            return None
        return next((i for i in reversed(self.text["index_source_layer_ids"]) if i <= layer), None)

    def require_planned_attention_schedule(self):
        """Reject checkpoints whose encoder attention schedule differs from the planned charge."""
        qualified = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
        if (row_shard_attention_encoder_layers(self) != row_shard_attention_encoder_layers(qualified)
                or full_attention_encoder_layers(self) != full_attention_encoder_layers(qualified)):
            raise ValueError("row-sharded attention requires the qualified encoder layer schedule")
