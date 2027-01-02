# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and source ownership for DeepSeek V4.1 Flash."""

import json
from dataclasses import dataclass
from pathlib import Path

from hyperflare_recipes.parameters import mxfp8_linear_bytes, mxfp8_packed_bytes


@dataclass(frozen=True)
class CacheSource:
    layer: int
    ratio: int

    def records(self, tokens):
        if tokens % self.ratio:
            raise ValueError("cache page tokens must be divisible by the compression ratio")
        return tokens // self.ratio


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
                or result.experts != 128 or result.top_k != 3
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


def token_embedding_rows(vocab_size, world, lcm_shards):
    """Pad the global vocabulary once so every TP width owns whole, identical row atoms."""
    atoms = world if lcm_shards is None else lcm_shards
    if type(atoms) is not int or atoms < 1 or atoms % world:
        raise ValueError("embedding lcm_shards must be a positive multiple of the tensor-parallel size")
    return ((vocab_size + atoms - 1) // atoms) * (atoms // world)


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


def _attention_q_b_wo_a_bytes(text=TEXT_GEOMETRY, *, retain_scale_rows: bool = True) -> int:
    """Per-rank device bytes for full MXFP8 ``wq_b`` and ``wo_a`` projections.

    With ``retain_scale_rows=True`` (``34/32`` bytes/element), counts E4M3 values plus both
    ``scale_rows`` and ``scale_mma``. With ``retain_scale_rows=False`` (``33/32`` bytes/element,
    matching current FlashInfer when ``wo_projection.run_inv_rope_out`` is present), counts E4M3
    values plus ``scale_mma`` only (``43,253,760 + 34,603,008 = 77,856,768`` bytes/layer).
    """
    o_groups = int(text["o_groups"])
    heads_dim = int(text["num_attention_heads"]) * int(text["head_dim"])
    groups_rank = o_groups * int(text["o_lora_rank"])
    group_width = heads_dim // o_groups
    if retain_scale_rows:
        return mxfp8_packed_bytes(heads_dim, int(text["q_lora_rank"])) + mxfp8_packed_bytes(
            groups_rank, group_width
        )
    return mxfp8_linear_bytes(
        heads_dim, int(text["q_lora_rank"]), retain_scale_rows=False
    ) + mxfp8_linear_bytes(groups_rank, group_width, retain_scale_rows=False)


def replicated_attention_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's replicated MXFP8 projections and FP32 sinks.

    Accounts for FP8 weight values plus both retained MXFP8 scale layouts (`scale_rows` and
    `scale_mma`, 1 byte per 32 elements each) across `wq_b`, `wo_a`, and `wo_b`, plus the
    FP32 `attn_sink` vector (44,564,480 + 80,216,064 + 256 = 124,780,800 bytes).
    """
    wo_b_bytes = replicated_wob_layer_bytes(text)
    sink_bytes = int(text["num_attention_heads"]) * 4
    return _attention_q_b_wo_a_bytes(text, retain_scale_rows=True) + wo_b_bytes + sink_bytes


def replicated_wob_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's replicated MXFP8 ``wo_b`` projection."""
    groups_rank = int(text["o_groups"]) * int(text["o_lora_rank"])
    return mxfp8_packed_bytes(int(text["hidden_size"]), groups_rank)


def supports_direct_view_attention(world_size: int, text=TEXT_GEOMETRY) -> bool:
    """Whether ``world_size`` yields unpadded 128-aligned ``wq_b``/``wo_a`` slices of replicated attention."""
    o_groups = int(text["o_groups"])
    num_heads = int(text["num_attention_heads"])
    heads_dim = num_heads * int(text["head_dim"])
    return (
        world_size >= 2
        and o_groups > 0
        and heads_dim > 0
        and o_groups % world_size == 0
        and num_heads % o_groups == 0
        and (heads_dim // world_size) % 128 == 0
    )


def direct_view_attention_shared_layer_bytes(
    world_size: int, text=TEXT_GEOMETRY, *, is_exl3: bool = False
) -> int:
    """Conservative per-rank device bytes avoided per encoder layer by zero-copy sharing of ``wq_b`` and ``wo_a``.

    On non-EXL3 checkpoints, deducts the ``33/32`` bytes/element allocation without ``scale_rows``
    (``38,928,384`` B/layer = ``742.50`` MiB/GPU at TP=2 and ``19,464,192`` B/layer = ``371.25`` MiB/GPU
    at TP=4 across 20 encoder layers) so planning matches measured ``CoreStorage`` when
    ``_retain_wo_scale_rows() == False`` and stays conservative when ``scale_rows`` is retained
    (``34/32``). On EXL3 checkpoints, ``DeepSeekWeightLoader`` retains ``scale_rows`` on both
    ``wq_b`` (``retain_linear_scale_rows=True``) and ``wo_a`` (``34/32`` bytes/element), so
    direct-view sharing avoids ``40,108,032`` B/layer = ``765.00`` MiB/GPU at TP=2 (and
    ``20,054,016`` B/layer = ``382.50`` MiB/GPU at TP=4 across 20 encoder layers).
    """
    if not supports_direct_view_attention(world_size, text):
        return 0
    return _attention_q_b_wo_a_bytes(text, retain_scale_rows=bool(is_exl3)) // world_size


def replicated_attention_bytes(
    world_size,
    *,
    prompt_logprobs=False,
    mtp_only=False,
    config=None,
    zero_rep_attention: bool = False,
    rep_wob: bool = False,
    is_exl3: bool = False,
) -> int:
    """Per-rank incremental device weight bytes replicated beside decode partitions for row-sharded attention.

    When ``zero_rep_attention=True`` (TP=3 default via :class:`DeepSeek41TP3Policy`),
    encoder attention projections are gathered on demand from decode partitions via PCIe DMA
    (0 replicated projection bytes unless ``rep_wob=True`` replicates ``wo_b`` only).
    When ``o_groups`` is divisible by ``world_size``, decode ``wq_b`` and ``wo_a`` alias slices
    of the replicated tensors directly, so the local fraction of ``wq_b`` and ``wo_a`` is
    deducted from the per-layer replicated charge: ``33/32`` (values plus ``scale_mma``, without
    ``scale_rows``) on non-EXL3 checkpoints and ``34/32`` (values plus ``scale_mma`` and
    ``scale_rows``) on EXL3 checkpoints.
    """
    del prompt_logprobs, mtp_only
    if world_size < 2:
        return 0
    if config is None:
        config = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
    layers = row_shard_attention_encoder_layers(config)
    if not layers:
        return 0
    if zero_rep_attention:
        if rep_wob:
            return len(layers) * replicated_wob_layer_bytes(config.text)
        return 0
    effective_exl3 = bool(is_exl3 or config.is_exl3)
    shared = direct_view_attention_shared_layer_bytes(
        world_size, config.text, is_exl3=effective_exl3
    )
    return len(layers) * (replicated_attention_layer_bytes(config.text) - shared)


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
        if method == "exl3":
            from .exl3 import validate_exl3_quantization

            validate_exl3_quantization(quant)
        elif method == "bvt":
            from hyperflare_recipes.components.bvt_moe import _is_pair8k_manifest

            raw_contract = quant.get("codec_contract")
            if raw_contract is not None:
                if str(raw_contract).strip() != "bvt_pair_e4m3_v1":
                    raise ValueError(
                        f"Unsupported DeepSeek V4.1 BVT codec_contract: {raw_contract!r}"
                    )
            else:
                fmt = str(quant.get("format") or "")
                codebook = str(quant.get("codebook") or "")
                if not _is_pair8k_manifest("", fmt, codebook):
                    raise ValueError(
                        f"Unsupported DeepSeek V4.1 BVT codec_contract: {raw_contract!r} "
                        f"(format={fmt!r}, codebook={codebook!r})"
                    )
            if "weight_block_size" in quant and quant["weight_block_size"] != [32, 32]:
                raise ValueError(
                    "DeepSeek V4.1 BVT checkpoints require weight_block_size=[32, 32] "
                    f"for dense FP8 projections, got {quant['weight_block_size']!r}"
                )
            if "scale_fmt" in quant and quant["scale_fmt"] != "ue8m0":
                raise ValueError(
                    "DeepSeek V4.1 BVT checkpoints require scale_fmt='ue8m0' "
                    f"for dense FP8 projections, got {quant['scale_fmt']!r}"
                )
        else:
            if method == "mxfp4_csf" and (type(quant.get("format_version")) is not int
                    or quant["format_version"] != 1 or quant.get("weight_scale_encoding") != "csf"):
                raise ValueError("DeepSeek V4.1 MXFP4-CSF requires format version 1 and CSF scale encoding")
            if (method not in ("fp8", "mxfp4_csf") or quant.get("weight_block_size") != [32, 32]
                    or quant.get("scale_fmt") != "ue8m0" or quant.get("expert_dtype") != "fp4"
                    or quant.get("activation_scheme") != "dynamic"):
                raise ValueError(
                    "DeepSeek V4.1 requires block-32 FP8 weights with native or lossless-CSF MXFP4 experts, "
                    "or EXL3 MUL1 weights"
                )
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
    def is_exl3(self) -> bool:
        return self.quantization.get("quant_method") == "exl3"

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
