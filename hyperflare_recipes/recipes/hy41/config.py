# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and layer schedule for Tencent Hy4.1-flash (`hy_v4_flash`).

The published checkpoint is a mixed-precision EXL3 MUL1 container: routed
experts are uniform K=4 trellis, dense projections are K=5/K=6 trellis, and
``kv_b_proj`` plus the small indexer projections remain FP16/FP32. This module
defines the checkpoint geometry and layer schedule consumed by the implemented
hy41 recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

MODEL_TYPE = "hy_v4_flash"
# text_config `architectures` entry; the checkpoint top-level architecture is
# CHECKPOINT_ARCHITECTURE in recipe.py.
ARCHITECTURE = "HYV4FlashForCausalLM"
DEFAULT_CHECKPOINT = "Xylolabs/Hy4.1-flash-EXL3-4.0bpw"

# Dense-projection packing format. ``"mxfp8"`` is the serving default and keeps
# the byte-identical EXL3 -> MXFP8 path; ``"nvfp4"`` packs E2M1 values with
# swizzled E4M3 K/16 scales and one global scale; ``"mxfp4"`` packs E2M1 values
# with swizzled E8M0 K/32 scales. Non-default formats are opt-in and require a
# fidelity gate before promotion.
DENSE_FORMAT = "mxfp8"
DENSE_FORMATS = ("mxfp8", "nvfp4", "mxfp4")

# Text-only serving and continuation storage geometry. All expressions are
# plain Python so declaration imports stay free of torch.
PAGE_TOKENS = 128
# Each latent token is 512-dim noPE (kv_a_layernorm output) + 64-dim RoPE key in FP16.
LATENT_RECORD_BYTES = 1152
INDEX_HEAD_DIM = 128
INDEX_KPOOL = 4
INDEX_KEY_RECORD_BYTES = INDEX_HEAD_DIM * 2  # one pooled key per kpool tokens, FP16
SWA_WINDOW = 512
# Packed per-page layout: every sparse layer owns a full-context latent page and a
# pooled index page; sliding layers keep their 512-token window in continuation rows.
def page_specs(config: "ModelConfig | None" = None) -> tuple[tuple[str, tuple[int, ...]], ...]:
    layers = tuple(range(int(TEXT_GEOMETRY["num_hidden_layers"]))) if config is None else tuple(range(config.layers))
    sparse = set(SPARSE_LAYER_IDS)
    specs = []
    for layer in layers:
        if layer in sparse:
            specs.append((f"layer{layer}.latent_page", (PAGE_TOKENS * LATENT_RECORD_BYTES,)))
            specs.append((f"layer{layer}.index_page", (PAGE_TOKENS // INDEX_KPOOL * INDEX_KEY_RECORD_BYTES,)))
    return tuple(specs)


def page_bytes(config: "ModelConfig | None" = None) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def _aligned(offset: int) -> int:
    return (offset + 255) // 256 * 256


def continuation_region_specs(config: "ModelConfig | None" = None, *,
                              dfly: bool = False, vision: bool = False) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Per-request continuation regions in StateLayout order: (name, shape, dtype name).

    ``dfly`` adds the five DFly2.1 target-index selection regions
    (``draft_index0..4``, one per anchor layer 25/29/33/37/41). ``vision`` adds
    the three-axis ``rotary_offset`` row. Default off so the target-only layout
    stays byte-identical.
    """
    layers = tuple(range(int(TEXT_GEOMETRY["num_hidden_layers"]))) if config is None else tuple(range(config.layers))
    sparse = set(SPARSE_LAYER_IDS)
    engram_layers = ENGRAM_WEIGHT_LAYERS if config is None else config.engram_weight_layers
    specs: list[tuple[str, tuple[int, ...], str]] = []
    for layer in layers:
        if layer not in sparse:
            specs.append((f"layer{layer}.window", (SWA_WINDOW * LATENT_RECORD_BYTES,), "uint8"))
    for layer in sorted(sparse):
        # Four-token indexer tail: token key (128 BF16) + cos/sin (2 x 64 FP32).
        specs.append((f"layer{layer}.indexer_tail", (INDEX_KPOOL * (INDEX_HEAD_DIM * 2 + 128 * 4),), "uint8"))
    # Paged planes are row-layout regions too (shared page table / state transfer).
    specs.extend((name, shape, "uint8") for name, shape in page_specs(config))
    if dfly:
        draft = None if config is None else config.draft
        layers = DFLY_NUM_LAYERS if draft is None else draft.layers
        topk = DFLY_TARGET_INDEX_TOPK if draft is None else draft.target_index_topk
        specs.extend((f"draft_index{ordinal}", (topk,), "int32") for ordinal in range(layers))
    specs.extend([
        ("last_hidden", (int(TEXT_GEOMETRY["hidden_size"]),), "bfloat16"),
        ("consumed_tokens", (1,), "int64"),
        ("engram_history", (int(TEXT_GEOMETRY["engram_max_ngram_size"]) - 1,), "int64"),
    ])
    if vision:
        specs.append(("rotary_offset", (1,), "int64"))
    return tuple(specs)


_REGION_ITEMSIZE = {"uint8": 1, "bfloat16": 2, "float16": 2, "float32": 4, "int32": 4, "int64": 8}


def state_row_bytes(config: "ModelConfig | None" = None, *, dfly: bool = False,
                    vision: bool = False) -> int:
    offset = 0
    for _name, shape, dtype in continuation_region_specs(config, dfly=dfly, vision=vision):
        offset = _aligned(offset)
        count = 1
        for dim in shape:
            count *= dim
        offset += count * _REGION_ITEMSIZE[dtype]
    return _aligned(offset)


# Exact text geometry of the published checkpoint. Every value is validated
# fail-closed by ModelConfig.from_dict.
TEXT_GEOMETRY = {
    "architectures": [ARCHITECTURE],
    "model_type": MODEL_TYPE,
    "hidden_size": 3072,
    "num_hidden_layers": 42,
    "vocab_size": 120832,
    "num_attention_heads": 32,
    "swa_num_attention_heads": 64,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "qk_head_dim": 256,
    "v_head_dim": 256,
    "kv_lora_rank": 512,
    "q_lora_rank": 1024,
    "o_groups": 1,
    "sliding_window": 512,
    "first_k_dense_replace": 1,
    "intermediate_size": 13824,
    "moe_intermediate_size": 1536,
    "routed_expert_hidden_size": 1536,
    "n_routed_experts": 512,
    "num_experts_per_tok": 16,
    "n_shared_experts": 1,
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 3.998,
    "swiglu_limit": 10.0,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_magnitude": 2.0,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "index_n_heads": 16,
    "index_head_dim": 128,
    "index_topk": 2048,
    "compressed_indexer_compress_ratio": 4,
    "compressed_indexer_candidate_topk": 2048,
    "compressed_indexer_group_topk": 512,
    "compressed_indexer_stage2_query_block_size": 8192,
    "engram_n_head_per_ngram": 8,
    "engram_n_embed_per_ngram": 768,
    "engram_max_ngram_size": 3,
    "engram_pad_id": 120002,
}

# Layer schedule: 12 global compressed-index fallback MLA layers and 30 sliding
# window layers. The first layer is the only dense MLP.
SPARSE_LAYER_IDS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
SLIDING_LAYER_IDS = tuple(i for i in range(42) if i not in SPARSE_LAYER_IDS)
DENSE_MLP_LAYERS = (0,)
MOE_MLP_LAYERS = tuple(range(1, 42))

# Checkpoint config lists Engram layers one-based (`engram_layer_ids`); the
# decoder applies the memory before layer `layer_idx + 1`, so weights live on
# layers [1, 11, 21, 31].
ENGRAM_CONFIG_LAYER_IDS = (2, 12, 22, 32)
ENGRAM_WEIGHT_LAYERS = tuple(i - 1 for i in ENGRAM_CONFIG_LAYER_IDS)

# Indexer head geometry: 16 query heads x 128 dims; one pooled key per kpool=4
# tokens per global layer. RoPE is interleaved 64 dims; the sparse and sliding
# layers use theta 1e7 and 1e4 respectively with M-RoPE section [12, 10, 10].
ROPE_SECTIONS = (12, 10, 10)
ROPE_THETA_SPARSE = 1e7
ROPE_THETA_SLIDING = 1e4

# DFly2.1 draft geometry from the published `dfly_*` config fields.
DFLY_NUM_LAYERS = 5
DFLY_MASK_TOKEN_ID = 120009
DFLY_MTP_FUSION = "fuse012"
DFLY_LOGIT_CORRECTION_RANK = 128
DFLY_LOGIT_CORRECTION_SLOTS = 7
DFLY_TARGET_INDEX_TOPK = 2048
DFLY_TARGET_KV_LAYERS = (25, 29, 33, 37, 41)
DFLY_RMS_NORM_EPS = 1e-5
DFLY_INTERMEDIATE_SIZE = 9216
DFLY_HEADS = 32
DFLY_BLOCK_SIZE = 8

# Engram host table: one 30.7 GiB `ngram_embedding.safetensors` with per-layer
# K=4 trellis rows of width 25 int16 (96 dims = 6 tiles of 16) and 16 heads
# (2 n-gram orders x 8 heads) per layer.
ENGRAM_TABLE_HEAD_DIM = 96
ENGRAM_TABLE_BITS = 4
ENGRAM_TABLE_ORDERS = 2
ENGRAM_TABLE_FILE = "ngram_embedding.safetensors"

# Vision tower geometry (text-only preparation omits it).
VISION_GEOMETRY = {
    "num_hidden_layers": 27,
    "hidden_size": 1152,
    "num_attention_heads": 16,
    "intermediate_size": 4304,
    "patch_size": 16,
    "out_hidden_size": 3072,
}
VISION_TOKEN_IDS = {
    "image_start_token_id": 120118,
    "image_end_token_id": 120119,
    "image_token_id": 120120,
    "image_newline_token_id": 120121,
    "video_token_id": 120124,
}


@dataclass(frozen=True)
class DFlyConfig:
    """Validated DFly2.1 draft configuration (5-layer dense-MLP KV-share draft)."""

    layers: int
    intermediate_size: int
    mask_token_id: int
    target_kv_layers: tuple[int, ...]
    target_index_layers: tuple[int, ...]
    target_index_topk: int
    heads: int = DFLY_HEADS
    rms_norm_eps: float = DFLY_RMS_NORM_EPS
    mtp_fusion: str = DFLY_MTP_FUSION
    enable_hidden_correction: bool = False
    hidden_correction_intermediate_size: int | None = None
    enable_logit_correction: bool = True
    logit_correction_rank: int | None = DFLY_LOGIT_CORRECTION_RANK
    logit_correction_intermediate_size: int | None = 3072
    logit_correction_num_slots: int | None = DFLY_LOGIT_CORRECTION_SLOTS
    sample_from_anchor: bool = True
    attn_post_proj_norm: bool = True
    block_size: int | None = DFLY_BLOCK_SIZE
    enable_confidence_head: bool = True

    def query_width(self, verify_width: int) -> int:
        if verify_width < 2:
            raise ValueError(f"DFly verify_width must be >= 2, got {verify_width}")
        return verify_width - 1 if self.sample_from_anchor else verify_width

    @property
    def slot_offset(self) -> int:
        return 0 if self.sample_from_anchor else 1

    @property
    def noise_token(self) -> int:
        """Mask/noise token filling draft block positions >= 1 (alias of ``mask_token_id``)."""
        return self.mask_token_id


def parse_dfly_config(raw: dict, sparse_layers: tuple[int, ...]) -> DFlyConfig | None:
    """Parse and validate the ``dfly_*`` fields of a Hy4.1-flash config."""
    layers = raw.get("dfly_num_hidden_layers")
    if layers is None:
        return None
    if type(layers) is not int or layers != DFLY_NUM_LAYERS:
        raise ValueError(f"Hy4.1-flash DFly2 requires dfly_num_hidden_layers == {DFLY_NUM_LAYERS}, got {layers!r}")
    if raw.get("dfly_attn_causal", True) is not True:
        raise ValueError("Hy4.1-flash DFly2 requires dfly_attn_causal == True")
    if bool(raw.get("dfly_enable_ihc", False)):
        raise ValueError("Hy4.1-flash DFly2 requires dfly_enable_ihc == False")
    if raw.get("dfly_mlp_type", "dense") != "dense":
        raise ValueError(f"Hy4.1-flash DFly2 requires dense FFN layers, got {raw.get('dfly_mlp_type')!r}")
    if bool(raw.get("dfly_has_own_lm_head", False)):
        raise ValueError("Hy4.1-flash DFly2 shares the target lm_head; dfly_has_own_lm_head=True is unsupported")
    kv_targets = raw.get("dfly_target_kv_layers")
    if not isinstance(kv_targets, (list, tuple)):
        raise ValueError("Hy4.1-flash DFly2 requires dfly_target_kv_layers")
    kv_targets = tuple(int(x) for x in kv_targets)
    raw_idx = raw.get("dfly_target_index_layer", kv_targets)
    idx_targets = ((int(raw_idx),) * layers if isinstance(raw_idx, int)
                   else tuple(int(x) for x in raw_idx))
    if len(kv_targets) != layers or len(idx_targets) != layers:
        raise ValueError("DFly2 target KV/index layer counts must match dfly_num_hidden_layers")
    if any(layer not in sparse_layers for layer in kv_targets) or any(
            layer not in sparse_layers for layer in idx_targets):
        raise ValueError("DFly2 target KV and index layers must be sparse indexed layers")
    if "dfly_mask_token_id" not in raw or "dfly_target_index_topk" not in raw:
        raise ValueError("DFly2 config requires dfly_mask_token_id and dfly_target_index_topk")
    mask = raw["dfly_mask_token_id"]
    if type(mask) is not int or not 0 <= mask < TEXT_GEOMETRY["vocab_size"]:
        raise ValueError(f"dfly_mask_token_id must be a token id in [0, {TEXT_GEOMETRY['vocab_size']}), got {mask!r}")
    topk = raw["dfly_target_index_topk"]
    if type(topk) is not int or topk != DFLY_TARGET_INDEX_TOPK:
        raise ValueError(
            f"Hy4.1-flash DFly2 requires dfly_target_index_topk == {DFLY_TARGET_INDEX_TOPK}, got {topk!r}")
    use_fuse = raw.get("dfly_use_mtp_fuse012")
    if use_fuse is not None and type(use_fuse) is not bool:
        raise ValueError(f"dfly_use_mtp_fuse012 must be boolean, got {use_fuse!r}")
    fusion = raw.get("dfly_mtp_fusion")
    if fusion is None:
        fusion = "fuse012" if use_fuse is True else "slot0"
    if fusion != DFLY_MTP_FUSION:
        raise ValueError(f"Hy4.1-flash DFly2 requires dfly_mtp_fusion == {DFLY_MTP_FUSION!r}, got {fusion!r}")
    if use_fuse is False:
        raise ValueError("dfly_use_mtp_fuse012=False conflicts with dfly_mtp_fusion='fuse012'")
    enable_lc = raw.get("dfly_enable_logit_correction", False)
    if type(enable_lc) is not bool or not enable_lc:
        raise ValueError("Hy4.1-flash DFly2 requires dfly_enable_logit_correction == True")
    enable_hc_raw = raw.get("dfly_enable_hidden_correction")
    if enable_hc_raw is not None and type(enable_hc_raw) is not bool:
        raise ValueError(f"dfly_enable_hidden_correction must be boolean, got {enable_hc_raw!r}")
    if enable_hc_raw is True:
        raise ValueError("DFly2 cannot enable both hidden_correction and logit_correction")
    rank = raw.get("dfly_logit_correction_rank")
    if type(rank) is not int or rank != DFLY_LOGIT_CORRECTION_RANK:
        raise ValueError(
            f"Hy4.1-flash DFly2 requires dfly_logit_correction_rank == {DFLY_LOGIT_CORRECTION_RANK}, got {rank!r}")
    lc_inter = raw.get("dfly_logit_correction_intermediate_size")
    if type(lc_inter) is not int or lc_inter != 3072:
        raise ValueError(f"Hy4.1-flash DFly2 requires dfly_logit_correction_intermediate_size == 3072, got {lc_inter!r}")
    slots = raw.get("dfly_logit_correction_num_slots")
    if type(slots) is not int or slots != DFLY_LOGIT_CORRECTION_SLOTS:
        raise ValueError(
            f"Hy4.1-flash DFly2 requires dfly_logit_correction_num_slots == {DFLY_LOGIT_CORRECTION_SLOTS}, got {slots!r}")
    sample_from_anchor = raw.get("dfly_sample_from_anchor", False)
    if type(sample_from_anchor) is not bool or not sample_from_anchor:
        raise ValueError("Hy4.1-flash DFly2 requires dfly_sample_from_anchor == True")
    post_proj_norm = raw.get("dfly_attn_post_proj_norm", True)
    if type(post_proj_norm) is not bool or not post_proj_norm:
        raise ValueError("Hy4.1-flash DFly2 requires dfly_attn_post_proj_norm == True")
    eps = float(raw.get("dfly_rms_norm_eps", TEXT_GEOMETRY["rms_norm_eps"]))
    if not (eps > 0.0) or eps != eps or eps == float("inf"):
        raise ValueError(f"dfly_rms_norm_eps must be positive and finite, got {raw.get('dfly_rms_norm_eps')!r}")
    block_size = raw.get("dfly_block_size")
    if block_size is not None and (type(block_size) is not int or block_size < 2):
        raise ValueError(f"dfly_block_size must be an integer >= 2, got {block_size!r}")
    dtype_raw = raw.get("dfly_intermediate_size")
    intermediate_size = int(dtype_raw or DFLY_INTERMEDIATE_SIZE)
    if intermediate_size != DFLY_INTERMEDIATE_SIZE:
        raise ValueError(
            f"Hy4.1-flash DFly2 requires dfly_intermediate_size == {DFLY_INTERMEDIATE_SIZE}, got {intermediate_size}")
    conf_enabled = raw.get("dfly_enable_confidence_head", False)
    conf_with_lc = raw.get("dfly_confidence_head_with_lc", False)
    for name, value in (("dfly_enable_confidence_head", conf_enabled),
                        ("dfly_confidence_head_with_lc", conf_with_lc)):
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean, got {value!r}")
    return DFlyConfig(
        layers=layers,
        intermediate_size=intermediate_size,
        mask_token_id=mask,
        target_kv_layers=kv_targets,
        target_index_layers=idx_targets,
        target_index_topk=topk,
        rms_norm_eps=eps,
        mtp_fusion=fusion,
        enable_hidden_correction=False,
        hidden_correction_intermediate_size=None,
        enable_logit_correction=True,
        logit_correction_rank=rank,
        logit_correction_intermediate_size=lc_inter,
        logit_correction_num_slots=slots,
        sample_from_anchor=sample_from_anchor,
        attn_post_proj_norm=post_proj_norm,
        block_size=block_size,
        enable_confidence_head=conf_enabled,
    )


@dataclass(frozen=True)
class LayerGeometry:
    """Attention and MLP shape of one decoder layer."""

    index: int
    attention: str  # "sparse" or "sliding"
    heads: int
    head_dim: int
    qk_nope_dim: int
    qk_rope_dim: int
    value_dim: int
    window: int
    mlp: str  # "dense" or "moe"
    has_indexer: bool


@dataclass(frozen=True)
class ModelConfig:
    """Validated Hy4.1-flash checkpoint configuration."""

    text: dict
    quantization: dict
    vision: dict | None = None
    root: str | None = None
    draft: DFlyConfig | None = None

    @classmethod
    def load(cls, snapshot) -> ModelConfig:
        root = Path(snapshot)
        config = json.loads((root / "config.json").read_text())
        model = cls.from_dict(config)
        return cls(model.text, model.quantization, model.vision, str(root), model.draft)

    @classmethod
    def from_dict(cls, config: dict) -> ModelConfig:
        if not isinstance(config, dict):
            raise ValueError("Hy4.1-flash configuration must be a JSON object")
        if config.get("model_type") != MODEL_TYPE:
            raise ValueError(f"Hy4.1-flash requires model_type={MODEL_TYPE!r}, got {config.get('model_type')!r}")
        text = config.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("Hy4.1-flash requires a text_config object")
        architectures = config.get("architectures")
        if not isinstance(architectures, list) or not architectures:
            raise ValueError("Hy4.1-flash requires a nonempty architectures list")
        text_arch = text.get("architectures", [ARCHITECTURE])
        if text_arch != [ARCHITECTURE]:
            raise ValueError(f"Hy4.1-flash text_config.architectures must be [{ARCHITECTURE!r}]")
        if not (ARCHITECTURE in architectures or "HYV4FlashForConditionalGeneration" in architectures):
            raise ValueError(f"Hy4.1-flash requires one of the HYV4Flash architectures, got {architectures!r}")
        for name, expected in TEXT_GEOMETRY.items():
            if name in ("architectures", "model_type"):
                continue
            if text.get(name) != expected:
                raise ValueError(f"Hy4.1-flash {name} requires {expected!r}, got {text.get(name)!r}")
        if text.get("hidden_act") != "silu":
            raise ValueError("Hy4.1-flash requires hidden_act='silu'")
        if text.get("attention_bias") is not False:
            raise ValueError("Hy4.1-flash requires attention_bias=False")
        if text.get("gating_type") != "elementwise" or text.get("gated_mla") is not True:
            raise ValueError("Hy4.1-flash requires gated_mla=True with gating_type='elementwise'")
        if text.get("learnable_sink") is not True or text.get("qk_norm") is not True:
            raise ValueError("Hy4.1-flash requires learnable_sink=True and qk_norm=True")
        if text.get("sandwich_norm") is not True:
            raise ValueError("Hy4.1-flash requires sandwich_norm=True")
        if text.get("moe_router_use_sigmoid") is not True or text.get("moe_router_enable_expert_bias") is not True:
            raise ValueError("Hy4.1-flash requires a sigmoid router with expert bias")
        if text.get("norm_topk_prob") is not True:
            raise ValueError("Hy4.1-flash requires norm_topk_prob=True")
        if text.get("use_compressed_indexer") is not True or text.get("use_dsa") is not True:
            raise ValueError("Hy4.1-flash requires use_compressed_indexer=True and use_dsa=True")
        if text.get("compressed_indexer_key_pooling") != "gated":
            raise ValueError("Hy4.1-flash indexer requires gated key pooling")
        if text.get("compressed_indexer_num_attention_heads") != TEXT_GEOMETRY["index_n_heads"]:
            raise ValueError("Hy4.1-flash indexer head count must match index_n_heads")
        if text.get("compressed_indexer_head_dim") != TEXT_GEOMETRY["index_head_dim"]:
            raise ValueError("Hy4.1-flash indexer head dim must match index_head_dim")
        if text.get("num_nextn_predict_layers") != 0:
            raise ValueError("Hy4.1-flash target-only checkpoints require num_nextn_predict_layers=0")

        layer_types = text.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != TEXT_GEOMETRY["num_hidden_layers"]:
            raise ValueError("Hy4.1-flash layer_types must list every decoder layer")
        sparse = tuple(i for i, kind in enumerate(layer_types) if kind == "deepseek_sparse_attention")
        if sparse != SPARSE_LAYER_IDS or any(kind not in ("deepseek_sparse_attention", "sliding_attention") for kind in layer_types):
            raise ValueError("Hy4.1-flash requires the 12-layer sparse/sliding attention schedule")
        swa_pattern = text.get("swa_pattern")
        if swa_pattern is not None and tuple(i for i, flag in enumerate(swa_pattern) if flag == 0) != SPARSE_LAYER_IDS:
            raise ValueError("Hy4.1-flash swa_pattern must mark exactly the sparse layers")
        mlp_types = text.get("mlp_layer_types")
        if not isinstance(mlp_types, list) or len(mlp_types) != TEXT_GEOMETRY["num_hidden_layers"]:
            raise ValueError("Hy4.1-flash mlp_layer_types must list every decoder layer")
        if tuple(mlp_types) != ("dense",) * len(DENSE_MLP_LAYERS) + ("sparse",) * len(MOE_MLP_LAYERS):
            raise ValueError("Hy4.1-flash requires layer 0 dense and layers 1-41 sparse MoE")

        engram_ids = text.get("engram_layer_ids")
        if tuple(engram_ids or ()) != ENGRAM_CONFIG_LAYER_IDS:
            raise ValueError(f"Hy4.1-flash requires engram_layer_ids={list(ENGRAM_CONFIG_LAYER_IDS)}")
        head_vocab = text.get("engram_layer_head_vocab_sizes")
        if not isinstance(head_vocab, dict) or set(head_vocab) != {str(i) for i in ENGRAM_CONFIG_LAYER_IDS}:
            raise ValueError("Hy4.1-flash requires per-head Engram vocabulary sizes for every Engram layer")
        for layer_id in ENGRAM_CONFIG_LAYER_IDS:
            orders = head_vocab[str(layer_id)]
            if (not isinstance(orders, list) or len(orders) != ENGRAM_TABLE_ORDERS
                    or any(not isinstance(order, list) or len(order) != TEXT_GEOMETRY["engram_n_head_per_ngram"]
                           or any(type(size) is not int or size <= 0 for size in order) for order in orders)):
                raise ValueError(f"Hy4.1-flash Engram layer {layer_id} requires 2 orders of 8 positive head vocab sizes")
        if text.get("engram_embed_random_seed") is not None and type(text["engram_embed_random_seed"]) is not int:
            raise ValueError("Hy4.1-flash engram_embed_random_seed must be an integer")
        if text.get("engram_fp8_embedding") not in (None, False):
            raise ValueError("Hy4.1-flash Engram tables are K=4 EXL3 trellis, not FP8")

        rope = text.get("rope_parameters")
        if not isinstance(rope, dict):
            raise ValueError("Hy4.1-flash requires rope_parameters for sparse and sliding layers")
        for kind in ("deepseek_sparse_attention", "sliding_attention"):
            entry = rope.get(kind)
            expected_theta = ROPE_THETA_SPARSE if kind == "deepseek_sparse_attention" else ROPE_THETA_SLIDING
            if not isinstance(entry, dict) or entry.get("rope_type") != "default":
                raise ValueError(f"Hy4.1-flash {kind} requires rope_type='default'")
            if float(entry.get("rope_theta", 0.0)) != expected_theta:
                raise ValueError(f"Hy4.1-flash {kind} requires rope_theta={expected_theta}")
            if tuple(entry.get("mrope_section", ())) != ROPE_SECTIONS:
                raise ValueError(f"Hy4.1-flash {kind} requires mrope_section={list(ROPE_SECTIONS)}")
            if entry.get("mrope_interleaved") is not True:
                raise ValueError(f"Hy4.1-flash {kind} requires interleaved M-RoPE")

        quantization = config.get("quantization_config")
        if not isinstance(quantization, dict):
            raise ValueError("Hy4.1-flash checkpoint requires an EXL3 quantization_config")
        from .exl3 import validate_exl3_quantization

        validate_exl3_quantization(quantization)

        vision = config.get("vision_config")
        if vision is not None:
            for name, expected in VISION_GEOMETRY.items():
                if vision.get(name) != expected:
                    raise ValueError(f"Hy4.1-flash vision {name} requires {expected!r}, got {vision.get(name)!r}")
            for name, expected in VISION_TOKEN_IDS.items():
                if config.get(name) != expected:
                    raise ValueError(f"Hy4.1-flash requires {name}={expected}, got {config.get(name)!r}")
        draft = parse_dfly_config(config, SPARSE_LAYER_IDS)
        return cls(dict(text), dict(quantization), None if vision is None else dict(vision), None, draft)

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocabulary(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def is_exl3(self) -> bool:
        return self.quantization.get("quant_method") == "exl3"

    @property
    def sparse_layers(self) -> tuple[int, ...]:
        return SPARSE_LAYER_IDS

    @property
    def sliding_layers(self) -> tuple[int, ...]:
        return SLIDING_LAYER_IDS

    @property
    def engram_weight_layers(self) -> tuple[int, ...]:
        return ENGRAM_WEIGHT_LAYERS

    def layer(self, index: int) -> LayerGeometry:
        if not 0 <= index < self.layers:
            raise ValueError(f"layer index {index} is out of range")
        sparse = index in SPARSE_LAYER_IDS
        return LayerGeometry(
            index=index,
            attention="sparse" if sparse else "sliding",
            heads=TEXT_GEOMETRY["num_attention_heads"] if sparse else TEXT_GEOMETRY["swa_num_attention_heads"],
            head_dim=TEXT_GEOMETRY["qk_head_dim"],
            qk_nope_dim=TEXT_GEOMETRY["qk_nope_head_dim"],
            qk_rope_dim=TEXT_GEOMETRY["qk_rope_head_dim"],
            value_dim=TEXT_GEOMETRY["v_head_dim"],
            window=0 if sparse else TEXT_GEOMETRY["sliding_window"],
            mlp="dense" if index in DENSE_MLP_LAYERS else "moe",
            has_indexer=sparse,
        )


def engram_head_offsets(config: ModelConfig, layer: int) -> tuple[tuple[int, ...], int]:
    """Return row offsets of the 16 Engram heads for decoder `layer` and their total row count."""
    if layer not in ENGRAM_WEIGHT_LAYERS:
        raise ValueError(f"layer {layer} carries no Engram memory")
    sizes = config.text["engram_layer_head_vocab_sizes"][str(layer + 1)]
    flat = [int(size) for order in sizes for size in order]
    offsets, running = [], 0
    for size in flat:
        offsets.append(running)
        running += size
    return tuple(offsets), running
