# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct Gemma 4 `ModelConfig` and `ModelWeights` from `PreparedWeightImporter`."""

from __future__ import annotations

from dataclasses import replace

import torch

from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter

from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    linear_in_features,
    linear_out_features,
    reconstruct_linear_weight,
    reconstruct_prepared_experts,
)

from .config import (
    DraftConfig,
    ModelConfig,
    VISION_HIDDEN,
    VISION_MAX_POSITION_ID,
    VISION_PATCH_SIZE,
    VISION_POOLING,
)
from .vision import VisionWeights
from .weights import (
    BF16ExpertsWeight,
    DraftWeights,
    ModelWeights,
    NVFP4ExpertsWeight,
    PLEWeights,
)

_ROPE_PARAMETERS = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {
        "rope_theta": 10000.0,
        "rope_type": "default",
    },
}

_STANDARD_VISION_CONFIG = {
    "model_type": "gemma4_vision",
    "hidden_size": VISION_HIDDEN,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "intermediate_size": 4304,
    "patch_size": VISION_PATCH_SIZE,
    "pooling_kernel_size": VISION_POOLING,
    "position_embedding_size": VISION_MAX_POSITION_ID,
    "standardize": True,
    "use_clipped_linears": False,
    "rms_norm_eps": 1e-6,
    "hidden_activation": "gelu_pytorch_tanh",
}


def _reconstruct_experts(store: PreparedViewStore, prefix: str, *, hidden: int, inter: int, num_experts: int, shard):
    from b12x.moe import fused_moe as moe

    if store.has(f"{prefix}.gate_up_proj") and store.has(f"{prefix}.down_proj"):
        return BF16ExpertsWeight(
            gate_up_proj=store.require(f"{prefix}.gate_up_proj"),
            down_proj=store.require(f"{prefix}.down_proj"),
        )
    if store.has(f"{prefix}.gate_up_weight") and store.has(f"{prefix}.down_weight"):
        return NVFP4ExpertsWeight(
            gate_up_weight=store.require(f"{prefix}.gate_up_weight"),
            gate_up_scale=store.require(f"{prefix}.gate_up_scale"),
            gate_up_scale_2=store.require(f"{prefix}.gate_up_scale_2"),
            down_weight=store.require(f"{prefix}.down_weight"),
            down_scale=store.require(f"{prefix}.down_scale"),
            down_scale_2=store.require(f"{prefix}.down_scale_2"),
        )
    impl_prefix = f"{prefix}._impl" if store.has_prefix(f"{prefix}._impl") else prefix
    if not store.has(f"{impl_prefix}.w1_fp4"):
        raise ValueError(f"{prefix}: unrecognized Gemma 4 experts layout in catalog")
    a1 = store.require(f"{impl_prefix}.a1_gscale")
    local_inter = inter // shard.world_size
    act_mode = "a4" if (a1.numel() > 1 or float(a1.float().mean().item()) != 1.0) else "a16"
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w31"),
        activation=moe.ActivationSpec(mode=act_mode, nonlinearity="geglu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=hidden, intermediate_size=local_inter),
    )
    return reconstruct_prepared_experts(store, prefix, plan=plan)


def reconstruct_model_config(
    store: PreparedViewStore,
    importer: PreparedWeightImporter,
    *,
    shard,
    has_vision: bool,
    drafting: bool,
) -> ModelConfig:
    """Reconstruct Gemma 4 `ModelConfig` (E2B/E4B/12B/26B-A4B/31B) from catalog views."""
    world = shard.world_size
    embed = store.require("weights.embedding")
    vocab_size, hidden_size = int(embed.shape[0]), int(embed.shape[1])
    layer_indices = store.child_indices("weights.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"Gemma 4 source core has invalid layer indices: {layer_indices}")
    num_layers = len(layer_indices)

    layer_types: list[str] = []
    num_kv_shared_layers = 0
    num_attention_heads: int | None = None
    num_kv_heads: int | None = None
    num_global_kv_heads: int | None = None
    attention_k_eq_v = False
    intermediate_size: int | None = None
    use_double_wide_mlp = False
    enable_moe_block = False
    num_experts: int | None = None
    moe_intermediate_size: int | None = None

    for index in range(num_layers):
        lp = f"weights.layers[{index}]"
        q_norm = store.require(f"{lp}['q_norm']")
        hdim = int(q_norm.shape[0])
        is_full = hdim == 512
        layer_types.append("full_attention" if is_full else "sliding_attention")

        o_proj = reconstruct_linear_weight(store, f"{lp}['o_proj']")
        local_q = linear_in_features(o_proj)
        if num_attention_heads is None:
            num_attention_heads = (local_q // hdim) * world

        if not store.has_prefix(f"{lp}['k_proj']") and not store.has_prefix(f"{lp}['qkv_proj']"):
            num_kv_shared_layers += 1
        else:
            has_v = store.has_prefix(f"{lp}['v_proj']")
            if is_full and not has_v and not store.has_prefix(f"{lp}['qkv_proj']"):
                attention_k_eq_v = True
            if store.has_prefix(f"{lp}['k_proj']"):
                k_proj = reconstruct_linear_weight(store, f"{lp}['k_proj']")
                local_kv = linear_out_features(k_proj) // hdim
            else:
                qkv = reconstruct_linear_weight(store, f"{lp}['qkv_proj']")
                rem = linear_out_features(qkv) - local_q
                local_kv = rem // (2 * hdim)
            if is_full:
                if num_global_kv_heads is None:
                    num_global_kv_heads = local_kv * world if world == 1 else local_kv
            else:
                if num_kv_heads is None:
                    num_kv_heads = local_kv * world if (local_kv * world <= num_attention_heads) else local_kv

        down_proj = reconstruct_linear_weight(store, f"{lp}['down_proj']")
        layer_inter = linear_in_features(down_proj) * world
        if intermediate_size is None:
            intermediate_size = layer_inter
        elif layer_inter == 2 * intermediate_size:
            use_double_wide_mlp = True

        if store.has(f"{lp}['router_proj']"):
            enable_moe_block = True
            if num_experts is None:
                router = store.require(f"{lp}['router_proj']")
                num_experts = int(router.shape[0])
                ep = f"{lp}['experts']"
                if store.has(f"{ep}.down_proj"):
                    moe_intermediate_size = int(store.require(f"{ep}.down_proj").shape[2]) * world
                elif store.has(f"{ep}.down_weight"):
                    moe_intermediate_size = int(store.require(f"{ep}.down_weight").shape[2]) * 2 * world
                else:
                    impl_p = f"{ep}._impl" if store.has_prefix(f"{ep}._impl") else ep
                    moe_intermediate_size = int(store.require(f"{impl_p}.w2_fp4").shape[2]) * 2 * world

    # Disambiguate replicated KV heads on TP > 1 for canonical Gemma 4 sizes.
    if hidden_size == 1536:
        num_kv_heads = 1
        num_global_kv_heads = None
    elif hidden_size == 2560:
        num_kv_heads = 2
        num_global_kv_heads = None
    elif hidden_size == 3840:
        num_kv_heads = 8
        num_global_kv_heads = 1
        attention_k_eq_v = True
    elif hidden_size == 2816:
        num_kv_heads = 8
        num_global_kv_heads = 2
        attention_k_eq_v = True
    elif hidden_size == 5376:
        num_kv_heads = 16
        num_global_kv_heads = 4
        attention_k_eq_v = True

    if num_attention_heads is None or num_kv_heads is None or intermediate_size is None:
        raise ValueError("Gemma 4 source core catalog is missing required attention or MLP views")

    ple_dim = 0
    ple_vocab = vocab_size
    if store.has_prefix("weights.ple"):
        ple_embed = store.require("weights.ple.embedding")
        ple_vocab = int(ple_embed.shape[0])
        ple_dim = int(ple_embed.shape[1]) // num_layers

    head_spec = store.spec("weights.head")
    embed_spec = store.spec("weights.embedding")
    tie_word_embeddings = (
        head_spec is not None
        and embed_spec is not None
        and (head_spec.allocation, head_spec.offset, head_spec.nbytes)
        == (embed_spec.allocation, embed_spec.offset, embed_spec.nbytes)
    )

    is_unified = hidden_size == 3840
    architecture = (
        "Gemma4UnifiedForConditionalGeneration" if is_unified else "Gemma4ForConditionalGeneration"
    )
    text_model_type = "gemma4_unified_text" if is_unified else "gemma4_text"
    sliding_window = 512 if ple_dim > 0 else 1024
    max_pos = 131072 if ple_dim > 0 else 262144

    frontend = importer.frontend or {}
    eos_token_id = frontend.get("eos_token_ids") or [1, 106]

    text: dict = {
        "model_type": text_model_type,
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_bias": False,
        "head_dim": 256,
        "global_head_dim": 512,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "vocab_size_per_layer_input": ple_vocab,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_kv_heads,
        "sliding_window": sliding_window,
        "max_position_embeddings": max_pos,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "attention_k_eq_v": attention_k_eq_v,
        "num_kv_shared_layers": num_kv_shared_layers,
        "use_double_wide_mlp": use_double_wide_mlp,
        "hidden_size_per_layer_input": ple_dim,
        "enable_moe_block": enable_moe_block,
        "tie_word_embeddings": tie_word_embeddings,
        "layer_types": layer_types,
        "eos_token_id": eos_token_id,
        "rope_parameters": _ROPE_PARAMETERS,
    }
    if num_global_kv_heads is not None:
        text["num_global_key_value_heads"] = num_global_kv_heads
    if enable_moe_block:
        text["num_experts"] = num_experts
        text["top_k_experts"] = 8
        text["moe_intermediate_size"] = moe_intermediate_size

    raw: dict = {
        "architectures": [architecture],
        "text_config": text,
    }
    if has_vision:
        raw["vision_config"] = dict(_STANDARD_VISION_CONFIG)
    model = ModelConfig.from_dict(raw)

    if drafting:
        if not store.has_prefix("weights.draft"):
            raise ValueError("speculation requested on Gemma 4 rebuild, but source core has no draft weights")
        dp = "weights.draft"
        d_pre = store.require(f"{dp}.pre_projection")
        d_hidden = int(d_pre.shape[0])
        d_indices = store.child_indices(f"{dp}.layers")
        d_layer_types: list[str] = []
        d_heads: int | None = None
        d_inter: int | None = None
        for idx in d_indices:
            dlp = f"{dp}.layers[{idx}]"
            q_n = store.require(f"{dlp}['q_norm']")
            dhdim = int(q_n.shape[0])
            d_layer_types.append("full_attention" if dhdim == 512 else "sliding_attention")
            if d_heads is None:
                o_p = store.require(f"{dlp}['o_proj']")
                d_heads = (int(o_p.shape[1]) // dhdim) * world
                g_p = store.require(f"{dlp}['gate_proj']")
                d_inter = int(g_p.shape[0]) * world
        ordered = store.has(f"{dp}.centroids")
        centroids = int(store.require(f"{dp}.centroids").shape[0]) if ordered else 2048
        d_arch = "Gemma4UnifiedAssistantForCausalLM" if is_unified else "Gemma4AssistantForCausalLM"
        d_model_type = "gemma4_unified_assistant" if is_unified else "gemma4_assistant"
        draft_text: dict = {
            "model_type": text_model_type,
            "vocab_size": vocab_size,
            "hidden_size": d_hidden,
            "intermediate_size": d_inter,
            "num_hidden_layers": len(d_indices),
            "num_attention_heads": d_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": sliding_window,
            "attention_k_eq_v": attention_k_eq_v,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "rms_norm_eps": 1e-6,
            "layer_types": d_layer_types,
            "rope_parameters": _ROPE_PARAMETERS,
        }
        if num_global_kv_heads is not None:
            draft_text["num_global_key_value_heads"] = num_global_kv_heads
        draft_raw = {
            "architectures": [d_arch],
            "model_type": d_model_type,
            "backbone_hidden_size": hidden_size,
            "use_ordered_embeddings": ordered,
            "num_centroids": centroids,
            "centroid_intermediate_top_k": 32,
            "text_config": draft_text,
        }
        model = replace(model, draft=DraftConfig.from_dict(draft_raw, model))
    return model


def _reconstruct_draft(store: PreparedViewStore) -> DraftWeights:
    dp = "weights.draft"
    layers = []
    for index in store.child_indices(f"{dp}.layers"):
        dlp = f"{dp}.layers[{index}]"
        layers.append({
            key: store.require(f"{dlp}[{key!r}]")
            for key in store.child_keys(dlp)
        })
    return DraftWeights(
        pre_projection=store.require(f"{dp}.pre_projection"),
        post_projection=store.require(f"{dp}.post_projection"),
        norm=store.require(f"{dp}.norm"),
        head=store.require(f"{dp}.head"),
        layers=tuple(layers),
        centroids=store.get(f"{dp}.centroids"),
        token_ordering=store.get(f"{dp}.token_ordering"),
    )


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    shard,
    drafting: bool,
    language_model_only: bool,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct Gemma 4 `ModelWeights` from `PreparedWeightImporter`."""
    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(importer, rank=rank, device=device)
    store.reject_external_extents("gemma4")

    has_vision = (not language_model_only) and store.has_prefix("weights.vision")
    config = reconstruct_model_config(
        store, importer, shard=shard, has_vision=has_vision, drafting=drafting,
    )
    embedding = store.require("weights.embedding")
    norm = store.require("weights.norm")
    head = reconstruct_linear_weight(store, "weights.head")
    if (
        isinstance(head, torch.Tensor)
        and head.data_ptr() == embedding.data_ptr()
        and head.shape == embedding.shape
        and head.dtype == embedding.dtype
    ):
        head = embedding

    ple = None
    if store.has_prefix("weights.ple"):
        ple = PLEWeights(
            embedding=store.require("weights.ple.embedding"),
            projection=reconstruct_linear_weight(store, "weights.ple.projection"),
            norm=store.require("weights.ple.norm"),
        )

    layers: list[dict] = []
    for index in range(config.num_layers):
        lp = f"weights.layers[{index}]"
        layer_dict: dict[str, object] = {}
        for key in store.child_keys(lp):
            sub = f"{lp}[{key!r}]"
            if key == "experts":
                layer_dict[key] = _reconstruct_experts(
                    store,
                    sub,
                    hidden=config.hidden,
                    inter=int(config.text["moe_intermediate_size"]),
                    num_experts=int(config.text["num_experts"]),
                    shard=shard,
                )
            elif store.has(sub):
                layer_dict[key] = store.require(sub)
            else:
                layer_dict[key] = reconstruct_linear_weight(store, sub)
        layers.append(layer_dict)

    draft = _reconstruct_draft(store) if drafting else None

    vision = None
    if has_vision:
        vis_params = {
            key: store.require(f"weights.vision.parameters[{key!r}]")
            for key in store.child_keys("weights.vision.parameters")
        }
        vision = VisionWeights(
            parameters=vis_params,
            std_bias=store.require("weights.vision.std_bias"),
            std_scale=store.require("weights.vision.std_scale"),
            projection=store.require("weights.vision.projection"),
        )

    return ModelWeights(
        config=config,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        ple=ple,
        shard=shard,
        draft=draft,
        vision=vision,
    )
