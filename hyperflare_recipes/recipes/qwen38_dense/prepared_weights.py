# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct Qwen3.8/3.5 dense `ModelConfig` and `ModelWeights` from `PreparedWeightImporter`."""

from __future__ import annotations

import re

import torch

from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    linear_in_features,
    linear_out_features,
    reconstruct_dflash2_weights,
    reconstruct_linear_weight,
    reconstruct_module_weights,
)
from hyperflare_recipes.recipes.qwen38.geometry import SUPPORTED_VISION_GEOMETRIES

from .config import DEFAULT_SECTIONS, ModelConfig
from .weights import ModelWeights

_LAYER_GROUP_RE = re.compile(r"^layer-([0-9]+)(?:\[|$)")
_VISION_BLOCK_RE = re.compile(r"^blocks\.([0-9]+)\.")


def _layer_count(store: PreparedViewStore) -> int:
    indices: set[int] = set()
    for name in store.tensors:
        match = _LAYER_GROUP_RE.match(name)
        if match is not None:
            indices.add(int(match.group(1)))
    if not indices or sorted(indices) != list(range(len(indices))):
        raise ValueError(f"Qwen dense source core has invalid layer groups: {sorted(indices)}")
    return len(indices)


def _infer_vision_config(store: PreparedViewStore, hidden_size: int) -> dict:
    if not store.has_prefix("vision"):
        raise ValueError("image slots requested on rebuild, but source core has no vision weights")
    pos_embed = store.require("vision.parameters['pos_embed.weight']")
    num_pos, vis_hidden = int(pos_embed.shape[0]), int(pos_embed.shape[1])
    block_ids: set[int] = set()
    for key in (
        *store.child_keys("vision.parameters"),
        *store.child_keys("vision.projections"),
    ):
        match = _VISION_BLOCK_RE.match(key)
        if match is not None:
            block_ids.add(int(match.group(1)))
    if not block_ids or sorted(block_ids) != list(range(len(block_ids))):
        raise ValueError(f"Qwen dense vision catalog has invalid block indices: {sorted(block_ids)}")
    depth = len(block_ids)
    fc1 = reconstruct_linear_weight(store, "vision.projections['blocks.0.mlp.linear_fc1']")
    vis_intermediate = linear_out_features(fc1)
    matched = [
        geom
        for geom in SUPPORTED_VISION_GEOMETRIES
        if geom[0] == vis_hidden and geom[2] == vis_intermediate and geom[3] == depth
    ]
    if len(matched) != 1:
        raise ValueError(
            f"cannot match Qwen dense vision geometry (hidden={vis_hidden}, intermediate={vis_intermediate}, "
            f"depth={depth}) to SUPPORTED_VISION_GEOMETRIES"
        )
    vis_num_heads = matched[0][1]
    return {
        "model_type": "qwen3_5_vision",
        "hidden_size": vis_hidden,
        "num_heads": vis_num_heads,
        "intermediate_size": vis_intermediate,
        "depth": depth,
        "out_hidden_size": hidden_size,
        "num_position_embeddings": num_pos,
        "hidden_act": "gelu_pytorch_tanh",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
    }


def reconstruct_model_config(
    store: PreparedViewStore,
    importer: PreparedWeightImporter,
    *,
    context: int,
    mtp: bool,
    vision: bool,
) -> ModelConfig:
    """Reconstruct `ModelConfig` directly from `PreparedWeightCatalog` shapes and metadata."""
    embed = store.require("embedding.weight")
    vocab_size, hidden_size = int(embed.shape[0]), int(embed.shape[1])
    num_layers = _layer_count(store)

    layer_types: list[str] = []
    linear_value_heads: int | None = None
    linear_key_heads: int | None = None
    num_attention_heads: int | None = None
    num_kv_heads: int | None = None
    intermediate_size: int | None = None

    for index in range(num_layers):
        group = f"layer-{index:03d}"
        mod_prefix = f"{group}[0]"
        proj_prefix = f"{group}[1]"
        if store.has(f"{mod_prefix}.linear_attn.A_log"):
            layer_types.append("linear_attention")
            a_log = store.require(f"{mod_prefix}.linear_attn.A_log")
            conv_w = store.require(f"{mod_prefix}.linear_attn.conv1d.weight")
            v_heads = int(a_log.shape[0])
            conv_channels = int(conv_w.shape[0])
            if conv_channels % 128 != 0 or (conv_channels // 128 - v_heads) % 2 != 0:
                raise ValueError(f"layer {index}: invalid GDN conv1d width {conv_channels} for v_heads={v_heads}")
            k_heads = (conv_channels // 128 - v_heads) // 2
            if linear_value_heads is None:
                linear_value_heads, linear_key_heads = v_heads, k_heads
        else:
            layer_types.append("full_attention")
            o_key = f"{proj_prefix}['layers.{index}.self_attn.o_proj']"
            o_w = (
                reconstruct_linear_weight(store, o_key)
                if store.has_prefix(o_key)
                else store.require(f"{mod_prefix}.self_attn.o_proj.weight")
            )
            attn_heads = linear_in_features(o_w) // 256
            if num_attention_heads is None:
                num_attention_heads = attn_heads
            k_key = f"{proj_prefix}['layers.{index}.self_attn.k_proj']"
            kv_key = f"{proj_prefix}['layers.{index}.self_attn.kv_proj']"
            qgkv_key = f"{proj_prefix}['layers.{index}.self_attn.qgkv_proj']"
            if store.has_prefix(k_key):
                kv_h = linear_out_features(reconstruct_linear_weight(store, k_key)) // 256
            elif store.has(f"{mod_prefix}.self_attn.k_proj.weight"):
                kv_h = int(store.require(f"{mod_prefix}.self_attn.k_proj.weight").shape[0]) // 256
            elif store.has_prefix(kv_key):
                kv_h = linear_out_features(reconstruct_linear_weight(store, kv_key)) // (2 * 256)
            elif store.has_prefix(qgkv_key):
                total_out = linear_out_features(reconstruct_linear_weight(store, qgkv_key))
                kv_h = (total_out - 2 * attn_heads * 256) // (2 * 256)
            else:
                raise ValueError(f"layer {index}: cannot infer num_key_value_heads from attention views")
            if num_kv_heads is None:
                num_kv_heads = kv_h

        if intermediate_size is None:
            down_key = f"{proj_prefix}['layers.{index}.mlp.down_proj']"
            if store.has_prefix(down_key):
                intermediate_size = linear_in_features(reconstruct_linear_weight(store, down_key))
            elif store.has(f"{mod_prefix}.mlp.down_proj.weight"):
                intermediate_size = int(store.require(f"{mod_prefix}.mlp.down_proj.weight").shape[1])

    if (
        linear_value_heads is None
        or linear_key_heads is None
        or num_attention_heads is None
        or num_kv_heads is None
        or intermediate_size is None
    ):
        raise ValueError("Qwen dense source core catalog is missing required layer geometry views")

    head_spec = store.spec("head")
    embed_spec = store.spec("embedding.weight")
    tie_word_embeddings = (
        head_spec is not None
        and embed_spec is not None
        and (head_spec.allocation, head_spec.offset, head_spec.nbytes)
        == (embed_spec.allocation, embed_spec.offset, embed_spec.nbytes)
    )

    frontend = importer.frontend or {}
    raw_eos = frontend.get("eos_token_ids") or [248046]
    eos_token_id = int(raw_eos[0]) if isinstance(raw_eos, (list, tuple)) else int(raw_eos)

    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": 256,
        "linear_num_key_heads": linear_key_heads,
        "linear_num_value_heads": linear_value_heads,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": max(262144, int(context)),
        "layer_types": layer_types,
        "tie_word_embeddings": tie_word_embeddings,
        "eos_token_id": eos_token_id,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": list(DEFAULT_SECTIONS),
        },
    }
    raw: dict = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text,
        "tie_word_embeddings": tie_word_embeddings,
    }
    if vision:
        raw["vision_config"] = _infer_vision_config(store, hidden_size)
    model_config = ModelConfig.from_dict(raw, vision=vision)

    if mtp:
        if not store.has_prefix("draft"):
            raise ValueError("MTP/DFlash2 requested on rebuild, but source core has no draft weights")
        from .draft_config import PROFILE, from_dict as draft_from_dict

        model_config = ModelConfig(
            text=model_config.text,
            quantization=model_config.quantization,
            draft=draft_from_dict(PROFILE, model_config),
            vision=model_config.vision,
        )
    return model_config


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    context: int,
    mtp: bool,
    vision: bool,
    draft_head_quantization: str | None = None,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct `ModelWeights` from `PreparedWeightImporter` without source checkpoint files."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(importer, rank=rank, device=device)
    store.reject_external_extents("qwen38_dense")

    model_config = reconstruct_model_config(
        store, importer, context=context, mtp=mtp, vision=vision,
    )
    tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(model_config.text))
    reconstruct_module_weights(store, "embedding", tree.embed_tokens)
    reconstruct_module_weights(store, "norm", tree.norm)

    projections: dict[str, object] = {}
    for index, layer in enumerate(tree.layers):
        group = f"layer-{index:03d}"
        reconstruct_module_weights(store, f"{group}[0]", layer, skip_missing=True)
        for key in store.child_keys(f"{group}[1]"):
            projections[key] = reconstruct_linear_weight(store, f"{group}[1][{key!r}]")

    head = reconstruct_linear_weight(store, "head")
    if (
        isinstance(head, torch.Tensor)
        and head.data_ptr() == tree.embed_tokens.weight.data_ptr()
        and head.shape == tree.embed_tokens.weight.shape
        and head.dtype == tree.embed_tokens.weight.dtype
    ):
        head = tree.embed_tokens.weight

    vision_weights = None
    if vision:
        from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

        vis_params = {
            key: store.require(f"vision.parameters[{key!r}]")
            for key in store.child_keys("vision.parameters")
        }
        vis_projs = {
            key: reconstruct_linear_weight(store, f"vision.projections[{key!r}]")
            for key in store.child_keys("vision.projections")
        }
        vision_weights = VisionWeights(parameters=vis_params, projections=vis_projs)

    draft = None
    draft_head = None
    if mtp:
        draft = reconstruct_dflash2_weights(store, "draft")
        if store.has_prefix("draft_head"):
            draft_head = reconstruct_linear_weight(store, "draft_head")
        elif draft_head_quantization is not None:
            raise ValueError(
                f"--draft-head-quantization {draft_head_quantization!r} requested on rebuild, "
                "but source core has no draft_head weights"
            )

    return ModelWeights(
        config=model_config,
        tree=tree,
        projections=projections,
        head=head,
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        shard=TensorParallelShard(rank, 1),
        draft=draft,
        draft_head=draft_head,
        vision=vision_weights,
    )
