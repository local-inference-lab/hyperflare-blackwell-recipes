# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct GLM-5.3 Flash `ModelWeights` and tree config from `PreparedWeightImporter`."""

from __future__ import annotations

import hashlib
from types import MappingProxyType

import torch

from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    linear_out_features,
    reconstruct_linear_weight,
    reconstruct_mlp_weights,
    reconstruct_prepared_experts,
)
from hyperflare_recipes.components.weights import MLPWeights

from .steering import LayerSteering, SteeringSidecar
from .vision import VisionWeights
from .weights import LayerWeights, ModelWeights, MoEWeights, MTPWeights

_LINEAR_ATTENTION_KEYS = frozenset({
    "f_b_proj", "g_b_proj", "input_proj", "g_a_proj", "o_proj",
    "indexer.wq_b", "qkv_a_proj", "q_b_proj", "kv_b_proj",
})


def reconstruct_layer_types(store: PreparedViewStore) -> tuple[str, ...]:
    """Infer the 45 GLM-5.3 layer types (`linear_attention` vs `indexed_attention`) from catalog views."""
    layer_indices = store.child_indices("weights.layers")
    if layer_indices != list(range(45)):
        raise ValueError(f"GLM-5.3 source core requires 45 layers, got indices {layer_indices}")
    types: list[str] = []
    for index in range(45):
        ap = f"weights.layers[{index}].attention"
        if store.has(f"{ap}['A_log']"):
            types.append("linear_attention")
        elif store.has_prefix(f"{ap}['qkv_a_proj']"):
            types.append("indexed_attention")
        else:
            raise ValueError(f"GLM-5.3 layer {index}: cannot infer attention type from catalog views")
    return tuple(types)


def build_model_tree(layer_types: tuple[str, ...]):
    """Build a canonical meta-device `Glm5NextForConditionalGeneration` tree from inferred `layer_types`."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    cfg_dict = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {
            "model_type": "glm5_next_text",
            "hidden_size": 4096,
            "num_hidden_layers": 45,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 288,
            "n_shared_experts": 1,
            "first_k_dense_replace": 3,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 256,
            "qk_rope_head_dim": 0,
            "v_head_dim": 256,
            "linear_num_heads": 64,
            "linear_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "swiglu_limit": 10.0,
            "hc_mult": 4,
            "vocab_size": 154880,
            "layer_types": list(layer_types),
        },
    }
    return canonical_tree(Glm5NextForConditionalGeneration, Glm5NextConfig.from_dict(cfg_dict))


def _reconstruct_attention_dict(store: PreparedViewStore, prefix: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for key in store.child_keys(prefix):
        sub = f"{prefix}[{key!r}]"
        if key in _LINEAR_ATTENTION_KEYS or not store.has(sub):
            result[key] = reconstruct_linear_weight(store, sub)
        else:
            result[key] = store.require(sub)
    return result


def _reconstruct_moe_weights(
    store: PreparedViewStore,
    prefix: str,
    *,
    shard,
    expert_activation: str,
    sm103: bool,
) -> MoEWeights:
    from b12x.moe import fused_moe as moe

    ep = f"{prefix}.experts"
    impl_prefix = f"{ep}._impl" if store.has_prefix(f"{ep}._impl") else ep
    if not store.has(f"{impl_prefix}.w1_fp4"):
        raise ValueError(
            f"{ep}: GLM-5.3 rebuild requires resident FP4/MXFP8 PreparedExperts views "
            "(tiered offload and CSF scale-compressed cores are unsupported)"
        )
    w1_t = store.require(f"{impl_prefix}.w1_fp4")
    s1_t = store.require(f"{impl_prefix}.w1_blockscale")
    local_inter = 2048 // shard.world_size
    if w1_t.dtype == torch.float8_e4m3fn:
        plan = moe.plan_weights(
            source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0),
            geometry=moe.MoEGeometry(num_experts=288, hidden_size=4096, intermediate_size=local_inter),
        )
        experts = reconstruct_prepared_experts(store, ep, plan=plan)
    else:
        src_fmt = "modelopt_nvfp4" if s1_t.dtype == torch.float8_e4m3fn else "fp4_e8m0_k32"
        act_mode = expert_activation if src_fmt == "modelopt_nvfp4" else "a16"
        a4_prefill = True if (act_mode == "a16" and src_fmt == "modelopt_nvfp4" and not sm103) else None
        plan = moe.plan_weights(
            source=moe.PackedSource(format=src_fmt, w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode=act_mode,
                nonlinearity="silu",
                io_dtype=torch.bfloat16,
                swiglu_limit=10.0,
                **({} if a4_prefill is None else {"a4_prefill": a4_prefill}),
            ),
            geometry=moe.MoEGeometry(num_experts=288, hidden_size=4096, intermediate_size=local_inter),
        )
        experts = reconstruct_prepared_experts(store, ep, plan=plan)
    return MoEWeights(
        router=store.require(f"{prefix}.router"),
        correction=store.require(f"{prefix}.correction"),
        experts=experts,
        shared=reconstruct_mlp_weights(store, f"{prefix}.shared"),
        experts_a4_prefill=False,
    )


def _reconstruct_steering(store: PreparedViewStore) -> SteeringSidecar | None:
    if not store.has_prefix("weights.steering"):
        return None
    layers: dict[int, LayerSteering] = {}
    hasher = hashlib.sha256()
    for index in store.child_indices("weights.steering.layers"):
        lp = f"weights.steering.layers[{index}]"
        basis = store.require(f"{lp}.basis")
        read_basis = store.get(f"{lp}.read_basis")
        head_read_basis = store.get(f"{lp}.head_read_basis")
        strength = store.require(f"{lp}.strength")
        read_site = "pre_o_proj" if (read_basis is not None and read_basis.shape[1] != basis.shape[1]) else "post_o_proj"
        layers[index] = LayerSteering(
            strength=strength,
            basis=basis,
            read_basis=read_basis,
            read_site=read_site,
            head_read_basis=head_read_basis,
        )
        hasher.update(f"{index}:{tuple(basis.shape)}".encode("ascii"))
    return SteeringSidecar(MappingProxyType(layers), hasher.digest())


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    shard,
    mtp: bool,
    expert_activation: str,
    language_model_only: bool,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct GLM-5.3 Flash `ModelWeights` from `PreparedWeightImporter`."""
    from hyperflare_recipes.components.sm103 import is_sm103

    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(importer, rank=rank, device=device)
    store.reject_external_extents("glm53")

    layer_types = reconstruct_layer_types(store)
    tree = build_model_tree(layer_types)

    embed = store.require("weights.tree.model.language_model.embed_tokens.weight")
    norm = store.require("weights.tree.model.language_model.norm.weight")
    tree.model.language_model.embed_tokens.weight = torch.nn.Parameter(embed, requires_grad=False)
    tree.model.language_model.norm.weight = torch.nn.Parameter(norm, requires_grad=False)

    head = reconstruct_linear_weight(store, "weights.head")
    if isinstance(head, torch.Tensor):
        tree.lm_head.weight = torch.nn.Parameter(head, requires_grad=False)
    tree.lm_head.out_features = linear_out_features(head)

    sm103 = is_sm103(device) if device.type == "cuda" else False
    layers: list[LayerWeights] = []
    for index in range(45):
        lp = f"weights.layers[{index}]"
        attn = _reconstruct_attention_dict(store, f"{lp}.attention")
        if index < 3:
            mlp: MLPWeights | MoEWeights = reconstruct_mlp_weights(store, f"{lp}.mlp")
        else:
            mlp = _reconstruct_moe_weights(
                store, f"{lp}.mlp", shard=shard, expert_activation=expert_activation, sm103=sm103,
            )
        residual = {
            key: store.require(f"{lp}.residual[{key!r}]")
            for key in store.child_keys(f"{lp}.residual")
        }
        layers.append(LayerWeights(attention=attn, mlp=mlp, residual=residual))

    draft = None
    if mtp:
        if not store.has_prefix("weights.mtp"):
            raise ValueError("MTP requested on GLM-5.3 rebuild, but source core has no MTP weights")
        mp = "weights.mtp"
        mtp_attn = _reconstruct_attention_dict(store, f"{mp}.attention")
        mtp_mlp = _reconstruct_moe_weights(
            store, f"{mp}.mlp", shard=shard, expert_activation=expert_activation, sm103=sm103,
        )
        mtp_tensors = {}
        for key in store.child_keys(f"{mp}.tensors"):
            sub = f"{mp}.tensors[{key!r}]"
            mtp_tensors[key] = store.require(sub) if store.has(sub) else reconstruct_linear_weight(store, sub)
        draft_head = (
            reconstruct_linear_weight(store, f"{mp}.draft_head")
            if store.has_prefix(f"{mp}.draft_head")
            else None
        )
        draft = MTPWeights(attention=mtp_attn, mlp=mtp_mlp, tensors=mtp_tensors, draft_head=draft_head)

    vision = None
    if not language_model_only:
        if not store.has_prefix("weights.vision"):
            raise ValueError("vision requested on GLM-5.3 rebuild, but source core has no vision weights")
        vis_params = {
            key: store.require(f"weights.vision.parameters[{key!r}]")
            for key in store.child_keys("weights.vision.parameters")
        }
        vis_projs = {
            key: reconstruct_linear_weight(store, f"weights.vision.projections[{key!r}]")
            for key in store.child_keys("weights.vision.projections")
        }
        vision = VisionWeights(
            parameters=vis_params,
            projections=vis_projs,
            downsample=store.require("weights.vision.downsample"),
        )

    steering = _reconstruct_steering(store)
    return ModelWeights(
        tree=tree,
        shard=shard,
        layers=tuple(layers),
        expert_scale_scratch=None,
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        head=head,
        mtp=draft,
        vision=vision,
        steering=steering,
    )
