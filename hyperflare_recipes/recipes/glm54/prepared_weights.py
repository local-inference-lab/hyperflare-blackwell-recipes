# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct GLM-5.4 `Glm54Config` and `ModelWeights` from `PreparedWeightImporter`."""

from __future__ import annotations

import torch

from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter

from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    linear_out_features,
    reconstruct_linear_weight,
    reconstruct_mlp_weights,
    reconstruct_prepared_experts,
)
from hyperflare_recipes.components.weights import MLPWeights

from .model import (
    DEFAULT_EOS_TOKEN_IDS,
    DEFAULT_MROPE_SECTION,
    DEFAULT_TEXT_ROPE_THETA,
    Glm54Config,
    Glm54ForConditionalGeneration,
    Glm54TextConfig,
    Glm54VisionConfig,
)
from .vision import VisionWeights
from .weights import (
    BF16ExpertWeights,
    LayerWeights,
    LoopGateWeights,
    ModelWeights,
    MoEWeights,
    MTPWeights,
)

_LINEAR_ATTENTION_KEYS = frozenset({
    "qkv_a_proj", "q_b_proj", "kv_b_proj", "o_proj",
    "indexer.wk", "indexer.wq_b", "indexer.weights_proj",
})


def reconstruct_model_config(
    store: PreparedViewStore,
    importer: PreparedWeightImporter,
    *,
    shard,
    has_vision: bool,
) -> Glm54Config:
    """Reconstruct `Glm54Config` from `PreparedWeightCatalog` views and metadata."""
    embed = store.require("weights.embedding")
    vocab_size, hidden_size = int(embed.shape[0]), int(embed.shape[1])
    layer_indices = store.child_indices("weights.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"GLM-5.4 source core has invalid layer indices: {layer_indices}")
    num_layers = len(layer_indices)

    indexer_types: list[str] = []
    mlp_layer_types: list[str] = []
    dense_intermediate: int | None = None
    moe_intermediate: int | None = None
    n_routed_experts: int | None = None

    for index in range(num_layers):
        lp = f"weights.layers[{index}]"
        is_full_idx = store.has_prefix(f"{lp}.attention['indexer.wq_b']")
        indexer_types.append("full" if is_full_idx else "shared")
        if store.has(f"{lp}.mlp.router"):
            mlp_layer_types.append("sparse")
            if n_routed_experts is None:
                n_routed_experts = int(store.require(f"{lp}.mlp.router").shape[0])
                shared_up = reconstruct_linear_weight(store, f"{lp}.mlp.shared.gate_up")
                moe_intermediate = (linear_out_features(shared_up) // 2) * shard.world_size
        else:
            mlp_layer_types.append("dense")
            if dense_intermediate is None:
                gate_up = reconstruct_linear_weight(store, f"{lp}.mlp.gate_up")
                dense_intermediate = (linear_out_features(gate_up) // 2) * shard.world_size

    first_dense = 0
    while first_dense < num_layers and mlp_layer_types[first_dense] == "dense":
        first_dense += 1

    gate_indices = store.child_indices("weights.loop_gates")
    loop_cycles = max(2, len(gate_indices) + 1)

    frontend = importer.frontend or {}
    raw_eos = frontend.get("eos_token_ids") or list(DEFAULT_EOS_TOKEN_IDS)
    eos_tuple = tuple(int(v) for v in raw_eos) if isinstance(raw_eos, (list, tuple)) else (int(raw_eos),)

    q_b = reconstruct_linear_weight(store, "weights.layers[0].attention['q_b_proj']")
    num_heads = (linear_out_features(q_b) // 256) * shard.world_size

    text_cfg = Glm54TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=12288 if dense_intermediate is None else dense_intermediate,
        moe_intermediate_size=2048 if moe_intermediate is None else moe_intermediate,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        n_routed_experts=256 if n_routed_experts is None else n_routed_experts,
        first_k_dense_replace=first_dense,
        loop_prelude_layers=26 if num_layers == 78 else max(0, first_dense),
        loop_layers=28 if num_layers == 78 else max(1, num_layers - first_dense),
        loop_coda_layers=24 if num_layers == 78 else 0,
        loop_cycles=loop_cycles,
        pad_token_id=154820 if vocab_size > 154820 else None,
        eos_token_id=eos_tuple,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": DEFAULT_TEXT_ROPE_THETA,
            "partial_rotary_factor": 1.0,
            "mrope_section": list(DEFAULT_MROPE_SECTION),
        },
        indexer_types=tuple(indexer_types),
        layer_types=("indexed_attention",) * num_layers,
        mlp_layer_types=tuple(mlp_layer_types),
    )
    vision_cfg = Glm54VisionConfig(out_hidden_size=hidden_size)
    return Glm54Config(text_config=text_cfg, vision_config=vision_cfg, eos_token_id=eos_tuple)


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
    text_cfg: Glm54TextConfig,
    shard,
    expert_activation: str,
    sm103: bool,
) -> MoEWeights:
    from b12x.moe import fused_moe as moe

    ep = f"{prefix}.experts"
    if store.has(f"{ep}.gate_up") and store.has(f"{ep}.down"):
        experts: object = BF16ExpertWeights(
            gate_up=store.require(f"{ep}.gate_up"),
            down=store.require(f"{ep}.down"),
        )
    else:
        impl_prefix = f"{ep}._impl" if store.has_prefix(f"{ep}._impl") else ep
        if not store.has(f"{impl_prefix}.w1_fp4"):
            raise ValueError(
                f"{ep}: GLM-5.4 rebuild requires resident BF16 or FP4/MXFP8 PreparedExperts views "
                "(tiered offload and CSF scale-compressed cores are unsupported)"
            )
        w1_t = store.require(f"{impl_prefix}.w1_fp4")
        s1_t = store.require(f"{impl_prefix}.w1_blockscale")
        local_inter = text_cfg.moe_intermediate_size // shard.world_size
        if w1_t.dtype == torch.float8_e4m3fn:
            plan = moe.plan_weights(
                source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
                activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(
                    num_experts=text_cfg.n_routed_experts,
                    hidden_size=text_cfg.hidden_size,
                    intermediate_size=local_inter,
                ),
            )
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
                    **({} if a4_prefill is None else {"a4_prefill": a4_prefill}),
                ),
                geometry=moe.MoEGeometry(
                    num_experts=text_cfg.n_routed_experts,
                    hidden_size=text_cfg.hidden_size,
                    intermediate_size=local_inter,
                ),
            )
        experts = reconstruct_prepared_experts(store, ep, plan=plan)

    return MoEWeights(
        router=store.require(f"{prefix}.router"),
        correction=store.require(f"{prefix}.correction"),
        experts=experts,
        shared=reconstruct_mlp_weights(store, f"{prefix}.shared"),
        experts_a4_prefill=False,
    )


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    shard,
    mtp: bool,
    expert_activation: str,
    host_embedding: bool,
    language_model_only: bool,
    core_storage=None,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct GLM-5.4 `ModelWeights` from `PreparedWeightImporter`."""
    from hyperflare_recipes.components.sm103 import is_sm103

    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(
            importer, rank=rank, device=device, mapped_host_device="cpu",
        )
    store.reject_external_extents("glm54")

    has_vision = (not language_model_only) and store.has_prefix("weights.vision")
    if not language_model_only and not has_vision:
        raise ValueError("vision requested on GLM-5.4 rebuild, but source core has no vision weights")

    config = reconstruct_model_config(store, importer, shard=shard, has_vision=has_vision)
    text_cfg = config.text_config
    with torch.device("meta"):
        tree = Glm54ForConditionalGeneration(config).eval().requires_grad_(False)

    embedding, host_owner = store.rehome_mapped_host(
        "weights.embedding", core_storage, region_name="embed_tokens.weight",
    )
    if host_embedding and host_owner is None and embedding.device.type == "cuda":
        from .weights import _park_embedding_on_host

        host_alloc = None if core_storage is None else core_storage.host_allocate
        embedding, host_owner = _park_embedding_on_host(embedding, device, host_allocator=host_alloc)

    norm = store.require("weights.norm")
    head = reconstruct_linear_weight(store, "weights.head")

    sm103 = is_sm103(device) if device.type == "cuda" else False
    layers: list[LayerWeights] = []
    for index in range(text_cfg.num_hidden_layers):
        lp = f"weights.layers[{index}]"
        attn = _reconstruct_attention_dict(store, f"{lp}.attention")
        if text_cfg.mlp_layer_types[index] == "dense":
            mlp: MLPWeights | MoEWeights = reconstruct_mlp_weights(store, f"{lp}.mlp")
        else:
            mlp = _reconstruct_moe_weights(
                store, f"{lp}.mlp", text_cfg=text_cfg, shard=shard,
                expert_activation=expert_activation, sm103=sm103,
            )
        layers.append(
            LayerWeights(
                attention=attn,
                mlp=mlp,
                input_layernorm=store.require(f"{lp}.input_layernorm"),
                post_attention_layernorm=store.require(f"{lp}.post_attention_layernorm"),
            )
        )

    loop_gates = tuple(
        LoopGateWeights(
            weight=store.require(f"weights.loop_gates[{gidx}].weight"),
            bias=store.require(f"weights.loop_gates[{gidx}].bias"),
        )
        for gidx in store.child_indices("weights.loop_gates")
    )

    draft = None
    if mtp:
        if not store.has_prefix("weights.mtp"):
            raise ValueError("MTP requested on GLM-5.4 rebuild, but source core has no MTP weights")
        mp = "weights.mtp"
        mtp_attn = _reconstruct_attention_dict(store, f"{mp}.attention")
        mtp_mlp = _reconstruct_moe_weights(
            store, f"{mp}.mlp", text_cfg=text_cfg, shard=shard,
            expert_activation=expert_activation, sm103=sm103,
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
    if has_vision:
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

    return ModelWeights(
        tree=tree,
        config=config,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        loop_gates=loop_gates,
        expert_scale_scratch=None,
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        mtp=draft,
        vision=vision,
        host_embedding=bool(host_embedding or host_owner is not None),
        host_embedding_owner=host_owner,
    )
