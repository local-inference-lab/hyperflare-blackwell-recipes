# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct Inkling 2 `ModelConfig` and `ModelWeights` from `PreparedWeightImporter`."""

from __future__ import annotations

import copy
from dataclasses import replace

import torch

from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.prepared_weights import PreparedWeightImporter

from hyperflare_recipes.components.prepared_weights import (
    PreparedViewStore,
    reconstruct_dflash2_weights,
    reconstruct_linear_weight,
    reconstruct_mlp_weights,
    reconstruct_prepared_experts,
)

from .attention import AttentionWeights
from .config import ModelConfig
from .weights import LayerWeights, ModelWeights

_SMALL_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "eos_token_id": 200006,
    "text_config": {
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 4608,
        "num_hidden_layers": 48,
        "vocab_size": 201024,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "pre_norm_pre_affine": False,
        "final_norm_pre_affine": False,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [i for i in range(48) if i % 6 != 5],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 48,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 2304,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
    },
    "vision_config": {
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": False,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-5,
    },
    "mtp_config": {
        "hidden_size": 4608,
        "num_hidden_layers": 5,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 18432,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 1, 3, 4],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48],
    },
    "quantization_config": {"quant_algo": "NVFP4"},
}

_MINI_CONFIG = {
    "dtype": "bfloat16",
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "eos_token_id": 200006,
    "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [i for i in range(24) if i % 6 != 5],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
    },
    "vision_config": {
        "model_type": "inkling2_vision",
        "text_hidden_size": 2304,
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": False,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-5,
    },
    "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48],
    },
    "quantization_config": {"model": {"parameter_groups": [{"tensors": ["weight"]}]}},
}


def raw_vision_config_for(model: ModelConfig) -> dict:
    base = _MINI_CONFIG["vision_config"] if model.text.loop is not None else _SMALL_CONFIG["vision_config"]
    return copy.deepcopy(base)


def reconstruct_model_config(
    store: PreparedViewStore,
    *,
    drafting: bool = True,
    speculative_method: str = "dspark",
) -> ModelConfig:
    """Reconstruct Inkling 2 Small or Mini `ModelConfig` from catalog views."""
    embed = store.require("weights.embedding")
    hidden = int(embed.shape[1])
    layer_indices = store.child_indices("weights.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"Inkling 2 source core has invalid layer indices: {layer_indices}")
    if hidden == 2304:
        raw = copy.deepcopy(_MINI_CONFIG)
    elif hidden == 4608:
        raw = copy.deepcopy(_SMALL_CONFIG)
    else:
        raise ValueError(f"unsupported Inkling 2 hidden_size {hidden} in source core")

    model = ModelConfig.from_dict(raw)
    if len(layer_indices) != model.text.layers:
        raise ValueError(
            f"Inkling 2 source core has {len(layer_indices)} layers, expected {model.text.layers}"
        )
    if drafting and speculative_method == "dflash2":
        from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
        from .dflash import EXPECTED

        dflash_cfg = DFlash2Config.from_dict(
            EXPECTED,
            target_hidden=model.text.hidden,
            target_vocabulary=model.text.vocabulary,
            target_layers=len(model.text.visits),
            expected=EXPECTED,
            allow_final_norm_tap=True,
        )
        model = replace(model, draft=dflash_cfg)
    return model


def _reconstruct_gate_weights(store: PreparedViewStore, prefix: str):
    from .loop import GateWeights

    return GateWeights(
        down=store.require(f"{prefix}.down"),
        forget_gain=store.require(f"{prefix}.forget_gain"),
        forget_t=store.require(f"{prefix}.forget_t"),
        gain_t=store.require(f"{prefix}.gain_t"),
    )


def _reconstruct_controllers(store: PreparedViewStore, prefix: str):
    from .loop import LayerControllers

    return LayerControllers(
        q=_reconstruct_gate_weights(store, f"{prefix}.q"),
        k=_reconstruct_gate_weights(store, f"{prefix}.k"),
        v=_reconstruct_gate_weights(store, f"{prefix}.v"),
        mlp=_reconstruct_gate_weights(store, f"{prefix}.mlp"),
    )


def _reconstruct_dspark_draft(store: PreparedViewStore, prefix: str):
    from .dspark_weights import DraftLayerWeights, DraftWeights, RecurrentWeights

    layer_indices = store.child_indices(f"{prefix}.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"{prefix}.layers has invalid indices: {layer_indices}")
    layers = []
    for index in layer_indices:
        lp = f"{prefix}.layers[{index}]"
        layers.append(
            DraftLayerWeights(
                qkv=reconstruct_linear_weight(store, f"{lp}.qkv"),
                context_kv=reconstruct_linear_weight(store, f"{lp}.context_kv"),
                output=reconstruct_linear_weight(store, f"{lp}.output"),
                query_norm=store.require(f"{lp}.query_norm"),
                key_norm=store.require(f"{lp}.key_norm"),
                context_key_norm=store.require(f"{lp}.context_key_norm"),
                context_norm=store.require(f"{lp}.context_norm"),
                input_norm=store.require(f"{lp}.input_norm"),
                post_attention_norm=store.require(f"{lp}.post_attention_norm"),
                mlp=reconstruct_mlp_weights(store, f"{lp}.mlp"),
            )
        )
    rp = f"{prefix}.recurrent"
    recurrent = RecurrentWeights(
        embedding=store.require(f"{rp}.embedding"),
        state_weight=store.require(f"{rp}.state_weight"),
        context_weight=reconstruct_linear_weight(store, f"{rp}.context_weight"),
        bias=store.require(f"{rp}.bias"),
        head=reconstruct_linear_weight(store, f"{rp}.head"),
        head_bias=store.require(f"{rp}.head_bias"),
        context_norm=store.require(f"{rp}.context_norm"),
        hidden_weight=(
            reconstruct_linear_weight(store, f"{rp}.hidden_weight")
            if store.has_prefix(f"{rp}.hidden_weight")
            else None
        ),
    )
    draft_head = (
        reconstruct_linear_weight(store, f"{prefix}.draft_head")
        if store.has_prefix(f"{prefix}.draft_head")
        else None
    )
    return DraftWeights(
        alpha=store.require(f"{prefix}.alpha"),
        mask_embedding=store.require(f"{prefix}.mask_embedding"),
        norm=store.require(f"{prefix}.norm"),
        layers=tuple(layers),
        recurrent=recurrent,
        draft_head=draft_head,
    )


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    shard,
    drafting: bool,
    vision: bool,
    speculative_method: str = "dspark",
    expert_scale_compression: str | None = None,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct Inkling 2 `ModelWeights` from `PreparedWeightImporter`."""
    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(importer, rank=rank, device=device)
    store.reject_external_extents("inkling2")

    model = reconstruct_model_config(
        store, drafting=drafting, speculative_method=speculative_method,
    )
    model.validate_shard(shard)
    is_mini = model.text.loop is not None

    small_expert_plan = None
    if not is_mini:
        if expert_scale_compression is not None:
            raise ValueError(
                "Inkling 2 Small rebuild does not support --expert-scale-compression csf source cores"
            )
        from b12x.moe import fused_moe as moe

        first, last = shard.partition(model.text.intermediate, alignment=64)
        small_expert_plan = moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a4", nonlinearity="situ", io_dtype=torch.bfloat16, a16_max_tokens=64,
            ),
            geometry=moe.MoEGeometry(
                num_experts=model.text.experts,
                hidden_size=model.text.hidden,
                intermediate_size=last - first,
            ),
        )

    layers: list[LayerWeights] = []
    for index in range(model.text.layers):
        lp = f"weights.layers[{index}]"
        ap = f"{lp}.attention"
        proj_indices = store.child_indices(f"{ap}.projections")
        if not proj_indices or proj_indices != list(range(len(proj_indices))):
            raise ValueError(f"{ap}.projections has invalid indices: {proj_indices}")
        projections = tuple(
            reconstruct_linear_weight(store, f"{ap}.projections[{pidx}]")
            for pidx in proj_indices
        )
        attention = AttentionWeights(
            projections=projections,
            query_clip_scale=store.require(f"{ap}.query_clip_scale"),
            relative_clip_scale=store.require(f"{ap}.relative_clip_scale"),
            relative_projection=store.require(f"{ap}.relative_projection"),
            relative_rows=store.require(f"{ap}.relative_rows"),
            key_convolution=store.require(f"{ap}.key_convolution"),
            value_convolution=store.require(f"{ap}.value_convolution"),
            output=reconstruct_linear_weight(store, f"{ap}.output"),
        )
        ep = f"{lp}.experts"
        if is_mini:
            from .mini_experts import MiniExperts

            w13 = store.require(f"{ep}.w13")
            experts = MiniExperts(
                w13=w13,
                s13=store.require(f"{ep}.s13"),
                g13=store.require(f"{ep}.g13"),
                w2=store.require(f"{ep}.w2"),
                s2=store.require(f"{ep}.s2"),
                g2=store.require(f"{ep}.g2"),
                nvfp4=(w13.dtype == torch.uint8),
                s13_exc=store.get(f"{ep}.s13_exc"),
                s13_slab_offsets=store.get(f"{ep}.s13_slab_offsets"),
                s2_exc=store.get(f"{ep}.s2_exc"),
                s2_slab_offsets=store.get(f"{ep}.s2_slab_offsets"),
            )
        else:
            experts = reconstruct_prepared_experts(
                store, ep, plan=small_expert_plan, immutable_input_scales=True,
            )

        norm_indices = store.child_indices(f"{lp}.input_norms")
        input_norms = tuple(store.require(f"{lp}.input_norms[{nidx}]") for nidx in norm_indices)
        controllers = (
            _reconstruct_controllers(store, f"{lp}.controllers")
            if store.has_prefix(f"{lp}.controllers")
            else None
        )
        layers.append(
            LayerWeights(
                attention=attention,
                experts=experts,
                router=store.require(f"{lp}.router"),
                correction=store.require(f"{lp}.correction"),
                attention_convolution=store.require(f"{lp}.attention_convolution"),
                mlp_convolution=store.require(f"{lp}.mlp_convolution"),
                input_norms=input_norms,
                mlp_norm=store.require(f"{lp}.mlp_norm"),
                attention_query=store.get(f"{lp}.attention_query"),
                mlp_query=store.require(f"{lp}.mlp_query"),
                controllers=controllers,
                message_queries=store.get(f"{lp}.message_queries"),
            )
        )

    embedding = store.require("weights.embedding")
    embedding_norm = store.require("weights.embedding_norm")
    final_norm = store.require("weights.final_norm")
    output_query = store.require("weights.output_query")
    unembedding = reconstruct_linear_weight(store, "weights.unembedding")
    cross_pass_queries_t = store.get("weights.cross_pass_queries_t")

    tower = None
    if vision:
        if not store.has_prefix("weights.vision"):
            raise ValueError("vision requested on Inkling 2 rebuild, but source core has no vision weights")
        from .vision import VisionWeights

        vis_params = {
            key: store.require(f"weights.vision.parameters[{key!r}]")
            for key in store.child_keys("weights.vision.parameters")
        }
        tower = VisionWeights(parameters=vis_params)

    draft = None
    draft_head = None
    if drafting:
        if not store.has_prefix("weights.draft"):
            raise ValueError("drafting requested on Inkling 2 rebuild, but source core has no draft weights")
        if speculative_method == "dflash2":
            draft = reconstruct_dflash2_weights(store, "weights.draft")
        else:
            draft = _reconstruct_dspark_draft(store, "weights.draft")
        if store.has_prefix("weights.draft_head"):
            draft_head = reconstruct_linear_weight(store, "weights.draft_head")

    return ModelWeights(
        config=model,
        shard=shard,
        layers=tuple(layers),
        embedding=embedding,
        embedding_norm=embedding_norm,
        final_norm=final_norm,
        output_query=output_query,
        unembedding=unembedding,
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        draft=draft,
        vision=tower,
        cross_pass_queries_t=cross_pass_queries_t,
        draft_head=draft_head,
        scale_scratch=(),
    )
