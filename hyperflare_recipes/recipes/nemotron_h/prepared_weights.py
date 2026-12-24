# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct Nemotron-H `ModelConfig` and `ModelWeights` from `PreparedWeightImporter`."""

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
    reconstruct_mlp_weights,
    reconstruct_prepared_experts,
)

from .config import ModelConfig
from .draft_config import DraftConfig
from .draft_weights import DraftWeights
from .vision import VisionConfig, VisionWeights
from .weights import ModelWeights

_RADIO_VISION_CONFIG = {
    "hidden_size": 1280,
    "num_attention_heads": 16,
    "num_hidden_layers": 32,
    "mlp_ratio": 4.0,
    "patch_size": 16,
    "num_channels": 3,
    "max_img_size": 2048,
    "num_cls_tokens": 3,
    "num_registers": 7,
    "hidden_act": "gelu",
    "qkv_bias": True,
    "use_swiglu_ffn": False,
    "layerscale_value": 1.0,
    "drop_path_rate": 0.0,
    "layer_norm_eps": 1e-6,
}


def _reconstruct_nested_value(store: PreparedViewStore, prefix: str):
    """Reconstruct a tuple/dict/linear-weight subtree used in LiLiCorr lattice/tree_head."""
    if store.has(prefix):
        return store.require(prefix)
    keys = store.child_keys(prefix)
    if keys:
        return {key: _reconstruct_nested_value(store, f"{prefix}[{key!r}]") for key in keys}
    indices = store.child_indices(prefix)
    if indices:
        if indices != list(range(len(indices))):
            raise ValueError(f"{prefix} has non-contiguous tuple indices {indices}")
        return tuple(_reconstruct_nested_value(store, f"{prefix}[{index}]") for index in indices)
    return reconstruct_linear_weight(store, prefix)


def reconstruct_model_config(
    store: PreparedViewStore,
    importer: PreparedWeightImporter,
    *,
    shard,
    drafting: bool,
) -> ModelConfig:
    """Reconstruct Nemotron-H Bolt or Super VL `ModelConfig` from catalog views."""
    world = shard.world_size
    embed = store.require("weights.embedding")
    vocab_size, hidden_size = int(embed.shape[0]), int(embed.shape[1])
    layer_indices = store.child_indices("weights.layers")
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"Nemotron-H source core has invalid layer indices: {layer_indices}")

    has_vision_final_norm = store.has("weights.vision.tensors['vision_final_layernorm.weight']")
    layers_block_type: list[str] = []
    block_configs: list[dict] = []

    mamba_num_heads: int | None = None
    mamba_head_dim: int | None = None
    ssm_state_size = 128
    n_groups: int | None = None
    conv_kernel: int | None = None
    num_attention_heads: int | None = None
    num_kv_heads: int | None = None
    head_dim = 128
    moe_latent_size: int | None = None
    shared_intermediate: int | None = None
    moe_expert_counts: set[int] = set()

    for index in layer_indices:
        lp = f"weights.layers[{index}]"
        if store.has(f"{lp}['A']"):
            layers_block_type.append("mamba")
            block_configs.append({"block_type": "mamba"})
            a_t = store.require(f"{lp}['A']")
            out_norm = store.require(f"{lp}['output_norm']")
            conv = store.require(f"{lp}['convolution']")
            local_heads = int(a_t.shape[0])
            local_width = int(out_norm.shape[0])
            local_conv = int(conv.shape[0])
            if mamba_num_heads is None:
                mamba_num_heads = local_heads * world
                mamba_head_dim = local_width // local_heads
                conv_kernel = int(conv.shape[1])
                extra = local_conv - local_width
                if extra <= 0 or extra % (2 * ssm_state_size) != 0:
                    raise ValueError(f"layer {index}: invalid Mamba conv channels {local_conv}")
                n_groups = (extra // (2 * ssm_state_size)) * world
        elif store.has_prefix(f"{lp}['qkv']"):
            layers_block_type.append("attention")
            block_configs.append({"block_type": "attention"})
            qkv = reconstruct_linear_weight(store, f"{lp}['qkv']")
            out_w = reconstruct_linear_weight(store, f"{lp}['output']")
            local_q = linear_in_features(out_w)
            local_kv = (linear_out_features(qkv) - local_q) // 2
            if num_attention_heads is None:
                num_attention_heads = (local_q // head_dim) * world
                inferred_kv = (local_kv // head_dim) * world
                # Super VL / Bolt use 2 KV heads replicated or sharded across TP2.
                num_kv_heads = inferred_kv
        else:
            layers_block_type.append("moe")
            router = store.require(f"{lp}['router']")
            n_experts = int(router.shape[0])
            moe_expert_counts.add(n_experts)
            latent_down = reconstruct_linear_weight(store, f"{lp}['latent_down']")
            shared_up = reconstruct_linear_weight(store, f"{lp}['shared_up']")
            if moe_latent_size is None:
                moe_latent_size = linear_out_features(latent_down)
                shared_intermediate = linear_out_features(shared_up) * world
            ep = f"{lp}['experts']"
            impl_prefix = f"{ep}._impl" if store.has_prefix(f"{ep}._impl") else ep
            w1 = store.require(f"{impl_prefix}.w1_fp4")
            local_inter = int(w1.shape[1])
            inter_size = local_inter * world
            block_configs.append(
                {
                    "block_type": "moe",
                    "n_routed_experts": n_experts,
                    "num_experts_per_tok": 22 if has_vision_final_norm else 9,
                    "moe_intermediate_size": inter_size,
                }
            )

    if (
        mamba_num_heads is None
        or mamba_head_dim is None
        or n_groups is None
        or conv_kernel is None
        or num_attention_heads is None
        or num_kv_heads is None
        or moe_latent_size is None
        or shared_intermediate is None
    ):
        raise ValueError("Nemotron-H source core catalog is missing required layer geometry views")

    is_super = has_vision_final_norm or (len(moe_expert_counts) == 1 and 512 in moe_expert_counts)
    for blk in block_configs:
        if blk["block_type"] == "moe":
            blk["num_experts_per_tok"] = 22 if is_super else 9

    frontend = importer.frontend or {}
    raw_eos = frontend.get("eos_token_ids") or [11]
    eos_token = int(raw_eos[0]) if isinstance(raw_eos, (list, tuple)) else int(raw_eos)

    llm_config: dict = {
        "model_type": "nemotron_h" if is_super else "nemotron_h_puzzle",
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "mamba_num_heads": mamba_num_heads,
        "mamba_head_dim": mamba_head_dim,
        "ssm_state_size": ssm_state_size,
        "n_groups": n_groups,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "moe_latent_size": moe_latent_size,
        "moe_shared_expert_intermediate_size": shared_intermediate,
        "max_position_embeddings": 1048576 if is_super else 262144,
        "mamba_hidden_act": "silu",
        "mlp_hidden_act": "relu2",
        "use_bias": False,
        "mlp_bias": False,
        "attention_bias": False,
        "use_conv_bias": True,
        "conv_kernel": conv_kernel,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "residual_in_fp32": False,
        "tie_word_embeddings": False,
        "sliding_window": None,
        "use_qk_norm": False,
        "scoring_func": "sigmoid",
        "num_nextn_predict_layers": 1 if is_super else 0,
        "rms_norm_eps": 1e-5,
        "layer_norm_epsilon": 1e-5,
        "routed_scaling_factor": 5.0,
        "layers_block_type": layers_block_type,
        "block_configs": block_configs,
    }
    raw = {
        "model_type": "nemotron_h_omni",
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "llm_config": llm_config,
        "vision_config": dict(_RADIO_VISION_CONFIG),
        "projector_hidden_size": 20480,
        "ps_version": "v2",
        "downsample_ratio": 0.5,
        "force_image_size": 512,
        "img_context_token_id": 18,
        "eos_token_id": eos_token,
        "vision_final_layernorm": has_vision_final_norm,
    }
    model = ModelConfig.from_dict(raw)

    if drafting:
        if not store.has_prefix("weights.draft"):
            raise ValueError("speculation requested on Nemotron-H rebuild, but source core has no draft weights")
        proj = reconstruct_linear_weight(store, "weights.draft.projection")
        num_taps = linear_in_features(proj) // hidden_size
        has_own_head = store.has_prefix("weights.draft.head")
        has_sink_bias = store.has("weights.draft.layers[0]['sink']")
        is_litetree = store.has_prefix("weights.draft.tree_head")
        if num_taps == 5:
            taps = [1, 22, 43, 64, 85]
            sliding_window = 8192
            mask_token_id = 990
            vec_eps = 1e-4
            logit_scale = 8.0
        elif num_taps == 6:
            taps = [1, 18, 35, 51, 68, 85]
            sliding_window = 128
            mask_token_id = 10
            vec_eps = 1e-6
            logit_scale = 1.0
        else:
            raise ValueError(f"unsupported Nemotron-H LiLiCorr tap count {num_taps}")
        draft_raw = {
            "architectures": ["LiLiCorrDraftModel"],
            "model_type": "qwen3",
            "block_size": 8,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "rope_scaling": None,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_hidden_layers": len(store.child_indices("weights.draft.layers")),
            "intermediate_size": 12288,
            "use_sliding_window": True,
            "sliding_window": sliding_window,
            "layer_types": ["sliding_attention"] * 5,
            "attention_sink_bias": has_sink_bias,
            "has_own_lm_head": has_own_head,
            "draft_vocab_size": vocab_size,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-5,
            "dflash_config": {
                "use_swa": True,
                "swa_window_size": sliding_window,
                "causal": False,
                "projector_type": "lilicorr",
                "lilicorr_enabled": True,
                "lilicorr_candidate_topk": 8,
                "lilicorr_hidden_size": 1024,
                "lilicorr_num_layers": 2,
                "lilicorr_num_heads": 8,
                "lilicorr_mlp_ratio": 2.0,
                "lilicorr_factor_dim": 1024,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "attention_sink_bias": has_sink_bias,
                "target_layer_ids": taps,
                "mask_token_id": mask_token_id,
                "lilicorr_vector_eps": vec_eps,
                "lilicorr_logit_scale": logit_scale,
                "litetree_enabled": is_litetree,
                **({"litetree_num_drafts": 7, "litetree_num_candidates": 20, "litetree_bigram_entries_per_token": 8} if is_litetree else {}),
            },
        }
        model = replace(model, draft=DraftConfig.from_dict(draft_raw, model))
    model.validate_shard(shard)
    return model


def _reconstruct_draft(store: PreparedViewStore) -> DraftWeights:
    prefix = "weights.draft"
    projection = reconstruct_linear_weight(store, f"{prefix}.projection")
    hidden_norm = store.require(f"{prefix}.hidden_norm")
    norm = store.require(f"{prefix}.norm")
    context_kv = reconstruct_linear_weight(store, f"{prefix}.context_kv")
    head = reconstruct_linear_weight(store, f"{prefix}.head") if store.has_prefix(f"{prefix}.head") else None

    layers = []
    for index in store.child_indices(f"{prefix}.layers"):
        lp = f"{prefix}.layers[{index}]"
        mlp_prefix = f"{lp}['mlp']"
        if store.has_prefix(f"{mlp_prefix}.gate_up"):
            mlp: object = reconstruct_mlp_weights(store, mlp_prefix)
        else:
            mlp = tuple(
                reconstruct_linear_weight(store, f"{mlp_prefix}[{pidx}]")
                for pidx in store.child_indices(mlp_prefix)
            )
        layer_dict: dict[str, object] = {
            "qkv": reconstruct_linear_weight(store, f"{lp}['qkv']"),
            "output": reconstruct_linear_weight(store, f"{lp}['output']"),
            "q_norm": store.require(f"{lp}['q_norm']"),
            "k_norm": store.require(f"{lp}['k_norm']"),
            "sink": store.get(f"{lp}['sink']"),
            "input_norm": store.require(f"{lp}['input_norm']"),
            "post_norm": store.require(f"{lp}['post_norm']"),
            "mlp": mlp,
            "attention_conv": {
                "base": store.require(f"{lp}['attention_conv']['base']"),
                "projection": reconstruct_linear_weight(store, f"{lp}['attention_conv']['projection']"),
            },
            "mlp_conv": {
                "base": store.require(f"{lp}['mlp_conv']['base']"),
                "projection": reconstruct_linear_weight(store, f"{lp}['mlp_conv']['projection']"),
            },
        }
        layers.append(layer_dict)

    lattice = (
        _reconstruct_nested_value(store, f"{prefix}.lattice")
        if store.has_prefix(f"{prefix}.lattice")
        else None
    )
    tree_head = (
        _reconstruct_nested_value(store, f"{prefix}.tree_head")
        if store.has_prefix(f"{prefix}.tree_head")
        else None
    )
    return DraftWeights(
        projection=projection,
        hidden_norm=hidden_norm,
        norm=norm,
        context_kv=context_kv,
        layers=tuple(layers),
        lattice=lattice,
        tree_head=tree_head,
        head=head,
    )


def load_prepared_model_weights(
    importer: PreparedWeightImporter,
    device: torch.device,
    *,
    shard,
    drafting: bool,
    expert_scale_compression: str | None = None,
    rank: int = 0,
    store: PreparedViewStore | None = None,
) -> ModelWeights:
    """Reconstruct Nemotron-H `ModelWeights` from `PreparedWeightImporter`."""
    from b12x.moe import fused_moe as moe

    if expert_scale_compression is not None:
        raise ValueError(
            "Nemotron-H rebuild does not support --expert-scale-compression csf source cores"
        )
    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    if store is None:
        store = PreparedViewStore.from_importer(importer, rank=rank, device=device)
    store.reject_external_extents("nemotron_h")

    config = reconstruct_model_config(store, importer, shard=shard, drafting=drafting)
    embedding = store.require("weights.embedding")
    norm = store.require("weights.norm")
    head = reconstruct_linear_weight(store, "weights.head")

    layers: list[dict] = []
    for index, kind in enumerate(config.layers):
        lp = f"weights.layers[{index}]"
        layer_dict: dict[str, object] = {"norm": store.require(f"{lp}['norm']")}
        if kind == "mamba":
            inp_prefix = f"{lp}['input']"
            if store.has_prefix(f"{inp_prefix}['gate']"):
                inp: object = {
                    "gate": reconstruct_linear_weight(store, f"{inp_prefix}['gate']"),
                    "xbc_dt": reconstruct_linear_weight(store, f"{inp_prefix}['xbc_dt']"),
                }
            else:
                inp = reconstruct_linear_weight(store, inp_prefix)
            layer_dict.update(
                input=inp,
                output=reconstruct_linear_weight(store, f"{lp}['output']"),
                A=store.require(f"{lp}['A']"),
                D=store.require(f"{lp}['D']"),
                dt_bias=store.require(f"{lp}['dt_bias']"),
                convolution=store.require(f"{lp}['convolution']"),
                convolution_bias=store.require(f"{lp}['convolution_bias']"),
                output_norm=store.require(f"{lp}['output_norm']"),
            )
        elif kind == "attention":
            layer_dict.update(
                qkv=reconstruct_linear_weight(store, f"{lp}['qkv']"),
                output=reconstruct_linear_weight(store, f"{lp}['output']"),
            )
        else:
            block = config.block_config(index)
            n_experts = block["n_routed_experts"]
            local_inter = block["moe_intermediate_size"] // shard.world_size
            latent = config.text["moe_latent_size"]
            ep = f"{lp}['experts']"
            impl_prefix = f"{ep}._impl" if store.has_prefix(f"{ep}._impl") else ep
            w1_t = store.require(f"{impl_prefix}.w1_fp4")
            s1_t = store.require(f"{impl_prefix}.w1_blockscale")
            if w1_t.dtype != torch.uint8:
                raise ValueError(
                    f"layer {index}: Nemotron-H rebuild supports FP4 routed experts only (got {w1_t.dtype})"
                )
            src_fmt = "modelopt_nvfp4" if s1_t.dtype == torch.float8_e4m3fn else "fp4_e8m0_k32"
            act_mode = "a4" if src_fmt == "modelopt_nvfp4" else "a16"
            plan = moe.plan_weights(
                source=moe.PackedSource(format=src_fmt, w13_layout="w13"),
                activation=moe.ActivationSpec(mode=act_mode, nonlinearity="relu2", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(
                    num_experts=n_experts, hidden_size=latent, intermediate_size=local_inter,
                ),
            )
            experts = reconstruct_prepared_experts(store, ep, plan=plan)
            layer_dict.update(
                router=store.require(f"{lp}['router']"),
                correction=store.require(f"{lp}['correction']"),
                latent_down=reconstruct_linear_weight(store, f"{lp}['latent_down']"),
                latent_up=reconstruct_linear_weight(store, f"{lp}['latent_up']"),
                shared_up=reconstruct_linear_weight(store, f"{lp}['shared_up']"),
                shared_down=reconstruct_linear_weight(store, f"{lp}['shared_down']"),
                experts=experts,
            )
            if store.has(f"{lp}['shared_up_activation_scale']"):
                layer_dict["shared_up_activation_scale"] = store.require(f"{lp}['shared_up_activation_scale']")
                layer_dict["shared_down_activation_scale"] = store.require(f"{lp}['shared_down_activation_scale']")
        layers.append(layer_dict)

    vision = None
    if store.has_prefix("weights.vision"):
        has_final = store.has("weights.vision.tensors['vision_final_layernorm.weight']")
        vis_cfg = VisionConfig(dict(_RADIO_VISION_CONFIG), 20480, config.hidden, final_layernorm=has_final)
        vis_tensors = {
            key: store.require(f"weights.vision.tensors[{key!r}]")
            for key in store.child_keys("weights.vision.tensors")
        }
        vision = VisionWeights(
            config=vis_cfg,
            tensors=vis_tensors,
            patch=store.require("weights.vision.patch"),
        )
    else:
        raise ValueError("Nemotron-H source core is missing required vision weights")

    draft = _reconstruct_draft(store) if drafting else None
    return ModelWeights(
        config=config,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        vision=vision,
        draft=draft,
        scale_scratch=(),
    )
