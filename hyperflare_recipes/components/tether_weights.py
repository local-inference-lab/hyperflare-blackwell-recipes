# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-KV Tether weight loading, pre-baked gates, and optional MXFP8/NVFP4 trunk packing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


@weight_container((
    "ctx_pre_norm",
    "ctx_q_proj",
    "ctx_q_norm",
    "ctx_o_proj",
    "ctx_tanh_gate",
    "gdn_pre_norm",
    "gdn_q_proj",
    "gdn_z_proj",
    "gdn_z_bias",
    "gdn_head_norm",
    "gdn_o_proj",
    "gdn_tanh_gate",
    "blk_pre_norm",
    "blk_qkv_proj",
    "blk_o_proj",
    "blk_adj_proj",
    "blk_tanh_adj_gate",
    "mlp_pre_norm",
    "mlp",
    "attention_conv",
    "mlp_conv",
))
@dataclass(frozen=True)
class TetherLayerWeights:
    ctx_pre_norm: torch.Tensor
    ctx_q_proj: Weight | torch.Tensor
    ctx_q_norm: torch.Tensor
    ctx_o_proj: Weight | torch.Tensor
    ctx_tanh_gate: torch.Tensor
    gdn_pre_norm: torch.Tensor | None
    gdn_q_proj: Weight | torch.Tensor | None
    gdn_z_proj: torch.Tensor | None
    gdn_z_bias: torch.Tensor | None
    gdn_head_norm: torch.Tensor | None
    gdn_o_proj: Weight | torch.Tensor | None
    gdn_tanh_gate: torch.Tensor | None
    blk_pre_norm: torch.Tensor
    blk_qkv_proj: Weight | torch.Tensor
    blk_o_proj: Weight | torch.Tensor
    blk_adj_proj: Weight | torch.Tensor
    blk_tanh_adj_gate: torch.Tensor
    mlp_pre_norm: torch.Tensor
    mlp: MLPWeights
    attention_conv: dict | None
    mlp_conv: dict | None


@weight_container((
    "enorm",
    "hc_norm",
    "hc_proj",
    "tok_in_proj",
    "slot_hc_gate",
    "slot_ctx_bias",
    "slot_ctx_scale",
    "slot_bonus_gate",
    "slot_embeddings",
    "ple_in_norm",
    "ple_in_proj",
    "slot_ple_gate",
    "final_norm",
    "out_proj",
    "pre_head_norm",
    "layers",
    "selector",
))
@dataclass(frozen=True)
class TetherWeights:
    enorm: torch.Tensor
    hc_norm: torch.Tensor
    hc_proj: Weight | torch.Tensor
    tok_in_proj: Weight | torch.Tensor
    slot_hc_gate: torch.Tensor
    slot_ctx_bias: torch.Tensor
    slot_ctx_scale: torch.Tensor
    slot_bonus_gate: torch.Tensor
    slot_embeddings: torch.Tensor
    ple_in_norm: torch.Tensor | None
    ple_in_proj: Weight | torch.Tensor | None
    slot_ple_gate: torch.Tensor | None
    final_norm: torch.Tensor
    out_proj: Weight | torch.Tensor
    pre_head_norm: torch.Tensor
    layers: tuple[TetherLayerWeights, ...]
    selector: dict

    @classmethod
    def load(
        cls,
        snapshot,
        config: TetherConfig,
        device,
        shard,
        *,
        progress=None,
        online_mxfp8: bool = False,
        draft_projection_quantization: str | None = None,
        enable_ple_ngram: bool = True,
    ) -> TetherWeights:
        if draft_projection_quantization not in (None, "nvfp4"):
            raise ValueError(
                f"unsupported Tether draft_projection_quantization: {draft_projection_quantization!r}"
            )
        config.validate_world_size(shard.world_size)
        manifest = inspect_indexed_checkpoint(snapshot)
        load_ple = bool(config.use_ple_ngram and enable_ple_ngram)
        validate_tether_metadata(manifest, config, load_ple=load_ple)
        repack = draft_projection_quantization is not None or online_mxfp8

        def pack(weight: torch.Tensor):
            if draft_projection_quantization == "nvfp4":
                return nvfp4_draft_projection(weight)
            if online_mxfp8:
                return quantize_bf16_linear_as_mxfp8(weight)
            return weight

        def bake_tanh(gate: torch.Tensor) -> torch.Tensor:
            return persistent_copy(torch.tanh(gate.float()).to(torch.bfloat16))

        pred_key = (
            "candidate_selector.predecessor_codebook.weight"
            if "candidate_selector.predecessor_codebook.weight" in manifest.tensors
            else "candidate_selector.predecessor_codebook"
        )
        succ_key = (
            "candidate_selector.successor_codebook.weight"
            if "candidate_selector.successor_codebook.weight" in manifest.tensors
            else "candidate_selector.successor_codebook"
        )

        # Collect all persistent tensors into one DirectWeightLoader flush so static
        # parameters incur zero extra peak memory and minimal transfer-session overhead.
        persistent_names: list[str] = [
            "enorm.weight",
            "hc_norm.weight",
            "final_norm.weight",
            "slot_hc_gate",
            "slot_ctx_bias",
            "slot_ctx_scale",
            "slot_bonus_gate",
            "slot_embeddings",
            "pre_head_norm.weight",
            "candidate_selector.hidden_projection.weight",
            pred_key,
            succ_key,
        ]
        if load_ple:
            persistent_names.extend(("ple_in_norm.weight", "slot_ple_gate"))

        top_proj_names = ["hc_proj.weight", "tok_in_proj.weight"]
        if load_ple:
            top_proj_names.append("ple_in_proj.weight")
        top_proj_names.append("out_proj.weight")
        if not repack:
            persistent_names.extend(top_proj_names)

        layer_temp_plan: list[tuple[str, ...]] = []
        for i in range(config.layers):
            p = f"layers.{i}"
            persistent_names.extend((
                f"{p}.ctx_attn.pre_norm.weight",
                f"{p}.ctx_attn.q_norm.weight",
            ))
            if config.use_gdn_state_readout:
                persistent_names.extend((
                    f"{p}.gdn_attn.pre_norm.weight",
                    f"{p}.gdn_attn.z_proj.weight",
                    f"{p}.gdn_attn.z_bias",
                    f"{p}.gdn_attn.head_norm.weight",
                ))
            persistent_names.extend((
                f"{p}.blk_attn.pre_norm.weight",
                f"{p}.mlp.pre_norm.weight",
            ))
            if config.use_dynamic_conv:
                persistent_names.extend((
                    f"{p}.attention_conv.base_kernel",
                    f"{p}.attention_conv.kernel_projection.weight",
                    f"{p}.mlp_conv.base_kernel",
                    f"{p}.mlp_conv.kernel_projection.weight",
                ))

            layer_projs = [
                f"{p}.ctx_attn.q_proj.weight",
                f"{p}.ctx_attn.o_proj.weight",
            ]
            if config.use_gdn_state_readout:
                layer_projs.extend((
                    f"{p}.gdn_attn.q_proj.weight",
                    f"{p}.gdn_attn.o_proj.weight",
                ))
            layer_projs.extend((
                f"{p}.blk_attn.qkv_proj.weight",
                f"{p}.blk_attn.o_proj.weight",
                f"{p}.blk_attn.adj_proj.weight",
            ))
            if not config.split_swiglu_proj:
                layer_projs.append(f"{p}.mlp.gate_up_proj.weight")
            layer_projs.append(f"{p}.mlp.down_proj.weight")

            layer_temps = [f"{p}.ctx_attn.gate"]
            if config.use_gdn_state_readout:
                layer_temps.append(f"{p}.gdn_attn.gate")
            layer_temps.append(f"{p}.blk_attn.adj_gate")
            if config.split_swiglu_proj:
                layer_temps.extend((
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                ))
            if repack:
                layer_temps.extend(layer_projs)
            else:
                persistent_names.extend(layer_projs)
            layer_temp_plan.append(tuple(layer_temps))

        layers = []
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load Tether weights") as loader:
            pers = dict(
                zip(
                    persistent_names,
                    loader.load_tensors(tuple(persistent_names)),
                    strict=True,
                )
            )

            enorm = pers.pop("enorm.weight")
            hc_norm = pers.pop("hc_norm.weight")
            final_norm = pers.pop("final_norm.weight")
            slot_hc_gate = pers.pop("slot_hc_gate")
            slot_ctx_bias = pers.pop("slot_ctx_bias")
            slot_ctx_scale = pers.pop("slot_ctx_scale")
            slot_bonus_gate = pers.pop("slot_bonus_gate")
            slot_embeddings = pers.pop("slot_embeddings")
            pre_head_norm = pers.pop("pre_head_norm.weight")
            sel_proj = pers.pop("candidate_selector.hidden_projection.weight")
            sel_pred = pers.pop(pred_key)
            sel_succ = pers.pop(succ_key)
            if load_ple:
                ple_in_norm = pers.pop("ple_in_norm.weight")
                slot_ple_gate = pers.pop("slot_ple_gate")
            else:
                ple_in_norm = slot_ple_gate = None

            if repack:
                top_temps = dict(
                    zip(
                        top_proj_names,
                        loader.load_tensors(tuple(top_proj_names), temporary=True),
                        strict=True,
                    )
                )
                hc_proj = pack(top_temps.pop("hc_proj.weight"))
                tok_in_proj = pack(top_temps.pop("tok_in_proj.weight"))
                ple_in_proj = pack(top_temps.pop("ple_in_proj.weight")) if load_ple else None
                out_proj = pack(top_temps.pop("out_proj.weight"))
                del top_temps
            else:
                hc_proj = pers.pop("hc_proj.weight")
                tok_in_proj = pers.pop("tok_in_proj.weight")
                ple_in_proj = pers.pop("ple_in_proj.weight") if load_ple else None
                out_proj = pers.pop("out_proj.weight")

            cat_fn = torch.cat if repack else persistent_cat

            def take_proj(layer_temps: dict[str, torch.Tensor], name: str):
                return pack(layer_temps.pop(name)) if repack else pers.pop(name)

            for i, temp_names in enumerate(layer_temp_plan):
                p = f"layers.{i}"
                temps = dict(
                    zip(
                        temp_names,
                        loader.load_tensors(temp_names, temporary=True),
                        strict=True,
                    )
                )

                ctx_pre_norm = pers.pop(f"{p}.ctx_attn.pre_norm.weight")
                ctx_q_norm = pers.pop(f"{p}.ctx_attn.q_norm.weight")
                ctx_q_proj = take_proj(temps, f"{p}.ctx_attn.q_proj.weight")
                ctx_o_proj = take_proj(temps, f"{p}.ctx_attn.o_proj.weight")
                ctx_tanh_gate = bake_tanh(temps.pop(f"{p}.ctx_attn.gate"))

                if config.use_gdn_state_readout:
                    gdn_pre_norm = pers.pop(f"{p}.gdn_attn.pre_norm.weight")
                    gdn_z_proj = pers.pop(f"{p}.gdn_attn.z_proj.weight")
                    gdn_z_bias = pers.pop(f"{p}.gdn_attn.z_bias")
                    gdn_head_norm = pers.pop(f"{p}.gdn_attn.head_norm.weight")
                    gdn_q_proj = take_proj(temps, f"{p}.gdn_attn.q_proj.weight")
                    gdn_o_proj = take_proj(temps, f"{p}.gdn_attn.o_proj.weight")
                    gdn_tanh_gate = bake_tanh(temps.pop(f"{p}.gdn_attn.gate"))
                else:
                    gdn_pre_norm = gdn_q_proj = gdn_z_proj = gdn_z_bias = None
                    gdn_head_norm = gdn_o_proj = gdn_tanh_gate = None

                blk_pre_norm = pers.pop(f"{p}.blk_attn.pre_norm.weight")
                blk_qkv_proj = take_proj(temps, f"{p}.blk_attn.qkv_proj.weight")
                blk_o_proj = take_proj(temps, f"{p}.blk_attn.o_proj.weight")
                blk_adj_proj = take_proj(temps, f"{p}.blk_attn.adj_proj.weight")
                blk_tanh_adj_gate = bake_tanh(temps.pop(f"{p}.blk_attn.adj_gate"))

                mlp_pre_norm = pers.pop(f"{p}.mlp.pre_norm.weight")
                if config.split_swiglu_proj:
                    gate_w = temps.pop(f"{p}.mlp.gate_proj.weight")
                    up_w = temps.pop(f"{p}.mlp.up_proj.weight")
                    gate_up = pack(cat_fn((gate_w, up_w)))
                    del gate_w, up_w
                else:
                    gate_up = take_proj(temps, f"{p}.mlp.gate_up_proj.weight")
                down = take_proj(temps, f"{p}.mlp.down_proj.weight")
                mlp = MLPWeights(gate_up, down)

                if config.use_dynamic_conv:
                    attn_conv = {
                        "base": pers.pop(f"{p}.attention_conv.base_kernel"),
                        "projection": pers.pop(f"{p}.attention_conv.kernel_projection.weight"),
                    }
                    mlp_conv = {
                        "base": pers.pop(f"{p}.mlp_conv.base_kernel"),
                        "projection": pers.pop(f"{p}.mlp_conv.kernel_projection.weight"),
                    }
                else:
                    attn_conv = mlp_conv = None
                del temps

                layers.append(TetherLayerWeights(
                    ctx_pre_norm=ctx_pre_norm,
                    ctx_q_proj=ctx_q_proj,
                    ctx_q_norm=ctx_q_norm,
                    ctx_o_proj=ctx_o_proj,
                    ctx_tanh_gate=ctx_tanh_gate,
                    gdn_pre_norm=gdn_pre_norm,
                    gdn_q_proj=gdn_q_proj,
                    gdn_z_proj=gdn_z_proj,
                    gdn_z_bias=gdn_z_bias,
                    gdn_head_norm=gdn_head_norm,
                    gdn_o_proj=gdn_o_proj,
                    gdn_tanh_gate=gdn_tanh_gate,
                    blk_pre_norm=blk_pre_norm,
                    blk_qkv_proj=blk_qkv_proj,
                    blk_o_proj=blk_o_proj,
                    blk_adj_proj=blk_adj_proj,
                    blk_tanh_adj_gate=blk_tanh_adj_gate,
                    mlp_pre_norm=mlp_pre_norm,
                    mlp=mlp,
                    attention_conv=attn_conv,
                    mlp_conv=mlp_conv,
                ))

        return cls(
            enorm=enorm,
            hc_norm=hc_norm,
            hc_proj=hc_proj,
            tok_in_proj=tok_in_proj,
            slot_hc_gate=slot_hc_gate,
            slot_ctx_bias=slot_ctx_bias,
            slot_ctx_scale=slot_ctx_scale,
            slot_bonus_gate=slot_bonus_gate,
            slot_embeddings=slot_embeddings,
            ple_in_norm=ple_in_norm,
            ple_in_proj=ple_in_proj,
            slot_ple_gate=slot_ple_gate,
            final_norm=final_norm,
            out_proj=out_proj,
            pre_head_norm=pre_head_norm,
            layers=tuple(layers),
            selector={"projection": sel_proj, "predecessor": sel_pred, "successor": sel_succ},
        )


def validate_tether_metadata(manifest, config: TetherConfig, *, load_ple: bool = True) -> None:
    h = config.hidden_size
    d = config.d_draft
    inter = config.intermediate_size
    b = config.block_size
    q_cross = config.cross_num_q_heads * config.target_head_dim

    for key in manifest.tensors:
        if not key.startswith("layers."):
            continue
        if not config.use_gdn_state_readout and ".gdn_attn." in key:
            raise ValueError(f"Tether tensor {key} requires use_gdn_state_readout")
        if not config.use_dynamic_conv and (".attention_conv." in key or ".mlp_conv." in key):
            raise ValueError(f"Tether tensor {key} requires use_dynamic_conv")

    required: dict[str, tuple[int, ...]] = {
        "enorm.weight": (h,),
        "hc_norm.weight": (config.hc_count, h),
        "hc_proj.weight": (2 * d, config.hc_count * h),
        "tok_in_proj.weight": (d, h),
        "slot_hc_gate": (b, d),
        "slot_ctx_bias": (b, d),
        "slot_ctx_scale": (b, d),
        "slot_bonus_gate": (b, d),
        "slot_embeddings": (b, d),
        "final_norm.weight": (d,),
        "out_proj.weight": (h, d),
        "candidate_selector.hidden_projection.weight": (config.selector_rank, d),
    }
    if load_ple:
        required.update({
            "ple_in_norm.weight": (config.ple_embed_dim,),
            "ple_in_proj.weight": (d, config.ple_embed_dim),
            "slot_ple_gate": (b, d),
        })
    required["pre_head_norm.weight"] = (h,)
    for prefix in ("predecessor_codebook", "successor_codebook"):
        w_key = f"candidate_selector.{prefix}.weight"
        raw_key = f"candidate_selector.{prefix}"
        chosen = w_key if w_key in manifest.tensors else raw_key
        required[chosen] = (config.vocab_size, config.selector_rank)

    for i in range(config.layers):
        p = f"layers.{i}"
        required.update({
            f"{p}.ctx_attn.pre_norm.weight": (d,),
            f"{p}.ctx_attn.q_proj.weight": (q_cross, d),
            f"{p}.ctx_attn.q_norm.weight": (config.target_head_dim,),
            f"{p}.ctx_attn.o_proj.weight": (d, q_cross),
            f"{p}.ctx_attn.gate": (d,),
            f"{p}.blk_attn.pre_norm.weight": (d,),
            f"{p}.blk_attn.qkv_proj.weight": (3 * d, d),
            f"{p}.blk_attn.o_proj.weight": (d, d),
            f"{p}.blk_attn.adj_proj.weight": (d, d),
            f"{p}.blk_attn.adj_gate": (d,),
            f"{p}.mlp.pre_norm.weight": (d,),
            f"{p}.mlp.down_proj.weight": (d, inter),
        })
        if config.split_swiglu_proj:
            required[f"{p}.mlp.gate_proj.weight"] = (inter, d)
            required[f"{p}.mlp.up_proj.weight"] = (inter, d)
        else:
            required[f"{p}.mlp.gate_up_proj.weight"] = (2 * inter, d)
        if config.use_gdn_state_readout:
            gdn_k = config.target_gdn_num_k_heads * config.target_gdn_head_k_dim
            gdn_v = config.target_gdn_num_v_heads * config.target_gdn_head_v_dim
            required.update({
                f"{p}.gdn_attn.pre_norm.weight": (d,),
                f"{p}.gdn_attn.q_proj.weight": (gdn_k, d),
                f"{p}.gdn_attn.z_proj.weight": (config.target_gdn_num_v_heads, d),
                f"{p}.gdn_attn.z_bias": (config.target_gdn_num_v_heads,),
                f"{p}.gdn_attn.head_norm.weight": (config.target_gdn_head_v_dim,),
                f"{p}.gdn_attn.o_proj.weight": (d, gdn_v),
                f"{p}.gdn_attn.gate": (d,),
            })
        if config.use_dynamic_conv:
            for cname in ("attention_conv", "mlp_conv"):
                required[f"{p}.{cname}.base_kernel"] = (2, config.conv_kernel_size, d)
                required[f"{p}.{cname}.kernel_projection.weight"] = (config.conv_channels, d)

    for name, expected_shape in required.items():
        if name not in manifest.tensors:
            raise ValueError(f"Tether checkpoint is missing required tensor {name}")
        entry = manifest.tensors[name]
        if entry.shape != expected_shape or entry.dtype != "BF16":
            raise ValueError(
                f"{name}: Tether requires BF16 tensor of shape {expected_shape}, got {entry.dtype} {entry.shape}"
            )
