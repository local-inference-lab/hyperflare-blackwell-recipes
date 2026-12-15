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

        layers = []
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load Tether weights") as loader:
            def tensor(name: str, *, temporary: bool = False) -> torch.Tensor:
                return loader.load_tensor(name, temporary=temporary)

            def linear(prefix: str) -> Weight | torch.Tensor:
                return pack(tensor(prefix + ".weight", temporary=repack))

            enorm, hc_norm, final_norm = loader.load_tensors(
                ("enorm.weight", "hc_norm.weight", "final_norm.weight")
            )
            hc_proj = linear("hc_proj")
            tok_in_proj = linear("tok_in_proj")
            slot_hc_gate, slot_ctx_bias, slot_ctx_scale, slot_bonus_gate, slot_embeddings = loader.load_tensors((
                "slot_hc_gate",
                "slot_ctx_bias",
                "slot_ctx_scale",
                "slot_bonus_gate",
                "slot_embeddings",
            ))
            if load_ple:
                ple_in_norm, slot_ple_gate = loader.load_tensors(("ple_in_norm.weight", "slot_ple_gate"))
                ple_in_proj = linear("ple_in_proj")
            else:
                ple_in_norm = ple_in_proj = slot_ple_gate = None

            out_proj = linear("out_proj")
            pre_head_norm = tensor("pre_head_norm.weight")

            for i in range(config.layers):
                p = f"layers.{i}"
                ctx_pre_norm, ctx_q_norm = loader.load_tensors(
                    (f"{p}.ctx_attn.pre_norm.weight", f"{p}.ctx_attn.q_norm.weight")
                )
                ctx_q_proj = linear(f"{p}.ctx_attn.q_proj")
                ctx_o_proj = linear(f"{p}.ctx_attn.o_proj")
                ctx_tanh_gate = bake_tanh(tensor(f"{p}.ctx_attn.gate", temporary=True))

                if config.use_gdn_state_readout:
                    gdn_pre_norm, gdn_z_proj, gdn_z_bias, gdn_head_norm = loader.load_tensors((
                        f"{p}.gdn_attn.pre_norm.weight",
                        f"{p}.gdn_attn.z_proj.weight",
                        f"{p}.gdn_attn.z_bias",
                        f"{p}.gdn_attn.head_norm.weight",
                    ))
                    gdn_q_proj = linear(f"{p}.gdn_attn.q_proj")
                    gdn_o_proj = linear(f"{p}.gdn_attn.o_proj")
                    gdn_tanh_gate = bake_tanh(tensor(f"{p}.gdn_attn.gate", temporary=True))
                else:
                    gdn_pre_norm = gdn_q_proj = gdn_z_proj = gdn_z_bias = None
                    gdn_head_norm = gdn_o_proj = gdn_tanh_gate = None

                blk_pre_norm = tensor(f"{p}.blk_attn.pre_norm.weight")
                blk_qkv_proj = linear(f"{p}.blk_attn.qkv_proj")
                blk_o_proj = linear(f"{p}.blk_attn.o_proj")
                blk_adj_proj = linear(f"{p}.blk_attn.adj_proj")
                blk_tanh_adj_gate = bake_tanh(tensor(f"{p}.blk_attn.adj_gate", temporary=True))

                mlp_pre_norm = tensor(f"{p}.mlp.pre_norm.weight")
                if config.split_swiglu_proj:
                    cat_fn = torch.cat if repack else persistent_cat
                    gate_w = tensor(f"{p}.mlp.gate_proj.weight", temporary=True)
                    up_w = tensor(f"{p}.mlp.up_proj.weight", temporary=True)
                    gate_up = pack(cat_fn((gate_w, up_w)))
                    del gate_w, up_w
                else:
                    gate_up = linear(f"{p}.mlp.gate_up_proj")
                down = linear(f"{p}.mlp.down_proj")
                mlp = MLPWeights(gate_up, down)

                if config.use_dynamic_conv:
                    def load_conv(cname: str) -> dict:
                        base, proj = loader.load_tensors(
                            (f"{p}.{cname}.base_kernel", f"{p}.{cname}.kernel_projection.weight")
                        )
                        return {"base": base, "projection": proj}

                    attn_conv = load_conv("attention_conv")
                    mlp_conv = load_conv("mlp_conv")
                else:
                    attn_conv = mlp_conv = None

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
            sel_proj, sel_pred, sel_succ = loader.load_tensors((
                "candidate_selector.hidden_projection.weight",
                pred_key,
                succ_key,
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
