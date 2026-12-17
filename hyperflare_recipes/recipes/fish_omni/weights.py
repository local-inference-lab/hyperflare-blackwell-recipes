# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct b12x weight loading for FishOmni (NVFP4 W4A4 MoE/QSA + MXFP8 GDN/LM-head + BF16/MXFP8 Audio)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from ignition.preparation.checkpoint import IndexedCheckpoint, inspect_indexed_checkpoint
from hyperflare_recipes.components.weights import DirectWeightLoader

from .audio import FishAudioEncoderWeights
from .config import FishOmniConfig

TEXT_PREFIX = "model.language_model"


@dataclass
class GDNLayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    in_proj_qkvz: Any
    in_proj_ba: Any
    out_proj: Any
    conv1d_weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    norm_weight: torch.Tensor


@dataclass
class QSALayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_proj: Any
    k_proj: Any
    v_proj: Any
    o_proj: Any
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@dataclass
class MoELayerWeights:
    router: torch.Tensor
    experts: Any  # b12x PreparedExperts
    shared_gate: Any
    shared_up: Any
    shared_down: Any
    shared_expert_gate: torch.Tensor


@dataclass
class FishOmniWeights:
    config: FishOmniConfig
    embed_tokens: torch.Tensor  # TP-sharded or full BF16 [local_vocab, hidden]
    embed_row_offset: int
    norm_weight: torch.Tensor
    lm_head: Any  # MXFP8LinearWeight [local_vocab, hidden]
    lm_head_row_offset: int
    layers: list[tuple[str, GDNLayerWeights | QSALayerWeights, MoELayerWeights]]
    audio_encoder: FishAudioEncoderWeights | None  # Rank 0 only in TP2
    draft: Any = None
    shard: Any = None

    @property
    def head(self):
        return self.lm_head


def _slice_range(total: int, shard) -> tuple[int, int]:
    if shard is None or shard.world_size == 1:
        return (0, total)
    if total % shard.world_size != 0:
        raise ValueError(f"dimension {total} not divisible by world_size {shard.world_size}")
    step = total // shard.world_size
    return (shard.rank * step, (shard.rank + 1) * step)


def load_fish_omni_weights(
    snapshot: Path | str,
    config: FishOmniConfig,
    device: torch.device | str,
    *,
    shard=None,
    audio_encoder_bf16: bool = True,
    layer_indices: list[int] | None = None,
) -> FishOmniWeights:
    """Load FishOmni weights directly into b12x SM121 structures for one TP rank."""
    snap = Path(snapshot)
    manifest: IndexedCheckpoint = inspect_indexed_checkpoint(snap)
    rank = 0 if shard is None else int(shard.rank)
    world = 1 if shard is None else int(shard.world_size)

    # Sharded vocab rows (252,288 / world_size)
    v0, v1 = _slice_range(config.vocab_size, shard)

    with DirectWeightLoader(manifest, device) as loader:
        embed_full_or_shard = loader.load_tensor(f"{TEXT_PREFIX}.embed_tokens.weight", dtype=torch.bfloat16)
        embed_tokens = embed_full_or_shard[v0:v1].contiguous() if world > 1 else embed_full_or_shard
        if world > 1:
            del embed_full_or_shard
        norm_weight = loader.load_tensor(f"{TEXT_PREFIX}.norm.weight", dtype=torch.bfloat16)
        lm_head = loader.load_linear("lm_head", rows=(v0, v1))

        selected = list(range(config.num_layers)) if layer_indices is None else list(layer_indices)
        layers_out = []
        for idx in selected:
            kind = config.layers[idx]
            lp = f"{TEXT_PREFIX}.layers.{idx}"
            in_ln = loader.load_tensor(f"{lp}.input_layernorm.weight", dtype=torch.bfloat16)
            post_ln = loader.load_tensor(f"{lp}.post_attention_layernorm.weight", dtype=torch.bfloat16)

            if kind == "linear_attention":
                # TP shard GDN heads evenly across ranks
                k_dim = int(config.text["linear_num_key_heads"]) * int(config.text["linear_key_head_dim"])
                v_dim = int(config.text["linear_num_value_heads"]) * int(config.text["linear_value_head_dim"])
                qkv_total = 2 * k_dim + v_dim
                v_heads = int(config.text["linear_num_value_heads"])
                k0, k1 = _slice_range(k_dim, shard)
                v0_g, v1_g = _slice_range(v_dim, shard)
                vh0, vh1 = _slice_range(v_heads, shard)
                # qkv layout in checkpoint is [Q(k_dim), K(k_dim), V(v_dim)]
                # For TP2, each rank takes Q[k0:k1], K[k0:k1], V[v0_g:v1_g]
                qkvz_w = loader.load_linear_group(
                    (f"{lp}.linear_attn.in_proj_qkv", f"{lp}.linear_attn.in_proj_qkv",
                     f"{lp}.linear_attn.in_proj_qkv", f"{lp}.linear_attn.in_proj_z"),
                    row_ranges=((k0, k1), (k_dim + k0, k_dim + k1), (2 * k_dim + v0_g, 2 * k_dim + v1_g), (v0_g, v1_g)),
                )
                ba_w = loader.load_linear_group(
                    (f"{lp}.linear_attn.in_proj_b", f"{lp}.linear_attn.in_proj_a"),
                    row_ranges=((vh0, vh1), (vh0, vh1)),
                )
                out_w = loader.load_linear(f"{lp}.linear_attn.out_proj", columns=(v0_g, v1_g))

                conv_full = loader.load_tensor(f"{lp}.linear_attn.conv1d.weight", dtype=torch.bfloat16)
                conv_w = torch.cat((conv_full[k0:k1], conv_full[k_dim + k0:k_dim + k1], conv_full[2 * k_dim + v0_g:2 * k_dim + v1_g]), dim=0).contiguous()
                a_log = loader.load_tensor(f"{lp}.linear_attn.A_log", dtype=torch.bfloat16)[vh0:vh1].contiguous()
                dt_bias = loader.load_tensor(f"{lp}.linear_attn.dt_bias", dtype=torch.bfloat16)[vh0:vh1].contiguous()
                gdn_norm = loader.load_tensor(f"{lp}.linear_attn.norm.weight", dtype=torch.bfloat16)

                attn_w = GDNLayerWeights(
                    input_layernorm=in_ln, post_attention_layernorm=post_ln,
                    in_proj_qkvz=qkvz_w, in_proj_ba=ba_w, out_proj=out_w,
                    conv1d_weight=conv_w, A_log=a_log, dt_bias=dt_bias, norm_weight=gdn_norm,
                )
            else:
                q_total = int(config.text["num_attention_heads"]) * config.head_dim * 2
                kv_total = int(config.text["num_key_value_heads"]) * config.head_dim
                o_total = int(config.text["num_attention_heads"]) * config.head_dim
                q0, q1 = _slice_range(q_total, shard)
                kv0, kv1 = _slice_range(kv_total, shard)
                o0, o1 = _slice_range(o_total, shard)
                attn_w = QSALayerWeights(
                    input_layernorm=in_ln, post_attention_layernorm=post_ln,
                    q_proj=loader.load_linear(f"{lp}.self_attn.q_proj", rows=(q0, q1)),
                    k_proj=loader.load_linear(f"{lp}.self_attn.k_proj", rows=(kv0, kv1)),
                    v_proj=loader.load_linear(f"{lp}.self_attn.v_proj", rows=(kv0, kv1)),
                    o_proj=loader.load_linear(f"{lp}.self_attn.o_proj", columns=(o0, o1)),
                    q_norm=loader.load_tensor(f"{lp}.self_attn.q_norm.weight", dtype=torch.bfloat16),
                    k_norm=loader.load_tensor(f"{lp}.self_attn.k_norm.weight", dtype=torch.bfloat16),
                )

            # MoE: 256 NVFP4 routed experts + NVFP4 gated shared expert
            i0, i1 = _slice_range(config.moe_intermediate_size, shard)
            s0, s1 = _slice_range(config.shared_expert_intermediate_size, shard)
            router = loader.load_tensor(f"{lp}.mlp.gate.weight", dtype=torch.bfloat16)
            prefixes = [f"{lp}.mlp.experts.{e}" for e in range(config.num_experts)]
            w13_g, w2_g, a1_inv, a2_inv = [], [], [], []
            for ep in prefixes:
                gs_g = loader.load_tensor(f"{ep}.gate_proj.weight_scale_2", dtype=torch.float32).cpu()
                gs_u = loader.load_tensor(f"{ep}.up_proj.weight_scale_2", dtype=torch.float32).cpu()
                gs_d = loader.load_tensor(f"{ep}.down_proj.weight_scale_2", dtype=torch.float32).cpu()
                in_g = loader.load_tensor(f"{ep}.gate_proj.input_scale", dtype=torch.float32).cpu()
                in_d = loader.load_tensor(f"{ep}.down_proj.input_scale", dtype=torch.float32).cpu()
                w13_g.append(torch.maximum(gs_g, gs_u))
                w2_g.append(gs_d)
                a1_inv.append(1.0 / in_g.clamp_min(1e-12))
                a2_inv.append(1.0 / in_d.clamp_min(1e-12))
            scale_vecs = (torch.stack(w13_g), torch.stack(w2_g), torch.stack(a1_inv), torch.stack(a2_inv))
            experts = loader.load_fp4_experts(
                prefixes, hidden_size=config.hidden, intermediate_size=config.moe_intermediate_size,
                format="nvfp4", activation_mode="a4",
                intermediate_range=(i0, i1), scale_vectors=scale_vecs,
            )
            moe_w = MoELayerWeights(
                router=router,
                experts=experts,
                shared_gate=loader.load_linear(f"{lp}.mlp.shared_expert.gate_proj", rows=(s0, s1)),
                shared_up=loader.load_linear(f"{lp}.mlp.shared_expert.up_proj", rows=(s0, s1)),
                shared_down=loader.load_linear(f"{lp}.mlp.shared_expert.down_proj", columns=(s0, s1)),
                shared_expert_gate=loader.load_tensor(f"{lp}.mlp.shared_expert_gate.weight", dtype=torch.bfloat16),
            )
            layers_out.append((kind, attn_w, moe_w))

    # Rank-0-only audio encoder (BF16 sidecar preferred for 2x faster encoding & cos=1.0; MXFP8 fallback)
    audio_enc = None
    if rank == 0:
        bf16_sidecar = snap / "audio_encoder_bf16_sidecar.safetensors"
        mxfp8_file = snap / "model-audio-encoder.safetensors"
        src_file = bf16_sidecar if (audio_encoder_bf16 and bf16_sidecar.exists()) else mxfp8_file
        sd = load_file(str(src_file), device=str(device))
        audio_enc = FishAudioEncoderWeights.from_state_dict(sd, config.audio, prefix="audio_encoder.")

    return FishOmniWeights(
        config=config,
        embed_tokens=embed_tokens,
        embed_row_offset=v0,
        norm_weight=norm_weight,
        lm_head=lm_head,
        lm_head_row_offset=v0,
        layers=layers_out,
        audio_encoder=audio_enc,
        shard=shard,
    )
