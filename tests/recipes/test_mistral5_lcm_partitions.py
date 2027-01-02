# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU byte-exact verification for Mistral 5 LCM weight partition annotations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path

import pytest
import torch

from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.moe import fused_moe as moe
from b12x.quantization.mxfp8 import MXFP8Rows
from hyperflare_recipes.components.bf12_csr import BF12CSRLinearWeight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import LayerSteeringV2, SteeringSidecarV2
from hyperflare_recipes.components.tiered_moe.packer import OffloadedLayerScales
from hyperflare_recipes.components.weights import prepare_experts_weights
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.localspark import (
    LOCALSPARK_HEAD_DIM,
    LOCALSPARK_NUM_HEADS,
    LOCALSPARK_RANK,
    GlobalKVTapWeights,
)
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.vision import (
    PixtralVisionSpec,
    PixtralVisionWeights,
    annotate_pixtral_vision_weights,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5Weights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    WideResidualWeights,
    annotate_mistral5_weights,
)
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    lookup_partition,
    weight_container,
    weight_payload_declaration,
)


def _raw_view_bytes(tensor: torch.Tensor) -> bytes:
    """Return physical byte span covered by a contiguous or permuted-contiguous tensor view."""
    storage = tensor.untyped_storage()
    offset = tensor.storage_offset() * tensor.element_size()
    nbytes = tensor.numel() * tensor.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage, offset, (nbytes,))
    return raw.cpu().numpy().tobytes()


def _extract_part_bytes(raw: bytes, part: dict) -> bytes:
    """Extract dense atom bytes matching Heliopause StridedAtomStream geometry."""
    outer_rows = part["outer_rows"]
    outer_stride = part["outer_stride_bytes"]
    inner_count = part["inner_count"]
    inner_stride = part["inner_stride_bytes"]
    atom_row = part["atom_row_bytes"]
    base = part["byte_offset"]
    chunks = []
    for o in range(outer_rows):
        o_base = base + o * outer_stride
        for i in range(inner_count):
            start = o_base + i * inner_stride
            end = start + atom_row
            assert 0 <= start < end <= len(raw)
            chunks.append(raw[start:end])
    return b"".join(chunks)


def _validate_partition_coverage(view_name: str, part_spec: dict, total_bytes: int) -> None:
    """Verify Heliopause validate_partition_spec invariants: pairwise disjoint and exact byte coverage."""
    covered = bytearray(total_bytes)
    total_part_bytes = 0
    for part in part_spec["parts"]:
        outer_rows = part["outer_rows"]
        outer_stride = part["outer_stride_bytes"]
        inner_count = part["inner_count"]
        inner_stride = part["inner_stride_bytes"]
        atom_row = part["atom_row_bytes"]
        base = part["byte_offset"]
        for o in range(outer_rows):
            o_base = base + o * outer_stride
            for i in range(inner_count):
                start = o_base + i * inner_stride
                end = start + atom_row
                assert 0 <= start < end <= total_bytes, f"{view_name}: part [{start}..{end}) out of [0..{total_bytes})"
                assert not any(covered[start:end]), f"{view_name}: overlapping partition part at [{start}..{end})"
                covered[start:end] = bytes([1]) * atom_row
                total_part_bytes += atom_row
    assert total_part_bytes == total_bytes, f"{view_name}: covered {total_part_bytes} != {total_bytes}"
    assert all(covered), f"{view_name}: uncovered bytes in partition"


def _pack_mxfp8_cpu(
    values_fp8: torch.Tensor,
    scales_u8: torch.Tensor,
    *,
    k_alignment: int = 128,
    retain_scale_rows: bool = True,
) -> MXFP8LinearWeight:
    """Pack MXFP8 values and UE8M0 scales on CPU with identical physical layout to b12x pack_weight."""
    m, k = int(values_fp8.shape[0]), int(values_fp8.shape[1])
    assert k % 32 == 0 and tuple(scales_u8.shape) == (m, k // 32)
    assert k_alignment in (64, 128)
    padded_k = ((k + k_alignment - 1) // k_alignment) * k_alignment
    padded_scale_k = padded_k // 32
    if padded_k == k:
        packed_values = values_fp8.contiguous()
        packed_scales_u8 = scales_u8.contiguous()
    else:
        packed_values = torch.zeros((m, padded_k), dtype=values_fp8.dtype)
        packed_values[:, :k] = values_fp8
        packed_scales_u8 = torch.full((m, padded_scale_k), 127, dtype=torch.uint8)
        packed_scales_u8[:, : k // 32] = scales_u8
    m_tiles = (m + 127) // 128
    k_tiles = (padded_scale_k + 3) // 4
    padded_u8 = torch.full((1, m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8)
    padded_u8[0, :m, :padded_scale_k] = packed_scales_u8
    physical = (
        padded_u8.view(1, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    scale_mma = physical.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    scale_rows = (
        packed_scales_u8.view(torch.float8_e8m0fnu).reshape(1, m, padded_scale_k)
        if retain_scale_rows
        else None
    )
    rows = MXFP8Rows(
        values=packed_values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        values_tiled=None,
    )
    return MXFP8LinearWeight(
        weight=rows,
        in_features=k,
        padded_in_features=padded_k,
        out_features=m,
    )


def _prepare_w4a8_experts_cpu(
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    weight_pack: str,
) -> object:
    """Prepare W4A8 QMMA experts on CPU via the production prepare_experts_weights path.

    For ceil-tiled w1 tails (``local_inter % 256 != 0``), mirrors the CUDA tail-padded
    ``B12XFP4ExpertWeights`` layout directly on CPU using ``repack_w4a8_weights``.
    """
    num_experts = int(w1.shape[0])
    local_inter = int(w1.shape[1])
    latent = int(w1.shape[2]) * 2
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=16.0,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=latent,
            intermediate_size=local_inter,
        ),
    )
    ones = torch.ones((num_experts,), dtype=torch.float32)
    if local_inter % 256 == 0:
        packed = moe.PackedWeights(
            w13=w1.clone(),
            w2=w2.clone(),
            w13_block_scales=s1.clone(),
            w2_block_scales=s2.clone(),
            w13_global_scales=ones,
            w2_global_scales=ones,
        )
        return prepare_experts_weights(plan=plan, weights=packed, w4a8_weight_pack=weight_pack)

    from b12x.moe._shared.kernels.w4a8.weights import repack_w4a8_weights
    from b12x.moe.fused_moe._impl import (
        B12XFP4ExpertWeights,
        PreparedWeightLayout,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )
    from b12x.moe.fused_moe.weights import PreparedExperts

    padded_inter = ((local_inter + 255) // 256) * 256
    w1_pad = torch.zeros((num_experts, padded_inter, latent // 2), dtype=torch.uint8)
    s1_pad = torch.full((num_experts, padded_inter, latent // 32), 127, dtype=torch.uint8)
    w1_pad[:, :local_inter].copy_(w1)
    s1_pad[:, :local_inter].copy_(s1)
    w13_rp, w13_sfb = repack_w4a8_weights(w1_pad, s1_pad, weight_pack=weight_pack)
    w2_rp, w2_sfb = repack_w4a8_weights(w2.clone(), s2.clone(), weight_pack=weight_pack)
    rep_val = _PreparedW4A8Weights(
        w13_rp=w13_rp,
        w13_sfb=w13_sfb,
        w2_rp=w2_rp,
        w2_sfb=w2_sfb,
        num_experts=num_experts,
        hidden_size=latent,
        intermediate_size=local_inter,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
        n64_repack=False,
        weight_pack=weight_pack,
    )
    impl = B12XFP4ExpertWeights(
        plan=plan._impl,
        a1_gscale=ones.clone(),
        w1_fp4=w13_rp,
        w1_blockscale=w13_sfb,
        w1_alphas=ones.clone(),
        a2_gscale=ones.clone(),
        w2_fp4=w2_rp,
        w2_blockscale=w2_sfb,
        w2_alphas=ones.clone(),
        representation=_PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=PreparedWeightLayout.QMMA_REPACKED,
            value=rep_val,
        ),
    )
    return PreparedExperts(plan=plan, _impl=impl)


def _compact_config(
    *,
    dim: int = 512,
    vocab_size: int = 1024,
    hidden_dim: int = 1024,
    n_heads: int = 8,
    head_dim: int = 128,
    n_kv_heads: int = 1,
    gdp_n_v_heads: int = 8,
    gdp_qk_head_dim: int = 128,
    gdp_v_head_dim: int = 64,
    gdp_num_householder: int = 3,
    num_experts: int = 4,
    expert_latent_dim: int = 256,
    expert_hidden_dim: int = 1024,
    shared_num_experts: int = 1,
) -> Mistral5Config:
    """Build a compact Mistral 5 config exercising GDP, SparseMQA+DSA, Dense FFN, LatentMoE, mixer-only, and MTP."""
    # Blocks:
    #   0: M- (GDP + Dense FFN)
    #   1: *E (SparseMQA + DSA + LatentMoE)
    #   2: M  (mixer-only GDP, ffn=None)
    pattern = "M-*EM"
    sharing = ",".join("full" if sym == "*" else "off" for sym in pattern)
    return Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": len(pattern),
            "head_dim": head_dim,
            "hidden_dim": hidden_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": vocab_size,
            "tied_embeddings": False,
            "max_position_embeddings": 8192,
            "nope": "nope",
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": gdp_n_v_heads,
                "n_v_heads": gdp_n_v_heads,
                "qk_head_dim": gdp_qk_head_dim,
                "v_head_dim": gdp_v_head_dim,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": gdp_num_householder,
            },
            "dsa": {
                "topk": 64,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": sharing,
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": expert_hidden_dim,
                "num_shared_experts": shared_num_experts,
                "expert_latent_dim": expert_latent_dim,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "mtp": {
                "n_layers": 1,
                "depth": 2,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": 64,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "quantization": {
                "qscheme_act": "BLOCK",
                "qformat_act": "fp8_e4m3",
                "qdynamic_act": True,
                "qscheme_weight": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "use_ue8m0_for_qscales": True,
                "block_size_out": 1,
                "block_size_in": 32,
                "quantize_kv_a": False,
                "quantize_attn_projections": True,
                "quantize_indexer_q_projection": True,
            },
            "converted": {"PackMxfp4RoutedExperts": True},
        }
    )


def _compact_vision_spec(dim: int) -> PixtralVisionSpec:
    return PixtralVisionSpec(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_channels=3,
        image_size=56,
        max_image_size=56,
        patch_size=14,
        spatial_merge_size=2,
        text_hidden_size=dim,
    )


def _make_master_source(cfg: Mistral5Config, vision_spec: PixtralVisionSpec) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(2026)

    def rand_bf16(shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    def rand_f32(shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    def rand_fp8(shape):
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)

    def rand_u8(shape, lo=110, hi=136):
        return torch.randint(lo, hi, shape, generator=gen, dtype=torch.uint8)

    dim = cfg.dim
    vocab = cfg.vocab_size
    gdp = cfg.gdp
    dsa = cfg.dsa
    moe_cfg = cfg.moe
    q_full = cfg.n_heads * cfg.head_dim
    kv_size = cfg.n_kv_heads * cfg.head_dim
    shared_inter = moe_cfg.shared_intermediate_dim
    e_num = moe_cfg.num_experts
    e_lat = moe_cfg.expert_latent_dim
    e_inter = moe_cfg.expert_hidden_dim

    src: dict[str, torch.Tensor] = {
        "embedding": rand_bf16((vocab, dim)),
        "readout_logit": rand_f32((cfg.wide_residual.num_residuals,)),
        "norm": rand_bf16((dim,)),
        "lm_head": rand_bf16((vocab, dim)),
        "draft_head_v": rand_fp8((vocab, dim)),
        "draft_head_s": rand_u8((vocab, dim // 32)),
        # Shared block norms/residuals
        "attn_norm": rand_bf16((dim,)),
        "ffn_norm": rand_bf16((dim,)),
        "wr_read": rand_f32((cfg.wide_residual.num_residuals,)),
        "wr_write": rand_f32((cfg.wide_residual.num_residuals,)),
        "wr_ret": rand_f32((cfg.wide_residual.num_residuals,)),
        # GDP full unsharded components
        "gdp_wq": rand_bf16((gdp.q_dim, dim)),
        "gdp_wk": rand_bf16((gdp.k_dim, dim)),
        "gdp_wv": rand_bf16((gdp.v_dim, dim)),
        "gdp_wo_gate": rand_bf16((gdp.output_dim, dim)),
        "gdp_wq_fp8": rand_fp8((gdp.q_dim, dim)),
        "gdp_wk_fp8": rand_fp8((gdp.k_dim, dim)),
        "gdp_wv_fp8": rand_fp8((gdp.v_dim, dim)),
        "gdp_wo_gate_fp8": rand_fp8((gdp.output_dim, dim)),
        "gdp_wq_s": rand_u8((gdp.q_dim, dim // 32)),
        "gdp_wk_s": rand_u8((gdp.k_dim, dim // 32)),
        "gdp_wv_s": rand_u8((gdp.v_dim, dim // 32)),
        "gdp_wo_gate_s": rand_u8((gdp.output_dim, dim // 32)),
        "gdp_w_decay": rand_bf16((gdp.n_v_heads, dim)),
        "gdp_w_beta": rand_bf16((gdp.beta_dim, dim)),
        "gdp_wo": rand_bf16((dim, gdp.output_dim)),
        "gdp_wo_fp8": rand_fp8((dim, gdp.output_dim)),
        "gdp_wo_s": rand_u8((dim, gdp.output_dim // 32)),
        "gdp_q_conv": rand_bf16((gdp.q_dim, gdp.conv_kernel_size)),
        "gdp_k_conv": rand_bf16((gdp.k_dim, gdp.conv_kernel_size)),
        "gdp_v_conv": rand_bf16((gdp.v_dim, gdp.conv_kernel_size)),
        "gdp_a_log": rand_f32((gdp.n_v_heads,)),
        "gdp_dt_bias": rand_f32((gdp.n_v_heads,)),
        "gdp_o_norm": rand_bf16((gdp.output_dim,)),
        # SparseMQA + DSA full unsharded components
        "mqa_wq_fp8": rand_fp8((q_full, dim)),
        "mqa_wq_s": rand_u8((q_full, dim // 32)),
        "mqa_wk_fp8": rand_fp8((kv_size, dim)),
        "mqa_wk_s": rand_u8((kv_size, dim // 32)),
        "mqa_wv_fp8": rand_fp8((kv_size, dim)),
        "mqa_wv_s": rand_u8((kv_size, dim // 32)),
        "mqa_wo_fp8": rand_fp8((dim, q_full)),
        "mqa_wo_s": rand_u8((dim, q_full // 32)),
        "dsa_qn_w": rand_bf16((dim,)),
        "dsa_qn_b": rand_bf16((dim,)),
        "dsa_wqb_fp8": rand_fp8((dsa.n_heads * dsa.head_dim, dim)),
        "dsa_wqb_s": rand_u8((dsa.n_heads * dsa.head_dim, dim // 32)),
        "dsa_wk_wp": rand_bf16((dsa.head_dim + dsa.n_heads, dim)),
        "dsa_kn_w": rand_bf16((dsa.head_dim,)),
        "dsa_kn_b": rand_bf16((dsa.head_dim,)),
        # Dense FFN MXFP8
        "dense_w1_fp8": rand_fp8((cfg.hidden_dim, dim)),
        "dense_w1_s": rand_u8((cfg.hidden_dim, dim // 32)),
        "dense_w2_fp8": rand_fp8((dim, cfg.hidden_dim)),
        "dense_w2_s": rand_u8((dim, cfg.hidden_dim // 32)),
        # LatentMoE
        "moe_sc_read": rand_f32((cfg.wide_residual.num_residuals,)),
        "moe_sc_norm": rand_bf16((dim,)),
        "moe_gate": rand_bf16((e_num, dim)),
        "moe_bias": rand_bf16((e_num,)),
        "moe_down": rand_bf16((e_lat, dim)),
        "moe_norm": rand_bf16((e_lat,)),
        "moe_up": rand_bf16((dim, e_lat)),
        "moe_sh_w1_fp8": rand_fp8((shared_inter, dim)),
        "moe_sh_w1_s": rand_u8((shared_inter, dim // 32)),
        "moe_sh_w2_fp8": rand_fp8((dim, shared_inter)),
        "moe_sh_w2_s": rand_u8((dim, shared_inter // 32)),
        "moe_e_w1": rand_u8((e_num, e_inter, e_lat // 2), 0, 256),
        "moe_e_s1": rand_u8((e_num, e_inter, e_lat // 32), 110, 136),
        "moe_e_w2": rand_u8((e_num, e_lat, e_inter // 2), 0, 256),
        "moe_e_s2": rand_u8((e_num, e_lat, e_inter // 32), 110, 136),
        # MTP extras
        "mtp_norm_e": rand_bf16((dim,)),
        "mtp_norm_h": rand_bf16((dim,)),
        "mtp_lin_fp8": rand_fp8((dim, 2 * dim)),
        "mtp_lin_s": rand_u8((dim, (2 * dim) // 32)),
        "mtp_norm": rand_bf16((dim,)),
        # GlobalKVTap
        "tap_in_norm": rand_f32((dim,)),
        "tap_q_down": rand_bf16((LOCALSPARK_RANK, dim)),
        "tap_q_norm": rand_f32((LOCALSPARK_RANK,)),
        "tap_q_up": rand_bf16((LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM, LOCALSPARK_RANK)),
        "tap_sink": rand_f32((LOCALSPARK_NUM_HEADS,)),
        "tap_o_down": rand_bf16((LOCALSPARK_RANK, LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM)),
        "tap_o_up": rand_bf16((dim, LOCALSPARK_RANK)),
        # Steering
        "steer_basis": rand_f32((2, dim)),
        "steer_read_basis": rand_f32((2, dim)),
        "steer_strength": rand_f32((2,)),
    }

    # Vision full unsharded tensors
    vh = vision_spec.hidden_size
    vm = vision_spec.intermediate_size
    src["vision_encoder.patch_conv.weight"] = rand_bf16(
        (vh, vision_spec.num_channels, vision_spec.patch_size, vision_spec.patch_size)
    )
    src["vision_encoder.ln_pre.weight"] = rand_bf16((vh,))
    src["pre_mm_projector_norm.weight"] = rand_bf16((vh,))
    src["patch_merger.merging_layer.weight"] = rand_bf16((vh, vh * vision_spec.patches_per_feature))
    src["vision_language_adapter.w_in.weight"] = rand_bf16((dim, vh))
    src["vision_language_adapter.w_out.weight"] = rand_bf16((dim, dim))
    for idx in range(vision_spec.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{idx}"
        src[f"{p}.attention_norm.weight"] = rand_bf16((vh,))
        src[f"{p}.attention.wq.weight"] = rand_bf16((vh, vh))
        src[f"{p}.attention.wk.weight"] = rand_bf16((vh, vh))
        src[f"{p}.attention.wv.weight"] = rand_bf16((vh, vh))
        src[f"{p}.attention.wo.weight"] = rand_bf16((vh, vh))
        src[f"{p}.ffn_norm.weight"] = rand_bf16((vh,))
        src[f"{p}.feed_forward.w1.weight"] = rand_bf16((vm, vh))
        src[f"{p}.feed_forward.w2.weight"] = rand_bf16((vh, vm))
        src[f"{p}.feed_forward.w3.weight"] = rand_bf16((vm, vh))

    return src


@weight_container(("values", "scale_mma", "global_scale"))
@dataclass(frozen=True)
class _SyntheticNVFP4Head:
    values: torch.Tensor
    scale_mma: torch.Tensor
    global_scale: torch.Tensor


def _build_rank_weights(
    cfg: Mistral5Config,
    vision_spec: PixtralVisionSpec,
    src: dict[str, torch.Tensor],
    shard: TensorParallelShard,
    *,
    gdp_mxfp8: bool = True,
    expert_mode: str = "w4a8_canonical_presplit",
    lm_head_mode: str = "bf16",
    draft_head_mode: str | None = "mxfp8",
    include_vision: bool = True,
    k_shard_up_proj: bool = False,
    include_steering: bool = True,
) -> tuple[Mistral5Weights, PixtralVisionWeights | None]:
    gdp = cfg.gdp
    h0, h1 = shard.partition(gdp.n_v_heads)
    q0, q1 = shard.partition(gdp.q_dim, alignment=gdp.qk_head_dim)
    k0, k1 = shard.partition(gdp.k_dim, alignment=gdp.num_householder * gdp.qk_head_dim)
    v0, v1 = shard.partition(gdp.v_dim, alignment=gdp.num_householder * gdp.v_head_dim)
    o0, o1 = shard.partition(gdp.output_dim, alignment=gdp.v_head_dim)
    b0, b1 = shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

    def make_gdp() -> GDPWeights:
        if gdp_mxfp8:
            wqkv_gate: object = _pack_mxfp8_cpu(
                torch.cat(
                    (
                        src["gdp_wq_fp8"][q0:q1],
                        src["gdp_wk_fp8"][k0:k1],
                        src["gdp_wv_fp8"][v0:v1],
                        src["gdp_wo_gate_fp8"][o0:o1],
                    ),
                    dim=0,
                ),
                torch.cat(
                    (
                        src["gdp_wq_s"][q0:q1],
                        src["gdp_wk_s"][k0:k1],
                        src["gdp_wv_s"][v0:v1],
                        src["gdp_wo_gate_s"][o0:o1],
                    ),
                    dim=0,
                ),
            )
            wo: object = _pack_mxfp8_cpu(
                src["gdp_wo_fp8"][:, o0:o1].contiguous(),
                src["gdp_wo_s"][:, o0 // 32 : o1 // 32].contiguous(),
            )
        else:
            wqkv_gate = torch.cat(
                (
                    src["gdp_wq"][q0:q1],
                    src["gdp_wk"][k0:k1],
                    src["gdp_wv"][v0:v1],
                    src["gdp_wo_gate"][o0:o1],
                ),
                dim=0,
            ).contiguous()
            wo = src["gdp_wo"][:, o0:o1].contiguous()
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=torch.cat((src["gdp_w_decay"][h0:h1], src["gdp_w_beta"][b0:b1]), dim=0).contiguous(),
            wo=wo,
            conv1d=torch.cat((src["gdp_q_conv"][q0:q1], src["gdp_k_conv"][k0:k1], src["gdp_v_conv"][v0:v1]), dim=0).contiguous(),
            A_log=src["gdp_a_log"][h0:h1].clone(),
            dt_bias=src["gdp_dt_bias"][h0:h1].clone(),
            o_norm=src["gdp_o_norm"][o0:o1].clone(),
            q_dim=q1 - q0,
            k_dim=k1 - k0,
            v_dim=v1 - v0,
            output_dim=o1 - o0,
            local_heads=h1 - h0,
        )

    def make_mqa() -> SparseMQAWeights:
        mq0, mq1 = shard.partition(cfg.n_heads * cfg.head_dim, alignment=cfg.head_dim)
        kv_size = cfg.n_kv_heads * cfg.head_dim
        qkv = _pack_mxfp8_cpu(
            torch.cat((src["mqa_wq_fp8"][mq0:mq1], src["mqa_wk_fp8"], src["mqa_wv_fp8"]), dim=0),
            torch.cat((src["mqa_wq_s"][mq0:mq1], src["mqa_wk_s"], src["mqa_wv_s"]), dim=0),
        )
        wo = _pack_mxfp8_cpu(
            src["mqa_wo_fp8"][:, mq0:mq1].contiguous(),
            src["mqa_wo_s"][:, mq0 // 32 : mq1 // 32].contiguous(),
        )
        indexer = DSAIndexerWeights(
            q_input_norm_weight=src["dsa_qn_w"].clone(),
            q_input_norm_bias=src["dsa_qn_b"].clone(),
            wq_b=_pack_mxfp8_cpu(src["dsa_wqb_fp8"].clone(), src["dsa_wqb_s"].clone()),
            wk_weights_proj=src["dsa_wk_wp"].clone(),
            k_norm_weight=src["dsa_kn_w"].clone(),
            k_norm_bias=src["dsa_kn_b"].clone(),
            head_dim=cfg.dsa.head_dim,
            n_heads=cfg.dsa.n_heads,
        )
        return SparseMQAWeights(
            qkv_proj=qkv,
            wo=wo,
            indexer=indexer,
            q_size=mq1 - mq0,
            kv_size=kv_size,
            local_q_heads=(mq1 - mq0) // cfg.head_dim,
        )

    def make_dense() -> UngatedMLPWeights:
        d0, d1 = shard.partition(cfg.hidden_dim, alignment=32)
        return UngatedMLPWeights(
            w1=_pack_mxfp8_cpu(src["dense_w1_fp8"][d0:d1].contiguous(), src["dense_w1_s"][d0:d1].contiguous()),
            w2=_pack_mxfp8_cpu(
                src["dense_w2_fp8"][:, d0:d1].contiguous(),
                src["dense_w2_s"][:, d0 // 32 : d1 // 32].contiguous(),
            ),
        )

    def make_moe() -> LatentMoEWeights:
        s0, s1 = shard.partition(cfg.moe.shared_intermediate_dim, alignment=32)
        shared = UngatedMLPWeights(
            w1=_pack_mxfp8_cpu(src["moe_sh_w1_fp8"][s0:s1].contiguous(), src["moe_sh_w1_s"][s0:s1].contiguous()),
            w2=_pack_mxfp8_cpu(
                src["moe_sh_w2_fp8"][:, s0:s1].contiguous(),
                src["moe_sh_w2_s"][:, s0 // 32 : s1 // 32].contiguous(),
            ),
        )
        e0, e1 = shard.partition(cfg.moe.expert_hidden_dim, alignment=128)
        ew1 = src["moe_e_w1"][:, e0:e1].contiguous()
        es1 = src["moe_e_s1"][:, e0:e1].contiguous()
        ew2 = src["moe_e_w2"][:, :, e0 // 2 : e1 // 2].contiguous()
        es2 = src["moe_e_s2"][:, :, e0 // 32 : e1 // 32].contiguous()
        if expert_mode == "w4a8_canonical_presplit":
            experts: object = _prepare_w4a8_experts_cpu(ew1, es1, ew2, es2, weight_pack="canonical_presplit")
        elif expert_mode == "w4a8_standard":
            experts = _prepare_w4a8_experts_cpu(ew1, es1, ew2, es2, weight_pack="standard")
        elif expert_mode == "logical":
            experts = RoutedMXFP4Weights(w1_weight=ew1, w1_scale=es1, w2_weight=ew2, w2_scale=es2)
        elif expert_mode == "offloaded_scales":
            ones = torch.ones((cfg.moe.num_experts,), dtype=torch.float32)
            experts = OffloadedLayerScales(
                a1_gscale=ones.clone(),
                w1_alphas=ones.clone(),
                a2_gscale=ones.clone(),
                w2_alphas=ones.clone(),
                num_experts=cfg.moe.num_experts,
                hidden_size=cfg.moe.expert_latent_dim,
                intermediate_size=e1 - e0,
                layer=0,
            )
        else:
            raise ValueError(expert_mode)
        if k_shard_up_proj and shard.world_size > 1:
            u0, u1 = shard.partition(cfg.moe.expert_latent_dim, alignment=32)
            up_proj = src["moe_up"][:, u0:u1].contiguous()
        else:
            up_proj = src["moe_up"].clone()
        return LatentMoEWeights(
            shortcut_read_logit=src["moe_sc_read"].clone(),
            shortcut_norm=src["moe_sc_norm"].clone(),
            gate=src["moe_gate"].clone(),
            router_biases=src["moe_bias"].clone(),
            routed_expert_down_proj=src["moe_down"].clone(),
            routed_expert_norm=src["moe_norm"].clone(),
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
        )

    def make_wr() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=src["wr_read"].clone(),
            write_logit=src["wr_write"].clone(),
            retention_logit=src["wr_ret"].clone(),
        )

    blocks = (
        BlockWeights(
            spec=cfg.blocks[0],
            attention_norm=src["attn_norm"].clone(),
            attention_connection=make_wr(),
            mixer=make_gdp(),
            ffn_norm=src["ffn_norm"].clone(),
            ffn_connection=make_wr(),
            ffn=make_dense(),
        ),
        BlockWeights(
            spec=cfg.blocks[1],
            attention_norm=src["attn_norm"].clone(),
            attention_connection=make_wr(),
            mixer=make_mqa(),
            ffn_norm=src["ffn_norm"].clone(),
            ffn_connection=make_wr(),
            ffn=make_moe(),
        ),
        BlockWeights(
            spec=cfg.blocks[2],
            attention_norm=src["attn_norm"].clone(),
            attention_connection=make_wr(),
            mixer=make_gdp(),
            ffn_norm=None,
            ffn_connection=None,
            ffn=None,
        ),
    )

    v0_r, v1_r = shard.partition(cfg.vocab_size)
    if lm_head_mode == "bf16":
        lm_head: object = src["lm_head"][v0_r:v1_r].contiguous()
    elif lm_head_mode == "bf12":
        local_v = v1_r - v0_r
        lm_head = BF12CSRLinearWeight(
            packed_dense=torch.full((local_v, cfg.dim * 3 // 2), shard.rank + 1, dtype=torch.uint8),
            csr_row_ptr=torch.arange(local_v + 1, dtype=torch.int32),
            csr_col_val=torch.full((local_v,), shard.rank + 7, dtype=torch.int32),
            exp_lut=tuple(range(16)),
            out_features=local_v,
            in_features=cfg.dim,
        )
    else:
        raise ValueError(lm_head_mode)

    if draft_head_mode is None:
        draft_head: object | None = None
    elif draft_head_mode == "mxfp8":
        draft_head = _pack_mxfp8_cpu(
            src["draft_head_v"][v0_r:v1_r].contiguous(),
            src["draft_head_s"][v0_r:v1_r].contiguous(),
        )
    elif draft_head_mode == "nvfp4":
        local_v = v1_r - v0_r
        draft_head = _SyntheticNVFP4Head(
            values=torch.full((local_v, cfg.dim // 2), shard.rank + 3, dtype=torch.uint8),
            scale_mma=torch.full((local_v, cfg.dim // 16), shard.rank + 5, dtype=torch.uint8),
            global_scale=torch.tensor([float(shard.world_size + shard.rank + 1)], dtype=torch.float32),
        )
    else:
        raise ValueError(draft_head_mode)

    m0, m1 = shard.partition(2 * cfg.dim, alignment=32)
    mtp = MTPWeights(
        norm_e=src["mtp_norm_e"].clone(),
        norm_h=src["mtp_norm_h"].clone(),
        linear=_pack_mxfp8_cpu(
            src["mtp_lin_fp8"][:, m0:m1].contiguous(),
            src["mtp_lin_s"][:, m0 // 32 : m1 // 32].contiguous(),
        ),
        norm=src["mtp_norm"].clone(),
        attention_norm=src["attn_norm"].clone(),
        attention=make_mqa(),
        ffn_norm=src["ffn_norm"].clone(),
        ffn=make_moe(),
        draft_head=draft_head,
        global_kv_tap=GlobalKVTapWeights(
            in_norm=src["tap_in_norm"].clone(),
            q_down=src["tap_q_down"].clone(),
            q_norm=src["tap_q_norm"].clone(),
            q_up=src["tap_q_up"].clone(),
            attn_sink=src["tap_sink"].clone(),
            o_down=src["tap_o_down"].clone(),
            o_up=src["tap_o_up"].clone(),
        ),
    )

    steering = (
        SteeringSidecarV2(
            layers={
                0: LayerSteeringV2(
                    basis=src["steer_basis"].clone(),
                    read_basis=src["steer_read_basis"].clone(),
                    strength=src["steer_strength"].clone(),
                )
            },
            sha256=bytes([0xAB]) * 32,
        )
        if include_steering
        else None
    )

    weights = Mistral5Weights(
        config=cfg,
        shard=shard,
        embedding=src["embedding"].clone(),
        readout_logit=src["readout_logit"].clone(),
        norm=src["norm"].clone(),
        lm_head=lm_head,
        blocks=blocks,
        mtp=mtp,
        allocated_bytes=0,
        steering=steering,
    )

    vision = (
        PixtralVisionWeights.from_reader(
            lambda name: src[name],
            "cpu",
            spec=vision_spec,
            shard=shard,
        )
        if include_vision
        else None
    )
    return weights, vision


def _collect_declared_atoms(
    weights: Mistral5Weights,
    vision: PixtralVisionWeights | None,
) -> tuple[dict[str, tuple[str, list[tuple[int | None, int, str, int]]]], dict[str, int]]:
    """Mirror bootstrap.py declare_weights + lcm_atoms.rs extraction on one rank."""
    weight_roots: dict[str, object] = {"weights": weights}
    weight_components: dict[str, str] = {
        "weights.embedding": "embedding",
        "weights.readout_logit": "readout",
        "weights.norm": "norm",
        "weights.lm_head": "lm_head",
    }
    if weights.mtp is not None:
        weight_components["weights.mtp"] = "mtp"
    if weights.steering is not None:
        weight_components["weights.steering"] = "steering"
    if vision is not None:
        weight_roots["vision"] = vision
        weight_components["vision"] = "vision"
    declaration = declare_weights(
        weight_roots,
        components=weight_components,
        layers=("blocks",),
    )
    payload_decl = weight_payload_declaration(declaration)

    # Map (address, shape, stride) -> raw tensor bytes via declared_views traversal.
    from ignition.preparation.rebuild_manifest import declared_views

    tensors_by_name: dict[str, torch.Tensor] = {
        name: tensor for name, _owner, tensor, _group, _storage in declared_views(declaration)
    }

    atoms_by_view: dict[str, tuple[str, list[tuple[int | None, int, str, int]]]] = {}
    view_nbytes: dict[str, int] = {}
    for entry in payload_decl["views"]:
        name = entry["name"]
        tensor = tensors_by_name[name]
        raw = _raw_view_bytes(tensor)
        view_nbytes[name] = len(raw)
        assert "partition" in entry, f"unannotated declared view: {name}"
        part = entry["partition"]
        kind = part["kind"]
        if kind == "replicated":
            digest = hashlib.sha256(raw).hexdigest()
            atoms_by_view[name] = ("replicated", [(None, 0, digest, len(raw))])
        elif kind == "opaque":
            digest = hashlib.sha256(raw).hexdigest()
            atoms_by_view[name] = ("opaque", [(None, 0, digest, len(raw))])
        elif kind == "partitioned":
            _validate_partition_coverage(name, part, len(raw))
            schema = f"partitioned({part['lcm_shards']})"
            records = []
            for p in part["parts"]:
                atom_bytes = _extract_part_bytes(raw, p)
                digest = hashlib.sha256(atom_bytes).hexdigest()
                records.append((int(p["shard_index"]), int(p["byte_offset"]), digest, len(atom_bytes)))
            atoms_by_view[name] = (schema, records)
        else:
            raise AssertionError(f"unexpected partition kind: {kind}")
    return atoms_by_view, view_nbytes


def _check_cross_deployment_atoms(
    rank_outputs: list[tuple[int, int, dict[str, tuple[str, list[tuple[int | None, int, str, int]]]]]],
) -> dict[str, object]:
    """Enforce exact lcm_atoms.rs schema + content divergence rules across deployments and ranks."""
    schemas_by_view: dict[str, set[str]] = defaultdict(set)
    # Key: (view_name, shard_opt, ordinal) -> dict[(tp, rank), sha256]
    observations: dict[tuple[str, int | None, int], dict[tuple[int, int], str]] = defaultdict(dict)
    # Track unique atom payloads by digest -> (nbytes, buckets, tp_ranks)
    payload_info: dict[str, tuple[int, set[str], set[tuple[int, int]]]] = {}

    for tp, rank, atoms_by_view in rank_outputs:
        for view_name, (schema, records) in atoms_by_view.items():
            schemas_by_view[view_name].add(schema)
            if schema == "opaque":
                for _s, _off, digest, nbytes in records:
                    info = payload_info.setdefault(digest, (nbytes, set(), set()))
                    info[1].add("opaque")
                    info[2].add((tp, rank))
                continue
            per_shard: dict[int | None, list[tuple[int, str, int]]] = defaultdict(list)
            for shard_opt, offset, digest, nbytes in records:
                per_shard[shard_opt].append((offset, digest, nbytes))
                info = payload_info.setdefault(digest, (nbytes, set(), set()))
                info[1].add("shared" if shard_opt is None else f"shard-{shard_opt}")
                info[2].add((tp, rank))
            for shard_opt, items in per_shard.items():
                items.sort(key=lambda item: item[0])
                for ordinal, (_offset, digest, _nbytes) in enumerate(items):
                    observations[(view_name, shard_opt, ordinal)][(tp, rank)] = digest

    schema_divergences = {v: sorted(s) for v, s in schemas_by_view.items() if len(s) > 1}
    content_divergences = {
        key: per_rank
        for key, per_rank in observations.items()
        if len(set(per_rank.values())) > 1
    }

    shared_bytes = 0
    shard_bytes = 0
    opaque_bytes = 0
    for _digest, (nbytes, buckets, _ranks) in payload_info.items():
        non_opaque = {b for b in buckets if b != "opaque"}
        if not non_opaque:
            opaque_bytes += nbytes
        elif "shared" in non_opaque or len(non_opaque) > 1:
            shared_bytes += nbytes
        else:
            shard_bytes += nbytes

    return {
        "schema_divergences": schema_divergences,
        "content_divergences": content_divergences,
        "schemas_by_view": {v: sorted(s) for v, s in schemas_by_view.items()},
        "shared_bytes": shared_bytes,
        "shard_bytes": shard_bytes,
        "opaque_bytes": opaque_bytes,
        "observations": observations,
        "payload_info": payload_info,
    }


@pytest.mark.parametrize("weight_pack", ["canonical_presplit", "standard"])
@pytest.mark.parametrize("gdp_mxfp8", [False, True])
def test_mistral5_lcm_bit_exact_tp1_tp2_tp4_all_blocks_and_vision(
    weight_pack: str, gdp_mxfp8: bool,
) -> None:
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)
    expert_mode = f"w4a8_{weight_pack}"

    for tp_set, lcm_shards in (((1, 2), 2), ((1, 2, 4), 4)):
        rank_outputs = []
        keep_alive = []
        for tp in tp_set:
            for rank in range(tp):
                weights, vision = _build_rank_weights(
                    cfg,
                    vision_spec,
                    src,
                    TensorParallelShard(rank, tp),
                    gdp_mxfp8=gdp_mxfp8,
                    expert_mode=expert_mode,
                    lm_head_mode="bf16",
                    draft_head_mode="mxfp8",
                    include_vision=True,
                )
                annotate_mistral5_weights(weights, vision=vision, lcm_shards=lcm_shards)
                atoms_by_view, _ = _collect_declared_atoms(weights, vision)
                rank_outputs.append((tp, rank, atoms_by_view))
                keep_alive.append((weights, vision))

        result = _check_cross_deployment_atoms(rank_outputs)
        assert not result["schema_divergences"], f"schema divergences: {result['schema_divergences']}"
        assert not result["content_divergences"], f"content divergences: {result['content_divergences']}"
        assert result["opaque_bytes"] == 0, (
            "expected 100% shared/partitioned coverage on standard Nano-aligned layout, "
            f"got opaque views: {[v for v, s in result['schemas_by_view'].items() if s == ['opaque']]}"
        )
        assert result["shared_bytes"] > 0
        assert result["shard_bytes"] > 0

        # Verify SparseMQA qkv_proj replicated KV tail shares one comparison identity
        # (view, lcm_shards, 0) across every rank of every deployment and deduplicates cleanly.
        for kv_view in (
            "weights.blocks[1].mixer.qkv_proj.weight.values",
            "weights.blocks[1].mixer.qkv_proj.weight.scale_rows",
            "weights.blocks[1].mixer.qkv_proj.weight.scale_mma",
        ):
            per_rank = result["observations"].get((kv_view, lcm_shards, 0))
            assert per_rank is not None, f"missing shared tail observation for {kv_view}"
            assert len(per_rank) == sum(tp_set)
            assert len(set(per_rank.values())) == 1
            kv_digest = next(iter(per_rank.values()))
            assert result["payload_info"][kv_digest][1] == {f"shard-{lcm_shards}"}
            assert len(result["payload_info"][kv_digest][2]) == sum(tp_set)


@pytest.mark.parametrize("expert_mode", ["logical", "offloaded_scales"])
def test_mistral5_lcm_routed_mxfp4_logical_and_offloaded_scales(expert_mode: str) -> None:
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            weights, vision = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                TensorParallelShard(rank, tp),
                gdp_mxfp8=True,
                expert_mode=expert_mode,
                include_vision=False,
            )
            annotate_mistral5_weights(weights, vision=vision, lcm_shards=2)
            atoms_by_view, _ = _collect_declared_atoms(weights, vision)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(weights)

    result = _check_cross_deployment_atoms(rank_outputs)
    assert not result["schema_divergences"]
    assert not result["content_divergences"]
    assert result["opaque_bytes"] == 0


def test_mistral5_lcm_opaque_fallbacks_bf12_nvfp4_and_unaligned_flash_tp8() -> None:
    # 1. BF12+CSR lm_head and NVFP4 draft_head stay Opaque consistently across TP=1 and TP=2.
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)
    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            weights, vision = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                TensorParallelShard(rank, tp),
                lm_head_mode="bf12",
                draft_head_mode="nvfp4",
                include_vision=False,
            )
            annotate_mistral5_weights(weights, vision=vision, lcm_shards=2)
            atoms_by_view, _ = _collect_declared_atoms(weights, vision)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(weights)

    result = _check_cross_deployment_atoms(rank_outputs)
    assert not result["schema_divergences"]
    assert not result["content_divergences"]
    opaque_views = {v for v, s in result["schemas_by_view"].items() if s == ["opaque"]}
    assert {
        "weights.lm_head.packed_dense",
        "weights.lm_head.csr_row_ptr",
        "weights.lm_head.csr_col_val",
        "weights.mtp.draft_head.values",
        "weights.mtp.draft_head.scale_mma",
        "weights.mtp.draft_head.global_scale",
    } == opaque_views

    # 2. Flash-like unaligned lcm_shards=8 (expert_hidden_dim=1792 = 7 * 256, not divisible by 8 * 256;
    #    gdp.output_dim=2560 = 40 * 64, not divisible by 8 * 128).
    #    Both TP=4 and TP=8 must agree on Opaque for w1_fp4/w1_blockscale and GDP scale_mma,
    #    while still partitioning w2_fp4/w2_blockscale (1792 % (8 * 128) == 0 -> 14 k-tiles) cleanly!
    flash_cfg = _compact_config(
        dim=512,
        vocab_size=1024,
        hidden_dim=1024,
        n_heads=8,
        head_dim=128,
        gdp_n_v_heads=8,
        gdp_qk_head_dim=128,
        gdp_v_head_dim=64,
        num_experts=2,
        expert_latent_dim=256,
        expert_hidden_dim=1024,  # 1024 = 4 * 256: divisible by 8*128 for w2, NOT divisible by 8*256 for w1!
    )
    flash_vis = _compact_vision_spec(flash_cfg.dim)
    flash_src = _make_master_source(flash_cfg, flash_vis)
    flash_outputs = []
    flash_keep = []
    for tp in (4, 8):
        for rank in range(tp):
            weights, vision = _build_rank_weights(
                flash_cfg,
                flash_vis,
                flash_src,
                TensorParallelShard(rank, tp),
                gdp_mxfp8=True,
                expert_mode="w4a8_canonical_presplit",
                draft_head_mode=None,
                include_vision=False,
            )
            annotate_mistral5_weights(weights, vision=vision, lcm_shards=8)
            atoms_by_view, _ = _collect_declared_atoms(weights, vision)
            flash_outputs.append((tp, rank, atoms_by_view))
            flash_keep.append(weights)

    flash_res = _check_cross_deployment_atoms(flash_outputs)
    assert not flash_res["schema_divergences"], f"schema divergences: {flash_res['schema_divergences']}"
    assert not flash_res["content_divergences"], f"content divergences: {flash_res['content_divergences']}"
    assert flash_res["schemas_by_view"]["weights.blocks[1].ffn.experts._impl.w1_fp4"] == ["opaque"]
    assert flash_res["schemas_by_view"]["weights.blocks[1].ffn.experts._impl.w1_blockscale"] == ["opaque"]
    assert flash_res["schemas_by_view"]["weights.blocks[1].ffn.experts._impl.w2_fp4"] == ["partitioned(8)"]
    assert flash_res["schemas_by_view"]["weights.blocks[1].ffn.experts._impl.w2_blockscale"] == ["partitioned(8)"]
    # gdp.output_dim=512 is unpadded at TP=4 (k_local=128) and k_alignment=128-padded at TP=8 (k_local=64 -> 128);
    # global full_k % (lcm_shards * 128) == 0 keeps all MXFP8 dim-1 tensors Opaque across both deployments.
    assert flash_res["schemas_by_view"]["weights.blocks[0].mixer.wo.weight.values"] == ["opaque"]
    assert flash_res["schemas_by_view"]["weights.blocks[0].mixer.wo.weight.scale_rows"] == ["opaque"]
    assert flash_res["schemas_by_view"]["weights.blocks[0].mixer.wo.weight.scale_mma"] == ["opaque"]


@pytest.mark.parametrize("hidden_dim,tp4_padded,tp8_padded", [
    (512, 128, 128),  # 64-mod-128 at TP=8: TP=4 k=128 (unpadded) vs TP=8 k=64 -> 128 (padded)
    (768, 256, 128),  # 32-mod-128: TP=4 k=192 -> 256 (padded) vs TP=8 k=96 -> 128 (padded)
])
def test_mistral5_lcm_mxfp8_dim1_global_k_alignment_prevents_tp4_tp8_divergence(
    hidden_dim: int, tp4_padded: int, tp8_padded: int,
) -> None:
    """32/64-mod-128 widths across TP=4 vs TP=8 must agree on Opaque without schema divergence."""
    cfg = _compact_config(
        dim=512,
        vocab_size=1024,
        hidden_dim=hidden_dim,
        n_heads=8,
        head_dim=128,
        gdp_n_v_heads=8,
        gdp_qk_head_dim=128,
        gdp_v_head_dim=64,  # gdp.output_dim=512: TP=4 k=128 (unpadded), TP=8 k=64 -> 128 (padded)
        num_experts=2,
        expert_latent_dim=256,
        expert_hidden_dim=1024,  # 1024 % (8 * 128) == 0 -> shared_experts.w2 stays Partitioned(8) as positive control
    )
    vis = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vis)
    rank_outputs = []
    keep_alive = []
    for tp in (4, 8):
        for rank in range(tp):
            weights, _ = _build_rank_weights(
                cfg,
                vis,
                src,
                TensorParallelShard(rank, tp),
                gdp_mxfp8=True,
                expert_mode="w4a8_canonical_presplit",
                draft_head_mode=None,
                include_vision=False,
            )
            gdp_wo = weights.blocks[0].mixer.wo
            dense_w2 = weights.blocks[0].ffn.w2
            shared_w2 = weights.blocks[1].ffn.shared_experts.w2
            if tp == 4:
                assert gdp_wo.in_features == 128 and gdp_wo.padded_in_features == 128
                assert dense_w2.in_features == hidden_dim // 4 and dense_w2.padded_in_features == tp4_padded
                assert shared_w2.in_features == 256 and shared_w2.padded_in_features == 256
            else:
                assert gdp_wo.in_features == 64 and gdp_wo.padded_in_features == 128
                assert dense_w2.in_features == hidden_dim // 8 and dense_w2.padded_in_features == tp8_padded
                assert shared_w2.in_features == 128 and shared_w2.padded_in_features == 128
            annotate_mistral5_weights(weights, vision=None, lcm_shards=8)
            atoms_by_view, _ = _collect_declared_atoms(weights, None)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(weights)

    res = _check_cross_deployment_atoms(rank_outputs)
    schema_divs = res["schema_divergences"]
    content_divs = res["content_divergences"]
    assert not schema_divs, f"schema divergences: {schema_divs}"
    assert not content_divs, f"content divergences: {content_divs}"
    for prefix in (
        "weights.blocks[0].mixer.wo.weight",
        "weights.blocks[0].ffn.w2.weight",
    ):
        assert res["schemas_by_view"][f"{prefix}.values"] == ["opaque"]
        assert res["schemas_by_view"][f"{prefix}.scale_rows"] == ["opaque"]
        assert res["schemas_by_view"][f"{prefix}.scale_mma"] == ["opaque"]
    # Positive control: shared_experts.w2 has full_k=1024 (divisible by 8*128), so all three stay Partitioned(8).
    for suffix in ("values", "scale_rows", "scale_mma"):
        assert res["schemas_by_view"][f"weights.blocks[1].ffn.shared_experts.w2.weight.{suffix}"] == ["partitioned(8)"]
    # Dim-0 projections remain Partitioned across TP=4 and TP=8.
    assert res["schemas_by_view"]["weights.blocks[0].ffn.w1.weight.values"] == ["partitioned(8)"]
    assert res["schemas_by_view"]["weights.blocks[1].ffn.shared_experts.w1.weight.values"] == ["partitioned(8)"]


def test_mistral5_lcm_shares_resident_slabs_keeps_packed_experts_opaque() -> None:
    """When tiered.shares_resident_slabs is active, packed expert buffers stay Opaque while unit scales stay Replicated."""
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            weights, vision = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                TensorParallelShard(rank, tp),
                gdp_mxfp8=True,
                expert_mode="w4a8_canonical_presplit",
                draft_head_mode="mxfp8",
                include_vision=True,
            )
            annotate_mistral5_weights(
                weights,
                vision=vision,
                lcm_shards=2,
                shares_resident_slabs=True,
            )
            atoms_by_view, _ = _collect_declared_atoms(weights, vision)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append((weights, vision))

    res = _check_cross_deployment_atoms(rank_outputs)
    schema_divs = res["schema_divergences"]
    content_divs = res["content_divergences"]
    assert not schema_divs, f"schema divergences: {schema_divs}"
    assert not content_divs, f"content divergences: {content_divs}"

    for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
        assert res["schemas_by_view"][f"weights.blocks[1].ffn.experts._impl.{attr}"] == ["opaque"]
        assert res["schemas_by_view"][f"weights.mtp.ffn.experts._impl.{attr}"] == ["opaque"]
    for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
        assert res["schemas_by_view"][f"weights.blocks[1].ffn.experts._impl.{attr}"] == ["replicated"]
        assert res["schemas_by_view"][f"weights.mtp.ffn.experts._impl.{attr}"] == ["replicated"]
    # Non-expert weights remain shared/partitioned normally.
    assert res["schemas_by_view"]["weights.embedding"] == ["replicated"]
    assert res["schemas_by_view"]["weights.lm_head"] == ["partitioned(2)"]
    assert res["schemas_by_view"]["weights.blocks[1].ffn.shared_experts.w1.weight.values"] == ["partitioned(2)"]
    assert res["schemas_by_view"]["vision.layers[0].qkv"] == ["partitioned(2)"]

    # Contrast with default shares_resident_slabs=False: packed expert buffers are Partitioned.
    w_default, v_default = _build_rank_weights(
        cfg,
        vision_spec,
        src,
        TensorParallelShard(0, 2),
        gdp_mxfp8=True,
        expert_mode="w4a8_canonical_presplit",
        draft_head_mode="mxfp8",
        include_vision=True,
    )
    annotate_mistral5_weights(w_default, vision=v_default, lcm_shards=2)
    default_atoms, _ = _collect_declared_atoms(w_default, v_default)
    for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
        assert default_atoms[f"weights.blocks[1].ffn.experts._impl.{attr}"][0] == "partitioned(2)"
        assert default_atoms[f"weights.mtp.ffn.experts._impl.{attr}"][0] == "partitioned(2)" 


def test_mistral5_lcm_noop_when_disabled() -> None:
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)
    weights, vision = _build_rank_weights(
        cfg,
        vision_spec,
        src,
        TensorParallelShard(0, 2),
        expert_mode="logical",
        include_vision=True,
    )
    for bad_lcm in (None, 0, 1, 3):
        annotate_mistral5_weights(weights, vision=vision, lcm_shards=bad_lcm)
        assert vision is not None
        annotate_pixtral_vision_weights(vision, lcm_shards=bad_lcm)

    assert lookup_partition(weights.embedding) is None
    assert lookup_partition(weights.lm_head) is None
    assert lookup_partition(weights.blocks[0].attention_norm) is None
    assert vision is not None
    assert lookup_partition(vision.patch_conv) is None
    assert lookup_partition(vision.layers[0].qkv) is None


def test_mistral5_lcm_verifier_catches_corrupted_atom() -> None:
    """Mutation sanity check: corrupting a single byte in TP=2 rank 1 must trigger a content divergence."""
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    w_tp1, v_tp1 = _build_rank_weights(cfg, vision_spec, src, TensorParallelShard(0, 1), include_vision=True)
    w_r0, v_r0 = _build_rank_weights(cfg, vision_spec, src, TensorParallelShard(0, 2), include_vision=True)
    w_r1, v_r1 = _build_rank_weights(cfg, vision_spec, src, TensorParallelShard(1, 2), include_vision=True)

    # Flip one byte in TP=2 rank 1 routed expert w2_fp4.
    w_r1.blocks[1].ffn.experts._impl.w2_fp4.view(-1)[0] ^= 1

    for w, v in ((w_tp1, v_tp1), (w_r0, v_r0), (w_r1, v_r1)):
        annotate_mistral5_weights(w, vision=v, lcm_shards=2)

    rank_outputs = [
        (1, 0, _collect_declared_atoms(w_tp1, v_tp1)[0]),
        (2, 0, _collect_declared_atoms(w_r0, v_r0)[0]),
        (2, 1, _collect_declared_atoms(w_r1, v_r1)[0]),
    ]
    result = _check_cross_deployment_atoms(rank_outputs)
    assert ("weights.blocks[1].ffn.experts._impl.w2_fp4", 1, 0) in result["content_divergences"]


def test_mistral5_weights_load_real_safetensors_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real Mistral5Weights.load + Mistral5WeightLoader slicing/repacking on CPU across TP=1 and TP=2."""
    import json
    from safetensors import safe_open
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes.mistral5 import weights as m5_weights

    cfg_dict = {
        "dim": 256,
        "n_layers": 3,
        "head_dim": 128,
        "hidden_dim": 512,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 512,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "hybrid_layer_pattern": "M*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 64,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": "off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 512,
            "num_shared_experts": 1,
            "expert_latent_dim": 256,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    (tmp_path / "params.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    cfg = Mistral5Config.from_dict(cfg_dict)
    gen = torch.Generator().manual_seed(99)

    tensors: dict[str, torch.Tensor] = {}
    for name, (dtype_name, shape) in cfg.expected_backbone_tensors().items():
        if dtype_name == "BF16":
            tensors[name] = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
        elif dtype_name == "F32":
            tensors[name] = torch.randn(shape, generator=gen, dtype=torch.float32)
        elif dtype_name == "U8":
            lo, hi = (110, 136) if name.endswith("weight_scale") else (0, 256)
            tensors[name] = torch.randint(lo, hi, shape, generator=gen, dtype=torch.uint8)
        else:
            raise AssertionError(f"unexpected dtype {dtype_name} for {name}")
    shard_path = tmp_path / "consolidated.safetensors"
    save_file(tensors, str(shard_path))

    class _CpuMistral5Loader(m5_weights.Mistral5WeightLoader):
        """Runs every real Mistral5WeightLoader slicing/repacking method backed by CPU safetensors."""

        class _NoOpSession:
            payload_bytes = 0

            def flush(self) -> None:
                pass

        def __enter__(self):
            self._sources = {}
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for k in handle.keys():
                    self._sources[k] = handle.get_tensor(k)
            self._session = self._NoOpSession()
            self._display = None
            return self

        def __exit__(self, *exc):
            self._sources = {}
            self._session = None
            return False

        def _require_open(self) -> None:
            assert self._session is not None

        def _copy(self, destination, source, *, numeric=True):
            destination.copy_(source if source.dtype == destination.dtype else source.to(dtype=destination.dtype))

    monkeypatch.setattr(m5_weights, "Mistral5WeightLoader", _CpuMistral5Loader)
    monkeypatch.setattr(m5_weights, "allocated_tensor_bytes", lambda _device: 0)

    manifest = m5_weights.inspect_mistral5_checkpoint(tmp_path)
    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            w = Mistral5Weights.load(
                manifest,
                "cpu",
                shard=TensorParallelShard(rank, tp),
                include_mtp=False,
                prepare_b12x_moe=True,
                lcm_shards=2,
            )
            atoms_by_view, _ = _collect_declared_atoms(w, None)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(w)

    result = _check_cross_deployment_atoms(rank_outputs)
    assert not result["schema_divergences"]
    assert not result["content_divergences"]
    assert result["opaque_bytes"] == 0
    assert result["shared_bytes"] > 0
    assert result["shard_bytes"] > 0
    # TP=1 and TP=2 must share K-sharded routed_expert_up_proj via Partitioned(2) atoms
    # (preserving TP=2 K-sharding for SM120 persistent finish / dual-microbatch prefill).
    assert result["schemas_by_view"]["weights.blocks[1].ffn.routed_expert_up_proj"] == ["partitioned(2)"]
    assert keep_alive[0].blocks[1].ffn.routed_expert_up_proj.shape[1] == manifest.config.moe.expert_latent_dim
    assert keep_alive[1].blocks[1].ffn.routed_expert_up_proj.shape[1] == manifest.config.moe.expert_latent_dim // 2


@pytest.mark.parametrize("plane", ["scale_rows", "scale_mma"])
def test_mistral5_lcm_detects_kv_tail_scale_divergence_on_tp2_rank1(plane: str) -> None:
    """Flipping one byte in the replicated KV tail on TP=2 rank 1 must trigger a divergence."""
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)
    lcm_shards = 2

    rank_outputs = []
    keep_alive = []
    for tp, rank in ((1, 0), (2, 0), (2, 1)):
        weights, vision = _build_rank_weights(
            cfg,
            vision_spec,
            src,
            TensorParallelShard(rank, tp),
            gdp_mxfp8=False,
            expert_mode="w4a8_canonical_presplit",
            lm_head_mode="bf16",
            draft_head_mode="mxfp8",
            include_vision=False,
        )
        if tp == 2 and rank == 1:
            qkv = weights.blocks[1].mixer.qkv_proj.weight
            target = qkv.scale_rows if plane == "scale_rows" else qkv.scale_mma
            # Flip the final byte, which lies strictly inside the replicated KV tail.
            # Flip the final byte in underlying storage (strictly inside the replicated KV tail;
            # scale_mma is a non-contiguous view so mutating untyped_storage modifies it in place).
            storage = target.untyped_storage()
            last = len(storage) - 1
            storage[last] = storage[last] ^ 0x01
        annotate_mistral5_weights(weights, vision=vision, lcm_shards=lcm_shards)
        atoms_by_view, _ = _collect_declared_atoms(weights, vision)
        rank_outputs.append((tp, rank, atoms_by_view))
        keep_alive.append((weights, vision))

    result = _check_cross_deployment_atoms(rank_outputs)
    assert not result["schema_divergences"]
    expected_key = (f"weights.blocks[1].mixer.qkv_proj.weight.{plane}", lcm_shards, 0)
    assert expected_key in result["content_divergences"], (
        f"expected content divergence on {expected_key}, got {list(result["content_divergences"])}"
    )
    per_rank = result["content_divergences"][expected_key]
    assert per_rank[(1, 0)] == per_rank[(2, 0)]
    assert per_rank[(2, 1)] != per_rank[(1, 0)]


@pytest.mark.parametrize("trigger", ["nvfp4_csf", "has_csf_blocks"])
def test_mistral5_lcm_keeps_csf_routed_experts_opaque_while_replicating_unit_scales(
    trigger: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under --expert-scale-compression csf, packed expert buffers stay Opaque while unit scales stay Replicated."""
    from types import SimpleNamespace

    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            weights, vision = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                TensorParallelShard(rank, tp),
                gdp_mxfp8=True,
                expert_mode="w4a8_canonical_presplit",
                draft_head_mode="mxfp8",
                include_vision=True,
            )
            # Mark routed experts as CSF-compressed (shared expert_scale_scratch in export_zero_ranges).
            for container in (weights.blocks[1].ffn.experts, weights.mtp.ffn.experts):
                if trigger == "nvfp4_csf":
                    object.__setattr__(container._impl, "nvfp4_csf", SimpleNamespace(w1=object(), w2=object()))
                else:
                    monkeypatch.setattr(type(container), "has_csf_blocks", property(lambda _self: True))
            annotate_mistral5_weights(
                weights,
                vision=vision,
                lcm_shards=2,
                shares_resident_slabs=False,
            )
            atoms_by_view, _ = _collect_declared_atoms(weights, vision)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append((weights, vision))

    res = _check_cross_deployment_atoms(rank_outputs)
    assert not res["schema_divergences"], f"schema divergences: {res['schema_divergences']}"
    assert not res["content_divergences"], f"content divergences: {res['content_divergences']}"

    for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
        assert res["schemas_by_view"][f"weights.blocks[1].ffn.experts._impl.{attr}"] == ["opaque"]
        assert res["schemas_by_view"][f"weights.mtp.ffn.experts._impl.{attr}"] == ["opaque"]
    for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
        assert res["schemas_by_view"][f"weights.blocks[1].ffn.experts._impl.{attr}"] == ["replicated"]
        assert res["schemas_by_view"][f"weights.mtp.ffn.experts._impl.{attr}"] == ["replicated"]


@pytest.mark.parametrize("lcm_shards", [None, 1, 2, 4])
def test_mistral5_weights_load_preserves_k_shard_up_proj_across_lcm_shards(
    monkeypatch: pytest.MonkeyPatch,
    lcm_shards: int | None,
) -> None:
    """TP>1 Mistral5Weights.load must keep k_shard_up_proj=True across lcm_shards (decoder + MTP) when unsteered."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.mistral5 import weights as m5_weights

    cfg = _compact_config()
    fake_manifest = SimpleNamespace(config=cfg, shard_paths=())
    seen_block_k_shard: list[bool] = []
    seen_mtp_k_shard: list[bool] = []

    class _FakeLoader:
        mapped_host_bytes = 0

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_embeddings(self):
            return torch.zeros((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)

        def load_readout(self):
            return torch.zeros((cfg.wide_residual.num_residuals,)), torch.zeros((cfg.dim,), dtype=torch.bfloat16)

        def load_lm_head(self, temporary: bool = False):
            return torch.zeros((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)

        def load_block(self, block_idx: int, **kwargs):
            if cfg.blocks[block_idx].is_moe:
                seen_block_k_shard.append(bool(kwargs.get("k_shard_up_proj", False)))
            return SimpleNamespace(block_idx=block_idx)

        def load_mtp(self, layer_idx: int = 0, **kwargs):
            seen_mtp_k_shard.append(bool(kwargs.get("k_shard_up_proj", False)))
            return SimpleNamespace(layer_idx=layer_idx)

    annotated_lcm: list[int | None] = []
    monkeypatch.setattr(m5_weights, "Mistral5WeightLoader", _FakeLoader)
    monkeypatch.setattr(
        m5_weights,
        "annotate_mistral5_weights",
        lambda loaded, *, lcm_shards=None, **kw: annotated_lcm.append(lcm_shards),
    )
    m5_weights.Mistral5Weights.load(
        fake_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 2),
        include_mtp=True,
        prepare_b12x_moe=False,
        lcm_shards=lcm_shards,
    )
    assert seen_block_k_shard and all(seen_block_k_shard)
    assert seen_mtp_k_shard == [True]
    assert annotated_lcm == ([] if lcm_shards is None else [lcm_shards])

    with pytest.raises(ValueError, match="k_shard_up_proj=True is not supported with steering_sidecar"):
        m5_weights.Mistral5Weights.load(
            fake_manifest,
            torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            include_mtp=False,
            prepare_b12x_moe=False,
            k_shard_up_proj=True,
            steering_sidecar="dummy.safetensors",
        )


@pytest.mark.parametrize(
    "expert_latent_dim,tp_set,lcm_shards,expected_schema",
    [
        # 128-aligned per LCM shard (512 / 2 = 256 -> % 128 == 0): bit-exact Partitioned(2) sharing.
        (512, (1, 2), 2, "partitioned(2)"),
        # K-padded MXFP8 at TP=4 (768 / 4 = 192 -> padded values.shape[1] == 256):
        # all deployments must agree on Opaque() instead of falling through to Replicated().
        (768, (1, 2, 4), 4, "opaque"),
        (384, (1, 2, 4), 4, "opaque"),
    ],
)
def test_mistral5_lcm_mxfp8_up_proj_uses_logical_in_features_for_partition_and_opaque_agreement(
    expert_latent_dim: int,
    tp_set: tuple[int, ...],
    lcm_shards: int,
    expected_schema: str,
) -> None:
    """MXFP8 routed_expert_up_proj must check logical in_features so K-padded shards agree on Opaque()."""
    from dataclasses import replace

    cfg = _compact_config(expert_latent_dim=expert_latent_dim)
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)
    gen = torch.Generator().manual_seed(955)
    up_fp8 = torch.randint(0, 256, (cfg.dim, expert_latent_dim), generator=gen, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    up_s = torch.randint(110, 136, (cfg.dim, expert_latent_dim // 32), generator=gen, dtype=torch.uint8)

    rank_outputs = []
    keep_alive = []
    for tp in tp_set:
        for rank in range(tp):
            shard = TensorParallelShard(rank, tp)
            w, _ = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                shard,
                expert_mode="logical",
                include_vision=False,
                k_shard_up_proj=True,
                include_steering=False,
            )
            u0, u1 = shard.partition(expert_latent_dim, alignment=32)
            mxfp8_up = _pack_mxfp8_cpu(
                up_fp8[:, u0:u1].contiguous(),
                up_s[:, u0 // 32 : u1 // 32].contiguous(),
            )
            new_blocks = list(w.blocks)
            new_blocks[1] = replace(new_blocks[1], ffn=replace(new_blocks[1].ffn, routed_expert_up_proj=mxfp8_up))
            new_mtp = replace(w.mtp, ffn=replace(w.mtp.ffn, routed_expert_up_proj=mxfp8_up))
            w = replace(w, blocks=tuple(new_blocks), mtp=new_mtp)
            annotate_mistral5_weights(w, vision=None, lcm_shards=lcm_shards)
            atoms_by_view, _ = _collect_declared_atoms(w, None)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(w)

    res = _check_cross_deployment_atoms(rank_outputs)
    assert not res["schema_divergences"], f"schema divergences: {res['schema_divergences']}"
    assert not res["content_divergences"], f"content divergences: {res['content_divergences']}"
    assert res["schemas_by_view"]["weights.blocks[1].ffn.routed_expert_up_proj.weight.values"] == [expected_schema]
    assert res["schemas_by_view"]["weights.mtp.ffn.routed_expert_up_proj.weight.values"] == [expected_schema]


def test_mistral5_lcm_partitions_k_sharded_up_proj_across_tp1_tp2_tp4_without_steering() -> None:
    """Without steering, K-sharded routed_expert_up_proj shares Partitioned(lcm_shards) atoms across TP=1/2/4."""
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    for tp_set, lcm_shards in (((1, 2), 2), ((1, 2, 4), 4), ((2, 4), 4)):
        rank_outputs = []
        keep_alive = []
        for tp in tp_set:
            for rank in range(tp):
                w, _ = _build_rank_weights(
                    cfg,
                    vision_spec,
                    src,
                    TensorParallelShard(rank, tp),
                    include_vision=False,
                    k_shard_up_proj=True,
                    include_steering=False,
                )
                annotate_mistral5_weights(w, vision=None, lcm_shards=lcm_shards)
                atoms_by_view, _ = _collect_declared_atoms(w, None)
                rank_outputs.append((tp, rank, atoms_by_view))
                keep_alive.append(w)

        res = _check_cross_deployment_atoms(rank_outputs)
        assert not res["schema_divergences"], f"schema divergences: {res['schema_divergences']}"
        assert not res["content_divergences"], f"content divergences: {res['content_divergences']}"
        assert res["schemas_by_view"]["weights.blocks[1].ffn.routed_expert_up_proj"] == [f"partitioned({lcm_shards})"]
        assert res["schemas_by_view"]["weights.mtp.ffn.routed_expert_up_proj"] == [f"partitioned({lcm_shards})"]


def test_mistral5_lcm_replicates_up_proj_uniformly_when_steering_is_present() -> None:
    """When steering is present, unsharded routed_expert_up_proj stays Replicated across TP=1 and TP=2."""
    cfg = _compact_config()
    vision_spec = _compact_vision_spec(cfg.dim)
    src = _make_master_source(cfg, vision_spec)

    rank_outputs = []
    keep_alive = []
    for tp in (1, 2):
        for rank in range(tp):
            w, _ = _build_rank_weights(
                cfg,
                vision_spec,
                src,
                TensorParallelShard(rank, tp),
                include_vision=False,
                k_shard_up_proj=False,
                include_steering=True,
            )
            annotate_mistral5_weights(w, vision=None, lcm_shards=2)
            atoms_by_view, _ = _collect_declared_atoms(w, None)
            rank_outputs.append((tp, rank, atoms_by_view))
            keep_alive.append(w)

    res = _check_cross_deployment_atoms(rank_outputs)
    assert not res["schema_divergences"], f"schema divergences: {res['schema_divergences']}"
    assert not res["content_divergences"], f"content divergences: {res['content_divergences']}"
    assert res["schemas_by_view"]["weights.blocks[1].ffn.routed_expert_up_proj"] == ["replicated"]
