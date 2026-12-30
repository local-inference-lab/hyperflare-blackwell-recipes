# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DirectWeightLoader weight loading for OvisOCR3 / Qwen3.5-0.8B (BF16 and MXFP8 W8A8).

Zero-copy stacked persistent layouts power the Persistent 24L SM120 Decode Megakernel
in both MXFP8 and BF16 modes while handing direct views to standard batched/prefill layers.
Sensitive parameters (embeddings, norms, conv1d, GDN A_log/dt_bias FP32, GDN in_proj_ba,
ViT patch_embed/pos_embed/merger) are always kept in lossless BF16/FP32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    GDN_BA_DIM,
    GDN_CONV_DIM,
    GDN_CONV_KERNEL,
    GDN_HEAD_DIM,
    GDN_QKVZ_DIM,
    GDN_VAL_DIM as GDN_V_DIM,
    GDN_V_HEADS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_DIM,
    LAYER_TYPES,
    NUM_FULL_LAYERS,
    NUM_GDN_LAYERS,
    NUM_LAYERS,
    Q_DIM,
    Q_HEADS,
    QGKV_DIM,
    TEXT_PREFIX,
    VISION_DEPTH,
    VISION_HIDDEN,
    VISION_IN_CHANNELS,
    VISION_INTERMEDIATE,
    VISION_MERGER_DIM,
    VISION_PATCH_SIZE,
    VISION_POS_EMBEDS,
    VISION_PREFIX,
    VISION_TEMPORAL_PATCH_SIZE,
    VOCABULARY,
)


def expected_checkpoint_shapes(*, vision: bool = True) -> dict[str, tuple[int, ...]]:
    """Return the exact expected safetensors key -> shape map for OvisOCR3 (473 keys with vision)."""
    expected: dict[str, tuple[int, ...]] = {
        f"{TEXT_PREFIX}.embed_tokens.weight": (VOCABULARY, HIDDEN),
        f"{TEXT_PREFIX}.norm.weight": (HIDDEN,),
    }
    for i, kind in enumerate(LAYER_TYPES):
        p = f"{TEXT_PREFIX}.layers.{i}"
        expected[f"{p}.input_layernorm.weight"] = (HIDDEN,)
        expected[f"{p}.post_attention_layernorm.weight"] = (HIDDEN,)
        expected[f"{p}.mlp.gate_proj.weight"] = (INTERMEDIATE, HIDDEN)
        expected[f"{p}.mlp.up_proj.weight"] = (INTERMEDIATE, HIDDEN)
        expected[f"{p}.mlp.down_proj.weight"] = (HIDDEN, INTERMEDIATE)
        if kind == "linear_attention":
            expected[f"{p}.linear_attn.in_proj_qkv.weight"] = (GDN_CONV_DIM, HIDDEN)
            expected[f"{p}.linear_attn.in_proj_z.weight"] = (GDN_V_DIM, HIDDEN)
            expected[f"{p}.linear_attn.in_proj_b.weight"] = (GDN_V_HEADS, HIDDEN)
            expected[f"{p}.linear_attn.in_proj_a.weight"] = (GDN_V_HEADS, HIDDEN)
            expected[f"{p}.linear_attn.conv1d.weight"] = (GDN_CONV_DIM, 1, GDN_CONV_KERNEL)
            expected[f"{p}.linear_attn.A_log"] = (GDN_V_HEADS,)
            expected[f"{p}.linear_attn.dt_bias"] = (GDN_V_HEADS,)
            expected[f"{p}.linear_attn.norm.weight"] = (GDN_HEAD_DIM,)
            expected[f"{p}.linear_attn.out_proj.weight"] = (HIDDEN, GDN_V_DIM)
        else:
            expected[f"{p}.self_attn.q_proj.weight"] = (2 * Q_DIM, HIDDEN)
            expected[f"{p}.self_attn.k_proj.weight"] = (KV_DIM, HIDDEN)
            expected[f"{p}.self_attn.v_proj.weight"] = (KV_DIM, HIDDEN)
            expected[f"{p}.self_attn.o_proj.weight"] = (HIDDEN, Q_DIM)
            expected[f"{p}.self_attn.q_norm.weight"] = (HEAD_DIM,)
            expected[f"{p}.self_attn.k_norm.weight"] = (HEAD_DIM,)

    if vision:
        vp = VISION_PREFIX
        expected[f"{vp}.patch_embed.proj.weight"] = (
            VISION_HIDDEN,
            VISION_IN_CHANNELS,
            VISION_TEMPORAL_PATCH_SIZE,
            VISION_PATCH_SIZE,
            VISION_PATCH_SIZE,
        )
        expected[f"{vp}.patch_embed.proj.bias"] = (VISION_HIDDEN,)
        expected[f"{vp}.pos_embed.weight"] = (VISION_POS_EMBEDS, VISION_HIDDEN)
        for b in range(VISION_DEPTH):
            bp = f"{vp}.blocks.{b}"
            expected[f"{bp}.norm1.weight"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm1.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.attn.qkv.weight"] = (3 * VISION_HIDDEN, VISION_HIDDEN)
            expected[f"{bp}.attn.qkv.bias"] = (3 * VISION_HIDDEN,)
            expected[f"{bp}.attn.proj.weight"] = (VISION_HIDDEN, VISION_HIDDEN)
            expected[f"{bp}.attn.proj.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm2.weight"] = (VISION_HIDDEN,)
            expected[f"{bp}.norm2.bias"] = (VISION_HIDDEN,)
            expected[f"{bp}.mlp.linear_fc1.weight"] = (VISION_INTERMEDIATE, VISION_HIDDEN)
            expected[f"{bp}.mlp.linear_fc1.bias"] = (VISION_INTERMEDIATE,)
            expected[f"{bp}.mlp.linear_fc2.weight"] = (VISION_HIDDEN, VISION_INTERMEDIATE)
            expected[f"{bp}.mlp.linear_fc2.bias"] = (VISION_HIDDEN,)
        expected[f"{vp}.merger.norm.weight"] = (VISION_HIDDEN,)
        expected[f"{vp}.merger.norm.bias"] = (VISION_HIDDEN,)
        expected[f"{vp}.merger.linear_fc1.weight"] = (VISION_MERGER_DIM, VISION_MERGER_DIM)
        expected[f"{vp}.merger.linear_fc1.bias"] = (VISION_MERGER_DIM,)
        expected[f"{vp}.merger.linear_fc2.weight"] = (HIDDEN, VISION_MERGER_DIM)
        expected[f"{vp}.merger.linear_fc2.bias"] = (HIDDEN,)
    return expected


def resolve_vision_prefix(manifest) -> str:
    """Resolve the vision tensor prefix in a checkpoint (`model.visual` or `model.language_model.visual`)."""
    if f"{VISION_PREFIX}.pos_embed.weight" in manifest.tensors:
        return VISION_PREFIX
    alt = f"{TEXT_PREFIX}.visual"
    if f"{alt}.pos_embed.weight" in manifest.tensors:
        return alt
    return VISION_PREFIX


def verify_checkpoint_manifest(manifest, *, vision: bool = True) -> dict[str, int]:
    """Validate 100% safetensors key & shape coverage on CPU (0 missing, 0 unexpected)."""
    expected = expected_checkpoint_shapes(vision=vision)
    alt_vp = f"{TEXT_PREFIX}.visual."
    actual: dict[str, tuple[int, ...]] = {}
    for k, meta in manifest.tensors.items():
        if k.startswith("mtp."):
            continue
        if k == "lm_head.weight":
            if tuple(meta.shape) != (VOCABULARY, HIDDEN):
                raise ValueError(f"unexpected lm_head.weight shape {tuple(meta.shape)}")
            continue
        nk = f"{VISION_PREFIX}.{k[len(alt_vp):]}" if k.startswith(alt_vp) else k
        if not vision and nk.startswith(f"{VISION_PREFIX}."):
            continue
        actual[nk] = tuple(meta.shape)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    shape_mismatches = [
        (k, actual[k], expected[k])
        for k in sorted(set(expected) & set(actual))
        if actual[k] != expected[k]
    ]
    if missing or unexpected or shape_mismatches:
        parts = []
        if missing:
            parts.append(f"missing({len(missing)}): {missing[:5]}")
        if unexpected:
            parts.append(f"unexpected({len(unexpected)}): {unexpected[:5]}")
        if shape_mismatches:
            parts.append(f"shape_mismatch({len(shape_mismatches)}): {shape_mismatches[:5]}")
        raise ValueError("OvisOCR3 checkpoint tensor verification failed: " + "; ".join(parts))
    return {"total_keys": len(expected), "missing": 0, "unexpected": 0, "shape_mismatches": 0}


def _load_mixed(
    loader: DirectWeightLoader,
    requests: tuple[tuple[str, bool], ...],
) -> tuple[torch.Tensor, ...]:
    """Queue persistent and temporary tensors together and commit in one session flush."""
    loader._require_open()
    tensors = tuple(loader._queue_tensor(name, temporary=temporary) for name, temporary in requests)
    loader._session.flush()
    return tensors


@dataclass(frozen=True)
class StackedLLMWeights:
    """Zero-copy stacked persistent tensors consumed by the Persistent 24L SM120 Decode Megakernel.

    Supports both MXFP8 (`is_mxfp8=True`: uint8 E4M3 payloads + swizzled 128x4 scale_mma)
    and BF16 (`is_mxfp8=False`: BF16 weights, scale tensors are None).
    Every `GDNLayerWeights` / `FullAttnLayerWeights` holds zero-copy views into these tensors.
    """

    is_mxfp8: bool
    # Shared across all 24 layers [24, ...]
    norm1_all: torch.Tensor
    norm2_all: torch.Tensor
    w_gu_all: torch.Tensor
    s_gu_all: torch.Tensor | None
    w_down_all: torch.Tensor
    s_down_all: torch.Tensor | None
    # Stacked across 18 GDN layers [18, ...]
    w_gdn_qkvz_all: torch.Tensor
    s_gdn_qkvz_all: torch.Tensor | None
    w_gdn_ba_all: torch.Tensor  # [18, 32, 1024] BF16 (always lossless BF16!)
    gdn_conv_w_all: torch.Tensor  # [18, 6144, 4] BF16
    gdn_a_log_all: torch.Tensor  # [18, 16] FP32
    gdn_dt_bias_all: torch.Tensor  # [18, 16] FP32
    gdn_norm_w_all: torch.Tensor  # [18, 128] BF16
    w_gdn_out_all: torch.Tensor
    s_gdn_out_all: torch.Tensor | None
    # Stacked across 6 Full Attention layers [6, ...]
    w_full_qgkv_all: torch.Tensor
    s_full_qgkv_all: torch.Tensor | None
    w_full_o_all: torch.Tensor
    s_full_o_all: torch.Tensor | None
    full_q_norm_all: torch.Tensor  # [6, 256] BF16 (zero-centered)
    full_k_norm_all: torch.Tensor  # [6, 256] BF16 (zero-centered)


@weight_container((
    "input_norm",
    "post_attention_norm",
    "in_proj_qkvz",
    "in_proj_ba",
    "conv1d_weight",
    "a_log",
    "dt_bias",
    "gdn_norm",
    "out_proj",
    "mlp",
))
@dataclass(frozen=True)
class GDNLayerWeights:
    layer_idx: int
    gdn_idx: int
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    in_proj_qkvz: object
    in_proj_ba: torch.Tensor
    conv1d_weight: torch.Tensor  # [6144, 4] BF16
    a_log: torch.Tensor  # [16] FP32
    dt_bias: torch.Tensor  # [16] FP32
    gdn_norm: torch.Tensor  # [128] BF16
    out_proj: object
    mlp: MLPWeights


@weight_container((
    "input_norm",
    "post_attention_norm",
    "qgkv_proj",
    "q_norm",
    "k_norm",
    "o_proj",
    "mlp",
))
@dataclass(frozen=True)
class FullAttnLayerWeights:
    layer_idx: int
    full_idx: int
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    qgkv_proj: object
    q_norm: torch.Tensor  # [256] BF16
    k_norm: torch.Tensor  # [256] BF16
    o_proj: object
    mlp: MLPWeights


@weight_container((
    "norm1_weight",
    "norm1_bias",
    "qkv_weight",
    "qkv_bias",
    "proj_weight",
    "proj_bias",
    "norm2_weight",
    "norm2_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
))
@dataclass(frozen=True)
class VisionBlockWeights:
    norm1_weight: torch.Tensor
    norm1_bias: torch.Tensor
    qkv_weight: object
    qkv_bias: torch.Tensor
    proj_weight: object
    proj_bias: torch.Tensor
    norm2_weight: torch.Tensor
    norm2_bias: torch.Tensor
    fc1_weight: object
    fc1_bias: torch.Tensor
    fc2_weight: object
    fc2_bias: torch.Tensor


@weight_container((
    "patch_weight",
    "patch_bias",
    "pos_embed",
    "blocks",
    "merger_norm_weight",
    "merger_norm_bias",
    "merger_fc1_weight",
    "merger_fc1_bias",
    "merger_fc2_weight",
    "merger_fc2_bias",
))
@dataclass(frozen=True)
class VisionWeights:
    config: dict
    patch_weight: torch.Tensor  # [768, 1536] BF16
    patch_bias: torch.Tensor  # [768] BF16
    pos_embed: torch.Tensor  # [2304, 768] BF16
    blocks: tuple[VisionBlockWeights, ...]
    merger_norm_weight: torch.Tensor  # [768] BF16
    merger_norm_bias: torch.Tensor  # [768] BF16
    merger_fc1_weight: torch.Tensor  # [3072, 3072] BF16
    merger_fc1_bias: torch.Tensor  # [3072] BF16
    merger_fc2_weight: torch.Tensor  # [1024, 3072] BF16
    merger_fc2_bias: torch.Tensor  # [1024] BF16


@weight_container(("embedding", "layers", "norm", "head", "vision"))
@dataclass(frozen=True)
class ModelWeights:
    config: object
    shard: TensorParallelShard
    embedding: torch.Tensor
    layers: tuple[GDNLayerWeights | FullAttnLayerWeights, ...]
    norm: torch.Tensor
    head: object
    vision: VisionWeights | None
    allocated_bytes: int
    stacked_llm: StackedLLMWeights
    draft: object = None

    @classmethod
    def load(
        cls,
        manifest,
        config,
        device: torch.device,
        *,
        vision: bool = True,
        progress=None,
    ) -> ModelWeights:
        verify_checkpoint_manifest(manifest, vision=vision)
        before = torch.cuda.memory_allocated(device)
        shard = TensorParallelShard(0, 1)

        def maybe_quantize_vit(tensor: torch.Tensor, quantize: bool):
            if not quantize:
                return tensor
            q = quantize_bf16_linear_as_mxfp8(tensor)
            del tensor
            return q

        with DirectWeightLoader(
            manifest,
            device,
            prefixes=(f"{TEXT_PREFIX}.embed_tokens.", f"{TEXT_PREFIX}.norm.", f"{TEXT_PREFIX}.layers."),
            progress=progress,
            progress_label="Load OvisOCR3 LLM weights",
        ) as loader:
            embedding, norm = loader.load_tensors(
                (f"{TEXT_PREFIX}.embed_tokens.weight", f"{TEXT_PREFIX}.norm.weight")
            )
            if config.mxfp8_head:
                head = quantize_bf16_linear_as_mxfp8(embedding)
            else:
                # True weight tying (zero duplicate VRAM for 248,320 x 1024 = 508.6 MB!).
                head = embedding

            norm1_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            norm2_all = persistent_empty((NUM_LAYERS, HIDDEN), dtype=torch.bfloat16, device=device)
            w_gdn_ba_all = persistent_empty((NUM_GDN_LAYERS, GDN_BA_DIM, HIDDEN), dtype=torch.bfloat16, device=device)
            gdn_conv_w_all = persistent_empty(
                (NUM_GDN_LAYERS, GDN_CONV_DIM, GDN_CONV_KERNEL), dtype=torch.bfloat16, device=device
            )
            gdn_a_log_all = persistent_empty((NUM_GDN_LAYERS, GDN_V_HEADS), dtype=torch.float32, device=device)
            gdn_dt_bias_all = persistent_empty((NUM_GDN_LAYERS, GDN_V_HEADS), dtype=torch.float32, device=device)
            gdn_norm_w_all = persistent_empty((NUM_GDN_LAYERS, GDN_HEAD_DIM), dtype=torch.bfloat16, device=device)
            full_q_norm_all = persistent_empty((NUM_FULL_LAYERS, HEAD_DIM), dtype=torch.bfloat16, device=device)
            full_k_norm_all = persistent_empty((NUM_FULL_LAYERS, HEAD_DIM), dtype=torch.bfloat16, device=device)

            if config.online_mxfp8:
                def alloc_stacked_mxfp8(count: int, m: int, k: int):
                    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
                    return (
                        persistent_empty((count, *v_sh), dtype=torch.float8_e4m3fn, device=device),
                        persistent_empty((count, *sr_sh), dtype=torch.uint8, device=device),
                        persistent_empty((count, *sm_sh), dtype=torch.uint8, device=device),
                    )

                w_gu_all, sr_gu_all, sm_gu_all = alloc_stacked_mxfp8(NUM_LAYERS, 2 * INTERMEDIATE, HIDDEN)
                w_down_all, sr_down_all, sm_down_all = alloc_stacked_mxfp8(NUM_LAYERS, HIDDEN, INTERMEDIATE)
                w_gdn_qkvz_all, sr_gdn_qkvz_all, sm_gdn_qkvz_all = alloc_stacked_mxfp8(
                    NUM_GDN_LAYERS, GDN_QKVZ_DIM, HIDDEN
                )
                w_gdn_out_all, sr_gdn_out_all, sm_gdn_out_all = alloc_stacked_mxfp8(
                    NUM_GDN_LAYERS, HIDDEN, GDN_V_DIM
                )
                w_full_qgkv_all, sr_full_qgkv_all, sm_full_qgkv_all = alloc_stacked_mxfp8(
                    NUM_FULL_LAYERS, QGKV_DIM, HIDDEN
                )
                w_full_o_all, sr_full_o_all, sm_full_o_all = alloc_stacked_mxfp8(
                    NUM_FULL_LAYERS, HIDDEN, Q_DIM
                )

                def store_proj(mat: torch.Tensor, w_all, sr_all, sm_all, idx: int) -> MXFP8LinearWeight:
                    rows, cols = mat.shape
                    q = quantize_mxfp8_rows_torch(mat, retain_scale_rows=True)
                    w_all[idx].copy_(q.values)
                    sr_all[idx].copy_(q.scale_rows)
                    sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
                    del q
                    view = mxfp8.dense_rows_from_bases(w_all[idx], sr_all[idx], sm_all[idx])
                    return MXFP8LinearWeight(view, cols, cols, rows)
            else:
                w_gu_all = persistent_empty((NUM_LAYERS, 2 * INTERMEDIATE, HIDDEN), dtype=torch.bfloat16, device=device)
                w_down_all = persistent_empty((NUM_LAYERS, HIDDEN, INTERMEDIATE), dtype=torch.bfloat16, device=device)
                w_gdn_qkvz_all = persistent_empty(
                    (NUM_GDN_LAYERS, GDN_QKVZ_DIM, HIDDEN), dtype=torch.bfloat16, device=device
                )
                w_gdn_out_all = persistent_empty(
                    (NUM_GDN_LAYERS, HIDDEN, GDN_V_DIM), dtype=torch.bfloat16, device=device
                )
                w_full_qgkv_all = persistent_empty(
                    (NUM_FULL_LAYERS, QGKV_DIM, HIDDEN), dtype=torch.bfloat16, device=device
                )
                w_full_o_all = persistent_empty((NUM_FULL_LAYERS, HIDDEN, Q_DIM), dtype=torch.bfloat16, device=device)
                sr_gu_all = sm_gu_all = sr_down_all = sm_down_all = None
                sr_gdn_qkvz_all = sm_gdn_qkvz_all = sr_gdn_out_all = sm_gdn_out_all = None
                sr_full_qgkv_all = sm_full_qgkv_all = sr_full_o_all = sm_full_o_all = None

                def store_proj(mat: torch.Tensor, w_all, sr_all, sm_all, idx: int) -> torch.Tensor:
                    del sr_all, sm_all
                    w_all[idx].copy_(mat)
                    return w_all[idx]

            llm_layers: list[GDNLayerWeights | FullAttnLayerWeights] = []
            gdn_idx = 0
            full_idx = 0
            for i, kind in enumerate(LAYER_TYPES):
                p = f"{TEXT_PREFIX}.layers.{i}"
                common_names = (
                    f"{p}.input_layernorm.weight",
                    f"{p}.post_attention_layernorm.weight",
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                    f"{p}.mlp.down_proj.weight",
                )
                if kind == "linear_attention":
                    attn_names = (
                        f"{p}.linear_attn.in_proj_qkv.weight",
                        f"{p}.linear_attn.in_proj_z.weight",
                        f"{p}.linear_attn.in_proj_b.weight",
                        f"{p}.linear_attn.in_proj_a.weight",
                        f"{p}.linear_attn.conv1d.weight",
                        f"{p}.linear_attn.A_log",
                        f"{p}.linear_attn.dt_bias",
                        f"{p}.linear_attn.norm.weight",
                        f"{p}.linear_attn.out_proj.weight",
                    )
                else:
                    attn_names = (
                        f"{p}.self_attn.q_proj.weight",
                        f"{p}.self_attn.k_proj.weight",
                        f"{p}.self_attn.v_proj.weight",
                        f"{p}.self_attn.q_norm.weight",
                        f"{p}.self_attn.k_norm.weight",
                        f"{p}.self_attn.o_proj.weight",
                    )
                loaded = loader.load_tensors(common_names + attn_names, temporary=True)
                n1, n2, g_w, u_w, d_raw = loaded[:5]
                attn_tensors = loaded[5:]
                del loaded

                norm1_all[i].copy_(n1)
                norm2_all[i].copy_(n2)
                del n1, n2
                gu_w = store_proj(torch.cat((g_w, u_w), dim=0), w_gu_all, sr_gu_all, sm_gu_all, i)
                del g_w, u_w
                d_w = store_proj(d_raw, w_down_all, sr_down_all, sm_down_all, i)
                del d_raw
                mlp = MLPWeights(gu_w, d_w)

                if kind == "linear_attention":
                    qkv_w, z_w, b_w, a_w, conv_raw, a_log_raw, dt_raw, gn_raw, o_raw = attn_tensors
                    del attn_tensors

                    qkvz_w = store_proj(
                        torch.cat((qkv_w, z_w), dim=0),
                        w_gdn_qkvz_all,
                        sr_gdn_qkvz_all,
                        sm_gdn_qkvz_all,
                        gdn_idx,
                    )
                    del qkv_w, z_w

                    w_gdn_ba_all[gdn_idx].copy_(torch.cat((b_w, a_w), dim=0))
                    del b_w, a_w

                    gdn_conv_w_all[gdn_idx].copy_(conv_raw.squeeze(1))
                    del conv_raw

                    gdn_a_log_all[gdn_idx].copy_(a_log_raw.float())
                    del a_log_raw

                    gdn_dt_bias_all[gdn_idx].copy_(dt_raw.float())
                    del dt_raw

                    gdn_norm_w_all[gdn_idx].copy_(gn_raw)
                    del gn_raw

                    out_w = store_proj(o_raw, w_gdn_out_all, sr_gdn_out_all, sm_gdn_out_all, gdn_idx)
                    del o_raw

                    llm_layers.append(
                        GDNLayerWeights(
                            layer_idx=i,
                            gdn_idx=gdn_idx,
                            input_norm=norm1_all[i],
                            post_attention_norm=norm2_all[i],
                            in_proj_qkvz=qkvz_w,
                            in_proj_ba=w_gdn_ba_all[gdn_idx],
                            conv1d_weight=gdn_conv_w_all[gdn_idx],
                            a_log=gdn_a_log_all[gdn_idx],
                            dt_bias=gdn_dt_bias_all[gdn_idx],
                            gdn_norm=gdn_norm_w_all[gdn_idx],
                            out_proj=out_w,
                            mlp=mlp,
                        )
                    )
                    gdn_idx += 1
                else:
                    # De-interleave Q + output gate from q_proj [8 * 2 * 256, 1024] -> [Q (2048), G (2048), K (512), V (512)]
                    qg_raw, k_raw, v_raw, qn_raw, kn_raw, o_raw = attn_tensors
                    del attn_tensors

                    q_part, gate_part = qg_raw.view(Q_HEADS, 2, HEAD_DIM, HIDDEN).unbind(1)
                    qgkv_cat = torch.cat(
                        (q_part.reshape(Q_DIM, HIDDEN), gate_part.reshape(Q_DIM, HIDDEN), k_raw, v_raw),
                        dim=0,
                    )
                    del qg_raw, q_part, gate_part, k_raw, v_raw
                    qgkv_w = store_proj(
                        qgkv_cat, w_full_qgkv_all, sr_full_qgkv_all, sm_full_qgkv_all, full_idx
                    )
                    del qgkv_cat

                    full_q_norm_all[full_idx].copy_(qn_raw)
                    full_k_norm_all[full_idx].copy_(kn_raw)
                    del qn_raw, kn_raw

                    o_w = store_proj(o_raw, w_full_o_all, sr_full_o_all, sm_full_o_all, full_idx)
                    del o_raw

                    llm_layers.append(
                        FullAttnLayerWeights(
                            layer_idx=i,
                            full_idx=full_idx,
                            input_norm=norm1_all[i],
                            post_attention_norm=norm2_all[i],
                            qgkv_proj=qgkv_w,
                            q_norm=full_q_norm_all[full_idx],
                            k_norm=full_k_norm_all[full_idx],
                            o_proj=o_w,
                            mlp=mlp,
                        )
                    )
                    full_idx += 1

            stacked_llm = StackedLLMWeights(
                is_mxfp8=bool(config.online_mxfp8),
                norm1_all=norm1_all,
                norm2_all=norm2_all,
                w_gu_all=w_gu_all.view(torch.uint8) if config.online_mxfp8 else w_gu_all,
                s_gu_all=sm_gu_all,
                w_down_all=w_down_all.view(torch.uint8) if config.online_mxfp8 else w_down_all,
                s_down_all=sm_down_all,
                w_gdn_qkvz_all=w_gdn_qkvz_all.view(torch.uint8) if config.online_mxfp8 else w_gdn_qkvz_all,
                s_gdn_qkvz_all=sm_gdn_qkvz_all,
                w_gdn_ba_all=w_gdn_ba_all,
                gdn_conv_w_all=gdn_conv_w_all,
                gdn_a_log_all=gdn_a_log_all,
                gdn_dt_bias_all=gdn_dt_bias_all,
                gdn_norm_w_all=gdn_norm_w_all,
                w_gdn_out_all=w_gdn_out_all.view(torch.uint8) if config.online_mxfp8 else w_gdn_out_all,
                s_gdn_out_all=sm_gdn_out_all,
                w_full_qgkv_all=w_full_qgkv_all.view(torch.uint8) if config.online_mxfp8 else w_full_qgkv_all,
                s_full_qgkv_all=sm_full_qgkv_all,
                w_full_o_all=w_full_o_all.view(torch.uint8) if config.online_mxfp8 else w_full_o_all,
                s_full_o_all=sm_full_o_all,
                full_q_norm_all=full_q_norm_all,
                full_k_norm_all=full_k_norm_all,
            )

        vision_weights = None
        if vision:
            vp = resolve_vision_prefix(manifest)
            with DirectWeightLoader(
                manifest,
                device,
                prefixes=(f"{vp}.",),
                progress=progress,
                progress_label="Load OvisOCR3 vision weights",
            ) as loader:
                # Keep small patch_embed & 2x2 merger projections (~25 MB total) in lossless BF16.
                stem_merger_names = (
                    f"{vp}.patch_embed.proj.weight",
                    f"{vp}.patch_embed.proj.bias",
                    f"{vp}.pos_embed.weight",
                    f"{vp}.merger.norm.weight",
                    f"{vp}.merger.norm.bias",
                    f"{vp}.merger.linear_fc1.weight",
                    f"{vp}.merger.linear_fc1.bias",
                    f"{vp}.merger.linear_fc2.weight",
                    f"{vp}.merger.linear_fc2.bias",
                )
                block_suffixes = (
                    ("norm1.weight", False),
                    ("norm1.bias", False),
                    ("attn.qkv.weight", True),
                    ("attn.qkv.bias", False),
                    ("attn.proj.weight", True),
                    ("attn.proj.bias", False),
                    ("norm2.weight", False),
                    ("norm2.bias", False),
                    ("mlp.linear_fc1.weight", True),
                    ("mlp.linear_fc1.bias", False),
                    ("mlp.linear_fc2.weight", True),
                    ("mlp.linear_fc2.bias", False),
                )

                v_blocks: list[VisionBlockWeights] = []
                if not config.mxfp8_vision:
                    all_names = stem_merger_names + tuple(
                        f"{vp}.blocks.{b}.{suffix}"
                        for b in range(VISION_DEPTH)
                        for suffix, _ in block_suffixes
                    )
                    loaded = loader.load_tensors(all_names)
                    patch_raw, patch_b, pos_embed, m_nw, m_nb, m_fc1_w, m_fc1_b, m_fc2_w, m_fc2_b = loaded[:9]
                    patch_w = patch_raw.flatten(1).contiguous()
                    stride = len(block_suffixes)
                    for b in range(VISION_DEPTH):
                        (
                            n1_w,
                            n1_b,
                            qkv_w,
                            qkv_b,
                            proj_w,
                            proj_b,
                            n2_w,
                            n2_b,
                            fc1_w,
                            fc1_b,
                            fc2_w,
                            fc2_b,
                        ) = loaded[9 + b * stride : 9 + (b + 1) * stride]
                        v_blocks.append(
                            VisionBlockWeights(
                                norm1_weight=n1_w,
                                norm1_bias=n1_b,
                                qkv_weight=qkv_w,
                                qkv_bias=qkv_b,
                                proj_weight=proj_w,
                                proj_bias=proj_b,
                                norm2_weight=n2_w,
                                norm2_bias=n2_b,
                                fc1_weight=fc1_w,
                                fc1_bias=fc1_b,
                                fc2_weight=fc2_w,
                                fc2_bias=fc2_b,
                            )
                        )
                else:
                    patch_raw, patch_b, pos_embed, m_nw, m_nb, m_fc1_w, m_fc1_b, m_fc2_w, m_fc2_b = (
                        loader.load_tensors(stem_merger_names)
                    )
                    patch_w = patch_raw.flatten(1).contiguous()
                    for b in range(VISION_DEPTH):
                        bp = f"{vp}.blocks.{b}"
                        (
                            n1_w,
                            n1_b,
                            qkv_raw,
                            qkv_b,
                            proj_raw,
                            proj_b,
                            n2_w,
                            n2_b,
                            fc1_raw,
                            fc1_b,
                            fc2_raw,
                            fc2_b,
                        ) = _load_mixed(
                            loader,
                            tuple((f"{bp}.{suffix}", is_weight) for suffix, is_weight in block_suffixes),
                        )
                        qkv_w = maybe_quantize_vit(qkv_raw, True)
                        del qkv_raw
                        proj_w = maybe_quantize_vit(proj_raw, True)
                        del proj_raw
                        fc1_w = maybe_quantize_vit(fc1_raw, True)
                        del fc1_raw
                        fc2_w = maybe_quantize_vit(fc2_raw, True)
                        del fc2_raw
                        v_blocks.append(
                            VisionBlockWeights(
                                norm1_weight=n1_w,
                                norm1_bias=n1_b,
                                qkv_weight=qkv_w,
                                qkv_bias=qkv_b,
                                proj_weight=proj_w,
                                proj_bias=proj_b,
                                norm2_weight=n2_w,
                                norm2_bias=n2_b,
                                fc1_weight=fc1_w,
                                fc1_bias=fc1_b,
                                fc2_weight=fc2_w,
                                fc2_bias=fc2_b,
                            )
                        )

                vision_weights = VisionWeights(
                    config=config.vision,
                    patch_weight=patch_w,
                    patch_bias=patch_b,
                    pos_embed=pos_embed,
                    blocks=tuple(v_blocks),
                    merger_norm_weight=m_nw,
                    merger_norm_bias=m_nb,
                    merger_fc1_weight=m_fc1_w,
                    merger_fc1_bias=m_fc1_b,
                    merger_fc2_weight=m_fc2_w,
                    merger_fc2_bias=m_fc2_b,
                )

        allocated = max(0, torch.cuda.memory_allocated(device) - before)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            layers=tuple(llm_layers),
            norm=norm,
            head=head,
            vision=vision_weights,
            allocated_bytes=allocated,
            stacked_llm=stacked_llm,
        )
