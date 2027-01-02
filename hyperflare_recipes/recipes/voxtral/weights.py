# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched BF16 and online-MXFP8 checkpoint loading for Voxtral audio encoder, projector, and Llama GQA decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight

from .config import (
    AUDIO_ENCODER_HIDDEN,
    AUDIO_ENCODER_INTERMEDIATE,
    AUDIO_ENCODER_LAYERS,
    AUDIO_NUM_MEL_BINS,
    AUDIO_PROJECTOR_INPUT_DIM,
    AUDIO_SOURCE_POSITIONS,
    VoxtralConfig,
)


def _check_tensor(
    name: str,
    tensor: torch.Tensor,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> torch.Tensor:
    if tensor.dtype not in allowed_dtypes:
        expected = "/".join(str(d) for d in allowed_dtypes)
        raise ValueError(f"Voxtral parameter {name}: expected {expected}, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Voxtral parameter {name}: shape {tuple(tensor.shape)} != {expected_shape}")
    return tensor


def _quantize_mxfp8(weight: torch.Tensor):
    """Quantize a temporary BF16 CUDA weight into persistent MXFP8 storage with bounded transient peak."""
    rows, cols = weight.shape
    rows_per_chunk = 4096 if rows > 4096 and rows % 64 == 0 and cols % 128 == 0 else None
    return quantize_bf16_linear_as_mxfp8(weight, rows_per_chunk=rows_per_chunk)


@weight_container(
    (
        "self_attn_layer_norm_weight",
        "self_attn_layer_norm_bias",
        "q_proj_weight",
        "q_proj_bias",
        "k_proj_weight",
        "v_proj_weight",
        "v_proj_bias",
        "out_proj_weight",
        "out_proj_bias",
        "final_layer_norm_weight",
        "final_layer_norm_bias",
        "fc1_weight",
        "fc1_bias",
        "fc2_weight",
        "fc2_bias",
    )
)
@dataclass(frozen=True)
class AudioEncoderLayerWeights:
    self_attn_layer_norm_weight: torch.Tensor
    self_attn_layer_norm_bias: torch.Tensor
    q_proj_weight: torch.Tensor
    q_proj_bias: torch.Tensor
    k_proj_weight: torch.Tensor
    v_proj_weight: torch.Tensor
    v_proj_bias: torch.Tensor
    out_proj_weight: torch.Tensor
    out_proj_bias: torch.Tensor
    final_layer_norm_weight: torch.Tensor
    final_layer_norm_bias: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor


@weight_container(
    (
        "conv1_weight",
        "conv1_bias",
        "conv2_weight",
        "conv2_bias",
        "embed_positions",
        "layer_norm_weight",
        "layer_norm_bias",
        "layers",
        "projector_linear_1",
        "projector_linear_2",
    )
)
@dataclass(frozen=True)
class AudioEncoderWeights:
    """Resident Whisper audio encoder and 2-layer multimodal projector weights."""

    conv1_weight: torch.Tensor
    conv1_bias: torch.Tensor
    conv2_weight: torch.Tensor
    conv2_bias: torch.Tensor
    embed_positions: torch.Tensor
    layer_norm_weight: torch.Tensor
    layer_norm_bias: torch.Tensor
    layers: tuple[AudioEncoderLayerWeights, ...]
    projector_linear_1: torch.Tensor
    projector_linear_2: torch.Tensor

    @classmethod
    def load(cls, loader: DirectWeightLoader, config: VoxtralConfig) -> AudioEncoderWeights:
        h = AUDIO_ENCODER_HIDDEN
        inter = AUDIO_ENCODER_INTERMEDIATE
        th = config.hidden

        c1_w, c1_b, c2_w, c2_b, pos_w, ln_w, ln_b, p1_w, p2_w = loader.load_tensors(
            (
                "audio_tower.conv1.weight",
                "audio_tower.conv1.bias",
                "audio_tower.conv2.weight",
                "audio_tower.conv2.bias",
                "audio_tower.embed_positions.weight",
                "audio_tower.layer_norm.weight",
                "audio_tower.layer_norm.bias",
                "multi_modal_projector.linear_1.weight",
                "multi_modal_projector.linear_2.weight",
            )
        )
        _check_tensor("audio_tower.conv1.weight", c1_w, (h, AUDIO_NUM_MEL_BINS, 3))
        _check_tensor("audio_tower.conv1.bias", c1_b, (h,))
        _check_tensor("audio_tower.conv2.weight", c2_w, (h, h, 3))
        _check_tensor("audio_tower.conv2.bias", c2_b, (h,))
        _check_tensor(
            "audio_tower.embed_positions.weight",
            pos_w,
            (AUDIO_SOURCE_POSITIONS, h),
            allowed_dtypes=(torch.float32,),
        )
        _check_tensor("audio_tower.layer_norm.weight", ln_w, (h,))
        _check_tensor("audio_tower.layer_norm.bias", ln_b, (h,))
        _check_tensor("multi_modal_projector.linear_1.weight", p1_w, (th, AUDIO_PROJECTOR_INPUT_DIM))
        _check_tensor("multi_modal_projector.linear_2.weight", p2_w, (th, th))

        if not torch.isfinite(pos_w).all():
            raise ValueError("Voxtral audio_tower.embed_positions.weight contains non-finite values")

        layers: list[AudioEncoderLayerWeights] = []
        for idx in range(AUDIO_ENCODER_LAYERS):
            p = f"audio_tower.layers.{idx}"
            names = (
                f"{p}.self_attn_layer_norm.weight",
                f"{p}.self_attn_layer_norm.bias",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.q_proj.bias",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.v_proj.bias",
                f"{p}.self_attn.out_proj.weight",
                f"{p}.self_attn.out_proj.bias",
                f"{p}.final_layer_norm.weight",
                f"{p}.final_layer_norm.bias",
                f"{p}.fc1.weight",
                f"{p}.fc1.bias",
                f"{p}.fc2.weight",
                f"{p}.fc2.bias",
            )
            shapes = (
                (h,),
                (h,),
                (h, h),
                (h,),
                (h, h),
                (h, h),
                (h,),
                (h, h),
                (h,),
                (h,),
                (h,),
                (inter, h),
                (inter,),
                (h, inter),
                (h,),
            )
            loaded = loader.load_tensors(names)
            for name, tensor, expected in zip(names, loaded, shapes, strict=True):
                _check_tensor(name, tensor, expected)
            layers.append(AudioEncoderLayerWeights(*loaded))

        return cls(
            conv1_weight=c1_w,
            conv1_bias=c1_b,
            conv2_weight=c2_w,
            conv2_bias=c2_b,
            embed_positions=pos_w,
            layer_norm_weight=ln_w,
            layer_norm_bias=ln_b,
            layers=tuple(layers),
            projector_linear_1=p1_w,
            projector_linear_2=p2_w,
        )


@weight_container(("input_norm", "qkv", "output", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class DecoderLayerWeights:
    input_norm: torch.Tensor
    qkv: Weight | torch.Tensor
    output: Weight | torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(("embedding", "layers", "norm", "head", "audio"))
@dataclass(frozen=True)
class ModelWeights:
    config: VoxtralConfig
    shard: TensorParallelShard
    embedding: torch.Tensor
    layers: tuple[DecoderLayerWeights, ...]
    norm: torch.Tensor
    head: torch.Tensor
    audio: AudioEncoderWeights
    allocated_bytes: int
    draft: object = None

    @classmethod
    def load(
        cls,
        manifest,
        device: torch.device,
        *,
        config: VoxtralConfig | None = None,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        online_mxfp8: bool = False,
        progress=None,
    ) -> ModelWeights:
        if type(online_mxfp8) is not bool:
            raise TypeError("online_mxfp8 must be a boolean")
        if config is None:
            config = VoxtralConfig.load(manifest.snapshot)
        config.validate_shard(shard)
        if online_mxfp8:
            config.validate_online_mxfp8_shard(shard)

        q0, q1 = config.q_head_range(shard)
        kv0, kv1 = config.kv_head_range(shard)
        i0, i1 = config.intermediate_range(shard)
        v0, v1, local_vocab = config.vocabulary_partition(shard)
        hd = config.head_dim
        h = config.hidden
        q_slice = (slice(q0 * hd, q1 * hd), slice(None))
        kv_slice = (slice(kv0 * hd, kv1 * hd), slice(None))
        o_slice = (slice(None), slice(q0 * hd, q1 * hd))
        inter_row_slice = (slice(i0, i1), slice(None))
        inter_col_slice = (slice(None), slice(i0, i1))
        head_slice = (slice(v0, v1), slice(None))

        local_q = (q1 - q0) * hd
        local_kv = (kv1 - kv0) * hd
        local_inter = i1 - i0

        before = allocated_tensor_bytes(device)
        with DirectWeightLoader(
            manifest,
            device,
            prefixes=("language_model.",),
            progress=progress,
            progress_label="Load Voxtral LLM weights",
        ) as loader:
            has_lm_head = "language_model.lm_head.weight" in manifest.tensors
            if not config.tie_word_embeddings and not has_lm_head:
                raise ValueError("Untied Voxtral checkpoint is missing language_model.lm_head.weight")
            if has_lm_head:
                embedding, norm, head = loader.load_tensors(
                    (
                        "language_model.model.embed_tokens.weight",
                        "language_model.model.norm.weight",
                        "language_model.lm_head.weight",
                    ),
                    extents=(None, None, head_slice),
                )
            else:
                embedding, norm = loader.load_tensors(
                    (
                        "language_model.model.embed_tokens.weight",
                        "language_model.model.norm.weight",
                    )
                )
                head = persistent_copy(embedding[v0:v1]) if shard.world_size > 1 else embedding

            _check_tensor("language_model.model.embed_tokens.weight", embedding, (config.vocabulary, h))
            _check_tensor("language_model.model.norm.weight", norm, (h,))
            _check_tensor("language_model.lm_head.weight", head, (local_vocab, h))

            layers: list[DecoderLayerWeights] = []
            for idx in range(config.num_layers):
                p = f"language_model.model.layers.{idx}"
                if online_mxfp8:
                    in_norm, post_norm = loader.load_tensors(
                        (
                            f"{p}.input_layernorm.weight",
                            f"{p}.post_attention_layernorm.weight",
                        ),
                        temporary=False,
                    )
                    _check_tensor(f"{p}.input_layernorm.weight", in_norm, (h,))
                    _check_tensor(f"{p}.post_attention_layernorm.weight", post_norm, (h,))

                    q_w, k_w, v_w, o_bf16 = loader.load_tensors(
                        (
                            f"{p}.self_attn.q_proj.weight",
                            f"{p}.self_attn.k_proj.weight",
                            f"{p}.self_attn.v_proj.weight",
                            f"{p}.self_attn.o_proj.weight",
                        ),
                        extents=(q_slice, kv_slice, kv_slice, o_slice),
                        temporary=True,
                    )
                    _check_tensor(f"{p}.self_attn.q_proj.weight", q_w, (local_q, h))
                    _check_tensor(f"{p}.self_attn.k_proj.weight", k_w, (local_kv, h))
                    _check_tensor(f"{p}.self_attn.v_proj.weight", v_w, (local_kv, h))
                    _check_tensor(f"{p}.self_attn.o_proj.weight", o_bf16, (h, local_q))

                    qkv_bf16 = torch.cat((q_w, k_w, v_w))
                    del q_w, k_w, v_w
                    qkv_w = _quantize_mxfp8(qkv_bf16)
                    del qkv_bf16
                    o_w = _quantize_mxfp8(o_bf16)
                    del o_bf16

                    g_w, u_w = loader.load_tensors(
                        (
                            f"{p}.mlp.gate_proj.weight",
                            f"{p}.mlp.up_proj.weight",
                        ),
                        extents=(inter_row_slice, inter_row_slice),
                        temporary=True,
                    )
                    _check_tensor(f"{p}.mlp.gate_proj.weight", g_w, (local_inter, h))
                    _check_tensor(f"{p}.mlp.up_proj.weight", u_w, (local_inter, h))

                    gu_bf16 = torch.cat((g_w, u_w))
                    del g_w, u_w
                    gu_w = _quantize_mxfp8(gu_bf16)
                    del gu_bf16

                    (d_bf16,) = loader.load_tensors(
                        (f"{p}.mlp.down_proj.weight",),
                        extents=(inter_col_slice,),
                        temporary=True,
                    )
                    _check_tensor(f"{p}.mlp.down_proj.weight", d_bf16, (h, local_inter))
                    d_w = _quantize_mxfp8(d_bf16)
                    del d_bf16
                else:
                    in_norm, post_norm, o_w, d_w = loader.load_tensors(
                        (
                            f"{p}.input_layernorm.weight",
                            f"{p}.post_attention_layernorm.weight",
                            f"{p}.self_attn.o_proj.weight",
                            f"{p}.mlp.down_proj.weight",
                        ),
                        extents=(None, None, o_slice, inter_col_slice),
                        temporary=False,
                    )
                    q_w, k_w, v_w, g_w, u_w = loader.load_tensors(
                        (
                            f"{p}.self_attn.q_proj.weight",
                            f"{p}.self_attn.k_proj.weight",
                            f"{p}.self_attn.v_proj.weight",
                            f"{p}.mlp.gate_proj.weight",
                            f"{p}.mlp.up_proj.weight",
                        ),
                        extents=(q_slice, kv_slice, kv_slice, inter_row_slice, inter_row_slice),
                        temporary=True,
                    )
                    _check_tensor(f"{p}.input_layernorm.weight", in_norm, (h,))
                    _check_tensor(f"{p}.post_attention_layernorm.weight", post_norm, (h,))
                    _check_tensor(f"{p}.self_attn.q_proj.weight", q_w, (local_q, h))
                    _check_tensor(f"{p}.self_attn.k_proj.weight", k_w, (local_kv, h))
                    _check_tensor(f"{p}.self_attn.v_proj.weight", v_w, (local_kv, h))
                    _check_tensor(f"{p}.self_attn.o_proj.weight", o_w, (h, local_q))
                    _check_tensor(f"{p}.mlp.gate_proj.weight", g_w, (local_inter, h))
                    _check_tensor(f"{p}.mlp.up_proj.weight", u_w, (local_inter, h))
                    _check_tensor(f"{p}.mlp.down_proj.weight", d_w, (h, local_inter))

                    qkv_w = persistent_cat((q_w, k_w, v_w))
                    del q_w, k_w, v_w
                    gu_w = persistent_cat((g_w, u_w))
                    del g_w, u_w

                layers.append(
                    DecoderLayerWeights(
                        input_norm=in_norm,
                        qkv=qkv_w,
                        output=o_w,
                        post_attention_norm=post_norm,
                        mlp=MLPWeights(gu_w, d_w),
                    )
                )

        with DirectWeightLoader(
            manifest,
            device,
            prefixes=("audio_tower.", "multi_modal_projector."),
            progress=progress,
            progress_label="Load Voxtral audio weights",
        ) as audio_loader:
            audio = AudioEncoderWeights.load(audio_loader, config)

        allocated = max(0, allocated_tensor_bytes(device) - before)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            layers=tuple(layers),
            norm=norm,
            head=head,
            audio=audio,
            allocated_bytes=allocated,
        )
