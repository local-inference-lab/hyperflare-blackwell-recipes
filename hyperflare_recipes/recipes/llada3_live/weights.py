# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming safetensors loader and online b12x MXFP8 quantization for LLaDA3.0-Live Thinker."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors import safe_open

from hyperflare_recipes.components.moe import record_routed_expert_tensors
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.progress import phase

from .config import LLaDA3LiveConfig, resolve_thinker_dir
from .kda import KDALayerWeights
from .mla import MLALayerWeights
from .moe import BF16RoutedExpertsWeights, DenseMLPWeights, MoELayerWeights


def _persist_mxfp8_expert_views(
    prepared: object,
    *,
    already_persistent_ptrs: set[int],
) -> object:
    """Move b12x swizzled blockscale and alpha tensors out of ``CoreStorage.transient()`` into persistent storage."""
    moved: dict[tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def pmove(t: torch.Tensor) -> torch.Tensor:
        if not t.is_cuda:
            return t
        sptr = t.untyped_storage().data_ptr()
        if sptr in already_persistent_ptrs:
            record_numeric_tensor(t)
            return t
        key = (sptr, t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype)
        out = moved.get(key)
        if out is None:
            out = persistent_empty(tuple(t.shape), t.dtype, t.device)
            out.copy_(t)
            record_numeric_tensor(out)
            moved[key] = out
        return out

    def rewrite_obj(obj: object) -> object:
        if obj is None or isinstance(obj, (int, float, str, bool)):
            return obj
        if isinstance(obj, torch.Tensor):
            return pmove(obj)
        if isinstance(obj, tuple):
            items = tuple(rewrite_obj(x) for x in obj)
            return items if any(a is not b for a, b in zip(items, obj)) else obj
        if hasattr(obj, "__dataclass_fields__"):
            updates = {}
            for fname in obj.__dataclass_fields__:  # type: ignore[attr-defined]
                old_v = getattr(obj, fname)
                new_v = rewrite_obj(old_v)
                if new_v is not old_v:
                    updates[fname] = new_v
            return replace(obj, **updates) if updates else obj  # type: ignore[arg-type]
        return obj

    return rewrite_obj(prepared)


@weight_container(
    (
        "self_attn_layer_norm_weight",
        "self_attn_layer_norm_bias",
        "q_proj_weight",
        "q_proj_bias",
        "k_proj_weight",
        "k_proj_bias",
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
    """Weights for one bidirectional Transformer layer in ``LLaDA3LiveAudioEncoder``."""

    self_attn_layer_norm_weight: torch.Tensor
    self_attn_layer_norm_bias: torch.Tensor
    q_proj_weight: object
    q_proj_bias: torch.Tensor
    k_proj_weight: object
    k_proj_bias: torch.Tensor
    v_proj_weight: object
    v_proj_bias: torch.Tensor
    out_proj_weight: object
    out_proj_bias: torch.Tensor
    final_layer_norm_weight: torch.Tensor
    final_layer_norm_bias: torch.Tensor
    fc1_weight: object
    fc1_bias: torch.Tensor
    fc2_weight: object
    fc2_bias: torch.Tensor


@weight_container(
    (
        "conv1_weight",
        "conv1_bias",
        "conv2_weight",
        "conv2_bias",
        "conv3_weight",
        "conv3_bias",
        "conv_out_weight",
        "layers",
        "layer_norm_weight",
        "layer_norm_bias",
        "projector_0_weight",
        "projector_0_bias",
        "projector_2_weight",
        "projector_2_bias",
    )
)
@dataclass(frozen=True)
class AudioEncoderWeights:
    """Complete weights for ``LLaDA3LiveAudioEncoder`` and ``LLaDA3LiveMultiModalProjector``."""

    conv1_weight: torch.Tensor
    conv1_bias: torch.Tensor
    conv2_weight: torch.Tensor
    conv2_bias: torch.Tensor
    conv3_weight: torch.Tensor
    conv3_bias: torch.Tensor
    conv_out_weight: object
    layers: tuple[AudioEncoderLayerWeights, ...]
    layer_norm_weight: torch.Tensor
    layer_norm_bias: torch.Tensor
    projector_0_weight: object
    projector_0_bias: torch.Tensor
    projector_2_weight: object
    projector_2_bias: torch.Tensor


@weight_container(("input_layernorm", "attention", "post_attention_layernorm", "mlp"))
@dataclass(frozen=True)
class LLaDA3LiveLayerWeights:
    """Weights for one LLaDA3.0-Live hybrid language layer."""

    kind: str  # "kda" or "mla"
    input_layernorm: torch.Tensor
    attention: KDALayerWeights | MLALayerWeights
    post_attention_layernorm: torch.Tensor
    mlp: DenseMLPWeights | MoELayerWeights


@weight_container(("embedding", "layers", "norm", "head", "audio"))
@dataclass(frozen=True)
class LLaDA3LiveWeights:
    """Complete device weights for LLaDA3.0-Live Thinker (Audio Tower + 24L Hybrid Backbone)."""

    config: LLaDA3LiveConfig
    embedding: torch.Tensor
    layers: tuple[LLaDA3LiveLayerWeights, ...]
    norm: torch.Tensor
    head: object
    audio: AudioEncoderWeights
    quantization: str
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        quantization: str = "bf16",
        progress=None,
    ) -> LLaDA3LiveWeights:
        if quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"Unsupported LLaDA3.0-Live quantization {quantization!r}; expected 'bf16' or 'mxfp8'")
        thinker_dir = resolve_thinker_dir(snapshot)
        config = LLaDA3LiveConfig.load(thinker_dir)
        st_path = thinker_dir / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing Thinker safetensors file at {st_path}")

        use_mxfp8 = quantization == "mxfp8"
        if use_mxfp8 and config.num_experts > 0:
            if (
                (config.num_experts & (config.num_experts - 1)) != 0
                or config.hidden_size % 128 != 0
                or config.moe_intermediate_size % 128 != 0
            ):
                raise ValueError(
                    "LLaDA3.0-Live --quantization mxfp8 requires power-of-two num_experts "
                    "and 128-aligned hidden_size and moe_intermediate_size; got "
                    f"num_experts={config.num_experts}, hidden_size={config.hidden_size}, "
                    f"moe_intermediate_size={config.moe_intermediate_size}"
                )
        before = allocated_tensor_bytes(device)

        with phase(progress, f"Load LLaDA3.0-Live Thinker weights ({quantization.upper()})"):
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                root_prefix = "thinker." if any(k.startswith("thinker.") for k in keys) else ""

                def get_cpu(rel_name: str) -> torch.Tensor:
                    full = f"{root_prefix}{rel_name}"
                    if full not in keys:
                        raise KeyError(f"Missing expected Thinker weight tensor {full!r} in {st_path}")
                    return f.get_tensor(full)

                def to_persistent(cpu_tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
                    dst = persistent_empty(tuple(cpu_tensor.shape), dtype, device)
                    dst.copy_(cpu_tensor.to(dtype=dtype))
                    record_numeric_tensor(dst)
                    return dst

                def load_1d_or_conv(rel_name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
                    return to_persistent(get_cpu(rel_name), dtype)

                def convert_2d(cpu_tensor: torch.Tensor, *, allow_mxfp8: bool = True) -> object:
                    if use_mxfp8 and allow_mxfp8 and cpu_tensor.ndim == 2 and cpu_tensor.shape[1] % 32 == 0:
                        tmp = cpu_tensor.to(device=device, dtype=torch.bfloat16).contiguous()
                        packed = quantize_bf16_linear_as_mxfp8(
                            tmp,
                            retain_scale_rows=False,
                            allocate=persistent_empty,
                        )
                        del tmp
                        return packed
                    return to_persistent(cpu_tensor, torch.bfloat16)

                def load_linear(rel_name: str, *, allow_mxfp8: bool = True) -> object:
                    return convert_2d(get_cpu(rel_name), allow_mxfp8=allow_mxfp8)

                def load_cat_linear(rel_names: tuple[str, ...], *, allow_mxfp8: bool = True) -> object:
                    combined = torch.cat([get_cpu(n).to(torch.bfloat16) for n in rel_names], dim=0)
                    out = convert_2d(combined, allow_mxfp8=allow_mxfp8)
                    del combined
                    return out

                # 1. Audio encoder + multimodal projector
                ac = config.audio
                audio_layers: list[AudioEncoderLayerWeights] = []
                for a_idx in range(ac.encoder_layers):
                    ap = f"audio_encoder.layers.{a_idx}"
                    audio_layers.append(
                        AudioEncoderLayerWeights(
                            self_attn_layer_norm_weight=load_1d_or_conv(f"{ap}.self_attn_layer_norm.weight"),
                            self_attn_layer_norm_bias=load_1d_or_conv(f"{ap}.self_attn_layer_norm.bias"),
                            q_proj_weight=load_linear(f"{ap}.self_attn.q_proj.weight"),
                            q_proj_bias=load_1d_or_conv(f"{ap}.self_attn.q_proj.bias"),
                            k_proj_weight=load_linear(f"{ap}.self_attn.k_proj.weight"),
                            k_proj_bias=load_1d_or_conv(f"{ap}.self_attn.k_proj.bias"),
                            v_proj_weight=load_linear(f"{ap}.self_attn.v_proj.weight"),
                            v_proj_bias=load_1d_or_conv(f"{ap}.self_attn.v_proj.bias"),
                            out_proj_weight=load_linear(f"{ap}.self_attn.out_proj.weight"),
                            out_proj_bias=load_1d_or_conv(f"{ap}.self_attn.out_proj.bias"),
                            final_layer_norm_weight=load_1d_or_conv(f"{ap}.final_layer_norm.weight"),
                            final_layer_norm_bias=load_1d_or_conv(f"{ap}.final_layer_norm.bias"),
                            fc1_weight=load_linear(f"{ap}.fc1.weight"),
                            fc1_bias=load_1d_or_conv(f"{ap}.fc1.bias"),
                            fc2_weight=load_linear(f"{ap}.fc2.weight"),
                            fc2_bias=load_1d_or_conv(f"{ap}.fc2.bias"),
                        )
                    )
                audio_weights = AudioEncoderWeights(
                    conv1_weight=load_1d_or_conv("audio_encoder.conv1.weight"),
                    conv1_bias=load_1d_or_conv("audio_encoder.conv1.bias"),
                    conv2_weight=load_1d_or_conv("audio_encoder.conv2.weight"),
                    conv2_bias=load_1d_or_conv("audio_encoder.conv2.bias"),
                    conv3_weight=load_1d_or_conv("audio_encoder.conv3.weight"),
                    conv3_bias=load_1d_or_conv("audio_encoder.conv3.bias"),
                    conv_out_weight=load_linear("audio_encoder.conv_out.weight"),
                    layers=tuple(audio_layers),
                    layer_norm_weight=load_1d_or_conv("audio_encoder.layer_norm.weight"),
                    layer_norm_bias=load_1d_or_conv("audio_encoder.layer_norm.bias"),
                    projector_0_weight=load_linear("multi_modal_projector.projector.0.weight"),
                    projector_0_bias=load_1d_or_conv("multi_modal_projector.projector.0.bias"),
                    projector_2_weight=load_linear("multi_modal_projector.projector.2.weight"),
                    projector_2_bias=load_1d_or_conv("multi_modal_projector.projector.2.bias"),
                )

                # 2. Language backbone embeddings, 24 hybrid layers, final norm, and untied lm_head
                embedding = load_1d_or_conv("language_model.model.word_embeddings.weight", torch.bfloat16)
                norm = load_1d_or_conv("language_model.model.norm.weight", torch.bfloat16)
                if config.tie_word_embeddings and f"{root_prefix}language_model.lm_head.weight" not in keys:
                    head: object = embedding
                else:
                    head = load_linear("language_model.lm_head.weight")

                heads = config.num_attention_heads
                hidden = config.hidden_size
                moe_inter = config.moe_intermediate_size
                num_experts = config.num_experts
                if use_mxfp8 and num_experts > 0:
                    if (
                        (num_experts & (num_experts - 1)) != 0
                        or hidden % 128 != 0
                        or moe_inter % 128 != 0
                    ):
                        raise ValueError(
                            "LLaDA3.0-Live --quantization mxfp8 requires power-of-two num_experts "
                            "and 128-aligned hidden_size and moe_intermediate_size; got "
                            f"num_experts={num_experts}, hidden_size={hidden}, moe_intermediate_size={moe_inter}"
                        )
                mxfp8_experts_supported = use_mxfp8 and num_experts > 0

                layers: list[LLaDA3LiveLayerWeights] = []
                for idx, kind in enumerate(config.layer_types):
                    lp = f"language_model.model.layers.{idx}"
                    in_norm = load_1d_or_conv(f"{lp}.input_layernorm.weight")
                    post_norm = load_1d_or_conv(f"{lp}.post_attention_layernorm.weight")

                    if kind == "kda":
                        ap = f"{lp}.attention"
                        qkv_proj = load_cat_linear(
                            (f"{ap}.q_proj.weight", f"{ap}.k_proj.weight", f"{ap}.v_proj.weight")
                        )
                        conv_cpu = torch.cat(
                            [
                                get_cpu(f"{ap}.q_conv1d.weight")[:, 0, :],
                                get_cpu(f"{ap}.k_conv1d.weight")[:, 0, :],
                                get_cpu(f"{ap}.v_conv1d.weight")[:, 0, :],
                            ],
                            dim=0,
                        )
                        attn: KDALayerWeights | MLALayerWeights = KDALayerWeights(
                            qkv_proj=qkv_proj,
                            f_proj=load_linear(f"{ap}.f_proj.weight"),
                            g_proj=load_linear(f"{ap}.g_proj.weight"),
                            b_proj=load_1d_or_conv(f"{ap}.b_proj.weight", torch.bfloat16),
                            o_proj=load_linear(f"{ap}.o_proj.weight"),
                            convolution=to_persistent(conv_cpu, torch.bfloat16),
                            A_log=load_1d_or_conv(f"{ap}.A_log", torch.float32),
                            dt_bias=load_1d_or_conv(f"{ap}.dt_bias", torch.float32),
                            o_norm=load_1d_or_conv(f"{ap}.o_norm.weight", torch.bfloat16),
                        )
                        del conv_cpu
                    else:
                        ap = f"{lp}.attention"
                        kv_b_cpu = get_cpu(f"{ap}.kv_b_proj.weight").view(
                            heads,
                            config.qk_nope_head_dim + config.v_head_dim,
                            config.kv_lora_rank,
                        )
                        w_kc = to_persistent(
                            kv_b_cpu[:, : config.qk_nope_head_dim, :].contiguous(),
                            torch.bfloat16,
                        )
                        w_vc = to_persistent(
                            kv_b_cpu[:, config.qk_nope_head_dim :, :].transpose(1, 2).contiguous(),
                            torch.bfloat16,
                        )
                        del kv_b_cpu
                        attn = MLALayerWeights(
                            q_a_proj=load_linear(f"{ap}.q_a_proj.weight"),
                            q_a_layernorm=load_1d_or_conv(f"{ap}.q_a_layernorm.weight"),
                            q_b_proj=load_linear(f"{ap}.q_b_proj.weight"),
                            kv_a_proj=load_linear(f"{ap}.kv_a_proj_with_mqa.weight"),
                            kv_a_layernorm=load_1d_or_conv(f"{ap}.kv_a_layernorm.weight"),
                            w_kc=w_kc,
                            w_vc=w_vc,
                            g_proj=load_1d_or_conv(f"{ap}.g_proj.weight", torch.bfloat16),
                            dense=load_linear(f"{ap}.dense.weight"),
                        )

                    if not config.is_moe_layer(idx):
                        mp = f"{lp}.mlp"
                        mlp: DenseMLPWeights | MoELayerWeights = DenseMLPWeights(
                            gate_up_proj=load_cat_linear((f"{mp}.gate_proj.weight", f"{mp}.up_proj.weight")),
                            down_proj=load_linear(f"{mp}.down_proj.weight"),
                        )
                    else:
                        mp = f"{lp}.mlp"
                        router_w = load_1d_or_conv(f"{mp}.gate.weight", torch.float32)
                        bias_key = f"{root_prefix}{mp}.gate.expert_bias"
                        expert_bias = (
                            load_1d_or_conv(f"{mp}.gate.expert_bias", torch.float32)
                            if bias_key in keys
                            else None
                        )
                        shared = DenseMLPWeights(
                            gate_up_proj=load_cat_linear(
                                (f"{mp}.shared_experts.gate_proj.weight", f"{mp}.shared_experts.up_proj.weight")
                            ),
                            down_proj=load_linear(f"{mp}.shared_experts.down_proj.weight"),
                        )
                        if mxfp8_experts_supported:
                            from b12x.moe import fused_moe as b12x_moe
                            from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

                            plan = b12x_moe.plan_weights(
                                source=b12x_moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
                                activation=b12x_moe.ActivationSpec(
                                    mode="a8",
                                    nonlinearity="silu",
                                    io_dtype=torch.bfloat16,
                                ),
                                geometry=b12x_moe.MoEGeometry(
                                    num_experts=num_experts,
                                    hidden_size=hidden,
                                    intermediate_size=moe_inter,
                                ),
                            )
                            w13 = persistent_empty(
                                (num_experts, 2 * moe_inter, hidden),
                                dtype=torch.float8_e4m3fn,
                                device=device,
                            )
                            w2 = persistent_empty(
                                (num_experts, hidden, moe_inter),
                                dtype=torch.float8_e4m3fn,
                                device=device,
                            )
                            s13 = torch.empty(
                                (num_experts, 2 * moe_inter, hidden // 32),
                                dtype=torch.uint8,
                                device=device,
                            )
                            s2 = torch.empty(
                                (num_experts, hidden, moe_inter // 32),
                                dtype=torch.uint8,
                                device=device,
                            )
                            ug_stage = torch.empty((2 * moe_inter, hidden), dtype=torch.bfloat16, device=device)
                            dn_stage = torch.empty((hidden, moe_inter), dtype=torch.bfloat16, device=device)
                            for e_idx in range(num_experts):
                                ep = f"{mp}.experts.{e_idx}"
                                ug_stage[:moe_inter].copy_(get_cpu(f"{ep}.up_proj.weight").to(torch.bfloat16))
                                ug_stage[moe_inter:].copy_(get_cpu(f"{ep}.gate_proj.weight").to(torch.bfloat16))
                                q13 = quantize_mxfp8_rows_torch(ug_stage, retain_scale_rows=True)
                                w13[e_idx].copy_(q13.values)
                                s13[e_idx].copy_(q13.scale_rows.view(torch.uint8).reshape(2 * moe_inter, -1))
                                dn_stage.copy_(get_cpu(f"{ep}.down_proj.weight").to(torch.bfloat16))
                                q2 = quantize_mxfp8_rows_torch(dn_stage, retain_scale_rows=True)
                                w2[e_idx].copy_(q2.values)
                                s2[e_idx].copy_(q2.scale_rows.view(torch.uint8).reshape(hidden, -1))
                            del ug_stage, dn_stage
                            ones = persistent_copy(torch.ones(num_experts, dtype=torch.float32, device=device))
                            record_numeric_tensor(ones)
                            experts_obj: object = prepare_experts_weights(
                                plan=plan,
                                weights=b12x_moe.PackedWeights(
                                    w13=w13,
                                    w2=w2,
                                    w13_block_scales=s13,
                                    w2_block_scales=s2,
                                    w13_global_scales=ones,
                                    w2_global_scales=ones,
                                ),
                                allocate=persistent_empty,
                            )
                            experts_obj = _persist_mxfp8_expert_views(
                                experts_obj,
                                already_persistent_ptrs={
                                    w13.untyped_storage().data_ptr(),
                                    w2.untyped_storage().data_ptr(),
                                    ones.untyped_storage().data_ptr(),
                                },
                            )
                            record_routed_expert_tensors(experts_obj)
                            del s13, s2
                        else:
                            gu_bf16 = persistent_empty(
                                (num_experts, 2 * moe_inter, hidden),
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            dn_bf16 = persistent_empty(
                                (num_experts, hidden, moe_inter),
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            for e_idx in range(num_experts):
                                ep = f"{mp}.experts.{e_idx}"
                                gu_bf16[e_idx, :moe_inter].copy_(get_cpu(f"{ep}.gate_proj.weight").to(torch.bfloat16))
                                gu_bf16[e_idx, moe_inter:].copy_(get_cpu(f"{ep}.up_proj.weight").to(torch.bfloat16))
                                dn_bf16[e_idx].copy_(get_cpu(f"{ep}.down_proj.weight").to(torch.bfloat16))
                            record_numeric_tensor(gu_bf16)
                            record_numeric_tensor(dn_bf16)
                            experts_obj = BF16RoutedExpertsWeights(gate_up_proj=gu_bf16, down_proj=dn_bf16)

                        mlp = MoELayerWeights(
                            router_weight=router_w,
                            expert_bias=expert_bias,
                            experts=experts_obj,
                            shared_expert=shared,
                        )

                    layers.append(
                        LLaDA3LiveLayerWeights(
                            kind=kind,
                            input_layernorm=in_norm,
                            attention=attn,
                            post_attention_layernorm=post_norm,
                            mlp=mlp,
                        )
                    )

        return cls(
            config=config,
            embedding=embedding,
            layers=tuple(layers),
            norm=norm,
            head=head,
            audio=audio_weights,
            quantization=quantization,
            allocated_bytes=max(0, allocated_tensor_bytes(device) - before),
        )
