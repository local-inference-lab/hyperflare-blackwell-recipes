# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load MiniCPM-o 5.5 language-backbone weights with optional online MXFP8 dense conversion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .audio import AudioWeights
from .config import LM_HEAD_PREFIX, ModelConfig, TEXT_PREFIX, supports_audio_config, supports_vision_config
from .moe import BF16ExpertWeights, MiniCPMMoeWeights
from .vision import VisionWeights


def should_load_audio(config: ModelConfig, tensor_names, *, include_audio: bool = True) -> bool:
    """Return whether checkpoint preparation should load ``apm.*`` and ``audio_projection_layer.*``."""
    del tensor_names
    return bool(include_audio and supports_audio_config(config))


def should_load_vision(config: ModelConfig, tensor_names, *, include_vision: bool = True) -> bool:
    """Return whether checkpoint preparation should load ``vpm.*`` and ``resampler.*``."""
    del tensor_names
    return bool(include_vision and supports_vision_config(config))


class _MiniCPMOWeightLoader(DirectWeightLoader):
    """DirectWeightLoader bound to a parsed MiniCPM-o quantization map (empty for BF16)."""

    def __init__(self, manifest, device, *, prefixes, quantization, progress=None):
        self.quantization = quantization
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)


def _gdn_projection_groups(config: ModelConfig, loader: _MiniCPMOWeightLoader, *, online_mxfp8: bool = False):
    groups = {}
    packed_inputs = config.pack_gdn_inputs
    for index, kind in enumerate(config.layers):
        if kind != "linear_attention":
            continue
        prefix = f"layers.{index}.linear_attn.in_proj_"
        qkvz = tuple(f"{TEXT_PREFIX}.{prefix}{field}" for field in ("qkv", "z"))
        ba = tuple(f"{TEXT_PREFIX}.{prefix}{field}" for field in ("b", "a"))
        if packed_inputs:
            groups[prefix + "qkvzba"] = (*qkvz, *ba)
        else:
            groups[prefix + "ba"] = ba
            if (
                all(loader.linear_format(part) == "mxfp8" for part in qkvz)
                or (online_mxfp8 and all(loader.linear_format(part) == "bfloat16" for part in qkvz))
            ):
                groups[prefix + "qkvz"] = qkvz
    return groups


def _clear_meta_weight(module: torch.nn.Module) -> None:
    """Remove unmaterialized meta ``weight`` parameters replaced by packed or MXFP8 projections."""
    param = module._parameters.get("weight")
    if param is not None and param.is_meta:
        module._parameters.pop("weight", None)


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    tree: torch.nn.Module
    projections: dict[str, object]
    moe_layers: tuple[MiniCPMMoeWeights, ...]
    head: object
    allocated_bytes: int
    audio: AudioWeights | None = None
    vision: VisionWeights | None = None
    shard: TensorParallelShard = TensorParallelShard(0, 1)

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        progress=None,
        online_mxfp8: bool = False,
        expert_quantization: str | None = None,
        include_audio: bool = True,
        include_vision: bool = True,
        config: ModelConfig | None = None,
    ) -> ModelWeights:
        if expert_quantization not in (None, "nvfp4"):
            raise ValueError(f"unsupported MiniCPM-o expert_quantization: {expert_quantization!r}")
        from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel

        if config is None:
            config = ModelConfig.load(manifest.snapshot)
        tree = canonical_tree(Qwen3_5MoeTextModel, Qwen3_5MoeTextConfig.from_dict(config.text))
        projections: dict[str, object] = {}

        has_lm_head_tensors = any(name.startswith(LM_HEAD_PREFIX + ".") for name in manifest.tensors)
        has_lm_head = has_lm_head_tensors or LM_HEAD_PREFIX in config.quantization
        if has_lm_head and not has_lm_head_tensors:
            raise ValueError("checkpoint declares quantized llm.lm_head without llm.lm_head weights")
        if not config.tie_word_embeddings and not has_lm_head:
            raise ValueError("untied MiniCPM-o checkpoint is missing llm.lm_head weights")

        load_audio = should_load_audio(config, manifest.tensors, include_audio=include_audio)
        load_vision = should_load_vision(config, manifest.tensors, include_vision=include_vision)
        text_prefixes = (TEXT_PREFIX + ".", LM_HEAD_PREFIX + ".") if has_lm_head_tensors else (TEXT_PREFIX + ".",)
        prefixes = list(text_prefixes)
        if load_audio:
            prefixes.extend(("apm.", "audio_projection_layer."))
        if load_vision:
            prefixes.extend(("vpm.", "resampler."))
        prefixes_tuple = tuple(prefixes)
        before = allocated_tensor_bytes(device)
        moe_layers: list[MiniCPMMoeWeights] = []
        audio_weights: AudioWeights | None = None
        vision_weights: VisionWeights | None = None

        with _MiniCPMOWeightLoader(
            manifest,
            device,
            prefixes=prefixes_tuple,
            quantization=config.quantization,
            progress=progress,
        ) as loader:
            attention_groups = {
                f"layers.{index}.self_attn.": tuple(
                    f"{TEXT_PREFIX}.layers.{index}.self_attn.{field}" for field in ("k_proj", "v_proj")
                )
                for index, layer in enumerate(tree.layers)
                if online_mxfp8
                and layer.block_type == "full_attention"
                and all(
                    loader.linear_format(f"{TEXT_PREFIX}.layers.{index}.self_attn.{field}") == "bfloat16"
                    for field in ("k_proj", "v_proj")
                )
            }
            attention_groups = {
                prefix: (
                    (f"{TEXT_PREFIX}.{prefix}q_proj", *parts)
                    if loader.linear_format(f"{TEXT_PREFIX}.{prefix}q_proj") == "bfloat16"
                    else parts
                )
                for prefix, parts in attention_groups.items()
            }
            attention_names = {
                part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                for parts in attention_groups.values()
                for part in parts
            }
            gdn_groups = _gdn_projection_groups(config, loader, online_mxfp8=online_mxfp8)
            gdn_names = {
                part.removeprefix(TEXT_PREFIX + ".") + ".weight": part
                for parts in gdn_groups.values()
                for part in parts
            }

            for name, parameter in list(tree.named_parameters()):
                if ".mlp." in name:
                    continue
                if name in gdn_names:
                    part = gdn_names[name]
                    stored = manifest.tensors[part + ".weight"].shape
                    fmt = loader.linear_format(part)
                    logical = (
                        (stored[0], stored[1] * (2 if fmt in ("nvfp4", "mxfp4") else 1))
                        if len(stored) == 2
                        else None
                    )
                    if logical != tuple(parameter.shape):
                        raise ValueError(f"{part}: checkpoint projection shape differs from the model")
                    parent, _, _ = name.rpartition(".")
                    _clear_meta_weight(tree.get_submodule(parent))
                    continue
                if name in attention_names:
                    if tuple(manifest.tensors[f"{TEXT_PREFIX}.{name}"].shape) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    parent, _, _ = name.rpartition(".")
                    _clear_meta_weight(tree.get_submodule(parent))
                    continue
                prefix = f"{TEXT_PREFIX}.{name.removesuffix('.weight')}"
                if name.endswith(".weight") and prefix in config.quantization:
                    weight = loader.load_linear(prefix)
                    packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
                    if (packed.out_features, packed.in_features) != tuple(parameter.shape):
                        raise ValueError(f"{prefix}: checkpoint projection shape differs from the model")
                    projections[name.removesuffix(".weight")] = weight
                    parent, _, _ = name.rpartition(".")
                    _clear_meta_weight(tree.get_submodule(parent))
                    continue

                parent, _, field = name.rpartition(".")
                submodule = tree.get_submodule(parent) if parent else tree
                convert = (
                    online_mxfp8
                    and field == "weight"
                    and isinstance(submodule, torch.nn.Linear)
                    and manifest.tensors[f"{TEXT_PREFIX}.{name}"].dtype == "BF16"
                )
                tensor = loader.load_tensor(f"{TEXT_PREFIX}.{name}", temporary=convert)
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{name}: checkpoint parameter shape differs from the model")
                if field == "weight" and isinstance(submodule, torch.nn.Linear):
                    if convert and tensor.dtype == torch.bfloat16:
                        projections[parent] = quantize_bf16_linear_as_mxfp8(tensor)
                        _clear_meta_weight(submodule)
                        continue
                    projections[parent] = tensor
                setattr(submodule, field, torch.nn.Parameter(tensor, requires_grad=False))

            for prefix, parts in attention_groups.items():
                combined = loader.load_linear_group(parts, temporary=True)
                field = "kv_proj"
                if len(parts) == 3:
                    heads = config.text["num_attention_heads"]
                    dim = config.text["head_dim"]
                    query, gate = combined[: 2 * heads * dim].view(heads, 2, dim, config.hidden).unbind(1)
                    combined = torch.cat(
                        (
                            query.reshape(-1, config.hidden),
                            gate.reshape(-1, config.hidden),
                            combined[2 * heads * dim :],
                        )
                    )
                    del query, gate
                    field = "qgkv_proj"
                projections[prefix + field] = quantize_bf16_linear_as_mxfp8(combined)
                del combined

            for name, parts in gdn_groups.items():
                modules = [tree.get_submodule(part.removeprefix(TEXT_PREFIX + ".")) for part in parts]
                expected_rows = sum(module.out_features for module in modules)
                combined = loader.load_linear_group(
                    parts,
                    temporary=online_mxfp8 and loader.linear_format(parts[0]) == "bfloat16",
                )
                shape = (
                    tuple(combined.shape)
                    if isinstance(combined, torch.Tensor)
                    else (combined.out_features, combined.in_features)
                )
                if shape != (expected_rows, config.hidden):
                    raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                if isinstance(combined, torch.Tensor) and online_mxfp8:
                    combined = quantize_bf16_linear_as_mxfp8(combined)
                projections[name] = combined

            for index, layer in enumerate(tree.layers):
                mlp_prefix = f"{TEXT_PREFIX}.layers.{index}.mlp"
                router = loader.load_tensor(f"{mlp_prefix}.gate.weight")
                if tuple(router.shape) != (config.num_experts, config.hidden):
                    raise ValueError(f"{mlp_prefix}.gate.weight: shape differs from model")
                shared_gate = loader.load_tensor(f"{mlp_prefix}.shared_expert_gate.weight")
                if tuple(shared_gate.shape) != (1, config.hidden):
                    raise ValueError(f"{mlp_prefix}.shared_expert_gate.weight: shape differs from model")

                gu_parts = (
                    f"{mlp_prefix}.shared_expert.gate_proj",
                    f"{mlp_prefix}.shared_expert.up_proj",
                )
                convert_gu = online_mxfp8 and all(loader.linear_format(p) == "bfloat16" for p in gu_parts)
                shared_gu = loader.load_linear_group(gu_parts, temporary=convert_gu)
                gu_shape = (
                    tuple(shared_gu.shape)
                    if isinstance(shared_gu, torch.Tensor)
                    else (shared_gu.out_features, shared_gu.in_features)
                )
                if gu_shape != (2 * config.shared_intermediate, config.hidden):
                    raise ValueError(f"{mlp_prefix}.shared_expert.gate_up: shape differs from model")
                if convert_gu and isinstance(shared_gu, torch.Tensor):
                    shared_gu = quantize_bf16_linear_as_mxfp8(shared_gu)

                down_name = f"{mlp_prefix}.shared_expert.down_proj"
                convert_down = online_mxfp8 and loader.linear_format(down_name) == "bfloat16"
                if down_name in config.quantization:
                    shared_down = loader.load_linear(down_name)
                else:
                    shared_down = loader.load_tensor(f"{down_name}.weight", temporary=convert_down)
                down_shape = (
                    tuple(shared_down.shape)
                    if isinstance(shared_down, torch.Tensor)
                    else (shared_down.out_features, shared_down.in_features)
                )
                if down_shape != (config.hidden, config.shared_intermediate):
                    raise ValueError(f"{down_name}: shape differs from model")
                if convert_down and isinstance(shared_down, torch.Tensor):
                    shared_down = quantize_bf16_linear_as_mxfp8(shared_down)

                if expert_quantization == "nvfp4":
                    experts_payload: BF16ExpertWeights | object = loader.load_bf16_experts_as_nvfp4(
                        f"{mlp_prefix}.experts",
                        num_experts=config.num_experts,
                        hidden_size=config.hidden,
                        intermediate_size=config.moe_intermediate,
                    )
                else:
                    experts_gu = loader.load_tensor(f"{mlp_prefix}.experts.gate_up_proj")
                    if tuple(experts_gu.shape) != (config.num_experts, 2 * config.moe_intermediate, config.hidden):
                        raise ValueError(f"{mlp_prefix}.experts.gate_up_proj: shape differs from model")
                    experts_down = loader.load_tensor(f"{mlp_prefix}.experts.down_proj")
                    if tuple(experts_down.shape) != (config.num_experts, config.hidden, config.moe_intermediate):
                        raise ValueError(f"{mlp_prefix}.experts.down_proj: shape differs from model")
                    record_numeric_tensor(experts_gu)
                    record_numeric_tensor(experts_down)
                    experts_payload = BF16ExpertWeights(gate_up=experts_gu, down=experts_down)

                # Replace the canonical meta MLP submodule once weights are materialized in MiniCPMMoeWeights.
                layer.mlp = None
                moe_layers.append(
                    MiniCPMMoeWeights(
                        router=router,
                        shared_gate=shared_gate,
                        shared=MLPWeights(gate_up=shared_gu, down=shared_down),
                        experts=experts_payload,
                    )
                )

            head = loader.load_linear(LM_HEAD_PREFIX) if has_lm_head else tree.embed_tokens.weight
            head_shape = (
                tuple(head.shape) if isinstance(head, torch.Tensor) else (head.out_features, head.in_features)
            )
            if head_shape != (config.vocabulary, config.hidden):
                raise ValueError("MiniCPM-o vocabulary projection shape differs from the model")

            if load_audio:
                audio_weights = AudioWeights.from_checkpoint(
                    loader,
                    config.audio_config,
                    config.hidden,
                    pool_step=config.audio_pool_step,
                    chunk_length=config.audio_chunk_length,
                )
            if load_vision:
                vision_weights = VisionWeights.from_checkpoint(
                    loader,
                    config.vision_config,
                    config.hidden,
                    insert_layer_id=config.insert_layer_id,
                    merge_kernel_size=config.merge_kernel_size,
                    merger_times=config.merger_times,
                    downsample_mode=config.downsample_mode,
                    drop_vision_last_layer=config.drop_vision_last_layer,
                    mrope_mode=config.mrope_mode,
                )

        return cls(
            config=config,
            tree=tree,
            projections=projections,
            moe_layers=tuple(moe_layers),
            head=head,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            audio=audio_weights,
            vision=vision_weights,
        )
