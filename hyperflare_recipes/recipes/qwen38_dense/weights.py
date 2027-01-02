# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dense decoder and vision parameters with checkpoint-calibrated projections."""

from dataclasses import dataclass, replace

import torch

from ignition.preparation.persistent import allocated_tensor_bytes

from hyperflare_recipes.components.model import canonical_tree
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8

from .config import ModelConfig, TEXT_PREFIX


class _Qwen38DenseWeightLoader(DirectWeightLoader):
    """DirectWeightLoader bound to a parsed Qwen dense quantization map (empty for plain BF16)."""

    def __init__(self, manifest, device, *, prefixes, quantization, progress=None):
        self.quantization = quantization
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)


def _gdn_projection_groups(config, loader, *, online_mxfp8=False):
    groups = {}
    packed_inputs = config.pack_gdn_inputs
    for index, kind in enumerate(config.layers):
        if kind != "linear_attention":
            continue
        prefix = f"layers.{index}.linear_attn.in_proj_"
        qkvz = tuple(TEXT_PREFIX + "." + prefix + field for field in ("qkv", "z"))
        ba = tuple(TEXT_PREFIX + "." + prefix + field for field in ("b", "a"))
        if packed_inputs:
            groups[prefix + "qkvzba"] = (*qkvz, *ba)
        else:
            groups[prefix + "ba"] = ba
            if (all(loader.linear_format(part) == "mxfp8" for part in qkvz)
                    or (online_mxfp8 and all(loader.linear_format(part) == "bfloat16" for part in qkvz))):
                groups[prefix + "qkvz"] = qkvz
    return groups


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    tree: torch.nn.Module
    projections: dict
    head: object
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft: object = None
    draft_head: object = None
    vision: object = None

    @classmethod
    def load(cls, manifest, device, *, progress=None, mtp=False, draft_snapshot=None,
             online_mxfp8=False, draft_head_quantization=None, vision=False, config=None, solospec=False):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        if config is None:
            config = ModelConfig.load(manifest.snapshot, vision=vision)
        if draft_head_quantization is not None and "lm_head" in config.quantization:
            raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
        if solospec:
            from .config import MODEL_ID, REVISION
            from .solospec_config import MANIFEST_SHA256, SoloSpecConfig

            if not mtp or online_mxfp8 or draft_head_quantization or vision:
                raise ValueError("SoloSpec requires the pinned text-only NVFP4 target snapshot without conversion")
            config = replace(config, draft=SoloSpecConfig.load(draft_snapshot, target_repository=MODEL_ID,
                             target_revision=REVISION, manifest_sha256=MANIFEST_SHA256))
        elif mtp:
            from .draft_config import load as load_draft_config
            config = replace(config, draft=load_draft_config(draft_snapshot, config))
        tree = canonical_tree(Qwen3_5TextModel, Qwen3_5TextConfig.from_dict(config.text))
        projections = {}
        has_lm_head_tensors = any(name.startswith("lm_head.") for name in manifest.tensors)
        has_lm_head = has_lm_head_tensors or "lm_head" in config.quantization
        if has_lm_head and not has_lm_head_tensors:
            raise ValueError("checkpoint declares quantized lm_head without lm_head weights")
        if not config.tie_word_embeddings and not has_lm_head:
            raise ValueError("untied Qwen dense checkpoint is missing lm_head weights")
        text_prefixes = (TEXT_PREFIX + ".", "lm_head.") if has_lm_head_tensors else (TEXT_PREFIX + ".",)
        before = allocated_tensor_bytes(device)
        with _Qwen38DenseWeightLoader(manifest, device, prefixes=text_prefixes,
                                      quantization=config.quantization, progress=progress) as loader:
            mlp_groups = {
                f"layers.{index}.mlp.": tuple(TEXT_PREFIX + f".layers.{index}.mlp." + field
                                            for field in ("gate_proj", "up_proj"))
                for index in range(len(tree.layers))
                if all(loader.linear_format(TEXT_PREFIX + f".layers.{index}.mlp." + field) == "nvfp4"
                       for field in ("gate_proj", "up_proj"))
                and loader._nvfp4_calibration(TEXT_PREFIX + f".layers.{index}.mlp.gate_proj")
                    == loader._nvfp4_calibration(TEXT_PREFIX + f".layers.{index}.mlp.up_proj")
            }
            grouped_names = {part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                             for parts in mlp_groups.values() for part in parts}
            attention_groups = {
                f"layers.{index}.self_attn.": tuple(TEXT_PREFIX + f".layers.{index}.self_attn." + field
                                                  for field in ("k_proj", "v_proj"))
                for index, layer in enumerate(tree.layers)
                if online_mxfp8 and layer.block_type == "full_attention"
                and all(loader.linear_format(TEXT_PREFIX + f".layers.{index}.self_attn." + field) == "bfloat16"
                        for field in ("k_proj", "v_proj"))
            }
            attention_groups = {
                prefix: ((TEXT_PREFIX + "." + prefix + "q_proj", *parts)
                         if loader.linear_format(TEXT_PREFIX + "." + prefix + "q_proj") == "bfloat16" else parts)
                for prefix, parts in attention_groups.items()
            }
            attention_names = {part.removeprefix(TEXT_PREFIX + ".") + ".weight"
                               for parts in attention_groups.values() for part in parts}
            gdn_groups = _gdn_projection_groups(config, loader, online_mxfp8=online_mxfp8)
            gdn_names = {part.removeprefix(TEXT_PREFIX + ".") + ".weight": part
                         for parts in gdn_groups.values() for part in parts}
            for name, parameter in tree.named_parameters():
                if name in gdn_names:
                    part = gdn_names[name]
                    stored = manifest.tensors[part + ".weight"].shape
                    fmt = loader.linear_format(part)
                    if fmt in ("iq2_xxs", "q8_0"):
                        from b12x.quantization import block_codec

                        codec = block_codec(fmt)
                        logical = ((stored[0], stored[1] * codec.block_weights)
                                   if len(stored) == 3 and stored[2] == codec.block_bytes else None)
                    else:
                        logical = ((stored[0], stored[1] * (2 if fmt in ("nvfp4", "mxfp4") else 1))
                                   if len(stored) == 2 else None)
                    if logical != tuple(parameter.shape):
                        raise ValueError(f"{part}: checkpoint projection shape differs from the model")
                    continue
                if name in attention_names:
                    if tuple(manifest.tensors[TEXT_PREFIX + "." + name].shape) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    continue
                if name in grouped_names:
                    stored = manifest.tensors[TEXT_PREFIX + "." + name].shape
                    if len(stored) != 2 or (stored[0], 2 * stored[1]) != tuple(parameter.shape):
                        raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                    continue
                prefix = TEXT_PREFIX + "." + name.removesuffix(".weight")
                if name.endswith(".weight") and prefix in config.quantization:
                    weight = loader.load_linear(prefix)
                    packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
                    if (packed.out_features, packed.in_features) != tuple(parameter.shape):
                        raise ValueError(f"{prefix}: checkpoint projection shape differs from the model")
                    projections[name.removesuffix(".weight")] = weight
                    continue
                parent, _, field = name.rpartition(".")
                convert = (online_mxfp8 and field == "weight"
                           and isinstance(tree.get_submodule(parent), torch.nn.Linear)
                           and manifest.tensors[TEXT_PREFIX + "." + name].dtype == "BF16")
                tensor = loader.load_tensor(TEXT_PREFIX + "." + name, temporary=convert)
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{name}: checkpoint parameter shape differs from the model")
                if field == "weight" and isinstance(tree.get_submodule(parent), torch.nn.Linear):
                    convert = online_mxfp8 and tensor.dtype == torch.bfloat16
                    projections[parent] = quantize_bf16_linear_as_mxfp8(tensor) if convert else tensor
                    if convert:
                        continue
                setattr(tree.get_submodule(parent), field, torch.nn.Parameter(tensor, requires_grad=False))
            for prefix, parts in mlp_groups.items():
                combined = loader.load_linear_group(parts)
                expected = (2 * config.text["intermediate_size"], config.hidden)
                if (combined.out_features, combined.in_features) != expected:
                    raise ValueError(f"{prefix}gate_up: checkpoint projection shape differs from the model")
                projections[prefix + "gate_up"] = combined
            for prefix, parts in attention_groups.items():
                combined = loader.load_linear_group(parts, temporary=True)
                field = "kv_proj"
                if len(parts) == 3:
                    heads, dim = config.text["num_attention_heads"], config.text["head_dim"]
                    query, gate = combined[:2 * heads * dim].view(heads, 2, dim, config.hidden).unbind(1)
                    combined = torch.cat((query.reshape(-1, config.hidden), gate.reshape(-1, config.hidden),
                                          combined[2 * heads * dim:]))
                    del query, gate
                    field = "qgkv_proj"
                projections[prefix + field] = quantize_bf16_linear_as_mxfp8(combined)
                del combined
            head = loader.load_linear("lm_head") if has_lm_head else tree.embed_tokens.weight
            head_shape = tuple(head.shape) if isinstance(head, torch.Tensor) else (head.out_features, head.in_features)
            if head_shape != (config.vocabulary, config.hidden):
                raise ValueError("Qwen vocabulary projection shape differs from the model")
            for name, parts in gdn_groups.items():
                modules = [tree.get_submodule(part.removeprefix(TEXT_PREFIX + ".")) for part in parts]
                combined = loader.load_linear_group(parts,
                    temporary=online_mxfp8 and loader.linear_format(parts[0]) == "bfloat16")
                shape = tuple(combined.shape) if isinstance(combined, torch.Tensor) else (
                    combined.out_features, combined.in_features)
                if shape != (sum(module.out_features for module in modules), config.hidden):
                    raise ValueError(f"{name}: checkpoint projection shape differs from the model")
                if isinstance(combined, torch.Tensor):
                    if online_mxfp8:
                        combined = quantize_bf16_linear_as_mxfp8(combined)
                    else:
                        for module, tensor in zip(modules, combined.split(
                                [module.out_features for module in modules]), strict=True):
                            module.weight = torch.nn.Parameter(tensor, requires_grad=False)
                projections[name] = combined
        vision_weights = None
        if vision:
            if not any(name.startswith("model.visual.") for name in manifest.tensors):
                raise ValueError("image slots requested but the checkpoint has no model.visual.* weights")
            from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel
            from hyperflare_recipes.recipes.qwen38.vision import VisionWeights

            with torch.device("meta"):
                module = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(config.vision))
            module.eval().requires_grad_(False)
            with _Qwen38DenseWeightLoader(manifest, device, prefixes=("model.visual.",),
                                          quantization=config.quantization, progress=progress) as loader:
                vision_weights = VisionWeights.load(module, loader)
        draft = None
        draft_head = None
        if solospec:
            from .solospec_weights import SoloSpecWeights

            draft = SoloSpecWeights.load(draft_snapshot, config, tree.embed_tokens.weight)
        elif mtp:
            from hyperflare_recipes.components.dflash import DFlashConfig, DFlashWeights
            from hyperflare_recipes.components.dflash2_weights import DraftWeights

            loader_cls = DFlashWeights if isinstance(config.draft, DFlashConfig) else DraftWeights
            draft = loader_cls.load(draft_snapshot, config.draft, device, TensorParallelShard(0, 1),
                                    progress=progress, online_mxfp8=online_mxfp8)
            if draft_head_quantization is not None:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                if not isinstance(head, torch.Tensor) or head.dtype != torch.bfloat16:
                    raise ValueError("draft head conversion requires BF16 checkpoint vocabulary weights")
                converters = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}
                draft_head = converters[draft_head_quantization](head)
        return cls(config, tree, projections, head, allocated_tensor_bytes(device) - before,
                   draft=draft, draft_head=draft_head, vision=vision_weights)
