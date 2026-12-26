# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stored BF16 and NVFP4 W4A16 weights for the checkpoint's single MTP layer."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import nvfp4_draft_head
from ignition.preparation.checkpoint import CheckpointError
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from .checkpoint_schema import require_transformers_version
from ignition.preparation.persistent import persistent_cat, allocated_tensor_bytes

from .moe import QwenMoeWeights, SharedExpertWeights
from .hyperconnection import packed_down_projection, hyperconnection_extents
from .weights import QwenWeightLoader, _expert_ids, _expert_scale_vectors, _require_equal_fc1_global_scales
from ignition.preparation.rebuild_manifest import weight_container


def _global_scales(sources, expert_ids):
    w13, w2 = [], []
    for expert in expert_ids:
        prefix = f"mtp.layers.0.mlp.experts.{expert}"
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            name = f"{prefix}.{projection}.weight_scale_2"
            value = sources[name]
            if value.device.type != "cpu" or value.dtype != torch.float32 or value.shape != ():
                raise ValueError(f"{name} requires a CPU float32 scalar")
            if not bool(torch.isfinite(value) & (value > 0)):
                raise ValueError(f"{name} must be finite and positive")
            values[projection] = value.item()
        if values["gate_proj"] != values["up_proj"]:
            raise ValueError(f"{prefix}: gate/up global scales differ")
        w13.append(values["up_proj"])
        w2.append(values["down_proj"])
    return torch.tensor(w13, dtype=torch.float32), torch.tensor(w2, dtype=torch.float32)


class MTPWeightLoader(QwenWeightLoader):
    """Reuse b12x direct transfers while selecting only stored ``mtp.*`` tensors."""

    def __init__(self, *args, expert_quantization: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_quantization = expert_quantization

    def _selected_names(self):
        return {name for name, tensor in self.manifest.tensors.items()
                if tensor.component == "mtp"
                and (self.prefixes is None or name.startswith(self.prefixes))}

    def load_experts(self, *, expert_ids=None):
        """Prepare ordinary FP4 experts using their checkpoint quantization.

        Explicit expert subsets are component-test inputs. The executable MTP
        layer requires all experts in checkpoint order.
        """
        from ignition.preparation.quantization import expert_format

        self._require_open()
        g = self.geometry
        ids = _expert_ids(0, expert_ids, geometry=g)
        prefix = "mtp.layers.0.mlp.experts"
        if f"{prefix}.gate_up_proj" in self._sources and f"{prefix}.down_proj" in self._sources:
            if self.expert_quantization != "nvfp4":
                raise CheckpointError(
                    "checkpoint stores fused BF16 MTP routed experts; pass "
                    "--mtp-expert-quantization nvfp4 to quantize them online to NVFP4 W4A16"
                )
            return self.load_bf16_experts_as_nvfp4(
                prefix,
                num_experts=g.num_experts,
                hidden_size=g.hidden_size,
                intermediate_size=g.moe_intermediate_size,
                intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=16),
                expert_ids=ids,
            )
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt not in ("nvfp4", "mxfp4"):
            raise ValueError("Qwen MTP experts require ordinary NVFP4 or MXFP4 storage")
        compressed = self.quantization.get(prefix, {}).get("storage") == "compressed_tensors"
        if compressed and mode == "a16":
            _require_equal_fc1_global_scales(self._sources, prefix, ids)
        storage_options = (
            {
                "weight_name": "weight_packed",
                "global_scale_name": "weight_global_scale",
                "global_scale_kind": "reciprocal",
                "input_scale_name": "input_global_scale" if mode == "a4" else None,
            }
            if compressed
            else {}
        )
        return self.load_fp4_experts(
            tuple(f"{prefix}.{expert}" for expert in ids),
            hidden_size=g.hidden_size, intermediate_size=g.moe_intermediate_size,
            format=fmt, activation_mode=mode,
            intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=32 if fmt == "mxfp4" else 16),
            scale_vectors=(
                _expert_scale_vectors(self._sources, 0, ids, prefix=prefix, compressed=compressed)
                if mode == "a4"
                else None
            ),
            **storage_options)

    def load_shared(self):
        prefix = "mtp.layers.0.mlp"
        first, last = self.shard.partition(self.geometry.shared_expert_intermediate_size, alignment=16)
        gate_up = persistent_cat(self.load_tensors(tuple(f"{prefix}.shared_expert.{p}.weight"
            for p in ("gate_proj", "up_proj")), extents=(slice(first, last),) * 2, temporary=True))
        return SharedExpertWeights(gate_up,
            self.load_tensor(f"{prefix}.shared_expert.down_proj.weight", extent=(slice(None), slice(first, last))),
            self.load_tensor(f"{prefix}.shared_expert_gate.weight"))


def create_mtp_modules(manifest: CheckpointManifest):
    """Create canonical HC/QSA parameter owners without a duplicate target model."""
    require_transformers_version("MTP preparation")
    raw = (manifest.snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.metadata_sha256["config.json"]:
        raise CheckpointError("config.json changed after checkpoint inspection")
    from transformers import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention, Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNorm,
    )
    from .geometry import adapt_qwen4_config_dict

    geometry = manifest.geometry
    config = Qwen4ExpConfig.from_dict(adapt_qwen4_config_dict(json.loads(raw))).text_config
    if config.mtp_num_hidden_layers != 1 or config.hc_count != geometry.hc_count or config.hidden_size != geometry.hidden_size:
        raise ValueError(f"MTP requires one layer and {geometry.hc_count} streams of width {geometry.hidden_size}")
    hidden, residual = geometry.hidden_size, geometry.residual_width
    with torch.device("meta"):
        module = torch.nn.Module()
        module.config = config
        module.fc_embedding = torch.nn.Linear(hidden, hidden, bias=False)
        module.fc_hidden = torch.nn.Linear(hidden, hidden, bias=False)
        module.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(hidden, eps=config.rms_norm_eps)
        module.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(residual, eps=config.rms_norm_eps)
        module.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        layer = torch.nn.Module()
        layer.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)
        layer.self_attn = Qwen4ExpTextAttention(config, layer_idx=geometry.mtp_layer_idx)
        module.layers = torch.nn.ModuleList([layer])
    module.eval().requires_grad_(False)
    return module


@weight_container(('module', 'attention', 'moe', 'embedding', 'lm_head', 'draft_head'))
@dataclass(frozen=True)
class MTPWeights:
    module: torch.nn.Module
    attention: dict[str, torch.Tensor]
    moe: QwenMoeWeights
    embedding: torch.Tensor
    lm_head: object
    stored_bytes: int
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft_head: object | None = None

    @classmethod
    def load(cls, manifest: CheckpointManifest, device, *, embedding_weight, lm_head_weight, progress=None,
             shard: TensorParallelShard = TensorParallelShard(0, 1),
             shard_hyperconnections: bool = False,
             expert_quantization: str | None = None):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("MTP weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        g = manifest.geometry
        if (not isinstance(embedding_weight, torch.Tensor)
                or embedding_weight.shape != (g.vocab_size, g.hidden_size)
                or embedding_weight.dtype != torch.bfloat16
                or embedding_weight.device != device or not embedding_weight.is_contiguous()):
            raise ValueError(f"shared MTP embedding must be contiguous BF16 [{g.vocab_size},{g.hidden_size}] on {device}")
        local_vocab = g.vocab_size // shard.world_size
        if isinstance(lm_head_weight, torch.Tensor):
            if (lm_head_weight.shape != (local_vocab, g.hidden_size)
                    or lm_head_weight.dtype != torch.bfloat16
                    or lm_head_weight.device != device or not lm_head_weight.is_contiguous()):
                raise ValueError(
                    f"shared MTP lm_head must be contiguous BF16 [{local_vocab},{g.hidden_size}] on {device}"
                )
        else:
            from b12x.gemm.blockscaled import MXFP8LinearWeight

            if (not isinstance(lm_head_weight, MXFP8LinearWeight)
                    or lm_head_weight.out_features != local_vocab
                    or lm_head_weight.in_features != g.hidden_size
                    or lm_head_weight.weight.values.device != device):
                raise ValueError(
                    f"shared MTP lm_head must be contiguous BF16 or MXFP8 [{local_vocab},{g.hidden_size}] on {device}"
                )
        stored = sum(t.nbytes for t in manifest.tensors.values() if t.component == "mtp")
        module = create_mtp_modules(manifest)
        before = allocated_tensor_bytes(device)
        with MTPWeightLoader(manifest, device, progress=progress, progress_label="Load MTP weights", shard=shard,
                             expert_quantization=expert_quantization) as loader:
            names = tuple(name for name, _ in module.named_parameters())
            kv = tuple(head * g.head_dim for head in shard.replicated_partition(g.num_key_value_heads))
            extents = {
                "layers.0.self_attn.q_proj.weight": slice(*shard.partition(g.qsa_q_proj_width)),
                "layers.0.self_attn.k_proj.weight": slice(*kv),
                "layers.0.self_attn.v_proj.weight": slice(*kv),
                "layers.0.self_attn.o_proj.weight": (slice(None), slice(*shard.partition(g.qsa_o_proj_width))),
            }
            for prefix in ("layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection", "hyper_connection_mixer"):
                extents.update({f"{prefix}.{name}": extent
                                for name, extent in hyperconnection_extents(shard, shard_hyperconnections, full_lowrank=g.hc_lowrank).items()})
            temporary_names = {f"layers.0.self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj")}
            temporary_names.update(f"layers.0.{mixer}.{name}.weight"
                for mixer in ("attn_hyper_connection", "mlp_hyper_connection")
                for name in ("input_mix_weight_down", "block_inject_weight"))
            for temporary in (False, True):
                selected = tuple(name for name in names if (name in temporary_names) == temporary)
                if not selected:
                    continue
                values = loader.load_tensors(tuple(f"mtp.{name}" for name in selected),
                    extents=tuple(extents.get(name) for name in selected), temporary=temporary)
                for name, value in zip(selected, values, strict=True):
                    parent, _, attribute = name.rpartition(".")
                    setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))
                del values
            for mixer in (module.layers[0].attn_hyper_connection, module.layers[0].mlp_hyper_connection):
                packed_down_projection(mixer)
            mtp_kv_scales = loader.load_qsa_kv_scales("mtp.layers.0.self_attn")
            shared = loader.load_shared()
            moe = QwenMoeWeights(loader.load_tensor("mtp.layers.0.mlp.gate.weight"),
                                loader.load_experts(), shared)
        attention_module = module.layers[0].self_attn
        qkv = persistent_cat([attention_module.get_submodule(name).weight.detach()
                         for name in ("q_proj", "k_proj", "v_proj")])
        local_kv = max(1, g.num_key_value_heads // shard.world_size) * g.head_dim
        for name, value in zip(("q_proj", "k_proj", "v_proj"),
                               qkv.split((g.qsa_q_proj_width // shard.world_size, local_kv, local_kv)), strict=True):
            attention_module.get_submodule(name).weight = torch.nn.Parameter(value, requires_grad=False)
        attention_module.register_buffer("packed_qkv", qkv, persistent=False)
        attention = {"qkv_proj": qkv, **{name: attention_module.get_submodule(name).weight
                     for name in ("o_proj", "indexer.index_qk_proj")}, **mtp_kv_scales}
        # BF16 checkpoints build an NVFP4 proposal copy while keeping BF16 verification;
        # native MXFP8 heads are shared directly without double quantization.
        draft_head = nvfp4_draft_head(lm_head_weight) if isinstance(lm_head_weight, torch.Tensor) else None
        torch.cuda.synchronize(device)
        return cls(module, attention, moe, embedding_weight, lm_head_weight,
                   stored, allocated_tensor_bytes(device) - before, shard, draft_head)
