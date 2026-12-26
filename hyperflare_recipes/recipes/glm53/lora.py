# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Schema v3 GLM attention adapters and their head-parallel views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import MappingProxyType

from ignition.preparation.aot import rebase_view
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import (
    Opaque, Replicated, annotate_partition, partition_dim0, partition_dim1, weight_container,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors.torch import load as load_safetensors
import torch

from hyperflare_recipes.components.lora import MAX_LORA_RANK
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import apply_scaled_lora, apply_scaled_lora_group_
from hyperflare_recipes.components.steering_header import is_schema_v3_sidecar, read_sidecar_bytes, read_sidecar_header
from .recipe import head_factor, lora_pairs
from .weights import TEXT_PREFIX

_QKV = ("q_proj", "k_proj", "v_proj")


@weight_container(("lora_a", "lora_b", "head_lora_a", "head_lora_b"))
@dataclass(frozen=True)
class LoraProjection:
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    head_lora_a: torch.Tensor | None = None
    head_lora_b: torch.Tensor | None = None

    def apply(self, base, x, token_scale):
        if token_scale is None:
            raise ValueError("GLM attention LoRA requires per-token scale metadata")
        return apply_scaled_lora(base, x, self.lora_a, self.lora_b, token_scale, inplace=True)


@weight_container(("projections",))
@dataclass(frozen=True)
class LayerAttentionLora:
    projections: dict[str, LoraProjection]
    heads: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    # The individual A views declare every byte of this allocation for weight rebuilds.
    qkv_a: torch.Tensor | None = None

    def apply_qkv(self, qkv, source, token_scale):
        if self.qkv_a is None:
            for name, output in zip(_QKV, qkv, strict=True):
                if name in self.projections:
                    self.projections[name].apply(output, source, token_scale)
            return
        outputs, bs = [], []
        for name, output in zip(_QKV, qkv, strict=True):
            if name in self.projections:
                outputs.append(output)
                bs.append(self.projections[name].lora_b)
        apply_scaled_lora_group_(outputs, source, self.qkv_a, bs, token_scale)

    def for_shard(self, shard: TensorParallelShard, *, row_owned: bool) -> LayerAttentionLora:
        """Row owners compute all heads. Head owners reduce output deltas with the base partials."""
        if row_owned or shard.world_size == 1:
            return self
        if shard != self.shard:
            raise ValueError(f"LoRA head factors were not materialized for {shard}")
        local = {}
        for name, pair in self.projections.items():
            factor = head_factor(name)
            a = pair.head_lora_a if factor == "a" else pair.lora_a
            b = pair.head_lora_b if factor == "b" else pair.lora_b
            if a is None or b is None:
                raise ValueError(f"{name}: missing head-local LoRA factor for {shard}")
            local[name] = LoraProjection(a, b)
        return LayerAttentionLora(local, self.heads, qkv_a=self.qkv_a)


def _geometry(config, block_type, name):
    hidden = config.hidden_size
    if block_type == "linear_attention":
        heads = config.linear_num_heads
        width = heads * config.linear_head_dim
        if name in _QKV:
            return heads, (width, hidden)
        if name == "o_proj":
            return heads, (hidden, width)
    elif block_type == "indexed_attention":
        heads = config.num_attention_heads
        if name == "q_b_proj":
            return heads, (heads * (config.qk_nope_head_dim + config.qk_rope_head_dim), config.q_lora_rank)
        if name == "kv_a_proj_with_mqa":
            return heads, (config.kv_lora_rank + config.qk_rope_head_dim, hidden)
        if name == "o_proj":
            return heads, (hidden, heads * config.v_head_dim)
    raise ValueError(f"unsupported GLM {block_type} LoRA projection: {name}")


def _store(value, device):
    tensor = persistent_empty(value.shape, torch.bfloat16, device).copy_(value)
    record_numeric_tensor(tensor)
    return annotate_partition(tensor, Replicated())


def _store_layer(layer, device):
    projections = layer.projections
    names = [name for name in _QKV if name in projections]
    qkv_a = None
    grouped = {}
    if len(names) > 1:
        # Q/K/V shard B rows, never A. Rebase the per-projection views without storing A twice.
        factors = [projections[name].lora_a for name in names]
        qkv_a = persistent_cat(a.to(device) for a in factors)
        record_numeric_tensor(qkv_a)
        annotate_partition(qkv_a, Replicated())
        for name, part in zip(names, qkv_a.split([a.shape[0] for a in factors]), strict=True):
            grouped[name] = annotate_partition(rebase_view(part), Replicated())
    stored = {}
    for name, pair in projections.items():
        a = grouped[name] if name in grouped else _store(pair.lora_a, device)
        b = _store(pair.lora_b, device)
        stored[name] = _store_projection(a, b, name, layer.heads, layer.shard)
    return LayerAttentionLora(stored, layer.heads, layer.shard, qkv_a)


def _store_projection(a, b, name, heads, shard):
    factor = head_factor(name)
    if shard.world_size == 1 or factor is None:
        return LoraProjection(a, b)
    columns = factor == "a"
    width = a.shape[1] if columns else b.shape[0]
    start, end = shard.partition(width, alignment=width // heads)
    # A contiguous B slice can still have a rank-dependent storage offset.
    local = persistent_copy(a[:, start:end].contiguous() if columns else b[start:end])
    record_numeric_tensor(local)
    if 4 % shard.world_size == 0:
        partition = partition_dim1 if columns else partition_dim0
        spec = partition(local, lcm_shards=4, shard_indices=range(*shard.partition(4)))
    else:
        spec = Opaque()
    annotate_partition(local, spec)
    return LoraProjection(a, b, head_lora_a=local) if columns else LoraProjection(a, b, head_lora_b=local)


@weight_container(("layers",))
@dataclass(frozen=True)
class AttentionLoraSidecar:
    layers: Mapping[int, LayerAttentionLora]
    sha256: bytes

    @classmethod
    def load(cls, path: str | Path | bytes, device: torch.device, *, config, block_types: Sequence[str],
             manifest: IndexedCheckpoint, shard: TensorParallelShard = TensorParallelShard(0, 1)) -> AttentionLoraSidecar:
        raw = read_sidecar_bytes(path)
        metadata, header = read_sidecar_header(raw)
        if not is_schema_v3_sidecar(metadata, header):
            raise ValueError("GLM Attention-LoRA requires schema v3")
        return cls.parse(load_safetensors(raw), metadata, hashlib.sha256(raw).digest(), config=config,
                         block_types=block_types, manifest=manifest, shard=shard).materialize(device)

    @classmethod
    def parse(cls, tensors, metadata, digest, *, config, block_types, manifest, shard):
        """Validate and fold all factors on CPU before either namespace reserves device memory."""
        layers = {}
        effective = False
        folded = metadata.get("scale_folded_into_b", metadata.get("alpha_folded", "false")).lower() == "true"
        alpha = float(metadata["lora_alpha"]) if "lora_alpha" in metadata and not folded else None
        for index, name, a, b in lora_pairs(tensors):
            if index >= min(config.num_hidden_layers, len(block_types)):
                raise ValueError(f"LoRA layer {index} is outside the GLM decoder")
            heads, shape = _geometry(config, block_types[index], name)
            if head_factor(name) is not None:
                shard.partition(heads)
            prefix = f"{TEXT_PREFIX}.layers.{index}.self_attn.{name}"
            weight = manifest.tensors.get(f"{prefix}.weight")
            logical = None
            if weight is not None and len(weight.shape) == 2:
                out_features, stored_width = weight.shape
                packed = (weight.dtype in ("U8", torch.uint8)
                          and f"{prefix}.weight_scale" in manifest.tensors)
                logical = (out_features, stored_width * (2 if packed else 1))
            if logical != shape:
                raise ValueError(f"{prefix}: checkpoint projection must have shape {shape}")
            if a.ndim != 2 or not 1 <= a.shape[0] <= MAX_LORA_RANK:
                raise ValueError(f"{prefix}: expected LoRA rank in [1, {MAX_LORA_RANK}]")
            rank = a.shape[0]
            if a.shape[1] != shape[1] or b.shape != (shape[0], rank):
                raise ValueError(f"{prefix}: LoRA shapes must match {shape} with rank {rank}")
            if any(t.dtype not in (torch.float32, torch.float16, torch.bfloat16) for t in (a, b)):
                raise ValueError(f"{prefix}: LoRA factors must be FP32, FP16 or BF16")
            if alpha is not None:
                b = b.float() * (alpha / rank)
            a, b = a.bfloat16(), b.bfloat16()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"{prefix}: LoRA factors must be finite after alpha folding")
            effective |= bool(b.any())
            layer = layers.setdefault(index, LayerAttentionLora({}, heads, shard))
            layer.projections[name] = LoraProjection(a, b)
        if not effective:
            raise ValueError("GLM LoRA requires at least one nonzero lora_b")

        return cls(MappingProxyType(layers), digest)

    def materialize(self, device):
        stored = {index: _store_layer(layer, device) for index, layer in self.layers.items()}
        return AttentionLoraSidecar(MappingProxyType(stored), self.sha256)
