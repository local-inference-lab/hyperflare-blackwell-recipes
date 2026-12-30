# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo MXFP4 and MXFP8 checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, transient_storage_context
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig
from .residual import residual_coefficients
from .steering import SteeringSidecar


@weight_container(("wqkv", "wo", "q_norm", "k_norm"))
@dataclass(frozen=True)
class AttentionWeights:
    wqkv: torch.Tensor
    wo: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@weight_container(("up", "down"))
@dataclass(frozen=True)
class DenseFeedForwardWeights:
    up: torch.Tensor
    down: torch.Tensor


@weight_container(("router", "router_bias", "experts", "expert_output_norm", "shared_up", "shared_down", "shared_output_norm"))
@dataclass(frozen=True)
class MoEFeedForwardWeights:
    router: torch.Tensor
    router_bias: torch.Tensor
    experts: object
    expert_output_norm: torch.Tensor
    shared_up: torch.Tensor
    shared_down: torch.Tensor
    shared_output_norm: torch.Tensor


@weight_container((
    "attention",
    "feed_forward",
    "attention_norm",
    "post_attention_norm",
    "post_attention_branch_coef",
    "post_attention_residual_coef",
    "ffn_norm",
    "post_ffn_norm",
    "post_ffn_branch_coef",
    "post_ffn_residual_coef",
))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    feed_forward: DenseFeedForwardWeights | MoEFeedForwardWeights
    attention_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    post_attention_branch_coef: torch.Tensor
    post_attention_residual_coef: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    post_ffn_branch_coef: torch.Tensor
    post_ffn_residual_coef: torch.Tensor


def _load_bf16_head_rows(loader, device, *, v0: int, v1: int, width: int) -> torch.Tensor:
    """Load a row-sharded BF16 LM head, zeroing ranks whose vocabulary slice is empty."""
    if width <= 0 or v0 < 0:
        raise ValueError(f"head: invalid padded geometry width={width}, v0={v0}")
    if v1 <= v0:
        head = persistent_zeros((width, loader.config.hidden), dtype=torch.bfloat16, device=device)
        record_numeric_tensor(head)
        return head
    head_src = loader._sources["output.weight"]
    if head_src.dtype != torch.bfloat16 or head_src.shape != (loader.config.vocabulary, loader.config.hidden):
        raise ValueError("Ergo output.weight must be BF16 [vocab_size, hidden_size]")
    head = persistent_empty((width, loader.config.hidden), dtype=torch.bfloat16, device=device)
    loader._copy(head[: v1 - v0], head_src[v0:v1])
    loader._session.flush()
    head[v1 - v0 :].zero_()
    return head


@weight_container(("embedding", "norm", "head", "layers", "draft", "steering"))
@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    steering: SteeringSidecar | None = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None,
             steering_sidecar=None):
        before = allocated_tensor_bytes(device)
        with transient_storage_context(core_storage), ErgoWeightLoader(
            manifest, device, shard=shard, progress=progress, draft_snapshot=draft_snapshot
        ) as loader:
            config = loader.config
            steering = None
            if steering_sidecar is not None:
                steering = SteeringSidecar.load(steering_sidecar, device, config=config)
            h0, h1 = shard.partition(config.hidden)
            if config.expert_quantization == "exl3":
                from .exl3 import load_ergo_exl3_embedding, load_ergo_exl3_head

                embedding = load_ergo_exl3_embedding(loader, device, h0=h0, h1=h1)
            else:
                embedding = loader.load_tensor("tok_embeddings.weight", extent=(slice(None), slice(h0, h1)))
                if embedding.dtype != torch.float32:
                    raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {embedding.dtype}")
            norm = loader.load_tensor("norm.weight")
            if norm.dtype != torch.float32 or norm.shape != (config.hidden,):
                raise ValueError("Ergo final norm.weight must be FP32 [hidden_size]")
            v0, v1, width = config.vocabulary_partition(shard)
            if config.expert_quantization == "exl3":
                head = load_ergo_exl3_head(loader, device, v0=v0, v1=v1, width=width)
            else:
                head = _load_bf16_head_rows(loader, device, v0=v0, v1=v1, width=width)
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with transient_storage_context(core_storage):
                draft = DraftWeights.load(draft_snapshot, config, device, shard, progress=progress)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            draft=draft,
            steering=steering,
        )


class ErgoWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, draft_snapshot=None):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config = ModelConfig.load(manifest.snapshot, draft_snapshot=draft_snapshot)
        self.shard = shard
        self.config.validate_shard(shard)

    @cached_property
    def quantization(self):
        return {}

    def _load_fp32_vector(self, name: str, width: int) -> torch.Tensor:
        tensor = self.load_tensor(name)
        if tensor.dtype != torch.float32 or tensor.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {tensor.dtype} {tuple(tensor.shape)}")
        return tensor

    def _load_residual_coefs(self, name: str, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.load_tensor(name, temporary=True)
        if scale.dtype != torch.float32 or scale.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {scale.dtype} {tuple(scale.shape)}")
        branch_coef, residual_coef = residual_coefficients(scale)
        branch_coef = persistent_copy(branch_coef)
        residual_coef = persistent_copy(residual_coef)
        record_numeric_tensor(branch_coef)
        record_numeric_tensor(residual_coef)
        return branch_coef, residual_coef

    def _load_attention(self, layer: int) -> AttentionWeights:
        prefix = f"layers.{layer}.attention"
        a = self.config.attention(layer)
        dim = a.key_dim
        hidden = self.config.hidden
        q0, q1 = self.shard.partition(a.heads)
        k0, k1 = self.shard.replicated_partition(a.kv_heads)
        q_total = a.heads * dim
        kv_total = a.kv_heads * dim
        local_q = (q1 - q0) * dim
        local_kv = (k1 - k0) * dim

        if self.config.expert_quantization == "exl3":
            from .exl3 import load_ergo_exl3_linear, load_ergo_exl3_wqkv

            bits = self.config.quantization["widths"]["dense"][layer]
            wqkv = load_ergo_exl3_wqkv(
                self,
                prefix + ".wqkv",
                bits=bits,
                hidden=hidden,
                q_total=q_total,
                kv_total=kv_total,
                q0=q0,
                q1=q1,
                k0=k0,
                k1=k1,
                dim=dim,
            )
            wo = load_ergo_exl3_linear(
                self,
                prefix + ".wo",
                bits=bits,
                in_features=q_total,
                out_features=hidden,
                in_slice=(q0 * dim, q1 * dim),
            )
            q_norm = self._load_fp32_vector(prefix + ".q_norm.weight", dim)
            k_norm = self._load_fp32_vector(prefix + ".k_norm.weight", dim)
            return AttentionWeights(wqkv=wqkv, wo=wo, q_norm=q_norm, k_norm=k_norm)

        wqkv_src = self._sources[prefix + ".wqkv.weight"]
        if wqkv_src.dtype != torch.bfloat16 or wqkv_src.shape != (q_total + 2 * kv_total, hidden):
            raise ValueError(f"{prefix}.wqkv.weight: unexpected dtype/shape {wqkv_src.dtype} {tuple(wqkv_src.shape)}")
        wqkv = persistent_empty((local_q + 2 * local_kv, hidden), dtype=torch.bfloat16, device=self.device)
        self._copy(wqkv[:local_q], wqkv_src[q0 * dim : q1 * dim])
        self._copy(wqkv[local_q : local_q + local_kv], wqkv_src[q_total + k0 * dim : q_total + k1 * dim])
        self._copy(
            wqkv[local_q + local_kv :],
            wqkv_src[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim],
        )

        wo_src = self._sources[prefix + ".wo.weight"]
        if wo_src.dtype != torch.bfloat16 or wo_src.shape != (hidden, q_total):
            raise ValueError(f"{prefix}.wo.weight: unexpected dtype/shape {wo_src.dtype} {tuple(wo_src.shape)}")
        wo = persistent_empty((hidden, local_q), dtype=torch.bfloat16, device=self.device)
        self._copy(wo, wo_src[:, q0 * dim : q1 * dim])
        self._session.flush()

        q_norm = self._load_fp32_vector(prefix + ".q_norm.weight", dim)
        k_norm = self._load_fp32_vector(prefix + ".k_norm.weight", dim)
        return AttentionWeights(wqkv=wqkv, wo=wo, q_norm=q_norm, k_norm=k_norm)

    def _load_dense_ffn(self, layer: int) -> DenseFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        hidden = self.config.hidden
        inter = self.config.first_dense_intermediate_size
        first, last = self.shard.partition(inter, alignment=64)
        local = last - first

        if self.config.expert_quantization == "exl3":
            from .exl3 import load_ergo_exl3_linear

            bits = self.config.quantization["widths"]["dense"][layer]
            up = load_ergo_exl3_linear(
                self,
                prefix + ".up",
                bits=bits,
                in_features=hidden,
                out_features=inter,
                out_slice=(first, last),
            )
            down = load_ergo_exl3_linear(
                self,
                prefix + ".down",
                bits=bits,
                in_features=inter,
                out_features=hidden,
                in_slice=(first, last),
            )
            return DenseFeedForwardWeights(up=up, down=down)

        up_src = self._sources[prefix + ".up.weight"]
        down_src = self._sources[prefix + ".down.weight"]
        if up_src.dtype != torch.bfloat16 or up_src.shape != (inter, hidden):
            raise ValueError(f"{prefix}.up.weight: unexpected dtype/shape")
        if down_src.dtype != torch.bfloat16 or down_src.shape != (hidden, inter):
            raise ValueError(f"{prefix}.down.weight: unexpected dtype/shape")
        up = persistent_empty((local, hidden), dtype=torch.bfloat16, device=self.device)
        down = persistent_empty((hidden, local), dtype=torch.bfloat16, device=self.device)
        self._copy(up, up_src[first:last])
        self._copy(down, down_src[:, first:last])
        self._session.flush()
        return DenseFeedForwardWeights(up=up, down=down)

    def _load_moe_ffn(self, layer: int) -> MoEFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        num_experts = c.num_experts
        inter = c.moe_intermediate_size
        shared_inter = c.shared_intermediate_size

        # gate_kernel, shared_up_proj, and shared_down_proj are stored [in, out] in Ergo checkpoints.
        gate_raw = self.load_tensor(prefix + ".gate_kernel", temporary=True)
        if gate_raw.dtype != torch.bfloat16 or gate_raw.shape != (hidden, num_experts):
            raise ValueError(f"{prefix}.gate_kernel: expected BF16 [{hidden}, {num_experts}]")
        router = persistent_copy(gate_raw.t().contiguous())
        record_numeric_tensor(router)
        del gate_raw

        router_bias = self._load_fp32_vector(prefix + ".router_bias", num_experts)

        s0, s1 = self.shard.partition(shared_inter, alignment=64)
        if c.expert_quantization == "exl3":
            from .exl3 import load_ergo_exl3_linear

            bits = c.quantization["widths"]["dense"][layer]
            shared_up = load_ergo_exl3_linear(
                self,
                prefix + ".shared_up_proj",
                bits=bits,
                in_features=hidden,
                out_features=shared_inter,
                out_slice=(s0, s1),
            )
            shared_down = load_ergo_exl3_linear(
                self,
                prefix + ".shared_down_proj",
                bits=bits,
                in_features=shared_inter,
                out_features=hidden,
                in_slice=(s0, s1),
            )
        else:
            shared_up_raw = self.load_tensor(prefix + ".shared_up_proj", extent=(slice(None), slice(s0, s1)), temporary=True)
            if shared_up_raw.dtype != torch.bfloat16 or shared_up_raw.shape != (hidden, s1 - s0):
                raise ValueError(f"{prefix}.shared_up_proj: unexpected dtype/shape")
            shared_up = persistent_copy(shared_up_raw.t().contiguous())
            record_numeric_tensor(shared_up)
            del shared_up_raw

            shared_down_raw = self.load_tensor(prefix + ".shared_down_proj", extent=(slice(s0, s1), slice(None)), temporary=True)
            if shared_down_raw.dtype != torch.bfloat16 or shared_down_raw.shape != (s1 - s0, hidden):
                raise ValueError(f"{prefix}.shared_down_proj: unexpected dtype/shape")
            shared_down = persistent_copy(shared_down_raw.t().contiguous())
            record_numeric_tensor(shared_down)
            del shared_down_raw

        shared_output_norm = self._load_fp32_vector(prefix + ".shared_expert_output_norm.scale", hidden)
        expert_output_norm = self.load_tensor(prefix + ".expert_output_norm.scale")
        if expert_output_norm.dtype != torch.float32 or expert_output_norm.shape != (num_experts, hidden):
            raise ValueError(f"{prefix}.expert_output_norm.scale: expected FP32 [{num_experts}, {hidden}]")

        experts = self._load_routed_experts(layer)
        return MoEFeedForwardWeights(
            router=router,
            router_bias=router_bias,
            experts=experts,
            expert_output_norm=expert_output_norm,
            shared_up=shared_up,
            shared_down=shared_down,
            shared_output_norm=shared_output_norm,
        )

    def _load_routed_experts(self, layer: int):
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        inter = c.moe_intermediate_size
        count = c.num_experts
        first, last = self.shard.partition(inter, alignment=64)
        fmt = c.expert_quantization
        if fmt == "bf16":
            raise NotImplementedError(
                "Ergo BF16 routed experts are not yet implemented; prepare Amazon-FMR/Ergo (MXFP4) or Amazon-FMR/Ergo-mxfp8 (MXFP8)"
            )
        if fmt == "exl3":
            from .exl3 import load_ergo_exl3_experts

            widths = c.quantization["widths"]
            return load_ergo_exl3_experts(
                self,
                layer,
                hidden=hidden,
                inter=inter,
                num_experts=count,
                first=first,
                last=last,
                up_bits_list=widths["expert_up"][layer],
                down_bits_list=widths["expert_down"][layer],
            )

        up_src = self._sources[prefix + ".up_proj"]
        up_scale_src = self._sources[prefix + ".up_proj_scale"]
        down_src = self._sources[prefix + ".down_proj"]
        down_scale_src = self._sources[prefix + ".down_proj_scale"]

        # Expose stacked [E, out, in] checkpoint tensors through per-expert aliases so the shared
        # DirectWeightLoader expert preparation and provenance paths apply unchanged.
        prefixes = tuple(f"{prefix}.experts.{i}" for i in range(count))
        aliases = {}
        for i, expert_prefix in enumerate(prefixes):
            aliases[f"{expert_prefix}.up_proj.weight"] = up_src[i]
            aliases[f"{expert_prefix}.up_proj.weight_scale"] = up_scale_src[i]
            aliases[f"{expert_prefix}.down_proj.weight"] = down_src[i]
            aliases[f"{expert_prefix}.down_proj.weight_scale"] = down_scale_src[i]
        self._sources.update(aliases)
        try:
            if fmt == "mxfp4":
                return self.load_fp4_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    format="mxfp4",
                    activation_mode="a8",
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            if fmt == "mxfp8":
                return self.load_mxfp8_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            raise ValueError(f"unsupported Ergo expert quantization: {fmt!r}")
        finally:
            for name in aliases:
                del self._sources[name]

    def load_layer(self, layer: int) -> LayerWeights:
        prefix = f"layers.{layer}"
        hidden = self.config.hidden
        attention = self._load_attention(layer)
        ffn = self._load_moe_ffn(layer) if self.config.is_moe_layer(layer) else self._load_dense_ffn(layer)
        attention_norm = self._load_fp32_vector(prefix + ".attention_norm.weight", hidden)
        post_attention_norm = self._load_fp32_vector(prefix + ".post_attention_norm.weight", hidden)
        attn_branch_coef, attn_res_coef = self._load_residual_coefs(prefix + ".post_attention_residual.scale", hidden)
        ffn_norm = self._load_fp32_vector(prefix + ".ffn_norm.weight", hidden)
        post_ffn_norm = self._load_fp32_vector(prefix + ".post_ffn_norm.weight", hidden)
        ffn_branch_coef, ffn_res_coef = self._load_residual_coefs(prefix + ".post_ffn_residual.scale", hidden)
        return LayerWeights(
            attention=attention,
            feed_forward=ffn,
            attention_norm=attention_norm,
            post_attention_norm=post_attention_norm,
            post_attention_branch_coef=attn_branch_coef,
            post_attention_residual_coef=attn_res_coef,
            ffn_norm=ffn_norm,
            post_ffn_norm=post_ffn_norm,
            post_ffn_branch_coef=ffn_branch_coef,
            post_ffn_residual_coef=ffn_res_coef,
        )
