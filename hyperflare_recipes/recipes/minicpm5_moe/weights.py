# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load MiniCPM5-15B-A2.5B weights with optional online MXFP8 dense and NVFP4 routed-expert conversion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig
from .moe import BF16ExpertWeights, MiniCPM5MoeWeights


@weight_container(("input_norm", "post_attention_norm"))
@dataclass(frozen=True)
class LayerNormWeights:
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor


class _MiniCPM5WeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, prefixes, progress=None):
        self.quantization = {}
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)

    def load_per_expert_bf16(
        self,
        prefix: str,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> BF16ExpertWeights:
        self._require_open()
        gate_up = persistent_empty(
            (num_experts, 2 * intermediate_size, hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        down = persistent_empty(
            (num_experts, hidden_size, intermediate_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        fused_gu = self._sources.get(f"{prefix}.gate_up_proj")
        fused_dn = self._sources.get(f"{prefix}.down_proj")
        if fused_gu is not None and fused_dn is not None:
            if fused_gu.dtype != torch.bfloat16 or tuple(fused_gu.shape) != (
                num_experts,
                2 * intermediate_size,
                hidden_size,
            ):
                raise ValueError(f"{prefix}.gate_up_proj: shape or dtype disagrees with model")
            if fused_dn.dtype != torch.bfloat16 or tuple(fused_dn.shape) != (
                num_experts,
                hidden_size,
                intermediate_size,
            ):
                raise ValueError(f"{prefix}.down_proj: shape or dtype disagrees with model")
            self._copy(gate_up, fused_gu)
            self._copy(down, fused_dn)
        else:
            for e in range(num_experts):
                gate_src = self._sources[f"{prefix}.{e}.gate_proj.weight"]
                up_src = self._sources[f"{prefix}.{e}.up_proj.weight"]
                down_src = self._sources[f"{prefix}.{e}.down_proj.weight"]
                if gate_src.dtype != torch.bfloat16 or tuple(gate_src.shape) != (intermediate_size, hidden_size):
                    raise ValueError(f"{prefix}.{e}.gate_proj.weight: shape or dtype disagrees with model")
                if up_src.dtype != torch.bfloat16 or tuple(up_src.shape) != (intermediate_size, hidden_size):
                    raise ValueError(f"{prefix}.{e}.up_proj.weight: shape or dtype disagrees with model")
                if down_src.dtype != torch.bfloat16 or tuple(down_src.shape) != (hidden_size, intermediate_size):
                    raise ValueError(f"{prefix}.{e}.down_proj.weight: shape or dtype disagrees with model")
                self._copy(gate_up[e, :intermediate_size], gate_src)
                self._copy(gate_up[e, intermediate_size:], up_src)
                self._copy(down[e], down_src)
        self._session.flush()
        record_numeric_tensor(gate_up)
        record_numeric_tensor(down)
        return BF16ExpertWeights(gate_up=gate_up, down=down)

    def load_per_expert_nvfp4(
        self,
        prefix: str,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
    ):
        from b12x.moe import fused_moe as moe

        self._require_open()
        if f"{prefix}.gate_up_proj" in self._sources and f"{prefix}.down_proj" in self._sources:
            return self.load_bf16_experts_as_nvfp4(
                prefix,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )

        padded = (intermediate_size + 127) // 128 * 128
        plan = moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=padded,
            ),
            constraints=moe.WeightPlanConstraints(scale_compression=None),
        )
        scale_persistent = plan.prepared_format.packing.value == "source_native"
        scale_empty = persistent_empty if scale_persistent else torch.empty
        w13 = persistent_empty((num_experts, 2 * padded, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = persistent_empty((num_experts, hidden_size, padded // 2), dtype=torch.uint8, device=self.device)
        s13 = scale_empty((num_experts, 2 * padded, hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        s2 = scale_empty((num_experts, hidden_size, padded // 16), dtype=torch.float8_e4m3fn, device=self.device)
        g13 = scale_empty((num_experts,), dtype=torch.float32, device=self.device)
        g2 = scale_empty((num_experts,), dtype=torch.float32, device=self.device)

        expert_sources = []
        for e in range(num_experts):
            up_src = self._sources[f"{prefix}.{e}.up_proj.weight"]
            gate_src = self._sources[f"{prefix}.{e}.gate_proj.weight"]
            down_src = self._sources[f"{prefix}.{e}.down_proj.weight"]
            if up_src.dtype != torch.bfloat16 or tuple(up_src.shape) != (intermediate_size, hidden_size):
                raise ValueError(f"{prefix}.{e}.up_proj.weight: shape or dtype disagrees with model")
            if gate_src.dtype != torch.bfloat16 or tuple(gate_src.shape) != (intermediate_size, hidden_size):
                raise ValueError(f"{prefix}.{e}.gate_proj.weight: shape or dtype disagrees with model")
            if down_src.dtype != torch.bfloat16 or tuple(down_src.shape) != (hidden_size, intermediate_size):
                raise ValueError(f"{prefix}.{e}.down_proj.weight: shape or dtype disagrees with model")
            expert_sources.append((up_src, gate_src, down_src))

        def _copy_expert(b: int, expert_idx: int, up_gate, down, down_stage) -> None:
            up_src, gate_src, down_src = expert_sources[expert_idx]
            self._copy(up_gate[b, :intermediate_size], up_src)
            self._copy(up_gate[b, padded : padded + intermediate_size], gate_src)
            self._copy(down[b] if down_stage is None else down_stage[b], down_src)

        self._stage_and_quantize_bf16_experts_as_nvfp4(
            count=num_experts,
            hidden_size=hidden_size,
            local=intermediate_size,
            padded=padded,
            w13=w13,
            w2=w2,
            s13=s13,
            s2=s2,
            g13=g13,
            g2=g2,
            copy_expert=_copy_expert,
            is_sf_swizzled_layout=True,
            nonfinite_error=lambda bad_index: f"{prefix}.{bad_index}: contains nonfinite BF16 weights",
        )
        for tensor in (w13, w2, s13, s2, g13, g2):
            record_numeric_tensor(tensor)
        return prepare_experts_weights(
            plan=plan,
            weights=moe.PackedWeights(
                w13=w13,
                w2=w2,
                w13_block_scales=s13,
                w2_block_scales=s2,
                w13_global_scales=g13,
                w2_global_scales=g2,
            ),
            scale_scratch=None,
            allocate=persistent_empty,
        )


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    embed_tokens: torch.nn.Embedding
    norm: torch.Tensor
    head: object
    layer_norms: tuple[LayerNormWeights, ...]
    projections: dict[str, object]
    ffn_layers: tuple[MLPWeights | MiniCPM5MoeWeights, ...]
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    draft: None = None

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        progress=None,
        online_mxfp8: bool = False,
        expert_quantization: str | None = None,
        config: ModelConfig | None = None,
    ) -> ModelWeights:
        if expert_quantization not in (None, "nvfp4"):
            raise ValueError(f"unsupported MiniCPM5-MoE expert_quantization: {expert_quantization!r}")
        if config is None:
            config = ModelConfig.load(manifest.snapshot)

        has_lm_head = "lm_head.weight" in manifest.tensors
        if not config.tie_word_embeddings and not has_lm_head:
            raise ValueError("untied MiniCPM5-MoE checkpoint is missing lm_head.weight")

        prefixes = ("model.", "lm_head.") if has_lm_head else ("model.",)
        before = allocated_tensor_bytes(device)
        projections: dict[str, object] = {}
        layer_norms: list[LayerNormWeights] = []
        ffn_layers: list[MLPWeights | MiniCPM5MoeWeights] = []

        heads = config.num_attention_heads
        kv_heads = config.num_kv_heads
        dim = config.head_dim
        hidden = config.hidden

        with _MiniCPM5WeightLoader(manifest, device, prefixes=prefixes, progress=progress) as loader:
            embed_w = loader.load_tensor("model.embed_tokens.weight")
            if tuple(embed_w.shape) != (config.vocabulary, hidden) or embed_w.dtype != torch.bfloat16:
                raise ValueError("model.embed_tokens.weight: shape or dtype disagrees with model")
            embed_mod = torch.nn.Embedding(config.vocabulary, hidden, device="meta")
            embed_mod.weight = torch.nn.Parameter(embed_w, requires_grad=False)

            final_norm = loader.load_tensor("model.norm.weight")
            if tuple(final_norm.shape) != (hidden,):
                raise ValueError("model.norm.weight: shape disagrees with model")

            for index in range(config.num_layers):
                l_prefix = f"model.layers.{index}"
                in_norm = loader.load_tensor(f"{l_prefix}.input_layernorm.weight")
                post_norm = loader.load_tensor(f"{l_prefix}.post_attention_layernorm.weight")
                if tuple(in_norm.shape) != (hidden,) or tuple(post_norm.shape) != (hidden,):
                    raise ValueError(f"{l_prefix}: RMSNorm shape disagrees with model")
                layer_norms.append(LayerNormWeights(input_norm=in_norm, post_attention_norm=post_norm))

                attn_prefix = f"{l_prefix}.self_attn"
                q_key = f"{attn_prefix}.q_proj" if f"{attn_prefix}.q_proj.weight" in manifest.tensors else f"{attn_prefix}.q_gate_proj"
                if online_mxfp8:
                    combined = loader.load_linear_group(
                        (q_key, f"{attn_prefix}.k_proj", f"{attn_prefix}.v_proj"),
                        temporary=True,
                    )
                    expected_qkv = 2 * heads * dim + 2 * kv_heads * dim
                    if tuple(combined.shape) != (expected_qkv, hidden):
                        raise ValueError(f"{attn_prefix}: combined QGKV shape disagrees with model")
                    query, gate = combined[: 2 * heads * dim].view(heads, 2, dim, hidden).unbind(1)
                    reordered = torch.cat(
                        (
                            query.reshape(-1, hidden),
                            gate.reshape(-1, hidden),
                            combined[2 * heads * dim :],
                        ),
                        dim=0,
                    )
                    del combined, query, gate
                    projections[f"layers.{index}.self_attn.qgkv_proj"] = quantize_bf16_linear_as_mxfp8(reordered)
                    del reordered
                else:
                    q_w = loader.load_tensor(f"{q_key}.weight")
                    k_w = loader.load_tensor(f"{attn_prefix}.k_proj.weight")
                    v_w = loader.load_tensor(f"{attn_prefix}.v_proj.weight")
                    if tuple(q_w.shape) != (2 * heads * dim, hidden):
                        raise ValueError(f"{q_key}.weight: shape disagrees with gated attention geometry")
                    if tuple(k_w.shape) != (kv_heads * dim, hidden) or tuple(v_w.shape) != (kv_heads * dim, hidden):
                        raise ValueError(f"{attn_prefix}.{{k,v}}_proj.weight: shape disagrees with model")
                    projections[f"layers.{index}.self_attn.q_proj"] = q_w
                    projections[f"layers.{index}.self_attn.k_proj"] = k_w
                    projections[f"layers.{index}.self_attn.v_proj"] = v_w

                o_w = loader.load_tensor(f"{attn_prefix}.o_proj.weight", temporary=online_mxfp8)
                if tuple(o_w.shape) != (hidden, heads * dim):
                    raise ValueError(f"{attn_prefix}.o_proj.weight: shape disagrees with model")
                projections[f"layers.{index}.self_attn.o_proj"] = (
                    quantize_bf16_linear_as_mxfp8(o_w) if online_mxfp8 else o_w
                )

                mlp_prefix = f"{l_prefix}.mlp"
                if config.mlp_layer_types[index] == "dense":
                    dense_gu = loader.load_linear_group(
                        (f"{mlp_prefix}.gate_proj", f"{mlp_prefix}.up_proj"),
                        temporary=online_mxfp8,
                    )
                    if tuple(dense_gu.shape) != (2 * config.intermediate_size, hidden):
                        raise ValueError(f"{mlp_prefix}.gate_up: shape disagrees with model")
                    if online_mxfp8:
                        dense_gu = quantize_bf16_linear_as_mxfp8(dense_gu)
                    dense_dn = loader.load_tensor(f"{mlp_prefix}.down_proj.weight", temporary=online_mxfp8)
                    if tuple(dense_dn.shape) != (hidden, config.intermediate_size):
                        raise ValueError(f"{mlp_prefix}.down_proj.weight: shape disagrees with model")
                    if online_mxfp8:
                        dense_dn = quantize_bf16_linear_as_mxfp8(dense_dn)
                    ffn_layers.append(MLPWeights(gate_up=dense_gu, down=dense_dn))
                else:
                    router = loader.load_tensor(
                        f"{mlp_prefix}.gate.weight",
                        dtype=torch.float32,
                    )
                    if tuple(router.shape) != (config.num_experts, hidden):
                        raise ValueError(f"{mlp_prefix}.gate.weight: shape disagrees with model")
                    correction = loader.load_tensor(
                        f"{mlp_prefix}.gate.e_score_correction_bias",
                        dtype=torch.float32,
                    )
                    if tuple(correction.shape) != (config.num_experts,):
                        raise ValueError(f"{mlp_prefix}.gate.e_score_correction_bias: shape disagrees with model")

                    sh_prefix = f"{mlp_prefix}.shared_experts"
                    sh_gu = loader.load_linear_group(
                        (f"{sh_prefix}.gate_proj", f"{sh_prefix}.up_proj"),
                        temporary=online_mxfp8,
                    )
                    if tuple(sh_gu.shape) != (2 * config.shared_intermediate, hidden):
                        raise ValueError(f"{sh_prefix}.gate_up: shape disagrees with model")
                    if online_mxfp8:
                        sh_gu = quantize_bf16_linear_as_mxfp8(sh_gu)
                    sh_dn = loader.load_tensor(f"{sh_prefix}.down_proj.weight", temporary=online_mxfp8)
                    if tuple(sh_dn.shape) != (hidden, config.shared_intermediate):
                        raise ValueError(f"{sh_prefix}.down_proj.weight: shape disagrees with model")
                    if online_mxfp8:
                        sh_dn = quantize_bf16_linear_as_mxfp8(sh_dn)

                    exp_prefix = f"{mlp_prefix}.experts"
                    if expert_quantization == "nvfp4":
                        experts_payload: BF16ExpertWeights | object = loader.load_per_expert_nvfp4(
                            exp_prefix,
                            num_experts=config.num_experts,
                            hidden_size=hidden,
                            intermediate_size=config.moe_intermediate,
                        )
                    else:
                        experts_payload = loader.load_per_expert_bf16(
                            exp_prefix,
                            num_experts=config.num_experts,
                            hidden_size=hidden,
                            intermediate_size=config.moe_intermediate,
                        )
                    ffn_layers.append(
                        MiniCPM5MoeWeights(
                            router=router,
                            correction=correction,
                            shared=MLPWeights(gate_up=sh_gu, down=sh_dn),
                            experts=experts_payload,
                        )
                    )

            head = loader.load_linear("lm_head") if has_lm_head else embed_mod.weight
            head_shape = (
                tuple(head.shape) if isinstance(head, torch.Tensor) else (head.out_features, head.in_features)
            )
            if head_shape != (config.vocabulary, hidden):
                raise ValueError("MiniCPM5-MoE vocabulary projection shape disagrees with model")

        return cls(
            config=config,
            embed_tokens=embed_mod,
            norm=final_norm,
            head=head,
            layer_norms=tuple(layer_norms),
            projections=projections,
            ffn_layers=tuple(ffn_layers),
            allocated_bytes=allocated_tensor_bytes(device) - before,
        )
