# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Captured Qwen vision encoder using canonical blocks and prepared attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer
from ignition.preparation.rebuild_manifest import weight_container

from .geometry import SUPPORTED_VISION_GEOMETRIES


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device: torch.device) -> VisionMetadata:
        if patches <= 0 or patches % 4 or images <= 0:
            raise ValueError("vision requires positive image capacity and a patch capacity divisible by four")
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)
        return cls(zeros((patches, 4), torch.int64), zeros((patches, 4), torch.float32),
                   zeros((patches, 2), torch.int64), zeros((images + 1,), torch.int32),
                   zeros((1,), torch.int32))


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    intermediate: torch.Tensor
    merger_intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        patches: int,
        device: torch.device,
        out_hidden_size: int = 2560,
        *,
        hidden_size: int = 1152,
        num_heads: int = 16,
        intermediate_size: int = 4304,
        buffers=None,
    ) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("vision patch capacity must be positive and divisible by four")
        if (type(hidden_size) is not int or type(num_heads) is not int or type(intermediate_size) is not int
                or hidden_size <= 0 or num_heads <= 0 or intermediate_size <= 0 or hidden_size % num_heads):
            raise ValueError("vision scratch requires positive widths and head count dividing hidden_size")
        head_dim = hidden_size // num_heads
        def zeros(*shape):
            if buffers is not None:
                return buffers.zeros(shape, torch.bfloat16)
            return torch.zeros(shape, device=device, dtype=torch.bfloat16)
        hidden, projected = (zeros(patches, hidden_size) for _ in range(2))
        query, key, value = (zeros(patches, num_heads, head_dim) for _ in range(3))
        return cls(zeros(patches, 1536), hidden, zeros(patches, 3 * hidden_size), query, key, value,
                   zeros(patches, hidden_size), projected, zeros(patches, intermediate_size),
                   zeros(patches // 4, hidden_size * 4), zeros(patches // 4, out_hidden_size))

    def rows(self, patches: int) -> VisionScratch:
        if patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("vision view exceeds its patch capacity")
        return type(self)(*(getattr(self, name)[:patches // 4 if name in ("merger_intermediate", "output") else patches]
                            for name in self.__dataclass_fields__))


@weight_container(('parameters', 'projections'))
@dataclass(frozen=True)
class VisionWeights:
    parameters: dict[str, torch.Tensor]
    projections: dict[str, object]

    @classmethod
    def load(cls, module, loader) -> VisionWeights:
        paths, projections = [], {}
        for path, _ in module.named_parameters():
            projection = path.removesuffix(".weight")
            quantized = (path.endswith(".weight") and not path.startswith("patch_embed.")
                         and path.split(".")[-2] in ("qkv", "proj", "linear_fc1", "linear_fc2"))
            if quantized:
                projections[projection] = loader.load_linear(f"model.visual.{projection}")
            else:
                paths.append(path)
        parameters = dict(zip(paths, loader.load_tensors(tuple(f"model.visual.{path}" for path in paths)), strict=True))
        return cls(parameters, projections)


def _vision_rotation(module):
    """Return the rotary module type and rotation function of the vision model's checkpoint family.

    The family is read from the model class. `vision_config.model_type` is not a reliable key:
    the Qwen3.8 Flash-Next checkpoint stores `qwen4_exp` there, the name of its language model.
    """
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5
    except ModuleNotFoundError:
        modeling_qwen3_5 = None
    if modeling_qwen3_5 is not None and isinstance(module, modeling_qwen3_5.Qwen3_5VisionModel):
        return modeling_qwen3_5.Qwen3_5VisionRotaryEmbedding, modeling_qwen3_5.apply_rotary_pos_emb_vision
    try:
        from transformers.models.qwen4_exp import modeling_qwen4_exp
    except ModuleNotFoundError:
        modeling_qwen4_exp = None
    if modeling_qwen4_exp is not None and isinstance(module, modeling_qwen4_exp.Qwen4ExpVisionModel):
        return modeling_qwen4_exp.Qwen4ExpVisionRotaryEmbedding, modeling_qwen4_exp.apply_rotary_pos_emb_vision
    raise ValueError(f"unsupported vision model {type(module).__name__}")


def _bind_projection(source, weight, output, *, session, name, bias, **options):
    """Bind a projection in the checkpoint's stored weight representation.

    The direct loader returns a packed b12x weight for a quantized checkpoint
    projection and a plain BF16 tensor when the checkpoint declares none.
    """
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)
    return QuantizedProjection(source, weight, output, session=session, name=name, bias=bias, **options)


class _Linear(torch.nn.Module):
    def __init__(self, projection, bias=None):
        super().__init__()
        self.projection = projection
        self.bias = bias

    def forward(self, source):
        output = self.projection(source)
        if self.bias is not None:
            output.add_(self.bias)
        return output


class _TorchFlashAttention:
    scratch = None

    def __init__(self, capacity):
        self.capacity = capacity

    def functional(self, *, session):
        return self

    def __call__(self, query, key, value, cu_seqlens):
        from torch.nn.attention.varlen import varlen_attn_out

        # Inactive rows are outside the cumulative lengths and need defined output.
        output = torch.zeros_like(query)
        varlen_attn_out(output, query, key, value, cu_seqlens, cu_seqlens, self.capacity, self.capacity)
        return output


class _Attention(torch.nn.Module):
    def __init__(self, module, scratch, metadata, weights, *, session, name, shared=None,
                 projection_workspace=None, attention_workspace=None, attention_math_mode="flash",
                 rope=None):
        super().__init__()
        self.scratch = scratch
        self.rope = rope
        self.num_heads = scratch.query.shape[1]
        self.head_dim = scratch.query.shape[2]
        self.hidden_size = scratch.hidden.shape[1]
        self.qkv = _bind_projection(scratch.hidden, weights["qkv"], scratch.qkv,
            session=session, name=f"{name}.qkv", bias=module.qkv.bias, workspace=projection_workspace)
        self.proj = _bind_projection(scratch.attention, weights["proj"], scratch.projected,
            session=session, name=f"{name}.proj", bias=module.proj.bias, workspace=projection_workspace)
        if shared is not None:
            self.attention = shared.attention
        elif attention_math_mode == "torch_flash":
            self.attention = _TorchFlashAttention(scratch.query.shape[0])
        else:
            self.attention = PreparedVarlenAttention(
                scratch.query, scratch.key, scratch.value, metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query), session=session, workspace=attention_workspace,
                name=name, math_mode=attention_math_mode)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        projected = self.qkv(hidden_states).view(-1, 3, self.num_heads, self.head_dim)
        rope = self.rope
        if rope is None:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb_vision
            rope = apply_rotary_pos_emb_vision
        query, key = rope(projected[:, 0], projected[:, 1], *position_embeddings)
        query = query.contiguous()
        key = key.contiguous()
        value = projected[:, 2].contiguous()
        return self.proj(self.attention(query, key, value, cu_seqlens).view(-1, self.hidden_size))


class PreparedVision:
    """Patch one canonical vision tree for a fixed patch-capacity graph.

    Geometry is computed by the native processor and copied into metadata.
    Padding is excluded from attention by cumulative lengths. Canonical block,
    layer normalization, activation, residual, and merger methods run only
    during graph construction. The returned embedding tensor is graph-local.
    Each capacity requires its own canonical module tree because methods are
    bound to capacity-specific prepared objects.
    """

    def __init__(self, module, scratch: VisionScratch, metadata: VisionMetadata,
                 weights: VisionWeights, *, session: PreparationSession, name: str = "vision",
                 projection_workspace: ScratchArena | torch.Tensor | None = None,
                 attention_workspace: ScratchArena | torch.Tensor | None = None,
                 math_mode: str = "flash"):
        if math_mode not in ("flash", "eager_bf16", "torch_flash"):
            raise ValueError(f"unknown vision math mode {math_mode!r}")
        config = module.config
        if (config.hidden_size, config.num_heads, config.intermediate_size, config.depth) not in SUPPORTED_VISION_GEOMETRIES:
            raise ValueError("vision geometry differs from the checkpoint contract")
        if getattr(config, "spatial_merge_size", 2) != 2:
            raise ValueError("vision spatial_merge_size must be 2")
        head_dim = config.hidden_size // config.num_heads
        merger_width = config.hidden_size * 4
        if (scratch.hidden.shape[1] != config.hidden_size
                or scratch.qkv.shape[1] != 3 * config.hidden_size
                or tuple(scratch.query.shape[1:]) != (config.num_heads, head_dim)
                or scratch.intermediate.shape[1] != config.intermediate_size
                or scratch.merger_intermediate.shape[1] != merger_width):
            raise ValueError("vision scratch geometry differs from the vision module configuration")
        if scratch.output.shape[1] != config.out_hidden_size:
            raise ValueError(f"vision scratch output width {scratch.output.shape[1]} differs from"
                             f" the module out_hidden_size {config.out_hidden_size}")
        rotary, rope = _vision_rotation(module)
        self.module, self.scratch, self.metadata = module, scratch, metadata
        capacity, device = scratch.hidden.shape[0], scratch.hidden.device
        if metadata.interpolation_indices.shape[0] != capacity:
            raise ValueError("vision metadata and scratch capacities differ")
        if metadata.num_patches.item() != 0 or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("vision preparation requires inactive metadata")
        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(tensor, requires_grad=False))
        if math_mode == "torch_flash":
            # Keep the checkpoint's Conv3d rounding at the entrance to the vision tower.
            self.patch_embed = module.patch_embed
        else:
            self.patch_embed = _Linear(UnquantizedProjection(scratch.patches,
                module.patch_embed.proj.weight.flatten(1), scratch.hidden,
                session=session, name=f"{name}.patch_embed"), module.patch_embed.proj.bias)
        module.rotary_pos_emb = rotary(config).to(device)
        for i, block in enumerate(module.blocks):
            prefix = f"blocks.{i}"
            block.attn = _Attention(block.attn, scratch, metadata,
                {key: weights.projections[f"{prefix}.attn.{key}"] for key in ("qkv", "proj")},
                session=session, name=f"{name}.blocks.{i}.attn",
                shared=module.blocks[0].attn if i else None, projection_workspace=projection_workspace,
                attention_workspace=attention_workspace, attention_math_mode=math_mode, rope=rope)
            for key, source, destination in (("linear_fc1", scratch.hidden, scratch.intermediate),
                                              ("linear_fc2", scratch.intermediate, scratch.projected)):
                original = getattr(block.mlp, key)
                setattr(block.mlp, key, _Linear(_bind_projection(source,
                    weights.projections[f"{prefix}.mlp.{key}"], destination, session=session,
                    name=f"{name}.blocks.{i}.mlp.{key}", activation_mode="a16", bias=original.bias,
                    workspace=projection_workspace)))
        for key, source, destination in (("linear_fc1", scratch.hidden.view(capacity // 4, merger_width), scratch.merger_intermediate),
                                         ("linear_fc2", scratch.merger_intermediate, scratch.output)):
            original = getattr(module.merger, key)
            setattr(module.merger, key, _Linear(_bind_projection(source,
                weights.projections[f"merger.{key}"], destination, session=session,
                name=f"{name}.merger.{key}", activation_mode="a16", bias=original.bias,
                workspace=projection_workspace)))
        def refresh_attention_workspace():
            if self.scratch is not None:
                self.attention_workspace = module.blocks[0].attn.attention.scratch

        register_finalizer(session, refresh_attention_workspace, workspace=attention_workspace)
        self.output_rows = torch.arange(capacity // 4, device=device)

    def functional(self, *, session):
        if isinstance(self.patch_embed, _Linear):
            self.patch_embed.projection.functional(session=session)
        self.module.blocks[0].attn.attention.functional(session=session)
        for block in self.module.blocks:
            block.attn.qkv.functional(session=session)
            block.attn.proj.functional(session=session)
            block.attn.scratch = None
            block.mlp.linear_fc1.projection.functional(session=session)
            block.mlp.linear_fc2.projection.functional(session=session)
        self.module.merger.linear_fc1.projection.functional(session=session)
        self.module.merger.linear_fc2.projection.functional(session=session)
        self.capacity = self.scratch.hidden.shape[0]
        self.scratch = self.metadata = self.output_rows = None
        return self

    def __call__(self, pixels: torch.Tensor, metadata) -> torch.Tensor:
        module = self.module
        hidden = self.patch_embed(pixels.to(torch.bfloat16))
        positions = (module.pos_embed(metadata.interpolation_indices) * metadata.interpolation_weights[:, :, None]).sum(1)
        hidden = hidden + positions.to(hidden.dtype)
        rope = module.rotary_pos_emb(hidden, metadata.position_ids)
        for block in module.blocks:
            hidden = block(hidden, cu_seqlens=metadata.cu_seqlens, position_embeddings=rope)
        result = module.merger(hidden)
        output_rows = torch.arange(self.capacity // 4, device=pixels.device)
        result.masked_fill_((output_rows >= metadata.num_patches // 4)[:, None], 0)
        return result
