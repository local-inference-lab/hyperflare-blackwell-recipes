# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Gemma 4 vision tower with canonical blocks and prepared projections."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4VisionRotaryEmbedding,
    apply_multidimensional_rope,
)

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    VISION_PATCH_FEATURES as PATCH_FEATURES,
    VISION_PATCH_SIZE as PATCH_SIZE,
    VISION_POOLING as POOLING,
)

HIDDEN = 1152
HEADS = 16
HEAD_DIM = 72
INTERMEDIATE = 4304
LAYERS = 27


def matches_supported_vision_contract(config) -> bool:
    """Return whether ``config`` matches the 27-block standardized Gemma 4 vision contract."""
    if config is None:
        return False
    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    return (
        get("model_type", "gemma4_vision") == "gemma4_vision"
        and get("hidden_size") == HIDDEN
        and get("num_attention_heads") == HEADS
        and get("num_key_value_heads", 12) == HEADS
        and get("head_dim") == HEAD_DIM
        and get("intermediate_size") == INTERMEDIATE
        and get("num_hidden_layers") == LAYERS
        and get("patch_size", PATCH_SIZE) == PATCH_SIZE
        and get("pooling_kernel_size", POOLING) == POOLING
        and not bool(get("attention_bias", False))
        and get("hidden_activation", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
        and bool(get("standardize", False))
        and not bool(get("use_clipped_linears", False))
    )


def supports_vision_config(config) -> bool:
    """Return whether a Gemma 4 ModelConfig carries the supported vision architecture and tower contract."""
    return (
        config.architecture == "Gemma4ForConditionalGeneration"
        and matches_supported_vision_contract(config.vision_config)
    )


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches, device, *, images: int = 1):
        if patches <= 0 or patches % (POOLING * POOLING):
            raise ValueError("Gemma 4 vision requires a positive patch capacity divisible by nine")
        if type(images) is not int or images <= 0:
            raise ValueError("Gemma 4 vision requires a positive image count")
        return cls(
            torch.full((patches, 2), -1, dtype=torch.int64, device=device),
            torch.zeros(images + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionScratch:
    patch_input: torch.Tensor
    hidden: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    normed: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches, device, *, text_hidden):
        if patches <= 0 or patches % (POOLING * POOLING):
            raise ValueError("Gemma 4 vision patch capacity must be positive and divisible by nine")
        if text_hidden <= 0:
            raise ValueError("Gemma 4 vision text hidden size must be positive")
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)
        return cls(
            zeros(patches, PATCH_FEATURES),
            zeros(patches, HIDDEN),
            zeros(patches, HEADS, HEAD_DIM),
            zeros(patches, HEADS, HEAD_DIM),
            zeros(patches, HEADS, HEAD_DIM),
            zeros(patches, HIDDEN),
            zeros(patches, HIDDEN),
            zeros(patches, INTERMEDIATE),
            zeros(patches, INTERMEDIATE),
            zeros(patches // (POOLING * POOLING), HIDDEN),
            zeros(patches // (POOLING * POOLING), text_hidden),
        )

    def rows(self, patches):
        if patches <= 0 or patches % (POOLING * POOLING) or patches > self.hidden.shape[0]:
            raise ValueError("Gemma 4 vision view exceeds its patch capacity")
        merged = {"normed", "output"}
        return type(self)(
            *(getattr(self, name)[:patches // (POOLING * POOLING) if name in merged else patches]
              for name in self.__dataclass_fields__)
        )


@weight_container(("parameters", "std_bias", "std_scale", "projection"))
@dataclass(frozen=True)
class VisionWeights:
    parameters: dict[str, torch.Tensor]
    std_bias: torch.Tensor
    std_scale: torch.Tensor
    projection: torch.Tensor

    @classmethod
    def load(cls, module, embed, loader):
        text_hidden = embed.embedding_projection.out_features
        named = list(module.named_parameters())
        loaded = loader.load_tensors(tuple(f"model.vision_tower.{path}" for path, _ in named))
        parameters = {}
        for (path, param), tensor in zip(named, loaded, strict=True):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    "Gemma 4 vision requires a BF16 tower; "
                    "the checkpoint stores it at another precision")
            if tensor.shape != param.shape:
                raise ValueError(
                    f"Gemma 4 vision parameter {path} shape {tuple(tensor.shape)} != {tuple(param.shape)}"
                )
            parameters[path] = tensor
        std_bias, std_scale = loader.load_tensors(
            ("model.vision_tower.std_bias", "model.vision_tower.std_scale"))
        if std_bias.dtype != torch.bfloat16 or std_scale.dtype != torch.bfloat16:
            raise ValueError("Gemma 4 vision standardize buffers must be BF16")
        if std_bias.shape != (HIDDEN,) or std_scale.shape != (HIDDEN,):
            raise ValueError(f"Gemma 4 vision standardize buffers must have shape ({HIDDEN},)")
        projection = loader.load_tensor("model.embed_vision.embedding_projection.weight")
        if projection.dtype != torch.bfloat16 or projection.shape != (text_hidden, HIDDEN):
            raise ValueError("Gemma 4 vision projection must be BF16 with text-hidden rows")
        return cls(parameters, std_bias, std_scale, projection)

    @classmethod
    def from_checkpoint(cls, loader, vision_config, text_config):
        if not matches_supported_vision_contract(vision_config):
            raise ValueError(
                "Gemma 4 vision requires the 27-layer 1152-dim standardized non-clipped vision tower"
            )
        from transformers.models.gemma4.configuration_gemma4 import (
            Gemma4TextConfig,
            Gemma4VisionConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4MultimodalEmbedder,
            Gemma4VisionModel,
        )

        vision = (
            vision_config
            if isinstance(vision_config, Gemma4VisionConfig)
            else Gemma4VisionConfig.from_dict(vision_config)
        )
        if not matches_supported_vision_contract(vision):
            raise ValueError(
                "Gemma 4 vision requires the 27-layer 1152-dim standardized non-clipped vision tower"
            )
        text = (
            text_config
            if isinstance(text_config, Gemma4TextConfig)
            else Gemma4TextConfig.from_dict(text_config)
        )
        with torch.device("meta"):
            module = Gemma4VisionModel(vision)
            embed = Gemma4MultimodalEmbedder(vision, text)
        return cls.load(module, embed, loader)


def _pool_segments(
    hidden: torch.Tensor,
    position_ids: torch.Tensor,
    padding: torch.Tensor,
    cu_seqlens: torch.Tensor,
    root_hidden_size: float,
) -> torch.Tensor:
    """Average-pool packed 3x3 patch grids independently within each cu_seqlens image segment."""
    capacity = hidden.shape[0]
    output_length = capacity // (POOLING * POOLING)
    patch_idx = torch.arange(capacity, device=hidden.device)
    starts = cu_seqlens[:-1]
    ends = cu_seqlens[1:]
    in_segment = (patch_idx[:, None] >= starts[None, :]) & (patch_idx[:, None] < ends[None, :])
    active = in_segment.any(dim=1) & (~padding)
    clamped_x = position_ids[:, 0].clamp(min=0)
    clamped_y = position_ids[:, 1].clamp(min=0)
    segment_x = torch.where(in_segment & (~padding[:, None]), clamped_x[:, None], -1)
    segment_grid_w = torch.div(segment_x.max(dim=0).values + 1, POOLING, rounding_mode="floor")
    token_starts = torch.div(starts.to(torch.int64), POOLING * POOLING, rounding_mode="floor")
    segment_mask = in_segment.to(torch.int64)
    patch_grid_w = (segment_mask * segment_grid_w[None, :]).sum(dim=1)
    patch_token_offset = (segment_mask * token_starts[None, :]).sum(dim=1)
    gx = torch.div(clamped_x, POOLING, rounding_mode="floor")
    gy = torch.div(clamped_y, POOLING, rounding_mode="floor")
    kernel_idx = torch.where(active, patch_token_offset + gx + patch_grid_w * gy, 0)
    masked_hidden = hidden.masked_fill((~active)[:, None], 0.0)
    phase = (clamped_y % POOLING) * POOLING + (clamped_x % POOLING)
    slot = torch.where(active & (kernel_idx < output_length), kernel_idx * (POOLING * POOLING) + phase, capacity)
    gathered = torch.zeros((capacity + 1, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
    gathered.index_copy_(0, slot, masked_hidden)
    pooled = gathered[:capacity].view(output_length, POOLING * POOLING, hidden.shape[1]).float().mean(dim=1)
    return pooled.to(hidden.dtype).float() * root_hidden_size


class _Attention(torch.nn.Module):
    def __init__(self, module, scratch, metadata, weights, *, session, name, shared=None,
                 workspace=None):
        super().__init__()
        self.scratch = scratch
        self.owns_attention = shared is None
        self.q_norm, self.k_norm, self.v_norm = module.q_norm, module.k_norm, module.v_norm
        self.q_proj = UnquantizedProjection(
            scratch.hidden, weights["q_proj"], scratch.query.view(-1, HIDDEN),
            session=session, name=f"{name}.q_proj")
        self.k_proj = UnquantizedProjection(
            scratch.hidden, weights["k_proj"], scratch.key.view(-1, HIDDEN),
            session=session, name=f"{name}.k_proj")
        self.v_proj = UnquantizedProjection(
            scratch.hidden, weights["v_proj"], scratch.value.view(-1, HIDDEN),
            session=session, name=f"{name}.v_proj")
        self.o_proj = UnquantizedProjection(
            scratch.attention, weights["o_proj"], scratch.projected,
            session=session, name=f"{name}.o_proj")
        self.attention = shared.attention if shared is not None else PreparedVarlenAttention(
            scratch.query, scratch.key, scratch.value, metadata.cu_seqlens,
            scratch.attention.view_as(scratch.query), session=session, workspace=workspace,
            name=name, softmax_scale=1.0)

    def functional(self, *, session):
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            projection.functional(session=session)
        if self.owns_attention:
            self.attention.functional(session=session)
        self.scratch = None
        return self

    def forward(self, hidden_states, position_embeddings=None, position_ids=None,
                attention_mask=None, cu_seqlens=None, **kwargs):
        s = self.scratch
        rows = hidden_states.shape[0]
        query = self.q_norm(self.q_proj(hidden_states).view(rows, HEADS, HEAD_DIM))
        key = self.k_norm(self.k_proj(hidden_states).view(rows, HEADS, HEAD_DIM))
        value = self.v_norm(self.v_proj(hidden_states).view(rows, HEADS, HEAD_DIM))
        cos, sin = position_embeddings
        q_rot = apply_multidimensional_rope(query, cos, sin, position_ids, unsqueeze_dim=1)
        k_rot = apply_multidimensional_rope(key, cos, sin, position_ids, unsqueeze_dim=1)
        if s is None:
            attended = self.attention(q_rot.contiguous(), k_rot.contiguous(), value.contiguous(), cu_seqlens)
            return self.o_proj(attended.reshape(rows, HIDDEN)), None
        s.query.copy_(q_rot)
        s.key.copy_(k_rot)
        s.value.copy_(value)
        self.attention()
        return self.o_proj(s.attention), None


class _MLP(torch.nn.Module):
    def __init__(self, module, scratch, weights, *, session, name):
        super().__init__()
        self.act_fn = module.act_fn
        self.gate = UnquantizedProjection(
            scratch.hidden, weights["gate_proj"], scratch.gate,
            session=session, name=f"{name}.gate_proj")
        self.up = UnquantizedProjection(
            scratch.hidden, weights["up_proj"], scratch.up,
            session=session, name=f"{name}.up_proj")
        self.down = UnquantizedProjection(
            scratch.gate, weights["down_proj"], scratch.projected,
            session=session, name=f"{name}.down_proj")

    def functional(self, *, session):
        for projection in (self.gate, self.up, self.down):
            projection.functional(session=session)
        return self

    def forward(self, hidden_states):
        return self.down(self.act_fn(self.gate(hidden_states)) * self.up(hidden_states))


class PreparedVision:
    """Encode packed patches into text-space Gemma 4 image features.

    The canonical Gemma 4 vision tower retains its patch embedder, RMS norms,
    axial 2-D RoPE, gated MLP, pooling, standardize buffers, and text projection.
    Prepared projections bind each capacity's GEMMs; attention runs through the
    same non-causal varlen primitive as the other vision towers.
    """

    def __init__(self, module, embed, scratch, metadata, weights, *, session, name="vision",
                 workspace=None):
        config = module.config
        if not matches_supported_vision_contract(config):
            raise ValueError("Gemma 4 vision configuration differs from the 27-layer standardized checkpoint contract")
        capacity, device = scratch.hidden.shape[0], scratch.hidden.device
        if scratch.output.shape != (capacity // (POOLING * POOLING), weights.projection.shape[0]):
            raise ValueError("Gemma 4 vision output scratch shape differs from text projection")
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("Gemma 4 vision metadata and scratch capacities differ")
        if metadata.num_patches.item() or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("Gemma 4 vision preparation requires inactive metadata")
        self.capacity = capacity
        self.module, self.embed, self.scratch, self.metadata = module, embed, scratch, metadata
        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(tensor, requires_grad=False))
        module.std_bias = torch.nn.Buffer(weights.std_bias)
        module.std_scale = torch.nn.Buffer(weights.std_scale)
        module.encoder.rotary_emb = Gemma4VisionRotaryEmbedding(config).to(device)
        self.patch_linear = UnquantizedProjection(
            scratch.patch_input, weights.parameters["patch_embedder.input_proj.weight"],
            scratch.hidden, session=session, name=f"{name}.patch_embed")
        for index, block in enumerate(module.encoder.layers):
            prefix = f"encoder.layers.{index}"
            block.self_attn = _Attention(
                block.self_attn, scratch, metadata,
                {key: weights.parameters[f"{prefix}.self_attn.{key}.linear.weight"]
                 for key in ("q_proj", "k_proj", "v_proj", "o_proj")},
                session=session, name=f"{name}.{prefix}.self_attn",
                shared=module.encoder.layers[0].self_attn if index else None,
                workspace=workspace)
            block.mlp = _MLP(block.mlp, scratch,
                {key: weights.parameters[f"{prefix}.mlp.{key}.linear.weight"]
                 for key in ("gate_proj", "up_proj", "down_proj")},
                session=session, name=f"{name}.{prefix}.mlp")
        self.embedding_projection = UnquantizedProjection(
            scratch.normed, weights.projection, scratch.output,
            session=session, name=f"{name}.embedding_projection")

    def functional(self, *, session):
        self.patch_linear.functional(session=session)
        for block in self.module.encoder.layers:
            block.self_attn.functional(session=session)
            block.mlp.functional(session=session)
        self.embedding_projection.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, pixels, metadata: VisionMetadata | None = None):
        if self.scratch is not None and metadata is not None and metadata is not self.metadata:
            raise ValueError("bound PreparedVision requires its prepared VisionMetadata")
        if metadata is None:
            metadata = self.metadata
        if metadata is None:
            raise ValueError("functional PreparedVision requires explicit VisionMetadata")
        module = self.module
        position_ids = metadata.position_ids
        patch_input = ((pixels.float() - 0.5) * 2).to(torch.bfloat16)
        padding = (position_ids == -1).all(-1)
        hidden = self.patch_linear(patch_input)
        hidden = hidden + module.patch_embedder._position_embeddings(position_ids, padding)
        cos, sin = module.encoder.rotary_emb(hidden, position_ids[None])
        cos, sin = cos[0], sin[0]
        for block in module.encoder.layers:
            hidden = block(hidden, attention_mask=None, position_embeddings=(cos, sin),
                           position_ids=position_ids, cu_seqlens=metadata.cu_seqlens)
        pooled = _pool_segments(
            hidden, position_ids, padding, metadata.cu_seqlens, module.pooler.root_hidden_size
        )
        standardized = ((pooled - module.std_bias.float()) * module.std_scale.float()).to(torch.bfloat16)
        normed = self.embed.embedding_pre_projection_norm(standardized)
        live = torch.arange(self.capacity // (POOLING * POOLING), device=normed.device) < metadata.num_patches // (POOLING * POOLING)
        return self.embedding_projection(normed).masked_fill_(~live[:, None], 0)
