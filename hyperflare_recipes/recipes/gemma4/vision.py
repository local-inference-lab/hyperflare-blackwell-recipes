# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured Gemma 4 vision tower with canonical blocks and prepared projections."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4VisionRotaryEmbedding,
    apply_multidimensional_rope,
)

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    VISION_CLIPPED_HIDDEN,
    VISION_CLIPPED_TOWER_BYTES,
    VISION_HIDDEN,
    VISION_MAX_POSITION_ID,
    VISION_PATCH_FEATURES as PATCH_FEATURES,
    VISION_PATCH_SIZE as PATCH_SIZE,
    VISION_POOLING as POOLING,
    VISION_TOWER_BYTES,
)

HIDDEN = VISION_HIDDEN
HEADS = 16
HEAD_DIM = 72
INTERMEDIATE = 4304
LAYERS = 27


@dataclass(frozen=True)
class VisionTowerSpec:
    hidden_size: int
    num_attention_heads: int
    head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    standardize: bool
    use_clipped_linears: bool
    tower_bytes: int

    def scratch_shapes(self, patches, text_hidden):
        pooled = patches // (POOLING * POOLING)
        hidden = (patches, self.hidden_size)
        heads = (patches, self.num_attention_heads, self.head_dim)
        intermediate = (patches, self.intermediate_size)
        return {
            "patch_input": (patches, PATCH_FEATURES),
            "hidden": hidden,
            "query": heads,
            "key": heads,
            "value": heads,
            "attention": hidden,
            "projected": hidden,
            "gate": intermediate,
            "up": intermediate,
            "normed": (pooled, self.hidden_size),
            "output": (pooled, text_hidden),
        }


_STANDARDIZED = VisionTowerSpec(
    HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE, LAYERS,
    standardize=True, use_clipped_linears=False, tower_bytes=VISION_TOWER_BYTES,
)
_CLIPPED = VisionTowerSpec(
    VISION_CLIPPED_HIDDEN, 12, 64, 3072, 16,
    standardize=False, use_clipped_linears=True, tower_bytes=VISION_CLIPPED_TOWER_BYTES,
)
VISION_TOWER_REQUIREMENT = (
    "Gemma 4 vision requires a 27-layer 1152-dim standardized vision tower "
    "or a 16-layer 768-dim clipped-linear vision tower"
)


def resolve_vision_tower_spec(config) -> VisionTowerSpec | None:
    """Match a checkpoint dictionary or a Transformers vision config to its complete tower layout."""
    if config is None:
        return None
    get = config.get if isinstance(config, dict) else (lambda key, default=None: getattr(config, key, default))
    rope = get("rope_parameters")
    rope = {} if rope is None else rope
    # Transformers normalizes the checkpoint's default vision RoPE to axial RoPE.
    if (
        get("model_type", "gemma4_vision") != "gemma4_vision"
        or get("patch_size", PATCH_SIZE) != PATCH_SIZE
        or get("pooling_kernel_size", POOLING) != POOLING
        or get("position_embedding_size", VISION_MAX_POSITION_ID) != VISION_MAX_POSITION_ID
        or bool(get("attention_bias", False))
        or get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh"
        or not isinstance(rope, dict)
        or rope.get("rope_type", "default") not in ("default", "axial")
        or rope.get("rope_theta", 100.0) != 100.0
        or get("rope_theta") not in (None, 100.0)
    ):
        return None
    for spec in (_STANDARDIZED, _CLIPPED):
        if (
            get("hidden_size") == spec.hidden_size
            and get("num_attention_heads") == get("num_key_value_heads") == spec.num_attention_heads
            and get("head_dim") == spec.head_dim
            and get("intermediate_size") == spec.intermediate_size
            and get("num_hidden_layers") == spec.num_hidden_layers
            and get("standardize", False) is spec.standardize
            and get("use_clipped_linears", False) is spec.use_clipped_linears
        ):
            return spec
    return None


def matches_supported_vision_contract(config) -> bool:
    return resolve_vision_tower_spec(config) is not None


def _require_vision_tower_spec(config) -> VisionTowerSpec:
    spec = resolve_vision_tower_spec(config)
    if spec is None:
        raise ValueError(VISION_TOWER_REQUIREMENT)
    return spec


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
    def allocate(cls, patches, device, *, text_hidden, vision_config=None):
        if patches <= 0 or patches % (POOLING * POOLING):
            raise ValueError("Gemma 4 vision patch capacity must be positive and divisible by nine")
        if text_hidden <= 0:
            raise ValueError("Gemma 4 vision text hidden size must be positive")
        spec = _STANDARDIZED if vision_config is None else _require_vision_tower_spec(vision_config)
        return cls(**{
            name: torch.zeros(shape, dtype=torch.bfloat16, device=device)
            for name, shape in spec.scratch_shapes(patches, text_hidden).items()
        })

    def rows(self, patches):
        if patches <= 0 or patches % (POOLING * POOLING) or patches > self.hidden.shape[0]:
            raise ValueError("Gemma 4 vision view exceeds its patch capacity")
        merged = {"normed", "output"}
        return type(self)(
            *(getattr(self, name)[:patches // (POOLING * POOLING) if name in merged else patches]
              for name in self.__dataclass_fields__)
        )


_CLIP_BOUNDS = ("input_min", "input_max", "output_min", "output_max")


def _clip_buffer_names(module):
    # state_dict excludes the rotary frequencies regenerated from the config.
    return tuple(path for path in module.state_dict(keep_vars=True) if path.rsplit(".", 1)[-1] in _CLIP_BOUNDS)


@weight_container(("parameters", "buffers", "std_bias", "std_scale", "projection"))
@dataclass(frozen=True)
class VisionWeights:
    parameters: dict[str, torch.Tensor]
    std_bias: torch.Tensor | None
    std_scale: torch.Tensor | None
    projection: torch.Tensor
    buffers: dict[str, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def load(cls, module, embed, loader):
        spec = _require_vision_tower_spec(module.config)
        text_hidden = embed.embedding_projection.out_features
        named = list(module.named_parameters())
        loaded = loader.load_tensors(tuple(f"model.vision_tower.{path}" for path, _ in named))
        parameters = {}
        for (path, param), tensor in zip(named, loaded, strict=True):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    "Gemma 4 vision requires a BF16 tower; "
                    "the checkpoint stores it at another precision "
                    "(pass --language-model-only for text-only export)")
            if tensor.shape != param.shape:
                raise ValueError(
                    f"Gemma 4 vision parameter {path} shape {tuple(tensor.shape)} != {tuple(param.shape)}"
                )
            parameters[path] = tensor
        std_bias = std_scale = None
        buffers = {}
        if spec.standardize:
            std_bias, std_scale = loader.load_tensors(
                ("model.vision_tower.std_bias", "model.vision_tower.std_scale"))
            if std_bias.dtype != torch.bfloat16 or std_scale.dtype != torch.bfloat16:
                raise ValueError("Gemma 4 vision standardize buffers must be BF16")
            if std_bias.shape != (spec.hidden_size,) or std_scale.shape != (spec.hidden_size,):
                raise ValueError(f"Gemma 4 vision standardize buffers must have shape ({spec.hidden_size},)")
        if spec.use_clipped_linears:
            paths = _clip_buffer_names(module)
            try:
                bounds = loader.load_tensors(tuple(f"model.vision_tower.{path}" for path in paths))
            except KeyError as error:
                raise ValueError(f"Missing Gemma 4 vision clip buffer: {error}") from error
            for path, tensor in zip(paths, bounds, strict=True):
                if tensor.dtype != torch.bfloat16 or tensor.shape != ():
                    raise ValueError(f"Gemma 4 vision clip buffer {path} must be a BF16 scalar")
                buffers[path] = tensor
            # Infinite bounds disable clipping on that side. Check all bounds in one device reduction.
            if torch.isnan(torch.stack(bounds)).any():
                raise ValueError("Gemma 4 vision clip buffers must not contain NaN")
        projection = loader.load_tensor("model.embed_vision.embedding_projection.weight")
        if projection.dtype != torch.bfloat16 or projection.shape != (text_hidden, spec.hidden_size):
            raise ValueError(f"Gemma 4 vision projection must be BF16 with shape ({text_hidden}, {spec.hidden_size})")
        return cls(parameters, std_bias, std_scale, projection, buffers)

    @classmethod
    def from_checkpoint(cls, loader, vision_config, text_config):
        _require_vision_tower_spec(vision_config)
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


class _PreparedClippableProjection(torch.nn.Module):
    """Keep the checkpoint's scalar bounds on device on both sides of the prepared GEMM."""

    def __init__(self, projection, buffers, path):
        super().__init__()
        self.projection = projection
        for bound in _CLIP_BOUNDS:
            self.register_buffer(bound, buffers[f"{path}.{bound}"])

    def functional(self, *, session):
        self.projection.functional(session=session)
        return self

    def forward(self, x):
        x = torch.clamp(x, self.input_min, self.input_max)
        return torch.clamp(self.projection(x), self.output_min, self.output_max)


class _Attention(torch.nn.Module):
    def __init__(self, module, scratch, metadata, spec, *, project, prefix, session, name,
                 shared=None, workspace=None):
        super().__init__()
        self.scratch = scratch
        self.heads, self.head_dim = spec.num_attention_heads, spec.head_dim
        self.owns_attention = shared is None
        self.q_norm, self.k_norm, self.v_norm = module.q_norm, module.k_norm, module.v_norm
        self.q_proj = project(f"{prefix}.q_proj", scratch.hidden, scratch.query.view(-1, spec.hidden_size))
        self.k_proj = project(f"{prefix}.k_proj", scratch.hidden, scratch.key.view(-1, spec.hidden_size))
        self.v_proj = project(f"{prefix}.v_proj", scratch.hidden, scratch.value.view(-1, spec.hidden_size))
        self.o_proj = project(f"{prefix}.o_proj", scratch.attention, scratch.projected)
        self.attention = shared.attention if shared is not None else PreparedVarlenAttention(
            scratch.query, scratch.key, scratch.value, metadata.cu_seqlens,
            scratch.attention.view_as(scratch.query), session=session, workspace=workspace,
            name=f"{name}.{prefix}", softmax_scale=1.0)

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
        query = self.q_norm(self.q_proj(hidden_states).view(rows, self.heads, self.head_dim))
        key = self.k_norm(self.k_proj(hidden_states).view(rows, self.heads, self.head_dim))
        value = self.v_norm(self.v_proj(hidden_states).view(rows, self.heads, self.head_dim))
        cos, sin = position_embeddings
        q_rot = apply_multidimensional_rope(query, cos, sin, position_ids, unsqueeze_dim=1)
        k_rot = apply_multidimensional_rope(key, cos, sin, position_ids, unsqueeze_dim=1)
        if s is None:
            attended = self.attention(q_rot.contiguous(), k_rot.contiguous(), value.contiguous(), cu_seqlens)
            return self.o_proj(attended.reshape(rows, self.heads * self.head_dim)), None
        s.query.copy_(q_rot)
        s.key.copy_(k_rot)
        s.value.copy_(value)
        self.attention()
        return self.o_proj(s.attention), None


class _MLP(torch.nn.Module):
    def __init__(self, module, scratch, *, project, prefix):
        super().__init__()
        self.act_fn = module.act_fn
        self.gate = project(f"{prefix}.gate_proj", scratch.hidden, scratch.gate)
        self.up = project(f"{prefix}.up_proj", scratch.hidden, scratch.up)
        self.down = project(f"{prefix}.down_proj", scratch.gate, scratch.projected)

    def functional(self, *, session):
        for projection in (self.gate, self.up, self.down):
            projection.functional(session=session)
        return self

    def forward(self, hidden_states):
        return self.down(self.act_fn(self.gate(hidden_states)) * self.up(hidden_states))


class PreparedVision:
    """Encode packed patches into text-space Gemma 4 image features.

    The canonical Gemma 4 vision tower retains its patch embedder, RMS norms,
    axial 2-D RoPE, gated MLP, pooling, optional standardization, and text projection.
    Prepared projections bind each capacity's GEMMs; attention runs through the
    same non-causal varlen primitive as the other vision towers.
    """

    def __init__(self, module, embed, scratch, metadata, weights, *, session, name="vision",
                 workspace=None):
        config = module.config
        spec = _require_vision_tower_spec(config)
        capacity, device = scratch.hidden.shape[0], scratch.hidden.device
        text_hidden = embed.embedding_projection.out_features
        for field_name, shape in spec.scratch_shapes(capacity, text_hidden).items():
            if getattr(scratch, field_name).shape != shape:
                raise ValueError(f"Gemma 4 vision {field_name} scratch must have shape {shape}")
        if weights.projection.shape != (text_hidden, spec.hidden_size):
            raise ValueError("Gemma 4 vision projection shape differs from the embedder")
        if spec.standardize and (weights.std_bias is None or weights.std_scale is None):
            raise ValueError("Gemma 4 standardized vision requires std_bias and std_scale")
        if spec.use_clipped_linears:
            for path in _clip_buffer_names(module):
                if path not in weights.buffers or weights.buffers[path].device != device:
                    raise ValueError(f"Gemma 4 vision requires clip buffer {path} on {device}")
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("Gemma 4 vision metadata and scratch capacities differ")
        if metadata.num_patches.item() or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("Gemma 4 vision preparation requires inactive metadata")
        self.capacity = capacity
        self.standardize = spec.standardize
        self.module, self.embed, self.scratch, self.metadata = module, embed, scratch, metadata
        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(tensor, requires_grad=False))
        if self.standardize:
            module.std_bias = torch.nn.Buffer(weights.std_bias)
            module.std_scale = torch.nn.Buffer(weights.std_scale)
        module.encoder.rotary_emb = Gemma4VisionRotaryEmbedding(config).to(device)
        self.patch_linear = UnquantizedProjection(
            scratch.patch_input, weights.parameters["patch_embedder.input_proj.weight"],
            scratch.hidden, session=session, name=f"{name}.patch_embed")

        def project(path, source, output):
            projection = UnquantizedProjection(
                source, weights.parameters[f"{path}.linear.weight"], output,
                session=session, name=f"{name}.{path}",
            )
            if spec.use_clipped_linears:
                return _PreparedClippableProjection(projection, weights.buffers, path)
            return projection

        for index, block in enumerate(module.encoder.layers):
            prefix = f"encoder.layers.{index}"
            block.self_attn = _Attention(
                block.self_attn, scratch, metadata, spec, project=project, prefix=f"{prefix}.self_attn",
                session=session, name=name, shared=module.encoder.layers[0].self_attn if index else None,
                workspace=workspace)
            block.mlp = _MLP(block.mlp, scratch, project=project, prefix=f"{prefix}.mlp")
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
        if self.standardize:
            pooled = (pooled - module.std_bias.float()) * module.std_scale.float()
        normed = self.embed.embedding_pre_projection_norm(pooled.to(torch.bfloat16))
        live = torch.arange(self.capacity // (POOLING * POOLING), device=normed.device) < metadata.num_patches // (POOLING * POOLING)
        return self.embedding_projection(normed).masked_fill_(~live[:, None], 0)
