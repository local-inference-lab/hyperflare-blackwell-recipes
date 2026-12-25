# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured GLM-5.4 vision encoder and multimodal RoPE position indexing."""

from __future__ import annotations

from dataclasses import dataclass
import itertools

import torch

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container

from .model import (
    DEFAULT_MROPE_SECTION,
    Glm54VisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
)

VISION_PATCH_WIDTH = 1176
VISION_HIDDEN_SIZE = 1024
VISION_INTERMEDIATE_SIZE = 4096
VISION_NUM_HEADS = 16
VISION_HEAD_DIM = 64
VISION_OUT_HIDDEN_SIZE = 6144
VISION_PROJECTION_INTERMEDIATE_SIZE = 10240
VISION_SPATIAL_MERGE_SIZE = 2


def _vision_tp_geometry(shard) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Return ``(h0, h1, local_heads, m0, m1_real, local_mlp, g0, g1_real, local_merger)``."""
    if shard is None or shard.world_size == 1:
        return (
            0,
            VISION_NUM_HEADS,
            VISION_NUM_HEADS,
            0,
            VISION_INTERMEDIATE_SIZE,
            VISION_INTERMEDIATE_SIZE,
            0,
            VISION_PROJECTION_INTERMEDIATE_SIZE,
            VISION_PROJECTION_INTERMEDIATE_SIZE,
        )
    local_heads = -(-VISION_NUM_HEADS // shard.world_size)
    h0 = min(shard.rank * local_heads, VISION_NUM_HEADS)
    h1 = min((shard.rank + 1) * local_heads, VISION_NUM_HEADS)
    m0, m1 = shard.padded_partition(VISION_INTERMEDIATE_SIZE, alignment=64)
    g0, g1 = shard.padded_partition(VISION_PROJECTION_INTERMEDIATE_SIZE, alignment=128)
    return (
        h0,
        h1,
        local_heads,
        m0,
        min(m1, VISION_INTERMEDIATE_SIZE),
        m1 - m0,
        g0,
        min(g1, VISION_PROJECTION_INTERMEDIATE_SIZE),
        g1 - g0,
    )


def compute_mrope_axes(mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION) -> torch.Tensor:
    """Return the interleaved (T, H, W) frequency-axis assignment for GLM-5.4 MRoPE."""
    if len(mrope_section) != 3 or any(type(s) is not int or s <= 0 for s in mrope_section):
        raise ValueError(f"mrope_section must contain three positive integers, got {mrope_section!r}")
    remaining = list(mrope_section)
    axes = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return torch.tensor(axes, dtype=torch.long)


def _vision_grid_position_ids(
    start_position: int,
    grid_thw: torch.Tensor,
    *,
    spatial_merge_size: int,
    device: torch.device,
) -> torch.Tensor:
    llm_grid_t = int(grid_thw[0].item())
    llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
    llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size
    pos_t = torch.arange(llm_grid_t, dtype=torch.long, device=device) + start_position
    pos_h = torch.arange(llm_grid_h, dtype=torch.long, device=device) + start_position
    pos_w = torch.arange(llm_grid_w, dtype=torch.long, device=device) + start_position
    t_grid, h_grid, w_grid = torch.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
    return torch.stack((t_grid, h_grid, w_grid), dim=0).reshape(3, -1)


def compute_mrope_positions(
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    *,
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE,
    image_token_id: int = 154854,
    video_token_id: int = 154855,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D ``(T, H, W)`` MRoPE positions matching ``GlmLoopModel.get_rope_index``.

    Video frames in GLM-5.4 are separated by timestamps, so each video entry in
    ``video_grid_thw`` is expanded along its temporal dimension into per-frame
    unit-time grids.

    Args:
        input_ids: Token IDs of shape ``(batch, seq_len)`` or ``(seq_len,)``.
        mm_token_type_ids: Modality IDs (0=text, 1=image, 2=video); derived from
            ``input_ids`` using ``image_token_id`` and ``video_token_id`` when omitted.
        image_grid_thw: Optional ``(num_images, 3)`` ``(T, H, W)`` patch grids.
        video_grid_thw: Optional ``(num_videos, 3)`` ``(T, H, W)`` patch grids.
        attention_mask: Optional ``(batch, seq_len)`` mask with 1 for active tokens.
        spatial_merge_size: Vision spatial merge factor (2 for GLM-5.4).

    Returns:
        ``(position_ids, mrope_position_deltas)`` with shapes ``(3, batch, seq_len)``
        (or ``(3, seq_len)`` for 1D ``input_ids``) and ``(batch, 1)``.
    """
    squeeze_batch = input_ids.ndim == 1
    if squeeze_batch:
        input_ids = input_ids.unsqueeze(0)
        if mm_token_type_ids is not None and mm_token_type_ids.ndim == 1:
            mm_token_type_ids = mm_token_type_ids.unsqueeze(0)
        if attention_mask is not None and attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")

    device = input_ids.device
    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        mm_token_type_ids = torch.where(input_ids == image_token_id, 1, mm_token_type_ids)
        mm_token_type_ids = torch.where(input_ids == video_token_id, 2, mm_token_type_ids)
    elif mm_token_type_ids.shape != input_ids.shape:
        raise ValueError(
            f"mm_token_type_ids shape {tuple(mm_token_type_ids.shape)} disagrees with "
            f"input_ids shape {tuple(input_ids.shape)}"
        )

    split_video_grids = None
    if video_grid_thw is not None:
        split_video_grids = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0].long(), dim=0).clone()
        split_video_grids[:, 0] = 1

    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(split_video_grids) if split_video_grids is not None else None,
    }

    batch_size, seq_len = input_ids.shape
    position_ids = torch.zeros((3, batch_size, seq_len), dtype=torch.long, device=device)
    mrope_position_deltas = []

    for batch_idx in range(batch_size):
        active_mask = None if attention_mask is None else attention_mask[batch_idx].bool()
        token_types = mm_token_type_ids[batch_idx] if active_mask is None else mm_token_type_ids[batch_idx][active_mask]
        active_len = int(token_types.numel())
        if active_len == 0:
            mrope_position_deltas.append(0)
            continue

        groups = []
        for modality, group_iter in itertools.groupby(enumerate(token_types.tolist()), lambda item: item[1]):
            entries = list(group_iter)
            groups.append((modality, entries[0][0], entries[-1][0] + 1))

        current_pos = 0
        segments = []
        for modality, start_idx, end_idx in groups:
            if modality == 0:
                text_len = end_idx - start_idx
                segments.append(
                    torch.arange(text_len, dtype=torch.long, device=device).view(1, -1).expand(3, -1) + current_pos
                )
                current_pos += text_len
            elif modality in (1, 2):
                grid_iter = grid_iters[modality]
                if grid_iter is None:
                    label = "image_grid_thw" if modality == 1 else "video_grid_thw"
                    raise ValueError(f"{label} is required when modality {modality} tokens are present")
                grid_thw = next(grid_iter)
                vision_pos = _vision_grid_position_ids(
                    current_pos,
                    grid_thw,
                    spatial_merge_size=spatial_merge_size,
                    device=device,
                )
                if vision_pos.shape[1] != end_idx - start_idx:
                    raise ValueError(
                        f"vision token span length {end_idx - start_idx} disagrees with "
                        f"grid {tuple(int(x) for x in grid_thw.tolist())} ({vision_pos.shape[1]} merged tokens)"
                    )
                segments.append(vision_pos)
                current_pos += max(int(grid_thw[1].item()), int(grid_thw[2].item())) // spatial_merge_size
            else:
                raise ValueError(f"unsupported multimodal token type {modality!r}; expected 0, 1, or 2")

        llm_positions = torch.cat(segments, dim=1).reshape(3, -1)
        if active_mask is not None:
            position_ids[:, batch_idx, active_mask] = llm_positions
        else:
            position_ids[:, batch_idx] = llm_positions
        mrope_position_deltas.append(int(llm_positions.max().item()) + 1 - active_len)

    deltas = torch.tensor(mrope_position_deltas, dtype=torch.long, device=device).unsqueeze(1)
    if squeeze_batch:
        return position_ids[:, 0, :], deltas
    return position_ids, deltas


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device) -> VisionMetadata:
        if patches <= 0 or patches % 4 or images <= 0:
            raise ValueError("GLM-5.4 vision requires positive image capacity and patch capacity divisible by four")
        return cls(
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(images + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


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
    reduced: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    merged: torch.Tensor
    merger_gate: torch.Tensor
    merger_up: torch.Tensor
    output: torch.Tensor
    merger_reduced: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device, *, shard=None) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("GLM-5.4 vision patch capacity must be positive and divisible by four")

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        _, _, local_heads, _, _, local_mlp, _, _, local_merger = _vision_tp_geometry(shard)
        local_attn_dim = local_heads * VISION_HEAD_DIM
        merged_tokens = patches // 4
        return cls(
            zeros(patches, VISION_PATCH_WIDTH),
            zeros(patches, VISION_HIDDEN_SIZE),
            zeros(patches, 3 * local_attn_dim),
            zeros(patches, local_heads, VISION_HEAD_DIM),
            zeros(patches, local_heads, VISION_HEAD_DIM),
            zeros(patches, local_heads, VISION_HEAD_DIM),
            zeros(patches, local_attn_dim),
            zeros(patches, VISION_HIDDEN_SIZE),
            zeros(patches, VISION_HIDDEN_SIZE),
            zeros(patches, local_mlp),
            zeros(patches, local_mlp),
            zeros(merged_tokens, VISION_OUT_HIDDEN_SIZE),
            zeros(merged_tokens, local_merger),
            zeros(merged_tokens, local_merger),
            zeros(merged_tokens, VISION_OUT_HIDDEN_SIZE),
            zeros(merged_tokens, VISION_OUT_HIDDEN_SIZE),
        )

    def rows(self, patches: int) -> VisionScratch:
        if patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("GLM-5.4 vision view exceeds its patch capacity")
        merged = {"merged", "merger_gate", "merger_up", "output", "merger_reduced"}
        return type(self)(
            *(
                getattr(self, name)[: patches // 4 if name in merged else patches]
                for name in self.__dataclass_fields__
            )
        )


@weight_container(("parameters", "projections", "downsample"))
@dataclass(frozen=True)
class VisionWeights:
    """GLM-5.4 vision encoder weights retained in checkpoint precision (TP-sharded blocks & merger)."""

    parameters: dict[str, torch.Tensor]
    projections: dict[str, object]
    downsample: object
    local_heads: int = VISION_NUM_HEADS

    @classmethod
    def load(cls, module, loader, *, shard=None) -> VisionWeights:
        parameters: dict[str, torch.Tensor] = {}
        projections: dict[str, object] = {}
        raw_downsample: torch.Tensor | None = None
        sharded = shard is not None and shard.world_size > 1
        h0, h1, local_heads, m0, m1_real, local_mlp, g0, g1_real, local_merger = _vision_tp_geometry(shard)
        device = loader.device

        def _load_padded_2d(
            full_name: str,
            *,
            r0: int,
            r1: int,
            padded_rows: int,
            c0: int,
            c1: int,
            padded_cols: int,
        ) -> torch.Tensor:
            real_r = max(0, r1 - r0)
            real_c = max(0, c1 - c0)
            if real_r == padded_rows and real_c == padded_cols:
                return loader.load_tensor(full_name, extent=(slice(r0, r1), slice(c0, c1)))
            out = persistent_zeros((padded_rows, padded_cols), dtype=torch.bfloat16, device=device)
            if real_r > 0 and real_c > 0:
                part = loader.load_tensor(full_name, extent=(slice(r0, r1), slice(c0, c1)), temporary=True)
                out[:real_r, :real_c].copy_(part)
                del part
            return out

        def _load_padded_1d(full_name: str, *, r0: int, r1: int, padded_rows: int) -> torch.Tensor:
            real_r = max(0, r1 - r0)
            if real_r == padded_rows:
                return loader.load_tensor(full_name, extent=(slice(r0, r1),))
            out = persistent_zeros((padded_rows,), dtype=torch.bfloat16, device=device)
            if real_r > 0:
                part = loader.load_tensor(full_name, extent=(slice(r0, r1),), temporary=True)
                out[:real_r].copy_(part)
                del part
            return out

        def _load_qkv_weight(full_name: str) -> torch.Tensor:
            q_width = local_heads * VISION_HEAD_DIM
            out = persistent_zeros((3 * q_width, VISION_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            real_q = max(0, (h1 - h0) * VISION_HEAD_DIM)
            if real_q > 0:
                for k in range(3):
                    base = k * VISION_HIDDEN_SIZE
                    part = loader.load_tensor(
                        full_name,
                        extent=(slice(base + h0 * VISION_HEAD_DIM, base + h1 * VISION_HEAD_DIM), slice(None)),
                        temporary=True,
                    )
                    out[k * q_width : k * q_width + real_q].copy_(part)
                    del part
            return out

        def _load_qkv_bias(full_name: str) -> torch.Tensor:
            q_width = local_heads * VISION_HEAD_DIM
            out = persistent_zeros((3 * q_width,), dtype=torch.bfloat16, device=device)
            real_q = max(0, (h1 - h0) * VISION_HEAD_DIM)
            if real_q > 0:
                for k in range(3):
                    base = k * VISION_HIDDEN_SIZE
                    part = loader.load_tensor(
                        full_name,
                        extent=(slice(base + h0 * VISION_HEAD_DIM, base + h1 * VISION_HEAD_DIM),),
                        temporary=True,
                    )
                    out[k * q_width : k * q_width + real_q].copy_(part)
                    del part
            return out

        for path, _ in module.named_parameters():
            full_name = "model.visual." + path
            prefix = full_name.removesuffix(".weight")
            parent, _, attribute = path.rpartition(".")
            if path == "downsample.weight":
                raw_downsample = loader.load_tensor(full_name, temporary=True)
            elif sharded and path.startswith("blocks.") and path.endswith(".attn.qkv.weight"):
                projections[path.removesuffix(".weight")] = _load_qkv_weight(full_name)
            elif sharded and path.startswith("blocks.") and path.endswith(".attn.qkv.bias"):
                parameters[path] = _load_qkv_bias(full_name)
            elif sharded and path.startswith("blocks.") and path.endswith(".attn.proj.weight"):
                projections[path.removesuffix(".weight")] = _load_padded_2d(
                    full_name,
                    r0=0,
                    r1=VISION_HIDDEN_SIZE,
                    padded_rows=VISION_HIDDEN_SIZE,
                    c0=h0 * VISION_HEAD_DIM,
                    c1=h1 * VISION_HEAD_DIM,
                    padded_cols=local_heads * VISION_HEAD_DIM,
                )
            elif sharded and path.startswith("blocks.") and (
                path.endswith(".mlp.gate_proj.weight") or path.endswith(".mlp.up_proj.weight")
            ):
                projections[path.removesuffix(".weight")] = _load_padded_2d(
                    full_name,
                    r0=m0,
                    r1=m1_real,
                    padded_rows=local_mlp,
                    c0=0,
                    c1=VISION_HIDDEN_SIZE,
                    padded_cols=VISION_HIDDEN_SIZE,
                )
            elif sharded and path.startswith("blocks.") and (
                path.endswith(".mlp.gate_proj.bias") or path.endswith(".mlp.up_proj.bias")
            ):
                parameters[path] = _load_padded_1d(full_name, r0=m0, r1=m1_real, padded_rows=local_mlp)
            elif sharded and path.startswith("blocks.") and path.endswith(".mlp.down_proj.weight"):
                projections[path.removesuffix(".weight")] = _load_padded_2d(
                    full_name,
                    r0=0,
                    r1=VISION_HIDDEN_SIZE,
                    padded_rows=VISION_HIDDEN_SIZE,
                    c0=m0,
                    c1=m1_real,
                    padded_cols=local_mlp,
                )
            elif sharded and path in ("merger.gate_proj.weight", "merger.up_proj.weight"):
                projections[path.removesuffix(".weight")] = _load_padded_2d(
                    full_name,
                    r0=g0,
                    r1=g1_real,
                    padded_rows=local_merger,
                    c0=0,
                    c1=VISION_OUT_HIDDEN_SIZE,
                    padded_cols=VISION_OUT_HIDDEN_SIZE,
                )
            elif sharded and path == "merger.down_proj.weight":
                projections[path.removesuffix(".weight")] = _load_padded_2d(
                    full_name,
                    r0=0,
                    r1=VISION_OUT_HIDDEN_SIZE,
                    padded_rows=VISION_OUT_HIDDEN_SIZE,
                    c0=g0,
                    c1=g1_real,
                    padded_cols=local_merger,
                )
            elif attribute == "weight" and isinstance(module.get_submodule(parent), torch.nn.Linear):
                projections[path.removesuffix(".weight")] = loader.load_linear(prefix)
            else:
                parameters[path] = loader.load_tensor(full_name)

        if raw_downsample is None:
            raise ValueError("GLM-5.4 vision checkpoint is missing model.visual.downsample.weight")
        expected_conv = (
            VISION_OUT_HIDDEN_SIZE,
            VISION_HIDDEN_SIZE,
            VISION_SPATIAL_MERGE_SIZE,
            VISION_SPATIAL_MERGE_SIZE,
        )
        if tuple(raw_downsample.shape) != expected_conv:
            raise ValueError(
                f"model.visual.downsample.weight: expected shape {expected_conv}, "
                f"got {tuple(raw_downsample.shape)}"
            )
        # Patch rows are ordered [merge_h, merge_w, channel]. Conv2d stores weights as
        # [out_hidden_size=6144, hidden_size=1024, merge_h=2, merge_w=2]; transpose once to [6144, 4096].
        reshaped = raw_downsample.permute(0, 2, 3, 1).reshape(
            VISION_OUT_HIDDEN_SIZE,
            VISION_HIDDEN_SIZE * VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE,
        ).contiguous()
        del raw_downsample
        downsample = persistent_copy(reshaped)
        del reshaped
        return cls(
            parameters=parameters,
            projections=projections,
            downsample=downsample,
            local_heads=local_heads,
        )


class _Linear(torch.nn.Module):
    def __init__(self, projection, bias=None):
        super().__init__()
        self.projection = projection
        self.bias = bias

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        result = self.projection(source)
        if self.bias is not None:
            result.add_(self.bias)
        return result


class _ReducedLinear(torch.nn.Module):
    """Column-sharded linear followed by TP AllReduce and post-reduce bias."""

    def __init__(self, projection, reduction=None, bias=None):
        super().__init__()
        self.projection = projection
        self.reduction = reduction
        self.bias = bias

    def functional(self, *, session):
        self.projection.functional(session=session)
        if self.reduction is not None:
            self.reduction.functional(session=session)
        return self

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        result = self.projection(source)
        if self.reduction is not None:
            result = self.reduction(result)
        if self.bias is not None:
            result = result + self.bias
        return result


class _Attention(torch.nn.Module):
    def __init__(
        self,
        module,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: dict[str, object],
        *,
        local_heads: int,
        session,
        name: str,
        runtime=None,
        coordinator=None,
        shared=None,
        projection_workspace=None,
        attention_workspace=None,
    ):
        super().__init__()
        self.scratch = scratch
        self.local_heads = int(local_heads)
        self.q_norm = module.q_norm
        self.k_norm = module.k_norm
        self.qkv = prepare_projection(
            scratch.hidden,
            weights["qkv"],
            scratch.qkv,
            session=session,
            name=f"{name}.qkv",
            bias=module.qkv.bias,
            workspace=projection_workspace,
            activation_mode="auto",
        )
        proj_linear = prepare_projection(
            scratch.attention,
            weights["proj"],
            scratch.projected,
            session=session,
            name=f"{name}.proj",
            bias=None if runtime is not None else module.proj.bias,
            workspace=projection_workspace,
            activation_mode="auto",
        )
        proj_reduce = (
            PreparedChunkedAllReduce(
                scratch.projected,
                scratch.reduced,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.proj.reduce",
            )
            if runtime is not None
            else None
        )
        self.proj = _ReducedLinear(
            proj_linear,
            reduction=proj_reduce,
            bias=module.proj.bias if runtime is not None else None,
        )
        self.attention = (
            shared.attention
            if shared is not None
            else PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query),
                session=session,
                workspace=attention_workspace,
                name=name,
            )
        )
        self.owns_attention = shared is None

    def functional(self, *, session):
        self.qkv.functional(session=session)
        self.proj.functional(session=session)
        if self.owns_attention:
            self.attention.functional(session=session)
        self.scratch = None
        return self

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        projected = self.qkv(hidden_states).view(-1, 3, self.local_heads, VISION_HEAD_DIM)
        query, key = apply_rotary_pos_emb_vision(
            self.q_norm(projected[:, 0]),
            self.k_norm(projected[:, 1]),
            *position_embeddings,
        )
        attended = self.attention(
            query.contiguous(),
            key.contiguous(),
            projected[:, 2].contiguous(),
            cu_seqlens,
        )
        return self.proj(attended.view(hidden_states.shape[0], self.local_heads * VISION_HEAD_DIM))


class PreparedVision:
    """Encode packed patches with fixed capacity and device-resident lengths.

    Retains GLM-5.4 RMSNorm (eps 1e-5 across blocks, Q/K norms, post_layernorm,
    and merger LayerNorm), 2D axial rotary embeddings, unclamped SwiGLU, and
    ``6144 x 4096`` spatial-merge downsampling into text hidden width 6144.
    """

    def __init__(
        self,
        module,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: VisionWeights,
        *,
        session,
        name: str = "vision",
        runtime=None,
        coordinator=None,
        projection_workspace=None,
        attention_workspace=None,
    ):
        config = module.config
        expected = dict(
            hidden_size=VISION_HIDDEN_SIZE,
            num_heads=VISION_NUM_HEADS,
            intermediate_size=VISION_INTERMEDIATE_SIZE,
            depth=24,
            out_hidden_size=VISION_OUT_HIDDEN_SIZE,
            projection_intermediate_size=VISION_PROJECTION_INTERMEDIATE_SIZE,
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=VISION_SPATIAL_MERGE_SIZE,
            in_channels=3,
            swiglu_limit=None,
        )
        if any(getattr(config, key) != value for key, value in expected.items()):
            raise ValueError("GLM-5.4 vision geometry differs from the checkpoint contract")
        capacity, device = scratch.hidden.shape[0], scratch.hidden.device
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("GLM-5.4 vision metadata and scratch capacities differ")
        if metadata.num_patches.item() or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("GLM-5.4 vision preparation requires inactive metadata")

        self.module = module
        self.scratch = scratch
        self.metadata = metadata
        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(tensor, requires_grad=False))

        self.patch_embed = _Linear(
            UnquantizedProjection(
                scratch.patches,
                module.patch_embed.proj.weight.flatten(1),
                scratch.hidden,
                session=session,
                name=f"{name}.patch_embed",
            ),
            module.patch_embed.proj.bias,
        )
        module.rotary_pos_emb = Glm54VisionRotaryEmbedding(config).to(device)
        for index, block in enumerate(module.blocks):
            prefix = f"blocks.{index}"
            block.attn = _Attention(
                block.attn,
                scratch,
                metadata,
                {key: weights.projections[f"{prefix}.attn.{key}"] for key in ("qkv", "proj")},
                local_heads=weights.local_heads,
                session=session,
                name=f"{name}.{prefix}.attn",
                runtime=runtime,
                coordinator=coordinator,
                shared=module.blocks[0].attn if index else None,
                projection_workspace=projection_workspace,
                attention_workspace=attention_workspace,
            )
            for key, source, output in (
                ("gate_proj", scratch.hidden, scratch.gate),
                ("up_proj", scratch.hidden, scratch.up),
            ):
                original = getattr(block.mlp, key)
                setattr(
                    block.mlp,
                    key,
                    _Linear(
                        prepare_projection(
                            source,
                            weights.projections[f"{prefix}.mlp.{key}"],
                            output,
                            session=session,
                            name=f"{name}.{prefix}.mlp.{key}",
                            activation_mode="auto",
                            bias=original.bias,
                            workspace=projection_workspace,
                        )
                    ),
                )
            down_orig = block.mlp.down_proj
            down_proj = prepare_projection(
                scratch.gate,
                weights.projections[f"{prefix}.mlp.down_proj"],
                scratch.projected,
                session=session,
                name=f"{name}.{prefix}.mlp.down_proj",
                activation_mode="auto",
                bias=None if runtime is not None else down_orig.bias,
                workspace=projection_workspace,
            )
            down_reduce = (
                PreparedChunkedAllReduce(
                    scratch.projected,
                    scratch.reduced,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.{prefix}.mlp.down_proj.reduce",
                )
                if runtime is not None
                else None
            )
            block.mlp.down_proj = _ReducedLinear(
                down_proj,
                reduction=down_reduce,
                bias=down_orig.bias if runtime is not None else None,
            )

        downsample_in = VISION_HIDDEN_SIZE * VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE
        self.downsample = _Linear(
            prepare_projection(
                scratch.hidden.view(-1, downsample_in),
                weights.downsample,
                scratch.merged,
                session=session,
                name=f"{name}.downsample",
                activation_mode="auto",
                bias=module.downsample.bias,
                workspace=projection_workspace,
            )
        )
        for key, source, output in (
            ("proj", scratch.merged, scratch.output),
            ("gate_proj", scratch.output, scratch.merger_gate),
            ("up_proj", scratch.output, scratch.merger_up),
        ):
            original = getattr(module.merger, key)
            setattr(
                module.merger,
                key,
                _Linear(
                    prepare_projection(
                        source,
                        weights.projections[f"merger.{key}"],
                        output,
                        session=session,
                        name=f"{name}.merger.{key}",
                        activation_mode="auto",
                        bias=original.bias,
                        workspace=projection_workspace,
                    )
                ),
            )
        merger_down_orig = module.merger.down_proj
        merger_down_proj = prepare_projection(
            scratch.merger_gate,
            weights.projections["merger.down_proj"],
            scratch.output,
            session=session,
            name=f"{name}.merger.down_proj",
            activation_mode="auto",
            bias=None if runtime is not None else merger_down_orig.bias,
            workspace=projection_workspace,
        )
        merger_down_reduce = (
            PreparedChunkedAllReduce(
                scratch.output,
                scratch.merger_reduced,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.merger.down_proj.reduce",
            )
            if runtime is not None
            else None
        )
        module.merger.down_proj = _ReducedLinear(
            merger_down_proj,
            reduction=merger_down_reduce,
            bias=merger_down_orig.bias if runtime is not None else None,
        )
        self.capacity = capacity

    def functional(self, *, session):
        self.patch_embed.projection.functional(session=session)
        for block in self.module.blocks:
            block.attn.functional(session=session)
            block.mlp.gate_proj.projection.functional(session=session)
            block.mlp.up_proj.projection.functional(session=session)
            block.mlp.down_proj.functional(session=session)
        self.downsample.projection.functional(session=session)
        for name in ("proj", "gate_proj", "up_proj"):
            getattr(self.module.merger, name).projection.functional(session=session)
        self.module.merger.down_proj.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        module = self.module
        hidden = self.patch_embed(pixels)
        rope = module.rotary_pos_emb(hidden, metadata.position_ids)
        for block in module.blocks:
            hidden = block(hidden, cu_seqlens=metadata.cu_seqlens, position_embeddings=rope)
        hidden = module.post_layernorm(hidden)
        downsample_in = VISION_HIDDEN_SIZE * VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE
        hidden = self.downsample(hidden.view(-1, downsample_in))
        output = module.merger(hidden)
        output.masked_fill_(
            (torch.arange(self.capacity // 4, device=pixels.device) >= metadata.num_patches // 4)[:, None],
            0,
        )
        return output
