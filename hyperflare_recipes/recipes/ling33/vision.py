# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen3VLMoeVision encoder and MLP projector for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

from .config import VisionConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FP32 non-interleaved 2D spatial RoPE matching ``apply_rotary_pos_emb_vision``."""
    if cos.size(-1) * 2 == q.shape[-1]:
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
    q_dtype, k_dtype = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    cf, sf = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    q_out = (qf * cf) + (_rotate_half(qf) * sf)
    k_out = (kf * cf) + (_rotate_half(kf) * sf)
    return q_out.to(q_dtype), k_out.to(k_dtype)


@dataclass(frozen=True)
class VisionMetadata:
    """Packed variable-length vision inputs for CUDA-graphable encoding."""

    interpolation_indices: torch.Tensor  # [patches, 4] int64
    interpolation_weights: torch.Tensor  # [patches, 4] float32
    position_ids: torch.Tensor  # [patches, 2] int64 (h, w)
    cu_seqlens: torch.Tensor  # [images + 1] int32

    @classmethod
    def allocate(
        cls, patches: int, images: int, device: torch.device | str
    ) -> VisionMetadata:
        if patches <= 0 or patches % 4 != 0 or images <= 0:
            raise ValueError(
                "VisionMetadata requires positive images and patches divisible by 4"
            )
        return cls(
            interpolation_indices=torch.zeros(
                (patches, 4), dtype=torch.int64, device=device
            ),
            interpolation_weights=torch.zeros(
                (patches, 4), dtype=torch.float32, device=device
            ),
            position_ids=torch.zeros((patches, 2), dtype=torch.int64, device=device),
            cu_seqlens=torch.zeros((images + 1,), dtype=torch.int32, device=device),
        )


def build_vision_metadata(
    grid_thw: torch.Tensor,
    *,
    num_grid_per_side: int = 48,
    spatial_merge_size: int = 2,
    device: torch.device | str | None = None,
) -> VisionMetadata:
    """Compute exact bilinear ``pos_embed`` indices/weights, 2D spatial coords, and ``cu_seqlens``.

    Matches ``BailingMoeV3VLVisionModel.fast_pos_embed_interpolate`` and ``rot_pos_emb``.
    """
    dev = grid_thw.device if device is None else torch.device(device)
    grid_list = grid_thw.tolist()
    idx_list: list[torch.Tensor] = []
    wt_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    cu = [0]

    for t, h, w in grid_list:
        t, h, w = int(t), int(h), int(w)
        m = spatial_merge_size
        h_div, w_div = h // m, w // m

        h_lin = torch.linspace(
            0, num_grid_per_side - 1, h, dtype=torch.float32, device=dev
        )
        w_lin = torch.linspace(
            0, num_grid_per_side - 1, w, dtype=torch.float32, device=dev
        )
        h_floor = h_lin.to(torch.long)
        w_floor = w_lin.to(torch.long)
        h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
        w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)
        dh = h_lin - h_floor
        dw = w_lin - w_floor

        dh_g, dw_g = torch.meshgrid(dh, dw, indexing="ij")
        hf_g, wf_g = torch.meshgrid(h_floor, w_floor, indexing="ij")
        hc_g, wc_g = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

        w11 = dh_g * dw_g
        w10 = dh_g - w11
        w01 = dw_g - w11
        w00 = 1.0 - dh_g - w01

        h_grid = torch.stack((hf_g, hf_g, hc_g, hc_g), dim=-1)
        w_grid = torch.stack((wf_g, wc_g, wf_g, wc_g), dim=-1)
        indices = (
            (h_grid * num_grid_per_side + w_grid)
            .reshape(h_div, m, w_div, m, 4)
            .permute(0, 2, 1, 3, 4)
            .reshape(-1, 4)
        )
        weights = (
            torch.stack((w00, w01, w10, w11), dim=-1)
            .reshape(h_div, m, w_div, m, 4)
            .permute(0, 2, 1, 3, 4)
            .reshape(-1, 4)
        )
        idx_list.append(indices.repeat(t, 1))
        wt_list.append(weights.repeat(t, 1))

        h_pos = torch.arange(h, dtype=torch.int64, device=dev).view(h, 1).expand(h, w)
        w_pos = torch.arange(w, dtype=torch.int64, device=dev).view(1, w).expand(h, w)
        h_pos = h_pos.reshape(h_div, m, w_div, m).permute(0, 2, 1, 3).reshape(-1)
        w_pos = w_pos.reshape(h_div, m, w_div, m).permute(0, 2, 1, 3).reshape(-1)
        pos_base = torch.stack((h_pos, w_pos), dim=-1)
        pos_list.append(pos_base if t == 1 else pos_base.repeat(t, 1))

        for _ in range(t):
            cu.append(cu[-1] + h * w)

    all_idx = torch.cat(idx_list, dim=0)
    all_wt = torch.cat(wt_list, dim=0)
    all_pos = torch.cat(pos_list, dim=0)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
    return VisionMetadata(all_idx, all_wt, all_pos, cu_t)


@weight_container(
    (
        "norm1_weight",
        "norm1_bias",
        "norm2_weight",
        "norm2_bias",
        "qkv_weight",
        "qkv_bias",
        "proj_weight",
        "proj_bias",
        "fc1_weight",
        "fc1_bias",
        "fc2_weight",
        "fc2_bias",
    )
)
@dataclass(frozen=True)
class VisionBlockWeights:
    norm1_weight: torch.Tensor
    norm1_bias: torch.Tensor
    norm2_weight: torch.Tensor
    norm2_bias: torch.Tensor
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    proj_weight: torch.Tensor
    proj_bias: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor


@weight_container(
    (
        "patch_weight",
        "patch_bias",
        "pos_embed",
        "blocks",
        "merger_norm_weight",
        "merger_norm_bias",
        "linear_proj_0_weight",
        "linear_proj_0_bias",
        "linear_proj_2_weight",
        "linear_proj_2_bias",
    )
)
@dataclass(frozen=True)
class VisionWeights:
    """Replicated BF16 weights for ``model.visual.*`` and top-level ``linear_proj.*``."""

    patch_weight: torch.Tensor  # [1152, 3 * 2 * 16 * 16] = [1152, 1536]
    patch_bias: torch.Tensor  # [1152]
    pos_embed: torch.Tensor  # [2304, 1152]
    blocks: tuple[VisionBlockWeights, ...]  # 27 blocks
    merger_norm_weight: torch.Tensor  # [1152] (pre-shuffle, disable_merger_proj=True)
    merger_norm_bias: torch.Tensor  # [1152]
    linear_proj_0_weight: torch.Tensor  # [4096, 4608]
    linear_proj_0_bias: torch.Tensor  # [4096]
    linear_proj_2_weight: torch.Tensor  # [4096, 4096]
    linear_proj_2_bias: torch.Tensor  # [4096]


class PreparedLingVision:
    """Prepared Qwen3VLMoeVision encoder + ``linear_proj`` backed by ``PreparedVarlenAttention``."""

    def __init__(
        self,
        config: VisionConfig,
        weights: VisionWeights,
        patches: int,
        images: int,
        device: torch.device | str,
        *,
        session,
        name: str = "ling33.vision",
        workspace=None,
    ):
        self.config = config
        self.weights = weights
        self.capacity = int(patches)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.spatial_merge_unit = config.spatial_merge_size**2
        self.merged_hidden_size = config.merged_hidden_size

        rotary_dim = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
                / rotary_dim
            )
        )
        self.inv_freq = persistent_copy(inv_freq)

        q_decl = torch.zeros(
            (patches, self.num_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        k_decl = torch.zeros_like(q_decl)
        v_decl = torch.zeros_like(q_decl)
        o_decl = torch.zeros_like(q_decl)
        cu_decl = torch.zeros((images + 1,), dtype=torch.int32, device=device)

        self.varlen_attn = PreparedVarlenAttention(
            q_decl,
            k_decl,
            v_decl,
            cu_decl,
            o_decl,
            max_seqlen=patches,
            session=session,
            name=f"{name}.varlen",
            workspace=workspace,
        ).functional(session=session)

    def _rot_pos_emb(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [patches, 2] (h, w)
        freqs = torch.einsum("pa,d->pad", position_ids.float(), self.inv_freq)
        return freqs.cos().flatten(1), freqs.sin().flatten(1)

    def __call__(
        self, pixel_values: torch.Tensor, metadata: VisionMetadata
    ) -> torch.Tensor:
        """Encode flattened patches ``[patches, C*T*P*P]`` into language-space embeddings ``[patches // 4, 4096]``."""
        w = self.weights
        x = F.linear(
            pixel_values.to(w.patch_weight.dtype), w.patch_weight, w.patch_bias
        )
        pos_embeds = (
            F.embedding(metadata.interpolation_indices, w.pos_embed)
            * metadata.interpolation_weights.unsqueeze(-1).to(w.pos_embed.dtype)
        ).sum(dim=1)
        x = x + pos_embeds

        cos, sin = self._rot_pos_emb(metadata.position_ids)
        seq_len = x.shape[0]
        cu = metadata.cu_seqlens

        for blk in w.blocks:
            h = F.layer_norm(
                x, (self.hidden_size,), blk.norm1_weight, blk.norm1_bias, 1e-6
            )
            qkv = F.linear(h, blk.qkv_weight, blk.qkv_bias)
            q, k, v = qkv.split(self.hidden_size, dim=-1)
            q = q.reshape(seq_len, self.num_heads, self.head_dim)
            k = k.reshape(seq_len, self.num_heads, self.head_dim)
            v = v.reshape(seq_len, self.num_heads, self.head_dim).contiguous()
            q, k = apply_vision_rope(q, k, cos, sin)
            attn_out = self.varlen_attn(q.contiguous(), k.contiguous(), v, cu)
            attn_out = F.linear(
                attn_out.reshape(seq_len, self.hidden_size),
                blk.proj_weight,
                blk.proj_bias,
            )
            x = x + attn_out

            h2 = F.layer_norm(
                x, (self.hidden_size,), blk.norm2_weight, blk.norm2_bias, 1e-6
            )
            mlp_out = F.linear(
                F.gelu(F.linear(h2, blk.fc1_weight, blk.fc1_bias), approximate="tanh"),
                blk.fc2_weight,
                blk.fc2_bias,
            )
            x = x + mlp_out

        # disable_merger_proj=True: pre-shuffle LayerNorm(1152), reshape to [patches//4, 4608], then linear_proj.
        merged = F.layer_norm(
            x, (self.hidden_size,), w.merger_norm_weight, w.merger_norm_bias, 1e-6
        )
        merged = merged.reshape(-1, self.merged_hidden_size)
        proj = F.gelu(F.linear(merged, w.linear_proj_0_weight, w.linear_proj_0_bias))
        return F.linear(proj, w.linear_proj_2_weight, w.linear_proj_2_bias)


VISION_PATCH_CAPACITIES = (64, 256, 1024, 4096, 16384)


@dataclass(frozen=True)
class VisionInputs:
    """Host-staged vision patch buffers matching Helios vision graph ABI."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = max(VISION_PATCH_CAPACITIES),
        patch_dim: int = 1536,
    ) -> VisionInputs:
        return cls(
            vision_pixel_values=torch.zeros(
                (max_patches, patch_dim), dtype=torch.float32, device=device
            ),
            vision_interpolation_indices=torch.zeros(
                (max_patches, 4), dtype=torch.int64, device=device
            ),
            vision_interpolation_weights=torch.zeros(
                (max_patches, 4), dtype=torch.float32, device=device
            ),
            vision_position_ids=torch.zeros(
                (max_patches, 2), dtype=torch.int64, device=device
            ),
            vision_cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros(1, dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros(1, dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedLingVisionGeneration:
    """Validate host-staged patches, run ``PreparedLingVision``, and publish 4096-wide features."""

    def __init__(
        self,
        encoder: PreparedLingVision,
        inputs: VisionInputs,
        state,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ) -> None:
        from ignition.components.vision_delivery import PreparedFeaturePublication

        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(
            state, inputs, completion, frame, sequence
        )

    def __call__(self) -> None:
        encoder, inputs, state = self.encoder, self.inputs, self.state
        requests, capacity = state.requests, encoder.capacity
        slot = inputs.vision_slot.long().clamp(0, requests.capacity - 1)
        count, offset = inputs.vision_num_patches, inputs.vision_feature_offset
        features = count // 4
        current = (inputs.vision_slot >= 0) & (inputs.vision_slot < requests.capacity)
        current = (
            current
            & (inputs.vision_generation == requests.generation[slot])
            & (requests.status[slot] == 1)
        )
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        valid = valid & (offset >= 0) & (offset + features <= state.arena.shape[1])
        valid = valid & (
            (offset == 0)
            | (
                (state.generation[slot] == inputs.vision_generation)
                & (state.count[slot] == offset)
            )
        )
        valid = (
            valid
            & (inputs.vision_cu_seqlens[0] == 0)
            & (inputs.vision_cu_seqlens[1] == count)
        )
        valid = (
            valid
            & (state.feature_slot >= 0)
            & (state.feature_slot < state.arena.shape[0])
        )
        live = torch.arange(capacity, device=count.device) < count
        pixels = inputs.vision_pixel_values[:capacity]
        interp_indices = inputs.vision_interpolation_indices[:capacity]
        interp_weights = inputs.vision_interpolation_weights[:capacity]
        positions = inputs.vision_position_ids[:capacity]
        num_pos = int(encoder.weights.pos_embed.shape[0])
        valid = valid & (~live[:, None] | torch.isfinite(pixels)).all()
        valid = (
            valid
            & (
                ~live[:, None] | ((interp_indices >= 0) & (interp_indices < num_pos))
            ).all()
        )
        valid = (
            valid
            & (
                ~live[:, None]
                | (
                    torch.isfinite(interp_weights)
                    & (interp_weights >= 0.0)
                    & (interp_weights <= 1.0)
                )
            ).all()
        )
        valid = (
            valid & (~live[:, None] | ((positions >= 0) & (positions < capacity))).all()
        )
        errors = (~valid).to(torch.int32)

        safe_mask = valid & live[:, None]
        safe_pos = torch.where(safe_mask, positions, 0)
        safe_idx = torch.where(safe_mask, interp_indices, 0)
        safe_weights = torch.where(safe_mask, interp_weights, 0.0)

        metadata = VisionMetadata(
            interpolation_indices=safe_idx,
            interpolation_weights=safe_weights,
            position_ids=safe_pos,
            cu_seqlens=torch.where(valid, inputs.vision_cu_seqlens, 0),
        )
        safe_pixels = torch.where(valid & live[:, None], pixels, 0.0).to(torch.bfloat16)
        encoded = encoder(safe_pixels, metadata)
        feature_live = torch.arange(capacity // 4, device=count.device) < features
        finite = (~feature_live[:, None] | torch.isfinite(encoded)).all()
        errors = errors | (~finite).int() * 64
        self.publish(encoded, torch.where(valid, features, 0), errors)
