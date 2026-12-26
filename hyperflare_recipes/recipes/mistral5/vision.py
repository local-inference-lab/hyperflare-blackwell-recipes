# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Pixtral 30-layer vision encoder, weights, and reference evaluator for Mistral 5."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .weights import HostWeightAllocator, HostWeightRegion

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.rotary import apply_cached_rotary, prepare_cached_rotary
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

VISION_WEIGHT_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "model.vision_tower.",
    "model.multi_modal_projector.",
)

VISION_HIDDEN_SIZE = 2048
VISION_INTERMEDIATE_SIZE = 6144
VISION_NUM_LAYERS = 30
VISION_NUM_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN_SIZE // VISION_NUM_HEADS
VISION_NUM_CHANNELS = 3
VISION_PATCH_SIZE = 14
VISION_PATCH_FEATURES = VISION_NUM_CHANNELS * VISION_PATCH_SIZE * VISION_PATCH_SIZE
VISION_MAX_IMAGE_SIZE = 1540
VISION_MAX_PATCHES_PER_SIDE = VISION_MAX_IMAGE_SIZE // VISION_PATCH_SIZE
VISION_MAX_PATCHES = VISION_MAX_PATCHES_PER_SIDE * VISION_MAX_PATCHES_PER_SIDE
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE
VISION_OUT_HIDDEN_SIZE = 3072
VISION_ROPE_THETA = 10000.0
VISION_NORM_EPS = 1e-5
VISION_IMAGE_TOKEN_ID = 10
VISION_IMAGE_BREAK_TOKEN_ID = 12
VISION_IMAGE_END_TOKEN_ID = 13


def _resolve_vision_config_path(root: Path) -> Path | None:
    for filename in ("params.json", "config.json"):
        candidate = root / filename
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True)
class PixtralVisionSpec:
    """Geometry and operator parameters for the Pixtral vision tower and patch-merge adapter."""

    hidden_size: int = VISION_HIDDEN_SIZE
    intermediate_size: int = VISION_INTERMEDIATE_SIZE
    num_hidden_layers: int = VISION_NUM_LAYERS
    num_attention_heads: int = VISION_NUM_HEADS
    num_channels: int = VISION_NUM_CHANNELS
    image_size: int = VISION_MAX_IMAGE_SIZE
    max_image_size: int = VISION_MAX_IMAGE_SIZE
    patch_size: int = VISION_PATCH_SIZE
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE
    rope_theta: float = VISION_ROPE_THETA
    norm_eps: float = VISION_NORM_EPS
    text_hidden_size: int = VISION_OUT_HIDDEN_SIZE
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    projector_gelu_tanh_approximate: bool = True
    mm_projector_id: str = "patch_merge"
    image_token_id: int = VISION_IMAGE_TOKEN_ID
    image_break_token_id: int = VISION_IMAGE_BREAK_TOKEN_ID
    image_end_token_id: int = VISION_IMAGE_END_TOKEN_ID

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("Pixtral vision hidden_size and num_attention_heads must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("Pixtral vision hidden_size must be divisible by num_attention_heads")
        if self.head_dim % 4 != 0:
            raise ValueError("Pixtral 2D rotary attention requires head_dim divisible by 4")
        if self.num_hidden_layers <= 0 or self.intermediate_size <= 0:
            raise ValueError("Pixtral vision layer count and intermediate_size must be positive")
        if self.num_channels <= 0 or self.patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError("Pixtral vision channels, patch_size, and spatial_merge_size must be positive")
        merged_patch = self.patch_size * self.spatial_merge_size
        if self.max_image_size <= 0 or self.max_image_size % merged_patch != 0:
            raise ValueError(
                f"Pixtral max_image_size ({self.max_image_size}) must be a positive multiple of {merged_patch}"
            )
        if self.mm_projector_id != "patch_merge":
            raise ValueError(f"Unsupported Pixtral mm_projector_id: {self.mm_projector_id!r}")
        if self.adapter_bias:
            raise ValueError("Mistral 5 Pixtral vision adapter requires adapter_bias=False")
        if not self.add_pre_mm_projector_layer_norm:
            raise ValueError("Mistral 5 Pixtral vision tower requires add_pre_mm_projector_layer_norm=True")
        if self.text_hidden_size <= 0 or self.norm_eps <= 0.0 or self.rope_theta <= 0.0:
            raise ValueError("Pixtral text_hidden_size, norm_eps, and rope_theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_features(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def patches_per_feature(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def max_patches_per_side(self) -> int:
        return self.max_image_size // self.patch_size

    @property
    def max_patches(self) -> int:
        return self.max_patches_per_side * self.max_patches_per_side

    @property
    def gelu_approximate(self) -> str:
        return "tanh" if self.projector_gelu_tanh_approximate else "none"

    @classmethod
    def from_config(
        cls,
        source: object | None = None,
        *,
        text_hidden_size: int | None = None,
        norm_eps: float | None = None,
    ) -> PixtralVisionSpec:
        """Build a spec from None, PixtralVisionSpec, params.json path/dict, or model config."""
        if source is None:
            return cls(
                text_hidden_size=VISION_OUT_HIDDEN_SIZE if text_hidden_size is None else int(text_hidden_size),
                norm_eps=VISION_NORM_EPS if norm_eps is None else float(norm_eps),
            )
        if isinstance(source, cls):
            return source
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.is_dir():
                params_path = _resolve_vision_config_path(path)
                if params_path is None:
                    raise FileNotFoundError(f"Missing params.json or config.json in {path}")
            else:
                params_path = path
            raw = json.loads(params_path.read_text(encoding="utf-8"))
            return cls.from_config(raw, text_hidden_size=text_hidden_size, norm_eps=norm_eps)
        if isinstance(source, Mapping):
            if "vision_encoder" not in source and isinstance(source.get("vision_config"), Mapping):
                vc = dict(source["vision_config"])
                tc = source["text_config"] if isinstance(source.get("text_config"), Mapping) else {}
                proj_act = str(source.get("projector_hidden_act", vc.get("projector_hidden_act", "gelu_pytorch_tanh")))
                if proj_act not in ("gelu_pytorch_tanh", "gelu"):
                    raise ValueError(f"Unsupported NemoChonk projector_hidden_act: {proj_act!r}")
                img_size = int(vc.get("image_size", VISION_MAX_IMAGE_SIZE))
                source = {
                    "dim": int(tc.get("hidden_size", source.get("hidden_size", VISION_OUT_HIDDEN_SIZE))),
                    "norm_eps": float(tc.get("rms_norm_eps", source.get("rms_norm_eps", VISION_NORM_EPS))),
                    "vision_encoder": {
                        **vc,
                        "image_size": img_size,
                        "max_image_size": int(vc.get("max_image_size", img_size)),
                        "mm_projector_id": str(source.get("mm_projector_id", vc.get("mm_projector_id", "patch_merge"))),
                        "spatial_merge_size": int(source.get("spatial_merge_size", vc.get("spatial_merge_size", VISION_SPATIAL_MERGE_SIZE))),
                        "add_pre_mm_projector_layer_norm": bool(source.get("add_pre_mm_projector_layer_norm", vc.get("add_pre_mm_projector_layer_norm", True))),
                        "adapter_bias": bool(source.get("adapter_bias", vc.get("adapter_bias", False))),
                        "projector_gelu_tanh_approximate": proj_act == "gelu_pytorch_tanh",
                        "image_token_id": int(source.get("image_token_id", vc.get("image_token_id", VISION_IMAGE_TOKEN_ID))),
                        "image_break_token_id": int(source.get("image_break_token_id", vc.get("image_break_token_id", VISION_IMAGE_BREAK_TOKEN_ID))),
                        "image_end_token_id": int(source.get("image_end_token_id", vc.get("image_end_token_id", VISION_IMAGE_END_TOKEN_ID))),
                    },
                }
            if "vision_encoder" in source:
                vision = source["vision_encoder"]
                if not isinstance(vision, Mapping):
                    raise ValueError("params.json vision_encoder must be a JSON object")
                dim = source.get("dim", VISION_OUT_HIDDEN_SIZE) if text_hidden_size is None else text_hidden_size
                eps = source.get("norm_eps", VISION_NORM_EPS) if norm_eps is None else norm_eps
            else:
                vision = source
                dim = VISION_OUT_HIDDEN_SIZE if text_hidden_size is None else text_hidden_size
                eps = VISION_NORM_EPS if norm_eps is None else norm_eps
            return cls(
                hidden_size=int(vision.get("hidden_size", VISION_HIDDEN_SIZE)),
                intermediate_size=int(vision.get("intermediate_size", VISION_INTERMEDIATE_SIZE)),
                num_hidden_layers=int(vision.get("num_hidden_layers", VISION_NUM_LAYERS)),
                num_attention_heads=int(vision.get("num_attention_heads", VISION_NUM_HEADS)),
                num_channels=int(vision.get("num_channels", VISION_NUM_CHANNELS)),
                image_size=int(vision.get("image_size", VISION_MAX_IMAGE_SIZE)),
                max_image_size=int(vision.get("max_image_size", vision.get("image_size", VISION_MAX_IMAGE_SIZE))),
                patch_size=int(vision.get("patch_size", VISION_PATCH_SIZE)),
                spatial_merge_size=int(vision.get("spatial_merge_size", VISION_SPATIAL_MERGE_SIZE)),
                rope_theta=float(vision.get("rope_theta", VISION_ROPE_THETA)),
                norm_eps=float(eps),
                text_hidden_size=int(dim),
                add_pre_mm_projector_layer_norm=bool(vision.get("add_pre_mm_projector_layer_norm", True)),
                adapter_bias=bool(vision.get("adapter_bias", False)),
                projector_gelu_tanh_approximate=bool(vision.get("projector_gelu_tanh_approximate", True)),
                mm_projector_id=str(vision.get("mm_projector_id", "patch_merge")),
                image_token_id=int(vision.get("image_token_id", VISION_IMAGE_TOKEN_ID)),
                image_break_token_id=int(vision.get("image_break_token_id", VISION_IMAGE_BREAK_TOKEN_ID)),
                image_end_token_id=int(vision.get("image_end_token_id", VISION_IMAGE_END_TOKEN_ID)),
            )
        # Duck-typed Mistral5Config or PixtralVisionConfig objects.
        if hasattr(source, "vision") and getattr(source, "vision") is not None:
            vision_obj = getattr(source, "vision")
            dim = getattr(source, "dim", VISION_OUT_HIDDEN_SIZE) if text_hidden_size is None else text_hidden_size
            eps = getattr(source, "norm_eps", VISION_NORM_EPS) if norm_eps is None else norm_eps
        else:
            vision_obj = source
            dim = (
                getattr(vision_obj, "text_hidden_size", VISION_OUT_HIDDEN_SIZE)
                if text_hidden_size is None
                else text_hidden_size
            )
            eps = getattr(vision_obj, "norm_eps", VISION_NORM_EPS) if norm_eps is None else norm_eps
        return cls(
            hidden_size=int(getattr(vision_obj, "hidden_size")),
            intermediate_size=int(getattr(vision_obj, "intermediate_size")),
            num_hidden_layers=int(getattr(vision_obj, "num_hidden_layers")),
            num_attention_heads=int(getattr(vision_obj, "num_attention_heads")),
            num_channels=int(getattr(vision_obj, "num_channels", VISION_NUM_CHANNELS)),
            image_size=int(getattr(vision_obj, "image_size", VISION_MAX_IMAGE_SIZE)),
            max_image_size=int(
                getattr(vision_obj, "max_image_size", getattr(vision_obj, "image_size", VISION_MAX_IMAGE_SIZE))
            ),
            patch_size=int(getattr(vision_obj, "patch_size", VISION_PATCH_SIZE)),
            spatial_merge_size=int(getattr(vision_obj, "spatial_merge_size", VISION_SPATIAL_MERGE_SIZE)),
            rope_theta=float(getattr(vision_obj, "rope_theta", VISION_ROPE_THETA)),
            norm_eps=float(eps),
            text_hidden_size=int(dim),
            add_pre_mm_projector_layer_norm=bool(getattr(vision_obj, "add_pre_mm_projector_layer_norm", True)),
            adapter_bias=bool(getattr(vision_obj, "adapter_bias", False)),
            projector_gelu_tanh_approximate=bool(getattr(vision_obj, "projector_gelu_tanh_approximate", True)),
            mm_projector_id=str(getattr(vision_obj, "mm_projector_id", "patch_merge")),
            image_token_id=int(getattr(vision_obj, "image_token_id", VISION_IMAGE_TOKEN_ID)),
            image_break_token_id=int(getattr(vision_obj, "image_break_token_id", VISION_IMAGE_BREAK_TOKEN_ID)),
            image_end_token_id=int(getattr(vision_obj, "image_end_token_id", VISION_IMAGE_END_TOKEN_ID)),
        )


def pack_pixtral_image_patches(
    image: torch.Tensor,
    *,
    patch_size: int = VISION_PATCH_SIZE,
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one CHW image into 2x2 spatial merge-block order matching the Helios Pixtral ABI.

    Args:
        image: Float tensor of shape ``(C, H, W)`` where ``H`` and ``W`` are positive multiples
            of ``patch_size * spatial_merge_size``.
        patch_size: Patch edge length in pixels.
        spatial_merge_size: Merge block edge length in patches.

    Returns:
        Tuple ``(pixel_values, position_ids)`` with ``pixel_values`` of shape
        ``(num_patches, C * patch_size * patch_size)`` ordered as ``(bh, bw, dh, dw)`` and
        ``position_ids`` of shape ``(num_patches, 2)`` int64 storing ``(row, col)``.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected CHW image tensor, got shape {tuple(image.shape)}")
    channels, height, width = image.shape
    block_pixels = patch_size * spatial_merge_size
    if height <= 0 or width <= 0 or height % block_pixels != 0 or width % block_pixels != 0:
        raise ValueError(
            f"Image shape {(height, width)} must be positive multiples of {block_pixels}"
        )
    merged_h = height // block_pixels
    merged_w = width // block_pixels
    m = spatial_merge_size
    patches = (
        image.reshape(channels, merged_h, m, patch_size, merged_w, m, patch_size)
        .permute(1, 4, 2, 5, 0, 3, 6)
        .reshape(merged_h * merged_w * m * m, channels * patch_size * patch_size)
        .contiguous()
    )
    bh = torch.arange(merged_h, dtype=torch.int64, device=image.device)
    bw = torch.arange(merged_w, dtype=torch.int64, device=image.device)
    dh = torch.arange(m, dtype=torch.int64, device=image.device)
    dw = torch.arange(m, dtype=torch.int64, device=image.device)
    rows = (bh[:, None] * m + dh[None, :]).reshape(merged_h, 1, m, 1).expand(merged_h, merged_w, m, m)
    cols = (bw[:, None] * m + dw[None, :]).reshape(1, merged_w, 1, m).expand(merged_h, merged_w, m, m)
    positions = torch.stack((rows, cols), dim=-1).reshape(-1, 2).contiguous()
    return patches, positions


def precompute_freqs_cis_2d(
    dim: int,
    height: int,
    width: int,
    theta: float,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute complex 2D Pixtral rotary factors of shape ``(height, width, dim // 2)``."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    h = torch.arange(height, dtype=torch.float32, device=device)
    w = torch.arange(width, dtype=torch.float32, device=device)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        (
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ),
        dim=-1,
    )
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def build_pixtral_rotary_cache(
    spec: PixtralVisionSpec,
    device: torch.device | str,
) -> torch.Tensor:
    """Build persistent FlashInfer ``[max_h * max_w, head_dim]`` FP32 cos/sin cache."""
    max_side = spec.max_patches_per_side
    freqs_real = torch.view_as_real(
        precompute_freqs_cis_2d(
            dim=spec.head_dim,
            height=max_side,
            width=max_side,
            theta=spec.rope_theta,
            device=device,
        )
    )
    # FlashInfer expects [num_positions, head_dim] laid out as [cos(0..d/2-1), sin(0..d/2-1)].
    cos_sin = torch.cat((freqs_real[..., 0], freqs_real[..., 1]), dim=-1).reshape(
        max_side * max_side, spec.head_dim
    )
    out = persistent_copy(cos_sin.contiguous())
    record_numeric_tensor(out)
    return out


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(
        cls,
        patches: int,
        images: int = 1,
        device: torch.device | str = "cuda",
        *,
        patches_per_feature: int = VISION_PATCHES_PER_FEATURE,
    ) -> VisionMetadata:
        if patches <= 0 or patches % patches_per_feature != 0 or images <= 0:
            raise ValueError(
                f"Pixtral vision requires positive image capacity and patch capacity divisible by {patches_per_feature}"
            )
        return cls(
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(images + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


def _resolve_vision_shard(
    spec: PixtralVisionSpec,
    shard: TensorParallelShard | None,
) -> TensorParallelShard:
    """Validate that ``spec`` attention heads and MLP width divide evenly across ``shard.world_size``."""
    active = TensorParallelShard(0, 1) if shard is None else shard
    if not isinstance(active, TensorParallelShard):
        raise TypeError(f"Pixtral vision shard must be a TensorParallelShard, got {type(active).__name__}")
    world_size = active.world_size
    if spec.num_attention_heads % world_size != 0:
        raise ValueError(
            f"Pixtral vision num_attention_heads ({spec.num_attention_heads}) "
            f"must be divisible by world_size ({world_size})"
        )
    if spec.intermediate_size % world_size != 0:
        raise ValueError(
            f"Pixtral vision intermediate_size ({spec.intermediate_size}) "
            f"must be divisible by world_size ({world_size})"
        )
    return active


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    normalized: torch.Tensor
    qkv: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    mlp: MLPScratch
    merged: torch.Tensor
    adapter_hidden: torch.Tensor
    output: torch.Tensor
    num_heads: int = VISION_NUM_HEADS
    head_dim: int = VISION_HEAD_DIM
    patches_per_feature: int = VISION_PATCHES_PER_FEATURE
    reduced: torch.Tensor | None = None
    world_size: int = 1

    @classmethod
    def allocate(
        cls,
        patches: int,
        device: torch.device | str,
        *,
        spec: PixtralVisionSpec | None = None,
        shard: TensorParallelShard | None = None,
    ) -> VisionScratch:
        cfg = PixtralVisionSpec() if spec is None else spec
        active_shard = _resolve_vision_shard(cfg, shard)
        ws = active_shard.world_size
        local_heads = cfg.num_attention_heads // ws
        local_hidden = local_heads * cfg.head_dim
        local_inter = cfg.intermediate_size // ws

        m2 = cfg.patches_per_feature
        if patches <= 0 or patches % m2 != 0:
            raise ValueError(f"Pixtral vision patch capacity must be positive and divisible by {m2}")
        merged_tokens = patches // m2

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        return cls(
            patches=zeros(patches, cfg.patch_features),
            hidden=zeros(patches, cfg.hidden_size),
            normalized=zeros(patches, cfg.hidden_size),
            qkv=zeros(patches, 3 * local_hidden),
            attention=zeros(patches, local_hidden),
            projected=zeros(patches, cfg.hidden_size),
            mlp=MLPScratch.allocate(patches, cfg.hidden_size, local_inter, device),
            merged=zeros(merged_tokens, cfg.hidden_size),
            adapter_hidden=zeros(merged_tokens, cfg.text_hidden_size),
            output=zeros(merged_tokens, cfg.text_hidden_size),
            num_heads=local_heads,
            head_dim=cfg.head_dim,
            patches_per_feature=m2,
            reduced=zeros(patches, cfg.hidden_size) if ws > 1 else None,
            world_size=ws,
        )

    @property
    def query(self) -> torch.Tensor:
        return self.qkv.view(-1, 3, self.num_heads, self.head_dim)[:, 0]

    @property
    def key(self) -> torch.Tensor:
        return self.qkv.view(-1, 3, self.num_heads, self.head_dim)[:, 1]

    @property
    def value(self) -> torch.Tensor:
        return self.qkv.view(-1, 3, self.num_heads, self.head_dim)[:, 2]

    def rows(self, patches: int) -> VisionScratch:
        m2 = self.patches_per_feature
        if patches <= 0 or patches % m2 != 0 or patches > self.patches.shape[0]:
            raise ValueError("Pixtral vision scratch view exceeds capacity or is not merge-aligned")
        merged_tokens = patches // m2
        return VisionScratch(
            patches=self.patches[:patches],
            hidden=self.hidden[:patches],
            normalized=self.normalized[:patches],
            qkv=self.qkv[:patches],
            attention=self.attention[:patches],
            projected=self.projected[:patches],
            mlp=self.mlp.rows(patches),
            merged=self.merged[:merged_tokens],
            adapter_hidden=self.adapter_hidden[:merged_tokens],
            output=self.output[:merged_tokens],
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            patches_per_feature=m2,
            reduced=None if self.reduced is None else self.reduced[:patches],
            world_size=self.world_size,
        )


@weight_container(("attention_norm", "qkv", "wo", "ffn_norm", "mlp"))
@dataclass(frozen=True)
class PixtralLayerWeights:
    attention_norm: torch.Tensor
    qkv: torch.Tensor
    wo: torch.Tensor
    ffn_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(
    (
        "patch_conv",
        "ln_pre",
        "layers",
        "pre_mm_projector_norm",
        "patch_merger",
        "adapter_w_in",
        "adapter_w_out",
    )
)
@dataclass(frozen=True)
class PixtralVisionWeights:
    """Persistent BF16 weights for the Pixtral vision tower, patch merger, and adapter."""

    spec: PixtralVisionSpec
    patch_conv: torch.Tensor
    ln_pre: torch.Tensor
    layers: tuple[PixtralLayerWeights, ...]
    pre_mm_projector_norm: torch.Tensor
    patch_merger: torch.Tensor
    adapter_w_in: torch.Tensor
    adapter_w_out: torch.Tensor
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    mapped_host_bytes: int = 0

    @staticmethod
    def _host_slab_bytes(cfg: PixtralVisionSpec, active_shard: TensorParallelShard) -> int:
        h = cfg.hidden_size
        inter = cfg.intermediate_size
        m2 = cfg.patches_per_feature
        h0, h1 = active_shard.partition(h, alignment=cfg.head_dim)
        m0, m1 = active_shard.partition(inter)
        local_h = h1 - h0
        local_m = m1 - m0
        bf16 = torch.bfloat16.itemsize
        shapes = [
            (h, cfg.patch_features),
            *(
                shape
                for _ in range(cfg.num_hidden_layers)
                for shape in (
                    (3 * local_h, h),
                    (h, local_h),
                    (2 * local_m, h),
                    (h, local_m),
                )
            ),
            (h, h * m2),
            (cfg.text_hidden_size, h),
            (cfg.text_hidden_size, cfg.text_hidden_size),
        ]
        offset = 0
        for shape in shapes:
            start = ((offset + 255) // 256) * 256
            offset = start + math.prod(shape) * bf16
        return max(256, offset)

    @classmethod
    def _assemble(
        cls,
        read_slice: Callable[
            [str, tuple[int, ...], tuple[slice, ...] | None, tuple[int, ...]],
            torch.Tensor,
        ],
        device: torch.device | str,
        *,
        cfg: PixtralVisionSpec,
        active_shard: TensorParallelShard,
        host_allocator: HostWeightAllocator | None = None,
    ) -> PixtralVisionWeights:
        target_device = torch.device(device)
        before = allocated_tensor_bytes(target_device) if target_device.type == "cuda" else 0

        host_region: HostWeightRegion | None = None
        host_bytes_cpu: torch.Tensor | None = None
        host_bytes_dev: torch.Tensor | None = None
        host_cursor = 0
        if host_allocator is not None:
            slab_bytes = cls._host_slab_bytes(cfg, active_shard)
            host_region = host_allocator("mistral5.vision_weights", (slab_bytes,), torch.uint8)
            host_bytes_cpu = host_region.host_view.view(torch.uint8).reshape(-1)
            host_bytes_dev = host_region.device_view.view(torch.uint8).reshape(-1)

        def take_host_pair(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal host_cursor
            assert host_bytes_cpu is not None and host_bytes_dev is not None
            nbytes = math.prod(shape) * dtype.itemsize
            start = ((host_cursor + 255) // 256) * 256
            end = start + nbytes
            if end > host_bytes_dev.numel():
                raise ValueError(f"vision host slab overflow: {end} > {host_bytes_dev.numel()}")
            host_cursor = end
            return (
                host_bytes_cpu[start:end].view(dtype).view(shape),
                host_bytes_dev[start:end].view(dtype).view(shape),
            )

        def copy_persistent(tensor: torch.Tensor) -> torch.Tensor:
            if host_region is not None and tensor.ndim >= 2:
                host_dst, dev_dst = take_host_pair(tuple(tensor.shape), tensor.dtype)
                if tensor.device.type == "cpu":
                    host_dst.copy_(tensor)
                else:
                    dev_dst.copy_(tensor)
                record_numeric_tensor(dev_dst)
                return dev_dst
            dest = persistent_empty(tuple(tensor.shape), tensor.dtype, target_device)
            dest.copy_(tensor)
            record_numeric_tensor(dest)
            return dest

        def cat_persistent(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            total_rows = sum(t.shape[0] for t in tensors)
            cols = tensors[0].shape[1]
            if host_region is not None:
                host_dst, dev_dst = take_host_pair((total_rows, cols), tensors[0].dtype)
                offset = 0
                for t in tensors:
                    if t.device.type == "cpu":
                        host_dst.narrow(0, offset, t.shape[0]).copy_(t)
                    else:
                        dev_dst.narrow(0, offset, t.shape[0]).copy_(t)
                    offset += t.shape[0]
                record_numeric_tensor(dev_dst)
                return dev_dst
            dest = persistent_empty((total_rows, cols), tensors[0].dtype, target_device)
            offset = 0
            for t in tensors:
                dest.narrow(0, offset, t.shape[0]).copy_(t)
                offset += t.shape[0]
            record_numeric_tensor(dest)
            return dest

        h = cfg.hidden_size
        inter = cfg.intermediate_size
        m2 = cfg.patches_per_feature
        ws = active_shard.world_size
        h0, h1 = active_shard.partition(h, alignment=cfg.head_dim)
        m0, m1 = active_shard.partition(inter)
        local_h = h1 - h0
        local_m = m1 - m0
        row_h = (slice(h0, h1), slice(None)) if ws > 1 else None
        col_h = (slice(None), slice(h0, h1)) if ws > 1 else None
        row_m = (slice(m0, m1), slice(None)) if ws > 1 else None
        col_m = (slice(None), slice(m0, m1)) if ws > 1 else None

        patch_shape = (h, cfg.num_channels, cfg.patch_size, cfg.patch_size)
        patch_conv_4d = read_slice("vision_encoder.patch_conv.weight", patch_shape, None, patch_shape)
        patch_conv = copy_persistent(patch_conv_4d.reshape(h, cfg.patch_features))
        ln_pre = copy_persistent(read_slice("vision_encoder.ln_pre.weight", (h,), None, (h,)))

        layers: list[PixtralLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            prefix = f"vision_encoder.transformer.layers.{idx}"
            attention_norm = copy_persistent(read_slice(f"{prefix}.attention_norm.weight", (h,), None, (h,)))
            wq = read_slice(f"{prefix}.attention.wq.weight", (h, h), row_h, (local_h, h))
            wk = read_slice(f"{prefix}.attention.wk.weight", (h, h), row_h, (local_h, h))
            wv = read_slice(f"{prefix}.attention.wv.weight", (h, h), row_h, (local_h, h))
            qkv = cat_persistent((wq, wk, wv))
            wo = copy_persistent(read_slice(f"{prefix}.attention.wo.weight", (h, h), col_h, (h, local_h)))
            ffn_norm = copy_persistent(read_slice(f"{prefix}.ffn_norm.weight", (h,), None, (h,)))
            w1 = read_slice(f"{prefix}.feed_forward.w1.weight", (inter, h), row_m, (local_m, h))
            w3 = read_slice(f"{prefix}.feed_forward.w3.weight", (inter, h), row_m, (local_m, h))
            gate_up = cat_persistent((w1, w3))
            down = copy_persistent(read_slice(f"{prefix}.feed_forward.w2.weight", (h, inter), col_m, (h, local_m)))
            layers.append(
                PixtralLayerWeights(
                    attention_norm=attention_norm,
                    qkv=qkv,
                    wo=wo,
                    ffn_norm=ffn_norm,
                    mlp=MLPWeights(gate_up=gate_up, down=down),
                )
            )

        pre_mm_projector_norm = copy_persistent(read_slice("pre_mm_projector_norm.weight", (h,), None, (h,)))

        # Checkpoint stores patch_merger columns in F.unfold channel-major order [hidden, dh, dw].
        # Helios delivers patches in 2x2 spatial merge-block order [dh, dw, hidden]; permute once
        # at load time so patch merging runs as a single contiguous GEMM with no runtime transpose.
        raw_merger = read_slice("patch_merger.merging_layer.weight", (h, h * m2), None, (h, h * m2))
        permuted_merger = raw_merger.view(h, h, m2).permute(0, 2, 1).reshape(h, h * m2).contiguous()
        patch_merger = copy_persistent(permuted_merger)

        adapter_w_in = copy_persistent(
            read_slice(
                "vision_language_adapter.w_in.weight",
                (cfg.text_hidden_size, h),
                None,
                (cfg.text_hidden_size, h),
            )
        )
        adapter_w_out = copy_persistent(
            read_slice(
                "vision_language_adapter.w_out.weight",
                (cfg.text_hidden_size, cfg.text_hidden_size),
                None,
                (cfg.text_hidden_size, cfg.text_hidden_size),
            )
        )

        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
            allocated = allocated_tensor_bytes(target_device) - before
        else:
            tensors = [
                patch_conv,
                ln_pre,
                pre_mm_projector_norm,
                patch_merger,
                adapter_w_in,
                adapter_w_out,
                *(
                    tensor
                    for layer in layers
                    for tensor in (
                        layer.attention_norm,
                        layer.qkv,
                        layer.wo,
                        layer.ffn_norm,
                        layer.mlp.gate_up,
                        layer.mlp.down,
                    )
                ),
            ]
            allocated = sum(t.numel() * t.element_size() for t in tensors)

        return cls(
            spec=cfg,
            patch_conv=patch_conv,
            ln_pre=ln_pre,
            layers=tuple(layers),
            pre_mm_projector_norm=pre_mm_projector_norm,
            patch_merger=patch_merger,
            adapter_w_in=adapter_w_in,
            adapter_w_out=adapter_w_out,
            allocated_bytes=allocated,
            shard=active_shard,
            mapped_host_bytes=0 if host_region is None else int(host_region.nbytes),
        )

    @classmethod
    def from_reader(
        cls,
        read_tensor: Callable[[str], torch.Tensor],
        device: torch.device | str,
        *,
        spec: PixtralVisionSpec | None = None,
        shard: TensorParallelShard | None = None,
    ) -> PixtralVisionWeights:
        """Assemble persistent fused BF16 weights from a name -> tensor reader."""
        cfg = PixtralVisionSpec() if spec is None else spec
        active_shard = _resolve_vision_shard(cfg, shard)

        def read_slice(
            name: str,
            full_shape: tuple[int, ...],
            extent: tuple[slice, ...] | None,
            local_shape: tuple[int, ...],
        ) -> torch.Tensor:
            tensor = read_tensor(name)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"{name}: expected torch.bfloat16, got {tensor.dtype}")
            if tuple(tensor.shape) != full_shape:
                raise ValueError(f"{name}: expected shape {full_shape}, got {tuple(tensor.shape)}")
            sliced = tensor if extent is None else tensor[extent]
            if tuple(sliced.shape) != local_shape:
                raise ValueError(f"{name}: expected local shape {local_shape}, got {tuple(sliced.shape)}")
            return sliced

        return cls._assemble(read_slice, device, cfg=cfg, active_shard=active_shard)

    @classmethod
    def load(
        cls,
        loader: Any,
        *,
        spec: object | None = None,
        shard: TensorParallelShard | None = None,
        host_allocator: HostWeightAllocator | None = None,
    ) -> PixtralVisionWeights:
        """Load persistent vision weights through a DirectWeightLoader instance."""
        cfg = PixtralVisionSpec.from_config(spec)
        active_shard = _resolve_vision_shard(cfg, shard)
        sources = getattr(loader, "_sources", None)
        if isinstance(sources, Mapping) and "model.vision_tower.patch_conv.weight" in sources:
            from .exl3 import load_hf_vision_weights

            return load_hf_vision_weights(
                loader,
                cfg=cfg,
                active_shard=active_shard,
                host_allocator=host_allocator,
            )

        def read_slice(
            name: str,
            full_shape: tuple[int, ...],
            extent: tuple[slice, ...] | None,
            local_shape: tuple[int, ...],
        ) -> torch.Tensor:
            if isinstance(sources, Mapping) and name in sources:
                source_shape = tuple(sources[name].shape)
                if source_shape != full_shape:
                    raise ValueError(f"{name}: expected shape {full_shape}, got {source_shape}")
            if extent is None:
                tensor = loader.load_tensor(name, temporary=True)
            else:
                tensor = loader.load_tensor(name, extent=extent, temporary=True)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"{name}: expected torch.bfloat16, got {tensor.dtype}")
            if tuple(tensor.shape) != local_shape:
                raise ValueError(f"{name}: expected local shape {local_shape}, got {tuple(tensor.shape)}")
            return tensor

        return cls._assemble(read_slice, loader.device, cfg=cfg, active_shard=active_shard, host_allocator=host_allocator)


def _resolve_vision_shard_map(checkpoint_dir: Path) -> dict[str, Path]:
    """Return ``tensor_name -> shard_path`` for every Pixtral vision tensor in ``checkpoint_dir``."""
    from safetensors import safe_open

    for index_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        index_path = checkpoint_dir / index_name
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            mapping = {
                name: checkpoint_dir / shard
                for name, shard in weight_map.items()
                if name.startswith(VISION_WEIGHT_PREFIXES)
            }
            if mapping:
                return mapping

    candidates = sorted(checkpoint_dir.glob("consolidated*.safetensors"))
    if not candidates:
        candidates = sorted(checkpoint_dir.glob("*.safetensors"))
    mapping: dict[str, Path] = {}
    for shard_path in candidates:
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.startswith(VISION_WEIGHT_PREFIXES):
                    mapping[name] = shard_path
    if not mapping:
        raise FileNotFoundError(f"No Pixtral vision safetensors found in {checkpoint_dir}")
    return mapping


def _expected_vision_tensor_names(spec: PixtralVisionSpec) -> set[str]:
    names = {
        "vision_encoder.patch_conv.weight",
        "vision_encoder.ln_pre.weight",
        "pre_mm_projector_norm.weight",
        "patch_merger.merging_layer.weight",
        "vision_language_adapter.w_in.weight",
        "vision_language_adapter.w_out.weight",
    }
    for idx in range(spec.num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{idx}"
        names.update(
            (
                f"{prefix}.attention_norm.weight",
                f"{prefix}.attention.wq.weight",
                f"{prefix}.attention.wk.weight",
                f"{prefix}.attention.wv.weight",
                f"{prefix}.attention.wo.weight",
                f"{prefix}.ffn_norm.weight",
                f"{prefix}.feed_forward.w1.weight",
                f"{prefix}.feed_forward.w2.weight",
                f"{prefix}.feed_forward.w3.weight",
            )
        )
    return names


def _resolve_vision_tensor_shards_and_reader(
    cfg: PixtralVisionSpec,
    shard_map: Mapping[str, Path],
    root: Path,
):
    """Validate expected Pixtral vision tensors against consolidated or HF/EXL3 ``shard_map``."""
    expected = _expected_vision_tensor_names(cfg)
    if "vision_encoder.patch_conv.weight" in shard_map:
        missing = sorted(expected - shard_map.keys())
        if missing:
            raise KeyError(f"Missing Pixtral vision tensors in {root}: {missing[:5]}")
        unique_shards = sorted({shard_map[name] for name in expected})

        def read_consolidated(name: str, handles: Mapping[Path, Any]) -> torch.Tensor:
            return handles[shard_map[name]].get_tensor(name)

        return unique_shards, read_consolidated

    from hyperflare_recipes.components.exl3_mul1 import dequantize_mul1_linear
    from .exl3 import _map_consolidated_vision_name_to_hf

    needed_shards: set[Path] = set()
    missing: list[str] = []
    resolved: dict[str, tuple[str, str]] = {}
    for name in sorted(expected):
        hf_target, is_linear = _map_consolidated_vision_name_to_hf(name)
        if hf_target in shard_map:
            resolved[name] = ("dense", hf_target)
            needed_shards.add(shard_map[hf_target])
        elif is_linear and f"{hf_target}.weight" in shard_map:
            wkey = f"{hf_target}.weight"
            resolved[name] = ("dense", wkey)
            needed_shards.add(shard_map[wkey])
        elif is_linear and all(f"{hf_target}.{s}" in shard_map for s in ("trellis", "suh", "svh", "mul1")):
            resolved[name] = ("exl3", hf_target)
            for s in ("trellis", "suh", "svh", "mul1"):
                needed_shards.add(shard_map[f"{hf_target}.{s}"])
        else:
            missing.append(name)
    if missing:
        raise KeyError(f"Missing Pixtral vision tensors in {root}: {missing[:5]}")

    def read_hf_or_exl3(name: str, handles: Mapping[Path, Any]) -> torch.Tensor:
        kind, key = resolved[name]
        if kind == "dense":
            t = handles[shard_map[key]].get_tensor(key)
            return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)
        return dequantize_mul1_linear(
            handles[shard_map[f"{key}.trellis"]].get_tensor(f"{key}.trellis"),
            handles[shard_map[f"{key}.suh"]].get_tensor(f"{key}.suh"),
            handles[shard_map[f"{key}.svh"]].get_tensor(f"{key}.svh"),
            mul1=handles[shard_map[f"{key}.mul1"]].get_tensor(f"{key}.mul1"),
            name=key,
            out_dtype=torch.bfloat16,
        )

    return sorted(needed_shards), read_hf_or_exl3


def load_vision_weights(
    checkpoint_dir: str | Path,
    device: torch.device | str,
    *,
    spec: object | None = None,
    shard: TensorParallelShard | None = None,
) -> PixtralVisionWeights:
    """Load real Pixtral BF16 weights directly from ``consolidated-*.safetensors``."""
    from contextlib import ExitStack
    from safetensors import safe_open

    root = Path(checkpoint_dir).expanduser().resolve()
    cfg_path = _resolve_vision_config_path(root) if spec is None else None
    cfg = PixtralVisionSpec.from_config(cfg_path if cfg_path is not None else spec)
    active_shard = _resolve_vision_shard(cfg, shard)

    shard_map = _resolve_vision_shard_map(root)
    unique_shards, reader_fn = _resolve_vision_tensor_shards_and_reader(cfg, shard_map, root)
    with ExitStack() as stack:
        handles = {
            shard_path: stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
            for shard_path in unique_shards
        }
        return PixtralVisionWeights.from_reader(
            lambda name: reader_fn(name, handles),
            device,
            spec=cfg,
            shard=active_shard,
        )


class _PreparedPixtralBlock:
    def __init__(
        self,
        layer_weights: PixtralLayerWeights,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        spec: PixtralVisionSpec,
        *,
        session: Any,
        name: str,
        shared_attention: PreparedVarlenAttention | None,
        attention_workspace: Any,
        reduce: Any = None,
    ) -> None:
        self.spec = spec
        self.local_num_heads = scratch.num_heads
        self.local_hidden_size = scratch.num_heads * spec.head_dim
        self.reduce = reduce
        self.attention_norm: Any = PreparedRMSNorm(
            scratch.hidden,
            layer_weights.attention_norm,
            scratch.normalized,
            eps=spec.norm_eps,
            session=session,
            name=f"{name}.attention_norm",
        )
        self.qkv = UnquantizedProjection(
            scratch.normalized,
            layer_weights.qkv,
            scratch.qkv,
            session=session,
            name=f"{name}.qkv",
        )
        if shared_attention is None:
            self.attention = PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query),
                session=session,
                workspace=attention_workspace,
                name=f"{name}.attention",
            )
            self.owns_attention = True
        else:
            self.attention = shared_attention
            self.owns_attention = False
        self.wo = UnquantizedProjection(
            scratch.attention,
            layer_weights.wo,
            scratch.projected,
            session=session,
            name=f"{name}.wo",
        )
        self.ffn_norm: Any = PreparedRMSNorm(
            scratch.hidden,
            layer_weights.ffn_norm,
            scratch.normalized,
            eps=spec.norm_eps,
            session=session,
            name=f"{name}.ffn_norm",
        )
        self.mlp = PreparedMLP(
            scratch.normalized,
            layer_weights.mlp,
            scratch.mlp.gate_up,
            scratch.mlp.intermediate,
            scratch.mlp.output,
            session=session,
            name=f"{name}.mlp",
            workspace=attention_workspace,
            round_silu=False,
        )

    def functional(self, *, session: Any) -> _PreparedPixtralBlock:
        self.attention_norm = self.attention_norm.functional()
        self.qkv.functional(session=session)
        if self.owns_attention:
            self.attention.functional(session=session)
        self.wo.functional(session=session)
        self.ffn_norm = self.ffn_norm.functional()
        self.mlp.functional(session=session)
        return self

    def __call__(
        self,
        hidden: torch.Tensor,
        *,
        rotary_cache: torch.Tensor,
        flat_positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        scratch: VisionScratch | None,
    ) -> torch.Tensor:
        capacity = hidden.shape[0]
        normed = self.attention_norm(hidden)
        qkv = self.qkv(normed).view(capacity, 3, self.local_num_heads, self.spec.head_dim)
        query, key, value = qkv.unbind(1)
        apply_cached_rotary(query, key, rotary_cache, flat_positions, query, key, True)
        if scratch is not None:
            scratch.attention.zero_()
        attended = self.attention(query, key, value, cu_seqlens)
        attn_out = self.wo(attended.view(capacity, self.local_hidden_size))
        if self.reduce is not None:
            attn_out = self.reduce(attn_out)
        if scratch is not None:
            hidden.add_(attn_out)
        else:
            hidden = hidden + attn_out
        ffn_normed = self.ffn_norm(hidden)
        mlp_out = self.mlp(ffn_normed)
        if self.reduce is not None:
            mlp_out = self.reduce(mlp_out)
        if scratch is not None:
            hidden.add_(mlp_out)
        else:
            hidden = hidden + mlp_out
        return hidden


class PreparedPixtralVisionEncoder:
    """Encode packed 2x2 merge-block Pixtral patches into language embeddings at fixed capacity.

    Accepts ``pixels`` of shape ``(capacity, 588)`` (BF16 or FP32) and ``metadata`` with
    ``(row, col)`` patch coordinates in ``[0, max_patches_per_side)`` and cumulative sequence
    lengths ``cu_seqlens``. Call ``functional(session=session)`` before compiling or capturing
    CUDA graphs so intermediate buffers become compiler-managed graph-pool temporaries.
    """

    def __init__(
        self,
        weights: PixtralVisionWeights,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        *,
        session: Any,
        name: str = "vision",
        attention_workspace: Any = None,
        rotary_cache: torch.Tensor | None = None,
        runtime: Any = None,
        coordinator: Any = None,
    ) -> None:
        cfg = weights.spec
        active_shard = _resolve_vision_shard(cfg, weights.shard)
        world_size = active_shard.world_size
        local_heads = cfg.num_attention_heads // world_size
        local_hidden = local_heads * cfg.head_dim
        local_inter = cfg.intermediate_size // world_size
        capacity = scratch.patches.shape[0]
        device = scratch.patches.device
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("Pixtral vision metadata and scratch capacities differ")
        if metadata.num_patches.item() != 0 or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("Pixtral vision preparation requires inactive metadata")
        if scratch.patches.shape != (capacity, cfg.patch_features):
            raise ValueError("Pixtral vision scratch patch width does not match spec")
        if scratch.output.shape != (capacity // cfg.patches_per_feature, cfg.text_hidden_size):
            raise ValueError("Pixtral vision scratch output shape does not match spec")
        if scratch.world_size != world_size or scratch.num_heads != local_heads:
            raise ValueError(
                f"Pixtral vision scratch partition (world_size={scratch.world_size}, num_heads={scratch.num_heads}) "
                f"does not match weights partition (world_size={world_size}, local_heads={local_heads})"
            )
        if scratch.qkv.shape != (capacity, 3 * local_hidden) or scratch.attention.shape != (capacity, local_hidden):
            raise ValueError("Pixtral vision scratch attention tensors do not match rank-local head geometry")
        if scratch.mlp.intermediate.shape != (capacity, local_inter):
            raise ValueError("Pixtral vision scratch MLP width does not match rank-local intermediate width")
        if world_size == 1:
            if runtime is not None and int(getattr(runtime, "world_size", 1)) > 1:
                raise ValueError("single-rank Pixtral vision weights cannot use a multi-rank collective runtime")
            reduce_op: PreparedAllReduce | None = None
        else:
            if scratch.reduced is None or scratch.reduced.shape != (capacity, cfg.hidden_size):
                raise ValueError("TP-sharded Pixtral vision scratch requires a reduced buffer matching hidden_size")
            if runtime is None:
                raise ValueError(f"TP-sharded Pixtral vision (world_size={world_size}) requires a collective runtime")
            rt_world = getattr(runtime, "world_size", None)
            if rt_world is not None and int(rt_world) != world_size:
                raise ValueError(
                    f"Pixtral vision collective runtime world_size ({rt_world}) "
                    f"does not match shard world_size ({world_size})"
                )
            reduce_op = PreparedAllReduce(
                scratch.projected,
                scratch.reduced,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.reduce",
            )

        self.config = cfg
        self.shard = active_shard
        self.world_size = world_size
        self.capacity = capacity
        self.scratch: VisionScratch | None = scratch
        self.metadata: VisionMetadata | None = metadata
        self.reduce: Any = reduce_op

        expected_cache_shape = (cfg.max_patches, cfg.head_dim)
        if rotary_cache is None:
            self.rotary_cache = build_pixtral_rotary_cache(cfg, device)
        else:
            if (
                tuple(rotary_cache.shape) != expected_cache_shape
                or rotary_cache.dtype != torch.float32
                or rotary_cache.device != device
                or not rotary_cache.is_contiguous()
            ):
                raise ValueError(
                    f"rotary_cache must be contiguous float32 {expected_cache_shape} on {device}"
                )
            self.rotary_cache = rotary_cache

        prepare_cached_rotary(session)

        self.patch_embed = UnquantizedProjection(
            scratch.patches,
            weights.patch_conv,
            scratch.hidden,
            session=session,
            name=f"{name}.patch_embed",
        )
        self.ln_pre: Any = PreparedRMSNorm(
            scratch.hidden,
            weights.ln_pre,
            scratch.normalized,
            eps=cfg.norm_eps,
            session=session,
            name=f"{name}.ln_pre",
        )

        blocks: list[_PreparedPixtralBlock] = []
        shared_attention: PreparedVarlenAttention | None = None
        for idx, layer_weights in enumerate(weights.layers):
            block = _PreparedPixtralBlock(
                layer_weights,
                scratch,
                metadata,
                cfg,
                session=session,
                name=f"{name}.layers.{idx}",
                shared_attention=shared_attention,
                attention_workspace=attention_workspace,
                reduce=self.reduce,
            )
            if shared_attention is None:
                shared_attention = block.attention
            blocks.append(block)
        self.layers = tuple(blocks)

        self.pre_mm_projector_norm: Any = PreparedRMSNorm(
            scratch.hidden,
            weights.pre_mm_projector_norm,
            scratch.normalized,
            eps=cfg.norm_eps,
            session=session,
            name=f"{name}.pre_mm_projector_norm",
        )
        merge_width = cfg.hidden_size * cfg.patches_per_feature
        self.patch_merger = UnquantizedProjection(
            scratch.normalized.view(capacity // cfg.patches_per_feature, merge_width),
            weights.patch_merger,
            scratch.merged,
            session=session,
            name=f"{name}.patch_merger",
        )
        self.adapter_in = UnquantizedProjection(
            scratch.merged,
            weights.adapter_w_in,
            scratch.adapter_hidden,
            session=session,
            name=f"{name}.adapter_in",
        )
        self.adapter_out = UnquantizedProjection(
            scratch.adapter_hidden,
            weights.adapter_w_out,
            scratch.output,
            session=session,
            name=f"{name}.adapter_out",
        )

    def functional(self, *, session: Any) -> PreparedPixtralVisionEncoder:
        """Convert all prepared operators to invocation-local storage for compilation and capture."""
        self.patch_embed.functional(session=session)
        self.ln_pre = self.ln_pre.functional()
        if self.reduce is not None:
            self.reduce.functional(session=session)
        for layer in self.layers:
            layer.functional(session=session)
        self.pre_mm_projector_norm = self.pre_mm_projector_norm.functional()
        self.patch_merger.functional(session=session)
        self.adapter_in.functional(session=session)
        self.adapter_out.functional(session=session)
        self.scratch = None
        self.metadata = None
        return self

    def _flat_positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        max_side = self.config.max_patches_per_side
        rows = position_ids[:, 0].clamp(0, max_side - 1)
        cols = position_ids[:, 1].clamp(0, max_side - 1)
        return (rows * max_side + cols).to(torch.int32)

    def _bind_cu_seqlens(self, cu_seqlens: torch.Tensor) -> torch.Tensor:
        if self.metadata is not None and cu_seqlens is not self.metadata.cu_seqlens:
            self.metadata.cu_seqlens.copy_(cu_seqlens)
            return self.metadata.cu_seqlens
        return cu_seqlens

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        cfg = self.config
        m2 = cfg.patches_per_feature
        source = pixels if pixels.dtype == torch.bfloat16 else pixels.to(torch.bfloat16)
        cu_seqlens = self._bind_cu_seqlens(metadata.cu_seqlens)
        flat_positions = self._flat_positions(metadata.position_ids)

        hidden = self.patch_embed(source)
        normed_pre = self.ln_pre(hidden)
        if self.scratch is not None:
            self.scratch.hidden.copy_(normed_pre)
            hidden = self.scratch.hidden
        else:
            hidden = normed_pre

        for layer in self.layers:
            hidden = layer(
                hidden,
                rotary_cache=self.rotary_cache,
                flat_positions=flat_positions,
                cu_seqlens=cu_seqlens,
                scratch=self.scratch,
            )

        hidden = self.pre_mm_projector_norm(hidden)
        merged = self.patch_merger(hidden.view(self.capacity // m2, cfg.hidden_size * m2))
        adapted = F.gelu(self.adapter_in(merged), approximate=cfg.gelu_approximate)
        output = self.adapter_out(adapted)
        live = torch.arange(self.capacity // m2, device=source.device) < (metadata.num_patches // m2)
        if self.scratch is not None:
            output.masked_fill_(~live[:, None], 0)
            return output
        return output.masked_fill(~live[:, None], 0)

    @torch.no_grad()
    def forward_stages(self, pixels: torch.Tensor, metadata: VisionMetadata) -> dict[str, torch.Tensor]:
        """Run eager forward and return cloned per-stage and per-layer tensors for parity checks."""
        cfg = self.config
        m2 = cfg.patches_per_feature
        source = pixels if pixels.dtype == torch.bfloat16 else pixels.to(torch.bfloat16)
        cu_seqlens = self._bind_cu_seqlens(metadata.cu_seqlens)
        flat_positions = self._flat_positions(metadata.position_ids)
        stages: dict[str, torch.Tensor] = {}

        hidden = self.patch_embed(source)
        stages["patch_conv"] = hidden.clone()
        normed_pre = self.ln_pre(hidden)
        if self.scratch is not None:
            self.scratch.hidden.copy_(normed_pre)
            hidden = self.scratch.hidden
        else:
            hidden = normed_pre
        stages["ln_pre"] = hidden.clone()

        for idx, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                rotary_cache=self.rotary_cache,
                flat_positions=flat_positions,
                cu_seqlens=cu_seqlens,
                scratch=self.scratch,
            )
            stages[f"layer.{idx}"] = hidden.clone()

        hidden = self.pre_mm_projector_norm(hidden)
        stages["pre_mm_projector_norm"] = hidden.clone()
        merged = self.patch_merger(hidden.view(self.capacity // m2, cfg.hidden_size * m2))
        stages["patch_merger"] = merged.clone()
        adapted = F.gelu(self.adapter_in(merged), approximate=cfg.gelu_approximate)
        output = self.adapter_out(adapted)
        live = torch.arange(self.capacity // m2, device=source.device) < (metadata.num_patches // m2)
        if self.scratch is not None:
            output.masked_fill_(~live[:, None], 0)
        else:
            output = output.masked_fill(~live[:, None], 0)
        stages["output"] = output.clone()
        return stages


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def _ref_apply_rotary_emb_vit_complex(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference interleaved complex 2D RoPE matching Mistral/vLLM VisionTransformer."""
    freqs = torch.view_as_complex(freqs_cis)[None, :, None, :]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def _ref_patch_merger_permute(
    x: torch.Tensor,
    image_sizes: Sequence[tuple[int, int]],
    spatial_merge_size: int,
) -> torch.Tensor:
    """Reference F.unfold channel-major 2x2 patch merger permutation from vLLM Pixtral."""
    tokens_per_image = [h * w for h, w in image_sizes]
    d = x.shape[-1]
    permuted: list[torch.Tensor] = []
    for (h, w), image_tokens in zip(image_sizes, x.split(tokens_per_image), strict=True):
        image_grid = image_tokens.view(h, w, d).permute(2, 0, 1).unsqueeze(0)
        sub_grids = F.unfold(image_grid, kernel_size=spatial_merge_size, stride=spatial_merge_size)
        sub_grids = sub_grids.view(1, d, spatial_merge_size, spatial_merge_size, -1)[0]
        n_merged = sub_grids.shape[-1]
        permuted.append(sub_grids.reshape(-1, n_merged).t())
    return torch.cat(permuted, dim=0)


class ReferencePixtralVisionModel:
    """Exact pure-PyTorch Pixtral vision reference matching vLLM MistralLarge5ForConditionalGeneration.

    Reads unpermuted raw checkpoint weights and executes row-major patch convolution, complex 2D
    RoPE, bidirectional self-attention, SwiGLU MLP, pre-projector RMSNorm, F.unfold channel-major
    patch merging, and tanh-approximated GeLU adapter projection.
    """

    def __init__(
        self,
        spec: PixtralVisionSpec,
        raw_tensors: Mapping[str, torch.Tensor],
        device: torch.device | str,
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)
        self.tensors = dict(raw_tensors)
        max_side = spec.max_patches_per_side
        self.freqs_cis = torch.view_as_real(
            precompute_freqs_cis_2d(
                dim=spec.head_dim,
                height=max_side,
                width=max_side,
                theta=spec.rope_theta,
                device=self.device,
            )
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        spec: object | None = None,
    ) -> ReferencePixtralVisionModel:
        """Load raw unpermuted Pixtral weights directly from safetensors on ``device``."""
        from contextlib import ExitStack
        from safetensors import safe_open

        root = Path(checkpoint_dir).expanduser().resolve()
        cfg_path = _resolve_vision_config_path(root) if spec is None else None
        cfg = PixtralVisionSpec.from_config(cfg_path if cfg_path is not None else spec)
        shard_map = _resolve_vision_shard_map(root)
        expected = _expected_vision_tensor_names(cfg)
        unique_shards, reader_fn = _resolve_vision_tensor_shards_and_reader(cfg, shard_map, root)
        target_device = torch.device(device)
        raw: dict[str, torch.Tensor] = {}
        with ExitStack() as stack:
            handles = {
                shard_path: stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
                for shard_path in unique_shards
            }
            for name in sorted(expected):
                raw[name] = reader_fn(name, handles).to(target_device)
        return cls(cfg, raw, target_device)

    @torch.no_grad()
    def run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        image_token_counts: Sequence[int],
        *,
        use_eager_attention: bool = False,
    ) -> torch.Tensor:
        """Execute one reference transformer block on ``x`` of shape ``(num_patches, hidden)``."""
        cfg = self.spec
        prefix = f"vision_encoder.transformer.layers.{layer_idx}"
        t = self.tensors
        normed = _ref_rmsnorm(x, t[f"{prefix}.attention_norm.weight"], cfg.norm_eps)
        q = F.linear(normed, t[f"{prefix}.attention.wq.weight"])
        k = F.linear(normed, t[f"{prefix}.attention.wk.weight"])
        v = F.linear(normed, t[f"{prefix}.attention.wv.weight"])
        n = x.shape[0]
        q = q.view(1, n, cfg.num_attention_heads, cfg.head_dim)
        k = k.view(1, n, cfg.num_attention_heads, cfg.head_dim)
        v = v.view(1, n, cfg.num_attention_heads, cfg.head_dim)
        q, k = _ref_apply_rotary_emb_vit_complex(q, k, freqs_cis)

        attended_parts: list[torch.Tensor] = []
        offset = 0
        scale = 1.0 / math.sqrt(cfg.head_dim)
        for count in image_token_counts:
            qi = q[:, offset : offset + count].transpose(1, 2)
            ki = k[:, offset : offset + count].transpose(1, 2)
            vi = v[:, offset : offset + count].transpose(1, 2)
            if use_eager_attention:
                scores = torch.matmul(qi.float(), ki.float().transpose(-2, -1)) * scale
                probs = torch.softmax(scores, dim=-1)
                oi = torch.matmul(probs, vi.float()).to(x.dtype)
            else:
                oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=False, scale=scale)
            attended_parts.append(oi.transpose(1, 2).reshape(count, cfg.hidden_size))
            offset += count

        attended = torch.cat(attended_parts, dim=0)
        h = x + F.linear(attended, t[f"{prefix}.attention.wo.weight"])
        ffn_in = _ref_rmsnorm(h, t[f"{prefix}.ffn_norm.weight"], cfg.norm_eps)
        gate = F.linear(ffn_in, t[f"{prefix}.feed_forward.w1.weight"])
        up = F.linear(ffn_in, t[f"{prefix}.feed_forward.w3.weight"])
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return h + F.linear(act, t[f"{prefix}.feed_forward.w2.weight"])

    @torch.no_grad()
    def forward(
        self,
        images: Sequence[torch.Tensor],
        *,
        use_eager_attention: bool = False,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the full reference Pixtral pipeline on CHW images ``[(3, H_i, W_i), ...]``."""
        cfg = self.spec
        t = self.tensors
        p = cfg.patch_size
        patch_weight = t["vision_encoder.patch_conv.weight"]
        grid_sizes: list[tuple[int, int]] = []
        patch_chunks: list[torch.Tensor] = []
        position_chunks: list[torch.Tensor] = []
        for image in images:
            img = image.to(device=self.device, dtype=patch_weight.dtype)
            if img.ndim != 3 or img.shape[0] != cfg.num_channels:
                raise ValueError(f"Expected CHW image with {cfg.num_channels} channels, got {tuple(img.shape)}")
            _, height, width = img.shape
            gh, gw = height // p, width // p
            grid_sizes.append((gh, gw))
            # Row-major patch packing matching vLLM pack_image_patches.
            conv_out = F.conv2d(img.unsqueeze(0), patch_weight, stride=p)
            patch_chunks.append(conv_out.squeeze(0).permute(1, 2, 0).reshape(gh * gw, cfg.hidden_size))
            rows = torch.arange(gh, dtype=torch.int64, device=self.device)[:, None].expand(gh, gw)
            cols = torch.arange(gw, dtype=torch.int64, device=self.device)[None, :].expand(gh, gw)
            position_chunks.append(torch.stack((rows, cols), dim=-1).reshape(-1, 2))

        token_counts = [gh * gw for gh, gw in grid_sizes]
        positions = torch.cat(position_chunks, dim=0)
        freqs_cis = self.freqs_cis[positions[:, 0], positions[:, 1]]
        stages: dict[str, torch.Tensor] = {}

        hidden = torch.cat(patch_chunks, dim=0)
        if return_intermediates:
            stages["patch_conv"] = hidden.clone()
        hidden = _ref_rmsnorm(hidden, t["vision_encoder.ln_pre.weight"], cfg.norm_eps)
        if return_intermediates:
            stages["ln_pre"] = hidden.clone()

        for idx in range(cfg.num_hidden_layers):
            hidden = self.run_layer(
                idx,
                hidden,
                freqs_cis,
                token_counts,
                use_eager_attention=use_eager_attention,
            )
            if return_intermediates:
                stages[f"layer.{idx}"] = hidden.clone()

        hidden = _ref_rmsnorm(hidden, t["pre_mm_projector_norm.weight"], cfg.norm_eps)
        if return_intermediates:
            stages["pre_mm_projector_norm"] = hidden.clone()

        merged_in = _ref_patch_merger_permute(hidden, grid_sizes, cfg.spatial_merge_size)
        merged = F.linear(merged_in, t["patch_merger.merging_layer.weight"])
        if return_intermediates:
            stages["patch_merger"] = merged.clone()

        adapted = F.gelu(
            F.linear(merged, t["vision_language_adapter.w_in.weight"]),
            approximate=cfg.gelu_approximate,
        )
        output = F.linear(adapted, t["vision_language_adapter.w_out.weight"])
        if return_intermediates:
            stages["output"] = output.clone()
            return output, stages
        return output


__all__ = [
    "PixtralLayerWeights",
    "PixtralVisionSpec",
    "PixtralVisionWeights",
    "PreparedPixtralVisionEncoder",
    "ReferencePixtralVisionModel",
    "VISION_HEAD_DIM",
    "VISION_HIDDEN_SIZE",
    "VISION_IMAGE_BREAK_TOKEN_ID",
    "VISION_IMAGE_END_TOKEN_ID",
    "VISION_IMAGE_TOKEN_ID",
    "VISION_INTERMEDIATE_SIZE",
    "VISION_MAX_IMAGE_SIZE",
    "VISION_MAX_PATCHES",
    "VISION_MAX_PATCHES_PER_SIDE",
    "VISION_NORM_EPS",
    "VISION_NUM_CHANNELS",
    "VISION_NUM_HEADS",
    "VISION_NUM_LAYERS",
    "VISION_OUT_HIDDEN_SIZE",
    "VISION_PATCHES_PER_FEATURE",
    "VISION_PATCH_FEATURES",
    "VISION_PATCH_SIZE",
    "VISION_ROPE_THETA",
    "VISION_SPATIAL_MERGE_SIZE",
    "VISION_WEIGHT_PREFIXES",
    "VisionMetadata",
    "VisionScratch",
    "build_pixtral_rotary_cache",
    "load_vision_weights",
    "pack_pixtral_image_patches",
    "precompute_freqs_cis_2d",
]
