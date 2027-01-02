# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse Glimmer 1.5 windowed vision tower, GELU adapter, and feature delivery."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from .attention import projection_activation_mode
from .weights import GlimmerLoader
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_cat, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import NumericStorage, record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .config import FP4_E2M1_TABLE as _FP4_E2M1_TABLE

PATCH_CAPACITIES = (1024, 4096, 16384)
PIXEL_WIDTH = 1176
POSITION_GRID = 32
POSITION_TABLE = POSITION_GRID * POSITION_GRID
WINDOW_PATCHES = POSITION_GRID * POSITION_GRID
VISION_HIDDEN = 1536
VISION_HEADS = 16
VISION_HEAD_DIM = 96
VISION_INTERMEDIATE = 8960
MERGED_HIDDEN = 6144
ADAPTER_HIDDEN = 4096
WIDTH = 6656
PERCEPTION_NORM_EPS = 1e-5
FEATURE_TOKEN = 200092
MAX_IMAGES = 4
PATCHES = PATCH_CAPACITIES[-1]
FEATURES = MAX_IMAGES * (PATCHES // 4)
TOWER_PREFIX = "model.vision_tower."
ADAPTER_PREFIX = "model.vision_adapter."
PROJECTION_NAME = "model.vision_projection"


def window_capacity(patches: int, images: int = 1) -> int:
    """Upper bound on 32x32-patch window segments across ``images`` even-sided patch grids."""
    if type(patches) is not int or patches <= 0 or patches % 4 or type(images) is not int or images <= 0:
        raise ValueError("vision window capacity requires positive image count and four-patch-aligned capacity")
    return patches // 64 + images


def permute_patch_embedding_weight(weight: torch.Tensor) -> torch.Tensor:
    """Reorder checkpoint ``[out, T=2, C=3, Ph=14, Pw=14]`` columns to Helios ``[out, C=3, T=2, Ph=14, Pw=14]``."""
    if weight.shape != (VISION_HIDDEN, PIXEL_WIDTH):
        raise ValueError(f"Muse Glimmer patch_embedding must have shape {(VISION_HIDDEN, PIXEL_WIDTH)}")
    return (
        weight.view(VISION_HIDDEN, 2, 3, 14, 14)
        .permute(0, 2, 1, 3, 4)
        .reshape(VISION_HIDDEN, PIXEL_WIDTH)
        .contiguous()
    )


def bilinear_position_embeddings(
    table: torch.Tensor,
    positions: torch.Tensor,
    live: torch.Tensor,
    grid_h: torch.Tensor,
    grid_w: torch.Tensor,
) -> torch.Tensor:
    """Exact GPU bilinear interpolation matching ``F.grid_sample(align_corners=False, padding_mode='zeros')``."""
    side = POSITION_GRID
    rows = positions[:, 0].float()
    cols = positions[:, 1].float()
    h = grid_h.clamp_min(1).float()
    w = grid_w.clamp_min(1).float()
    y = (rows + 0.5) * (float(side) / h) - 0.5
    x = (cols + 0.5) * (float(side) / w) - 0.5
    y0 = torch.floor(y).long()
    x0 = torch.floor(x).long()
    y1 = y0 + 1
    x1 = x0 + 1
    wy1 = y - y0.float()
    wx1 = x - x0.float()
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1

    vy0 = (y0 >= 0) & (y0 < side)
    vy1 = (y1 >= 0) & (y1 < side)
    vx0 = (x0 >= 0) & (x0 < side)
    vx1 = (x1 >= 0) & (x1 < side)
    cy0 = y0.clamp(0, side - 1)
    cy1 = y1.clamp(0, side - 1)
    cx0 = x0.clamp(0, side - 1)
    cx1 = x1.clamp(0, side - 1)

    indices = torch.stack((cy0 * side + cx0, cy0 * side + cx1, cy1 * side + cx0, cy1 * side + cx1), dim=1)
    weights = torch.stack(
        (
            wy0 * wx0 * (vy0 & vx0),
            wy0 * wx1 * (vy0 & vx1),
            wy1 * wx0 * (vy1 & vx0),
            wy1 * wx1 * (vy1 & vx1),
        ),
        dim=1,
    )
    weights = torch.where(live[:, None], weights, 0.0)
    return (table[indices].float() * weights[:, :, None]).sum(dim=1).to(table.dtype)


def window_partition(
    positions: torch.Tensor,
    live: torch.Tensor,
    grid_h: torch.Tensor,
    grid_w: torch.Tensor,
    max_windows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute window sort permutation, inverse permutation, and ``cu_window_seqlens`` purely on GPU."""
    rows = positions[:, 0]
    cols = positions[:, 1]
    h = grid_h.clamp_min(1)
    w = grid_w.clamp_min(1)
    num_win_c = (w + (POSITION_GRID - 1)) // POSITION_GRID
    win_id = (rows // POSITION_GRID) * num_win_c + (cols // POSITION_GRID)
    clamped_win = torch.where(live, win_id.clamp(0, max_windows - 1), 0)
    area = h * w
    sentinel = torch.iinfo(torch.int64).max
    sort_key = torch.where(live, win_id * area + rows * w + cols, sentinel)
    perm = torch.argsort(sort_key, stable=True)
    inv_perm = torch.argsort(perm)

    counts = torch.zeros(max_windows, dtype=torch.int32, device=positions.device)
    counts.scatter_add_(0, clamped_win, live.to(torch.int32))
    cu_window = torch.zeros(max_windows + 1, dtype=torch.int32, device=positions.device)
    torch.cumsum(counts, dim=0, out=cu_window[1:])
    return perm, inv_perm, cu_window


@dataclass(frozen=True)
class VisionInputs:
    """Helios ``ImageLayoutKind::Bracketed`` semantic bindings for one Muse Glimmer image."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device | str) -> VisionInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((PATCHES, PIXEL_WIDTH), torch.float32),
            vision_position_ids=zeros((PATCHES, 2), torch.int64),
            vision_cu_seqlens=zeros((2,), torch.int32),
            vision_num_patches=zeros((1,), torch.int32),
            vision_num_features=zeros((1,), torch.int32),
            vision_slot=zeros((1,), torch.int32) - 1,
            vision_generation=zeros((1,), torch.int64),
            vision_feature_offset=zeros((1,), torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    intermediate: torch.Tensor
    merged: torch.Tensor
    adapter_intermediate: torch.Tensor
    adapted: torch.Tensor
    output: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_window_seqlens: torch.Tensor
    num_patches: torch.Tensor
    num_features: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device | str, *, buffers=None) -> VisionScratch:
        if type(patches) is not int or patches <= 0 or patches % 4:
            raise ValueError("vision patch capacity must be a positive integer divisible by four")

        def zeros(shape, dtype=torch.bfloat16):
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return torch.zeros(shape, dtype=dtype, device=device)

        features = patches // 4
        windows = window_capacity(patches, 1)
        patches_buf = zeros((patches, PIXEL_WIDTH))
        hidden_buf = zeros((patches, VISION_HIDDEN))
        if buffers is not None:
            # Allocate the wider MLP intermediate tensor first so GraphBufferPool's
            # chunk accommodates the narrower attention intermediates when forked.
            mlp_cursor = buffers.fork()
            intermediate_buf = mlp_cursor.zeros((patches, VISION_INTERMEDIATE), torch.bfloat16)
            attn_cursor = buffers.fork()
            qkv_buf = attn_cursor.zeros((patches, 3 * VISION_HIDDEN), torch.bfloat16)
            query_buf = attn_cursor.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), torch.bfloat16)
            key_buf = attn_cursor.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), torch.bfloat16)
            value_buf = attn_cursor.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), torch.bfloat16)
            attended_buf = attn_cursor.zeros((patches, VISION_HIDDEN), torch.bfloat16)
            buffers.join(mlp_cursor, attn_cursor)
        else:
            qkv_buf = zeros((patches, 3 * VISION_HIDDEN))
            query_buf = zeros((patches, VISION_HEADS, VISION_HEAD_DIM))
            key_buf = zeros((patches, VISION_HEADS, VISION_HEAD_DIM))
            value_buf = zeros((patches, VISION_HEADS, VISION_HEAD_DIM))
            attended_buf = zeros((patches, VISION_HIDDEN))
            intermediate_buf = zeros((patches, VISION_INTERMEDIATE))
        return cls(
            patches=patches_buf,
            hidden=hidden_buf,
            qkv=qkv_buf,
            query=query_buf,
            key=key_buf,
            value=value_buf,
            attended=attended_buf,
            projected=zeros((patches, VISION_HIDDEN)),
            intermediate=intermediate_buf,
            merged=zeros((features, MERGED_HIDDEN)),
            adapter_intermediate=zeros((features, ADAPTER_HIDDEN)),
            adapted=zeros((features, ADAPTER_HIDDEN)),
            output=zeros((features, WIDTH)),
            positions=zeros((patches, 2), torch.int64),
            cu_seqlens=zeros((2,), torch.int32),
            cu_window_seqlens=zeros((windows + 1,), torch.int32),
            num_patches=zeros((1,), torch.int32),
            num_features=zeros((1,), torch.int32),
        )

    def rows(self, patches: int) -> VisionScratch:
        if type(patches) is not int or patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("vision scratch view exceeds its patch capacity")
        features = patches // 4
        windows = window_capacity(patches, 1)
        return VisionScratch(
            patches=self.patches[:patches],
            hidden=self.hidden[:patches],
            qkv=self.qkv[:patches],
            query=self.query[:patches],
            key=self.key[:patches],
            value=self.value[:patches],
            attended=self.attended[:patches],
            projected=self.projected[:patches],
            intermediate=self.intermediate[:patches],
            merged=self.merged[:features],
            adapter_intermediate=self.adapter_intermediate[:features],
            adapted=self.adapted[:features],
            output=self.output[:features],
            positions=self.positions[:patches],
            cu_seqlens=self.cu_seqlens,
            cu_window_seqlens=self.cu_window_seqlens[: windows + 1],
            num_patches=self.num_patches,
            num_features=self.num_features,
        )


@weight_container(
    ("norm1", "norm2", "qkv_weight", "qkv_bias", "proj_weight", "proj_bias",
     "fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias")
)
@dataclass(frozen=True)
class VisionLayerWeights:
    norm1: tuple[torch.Tensor, torch.Tensor]
    norm2: tuple[torch.Tensor, torch.Tensor]
    qkv_weight: object
    qkv_bias: torch.Tensor
    proj_weight: object
    proj_bias: torch.Tensor
    fc1_weight: object
    fc1_bias: torch.Tensor
    fc2_weight: object
    fc2_bias: torch.Tensor


def _dequantize_mxfp8(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand an MXFP8 vision weight and E8M0 scales to BF16 reference math."""
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise ValueError("MXFP8 weight must be a 2D float8_e4m3fn tensor")
    rows, columns = weight.shape
    if columns % 32:
        raise ValueError("MXFP8 weight columns must be divisible by 32")
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or scales.ndim != 2:
        raise ValueError("MXFP8 scales must be a 2D uint8 or float8_e8m0fnu tensor")
    if scales.shape[0] < rows or scales.shape[1] < columns // 32:
        raise ValueError("MXFP8 scales must cover every 32-column weight block")
    if scales.dtype == torch.float8_e8m0fnu:
        scales = scales.view(torch.uint8)
    scales = scales[:rows, : columns // 32]
    if bool((scales == 255).any()):
        raise ValueError("MXFP8 scale byte 255 encodes NaN")
    multipliers = torch.ldexp(
        torch.ones(scales.shape, dtype=torch.float32, device=scales.device),
        scales.int() - 127,
    )
    return (
        weight.float().reshape(rows, -1, 32) * multipliers[..., None]
    ).flatten(-2).to(torch.bfloat16)


def _dequantize_w4a16_nvfp4(
    weight: torch.Tensor,
    scales: torch.Tensor,
    scale2: torch.Tensor,
    *,
    chunk_rows: int = 2048,
) -> torch.Tensor:
    """Expand a W4A16_NVFP4 vision weight, E4M3 block scales, and FP32 gain to BF16."""
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("W4A16_NVFP4 weight must be a 2D uint8 tensor")
    rows, packed = weight.shape
    if packed % 8:
        raise ValueError("W4A16_NVFP4 packed columns must be divisible by 8")
    if not isinstance(scales, torch.Tensor) or scales.dtype != torch.float8_e4m3fn or scales.ndim != 2:
        raise ValueError("W4A16_NVFP4 scales must be a 2D float8_e4m3fn tensor")
    if scales.shape[0] < rows or scales.shape[1] < packed // 8:
        raise ValueError("W4A16_NVFP4 scales must cover every 16-column weight block")
    if not isinstance(scale2, torch.Tensor) or scale2.dtype != torch.float32 or scale2.numel() != 1:
        raise ValueError("W4A16_NVFP4 global scale must be a scalar float32 tensor")
    if not bool((torch.isfinite(scale2) & (scale2 > 0)).all()):
        raise ValueError("W4A16_NVFP4 global scale must be positive and finite")
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    hidden = packed * 2
    scales = scales[:rows, : packed // 8]
    gain = float(scale2.item())
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=weight.device)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=weight.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        block = weight[start:end]
        lo = lut[(block & 0x0F).to(torch.int64)]
        hi = lut[((block >> 4) & 0x0F).to(torch.int64)]
        deq = torch.stack((lo, hi), dim=-1).view(end - start, hidden // 16, 16)
        scale = scales[start:end].float() * gain
        out[start:end].copy_(
            (deq * scale.unsqueeze(-1)).reshape(end - start, hidden).to(torch.bfloat16)
        )
    return out


def _host_region_nbytes(region: object) -> int:
    extent = getattr(region, "extent", None)
    if isinstance(extent, int) and extent > 0:
        return extent
    nbytes = getattr(region, "nbytes", None)
    if isinstance(nbytes, int) and nbytes > 0:
        return nbytes
    host_view = getattr(region, "host_view", None)
    if isinstance(host_view, torch.Tensor):
        return host_view.numel() * host_view.element_size()
    raise ValueError("vision host region exposes no extent, nbytes, or host_view")


def _vision_weight_format(loader, prefix: str) -> tuple[str, tuple[int, ...]]:
    """Resolve and validate one vision projection using the shared loader rules."""
    fmt = loader.linear_format(prefix)
    source = loader._sources[prefix + ".weight"]
    if fmt in ("bfloat16", "float32"):
        if source.ndim != 2:
            raise ValueError(f"{prefix}: plain vision weight must be a 2D matrix")
        return fmt, tuple(source.shape)
    if fmt == "mxfp8":
        if source.dtype != torch.float8_e4m3fn or source.ndim != 2 or source.shape[1] % 32:
            raise ValueError(f"{prefix}: invalid MXFP8 vision weight storage")
        return fmt, tuple(source.shape)
    if fmt == "nvfp4":
        quant = loader.quantization.get(prefix)
        if not isinstance(quant, Mapping) or quant.get("quant_algo") != "W4A16_NVFP4":
            raise ValueError(f"{prefix}: host vision requires W4A16_NVFP4, got {quant!r}")
        if source.dtype != torch.uint8 or source.ndim != 2 or source.shape[1] % 8:
            raise ValueError(f"{prefix}: invalid W4A16_NVFP4 vision weight storage")
        return fmt, (source.shape[0], source.shape[1] * 2)
    raise ValueError(f"{prefix}: unsupported host-vision quantization format {fmt!r}")


@weight_container(
    ("patch_embedding", "position_embedding_table", "ln_pre", "ln_post",
     "layers", "adapter_fc1", "adapter_fc2", "projection")
)
@dataclass(frozen=True)
class VisionWeights:
    layer_types: tuple[str, ...]
    layer_norm_eps: float
    rope_theta: float
    patch_embedding: torch.Tensor
    position_embedding_table: torch.Tensor
    ln_pre: tuple[torch.Tensor, torch.Tensor]
    ln_post: tuple[torch.Tensor, torch.Tensor]
    layers: tuple[VisionLayerWeights, ...]
    adapter_fc1: torch.Tensor
    adapter_fc2: torch.Tensor
    projection: torch.Tensor
    allocated_bytes: int
    mapped_host_bytes: int = 0
    host_regions: tuple[object, ...] = ()

    @classmethod
    def load(
        cls,
        manifest,
        config,
        device,
        *,
        progress=None,
        host_allocator=None,
    ) -> VisionWeights:
        if config.vision is None:
            raise ValueError("Muse-Glimmer VisionWeights requires vision_config in config.json")
        if host_allocator is not None:
            return cls._load_host(
                manifest,
                config,
                device,
                progress=progress,
                host_allocator=host_allocator,
            )
        v = config.vision
        before = allocated_tensor_bytes(device)
        with GlimmerLoader(
            manifest,
            device,
            prefixes=(TOWER_PREFIX, ADAPTER_PREFIX, PROJECTION_NAME + "."),
            progress=progress,
            progress_label="Load vision weights",
        ) as loader:
            def norm_pair(prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
                return (
                    loader.load_tensor(prefix + ".weight", dtype=torch.bfloat16),
                    loader.load_tensor(prefix + ".bias", dtype=torch.bfloat16),
                )

            def linear_with_bias(prefixes: tuple[str, ...]):
                first_prefix = prefixes[0]
                weight = loader.load_linear_group(prefixes, scale_name=loader.scale_name(prefixes))
                if len(prefixes) == 1:
                    bias = loader.load_tensor(first_prefix + ".bias", dtype=torch.bfloat16)
                else:
                    parts = [
                        loader.load_tensor(p + ".bias", dtype=torch.bfloat16, temporary=True)
                        for p in prefixes
                    ]
                    bias = persistent_cat(parts)
                return weight, bias

            raw_patch = loader.load_tensor(
                TOWER_PREFIX + "patch_embedder.patch_embedding.weight",
                dtype=torch.bfloat16,
                temporary=True,
            )
            patch_embedding = persistent_copy(permute_patch_embedding_weight(raw_patch))
            del raw_patch

            position_embedding_table = loader.load_tensor(
                TOWER_PREFIX + "patch_embedder.position_embedding_table.weight",
                dtype=torch.bfloat16,
            )
            ln_pre = norm_pair(TOWER_PREFIX + "ln_pre")
            ln_post = norm_pair(TOWER_PREFIX + "ln_post")

            layers = []
            for index in range(v["num_hidden_layers"]):
                base = f"{TOWER_PREFIX}layers.{index}"
                qkv_weight, qkv_bias = linear_with_bias(
                    tuple(f"{base}.attn.{role}_proj" for role in ("q", "k", "v"))
                )
                proj_weight, proj_bias = linear_with_bias((f"{base}.attn.proj",))
                fc1_weight, fc1_bias = linear_with_bias((f"{base}.mlp.fc1",))
                fc2_weight, fc2_bias = linear_with_bias((f"{base}.mlp.fc2",))
                layers.append(
                    VisionLayerWeights(
                        norm1=norm_pair(f"{base}.norm1"),
                        norm2=norm_pair(f"{base}.norm2"),
                        qkv_weight=qkv_weight,
                        qkv_bias=qkv_bias,
                        proj_weight=proj_weight,
                        proj_bias=proj_bias,
                        fc1_weight=fc1_weight,
                        fc1_bias=fc1_bias,
                        fc2_weight=fc2_weight,
                        fc2_bias=fc2_bias,
                    )
                )

            adapter_fc1 = loader.load_tensor(ADAPTER_PREFIX + "fc1.weight", dtype=torch.bfloat16)
            adapter_fc2 = loader.load_tensor(ADAPTER_PREFIX + "fc2.weight", dtype=torch.bfloat16)
            projection = loader.load_tensor(PROJECTION_NAME + ".weight", dtype=torch.bfloat16)

        return cls(
            layer_types=tuple(v["layer_types"]),
            layer_norm_eps=float(v["layer_norm_eps"]),
            rope_theta=float(v["rope_parameters"]["rope_theta"]),
            patch_embedding=patch_embedding,
            position_embedding_table=position_embedding_table,
            ln_pre=ln_pre,
            ln_post=ln_post,
            layers=tuple(layers),
            adapter_fc1=adapter_fc1,
            adapter_fc2=adapter_fc2,
            projection=projection,
            allocated_bytes=allocated_tensor_bytes(device) - before,
        )

    @classmethod
    def _load_host(cls, manifest, config, device, *, progress, host_allocator) -> VisionWeights:
        v = config.vision
        device = torch.device(device)
        cuda = device.type == "cuda"
        before = allocated_tensor_bytes(device) if cuda else 0
        host_regions: list[object] = []
        with GlimmerLoader(
            manifest,
            device,
            prefixes=(TOWER_PREFIX, ADAPTER_PREFIX, PROJECTION_NAME + "."),
            progress=progress,
            progress_label="Load vision weights",
        ) as loader:
            def temporary(name):
                source = loader._sources[name]
                tensor = torch.empty(source.shape, dtype=source.dtype, device=loader.device)
                loader._copy(tensor, source, numeric=False)
                loader._session.flush()
                return tensor

            def temporary_bfloat16(name):
                tensor = temporary(name)
                if tensor.dtype != torch.bfloat16:
                    converted = tensor.to(torch.bfloat16)
                    del tensor
                    return converted
                return tensor

            def weight_format(prefix):
                return _vision_weight_format(loader, prefix)

            def weight_shape(name):
                return weight_format(name.removesuffix(".weight"))[1]

            patch_prefix = TOWER_PREFIX + "patch_embedder.patch_embedding"
            position_prefix = TOWER_PREFIX + "patch_embedder.position_embedding_table"
            shapes = [weight_shape(patch_prefix + ".weight"), weight_shape(position_prefix + ".weight")]
            layer_prefixes = []
            for index in range(v["num_hidden_layers"]):
                base = f"{TOWER_PREFIX}layers.{index}"
                qkv = tuple(f"{base}.attn.{role}_proj" for role in ("q", "k", "v"))
                qkv_shapes = [weight_shape(prefix + ".weight") for prefix in qkv]
                if any(shape[1] != qkv_shapes[0][1] for shape in qkv_shapes):
                    raise ValueError(f"{qkv[0]}: fused qkv projections must share input width")
                layer_prefixes.append((
                    qkv,
                    (f"{base}.attn.proj",),
                    (f"{base}.mlp.fc1",),
                    (f"{base}.mlp.fc2",),
                    f"{base}.norm1",
                    f"{base}.norm2",
                ))
                shapes.append((sum(shape[0] for shape in qkv_shapes), qkv_shapes[0][1]))
                shapes.extend(weight_shape(name) for name in (
                    f"{base}.attn.proj.weight",
                    f"{base}.mlp.fc1.weight",
                    f"{base}.mlp.fc2.weight",
                ))
            tail_prefixes = (ADAPTER_PREFIX + "fc1", ADAPTER_PREFIX + "fc2", PROJECTION_NAME)
            shapes.extend(weight_shape(prefix + ".weight") for prefix in tail_prefixes)

            slab_bytes = 0
            for shape in shapes:
                start = (slab_bytes + 255) // 256 * 256
                slab_bytes = start + math.prod(shape) * torch.bfloat16.itemsize
            slab_bytes = max(256, slab_bytes)
            region = host_allocator("vision_weights", (slab_bytes,), torch.uint8)
            host_view = getattr(region, "host_view", None)
            device_view = getattr(region, "device_view", None)
            if not isinstance(host_view, torch.Tensor) or not isinstance(device_view, torch.Tensor):
                raise ValueError("vision host allocator must return host_view and device_view tensors")
            host_regions.append(region)
            host_bytes = host_view.view(torch.uint8).reshape(-1)
            device_bytes = device_view.view(torch.uint8).reshape(-1)
            if host_bytes.numel() < slab_bytes or device_bytes.numel() < slab_bytes:
                raise ValueError("vision host slab is smaller than its packed weight layout")
            cursor = 0

            def take_host(shape):
                nonlocal cursor
                nbytes = math.prod(shape) * torch.bfloat16.itemsize
                start = (cursor + 255) // 256 * 256
                end = start + nbytes
                if end > device_bytes.numel():
                    raise ValueError("vision host slab overflow")
                cursor = end
                return (
                    host_bytes[start:end].view(torch.bfloat16).view(shape),
                    device_bytes[start:end].view(torch.bfloat16).view(shape),
                )

            def store_host(tensor):
                _, out = take_host(tuple(tensor.shape))
                out.copy_(tensor)
                record_numeric_tensor(out)
                return out

            def resident_tensor(name):
                source = loader._sources[name]
                if source.ndim != 1 or source.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"{name}: host vision expects a 1D plain BF16/FP32 tensor")
                return loader.load_tensor(name, dtype=torch.bfloat16)

            def fused_biases(prefixes):
                sizes = []
                for prefix in prefixes:
                    source = loader._sources[prefix + ".bias"]
                    if source.ndim != 1 or source.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"{prefix}.bias: host vision expects a 1D plain BF16/FP32 tensor")
                    sizes.append(source.numel())
                output = persistent_empty((sum(sizes),), torch.bfloat16, device)
                offset = 0
                for prefix, size in zip(prefixes, sizes, strict=True):
                    loader._copy(output.narrow(0, offset, size), loader._sources[prefix + ".bias"])
                    offset += size
                loader._session.flush()
                record_numeric_tensor(output)
                return output

            def scale_name(prefix, fmt):
                if fmt == "mxfp8":
                    for suffix in (".weight_scale_inv", ".weight_scale"):
                        if prefix + suffix in loader._sources:
                            return prefix + suffix
                    raise ValueError(f"{prefix}: missing MXFP8 vision scale tensor")
                if fmt == "nvfp4":
                    if prefix + ".weight_scale" not in loader._sources:
                        raise ValueError(f"{prefix}: missing W4A16_NVFP4 vision scale tensor")
                    return prefix + ".weight_scale"
                raise ValueError(f"{prefix}: {fmt} weights have no scale tensor")

            def dequant_weight(prefix):
                fmt, shape = weight_format(prefix)
                if fmt in ("bfloat16", "float32"):
                    tensor = temporary_bfloat16(prefix + ".weight")
                    if tuple(tensor.shape) != shape:
                        raise ValueError(f"{prefix}: plain vision weight shape mismatch")
                    return tensor
                if fmt == "mxfp8":
                    weight = temporary(prefix + ".weight")
                    scales = temporary(scale_name(prefix, fmt))
                    try:
                        out = _dequantize_mxfp8(weight, scales)
                    finally:
                        del weight, scales
                elif fmt == "nvfp4":
                    weight = temporary(prefix + ".weight")
                    scales = temporary(scale_name(prefix, fmt))
                    scale2_name = prefix + ".weight_scale_2"
                    if scale2_name not in loader._sources:
                        raise ValueError(f"{prefix}: missing W4A16_NVFP4 global scale")
                    try:
                        out = _dequantize_w4a16_nvfp4(weight, scales, loader._sources[scale2_name])
                    finally:
                        del weight, scales
                else:
                    raise ValueError(f"{prefix}: unsupported host-vision format {fmt!r}")
                if tuple(out.shape) != shape:
                    raise ValueError(f"{prefix}: dequantized vision weight shape mismatch")
                return out

            def load_weight_to_host(prefix):
                tensor = dequant_weight(prefix)
                out = store_host(tensor)
                del tensor
                return out

            raw_patch = dequant_weight(patch_prefix)
            raw_patch = permute_patch_embedding_weight(raw_patch)
            patch_embedding = store_host(raw_patch)
            del raw_patch
            position_embedding_table = load_weight_to_host(position_prefix)

            def norm_pair(prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
                return resident_tensor(prefix + ".weight"), resident_tensor(prefix + ".bias")

            def linear_with_bias(prefixes: tuple[str, ...]):
                if len(prefixes) == 1:
                    prefix = prefixes[0]
                    return load_weight_to_host(prefix), resident_tensor(prefix + ".bias")
                formats = [weight_format(prefix)[0] for prefix in prefixes]
                if len(set(formats)) != 1:
                    raise ValueError(f"mixed vision quantization across fused group {prefixes!r}")
                parts = [dequant_weight(prefix) for prefix in prefixes]
                shape = (sum(part.shape[0] for part in parts), parts[0].shape[1])
                _, weight = take_host(shape)
                offset = 0
                for part in parts:
                    weight[offset:offset + part.shape[0]].copy_(part)
                    offset += part.shape[0]
                record_numeric_tensor(weight)
                del parts
                bias = fused_biases(prefixes)
                return weight, bias

            ln_pre = norm_pair(TOWER_PREFIX + "ln_pre")
            ln_post = norm_pair(TOWER_PREFIX + "ln_post")
            layers = []
            for qkv, proj, fc1, fc2, norm1, norm2 in layer_prefixes:
                qkv_weight, qkv_bias = linear_with_bias(qkv)
                proj_weight, proj_bias = linear_with_bias(proj)
                fc1_weight, fc1_bias = linear_with_bias(fc1)
                fc2_weight, fc2_bias = linear_with_bias(fc2)
                layers.append(
                    VisionLayerWeights(
                        norm1=norm_pair(norm1),
                        norm2=norm_pair(norm2),
                        qkv_weight=qkv_weight,
                        qkv_bias=qkv_bias,
                        proj_weight=proj_weight,
                        proj_bias=proj_bias,
                        fc1_weight=fc1_weight,
                        fc1_bias=fc1_bias,
                        fc2_weight=fc2_weight,
                        fc2_bias=fc2_bias,
                    )
                )
            adapter_fc1 = load_weight_to_host(tail_prefixes[0])
            adapter_fc2 = load_weight_to_host(tail_prefixes[1])
            projection = load_weight_to_host(tail_prefixes[2])
        if cuda:
            torch.cuda.synchronize(device)
        return cls(
            layer_types=tuple(v["layer_types"]),
            layer_norm_eps=float(v["layer_norm_eps"]),
            rope_theta=float(v["rope_parameters"]["rope_theta"]),
            patch_embedding=patch_embedding,
            position_embedding_table=position_embedding_table,
            ln_pre=ln_pre,
            ln_post=ln_post,
            layers=tuple(layers),
            adapter_fc1=adapter_fc1,
            adapter_fc2=adapter_fc2,
            projection=projection,
            allocated_bytes=(allocated_tensor_bytes(device) - before) if cuda else 0,
            mapped_host_bytes=sum(_host_region_nbytes(region) for region in host_regions),
            host_regions=tuple(host_regions),
        )


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    orig_q, orig_k = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    cf, sf = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    return (
        ((qf * cf) + (rotate_half(qf) * sf)).to(orig_q),
        ((kf * cf) + (rotate_half(kf) * sf)).to(orig_k),
    )


def _projection_with(projection, weight):
    rebound = copy(projection)
    rebound.weight = weight
    return rebound


class _VisionEncoderLayer(torch.nn.Module):
    def __init__(
        self,
        weights: VisionLayerWeights,
        scratch: VisionScratch,
        attention,
        eps: float,
        *,
        session: PreparationSession,
        workspace: ScratchArena,
        name: str,
        example_weights: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.norm1_weight, self.norm1_bias = weights.norm1
        self.norm2_weight, self.norm2_bias = weights.norm2
        self.eps = eps
        self.attention = attention
        example_weights = {} if example_weights is None else example_weights
        self.qkv = prepare_projection(
            scratch.hidden,
            example_weights.get("qkv_weight", weights.qkv_weight),
            scratch.qkv,
            session=session,
            name=name + ".attn.qkv",
            workspace=workspace,
            activation_mode="auto",
            bias=weights.qkv_bias,
        ).functional(session=session)
        self.proj = prepare_projection(
            scratch.attended,
            example_weights.get("proj_weight", weights.proj_weight),
            scratch.projected,
            session=session,
            name=name + ".attn.proj",
            workspace=workspace,
            activation_mode="auto",
            bias=weights.proj_bias,
        ).functional(session=session)
        self.fc1 = prepare_projection(
            scratch.hidden,
            example_weights.get("fc1_weight", weights.fc1_weight),
            scratch.intermediate,
            session=session,
            name=name + ".mlp.fc1",
            workspace=workspace,
            activation_mode=projection_activation_mode(weights.fc1_weight),
            bias=weights.fc1_bias,
        ).functional(session=session)
        self.fc2 = prepare_projection(
            scratch.intermediate,
            example_weights.get("fc2_weight", weights.fc2_weight),
            scratch.projected,
            session=session,
            name=name + ".mlp.fc2",
            workspace=workspace,
            activation_mode="auto",
            bias=weights.fc2_bias,
        ).functional(session=session)

    def forward(
        self,
        hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        staged_weights: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        normed = F.layer_norm(hidden, (VISION_HIDDEN,), self.norm1_weight, self.norm1_bias, self.eps)
        weights = {} if staged_weights is None else staged_weights
        qkv = self.qkv(normed, weight=weights.get("qkv_weight")).view(-1, 3, VISION_HEADS, VISION_HEAD_DIM)
        q, k = _apply_vision_rope(qkv[:, 0], qkv[:, 1], cos, sin)
        attended = self.attention(q.contiguous(), k.contiguous(), qkv[:, 2].contiguous(), cu_seqlens)
        hidden = hidden + self.proj(
            attended.reshape(-1, VISION_HIDDEN), weight=weights.get("proj_weight")
        )
        normed = F.layer_norm(hidden, (VISION_HIDDEN,), self.norm2_weight, self.norm2_bias, self.eps)
        hidden = hidden + self.fc2(
            F.gelu(self.fc1(normed, weight=weights.get("fc1_weight"))),
            weight=weights.get("fc2_weight"),
        )
        return hidden


class PreparedVision:
    """Prepared Muse Glimmer 1.5 vision encoder for one patch capacity."""

    def __init__(
        self,
        weights: VisionWeights,
        scratch: VisionScratch,
        inputs: VisionInputs,
        *,
        session: PreparationSession,
        workspace: ScratchArena,
        name: str = "vision",
        stage_weights: bool = False,
        kernel_copy: bool = True,
    ) -> None:
        self.weights = weights
        self.scratch = scratch
        self.inputs = inputs
        self.capacity = scratch.patches.shape[0]
        self.max_windows = window_capacity(self.capacity, 1)
        device = scratch.patches.device
        self.staged = bool(stage_weights)
        self.kernel_copy = bool(kernel_copy)
        self._example_slab = None
        if self.staged:
            self.layer_sources, self.resident_sources, self.tail_sources, example_weight = (
                self._prepare_staging(weights, device)
            )
        else:
            self.layer_sources = self.resident_sources = self.tail_sources = None

            def example_weight(tensor):
                return tensor

        spatial_dim = VISION_HEAD_DIM // 2
        inv_freq = 1.0 / (
            weights.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim)
        )
        self.inv_freq = persistent_copy(inv_freq)

        attentions = {}
        if "window_attention" in weights.layer_types:
            attentions["window_attention"] = PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                scratch.cu_window_seqlens,
                scratch.attended.view_as(scratch.query),
                session=session,
                workspace=workspace,
                name=name + ".window_attn",
                max_seqlen=min(self.capacity, WINDOW_PATCHES),
            ).functional(session=session)
        if "full_attention" in weights.layer_types:
            attentions["full_attention"] = PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                scratch.cu_seqlens,
                scratch.attended.view_as(scratch.query),
                session=session,
                workspace=workspace,
                name=name + ".full_attn",
                max_seqlen=self.capacity,
            ).functional(session=session)

        with NumericStorage() if self.staged else nullcontext():
            self.patch_embedding = prepare_projection(
                scratch.patches,
                example_weight(weights.patch_embedding),
                scratch.hidden,
                session=session,
                name=name + ".patch_embedding",
                workspace=workspace,
            ).functional(session=session)
            self.layers = [
                _VisionEncoderLayer(
                    layer_weights,
                    scratch,
                    attentions[kind],
                    weights.layer_norm_eps,
                    session=session,
                    workspace=workspace,
                    name=f"{name}.layers.{index}",
                    example_weights=(
                        None if not self.staged
                        else {
                            key: example_weight(source)
                            for key, source in self.layer_sources[index].items()
                        }
                    ),
                )
                for index, (layer_weights, kind) in enumerate(zip(weights.layers, weights.layer_types, strict=True))
            ]
            self.adapter_fc1 = prepare_projection(
                scratch.merged,
                example_weight(weights.adapter_fc1),
                scratch.adapter_intermediate,
                session=session,
                name=name + ".adapter.fc1",
                workspace=workspace,
            ).functional(session=session)
            self.adapter_fc2 = prepare_projection(
                scratch.adapter_intermediate,
                example_weight(weights.adapter_fc2),
                scratch.adapted,
                session=session,
                name=name + ".adapter.fc2",
                workspace=workspace,
            ).functional(session=session)
            self.projection = prepare_projection(
                scratch.adapted,
                example_weight(weights.projection),
                scratch.output,
                session=session,
                name=name + ".projection",
                workspace=workspace,
            ).functional(session=session)
        if self.staged:
            register_finalizer(session, self._release_examples)

    def _prepare_staging(self, weights: VisionWeights, device: torch.device):
        layer_sources = tuple(
            {
                key: getattr(layer, key)
                for key in ("qkv_weight", "proj_weight", "fc1_weight", "fc2_weight")
            }
            for layer in weights.layers
        )
        resident_sources = {
            "patch_embedding": weights.patch_embedding,
            "position_embedding_table": weights.position_embedding_table,
        }
        tail_sources = {
            "adapter_fc1": weights.adapter_fc1,
            "adapter_fc2": weights.adapter_fc2,
            "projection": weights.projection,
        }
        tensors = [
            *(tensor for sources in layer_sources for tensor in sources.values()),
            *resident_sources.values(),
            *tail_sources.values(),
        ]
        for tensor in tensors:
            if (not isinstance(tensor, torch.Tensor) or tensor.device != device
                    or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()):
                raise ValueError("host-vision staging requires contiguous BF16 vision weights on the rank device")
        slab = torch.zeros((max(tensor.numel() for tensor in tensors),), dtype=torch.bfloat16, device=device)
        self._example_slab = slab

        def example_weight(tensor):
            return slab[: tensor.numel()].view(tensor.shape)

        return layer_sources, resident_sources, tail_sources, example_weight

    def _release_examples(self):
        self.patch_embedding = _projection_with(self.patch_embedding, None)
        for layer in self.layers:
            layer.qkv = _projection_with(layer.qkv, None)
            layer.proj = _projection_with(layer.proj, None)
            layer.fc1 = _projection_with(layer.fc1, None)
            layer.fc2 = _projection_with(layer.fc2, None)
        self.adapter_fc1 = _projection_with(self.adapter_fc1, None)
        self.adapter_fc2 = _projection_with(self.adapter_fc2, None)
        self.projection = _projection_with(self.projection, None)
        self._example_slab = None

    def _rotary_embeddings(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # Transformers MuseGlimmer flips (row, col) -> (col, row) and adds 1 before axial RoPE.
        coords = positions.flip(-1) + 1
        freqs = coords[..., None].float() * self.inv_freq
        cos_hw = torch.cat((freqs[:, 0].cos(), freqs[:, 1].cos()), dim=-1)
        sin_hw = torch.cat((freqs[:, 0].sin(), freqs[:, 1].sin()), dim=-1)
        return (
            torch.cat((cos_hw, cos_hw), dim=-1).to(dtype),
            torch.cat((sin_hw, sin_hw), dim=-1).to(dtype),
        )

    def __call__(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        w = self.weights
        live = torch.arange(self.capacity, device=patches.device) < num_patches
        grid_h = torch.where(live, positions[:, 0], 0).amax() + 1
        grid_w = torch.where(live, positions[:, 1], 0).amax() + 1

        if self.staged:
            staged = stage_copies(patches, self.resident_sources, kernel_copy=self.kernel_copy)
            embeddings = self.patch_embedding(patches, weight=staged["patch_embedding"])
            position_embedding_table = staged["position_embedding_table"]
        else:
            embeddings = self.patch_embedding(patches)
            position_embedding_table = w.position_embedding_table
        pos_embeds = bilinear_position_embeddings(
            position_embedding_table, positions, live, grid_h, grid_w
        )
        hidden = F.layer_norm(
            embeddings + pos_embeds.to(embeddings.dtype),
            (VISION_HIDDEN,),
            w.ln_pre[0],
            w.ln_pre[1],
            w.layer_norm_eps,
        )

        perm, inv_perm, cu_window = window_partition(positions, live, grid_h, grid_w, self.max_windows)
        hidden = hidden[perm]
        cos, sin = self._rotary_embeddings(positions[perm], hidden.dtype)
        cu_map = {"window_attention": cu_window, "full_attention": cu_seqlens}
        for index, (kind, layer) in enumerate(zip(w.layer_types, self.layers, strict=True)):
            if self.staged:
                staged = stage_copies(hidden, self.layer_sources[index], kernel_copy=self.kernel_copy)
                hidden = layer(hidden, cu_map[kind], cos, sin, staged_weights=staged)
            else:
                hidden = layer(hidden, cu_map[kind], cos, sin)

        # Inv_perm restores Helios PatchMerge's 2x2 spatial-block order (bh, bw, 2, 2).
        restored = F.layer_norm(hidden[inv_perm], (VISION_HIDDEN,), w.ln_post[0], w.ln_post[1], w.layer_norm_eps)
        merged = restored.view(self.capacity // 4, 4, VISION_HIDDEN).permute(0, 2, 1).reshape(
            self.capacity // 4, MERGED_HIDDEN
        ).contiguous()
        if self.staged:
            staged = stage_copies(
                merged, {"adapter_fc1": self.tail_sources["adapter_fc1"]}, kernel_copy=self.kernel_copy
            )
            first = F.gelu(self.adapter_fc1(merged, weight=staged["adapter_fc1"]))
            staged = stage_copies(
                first, {"adapter_fc2": self.tail_sources["adapter_fc2"]}, kernel_copy=self.kernel_copy
            )
            adapted = F.gelu(self.adapter_fc2(first, weight=staged["adapter_fc2"]))
            staged = stage_copies(
                adapted, {"projection": self.tail_sources["projection"]}, kernel_copy=self.kernel_copy
            )
            projected = self.projection(adapted, weight=staged["projection"])
        else:
            adapted = F.gelu(self.adapter_fc2(F.gelu(self.adapter_fc1(merged))))
            projected = self.projection(adapted)
        # Weightless perception_emb_norm matches MuseGlimmerModel.get_image_features.
        normed = projected.float() * torch.rsqrt(projected.float().pow(2).mean(dim=-1, keepdim=True) + PERCEPTION_NORM_EPS)
        return normed.to(projected.dtype)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        s = self.scratch
        return tuple(getattr(s, field) for field in s.__dataclass_fields__)


class PreparedVisionGeneration:
    """Validate Bracketed image inputs, encode one image, and publish to VisionState."""

    def __init__(self, encoder: PreparedVision, state, records, frame, sequence) -> None:
        self.encoder = encoder
        self.state = state
        self.capacity = encoder.capacity
        self.publish = PreparedFeaturePublication(state, encoder.inputs, records, frame, sequence)

    def __call__(self) -> None:
        e, state = self.encoder, self.state
        i, r = e.inputs, state.requests
        capacity = self.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count = i.vision_num_patches
        features = i.vision_num_features
        offset = i.vision_feature_offset

        valid = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        valid &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid &= (count > 0) & (count <= capacity) & (count == features * 4)
        valid &= (offset >= 0) & (offset + features <= FEATURES)
        valid &= (offset == 0) | ((state.generation[slot] == i.vision_generation) & (state.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (state.feature_slot >= 0) & (state.feature_slot < state.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < capacity))).all()

        errors = (~valid).to(torch.int32)
        clean_patches = torch.where(valid & live[:, None], pixels, 0.0).to(torch.bfloat16)
        clean_positions = torch.where(valid & live[:, None], positions, 0)
        clean_cu = torch.where(valid, i.vision_cu_seqlens, 0)
        clean_count = torch.where(valid, count, 0)
        clean_features = torch.where(valid, features, 0)

        output = e(clean_patches, clean_positions, clean_cu, clean_count)
        active = torch.arange(capacity // 4, device=count.device) < clean_features
        errors = errors | (~((~active[:, None]) | torch.isfinite(output)).all()).int() * 64
        self.publish(output, clean_features, errors)
