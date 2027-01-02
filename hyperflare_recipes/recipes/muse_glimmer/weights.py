# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the text projections for each rank from the mixed ModelOpt checkpoint."""

from dataclasses import dataclass, replace
from functools import cached_property
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.lcm_partitions import (
    annotate_tree as _annotate_tree,
    partition_2d as _partition_2d,
    partition_segments_contiguous_bytes as _partition_segments_dim0,
)
from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    quantize_bf16_linear_as_mxfp8,
    transient_storage_context,
)
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import (
    Opaque,
    Replicated,
    annotate_partition,
    partition_dim0,
    partition_dim1,
    weight_container,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import FP4_E2M1_TABLE as _FP4_E2M1_TABLE, ModelConfig, PREFIX, glimmer_quantized_layers


@weight_container(("qkv", "output", "input_norm", "post_attention_norm", "pre_feedforward_norm",
                   "post_feedforward_norm", "mlp_gate_up", "mlp_down", "k_scale", "v_scale"))
@dataclass(frozen=True)
class LayerWeights:
    qkv: object
    output: object
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp_gate_up: object
    mlp_down: object
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    draft_head: object | None = None
    vision: object | None = None
    steering: SteeringSidecarV2 | None = None
    scale_scratch: tuple = ()

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        shard,
        progress=None,
        core_storage=None,
        draft_snapshot=None,
        draft_head_quantization: str | None = None,
        draft_body_quantization: str | None = None,
        vision: bool = False,
        host_allocator=None,
        steering_sidecar: str | Path | None = None,
        expected_steering_sha256: str | None = None,
        online_mxfp8: bool = False,
    ):
        config = ModelConfig.load(manifest.metadata_path)
        first, last, width = config.vocabulary_partition(shard)
        if draft_head_quantization is not None and draft_snapshot is None:
            raise ValueError("Muse-Glimmer draft_head_quantization requires a resolved draft checkpoint")
        if draft_snapshot is not None:
            from .draft_config import DraftConfig
            config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
        before = allocated_tensor_bytes(device)
        steering = None
        if steering_sidecar is not None:
            steering = SteeringSidecarV2.load(
                Path(steering_sidecar).expanduser(),
                torch.device(device),
                hidden_size=config.hidden,
                layer_count=config.layers,
                label="Muse-Glimmer",
            )
            loaded_sha256 = steering.sha256.hex()
            if expected_steering_sha256 is not None and loaded_sha256 != expected_steering_sha256:
                raise ValueError(
                    "Muse-Glimmer --steering-sidecar contents changed during preparation: "
                    f"expected SHA-256 {expected_steering_sha256}, loaded {loaded_sha256}"
                )
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import load_draft
            with transient_storage_context(core_storage):
                draft = load_draft(draft_snapshot, config.draft, device, shard, progress=progress, draft_body_quantization=draft_body_quantization)
        with transient_storage_context(core_storage), GlimmerLoader(
            manifest, device, prefixes=(PREFIX + ".", "lm_head."), progress=progress
        ) as loader:
            embedding = loader.load_embedding(config, shard)
            norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
            head, draft_head = loader.load_head_pair(
                first,
                last,
                width,
                online_mxfp8=online_mxfp8,
                draft_head_quantization=draft_head_quantization,
                draft_norm=None if draft is None else draft.norm,
            )
            head_rows = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
            if head_rows != width:
                raise ValueError("The Glimmer head must match the padded vocabulary partition")
            if draft_head is not None and draft_head.out_features != width:
                raise ValueError("The Glimmer draft head must match the padded vocabulary partition")
            layers = tuple(loader.load_layer(i, config, shard) for i in range(config.layers))
        vision_weights = None
        if vision:
            from .vision import VisionWeights

            with transient_storage_context(core_storage):
                vision_weights = VisionWeights.load(
                    manifest, config, device, progress=progress, host_allocator=host_allocator,
                )
        return cls(
            config,
            shard,
            embedding,
            norm,
            head,
            layers,
            allocated_tensor_bytes(device) - before,
            draft=draft,
            draft_head=draft_head,
            vision=vision_weights,
            steering=steering,
        )


class GlimmerLoader(DirectWeightLoader):
    @cached_property
    def quantization(self):
        raw = json.loads((self.manifest.metadata_path / "config.json").read_text())
        if raw.get("quantization_config") is None:
            return {}
        layers, _ = glimmer_quantized_layers(raw)
        return layers

    def scale_name(self, prefixes: tuple[str, ...]) -> str:
        has_inv = [f"{p}.weight_scale_inv" in self._sources for p in prefixes]
        if any(has_inv) and not all(has_inv):
            raise ValueError(f"mixed weight_scale_inv / weight_scale across fused group {prefixes!r}")
        return "weight_scale_inv" if all(has_inv) else "weight_scale"

    def _load_kv_scales(self, attn_prefix: str, *, required: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        proj_pair = (f"{attn_prefix}.k_proj.k_scale", f"{attn_prefix}.v_proj.v_scale")
        flat_pair = (f"{attn_prefix}.k_scale", f"{attn_prefix}.v_scale")
        has_proj = tuple(name in self._sources for name in proj_pair)
        has_flat = tuple(name in self._sources for name in flat_pair)
        if any(has_proj) and any(has_flat):
            raise ValueError(f"{attn_prefix}: ambiguous KV scale tensors (found both k_proj.k_scale and k_scale)")
        pair = proj_pair if any(has_proj) else flat_pair
        present = has_proj if any(has_proj) else has_flat
        if present[0] != present[1]:
            raise ValueError(f"{attn_prefix}: {pair[0]} and {pair[1]} must be paired")
        if not present[0]:
            if required:
                raise ValueError(f"{attn_prefix}: kv_cache_quant_algo='FP8' requires paired k_scale and v_scale")
            return None, None
        loaded = []
        for name in pair:
            raw = self.load_tensor(name, temporary=True)
            if not raw.is_floating_point() or raw.numel() != 1:
                raise ValueError(f"{name}: KV cache scale must be a finite positive scalar")
            scale = raw.reshape(1).to(torch.float32)
            if not bool(
                torch.isfinite(scale).all()
                and (scale > 0).all()
                and torch.isfinite(scale.reciprocal()).all()
            ):
                raise ValueError(f"{name}: KV cache scale must be a finite positive scalar")
            loaded.append(persistent_copy(scale))
        return loaded[0], loaded[1]

    def load_head(self, first, last, width, *, online_mxfp8: bool = False):
        """Both ranks need the same output width, including the final vocabulary tail."""
        head, _ = self.load_head_pair(first, last, width, online_mxfp8=online_mxfp8)
        return head

    def load_head_pair(
        self,
        first,
        last,
        width,
        *,
        online_mxfp8: bool = False,
        draft_head_quantization: str | None = None,
        draft_norm: torch.Tensor | None = None,
    ):
        """Load the target lm_head shard and optionally build a quantized draft proposal head."""
        if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported Muse-Glimmer draft_head_quantization: {draft_head_quantization!r}")
        if "lm_head" in self.quantization:
            if online_mxfp8:
                raise ValueError("lm_head is already quantized; --online-mxfp8 requires a BF16 lm_head")
            head = self.load_linear_group(
                ("lm_head",),
                row_ranges=((first, last),),
                row_alignment=width,
                scale_name=self.scale_name(("lm_head",)),
            )
            if draft_head_quantization is None:
                return head, None
            if draft_head_quantization == "mxfp8":
                raise ValueError("--draft-head-quantization mxfp8 requires an unquantized BF16 lm_head")
            from hyperflare_recipes.components.vocabulary import norm_channel_importance, nvfp4_draft_projection

            importance = None if draft_norm is None else norm_channel_importance(draft_norm)
            return head, nvfp4_draft_projection(head, channel_importance=importance)
        if self.linear_format("lm_head") != "bfloat16":
            raise ValueError("unquantized lm_head must be stored in BF16")
        if draft_head_quantization == "mxfp8" and online_mxfp8:
            raise ValueError("--draft-head-quantization mxfp8 is redundant with --online-mxfp8 on a BF16 lm_head")
        head_bf16 = self.load_padded_tensor("lm_head.weight", rows=(first, first + width), temporary=online_mxfp8)
        draft_head = None
        if draft_head_quantization == "nvfp4":
            from hyperflare_recipes.components.vocabulary import norm_channel_importance, nvfp4_draft_head

            importance = None if draft_norm is None else norm_channel_importance(draft_norm)
            draft_head = nvfp4_draft_head(head_bf16, channel_importance=importance)
        elif draft_head_quantization == "mxfp8":
            from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

            draft_head = mxfp8_draft_head(head_bf16)
        if online_mxfp8:
            head = quantize_bf16_linear_as_mxfp8(head_bf16, retain_scale_rows=False, rows_per_chunk=1024)
            del head_bf16
            return head, draft_head
        return head_bf16, draft_head

    def load_embedding(self, config, shard):
        """Load BF16 embeddings directly or dequantize NVFP4/W4A16_NVFP4 rows in bounded chunks."""
        prefix = PREFIX + ".embed_tokens"
        vocab, hidden = config.vocabulary, config.hidden
        source = self._sources[f"{prefix}.weight"]
        first, last = shard.partition(hidden, alignment=16)
        local_hidden = last - first
        if prefix not in self.quantization:
            if source.dtype != torch.bfloat16 or source.shape != (vocab, hidden):
                raise ValueError(f"{prefix}: expected BF16 {(vocab, hidden)} embedding table")
            unexpected = [name for name in self._sources if name.startswith(prefix + ".") and name != prefix + ".weight"]
            if unexpected:
                raise ValueError(f"{prefix}: unexpected quantization tensors {unexpected!r} for BF16 embedding")
            out = persistent_empty((vocab, local_hidden), dtype=torch.bfloat16, device=self.device)
            chunk_rows = 4096
            for start in range(0, vocab, chunk_rows):
                rows = min(chunk_rows, vocab - start)
                self._copy(out[start:start + rows], source[start:start + rows, first:last], numeric=False)
            self._session.flush()
            record_numeric_tensor(out)
            return out
        scale = self._sources[f"{prefix}.weight_scale"]
        scale2 = self._sources[f"{prefix}.weight_scale_2"]
        if (source.dtype != torch.uint8 or source.shape != (vocab, hidden // 2)
                or scale.dtype != torch.float8_e4m3fn or scale.shape != (vocab, hidden // 16)
                or scale2.dtype != torch.float32 or scale2.numel() != 1
                or not bool((torch.isfinite(scale2) & (scale2 > 0)).all())):
            raise ValueError(f"{prefix}: invalid NVFP4 embedding storage")
        gain = float(scale2.item())
        source = source[:, first // 2:last // 2]
        scale = scale[:, first // 16:last // 16]
        out = persistent_empty((vocab, local_hidden), dtype=torch.bfloat16, device=self.device)
        lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=self.device)
        chunk_rows = 4096
        w_buf = torch.empty((chunk_rows, local_hidden // 2), dtype=torch.uint8, device=self.device)
        s_buf = torch.empty((chunk_rows, local_hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        for start in range(0, vocab, chunk_rows):
            rows = min(chunk_rows, vocab - start)
            w = w_buf[:rows]
            s = s_buf[:rows]
            self._copy(w, source[start:start + rows], numeric=False)
            self._copy(s, scale[start:start + rows], numeric=False)
            self._session.flush()
            lo = lut[(w & 0x0F).to(torch.int64)]
            hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
            deq = torch.stack((lo, hi), dim=-1).view(rows, local_hidden // 16, 16)
            out[start:start + rows].copy_(
                (deq * (s.float() * gain).unsqueeze(-1)).reshape(rows, local_hidden).to(torch.bfloat16)
            )
        record_numeric_tensor(out)
        return out

    def load_layer(self, index, config, shard):
        a = config.attention(index)
        q = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        kv = shard.partition(a.kv_heads * a.key_dim, alignment=a.key_dim)
        intermediate = shard.partition(config.intermediate, alignment=128)
        base = f"{PREFIX}.layers.{index}"
        qkv_prefixes = tuple(f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate"))
        qkv = self.load_linear_group(
            qkv_prefixes, row_ranges=(q, kv, kv, q), scale_name=self.scale_name(qkv_prefixes)
        )
        o_prefix = base + ".self_attn.o_proj"
        output = self.load_linear_group(
            (o_prefix,), column_range=q, scale_name=self.scale_name((o_prefix,))
        )
        if config.kv_cache_quant_algo == "FP8":
            k_scale, v_scale = self._load_kv_scales(base + ".self_attn", required=True)
        else:
            k_scale, v_scale = None, None
        norms = self.load_tensors(tuple(
            f"{base}.{name}_layernorm.weight"
            for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        ))
        gate_up = self.load_linear_group(
            (base + ".mlp.gate_proj", base + ".mlp.up_proj"), row_ranges=(intermediate, intermediate)
        )
        down = self.load_linear(base + ".mlp.down_proj", columns=intermediate)
        return LayerWeights(qkv, output, *norms, gate_up, down, k_scale=k_scale, v_scale=v_scale)


def _unwrap_packed_tensor_fp8(linear):
    """Unwrap TensorFP8Weight's ``packed`` payload and annotate its scalar ``input_scale``."""
    packed = getattr(linear, "packed", None)
    if packed is None:
        return None
    input_scale = getattr(linear, "input_scale", None)
    if isinstance(input_scale, torch.Tensor):
        annotate_partition(input_scale, Replicated() if input_scale.numel() == 1 else Opaque())
    return packed


def _annotate_linear_segments_dim0(
    linear,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    segment_rows: tuple[int, ...],
) -> None:
    """Annotate a row-sharded BF16, TensorFP8, MXFP8, or NVFP4 linear projection."""
    count = len(shard_indices)
    opaque = Opaque()
    replicated = Replicated()
    total_rows = sum(segment_rows)

    if isinstance(linear, GroupedLinearWeights):
        _annotate_tree(linear, opaque)
        return

    if isinstance(linear, torch.Tensor):
        if (
            linear.ndim == 2
            and linear.is_contiguous()
            and int(linear.shape[0]) == total_rows
            and all(rows > 0 and rows % count == 0 for rows in segment_rows)
        ):
            annotate_partition(
                linear, _partition_segments_dim0(linear, lcm_shards, shard_indices, segment_units=segment_rows)
            )
        else:
            annotate_partition(linear, opaque)
        return

    packed = _unwrap_packed_tensor_fp8(linear)
    if packed is not None:
        _annotate_linear_segments_dim0(packed, lcm_shards, shard_indices, segment_rows=segment_rows)
        return

    inner = getattr(linear, "weight", linear)
    values = getattr(inner, "values", None)
    scale_mma = getattr(inner, "scale_mma", None)
    scale_rows = getattr(inner, "scale_rows", None)
    values_tiled = getattr(inner, "values_tiled", None)
    block_scale = getattr(inner, "block_scale", None)
    if values is None or scale_mma is None:
        _annotate_tree(linear, opaque)
        return

    out_features = int(getattr(linear, "out_features", total_rows))
    unpadded = (
        int(values.shape[0]) == total_rows
        and out_features == total_rows
        and all(rows > 0 and rows % count == 0 for rows in segment_rows)
    )
    if unpadded and values.is_contiguous():
        annotate_partition(
            values, _partition_segments_dim0(values, lcm_shards, shard_indices, segment_units=segment_rows)
        )
    else:
        annotate_partition(values, opaque)

    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % total_rows == 0
        ):
            annotate_partition(
                scale_rows, _partition_segments_dim0(scale_rows, lcm_shards, shard_indices, segment_units=segment_rows)
            )
        else:
            annotate_partition(scale_rows, opaque)

    # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as [32, 4, m_tiles, 4, k_tiles, 1].
    m_tiles = int(scale_mma.shape[2])
    tile_segments = tuple(rows // 128 for rows in segment_rows)
    tile_aligned = (
        unpadded
        and all(rows % (128 * count) == 0 for rows in segment_rows)
        and sum(tile_segments) == m_tiles
    )
    if (
        tile_aligned
        and (scale_mma.numel() * scale_mma.element_size()) % m_tiles == 0
    ):
        annotate_partition(
            scale_mma, _partition_segments_dim0(scale_mma, lcm_shards, shard_indices, segment_units=tile_segments)
        )
    else:
        annotate_partition(scale_mma, opaque)

    # TensorFP8LinearWeight.block_scale is a contiguous 2D (m_tiles, k_tiles) float32 plane.
    if isinstance(block_scale, torch.Tensor):
        if (
            tile_aligned
            and block_scale.ndim == 2
            and block_scale.is_contiguous()
            and int(block_scale.shape[0]) == m_tiles
        ):
            annotate_partition(
                block_scale,
                _partition_segments_dim0(block_scale, lcm_shards, shard_indices, segment_units=tile_segments),
            )
        else:
            annotate_partition(block_scale, opaque)

    if values_tiled is not None:
        annotate_partition(values_tiled, opaque)
    for attr in ("global_scale", "activation_global_scale", "output_scale"):
        scalar = getattr(linear, attr, None)
        if isinstance(scalar, torch.Tensor):
            annotate_partition(scalar, replicated if scalar.numel() == 1 else opaque)


def _annotate_linear_dim1(
    linear,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    expected_k: int,
    full_k: int | None = None,
) -> None:
    """Annotate a column-sharded BF16, TensorFP8, MXFP8, or NVFP4 linear projection."""
    count = len(shard_indices)
    opaque = Opaque()
    replicated = Replicated()

    if isinstance(linear, GroupedLinearWeights):
        _annotate_tree(linear, opaque)
        return

    if isinstance(linear, torch.Tensor):
        global_k_ok = full_k is None or full_k % lcm_shards == 0
        if (
            linear.ndim == 2
            and linear.is_contiguous()
            and int(linear.shape[1]) == expected_k
            and expected_k % count == 0
            and global_k_ok
        ):
            annotate_partition(linear, partition_dim1(linear, lcm_shards, shard_indices))
        else:
            annotate_partition(linear, opaque)
        return

    packed = _unwrap_packed_tensor_fp8(linear)
    if packed is not None:
        _annotate_linear_dim1(packed, lcm_shards, shard_indices, expected_k=expected_k, full_k=full_k)
        return

    inner = getattr(linear, "weight", linear)
    values = getattr(inner, "values", None)
    scale_mma = getattr(inner, "scale_mma", None)
    scale_rows = getattr(inner, "scale_rows", None)
    values_tiled = getattr(inner, "values_tiled", None)
    block_scale = getattr(inner, "block_scale", None)
    if values is None or scale_mma is None:
        _annotate_tree(linear, opaque)
        return

    is_nvfp4 = hasattr(linear, "global_scale")
    m_rows = int(values.shape[0])
    k_storage = int(values.shape[1])
    k_local = k_storage * 2 if is_nvfp4 else k_storage
    in_features = int(getattr(linear, "in_features", k_local))
    padded_in_features = int(getattr(linear, "padded_in_features", k_local))
    # One swizzled MMA k_tile spans 4 scale groups: 64 elements for NVFP4 (group 16) or 128 for MXFP8/TensorFP8.
    k_tile_elems = 64 if is_nvfp4 else 128
    global_k_ok = full_k is None or full_k % (lcm_shards * k_tile_elems) == 0
    is_unpadded = (
        padded_in_features == in_features
        and k_local == in_features
        and k_local == expected_k
        and global_k_ok
    )
    if is_unpadded and values.is_contiguous() and k_storage % count == 0:
        annotate_partition(values, partition_dim1(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, opaque)

    if scale_rows is not None:
        if (
            is_unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % (m_rows * count) == 0
        ):
            annotate_partition(
                scale_rows, _partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=m_rows)
            )
        else:
            annotate_partition(scale_rows, opaque)

    m_tiles = int(scale_mma.shape[2])
    if (
        is_unpadded
        and k_local % (k_tile_elems * count) == 0
        and (scale_mma.numel() * scale_mma.element_size()) % (m_tiles * count) == 0
    ):
        annotate_partition(
            scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=m_tiles)
        )
    else:
        annotate_partition(scale_mma, opaque)

    if isinstance(block_scale, torch.Tensor):
        if (
            is_unpadded
            and block_scale.ndim == 2
            and block_scale.is_contiguous()
            and int(block_scale.shape[0]) == m_tiles
            and int(block_scale.shape[1]) * 128 == k_local
            and int(block_scale.shape[1]) % count == 0
        ):
            annotate_partition(block_scale, partition_dim1(block_scale, lcm_shards, shard_indices))
        else:
            annotate_partition(block_scale, opaque)

    if values_tiled is not None:
        annotate_partition(values_tiled, opaque)
    for attr in ("global_scale", "activation_global_scale", "output_scale"):
        scalar = getattr(linear, attr, None)
        if isinstance(scalar, torch.Tensor):
            annotate_partition(scalar, replicated if scalar.numel() == 1 else opaque)


def annotate_muse_glimmer_weights(weights: ModelWeights, *, lcm_shards: int | None) -> None:
    """Attach canonical LCM shard partition descriptors to every declared Muse-Glimmer weight tensor."""
    if lcm_shards is None or lcm_shards <= 1 or lcm_shards % weights.shard.world_size != 0:
        return
    shard = weights.shard
    config = weights.config
    atoms_per_rank = lcm_shards // shard.world_size
    my_shards = tuple(range(shard.rank * atoms_per_rank, (shard.rank + 1) * atoms_per_rank))
    replicated = Replicated()
    opaque = Opaque()

    # Embedding is column-sharded across hidden dimension [vocab, hidden // world].
    if (
        weights.embedding.is_contiguous()
        and weights.embedding.shape[1] * shard.world_size == config.hidden
        and weights.embedding.shape[1] % len(my_shards) == 0
    ):
        annotate_partition(weights.embedding, partition_dim1(weights.embedding, lcm_shards, my_shards))
    else:
        annotate_partition(weights.embedding, opaque)
    annotate_partition(weights.norm, replicated)

    # Head is row-sharded across vocabulary (opaque when tail-padded across ranks).
    vocab = config.vocabulary
    if isinstance(weights.head, torch.Tensor):
        head_out = int(weights.head.shape[0])
    elif hasattr(weights.head, "packed"):
        head_out = int(getattr(weights.head.packed, "out_features", 0))
    else:
        head_out = getattr(weights.head, "out_features", None)
    if (
        head_out is not None
        and vocab % (lcm_shards * 128) == 0
        and head_out * shard.world_size == vocab
    ):
        _annotate_linear_segments_dim0(weights.head, lcm_shards, my_shards, segment_rows=(int(head_out),))
    else:
        _annotate_tree(weights.head, opaque)
    if weights.draft_head is not None:
        # Online draft_head quantization computes per-rank global scales, so keep it opaque.
        _annotate_tree(weights.draft_head, opaque)

    # Text decoder layers.
    inter_first, inter_last = shard.partition(config.intermediate, alignment=128)
    inter_local = inter_last - inter_first
    for i, layer in enumerate(weights.layers):
        attn = config.attention(i)
        q_first, q_last = shard.partition(attn.heads * attn.key_dim, alignment=attn.key_dim)
        kv_first, kv_last = shard.partition(attn.kv_heads * attn.key_dim, alignment=attn.key_dim)
        q_local = q_last - q_first
        kv_local = kv_last - kv_first
        _annotate_linear_segments_dim0(
            layer.qkv, lcm_shards, my_shards, segment_rows=(q_local, kv_local, kv_local, q_local)
        )
        _annotate_linear_dim1(
            layer.output, lcm_shards, my_shards, expected_k=q_local, full_k=attn.heads * attn.key_dim
        )
        annotate_partition(layer.input_norm, replicated)
        annotate_partition(layer.post_attention_norm, replicated)
        annotate_partition(layer.pre_feedforward_norm, replicated)
        annotate_partition(layer.post_feedforward_norm, replicated)
        _annotate_linear_segments_dim0(
            layer.mlp_gate_up, lcm_shards, my_shards, segment_rows=(inter_local, inter_local)
        )
        _annotate_linear_dim1(
            layer.mlp_down, lcm_shards, my_shards, expected_k=inter_local, full_k=config.intermediate
        )
        if layer.k_scale is not None:
            annotate_partition(layer.k_scale, replicated)
        if layer.v_scale is not None:
            annotate_partition(layer.v_scale, replicated)

    # DFlash-2 draft weights.
    if weights.draft is not None and config.draft is not None:
        draft = weights.draft
        dc = config.draft.text
        h_first, h_last = shard.partition(int(dc["hidden_size"]), alignment=128)
        h_local = h_last - h_first
        dq_first, dq_last = shard.partition(
            int(dc["num_attention_heads"]) * int(dc["head_dim"]), alignment=int(dc["head_dim"])
        )
        dq_local = dq_last - dq_first
        dkv_first, dkv_last = shard.partition(
            int(dc["num_key_value_heads"]) * int(dc["head_dim"]), alignment=int(dc["head_dim"])
        )
        dkv_local = dkv_last - dkv_first
        di_first, di_last = shard.partition(int(dc["intermediate_size"]), alignment=128)
        di_local = di_last - di_first

        annotate_partition(draft.hidden_norm, replicated)
        annotate_partition(draft.norm, replicated)
        _annotate_tree(draft.selector, replicated)

        def _draft_shareable(linear) -> bool:
            return bool(getattr(config.draft, "is_nvfp4", True)) or isinstance(linear, torch.Tensor)

        if _draft_shareable(draft.projection):
            _annotate_linear_segments_dim0(draft.projection, lcm_shards, my_shards, segment_rows=(h_local,))
        else:
            _annotate_tree(draft.projection, opaque)

        if isinstance(draft.context_kv, torch.Tensor):
            _annotate_linear_segments_dim0(
                draft.context_kv,
                lcm_shards,
                my_shards,
                segment_rows=(dkv_local, dkv_local) * len(draft.layers),
            )
        elif hasattr(draft.context_kv, "parts") and all(_draft_shareable(p) for p in draft.context_kv.parts):
            for part in draft.context_kv.parts:
                _annotate_linear_segments_dim0(part, lcm_shards, my_shards, segment_rows=(dkv_local, dkv_local))
        else:
            _annotate_tree(draft.context_kv, opaque)

        d = dc["dflash_config"]
        full_conv_rows = 2 * int(d["conv_kernel_size"]) * (int(dc["hidden_size"]) // int(d["conv_group_size"]))
        dq_full = int(dc["num_attention_heads"]) * int(dc["head_dim"])
        di_full = int(dc["intermediate_size"])
        for dlayer in draft.layers:
            if _draft_shareable(dlayer.qkv):
                _annotate_linear_segments_dim0(
                    dlayer.qkv, lcm_shards, my_shards, segment_rows=(dq_local, dkv_local, dkv_local)
                )
            else:
                _annotate_tree(dlayer.qkv, opaque)
            if _draft_shareable(dlayer.output):
                _annotate_linear_dim1(
                    dlayer.output, lcm_shards, my_shards, expected_k=dq_local, full_k=dq_full
                )
            else:
                _annotate_tree(dlayer.output, opaque)
            if _draft_shareable(dlayer.mlp.gate_up):
                _annotate_linear_segments_dim0(
                    dlayer.mlp.gate_up, lcm_shards, my_shards, segment_rows=(di_local, di_local)
                )
            else:
                _annotate_tree(dlayer.mlp.gate_up, opaque)
            if _draft_shareable(dlayer.mlp.down):
                _annotate_linear_dim1(
                    dlayer.mlp.down, lcm_shards, my_shards, expected_k=di_local, full_k=di_full
                )
            else:
                _annotate_tree(dlayer.mlp.down, opaque)
            annotate_partition(dlayer.query_norm, replicated)
            annotate_partition(dlayer.key_norm, replicated)
            annotate_partition(dlayer.input_norm, replicated)
            annotate_partition(dlayer.post_attention_norm, replicated)
            for conv_dict in (dlayer.attention_conv, dlayer.mlp_conv):
                annotate_partition(conv_dict["base"], replicated)
                proj = conv_dict["projection"]
                if isinstance(proj, torch.Tensor):
                    if (
                        proj.is_contiguous()
                        and int(proj.shape[0]) * shard.world_size == full_conv_rows
                        and int(proj.shape[0]) % len(my_shards) == 0
                    ):
                        annotate_partition(proj, partition_dim0(proj, lcm_shards, my_shards))
                    else:
                        annotate_partition(proj, opaque)
                else:
                    proj_rows = getattr(proj, "out_features", None)
                    if proj_rows == full_conv_rows:
                        _annotate_tree(proj, replicated)
                    else:
                        _annotate_tree(proj, opaque)

    # Vision tower and steering sidecar are replicated across all TP ranks.
    if weights.vision is not None:
        _annotate_tree(weights.vision, replicated)
    if weights.steering is not None:
        _annotate_tree(weights.steering, replicated)
