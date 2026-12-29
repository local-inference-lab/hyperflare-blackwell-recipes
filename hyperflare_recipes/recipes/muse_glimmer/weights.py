# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the text projections for each rank from the mixed ModelOpt checkpoint."""

from dataclasses import dataclass, replace
from functools import cached_property
import json
from pathlib import Path

import torch

from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    quantize_bf16_linear_as_mxfp8,
    transient_storage_context,
)
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig, PREFIX, glimmer_quantized_layers

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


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
        vision: bool = False,
        steering_sidecar: str | Path | None = None,
        expected_steering_sha256: str | None = None,
        online_mxfp8: bool = False,
    ):
        config = ModelConfig.load(manifest.metadata_path)
        first, last, width = config.vocabulary_partition(shard)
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
        with transient_storage_context(core_storage), GlimmerLoader(
            manifest, device, prefixes=(PREFIX + ".", "lm_head."), progress=progress
        ) as loader:
            embedding = loader.load_embedding(config, shard)
            norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
            head = loader.load_head(first, last, width, online_mxfp8=online_mxfp8)
            head_rows = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
            if head_rows != width:
                raise ValueError("The Glimmer head must match the padded vocabulary partition")
            layers = tuple(loader.load_layer(i, config, shard) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import load_draft
            with transient_storage_context(core_storage):
                draft = load_draft(draft_snapshot, config.draft, device, shard, progress=progress)
        vision_weights = None
        if vision:
            from .vision import VisionWeights

            with transient_storage_context(core_storage):
                vision_weights = VisionWeights.load(manifest, config, device, progress=progress)
        return cls(
            config,
            shard,
            embedding,
            norm,
            head,
            layers,
            allocated_tensor_bytes(device) - before,
            draft=draft,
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
        if "lm_head" in self.quantization:
            if online_mxfp8:
                raise ValueError("lm_head is already quantized; --online-mxfp8 requires a BF16 lm_head")
            return self.load_linear_group(
                ("lm_head",),
                row_ranges=((first, last),),
                row_alignment=width,
                scale_name=self.scale_name(("lm_head",)),
            )
        if self.linear_format("lm_head") != "bfloat16":
            raise ValueError("unquantized lm_head must be stored in BF16")
        head_bf16 = self.load_padded_tensor("lm_head.weight", rows=(first, first + width), temporary=online_mxfp8)
        if online_mxfp8:
            head = quantize_bf16_linear_as_mxfp8(head_bf16, retain_scale_rows=False, rows_per_chunk=1024)
            del head_bf16
            return head
        return head_bf16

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
