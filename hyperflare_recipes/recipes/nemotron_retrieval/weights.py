# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Persistent GPU weight loader for compressed-tensors NVFP4 Nemotron-3.5 Embed & Rerank."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch

from b12x.gemm.blockscaled import pack_weight
from b12x.quantization import swizzle_block_scale
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import NemotronRetrievalConfig


class _ShardedSafetensors:
    """Lazy reader for single-file or index-sharded safetensors checkpoints."""

    def __init__(self, snapshot: Path) -> None:
        self.snapshot = Path(snapshot)
        idx_path = self.snapshot / "model.safetensors.index.json"
        self._handles: dict[str, Any] = {}
        if idx_path.is_file():
            self._weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            st_path = self.snapshot / "model.safetensors"
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                self._weight_map = {k: "model.safetensors" for k in f.keys()}

    def _handle(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(str(self.snapshot / filename), framework="pt", device="cpu")
            self._handles[filename] = h
        return h

    def get(self, name: str) -> torch.Tensor:
        fn = self._weight_map[name]
        return self._handle(fn).get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self._weight_map

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> _ShardedSafetensors:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _to_persistent(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = persistent_empty(t.shape, dtype=t.dtype, device=device)
    out.copy_(t.to(device=device, non_blocking=False))
    record_numeric_tensor(out)
    return out


def _load_bf16(reader: _ShardedSafetensors, name: str, device: torch.device) -> torch.Tensor:
    t = reader.get(name).to(torch.bfloat16).contiguous()
    return _to_persistent(t, device)


def _load_linear(reader: _ShardedSafetensors, prefix: str, device: torch.device):
    """Load one linear projection (compressed-tensors NVFP4, MXFP8, or BF16) into a b12x Weight."""
    if reader.has(f"{prefix}.weight_packed"):
        packed = reader.get(f"{prefix}.weight_packed")
        scale = reader.get(f"{prefix}.weight_scale")
        w_gs = reader.get(f"{prefix}.weight_global_scale").to(torch.float32).reshape(())
        in_gs = reader.get(f"{prefix}.input_global_scale").to(torch.float32).reshape(())

        if packed.ndim != 2 or packed.dtype != torch.uint8:
            raise ValueError(f"{prefix}: expected uint8 2D weight_packed, got {packed.dtype} {tuple(packed.shape)}")
        n, packed_k = packed.shape
        logical_k = packed_k * 2
        if logical_k <= 0 or logical_k % 16 != 0:
            raise ValueError(f"{prefix}: NVFP4 logical_k={logical_k} must be a positive multiple of 16")
        if scale.ndim != 2 or tuple(scale.shape) != (n, logical_k // 16):
            raise ValueError(
                f"{prefix}: expected NVFP4 weight_scale shape {(n, logical_k // 16)}, got {tuple(scale.shape)}"
            )
        if scale.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{prefix}: expected NVFP4 weight_scale dtype float8_e4m3fn, got {scale.dtype}")
        w_gs_val = float(w_gs.item())
        in_gs_val = float(in_gs.item())
        if not (w_gs_val > 0.0 and torch.isfinite(w_gs).item()):
            raise ValueError(f"{prefix}: invalid NVFP4 weight_global_scale={w_gs_val}")
        if not (in_gs_val > 0.0 and torch.isfinite(in_gs).item()):
            raise ValueError(f"{prefix}: invalid NVFP4 input_global_scale={in_gs_val}")
        if not bool(torch.isfinite(scale.to(torch.float32)).all().item()):
            raise ValueError(f"{prefix}: non-finite NVFP4 weight_scale")
        stored_k = ((logical_k + 127) // 128) * 128

        values = persistent_zeros((n, stored_k // 2), dtype=torch.uint8, device=device)
        values[:, :packed_k].copy_(packed.to(device=device, non_blocking=False))

        scales = torch.zeros((n, stored_k // 16), dtype=torch.float8_e4m3fn, device=device)
        scales[:, : logical_k // 16].copy_(scale.to(device=device, non_blocking=False))

        # compressed-tensors stores weight_global_scale as reciprocal (448*6/amax) -> multiplier is 1/w_gs.
        # input_global_scale is stored directly as the activation quantization multiplier.
        gain = persistent_empty((), dtype=torch.float32, device=device)
        gain.copy_((1.0 / w_gs).to(device=device))
        act_scale = persistent_empty((), dtype=torch.float32, device=device)
        act_scale.copy_(in_gs.to(device=device))

        swizzled = swizzle_block_scale(scales, allocate=persistent_empty)
        weight = pack_weight(
            values,
            swizzled,
            recipe="nvfp4",
            global_scale=gain,
            global_scale_kind="multiplier",
            activation_global_scale=act_scale,
            allocate=persistent_empty,
        )
        return replace(weight, in_features=logical_k)

    raw_w = reader.get(f"{prefix}.weight")
    if reader.has(f"{prefix}.weight_scale") and raw_w.dtype == torch.float8_e4m3fn:
        raw_s = reader.get(f"{prefix}.weight_scale")
        if raw_w.ndim != 2:
            raise ValueError(f"{prefix}: expected 2D MXFP8 weight, got {tuple(raw_w.shape)}")
        n, logical_k = raw_w.shape
        if logical_k <= 0 or logical_k % 32 != 0:
            raise ValueError(f"{prefix}: MXFP8 logical_k={logical_k} must be a positive multiple of 32")
        if raw_s.ndim != 2 or tuple(raw_s.shape) != (n, logical_k // 32):
            raise ValueError(
                f"{prefix}: expected MXFP8 weight_scale shape {(n, logical_k // 32)}, got {tuple(raw_s.shape)}"
            )
        if raw_s.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(
                f"{prefix}: expected MXFP8 weight_scale dtype uint8 or float8_e8m0fnu, got {raw_s.dtype}"
            )
        raw_s_u8 = raw_s.view(torch.uint8)
        if bool((raw_s_u8 == 0xFF).any().item()):
            raise ValueError(f"{prefix}: non-finite E8M0 (0xFF) MXFP8 weight_scale")
        stored_k = ((logical_k + 127) // 128) * 128
        values = persistent_zeros((n, stored_k), dtype=torch.float8_e4m3fn, device=device)
        values[:, :logical_k].copy_(raw_w.to(device=device, non_blocking=False))
        scales = persistent_empty((n, stored_k // 32), dtype=torch.uint8, device=device)
        scales.fill_(127)
        scales[:, : logical_k // 32].copy_(raw_s.view(torch.uint8).to(device=device, non_blocking=False))
        weight = pack_weight(
            values,
            scales,
            recipe="mxfp8",
            allocate=persistent_empty,
        )
        return replace(weight, in_features=logical_k)

    return _to_persistent(raw_w.to(torch.bfloat16).contiguous(), device)


@weight_container(
    ("attention_norm", "q_proj", "k_proj", "v_proj", "o_proj", "ffn_norm", "gate_proj", "up_proj", "down_proj")
)
@dataclass(frozen=True)
class VisionLayerWeights:
    attention_norm: torch.Tensor
    q_proj: Any
    k_proj: Any
    v_proj: Any
    o_proj: Any
    ffn_norm: torch.Tensor
    gate_proj: Any
    up_proj: Any
    down_proj: Any


@weight_container(("patch_conv", "ln_pre", "layers", "projector_norm", "patch_merger", "linear_1", "linear_2"))
@dataclass(frozen=True)
class VisionWeights:
    patch_conv: torch.Tensor  # [1024, 588] BF16
    ln_pre: torch.Tensor  # [1024] BF16
    layers: tuple[VisionLayerWeights, ...]
    projector_norm: torch.Tensor  # [1024] BF16
    patch_merger: torch.Tensor  # [1024, 4096] BF16 (permuted to Helios (bh,bw,dh,dw) patch order)
    linear_1: Any  # NVFP4 [text_H, 1024]
    linear_2: Any  # NVFP4 [text_H, text_H]


@weight_container(
    (
        "input_layernorm",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "post_attention_layernorm",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
)
@dataclass(frozen=True)
class TextLayerWeights:
    input_layernorm: torch.Tensor
    q_proj: Any
    k_proj: Any
    v_proj: Any
    o_proj: Any
    post_attention_layernorm: torch.Tensor
    gate_proj: Any
    up_proj: Any
    down_proj: Any


@weight_container(("vision", "embed_tokens", "layers", "norm", "score"))
@dataclass(frozen=True)
class NemotronRetrievalWeights:
    vision: VisionWeights
    embed_tokens: torch.Tensor  # [vocab, H] BF16
    layers: tuple[TextLayerWeights, ...]
    norm: torch.Tensor  # [H] BF16
    score: torch.Tensor | None  # [1, H] BF16 for rerank, None for embed


def load_weights(
    snapshot: Path,
    cfg: NemotronRetrievalConfig,
    device: torch.device,
) -> NemotronRetrievalWeights:
    with _ShardedSafetensors(snapshot) as reader:
        return _load_weights_from_reader(reader, cfg, device)


def _load_weights_from_reader(
    reader: _ShardedSafetensors,
    cfg: NemotronRetrievalConfig,
    device: torch.device,
) -> NemotronRetrievalWeights:
    p = cfg.weight_prefix

    # --- Vision tower (Pixtral 24L + MultiModalProjector) ---
    vt = f"{p}vision_tower"
    mp = f"{p}multi_modal_projector"

    patch_conv_raw = reader.get(f"{vt}.patch_conv.weight").to(torch.bfloat16)
    # [1024, 3, 14, 14] -> [1024, 588]
    patch_conv = _to_persistent(patch_conv_raw.reshape(cfg.vision.hidden_size, -1).contiguous(), device)
    ln_pre = _load_bf16(reader, f"{vt}.ln_pre.weight", device)

    v_layers = []
    for i in range(cfg.vision.num_hidden_layers):
        lp = f"{vt}.transformer.layers.{i}"
        v_layers.append(
            VisionLayerWeights(
                attention_norm=_load_bf16(reader, f"{lp}.attention_norm.weight", device),
                q_proj=_load_linear(reader, f"{lp}.attention.q_proj", device),
                k_proj=_load_linear(reader, f"{lp}.attention.k_proj", device),
                v_proj=_load_linear(reader, f"{lp}.attention.v_proj", device),
                o_proj=_load_linear(reader, f"{lp}.attention.o_proj", device),
                ffn_norm=_load_bf16(reader, f"{lp}.ffn_norm.weight", device),
                gate_proj=_load_linear(reader, f"{lp}.feed_forward.gate_proj", device),
                up_proj=_load_linear(reader, f"{lp}.feed_forward.up_proj", device),
                down_proj=_load_linear(reader, f"{lp}.feed_forward.down_proj", device),
            )
        )

    projector_norm = _load_bf16(reader, f"{mp}.norm.weight", device)
    # HF Mistral3PatchMerger uses unfold on (C, H, W) -> channel-major (d, m*m) layout.
    # Helios packs patches in spatial block order (bh, bw, dh, dw) -> (m*m, d).
    # Permute merging_layer.weight from [out, d, m*m] to [out, m*m, d].
    merger_raw = reader.get(f"{mp}.patch_merger.merging_layer.weight").to(torch.bfloat16)
    vh = cfg.vision.hidden_size
    m2 = cfg.vision.patches_per_feature
    merger_perm = merger_raw.view(vh, vh, m2).permute(0, 2, 1).reshape(vh, m2 * vh).contiguous()
    patch_merger = _to_persistent(merger_perm, device)

    linear_1 = _load_linear(reader, f"{mp}.linear_1", device)
    linear_2 = _load_linear(reader, f"{mp}.linear_2", device)

    vision_weights = VisionWeights(
        patch_conv=patch_conv,
        ln_pre=ln_pre,
        layers=tuple(v_layers),
        projector_norm=projector_norm,
        patch_merger=patch_merger,
        linear_1=linear_1,
        linear_2=linear_2,
    )

    # --- Text backbone (Bidirectional Ministral 3 NVFP4) ---
    lm = f"{p}language_model"
    embed_tokens = _load_bf16(reader, f"{lm}.embed_tokens.weight", device)

    t_layers = []
    for i in range(cfg.num_hidden_layers):
        lp = f"{lm}.layers.{i}"
        t_layers.append(
            TextLayerWeights(
                input_layernorm=_load_bf16(reader, f"{lp}.input_layernorm.weight", device),
                q_proj=_load_linear(reader, f"{lp}.self_attn.q_proj", device),
                k_proj=_load_linear(reader, f"{lp}.self_attn.k_proj", device),
                v_proj=_load_linear(reader, f"{lp}.self_attn.v_proj", device),
                o_proj=_load_linear(reader, f"{lp}.self_attn.o_proj", device),
                post_attention_layernorm=_load_bf16(reader, f"{lp}.post_attention_layernorm.weight", device),
                gate_proj=_load_linear(reader, f"{lp}.mlp.gate_proj", device),
                up_proj=_load_linear(reader, f"{lp}.mlp.up_proj", device),
                down_proj=_load_linear(reader, f"{lp}.mlp.down_proj", device),
            )
        )

    norm = _load_bf16(reader, f"{lm}.norm.weight", device)
    score = None
    if cfg.mode == "rerank":
        candidates = (
            f"{lm}.score.weight",
            "language_model.score.weight",
            "score.weight",
            "model.score.weight",
        )
        score_key = next((k for k in candidates if reader.has(k)), None)
        if score_key is None:
            raise ValueError(f"missing rerank score head weight; tried {candidates}")
        score = _load_bf16(reader, score_key, device)
        if tuple(score.shape) != (cfg.num_labels, cfg.hidden_size):
            raise ValueError(
                f"expected rerank score weight shape {(cfg.num_labels, cfg.hidden_size)}, got {tuple(score.shape)}"
            )

    return NemotronRetrievalWeights(
        vision=vision_weights,
        embed_tokens=embed_tokens,
        layers=tuple(t_layers),
        norm=norm,
        score=score,
    )
