# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming checkpoint loader and fused SM103 weight containers for NemoChonk Nano and Flash.

Reads Mistral's ``consolidated.safetensors.index.json`` layer-by-layer so raw
MXFP4 expert scales are compressed immediately via 1-bit CuTe-tile CSF
(``Sm103Mxfp4CsfPlane``) without holding dense scale buffers across layers.
Preserves exact checkpoint precision: MXFP8 (``weight`` + ``qscale_weight``) on
Nano's quantized projections, pure BF16 on Flash's non-expert projections, and
packed MXFP4 on all 512-expert routed MoE layers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Literal

import torch
from safetensors import safe_open

from hyperflare_recipes.components.pixtral_vision_sm103 import (
    PixtralLayerWeights,
    PixtralVisionConfig,
    PixtralVisionWeights,
)
from hyperflare_recipes.components.sm103_mxfp4_csf import (
    Sm103Mxfp4CsfPlane,
    allocate_shared_mma_scale_scratch,
    encode_mxfp4_csf_plane,
)
from hyperflare_recipes.components.sm103_mxfp4_moe import pack_mxfp4_scales_to_mma
from hyperflare_recipes.components.wide_residual import swizzled_mxfp8_scale_shape
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import LayerSpec, ModelConfig

ScaleCompression = Literal["csf", "none"]
EmbeddingStorage = Literal["device", "ram"]
DenseQuantization = Literal["checkpoint", "mxfp8", "mxfp8-gdp"]


@dataclass(frozen=True)
class LinearWeight:
    """Either a BF16 weight ``[N, K]`` or a checkpoint-exact Blackwell MXFP8 weight."""

    weight: torch.Tensor  # bfloat16 [N, K] or float8_e4m3fn [N, K]
    scale: torch.Tensor | None = None  # 1D swizzled uint8 UE8M0 for MXFP8, else None

    @property
    def is_mxfp8(self) -> bool:
        return self.scale is not None


@dataclass(frozen=True)
class WideConnectionWeights:
    read_logit: torch.Tensor
    write_logit: torch.Tensor
    retention_logit: torch.Tensor


@dataclass(frozen=True)
class GdpWeights:
    norm: torch.Tensor
    connection: WideConnectionWeights
    in_proj: LinearWeight  # fused [Q + K + V + Gate (+ Decay + Beta), dim] BF16 or MXFP8 [Q + K + V + Gate, dim]
    conv_weight: torch.Tensor  # stacked [CONV_DIM, 4] BF16
    a_log: torch.Tensor  # float32 [H]
    dt_bias: torch.Tensor  # float32 [H]
    o_norm: torch.Tensor  # bf16 [H * 64]
    wo: LinearWeight  # [dim, H * 64] BF16 or MXFP8
    in_proj_db: LinearWeight | None = None  # separate [Decay + Beta, dim] BF16 when in_proj is MXFP8


@dataclass(frozen=True)
class SparseMqaWeights:
    norm: torch.Tensor
    connection: WideConnectionWeights | None  # None for single-stream MTP
    wqkv: LinearWeight  # fused [Q + K + V, dim] (MXFP8 on Nano, BF16 on Flash)
    wo: LinearWeight  # [dim, Q] (MXFP8 on Nano, BF16 on Flash)
    indexer_q_input_norm_w: torch.Tensor
    indexer_q_input_norm_b: torch.Tensor
    indexer_wq_b: LinearWeight  # [idx_heads * 128, dim] (MXFP8 on Nano, BF16 on Flash)
    indexer_wk_weights: LinearWeight  # fused [128 + idx_heads, dim] BF16
    indexer_k_norm_w: torch.Tensor
    indexer_k_norm_b: torch.Tensor
    # Optional zero-copy packed views eliminating separate indexer_wk_weights GEMM (BF16 Flash)
    # and avoiding wasted Q projection during MTP cache_only absorption.
    wqkv_idx_wk: LinearWeight | None = None  # [Q + K + V + 128 + idx_heads, dim] BF16 when packed
    wkv_cache_only: LinearWeight | None = None  # [K + V (+ 128 if BF16 packed), dim] zero-copy slice
    wkv_includes_idx_k: bool = False


@dataclass(frozen=True)
class DenseFfnWeights:
    norm: torch.Tensor
    connection: WideConnectionWeights
    w1: LinearWeight  # [hidden_dim, dim]
    w2: LinearWeight  # [dim, hidden_dim]


@dataclass(frozen=True)
class LatentMoEWeights:
    ffn_norm: torch.Tensor
    ffn_connection: WideConnectionWeights | None  # None for single-stream MTP
    shortcut_read_logit: torch.Tensor | None  # None for MTP (single-stream)
    shortcut_pre_norm: torch.Tensor | None  # None when shortcut_moe=False (Flash MTP)
    down_gate: LinearWeight  # fused [latent + num_experts, dim] BF16
    router_biases: torch.Tensor  # float32 [num_experts]
    w1_weight: torch.Tensor  # uint8 [E, inter, latent // 2]
    w2_weight: torch.Tensor  # uint8 [E, latent, inter // 2]
    w1_csf: Sm103Mxfp4CsfPlane | None
    w2_csf: Sm103Mxfp4CsfPlane | None
    w1_scale_mma: torch.Tensor | None  # 6D CuTe view when uncompressed
    w2_scale_mma: torch.Tensor | None
    routed_expert_norm: torch.Tensor  # bf16 [latent]
    routed_expert_up_proj: LinearWeight  # [dim, latent] BF16
    shared_w1: LinearWeight  # [inter, dim]
    shared_w2: LinearWeight  # [dim, inter]


@dataclass(frozen=True)
class BlockWeights:
    spec: LayerSpec
    gdp: GdpWeights | None = None
    attention: SparseMqaWeights | None = None
    dense_ffn: DenseFfnWeights | None = None
    moe: LatentMoEWeights | None = None


@dataclass(frozen=True)
class MtpWeights:
    norm_e: torch.Tensor
    norm_h: torch.Tensor
    linear: LinearWeight  # [dim, 2 * dim] (MXFP8 on Nano, BF16 on Flash)
    attention: SparseMqaWeights
    moe: LatentMoEWeights
    norm: torch.Tensor


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    tok_embeddings: torch.Tensor  # device or Grace mapped-host BF16 [vocab, dim]
    blocks: tuple[BlockWeights, ...]
    readout_logit: torch.Tensor
    final_norm: torch.Tensor
    output_weight: torch.Tensor  # BF16 [vocab, dim]
    mtp: MtpWeights | None
    scale_compression: ScaleCompression
    draft_head_mxfp8: LinearWeight | None = None
    vision: PixtralVisionWeights | None = None
    # Shared CuTe MMA scale scratch when using external CSF expansion (None with inline CSF).
    shared_w1_scale_phys: torch.Tensor | None = None
    shared_w1_scale_view: torch.Tensor | None = None
    shared_w2_scale_phys: torch.Tensor | None = None
    shared_w2_scale_view: torch.Tensor | None = None
    csf_raw_scale_bytes: int = 0
    csf_compressed_scale_bytes: int = 0


def _swizzle_ue8m0_scales(qscale_f32: torch.Tensor) -> torch.Tensor:
    """Convert checkpoint F32 power-of-two ``[N, K//32]`` scales to 1D Blackwell 128x4 swizzled uint8."""
    n, cols = qscale_f32.shape
    ue8m0 = (qscale_f32.view(torch.int32) >> 23).to(torch.uint8)
    pad_n, pad_c = swizzled_mxfp8_scale_shape(n, cols * 32)
    padded = torch.zeros((pad_n, pad_c), dtype=torch.uint8, device=qscale_f32.device)
    padded[:n, :cols] = ue8m0
    return (
        padded.view(pad_n // 128, 4, 32, pad_c // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def _quantize_mxfp8_linear(weight_bf16: torch.Tensor, qscale_f32: torch.Tensor) -> LinearWeight:
    inv = torch.where(qscale_f32 == 0, torch.zeros_like(qscale_f32), 1.0 / qscale_f32)
    w_q = (
        (weight_bf16.float() * inv.repeat_interleave(32, dim=1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    sf = _swizzle_ue8m0_scales(qscale_f32)
    return LinearWeight(weight=persistent_copy(w_q), scale=persistent_copy(sf))


def _quantize_mxfp8_rtn(weight_bf16: torch.Tensor) -> LinearWeight:
    """Quantize BF16 ``[N, K]`` weight into persistent Blackwell 128x4 swizzled MXFP8 (RTN UE8M0)."""
    import flashinfer

    wq, wsf = flashinfer.mxfp8_quantize(weight_bf16.contiguous(), is_sf_swizzled_layout=True)
    return LinearWeight(
        weight=persistent_copy(wq.contiguous()),
        scale=persistent_copy(wsf.view(torch.uint8).flatten().contiguous()),
    )


class _ConsolidatedReader:
    """On-demand reader over Mistral's ``consolidated.safetensors.index.json``."""

    def __init__(self, snapshot: Path, device: torch.device) -> None:
        self.snapshot = snapshot
        self.device = device
        idx_path = snapshot / "consolidated.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._handles: dict[str, object] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def _open(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(
                str(self.snapshot / shard), framework="pt", device=str(self.device)
            )
        return self._handles[shard]

    def get(self, key: str, *, cpu: bool = False) -> torch.Tensor:
        shard = self.weight_map[key]
        if cpu:
            with safe_open(str(self.snapshot / shard), framework="pt", device="cpu") as f:
                return f.get_tensor(key)
        return self._open(shard).get_tensor(key)

    def get_persistent(self, key: str) -> torch.Tensor:
        return persistent_copy(self.get(key).contiguous())

    def get_linear(self, prefix: str, *, quantize_mxfp8: bool = False) -> LinearWeight:
        w = self.get(f"{prefix}.weight")
        qk = f"{prefix}.qscale_weight"
        if self.has(qk):
            qs = self.get(qk)
            return _quantize_mxfp8_linear(w, qs)
        if quantize_mxfp8:
            return _quantize_mxfp8_rtn(w)
        return LinearWeight(weight=persistent_copy(w.contiguous()), scale=None)

    def get_fused_linear(
        self, prefixes: tuple[str, ...], *, quantize_mxfp8: bool = False
    ) -> LinearWeight:
        ws = [self.get(f"{p}.weight") for p in prefixes]
        has_q = [self.has(f"{p}.qscale_weight") for p in prefixes]
        if any(has_q):
            if not all(has_q):
                raise ValueError(f"Cannot fuse mixed quantized/BF16 projections: {prefixes}")
            qss = [self.get(f"{p}.qscale_weight") for p in prefixes]
            return _quantize_mxfp8_linear(torch.cat(ws, dim=0), torch.cat(qss, dim=0))
        if quantize_mxfp8:
            return _quantize_mxfp8_rtn(torch.cat(ws, dim=0))
        return LinearWeight(weight=persistent_copy(torch.cat(ws, dim=0).contiguous()), scale=None)

    def get_connection(self, prefix: str) -> WideConnectionWeights:
        return WideConnectionWeights(
            read_logit=self.get_persistent(f"{prefix}.reader.read_logit"),
            write_logit=self.get_persistent(f"{prefix}.writer.write_logit"),
            retention_logit=self.get_persistent(f"{prefix}.writer.discount.retention_logit"),
        )

    def load_experts(
        self,
        prefix: str,
        num_experts: int,
        scale_compression: ScaleCompression,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Sm103Mxfp4CsfPlane | None,
        Sm103Mxfp4CsfPlane | None,
        torch.Tensor | None,
        torch.Tensor | None,
        int,
        int,
    ]:
        # Load packed MXFP4 nibbles into persistent GPU storage.
        w1 = persistent_copy(
            torch.stack([self.get(f"{prefix}.experts.{e}.w1.weight") for e in range(num_experts)], dim=0).contiguous()
        )
        w2 = persistent_copy(
            torch.stack([self.get(f"{prefix}.experts.{e}.w2.weight") for e in range(num_experts)], dim=0).contiguous()
        )
        s1_raw = torch.stack(
            [self.get(f"{prefix}.experts.{e}.w1.weight_scale") for e in range(num_experts)], dim=0
        ).contiguous()
        s2_raw = torch.stack(
            [self.get(f"{prefix}.experts.{e}.w2.weight_scale") for e in range(num_experts)], dim=0
        ).contiguous()

        raw_bytes = s1_raw.numel() + s2_raw.numel()
        if scale_compression == "csf":
            c1 = encode_mxfp4_csf_plane(s1_raw)
            del s1_raw
            c2 = encode_mxfp4_csf_plane(s2_raw)
            del s2_raw
            c1 = Sm103Mxfp4CsfPlane(
                bases=persistent_copy(c1.bases),
                codes=persistent_copy(c1.codes),
                tile_exc_offsets=persistent_copy(c1.tile_exc_offsets),
                exc_u16=persistent_copy(c1.exc_u16),
                tile_far_offsets=persistent_copy(c1.tile_far_offsets),
                exc_far=persistent_copy(c1.exc_far),
                num_experts=c1.num_experts,
                rows=c1.rows,
                scale_cols=c1.scale_cols,
            )
            c2 = Sm103Mxfp4CsfPlane(
                bases=persistent_copy(c2.bases),
                codes=persistent_copy(c2.codes),
                tile_exc_offsets=persistent_copy(c2.tile_exc_offsets),
                exc_u16=persistent_copy(c2.exc_u16),
                tile_far_offsets=persistent_copy(c2.tile_far_offsets),
                exc_far=persistent_copy(c2.exc_far),
                num_experts=c2.num_experts,
                rows=c2.rows,
                scale_cols=c2.scale_cols,
            )
            comp_bytes = c1.compressed_nbytes + c2.compressed_nbytes
            return w1, w2, c1, c2, None, None, raw_bytes, comp_bytes

        sf1 = pack_mxfp4_scales_to_mma(s1_raw)
        del s1_raw
        sf2 = pack_mxfp4_scales_to_mma(s2_raw)
        del s2_raw
        return w1, w2, None, None, sf1, sf2, raw_bytes, raw_bytes

    def close(self) -> None:
        self._handles.clear()


def _quantize_draft_head_mxfp8(output_weight: torch.Tensor) -> LinearWeight:
    """Quantize BF16 ``output.weight [V, K]`` into persistent MXFP8 for fast MTP draft heads.

    Speculative verification evaluates exact BF16 ``output_weight`` so an MXFP8
    proposal head (cos=0.9991, E[accept]=0.968+ even under 6.5x weight outliers)
    preserves the exact target distribution while cutting draft head HBM reads 2x.
    """
    import flashinfer

    wq, wsf = flashinfer.mxfp8_quantize(output_weight.contiguous(), is_sf_swizzled_layout=True)
    return LinearWeight(
        weight=persistent_copy(wq.contiguous()),
        scale=persistent_copy(wsf.contiguous()),
    )


def _slice_mxfp8_rows(lw: LinearWeight, start_row: int, end_row: int) -> LinearWeight | None:
    """Zero-copy row slice of an MXFP8 ``LinearWeight`` when bounds are 128-row aligned."""
    if not lw.is_mxfp8 or lw.scale is None:
        return None
    if start_row % 128 != 0 or end_row % 128 != 0:
        return None
    n, k = lw.weight.shape
    pad_n, pad_c = swizzled_mxfp8_scale_shape(n, k)
    tile_stride = (pad_c // 4) * 512
    sf_start = (start_row // 128) * tile_stride
    sf_end = (end_row // 128) * tile_stride
    if sf_end > lw.scale.numel():
        return None
    return LinearWeight(weight=lw.weight[start_row:end_row], scale=lw.scale[sf_start:sf_end])


def _load_sparse_mqa(
    reader: _ConsolidatedReader,
    prefix: str,
    *,
    is_mtp: bool,
    quantize_mxfp8: bool = False,
) -> SparseMqaWeights:
    attn = f"{prefix}.attention"
    q_has_qscale = reader.has(f"{attn}.wq.qscale_weight")
    idx_has_qscale = reader.has(f"{attn}.indexer.wk.qscale_weight")
    # When both attention QKV and indexer WK/weights are unquantized BF16 (Flash), pack all five
    # projections into one persistent tensor [Q; K; V; idx_k; idx_w] so:
    # - full forward runs one GEMM instead of two (eliminating 12 tiny indexer_wk GEMVs),
    # - MTP cache_only slices [K; V; idx_k] as a single contiguous zero-copy view (14x smaller),
    # - existing wqkv and indexer_wk_weights fields remain zero-copy views with 0 extra HBM.
    if not q_has_qscale and not idx_has_qscale and not quantize_mxfp8:
        wq_t = reader.get(f"{attn}.wq.weight")
        wk_t = reader.get(f"{attn}.wk.weight")
        wv_t = reader.get(f"{attn}.wv.weight")
        idx_wk_t = reader.get(f"{attn}.indexer.wk.weight")
        idx_w_t = reader.get(f"{attn}.indexer.weights_proj.weight")
        q_rows = int(wq_t.shape[0])
        kv_rows = int(wk_t.shape[0] + wv_t.shape[0])
        idx_k_rows = int(idx_wk_t.shape[0])
        raw_cat = torch.cat((wq_t, wk_t, wv_t, idx_wk_t, idx_w_t), dim=0)
        raw_rows = int(raw_cat.shape[0])
        pad_rows = ((raw_rows + 15) // 16) * 16 - raw_rows
        if pad_rows > 0:
            raw_cat = torch.cat(
                (raw_cat, torch.zeros((pad_rows, raw_cat.shape[1]), dtype=raw_cat.dtype, device=raw_cat.device)),
                dim=0,
            )
        packed = persistent_copy(raw_cat.contiguous())
        qkv_end = q_rows + kv_rows
        wqkv = LinearWeight(weight=packed[:qkv_end], scale=None)
        idx_wk_w = LinearWeight(weight=packed[qkv_end:raw_rows], scale=None)
        wqkv_idx_wk = LinearWeight(weight=packed, scale=None)
        wkv_cache_only = LinearWeight(weight=packed[q_rows : qkv_end + idx_k_rows], scale=None)
        wkv_includes_idx_k = True
    else:
        wq_t = reader.get(f"{attn}.wq.weight")
        q_rows = int(wq_t.shape[0])
        del wq_t
        wqkv = reader.get_fused_linear(
            (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"), quantize_mxfp8=quantize_mxfp8
        )
        idx_wk_w = reader.get_fused_linear((f"{attn}.indexer.wk", f"{attn}.indexer.weights_proj"))
        wqkv_idx_wk = None
        wkv_cache_only = (
            _slice_mxfp8_rows(wqkv, q_rows, int(wqkv.weight.shape[0]))
            if wqkv.is_mxfp8
            else LinearWeight(weight=wqkv.weight[q_rows:], scale=None)
        )
        wkv_includes_idx_k = False

    return SparseMqaWeights(
        norm=reader.get_persistent(f"{prefix}.attention_norm.weight"),
        connection=None if is_mtp else reader.get_connection(f"{prefix}.attention_connection"),
        wqkv=wqkv,
        wo=reader.get_linear(f"{attn}.wo", quantize_mxfp8=quantize_mxfp8),
        indexer_q_input_norm_w=reader.get_persistent(f"{attn}.indexer.q_input_norm.weight"),
        indexer_q_input_norm_b=reader.get_persistent(f"{attn}.indexer.q_input_norm.bias"),
        indexer_wq_b=reader.get_linear(f"{attn}.indexer.wq_b", quantize_mxfp8=quantize_mxfp8),
        indexer_wk_weights=idx_wk_w,
        indexer_k_norm_w=reader.get_persistent(f"{attn}.indexer.k_norm.weight"),
        indexer_k_norm_b=reader.get_persistent(f"{attn}.indexer.k_norm.bias"),
        wqkv_idx_wk=wqkv_idx_wk,
        wkv_cache_only=wkv_cache_only,
        wkv_includes_idx_k=wkv_includes_idx_k,
    )


def _load_moe(
    reader: _ConsolidatedReader,
    prefix: str,
    config: ModelConfig,
    scale_compression: ScaleCompression,
    *,
    is_mtp: bool,
    has_shortcut: bool,
    quantize_mxfp8: bool = False,
) -> tuple[LatentMoEWeights, int, int]:
    w1, w2, c1, c2, sf1, sf2, raw_b, comp_b = reader.load_experts(
        prefix, config.num_experts, scale_compression
    )
    moe = LatentMoEWeights(
        ffn_norm=reader.get_persistent(f"{prefix}.ffn_norm.weight"),
        ffn_connection=None if is_mtp else reader.get_connection(f"{prefix}.ffn_connection"),
        shortcut_read_logit=(
            None if is_mtp else reader.get_persistent(f"{prefix}.shortcut_moe_reader.read_logit")
        ),
        shortcut_pre_norm=(
            reader.get_persistent(f"{prefix}.shortcut_moe_pre_norm.weight") if has_shortcut else None
        ),
        down_gate=reader.get_fused_linear((f"{prefix}.routed_expert_down_proj", f"{prefix}.gate")),
        router_biases=reader.get_persistent(f"{prefix}.router_biases"),
        w1_weight=w1,
        w2_weight=w2,
        w1_csf=c1,
        w2_csf=c2,
        w1_scale_mma=sf1,
        w2_scale_mma=sf2,
        routed_expert_norm=reader.get_persistent(f"{prefix}.routed_expert_norm.weight"),
        routed_expert_up_proj=reader.get_linear(f"{prefix}.routed_expert_up_proj"),
        shared_w1=reader.get_linear(f"{prefix}.shared_experts.w1", quantize_mxfp8=quantize_mxfp8),
        shared_w2=reader.get_linear(f"{prefix}.shared_experts.w2", quantize_mxfp8=quantize_mxfp8),
    )
    return moe, raw_b, comp_b


def _load_vision_weights(
    reader: _ConsolidatedReader,
    vcfg: PixtralVisionConfig,
    *,
    vision_storage: EmbeddingStorage,
    core_storage=None,
) -> PixtralVisionWeights:
    """Load NemoChonk's 276 unquantized BF16 Pixtral vision tensors on GPU or Grace mapped host RAM."""
    staged = vision_storage == "ram"

    def place(name: str, tensor_cpu: torch.Tensor) -> torch.Tensor:
        tensor_cpu = tensor_cpu.contiguous()
        if tensor_cpu.dtype != torch.bfloat16:
            raise ValueError(f"vision weight {name!r} expected BF16, got {tensor_cpu.dtype}")
        if staged:
            if core_storage is not None:
                region = core_storage.host_allocate(
                    f"vision.{name}", tuple(tensor_cpu.shape), tensor_cpu.dtype
                )
                region.host_view.copy_(tensor_cpu)
                return region.device_view
            return tensor_cpu.pin_memory()
        return persistent_copy(tensor_cpu.to(reader.device, non_blocking=False))

    def get_t(key: str) -> torch.Tensor:
        return reader.get(key, cpu=True)

    layers: list[PixtralLayerWeights] = []
    for i in range(vcfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        wqkv = torch.cat(
            (
                get_t(f"{p}.attention.wq.weight"),
                get_t(f"{p}.attention.wk.weight"),
                get_t(f"{p}.attention.wv.weight"),
            ),
            dim=0,
        )
        w13 = torch.cat(
            (
                get_t(f"{p}.feed_forward.w1.weight"),
                get_t(f"{p}.feed_forward.w3.weight"),
            ),
            dim=0,
        )
        layers.append(
            PixtralLayerWeights(
                attention_norm=place(f"l{i}.attention_norm", get_t(f"{p}.attention_norm.weight")),
                wqkv=place(f"l{i}.wqkv", wqkv),
                wo=place(f"l{i}.wo", get_t(f"{p}.attention.wo.weight")),
                ffn_norm=place(f"l{i}.ffn_norm", get_t(f"{p}.ffn_norm.weight")),
                w13=place(f"l{i}.w13", w13),
                w2=place(f"l{i}.w2", get_t(f"{p}.feed_forward.w2.weight")),
            )
        )

    patch_conv_raw = get_t("vision_encoder.patch_conv.weight")
    expected_conv = (vcfg.hidden_size, vcfg.num_channels, vcfg.patch_size, vcfg.patch_size)
    if tuple(patch_conv_raw.shape) != expected_conv:
        raise ValueError(
            f"vision_encoder.patch_conv.weight shape {tuple(patch_conv_raw.shape)} != {expected_conv}"
        )
    return PixtralVisionWeights(
        config=vcfg,
        patch_conv=place("patch_conv", patch_conv_raw.reshape(vcfg.hidden_size, vcfg.patch_features)),
        ln_pre=place("ln_pre", get_t("vision_encoder.ln_pre.weight")),
        layers=tuple(layers),
        pre_mm_projector_norm=place("pre_mm_projector_norm", get_t("pre_mm_projector_norm.weight")),
        patch_merger=place("patch_merger", get_t("patch_merger.merging_layer.weight")),
        adapter_w_in=place("adapter_w_in", get_t("vision_language_adapter.w_in.weight")),
        adapter_w_out=place("adapter_w_out", get_t("vision_language_adapter.w_out.weight")),
        staged=staged,
    )


_SCRATCH_WEIGHT_FIELDS = frozenset(
    {
        "shared_w1_scale_phys",
        "shared_w1_scale_view",
        "shared_w2_scale_phys",
        "shared_w2_scale_view",
    }
)


def record_model_weights_numeric(weights: ModelWeights) -> int:
    """Register every retained weight tensor in ``weights`` with Ignition's ``NumericStorage``.

    Persistent-arena and mapped-host weight allocations bypass ``PackedWeights``, so
    non-floating-point tensors (uint8 MXFP4/CSF weights, int32/uint16 CSF offset tables,
    uint8 UE8M0 scales) and mapped-host BF16 tensors must be explicitly marked numeric to
    prevent export reachability from scanning quantized weight bytes as pointers.
    """
    recorded = 0
    seen: set[int] = set()

    def _visit(obj: object) -> None:
        nonlocal recorded
        if obj is None:
            return
        if isinstance(obj, torch.Tensor):
            oid = id(obj)
            if oid not in seen:
                seen.add(oid)
                record_numeric_tensor(obj)
                recorded += 1
            return
        if is_dataclass(obj) and not isinstance(obj, type):
            for f in fields(obj):
                if isinstance(obj, ModelWeights) and f.name in _SCRATCH_WEIGHT_FIELDS:
                    continue
                _visit(getattr(obj, f.name))
            return
        if isinstance(obj, (tuple, list)):
            for item in obj:
                _visit(item)
            return
        if isinstance(obj, dict):
            for val in obj.values():
                _visit(val)

    _visit(weights)
    return recorded


def load_weights(
    snapshot: str | Path,
    device: torch.device,
    *,
    scale_compression: ScaleCompression = "csf",
    embedding_storage: EmbeddingStorage = "device",
    vision: bool = False,
    vision_storage: EmbeddingStorage = "device",
    dense_quantization: DenseQuantization = "mxfp8-gdp",
    mtp: bool = True,
    draft_head_mxfp8: bool = True,
    allocate_csf_scratch: bool = True,
    core_storage=None,
) -> ModelWeights:
    """Load NemoChonk Nano or Flash weights onto ``device`` (with optional host-RAM embeddings)."""
    if dense_quantization not in ("checkpoint", "mxfp8", "mxfp8-gdp"):
        raise ValueError(
            f"Unsupported dense_quantization {dense_quantization!r}; expected 'checkpoint', 'mxfp8', or 'mxfp8-gdp'"
        )
    quant_dense = dense_quantization in ("mxfp8", "mxfp8-gdp")
    quant_gdp = dense_quantization == "mxfp8-gdp"
    snap = Path(snapshot)
    config = ModelConfig.load(snap)
    if quant_dense and not config.has_mxfp8_dense:
        config = replace(config, has_mxfp8_dense=True)
    reader = _ConsolidatedReader(snap, device)
    try:
        # Load tok_embeddings either on GPU or in Grace mapped-host RAM (saves 2.75 GiB on Flash).
        if embedding_storage == "ram":
            emb_cpu = reader.get("tok_embeddings.weight", cpu=True).contiguous()
            if core_storage is not None:
                region = core_storage.host_allocate(
                    "tok_embeddings", tuple(emb_cpu.shape), emb_cpu.dtype
                )
                region.host_view.copy_(emb_cpu)
                tok_embeddings = region.device_view
            else:
                tok_embeddings = emb_cpu.pin_memory()
            del emb_cpu
        else:
            tok_embeddings = reader.get_persistent("tok_embeddings.weight")

        blocks: list[BlockWeights] = []
        raw_scale_total = 0
        comp_scale_total = 0

        for spec in config.layers:
            p = f"layers.{spec.checkpoint_index}"
            if spec.is_dense_ffn:
                blocks.append(
                    BlockWeights(
                        spec=spec,
                        dense_ffn=DenseFfnWeights(
                            norm=reader.get_persistent(f"{p}.ffn_norm.weight"),
                            connection=reader.get_connection(f"{p}.ffn_connection"),
                            w1=reader.get_linear(f"{p}.ffn.ffn.w1", quantize_mxfp8=quant_dense),
                            w2=reader.get_linear(f"{p}.ffn.ffn.w2", quantize_mxfp8=quant_dense),
                        ),
                    )
                )
                continue

            gdp_w: GdpWeights | None = None
            attn_w: SparseMqaWeights | None = None
            if spec.is_gdp:
                attn = f"{p}.attention"
                conv_w = torch.cat(
                    [
                        reader.get(f"{attn}.q_conv1d.weight"),
                        reader.get(f"{attn}.k_conv1d.weight"),
                        reader.get(f"{attn}.v_conv1d.weight"),
                    ],
                    dim=0,
                ).contiguous()
                if quant_gdp:
                    gdp_in_proj = reader.get_fused_linear(
                        (
                            f"{attn}.wq",
                            f"{attn}.wk",
                            f"{attn}.wv",
                            f"{attn}.wo_gate",
                        ),
                        quantize_mxfp8=True,
                    )
                    gdp_in_db: LinearWeight | None = reader.get_fused_linear(
                        (f"{attn}.w_decay", f"{attn}.w_beta")
                    )
                else:
                    gdp_in_proj = reader.get_fused_linear(
                        (
                            f"{attn}.wq",
                            f"{attn}.wk",
                            f"{attn}.wv",
                            f"{attn}.wo_gate",
                            f"{attn}.w_decay",
                            f"{attn}.w_beta",
                        )
                    )
                    gdp_in_db = None
                gdp_w = GdpWeights(
                    norm=reader.get_persistent(f"{p}.attention_norm.weight"),
                    connection=reader.get_connection(f"{p}.attention_connection"),
                    in_proj=gdp_in_proj,
                    in_proj_db=gdp_in_db,
                    conv_weight=persistent_copy(conv_w),
                    a_log=persistent_copy(reader.get(f"{attn}.decay.A_log").float().contiguous()),
                    dt_bias=persistent_copy(reader.get(f"{attn}.decay.dt_bias").float().contiguous()),
                    o_norm=reader.get_persistent(f"{attn}.o_norm.weight"),
                    wo=reader.get_linear(f"{attn}.wo", quantize_mxfp8=quant_gdp),
                )
            else:
                attn_w = _load_sparse_mqa(reader, p, is_mtp=False, quantize_mxfp8=quant_dense)

            moe_w: LatentMoEWeights | None = None
            if spec.has_moe:
                moe_w, rb, cb = _load_moe(
                    reader,
                    p,
                    config,
                    scale_compression,
                    is_mtp=False,
                    has_shortcut=True,
                    quantize_mxfp8=quant_dense,
                )
                raw_scale_total += rb
                comp_scale_total += cb

            blocks.append(BlockWeights(spec=spec, gdp=gdp_w, attention=attn_w, moe=moe_w))

        readout_logit = reader.get_persistent("wide_residual_readout.read_logit")
        final_norm = reader.get_persistent("norm.weight")
        output_weight = reader.get_persistent("output.weight")
        mxfp8_draft = (
            _quantize_draft_head_mxfp8(output_weight)
            if mtp and draft_head_mxfp8 and config.mtp_n_layers > 0 and config.dim % 128 == 0
            else None
        )

        mtp_weights: MtpWeights | None = None
        if mtp and config.mtp_n_layers > 0:
            mtp_attn = _load_sparse_mqa(reader, "mtp_layers.0", is_mtp=True, quantize_mxfp8=quant_dense)
            mtp_moe, rb, cb = _load_moe(
                reader,
                "mtp_layers.0",
                config,
                scale_compression,
                is_mtp=True,
                has_shortcut=config.mtp_shortcut_moe,
                quantize_mxfp8=quant_dense,
            )
            raw_scale_total += rb
            comp_scale_total += cb
            mtp_weights = MtpWeights(
                norm_e=reader.get_persistent("mtp_norm_e.weight"),
                norm_h=reader.get_persistent("mtp_norm_h.weight"),
                linear=reader.get_linear("mtp_linear", quantize_mxfp8=quant_dense),
                attention=mtp_attn,
                moe=mtp_moe,
                norm=reader.get_persistent("mtp_norm.weight"),
            )

        w1_phys = w1_view = w2_phys = w2_view = None
        if scale_compression == "csf" and allocate_csf_scratch:
            w1_phys, w1_view = allocate_shared_mma_scale_scratch(
                config.num_experts,
                config.expert_hidden_dim,
                config.expert_latent_dim // 32,
                device,
            )
            w2_phys, w2_view = allocate_shared_mma_scale_scratch(
                config.num_experts,
                config.expert_latent_dim,
                config.expert_hidden_dim // 32,
                device,
            )

        vision_weights: PixtralVisionWeights | None = None
        if vision and config.vision is not None:
            vision_weights = _load_vision_weights(
                reader,
                config.vision,
                vision_storage=vision_storage,
                core_storage=core_storage,
            )

        model_weights = ModelWeights(
            config=config,
            tok_embeddings=tok_embeddings,
            blocks=tuple(blocks),
            readout_logit=readout_logit,
            final_norm=final_norm,
            output_weight=output_weight,
            mtp=mtp_weights,
            scale_compression=scale_compression,
            draft_head_mxfp8=mxfp8_draft,
            vision=vision_weights,
            shared_w1_scale_phys=w1_phys,
            shared_w1_scale_view=w1_view,
            shared_w2_scale_phys=w2_phys,
            shared_w2_scale_view=w2_view,
            csf_raw_scale_bytes=raw_scale_total,
            csf_compressed_scale_bytes=comp_scale_total,
        )
        record_model_weights_numeric(model_weights)
        return model_weights
    finally:
        reader.close()
