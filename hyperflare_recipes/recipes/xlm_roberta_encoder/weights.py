# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Weight loading and SM120 MXFP8 packing for XLM-RoBERTa-Large encoder and cross-encoder checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from safetensors.torch import load_file as load_safetensors
import torch

from b12x.quantization import mxfp8

from .config import NUM_LAYERS, XlmrEncoderConfig

# Calibrated static FP8-E4M3 QKV scales (public multilingual amax*1.05/448) when fp8_attn_scales.json is absent.
_DEFAULT_BGE_M3_QKV_SCALES: tuple[tuple[float, float, float], ...] = (
    (0.046875, 0.025781, 0.019043),
    (0.046875, 0.051563, 0.015161),
    (0.033691, 0.033984, 0.020215),
    (0.030762, 0.033838, 0.016406),
    (0.029004, 0.031787, 0.013916),
    (0.04043, 0.037793, 0.014502),
    (0.031201, 0.037061, 0.011792),
    (0.036914, 0.037354, 0.014722),
    (0.036035, 0.039844, 0.018091),
    (0.041309, 0.038086, 0.014648),
    (0.035303, 0.033984, 0.029004),
    (0.046875, 0.042188, 0.025781),
    (0.044824, 0.037061, 0.017505),
    (0.03501, 0.041016, 0.015527),
    (0.044238, 0.046875, 0.017065),
    (0.050098, 0.034717, 0.016992),
    (0.031787, 0.04248, 0.017505),
    (0.032959, 0.044824, 0.028711),
    (0.033984, 0.04043, 0.01311),
    (0.033252, 0.041895, 0.01062),
    (0.035449, 0.044824, 0.012451),
    (0.041016, 0.050098, 0.015527),
    (0.036182, 0.043066, 0.015088),
    (0.036475, 0.036328, 0.013843),
)
_DEFAULT_BGE_RERANKER_QKV_SCALES: tuple[tuple[float, float, float], ...] = (
    (0.046289, 0.025488, 0.019922),
    (0.04834, 0.047168, 0.016187),
    (0.037061, 0.03501, 0.017358),
    (0.030029, 0.031494, 0.016113),
    (0.030469, 0.030762, 0.012451),
    (0.041016, 0.037207, 0.014429),
    (0.030322, 0.0375, 0.014502),
    (0.030322, 0.036475, 0.01311),
    (0.030469, 0.038672, 0.012671),
    (0.028418, 0.036182, 0.011938),
    (0.029736, 0.033398, 0.024316),
    (0.029443, 0.036621, 0.02124),
    (0.028271, 0.036182, 0.015674),
    (0.029443, 0.037793, 0.01311),
    (0.033252, 0.045996, 0.015234),
    (0.046289, 0.03457, 0.012964),
    (0.030322, 0.038672, 0.014648),
    (0.030615, 0.038086, 0.024023),
    (0.032227, 0.039844, 0.013037),
    (0.03501, 0.043652, 0.014502),
    (0.033838, 0.039844, 0.010986),
    (0.041309, 0.041895, 0.011133),
    (0.04248, 0.044238, 0.012231),
    (0.031787, 0.031934, 0.009961),
)


@dataclass(frozen=True)
class PackedMXFP8Weight:
    values: torch.Tensor      # [N, K] float8_e4m3fn
    scale_mma: torch.Tensor   # F8_128x4 swizzled uint8 view (scale_mma from b12x)
    raw_pair: tuple[torch.Tensor, torch.Tensor]  # (values.view(N, K, 1), scale_mma)


@dataclass(frozen=True)
class XlmrLayerWeights:
    w_qkv: PackedMXFP8Weight | torch.Tensor
    b_qkv: torch.Tensor       # [3072] bf16
    w_o: PackedMXFP8Weight | torch.Tensor
    b_o: torch.Tensor         # [1024] bf16
    ln1_w: torch.Tensor       # [1024] bf16
    ln1_b: torch.Tensor       # [1024] bf16
    w_fc1: PackedMXFP8Weight | torch.Tensor
    b_fc1: torch.Tensor       # [4096] bf16
    w_fc2: PackedMXFP8Weight | torch.Tensor
    b_fc2: torch.Tensor       # [1024] bf16
    ln2_w: torch.Tensor       # [1024] bf16
    ln2_b: torch.Tensor       # [1024] bf16
    qkv_scales: tuple[float, float, float] | None


@dataclass(frozen=True)
class XlmrRerankHeadWeights:
    dense_w: torch.Tensor     # [1024, 1024] bf16
    dense_b: torch.Tensor     # [1024] f32
    out_w: torch.Tensor       # [1024] f32
    out_b: torch.Tensor       # [1] f32


def _weight_tensors(w: PackedMXFP8Weight | torch.Tensor) -> tuple[torch.Tensor, ...]:
    if isinstance(w, PackedMXFP8Weight):
        return (w.values, w.scale_mma)
    return (w,)


@dataclass(frozen=True)
class XlmrModelWeights:
    word_emb: torch.Tensor    # [V, 1024] bf16
    pos_emb: torch.Tensor     # [MaxPos, 1024] bf16 (token_type_embeddings[0] folded in)
    emb_ln_w: torch.Tensor    # [1024] bf16
    emb_ln_b: torch.Tensor    # [1024] bf16
    layers: tuple[XlmrLayerWeights, ...]
    rerank_head: XlmrRerankHeadWeights | None

    def all_tensors(self) -> list[torch.Tensor]:
        out = [self.word_emb, self.pos_emb, self.emb_ln_w, self.emb_ln_b]
        for lw in self.layers:
            out.extend(_weight_tensors(lw.w_qkv))
            out.append(lw.b_qkv)
            out.extend(_weight_tensors(lw.w_o))
            out.extend([lw.b_o, lw.ln1_w, lw.ln1_b])
            out.extend(_weight_tensors(lw.w_fc1))
            out.append(lw.b_fc1)
            out.extend(_weight_tensors(lw.w_fc2))
            out.extend([lw.b_fc2, lw.ln2_w, lw.ln2_b])
        if self.rerank_head is not None:
            out.extend([
                self.rerank_head.dense_w, self.rerank_head.dense_b,
                self.rerank_head.out_w, self.rerank_head.out_b,
            ])
        return out


def _pack_mxfp8(w_bf16: torch.Tensor) -> PackedMXFP8Weight:
    n, k = w_bf16.shape
    wq = mxfp8.quantize_mxfp8_rows_torch(w_bf16.contiguous(), retain_scale_rows=False)
    vals = wq.values.contiguous()
    s_mma = wq.scale_mma
    return PackedMXFP8Weight(values=vals, scale_mma=s_mma, raw_pair=(vals.view(n, k, 1), s_mma))


def _load_state_dict(snapshot: Path) -> dict[str, torch.Tensor]:
    st_files = sorted(snapshot.glob("*.safetensors"))
    if st_files:
        sd: dict[str, torch.Tensor] = {}
        for fp in st_files:
            sd.update(load_safetensors(str(fp), device="cpu"))
        return sd
    bin_path = snapshot / "pytorch_model.bin"
    if bin_path.is_file():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"no safetensors or pytorch_model.bin found in {snapshot}")


def load_weights(
    snapshot: Path,
    cfg: XlmrEncoderConfig,
    device: torch.device,
    *,
    online_mxfp8: bool = False,
    fp8_attn: bool = False,
) -> XlmrModelWeights:
    """Load HF XLM-R checkpoint in lossless BF16 or optional SM120 MXFP8."""
    sd = _load_state_dict(Path(snapshot))
    prefix = "roberta." if "roberta.embeddings.word_embeddings.weight" in sd else ""

    def get(name: str) -> torch.Tensor:
        key = prefix + name
        if key in sd:
            return sd[key]
        if key.endswith(".LayerNorm.weight"):
            alt = key[:-7] + ".gamma"
            if alt in sd:
                return sd[alt]
        if key.endswith(".LayerNorm.bias"):
            alt = key[:-5] + ".beta"
            if alt in sd:
                return sd[alt]
        raise KeyError(key)

    def _convert_linear(t: torch.Tensor) -> PackedMXFP8Weight | torch.Tensor:
        bf16 = t.to(device=device, dtype=torch.bfloat16).contiguous()
        return _pack_mxfp8(bf16) if online_mxfp8 else bf16

    word_emb = get("embeddings.word_embeddings.weight").to(device=device, dtype=torch.bfloat16).contiguous()
    pos_raw = get("embeddings.position_embeddings.weight").float()
    tt0 = get("embeddings.token_type_embeddings.weight")[0].float()
    pos_emb = (pos_raw + tt0[None, :]).to(device=device, dtype=torch.bfloat16).contiguous()
    emb_ln_w = get("embeddings.LayerNorm.weight").to(device=device, dtype=torch.bfloat16).contiguous()
    emb_ln_b = get("embeddings.LayerNorm.bias").to(device=device, dtype=torch.bfloat16).contiguous()

    scales = None
    if fp8_attn:
        scales = (
            cfg.qkv_scales
            if cfg.qkv_scales is not None
            else (_DEFAULT_BGE_RERANKER_QKV_SCALES if cfg.mode == "rerank" else _DEFAULT_BGE_M3_QKV_SCALES)
        )
    layers: list[XlmrLayerWeights] = []
    for li in range(NUM_LAYERS):
        lp = f"encoder.layer.{li}."
        w_qkv_cat = torch.cat([
            get(lp + "attention.self.query.weight"),
            get(lp + "attention.self.key.weight"),
            get(lp + "attention.self.value.weight"),
        ], dim=0)
        b_qkv = torch.cat([
            get(lp + "attention.self.query.bias"),
            get(lp + "attention.self.key.bias"),
            get(lp + "attention.self.value.bias"),
        ], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()

        layers.append(XlmrLayerWeights(
            w_qkv=_convert_linear(w_qkv_cat),
            b_qkv=b_qkv,
            w_o=_convert_linear(get(lp + "attention.output.dense.weight")),
            b_o=get(lp + "attention.output.dense.bias").to(device=device, dtype=torch.bfloat16).contiguous(),
            ln1_w=get(lp + "attention.output.LayerNorm.weight").to(device=device, dtype=torch.bfloat16).contiguous(),
            ln1_b=get(lp + "attention.output.LayerNorm.bias").to(device=device, dtype=torch.bfloat16).contiguous(),
            w_fc1=_convert_linear(get(lp + "intermediate.dense.weight")),
            b_fc1=get(lp + "intermediate.dense.bias").to(device=device, dtype=torch.bfloat16).contiguous(),
            w_fc2=_convert_linear(get(lp + "output.dense.weight")),
            b_fc2=get(lp + "output.dense.bias").to(device=device, dtype=torch.bfloat16).contiguous(),
            ln2_w=get(lp + "output.LayerNorm.weight").to(device=device, dtype=torch.bfloat16).contiguous(),
            ln2_b=get(lp + "output.LayerNorm.bias").to(device=device, dtype=torch.bfloat16).contiguous(),
            qkv_scales=None if scales is None else scales[li],
        ))

    rerank_head = None
    if cfg.mode == "rerank":
        rerank_head = XlmrRerankHeadWeights(
            dense_w=sd["classifier.dense.weight"].to(device=device, dtype=torch.bfloat16).contiguous(),
            dense_b=sd["classifier.dense.bias"].to(device=device, dtype=torch.float32).contiguous(),
            out_w=sd["classifier.out_proj.weight"].reshape(1024).to(device=device, dtype=torch.float32).contiguous(),
            out_b=sd["classifier.out_proj.bias"].reshape(1).to(device=device, dtype=torch.float32).contiguous(),
        )

    del sd
    torch.cuda.empty_cache()
    return XlmrModelWeights(
        word_emb=word_emb,
        pos_emb=pos_emb,
        emb_ln_w=emb_ln_w,
        emb_ln_b=emb_ln_b,
        layers=tuple(layers),
        rerank_head=rerank_head,
    )
