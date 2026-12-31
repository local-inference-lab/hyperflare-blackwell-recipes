# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Weights, hybrid Gated-DeltaNet + noncausal full-attention layers, and SM120 ENCODE graphs for vllm-sr/d3-mini."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
    weight_container,
)
from ignition.components.completion import COMPLETION_FRAMES, VECTOR_TOKENS_FIELD
from ignition.preparation.checkpoint import IndexedCheckpoint, inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import QUANTIZATION_CHOICES, D3DecisionConfig

COMPLETION_RECORD_WORDS = VECTOR_TOKENS_FIELD + 1
STATUS_COMPLETED = 2


class _D3WeightLoader(DirectWeightLoader):
    """DirectWeightLoader for plain BF16 Qwen3.5 d3-mini safetensors checkpoints."""

    def __init__(self, manifest: IndexedCheckpoint, device: torch.device, *, prefixes: tuple[str, ...], progress=None):
        self.quantization: dict[str, Any] = {}
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)


@weight_container(
    (
        "kind",
        "input_norm",
        "post_attention_norm",
        "mlp",
        "qgkv",
        "q_norm",
        "k_norm",
        "o_proj",
        "in_proj_qkvz",
        "in_proj_ba",
        "out_proj",
        "conv1d_weight",
        "dt_bias",
        "A_log",
        "gdn_norm_weight",
    )
)
@dataclass(frozen=True)
class D3LayerWeights:
    """Device-resident weights for either a ``linear_attention`` or ``full_attention`` Qwen3.5 block."""

    kind: str
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights
    # Full-attention fields:
    qgkv: Any | None = None
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None
    o_proj: Any | None = None
    # Gated-DeltaNet linear-attention fields:
    in_proj_qkvz: Any | None = None
    in_proj_ba: torch.Tensor | None = None
    out_proj: Any | None = None
    conv1d_weight: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    A_log: torch.Tensor | None = None
    gdn_norm_weight: torch.Tensor | None = None

    def gdn_module_proxy(self, cfg: D3DecisionConfig) -> Any:
        """Build the structural module namespace consumed by ``PreparedGDN``."""
        return SimpleNamespace(
            num_k_heads=cfg.gdn_key_heads,
            num_v_heads=cfg.gdn_value_heads,
            head_k_dim=128,
            head_v_dim=128,
            hidden_size=cfg.hidden_size,
            conv_dim=cfg.gdn_conv_dim,
            conv_kernel_size=4,
            activation="silu",
            conv1d=SimpleNamespace(weight=self.conv1d_weight, bias=None),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            norm=SimpleNamespace(
                weight=self.gdn_norm_weight,
                variance_epsilon=cfg.rms_norm_eps,
                activation="silu",
            ),
        )


@weight_container(("embed_tokens", "layers", "norm", "readout_weight"))
@dataclass(frozen=True)
class D3DecisionWeights:
    """Complete device-resident weights for vllm-sr/d3-mini ENCODE serving."""

    embed_tokens: torch.Tensor
    layers: tuple[D3LayerWeights, ...]
    norm: torch.Tensor
    readout_weight: torch.Tensor  # FP32 [255, 2560]


def declare_d3_decision_weights(weights: D3DecisionWeights):
    """Declare semantic weight groups (`misc` and `layer-000`..`layer-031`) with zero external extents."""
    return declare_weights(
        weights,
        components=("embed_tokens", "norm", "readout_weight"),
        layers=("layers",),
    )


def _detect_text_prefix(manifest: IndexedCheckpoint) -> str:
    for candidate in ("language_model.", "model.language_model.", "model.", ""):
        if f"{candidate}embed_tokens.weight" in manifest.tensors:
            return candidate
    raise ValueError(f"checkpoint {manifest.snapshot} lacks language_model.embed_tokens.weight")


def load_weights(
    snapshot: Path,
    cfg: D3DecisionConfig,
    device: torch.device,
    *,
    quantization: str = "bf16",
    progress=None,
) -> D3DecisionWeights:
    """Load vllm-sr/d3-mini text backbone + FP32 255-code readout in lossless BF16 or blockscaled MXFP8."""
    from safetensors.torch import load_file

    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    use_mxfp8 = quantization == "mxfp8"

    snapshot = Path(snapshot)
    manifest = inspect_indexed_checkpoint(snapshot)
    prefix = _detect_text_prefix(manifest)
    allowed_prefixes = (prefix,) if prefix else ("embed_tokens.", "layers.", "norm.")

    hidden = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    qgkv_dim = 2 * q_dim + 2 * kv_dim
    conv_dim = cfg.gdn_conv_dim
    v_dim = cfg.gdn_value_dim
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * cfg.gdn_value_heads

    def _expect_bf16(tensor: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected BF16 tensor, got {tensor.dtype}")
        record_numeric_tensor(tensor)
        return tensor

    def _pack_linear(tensor: torch.Tensor) -> Any:
        if use_mxfp8:
            return quantize_bf16_linear_as_mxfp8(tensor)
        record_numeric_tensor(tensor)
        return tensor

    with _D3WeightLoader(manifest, device, prefixes=allowed_prefixes, progress=progress) as loader:
        embed_tokens = _expect_bf16(
            loader.load_tensor(f"{prefix}embed_tokens.weight", temporary=False),
            (cfg.vocab_size, hidden),
            f"{prefix}embed_tokens.weight",
        )
        layers: list[D3LayerWeights] = []
        for idx, kind in enumerate(cfg.layer_types):
            lp = f"{prefix}layers.{idx}."
            input_norm = _expect_bf16(
                loader.load_tensor(f"{lp}input_layernorm.weight", temporary=False),
                (hidden,),
                f"{lp}input_layernorm.weight",
            )
            post_norm = _expect_bf16(
                loader.load_tensor(f"{lp}post_attention_layernorm.weight", temporary=False),
                (hidden,),
                f"{lp}post_attention_layernorm.weight",
            )
            gate_w = _expect_bf16(
                loader.load_tensor(f"{lp}mlp.gate_proj.weight", temporary=True),
                (inter, hidden),
                f"{lp}mlp.gate_proj.weight",
            )
            up_w = _expect_bf16(
                loader.load_tensor(f"{lp}mlp.up_proj.weight", temporary=True),
                (inter, hidden),
                f"{lp}mlp.up_proj.weight",
            )
            if use_mxfp8:
                gu_tmp = torch.cat((gate_w, up_w), dim=0)
                del gate_w, up_w
                gate_up = quantize_bf16_linear_as_mxfp8(gu_tmp)
                del gu_tmp
            else:
                gate_up = persistent_cat((gate_w, up_w), dim=0)
                del gate_w, up_w
                _expect_bf16(gate_up, (2 * inter, hidden), f"{lp}mlp.gate_up")

            down_raw = _expect_bf16(
                loader.load_tensor(f"{lp}mlp.down_proj.weight", temporary=use_mxfp8),
                (hidden, inter),
                f"{lp}mlp.down_proj.weight",
            )
            down_w = _pack_linear(down_raw)
            del down_raw
            mlp = MLPWeights(gate_up=gate_up, down=down_w)

            if kind == "full_attention":
                qg_w = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.q_proj.weight", temporary=True),
                    (2 * q_dim, hidden),
                    f"{lp}self_attn.q_proj.weight",
                )
                k_w = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.k_proj.weight", temporary=True),
                    (kv_dim, hidden),
                    f"{lp}self_attn.k_proj.weight",
                )
                v_w = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.v_proj.weight", temporary=True),
                    (kv_dim, hidden),
                    f"{lp}self_attn.v_proj.weight",
                )
                if use_mxfp8:
                    qgkv_tmp = torch.cat((qg_w, k_w, v_w), dim=0)
                    del qg_w, k_w, v_w
                    qgkv_weight = quantize_bf16_linear_as_mxfp8(qgkv_tmp)
                    del qgkv_tmp
                else:
                    qgkv_weight = persistent_cat((qg_w, k_w, v_w), dim=0)
                    del qg_w, k_w, v_w
                    _expect_bf16(qgkv_weight, (qgkv_dim, hidden), f"{lp}self_attn.qgkv")

                q_norm = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.q_norm.weight", temporary=False),
                    (cfg.head_dim,),
                    f"{lp}self_attn.q_norm.weight",
                )
                k_norm = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.k_norm.weight", temporary=False),
                    (cfg.head_dim,),
                    f"{lp}self_attn.k_norm.weight",
                )
                o_raw = _expect_bf16(
                    loader.load_tensor(f"{lp}self_attn.o_proj.weight", temporary=use_mxfp8),
                    (hidden, q_dim),
                    f"{lp}self_attn.o_proj.weight",
                )
                o_weight = _pack_linear(o_raw)
                del o_raw
                layers.append(
                    D3LayerWeights(
                        kind=kind,
                        input_norm=input_norm,
                        post_attention_norm=post_norm,
                        mlp=mlp,
                        qgkv=qgkv_weight,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        o_proj=o_weight,
                    )
                )
            else:
                qkv_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.in_proj_qkv.weight", temporary=True),
                    (conv_dim, hidden),
                    f"{lp}linear_attn.in_proj_qkv.weight",
                )
                z_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.in_proj_z.weight", temporary=True),
                    (v_dim, hidden),
                    f"{lp}linear_attn.in_proj_z.weight",
                )
                if use_mxfp8:
                    qkvz_tmp = torch.cat((qkv_w, z_w), dim=0)
                    del qkv_w, z_w
                    qkvz_weight = quantize_bf16_linear_as_mxfp8(qkvz_tmp)
                    del qkvz_tmp
                else:
                    qkvz_weight = persistent_cat((qkv_w, z_w), dim=0)
                    del qkv_w, z_w
                    _expect_bf16(qkvz_weight, (qkvz_dim, hidden), f"{lp}linear_attn.in_proj_qkvz")

                # Keep 64-row (b, a) recurrence gate projection in full BF16 precision (320 KiB/layer).
                b_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.in_proj_b.weight", temporary=True),
                    (cfg.gdn_value_heads, hidden),
                    f"{lp}linear_attn.in_proj_b.weight",
                )
                a_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.in_proj_a.weight", temporary=True),
                    (cfg.gdn_value_heads, hidden),
                    f"{lp}linear_attn.in_proj_a.weight",
                )
                ba_weight = persistent_cat((b_w, a_w), dim=0)
                del b_w, a_w
                _expect_bf16(ba_weight, (ba_dim, hidden), f"{lp}linear_attn.in_proj_ba")

                out_raw = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.out_proj.weight", temporary=use_mxfp8),
                    (hidden, v_dim),
                    f"{lp}linear_attn.out_proj.weight",
                )
                out_weight = _pack_linear(out_raw)
                del out_raw

                conv1d_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.conv1d.weight", temporary=False),
                    (conv_dim, 1, cfg.text_config["linear_conv_kernel_dim"]),
                    f"{lp}linear_attn.conv1d.weight",
                )
                dt_bias = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.dt_bias", temporary=False),
                    (cfg.gdn_value_heads,),
                    f"{lp}linear_attn.dt_bias",
                )
                a_log_raw = loader.load_tensor(f"{lp}linear_attn.A_log", temporary=False)
                if tuple(a_log_raw.shape) != (cfg.gdn_value_heads,) or a_log_raw.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(
                        f"{lp}linear_attn.A_log: expected ({cfg.gdn_value_heads},) BF16/FP32, got {tuple(a_log_raw.shape)} {a_log_raw.dtype}"
                    )
                record_numeric_tensor(a_log_raw)
                gdn_norm_w = _expect_bf16(
                    loader.load_tensor(f"{lp}linear_attn.norm.weight", temporary=False),
                    (128,),
                    f"{lp}linear_attn.norm.weight",
                )

                layers.append(
                    D3LayerWeights(
                        kind=kind,
                        input_norm=input_norm,
                        post_attention_norm=post_norm,
                        mlp=mlp,
                        in_proj_qkvz=qkvz_weight,
                        in_proj_ba=ba_weight,
                        out_proj=out_weight,
                        conv1d_weight=conv1d_w,
                        dt_bias=dt_bias,
                        A_log=a_log_raw,
                        gdn_norm_weight=gdn_norm_w,
                    )
                )

        final_norm = _expect_bf16(
            loader.load_tensor(f"{prefix}norm.weight", temporary=False),
            (hidden,),
            f"{prefix}norm.weight",
        )

    readout_cpu = load_file(str(snapshot / "readout.safetensors"))["weight"]
    if tuple(readout_cpu.shape) != (cfg.score_dim, hidden):
        raise ValueError(
            f"readout.safetensors weight has shape {tuple(readout_cpu.shape)}, expected {(cfg.score_dim, hidden)}"
        )
    readout_gpu = readout_cpu.to(device=device, dtype=torch.float32)
    del readout_cpu
    readout_weight = persistent_copy(readout_gpu)
    del readout_gpu
    record_numeric_tensor(readout_weight)

    return D3DecisionWeights(
        embed_tokens=embed_tokens,
        layers=tuple(layers),
        norm=final_norm,
        readout_weight=readout_weight,
    )


def qwen35_zero_centered_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Qwen3_5RMSNorm (zero-centered ``1.0 + weight.float()`` in FP32) matching Transformers."""
    input_dtype = hidden_states.dtype
    fp32 = hidden_states.to(torch.float32)
    variance = fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = (fp32 * torch.rsqrt(variance + eps) * (1.0 + weight.to(torch.float32))).to(input_dtype)
    if out is not None:
        out.copy_(normed)
        return out
    return normed


def compute_partial_inv_freq(
    rotary_dim: int,
    rope_theta: float,
    device: torch.device,
    *,
    persistent: bool = False,
) -> torch.Tensor:
    """Compute canonical Qwen3.5 partial-rotary FP32 inverse frequencies over ``rotary_dim`` (64)."""
    inv = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
    )
    if persistent and device.type == "cuda":
        inv = persistent_copy(inv)
        record_numeric_tensor(inv)
    return inv


def precompute_partial_rope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    tokens: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute partial-rotary ``[tokens, 1, rotary_dim]`` cosine and sine tables once per forward."""
    freqs = positions[:tokens].clamp_min(0).to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype)[:, None, :], emb.sin().to(dtype)[:, None, :]


def apply_qwen35_gated_qk_norm_partial_rope(
    qgkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    """Unpack head-interleaved ``(Q, Gate)`` + ``K`` + ``V``, apply zero-centered Q/K RMSNorm, and rotate leading ``rotary_dim``."""
    tokens = qgkv.shape[0]
    q_width = num_q_heads * head_dim
    kv_width = num_kv_heads * head_dim

    qg = qgkv[:, : 2 * q_width].view(tokens, num_q_heads, 2 * head_dim)
    q_raw, gate_raw = qg.chunk(2, dim=-1)
    gate_out.copy_(gate_raw.reshape(tokens, q_width))

    k_raw = qgkv[:, 2 * q_width : 2 * q_width + kv_width].view(tokens, num_kv_heads, head_dim)
    v_raw = qgkv[:, 2 * q_width + kv_width : 2 * q_width + 2 * kv_width].view(tokens, num_kv_heads, head_dim)

    q_normed = qwen35_zero_centered_rms_norm(q_raw, q_norm_weight, eps)
    k_normed = qwen35_zero_centered_rms_norm(k_raw, k_norm_weight, eps)

    half = rotary_dim // 2
    q_rot_part = q_normed[..., :rotary_dim]
    k_rot_part = k_normed[..., :rotary_dim]
    q_rotated = q_rot_part * cos + torch.cat((-q_rot_part[..., half:], q_rot_part[..., :half]), dim=-1) * sin
    k_rotated = k_rot_part * cos + torch.cat((-k_rot_part[..., half:], k_rot_part[..., :half]), dim=-1) * sin

    q_out[..., :rotary_dim].copy_(q_rotated)
    q_out[..., rotary_dim:].copy_(q_normed[..., rotary_dim:])
    k_out[..., :rotary_dim].copy_(k_rotated)
    k_out[..., rotary_dim:].copy_(k_normed[..., rotary_dim:])
    v_out.copy_(v_raw)


def build_cu_seqlens_and_delta_metadata(
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
    max_batch: int,
    seq_cap: int,
    packed_cap: int,
    cu_out: torch.Tensor,
    delta: DeltaMetadata,
) -> torch.Tensor:
    """Populate ``cu_seqlens`` and stateless ``DeltaMetadata`` counts on GPU with zero host sync."""
    device = query_lengths.device
    row_ids = torch.arange(batch_cap, device=device, dtype=torch.int32)
    live = live_rows.reshape(1).to(torch.int32)
    active = row_ids < live
    clean_lengths = torch.where(active, query_lengths[:batch_cap].to(torch.int32), 0).clamp(min=0, max=seq_cap)

    cu_out[0].zero_()
    torch.cumsum(clean_lengths, dim=0, dtype=torch.int32, out=cu_out[1 : batch_cap + 1])
    cu_out[1 : batch_cap + 1].clamp_(min=0, max=packed_cap)

    delta.query_start_loc[: batch_cap + 1].copy_(cu_out[: batch_cap + 1])
    if batch_cap < max_batch:
        delta.query_start_loc[batch_cap + 1 : max_batch + 1].copy_(
            cu_out[batch_cap : batch_cap + 1].expand(max_batch - batch_cap)
        )
    # Only count leading live rows within batch_cap; zero-length trailing rows in [0, num_seqs) are valid empty segments.
    delta.num_seqs.copy_(live.clamp(min=0, max=batch_cap))
    delta.num_tokens.copy_(cu_out[batch_cap : batch_cap + 1])
    return cu_out[: batch_cap + 1]


def _valid_encode_rows(
    cu_seqlens: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
) -> torch.Tensor:
    device = query_lengths.device
    row_ids = torch.arange(batch_cap, device=device, dtype=torch.int32)
    lengths = query_lengths[:batch_cap].to(torch.int32)
    seg_len = cu_seqlens[1 : batch_cap + 1].to(torch.int32) - cu_seqlens[:batch_cap].to(torch.int32)
    return (
        (row_ids < live_rows.reshape(1).to(torch.int32))
        & (lengths > 0)
        & (seg_len > 0)
        & (seg_len == lengths)
    )


def last_token_d3_readout(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    readout_weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
    eps: float,
    temperature: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather each sequence's last prompt token, apply zero-centered Qwen3_5RMSNorm, and score the 255 FP32 readout codes."""
    packed_cap = hidden_states.shape[0]
    active = _valid_encode_rows(cu_seqlens, query_lengths, live_rows, batch_cap=batch_cap)
    last_indices = (cu_seqlens[1 : batch_cap + 1] - 1).clamp(min=0, max=packed_cap - 1).to(torch.int64)
    gathered = hidden_states.index_select(0, last_indices)
    normed = qwen35_zero_centered_rms_norm(gathered, norm_weight, eps)
    scores = F.linear(normed.to(torch.float32), readout_weight)
    if temperature != 1.0:
        scores = scores / float(temperature)
    masked = torch.where(active[:, None], scores, 0.0)
    if out is not None:
        out.copy_(masked)
        return out
    return masked


def publish_encode_completion(
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    live_rows: torch.Tensor,
    row_generations: torch.Tensor,
    query_lengths: torch.Tensor,
    completion_records: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    batch_cap: int | None = None,
) -> torch.Tensor:
    """Write two-frame Helios CompletionRecords into ``completion_records[frame_index]`` without host sync."""
    request_slots = completion_records.shape[1]
    device = completion_records.device
    eff_cap = request_slots if batch_cap is None else max(0, min(int(batch_cap), request_slots))
    if cu_seqlens is not None:
        valid_head = _valid_encode_rows(cu_seqlens, query_lengths, live_rows, batch_cap=eff_cap)
    else:
        head_ids = torch.arange(eff_cap, device=device, dtype=torch.int32)
        valid_head = (head_ids < live_rows.reshape(1).to(torch.int32)) & (
            query_lengths[:eff_cap].to(torch.int32) > 0
        )
    if eff_cap < request_slots:
        active = torch.cat(
            (valid_head, torch.zeros((request_slots - eff_cap,), dtype=torch.bool, device=device)),
            dim=0,
        )
    else:
        active = valid_head

    gen = torch.where(active, row_generations[:request_slots].to(torch.int64), 0)
    seq = torch.where(active, submission_sequence.reshape(1).to(torch.int64), 0)
    consumed = torch.where(active, query_lengths[:request_slots].to(torch.int64), 0)
    zeros = torch.zeros_like(gen)
    neg_one = torch.where(active, -1, 0)
    status = torch.where(active, STATUS_COMPLETED, 0)
    ver_width = torch.where(active, 1, 0)

    frame_words = torch.stack(
        (
            gen,
            seq,
            consumed,
            zeros,
            neg_one,
            status,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            neg_one,
            zeros,
            zeros,
            ver_width,
            neg_one,
        ),
        dim=-1,
    )
    frame_sel = frame_index.reshape(1).clamp(min=0, max=COMPLETION_FRAMES - 1).to(torch.int64)
    completion_records.index_copy_(0, frame_sel, frame_words.unsqueeze(0))
    return completion_records


@dataclass(frozen=True)
class EncodeIOBuffers:
    """Registered Helios host-upload, frame-telemetry, and SCORE_F32 readback buffers."""

    token_ids: torch.Tensor
    positions: torch.Tensor
    query_lengths: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    cu_seqlens: torch.Tensor
    bucket_outputs: dict[int, torch.Tensor]
    request_slots: int

    def execution_buffers(self) -> dict[str, torch.Tensor]:
        buffers: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "live_rows": self.live_rows,
            "row_generations": self.row_generations,
            "query_lengths": self.query_lengths,
            "token_ids": self.token_ids,
            "positions": self.positions,
        }
        for batch_cap, tensor in sorted(self.bucket_outputs.items()):
            buffers[f"scores_b{batch_cap}"] = tensor
        return buffers

    def all_tensors(self) -> list[torch.Tensor]:
        return [
            self.token_ids,
            self.positions,
            self.query_lengths,
            self.row_generations,
            self.live_rows,
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.cu_seqlens,
            *self.bucket_outputs.values(),
        ]


@dataclass(frozen=True)
class EncodeScratch:
    """Shared BF16 activation, GDN scratch, and stateless null-slot GDN buffers for d3-mini."""

    hidden: torch.Tensor
    normed: torch.Tensor
    work_slab: torch.Tensor
    gdn: GDNScratch
    gdn_null_state: GDNState
    delta: DeltaMetadata
    qgkv: torch.Tensor
    q_attn: torch.Tensor
    attn_gate: torch.Tensor
    k_attn: torch.Tensor
    v_attn: torch.Tensor
    att_out: torch.Tensor
    o_out: torch.Tensor
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    mlp_out: torch.Tensor

    @classmethod
    def allocate(
        cls,
        cfg: D3DecisionConfig,
        max_packed_tokens: int,
        max_batch: int,
        device: torch.device,
    ) -> EncodeScratch:
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        qgkv_dim = 2 * q_dim + 2 * kv_dim
        attn_elems = max_packed_tokens * (qgkv_dim + 3 * q_dim + 2 * kv_dim + cfg.hidden_size)
        mlp_elems = max_packed_tokens * (3 * cfg.intermediate_size + cfg.hidden_size)
        slab_elems = max(attn_elems, mlp_elems)
        work_slab = torch.zeros((slab_elems,), dtype=torch.bfloat16, device=device)

        def _carve(offset: int, shape: tuple[int, ...]) -> tuple[torch.Tensor, int]:
            n = 1
            for d in shape:
                n *= d
            return work_slab[offset : offset + n].view(shape), offset + n

        off = 0
        qgkv, off = _carve(off, (max_packed_tokens, qgkv_dim))
        q_attn, off = _carve(off, (max_packed_tokens, cfg.num_attention_heads, cfg.head_dim))
        attn_gate, off = _carve(off, (max_packed_tokens, q_dim))
        k_attn, off = _carve(off, (max_packed_tokens, cfg.num_key_value_heads, cfg.head_dim))
        v_attn, off = _carve(off, (max_packed_tokens, cfg.num_key_value_heads, cfg.head_dim))
        att_out, off = _carve(off, (max_packed_tokens, cfg.num_attention_heads, cfg.head_dim))
        o_out, _ = _carve(off, (max_packed_tokens, cfg.hidden_size))

        off_mlp = 0
        gate_up, off_mlp = _carve(off_mlp, (max_packed_tokens, 2 * cfg.intermediate_size))
        intermediate, off_mlp = _carve(off_mlp, (max_packed_tokens, cfg.intermediate_size))
        mlp_out, _ = _carve(off_mlp, (max_packed_tokens, cfg.hidden_size))

        gdn = GDNScratch.allocate(
            max_packed_tokens,
            device,
            hidden_size=cfg.hidden_size,
            key_heads=cfg.gdn_key_heads,
            value_heads=cfg.gdn_value_heads,
            pack_ba=False,
        )
        # Stateless GDN state: slot 0 is the b12x recurrence null index (neither read nor mutated when
        # initial_state_indices == 0, final_state_indices == 0, convolution_slots == -1, fresh == True),
        # while 1 + 2 * max_batch rows cover live + checkpoint benchmark slots during operator autotuning.
        gdn_null_state = GDNState.allocate(
            1 + 2 * max_batch,
            device,
            key_heads=cfg.gdn_key_heads,
            value_heads=cfg.gdn_value_heads,
        )
        delta = DeltaMetadata.allocate(max_batch, device, verification_columns=1)
        delta.fresh.fill_(True)

        return cls(
            hidden=torch.zeros((max_packed_tokens, cfg.hidden_size), dtype=torch.bfloat16, device=device),
            normed=torch.zeros((max_packed_tokens, cfg.hidden_size), dtype=torch.bfloat16, device=device),
            work_slab=work_slab,
            gdn=gdn,
            gdn_null_state=gdn_null_state,
            delta=delta,
            qgkv=qgkv,
            q_attn=q_attn,
            attn_gate=attn_gate,
            k_attn=k_attn,
            v_attn=v_attn,
            att_out=att_out,
            o_out=o_out,
            gate_up=gate_up,
            intermediate=intermediate,
            mlp_out=mlp_out,
        )

    def all_tensors(self) -> list[torch.Tensor]:
        gdn_tensors = [
            getattr(self.gdn, name)
            for name in (
                "projected_qkvz",
                "projected_ba",
                "convolved_qkv",
                "recurrence",
                "gated",
                "output",
                "prefill_query",
                "prefill_key",
                "prefill_value",
                "prefill_decay",
                "prefill_beta",
            )
            if isinstance(getattr(self.gdn, name, None), torch.Tensor)
        ]
        if "mxfp8_output" in self.gdn.__dict__:
            mxfp8_out = self.gdn.mxfp8_output
            from b12x.quantization import mxfp8

            gdn_tensors.extend(
                [
                    mxfp8_out.values,
                    mxfp8_out.scale_rows.view(torch.uint8),
                    mxfp8.dense_scale_storage(mxfp8_out.scale_mma),
                ]
            )
        delta_tensors = [
            self.delta.query_start_loc,
            self.delta.convolution_slots,
            self.delta.fresh,
            self.delta.accepted_tokens,
            self.delta.state_indices,
            self.delta.initial_state_indices,
            self.delta.final_state_indices,
            self.delta.checkpoint_state_indices,
            self.delta.checkpoint_offsets,
            self.delta.num_seqs,
            self.delta.num_tokens,
        ]
        return [
            self.hidden,
            self.normed,
            self.work_slab,
            *gdn_tensors,
            self.gdn_null_state.convolution,
            self.gdn_null_state.recurrent,
            *delta_tensors,
        ]


class PreparedD3DecisionModel:
    """Prepared b12x vllm-sr/d3-mini hybrid GDN + noncausal full-attention ENCODE graph family."""

    def __init__(
        self,
        cfg: D3DecisionConfig,
        weights: D3DecisionWeights,
        io: EncodeIOBuffers,
        scratch: EncodeScratch,
        device: torch.device,
        *,
        buckets: tuple[tuple[int, int, int], ...],
        max_batch: int,
        session,
        workspace,
        activation_mode: str = "auto",
    ):
        self.cfg = cfg
        self.weights = weights
        self.io = io
        self.scratch = scratch
        self.device = device
        self.buckets = buckets
        self.max_batch = max_batch
        self.inv_freq = compute_partial_inv_freq(cfg.rotary_dim, cfg.rope_theta, device, persistent=True)

        self.embeddings: dict[int, PreparedEmbedding] = {}
        self.mlp_projections: dict[int, dict[str, Any]] = {}
        self.full_attn_projections: dict[int, dict[str, Any]] = {}
        self.gdn_layers: dict[int, dict[int, PreparedGDN]] = {}
        self.attentions: dict[tuple[int, int, int], PreparedVarlenAttention] = {}

        q_dim = cfg.num_attention_heads * cfg.head_dim
        first_full = next(lw for lw in weights.layers if lw.kind == "full_attention")
        layer0 = weights.layers[0]
        gdn_dense_mode = "quantized" if activation_mode == "quantized" else "a16"

        unique_packed = sorted({packed_cap for _, _, packed_cap in buckets}, reverse=True)
        for packed_cap in unique_packed:
            self.embeddings[packed_cap] = PreparedEmbedding(
                weights.embed_tokens,
                io.token_ids[:packed_cap],
                scratch.hidden[:packed_cap],
                session=session,
                name=f"d3_dec.embed.p{packed_cap}",
            )
            norm_m = scratch.normed[:packed_cap]
            qgkv_m = scratch.qgkv[:packed_cap]
            att_2d = scratch.att_out[:packed_cap].view(packed_cap, q_dim)
            o_m = scratch.o_out[:packed_cap]
            gu_m = scratch.gate_up[:packed_cap]
            inter_m = scratch.intermediate[:packed_cap]
            mlp_m = scratch.mlp_out[:packed_cap]

            self.mlp_projections[packed_cap] = {
                "gate_up": prepare_projection(
                    norm_m,
                    layer0.mlp.gate_up,
                    gu_m,
                    session=session,
                    name=f"d3_dec.p{packed_cap}.gate_up",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
                "down": prepare_projection(
                    inter_m,
                    layer0.mlp.down,
                    mlp_m,
                    session=session,
                    name=f"d3_dec.p{packed_cap}.down",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
            }
            self.full_attn_projections[packed_cap] = {
                "qgkv": prepare_projection(
                    norm_m,
                    first_full.qgkv,
                    qgkv_m,
                    session=session,
                    name=f"d3_dec.p{packed_cap}.qgkv",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
                "o_proj": prepare_projection(
                    att_2d,
                    first_full.o_proj,
                    o_m,
                    session=session,
                    name=f"d3_dec.p{packed_cap}.o_proj",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
            }

            gdn_slice = scratch.gdn.rows(packed_cap)
            scratch.delta.num_seqs.zero_()
            scratch.delta.num_tokens.zero_()
            per_gdn: dict[int, PreparedGDN] = {}
            for idx, lw in enumerate(weights.layers):
                if lw.kind != "linear_attention":
                    continue
                mod_proxy = lw.gdn_module_proxy(cfg)
                projs = {
                    "in_proj_qkvz": lw.in_proj_qkvz,
                    "in_proj_ba": lw.in_proj_ba,
                    "out_proj": lw.out_proj,
                }
                per_gdn[idx] = PreparedGDN(
                    mod_proxy,
                    projs,
                    norm_m,
                    gdn_slice,
                    scratch.gdn_null_state,
                    scratch.delta,
                    mode="prefill",
                    session=session,
                    name=f"d3_dec.p{packed_cap}.L{idx}.gdn",
                    workspace=workspace,
                    projection_workspace=workspace,
                    dense_activation_mode=gdn_dense_mode,
                )
            self.gdn_layers[packed_cap] = per_gdn

        for batch_cap, seq_cap, packed_cap in sorted(
            buckets, key=lambda b: (b[2], b[1], b[0]), reverse=True
        ):
            key = (batch_cap, seq_cap, packed_cap)
            if key in self.attentions:
                continue
            self.attentions[key] = PreparedVarlenAttention(
                scratch.q_attn[:packed_cap],
                scratch.k_attn[:packed_cap],
                scratch.v_attn[:packed_cap],
                io.cu_seqlens[: batch_cap + 1],
                scratch.att_out[:packed_cap],
                max_seqlen=seq_cap,
                session=session,
                workspace=workspace,
                name=f"d3_dec.varlen.b{batch_cap}_t{seq_cap}_p{packed_cap}",
            )

    def forward_bucket(self, batch_cap: int, seq_cap: int, packed_cap: int) -> None:
        """Execute one complete 32-layer d3-mini forward (causal GDN + noncausal full attention) inside CUDA graph capture."""
        cfg = self.cfg
        s = self.scratch
        io = self.io
        q_dim = cfg.num_attention_heads * cfg.head_dim

        cu_t = build_cu_seqlens_and_delta_metadata(
            io.query_lengths,
            io.live_rows,
            batch_cap=batch_cap,
            max_batch=self.max_batch,
            seq_cap=seq_cap,
            packed_cap=packed_cap,
            cu_out=io.cu_seqlens,
            delta=s.delta,
        )

        hidden = s.hidden[:packed_cap]
        normed = s.normed[:packed_cap]
        qgkv = s.qgkv[:packed_cap]
        q_a = s.q_attn[:packed_cap]
        gate_a = s.attn_gate[:packed_cap]
        k_a = s.k_attn[:packed_cap]
        v_a = s.v_attn[:packed_cap]
        att_2d = s.att_out[:packed_cap].view(packed_cap, q_dim)
        o_out = s.o_out[:packed_cap]
        gate_up = s.gate_up[:packed_cap]
        inter = s.intermediate[:packed_cap]
        mlp_out = s.mlp_out[:packed_cap]
        pos = io.positions[:packed_cap]

        self.embeddings[packed_cap]()
        mlp_projs = self.mlp_projections[packed_cap]
        attn_projs = self.full_attn_projections[packed_cap]
        gdn_ops = self.gdn_layers[packed_cap]
        attn_op = self.attentions[(batch_cap, seq_cap, packed_cap)]
        cos, sin = precompute_partial_rope_cos_sin(pos, self.inv_freq, tokens=packed_cap, dtype=hidden.dtype)

        for idx, layer in enumerate(self.weights.layers):
            qwen35_zero_centered_rms_norm(hidden, layer.input_norm, cfg.rms_norm_eps, out=normed)
            if layer.kind == "linear_attention":
                gdn_out = gdn_ops[idx](normed)
                hidden.add_(gdn_out)
            else:
                attn_projs["qgkv"](normed, output=qgkv, weight=layer.qgkv)
                apply_qwen35_gated_qk_norm_partial_rope(
                    qgkv,
                    layer.q_norm,
                    layer.k_norm,
                    cos=cos,
                    sin=sin,
                    num_q_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    rotary_dim=cfg.rotary_dim,
                    eps=cfg.rms_norm_eps,
                    q_out=q_a,
                    gate_out=gate_a,
                    k_out=k_a,
                    v_out=v_a,
                )
                attn_op()
                att_2d.mul_(torch.sigmoid(gate_a))
                attn_projs["o_proj"](att_2d, output=o_out, weight=layer.o_proj)
                hidden.add_(o_out)

            qwen35_zero_centered_rms_norm(hidden, layer.post_attention_norm, cfg.rms_norm_eps, out=normed)
            mlp_projs["gate_up"](normed, output=gate_up, weight=layer.mlp.gate_up)
            gate, up = gate_up.split(cfg.intermediate_size, dim=-1)
            torch.mul(F.silu(gate), up, out=inter)
            mlp_projs["down"](inter, output=mlp_out, weight=layer.mlp.down)
            hidden.add_(mlp_out)

        last_token_d3_readout(
            hidden,
            self.weights.norm,
            self.weights.readout_weight,
            cu_t,
            io.query_lengths,
            io.live_rows,
            batch_cap=batch_cap,
            eps=cfg.rms_norm_eps,
            temperature=cfg.temperature,
            out=io.bucket_outputs[batch_cap],
        )
        publish_encode_completion(
            io.frame_index,
            io.submission_sequence,
            io.live_rows,
            io.row_generations,
            io.query_lengths,
            io.completion_records,
            cu_t,
            batch_cap=batch_cap,
        )
