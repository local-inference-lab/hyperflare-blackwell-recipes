# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Weights, Ministral-3 YaRN + Llama-4-scaled bidirectional attention, and SM120 ENCODE graphs for Nemotron-3.5-Decision-8B."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    quantize_bf16_linear_as_mxfp8,
    weight_container,
)
from ignition.components.completion import COMPLETION_FRAMES, VECTOR_TOKENS_FIELD
from ignition.preparation.checkpoint import IndexedCheckpoint, inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_copy
from ignition.preparation.quantization import linear_format
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import QUANTIZATION_CHOICES, NemotronDecisionConfig

COMPLETION_RECORD_WORDS = VECTOR_TOKENS_FIELD + 1
STATUS_COMPLETED = 2


class _NemotronDecisionWeightLoader(DirectWeightLoader):
    """DirectWeightLoader supporting both BF16 and ModelOpt mixed NVFP4/FP8 Nemotron checkpoints."""

    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device: torch.device,
        *,
        prefixes: tuple[str, ...],
        quantization: Mapping_or_dict,
        progress=None,
    ):
        self.quantization = dict(quantization)
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)


Mapping_or_dict = Any


@weight_container(
    (
        "input_norm",
        "qkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "post_attention_norm",
        "gate_up",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
)
@dataclass(frozen=True)
class NemotronDecisionLayerWeights:
    """Device-resident weights for one Ministral-3 bidirectional encoder block.

    Uniform BF16 and online MXFP8 loads fuse ``(q_proj, k_proj, v_proj)`` into ``qkv`` and
    ``(gate_proj, up_proj)`` into ``gate_up``. Mixed-precision ModelOpt NVFP4/FP8 checkpoints
    fuse ``(gate_proj, up_proj)`` whenever both share NVFP4 calibration and otherwise retain
    individual ``TensorFP8Weight`` / ``NVFP4LinearWeight`` projections without requantization.
    """

    input_norm: torch.Tensor
    qkv: Any | None
    q_proj: Any | None
    k_proj: Any | None
    v_proj: Any | None
    o_proj: Any
    post_attention_norm: torch.Tensor
    gate_up: Any | None
    gate_proj: Any | None
    up_proj: Any | None
    down_proj: Any


@weight_container(("embed_tokens", "layers", "norm", "readout_weight"))
@dataclass(frozen=True)
class NemotronDecisionWeights:
    """Complete device-resident weights for Nemotron-3.5-Decision-8B ENCODE serving."""

    embed_tokens: torch.Tensor
    layers: tuple[NemotronDecisionLayerWeights, ...]
    norm: torch.Tensor
    readout_weight: torch.Tensor  # BF16 [score_dim, hidden_size]


def declare_nemotron_decision_weights(weights: NemotronDecisionWeights):
    """Declare semantic weight groups (`misc` and `layer-000`..`layer-033`) with zero external extents."""
    return declare_weights(
        weights,
        components=("embed_tokens", "norm", "readout_weight"),
        layers=("layers",),
    )


def _linear_shape(weight: Any) -> tuple[int, int]:
    if isinstance(weight, torch.Tensor):
        return (int(weight.shape[0]), int(weight.shape[1]))
    packed = weight.packed if isinstance(weight, TensorFP8Weight) else weight
    return (int(packed.out_features), int(packed.in_features))


def load_weights(
    snapshot: Path,
    cfg: NemotronDecisionConfig,
    device: torch.device,
    *,
    quantization: str = "checkpoint",
    progress=None,
) -> NemotronDecisionWeights:
    """Load Nemotron-3.5-Decision-8B weights in lossless BF16, ModelOpt NVFP4/FP8, or online MXFP8."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    if quantization == "mxfp8" and cfg.has_checkpoint_quantization:
        raise ValueError(
            "online --quantization mxfp8 requires an unquantized BF16 checkpoint; "
            "use --quantization checkpoint for pre-quantized NVFP4 checkpoints"
        )
    use_mxfp8 = quantization == "mxfp8"

    manifest = inspect_indexed_checkpoint(Path(snapshot))
    prefix = "model." if "model.embed_tokens.weight" in manifest.tensors else ""
    if f"{prefix}embed_tokens.weight" not in manifest.tensors:
        raise ValueError(f"checkpoint {snapshot} is missing {prefix}embed_tokens.weight")
    if "lm_head.weight" not in manifest.tensors:
        raise ValueError(f"checkpoint {snapshot} is missing lm_head.weight")

    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    qkv_dim = q_dim + 2 * kv_dim
    hidden = cfg.hidden_size
    inter = cfg.intermediate_size

    def _expect_bf16(tensor: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected BF16 tensor, got {tensor.dtype}")
        record_numeric_tensor(tensor)
        return tensor

    allowed_prefixes = (prefix, "lm_head.") if prefix else ("embed_tokens.", "layers.", "norm.", "lm_head.")
    with _NemotronDecisionWeightLoader(
        manifest,
        device,
        prefixes=allowed_prefixes,
        quantization=cfg.quantization,
        progress=progress,
    ) as loader:
        embed_tokens = _expect_bf16(
            loader.load_tensor(f"{prefix}embed_tokens.weight", temporary=False),
            (cfg.vocab_size, hidden),
            f"{prefix}embed_tokens.weight",
        )
        layers: list[NemotronDecisionLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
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

            if not cfg.has_checkpoint_quantization:
                q_w = _expect_bf16(loader.load_tensor(f"{lp}self_attn.q_proj.weight", temporary=True), (q_dim, hidden), f"{lp}self_attn.q_proj.weight")
                k_w = _expect_bf16(loader.load_tensor(f"{lp}self_attn.k_proj.weight", temporary=True), (kv_dim, hidden), f"{lp}self_attn.k_proj.weight")
                v_w = _expect_bf16(loader.load_tensor(f"{lp}self_attn.v_proj.weight", temporary=True), (kv_dim, hidden), f"{lp}self_attn.v_proj.weight")
                if use_mxfp8:
                    qkv_tmp = torch.cat((q_w, k_w, v_w), dim=0)
                    del q_w, k_w, v_w
                    qkv_weight = quantize_bf16_linear_as_mxfp8(qkv_tmp)
                    del qkv_tmp
                else:
                    qkv_weight = persistent_cat((q_w, k_w, v_w), dim=0)
                    del q_w, k_w, v_w
                    _expect_bf16(qkv_weight, (qkv_dim, hidden), f"{lp}self_attn.qkv")

                o_raw = _expect_bf16(loader.load_tensor(f"{lp}self_attn.o_proj.weight", temporary=use_mxfp8), (hidden, q_dim), f"{lp}self_attn.o_proj.weight")
                o_weight = quantize_bf16_linear_as_mxfp8(o_raw) if use_mxfp8 else o_raw
                del o_raw

                gate_w = _expect_bf16(loader.load_tensor(f"{lp}mlp.gate_proj.weight", temporary=True), (inter, hidden), f"{lp}mlp.gate_proj.weight")
                up_w = _expect_bf16(loader.load_tensor(f"{lp}mlp.up_proj.weight", temporary=True), (inter, hidden), f"{lp}mlp.up_proj.weight")
                if use_mxfp8:
                    gu_tmp = torch.cat((gate_w, up_w), dim=0)
                    del gate_w, up_w
                    gate_up_weight = quantize_bf16_linear_as_mxfp8(gu_tmp)
                    del gu_tmp
                else:
                    gate_up_weight = persistent_cat((gate_w, up_w), dim=0)
                    del gate_w, up_w
                    _expect_bf16(gate_up_weight, (2 * inter, hidden), f"{lp}mlp.gate_up")

                down_raw = _expect_bf16(loader.load_tensor(f"{lp}mlp.down_proj.weight", temporary=use_mxfp8), (hidden, inter), f"{lp}mlp.down_proj.weight")
                down_weight = quantize_bf16_linear_as_mxfp8(down_raw) if use_mxfp8 else down_raw
                del down_raw

                layers.append(
                    NemotronDecisionLayerWeights(
                        input_norm=input_norm,
                        qkv=qkv_weight,
                        q_proj=None,
                        k_proj=None,
                        v_proj=None,
                        o_proj=o_weight,
                        post_attention_norm=post_norm,
                        gate_up=gate_up_weight,
                        gate_proj=None,
                        up_proj=None,
                        down_proj=down_weight,
                    )
                )
            else:
                q_weight = loader.load_linear(f"{lp}self_attn.q_proj")
                k_weight = loader.load_linear(f"{lp}self_attn.k_proj")
                v_weight = loader.load_linear(f"{lp}self_attn.v_proj")
                o_weight = loader.load_linear(f"{lp}self_attn.o_proj")
                if _linear_shape(q_weight) != (q_dim, hidden):
                    raise ValueError(f"{lp}self_attn.q_proj shape mismatch: {_linear_shape(q_weight)}")
                if _linear_shape(k_weight) != (kv_dim, hidden) or _linear_shape(v_weight) != (kv_dim, hidden):
                    raise ValueError(f"{lp}self_attn.k/v_proj shape mismatch")
                if _linear_shape(o_weight) != (hidden, q_dim):
                    raise ValueError(f"{lp}self_attn.o_proj shape mismatch")

                gate_name = f"{lp}mlp.gate_proj"
                up_name = f"{lp}mlp.up_proj"
                can_fuse_nvfp4_gu = (
                    loader.linear_format(gate_name) == "nvfp4"
                    and loader.linear_format(up_name) == "nvfp4"
                    and loader._nvfp4_calibration(gate_name) == loader._nvfp4_calibration(up_name)
                )
                if can_fuse_nvfp4_gu:
                    gate_up_weight = loader.load_linear_group((gate_name, up_name))
                    if _linear_shape(gate_up_weight) != (2 * inter, hidden):
                        raise ValueError(f"{lp}mlp.gate_up shape mismatch")
                    gate_weight = None
                    up_weight = None
                else:
                    gate_up_weight = None
                    gate_weight = loader.load_linear(gate_name)
                    up_weight = loader.load_linear(up_name)
                    if _linear_shape(gate_weight) != (inter, hidden) or _linear_shape(up_weight) != (inter, hidden):
                        raise ValueError(f"{lp}mlp.gate/up_proj shape mismatch")

                down_weight = loader.load_linear(f"{lp}mlp.down_proj")
                if _linear_shape(down_weight) != (hidden, inter):
                    raise ValueError(f"{lp}mlp.down_proj shape mismatch")

                layers.append(
                    NemotronDecisionLayerWeights(
                        input_norm=input_norm,
                        qkv=None,
                        q_proj=q_weight,
                        k_proj=k_weight,
                        v_proj=v_weight,
                        o_proj=o_weight,
                        post_attention_norm=post_norm,
                        gate_up=gate_up_weight,
                        gate_proj=gate_weight,
                        up_proj=up_weight,
                        down_proj=down_weight,
                    )
                )

        final_norm = _expect_bf16(
            loader.load_tensor(f"{prefix}norm.weight", temporary=False),
            (hidden,),
            f"{prefix}norm.weight",
        )
        # Load lm_head.weight transiently and retain only the 256 decision-code rows in persistent VRAM.
        lm_head_full = _expect_bf16(
            loader.load_tensor("lm_head.weight", temporary=True),
            (cfg.vocab_size, hidden),
            "lm_head.weight",
        )
        code_indices = torch.tensor(cfg.label_token_ids, dtype=torch.int64, device=device)
        readout_rows = lm_head_full.index_select(0, code_indices)
        del lm_head_full, code_indices
        readout_weight = persistent_copy(readout_rows)
        del readout_rows
        _expect_bf16(readout_weight, (cfg.score_dim, hidden), "readout_weight")

    return NemotronDecisionWeights(
        embed_tokens=embed_tokens,
        layers=tuple(layers),
        norm=final_norm,
        readout_weight=readout_weight,
    )


def ministral_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Ministral3RMSNorm matching ``transformers.models.ministral3.modeling_ministral3.Ministral3RMSNorm``."""
    input_dtype = hidden_states.dtype
    fp32 = hidden_states.to(torch.float32)
    variance = fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = weight * (fp32 * torch.rsqrt(variance + eps)).to(input_dtype)
    if out is not None:
        out.copy_(normed)
        return out
    return normed


def compute_yarn_inv_freq(
    cfg: NemotronDecisionConfig,
    device: torch.device,
    *,
    persistent: bool = False,
) -> tuple[torch.Tensor, float]:
    """Compute canonical Transformers YaRN inverse frequencies and attention scaling factor."""
    dim = cfg.head_dim
    base = float(cfg.rope_theta)
    factor = float(cfg.yarn_factor)
    orig_max_pos = int(cfg.original_max_position_embeddings)
    beta_fast = float(cfg.beta_fast)
    beta_slow = float(cfg.beta_slow)

    def _get_mscale(scale: float, mscale: float = 1.0) -> float:
        if scale <= 1.0:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    if cfg.mscale and cfg.mscale_all_dim:
        attention_factor = float(_get_mscale(factor, cfg.mscale) / _get_mscale(factor, cfg.mscale_all_dim))
    else:
        attention_factor = float(_get_mscale(factor))

    def _find_correction_dim(num_rotations: float) -> float:
        return (dim * math.log(orig_max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))

    low = max(math.floor(_find_correction_dim(beta_fast)), 0)
    high = min(math.ceil(_find_correction_dim(beta_slow)), dim - 1)
    span = (high - low) if high != low else 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / span, 0.0, 1.0)
    inv_freq_extrap_factor = 1.0 - ramp

    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim))
    inv_freq_extrap = 1.0 / pos_freqs
    inv_freq_interp = 1.0 / (factor * pos_freqs)
    inv_freq = inv_freq_interp * (1.0 - inv_freq_extrap_factor) + inv_freq_extrap * inv_freq_extrap_factor

    if persistent and device.type == "cuda":
        inv_freq = persistent_copy(inv_freq)
        record_numeric_tensor(inv_freq)
    return inv_freq, attention_factor


def precompute_yarn_rope_and_llama4_scale(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    attention_scaling: float,
    llama4_beta: float,
    original_max_pos: int,
    tokens: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute YaRN (cos, sin) and BF16-rounded Ministral-3 query attention scale once per forward."""
    pos_f32 = positions[:tokens].clamp_min(0).to(torch.float32)
    freqs = pos_f32[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype)[:, None, :]
    sin = (emb.sin() * attention_scaling).to(dtype)[:, None, :]
    if llama4_beta != 0.0:
        scale = (1.0 + llama4_beta * torch.log(1.0 + torch.floor(pos_f32 / float(original_max_pos)))).to(dtype)
    else:
        scale = torch.ones((tokens,), dtype=dtype, device=positions.device)
    return cos, sin, scale[:, None, None]


def apply_ministral_rope_and_scale(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_scale: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    """Apply NeoX half-split YaRN RoPE to Q and K plus BF16-rounded Ministral-3 Llama-4 query scaling."""
    half = q_raw.shape[-1] // 2
    q_rot = (q_raw * cos + torch.cat((-q_raw[..., half:], q_raw[..., :half]), dim=-1) * sin) * query_scale
    k_rot = k_raw * cos + torch.cat((-k_raw[..., half:], k_raw[..., :half]), dim=-1) * sin
    q_out.copy_(q_rot)
    k_out.copy_(k_rot)
    v_out.copy_(v_raw)


def build_cu_seqlens(
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
    seq_cap: int,
    packed_cap: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Populate ``int32[batch_cap + 1]`` cumulative sequence lengths with zero host-device sync."""
    device = query_lengths.device
    row_ids = torch.arange(batch_cap, device=device, dtype=torch.int32)
    active = row_ids < live_rows.reshape(1).to(torch.int32)
    clean_lengths = torch.where(active, query_lengths[:batch_cap].to(torch.int32), 0).clamp(min=0, max=seq_cap)
    if out is None:
        out = torch.empty((batch_cap + 1,), dtype=torch.int32, device=device)
    out[0].zero_()
    torch.cumsum(clean_lengths, dim=0, dtype=torch.int32, out=out[1 : batch_cap + 1])
    out[1 : batch_cap + 1].clamp_(min=0, max=packed_cap)
    return out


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


def last_token_readout_scores(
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
    """Gather each sequence's trailing ``<SPECIAL_100>`` hidden state, apply RMSNorm, and project to FP32 option logits."""
    packed_cap = hidden_states.shape[0]
    active = _valid_encode_rows(cu_seqlens, query_lengths, live_rows, batch_cap=batch_cap)
    last_indices = (cu_seqlens[1 : batch_cap + 1] - 1).clamp(min=0, max=packed_cap - 1).to(torch.int64)
    gathered = hidden_states.index_select(0, last_indices)
    normed = ministral_rms_norm(gathered, norm_weight, eps)
    scores = F.linear(normed.to(torch.float32), readout_weight.to(torch.float32))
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
    """Shared BF16 activation and FP8 staging buffers reused across all 34 layers and all ENCODE buckets."""

    hidden: torch.Tensor
    normed: torch.Tensor
    work_slab: torch.Tensor
    quantized_staging: torch.Tensor
    qkv: torch.Tensor
    q_attn: torch.Tensor
    k_attn: torch.Tensor
    v_attn: torch.Tensor
    att_out: torch.Tensor
    o_out: torch.Tensor
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    mlp_out: torch.Tensor

    @classmethod
    def allocate(cls, cfg: NemotronDecisionConfig, max_packed_tokens: int, device: torch.device) -> EncodeScratch:
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        qkv_dim = q_dim + 2 * kv_dim
        attn_elems = max_packed_tokens * (qkv_dim + 2 * q_dim + 2 * kv_dim + cfg.hidden_size)
        mlp_elems = max_packed_tokens * (3 * cfg.intermediate_size + cfg.hidden_size)
        slab_elems = max(attn_elems, mlp_elems)
        work_slab = torch.zeros((slab_elems,), dtype=torch.bfloat16, device=device)

        has_tensor_fp8 = any(linear_format(cfg.quantization, name) == "tensor_fp8" for name in cfg.quantization)
        staging_elems = max_packed_tokens * max(cfg.hidden_size, q_dim, cfg.intermediate_size) if has_tensor_fp8 else 1
        quantized_staging = torch.zeros((staging_elems,), dtype=torch.uint8, device=device)

        def _carve(offset: int, shape: tuple[int, ...]) -> tuple[torch.Tensor, int]:
            n = 1
            for d in shape:
                n *= d
            return work_slab[offset : offset + n].view(shape), offset + n

        off = 0
        qkv, off = _carve(off, (max_packed_tokens, qkv_dim))
        q_attn, off = _carve(off, (max_packed_tokens, cfg.num_attention_heads, cfg.head_dim))
        k_attn, off = _carve(off, (max_packed_tokens, cfg.num_key_value_heads, cfg.head_dim))
        v_attn, off = _carve(off, (max_packed_tokens, cfg.num_key_value_heads, cfg.head_dim))
        att_out, off = _carve(off, (max_packed_tokens, cfg.num_attention_heads, cfg.head_dim))
        o_out, _ = _carve(off, (max_packed_tokens, cfg.hidden_size))

        off_mlp = 0
        gate_up, off_mlp = _carve(off_mlp, (max_packed_tokens, 2 * cfg.intermediate_size))
        intermediate, off_mlp = _carve(off_mlp, (max_packed_tokens, cfg.intermediate_size))
        mlp_out, _ = _carve(off_mlp, (max_packed_tokens, cfg.hidden_size))

        return cls(
            hidden=torch.zeros((max_packed_tokens, cfg.hidden_size), dtype=torch.bfloat16, device=device),
            normed=torch.zeros((max_packed_tokens, cfg.hidden_size), dtype=torch.bfloat16, device=device),
            work_slab=work_slab,
            quantized_staging=quantized_staging,
            qkv=qkv,
            q_attn=q_attn,
            k_attn=k_attn,
            v_attn=v_attn,
            att_out=att_out,
            o_out=o_out,
            gate_up=gate_up,
            intermediate=intermediate,
            mlp_out=mlp_out,
        )

    def all_tensors(self) -> list[torch.Tensor]:
        return [
            self.hidden,
            self.normed,
            self.work_slab,
            self.quantized_staging,
        ]


class PreparedNemotronDecisionModel:
    """Prepared b12x Nemotron-3.5-Decision-8B bidirectional ENCODE forward graph family."""

    def __init__(
        self,
        cfg: NemotronDecisionConfig,
        weights: NemotronDecisionWeights,
        io: EncodeIOBuffers,
        scratch: EncodeScratch,
        device: torch.device,
        *,
        buckets: tuple[tuple[int, int, int], ...],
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
        self.inv_freq, self.attention_scaling = compute_yarn_inv_freq(cfg, device, persistent=True)

        self.embeddings: dict[int, PreparedEmbedding] = {}
        self.shared_projections: dict[int, dict[str, Any]] = {}
        self.layer_projections: dict[int, list[dict[str, Any]]] = {}
        self.attentions: dict[tuple[int, int, int], PreparedVarlenAttention] = {}

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        inter = cfg.intermediate_size

        def _make_proj(src: torch.Tensor, weight: Any, dst: torch.Tensor, name: str):
            if isinstance(weight, TensorFP8Weight):
                return TensorFP8Projection(
                    src,
                    weight,
                    dst,
                    session=session,
                    name=name,
                    staging=scratch.quantized_staging,
                )
            return prepare_projection(
                src,
                weight,
                dst,
                session=session,
                name=name,
                workspace=workspace,
                activation_mode=activation_mode,
            )

        unique_packed = sorted({packed_cap for _, _, packed_cap in buckets}, reverse=True)
        for packed_cap in unique_packed:
            self.embeddings[packed_cap] = PreparedEmbedding(
                weights.embed_tokens,
                io.token_ids[:packed_cap],
                scratch.hidden[:packed_cap],
                session=session,
                name=f"nemotron_dec.embed.p{packed_cap}",
            )
            norm_m = scratch.normed[:packed_cap]
            qkv_m = scratch.qkv[:packed_cap]
            att_2d = scratch.att_out[:packed_cap].view(packed_cap, q_dim)
            o_m = scratch.o_out[:packed_cap]
            gu_m = scratch.gate_up[:packed_cap]
            inter_m = scratch.intermediate[:packed_cap]
            mlp_m = scratch.mlp_out[:packed_cap]

            if not cfg.has_checkpoint_quantization:
                layer0 = weights.layers[0]
                self.shared_projections[packed_cap] = {
                    "qkv": _make_proj(norm_m, layer0.qkv, qkv_m, f"nemotron_dec.p{packed_cap}.qkv"),
                    "o_proj": _make_proj(att_2d, layer0.o_proj, o_m, f"nemotron_dec.p{packed_cap}.o_proj"),
                    "gate_up": _make_proj(norm_m, layer0.gate_up, gu_m, f"nemotron_dec.p{packed_cap}.gate_up"),
                    "down": _make_proj(inter_m, layer0.down_proj, mlp_m, f"nemotron_dec.p{packed_cap}.down"),
                }
            else:
                q_dst = qkv_m[:, :q_dim].contiguous() if not qkv_m[:, :q_dim].is_contiguous() else qkv_m[:, :q_dim]
                # Use dedicated contiguous row-major slices of work_slab for separate Q/K/V and Gate/Up outputs.
                q_flat = scratch.q_attn[:packed_cap].view(packed_cap, q_dim)
                k_flat = scratch.k_attn[:packed_cap].view(packed_cap, kv_dim)
                v_flat = scratch.v_attn[:packed_cap].view(packed_cap, kv_dim)
                # For separate gate_proj / up_proj (e.g. TensorFP8 layers 0..2), write gate into qkv_m's unused
                # slab bytes or into two contiguous [packed_cap, inter] halves of gate_up!
                # Note: work_slab[:2 * packed_cap * inter] viewed as (2, packed_cap, inter) gives two contiguous
                # [packed_cap, inter] buffers `gate_contig` and `up_contig`!
                gu_flat = scratch.gate_up.view(-1)[: 2 * packed_cap * inter]
                gate_contig = gu_flat[: packed_cap * inter].view(packed_cap, inter)
                up_contig = gu_flat[packed_cap * inter : 2 * packed_cap * inter].view(packed_cap, inter)

                per_layer: list[dict[str, Any]] = []
                for idx, lw in enumerate(weights.layers):
                    ops: dict[str, Any] = {
                        "q_proj": _make_proj(norm_m, lw.q_proj, q_flat, f"nemotron_dec.p{packed_cap}.L{idx}.q_proj"),
                        "k_proj": _make_proj(norm_m, lw.k_proj, k_flat, f"nemotron_dec.p{packed_cap}.L{idx}.k_proj"),
                        "v_proj": _make_proj(norm_m, lw.v_proj, v_flat, f"nemotron_dec.p{packed_cap}.L{idx}.v_proj"),
                        "o_proj": _make_proj(att_2d, lw.o_proj, o_m, f"nemotron_dec.p{packed_cap}.L{idx}.o_proj"),
                        "down": _make_proj(inter_m, lw.down_proj, mlp_m, f"nemotron_dec.p{packed_cap}.L{idx}.down"),
                    }
                    if lw.gate_up is not None:
                        ops["gate_up"] = _make_proj(norm_m, lw.gate_up, gu_m, f"nemotron_dec.p{packed_cap}.L{idx}.gate_up")
                    else:
                        ops["gate_proj"] = _make_proj(norm_m, lw.gate_proj, gate_contig, f"nemotron_dec.p{packed_cap}.L{idx}.gate_proj")
                        ops["up_proj"] = _make_proj(norm_m, lw.up_proj, up_contig, f"nemotron_dec.p{packed_cap}.L{idx}.up_proj")
                        ops["gate_buf"] = gate_contig
                        ops["up_buf"] = up_contig
                    per_layer.append(ops)
                del q_dst
                self.layer_projections[packed_cap] = per_layer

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
                name=f"nemotron_dec.varlen.b{batch_cap}_t{seq_cap}_p{packed_cap}",
            )

    def forward_bucket(self, batch_cap: int, seq_cap: int, packed_cap: int) -> None:
        """Execute one complete 34-layer bidirectional Nemotron-3.5-Decision-8B forward inside CUDA graph capture."""
        cfg = self.cfg
        s = self.scratch
        io = self.io
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim

        cu_t = io.cu_seqlens[: batch_cap + 1]
        build_cu_seqlens(
            io.query_lengths,
            io.live_rows,
            batch_cap=batch_cap,
            seq_cap=seq_cap,
            packed_cap=packed_cap,
            out=cu_t,
        )

        hidden = s.hidden[:packed_cap]
        normed = s.normed[:packed_cap]
        qkv = s.qkv[:packed_cap]
        q_a = s.q_attn[:packed_cap]
        k_a = s.k_attn[:packed_cap]
        v_a = s.v_attn[:packed_cap]
        att_2d = s.att_out[:packed_cap].view(packed_cap, q_dim)
        o_out = s.o_out[:packed_cap]
        gate_up = s.gate_up[:packed_cap]
        inter = s.intermediate[:packed_cap]
        mlp_out = s.mlp_out[:packed_cap]
        pos = io.positions[:packed_cap]

        self.embeddings[packed_cap]()
        attn_op = self.attentions[(batch_cap, seq_cap, packed_cap)]
        cos, sin, query_scale = precompute_yarn_rope_and_llama4_scale(
            pos,
            self.inv_freq,
            attention_scaling=self.attention_scaling,
            llama4_beta=cfg.llama_4_scaling_beta,
            original_max_pos=cfg.original_max_position_embeddings,
            tokens=packed_cap,
            dtype=hidden.dtype,
        )

        if not cfg.has_checkpoint_quantization:
            projs = self.shared_projections[packed_cap]
            for layer in self.weights.layers:
                ministral_rms_norm(hidden, layer.input_norm, cfg.rms_norm_eps, out=normed)
                projs["qkv"](normed, output=qkv, weight=layer.qkv)
                q_raw = qkv[:, :q_dim].view(packed_cap, cfg.num_attention_heads, cfg.head_dim)
                k_raw = qkv[:, q_dim : q_dim + kv_dim].view(packed_cap, cfg.num_key_value_heads, cfg.head_dim)
                v_raw = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(packed_cap, cfg.num_key_value_heads, cfg.head_dim)
                apply_ministral_rope_and_scale(
                    q_raw,
                    k_raw,
                    v_raw,
                    cos=cos,
                    sin=sin,
                    query_scale=query_scale,
                    q_out=q_a,
                    k_out=k_a,
                    v_out=v_a,
                )
                attn_op()
                projs["o_proj"](att_2d, output=o_out, weight=layer.o_proj)
                hidden.add_(o_out)

                ministral_rms_norm(hidden, layer.post_attention_norm, cfg.rms_norm_eps, out=normed)
                projs["gate_up"](normed, output=gate_up, weight=layer.gate_up)
                gate, up = gate_up.split(cfg.intermediate_size, dim=-1)
                torch.mul(F.silu(gate), up, out=inter)
                projs["down"](inter, output=mlp_out, weight=layer.down_proj)
                hidden.add_(mlp_out)
        else:
            layer_ops = self.layer_projections[packed_cap]
            for layer, ops in zip(self.weights.layers, layer_ops, strict=True):
                ministral_rms_norm(hidden, layer.input_norm, cfg.rms_norm_eps, out=normed)
                ops["q_proj"](normed)
                ops["k_proj"](normed)
                ops["v_proj"](normed)
                apply_ministral_rope_and_scale(
                    q_a,
                    k_a,
                    v_a,
                    cos=cos,
                    sin=sin,
                    query_scale=query_scale,
                    q_out=q_a,
                    k_out=k_a,
                    v_out=v_a,
                )
                attn_op()
                ops["o_proj"](att_2d)
                hidden.add_(o_out)

                ministral_rms_norm(hidden, layer.post_attention_norm, cfg.rms_norm_eps, out=normed)
                if "gate_up" in ops:
                    ops["gate_up"](normed)
                    gate, up = gate_up.split(cfg.intermediate_size, dim=-1)
                else:
                    ops["gate_proj"](normed)
                    ops["up_proj"](normed)
                    gate, up = ops["gate_buf"], ops["up_buf"]
                torch.mul(F.silu(gate), up, out=inter)
                ops["down"](inter)
                hidden.add_(mlp_out)

        last_token_readout_scores(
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
