# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Weights, exact Qwen3-Embedding tensor primitives, and prepared SM120 ENCODE forward model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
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

from .config import QUANTIZATION_CHOICES, Qwen3EmbeddingConfig

COMPLETION_RECORD_WORDS = VECTOR_TOKENS_FIELD + 1  # 17 int64 words for completion_token_capacity == 1
STATUS_COMPLETED = 2


class _Qwen3EmbeddingWeightLoader(DirectWeightLoader):
    """DirectWeightLoader for plain BF16 Qwen3-Embedding safetensors checkpoints."""

    def __init__(self, manifest: IndexedCheckpoint, device: torch.device, *, prefixes: tuple[str, ...], progress=None):
        self.quantization: dict[str, Any] = {}
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)


@weight_container(("input_norm", "qkv", "q_norm", "k_norm", "o_proj", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class Qwen3EmbeddingLayerWeights:
    """Device-resident weights for one Qwen3-Embedding transformer block."""

    input_norm: torch.Tensor
    qkv: Any
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o_proj: Any
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(("embed_tokens", "layers", "norm"))
@dataclass(frozen=True)
class Qwen3EmbeddingWeights:
    """Complete device-resident weights for Qwen3-Embedding-4B."""

    embed_tokens: torch.Tensor
    layers: tuple[Qwen3EmbeddingLayerWeights, ...]
    norm: torch.Tensor


def declare_qwen3_embedding_weights(weights: Qwen3EmbeddingWeights):
    """Declare semantic weight groups (`misc` and `layer-000`..`layer-035`) with zero external extents."""
    return declare_weights(
        weights,
        components=("embed_tokens", "norm"),
        layers=("layers",),
    )


def _detect_weight_prefix(manifest: IndexedCheckpoint) -> str:
    if "embed_tokens.weight" in manifest.tensors:
        return ""
    if "model.embed_tokens.weight" in manifest.tensors:
        return "model."
    raise ValueError(
        f"checkpoint {manifest.snapshot} lacks embed_tokens.weight (and model.embed_tokens.weight)"
    )


def assemble_weights_from_reader(
    cfg: Qwen3EmbeddingConfig,
    read_tensor,
    *,
    prefix: str = "",
    quantization: str = "bf16",
    persistent: bool = True,
) -> Qwen3EmbeddingWeights:
    """Validate shapes/dtypes, fuse QKV and SwiGLU projections, and pack weights."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    use_mxfp8 = quantization == "mxfp8"
    cat_fn = persistent_cat if persistent else torch.cat

    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    qkv_dim = q_dim + 2 * kv_dim
    hidden = cfg.hidden_size
    inter = cfg.intermediate_size

    def _expect_shape(tensor: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected BF16 checkpoint weight, got {tensor.dtype}")
        record_numeric_tensor(tensor)
        return tensor

    def _pack_linear(tensor: torch.Tensor) -> Any:
        if use_mxfp8:
            return quantize_bf16_linear_as_mxfp8(tensor)
        record_numeric_tensor(tensor)
        return tensor

    embed_tokens = _expect_shape(
        read_tensor(f"{prefix}embed_tokens.weight", temporary=False),
        (cfg.vocab_size, hidden),
        f"{prefix}embed_tokens.weight",
    )
    layers: list[Qwen3EmbeddingLayerWeights] = []
    for idx in range(cfg.num_hidden_layers):
        lp = f"{prefix}layers.{idx}."
        input_norm = _expect_shape(
            read_tensor(f"{lp}input_layernorm.weight", temporary=False),
            (hidden,),
            f"{lp}input_layernorm.weight",
        )
        q_w = _expect_shape(
            read_tensor(f"{lp}self_attn.q_proj.weight", temporary=True),
            (q_dim, hidden),
            f"{lp}self_attn.q_proj.weight",
        )
        k_w = _expect_shape(
            read_tensor(f"{lp}self_attn.k_proj.weight", temporary=True),
            (kv_dim, hidden),
            f"{lp}self_attn.k_proj.weight",
        )
        v_w = _expect_shape(
            read_tensor(f"{lp}self_attn.v_proj.weight", temporary=True),
            (kv_dim, hidden),
            f"{lp}self_attn.v_proj.weight",
        )
        if use_mxfp8:
            qkv_tmp = torch.cat((q_w, k_w, v_w), dim=0)
            del q_w, k_w, v_w
            qkv_weight = quantize_bf16_linear_as_mxfp8(qkv_tmp)
            del qkv_tmp
        else:
            qkv_weight = cat_fn((q_w, k_w, v_w), dim=0)
            del q_w, k_w, v_w
            _expect_shape(qkv_weight, (qkv_dim, hidden), f"{lp}self_attn.qkv")

        q_norm = _expect_shape(
            read_tensor(f"{lp}self_attn.q_norm.weight", temporary=False),
            (cfg.head_dim,),
            f"{lp}self_attn.q_norm.weight",
        )
        k_norm = _expect_shape(
            read_tensor(f"{lp}self_attn.k_norm.weight", temporary=False),
            (cfg.head_dim,),
            f"{lp}self_attn.k_norm.weight",
        )
        o_raw = _expect_shape(
            read_tensor(f"{lp}self_attn.o_proj.weight", temporary=use_mxfp8),
            (hidden, q_dim),
            f"{lp}self_attn.o_proj.weight",
        )
        o_weight = _pack_linear(o_raw)
        del o_raw

        post_norm = _expect_shape(
            read_tensor(f"{lp}post_attention_layernorm.weight", temporary=False),
            (hidden,),
            f"{lp}post_attention_layernorm.weight",
        )

        gate_w = _expect_shape(
            read_tensor(f"{lp}mlp.gate_proj.weight", temporary=True),
            (inter, hidden),
            f"{lp}mlp.gate_proj.weight",
        )
        up_w = _expect_shape(
            read_tensor(f"{lp}mlp.up_proj.weight", temporary=True),
            (inter, hidden),
            f"{lp}mlp.up_proj.weight",
        )
        if use_mxfp8:
            gu_tmp = torch.cat((gate_w, up_w), dim=0)
            del gate_w, up_w
            gate_up_weight = quantize_bf16_linear_as_mxfp8(gu_tmp)
            del gu_tmp
        else:
            gate_up_weight = cat_fn((gate_w, up_w), dim=0)
            del gate_w, up_w
            _expect_shape(gate_up_weight, (2 * inter, hidden), f"{lp}mlp.gate_up")

        down_raw = _expect_shape(
            read_tensor(f"{lp}mlp.down_proj.weight", temporary=use_mxfp8),
            (hidden, inter),
            f"{lp}mlp.down_proj.weight",
        )
        down_weight = _pack_linear(down_raw)
        del down_raw

        layers.append(
            Qwen3EmbeddingLayerWeights(
                input_norm=input_norm,
                qkv=qkv_weight,
                q_norm=q_norm,
                k_norm=k_norm,
                o_proj=o_weight,
                post_attention_norm=post_norm,
                mlp=MLPWeights(gate_up=gate_up_weight, down=down_weight),
            )
        )
    final_norm = _expect_shape(
        read_tensor(f"{prefix}norm.weight", temporary=False),
        (hidden,),
        f"{prefix}norm.weight",
    )
    return Qwen3EmbeddingWeights(
        embed_tokens=embed_tokens,
        layers=tuple(layers),
        norm=final_norm,
    )


def load_weights(
    snapshot: Path,
    cfg: Qwen3EmbeddingConfig,
    device: torch.device,
    *,
    quantization: str = "bf16",
    progress=None,
) -> Qwen3EmbeddingWeights:
    """Load Qwen3-Embedding-4B weights into CoreStorage persistent memory in BF16 or blockscaled MXFP8."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    manifest = inspect_indexed_checkpoint(Path(snapshot))
    prefix = _detect_weight_prefix(manifest)
    allowed_prefixes = (prefix,) if prefix else ("embed_tokens.", "layers.", "norm.")

    with _Qwen3EmbeddingWeightLoader(manifest, device, prefixes=allowed_prefixes, progress=progress) as loader:
        return assemble_weights_from_reader(
            cfg,
            lambda name, *, temporary=False: loader.load_tensor(name, temporary=temporary),
            prefix=prefix,
            quantization=quantization,
            persistent=True,
        )


def qwen3_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Qwen3RMSNorm matching ``transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm``."""
    input_dtype = hidden_states.dtype
    fp32 = hidden_states.to(torch.float32)
    variance = fp32.pow(2).mean(dim=-1, keepdim=True)
    normed = (fp32 * torch.rsqrt(variance + eps)).to(input_dtype) * weight
    if out is not None:
        out.copy_(normed)
        return out
    return normed


def compute_inv_freq(
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    *,
    persistent: bool = False,
) -> torch.Tensor:
    """Compute canonical Qwen3 FP32 inverse rotary frequencies ``1 / theta^(2i / head_dim)``."""
    inv = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
    if persistent and device.type == "cuda":
        inv = persistent_copy(inv)
        record_numeric_tensor(inv)
    return inv


def precompute_rope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    tokens: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotary cosine and sine tables once per packed step across all 36 layers."""
    freqs = positions[:tokens].clamp_min(0).to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)[:, None, :]
    sin = emb.sin().to(dtype)[:, None, :]
    return cos, sin


def apply_qwen3_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split fused QKV, apply per-head Q/K RMSNorm, and rotate Q and K with NeoX half-split RoPE."""
    tokens = qkv.shape[0]
    q_width = num_q_heads * head_dim
    kv_width = num_kv_heads * head_dim

    q_raw = qkv[:, :q_width].view(tokens, num_q_heads, head_dim)
    k_raw = qkv[:, q_width : q_width + kv_width].view(tokens, num_kv_heads, head_dim)
    v_raw = qkv[:, q_width + kv_width : q_width + 2 * kv_width].view(tokens, num_kv_heads, head_dim)

    q_normed = qwen3_rms_norm(q_raw, q_norm_weight, eps)
    k_normed = qwen3_rms_norm(k_raw, k_norm_weight, eps)

    if cos_sin is None:
        cos, sin = precompute_rope_cos_sin(positions, inv_freq, tokens=tokens, dtype=qkv.dtype)
    else:
        cos, sin = cos_sin

    half = head_dim // 2
    q_rot = q_normed * cos + torch.cat((-q_normed[..., half:], q_normed[..., :half]), dim=-1) * sin
    k_rot = k_normed * cos + torch.cat((-k_normed[..., half:], k_normed[..., :half]), dim=-1) * sin

    if q_out is not None:
        q_out.copy_(q_rot)
    else:
        q_out = q_rot
    if k_out is not None:
        k_out.copy_(k_rot)
    else:
        k_out = k_rot
    if v_out is not None:
        v_out.copy_(v_raw)
    else:
        v_out = v_raw.contiguous()
    return q_out, k_out, v_out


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
    """Return ``bool[batch_cap]`` marking live rows with positive, unclipped packed segments."""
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


def last_token_pool_and_normalize(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch_cap: int,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract each packed sequence's last token, apply final Qwen3RMSNorm, and L2-normalize in FP32.

    Inactive, zero-length, or over-packed rows (``row >= live_rows``, ``query_lengths[row] <= 0``,
    or ``cu_seqlens[row + 1] - cu_seqlens[row] != query_lengths[row]``) are deterministically zeroed
    with zero host-device synchronization.
    """
    packed_cap = hidden_states.shape[0]
    active = _valid_encode_rows(cu_seqlens, query_lengths, live_rows, batch_cap=batch_cap)

    last_indices = (cu_seqlens[1 : batch_cap + 1] - 1).clamp(min=0, max=packed_cap - 1).to(torch.int64)
    gathered = hidden_states.index_select(0, last_indices)
    normed_hidden = qwen3_rms_norm(gathered, norm_weight, eps)
    unit = F.normalize(normed_hidden.to(torch.float32), p=2.0, dim=-1, eps=1e-12)
    masked = torch.where(active[:, None], unit, 0.0)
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
    """Write two-frame Helios CompletionRecords into ``completion_records[frame_index]`` without host sync.

    Valid active rows ``0 <= slot < min(live_rows, batch_cap)`` with positive unclipped segments record
    ``status = 2`` (completed), ``token_id = -1``, ``emitted_count = 0``, ``model_reserved = -1``,
    ``verification_width = 1``, and ``tokens[0] = -1``, satisfying ``CompletionRecord::validate_vector()``
    and ``EncodeWorker::poll_completion()``. Out-of-bucket, inactive, zero-length, or over-packed clipped
    rows record canonical ABI6 idle sentinels (``status = 0``, ``token_id = -1``, ``model_reserved = -1``,
    ``tokens[0] = -1``) so stale or cross-request records never publish as completed.
    """
    if (
        completion_records.ndim != 3
        or completion_records.shape[0] != COMPLETION_FRAMES
        or completion_records.shape[2] != COMPLETION_RECORD_WORDS
        or completion_records.dtype != torch.int64
    ):
        raise ValueError(
            f"completion_records must have shape (2, request_slots, {COMPLETION_RECORD_WORDS}) and dtype int64"
        )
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
    neg_one = torch.full_like(gen, -1)
    status = torch.where(active, STATUS_COMPLETED, 0)
    ver_width = torch.where(active, 1, 0)

    frame_words = torch.stack(
        (
            gen,        # 0: generation
            seq,        # 1: submission_sequence
            consumed,   # 2: consumed_tokens
            zeros,      # 3: generated_tokens
            neg_one,    # 4: token_id (-1 when emitted_count == 0)
            status,     # 5: status (2 = completed, 0 = inactive)
            zeros,      # 6: error_code
            zeros,      # 7: reserved
            zeros,      # 8: emitted_count
            zeros,      # 9: offered_drafts
            zeros,      # 10: accepted_drafts
            zeros,      # 11: copy_offered_mask
            neg_one,    # 12: model_reserved (-1)
            zeros,      # 13: draft_cache_consumed
            zeros,      # 14: vector padding word
            ver_width,  # 15: verification_width (1 when status != 0)
            neg_one,    # 16: tokens[0] (-1 when unemitted)
        ),
        dim=-1,
    )
    frame_sel = frame_index.reshape(1).clamp(min=0, max=COMPLETION_FRAMES - 1).to(torch.int64)
    completion_records.index_copy_(0, frame_sel, frame_words.unsqueeze(0))
    return completion_records


def causal_varlen_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    batch_cap: int,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated packed varlen causal GQA reference with zero cross-segment attention.

    Intended strictly for CPU unit and numerical-parity testing where SM120 ``b12x.attention.varlen``
    is unavailable. Each segment ``[cu_seqlens[b], cu_seqlens[b + 1])`` attends causally only to
    tokens within the same segment ``b``; tokens outside ``[0, cu_seqlens[batch_cap])`` are zeroed.
    """
    total_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    groups = num_q_heads // num_kv_heads
    scale = (head_dim ** -0.5) if softmax_scale is None else float(softmax_scale)

    idx = torch.arange(total_tokens, device=q.device, dtype=torch.int32)
    # Assign each packed token to its segment id in [0, batch_cap), or -1 if outside all segments.
    starts = cu_seqlens[:batch_cap, None]
    ends = cu_seqlens[1 : batch_cap + 1, None]
    in_seg = (idx[None, :] >= starts) & (idx[None, :] < ends)
    valid_tok = in_seg.any(dim=0)
    seg_id = torch.where(valid_tok, in_seg.to(torch.int32).argmax(dim=0), -1)

    same_seg = (seg_id[:, None] == seg_id[None, :]) & valid_tok[:, None] & valid_tok[None, :]
    causal_allow = same_seg & (idx[:, None] >= idx[None, :])

    q_f = q.permute(1, 0, 2).to(torch.float32)  # [Hq, T, D]
    k_f = k.repeat_interleave(groups, dim=1).permute(1, 0, 2).to(torch.float32)
    v_f = v.repeat_interleave(groups, dim=1).permute(1, 0, 2).to(torch.float32)

    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale  # [Hq, T, T]
    scores = scores.masked_fill(~causal_allow[None, :, :], float("-inf"))
    # Prevent NaN softmax on unused trailing packed rows where an entire row is masked out.
    safe_scores = torch.where(valid_tok[None, :, None], scores, 0.0)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(causal_allow[None, :, :], probs, 0.0)
    attended = torch.matmul(probs, v_f).permute(1, 0, 2).to(q.dtype)
    return torch.where(valid_tok[:, None, None], attended, torch.zeros_like(attended))


def eager_encode_step(
    cfg: Qwen3EmbeddingConfig,
    weights: Qwen3EmbeddingWeights,
    *,
    token_ids: torch.Tensor,
    positions: torch.Tensor,
    query_lengths: torch.Tensor,
    live_rows: torch.Tensor,
    row_generations: torch.Tensor,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    completion_records: torch.Tensor,
    batch_cap: int,
    seq_cap: int,
    packed_cap: int,
    inv_freq: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one complete packed varlen Qwen3-Embedding step using pure PyTorch reference operators.

    Exercises the exact device-tensor indexing, ``cu_seqlens`` construction, per-head Q/K RMSNorm,
    NeoX half-split RoPE, causal varlen GQA, SwiGLU MLP, last-token pooling, FP32 L2 normalization,
    and two-frame ``CompletionRecord`` publication on CPU or GPU.
    """
    device = token_ids.device
    if inv_freq is None:
        inv_freq = compute_inv_freq(cfg.head_dim, cfg.rope_theta, device, persistent=False)

    cu_seqlens = build_cu_seqlens(
        query_lengths,
        live_rows,
        batch_cap=batch_cap,
        seq_cap=seq_cap,
        packed_cap=packed_cap,
    )
    safe_ids = token_ids[:packed_cap].clamp(min=0, max=cfg.vocab_size - 1).to(torch.int64)
    hidden = F.embedding(safe_ids, weights.embed_tokens)

    for layer in weights.layers:
        normed = qwen3_rms_norm(hidden, layer.input_norm, cfg.rms_norm_eps)
        qkv = F.linear(normed, layer.qkv)
        q_rot, k_rot, v_val = apply_qwen3_qk_norm_rope(
            qkv,
            positions[:packed_cap],
            layer.q_norm,
            layer.k_norm,
            inv_freq,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            eps=cfg.rms_norm_eps,
        )
        attn_out = causal_varlen_gqa_reference(
            q_rot,
            k_rot,
            v_val,
            cu_seqlens,
            batch_cap=batch_cap,
        ).reshape(packed_cap, cfg.num_attention_heads * cfg.head_dim)
        hidden = hidden + F.linear(attn_out, layer.o_proj)

        post_normed = qwen3_rms_norm(hidden, layer.post_attention_norm, cfg.rms_norm_eps)
        gate_up = F.linear(post_normed, layer.mlp.gate_up)
        gate, up = gate_up.split(cfg.intermediate_size, dim=-1)
        mlp_act = F.silu(gate) * up
        hidden = hidden + F.linear(mlp_act, layer.mlp.down)

    embeddings = last_token_pool_and_normalize(
        hidden,
        weights.norm,
        cu_seqlens,
        query_lengths,
        live_rows,
        batch_cap=batch_cap,
        eps=cfg.rms_norm_eps,
        out=output,
    )
    publish_encode_completion(
        frame_index,
        submission_sequence,
        live_rows,
        row_generations,
        query_lengths,
        completion_records,
        cu_seqlens,
        batch_cap=batch_cap,
    )
    return embeddings, cu_seqlens


@dataclass(frozen=True)
class EncodeIOBuffers:
    """Registered Helios host-upload, frame-telemetry, and EMBEDDING_F32 readback buffers."""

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
            buffers[f"embeddings_b{batch_cap}"] = tensor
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
    """Shared BF16 activation buffers reused across all 36 layers and all ENCODE buckets.

    Attention intermediates (`qkv`, `q_attn`, `k_attn`, `v_attn`, `att_out`, `o_out`) and MLP
    intermediates (`gate_up`, `intermediate`, `mlp_out`) have strictly disjoint lifetimes around
    residual additions into `hidden`, so both sub-blocks alias non-overlapping contiguous row-major
    sub-buffers inside one shared `work_slab` allocation.
    """

    hidden: torch.Tensor
    normed: torch.Tensor
    work_slab: torch.Tensor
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
    def allocate(cls, cfg: Qwen3EmbeddingConfig, max_packed_tokens: int, device: torch.device) -> EncodeScratch:
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        qkv_dim = q_dim + 2 * kv_dim
        attn_elems = max_packed_tokens * (qkv_dim + 2 * q_dim + 2 * kv_dim + cfg.hidden_size)
        mlp_elems = max_packed_tokens * (3 * cfg.intermediate_size + cfg.hidden_size)
        slab_elems = max(attn_elems, mlp_elems)
        work_slab = torch.zeros((slab_elems,), dtype=torch.bfloat16, device=device)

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
        ]


class PreparedQwen3EmbeddingModel:
    """Prepared b12x Qwen3-Embedding-4B forward graph family for stateless Helios ENCODE serving."""

    def __init__(
        self,
        cfg: Qwen3EmbeddingConfig,
        weights: Qwen3EmbeddingWeights,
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
        self.inv_freq = compute_inv_freq(cfg.head_dim, cfg.rope_theta, device, persistent=True)

        self.embeddings: dict[int, PreparedEmbedding] = {}
        self.projections: dict[int, dict[str, Any]] = {}
        self.attentions: dict[tuple[int, int, int], PreparedVarlenAttention] = {}

        layer0 = weights.layers[0]
        q_dim = cfg.num_attention_heads * cfg.head_dim

        # Declare largest-to-smallest so shared scratch sizing sees maximum demands first.
        unique_packed = sorted({packed_cap for _, _, packed_cap in buckets}, reverse=True)
        for packed_cap in unique_packed:
            self.embeddings[packed_cap] = PreparedEmbedding(
                weights.embed_tokens,
                io.token_ids[:packed_cap],
                scratch.hidden[:packed_cap],
                session=session,
                name=f"qwen3_emb.embed.p{packed_cap}",
            )
            norm_m = scratch.normed[:packed_cap]
            qkv_m = scratch.qkv[:packed_cap]
            att_2d = scratch.att_out[:packed_cap].view(packed_cap, q_dim)
            o_m = scratch.o_out[:packed_cap]
            gu_m = scratch.gate_up[:packed_cap]
            inter_m = scratch.intermediate[:packed_cap]
            mlp_m = scratch.mlp_out[:packed_cap]

            self.projections[packed_cap] = {
                "qkv": prepare_projection(
                    norm_m,
                    layer0.qkv,
                    qkv_m,
                    session=session,
                    name=f"qwen3_emb.p{packed_cap}.qkv",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
                "o_proj": prepare_projection(
                    att_2d,
                    layer0.o_proj,
                    o_m,
                    session=session,
                    name=f"qwen3_emb.p{packed_cap}.o_proj",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
                "gate_up": prepare_projection(
                    norm_m,
                    layer0.mlp.gate_up,
                    gu_m,
                    session=session,
                    name=f"qwen3_emb.p{packed_cap}.gate_up",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
                "down": prepare_projection(
                    inter_m,
                    layer0.mlp.down,
                    mlp_m,
                    session=session,
                    name=f"qwen3_emb.p{packed_cap}.down",
                    workspace=workspace,
                    activation_mode=activation_mode,
                ),
            }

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
                causal=True,
                session=session,
                workspace=workspace,
                name=f"qwen3_emb.varlen.b{batch_cap}_t{seq_cap}_p{packed_cap}",
            )

    def forward_bucket(self, batch_cap: int, seq_cap: int, packed_cap: int) -> None:
        """Execute one complete 36-layer Qwen3-Embedding-4B forward inside a CUDA graph capture."""
        cfg = self.cfg
        s = self.scratch
        io = self.io
        q_dim = cfg.num_attention_heads * cfg.head_dim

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
        projs = self.projections[packed_cap]
        attn_op = self.attentions[(batch_cap, seq_cap, packed_cap)]
        cos_sin = precompute_rope_cos_sin(pos, self.inv_freq, tokens=packed_cap, dtype=hidden.dtype)

        for layer in self.weights.layers:
            qwen3_rms_norm(hidden, layer.input_norm, cfg.rms_norm_eps, out=normed)
            projs["qkv"](normed, output=qkv, weight=layer.qkv)
            apply_qwen3_qk_norm_rope(
                qkv,
                pos,
                layer.q_norm,
                layer.k_norm,
                self.inv_freq,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                eps=cfg.rms_norm_eps,
                cos_sin=cos_sin,
                q_out=q_a,
                k_out=k_a,
                v_out=v_a,
            )
            attn_op()
            projs["o_proj"](att_2d, output=o_out, weight=layer.o_proj)
            hidden.add_(o_out)

            qwen3_rms_norm(hidden, layer.post_attention_norm, cfg.rms_norm_eps, out=normed)
            projs["gate_up"](normed, output=gate_up, weight=layer.mlp.gate_up)
            gate, up = gate_up.split(cfg.intermediate_size, dim=-1)
            torch.mul(F.silu(gate), up, out=inter)
            projs["down"](inter, output=mlp_out, weight=layer.mlp.down)
            hidden.add_(mlp_out)

        last_token_pool_and_normalize(
            hidden,
            self.weights.norm,
            cu_t,
            io.query_lengths,
            io.live_rows,
            batch_cap=batch_cap,
            eps=cfg.rms_norm_eps,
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
