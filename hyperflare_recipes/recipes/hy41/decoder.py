# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash decoder attention wired onto ``b12x.attention.dense_mla``.

One decoder layer's gated MLA, in the absorbed latent form ``dense_mla`` takes:

* query: ``q_a_proj`` -> ``q_a_layernorm`` -> ``q_b_proj`` split into 192-dim
  noPE and 64-dim interleaved-RoPE halves; the noPE half is absorbed through
  the ``kv_b_proj[:192]`` per-head key slice into the 512-dim latent basis and
  the RoPE half is appended, giving a 576-wide BF16 query;
* cache: each record is the FP16 ``[kv_a_layernorm(kv_pass) (512), k_rope (64)]``
  latent widened to BF16 (1152 bytes per record);
* attention: ``PreparedDenseMLA`` over BF16 records with the learned per-head
  FP32 sink (``attention_sink_bias``), ``window_size=512`` on sliding layers,
  and a ``page_size=1`` selected-slot page table on sparse layers fed from the
  indexer's 2048 recalled token slots;
* output: expand the 512-dim latent attention result through the
  ``kv_b_proj[192:]`` value half to 256-dim values, apply
  ``attn * sigmoid(linear_gate(x))`` elementwise, then ``o_proj``.

The pure-torch helpers (``decode_attention_query``, ``attend_latent`` with
``backend="reference"``) are the CPU oracle; ``PreparedHy41LayerAttention`` is
the captured serving composition.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from b12x.attention import dense_mla

from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from hyperflare_recipes.components.rotary import PreparedRotaryAngles
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tuning import register_finalizer

from .byte_levers import (
    dequantize_mxfp8_weight,
    is_packed_mxfp8_weight,
    split_mxfp8_kv_b,
)
from .config import PAGE_TOKENS, ROPE_SECTIONS, ROPE_THETA_SLIDING, ROPE_THETA_SPARSE, SPARSE_LAYER_IDS
from .reference import interleaved_rope, rope_theta, rms_norm, text_rope

__all__ = [
    "KV_LORA_RANK",
    "QK_NOPE_DIM",
    "QK_ROPE_DIM",
    "RECORD_WIDTH",
    "SM_SCALE",
    "VALUE_DIM",
    "Hy41AttentionWeights",
    "PreparedHy41LayerAttention",
    "absorbed_query",
    "attention_caps",
    "attend_latent",
    "decode_attention_query",
    "expand_values",
    "layer_attention_reference",
    "rope_axes_for",
    "rotary_embeddings",
    "selected_slot_page_table",
]

KV_LORA_RANK = 512
QK_NOPE_DIM = 192
QK_ROPE_DIM = 64
VALUE_DIM = 256
RECORD_WIDTH = KV_LORA_RANK + QK_ROPE_DIM  # 576 BF16 elements = 1152-byte fp16 record widened
SM_SCALE = 256 ** -0.5  # qk_head_dim 256
SLIDING_WINDOW = 512


def _kv_b_slices(kv_b_proj, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``kv_b_proj`` [H*(192+256), 512] into key [H,192,512] and value [H,256,512].

    A packed MXFP8 ``kv_b_proj`` is dequantized to BF16 first so reference
    paths stay pure-torch; the serving projection uses the packed halves
    directly through :func:`split_mxfp8_kv_b`.
    """
    if is_packed_mxfp8_weight(kv_b_proj):
        kv_b_proj = dequantize_mxfp8_weight(kv_b_proj, dtype=torch.bfloat16)
    expected = heads * (QK_NOPE_DIM + VALUE_DIM)
    if tuple(kv_b_proj.shape) != (expected, KV_LORA_RANK):
        raise ValueError(f"kv_b_proj must be [{expected}, {KV_LORA_RANK}] for {heads} heads, got {tuple(kv_b_proj.shape)}")
    parts = kv_b_proj.view(heads, QK_NOPE_DIM + VALUE_DIM, KV_LORA_RANK)
    return parts[:, :QK_NOPE_DIM], parts[:, QK_NOPE_DIM:]


@weight_container((
    "q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm",
    "kv_b_proj", "linear_gate", "o_proj", "sink",
))
@dataclass(frozen=True)
class Hy41AttentionWeights:
    """One decoder layer's attention weights, in serving matmul conventions.

    ``linear_gate`` and ``o_proj`` follow the checkpoint's EXL3 ``(out, in)``
    global shape. ``kv_b_proj`` is kept as the checkpoint FP16 tensor and is
    widened to BF16 by :meth:`bf16_kv_b_proj` for the ``dense_mla`` operand and
    batched absorb/expand projections.
    """

    heads: int
    q_a_proj: torch.Tensor  # [1024, 3072]
    q_a_layernorm: torch.Tensor  # [1024]
    q_b_proj: torch.Tensor  # [H*256, 1024]
    kv_a_proj_with_mqa: torch.Tensor  # [576, 3072]
    kv_a_layernorm: torch.Tensor  # [512]
    # None on the serving BF16 bundle: the graphs read the split key_half /
    # value_half tensors, so the unfused checkpoint matrix is dropped instead
    # of being retained and declared twice.
    kv_b_proj: torch.Tensor | object | None  # BF16 tensor [H*448, 512] or packed MXFP8 weight
    linear_gate: torch.Tensor  # [H*256, 3072]
    o_proj: torch.Tensor  # [3072, H*256]
    sink: torch.Tensor  # FP32 [H]

    def __post_init__(self):
        if self.heads not in (32, 64):
            raise ValueError(f"Hy4.1 attention heads must be 32 or 64, got {self.heads}")
        if self.sink.dtype != torch.float32 or tuple(self.sink.shape) != (self.heads,):
            raise ValueError(f"sink must be float32 [{self.heads}], got {self.sink.dtype} {tuple(self.sink.shape)}")
        def wshape(w):
            if isinstance(w, torch.Tensor):
                return tuple(int(d) for d in w.shape)
            return (int(w.out_features), int(w.in_features))
        hidden = wshape(self.o_proj)[0]
        expected = {
            "q_a_proj": (1024, hidden),
            "q_b_proj": (self.heads * 256, 1024),
            "kv_a_proj_with_mqa": (RECORD_WIDTH, hidden),
            "kv_b_proj": (self.heads * (QK_NOPE_DIM + VALUE_DIM), KV_LORA_RANK),
            "linear_gate": (self.heads * VALUE_DIM, hidden),
            "o_proj": (hidden, self.heads * VALUE_DIM),
        }
        for name, shape in expected.items():
            weight = getattr(self, name)
            if name == "kv_b_proj" and weight is None:
                continue  # dropped from the serving BF16 bundle after the half split
            actual = wshape(weight)
            if actual != shape:
                raise ValueError(f"Hy4.1 {name} must have shape {shape}, got {actual}")

    @classmethod
    def from_checkpoint(cls, layer_state: dict[str, torch.Tensor], heads: int,
                        prefix: str = "") -> "Hy41AttentionWeights":
        """Build from checkpoint-named attention tensors (with optional ``prefix``)."""
        return cls(
            heads=heads,
            q_a_proj=layer_state[prefix + "q_a_proj"],
            q_a_layernorm=layer_state[prefix + "q_a_layernorm.weight"],
            q_b_proj=layer_state[prefix + "q_b_proj"],
            kv_a_proj_with_mqa=layer_state[prefix + "kv_a_proj_with_mqa"],
            kv_a_layernorm=layer_state[prefix + "kv_a_layernorm.weight"],
            kv_b_proj=layer_state[prefix + "kv_b_proj.weight"],
            linear_gate=layer_state[prefix + "linear_gate"],
            o_proj=layer_state[prefix + "o_proj"],
            sink=layer_state[prefix + "learnable_sink_param"].float(),
        )

    def bf16_kv_b_proj(self, device=None, dtype=torch.bfloat16) -> torch.Tensor:
        """Widen the FP16 checkpoint ``kv_b_proj`` to the BF16 dense-MLA operand dtype.

        When ``kv_b_proj`` is a packed MXFP8 weight (the opt-in
        ``--swa-kv-quantization mxfp8`` lever), dequantize it to BF16 for the
        pure-torch reference paths. The serving BF16 bundle drops
        ``kv_b_proj`` after splitting it into ``key_half``/``value_half``, so
        only reference bundles retain it.
        """
        if self.kv_b_proj is None:
            raise ValueError("kv_b_proj was dropped from this bundle after the key/value half split")
        if is_packed_mxfp8_weight(self.kv_b_proj):
            return dequantize_mxfp8_weight(self.kv_b_proj, dtype=dtype, device=device).contiguous()
        return self.kv_b_proj.to(device=device if device is not None else self.kv_b_proj.device, dtype=dtype).contiguous()


def decode_attention_query(hidden: torch.Tensor, positions: torch.Tensor, weights: Hy41AttentionWeights,
                           *, eps: float = 1e-5, theta: float | None = None,
                           kv_b_proj: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Project ``hidden`` [rows, hidden] to absorbed query, latent record and gate states."""
    rows = int(hidden.shape[0])
    if theta is None:
        theta = ROPE_THETA_SPARSE if weights.heads == 32 else ROPE_THETA_SLIDING
    q_norm = rms_norm((hidden @ weights.q_a_proj.t()).to(torch.bfloat16), weights.q_a_layernorm.to(torch.bfloat16), eps)
    q = (q_norm @ weights.q_b_proj.t().to(q_norm.dtype)).view(rows, weights.heads, 256)
    q_nope, q_rope = q[..., :QK_NOPE_DIM], q[..., QK_NOPE_DIM:]
    kv = hidden @ weights.kv_a_proj_with_mqa.t().to(hidden.dtype)
    kv_pass, k_rope = kv[..., :KV_LORA_RANK], kv[..., KV_LORA_RANK:]
    latent = rms_norm(kv_pass, weights.kv_a_layernorm.to(kv_pass.dtype), eps)  # [rows, 512] bf16
    cos, sin = text_rope(positions, QK_ROPE_DIM, theta)
    q_rope_rot = interleaved_rope(q_rope, cos[:, None, :], sin[:, None, :]).to(q.dtype)
    k_rope_rot = interleaved_rope(k_rope, cos, sin).to(kv.dtype)
    kb = weights.bf16_kv_b_proj(device=hidden.device) if kv_b_proj is None else kv_b_proj
    q_abs = absorbed_query(q_nope, kb)  # [rows, H, 512] bf16
    record = torch.cat((latent, k_rope_rot), dim=-1).contiguous()  # [rows, 576] bf16
    gate = (hidden @ weights.linear_gate.t().to(hidden.dtype)).view(rows, weights.heads, VALUE_DIM)
    return {"q_abs": q_abs, "q_rope": q_rope_rot, "record": record, "gate": gate}


def absorbed_query(q_nope: torch.Tensor, kv_b_proj_bf16: torch.Tensor) -> torch.Tensor:
    """Absorb ``[rows, H, 192]`` noPE queries through the ``kv_b_proj[:192]`` key half -> [rows, H, 512]."""
    heads = int(q_nope.shape[1])
    key, _ = _kv_b_slices(kv_b_proj_bf16, heads)
    # key[h] is [192, 512]; row @ key matches ``compress eqns (rhd,hdk->rhk)``.
    return torch.einsum("rhd,hdk->rhk", q_nope.float(), key.float()).to(kv_b_proj_bf16.dtype)


def expand_values(latent_out: torch.Tensor, kv_b_proj_bf16: torch.Tensor) -> torch.Tensor:
    """Expand ``[rows, H, 512]`` latent accumulation through the ``kv_b_proj[192:]`` value half -> [rows, H, 256]."""
    heads = int(latent_out.shape[1])
    _, value = _kv_b_slices(kv_b_proj_bf16, heads)
    return torch.einsum("rhk,hvk->rhv", latent_out.float(), value.float()).to(kv_b_proj_bf16.dtype)


def selected_slot_page_table(selected: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the ``page_size=1`` selected-slot page table for sparse layers.

    ``selected`` is the indexer's int64 ``[rows, topk]`` token-rank selection
    (``-1`` padding). Each selected token is one physical record page, so the
    returned ``page_table`` is int32 ``[rows, topk]`` with ``-1`` padding and
    ``lengths`` is the per-row count of valid slots (clamped to nonnegative).
    """
    if selected.ndim != 2:
        raise ValueError("selected indices must be rank-2 [rows, topk]")
    pages = selected.to(torch.int32).clamp_min(-1)
    if lengths is None:
        lengths = (pages >= 0).sum(dim=-1).to(torch.int32)
    elif tuple(lengths.shape) != (int(selected.shape[0]),):
        raise ValueError("lengths must be [rows]")
    return pages.contiguous(), lengths.to(torch.int32).contiguous()


def attention_caps(layer: int, *, mode: str, max_total_q: int, max_batch: int, max_cache_tokens: int,
                   max_page_table_width: int, num_cache_pages: int, device, attention_sink: bool = True,
                   page_size: int | None = None, window_size: int | None = None) -> dense_mla.Caps:
    """``dense_mla.Caps`` for one Hy4.1 attention layer (576/512 BF16 record, sink, window)."""
    heads = 32 if layer in SPARSE_LAYER_IDS else 64
    sparse = layer in SPARSE_LAYER_IDS
    if page_size is None:
        page_size = 1 if sparse else PAGE_TOKENS
    if window_size is None and not sparse:
        window_size = SLIDING_WINDOW
    return dense_mla.Caps(
        device=device, mode=mode, kv_dtype=torch.bfloat16, q_dtype=torch.bfloat16,
        num_q_heads=heads, page_size=page_size, max_total_q=max_total_q, max_batch=max_batch,
        max_cache_tokens=max_cache_tokens, max_page_table_width=max_page_table_width,
        num_cache_pages=num_cache_pages, head_dim=RECORD_WIDTH, v_head_dim=KV_LORA_RANK,
        physical_record_width=RECORD_WIDTH, window_size=window_size, causal=True,
        attention_sink=attention_sink, partial_dtype=torch.float32,
    )


def attend_latent(q_abs: torch.Tensor, q_rope: torch.Tensor, cache: torch.Tensor, page_table: torch.Tensor,
                  cache_seqlens: torch.Tensor, cu_seqlens_q: torch.Tensor, *, sink: torch.Tensor | None,
                  sm_scale: float = SM_SCALE, window_size: int | None = None, causal: bool = True,
                  backend: str = "reference", prepared: PreparedDenseMLA | None = None,
                  output: torch.Tensor | None = None) -> torch.Tensor:
    """Run the latent-space attention and return ``[rows, H, 512]``.

    ``backend="reference"`` calls the pure-torch ``dense_mla.reference`` (CPU/GPU);
    ``backend="prepared"`` runs a caller-bound :class:`PreparedDenseMLA`.
    ``cache`` is the BF16 ``[pages, page_size, 576]`` record view (the widened
    FP16 latent + RoPE record).
    """
    q = torch.cat((q_abs.to(cache.dtype), q_rope.to(cache.dtype)), dim=-1).contiguous()
    if backend == "reference":
        result, _ = dense_mla.reference(
            q, cache, page_table, cache_seqlens, cu_seqlens_q, sm_scale=float(sm_scale),
            window_size=window_size, causal=causal,
            attention_sink_bias=sink.float() if sink is not None else None,
        )
        return result
    if backend == "prepared":
        if prepared is None:
            raise ValueError("prepared backend requires a bound PreparedDenseMLA")
        return prepared(q, output, page_table=page_table, lengths=cache_seqlens, starts=cu_seqlens_q)
    raise ValueError(f"unknown dense_mla backend {backend!r}")


def layer_attention_reference(hidden: torch.Tensor, positions: torch.Tensor, weights: Hy41AttentionWeights,
                              cache: torch.Tensor, page_table: torch.Tensor, cache_seqlens: torch.Tensor,
                              cu_seqlens_q: torch.Tensor, *, layer: int, sink: bool = True,
                              window_size: int | None = None, backend: str = "reference",
                              prepared: PreparedDenseMLA | None = None, o_proj_weight: torch.Tensor | None = None,
                              eps: float = 1e-5, kv_b_proj: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Single-layer Hy4.1 attention: projections -> latent attention -> value expand -> gate -> o_proj.

    ``o_proj_weight`` and ``kv_b_proj`` override the checkpoint weights (e.g.
    tests use compact hidden sizes while keeping the dense-MLA 576/512/256
    geometry). Returns ``latent`` (``[rows, H, 512]`` pre-expand attention),
    ``values`` (``[rows, H, 256]`` expanded), and ``output`` (``[rows, hidden]``).
    """
    theta = rope_theta(layer)
    projected = decode_attention_query(hidden, positions, weights, eps=eps, theta=theta, kv_b_proj=kv_b_proj)
    kb = weights.bf16_kv_b_proj(device=hidden.device) if kv_b_proj is None else kv_b_proj
    if window_size is None:
        window_size = None if layer in SPARSE_LAYER_IDS else SLIDING_WINDOW
    latent = attend_latent(
        projected["q_abs"], projected["q_rope"], cache, page_table, cache_seqlens, cu_seqlens_q,
        sink=weights.sink if sink else None, window_size=window_size, backend=backend, prepared=prepared,
    )
    values = expand_values(latent, kb)
    gated = (values.float() * torch.sigmoid(projected["gate"].float())).to(values.dtype)
    o_weight = weights.o_proj if o_proj_weight is None else o_proj_weight
    output = gated.reshape(int(hidden.shape[0]), -1).float() @ o_weight.float().t()
    return {"latent": latent, "values": values, "output": output}


@triton.jit
def _round_bf16(x):
    """FP32 -> BF16 with round-to-nearest-even, matching ``.to(torch.bfloat16)``.

    Explicit rounding keeps the kernel bit-identical between the Triton
    interpreter (whose cast truncates) and the GPU.
    """
    bits = x.to(tl.uint32, bitcast=True)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _rms_norm_rows_inplace_kernel(
    X, W, rows, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    """Normalize ``X[:rows, :WIDTH]`` in place with ``reference.rms_norm`` rounding.

    FP32 variance, normalized value rounded to BF16 before the BF16-weight multiply
    (``weight * (x * rsqrt(var + eps)).to(dtype)``). Rows may be wider than ``WIDTH``
    (``STRIDE`` = full row width) so a 512-wide latent lives in the first half of a
    576-wide record whose trailing 64 channels hold the raw RoPE key.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(X + row * STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / WIDTH
    inv = tl.rsqrt(var + EPS)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    n = _round_bf16(x * inv)
    tl.store(X + row * STRIDE + cols, _round_bf16(w * n.to(tl.float32)), mask=mask)


def _rms_norm_rows_inplace(x: torch.Tensor, weight: torch.Tensor, width: int, stride: int, eps: float) -> None:
    block = triton.next_power_of_2(width)
    torch.library.wrap_triton(_rms_norm_rows_inplace_kernel)[(int(x.shape[0]),)](
        x, weight, int(x.shape[0]), WIDTH=width, STRIDE=stride, BLOCK=block, EPS=float(eps), num_warps=4)


def rope_frequencies(theta: float, device) -> torch.Tensor:
    """Interleaved-RoPE inverse frequencies for ``theta`` (one persistent 32-vector)."""
    dims = torch.arange(0, QK_ROPE_DIM, 2, dtype=torch.float32, device=device)
    return persistent_copy(1.0 / (float(theta) ** (dims / QK_ROPE_DIM)))


def rope_axes_for(sections, pairs) -> torch.Tensor:
    """Axis index for each rotary frequency pair of a three-axis checkpoint.

    Every pair defaults to the temporal axis; the height and width sections then
    overwrite their pairs in three-pair interleaved strides (matching the
    ``mrope_interleaved`` reference and ``qwen38_dense.config.rotary_axes``).
    """
    sections = tuple(sections)
    if len(sections) != 3 or any(type(size) is not int or size <= 0 for size in sections):
        raise ValueError("three-axis rotary sections must be three positive integers")
    if sum(sections) != pairs:
        raise ValueError("rotary sections must cover every frequency pair")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis:size * 3:3] = axis
    return axes


def rotary_embeddings(positions: torch.Tensor, inverse_frequency: torch.Tensor, axes=None,
                      position_axes: int | None = None):
    """Interleaved cosine and sine tables for token or per-axis rotary positions.

    One-dimensional ``positions`` hold one position per token, and every
    frequency pair rotates at it. Two-dimensional ``positions`` hold one column
    per declared axis (or one column that every axis reuses when
    ``position_axes`` is given); ``axes`` names the axis of each frequency pair.
    """
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse_frequency[None, :]
    else:
        columns = positions
        if columns.shape[1] == 1 and position_axes is not None:
            columns = columns.expand(-1, position_axes)
        frequency = columns[:, axes].float() * inverse_frequency[None, :]
    # HF keeps cos/sin in FP32 for the rotation (apply_rotary_pos_emb rotates in
    # fp32); rounding the angles to bf16 first would be an 8-bit-mantissa error
    # on every vision-enabled prompt, text tokens included.
    embedding = torch.cat((frequency, frequency), dim=-1)
    return embedding.cos(), embedding.sin()


def _weight_out_features(weight) -> int:
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


def _bf16_kv_b_proj(weights, device) -> torch.Tensor:
    if hasattr(weights, "bf16_kv_b_proj"):
        return weights.bf16_kv_b_proj(device=device)
    if is_packed_mxfp8_weight(weights.kv_b_proj):
        return dequantize_mxfp8_weight(weights.kv_b_proj, dtype=torch.bfloat16, device=device).contiguous()
    return weights.kv_b_proj.to(device=device, dtype=torch.bfloat16).contiguous()


@triton.jit
def _rotate_copy_q_rope_kernel(
    Q, ANGLES, OUT, heads,
    Q_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr, OFFSET: tl.constexpr,
    HEAD_IN_STRIDE: tl.constexpr, HEAD_OUT_STRIDE: tl.constexpr, DST_OFFSET: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Rotate each head's last 64 q channels (32 interleaved pairs) into the record tail.

    ``HEADS_PER_CTA`` heads share one CTA's FP32 (cos, sin) registers.
    """
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1)
    pair = tl.arange(0, 32)
    cos = tl.load(ANGLES + row * 64 + pair)
    sin = tl.load(ANGLES + row * 64 + 32 + pair)
    row_q = Q + row * Q_STRIDE + OFFSET + 2 * pair
    row_out = OUT + row * OUT_STRIDE + DST_OFFSET + 2 * pair
    for hi in tl.static_range(HEADS_PER_CTA):
        head = h_block * HEADS_PER_CTA + hi
        if head < heads:
            src = row_q + head * HEAD_IN_STRIDE
            dst = row_out + head * HEAD_OUT_STRIDE
            a = tl.load(src).to(tl.float32)
            b = tl.load(src + 1).to(tl.float32)
            tl.store(dst, _round_bf16(a * cos - b * sin))
            tl.store(dst + 1, _round_bf16(a * sin + b * cos))


@triton.jit
def _gated_merge_kernel(VALUES, GATE, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    v = tl.load(VALUES + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GATE + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * WIDTH + cols, _round_bf16(v * tl.sigmoid(g)), mask=mask)


class _DeclarationBuffers:
    """Adapter giving ``PreparedRotaryAngles`` declaration-backed angle storage."""

    def __init__(self, buffers, role, device):
        self.buffers, self.role, self.device = buffers, role, device

    def zeros(self, shape, dtype):
        return declaration_tensor(self.buffers, self.role, tuple(shape), dtype, self.device)


class PreparedHy41LayerAttention:
    """Captured single-layer Hy4.1 attention over a prepared ``dense_mla`` plan.

    Mirrors ``recipes/kimi3/attention.py``: ``q_a``/``q_b``/``kv_a``,
    ``linear_gate``, and ``o_proj`` are prepared projections; the noPE query
    absorbs through the ``kv_b_proj[:192]`` key stack and the latent attention
    result expands through the ``kv_b_proj[192:]`` value stack with
    :class:`BatchedUnquantizedProjection`; the cache is the BF16-widened
    576-element record; the learned sink is the FP32 ``attention_sink_bias``
    operand.

    The caller owns the paged cache: :meth:`__call__` passes the widened BF16
    record (``[tokens, 576]``) to the optional ``record_writer`` callback for
    scatter into the cache at each token's physical slot before the attention read.
    """

    def __init__(self, weights: Hy41AttentionWeights, source: torch.Tensor, cache: torch.Tensor,
                 output: torch.Tensor, page_table: torch.Tensor, lengths: torch.Tensor, starts: torch.Tensor,
                 *, layer: int, mode: str, session, name: str, workspace, buffers=None,
                 attention_sink: bool = True, window_size: int | None = None, eps: float = 1e-5,
                 record_writer=None, key_half: torch.Tensor | None = None,
                 value_half: torch.Tensor | None = None, rope_axes: torch.Tensor | None = None):
        self.layer, self.weights, self.mode = layer, weights, mode
        self.rope_axes = rope_axes
        self.heads, self.hidden = weights.heads, _weight_out_features(weights.o_proj)
        self.tokens = tokens = int(source.shape[0])
        device = source.device
        self.eps = eps
        self.q_a_weight = weights.q_a_layernorm.to(torch.bfloat16).contiguous()
        self.kv_a_weight = weights.kv_a_layernorm.to(torch.bfloat16).contiguous()
        self._angle_buffers = _DeclarationBuffers(buffers, "hy41.attention.angles", device)
        self.rotary = PreparedRotaryAngles(
            declaration_tensor(buffers, "hy41.attention.angle_positions", (tokens,), torch.int64, device),
            rope_frequencies(rope_theta(layer), device),
            buffers=self._angle_buffers, split=True,
        )

        def buffer(key, *shape, dtype=torch.bfloat16):
            return declaration_tensor(buffers, "hy41.attention." + key, (tokens, *shape), dtype, device)

        q_norm = buffer("q_norm", 1024)
        q = buffer("q", self.heads * 256)
        kv = buffer("kv", RECORD_WIDTH)
        gate = buffer("gate", self.heads * VALUE_DIM)
        absorbed = buffer("absorbed", self.heads, RECORD_WIDTH)
        attended = buffer("attended", self.heads, KV_LORA_RANK)
        values = buffer("values", self.heads * VALUE_DIM)
        gated = buffer("gated", self.heads * VALUE_DIM)
        self.q_norm, self.q, self.kv, self.gate = q_norm, q, kv, gate
        self.absorbed, self.attended, self.values, self.gated = absorbed, attended, values, gated

        self.projections = {
            key: prepare_projection(x, w, y, session=session, name=f"{name}.{key}", workspace=workspace)
            for key, x, w, y in (
                ("q_a", source, weights.q_a_proj, q_norm),
                ("q_b", q_norm, weights.q_b_proj, q),
                ("kv_a", source, weights.kv_a_proj_with_mqa, kv),
                ("linear_gate", source, weights.linear_gate, gate),
                ("output", values, weights.o_proj, output),
            )
        }
        packed_kv_b = is_packed_mxfp8_weight(weights.kv_b_proj)
        self.quantized_kv_b = packed_kv_b
        if packed_kv_b:
            # MXFP8 kv_b_proj: per-head key [H,192,512] (N-major, scales 16)
            # and value [H,256,512] (K-major) pairs feed b12x MXFP8 BMM.
            key_pair, value_pair = split_mxfp8_kv_b(weights.kv_b_proj, self.heads)
            self.key_half, self.value_half = key_pair, value_pair
            q_nope_view = q.view(tokens, self.heads, 256)[:, :, :QK_NOPE_DIM]
            from hyperflare_recipes.components.linear import BatchedQuantizedProjection

            self.absorb = BatchedQuantizedProjection(
                q_nope_view.transpose(0, 1), self.key_half,
                absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
                major="n", session=session, name=name + ".absorb",
            )
            self.expand = BatchedQuantizedProjection(
                attended.transpose(0, 1), self.value_half,
                values.view(tokens, self.heads, VALUE_DIM).transpose(0, 1),
                major="k", session=session, name=name + ".expand",
            )
        else:
            if key_half is None or value_half is None:
                kb = _bf16_kv_b_proj(weights, device)
                key_part, value_part = _kv_b_slices(kb, self.heads)
                key_half = key_part.contiguous()  # [H, 192, 512] absorb right operand
                value_half = value_part.transpose(1, 2).contiguous()  # [H, 512, 256] expand right operand
            self.key_half, self.value_half = key_half, value_half
            q_nope_view = q.view(tokens, self.heads, 256)[:, :, :QK_NOPE_DIM]
            self.absorb = BatchedUnquantizedProjection(
                q_nope_view.transpose(0, 1), self.key_half,
                absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
                major="n", session=session, name=name + ".absorb",
            )
            self.expand = BatchedUnquantizedProjection(
                attended.transpose(0, 1), self.value_half,
                values.view(tokens, self.heads, VALUE_DIM).transpose(0, 1),
                major="n", session=session, name=name + ".expand",
            )

        sparse = layer in SPARSE_LAYER_IDS
        page_size = int(cache.shape[1])
        self.caps = attention_caps(
            layer, mode=mode, max_total_q=tokens, max_batch=int(lengths.shape[0]),
            max_cache_tokens=min(int(cache.shape[0] * page_size), int(page_table.shape[1] * page_size)),
            max_page_table_width=int(page_table.shape[1]),
            num_cache_pages=int(cache.shape[0]), device=device, attention_sink=attention_sink,
            page_size=page_size, window_size=window_size if window_size is not None else (None if sparse else SLIDING_WINDOW),
        )
        self.attention = PreparedDenseMLA(
            absorbed, cache, attended, page_table, lengths, starts, caps=self.caps, scale=SM_SCALE,
            session=session, name=name + ".dense_mla", workspace=workspace,
            attention_sink_bias=weights.sink if attention_sink else None,
        )
        self.record_writer = record_writer
        self.functional(session=session)

    def functional(self, *, session):
        for projection in self.projections.values():
            projection.functional(session=session)
        self.absorb.functional(session=session)
        self.expand.functional(session=session)
        self.attention.functional(session=session)
        # Mirror deepseek41's rotary_angles.functional(): release the declaration-time
        # angle storage so __call__ allocates inside the captured graph (a stale
        # declaration pointer at replay is a classic CUDA IMA).
        self.rotary.functional()
        return self

    def rotary_angles(self, positions: torch.Tensor) -> torch.Tensor:
        """FP32 split (cos, sin) angles; 1-D token positions use the kernel path.

        Two-dimensional per-axis positions mix the three M-RoPE axes through
        :func:`rotary_embeddings` and pack the result into the same
        ``[tokens, 64]`` split buffer (cos pairs 0..31, sin pairs 32..63) the
        shared rotation kernels read.
        """
        if positions.ndim == 1:
            return self.rotary(positions)
        if positions.ndim == 2 and positions.shape[1] == 1:
            return self.rotary(positions[:, 0])
        axes = self.rope_axes
        if axes is None:
            raise RuntimeError("hy41 decoder rotary_angles requires the M-RoPE axis table declared at init")
        cos, sin = rotary_embeddings(positions, self.rotary.frequencies, axes, len(ROPE_SECTIONS))
        pairs = QK_ROPE_DIM // 2
        # Allocate inside the graph: writing a declaration buffer would make the
        # compiled forward return a mutated input, keeping the transient pool
        # block pinned after warm.
        angles = torch.empty((self.tokens, QK_ROPE_DIM), dtype=torch.float32,
                             device=positions.device)
        angles[:, :pairs].copy_(cos[:, :pairs])
        angles[:, pairs:].copy_(sin[:, :pairs])
        return angles

    def q_a_resid(self, source: torch.Tensor) -> torch.Tensor:
        """``q_a_proj`` followed by the in-place FP32-variance ``q_a_layernorm``."""
        q_norm = self.projections["q_a"](source)
        _rms_norm_rows_inplace(q_norm, self.q_a_weight, 1024, 1024, self.eps)
        return q_norm

    def __call__(self, source: torch.Tensor, positions: torch.Tensor, *, cache: torch.Tensor,
                 page_table: torch.Tensor, lengths: torch.Tensor, starts: torch.Tensor,
                 record_metadata=None, q_resid: torch.Tensor | None = None) -> torch.Tensor:
        """Project, absorb, attend over ``cache``, expand, gate, and ``o_proj``.

        ``q_resid`` lets the caller supply an already-normalized ``q_a`` projection
        (the sparse layer shares it with the indexer's query projection).
        """
        tokens, heads = self.tokens, self.heads
        q_norm = self.q_a_resid(source) if q_resid is None else q_resid
        q = self.projections["q_b"](q_norm).view(tokens, heads, 256)
        kv = self.projections["kv_a"](source)
        gate = self.projections["linear_gate"](source).view(tokens, heads, VALUE_DIM)
        # Latent norm in place on the first 512 channels; trailing 64 hold raw k_rope.
        _rms_norm_rows_inplace(kv, self.kv_a_weight, KV_LORA_RANK, RECORD_WIDTH, self.eps)
        angles = self.rotary_angles(positions)
        self.rotary.apply(kv, angles)
        if self.record_writer is not None:
            self.record_writer(kv, record_metadata)
        accepted = self.absorbed
        self.absorb(q[..., :QK_NOPE_DIM].transpose(0, 1), accepted[:, :, :KV_LORA_RANK].transpose(0, 1))
        per_cta = 8
        torch.library.wrap_triton(_rotate_copy_q_rope_kernel)[(tokens, triton.cdiv(heads, per_cta))](
            q, angles, accepted, heads,
            Q_STRIDE=heads * 256, OUT_STRIDE=heads * RECORD_WIDTH, OFFSET=QK_NOPE_DIM,
            HEAD_IN_STRIDE=256, HEAD_OUT_STRIDE=RECORD_WIDTH, DST_OFFSET=KV_LORA_RANK,
            HEADS_PER_CTA=per_cta, num_warps=1)
        attended = self.attention(
            accepted, page_table=page_table, lengths=lengths, starts=starts, cache=cache
        )
        values = self.values
        self.expand(attended.transpose(0, 1), values.view(tokens, heads, VALUE_DIM).transpose(0, 1))
        gated = self.gated
        width = heads * VALUE_DIM
        block = 1024
        torch.library.wrap_triton(_gated_merge_kernel)[(tokens, triton.cdiv(width, block))](
            values, gate, gated, WIDTH=width, BLOCK=block, num_warps=4)
        return self.projections["output"](gated)
