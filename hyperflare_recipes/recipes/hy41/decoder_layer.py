# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One Hy4.1-flash decoder layer: Engram, pre-only iHC attention, iHC LatentMoE.

The HF eager order for one layer (``HYV4FlashDecoderLayer.forward``) is:

1. Engram (layers 1, 11, 21, 31): add the hashed n-gram residual to all four
   HC streams before ``attn_hc``;
2. attention block: pre-only iHC gates -> FP32 pre-weighted collapse ->
   ``input_layernorm`` -> gated MLA -> ``post_proj_norm`` -> FP32 scatter
   ``residual_j += post_j * branch`` cast to BF16;
3. FFN block: pre-only iHC gates on the updated streams -> collapse ->
   ``post_attention_layernorm`` -> layer-0 dense unclamped SwiGLU MLP +
   ``post_fc2_norm`` or LatentMoE (routed experts clamped at 10, shared expert
   unclamped, ``combine_output_norm``) -> scatter.

There is no clamp on the residual streams: the only ``swiglu_limit`` 10 clamp
is the routed-expert SwiGLU gate/up clamp inside LatentMoE (HF
``modeling_hy_v4_flash.py:206-211``; llama.cpp and SGLang agree).

This module holds the pure-torch layer oracle used by CPU parity tests and the
prepared composition over the real kernels (``PreparedIHC`` Triton pre-only
hyper-connection, ``PreparedHy41LayerAttention`` dense-MLA, ``PreparedMLP`` /
``PreparedRouter`` / ``PreparedRoutedExperts``, and ``PreparedNgramTable``
host-table lookup).
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.ngram_embedding import PreparedNgramTable
from ignition.preparation.rebuild_manifest import weight_container

from .config import ENGRAM_TABLE_HEAD_DIM, ENGRAM_WEIGHT_LAYERS, SPARSE_LAYER_IDS
from . import reference as ref
from .decoder import Hy41AttentionWeights, _round_bf16

__all__ = [
    "Hy41DenseMLPWeights",
    "Hy41EngramWeights",
    "Hy41IHCWeights",
    "Hy41LayerWeights",
    "Hy41MoEWeights",
    "PreparedHy41DenseMLP",
    "PreparedHy41Engram",
    "PreparedHy41LatentMoE",
    "attention_block_reference",
    "combine_norm",
    "ihc_collapse_norm",
    "ihc_collapse_norm_torch",
    "decoder_layer_reference",
    "engram_add_reference",
    "engram_history_inputs",
    "engram_query_norm",
    "engram_residual_torch",
    "ffn_block_reference",
    "ihc_scatter",
]

ENG_RMS_EPS = 1e-5


def _unswizzle_scale_rows(scale_mma, rows: int, cols_blocks: int):
    """Recover logical ``[rows, cols_blocks]`` block scales from a packed F8_128x4 view."""
    rows_padded = (rows + 127) // 128 * 128
    cols_padded = (cols_blocks + 3) // 4 * 4
    physical = scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous().reshape(-1)
    unswizzled = physical.view(rows_padded // 128, cols_padded // 4, 32, 4, 4)
    unswizzled = unswizzled.permute(0, 3, 2, 1, 4).contiguous().reshape(rows_padded, cols_padded)
    return unswizzled[:rows, :cols_blocks]


def _gate_up_weight(gate, up, intermediate: int):
    """Concatenate dense gate/up rows, or re-pack two packed weights into one gate-up weight."""
    if isinstance(gate, torch.Tensor) and isinstance(up, torch.Tensor):
        return torch.cat((gate.to(torch.bfloat16), up.to(torch.bfloat16)), dim=0).contiguous()
    from b12x.gemm.blockscaled import (
        MXFP4LinearWeight,
        MXFP8LinearWeight,
        NVFP4LinearWeight,
        pack_weight,
    )
    from ignition.preparation.persistent import persistent_empty

    if isinstance(gate, MXFP8LinearWeight):
        # Packed MXFP8 weights: fuse rows (gate first, then up) and re-pack once.
        g_rows, u_rows = gate.weight, up.weight
        values = torch.cat((g_rows.values, u_rows.values), dim=0)
        scales = torch.cat((g_rows.scale_rows.reshape(g_rows.values.shape[0], -1),
                            u_rows.scale_rows.reshape(u_rows.values.shape[0], -1)), dim=0)
        return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)
    if isinstance(gate, (MXFP4LinearWeight, NVFP4LinearWeight)):
        from b12x.quantization import swizzle_block_scale

        if not isinstance(up, type(gate)):
            raise ValueError(f"gate/up weights must share a packed format, got {type(gate).__name__} / {type(up).__name__}")
        values = torch.cat((gate.values, up.values), dim=0)
        block = 16 if isinstance(gate, NVFP4LinearWeight) else 32
        cols = int(gate.values.shape[1]) * 2
        cols_blocks = cols // block
        scales = torch.cat((
            _unswizzle_scale_rows(gate.scale_mma, gate.out_features, cols_blocks),
            _unswizzle_scale_rows(up.scale_mma, up.out_features, cols_blocks),
        ), dim=0).contiguous()
        if isinstance(gate, NVFP4LinearWeight):
            if not torch.equal(gate.global_scale, up.global_scale):
                raise ValueError("fused NVFP4 gate/up projections require identical global scales")
            return pack_weight(
                values, swizzle_block_scale(scales, allocate=persistent_empty),
                recipe="nvfp4", global_scale=gate.global_scale,
                global_scale_kind=gate.global_scale_kind, allocate=persistent_empty)
        return pack_weight(
            values, swizzle_block_scale(scales, allocate=persistent_empty),
            recipe="mxfp4", allocate=persistent_empty)
    return torch.cat((gate.to(torch.bfloat16), up.to(torch.bfloat16)), dim=0).contiguous()


def _weight_shape(weight) -> tuple[int, ...]:
    """Logical ``[out, in]`` shape for a dense tensor or a packed b12x linear weight."""
    if isinstance(weight, torch.Tensor):
        return tuple(int(d) for d in weight.shape)
    if hasattr(weight, "out_features") and hasattr(weight, "in_features"):
        return (int(weight.out_features), int(weight.in_features))
    return tuple(int(d) for d in weight.shape)


@dataclass(frozen=True)
class Hy41IHCWeights:
    """One pre-only iHC block's FP32 gates (rows 0..3 pre, 4..7 post)."""

    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor

    def __post_init__(self):
        if self.fn.dtype != torch.float32 or self.scale.dtype != torch.float32 or self.base.dtype != torch.float32:
            raise TypeError("iHC fn, scale, and base must be FP32")
        if tuple(self.scale.shape) != (2,) or tuple(self.base.shape) != (8,):
            raise ValueError("iHC scale must be [2] and base [8]")
        if self.fn.ndim != 2 or self.fn.shape[0] != 8:
            raise ValueError("iHC fn must be [8, 4*hidden]")


# ``gate``/``up`` stay dataclass fields for the CPU oracle but are not declared:
# the fused ``gate_up`` tensor is what the captured graphs read, and declaring
# both would double-count the same bytes in the manifest.
@weight_container(("gate_up", "down", "post_fc2_norm"))
@dataclass(frozen=True)
class Hy41DenseMLPWeights:
    """Layer-0 dense SwiGLU MLP (unclamped) and its post sandwich norm."""

    gate: torch.Tensor | None  # [intermediate, hidden] (reference/oracle only)
    up: torch.Tensor | None
    down: torch.Tensor  # [hidden, intermediate]
    post_fc2_norm: torch.Tensor  # [hidden]
    gate_up: object | None = None  # fused [2*intermediate, hidden] packed/tensor the graphs read


# ``shared`` keeps its ``(gate, up, down)`` shape for the CPU oracle (serving
# bundles carry ``None`` for gate/up); the fused ``shared_gate_up`` tensor is
# what the captured graphs read and is the only shared-expert projection rows
# declared. ``experts`` stays undeclared here: prepared routed experts live on
# the static layer's ``moe`` dict, so declaring them twice would double-count.
@weight_container((
    "router_weight", "correction_bias", "pre_expert", "post_expert",
    "shared", "combine_output_norm", "shared_gate_up",
))
@dataclass(frozen=True)
class Hy41MoEWeights:
    """LatentMoE: full-width router and shared expert, latent routed experts."""

    router_weight: torch.Tensor  # [experts, hidden]
    correction_bias: torch.Tensor  # FP32 [experts]
    pre_expert: torch.Tensor  # [latent, hidden] = routed_expert_down_proj
    post_expert: torch.Tensor  # [hidden, latent] = routed_expert_up_proj
    shared: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]  # gate, up, down on hidden
    combine_output_norm: torch.Tensor  # [hidden]
    experts: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    top_k: int = 16
    routed_scaling_factor: float = 3.998
    swiglu_limit: float = 10.0
    shared_gate_up: object | None = None  # fused [2*intermediate, hidden] packed/tensor


@weight_container((
    "table", "key_proj", "key_bias", "value_proj", "value_bias", "head_norm",
    "norm_key", "norm_query", "unified_pre_gamma", "branch_scales",
))
@dataclass(frozen=True)
class Hy41EngramWeights:
    """One Engram layer's host table and projections (checkpoint shapes)."""

    table: PreparedNgramTable
    key_proj: torch.Tensor  # [4*hidden, 16*96]
    key_bias: torch.Tensor  # [4*hidden]
    value_proj: torch.Tensor  # [hidden, 16*96]
    value_bias: torch.Tensor  # [hidden]
    head_norm: torch.Tensor  # [16, 96]
    norm_key: torch.Tensor  # [4, hidden]
    norm_query: torch.Tensor  # [4, hidden]
    unified_pre_gamma: torch.Tensor  # [hidden]
    branch_scales: torch.Tensor  # [4, hidden]


@dataclass(frozen=True)
class Hy41LayerWeights:
    """One decoder layer's complete weights (reference tensors or prepared weights)."""

    layer: int
    attention: Hy41AttentionWeights
    attn_hc: Hy41IHCWeights
    ffn_hc: Hy41IHCWeights
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    post_proj_norm: torch.Tensor
    mlp: Hy41DenseMLPWeights | Hy41MoEWeights
    engram: Hy41EngramWeights | None = None

    @property
    def hidden(self) -> int:
        return _weight_shape(self.attention.o_proj)[0]

    def validate(self) -> None:
        hidden = self.hidden
        for name, norm in (("input_layernorm", self.input_layernorm),
                           ("post_attention_layernorm", self.post_attention_layernorm),
                           ("post_proj_norm", self.post_proj_norm)):
            if tuple(norm.shape) != (hidden,):
                raise ValueError(f"{name} must be [{hidden}], got {tuple(norm.shape)}")
        for block, hc in (("attn_hc", self.attn_hc), ("ffn_hc", self.ffn_hc)):
            if tuple(hc.fn.shape) != (8, 4 * hidden):
                raise ValueError(f"{block} fn must be [8, {4 * hidden}], got {tuple(hc.fn.shape)}")
        layer = self.layer
        if isinstance(self.mlp, Hy41DenseMLPWeights):
            if layer != 0:
                raise ValueError(f"layer {layer} must use LatentMoE, not the dense MLP")
            if self.mlp.gate is not None and self.mlp.up is not None:
                gate_shape, up_shape = _weight_shape(self.mlp.gate), _weight_shape(self.mlp.up)
                inter = gate_shape[0]
                if gate_shape != (inter, hidden) or up_shape != (inter, hidden):
                    raise ValueError("dense MLP gate/up shapes must be [intermediate, hidden]")
            elif self.mlp.gate_up is not None:
                fused_shape = _weight_shape(self.mlp.gate_up)
                if fused_shape[0] % 2 or fused_shape[1] != hidden:
                    raise ValueError("dense MLP gate_up must be [2*intermediate, hidden]")
                inter = fused_shape[0] // 2
            else:
                raise ValueError("dense MLP requires gate/up or a fused gate_up")
            if _weight_shape(self.mlp.down) != (hidden, inter):
                raise ValueError("dense MLP down must be [hidden, intermediate]")
            if tuple(self.mlp.post_fc2_norm.shape) != (hidden,):
                raise ValueError("post_fc2_norm must be [hidden]")
        elif isinstance(self.mlp, Hy41MoEWeights):
            m = self.mlp
            if layer == 0:
                raise ValueError("layer 0 must use the dense MLP")
            latent = _weight_shape(m.pre_expert)[0]
            if _weight_shape(m.pre_expert) != (latent, hidden) or _weight_shape(m.post_expert) != (hidden, latent):
                raise ValueError("latent projections must be [latent, hidden] and [hidden, latent]")
            if tuple(m.correction_bias.shape) != (_weight_shape(m.router_weight)[0],):
                raise ValueError("correction_bias must match router rows")
            if m.shared[0] is not None and m.shared[1] is not None:
                shared_gate_shape, shared_up_shape = _weight_shape(m.shared[0]), _weight_shape(m.shared[1])
                inter = shared_gate_shape[0]
                if shared_gate_shape != (inter, hidden) or shared_up_shape != (inter, hidden):
                    raise ValueError("shared expert gate/up must be [intermediate, hidden]")
            elif m.shared_gate_up is not None:
                fused_shape = _weight_shape(m.shared_gate_up)
                if fused_shape[0] % 2 or fused_shape[1] != hidden:
                    raise ValueError("shared expert gate_up must be [2*intermediate, hidden]")
                inter = fused_shape[0] // 2
            else:
                raise ValueError("shared expert requires gate/up or a fused shared_gate_up")
            if _weight_shape(m.shared[2]) != (hidden, inter):
                raise ValueError("shared expert down must be [hidden, intermediate]")
            if tuple(m.combine_output_norm.shape) != (hidden,):
                raise ValueError("combine_output_norm must be [hidden]")
        else:
            raise TypeError(f"unsupported mlp weights {type(self.mlp).__name__}")
        has_engram = layer in ENGRAM_WEIGHT_LAYERS
        if (self.engram is not None) != has_engram:
            raise ValueError(f"layer {layer} {'requires' if has_engram else 'has no'} Engram weights")
        if self.engram is not None:
            e = self.engram
            if tuple(e.key_proj.shape) != (4 * hidden, 16 * ENGRAM_TABLE_HEAD_DIM) or tuple(e.key_bias.shape) != (4 * hidden,):
                raise ValueError("Engram key projections must be [4*hidden, 1536] with a [4*hidden] bias")
            if tuple(e.value_proj.shape) != (hidden, 16 * ENGRAM_TABLE_HEAD_DIM) or tuple(e.value_bias.shape) != (hidden,):
                raise ValueError("Engram value projection must be [hidden, 1536] with a [hidden] bias")
            if tuple(e.head_norm.shape) != (16, ENGRAM_TABLE_HEAD_DIM):
                raise ValueError("Engram head_norm must be [16, 96]")
            if tuple(e.norm_key.shape) != (4, hidden) or tuple(e.norm_query.shape) != (4, hidden):
                raise ValueError("Engram norm_key/norm_query must be [4, hidden]")
            if tuple(e.unified_pre_gamma.shape) != (hidden,) or tuple(e.branch_scales.shape) != (4, hidden):
                raise ValueError("Engram unified_pre_gamma/branch_scales shapes are invalid")


def engram_history_inputs(input_ids: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepend the rolling history (pad-filled int64, length ``ngram-2``) to ``input_ids``.

    Returns ``(combined_ids, new_history)``. The hash kernel builds shifted
    windows from ``combined_ids``; the first ``history.numel()`` rows repeat the
    history and are dropped by the caller. ``new_history`` keeps the last two
    tokens of the combined stream for the next call.
    """
    if input_ids.ndim != 1 or input_ids.dtype != torch.int64 or history.ndim != 1 or history.dtype != torch.int64:
        raise ValueError("input_ids and history must be int64 1-D tensors")
    combined = torch.cat((history, input_ids))
    new_history = combined[-2:].clone() if combined.numel() >= 2 else combined.clone()
    return combined, new_history


def engram_residual_torch(
    hidden_streams: torch.Tensor,
    input_ids: torch.Tensor,
    weights: Hy41EngramWeights,
    *,
    history: torch.Tensor | None = None,
    position_mask: torch.Tensor | None = None,
    eps: float = ENG_RMS_EPS,
) -> torch.Tensor:
    """Engram residual via :func:`reference.engram_residual` with optional rolling history.

    ``history`` is the 2-token int64 history preceding ``input_ids`` (pad-filled
    on a fresh sequence); the hash stream is ``history + input_ids`` and the
    returned delta covers the current tokens only.
    """
    if history is None:
        return ref.engram_residual(
            hidden_streams, input_ids, weights.table,
            key_proj=weights.key_proj, key_bias=weights.key_bias,
            value_proj=weights.value_proj, value_bias=weights.value_bias,
            head_norm=weights.head_norm, norm_key=weights.norm_key,
            norm_query=weights.norm_query, unified_pre_gamma=weights.unified_pre_gamma,
            branch_scales=weights.branch_scales, eps=eps, position_mask=position_mask,
        )
    offset = int(history.shape[0])
    combined = torch.cat((history.to(input_ids.device), input_ids))
    return ref.engram_residual(
        hidden_streams, input_ids, weights.table,
        key_proj=weights.key_proj, key_bias=weights.key_bias,
        value_proj=weights.value_proj, value_bias=weights.value_bias,
        head_norm=weights.head_norm, norm_key=weights.norm_key,
        norm_query=weights.norm_query, unified_pre_gamma=weights.unified_pre_gamma,
        branch_scales=weights.branch_scales, eps=eps, hash_stream=combined,
        stream_offset=offset, position_mask=position_mask,
    )


def _latent_moe_branch(x: torch.Tensor, weights: Hy41MoEWeights, *, eps: float = 1e-5) -> torch.Tensor:
    if weights.experts is None:
        raise ValueError("latent_moe reference requires dense experts")
    return ref.latent_moe(
        x.float(),
        router_weight=weights.router_weight.float(),
        correction_bias=weights.correction_bias.float(),
        pre_expert=weights.pre_expert.float(),
        post_expert=weights.post_expert.float(),
        shared=tuple(t.float() for t in weights.shared),
        experts={e: tuple(t.float() for t in entry) for e, entry in weights.experts.items()},
        combine_output_norm=weights.combine_output_norm.float(),
        top_k=weights.top_k,
        routed_scaling_factor=weights.routed_scaling_factor,
        limit=weights.swiglu_limit,
        eps=eps,
    )


def engram_add_reference(
    hidden_streams: torch.Tensor,
    input_ids: torch.Tensor,
    weights: Hy41EngramWeights,
    *,
    history: torch.Tensor | None = None,
    position_mask: torch.Tensor | None = None,
    eps: float = ENG_RMS_EPS,
) -> torch.Tensor:
    """Engram residual added to the four streams (HF: before ``attn_hc``, masked positions zero)."""
    return hidden_streams + engram_residual_torch(
        hidden_streams, input_ids, weights, history=history, position_mask=position_mask, eps=eps)


def attention_block_reference(
    hidden_streams: torch.Tensor,
    positions: torch.Tensor,
    weights: Hy41LayerWeights,
    attention_fn,
    *,
    eps: float = 1e-5,
    hc_eps: float = 1e-6,
    magnitude: float = 2.0,
) -> torch.Tensor:
    """iHC pre/collapse -> input_layernorm -> attention -> post_proj_norm -> scatter."""
    gates = ref.ihc_gates(hidden_streams, weights.attn_hc.fn, weights.attn_hc.scale,
                          weights.attn_hc.base, rms_eps=eps, hc_eps=hc_eps, magnitude=magnitude)
    branch_in = ref.rms_norm(ref.ihc_collapse(hidden_streams, gates), weights.input_layernorm, eps)
    attn_out = ref.rms_norm(attention_fn(branch_in, positions), weights.post_proj_norm, eps)
    return ref.scatter_branch(hidden_streams, gates[:, 4:], attn_out)


def ffn_block_reference(
    hidden_streams: torch.Tensor,
    weights: Hy41LayerWeights,
    *,
    eps: float = 1e-5,
    hc_eps: float = 1e-6,
    magnitude: float = 2.0,
) -> torch.Tensor:
    """iHC pre/collapse -> post_attention_layernorm -> dense MLP or LatentMoE -> scatter."""
    gates = ref.ihc_gates(hidden_streams, weights.ffn_hc.fn, weights.ffn_hc.scale,
                          weights.ffn_hc.base, rms_eps=eps, hc_eps=hc_eps, magnitude=magnitude)
    branch_in = ref.rms_norm(ref.ihc_collapse(hidden_streams, gates), weights.post_attention_layernorm, eps)
    if isinstance(weights.mlp, Hy41DenseMLPWeights):
        mlp = weights.mlp
        out = ref.rms_norm(ref.dense_mlp(branch_in, mlp.gate, mlp.up, mlp.down), mlp.post_fc2_norm, eps)
    else:
        out = _latent_moe_branch(branch_in, weights.mlp, eps=eps)
    return ref.scatter_branch(hidden_streams, gates[:, 4:], out)


def decoder_layer_reference(
    hidden_streams: torch.Tensor,
    positions: torch.Tensor,
    weights: Hy41LayerWeights,
    *,
    attention_fn,
    input_ids: torch.Tensor | None = None,
    engram_history: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compose one decoder layer from the pure-torch block semantics.

    ``attention_fn(branch_input, positions)`` runs the layer's gated MLA and
    returns the pre-``post_proj_norm`` attention output ``[tokens, hidden]``
    (use :func:`decoder.layer_attention_reference` with its cache/page table or
    a closure). ``input_ids`` supplies the Engram n-grams (required on Engram
    layers); ``engram_history`` optionally prepends the 2-token rolling history.
    """
    if hidden_streams.ndim != 3 or hidden_streams.shape[1] != 4:
        raise ValueError("hidden_streams must be [tokens, 4, hidden]")
    if weights.layer in ENGRAM_WEIGHT_LAYERS:
        if weights.engram is None or input_ids is None:
            raise ValueError("Engram layers require Engram weights and input_ids")
    elif input_ids is not None:
        raise ValueError(f"layer {weights.layer} carries no Engram")
    weights.validate()
    hidden = hidden_streams
    if weights.engram is not None and input_ids is not None:
        hidden = engram_add_reference(hidden, input_ids, weights.engram,
                                      history=engram_history, eps=ENG_RMS_EPS)
    hidden = attention_block_reference(hidden, positions, weights, attention_fn, eps=eps)
    return ffn_block_reference(hidden, weights, eps=eps)


def _lookup_windows(table, windows: torch.Tensor) -> torch.Tensor:
    """Hash + dequant explicit ``[tokens, 3]`` n-gram windows (after the token map)."""
    from hyperflare_recipes.components.ngram_embedding import lookup_rows
    from b12x.sequence.engram import _ngram

    mapped, pad_value = table.map_ids(windows)
    hashes = _ngram.ngram_hash(mapped, table.multipliers, table.offsets, table.sizes,
                               pad_id=pad_value)
    return lookup_rows(table, hashes)


def _lookup_combined(table, combined: torch.Tensor) -> torch.Tensor:
    """Hash + dequant over an explicit token stream (history prepended)."""
    from hyperflare_recipes.components.ngram_embedding import lookup_rows

    hashes = table.hashes(combined)
    return lookup_rows(table, hashes)


@triton.jit
def _ihc_scatter_kernel(HIDDEN, POST, BRANCH, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Fused iHC residual scatter: ``out = bf16(f32(hidden) + post * f32(branch))``.

    ``HIDDEN``/``OUT`` are ``[tokens, 4, WIDTH]``, ``POST`` is ``[tokens, 4]`` FP32,
    ``BRANCH`` is ``[tokens, WIDTH]`` BF16. One program per (token, stream, tile).
    """
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    post = tl.load(POST + row * 4 + stream).to(tl.float32)
    branch = tl.load(BRANCH + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
    base = row * (4 * WIDTH) + stream * WIDTH + cols
    residual = tl.load(HIDDEN + base, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + base, _round_bf16(residual + post * branch), mask=mask)


def ihc_scatter(hidden: torch.Tensor, gates: torch.Tensor, branch: torch.Tensor,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 residual update ``gates[:,4:] * branch + hidden`` cast to BF16.

    Fused Triton kernel on CUDA (and under ``TRITON_INTERPRET=1``); the pure-torch
    form is the CPU fallback and test oracle. ``out`` may alias ``hidden`` for an
    in-place update (each element is read before its own store).
    """
    if out is None:
        out = torch.empty_like(hidden)
    if not (hidden.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        out.copy_(ihc_scatter_torch(hidden, gates, branch))
        return out
    tokens, streams, width = (int(d) for d in hidden.shape)
    block = 1024
    post = gates[:, 4:].contiguous()
    torch.library.wrap_triton(_ihc_scatter_kernel)[(tokens, streams, triton.cdiv(width, block))](
        hidden, post, branch, out, WIDTH=width, BLOCK=block, num_warps=4)
    return out


def ihc_scatter_torch(hidden: torch.Tensor, gates: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """Pure-torch reference for :func:`ihc_scatter`."""
    return (gates[:, 4:, None].float() * branch.float()[:, None, :] + hidden.float()).to(hidden.dtype)


@triton.jit
def _ihc_collapse_norm_kernel(HIDDEN, GATES, WEIGHT, COLLAPSED, OUT, GSTRIDE,
                              H: tl.constexpr, NVEC: tl.constexpr, EPS: tl.constexpr):
    """Fused 4-stream iHC collapse + BF16 seam + Torch-order RMSNorm in one launch.

    Reproduces the two-launch path bit for bit: ``ihc_apply``'s
    ``p0*r0 + p1*r1 + p2*r2 + p3*r3`` FP32 sum rounded to BF16 into ``COLLAPSED``
    (the seam), then ``PreparedTorchRMSNorm``'s CUTLASS TorchOrderNorm schedule
    -- 128 threads, 4-element vectors, NVEC vector chunks accumulated per
    element in order, warp shuffle-down tree (16..1) and the cross-warp
    ``(w0+w2)+(w1+w3)`` pair -- with the final BF16 store through
    :func:`_round_bf16` (bit-identical to ``.to(torch.bfloat16)`` on CUDA and to
    ``torch`` under ``TRITON_INTERPRET=1``).
    """
    row = tl.program_id(0).to(tl.int64)
    base = row * (4 * H)
    p0 = tl.load(GATES + row * GSTRIDE + 0).to(tl.float32)
    p1 = tl.load(GATES + row * GSTRIDE + 1).to(tl.float32)
    p2 = tl.load(GATES + row * GSTRIDE + 2).to(tl.float32)
    p3 = tl.load(GATES + row * GSTRIDE + 3).to(tl.float32)
    t = tl.arange(0, 128)[:, None]
    e = tl.arange(0, 4)[None, :]
    total = tl.zeros((128,), dtype=tl.float32)
    for v in tl.static_range(0, NVEC):
        cols = v * 512 + t * 4 + e
        mask = cols < H
        r0 = tl.load(HIDDEN + base + 0 * H + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(HIDDEN + base + 1 * H + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(HIDDEN + base + 2 * H + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(HIDDEN + base + 3 * H + cols, mask=mask, other=0.0).to(tl.float32)
        y = p0 * r0 + p1 * r1 + p2 * r2 + p3 * r3
        tl.store(COLLAPSED + row * H + cols, _round_bf16(y), mask=mask)
        c = tl.load(COLLAPSED + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        a, b = tl.split(tl.permute(tl.reshape(c * c, (128, 2, 2)), (0, 2, 1)))
        c0, c1 = tl.split(a)
        c2, c3 = tl.split(b)
        total = total + c0
        total = total + c1
        total = total + c2
        total = total + c3
    s = total
    lo, hi = tl.split(tl.permute(tl.reshape(s, (4, 2, 16)), (0, 2, 1))); s = lo + hi
    lo, hi = tl.split(tl.permute(tl.reshape(s, (4, 2, 8)), (0, 2, 1))); s = lo + hi
    lo, hi = tl.split(tl.permute(tl.reshape(s, (4, 2, 4)), (0, 2, 1))); s = lo + hi
    lo, hi = tl.split(tl.permute(tl.reshape(s, (4, 2, 2)), (0, 2, 1))); s = lo + hi
    lo, hi = tl.split(tl.permute(tl.reshape(s, (4, 2, 1)), (0, 2, 1))); s = lo + hi
    w4 = tl.reshape(s, (4,))
    ev, od = tl.split(tl.reshape(w4, (2, 2)))
    e0, e1 = tl.split(tl.reshape(ev, (1, 2)))
    o0, o1 = tl.split(tl.reshape(od, (1, 2)))
    tsum = tl.reshape((e0 + e1) + (o0 + o1), (1,))
    var = tl.div_rn(tsum, float(H))
    inv = tl.rsqrt(var + EPS)
    for v in tl.static_range(0, NVEC):
        cols = v * 512 + t * 4 + e
        mask = cols < H
        c = tl.load(COLLAPSED + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + row * H + cols, _round_bf16(w * (inv * c)), mask=mask)


def ihc_collapse_norm(hidden: torch.Tensor, gates: torch.Tensor, weight: torch.Tensor,
                      out: torch.Tensor, *, collapsed: torch.Tensor | None = None,
                      eps: float = 1e-5) -> torch.Tensor:
    """Fused ``ihc_apply`` collapse + ``PreparedTorchRMSNorm`` into ``out``.

    ``hidden`` is ``[tokens, 4, hidden]`` BF16, ``gates`` ``[tokens, >=4]`` FP32
    (first four columns used, row stride taken from the tensor), ``weight``
    ``[hidden]`` BF16. ``out`` and ``collapsed`` are ``[tokens, hidden]`` BF16
    buffers. Bit-equal to ``ihc_apply(hidden, gates, out=collapsed)`` followed by
    ``PreparedTorchRMSNorm(collapsed, weight, out)``; one launch instead of two.
    The pure-torch form is the CPU fallback and test oracle.
    """
    if collapsed is None:
        collapsed = torch.empty_like(out)
    if not ((hidden.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            and hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
            and gates.is_contiguous() and gates.dtype == torch.float32 and gates.stride(1) == 1
            and weight.is_contiguous() and out.is_contiguous() and collapsed.is_contiguous()
            and hidden.shape[2] % 4 == 0 and hidden.shape[2] > 0):
        out.copy_(ihc_collapse_norm_torch(hidden, gates, weight, eps=eps))
        collapsed.copy_(ihc_collapse_torch(hidden, gates))
        return out
    tokens, _, width = (int(d) for d in hidden.shape)
    nvec = (width // 4 + 127) // 128
    torch.library.wrap_triton(_ihc_collapse_norm_kernel)[(tokens,)](
        hidden, gates, weight, collapsed, out, int(gates.stride(0)),
        H=width, NVEC=nvec, EPS=float(eps), num_warps=4)
    return out


def ihc_collapse_torch(hidden: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Pure-torch reference for the ``ihc_apply`` collapse half (left-to-right FP32 sum)."""
    y = (gates[:, 0:1].float() * hidden[:, 0].float() + gates[:, 1:2].float() * hidden[:, 1].float()
         + gates[:, 2:3].float() * hidden[:, 2].float() + gates[:, 3:4].float() * hidden[:, 3].float())
    return y.to(hidden.dtype)


def ihc_collapse_norm_torch(hidden: torch.Tensor, gates: torch.Tensor, weight: torch.Tensor,
                            *, eps: float = 1e-5) -> torch.Tensor:
    """Pure-torch reference for :func:`ihc_collapse_norm` (collapse then Torch-order RMSNorm)."""
    value = ihc_collapse_torch(hidden, gates).float()
    inv = torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * (inv * value)).to(hidden.dtype)


@triton.jit
def _combine_norm_kernel(POSTED, SHARED, WEIGHT, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                         EPS: tl.constexpr):
    """One program per token: ``out = bf16(w * rmsnorm_f32(bf16(posted + shared)))``.

    ``POSTED``/``SHARED``/``OUT`` are ``[tokens, WIDTH]`` BF16; the residual sum is
    rounded to BF16 before the FP32-accumulated RMSNorm, matching
    ``PreparedTorchRMSNorm`` (one FP32 multiply chain, final BF16 store only).
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    base = row * WIDTH + cols
    posted = tl.load(POSTED + base, mask=mask, other=0.0).to(tl.float32)
    shared = tl.load(SHARED + base, mask=mask, other=0.0).to(tl.float32)
    combined = _round_bf16(posted + shared).to(tl.float32)
    var = tl.sum(combined * combined, axis=0) / WIDTH
    inv = tl.rsqrt(var + EPS)
    weight = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + base, _round_bf16(weight * (inv * combined)), mask=mask)


def combine_norm(posted: torch.Tensor, shared: torch.Tensor, weight: torch.Tensor,
                 out: torch.Tensor | None = None, *, eps: float = 1e-5) -> torch.Tensor:
    """Fused ``bf16(posted + shared)`` + weighted RMSNorm into ``out``.

    Fused Triton kernel on CUDA (and under ``TRITON_INTERPRET=1``); the pure-torch
    form is the CPU fallback and test oracle.
    """
    if out is None:
        out = torch.empty_like(posted)
    if not ((posted.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            and posted.is_contiguous() and shared.is_contiguous() and out.is_contiguous()
            and weight.is_contiguous()):
        out.copy_(combine_norm_torch(posted, shared, weight, eps=eps))
        return out
    tokens, width = (int(d) for d in posted.shape)
    block = triton.next_power_of_2(width)
    torch.library.wrap_triton(_combine_norm_kernel)[(tokens,)](
        posted, shared, weight, out, WIDTH=width, BLOCK=block, EPS=float(eps), num_warps=4)
    return out


def combine_norm_torch(posted: torch.Tensor, shared: torch.Tensor, weight: torch.Tensor,
                       *, eps: float = 1e-5) -> torch.Tensor:
    """Pure-torch reference for :func:`combine_norm`."""
    combined = (posted.float() + shared.float()).to(posted.dtype).float()
    inv = torch.rsqrt(combined.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * (inv * combined)).to(posted.dtype)


@triton.jit
def _round_fp8_e4m3(x):
    """Round FP32 values to E4M3 (round-to-nearest-even, saturating at 448).

    Matches ``torch.Tensor.to(torch.float8_e4m3fn).float()`` bit for bit; used
    because the Triton interpreter's fp8 casts do not round to nearest even.
    """
    a = tl.minimum(tl.abs(x), 448.0)
    bits = a.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) - 127
    exponent = tl.maximum(exponent, -6)
    step_exp = tl.maximum(exponent - 3, -9)
    step = ((step_exp + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.div_rn(a, step)
    n = tl.floor(q)
    frac = q - n
    n_int = n.to(tl.int32)
    up = (frac > 0.5) | ((frac == 0.5) & ((n_int & 1) == 1))
    result = (n + up.to(tl.float32)) * step
    result = tl.where(a == 0.0, 0.0, result)
    result = tl.minimum(result, 448.0)
    return tl.where(x < 0.0, -result, result)


@triton.jit
def _engram_fp8_head_norm_kernel(
    LOOKUP, HEAD_NORM, OUT, tokens,
    DIM: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, HEAD_PAD: tl.constexpr,
    BLOCK_HEADS: tl.constexpr, EPS: tl.constexpr, FP8_MAX: tl.constexpr,
):
    """One program per token: FP8 E4M3 round-trip + per-head RMSNorm into the concat buffer."""
    row = tl.program_id(0).to(tl.int64)
    if row >= tokens:
        return
    h = tl.arange(0, BLOCK_HEADS)[:, None]
    c = tl.arange(0, HEAD_PAD)[None, :]
    mask = (h < HEADS) & (c < HEAD_DIM)
    offset = row * DIM + h * HEAD_DIM + c
    x = tl.load(LOOKUP + offset, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.max(tl.where(mask, tl.abs(x), 0.0), axis=1), axis=0)
    scale = tl.div_rn(tl.maximum(amax, 1e-12), FP8_MAX)
    scaled = tl.minimum(tl.maximum(tl.div_rn(x, scale), -FP8_MAX), FP8_MAX)
    rounded = _round_fp8_e4m3(scaled) * scale
    var = tl.sum(tl.where(mask, rounded * rounded, 0.0), axis=1) / HEAD_DIM
    inv = tl.rsqrt(var + EPS)
    gain = tl.load(HEAD_NORM + h * HEAD_DIM + c, mask=mask, other=0.0).to(tl.float32)
    normed = (rounded * inv[:, None]) * gain
    tl.store(OUT + offset, _round_bf16(normed), mask=mask)


@triton.jit
def _engram_gate_scatter_kernel(
    VALUE, KEY_NORMED, QUERY_NORMED, STREAMS_IN, MASK, GAMMA, BRANCH_SCALES, OUT,
    tokens,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, INV_SQRT_HIDDEN: tl.constexpr,
):
    """One program per (token, stream): main signal, signed-sqrt gate, residual add.

    ``KEY_NORMED``/``QUERY_NORMED`` are stream-major ``[4, tokens, hidden]``;
    ``STREAMS_IN``/``OUT`` are ``[tokens, 4, hidden]``.
    """
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    if row >= tokens:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    row_base = row * HIDDEN
    value = tl.load(VALUE + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(value * value, axis=0) / HIDDEN
    inv = tl.rsqrt(var + EPS)
    gamma = tl.load(GAMMA + cols, mask=mask, other=0.0).to(tl.float32)
    main = gamma * value * inv
    norm_base = stream * (tokens * HIDDEN) + row_base
    key = tl.load(KEY_NORMED + norm_base + cols, mask=mask, other=0.0).to(tl.float32)
    query = tl.load(QUERY_NORMED + norm_base + cols, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(key * query, axis=0) * INV_SQRT_HIDDEN
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = tl.where(dot > 0.0, magnitude, tl.where(dot < 0.0, -magnitude, 0.0))
    gate = tl.sigmoid(signed)
    scale = tl.load(BRANCH_SCALES + stream * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    delta = _round_bf16(gate * main + scale * main).to(tl.float32)
    live = tl.load(MASK + row) != 0
    delta = tl.where(live, delta, 0.0)
    stream_base = row * (4 * HIDDEN) + stream * HIDDEN
    residual = tl.load(STREAMS_IN + stream_base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + stream_base + cols, _round_bf16(residual + delta), mask=mask)


@triton.jit
def _engram_query_norm_kernel(
    STREAMS, WEIGHT, OUT, tokens,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    IN_ROW: tl.constexpr, IN_STREAM: tl.constexpr, OUT_STREAM: tl.constexpr, OUT_ROW: tl.constexpr,
):
    """One program per (token, stream): RMSNorm a strided stream row into stream-major out.

    ``STREAMS`` is the strided ``[tokens, 4, hidden]`` residual view (last dim
    contiguous; ``IN_ROW``/``IN_STREAM`` are its element strides); ``WEIGHT`` is
    ``[4, hidden]`` BF16 and ``OUT`` is stream-major ``[4, tokens, hidden]``.
    FP32 accumulation with the final BF16 store matches ``PreparedTorchRMSNorm``.
    """
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    if row >= tokens:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    x = tl.load(STREAMS + row * IN_ROW + stream * IN_STREAM + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HIDDEN
    inv = tl.rsqrt(var + EPS)
    weight = tl.load(WEIGHT + stream * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    out_base = stream * OUT_STREAM + row * OUT_ROW + cols
    tl.store(OUT + out_base, _round_bf16(weight * (inv * x)), mask=mask)


def engram_query_norm(hidden_streams: torch.Tensor, weight: torch.Tensor,
                      out: torch.Tensor | None = None, *, eps: float = 1e-5) -> torch.Tensor:
    """Fused per-stream query RMSNorm over ``hidden_streams [tokens, 4, hidden]``.

    Writes stream-major ``out [4, tokens, hidden]`` (``query_normed_all``) in one
    launch. Fused Triton kernel on CUDA (and under ``TRITON_INTERPRET=1``); the
    pure-torch form is the CPU fallback and test oracle.
    """
    tokens, streams, width = (int(d) for d in hidden_streams.shape)
    if out is None:
        out = torch.empty((streams, tokens, width), dtype=torch.bfloat16, device=hidden_streams.device)
    if not ((hidden_streams.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
            and hidden_streams.dtype == torch.bfloat16 and hidden_streams.stride(2) == 1
            and out.is_contiguous() and weight.is_contiguous()):
        out.copy_(engram_query_norm_torch(hidden_streams, weight, eps=eps))
        return out
    block = triton.next_power_of_2(width)
    torch.library.wrap_triton(_engram_query_norm_kernel)[(tokens, streams)](
        hidden_streams, weight, out, tokens,
        HIDDEN=width, BLOCK=block, EPS=float(eps),
        IN_ROW=int(hidden_streams.stride(0)), IN_STREAM=int(hidden_streams.stride(1)),
        OUT_STREAM=int(out.stride(0)), OUT_ROW=int(out.stride(1)), num_warps=4)
    return out


def engram_query_norm_torch(hidden_streams: torch.Tensor, weight: torch.Tensor,
                            *, eps: float = 1e-5) -> torch.Tensor:
    """Pure-torch reference for :func:`engram_query_norm` (``[4, tokens, hidden]``)."""
    x = hidden_streams.to(torch.bfloat16).float()
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    y = (weight.to(torch.bfloat16).float().unsqueeze(0) * (inv * x)).to(torch.bfloat16)
    return y.transpose(0, 1).contiguous()


class PreparedHy41Engram:
    """Engram residual over the Triton n-gram lookup plus prepared projections/norms.

    The pure-torch steps (FP8 round-trip, per-head RMSNorm96, sqrt gate, branch
    scales) stay explicit so the parity reference and the prepared path share
    the same arithmetic; the 16x96 K=4 MUL1 table lookup runs the n-gram hash
    and dequant kernels.
    """

    def __init__(self, weights: Hy41EngramWeights, tokens: int, *, session, name: str, workspace,
                 examples=None, eps: float = ENG_RMS_EPS):
        from hyperflare_recipes.components.linear import prepare_projection
        from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
        from ignition.preparation.examples import declaration_tensor

        self.weights, self.tokens, self.eps = weights, int(tokens), float(eps)
        hidden = int(weights.branch_scales.shape[1])
        self.hidden, self.streams = hidden, int(weights.branch_scales.shape[0])
        device = weights.key_proj.device

        def buf(role, *shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, f"hy41.engram.{role}", (self.tokens, *shape), dtype, device)

        self.head_norm = weights.head_norm.to(torch.float32).contiguous()
        self.unified_pre_gamma = weights.unified_pre_gamma.to(torch.float32).contiguous()
        self.branch_scales = weights.branch_scales.to(torch.float32).contiguous()
        self.all_live = declaration_tensor(
            examples, "hy41.engram.all_live", (self.tokens,), torch.int8, device)
        self.all_live.fill_(1)
        self.concat = buf("concat", 16 * ENGRAM_TABLE_HEAD_DIM)
        self.value_buf = buf("value", hidden)
        self.out_streams = buf("out", self.streams, hidden)
        self.value_projection = prepare_projection(
            self.concat, weights.value_proj.to(torch.bfloat16).contiguous(), self.value_buf,
            bias=weights.value_bias.to(torch.bfloat16).contiguous(),
            session=session, name=f"{name}.engram.value", workspace=workspace)
        self.key_src = tuple(buf(f"key_src{stream}", hidden) for stream in range(self.streams))
        self.key_normed_all = declaration_tensor(
            examples, "hy41.engram.key_normed", (self.streams, self.tokens, hidden), torch.bfloat16, device)
        self.query_normed_all = declaration_tensor(
            examples, "hy41.engram.query_normed", (self.streams, self.tokens, hidden), torch.bfloat16, device)
        self.key_normed = tuple(self.key_normed_all[stream] for stream in range(self.streams))
        self.query_weight = weights.norm_query.to(torch.bfloat16).contiguous()
        self.key_projections = tuple(
            prepare_projection(
                self.concat,
                weights.key_proj[stream * hidden:(stream + 1) * hidden].to(torch.bfloat16).contiguous(),
                self.key_src[stream],
                bias=weights.key_bias[stream * hidden:(stream + 1) * hidden].to(torch.bfloat16).contiguous(),
                session=session, name=f"{name}.engram.key{stream}", workspace=workspace)
            for stream in range(self.streams))
        self.key_norms = tuple(
            PreparedTorchRMSNorm(self.key_src[stream],
                                 weights.norm_key[stream].to(torch.bfloat16).contiguous(),
                                 self.key_normed[stream], eps=eps, session=session,
                                 name=f"{name}.engram.norm_key{stream}")
            for stream in range(self.streams))

    def default_history(self, tokens: int | None = None, device=None) -> torch.Tensor:
        """Fresh-sequence history: the RAW pad token id (``_lookup_windows`` maps it once)."""
        count = self.tokens if tokens is None else int(tokens)
        return torch.full((count, 2), int(self.weights.table.raw_pad_id), dtype=torch.int64,
                          device=device)

    def __call__(self, hidden_streams: torch.Tensor, input_ids: torch.Tensor, *,
                 history: torch.Tensor | None = None, position_mask: torch.Tensor | None = None) -> torch.Tensor:
        tokens, hidden = self.tokens, self.hidden
        table = self.weights.table
        device = input_ids.device
        if history is None:
            history = self.default_history(tokens, device)
        # Per-token 3-token window [current, prev1, prev2] (v0=current first, as
        # build_ngram_windows and the n-gram hash kernel expect).
        history = history.to(device)
        windows = torch.cat((input_ids.view(tokens, 1), history[:, 1:2], history[:, 0:1]),
                            dim=1).to(torch.int64).contiguous()
        lookup = _lookup_windows(table, windows)
        info = torch.finfo(torch.float8_e4m3fn)
        torch.library.wrap_triton(_engram_fp8_head_norm_kernel)[(tokens,)](
            lookup, self.head_norm, self.concat, tokens,
            DIM=16 * ENGRAM_TABLE_HEAD_DIM, HEADS=16, HEAD_DIM=ENGRAM_TABLE_HEAD_DIM,
            HEAD_PAD=128, BLOCK_HEADS=16, EPS=self.eps, FP8_MAX=float(info.max), num_warps=8)
        self.value_projection(self.concat)
        for stream in range(self.streams):
            self.key_projections[stream](self.concat)
            self.key_norms[stream](self.key_src[stream])
        engram_query_norm(hidden_streams, self.query_weight, self.query_normed_all, eps=self.eps)
        out = self.out_streams
        block = triton.next_power_of_2(hidden)
        # Triton loads of a torch.bool pointer are bit-addressed and fault (CUDA IMA
        # on the first v3 request); pass a byte tensor and compare != 0 in the kernel.
        raw_mask = self.all_live if position_mask is None else position_mask
        mask = raw_mask.to(torch.int8) if raw_mask.dtype == torch.bool else raw_mask.contiguous()
        # (cast, not .view: Inductor codegens a bool->int8 view as tl.int8 bitcast=True,
        # which Triton rejects: "Cannot bitcast data-type of size 1 to data-type of size 8")
        torch.library.wrap_triton(_engram_gate_scatter_kernel)[(tokens, self.streams)](
            self.value_buf, self.key_normed_all, self.query_normed_all, hidden_streams,
            mask, self.unified_pre_gamma, self.branch_scales, out,
            tokens, HIDDEN=hidden, BLOCK=block, EPS=self.eps,
            INV_SQRT_HIDDEN=float(hidden ** -0.5), num_warps=8)
        return out


class PreparedHy41DenseMLP:
    """Layer-0 dense SwiGLU MLP plus its post sandwich norm."""

    def __init__(self, weights: Hy41DenseMLPWeights, source: torch.Tensor, *, session, name: str, workspace,
                 examples=None, eps: float = 1e-5):
        from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
        from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
        from hyperflare_recipes.components.weights import MLPWeights
        from ignition.preparation.examples import declaration_tensor

        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        device = source.device

        def buf(role, *shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, f"hy41.dense_mlp.{role}", (tokens, *shape), dtype, device)

        gate, up, down = weights.gate, weights.up, weights.down
        # The fused gate/up weight is built once at load time and shared by every
        # target-decoder graph; only raw-tensor reference bundles fuse here.
        if weights.gate_up is not None:
            gate_up = weights.gate_up
            intermediate = _weight_shape(gate_up)[0] // 2
        else:
            intermediate = _weight_shape(gate)[0]
            gate_up = _gate_up_weight(gate, up, intermediate)
        self.scratch = MLPScratch(buf("gate_up", 2 * intermediate), buf("intermediate", intermediate),
                                  buf("output", hidden))
        self.mlp = PreparedMLP(
            source, MLPWeights(gate_up=gate_up,
                               down=down.to(torch.bfloat16).contiguous() if isinstance(down, torch.Tensor) else down),
            self.scratch.gate_up, self.scratch.intermediate, self.scratch.output,
            session=session, name=name + ".dense_mlp", workspace=workspace,
            swiglu_limit=float("inf"), round_silu=False)
        self.norm_out = buf("norm_out", hidden)
        self.post_fc2_norm = PreparedTorchRMSNorm(
            self.scratch.output, weights.post_fc2_norm.to(torch.bfloat16).contiguous(), self.norm_out,
            eps=eps, session=session, name=name + ".post_fc2_norm")

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        self.mlp(source)
        self.post_fc2_norm(self.scratch.output)
        return self.norm_out


class _Hy41DeclarationBuffers:
    """Declaration-arena buffer adapter for ``RouterScratch.allocate``.

    ``RouterScratch.allocate`` calls ``buffers.zeros(shape, dtype)``; routing it
    through ``declaration_tensor`` keeps the selected-logit/ID/weight scratch in
    the declaration arena (and the reported byte budget) instead of allocating
    per-layer eager tensors outside it.  The role is derived from the layer
    ``name`` so layers do not alias one another's buffers.
    """

    def __init__(self, examples, role: str, device):
        self.examples, self.role, self.device = examples, role, device
        self._counter = 0

    def zeros(self, shape, dtype):
        self._counter += 1
        from ignition.preparation.examples import declaration_tensor

        return declaration_tensor(self.examples, f"{self.role}.{self._counter}",
                                  tuple(shape), dtype, self.device)


class PreparedHy41LatentMoE:
    """Prepared LatentMoE: FP32 router, routed MUL1 experts at latent width, shared expert, combine norm.

    The router projects the full-width block input to FP32 logits and runs the
    sigmoid/router-bias top-k; routed experts consume ``pre_expert(hidden)`` at
    the 1536-wide latent and return through ``post_expert``; the shared expert
    reads the full-width input; ``combine_output_norm`` closes the block.
    """

    def __init__(self, weights: Hy41MoEWeights, source: torch.Tensor, *, experts_weights, session, name: str,
                 workspace, examples=None, eps: float = 1e-5, top_k: int | None = None,
                 overlap: bool = False):
        from hyperflare_recipes.components.linear import prepare_projection
        from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
        from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
        from hyperflare_recipes.components.weights import MLPWeights
        from ignition.preparation.examples import declaration_tensor

        tokens, hidden = int(source.shape[0]), int(source.shape[1])
        latent = _weight_shape(weights.pre_expert)[0]
        num_experts = _weight_shape(weights.router_weight)[0]
        top_k = min(16, num_experts) if top_k is None else int(top_k)
        self.tokens, self.hidden, self.latent = tokens, hidden, latent
        device = source.device

        def buf(role, *shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, f"hy41.moe.{role}", (tokens, *shape), dtype, device)

        self.logits = buf("logits", num_experts, dtype=torch.float32)
        self.router_projection = prepare_projection(
            source, weights.router_weight.to(torch.bfloat16).contiguous(), self.logits,
            session=session, name=name + ".router", workspace=workspace)
        self.routes = RouterScratch.allocate(
            tokens, device, experts=num_experts, top_k=top_k,
            buffers=_Hy41DeclarationBuffers(examples, f"{name}.routes", device))
        self.router = PreparedRouter(
            self.logits, self.routes, session=session, name=name + ".route",
            score_func="sigmoid", renormalize=True, routed_scaling_factor=weights.routed_scaling_factor,
            correction_bias=weights.correction_bias.to(torch.float32).contiguous())
        self.routed_in = buf("routed_in", latent)
        self.pre_expert = prepare_projection(
            source, weights.pre_expert, self.routed_in, session=session,
            name=name + ".pre_expert", workspace=workspace)
        self.routed_out = buf("routed_out", latent)
        self.experts = PreparedRoutedExperts(
            self.routed_in, experts_weights, self.routes.ids, self.routes.weights, self.routed_out,
            session=session, name=name + ".experts", workspace=workspace,
            router_plan=self.router.plan)
        self.posted = buf("posted", hidden)
        self.post_expert = prepare_projection(
            self.routed_out, weights.post_expert, self.posted, session=session,
            name=name + ".post_expert", workspace=workspace)

        gate, up, down = weights.shared
        if weights.shared_gate_up is not None:
            shared_gate_up = weights.shared_gate_up
            intermediate = _weight_shape(shared_gate_up)[0] // 2
        else:
            intermediate = _weight_shape(gate)[0]
            shared_gate_up = _gate_up_weight(gate, up, intermediate)
        self.shared_scratch = MLPScratch(buf("shared_gate_up", 2 * intermediate),
                                         buf("shared_inter", intermediate), buf("shared_out", hidden))
        self.shared = PreparedMLP(
            source, MLPWeights(gate_up=shared_gate_up,
                               down=down.to(torch.bfloat16).contiguous() if isinstance(down, torch.Tensor) else down),
            self.shared_scratch.gate_up, self.shared_scratch.intermediate, self.shared_scratch.output,
            session=session, name=name + ".shared", workspace=workspace,
            swiglu_limit=float("inf"), round_silu=False)
        self.out = buf("out", hidden)
        self.combine_weight = weights.combine_output_norm.to(torch.bfloat16).contiguous()
        self.eps = float(eps)
        self.concurrent_shared = None
        # Canonical schedule names (mirrors expert_overlap.default_shared_expert_schedule,
        # which the pinned component tree predates).
        self.shared_expert_schedule = "serial"
        if overlap:
            from ignition.preparation.scratch import ScratchArena
            from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert

            if not isinstance(workspace, ScratchArena) or not workspace.overlap:
                raise ValueError(
                    "Hy4.1 shared-expert overlap requires an overlap-enabled ScratchArena workspace"
                )
            if tokens <= 256:
                defer_launch = tokens == 1
                # Only the plans that execute while the shared MLP is forked on
                # the auxiliary stream: route top-k, pre_expert, routed experts,
                # and post_expert (router_projection finishes before ``start``).
                parallel_plans = tuple(plan for plan in (
                    getattr(self.router, "plan", None),
                    getattr(self.pre_expert, "plan", None),
                    getattr(self.experts, "plan", None),
                    getattr(self.post_expert, "plan", None),
                ) if plan is not None)
                self.concurrent_shared = ConcurrentSharedExpert(
                    self.shared, parallel_plans=parallel_plans, session=session,
                    workspace=workspace, defer_launch=defer_launch)
                self.shared_expert_schedule = (
                    "overlap_deferred" if defer_launch else "overlap_immediate")

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        self.router_projection(source)
        overlap = self.concurrent_shared
        pending = None if overlap is None else overlap.start(source, anchors=(self.logits,))
        self.router(self.logits)
        self.pre_expert(source)
        self.experts()
        self.post_expert(self.routed_out)
        if overlap is None:
            shared_out = self.shared(source)
        else:
            # Two contracts for ConcurrentSharedExpert:
            #  * functional mode (``outputs is None``): start() returns a
            #    PendingSharedExpert and finish(pending, routed) joins it;
            #  * eager/non-functional mode (the pinned component's default):
            #    start() launches on the auxiliary stream inline and returns
            #    None, and finish(source, routed) expects the input tensor as
            #    its first argument (it reads ``source.device`` and, for
            #    defer_launch, reruns the shared MLP from ``source``).
            # Passing ``source`` when no pending was returned satisfies both.
            shared_out = overlap.finish(source if pending is None else pending, self.posted)
        return combine_norm(self.posted, shared_out, self.combine_weight, self.out, eps=self.eps)
