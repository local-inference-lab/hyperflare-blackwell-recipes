# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact PLE row delivery and prepared n-gram residual contribution."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from dataclasses import dataclass, fields

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from b12x.preparation import PreparationSession
from b12x.sequence import ple_embedding, short_conv
from b12x.sequence.short_conv import short_conv_out
from safetensors import safe_open

from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.recurrent import prepare_sequence_binding
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from ignition.progress import phase
from .checkpoint_schema import PLE_PREFIX, TEXT_PREFIX
from .geometry import QWEN38_GEOMETRY
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import register_finalizer

PLE_LAYER_PREFIX = f"{TEXT_PREFIX}.layers.1.ple"
TABLE_ROWS = 320001536
ROWS_PER_PLANE = 2500012
TABLE_BYTES = TABLE_ROWS * 90
# Bind the fixed SM120 launch configuration to the kernels via a single-Config autotune decorator
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_PLE_KERNEL_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_PLE_MAX_INLINE_SEQS = 512


def _launch_device_context(device, tensor):
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return nullcontext()
    return cuda_device_context(device, tensor=tensor)


def _supports_fused_ple_triton(
    mode: str,
    device: torch.device,
    sequences: int,
    *,
    allow_fused_triton: bool,
    hidden_size: int,
) -> bool:
    return (
        allow_fused_triton
        and hidden_size > 0
        and hidden_size % 512 == 0
        and mode == "prefill"
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        and 0 < sequences <= _PLE_MAX_INLINE_SEQS
    )


def _ple_norm_gains(module: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retain one FP32 gain triple for every prepared use of an immutable PLE module."""
    gains = getattr(module, "_flare_ple_norm_gains", None)
    if gains is None or gains[0].device != module.norm_key.weight.device:
        gains = (
            persistent_copy((1.0 + module.norm_key.weight.detach().float()).contiguous()),
            persistent_copy((1.0 + module.norm_query.weight.detach().float()).contiguous()),
            persistent_copy((1.0 + module.norm_conv.weight.detach().float()).contiguous()),
        )
        module._flare_ple_norm_gains = gains
    return gains


@triton.autotune(configs=[_PLE_KERNEL_CONFIG], key=[])
@triton.jit
def _ple_gate_norm_512(
    KEY,
    VALUE,
    SOURCE,
    W_KEY,
    W_QUERY,
    W_CONV,
    Q_START,
    CONV_SLOTS,
    NUM_SEQS,
    NUM_TOKENS,
    SIG_GATE,
    NORMALIZED,
    EPS_K: tl.constexpr,
    EPS_Q: tl.constexpr,
    EPS_C: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    SEQ_BLOCK: tl.constexpr,
    EVICT_IO: tl.constexpr,
    H: tl.constexpr,
):
    """Fused PLE group-RMSNorm (key/query), BF16 dot-gate, value gating, conv-norm, and live mask.

    Writes compact ``SIG_GATE`` ``[tokens, 4]`` (using ``-1.0`` as the inactive-row sentinel)
    and ``NORMALIZED`` ``[tokens, 4 * H]``, avoiding materializing the intermediate ``gated``
    buffer before ``short_conv``. ``NORMALIZED`` stores use normal LRU placement so
    immediately following ``short_conv`` reads hit L2 when capacity allows.
    """
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // 4
    stream = pid % 4
    k = tl.arange(0, 512)
    s_base = (tok * 4 + stream) * H
    g_base = stream * H
    val_base = tok * H

    num_seqs = tl.load(NUM_SEQS)
    num_tokens = tl.load(NUM_TOKENS)
    tok_i32 = tok.to(tl.int32)
    if MAX_SEQS == 1:
        start0 = tl.load(Q_START)
        end0 = tl.load(Q_START + 1)
        slot0 = tl.load(CONV_SLOTS)
        is_live = (
            (tok_i32 >= start0)
            & (tok_i32 < end0)
            & (num_seqs > 0)
            & (slot0 >= 0)
            & (tok_i32 < num_tokens)
        )
    else:
        s = tl.arange(0, SEQ_BLOCK)
        sm = s < MAX_SEQS
        starts = tl.load(Q_START + s, mask=sm, other=0)
        ends = tl.load(Q_START + s + 1, mask=sm, other=0)
        slots = tl.load(CONV_SLOTS + s, mask=sm, other=-1)
        is_live = tl.sum(
            (
                (tok_i32 >= starts)
                & (tok_i32 < ends)
                & (s < num_seqs)
                & (slots >= 0)
                & (tok_i32 < num_tokens)
                & sm
            ).to(tl.int32),
            axis=0,
        ) > 0

    if not is_live:
        tl.store(SIG_GATE + tok * 4 + stream, tl.full((), -1.0, dtype=tl.bfloat16))
        z = tl.zeros((512,), dtype=tl.bfloat16)
        for off in tl.static_range(0, H, 512):
            tl.store(NORMALIZED + s_base + off + k, z)
        return

    sqrt_h: tl.constexpr = H ** 0.5
    if H == 2560:
        if EVICT_IO:
            k0 = tl.load(KEY + s_base + k, eviction_policy="evict_first").to(tl.float32)
            k1 = tl.load(KEY + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            k2 = tl.load(KEY + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            k3 = tl.load(KEY + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
            k4 = tl.load(KEY + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            k0 = tl.load(KEY + s_base + k).to(tl.float32)
            k1 = tl.load(KEY + s_base + 512 + k).to(tl.float32)
            k2 = tl.load(KEY + s_base + 1024 + k).to(tl.float32)
            k3 = tl.load(KEY + s_base + 1536 + k).to(tl.float32)
            k4 = tl.load(KEY + s_base + 2048 + k).to(tl.float32)
        sq_k = tl.sum(tl.fma(k4, k4, tl.fma(k3, k3, tl.fma(k2, k2, tl.fma(k1, k1, k0 * k0)))), axis=0)
        inv_k = tl.rsqrt(tl.fma(sq_k, 1.0 / H, EPS_K))
        kn0 = (k0 * inv_k * tl.load(W_KEY + g_base + k)).to(tl.bfloat16).to(tl.float32)
        kn1 = (k1 * inv_k * tl.load(W_KEY + g_base + 512 + k)).to(tl.bfloat16).to(tl.float32)
        kn2 = (k2 * inv_k * tl.load(W_KEY + g_base + 1024 + k)).to(tl.bfloat16).to(tl.float32)
        kn3 = (k3 * inv_k * tl.load(W_KEY + g_base + 1536 + k)).to(tl.bfloat16).to(tl.float32)
        kn4 = (k4 * inv_k * tl.load(W_KEY + g_base + 2048 + k)).to(tl.bfloat16).to(tl.float32)

        if EVICT_IO:
            q0 = tl.load(SOURCE + s_base + k, eviction_policy="evict_first").to(tl.float32)
            q1 = tl.load(SOURCE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            q2 = tl.load(SOURCE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            q3 = tl.load(SOURCE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
            q4 = tl.load(SOURCE + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            q0 = tl.load(SOURCE + s_base + k).to(tl.float32)
            q1 = tl.load(SOURCE + s_base + 512 + k).to(tl.float32)
            q2 = tl.load(SOURCE + s_base + 1024 + k).to(tl.float32)
            q3 = tl.load(SOURCE + s_base + 1536 + k).to(tl.float32)
            q4 = tl.load(SOURCE + s_base + 2048 + k).to(tl.float32)
        sq_q = tl.sum(tl.fma(q4, q4, tl.fma(q3, q3, tl.fma(q2, q2, tl.fma(q1, q1, q0 * q0)))), axis=0)
        inv_q = tl.rsqrt(tl.fma(sq_q, 1.0 / H, EPS_Q))
        qn0 = (q0 * inv_q * tl.load(W_QUERY + g_base + k)).to(tl.bfloat16).to(tl.float32)
        qn1 = (q1 * inv_q * tl.load(W_QUERY + g_base + 512 + k)).to(tl.bfloat16).to(tl.float32)
        qn2 = (q2 * inv_q * tl.load(W_QUERY + g_base + 1024 + k)).to(tl.bfloat16).to(tl.float32)
        qn3 = (q3 * inv_q * tl.load(W_QUERY + g_base + 1536 + k)).to(tl.bfloat16).to(tl.float32)
        qn4 = (q4 * inv_q * tl.load(W_QUERY + g_base + 2048 + k)).to(tl.bfloat16).to(tl.float32)

        dot = tl.sum(
            (kn0 * qn0).to(tl.bfloat16).to(tl.float32)
            + (kn1 * qn1).to(tl.bfloat16).to(tl.float32)
            + (kn2 * qn2).to(tl.bfloat16).to(tl.float32)
            + (kn3 * qn3).to(tl.bfloat16).to(tl.float32)
            + (kn4 * qn4).to(tl.bfloat16).to(tl.float32),
            axis=0,
        ).to(tl.bfloat16).to(tl.float32)
        gate = (dot / sqrt_h).to(tl.bfloat16).to(tl.float32)
        is_nan = gate != gate
        sign = tl.where(is_nan, gate, tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0)))
        clamped = tl.where(is_nan, gate, tl.maximum(tl.abs(gate), 1e-6)).to(tl.bfloat16).to(tl.float32)
        gate_s = (tl.sqrt(clamped).to(tl.bfloat16).to(tl.float32) * sign).to(tl.bfloat16).to(tl.float32)
        sig_bf16 = tl.sigmoid(gate_s).to(tl.bfloat16)
        tl.store(SIG_GATE + tok * 4 + stream, sig_bf16)
        sig = sig_bf16.to(tl.float32)

        g0 = (sig * tl.load(VALUE + val_base + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = (sig * tl.load(VALUE + val_base + 512 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = (sig * tl.load(VALUE + val_base + 1024 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = (sig * tl.load(VALUE + val_base + 1536 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g4 = (sig * tl.load(VALUE + val_base + 2048 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

        sq_c = tl.sum(tl.fma(g4, g4, tl.fma(g3, g3, tl.fma(g2, g2, tl.fma(g1, g1, g0 * g0)))), axis=0)
        inv_c = tl.rsqrt(tl.fma(sq_c, 1.0 / H, EPS_C))
        n0 = (g0 * inv_c * tl.load(W_CONV + g_base + k)).to(tl.bfloat16)
        n1 = (g1 * inv_c * tl.load(W_CONV + g_base + 512 + k)).to(tl.bfloat16)
        n2 = (g2 * inv_c * tl.load(W_CONV + g_base + 1024 + k)).to(tl.bfloat16)
        n3 = (g3 * inv_c * tl.load(W_CONV + g_base + 1536 + k)).to(tl.bfloat16)
        n4 = (g4 * inv_c * tl.load(W_CONV + g_base + 2048 + k)).to(tl.bfloat16)

        tl.store(NORMALIZED + s_base + k, n0)
        tl.store(NORMALIZED + s_base + 512 + k, n1)
        tl.store(NORMALIZED + s_base + 1024 + k, n2)
        tl.store(NORMALIZED + s_base + 1536 + k, n3)
        tl.store(NORMALIZED + s_base + 2048 + k, n4)
    elif H == 2048:
        if EVICT_IO:
            k0 = tl.load(KEY + s_base + k, eviction_policy="evict_first").to(tl.float32)
            k1 = tl.load(KEY + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            k2 = tl.load(KEY + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            k3 = tl.load(KEY + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            k0 = tl.load(KEY + s_base + k).to(tl.float32)
            k1 = tl.load(KEY + s_base + 512 + k).to(tl.float32)
            k2 = tl.load(KEY + s_base + 1024 + k).to(tl.float32)
            k3 = tl.load(KEY + s_base + 1536 + k).to(tl.float32)
        sq_k = tl.sum(tl.fma(k3, k3, tl.fma(k2, k2, tl.fma(k1, k1, k0 * k0))), axis=0)
        inv_k = tl.rsqrt(tl.fma(sq_k, 1.0 / H, EPS_K))
        kn0 = (k0 * inv_k * tl.load(W_KEY + g_base + k)).to(tl.bfloat16).to(tl.float32)
        kn1 = (k1 * inv_k * tl.load(W_KEY + g_base + 512 + k)).to(tl.bfloat16).to(tl.float32)
        kn2 = (k2 * inv_k * tl.load(W_KEY + g_base + 1024 + k)).to(tl.bfloat16).to(tl.float32)
        kn3 = (k3 * inv_k * tl.load(W_KEY + g_base + 1536 + k)).to(tl.bfloat16).to(tl.float32)

        if EVICT_IO:
            q0 = tl.load(SOURCE + s_base + k, eviction_policy="evict_first").to(tl.float32)
            q1 = tl.load(SOURCE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            q2 = tl.load(SOURCE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            q3 = tl.load(SOURCE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            q0 = tl.load(SOURCE + s_base + k).to(tl.float32)
            q1 = tl.load(SOURCE + s_base + 512 + k).to(tl.float32)
            q2 = tl.load(SOURCE + s_base + 1024 + k).to(tl.float32)
            q3 = tl.load(SOURCE + s_base + 1536 + k).to(tl.float32)
        sq_q = tl.sum(tl.fma(q3, q3, tl.fma(q2, q2, tl.fma(q1, q1, q0 * q0))), axis=0)
        inv_q = tl.rsqrt(tl.fma(sq_q, 1.0 / H, EPS_Q))
        qn0 = (q0 * inv_q * tl.load(W_QUERY + g_base + k)).to(tl.bfloat16).to(tl.float32)
        qn1 = (q1 * inv_q * tl.load(W_QUERY + g_base + 512 + k)).to(tl.bfloat16).to(tl.float32)
        qn2 = (q2 * inv_q * tl.load(W_QUERY + g_base + 1024 + k)).to(tl.bfloat16).to(tl.float32)
        qn3 = (q3 * inv_q * tl.load(W_QUERY + g_base + 1536 + k)).to(tl.bfloat16).to(tl.float32)

        dot = tl.sum(
            (kn0 * qn0).to(tl.bfloat16).to(tl.float32)
            + (kn1 * qn1).to(tl.bfloat16).to(tl.float32)
            + (kn2 * qn2).to(tl.bfloat16).to(tl.float32)
            + (kn3 * qn3).to(tl.bfloat16).to(tl.float32),
            axis=0,
        ).to(tl.bfloat16).to(tl.float32)
        gate = (dot / sqrt_h).to(tl.bfloat16).to(tl.float32)
        is_nan = gate != gate
        sign = tl.where(is_nan, gate, tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0)))
        clamped = tl.where(is_nan, gate, tl.maximum(tl.abs(gate), 1e-6)).to(tl.bfloat16).to(tl.float32)
        gate_s = (tl.sqrt(clamped).to(tl.bfloat16).to(tl.float32) * sign).to(tl.bfloat16).to(tl.float32)
        sig_bf16 = tl.sigmoid(gate_s).to(tl.bfloat16)
        tl.store(SIG_GATE + tok * 4 + stream, sig_bf16)
        sig = sig_bf16.to(tl.float32)

        g0 = (sig * tl.load(VALUE + val_base + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = (sig * tl.load(VALUE + val_base + 512 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = (sig * tl.load(VALUE + val_base + 1024 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = (sig * tl.load(VALUE + val_base + 1536 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

        sq_c = tl.sum(tl.fma(g3, g3, tl.fma(g2, g2, tl.fma(g1, g1, g0 * g0))), axis=0)
        inv_c = tl.rsqrt(tl.fma(sq_c, 1.0 / H, EPS_C))
        n0 = (g0 * inv_c * tl.load(W_CONV + g_base + k)).to(tl.bfloat16)
        n1 = (g1 * inv_c * tl.load(W_CONV + g_base + 512 + k)).to(tl.bfloat16)
        n2 = (g2 * inv_c * tl.load(W_CONV + g_base + 1024 + k)).to(tl.bfloat16)
        n3 = (g3 * inv_c * tl.load(W_CONV + g_base + 1536 + k)).to(tl.bfloat16)

        tl.store(NORMALIZED + s_base + k, n0)
        tl.store(NORMALIZED + s_base + 512 + k, n1)
        tl.store(NORMALIZED + s_base + 1024 + k, n2)
        tl.store(NORMALIZED + s_base + 1536 + k, n3)
    else:
        sq_k_vec = tl.zeros((512,), dtype=tl.float32)
        sq_q_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            kv = tl.load(KEY + s_base + off + k).to(tl.float32)
            qv = tl.load(SOURCE + s_base + off + k).to(tl.float32)
            sq_k_vec = tl.fma(kv, kv, sq_k_vec)
            sq_q_vec = tl.fma(qv, qv, sq_q_vec)
        inv_k = tl.rsqrt(tl.fma(tl.sum(sq_k_vec, axis=0), 1.0 / H, EPS_K))
        inv_q = tl.rsqrt(tl.fma(tl.sum(sq_q_vec, axis=0), 1.0 / H, EPS_Q))

        dot_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            if EVICT_IO:
                kv = tl.load(KEY + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
                qv = tl.load(SOURCE + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                kv = tl.load(KEY + s_base + off + k).to(tl.float32)
                qv = tl.load(SOURCE + s_base + off + k).to(tl.float32)
            kn = (kv * inv_k * tl.load(W_KEY + g_base + off + k)).to(tl.bfloat16).to(tl.float32)
            qn = (qv * inv_q * tl.load(W_QUERY + g_base + off + k)).to(tl.bfloat16).to(tl.float32)
            dot_vec += (kn * qn).to(tl.bfloat16).to(tl.float32)
        dot = tl.sum(dot_vec, axis=0).to(tl.bfloat16).to(tl.float32)
        gate = (dot / sqrt_h).to(tl.bfloat16).to(tl.float32)
        is_nan = gate != gate
        sign = tl.where(is_nan, gate, tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0)))
        clamped = tl.where(is_nan, gate, tl.maximum(tl.abs(gate), 1e-6)).to(tl.bfloat16).to(tl.float32)
        gate_s = (tl.sqrt(clamped).to(tl.bfloat16).to(tl.float32) * sign).to(tl.bfloat16).to(tl.float32)
        sig_bf16 = tl.sigmoid(gate_s).to(tl.bfloat16)
        tl.store(SIG_GATE + tok * 4 + stream, sig_bf16)
        sig = sig_bf16.to(tl.float32)

        sq_c_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            gv = (sig * tl.load(VALUE + val_base + off + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            sq_c_vec = tl.fma(gv, gv, sq_c_vec)
        inv_c = tl.rsqrt(tl.fma(tl.sum(sq_c_vec, axis=0), 1.0 / H, EPS_C))
        for off in tl.static_range(0, H, 512):
            gv = (sig * tl.load(VALUE + val_base + off + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            nv = (gv * inv_c * tl.load(W_CONV + g_base + off + k)).to(tl.bfloat16)
            tl.store(NORMALIZED + s_base + off + k, nv)


@triton.autotune(configs=[_PLE_KERNEL_CONFIG], key=[])
@triton.jit
def _ple_combine_output_512(
    RESIDUAL,
    CONVOLVED,
    VALUE,
    SIG_GATE,
    NORM_GAIN,
    OUT,
    NEXT_NORM,
    ADD_RESIDUAL: tl.constexpr,
    EMIT_NORM: tl.constexpr,
    NORM_EPS: tl.constexpr,
    EVICT_IO: tl.constexpr,
    H: tl.constexpr,
):
    """Combine rank-1 gated PLE values with short-conv output, optional residual add, and next norm."""
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // 4
    stream = pid % 4
    k = tl.arange(0, 512)
    s_base = (tok * 4 + stream) * H
    val_base = tok * H
    g_base = stream * H

    sig = tl.load(SIG_GATE + tok * 4 + stream).to(tl.float32)
    if H == 2560:
        if sig != -1.0:
            g0 = (sig * tl.load(VALUE + val_base + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g1 = (sig * tl.load(VALUE + val_base + 512 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g2 = (sig * tl.load(VALUE + val_base + 1024 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g3 = (sig * tl.load(VALUE + val_base + 1536 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g4 = (sig * tl.load(VALUE + val_base + 2048 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        else:
            g0 = tl.zeros((512,), dtype=tl.float32)
            g1 = tl.zeros((512,), dtype=tl.float32)
            g2 = tl.zeros((512,), dtype=tl.float32)
            g3 = tl.zeros((512,), dtype=tl.float32)
            g4 = tl.zeros((512,), dtype=tl.float32)

        if EVICT_IO:
            c0 = tl.load(CONVOLVED + s_base + k, eviction_policy="evict_first").to(tl.float32)
            c1 = tl.load(CONVOLVED + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            c2 = tl.load(CONVOLVED + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            c3 = tl.load(CONVOLVED + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
            c4 = tl.load(CONVOLVED + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            c0 = tl.load(CONVOLVED + s_base + k).to(tl.float32)
            c1 = tl.load(CONVOLVED + s_base + 512 + k).to(tl.float32)
            c2 = tl.load(CONVOLVED + s_base + 1024 + k).to(tl.float32)
            c3 = tl.load(CONVOLVED + s_base + 1536 + k).to(tl.float32)
            c4 = tl.load(CONVOLVED + s_base + 2048 + k).to(tl.float32)

        p0 = (g0 + c0).to(tl.bfloat16)
        p1 = (g1 + c1).to(tl.bfloat16)
        p2 = (g2 + c2).to(tl.bfloat16)
        p3 = (g3 + c3).to(tl.bfloat16)
        p4 = (g4 + c4).to(tl.bfloat16)

        if ADD_RESIDUAL:
            if EVICT_IO:
                r0 = (tl.load(RESIDUAL + s_base + k, eviction_policy="evict_first").to(tl.float32) + p0.to(tl.float32)).to(tl.bfloat16)
                r1 = (tl.load(RESIDUAL + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32) + p1.to(tl.float32)).to(tl.bfloat16)
                r2 = (tl.load(RESIDUAL + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32) + p2.to(tl.float32)).to(tl.bfloat16)
                r3 = (tl.load(RESIDUAL + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32) + p3.to(tl.float32)).to(tl.bfloat16)
                r4 = (tl.load(RESIDUAL + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32) + p4.to(tl.float32)).to(tl.bfloat16)
            else:
                r0 = (tl.load(RESIDUAL + s_base + k).to(tl.float32) + p0.to(tl.float32)).to(tl.bfloat16)
                r1 = (tl.load(RESIDUAL + s_base + 512 + k).to(tl.float32) + p1.to(tl.float32)).to(tl.bfloat16)
                r2 = (tl.load(RESIDUAL + s_base + 1024 + k).to(tl.float32) + p2.to(tl.float32)).to(tl.bfloat16)
                r3 = (tl.load(RESIDUAL + s_base + 1536 + k).to(tl.float32) + p3.to(tl.float32)).to(tl.bfloat16)
                r4 = (tl.load(RESIDUAL + s_base + 2048 + k).to(tl.float32) + p4.to(tl.float32)).to(tl.bfloat16)
        else:
            r0, r1, r2, r3, r4 = p0, p1, p2, p3, p4

        if EVICT_IO:
            tl.store(OUT + s_base + k, r0, eviction_policy="evict_first")
            tl.store(OUT + s_base + 512 + k, r1, eviction_policy="evict_first")
            tl.store(OUT + s_base + 1024 + k, r2, eviction_policy="evict_first")
            tl.store(OUT + s_base + 1536 + k, r3, eviction_policy="evict_first")
            tl.store(OUT + s_base + 2048 + k, r4, eviction_policy="evict_first")
        else:
            tl.store(OUT + s_base + k, r0)
            tl.store(OUT + s_base + 512 + k, r1)
            tl.store(OUT + s_base + 1024 + k, r2)
            tl.store(OUT + s_base + 1536 + k, r3)
            tl.store(OUT + s_base + 2048 + k, r4)

        if EMIT_NORM:
            f0 = r0.to(tl.float32)
            f1 = r1.to(tl.float32)
            f2 = r2.to(tl.float32)
            f3 = r3.to(tl.float32)
            f4 = r4.to(tl.float32)
            sq = tl.sum(tl.fma(f4, f4, tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0)))), axis=0)
            inv = tl.rsqrt(tl.fma(sq, 1.0 / H, NORM_EPS))
            tl.store(NEXT_NORM + s_base + k, (f0 * inv * tl.load(NORM_GAIN + g_base + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 512 + k, (f1 * inv * tl.load(NORM_GAIN + g_base + 512 + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 1024 + k, (f2 * inv * tl.load(NORM_GAIN + g_base + 1024 + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 1536 + k, (f3 * inv * tl.load(NORM_GAIN + g_base + 1536 + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 2048 + k, (f4 * inv * tl.load(NORM_GAIN + g_base + 2048 + k)).to(tl.bfloat16))
    elif H == 2048:
        if sig != -1.0:
            g0 = (sig * tl.load(VALUE + val_base + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g1 = (sig * tl.load(VALUE + val_base + 512 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g2 = (sig * tl.load(VALUE + val_base + 1024 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g3 = (sig * tl.load(VALUE + val_base + 1536 + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        else:
            g0 = tl.zeros((512,), dtype=tl.float32)
            g1 = tl.zeros((512,), dtype=tl.float32)
            g2 = tl.zeros((512,), dtype=tl.float32)
            g3 = tl.zeros((512,), dtype=tl.float32)

        if EVICT_IO:
            c0 = tl.load(CONVOLVED + s_base + k, eviction_policy="evict_first").to(tl.float32)
            c1 = tl.load(CONVOLVED + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)
            c2 = tl.load(CONVOLVED + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)
            c3 = tl.load(CONVOLVED + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)
        else:
            c0 = tl.load(CONVOLVED + s_base + k).to(tl.float32)
            c1 = tl.load(CONVOLVED + s_base + 512 + k).to(tl.float32)
            c2 = tl.load(CONVOLVED + s_base + 1024 + k).to(tl.float32)
            c3 = tl.load(CONVOLVED + s_base + 1536 + k).to(tl.float32)

        p0 = (g0 + c0).to(tl.bfloat16)
        p1 = (g1 + c1).to(tl.bfloat16)
        p2 = (g2 + c2).to(tl.bfloat16)
        p3 = (g3 + c3).to(tl.bfloat16)

        if ADD_RESIDUAL:
            if EVICT_IO:
                r0 = (tl.load(RESIDUAL + s_base + k, eviction_policy="evict_first").to(tl.float32) + p0.to(tl.float32)).to(tl.bfloat16)
                r1 = (tl.load(RESIDUAL + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32) + p1.to(tl.float32)).to(tl.bfloat16)
                r2 = (tl.load(RESIDUAL + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32) + p2.to(tl.float32)).to(tl.bfloat16)
                r3 = (tl.load(RESIDUAL + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32) + p3.to(tl.float32)).to(tl.bfloat16)
            else:
                r0 = (tl.load(RESIDUAL + s_base + k).to(tl.float32) + p0.to(tl.float32)).to(tl.bfloat16)
                r1 = (tl.load(RESIDUAL + s_base + 512 + k).to(tl.float32) + p1.to(tl.float32)).to(tl.bfloat16)
                r2 = (tl.load(RESIDUAL + s_base + 1024 + k).to(tl.float32) + p2.to(tl.float32)).to(tl.bfloat16)
                r3 = (tl.load(RESIDUAL + s_base + 1536 + k).to(tl.float32) + p3.to(tl.float32)).to(tl.bfloat16)
        else:
            r0, r1, r2, r3 = p0, p1, p2, p3

        if EVICT_IO:
            tl.store(OUT + s_base + k, r0, eviction_policy="evict_first")
            tl.store(OUT + s_base + 512 + k, r1, eviction_policy="evict_first")
            tl.store(OUT + s_base + 1024 + k, r2, eviction_policy="evict_first")
            tl.store(OUT + s_base + 1536 + k, r3, eviction_policy="evict_first")
        else:
            tl.store(OUT + s_base + k, r0)
            tl.store(OUT + s_base + 512 + k, r1)
            tl.store(OUT + s_base + 1024 + k, r2)
            tl.store(OUT + s_base + 1536 + k, r3)

        if EMIT_NORM:
            f0 = r0.to(tl.float32)
            f1 = r1.to(tl.float32)
            f2 = r2.to(tl.float32)
            f3 = r3.to(tl.float32)
            sq = tl.sum(tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0))), axis=0)
            inv = tl.rsqrt(tl.fma(sq, 1.0 / H, NORM_EPS))
            tl.store(NEXT_NORM + s_base + k, (f0 * inv * tl.load(NORM_GAIN + g_base + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 512 + k, (f1 * inv * tl.load(NORM_GAIN + g_base + 512 + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 1024 + k, (f2 * inv * tl.load(NORM_GAIN + g_base + 1024 + k)).to(tl.bfloat16))
            tl.store(NEXT_NORM + s_base + 1536 + k, (f3 * inv * tl.load(NORM_GAIN + g_base + 1536 + k)).to(tl.bfloat16))
    else:
        sq_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            if sig != -1.0:
                gv = (sig * tl.load(VALUE + val_base + off + k).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                gv = tl.zeros((512,), dtype=tl.float32)
            if EVICT_IO:
                cv = tl.load(CONVOLVED + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                cv = tl.load(CONVOLVED + s_base + off + k).to(tl.float32)
            pv = (gv + cv).to(tl.bfloat16)
            if ADD_RESIDUAL:
                if EVICT_IO:
                    rv = (tl.load(RESIDUAL + s_base + off + k, eviction_policy="evict_first").to(tl.float32) + pv.to(tl.float32)).to(tl.bfloat16)
                else:
                    rv = (tl.load(RESIDUAL + s_base + off + k).to(tl.float32) + pv.to(tl.float32)).to(tl.bfloat16)
            else:
                rv = pv
            if EVICT_IO and not EMIT_NORM:
                tl.store(OUT + s_base + off + k, rv, eviction_policy="evict_first")
            else:
                tl.store(OUT + s_base + off + k, rv)
            if EMIT_NORM:
                rf = rv.to(tl.float32)
                sq_vec = tl.fma(rf, rf, sq_vec)
        if EMIT_NORM:
            inv = tl.rsqrt(tl.fma(tl.sum(sq_vec, axis=0), 1.0 / H, NORM_EPS))
            for off in tl.static_range(0, H, 512):
                if EVICT_IO:
                    rf = tl.load(OUT + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
                else:
                    rf = tl.load(OUT + s_base + off + k).to(tl.float32)
                tl.store(NEXT_NORM + s_base + off + k, (rf * inv * tl.load(NORM_GAIN + g_base + off + k)).to(tl.bfloat16))


def _supports_advisory_prefetch() -> bool:
    from ignition.components.ngram_delivery import PreparedPLELookup

    return hasattr(PreparedPLELookup, "publish_lookahead")


@dataclass(frozen=True)
class LookaheadInputs:
    """Upcoming prefill-chunk token window consumed by graph-driven advisory prefetch."""

    lookahead_token_ids: torch.Tensor
    lookahead_query_lengths: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, capacity: int, device) -> LookaheadInputs:
        return cls(
            torch.zeros(tokens, dtype=torch.int64, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "lookahead_token_ids": self.lookahead_token_ids,
            "lookahead_query_lengths": self.lookahead_query_lengths,
        }


def _read_small(manifest: CheckpointManifest, name: str) -> torch.Tensor:
    metadata = manifest.tensors[name]
    if metadata.nbytes > 1024:
        raise ValueError(f"{name} exceeds the PLE geometry/scalar read limit")
    from ignition.preparation.checkpoint_source import read_small_tensor, source_for

    if source_for(manifest.snapshot) is not None:
        return read_small_tensor(manifest, name, limit=1024)
    with safe_open(
        manifest.snapshot / metadata.shard, framework="pt", device="cpu"
    ) as source:
        view = source.get_slice(name)
        if (
            tuple(view.get_shape()) != metadata.shape
            or view.get_dtype() != metadata.dtype
        ):
            raise ValueError(f"{name} metadata changed after checkpoint inspection")
        return source.get_tensor(name).clone()


def _ple_is_fp8(manifest: CheckpointManifest) -> bool:
    return f"{PLE_PREFIX}.ngram_embedding.weight_scale" in manifest.tensors


def _caps(config: dict, device, tokens: int, sequences: int, *, rank=0, world_size=1, quant_mode: str = "nvfp4_group16"):
    eos = config["eos_token_id"]
    return ple_embedding.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=sequences,
        vocab_size=config["vocab_size"],
        eos_token_id=eos[0] if isinstance(eos, list) else eos,
        max_order=config["ngram_size"],
        heads_per_order=config["heads_per_ngram"],
        dense_layer_ordinal=0,
        base_table_size=config["ngram_vocab_size_base"],
        embedding_dim=config["ple_embed_dim"],
        tp_size=world_size,
        tp_rank=rank,
        table_alignment=config["make_ngram_vocab_size_divisible_by"],
        quant_mode=quant_mode,
        table_memory="io_uring",
    )


def table_layout(manifest: CheckpointManifest, device, *, rank=0, world_size=1, raw_config=None):
    """Validate exact checkpoint geometry without allocating its table."""
    g = manifest.geometry
    fp8 = _ple_is_fp8(manifest)
    if raw_config is None:
        raw_config = json.loads((manifest.snapshot / "config.json").read_text())
    config = raw_config["text_config"]
    # Only Flash Next shares both n-gram defaults with Qwen4ExpTextConfig.
    if g == QWEN38_GEOMETRY and (
        "ngram_vocab_size_base" not in config or "make_ngram_vocab_size_divisible_by" not in config
    ):
        config = {
            "ngram_vocab_size_base": g.ple_base_table_size,
            "make_ngram_vocab_size_divisible_by": g.ple_table_alignment,
            **config,
        }
    caps = _caps(config, torch.device(device), 1, 1, rank=rank, world_size=world_size,
                 quant_mode="fp8_e4m3_per_tensor" if fp8 else "nvfp4_group16")
    geometry = ple_embedding.compute_geometry(
        caps,
        prime_sizes=_read_small(manifest, f"{PLE_PREFIX}.ngram_heads_vocab_sizes"),
        table_offsets=_read_small(manifest, f"{PLE_PREFIX}.ngram_heads_offsets"),
        multipliers=_read_small(manifest, f"{PLE_PREFIX}.layer_multipliers"),
    )
    layout = ple_embedding.storage_layout(caps, geometry=geometry)
    if fp8:
        if getattr(layout, "weight_scale_shape", None) not in (None, (0,), (1,)):
            raise ValueError(f"FP8 PLE layout unexpectedly requested scale plane {layout.weight_scale_shape}")
        if layout.weight_shape != (g.ple_table_rows // world_size, g.ple_embedding_width):
            raise ValueError(
                f"FP8 PLE checkpoint requires {g.ple_table_planes} planes totaling {g.ple_table_rows} rows"
            )
    elif (
        layout.weight_shape != (g.ple_table_rows // world_size, g.ple_packed_width)
        or layout.weight_scale_shape != (g.ple_table_rows // world_size, g.ple_scale_width)
    ):
        raise ValueError(
            f"PLE checkpoint requires {g.ple_table_planes} packed planes totaling {g.ple_table_rows} rows"
        )
    return config, layout


@dataclass
class PLETable:
    config: dict
    layout: ple_embedding.TableLayout
    geometry: ple_embedding.GeometryTensors
    scale: torch.Tensor
    weights: torch.Tensor
    scales: torch.Tensor | None
    hashes: torch.Tensor
    mailbox: object
    ready: object
    sources: tuple
    global_scale: float
    sequence: torch.Tensor | None = None
    timings: object = None
    prefetch_mailbox: object = None
    allow_bf16_norms: bool = False

    @classmethod
    def load(cls, manifest, device, *, tokens, progress=None, host_allocator=None):
        from ignition.preparation.storage_views import MappedHostAllocation
        from ignition.preparation.runtime_core import FileSource
        from ignition.preparation.persistent import persistent_empty
        from .checkpoint import is_compressed_tensors_quantization

        device = torch.device(device)
        g = manifest.geometry
        fp8 = _ple_is_fp8(manifest)
        raw_config = json.loads((manifest.snapshot / "config.json").read_text())
        allow_bf16_norms = fp8 or is_compressed_tensors_quantization(raw_config)
        config, layout = table_layout(manifest, device, raw_config=raw_config)
        if fp8:
            scale = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.weight_scale")
            if scale.dtype != torch.bfloat16 or scale.shape not in ((), (1,)) or not bool(torch.isfinite(scale.float()).all() & (scale.float() > 0).all()):
                raise ValueError("FP8 PLE global scale must be a finite positive BF16 scalar")
            scale = scale.reshape(1)
            plane_specs = (("weight", g.ple_embedding_width, "F8_E4M3"),)
            weight_cols = g.ple_embedding_width
            table_bytes = g.ple_fp8_bytes
        else:
            scale = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.weight_scale_2")
            if scale.dtype != torch.float32 or scale.shape != (1,) or not bool(torch.isfinite(scale).all() & (scale > 0).all()):
                raise ValueError("PLE global scale must be a finite positive FP32 scalar")
            plane_specs = (
                ("weight", g.ple_packed_width, "U8"),
                ("weight_scale", g.ple_scale_width, "F8_E4M3"),
            )
            weight_cols = g.ple_packed_width
            table_bytes = g.ple_table_bytes
        sources = []
        with phase(progress, "Prepare embedding tables") as stage:
            for suffix, columns, dtype in plane_specs:
                plane = []
                for shard in range(g.ple_table_planes):
                    name = f"{PLE_PREFIX}.ngram_embedding.shard_{shard}.{suffix}"
                    metadata = manifest.tensors[name]
                    if metadata.shape != (g.ple_rows_per_plane, columns) or metadata.dtype != dtype:
                        raise ValueError(f"{name}: invalid PLE table geometry or dtype")
                    plane.append(FileSource(manifest.snapshot / metadata.shard, metadata.offset, metadata.nbytes))
                sources.append(tuple(plane))
            heads = layout.caps.head_count
            shape = (tokens * heads + 1,)
            mailbox = (MappedHostAllocation(shape, torch.int64, device) if host_allocator is None
                       else host_allocator("ple_requests", shape, torch.int64))
            prefetch_mailbox = None
            try:
                mailbox.host_view.zero_()
                if _supports_advisory_prefetch():
                    prefetch_shape = (tokens * heads + 2,)
                    prefetch_mailbox = (
                        MappedHostAllocation(prefetch_shape, torch.int64, device)
                        if host_allocator is None
                        else host_allocator("ple_prefetch", prefetch_shape, torch.int64)
                    )
                    prefetch_mailbox.host_view.zero_()
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(device))
                scales_buf = None if fp8 else torch.zeros((tokens * heads, g.ple_scale_width), dtype=torch.uint8, device=device)
                table = cls(config, layout, ple_embedding.allocate_geometry(layout.geometry, device=device,
                    allocate=persistent_empty),
                    persistent_empty(scale.shape, scale.dtype, device).copy_(scale),
                    torch.zeros((tokens * heads, weight_cols), dtype=torch.uint8, device=device),
                    scales_buf,
                    torch.full((tokens, heads), -1, dtype=torch.int64, device=device), mailbox, ready, tuple(sources),
                    float(scale.float().item()), prefetch_mailbox=prefetch_mailbox,
                    allow_bf16_norms=allow_bf16_norms)
            except BaseException as exc:
                for resource in (prefetch_mailbox, mailbox):
                    if resource is None:
                        continue
                    try:
                        resource.close()
                    except Exception as close_exc:
                        exc.add_note(f"rollback close failure: {close_exc!r}")
                raise
            stage.update(f"{table_bytes / (1 << 30):.1f} GiB table")
        return table

    def buffers(self):
        out = dict(ple_weights=self.weights, ple_hashes=self.hashes,
                   ple_requests=self.mailbox.device_view,
                   **({"ple_prefetch": self.prefetch_mailbox.device_view} if self.prefetch_mailbox is not None else {}),
                   **self.timings.buffers())
        if self.scales is not None:
            out["ple_scales"] = self.scales
        return out

    def events(self):
        return {"ple_ready": self.ready.cuda_event}

    def export_metadata(self):
        """Describe compact hash geometry and checkpoint spans for native publication."""
        hashes = dict(method="EOS_XOR_MODULO", orders=[order for order in range(2, self.config["ngram_size"] + 1)
                      for _ in range(self.config["heads_per_ngram"])])
        for name in ("multipliers", "prime_sizes", "table_offsets"):
            target = {"prime_sizes": "primes", "table_offsets": "offsets"}.get(name, name)
            hashes[target] = list(getattr(self.layout.geometry, name))
        weight_shape = getattr(self.layout, "weight_shape", None)
        caps = self.layout.caps
        fp8 = self.scales is None and len(self.sources) == 1
        if weight_shape is not None:
            table_rows = weight_shape[0] * getattr(caps, "tp_size", 1)
            embedding_width = caps.embedding_dim // caps.head_count
        else:
            table_rows = TABLE_ROWS
            embedding_width = 160
        table = dict(layer=1, rows=table_rows, embedding_width=embedding_width,
            scale_block=0 if fp8 else 16,
            encoding="FP8_E4M3_GLOBAL" if fp8 else "NVFP4_E4M3_GLOBAL",
            weight_buffer="ple_weights", scale_buffer="" if fp8 else "ple_scales",
            hash_buffer="ple_hashes", ready_event="ple_ready", request_buffer="ple_requests",
            **({"prefetch_buffer": "ple_prefetch"} if self.prefetch_mailbox is not None else {}),
            global_scale=self.global_scale, hash=hashes)
        plane_names = ("weights",) if fp8 else ("weights", "scales")
        for name, sources in zip(plane_names, self.sources, strict=True):
            table[name] = [dict(path=str(source.path), offset=source.offset, nbytes=source.nbytes)
                           for source in sources]
        return dict(pad_token_id=self.layout.caps.eos_token_id,
                    compressed_vocabulary=self.config["vocab_size"], tables=[table])

    def close(self):
        primary = None
        if self.prefetch_mailbox is not None and not getattr(self, "_prefetch_closed", False):
            try:
                self.prefetch_mailbox.close()
            except BaseException as exc:
                primary = exc
            else:
                self._prefetch_closed = True
        if not getattr(self, "_mailbox_closed", False):
            try:
                self.mailbox.close()
            except BaseException as exc:
                if primary is None:
                    primary = exc
                else:
                    primary.add_note(f"secondary close failure: {exc!r}")
            else:
                self._mailbox_closed = True
        if primary is not None:
            raise primary


@dataclass(frozen=True)
class PLEMetadata:
    """Fixed device inputs for packed n-gram lookup and convolution history.

    ``committed_history`` contains each request's preceding two accepted token
    IDs, padded with the model's EOS ID. The complete model graph gathers it
    from persistent request history before lookup and updates that history after
    consuming tokens. PLE lookup itself only reads these packed rows.
    """

    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    committed_history: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(
        cls, tokens: int, sequences: int, device, *, eos_token_id: int = 248044
    ) -> PLEMetadata:
        if any(type(value) is not int or value <= 0 for value in (tokens, sequences)):
            raise ValueError("PLE token and sequence capacities must be positive")
        return cls(
            torch.full((tokens,), eos_token_id, dtype=torch.int64, device=device),
            torch.zeros((sequences + 1,), dtype=torch.int32, device=device),
            torch.full((sequences, 2), eos_token_id, dtype=torch.int64, device=device),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.bool, device=device),
            torch.ones((sequences,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class PLEScratch:
    embedding: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    gated: torch.Tensor
    normalized: torch.Tensor
    convolved: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, hidden_size: int = 2560, buffers=None) -> PLEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("PLE token capacity must be positive")
        residual = 4 * hidden_size
        def zeros(width: int) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros((tokens, width), torch.bfloat16)
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        return cls(
            *(
                zeros(width)
                for width in (hidden_size, residual, hidden_size, residual, residual, residual, residual)
            )
        )


def allocate_convolution_state(
    slots: int, device, *, speculative_tokens: int = 0, hidden_size: int = 2560
) -> torch.Tensor:
    if (
        type(slots) is not int
        or slots <= 0
        or type(speculative_tokens) is not int
        or speculative_tokens < 0
    ):
        raise ValueError(
            "PLE needs positive state capacity and nonnegative speculative capacity"
        )
    return torch.zeros(
        (slots, 4 * hidden_size, 9 + speculative_tokens), dtype=torch.bfloat16, device=device
    )


def _validate_geometry(module: torch.nn.Module, *, allow_bf16_norms: bool = False) -> None:
    if (
        module.hidden_size not in (2048, 2560)
        or (module.hc_count, module.short_conv_state_len) != (4, 9)
    ):
        raise ValueError("PLE geometry requires four streams of width 2048 or 2560 and conv state length 9")
    hidden = module.hidden_size
    residual = 4 * hidden
    if (
        tuple(module.conv1d.weight.shape) != (residual, 1, 4)
        or module.conv1d.bias is not None
    ):
        raise ValueError(f"PLE requires unbiased width-{residual} kernel-4 convolution")
    allowed_dtypes = (
        (torch.float32, torch.bfloat16) if (allow_bf16_norms or hidden != 2560) else (torch.float32,)
    )
    for name in ("norm_key", "norm_query", "norm_conv"):
        norm = getattr(module, name)
        if (
            norm.weight.shape != (residual,)
            or norm.weight.dtype not in allowed_dtypes
            or norm.group_size != hidden
        ):
            raise ValueError("PLE requires exact zero-centered group norm weights")


class PreparedPLE:
    """Recorded PLE lookup, BF16 projections, canonical gates, and convolution.

    Canonical normalization and gate tensor expressions preserve FP32 norm
    weights and the BF16 rounding of each gate operation. Their intermediates
    stay inside the complete forward graph. Exported contribution and history
    storage is caller-owned and remains valid across shared graph-pool replays.
    """

    def __init__(
        self,
        module,
        projections,
        source,
        scratch: PLEScratch,
        convolution_state,
        metadata: PLEMetadata,
        table: PLETable,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace=None,
        partitions=None,
        runtime=None,
        coordinator=None,
        lookahead_inputs=None,
        allow_fused_triton: bool = False,
    ):
        _validate_geometry(module, allow_bf16_norms=getattr(table, "allow_bf16_norms", False))
        self.hidden_size = module.hidden_size
        self.residual_width = 4 * self.hidden_size
        if mode not in ("decode", "prefill"):
            raise ValueError("PLE graph mode must be decode or prefill")
        if (
            source.ndim not in (2, 3)
            or math.prod(source.shape[1:]) != self.residual_width
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"PLE source must be contiguous BF16 [tokens,{self.residual_width}] or [tokens,4,{self.hidden_size}]"
            )
        if source.ndim == 3 and tuple(source.shape[1:]) != (4, self.hidden_size):
            raise ValueError(f"PLE residual streams must have shape [tokens,4,{self.hidden_size}]")
        self.module, self.table, self.scratch, self.metadata = (
            module,
            table,
            scratch,
            metadata,
        )
        self.mode, self.source, self.state = mode, source, convolution_state
        self.tokens, self.device = source.shape[0], source.device
        if self.device != table.layout.caps.device or self.device.type != "cuda":
            raise ValueError("PLE table and graph operands must share a CUDA device")
        h, r = self.hidden_size, self.residual_width
        for field, width in zip(
            fields(scratch), (h, r, h, r, r, r, r)
        ):
            tensor = getattr(scratch, field.name)
            if (
                tuple(tensor.shape) != (self.tokens, width)
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"PLE scratch {field.name} has incompatible geometry")
        if (
            convolution_state.ndim != 3
            or convolution_state.shape[1] != r
            or convolution_state.shape[2] < 9
        ):
            raise ValueError(f"PLE convolution history requires [slots,{r},9+drafts]")
        if metadata.num_seqs.item() or metadata.num_tokens.item():
            raise ValueError("PLE preparation requires zero live counts")
        if set(projections) != {"key_proj", "value_proj"}:
            raise ValueError("PLE requires key_proj and value_proj BF16 weights")
        for parameter in (
            module.conv1d.weight,
            module.norm_key.weight,
            module.norm_query.weight,
            module.norm_conv.weight,
        ):
            if parameter.device != self.device:
                raise ValueError("canonical PLE parameters must share the graph device")
        sequences = metadata.query_start_loc.numel() - 1
        caps = _caps(table.config, self.device, self.tokens, sequences,
                     rank=table.layout.caps.tp_rank, world_size=table.layout.caps.tp_size,
                     quant_mode=table.layout.caps.quant_mode)
        from hyperflare_recipes.components.collectives import readiness_barrier
        from ignition.components.ngram_delivery import PreparedPLELookup

        self.embedding_lookup = PreparedPLELookup(table, metadata, scratch.embedding, caps,
            session=session, name=f"{name}.embedding",
            barrier=readiness_barrier(self.device, runtime=runtime, session=session,
                                      coordinator=coordinator, name=f"{name}.embedding.readiness"))
        self.lookahead_inputs = lookahead_inputs
        self.prefetch_mailbox = (
            None if table.prefetch_mailbox is None else table.prefetch_mailbox.device_view
        )
        self.heads = table.layout.caps.head_count
        self.embedding_output = scratch.embedding
        self.key_projection = UnquantizedProjection(
            self.embedding_output,
            projections["key_proj"],
            scratch.key,
            session=session,
            name=f"{name}.key",
        )
        self.value_projection = UnquantizedProjection(
            self.embedding_output,
            projections["value_proj"],
            scratch.value,
            session=session,
            name=f"{name}.value",
        )
        self.partitions = partitions
        if partitions is None:
            args = {
                "x": scratch.normalized,
                "conv_weight": module.conv1d.weight.squeeze(1),
                "query_start_loc": metadata.query_start_loc,
                "state_slot_ids": metadata.convolution_slots,
                "state_is_fresh": metadata.fresh,
                "num_accepted_tokens": metadata.accepted_tokens,
                "num_seqs": metadata.num_seqs,
                "num_tokens": metadata.num_tokens,
                "conv_state": convolution_state,
                "out": scratch.convolved,
            }
            self.convolution_plan = short_conv.plan(
                short_conv.Caps(
                    device=self.device,
                    mode=mode,
                    channels=self.residual_width,
                    kernel_size=4,
                    dilation=3,
                    max_tokens=self.tokens,
                    max_seqs=sequences,
                    max_state_slots=convolution_state.shape[0],
                    max_speculative_tokens=convolution_state.shape[2] - 9,
                ),
                invocation=short_conv.invocation_from_tensors(**args),
            )
            self.convolution_binding = prepare_sequence_binding(
                self.convolution_plan,
                args,
                session=session,
                name=f"{name}.convolution",
                public_bind=short_conv.bind,
                mode=mode,
                bind_plan=True,
                workspace=workspace,
                set_binding=lambda binding: setattr(self, "convolution_binding", binding),
            )
        else:
            self.convolutions = tuple(PreparedPLEConvolution(module, part.scratch, convolution_state,
                part.metadata, mode=part.mode, session=session, name=f"{name}.{part.mode}", workspace=workspace)
                for part in partitions.parts)
        self.token_rows = torch.arange(
            self.tokens, dtype=torch.int32, device=self.device
        ).view(-1, 1)
        self.sequence_rows = torch.arange(
            sequences, dtype=torch.int32, device=self.device
        ).view(1, -1)
        self._max_seqs = sequences
        self._fused_triton = _supports_fused_ple_triton(
            mode, self.device, sequences, allow_fused_triton=allow_fused_triton,
            hidden_size=self.hidden_size,
        )
        self._evict_io = self.tokens >= 2048
        self._ple_grid = (self.tokens * 4, 1, 1)
        self._w_key = self._w_query = self._w_conv = None
        self._next_norm_gain = None
        self._next_norm_eps = 0.0
        if self._fused_triton:
            self._w_key, self._w_query, self._w_conv = _ple_norm_gains(module)
            self._gate_options = {
                "EPS_K": float(module.norm_key.eps),
                "EPS_Q": float(module.norm_query.eps),
                "EPS_C": float(module.norm_conv.eps),
                "MAX_SEQS": sequences,
                "SEQ_BLOCK": triton.next_power_of_2(sequences),
                "EVICT_IO": self._evict_io,
                "H": self.hidden_size,
                "enable_fp_fusion": False,
            }
            sig_gate = torch.empty((self.tokens, 4), dtype=torch.bfloat16, device=self.device)
            with _launch_device_context(self.device, source):
                warmup_triton(
                    _ple_gate_norm_512.fn,
                    (
                        scratch.key,
                        scratch.value,
                        source.view(self.tokens, self.residual_width),
                        self._w_key,
                        self._w_query,
                        self._w_conv,
                        metadata.query_start_loc,
                        metadata.convolution_slots,
                        metadata.num_seqs,
                        metadata.num_tokens,
                        sig_gate,
                        scratch.normalized,
                    ),
                    self._ple_grid,
                    num_warps=_PLE_KERNEL_CONFIG.num_warps,
                    num_stages=_PLE_KERNEL_CONFIG.num_stages,
                    **self._gate_options,
                )
                for add_residual in (False, True):
                    warmup_triton(
                        _ple_combine_output_512.fn,
                        (
                            source.view(self.tokens, self.residual_width),
                            scratch.convolved,
                            scratch.value,
                            sig_gate,
                            self._w_conv,
                            scratch.output,
                            scratch.gated,
                        ),
                        self._ple_grid,
                        num_warps=_PLE_KERNEL_CONFIG.num_warps,
                        num_stages=_PLE_KERNEL_CONFIG.num_stages,
                        ADD_RESIDUAL=add_residual,
                        EMIT_NORM=False,
                        NORM_EPS=0.0,
                        EVICT_IO=self._evict_io,
                        H=self.hidden_size,
                        enable_fp_fusion=False,
                    )

    def prepare_residual_down_mix(self, layer1_hc) -> bool:
        """Warm up fused PLE residual combine + factored layer-1 down projection + MXFP8 gate."""
        from .hyperconnection import supports_sm121_hc_mxfp8_layer01
        from hyperflare_recipes.components.hyperconnection_combine import (
            warmup_ple_combine_down_no_norm,
        )
        from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

        if (
            not self._fused_triton
            or self.scratch is None
            or not supports_sm121_hc_mxfp8_layer01(
                self.tokens, self.hidden_size, layer1_hc.lowrank, self.device
            )
            or layer1_hc.injection is None
            or not isinstance(layer1_hc.gate, PreparedHyperconnectionGate)
            or not layer1_hc.gate.outputs_mxfp8
            or layer1_hc.down.weight.ndim != 2
            or layer1_hc.down.weight.shape[0] < layer1_hc.lowrank + 4
            or layer1_hc.down.weight.shape[1] != 4 * self.hidden_size
            or layer1_hc.down.weight.dtype != torch.bfloat16
            or not layer1_hc.down.weight.is_contiguous()
        ):
            self._ple_down_spec = None
            return False
        self._ple_down_spec = warmup_ple_combine_down_no_norm(
            self.tokens,
            self.hidden_size,
            layer1_hc.norm_gain,
            layer1_hc.down.weight,
            eps=layer1_hc.eps,
            device=self.device,
            lowrank=layer1_hc.lowrank,
        )
        return True

    @property
    def has_residual_down_mix(self) -> bool:
        return getattr(self, "_ple_down_spec", None) is not None

    def add_to_residual_and_mix(self, residual: torch.Tensor, metadata, partitions, layer1_hc):
        from hyperflare_recipes.components.hyperconnection_combine import launch_ple_combine_down_no_norm

        embedding = self.embedding_lookup(residual, metadata)
        key_raw = self.key_projection(embedding)
        value = self.value_projection(embedding)
        src_flat = residual.view(self.tokens, self.residual_width)
        sig_gate = torch.empty((self.tokens, 4), dtype=torch.bfloat16, device=residual.device)
        normalized = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=residual.device)
        with _launch_device_context(residual.device, residual):
            torch.library.wrap_triton(_ple_gate_norm_512)[self._ple_grid](
                key_raw,
                value,
                src_flat,
                self._w_key,
                self._w_query,
                self._w_conv,
                metadata.query_start_loc,
                metadata.convolution_slots,
                metadata.num_seqs,
                metadata.num_tokens,
                sig_gate,
                normalized,
                **self._gate_options,
            )
        convolved = self._run_convolve(normalized, metadata, partitions)
        out, inv_rms, bottleneck, next_inj = launch_ple_combine_down_no_norm(
            src_flat,
            convolved,
            value,
            sig_gate,
            layer1_hc.norm_gain,
            layer1_hc.down.weight,
            spec=self._ple_down_spec,
        )
        mixed, encoded = layer1_hc.gate.call_from_combined_mxfp8(bottleneck, out, inv_rms, layer1_hc.norm_gain)
        return out, mixed, encoded, next_inj

    def prepare_residual_norm(self, norm_gain: torch.Tensor, *, eps: float) -> None:
        """Warm up fused residual addition + following layer grouped RMSNorm."""
        if not self._fused_triton or self.scratch is None:
            return
        if (
            tuple(norm_gain.shape) != (self.residual_width,)
            or norm_gain.dtype != torch.float32
            or not norm_gain.is_contiguous()
        ):
            raise ValueError(
                f"PLE residual norm requires contiguous FP32 [{self.residual_width}] norm_gain, "
                f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
            )
        self._next_norm_gain = norm_gain
        self._next_norm_eps = float(eps)
        sig_gate = torch.empty((self.tokens, 4), dtype=torch.bfloat16, device=self.device)
        with _launch_device_context(self.device, self.source):
            warmup_triton(
                _ple_combine_output_512.fn,
                (
                    self.source.view(self.tokens, self.residual_width),
                    self.scratch.convolved,
                    self.scratch.value,
                    sig_gate,
                    norm_gain,
                    self.scratch.output,
                    self.scratch.gated,
                ),
                self._ple_grid,
                num_warps=_PLE_KERNEL_CONFIG.num_warps,
                num_stages=_PLE_KERNEL_CONFIG.num_stages,
                ADD_RESIDUAL=True,
                EMIT_NORM=True,
                NORM_EPS=self._next_norm_eps,
                EVICT_IO=self._evict_io,
                H=self.hidden_size,
                enable_fp_fusion=False,
            )

    def functional(self, *, session):
        self.embedding_lookup.functional(session=session)
        self.key_projection.functional(session=session)
        self.value_projection.functional(session=session)
        if self.partitions is not None:
            for convolution in self.convolutions:
                convolution.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        if self.partitions is None:
            self.convolution_scratch = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.convolution_binding.gathered_state, self.convolution_binding.request_ids))
            self.convolution_binding = None
        self.scratch = self.source = self.metadata = None
        self.embedding_output = self.partitions = None
        self.token_rows = self.sequence_rows = None

    def publish_lookahead(self, metadata) -> None:
        """Hash upcoming prompt tokens and publish advisory row IDs before the real mailbox."""
        if self.lookahead_inputs is None or self.prefetch_mailbox is None:
            return
        starts = metadata.query_start_loc[:-1].long()
        ends = metadata.query_start_loc[1:].long()
        lengths = (ends - starts).clamp(min=0)
        rows = starts.numel()
        device = starts.device
        la_tokens = self.lookahead_inputs.lookahead_token_ids[:self.tokens]
        la_lengths = torch.where(
            lengths > 0,
            self.lookahead_inputs.lookahead_query_lengths[:rows],
            0,
        ).clamp(0, self.tokens)
        la_ends = la_lengths.cumsum(0).clamp(max=self.tokens).to(torch.int32)
        la_qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), la_ends))
        # Separate 1-element tensors stay 16-byte aligned for ple_hash; pass the full
        # row count whenever active so _request_ids_kernel maps non-compacted la_qsl
        # slots to their true sequence row and cross-chunk history.
        la_num_tokens = la_ends[-1:].clone()
        la_num_seqs = torch.where(la_num_tokens > 0, rows, 0).to(torch.int32)
        la_live_rows = la_num_tokens.to(torch.int64) * self.heads
        columns = torch.arange(2, dtype=torch.int64, device=device)
        relative = lengths[:, None] + columns - 2
        indices = (starts[:, None] + relative).clamp(0, metadata.token_ids.numel() - 1)
        next_history = torch.where(
            relative >= 0,
            metadata.token_ids[indices],
            metadata.committed_history.gather(1, (relative + 2).clamp(0, 1)),
        )
        self.embedding_lookup.publish_lookahead(
            la_tokens, la_qsl, next_history, la_num_seqs, la_num_tokens,
            la_live_rows, self.prefetch_mailbox,
        )

    def _run_convolve(self, normalized: torch.Tensor, metadata, partitions) -> torch.Tensor:
        if partitions is None:
            convolved = torch.empty_like(normalized)
            gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=normalized.device)
                for shape, stride, dtype in self.convolution_scratch)
            short_conv_out(normalized, self.module.conv1d.weight.squeeze(1), metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.accepted_tokens, metadata.fresh,
                metadata.num_seqs, metadata.num_tokens, self.state, convolved, gathered, request_ids,
                None, self.convolution_plan.handle)
            return convolved
        values = tuple(convolution(part.gather(normalized), part.metadata)
            for part, convolution in zip(partitions.parts, self.convolutions, strict=True))
        return partitions.combine(values)

    def _run_fused(self, source: torch.Tensor, metadata, partitions, *, add_residual: bool, emit_norm: bool):
        embedding = self.embedding_lookup(source, metadata)
        key_raw = self.key_projection(embedding)
        value = self.value_projection(embedding)
        src_flat = source.view(self.tokens, self.residual_width)
        sig_gate = torch.empty((self.tokens, 4), dtype=torch.bfloat16, device=source.device)
        normalized = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=source.device)
        with _launch_device_context(source.device, source):
            torch.library.wrap_triton(_ple_gate_norm_512)[self._ple_grid](
                key_raw,
                value,
                src_flat,
                self._w_key,
                self._w_query,
                self._w_conv,
                metadata.query_start_loc,
                metadata.convolution_slots,
                metadata.num_seqs,
                metadata.num_tokens,
                sig_gate,
                normalized,
                **self._gate_options,
            )
        convolved = self._run_convolve(normalized, metadata, partitions)
        out = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=source.device)
        if emit_norm:
            next_norm = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=source.device)
            gain = self._next_norm_gain
            norm_eps = self._next_norm_eps
        else:
            next_norm = torch.empty((1,), dtype=torch.bfloat16, device=source.device)
            gain = self._w_conv
            norm_eps = 0.0
        with _launch_device_context(source.device, source):
            torch.library.wrap_triton(_ple_combine_output_512)[self._ple_grid](
                src_flat,
                convolved,
                value,
                sig_gate,
                gain,
                out,
                next_norm,
                ADD_RESIDUAL=add_residual,
                EMIT_NORM=emit_norm,
                NORM_EPS=norm_eps,
                EVICT_IO=self._evict_io,
                H=self.hidden_size,
                enable_fp_fusion=False,
            )
        return out, (next_norm if emit_norm else None)

    def add_to_residual(self, residual: torch.Tensor, metadata, partitions=None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``residual`` plus the PLE contribution and an optional layer-1 norm without mutating ``residual``."""
        if getattr(self, "_fused_triton", False):
            return self._run_fused(
                residual, metadata, partitions,
                add_residual=True,
                emit_norm=self._next_norm_gain is not None,
            )
        return residual + self(residual, metadata, partitions), None

    def __call__(self, source: torch.Tensor, metadata, partitions=None) -> torch.Tensor:
        if getattr(self, "_fused_triton", False):
            out, _ = self._run_fused(source, metadata, partitions, add_residual=False, emit_norm=False)
            return out
        h, r = self.hidden_size, self.residual_width
        embedding = self.embedding_lookup(source, metadata)
        key = self.module.norm_key(self.key_projection(embedding)).view(self.tokens, 4, h)
        value = self.value_projection(embedding)
        query = self.module.norm_query(source.view(self.tokens, r)).view(self.tokens, 4, h)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(h)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(1)).flatten(1)
        normalized = self.module.norm_conv(gated)
        token_rows = torch.arange(self.tokens, dtype=torch.int32, device=source.device).view(-1, 1)
        sequence_rows = torch.arange(metadata.query_start_loc.numel() - 1, dtype=torch.int32, device=source.device).view(1, -1)
        live = ((token_rows >= metadata.query_start_loc[:-1].view(1, -1))
            & (token_rows < metadata.query_start_loc[1:].view(1, -1))
            & (sequence_rows < metadata.num_seqs)
            & (metadata.convolution_slots.view(1, -1) >= 0)
            & (token_rows < metadata.num_tokens)).any(dim=1, keepdim=True)
        gated = gated.masked_fill(~live, 0)
        normalized = normalized.masked_fill(~live, 0)
        convolved = self._run_convolve(normalized, metadata, partitions)
        return gated + convolved



class PreparedPLEConvolution:
    """Phase-specific history update after the shared PLE projections and gates."""

    def __init__(self, module, scratch, state, metadata, *, mode, session, name, workspace):
        caps = short_conv.Caps(device=scratch.normalized.device, mode=mode,
            channels=scratch.normalized.shape[1],
            kernel_size=4, dilation=3, max_tokens=scratch.normalized.shape[0],
            max_seqs=metadata.query_start_loc.numel() - 1, max_state_slots=state.shape[0],
            max_speculative_tokens=state.shape[2] - 9)
        args = dict(x=scratch.normalized, conv_weight=module.conv1d.weight.squeeze(1),
            query_start_loc=metadata.query_start_loc, state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh, num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens, conv_state=state,
            out=scratch.convolved)
        plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**args))
        self.plan, self.weight, self.state = plan, args["conv_weight"], state
        self.binding = prepare_sequence_binding(plan, args, session=session, name=name,
            public_bind=short_conv.bind, mode=mode, bind_plan=True, workspace=workspace,
            set_binding=lambda binding: setattr(self, "binding", binding))

    def functional(self, *, session):
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
            for t in (self.binding.gathered_state, self.binding.request_ids))
        self.binding = None

    def __call__(self, source, metadata):
        output = torch.empty_like(source)
        gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            for shape, stride, dtype in self.scratch_layout)
        short_conv_out(source, self.weight, metadata.query_start_loc, metadata.convolution_slots,
            metadata.fresh, metadata.accepted_tokens, metadata.fresh, metadata.num_seqs,
            metadata.num_tokens, self.state, output, gathered, request_ids, None, self.plan.handle)
        return output


__all__ = [
    "LookaheadInputs",
    "PLETable",
    "PLEMetadata",
    "PLEScratch",
    "PreparedPLE",
    "allocate_convolution_state",
    "table_layout",
]
