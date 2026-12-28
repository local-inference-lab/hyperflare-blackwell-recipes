# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured DSpark proposals, packed target verification, and accepted-state commits."""

from dataclasses import dataclass
import itertools
import weakref

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.speculation import SpeculativeRngState

from hyperflare_recipes.components.collectives import PreparedAllGather, order_barrier
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer
from .compressed_mla import PreparedCompressedCacheWriter
from .embedding import PreparedEmbedding
from .linear import (
    QuantizedProjection,
    UnquantizedProjection,
    ensure_persistent_flags,
    pack_persistent_flags,
)
from .markov_sampling import PreparedRowScaledFP8MarkovProjection, RowScaledFP8MarkovWeight
from .rms_norm import PreparedRMSNorm
from .rotary import CompressedRotary as Rotary, _angles as _rotary_angles_kernel


@dataclass(frozen=True)
class DSparkForwards:
    decoder: type
    scratch: type
    context: type
    draft: type
    markov: type


class SpeculativePreparation:
    def buffers(self):
        return {}

    def __init__(
        self,
        weights,
        tables,
        pool,
        requests,
        inputs,
        scratch,
        *,
        draft_tokens,
        completion,
        frame,
        sequence,
        session,
        workspace,
        runtime,
        vocabulary_runtime,
        markov_runtime,
        coordinator,
        forwards,
        page_tokens=128,
        result_runtime=None,
        block_proposal_broadcast=False,
        vocabulary_parallel_sampling=False,
        vocabulary_filter_targets=False,
        sampling_runtime=None,
        verification_sampling_runtimes=None,
        logprob_runtime=None,
        block_size=None,
        logit_offset=0,
        share_vocabulary_columns=False,
        stage_markov_rows=False,
        logprob_single_exchange=False,
        markov_tile_rows=None,
        policy=None,
        min_draft_tokens=0,
    ):
        self.forwards = forwards
        self.policy = policy
        self.stage_markov_rows = stage_markov_rows
        self.logprob_single_exchange = logprob_single_exchange
        self.markov_tile_rows = markov_tile_rows
        self.share_vocabulary_columns = share_vocabulary_columns
        self.vocabulary_columns = {}
        self.page_tokens = page_tokens
        self.weights, self.tables, self.pool = weights, tables, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = {
            "runtime": runtime, "vocabulary_runtime": vocabulary_runtime, "coordinator": coordinator
        }
        self.vocabulary_parallel_sampling = vocabulary_parallel_sampling
        self.vocabulary_filter_targets = bool(vocabulary_filter_targets)
        self.sampling_runtime, self.logprob_runtime = sampling_runtime, logprob_runtime
        self.verification_sampling_runtimes = dict(verification_sampling_runtimes or {})
        self.markov_runtime = markov_runtime
        # Only sampling uses the result channel; model forwards receive the collectives above.
        self.result_runtime = result_runtime
        self.block_proposal_broadcast = block_proposal_broadcast
        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.generation = torch.zeros_like(requests.generation)
        self.offset = torch.zeros_like(requests.generation)
        draft = weights.config.draft
        self.logit_offset = logit_offset
        self.block_size = max(1, draft_tokens) if block_size is None else block_size
        tokens = max(requests.capacity * self.block_size, int(min_draft_tokens))
        self.draft_scratch = forwards.scratch.allocate(
            tokens,
            tokens,
            weights.shard.world_size,
            device,
            experts=draft.experts,
            top_k=draft.top_k,
        )

    def verification_sampling_runtime(self, summary_words: int):
        """Return the sampling all-gather channel matching ``summary_words`` FP32 words per rank."""
        return self.verification_sampling_runtimes.get(summary_words, self.sampling_runtime)

    def release_examples(self):
        self.scratch = self.draft_scratch = None


class PreparedFeedbackCapture:
    """Capture target stream means as forward-local accepted-context features."""

    def __init__(self, metadata, columns, *, compact_prefill=False):
        rows = metadata.positions.numel()
        self.compact = compact_prefill and columns > 0 and metadata.starts.numel() == 1 and rows > 128
        self.shape = (128 if self.compact else rows, columns)

    def begin(self, metadata):
        indices = live = None
        if self.compact:
            offsets = torch.arange(self.shape[0], device=metadata.positions.device)
            count = metadata.lengths[0].long()
            kept = count.clamp(max=self.shape[0])
            indices = (metadata.query_start_loc[0] + count - kept + offsets).clamp(0, metadata.positions.numel() - 1)
            live = (offsets < kept) & (metadata.positions[indices] >= 0)
        return torch.empty(self.shape, dtype=torch.bfloat16, device=metadata.positions.device), indices, live

    def __call__(self, state, residual, column):
        output, indices, live = state
        values = residual.float().mean(1) if indices is None else residual[indices].float().mean(1)
        if live is not None:
            values = torch.where(live[:, None], values, 0)
        output[:, column:column + residual.shape[-1]].copy_(values)
        return state


@triton.jit
def _context_kv_norm_rope_kernel(
    KV, Weights, Positions, Frequencies, Out,
    kv_row_stride, out_stage_stride, out_row_stride,
    EPS: tl.constexpr,
):
    """Fused multi-layer context KV RMSNorm (512) + RoPE (last 64), BF16-exact seam."""
    row = tl.program_id(0).to(tl.int64)
    stage = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, 512)
    src = KV + row * kv_row_stride + stage * 512
    dst = Out + stage * out_stage_stride + row * out_row_stride
    x = tl.load(src + col).to(tl.float32)
    w = tl.load(Weights + stage * 512 + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 512.0 + EPS)
    tl.store(dst + col, (x * inv * w).to(tl.bfloat16), mask=col < 448)
    pair = tl.arange(0, 32)
    xa = tl.load(src + 448 + 2 * pair).to(tl.float32)
    xb = tl.load(src + 448 + 2 * pair + 1).to(tl.float32)
    wa = tl.load(Weights + stage * 512 + 448 + 2 * pair).to(tl.float32)
    wb = tl.load(Weights + stage * 512 + 448 + 2 * pair + 1).to(tl.float32)
    a = (xa * inv * wa).to(tl.bfloat16).to(tl.float32)
    b = (xb * inv * wb).to(tl.bfloat16).to(tl.float32)
    pos = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    angle = pos * tl.load(Frequencies + pair)
    cos, sin = tl.cos(angle), tl.sin(angle)
    tl.store(dst + 448 + 2 * pair, (a * cos - b * sin).to(tl.bfloat16))
    tl.store(dst + 448 + 2 * pair + 1, (a * sin + b * cos).to(tl.bfloat16))


@triton.jit
def _draft_kv_write_3l_kernel(
    NormalizedAll, Slots,
    Cache0, Cache1, Cache2,
    NORM_STAGE_STRIDE, NORM_ROW_STRIDE,
    CACHE_STRIDE0: tl.constexpr, CACHE_STRIDE1: tl.constexpr, CACHE_STRIDE2: tl.constexpr,
    SLOT_CAP0: tl.constexpr, SLOT_CAP1: tl.constexpr, SLOT_CAP2: tl.constexpr,
):
    """Quantize pre-normalized/RoPE'd 3-layer draft KV [3, tokens, 512] into DSV41 FP8 SWA caches."""
    row = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    slot = tl.load(Slots + row).to(tl.int64)
    cap = tl.where(layer == 0, SLOT_CAP0, tl.where(layer == 1, SLOT_CAP1, SLOT_CAP2))
    if (slot < 0) | (slot >= cap):
        return
    page = slot // 128
    off = (slot - page * 128) * 528
    dst = tl.where(
        layer == 0,
        Cache0 + page * CACHE_STRIDE0 + off,
        tl.where(layer == 1, Cache1 + page * CACHE_STRIDE1 + off, Cache2 + page * CACHE_STRIDE2 + off),
    )
    g = tl.arange(0, 16)[:, None]
    lane = tl.arange(0, 32)[None, :]
    cols = g * 32 + lane
    src = NormalizedAll + layer.to(tl.int64) * NORM_STAGE_STRIDE + row * NORM_ROW_STRIDE
    v = tl.load(src + cols).to(tl.float32)
    g_amax = tl.max(tl.abs(v), axis=1)
    raw_scale = tl.maximum(g_amax, 1e-4) * (1.0 / 448.0)
    raw_bits = raw_scale.to(tl.uint32, bitcast=True)
    rounded_bits = tl.where((raw_bits & 0x007FFFFF) != 0, (raw_bits + 0x00800000) & 0x7F800000, raw_bits)
    scale = rounded_bits.to(tl.float32, bitcast=True)
    scale_byte = ((rounded_bits >> 23) & 0xFF).to(tl.uint8)
    inv_scale = 1.0 / scale
    q = (v * inv_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    g_1d = tl.arange(0, 16)
    tl.store(dst + cols, q)
    tl.store(dst + 512 + g_1d, scale_byte)


@triton.jit
def _draft_kv_commit_3l_kernel(
    KV, Weights, Angles, Slots,
    Positions, Requests, Starts, Counts, StateRows,
    Cache0, Cache1, Cache2,
    KV_STRIDE,
    CACHE_STRIDE0: tl.constexpr, CACHE_STRIDE1: tl.constexpr, CACHE_STRIDE2: tl.constexpr,
    SLOT_CAP0: tl.constexpr, SLOT_CAP1: tl.constexpr, SLOT_CAP2: tl.constexpr,
    EPS: tl.constexpr, COMPUTE_SLOT: tl.constexpr,
):
    """Fused 3-layer draft KV commit: inline slot calc + RMSNorm(512) + RoPE(64) via cached angles + DSV41 FP8 SWA write."""
    row = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    if COMPUTE_SLOT:
        pos = tl.load(Positions + row).to(tl.int64)
        req = tl.load(Requests + row).to(tl.int64)
        start = tl.load(Starts + req).to(tl.int64)
        cnt = tl.load(Counts + req).to(tl.int64)
        off_pos = pos - start
        min_off = tl.maximum(cnt - 128, 0)
        live = (pos >= 0) & (off_pos < cnt) & (off_pos >= min_off)
        state_row = tl.load(StateRows + req).to(tl.int64)
        pos_mod = tl.maximum(pos, 0) & 127
        slot = tl.where(live, state_row * 128 + pos_mod, -1)
    else:
        slot = tl.load(Slots + row).to(tl.int64)
    cap = tl.where(layer == 0, SLOT_CAP0, tl.where(layer == 1, SLOT_CAP1, SLOT_CAP2))
    if (slot < 0) | (slot >= cap):
        return

    page = slot // 128
    off = (slot - page * 128) * 528
    dst = tl.where(
        layer == 0,
        Cache0 + page * CACHE_STRIDE0 + off,
        tl.where(layer == 1, Cache1 + page * CACHE_STRIDE1 + off, Cache2 + page * CACHE_STRIDE2 + off),
    )

    kv_base = KV + row * KV_STRIDE + layer.to(tl.int64) * 512
    w_base = Weights + layer.to(tl.int64) * 512
    col_1d = tl.arange(0, 512)
    x_1d = tl.load(kv_base + col_1d).to(tl.float32)
    w_1d = tl.load(w_base + col_1d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x_1d * x_1d, 0) / 512.0 + EPS)
    v = tl.reshape((x_1d * inv * w_1d).to(tl.bfloat16).to(tl.float32), (16, 32))

    g = tl.arange(0, 16)[:, None]
    lane = tl.arange(0, 32)[None, :]
    cols = g * 32 + lane

    g_amax = tl.max(tl.abs(v), axis=1)
    raw_scale = tl.maximum(g_amax, 1e-4) * (1.0 / 448.0)
    raw_bits = raw_scale.to(tl.uint32, bitcast=True)
    rounded_bits = tl.where((raw_bits & 0x007FFFFF) != 0, (raw_bits + 0x00800000) & 0x7F800000, raw_bits)
    scale = rounded_bits.to(tl.float32, bitcast=True)
    scale_byte = ((rounded_bits >> 23) & 0xFF).to(tl.uint8)
    inv_scale = 1.0 / scale
    q_nope = (v * inv_scale[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    g_1d = tl.arange(0, 16)
    tl.store(dst + cols, q_nope, mask=g < 14)
    tl.store(dst + 512 + g_1d, scale_byte, mask=g_1d < 14)

    pair = tl.arange(0, 32)
    xa = tl.load(kv_base + 448 + 2 * pair).to(tl.float32)
    xb = tl.load(kv_base + 448 + 2 * pair + 1).to(tl.float32)
    wa = tl.load(w_base + 448 + 2 * pair).to(tl.float32)
    wb = tl.load(w_base + 448 + 2 * pair + 1).to(tl.float32)
    a = (xa * inv * wa).to(tl.bfloat16).to(tl.float32)
    b = (xb * inv * wb).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(Angles + row * 64 + pair)
    sin = tl.load(Angles + row * 64 + 32 + pair)
    re = (a * cos - b * sin).to(tl.bfloat16).to(tl.float32)
    ro = (a * sin + b * cos).to(tl.bfloat16).to(tl.float32)
    pair_amax = tl.maximum(tl.abs(re), tl.abs(ro))
    amax14 = tl.max(tl.where(pair < 16, pair_amax, 0.0), 0)
    amax15 = tl.max(tl.where(pair >= 16, pair_amax, 0.0), 0)
    rs14 = tl.maximum(amax14, 1e-4) * (1.0 / 448.0)
    rb14 = rs14.to(tl.uint32, bitcast=True)
    rb14 = tl.where((rb14 & 0x007FFFFF) != 0, (rb14 + 0x00800000) & 0x7F800000, rb14)
    sb14 = ((rb14 >> 23) & 0xFF).to(tl.uint8)
    inv14 = 1.0 / rb14.to(tl.float32, bitcast=True)
    rs15 = tl.maximum(amax15, 1e-4) * (1.0 / 448.0)
    rb15 = rs15.to(tl.uint32, bitcast=True)
    rb15 = tl.where((rb15 & 0x007FFFFF) != 0, (rb15 + 0x00800000) & 0x7F800000, rb15)
    sb15 = ((rb15 >> 23) & 0xFF).to(tl.uint8)
    inv15 = 1.0 / rb15.to(tl.float32, bitcast=True)
    inv_r = tl.where(pair < 16, inv14, inv15)
    qe = (re * inv_r).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    qo = (ro * inv_r).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(dst + 448 + 2 * pair, qe)
    tl.store(dst + 448 + 2 * pair + 1, qo)
    tl.store(dst + 512 + 14, sb14)
    tl.store(dst + 512 + 15, sb15)


def _run_dspark_context(
    auxiliary, positions,
    main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    norm_w, norm_eps, norm_plan, norm_zero_centered,
    kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
    kv_norm_weights, frequencies, num_stages, eps,
    gather_handles, gather_starts, gather_ends,
    buffers, workspace, normalized_all, stream,
    flags=(), flag_indices=None,
) -> None:
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    main_flags = None if not flag_indices or flag_indices[0] < 0 else flags[flag_indices[0]]
    kv_flags = None if not flag_indices or flag_indices[1] < 0 else flags[flag_indices[1]]
    kinds = ("none", "multiplier", "reciprocal")
    aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
    aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
    with torch.cuda.stream(aux):
        main_extra = {} if main_flags is None else {"flags": main_flags}
        kv_extra = {} if kv_flags is None else {"flags": kv_flags}
        if not gather_handles:
            projected, main, kv = buffers
            packed_out_workspace(
                auxiliary, main_w, main_s, main_gain, main_act_scale, projected, workspace,
                kinds[main_scale_kind], None, main_plan, "any", **main_extra,
            )
        else:
            local_projected, projected, main, kv = buffers
            packed_out_workspace(
                auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
                kinds[main_scale_kind], None, main_plan, "any", **main_extra,
            )
            for begin, end, handle in zip(gather_starts, gather_ends, gather_handles, strict=True):
                if handle < 0:
                    projected[begin:end].copy_(local_projected[begin:end])
                else:
                    collectives._gather_columns(local_projected[begin:end], projected[begin:end], handle)
        torch.ops.b12x.hyperconnection_grouped_rmsnorm(
            projected, norm_w, main, norm_eps, norm_plan, norm_zero_centered,
        )
        packed_out_workspace(
            main, kv_w, kv_s, kv_gain, kv_act_scale, kv, workspace,
            kinds[kv_scale_kind], None, kv_plan, "any", **kv_extra,
        )
        _context_kv_norm_rope_kernel[(kv.shape[0], num_stages)](
            kv, kv_norm_weights, positions, frequencies, normalized_all,
            kv.stride(0), normalized_all.stride(0), normalized_all.stride(1), eps, num_warps=4,
        )


@torch.library.custom_op(
    "flare::start_dspark_context",
    mutates_args=("buffers", "workspace", "normalized_all"),
)
def _start_dspark_context(
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    norm_w: torch.Tensor,
    norm_eps: float,
    norm_plan: int,
    norm_zero_centered: bool,
    kv_w: torch.Tensor,
    kv_s: torch.Tensor,
    kv_gain: torch.Tensor | None,
    kv_act_scale: torch.Tensor | None,
    kv_scale_kind: int,
    kv_plan: int,
    kv_norm_weights: torch.Tensor,
    frequencies: torch.Tensor,
    num_stages: int,
    eps: float,
    gather_handles: list[int],
    gather_starts: list[int],
    gather_ends: list[int],
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    stream: int,
) -> None:
    _run_dspark_context(
        auxiliary, positions,
        main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
        norm_w, norm_eps, norm_plan, norm_zero_centered,
        kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
        kv_norm_weights, frequencies, num_stages, eps,
        gather_handles, gather_starts, gather_ends,
        buffers, workspace, normalized_all, stream,
    )


@_start_dspark_context.register_fake
def _fake_start_dspark_context(
    auxiliary, positions,
    main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    norm_w, norm_eps, norm_plan, norm_zero_centered,
    kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
    kv_norm_weights, frequencies, num_stages, eps,
    gather_handles, gather_starts, gather_ends,
    buffers, workspace, normalized_all, stream,
):
    pass


@torch.library.custom_op(
    "flare::start_dspark_context_flags",
    mutates_args=("buffers", "workspace", "normalized_all", "flags"),
)
def _start_dspark_context_flags(
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    norm_w: torch.Tensor,
    norm_eps: float,
    norm_plan: int,
    norm_zero_centered: bool,
    kv_w: torch.Tensor,
    kv_s: torch.Tensor,
    kv_gain: torch.Tensor | None,
    kv_act_scale: torch.Tensor | None,
    kv_scale_kind: int,
    kv_plan: int,
    kv_norm_weights: torch.Tensor,
    frequencies: torch.Tensor,
    num_stages: int,
    eps: float,
    gather_handles: list[int],
    gather_starts: list[int],
    gather_ends: list[int],
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    flags: list[torch.Tensor],
    flag_indices: list[int],
    stream: int,
) -> None:
    _run_dspark_context(
        auxiliary, positions,
        main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
        norm_w, norm_eps, norm_plan, norm_zero_centered,
        kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
        kv_norm_weights, frequencies, num_stages, eps,
        gather_handles, gather_starts, gather_ends,
        buffers, workspace, normalized_all, stream,
        flags=flags, flag_indices=flag_indices,
    )


@_start_dspark_context_flags.register_fake
def _fake_start_dspark_context_flags(
    auxiliary, positions,
    main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    norm_w, norm_eps, norm_plan, norm_zero_centered,
    kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
    kv_norm_weights, frequencies, num_stages, eps,
    gather_handles, gather_starts, gather_ends,
    buffers, workspace, normalized_all, flags, flag_indices, stream,
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_context",
    mutates_args=("buffers", "workspace", "normalized_all"),
)
def _join_dspark_context(
    dependency: torch.Tensor,
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    stream: int,
) -> None:
    torch.cuda.current_stream(normalized_all.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=normalized_all.device)
    )


@_join_dspark_context.register_fake
def _fake_join_dspark_context(
    dependency, auxiliary, positions, buffers, workspace, normalized_all, stream
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_context_flags",
    mutates_args=("buffers", "workspace", "normalized_all", "flags"),
)
def _join_dspark_context_flags(
    dependency: torch.Tensor,
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    flags: list[torch.Tensor],
    stream: int,
) -> None:
    torch.cuda.current_stream(normalized_all.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=normalized_all.device)
    )


@_join_dspark_context_flags.register_fake
def _fake_join_dspark_context_flags(
    dependency, auxiliary, positions, buffers, workspace, normalized_all, flags, stream
):
    pass


@torch.library.custom_op(
    "flare::start_dspark_main_proj",
    mutates_args=("local_projected", "workspace"),
)
def _start_dspark_main_proj(
    auxiliary: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    stream: int,
) -> None:
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    kinds = ("none", "multiplier", "reciprocal")
    aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
    aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
    with torch.cuda.stream(aux):
        packed_out_workspace(
            auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
            kinds[main_scale_kind], None, main_plan, "any",
        )


@_start_dspark_main_proj.register_fake
def _fake_start_dspark_main_proj(
    auxiliary, main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    local_projected, workspace, stream,
):
    pass


@torch.library.custom_op(
    "flare::start_dspark_main_proj_flags",
    mutates_args=("local_projected", "workspace", "flags"),
)
def _start_dspark_main_proj_flags(
    auxiliary: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    stream: int,
) -> None:
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    kinds = ("none", "multiplier", "reciprocal")
    aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
    aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
    with torch.cuda.stream(aux):
        packed_out_workspace(
            auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
            kinds[main_scale_kind], None, main_plan, "any", flags=flags,
        )


@_start_dspark_main_proj_flags.register_fake
def _fake_start_dspark_main_proj_flags(
    auxiliary, main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    local_projected, workspace, flags, stream,
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_main_proj",
    mutates_args=("local_projected", "workspace"),
)
def _join_dspark_main_proj(
    dependency: torch.Tensor,
    dependencies: list[torch.Tensor],
    auxiliary: torch.Tensor,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    stream: int,
) -> None:
    torch.cuda.current_stream(local_projected.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=local_projected.device)
    )


@_join_dspark_main_proj.register_fake
def _fake_join_dspark_main_proj(
    dependency, dependencies, auxiliary, local_projected, workspace, stream
):
    pass


_CONTEXT_TAIL_HANDLES = itertools.count(1)
_CONTEXT_TAIL_OWNERS: weakref.WeakValueDictionary[int, "PreparedContext"] = weakref.WeakValueDictionary()


@torch.library.custom_op(
    "flare::start_dspark_context_tail",
    mutates_args=("gathered", "main_out", "kv_out", "kv_workspace", "kv_bases"),
)
def _start_dspark_context_tail(
    local_projected: torch.Tensor,
    dependencies: list[torch.Tensor],
    gathered: torch.Tensor,
    main_out: torch.Tensor,
    kv_out: torch.Tensor,
    kv_workspace: torch.Tensor,
    kv_bases: list[torch.Tensor],
    handle: int,
    stream: int,
) -> None:
    """Overlap context_collective AG -> strided main_norm -> context_kv on aux with decoder.commit."""
    owner = _CONTEXT_TAIL_OWNERS[handle]
    if local_projected.is_cuda and stream != 0:
        aux = torch.cuda.ExternalStream(stream, device=local_projected.device)
        aux.wait_stream(torch.cuda.current_stream(local_projected.device))
        with torch.cuda.stream(aux):
            owner._run_tail_eager(local_projected, gathered, main_out, kv_out, kv_workspace, kv_bases)
    else:
        owner._run_tail_eager(local_projected, gathered, main_out, kv_out, kv_workspace, kv_bases)


@_start_dspark_context_tail.register_fake
def _fake_start_dspark_context_tail(
    local_projected, dependencies, gathered, main_out, kv_out, kv_workspace, kv_bases, handle, stream
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_context_tail",
    mutates_args=("kv_out",),
)
def _join_dspark_context_tail(
    counts: torch.Tensor,
    dependencies: list[torch.Tensor],
    auxiliary: torch.Tensor,
    local_projected: torch.Tensor,
    main_workspace: torch.Tensor,
    gathered: torch.Tensor,
    main_out: torch.Tensor,
    kv_out: torch.Tensor,
    kv_workspace: torch.Tensor,
    kv_bases: list[torch.Tensor],
    stream: int,
) -> None:
    """Join auxiliary context tail stream after decoder.commit and before draft KV writes."""
    if kv_out.is_cuda and stream != 0:
        torch.cuda.current_stream(kv_out.device).wait_stream(
            torch.cuda.ExternalStream(stream, device=kv_out.device)
        )


@_join_dspark_context_tail.register_fake
def _fake_join_dspark_context_tail(
    counts, dependencies, auxiliary, local_projected, main_workspace,
    gathered, main_out, kv_out, kv_workspace, kv_bases, stream,
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_main_proj_flags",
    mutates_args=("local_projected", "workspace", "flags"),
)
def _join_dspark_main_proj_flags(
    dependency: torch.Tensor,
    dependencies: list[torch.Tensor],
    auxiliary: torch.Tensor,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    stream: int,
) -> None:
    torch.cuda.current_stream(local_projected.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=local_projected.device)
    )


@_join_dspark_main_proj_flags.register_fake
def _fake_join_dspark_main_proj_flags(
    dependency, dependencies, auxiliary, local_projected, workspace, flags, stream
):
    pass


@triton.jit
def _mark_accepted_tree_context_slots_kernel(
    QueryStartLoc,
    Starts,
    StateRows,
    Counts,
    AcceptedPath,
    OutSlots,
    PATH_STRIDE: tl.constexpr,
    PATH_WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    """Map accepted tree path steps to circular draft context window slots."""
    step = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    count = tl.load(Counts + req).to(tl.int64)
    row = tl.load(StateRows + req).to(tl.int64)
    min_step = tl.maximum(count - 128, 0)
    if (step < min_step) | (step >= count) | (step >= PATH_WIDTH) | (row <= 0):
        return
    q_beg = tl.load(QueryStartLoc + req).to(tl.int64)
    q_end = tl.load(QueryStartLoc + req + 1).to(tl.int64)
    local_node = tl.load(AcceptedPath + req * PATH_STRIDE + step).to(tl.int64)
    src = q_beg + local_node
    if (local_node < 0) | (src < q_beg) | (src >= q_end) | (src >= MAX_TOKENS):
        return
    pos = tl.load(Starts + req).to(tl.int64) + step
    tl.store(OutSlots + src, row * 128 + (pos & 127))


def _build_tree_context_slots(metadata, counts: torch.Tensor, accepted_path: torch.Tensor) -> torch.Tensor:
    m = metadata
    tokens = int(m.positions.numel())
    rows = int(m.starts.numel())
    if accepted_path.ndim != 2 or int(accepted_path.shape[0]) != rows:
        raise ValueError(
            f"accepted_path must have shape ({rows}, path_width), got {tuple(accepted_path.shape)}"
        )
    slots = torch.full((tokens,), -1, dtype=torch.int64, device=m.positions.device)
    path_c = accepted_path.contiguous()
    path_width = int(path_c.shape[1])
    if path_width == 0 or rows == 0 or tokens == 0:
        return slots
    if slots.is_cuda and path_c.is_cuda:
        torch.library.wrap_triton(_mark_accepted_tree_context_slots_kernel)[(path_width, rows)](
            m.query_start_loc.contiguous(),
            m.starts.contiguous(),
            m.state_rows.contiguous(),
            counts.contiguous(),
            path_c,
            slots,
            PATH_STRIDE=path_c.stride(0),
            PATH_WIDTH=path_width,
            MAX_TOKENS=tokens,
            num_warps=1,
        )
        return slots
    qsl = m.query_start_loc.detach().cpu().tolist()
    starts = m.starts.detach().cpu().tolist()
    srows = m.state_rows.detach().cpu().tolist()
    cnts = counts.detach().cpu().tolist()
    paths = path_c.detach().cpu().tolist()
    for req in range(rows):
        cnt = int(cnts[req])
        srow = int(srows[req])
        if cnt <= 0 or srow <= 0:
            continue
        q_beg = int(qsl[req])
        q_end = int(qsl[req + 1])
        hi = min(cnt, path_width)
        for step in range(max(cnt - 128, 0), hi):
            local_node = int(paths[req][step])
            if local_node < 0:
                continue
            src = q_beg + local_node
            if q_beg <= src < q_end and src < tokens:
                slots[src] = srow * 128 + ((int(starts[req]) + step) & 127)
    return slots


class PreparedContext:
    """Project accepted target feedback into persistent draft context rings."""

    SIDE_PURPOSE = "dspark-context"
    side_task = None
    fused_commit = False
    compact = False
    project = None
    _tail_overlap_supported = False

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 cache_format="deepseek_v41", compact_prefill=False, side_stream=False,
                 runtime=None, coordinator=None, examples=None):
        from hyperflare_recipes.components import collectives

        self.runtime = runtime
        tokens, device = auxiliary.shape[0], auxiliary.device
        self.compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > 128
        if self.compact and tokens != 128:
            raise ValueError("compact prefill feedback must contain the retained 128-row suffix")
        hidden = weights.config.text["hidden_size"]
        main_weight = weights.draft.main_projection
        local_hidden = main_weight.shape[0] if isinstance(main_weight, torch.Tensor) else main_weight.out_features
        world_size = getattr(getattr(weights, "shard", None), "world_size", 1)

        def _decl(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, "dspark_context." + role, shape, dtype, device)
            return torch.empty(shape, dtype=dtype, device=device)

        projected = _decl("projected", (tokens, hidden))
        main = _decl("main", (tokens, hidden))
        kv = _decl("kv", (tokens, 512 * len(weights.draft.layers)))
        normalized = _decl("normalized", (tokens, 512))
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        self._gather_runtime = None if local_hidden == hidden else runtime
        local_projected = None
        padded_hidden = hidden
        gathered_projected = projected
        main_ex = {"examples": examples, "example_role": "dspark_context.main"} if examples is not None else {}
        kv_ex = {"examples": examples, "example_role": "dspark_context.kv"} if examples is not None else {}
        if local_hidden == hidden:
            self.gather = None
            self._main_proj_op = QuantizedProjection(auxiliary, main_weight, projected,
                session=session, name=name + ".main", workspace=workspace, activation_mode="auto",
                **main_ex).functional(session=session)
            self.project = self._main_proj_op
            overlap_buffers = [projected, main, kv]
        else:
            padded_hidden = local_hidden * world_size
            valid_exact = hidden % world_size == 0 and local_hidden == hidden // world_size
            valid_padded = (
                world_size >= 2
                and padded_hidden > hidden
                and local_hidden % 64 == 0
                and padded_hidden - hidden < world_size * 64
            )
            if world_size < 2 or not (valid_exact or valid_padded):
                raise ValueError(
                    f"draft main_projection output width {local_hidden} must equal hidden_size {hidden}, "
                    f"hidden_size // world_size ({hidden} // {world_size}), or 64-aligned padded partition"
                )
            if runtime is None:
                raise ValueError("output-sharded draft main_projection requires a collective all-gather runtime")
            local_projected = _decl("local_projected", (tokens, local_hidden))
            self._main_proj_op = QuantizedProjection(auxiliary, main_weight, local_projected,
                session=session, name=name + ".main", workspace=workspace, activation_mode="auto",
                **main_ex).functional(session=session)
            gathered_projected = (
                projected if padded_hidden == hidden
                else _decl("gathered_projected", (tokens, padded_hidden))
            )
            self.gather = _prepare_context_gather(local_projected, gathered_projected, runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".main_gather")
            self.project = _ShardedMainProjection(
                self._main_proj_op, self.gather, hidden=hidden if padded_hidden != hidden else None
            )
            overlap_buffers = [local_projected, gathered_projected, main, kv]
        norm_input = (
            projected
            if (self.gather is None or padded_hidden == hidden)
            else gathered_projected[:, :hidden]
        )
        self.norm = PreparedRMSNorm(norm_input, weights.draft.main_norm, main,
            eps=weights.config.text["rms_norm_eps"], session=session, name=name + ".main_norm").functional()
        self.context_projection = QuantizedProjection(main, weights.draft.context_kv, kv,
            session=session, name=name + ".kv", workspace=workspace, activation_mode="auto",
            **kv_ex).functional(session=session)
        self.rotary = Rotary(weights.config, device)
        self.eps = float(weights.config.text["rms_norm_eps"])
        self.fused_commit = (
            cache_format == "deepseek_v41"
            and len(weights.draft.layers) == 3
            and auxiliary.is_cuda
            and all(
                layer.attention["kv_norm"].shape == (512,)
                and layer.attention["kv_norm"].dtype == weights.draft.layers[0].attention["kv_norm"].dtype
                for layer in weights.draft.layers
            )
        )
        self.fused_stage_norm_rope = (
            not self.fused_commit and device.type == "cuda" and len(weights.draft.layers) > 0
        )
        self.kv_norm_weights = None
        self.draft_windows = None
        self.stages = []
        if self.fused_commit:
            norm_weights = [layer.attention["kv_norm"] for layer in weights.draft.layers]
            for weight in norm_weights:
                record_numeric_tensor(weight)
            self.kv_norm_weights = persistent_copy(torch.stack(norm_weights, dim=0).contiguous())
            record_numeric_tensor(self.kv_norm_weights)
            self.draft_windows = tuple(pool.window(index, draft=True) for index in range(3))
        else:
            if self.fused_stage_norm_rope:
                self.kv_norm_weights = persistent_copy(torch.stack([
                    layer.attention["kv_norm"] for layer in weights.draft.layers
                ]))
                record_numeric_tensor(self.kv_norm_weights)
            for index, layer in enumerate(weights.draft.layers):
                norm = (None if self.fused_stage_norm_rope else PreparedRMSNorm(
                    kv[:, index * 512:(index + 1) * 512], layer.attention["kv_norm"],
                    normalized, eps=self.eps, session=session,
                    name=f"{name}.{index}.norm").functional())
                writer = PreparedCompressedCacheWriter(normalized, pool.window(index, draft=True), slots,
                    page_size=128, kind="swa", session=session, name=f"{name}.{index}.write", cache_format=cache_format)
                self.stages.append((norm, writer.functional(session=session)))
        self.side_task = None
        if side_stream and not self.compact and self.gather is None:
            from hyperflare_recipes.components.side_streams import register

            if self.norm.add_residual or self.norm.stage_source:
                raise ValueError("the context side stream runs the plain main norm only")
            self.side_task = register(self._run_side, self.SIDE_PURPOSE, device)
        self.stream = (
            workspace.auxiliary_stream
            if isinstance(workspace, ScratchArena) and getattr(workspace, "overlap", False)
            else None
        )
        self.stream_handle = None if self.stream is None else self.stream.cuda_stream
        self._overlap_buffer_layouts = tuple((tuple(t.shape), t.dtype) for t in overlap_buffers)
        self._overlap_workspace_nbytes = 256
        self._main_output_layout = (
            (tuple(local_projected.shape), local_projected.dtype) if self.gather is not None else None
        )
        self._main_workspace_nbytes = 256
        self._main_overlap_supported = (
            not self.compact
            and self.stream_handle is not None
            and self.gather is not None
            and isinstance(self._main_proj_op, QuantizedProjection)
            and not getattr(self._main_proj_op, "sm103", True)
            and getattr(self._main_proj_op, "encoded", None) is None
            and getattr(self._main_proj_op, "encoded_layout", None) is None
            and getattr(self._main_proj_op, "bias", None) is None
        )
        self._overlap_supported = (
            not self.compact
            and (self.fused_stage_norm_rope or self.fused_commit)
            and padded_hidden == hidden
            and self.stream_handle is not None
            and isinstance(self._main_proj_op, QuantizedProjection)
            and isinstance(self.context_projection, QuantizedProjection)
            and not getattr(self._main_proj_op, "sm103", True)
            and not getattr(self.context_projection, "sm103", True)
            and getattr(self._main_proj_op, "encoded", None) is None
            and getattr(self._main_proj_op, "encoded_layout", None) is None
            and getattr(self.context_projection, "encoded", None) is None
            and getattr(self.context_projection, "encoded_layout", None) is None
            and getattr(self._main_proj_op, "bias", None) is None
            and getattr(self.context_projection, "bias", None) is None
            and not getattr(self.norm, "add_residual", True)
            and not getattr(self.norm, "stage_source", True)
            and (
                self.gather is None
                or (
                    hasattr(self.gather, "parts")
                    and hasattr(self.gather, "bounds")
                    and not collectives._roce(runtime)
                )
            )
        )
        self.plans = []
        self._main_weights = self._kv_weights = None
        self._main_gain = self._main_act_scale = None
        self._kv_gain = self._kv_act_scale = None
        self._main_scale_kind = self._kv_scale_kind = 0
        self._gather_parts = ()
        self._gather_starts = []
        self._gather_ends = []
        self._main_flags: torch.Tensor | None = None
        self._context_flag_tensors: list[torch.Tensor] = []
        self._context_flag_indices: list[int] = []
        if self._overlap_supported or self._main_overlap_supported:
            from b12x.gemm.blockscaled import weight_parts as _weight_parts

            kinds = ("none", "multiplier", "reciprocal")
            m_vals, m_scales, m_gain, m_fp4 = _weight_parts(self._main_proj_op.weight)
            if m_scales.dtype == torch.float8_e8m0fnu:
                m_scales = m_scales.view(torch.uint8)
            self._main_weights = (m_vals, m_scales)
            self._main_gain = m_gain
            self._main_act_scale = self._main_proj_op.activation_scale
            self._main_scale_kind = kinds.index(
                self._main_proj_op.weight.global_scale_kind if m_fp4 else (
                    getattr(self._main_proj_op.weight, "global_scale_kind", "multiplier")
                    if m_gain is not None else "none"
                )
            )
            self.plans = [self._main_proj_op.plan.handle]
            if self._overlap_supported:
                k_vals, k_scales, k_gain, k_fp4 = _weight_parts(self.context_projection.weight)
                if k_scales.dtype == torch.float8_e8m0fnu:
                    k_scales = k_scales.view(torch.uint8)
                self._kv_weights = (k_vals, k_scales)
                self._kv_gain = k_gain
                self._kv_act_scale = self.context_projection.activation_scale
                self._kv_scale_kind = kinds.index(
                    self.context_projection.weight.global_scale_kind if k_fp4 else (
                        getattr(self.context_projection.weight, "global_scale_kind", "multiplier")
                        if k_gain is not None else "none"
                    )
                )
                self.plans = [
                    self._main_proj_op.plan.handle,
                    self.norm.plan.handle,
                    self.context_projection.plan.handle,
                ]
                if self.gather is not None:
                    self._gather_parts = tuple(self.gather.parts)
                    self._gather_starts = [begin for begin, _ in self.gather.bounds]
                    self._gather_ends = [end for _, end in self.gather.bounds]
            register_finalizer(session, self._finalize_overlap)
        self._tail_overlap_supported = bool(
            self._main_overlap_supported
            and self.gather is not None
            and hasattr(self.gather, "bounds")
            and hasattr(self.gather, "parts")
            and hasattr(self.gather, "output_layout")
            and not getattr(self.norm, "add_residual", False)
            and not getattr(self.norm, "stage_source", False)
            and hasattr(self.context_projection, "allocate")
            and hasattr(self.context_projection, "run_into")
        )
        self._tail_main_shape = (tokens, hidden)
        self._tail_handle = None
        if self._tail_overlap_supported:
            self._tail_handle = next(_CONTEXT_TAIL_HANDLES)
            _CONTEXT_TAIL_OWNERS[self._tail_handle] = self

    def _finalize_overlap(self):
        main_bytes = getattr(self._main_proj_op, "workspace_nbytes", None)
        if main_bytes is None:
            main_bytes = self._main_proj_op.plan.memory_requirements().scratch_nbytes
        self._main_workspace_nbytes = max(256, ((int(main_bytes) + 255) // 256) * 256)
        self._main_flags = ensure_persistent_flags(self._main_proj_op)
        if self._overlap_supported:
            kv_bytes = getattr(self.context_projection, "workspace_nbytes", None)
            if kv_bytes is None:
                kv_bytes = self.context_projection.plan.memory_requirements().scratch_nbytes
            self._overlap_workspace_nbytes = max(256, ((max(int(main_bytes), int(kv_bytes)) + 255) // 256) * 256)
            kv_flags = ensure_persistent_flags(self.context_projection)
            self._context_flag_tensors, self._context_flag_indices = pack_persistent_flags(
                (self._main_flags, kv_flags)
            )
            self.plans = [
                self._main_proj_op.plan.handle,
                self.norm.plan.handle,
                self.context_projection.plan.handle,
            ]
        else:
            self.plans = [self._main_proj_op.plan.handle]

    def can_overlap_with(self, *other_runtimes) -> bool:
        return self._overlap_supported and (
            self._gather_runtime is None or all(rt is not self._gather_runtime for rt in other_runtimes)
        )

    def can_overlap_main(self) -> bool:
        """True when the local sharded ``main_proj`` GEMM can overlap without touching any collective."""
        return self._main_overlap_supported

    def can_overlap_tail(self) -> bool:
        """True when ``context_collective AG -> main_norm -> context_kv`` can overlap with ``decoder.commit``."""
        return self._tail_overlap_supported

    def _run_tail_eager(self, local_projected, gathered, main_out, kv_out, kv_workspace, kv_bases):
        for (begin, end), part in zip(self.gather.bounds, self.gather.parts, strict=True):
            part.run_eager(local_projected[begin:end], gathered[begin:end])
        hidden = getattr(self.project, "hidden", None)
        norm_in = gathered[:, :hidden] if hidden is not None else gathered
        norm = self.norm
        torch.ops.b12x.hyperconnection_grouped_rmsnorm(
            norm_in, norm.weight, main_out, norm.eps, norm.plan.handle, norm.zero_centered
        )
        self.context_projection.run_into(
            main_out, kv_out, kv_workspace, encoded_bases=tuple(kv_bases) if kv_bases else None
        )

    def start_context_tail(self, state, counts, *, dependencies=()):
        """Launch ``context_collective AG -> strided main_norm -> context_kv`` on ``auxiliary_stream``."""
        if not self._tail_overlap_supported:
            raise RuntimeError("overlapped DSpark context tail is not enabled for this configuration")
        auxiliary, local_projected, main_workspace = state
        device = local_projected.device
        g_shape, g_stride, g_dtype = self.gather.output_layout
        gathered = torch.empty_strided(g_shape, g_stride, dtype=g_dtype, device=device)
        main_out = torch.empty(self._tail_main_shape, dtype=torch.bfloat16, device=device)
        kv_out, kv_workspace, kv_bases = self.context_projection.allocate(device)
        kv_bases_list = list(kv_bases or ())
        deps = [counts, *dependencies]
        _start_dspark_context_tail(
            local_projected, deps, gathered, main_out, kv_out, kv_workspace, kv_bases_list,
            self._tail_handle, self.stream_handle,
        )
        return (auxiliary, local_projected, main_workspace, gathered, main_out, kv_out, kv_workspace, kv_bases_list)

    def finish_context_tail(self, tail_state, counts, metadata, *, dependencies=(), angles=None, accepted_path=None):
        """Join the auxiliary context tail stream after ``decoder.commit``, then write draft KV caches."""
        if not self._tail_overlap_supported:
            raise RuntimeError("overlapped DSpark context tail is not enabled for this configuration")
        (
            auxiliary, local_projected, main_workspace, gathered, main_out, kv_out, kv_workspace, kv_bases_list
        ) = tail_state
        _join_dspark_context_tail(
            counts, list(dependencies), auxiliary, local_projected, main_workspace,
            gathered, main_out, kv_out, kv_workspace, kv_bases_list, self.stream_handle,
        )
        m = metadata
        positions = m.positions
        if accepted_path is not None:
            if self.compact:
                raise ValueError("PreparedContext accepted_path is incompatible with compact=True")
            compute_slot = False
            slots = _build_tree_context_slots(m, counts, accepted_path)
        else:
            compute_slot = self.fused_commit and not self.compact
            if compute_slot:
                slots = positions
            else:
                offset = positions - m.starts[m.requests]
                count = counts[m.requests]
                live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
                slots = torch.where(live, m.state_rows[m.requests] * 128 + positions % 128, -1)
        if self.fused_commit:
            self._commit_kv_fused(kv_out, m, counts, positions, slots, compute_slot=compute_slot, angles=angles)
        else:
            self._commit_kv(kv_out, positions, slots)

    def start_prepare(self, auxiliary, metadata, *, anchors=()):
        """Launch context projection, gather, RMSNorm, and RoPE on the auxiliary stream."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped DSpark context preparation is not enabled for this configuration")
        device = auxiliary.device
        buffers = [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self._overlap_buffer_layouts]
        workspace_buf = torch.empty((self._overlap_workspace_nbytes,), dtype=torch.uint8, device=device)
        num_layers = len(self.draft_windows) if self.fused_commit else len(self.stages)
        normalized_all = torch.empty(
            (num_layers, auxiliary.shape[0], 512), dtype=torch.bfloat16, device=device
        )
        gather_handles = [-1 if part.single else part.handle for part in self._gather_parts]
        flag_tensors = getattr(self, "_context_flag_tensors", None)
        if flag_tensors:
            _start_dspark_context_flags(
                auxiliary, metadata.positions,
                self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
                self._main_scale_kind, self.plans[0],
                self.norm.weight, self.norm.eps, self.plans[1], self.norm.zero_centered,
                self._kv_weights[0], self._kv_weights[1], self._kv_gain, self._kv_act_scale,
                self._kv_scale_kind, self.plans[2],
                self.kv_norm_weights, self.rotary.frequencies[False], num_layers, self.eps,
                gather_handles, self._gather_starts, self._gather_ends,
                buffers, workspace_buf, normalized_all,
                flag_tensors, self._context_flag_indices, self.stream_handle,
            )
        else:
            _start_dspark_context(
                auxiliary, metadata.positions,
                self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
                self._main_scale_kind, self.plans[0],
                self.norm.weight, self.norm.eps, self.plans[1], self.norm.zero_centered,
                self._kv_weights[0], self._kv_weights[1], self._kv_gain, self._kv_act_scale,
                self._kv_scale_kind, self.plans[2],
                self.kv_norm_weights, self.rotary.frequencies[False], num_layers, self.eps,
                gather_handles, self._gather_starts, self._gather_ends,
                buffers, workspace_buf, normalized_all, self.stream_handle,
            )
        for anchor in anchors:
            order_barrier(anchor, [normalized_all])
        return auxiliary, metadata.positions, buffers, workspace_buf, normalized_all

    def start_prepare_main(self, auxiliary, *, anchors=()):
        """Launch only the local sharded ``main_proj`` GEMM on the auxiliary stream.

        Because no collective runs on the auxiliary stream, single-channel RoCE
        collectives on the main stream remain strictly serialized across ranks.
        """
        if not self._main_overlap_supported:
            raise RuntimeError("overlapped DSpark main projection is not enabled for this configuration")
        device = auxiliary.device
        shape, dtype = self._main_output_layout
        local_projected = torch.empty(shape, dtype=dtype, device=device)
        workspace_buf = torch.empty((self._main_workspace_nbytes,), dtype=torch.uint8, device=device)
        main_flags = getattr(self, "_main_flags", None)
        if main_flags is not None:
            _start_dspark_main_proj_flags(
                auxiliary,
                self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
                self._main_scale_kind, self.plans[0],
                local_projected, workspace_buf, main_flags, self.stream_handle,
            )
        else:
            _start_dspark_main_proj(
                auxiliary,
                self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
                self._main_scale_kind, self.plans[0],
                local_projected, workspace_buf, self.stream_handle,
            )
        for anchor in anchors:
            order_barrier(anchor, [local_projected])
        return auxiliary, local_projected, workspace_buf

    def _commit_kv_fused(self, kv, metadata, counts, positions, slots, *, compute_slot=False, angles=None):
        w0, w1, w2 = self.draft_windows
        rows = kv.shape[0]
        if angles is None:
            angles = torch.empty((rows, 64), dtype=torch.float32, device=kv.device)
            torch.library.wrap_triton(_rotary_angles_kernel)[(rows,)](
                positions, self.rotary.frequencies[False], angles, True, num_warps=1)
        torch.library.wrap_triton(_draft_kv_commit_3l_kernel)[(rows, 3)](
            kv, self.kv_norm_weights, angles, slots,
            metadata.positions, metadata.requests, metadata.starts, counts, metadata.state_rows,
            w0, w1, w2, kv.stride(0),
            w0.stride(0), w1.stride(0), w2.stride(0),
            w0.shape[0] * 128, w1.shape[0] * 128, w2.shape[0] * 128,
            self.eps, compute_slot, num_warps=4)

    def _commit_kv(self, kv, positions, slots):
        if self.fused_stage_norm_rope:
            normalized_all = torch.empty((len(self.stages), kv.shape[0], 512), dtype=torch.bfloat16, device=kv.device)
            torch.library.wrap_triton(_context_kv_norm_rope_kernel)[(kv.shape[0], len(self.stages))](
                kv, self.kv_norm_weights, positions, self.rotary.frequencies[False], normalized_all,
                kv.stride(0), normalized_all.stride(0), normalized_all.stride(1), self.eps, num_warps=4)
            for index, (_, writer) in enumerate(self.stages):
                writer(normalized_all[index], slots)
        else:
            for index, (norm, writer) in enumerate(self.stages):
                normalized = norm(kv[:, index * 512:(index + 1) * 512])
                self.rotary.apply(normalized, positions.clamp_min(0), compressed=False)
                writer(normalized, slots)

    def commit_prepared_main(
        self,
        state,
        counts,
        metadata,
        *,
        dependencies=(),
        angles=None,
        accepted_path: torch.Tensor | None = None,
    ):
        """Join the auxiliary ``main_proj`` stream, then run gather, context KV, and cache writes on the main stream."""
        if not self._main_overlap_supported:
            raise RuntimeError("overlapped DSpark main projection is not enabled for this configuration")
        auxiliary, local_projected, workspace_buf = state
        main_flags = getattr(self, "_main_flags", None)
        if main_flags is not None:
            _join_dspark_main_proj_flags(
                counts, list(dependencies), auxiliary, local_projected, workspace_buf, main_flags, self.stream_handle
            )
        else:
            _join_dspark_main_proj(
                counts, list(dependencies), auxiliary, local_projected, workspace_buf, self.stream_handle
            )
        m = metadata
        positions = m.positions
        if accepted_path is not None:
            if self.compact:
                raise ValueError("PreparedContext accepted_path is incompatible with compact=True")
            compute_slot = False
            slots = _build_tree_context_slots(m, counts, accepted_path)
        else:
            compute_slot = self.fused_commit and not self.compact
            if compute_slot:
                slots = positions
            else:
                offset = positions - m.starts[m.requests]
                count = counts[m.requests]
                live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
                slots = torch.where(live, m.state_rows[m.requests] * 128 + positions % 128, -1)
        projected = self.gather(local_projected)
        if getattr(self.project, "hidden", None) is not None:
            projected = projected[:, :self.project.hidden]
        kv = self.context_projection(self.norm(projected))
        if self.fused_commit:
            self._commit_kv_fused(kv, m, counts, positions, slots, compute_slot=compute_slot, angles=angles)
        else:
            self._commit_kv(kv, positions, slots)

    def commit_prepared(
        self,
        state,
        counts,
        metadata,
        *,
        accepted_path: torch.Tensor | None = None,
    ):
        """Join the auxiliary context preparation stream and commit accepted KV rows."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped DSpark context preparation is not enabled for this configuration")
        auxiliary, positions, buffers, workspace_buf, normalized_all = state
        flag_tensors = getattr(self, "_context_flag_tensors", None)
        if flag_tensors:
            _join_dspark_context_flags(
                counts, auxiliary, positions, buffers, workspace_buf, normalized_all, flag_tensors, self.stream_handle
            )
        else:
            _join_dspark_context(
                counts, auxiliary, positions, buffers, workspace_buf, normalized_all, self.stream_handle
            )
        m = metadata
        if accepted_path is not None:
            if self.compact:
                raise ValueError("PreparedContext accepted_path is incompatible with compact=True")
            slots = _build_tree_context_slots(m, counts, accepted_path)
        else:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
            slots = torch.where(live, m.state_rows[m.requests] * 128 + positions % 128, -1)
        if self.fused_commit:
            w0, w1, w2 = self.draft_windows
            torch.library.wrap_triton(_draft_kv_write_3l_kernel)[(normalized_all.shape[1], 3)](
                normalized_all, slots, w0, w1, w2,
                normalized_all.stride(0), normalized_all.stride(1),
                w0.stride(0), w1.stride(0), w2.stride(0),
                w0.shape[0] * 128, w1.shape[0] * 128, w2.shape[0] * 128,
                num_warps=4,
            )
            return
        for index, (_, writer) in enumerate(self.stages):
            writer(normalized_all[index], slots)

    def functional(self):
        return self

    def _run_side(self, inputs, outputs):
        auxiliary, = inputs
        projected, project_workspace, main, kv, kv_workspace, *bases = outputs
        first = 3 if self.project.allocates_bases else 0
        project_bases = tuple(bases[:first]) or None
        kv_bases = tuple(bases[first:]) or None
        self.project.run_into(auxiliary, projected, project_workspace, encoded_bases=project_bases)
        norm = self.norm
        torch.ops.b12x.hyperconnection_grouped_rmsnorm(projected, norm.weight, main, norm.eps, norm.plan.handle,
                                                       norm.zero_centered)
        self.context_projection.run_into(main, kv, kv_workspace, encoded_bases=kv_bases)

    def start(self, auxiliary):
        if self.side_task is None:
            return None
        device = auxiliary.device
        projected, project_workspace, project_bases = self.project.allocate(device)
        main = torch.empty(projected.shape, dtype=torch.bfloat16, device=device)
        kv, kv_workspace, kv_bases = self.context_projection.allocate(device)
        outputs = [projected, project_workspace, main, kv, kv_workspace, *(project_bases or ()), *(kv_bases or ())]
        self.side_task.launch(auxiliary, [auxiliary], outputs)
        return [auxiliary], outputs

    def __call__(self, auxiliary, counts, metadata, *, pending=None, angles=None, accepted_path=None):
        m = metadata
        if accepted_path is not None:
            if self.compact:
                raise ValueError("PreparedContext accepted_path is incompatible with compact=True")
            positions = m.positions
            slots = _build_tree_context_slots(m, counts, accepted_path)
            if pending is None:
                kv = self.context_projection(self.norm(self.project(auxiliary)))
            else:
                inputs, outputs = pending
                self.side_task.join(counts, inputs, outputs)
                kv = outputs[3]
            if self.fused_commit:
                self._commit_kv_fused(kv, m, counts, positions, slots, compute_slot=False, angles=angles)
            else:
                self._commit_kv(kv, positions, slots)
            return
        compute_slot = self.fused_commit and not self.compact
        if self.compact:
            offsets = torch.arange(auxiliary.shape[0], device=auxiliary.device)
            count = counts[0].long()
            kept = count.clamp(max=128)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            live = (offsets < kept) & (positions >= 0)
            slots = torch.where(live, m.state_rows[0] * 128 + positions % 128, -1)
            positions = torch.where(live, positions, -1)
        elif compute_slot:
            positions = m.positions
            slots = positions
        else:
            positions = m.positions
            offset = positions - m.starts[m.requests]
            count = counts[m.requests]
            live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
            slots = torch.where(live, m.state_rows[m.requests] * 128 + positions % 128, -1)
        if pending is None:
            kv = self.context_projection(self.norm(self.project(auxiliary)))
        else:
            inputs, outputs = pending
            self.side_task.join(counts, inputs, outputs)
            kv = outputs[3]
        if self.fused_commit:
            self._commit_kv_fused(kv, m, counts, positions, slots, compute_slot=compute_slot, angles=angles)
        else:
            self._commit_kv(kv, positions, slots)


class PreparedMarkovEmbedding:
    """Retain replicated predecessor embeddings for fused transition proposals."""

    def __init__(self, weights, tokens, *, session, name):
        embedding = torch.zeros((tokens.numel(), weights.config.draft.markov_rank),
                                     dtype=torch.bfloat16, device=tokens.device)
        self.embed = PreparedEmbedding(weights.draft.markov_embedding, tokens, embedding,
                                       session=session, name=name + ".embed").functional(session=session, dynamic_inputs=True)


    def __call__(self, tokens):
        return self.embed(token_ids=tokens)


class PreparedMarkov:
    """Project FP32 transition logits from replicated or vocabulary-sharded weights.

    A replicated head runs independently on each rank without a collective.
    A sharded head uses the supplied runtime to gather its FP32 bits unchanged.
    NVFP4 A16 projections produce BF16 logits that are widened before addition;
    row-scaled E4M3 projections write FP32 logits directly.
    """

    def __init__(self, weights, tokens, *, runtime, coordinator, session, name):
        rows, device = tokens.numel(), tokens.device
        embedding = torch.zeros(
            (rows, weights.config.draft.markov_rank), dtype=torch.bfloat16, device=device
        )
        head = weights.draft.markov_head
        columns = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
        expected_columns = 129280 if runtime is None else 129280 // weights.shard.world_size
        if columns != expected_columns:
            raise ValueError("Markov head vocabulary partition must match its gather runtime")
        local = torch.zeros((rows, columns), dtype=torch.float32, device=device)
        projected = local if isinstance(head, (torch.Tensor, RowScaledFP8MarkovWeight)) else torch.empty(
            (rows, columns), dtype=torch.bfloat16, device=device)
        logits = local if runtime is None else torch.zeros((rows, 129280), dtype=torch.float32, device=device)
        self.embed = PreparedEmbedding(
            weights.draft.markov_embedding, tokens, embedding, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(embedding, head, projected,
                session=session, name=name + ".head").functional(session=session)
        else:
            projection = UnquantizedProjection if isinstance(head, torch.Tensor) else QuantizedProjection
            options = {} if isinstance(head, torch.Tensor) else {"activation_mode": "a16"}
            self.projection = projection(embedding, head, projected,
                                         session=session, name=name + ".head", **options).functional(session=session)
        self.gather = None if runtime is None else PreparedAllGather(
            local.view(torch.bfloat16),
            logits.view(torch.bfloat16),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".gather",
        ).functional(session=session)

    def __call__(self, tokens):
        logits = self.projection(self.embed(token_ids=tokens)).float()
        if self.gather is not None:
            logits = self.gather(logits.view(torch.bfloat16)).view(torch.float32)
        return logits


class _ShardedMainProjection:
    """Run an output-sharded ``mtp.0.main_proj`` projection and gather its BF16 columns."""

    def __init__(self, local, gather, *, hidden=None):
        self.local = local
        self.gather = gather
        self.hidden = hidden

    def __call__(self, auxiliary):
        gathered = self.gather(self.local(auxiliary))
        if self.hidden is not None:
            return gathered[:, :self.hidden]
        return gathered


class _ChunkedRoceAllGather:
    """Row-chunked column all-gather for RoCE payloads exceeding ``runtime.max_gather_bytes``."""

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        from hyperflare_recipes.components import collectives

        rows = source.shape[0]
        row_bytes = source.shape[1] * source.element_size()
        step = runtime.max_gather_bytes // row_bytes
        if step < 1:
            raise ValueError("one draft context row exceeds the RoCE all-gather capacity")
        self.bounds = tuple((start, min(start + step, rows)) for start in range(0, rows, step))
        self.parts = tuple(
            collectives.PreparedAllGather(
                source[begin:end],
                output[begin:end],
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=name if len(self.bounds) == 1 else f"{name}.{index}",
            ).functional(session=session)
            for index, (begin, end) in enumerate(self.bounds)
        )
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)

    def __call__(self, source):
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        for (begin, end), part in zip(self.bounds, self.parts, strict=True):
            part(source[begin:end], output[begin:end])
        return output


def _prepare_context_gather(source, output, *, runtime, coordinator, session, name):
    """Prepare a functional BF16 column all-gather sized for any context row count."""
    from hyperflare_recipes.components import collectives

    if collectives._roce(runtime) and source.numel() * source.element_size() > runtime.max_gather_bytes:
        return _ChunkedRoceAllGather(
            source, output, runtime=runtime, session=session, coordinator=coordinator, name=name
        )
    return collectives.PreparedChunkedAllGather(
        source, output, runtime=runtime, session=session, coordinator=coordinator, name=name
    ).functional(session=session)
