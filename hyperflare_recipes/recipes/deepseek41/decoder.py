# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel DeepSeek text stack with lagged hyperconnections."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
import inspect

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    ConcurrentAllGather, ConcurrentAllReduce, ConcurrentAllToAll, ConcurrentGatherShards,
    ConcurrentReduceScatter, PreparedAllGather, PreparedAllReduce, PreparedAllToAll,
    PreparedChunkedGatherShards, PreparedEpAllToAll, PreparedGatherShards,
    PreparedReduceScatter, _roce_reserve_sms, ep_runtime_max_local_tokens, row_shard_surfaces,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.ring_commit import PreparedRingCommit
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mhc import MHCWeights, MHCScratch, PreparedMHC, PreparedMHCPost
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedMhcAllReducePostYNorm,
    SplitLaggedMHC,
    link_fused_mhc_layers as _link_fused_mhc_layers,
    pack_mxfp8_scale_mma,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import (
    RouteRecord, RouterScratch, PreparedRouter, PreparedRoutedExperts, supports_route_topk_ep_local,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .attention import (
    AttentionGeometry, AttentionIndices, AttentionScratch, PreparedAttention,
    PreparedGlobalKV, Rotary, ShardAttentionInputs, normalize,
)
from .decoder_prefill import PreparedDecoderSuffix
from .config import DFly2Config
from .engram import EngramScratch, PreparedEngram, PreparedTableRequests
from .steering import LayerSteering, steer_attention, steer_shared_expert
from .trellismx import has_trellismx_p8_attachment


@dataclass(frozen=True)
class Scratch:
    """BF16 decoder activations and FP32 target vocabulary logits."""

    logits_dtype = torch.float32

    embedding: torch.Tensor
    residual: torch.Tensor
    engram_residual: torch.Tensor
    engram: EngramScratch
    pre_mix: torch.Tensor
    attn_mix: torch.Tensor
    attention_hc: MHCScratch
    ffn_hc: MHCScratch
    attention: AttentionScratch
    attention_output: torch.Tensor
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    routed: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    def rows(self, tokens, samples):
        def select(value, count):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value[:count]
            if is_dataclass(value):
                return type(value)(*(select(getattr(value, field.name), count) for field in fields(value)))
            raise TypeError("decoder scratch must contain tensors and tensor dataclasses")
        return type(self)(*(select(getattr(self, field.name), samples if field.name in
            ("hidden", "local_logits", "logits") else tokens) for field in fields(self)))

    @classmethod
    def allocate(cls, tokens, samples, world, device, *, experts=384, top_k=6,
                 candidate_tokens=None, examples=None, include_engram=True):
        def alloc(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        def alloc_mhc(role):
            if examples is None:
                return MHCScratch.allocate(tokens, 5120, device)
            return MHCScratch(
                alloc(f"scratch.{role}.residual", (tokens, 4, 5120)),
                alloc(f"scratch.{role}.post", (tokens, 4), torch.float32),
                alloc(f"scratch.{role}.comb", (tokens, 4, 4), torch.float32),
                alloc(f"scratch.{role}.normalized", (tokens, 5120)),
            )

        def alloc_engram():
            if not include_engram:
                return None
            if examples is None:
                return EngramScratch.allocate(tokens, device, world=world)
            gathered = alloc("scratch.engram.gathered", (tokens, 6144))
            local = gathered if world == 1 else alloc("scratch.engram.local", (tokens, 6144 // world))
            partial = alloc("scratch.engram.partial", (tokens, 25600))
            projected = partial if world == 1 else alloc("scratch.engram.projected", (tokens, 25600))
            return EngramScratch(
                alloc("scratch.engram.mask", (tokens,), torch.bool),
                gathered,
                local,
                partial,
                projected,
            )

        def alloc_mlp():
            width = 2304 // world
            if examples is None:
                return MLPScratch.allocate(tokens, 5120, width, device)
            return MLPScratch(
                alloc("scratch.shared.gate_up", (tokens, 2 * width)),
                alloc("scratch.shared.intermediate", (tokens, width)),
                alloc("scratch.shared.output", (tokens, 5120)),
            )

        residual = alloc("scratch.residual", (tokens, 4, 5120))
        engram_residual = alloc("scratch.engram_residual", (tokens, 4, 5120))
        pre_mix = alloc("scratch.pre_mix", (tokens, 4), torch.float32)
        attn_mix = alloc("scratch.attn_mix", (tokens, 4), torch.float32)
        attention_hc = alloc_mhc("attention_hc")
        ffn_hc = alloc_mhc("ffn_hc")
        attention = AttentionScratch.allocate(
            tokens, world, device, candidate_tokens=candidate_tokens, examples=examples
        )
        attention_output = alloc("scratch.attention_output", (tokens, 5120))
        mlp_output = alloc("scratch.mlp_output", (tokens, 5120))
        _, vocabulary = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
        hidden = alloc("scratch.hidden", (samples, 5120))
        local_logits = alloc("scratch.local_logits", (samples, vocabulary), cls.logits_dtype)
        logits = alloc("scratch.logits", (samples, 129280), cls.logits_dtype)
        embedding = alloc("scratch.embedding", (tokens, 5120))
        engram = alloc_engram()
        shared = alloc_mlp()
        router_logits = alloc(f"scratch.router_logits.{experts}", (tokens, experts), torch.float32)
        if examples is None:
            router = RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
        else:
            router = RouterScratch(
                alloc("scratch.router.selected_logits", (tokens, top_k), torch.float32).zero_(),
                alloc("scratch.router.ids", (tokens, top_k), torch.int32).zero_(),
                alloc("scratch.router.weights", (tokens, top_k), torch.float32).fill_(1 / top_k),
            )
        routed = alloc("scratch.routed", (tokens, 5120))
        partial = alloc("scratch.mlp_partial", (tokens, 5120))
        return cls(embedding, residual, engram_residual, engram, pre_mix, attn_mix, attention_hc, ffn_hc,
            attention, attention_output, shared, router_logits, router, routed, partial, mlp_output,
            hidden, local_logits, logits)



class DraftScratch(Scratch):
    """Retain BF16 proposal logits independently of FP32 target logits."""

    logits_dtype = torch.bfloat16


def _is_dma_runtime(runtime):
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _is_roce_overlap_runtime(runtime):
    return (
        runtime is not None
        and collectives._roce(runtime)
        and row_shard_surfaces(runtime)
    )


def _min_roce_overlap_tokens(device):
    # On SM121 (GB10, 273 GB/s unified memory), splitting <= 8192 chunks into two half-chunks
    # doubles W4A8 MoE weight reads per token; require >= 16384 tokens so each half is >= 8192.
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1):
        return 16384
    return 1024


def _runtime_accepts(runtime, tensor):
    if runtime is None:
        return True
    if _is_dma_runtime(runtime):
        return runtime.should_allreduce(tensor)
    if getattr(runtime, "algorithm", None) == "oneshot":
        return runtime.for_stream().should_allreduce(tensor)
    accepts = getattr(runtime, "should_allreduce", None)
    return True if accepts is None else accepts(tensor)


def _mhc_weights(weights, kind, norm):
    residual = weights.residual
    return MHCWeights(residual[f"hc_{kind}_fn"], residual[f"hc_{kind}_scale"],
                      residual[f"hc_{kind}_base"], residual[norm + ".weight"])


_mxfp8_scale_mma = pack_mxfp8_scale_mma


_CONCURRENT_INIT_COPY_INPUT: dict[type, bool] = {}
_CONCURRENT_START_COPY_INPUT: dict[type, bool] = {}


def _class_init_supports_copy_input(cls: type) -> bool:
    supported = _CONCURRENT_INIT_COPY_INPUT.get(cls)
    if supported is None:
        try:
            supported = "copy_input" in inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            supported = False
        _CONCURRENT_INIT_COPY_INPUT[cls] = supported
    return supported


def _class_start_supports_copy_input(cls: type) -> bool:
    supported = _CONCURRENT_START_COPY_INPUT.get(cls)
    if supported is None:
        start = getattr(cls, "start", None)
        if start is None:
            supported = False
        else:
            try:
                supported = "copy_input" in inspect.signature(start).parameters
            except (TypeError, ValueError):
                supported = False
        _CONCURRENT_START_COPY_INPUT[cls] = supported
    return supported


for _cr_cls in (
    ConcurrentAllGather,
    ConcurrentAllReduce,
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    *( (ConcurrentAllToAll,) if ConcurrentAllToAll is not None else () ),
):
    _class_init_supports_copy_input(_cr_cls)
    _class_start_supports_copy_input(_cr_cls)


def _make_concurrent(cls, collective, *, workspace, session, parallel_plans, copy_input: bool = True):
    kwargs = {"workspace": workspace, "session": session, "parallel_plans": parallel_plans}
    if not copy_input and _class_init_supports_copy_input(cls):
        kwargs["copy_input"] = False
    return cls(collective, **kwargs)


def _start_concurrent(collective, source, *, dependencies=(), copy_input: bool = True, anchors=()):
    kwargs = {"dependencies": dependencies}
    if not copy_input and _class_start_supports_copy_input(type(collective)):
        kwargs["copy_input"] = False
    if anchors:
        kwargs["anchors"] = anchors
    return collective.start(source, **kwargs)


@triton.jit
def _pack_ffn_shard_kernel(
    VALS, SROWS, IDS, WEIGHTS, OUT,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Pack row-local MXFP8 values, UE8M0 row scales, and route IDs/weights into one gather row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    tl.store(out_row + V_I32 + s_idx, tl.load(SROWS + row * S_I32 + s_idx, mask=s_mask), mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + V_I32 + S_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + V_I32 + S_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _unpack_ffn_gathered_kernel(
    PACKED, VALS, SROWS, SMMA, IDS, WEIGHTS,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack gathered FFN rows into MXFP8 values, row scales, MMA-swizzled scales, and route tensors."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    s_val = tl.load(in_row + V_I32 + s_idx, mask=s_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + K + k_idx, mask=k_mask), mask=k_mask)


def _pack_ffn_shard(local_vals: torch.Tensor, local_srows: torch.Tensor,
                    route_ids: torch.Tensor, route_weights: torch.Tensor) -> torch.Tensor:
    """Pack [rows, hidden] FP8 values, [1, rows, hidden // 32] UE8M0 scales, and routes into BF16 rows."""
    rows, hidden = local_vals.shape
    top_k = route_ids.shape[1]
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not local_vals.is_cuda:
        return torch.cat(
            (
                local_vals.view(torch.uint8).view(rows, hidden).view(torch.bfloat16),
                local_srows.view(rows, hidden // 32).view(torch.bfloat16),
                route_ids.contiguous().view(torch.bfloat16),
                route_weights.contiguous().view(torch.bfloat16),
            ),
            dim=1,
        )
    out = torch.empty((rows, total_i32 * 2), dtype=torch.bfloat16, device=local_vals.device)
    torch.library.wrap_triton(_pack_ffn_shard_kernel)[(rows,)](
        local_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        local_srows.view(rows, hidden // 32).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        out.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def _unpack_ffn_gathered(packed_full: torch.Tensor, *, hidden: int, top_k: int):
    """Unpack gathered [rows, (hidden + hidden//32 + 8*top_k)//2] BF16 rows into FFN operands."""
    rows = packed_full.shape[0]
    if rows % 128 != 0:
        raise ValueError(f"_unpack_ffn_gathered requires rows divisible by 128, got {rows}")
    dev = packed_full.device
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not packed_full.is_cuda:
        vals_bf16_cols = hidden // 2
        scale_bf16_cols = hidden // 64
        full_vals = packed_full[:, :vals_bf16_cols].contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
        full_srows_2d = packed_full[:, vals_bf16_cols:vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
        full_srows = full_srows_2d.view(1, rows, hidden // 32)
        full_smma = _mxfp8_scale_mma(full_srows_2d, hidden)
        route_words = packed_full[:, vals_bf16_cols + scale_bf16_cols:].contiguous().view(torch.int32)
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return full_vals, full_srows, full_smma, route_ids, route_weights
    full_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    full_srows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    full_smma = torch.empty((1, rows // 128, s_i32, 32, 4, 4), dtype=torch.uint8, device=dev)
    route_ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    route_weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_unpack_ffn_gathered_kernel)[(rows,)](
        packed_full.view(torch.int32),
        full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        full_srows.view(rows, hidden // 32).view(torch.int32),
        full_smma.view(-1).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return full_vals, full_srows, full_smma, route_ids, route_weights


class PreparedDecoderBoundary:
    """Produce complete global KV, then optionally gather the decoder's bounded replay rows."""

    def __init__(self, index, weights, source, target, packing, pool, rotary, *, carry,
                 session, name, workspace, window_metadata, source_indices,
                 row_shard_dma=False, row_shard_roce=False, shard=None, runtime=None,
                 coordinator=None, examples=None):
        self.packing = packing
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        if self.row_shard_dma and self.row_shard_roce:
            raise ValueError("decoder boundary cannot combine DMA and RoCE row-sharding")
        text = pool.config.text
        ratio = text["compress_ratios"][index]
        self.shard_csa1 = self.row_shard_dma and ratio == 1
        self.norm_gather_0 = self.norm_gather_1 = None
        self.val_gather_0 = self.val_gather_1 = None
        self.cr_val_gather_0 = self.cr_val_gather_1 = None
        self.suffix_gather = None
        self.res_gather_0 = self.res_gather_1 = self.state_gather_0 = self.state_gather_1 = None
        self.norm_gather = self.res_gather = self.state_gather = None
        global_kv_source = source.attention_hc.normalized
        global_kv_row_shard = False
        if self.row_shard_dma:
            tokens = source.attention.output.shape[0]
            h = tokens // 2
            s = h // shard.world_size
            self.world_size = shard.world_size
            self.half_tokens = h
            self.shard_tokens = s
            dev = source.residual.device
            s0 = shard.rank * s
            self.shard_offset_a_i64 = persistent_copy(torch.tensor([s0], dtype=torch.int64, device=dev))
            self.shard_offset_b_i64 = persistent_copy(torch.tensor([h + s0], dtype=torch.int64, device=dev))
            incoming = ((source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                        if carry else (source.residual[:s],))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc.rows(s),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix[:s], pre_out=source.attn_mix[:s], rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
            if not self.shard_csa1:
                self.norm_gather_0 = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized[:h],
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather.0").functional(session=session)
                self.norm_gather_1 = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized[h:],
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather.1").functional(session=session)
            if packing is not None:
                suffix_in = declaration_tensor(examples, "row_shard.boundary_suffix_in", (128, 25648), torch.bfloat16, dev)
                suffix_out = declaration_tensor(examples, "row_shard.boundary_suffix_out",
                                                (shard.world_size * 128, 25648), torch.bfloat16, dev)
                self.suffix_gather = PreparedChunkedGatherShards(
                    suffix_in, suffix_out, runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_suffix_gather", examples=examples).functional(session=session)
        elif self.row_shard_roce:
            tokens = source.attention.output.shape[0]
            s = tokens // shard.world_size
            self.shard_tokens = s
            incoming = ((source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                        if carry else (source.residual[:s],))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc.rows(s),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix[:s], pre_out=source.attn_mix[:s], rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
            if packing is None:
                # Encoder-only boundary only needs the compact compressed KV projection.
                global_kv_source = source.attention_hc.normalized[:s]
                global_kv_row_shard = True
            else:
                self.norm_gather = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized,
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather").functional(session=session)
                self.res_gather = PreparedChunkedGatherShards(
                    source.attention_hc.residual[:s], source.attention_hc.residual,
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_res_gather", examples=examples).functional(session=session)
                dev = source.residual.device
                state_in = declaration_tensor(examples, "row_shard_roce.boundary_state_in", (s, 48), torch.bfloat16, dev)
                state_out = declaration_tensor(examples, "row_shard_roce.boundary_state_out", (tokens, 48), torch.bfloat16, dev)
                self.state_gather = PreparedGatherShards(
                    state_in, state_out, runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_state_gather").functional(session=session)
        else:
            incoming = ((source.mlp_output, source.ffn_hc.residual, source.ffn_hc.post, source.ffn_hc.comb)
                        if carry else (source.residual,))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc,
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix, pre_out=source.attn_mix, rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
        self.global_kv = PreparedGlobalKV(index, weights.attention, global_kv_source, source.attention,
            source_indices.metadata, pool, rotary, session=session, name=name + ".global_kv",
            indices=source_indices, examples=examples,
            proj_tokens=self.shard_tokens if self.shard_csa1 else None,
            compress_tokens=self.half_tokens if self.shard_csa1 else None,
            row_shard=global_kv_row_shard, runtime=runtime, coordinator=coordinator, workspace=workspace)
        if self.shard_csa1:
            dev = source.residual.device
            h, s = self.half_tokens, self.shard_tokens
            val_in = declaration_tensor(examples, "row_shard.boundary_val_in", (s, 512), torch.bfloat16, dev)
            val_out_a = declaration_tensor(examples, "row_shard.boundary_val_out_a", (h, 512), torch.bfloat16, dev)
            val_out_b = declaration_tensor(examples, "row_shard.boundary_val_out_b", (h, 512), torch.bfloat16, dev)
            self.val_gather_0 = PreparedGatherShards(
                val_in, val_out_a, runtime=runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.0")
            self.val_gather_1 = PreparedGatherShards(
                val_in, val_out_b, runtime=runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.1")
            prep_plans = tuple(p for p in (
                getattr(self.mhc, "plan", None),
                self.global_kv.compressor.project_values.plan,
            ) if p is not None)
            kv_plans = self.global_kv.plans()
            if (isinstance(workspace, ScratchArena) and workspace.overlap
                    and not self.val_gather_0.single and self.val_gather_0.dma
                    and prep_plans and kv_plans):
                self.cr_val_gather_0 = _make_concurrent(
                    ConcurrentGatherShards, self.val_gather_0, workspace=workspace, session=session,
                    parallel_plans=prep_plans, copy_input=False).functional(session=session)
                self.cr_val_gather_1 = _make_concurrent(
                    ConcurrentGatherShards, self.val_gather_1, workspace=workspace, session=session,
                    parallel_plans=kv_plans, copy_input=False).functional(session=session)
            else:
                self.val_gather_0.functional(session=session)
                self.val_gather_1.functional(session=session)
        self.indexer = None
        if packing is None:
            from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer

            query_rows = min(source.attention.index_query.shape[0], 128)
            geometry = source_indices.compressed(self.global_kv.ratio)
            candidates = {}
            if (index == text.get("candidate_source_layer_id")
                    and source.attention.candidates.shape[0] >= query_rows):
                candidates = dict(
                    candidates_out=source.attention.candidates[:query_rows],
                    counts_out=source.attention.candidate_counts[:query_rows],
                )
            self.indexer = PreparedMXFP4Indexer(
                source.attention.index_query[:query_rows],
                source.attention.index_weights[:query_rows],
                pool.pages[f"layer{index}.index_page"],
                source_indices.metadata.token_page_table[:query_rows],
                geometry.lengths[:query_rows],
                geometry.active_width,
                source.attention.selected[:query_rows],
                page_size=128 // self.global_kv.ratio,
                session=session,
                name=name + ".index0",
                workspace=workspace,
                mode="prefill",
                **candidates,
            ).functional(session=session)
            if self.cr_val_gather_1 is not None and self.indexer.plan is not None:
                workspace.register_parallel(
                    self.val_gather_1.plan,
                    self.indexer.plan,
                    reserve_sms=collectives._collective_reserve_sms(getattr(self.val_gather_1, "runtime", None)),
                )

    def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
        suffix = None if self.packing is None else self.packing.begin(metadata)
        active_indexer = getattr(self, "indexer", None) if indexer is None else indexer
        angles_map = getattr(indices, "angles", None)
        kv_angles = None if angles_map is None else angles_map[(True, self.global_kv.ratio)]
        if getattr(self, "row_shard_dma", False):
            pre_mix_a, pre_mix_b = pre_mix
            if len(incoming) == 8:
                inc_a = incoming[:4]
                inc_b = incoming[4:]
            else:
                inc_a = (incoming[0],)
                inc_b = (incoming[1],)
            attn_mix_a = torch.empty_like(pre_mix_a)
            r_a, p_a, c_a, norm_a_sh = self.mhc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
            geometry = indices.compressed(self.global_kv.ratio)
            if getattr(self, "shard_csa1", False):
                val_a_sh, _ = self.global_kv.compressor.project_shard(norm_a_sh)
                p_val_a = None
                if self.cr_val_gather_0 is not None:
                    p_val_a = _start_concurrent(
                        self.cr_val_gather_0,
                        val_a_sh,
                        dependencies=(val_a_sh,),
                        copy_input=False,
                        anchors=(inc_b[0],),
                    )
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                if p_val_a is not None:
                    val_a = self.cr_val_gather_0.finish(p_val_a, val_b_sh)
                    p_val_b = _start_concurrent(
                        self.cr_val_gather_1,
                        val_b_sh,
                        dependencies=(val_a,),
                        copy_input=False,
                        anchors=(val_a,),
                    )
                    latent_a = self.global_kv.run_half(
                        val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles)
                    val_b = self.cr_val_gather_1.finish(p_val_b, latent_a)
                else:
                    val_a = self.val_gather_0(val_a_sh)
                    val_b = self.val_gather_1(val_b_sh, dependencies=(val_a,))
                    self.global_kv.run_half(
                        val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles)
                kv_dep = self.global_kv.run_half(
                    val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles)
            else:
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                norm_a = self.norm_gather_0(norm_a_sh)
                norm_b = self.norm_gather_1(norm_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                self.global_kv(normalized, active_indexer, metadata, geometry, angles=kv_angles)
                kv_dep = normalized
            if suffix is None:
                return None, None, None
            h, s = self.half_tokens, self.shard_tokens
            idx = suffix.indices
            in_a = suffix.live & (idx >= self.shard_offset_a_i64) & (idx < self.shard_offset_a_i64 + s)
            in_b = suffix.live & (idx >= self.shard_offset_b_i64) & (idx < self.shard_offset_b_i64 + s)
            loc_a = (idx - self.shard_offset_a_i64).clamp(0, s - 1)
            loc_b = (idx - self.shard_offset_b_i64).clamp(0, s - 1)

            def _select_local_i16(val_a, val_b):
                fa = val_a.view(s, -1).view(torch.int16)
                fb = val_b.view(s, -1).view(torch.int16)
                sa = fa.index_select(0, loc_a)
                sb = fb.index_select(0, loc_b)
                return torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, torch.zeros_like(sa)))

            st_a = torch.cat((p_a, c_a.view(s, 16), attn_mix_a), dim=1)
            st_b = torch.cat((p_b, c_b.view(s, 16), attn_mix_b), dim=1)
            local_128 = torch.cat(
                (_select_local_i16(r_a, r_b), _select_local_i16(norm_a_sh, norm_b_sh), _select_local_i16(st_a, st_b)),
                dim=1,
            ).view(torch.bfloat16)
            gathered_i16 = self.suffix_gather(local_128, dependencies=(kv_dep,)).view(
                self.world_size, 128, 25648).view(torch.int16)
            owner = torch.where(idx < h, idx // s, (idx - h) // s).clamp(0, self.world_size - 1)
            selected_i16 = gathered_i16[owner, torch.arange(128, device=idx.device)]
            selected_i16 = torch.where(suffix.live[:, None], selected_i16, 0)
            selected_128 = selected_i16.view(torch.bfloat16)
            residual_128 = selected_128[:, :20480].contiguous().view(128, 4, 5120)
            norm_128 = selected_128[:, 20480:25600].contiguous()
            state_f32 = selected_i16[:, 25600:].contiguous().view(torch.float32)
            post_128 = state_f32[:, :4].contiguous()
            comb_128 = state_f32[:, 4:20].contiguous().view(128, 4, 4)
            attn_mix_128 = state_f32[:, 20:24].contiguous()
            return suffix, (residual_128, post_128, comb_128, norm_128), attn_mix_128
        if getattr(self, "row_shard_roce", False):
            attn_mix_sh = torch.empty_like(pre_mix)
            r_sh, p_sh, c_sh, norm_sh = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix_sh)
            kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
            if suffix is None:
                self.global_kv(norm_sh, active_indexer, metadata,
                    indices.compressed(self.global_kv.ratio), **kv_kwargs)
                return None, None, None
            normalized = self.norm_gather(norm_sh)
            self.global_kv(normalized, active_indexer, metadata,
                indices.compressed(self.global_kv.ratio), **kv_kwargs)
            residual = self.res_gather(r_sh)
            s = self.shard_tokens
            st_sh = torch.cat((p_sh, c_sh.view(s, 16), attn_mix_sh), dim=1).view(torch.bfloat16)
            g = self.state_gather(st_sh).view(torch.float32)
            post = g[:, :4].contiguous()
            comb = g[:, 4:20].contiguous().view(g.shape[0], 4, 4)
            attn_mix = g[:, 20:24].contiguous()
            return suffix, tuple(suffix.gather(value) for value in (residual, post, comb, normalized)), suffix.gather(attn_mix)
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, normalized = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
        self.global_kv(normalized, active_indexer, metadata,
            indices.compressed(self.global_kv.ratio), **kv_kwargs)
        if suffix is None:
            return None, None, None
        return suffix, tuple(suffix.gather(value) for value in (residual, post, comb, normalized)), suffix.gather(attn_mix)


def _roce_split_mhc_max_tokens(compile_fn=None) -> int:
    """Return the RoCE decode/verify token cap for ``SplitLaggedMHC``.

    Allows up to ``SPLIT_LAGGED_MAX_TOKENS`` (at least 128) when
    ``compile_readonly_fn_sinkhorn`` accepts ``wide_grid_ctas`` for
    ``ReadOnlyFnPartial`` grid capping on low-SM GPUs; falls back to 48 tokens
    on uncapped ``b12x`` builds to avoid SM contention with the RoCE
    communication proxy.
    """
    if compile_fn is None:
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn

        compile_fn = compile_readonly_fn_sinkhorn
    try:
        params = inspect.signature(compile_fn).parameters
    except (TypeError, ValueError):
        return 48
    if "wide_grid_ctas" not in params:
        return 48
    from b12x.norm.mhc import SPLIT_LAGGED_MAX_TOKENS

    return max(128, int(SPLIT_LAGGED_MAX_TOKENS))


def _split_mhc_qkv_encoded(weights, source: torch.Tensor, tokens: int, session, examples):
    """Allocate pre-quantized MXFP8 bases for ``qkv_a`` when ``attention_hc`` emits them."""
    if weights.attention is None or not isinstance(weights.attention, Mapping) or source.device.type != "cuda":
        return None
    hidden = source.shape[-1]
    if hidden % 128 != 0:
        return None
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import sm103_projection

    if sm103_projection.is_sm103(source.device):
        return None
    qkv_weight = weights.attention.get("qkv_a")
    q_b_weight = weights.attention.get("q_b")
    if (not isinstance(qkv_weight, MXFP8LinearWeight)
            or not isinstance(getattr(qkv_weight, "weight", None), mxfp8.MXFP8Rows)
            or qkv_weight.padded_in_features != hidden):
        return None
    paired_mxfp8 = isinstance(getattr(q_b_weight, "weight", None), mxfp8.MXFP8Rows)
    use_a16_qkv = (paired_mxfp8 and tokens <= 28
                   and not getattr(session, "native_dense_activations", False))
    if use_a16_qkv:
        return None
    shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    vals = declaration_tensor(examples, "split_mhc.attn_vals", shapes[0], torch.float8_e4m3fn, source.device)
    srows = declaration_tensor(examples, "split_mhc.attn_srows", shapes[1], torch.uint8, source.device)
    smma = declaration_tensor(examples, "split_mhc.attn_smma", shapes[2], torch.uint8, source.device)
    return mxfp8.dense_rows_from_bases(vals, srows, smma)


def _mean_four_streams_bf16(residual: torch.Tensor) -> torch.Tensor:
    """Return the BF16 mean across 4 hyperconnection streams matching ATen FP32 order."""
    if residual.ndim == 3 and residual.shape[1] == 4:
        return (
            ((((0.0 + residual[:, 0].float()) + residual[:, 1].float())
              + residual[:, 2].float()) + residual[:, 3].float()) * 0.25
        ).bfloat16()
    return residual.float().mean(1).bfloat16()


def _choose_ep_strip_tokens(tokens: int, ep_cap: int) -> int:
    """Choose the per-strip local token width within ``ep_cap`` minimizing strip count.

    Uses an exact divisor when ``tokens`` divides evenly across ``ceil(tokens / ep_cap)``
    strips (zero tail padding), and otherwise returns ``ep_cap`` so execution uses
    ``ceil(tokens / ep_cap)`` strips with a single bounded padded tail strip.
    """
    cap = max(1, int(ep_cap))
    if tokens <= cap:
        return tokens
    min_strips = (tokens + cap - 1) // cap
    if tokens % min_strips == 0:
        return tokens // min_strips
    return cap


_DP_EP_HETERO_ENVELOPE_MIN_TOKENS = 2048
_DP_EP_SMALL_M_BENCH_TOKENS = 256
_DP_EP_HETERO_M128_BENCH_FLOOR_TOKENS = 1024
_DP_EP_M128_MIN_ROUTED_ROWS = 2048
_DP_EP_M128_ROWS_PER_EXPERT = 32


def _dp_ep_benchmark_live_tokens(
    *,
    world_size: int,
    max_local_tokens: int,
    max_ep_tokens: int,
    num_experts: int,
    top_k: int,
) -> int | None:
    """Resolve the P5 ``benchmark_live_tokens`` representative for DP-EP routed experts.

    Under HeteroSplit (``max_ep_tokens >= 2048 > ep_nom_tokens``), coalescing every
    small-M decode/verify/proposal graph up to ``1024`` forces P5 to benchmark C64-class
    shapes (e.g. ``T <= 96``, ``ep_nom <= 384``) at ``6,144`` dense routed rows
    (``64`` rows/expert), locking ``dynamic_tile_m=128`` and ``csf_inline_scales=False``
    (unconditional full-expert ``mode=3`` scale expansion across all 96 experts every
    layer). Split the HeteroSplit benchmark floor at the SM120 wide-intermediate
    prequantized M128 routed-row crossover (``max(32 * num_experts, 2048)``, matching
    ``b12x.moe.fused_moe._impl._heuristic_moe_decode_config``):

    - Shapes at or above the M128 crossover (Target ``T >= 128`` / ``ep_nom >= 512``,
      including C128-C1024, ``terminal_prefill`` 128-token suffixes, and wide packed
      prefill; Draft ``proposal{64,128,256}x6``) retain the ``1024`` floor
      (preserving C225/Aider, wide prefill gains, and warm P5 cache hits).
    - Shapes strictly below the M128 crossover (Target ``T <= 96`` / ``ep_nom <= 384``,
      covering all C64 verify/decode graphs; Draft ``proposal{1..32}x6``) coalesce
      onto a single SM-saturating small-M band capped at ``256`` tokens (strictly
      below the M128 crossover), keeping ``dynamic_tile_m=64`` and inline CSF scales
      while adding only 2 P5 obligations (1 Target + 1 Draft) across the full catalog.

    Returns ``None`` when ``ep_bench_target >= max_ep_tokens`` (full-capacity tuning).
    """
    for label, value in (
        ("world_size", world_size),
        ("max_local_tokens", max_local_tokens),
        ("max_ep_tokens", max_ep_tokens),
        ("num_experts", num_experts),
        ("top_k", top_k),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer")

    ep_nom_tokens = world_size * max_local_tokens
    if max_ep_tokens <= ep_nom_tokens:
        return None
    if max_ep_tokens < _DP_EP_HETERO_ENVELOPE_MIN_TOKENS:
        return ep_nom_tokens

    m128_crossover_rows = max(
        _DP_EP_M128_ROWS_PER_EXPERT * num_experts,
        _DP_EP_M128_MIN_ROUTED_ROWS,
    )
    if ep_nom_tokens * top_k >= m128_crossover_rows:
        ep_bench_target = min(
            max_ep_tokens,
            max(ep_nom_tokens, _DP_EP_HETERO_M128_BENCH_FLOOR_TOKENS),
        )
    else:
        small_m_cap = max(1, (m128_crossover_rows - 1) // top_k)
        ep_bench_target = min(max_ep_tokens, _DP_EP_SMALL_M_BENCH_TOKENS, small_m_cap)
    return ep_bench_target if max_ep_tokens > ep_bench_target else None


def filter_local_ep_routes(
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    rank: int | torch.Tensor,
    world_size: int,
    total_experts: int,
    layout: str = "interleaved",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map global top-k expert IDs to rank-local EP indices, masking non-local entries to -1.

    Used by dual-mode narrow graphs (``TP-Attention + EP-local-MoE``): because post-attention
    activations are already replicated across all ranks after the TP attention AllReduce, each
    rank evaluates only its resident ``total_experts // world_size`` full-width experts and
    relies on the single TP FFN AllReduce to sum routed and shared-expert partials without EP
    All-to-All traffic.

    ``rank`` may be a single-element device tensor (preferred in compiled forwards so every
    rank shares one rank-invariant Dynamo/Inductor artifact) or a Python ``int``.
    """
    if world_size <= 1:
        return route_ids, route_weights
    if total_experts % world_size != 0:
        raise ValueError(
            f"EP route filtering requires total_experts ({total_experts}) divisible by world_size ({world_size})"
        )
    if isinstance(rank, torch.Tensor):
        if rank.numel() != 1:
            raise ValueError(f"EP rank tensor must contain one element, got shape {tuple(rank.shape)}")
        rank_val = rank.to(route_ids.dtype) if rank.ndim <= 1 else rank.reshape((1,)).to(route_ids.dtype)
    else:
        if not 0 <= rank < world_size:
            raise ValueError(f"EP rank {rank} out of range for world_size {world_size}")
        rank_val = rank
    if layout == "interleaved":
        owned = (route_ids >= 0) & ((route_ids % world_size) == rank_val)
        mapped = torch.div(route_ids, world_size, rounding_mode="trunc")
    elif layout == "contiguous":
        per_rank = total_experts // world_size
        lo = rank_val * per_rank
        hi = lo + per_rank
        owned = (route_ids >= lo) & (route_ids < hi)
        mapped = route_ids - lo
    else:
        raise ValueError(f"EP expert layout must be 'interleaved' or 'contiguous', got {layout!r}")
    local_ids = torch.where(owned, mapped, -1).to(route_ids.dtype)
    local_weights = route_weights.masked_fill(~owned, 0.0)
    return local_ids, local_weights


class PreparedLayer:
    def __init__(self, index, weights, tables, scratch, metadata, pool, rotary, *, shard, mode,
                 runtime, coordinator, session, name, workspace, carry, defer_post,
                 boundary=None, replay_start=None, window_staging=None, mla_compute_mode="auto",
                 window_metadata=None, examples=None, pipelined_ffn=False, pipelined_attn_hc=False,
                 defer_mlp_b=False, defer_engram_reduce=False, pipelined_attn=None,
                 row_shard_dma=False, row_shard_roce=False, row_shard_attn=False,
                 shard_rows=None, replicated_attention=None,
                 kv_runtime=None, engram_min_gather_chunks=1, incoming_post=None, dfly_target_layer=None,
                 shard_attention_scratch=None, window_target=None,
                 steering: LayerSteering | None = None,
                 dp_ep: bool = False, ep_runtime=None,
                 ep_dispatch_codec: str = "mxfp8",
                 ep_hetero_recv_tokens: int = 0,
                 ep_local_only: bool = False,
                 ep_expert_layout: str = "interleaved",
                 ep_rank_tensor: torch.Tensor | None = None):
        s, text = scratch, pool.config.text
        self.scratch, self.carry = s, carry
        self.metadata = metadata
        self.steering = steering
        self.dp_ep = bool(dp_ep and ep_runtime is not None and shard.world_size > 1)
        self.ep_local_only = bool(ep_local_only and not self.dp_ep and shard.world_size > 1)
        self.ep_total_experts = int(weights.experts.router.shape[0]) if self.ep_local_only else 0
        self.ep_expert_layout = ep_expert_layout
        if self.ep_local_only and (row_shard_dma or row_shard_roce):
            raise ValueError("ep_local_only narrow layers do not support row-sharded prefill")
        if self.ep_local_only:
            if not 0 <= shard.rank < shard.world_size:
                raise ValueError(f"EP rank {shard.rank} out of range for world_size {shard.world_size}")
            if self.ep_total_experts % shard.world_size != 0:
                raise ValueError(
                    f"EP route filtering requires total_experts ({self.ep_total_experts}) "
                    f"divisible by world_size ({shard.world_size})"
                )
            if ep_expert_layout not in ("interleaved", "contiguous"):
                raise ValueError(f"EP expert layout must be 'interleaved' or 'contiguous', got {ep_expert_layout!r}")
            if ep_rank_tensor is None:
                self.ep_rank_tensor = persistent_copy(
                    torch.tensor([shard.rank], dtype=torch.int32, device=s.residual.device)
                )
                record_numeric_tensor(self.ep_rank_tensor)
            else:
                if (
                    not isinstance(ep_rank_tensor, torch.Tensor)
                    or ep_rank_tensor.numel() != 1
                    or ep_rank_tensor.dtype not in (torch.int32, torch.int64)
                    or ep_rank_tensor.device != s.residual.device
                ):
                    raise ValueError("ep_rank_tensor must be a single-element int32/int64 tensor on the layer device")
                self.ep_rank_tensor = ep_rank_tensor
        else:
            self.ep_rank_tensor = None
        ep_router_kwargs = (
            dict(
                ep_world_size=shard.world_size,
                ep_layout=self.ep_expert_layout,
                ep_rank=self.ep_rank_tensor,
            )
            if (
                self.ep_local_only
                and self.ep_rank_tensor is not None
                and self.ep_rank_tensor.dtype == torch.int32
                and self.ep_rank_tensor.shape == (1,)
                and supports_route_topk_ep_local()
            )
            else {}
        )
        ep_experts_kwargs = (
            dict(
                ep_local_world_size=shard.world_size,
                ep_expert_layout=self.ep_expert_layout,
            )
            if self.ep_local_only
            else {}
        )
        self.ep_a2a = None
        self.ep_strip_tokens = 0
        self.ep_num_strips = 1
        self.ep_tail_live = None
        if self.dp_ep:
            pipelined_ffn = False
            pipelined_attn_hc = False
            pipelined_attn = None
            row_shard_dma = False
            row_shard_roce = False
            row_shard_attn = False
            defer_mlp_b = False
            defer_engram_reduce = False
            runtime = None
        self.image_mask = (torch.zeros(metadata.token_ids.shape, dtype=torch.bool, device=metadata.token_ids.device)
                           if mode == "prefill" and weights.experts.vision_correction is not None else None)
        self.boundary = boundary
        self.pipelined_ffn = bool(pipelined_ffn)
        self.pipelined_attn_hc = bool(pipelined_attn_hc)
        self.pipelined_attn = pipelined_attn
        self.defer_mlp_b = bool(defer_mlp_b)
        self.incoming_post = incoming_post
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        self.row_shard_attn = bool(row_shard_attn) and self.row_shard_roce
        if self.row_shard_dma and self.row_shard_roce:
            raise ValueError("a layer cannot combine DMA and RoCE row-sharded prefill")
        self.world_size = shard.world_size
        tokens = s.attention.output.shape[0]
        h = tokens // 2
        self.half_tokens = h
        if self.row_shard_dma:
            self.shard_tokens = h // shard.world_size
        elif self.row_shard_roce:
            self.shard_tokens = tokens // shard.world_size
        else:
            self.shard_tokens = 0
        self.shard_rows = self.shard_offset = None
        if self.row_shard_dma:
            if shard_rows is None:
                dev = s.residual.device
                s0 = shard.rank * self.shard_tokens
                self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_rows_b = persistent_copy(torch.arange(h + s0, h + s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
                self.shard_offset_b = persistent_copy(torch.tensor([h + s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b = shard_rows
        elif self.row_shard_roce:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            if shard_rows is None:
                dev = s.residual.device
                s0 = shard.rank * self.shard_tokens
                self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows, self.shard_offset = shard_rows
        else:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
        self.attn_quantizer_plan = None
        self.attn_local_shapes = None
        self.attn_vals_bf16_cols = 0
        self.ffn_quantizer_plan = None
        self.ffn_local_shapes = None
        self.ffn_meta_scale_cols = 0
        self.ffn_packed_gather = False
        self.ffn_vals_bf16_cols = 0
        self.ffn_top_k = 0
        self.attn_gather = None
        self.attn_gather_0 = self.attn_gather_1 = None
        self.cr_attn_gather_0 = self.cr_attn_gather_1 = None
        self.kv_gather_0 = self.kv_gather_1 = None
        self.cr_kv_gather_0 = self.cr_kv_gather_1 = None
        if replicated_attention is not None and not (
            (self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo"))
            or (self.row_shard_roce and self.row_shard_attn)
        ):
            raise ValueError("replicated attention weights require a row-sharded encoder layer")
        self.row_shard_attention = bool(
            self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo") and replicated_attention is not None)
        self.p2p_kv_gather = False
        self.shard_prep_plans = ()
        self.ffn_compute_plans = ()
        self.ffn_packed_0 = self.ffn_packed_1 = None
        self.cr_ffn_packed_0 = self.cr_ffn_packed_1 = None
        self.ffn_vals_gather = self.ffn_meta_gather = None
        self.ffn_vals_0 = self.ffn_vals_1 = self.ffn_meta_0 = self.ffn_meta_1 = None
        self.cr_ffn_vals_0 = self.cr_ffn_vals_1 = self.cr_ffn_meta_0 = self.cr_ffn_meta_1 = None
        engram_deferred_carry = self.row_shard_dma and weights.engram is not None and self.incoming_post is not None
        if self.pipelined_attn_hc and (not self.pipelined_ffn or (not carry and not engram_deferred_carry) or boundary is not None):
            raise ValueError("pipelined attention mHC requires a pipelined carry layer without a boundary")
        if self.pipelined_attn is not None and (not self.pipelined_ffn or boundary is not None):
            raise ValueError("pipelined attention requires a pipelined FFN layer without a boundary")
        if self.defer_mlp_b and (not self.pipelined_ffn or (not defer_post and not self.row_shard_dma)):
            raise ValueError("deferred mlp_B overlap requires pipelined FFN with deferred post or row-sharded Engram carry")
        if self.row_shard_dma and (not self.pipelined_ffn or boundary is not None
                or self.pipelined_attn not in ("full", "mla_wo") or h % shard.world_size != 0):
            raise ValueError("DMA row-sharded prefill requires pipelined attention/FFN with divisible half-chunks")
        if self.row_shard_roce and (self.pipelined_ffn or boundary is not None
                or tokens % shard.world_size != 0):
            raise ValueError("RoCE row-sharded prefill requires serial execution without a boundary and divisible chunks")
        self.engram = None
        if weights.engram is not None:
            if self.row_shard_dma:
                engram_row_shard = (shard.rank, h, self.shard_tokens)
            elif self.row_shard_roce:
                engram_row_shard = (shard.rank, self.shard_tokens)
            else:
                engram_row_shard = None
            self.engram = PreparedEngram(index, weights.engram, tables, s.residual, s.engram_residual,
                metadata, pool,
                scratch=s.engram, session=session, name=name + ".engram", workspace=workspace,
                runtime=None if self.dp_ep else runtime, coordinator=coordinator, examples=examples,
                defer_reduce_functional=defer_engram_reduce, row_shard=engram_row_shard,
                min_gather_chunks=engram_min_gather_chunks)
            if (self.row_shard_dma or self.row_shard_roce) and self.engram.row_shard is None:
                raise ValueError("row-sharded prefill requires full-projection Engram gather")
        source = s.engram_residual if self.engram is not None else s.residual
        options = dict(rms_eps=text["rms_norm_eps"], norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"],
                       sinkhorn_iters=text["hc_sinkhorn_iters"])
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn, supports_split_lagged

        self.split_mhc = (
            mode in ("decode", "verify", "draft")
            and not self.pipelined_ffn
            and not self.pipelined_attn_hc
            and self.pipelined_attn is None
            and not self.row_shard_roce
            and boundary is None
            and (runtime is not None or self.dp_ep)
            and shard.world_size > 1
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (
                self.dp_ep
                or not collectives._roce(runtime)
                or tokens <= _roce_split_mhc_max_tokens(compile_readonly_fn_sinkhorn)
            )
            and supports_split_lagged(
                source.device, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype)
            and supports_split_lagged(
                source.device, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype)
        )
        self.attn_fused_mhc = None
        self.ffn_fused_mhc = None
        self.defer_mlp_reduce = False
        self.fused_mhc_runtime = None
        attn_qkv_encoded = None
        if self.row_shard_dma or self.row_shard_roce:
            st = self.shard_tokens
            attn_incoming = ((s.mlp_output[:st], s.ffn_hc.residual[:st], s.ffn_hc.post[:st], s.ffn_hc.comb[:st])
                             if carry else (source[:st],))
            self.attention_hc = PreparedMHC(
                attn_incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc.rows(st),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=s.pre_mix[:st], pre_out=s.attn_mix[:st], **options)
        elif self.pipelined_attn_hc or self.pipelined_attn == "full":
            attn_incoming = ((s.mlp_output[:h], s.ffn_hc.residual[:h], s.ffn_hc.post[:h], s.ffn_hc.comb[:h])
                             if carry else (source[:h],))
            self.attention_hc = PreparedMHC(
                attn_incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc.rows(h),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=s.pre_mix[:h], pre_out=s.attn_mix[:h], **options)
        elif self.split_mhc:
            incoming = ((s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,))
            attn_qkv_encoded = _split_mhc_qkv_encoded(weights, source, tokens, session, examples)
            split_attn_kwargs = {"emit_mxfp8": True} if attn_qkv_encoded is not None else {}
            self.attention_hc = SplitLaggedMHC(
                incoming, _mhc_weights(weights, "attn", "attn_norm"),
                session=session, workspace=workspace, **split_attn_kwargs, **options)
            if carry and not self.dp_ep and PreparedFusedMhcAllReducePostYNorm.fits(
                runtime, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype,
                device=source.device,
            ):
                self.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    incoming, _mhc_weights(weights, "attn", "attn_norm"),
                    runtime=runtime, session=session, norm_eps=text["rms_norm_eps"],
                    has_addend=True, release_dependents=True, **split_attn_kwargs,
                )
        else:
            incoming = ((s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,))
            self.attention_hc = None if boundary is not None else PreparedMHC(
                incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc,
                session=session, name=name + ".attn_hc", workspace=workspace, pre_mix=s.pre_mix, pre_out=s.attn_mix, **options)
        attn_gather_in = None
        attn_gather_out = None
        if self.row_shard_dma and self.pipelined_attn == "full" and not self.row_shard_attention:
            st = self.shard_tokens
            dev = s.attention_hc.normalized.device
            hidden = s.attention_hc.normalized.shape[1]
            if dev.type == "cuda" and st % 128 == 0 and h % 128 == 0 and h > 28 and hidden % 128 == 0:
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from b12x.quantization import mxfp8
                from hyperflare_recipes.components import sm103_projection

                qkv_weight = weights.attention["qkv_a"]
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(qkv_weight, MXFP8LinearWeight)
                        and qkv_weight.padded_in_features == hidden):
                    local_shapes = mxfp8.dense_rows_storage_shapes(st, hidden)
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, hidden)
                    local_vals = declaration_tensor(examples, "row_shard.attn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.attn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.attn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.attn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.attn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.attn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = hidden // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_packed = declaration_tensor(examples, "row_shard.attn_local_packed",
                                                      (st, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev)
                    full_packed = declaration_tensor(examples, "row_shard.attn_full_packed",
                                                     (h, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev)
                    if PreparedGatherShards.fits(runtime, local_packed, full_packed):
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.attn_local_shapes = local_shapes
                        self.attn_vals_bf16_cols = vals_bf16_cols
                        # Match PreparedAttention's qkv_a min_amax=1e-4 so shard quantization is bit-exact.
                        src_attn_norm = s.attention_hc.normalized[:st]
                        self.attn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            src_attn_norm, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=1e-4))
                        declare(session, (self.attn_quantizer_plan.request(
                            name=name + ".attn_quant",
                            prepare_call=lambda state, src=src_attn_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                owners=(src, enc))),))
                        attn_qkv_encoded = full_encoded
                        attn_gather_in = local_packed
                        attn_gather_out = full_packed
        if self.row_shard_attn:
            st = self.shard_tokens
            attn_source = s.attention_hc.normalized[:st]
            attn_scratch = (shard_attention_scratch if shard_attention_scratch is not None
                            else AttentionScratch.allocate(tokens, shard.world_size, s.residual.device,
                                                           shard_rows=st, examples=examples))
            attn_window_target = (window_target if window_target is not None
                                  else declaration_tensor(examples, "row_shard_roce.window_full",
                                                          (tokens, 512), torch.bfloat16, s.residual.device))
            self.attention = PreparedAttention(index, weights.attention, attn_source, attn_scratch,
                metadata, pool, rotary, mode=mode, world=shard.world_size,
                session=session, name=name + ".attention", workspace=workspace, replay_start=replay_start,
                window_staging=window_staging, mla_compute_mode=mla_compute_mode,
                window_metadata=window_metadata, examples=examples,
                replicated_weights=replicated_attention,
                shard_rows=self.shard_rows, window_target=attn_window_target,
                runtime=runtime, coordinator=coordinator)
        else:
            self.attention = PreparedAttention(index, weights.attention, s.attention_hc.normalized, s.attention,
                metadata, pool, rotary, mode=mode, world=1 if self.dp_ep else shard.world_size,
                session=session, name=name + ".attention", workspace=workspace, replay_start=replay_start,
                window_staging=window_staging, mla_compute_mode=mla_compute_mode,
                window_metadata=window_metadata, examples=examples, pipelined_mode=self.pipelined_attn,
                qkv_encoded=attn_qkv_encoded,
                shard_tokens=self.shard_tokens if self.row_shard_attention else None,
                replicated_weights=replicated_attention if self.row_shard_attention else None,
                dfly_target_layer=dfly_target_layer)
        if self.row_shard_dma:
            st = self.shard_tokens
            self.attention_reduce = None
            if self.row_shard_attention:
                self.att_reduce_0 = self.att_reduce_1 = None
                self.cr_att_0 = self.cr_att_1 = None
                kv_cols = self.attention.kv_pack_cols
                kv_factor = kv_cols // 512
                self.p2p_kv_gather = bool(
                    self.pipelined_attn in ("full", "mla_wo")
                    and self.pipelined_attn_hc
                    and kv_runtime is not None
                    and kv_cols % 512 == 0
                    and 0 < st * kv_factor <= getattr(kv_runtime, "max_batch_size", 0)
                    and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512
                )
                if self.p2p_kv_gather:
                    kv_rows = st * kv_factor
                    dev = s.attention.window_values.device
                    kv_in = (
                        s.attention.window_values[:st] if kv_factor == 1
                        else declaration_tensor(examples, f"row_shard.kv_p2p_in.{kv_factor}",
                                                (kv_rows, 512), torch.bfloat16, dev)
                    )
                    kv_cols_out = declaration_tensor(
                        examples, f"row_shard.kv_cols_out.{kv_factor}",
                        (kv_rows, 512 * shard.world_size), torch.bfloat16, dev)
                    self.kv_gather_0 = PreparedAllGather(
                        kv_in, kv_cols_out,
                        runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.0")
                    self.kv_gather_1 = PreparedAllGather(
                        kv_in, kv_cols_out,
                        runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.1")
                else:
                    if kv_cols == 512:
                        kv_in = s.attention.window_values[:st]
                        kv_out_a = s.attention.window_values[:h]
                        kv_out_b = s.attention.window_values[h:]
                    else:
                        dev = s.attention.window_values.device
                        kv_in = declaration_tensor(examples, f"row_shard.kv_pack_in.{kv_cols}",
                                                   (st, kv_cols), torch.bfloat16, dev)
                        kv_out_a = declaration_tensor(examples, f"row_shard.kv_pack_out_a.{kv_cols}",
                                                      (h, kv_cols), torch.bfloat16, dev)
                        kv_out_b = declaration_tensor(examples, f"row_shard.kv_pack_out_b.{kv_cols}",
                                                      (h, kv_cols), torch.bfloat16, dev)
                    self.kv_gather_0 = PreparedGatherShards(
                        kv_in, kv_out_a,
                        runtime=runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.0")
                    self.kv_gather_1 = PreparedGatherShards(
                        kv_in, kv_out_b,
                        runtime=runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.1")
            else:
                self.attn_gather_0 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[:h] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather.0")
                self.attn_gather_1 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[h:] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather.1")
                self.att_reduce_0 = PreparedReduceScatter(
                    s.attention.output[:h], s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs.0")
                self.att_reduce_1 = PreparedReduceScatter(
                    s.attention.output[h:], s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs.1")
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC((s.attention_output[:st], s.attention_hc.residual[:st],
                s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:st], pre_out=s.pre_mix[:st], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:st], session=session, name=name + ".router")
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(s.router_logits[:st], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1])
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized[:h]
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if (dev.type == "cuda" and st % 128 == 0 and h % 128 == 0
                    and ffn_hc_scratch.normalized.shape[1] % 128 == 0):
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                        and "w4a8_mx" in quant_modes
                        and not has_trellismx_p8_attachment(weights.experts.experts)):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = ffn_hc_scratch.normalized.shape[1] // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    packed_bf16_cols = vals_bf16_cols + scale_bf16_cols + route_bf16_cols
                    local_packed = declaration_tensor(examples, "row_shard.ffn_local_packed",
                                                      (st, packed_bf16_cols), torch.bfloat16, dev)
                    full_packed = declaration_tensor(examples, "row_shard.ffn_full_packed",
                                                     (h, packed_bf16_cols), torch.bfloat16, dev)
                    packed_fits = PreparedGatherShards.fits(runtime, local_packed, full_packed)
                    local_meta = declaration_tensor(examples, "row_shard.ffn_local_meta",
                                                    (st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    full_meta = declaration_tensor(examples, "row_shard.ffn_full_meta",
                                                   (h, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    split_fits = (
                        PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                        and PreparedGatherShards.fits(runtime, local_meta, full_meta)
                    )
                    if packed_fits or split_fits:
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_vals_bf16_cols = vals_bf16_cols
                        self.ffn_top_k = top_k
                        self.ffn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            ffn_hc_scratch.normalized, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=0.0))
                        src_norm = ffn_hc_scratch.normalized
                        declare(session, (self.ffn_quantizer_plan.request(
                            name=name + ".ffn_quant",
                            prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                owners=(src, enc))),))
                        if packed_fits:
                            self.ffn_packed_gather = True
                            self.ffn_packed_0 = PreparedGatherShards(
                                local_packed, full_packed,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_packed.0")
                            self.ffn_packed_1 = PreparedGatherShards(
                                local_packed, full_packed,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_packed.1")
                        else:
                            self.ffn_vals_0 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.0")
                            self.ffn_vals_1 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.1")
                            self.ffn_meta_0 = PreparedGatherShards(
                                local_meta, full_meta,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.0")
                            self.ffn_meta_1 = PreparedGatherShards(
                                local_meta, full_meta,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.1")
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard.ffn_route_local_meta",
                                                (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard.ffn_route_full_meta",
                                               (h, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_0 = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized[:h],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.0")
                self.ffn_vals_1 = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized[h:],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.1")
                self.ffn_meta_0 = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.0")
                self.ffn_meta_1 = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.1")
            self.experts = PreparedRoutedExperts(ffn_experts_source, weights.experts.experts,
                s.router.ids[:h], s.router.weights[:h], s.routed[:h], session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan, a_scales=ffn_experts_scales,
                reserve_sms=collectives._collective_reserve_sms(runtime))
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(s.ffn_hc.normalized[:h], weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                encoded=ffn_shared_encoded)
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.mlp_reduce_0 = PreparedReduceScatter(s.mlp_partial[:h], s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs.0")
            self.mlp_reduce_1 = PreparedReduceScatter(s.mlp_partial[h:], s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs.1")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:st], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:st], session=session, name=name + ".post")
            shard_prep_plans = tuple(p for p in (
                getattr(self.ffn_hc, "plan", None),
                self.router_projection.plan,
                self.router.plan,
                self.ffn_quantizer_plan,
            ) if p is not None)
            self.shard_prep_plans = shard_prep_plans
            ffn_compute_plans = tuple(p for p in (
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            self.ffn_compute_plans = ffn_compute_plans
            attn_parallel = list(self.attention.plans())
            if getattr(self.attention_hc, "plan", None) is not None:
                attn_parallel.append(self.attention_hc.plan)
            if self.attn_quantizer_plan is not None:
                attn_parallel.append(self.attn_quantizer_plan)
            if self.incoming_post is not None and getattr(self.incoming_post, "plan", None) is not None:
                attn_parallel.append(self.incoming_post.plan)
            if self.engram is not None and getattr(self.engram, "mix_plan", None) is not None:
                attn_parallel.append(self.engram.mix_plan)
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    ffn0_parallel = (*attn_parallel, self.kv_gather_1.plan, *shard_prep_plans)
                else:
                    self.cr_kv_gather_0 = _make_concurrent(ConcurrentGatherShards, self.kv_gather_0,
                        workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                    self.cr_kv_gather_1 = _make_concurrent(ConcurrentGatherShards, self.kv_gather_1,
                        workspace=workspace, session=session, parallel_plans=(*attn_parallel, *shard_prep_plans),
                        copy_input=False)
                    ffn0_parallel = (*attn_parallel, *shard_prep_plans)
            else:
                self.cr_attn_gather_0 = _make_concurrent(ConcurrentGatherShards, self.attn_gather_0,
                    workspace=workspace, session=session,
                    parallel_plans=tuple(p for p in (self.attention_hc.plan, self.attn_quantizer_plan) if p is not None),
                    copy_input=False)
                if self.pipelined_attn == "full":
                    self.cr_attn_gather_1 = _make_concurrent(ConcurrentGatherShards, self.attn_gather_1,
                        workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                self.cr_att_0 = _make_concurrent(ConcurrentReduceScatter, self.att_reduce_0,
                    workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                self.cr_att_1 = _make_concurrent(ConcurrentReduceScatter, self.att_reduce_1,
                    workspace=workspace, session=session, parallel_plans=shard_prep_plans, copy_input=False)
                ffn0_parallel = shard_prep_plans
            if self.ffn_packed_gather:
                self.cr_ffn_packed_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_packed_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_packed_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_packed_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            else:
                self.cr_ffn_vals_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_vals_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_meta_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_meta_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_vals_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_vals_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
                self.cr_ffn_meta_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_meta_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            self.cr_mlp_0 = _make_concurrent(ConcurrentReduceScatter, self.mlp_reduce_0,
                workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            self.cr_mlp_1 = _make_concurrent(ConcurrentReduceScatter, self.mlp_reduce_1,
                workspace=workspace, session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_compute_plans,
                copy_input=False)
        elif self.row_shard_roce:
            st = self.shard_tokens
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            if self.row_shard_attn:
                self.attn_gather = None
                self.attention_reduce = None
            else:
                self.attn_gather = PreparedGatherShards(
                    s.attention_hc.normalized[:st], s.attention_hc.normalized,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather")
                self.attention_reduce = PreparedReduceScatter(
                    s.attention.output, s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs")
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC((s.attention_output[:st], s.attention_hc.residual[:st],
                s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:st], pre_out=s.pre_mix[:st], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:st], session=session, name=name + ".router")
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(s.router_logits[:st], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1])
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if (dev.type == "cuda" and st % 128 == 0 and tokens % 128 == 0
                    and ffn_hc_scratch.normalized.shape[1] % 128 == 0):
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                        and "w4a8_mx" in quant_modes
                        and not has_trellismx_p8_attachment(weights.experts.experts)):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(tokens, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard_roce.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard_roce.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard_roce.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard_roce.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard_roce.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard_roce.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_meta = declaration_tensor(examples, "row_shard_roce.ffn_local_meta",
                                                    (st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    full_meta = declaration_tensor(examples, "row_shard_roce.ffn_full_meta",
                                                   (tokens, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    if (PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                            and PreparedGatherShards.fits(runtime, local_meta, full_meta)):
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            ffn_hc_scratch.normalized, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=0.0))
                        src_norm = ffn_hc_scratch.normalized
                        declare(session, (self.ffn_quantizer_plan.request(
                            name=name + ".ffn_quant",
                            prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                owners=(src, enc))),))
                        self.ffn_vals_gather = PreparedGatherShards(
                            local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                            runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals")
                        self.ffn_meta_gather = PreparedGatherShards(
                            local_meta, full_meta,
                            runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta")
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_local_meta",
                                                (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_full_meta",
                                               (tokens, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_gather = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals")
                self.ffn_meta_gather = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta")
            roce_reserve_sms = _roce_reserve_sms(runtime) if workspace.overlap else 0
            self.experts = PreparedRoutedExperts(ffn_experts_source, weights.experts.experts,
                s.router.ids, s.router.weights, s.routed, session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan, a_scales=ffn_experts_scales,
                reserve_sms=roce_reserve_sms)
            self.shared = PreparedMLP(s.ffn_hc.normalized, weights.experts.shared, s.shared.gate_up,
                s.shared.intermediate, s.shared.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                encoded=ffn_shared_encoded)
            self.concurrent_shared = None
            self.ffn_compute_plans = tuple(p for p in (
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            self.cr_ffn_vals = None
            if isinstance(workspace, ScratchArena) and workspace.overlap and not self.ffn_vals_gather.single:
                router_plans = tuple(p for p in (self.router_projection.plan, self.router.plan) if p is not None)
                if router_plans:
                    self.cr_ffn_vals = _make_concurrent(
                        ConcurrentGatherShards,
                        self.ffn_vals_gather,
                        workspace=workspace,
                        session=session,
                        parallel_plans=router_plans,
                        copy_input=False,
                    )
            self.mlp_reduce = PreparedReduceScatter(s.mlp_partial, s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:st], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:st], session=session, name=name + ".post")
        elif self.pipelined_ffn:
            self.attention_reduce = None
            self.att_reduce_0 = PreparedAllReduce(s.attention.output[:h], s.attention_output[:h], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".attention_reduce.0")
            self.att_reduce_1 = PreparedAllReduce(s.attention.output[h:], s.attention_output[h:], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".attention_reduce.1")
            ffn_hc_scratch = s.ffn_hc.rows(h)
            self.ffn_hc = PreparedMHC((s.attention_output[:h], s.attention_hc.residual[:h],
                s.attention_hc.post[:h], s.attention_hc.comb[:h]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:h], pre_out=s.pre_mix[:h], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:h], session=session, name=name + ".router")
            router_scratch = s.router.rows(h)
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            self.router = PreparedRouter(s.router_logits[:h], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:h],
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                **ep_router_kwargs)
            self.experts = PreparedRoutedExperts(ffn_hc_scratch.normalized, weights.experts.experts,
                router_scratch.ids, router_scratch.weights, s.routed[:h], session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan,
                reserve_sms=collectives._collective_reserve_sms(runtime),
                **ep_experts_kwargs)
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(ffn_hc_scratch.normalized, weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto")
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.mlp_reduce_0 = PreparedAllReduce(s.mlp_partial[:h], s.mlp_output[:h], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_reduce.0")
            self.mlp_reduce_1 = PreparedAllReduce(s.mlp_partial[h:], s.mlp_output[h:], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_reduce.1")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:h], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:h], session=session, name=name + ".post")
            ffn_plans = tuple(p for p in (
                getattr(self.ffn_hc, "plan", None),
                self.router_projection.plan,
                self.router.plan,
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            if self.pipelined_attn is not None:
                attn_parallel = list(self.attention.plans())
                if getattr(self.attention_hc, "plan", None) is not None:
                    attn_parallel.append(self.attention_hc.plan)
                self.cr_att_0 = _make_concurrent(ConcurrentAllReduce, self.att_reduce_0,
                    workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
            else:
                self.cr_att_0 = None
            self.cr_att_1 = _make_concurrent(ConcurrentAllReduce, self.att_reduce_1,
                workspace=workspace, session=session, parallel_plans=ffn_plans, copy_input=False)
            self.cr_mlp_0 = _make_concurrent(ConcurrentAllReduce, self.mlp_reduce_0,
                workspace=workspace, session=session, parallel_plans=ffn_plans, copy_input=False)
            self.cr_mlp_1 = _make_concurrent(ConcurrentAllReduce, self.mlp_reduce_1,
                workspace=workspace, session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_plans,
                copy_input=False)
        else:
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            use_ffn_fused_mhc = (
                self.split_mhc
                and not self.dp_ep
                and PreparedFusedMhcAllReducePostYNorm.fits(
                    runtime, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype,
                    device=source.device,
                )
            )
            self.attention_reduce = (
                None if (use_ffn_fused_mhc or self.dp_ep)
                else PreparedAllReduce(s.attention.output, s.attention_output, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".attention_reduce")
            )
            self.router_projection = UnquantizedProjection(s.ffn_hc.normalized, weights.experts.router, s.router_logits,
                session=session, name=name + ".router")
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            self.router = PreparedRouter(s.router_logits, s.router, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=self.image_mask,
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                **ep_router_kwargs)
            if self.dp_ep:
                ep_runtime_cap = ep_runtime_max_local_tokens(ep_runtime)
                self.ep_strip_tokens = _choose_ep_strip_tokens(tokens, ep_runtime_cap)
                self.ep_num_strips = (tokens + self.ep_strip_tokens - 1) // self.ep_strip_tokens
                self.ep_a2a = PreparedEpAllToAll(
                    ep_runtime,
                    max_local_tokens=self.ep_strip_tokens,
                    hidden_size=source.shape[-1],
                    topk=s.router.ids.shape[1],
                    dispatch_codec=ep_dispatch_codec,
                    has_addend=True,
                    max_ep_tokens=ep_hetero_recv_tokens if ep_hetero_recv_tokens > 0 else None,
                    session=session,
                    workspace=workspace,
                )
                ep_tail_tokens = tokens - (self.ep_num_strips - 1) * self.ep_strip_tokens
                if self.ep_num_strips > 1 and ep_tail_tokens < self.ep_strip_tokens:
                    self.ep_tail_live = self.ep_a2a.live_count_tensor(ep_tail_tokens)
                ep_source = self.ep_a2a.ep_values
                ep_scales = self.ep_a2a.ep_scales if self.ep_a2a.uses_prequantized_scales else None
                ep_ids = self.ep_a2a.ep_topk_ids
                ep_weights = self.ep_a2a.ep_topk_weights
                ep_routed = declaration_tensor(
                    examples,
                    "dp_ep.routed",
                    (self.ep_a2a.max_ep_tokens, source.shape[-1]),
                    source.dtype,
                    source.device,
                )
                ep_benchmark_live_tokens = _dp_ep_benchmark_live_tokens(
                    world_size=self.ep_a2a.world_size,
                    max_local_tokens=self.ep_a2a.max_local_tokens,
                    max_ep_tokens=self.ep_a2a.max_ep_tokens,
                    num_experts=weights.experts.experts.num_experts,
                    top_k=int(s.router.ids.shape[1]),
                )
                self.experts = PreparedRoutedExperts(
                    ep_source,
                    weights.experts.experts,
                    ep_ids,
                    ep_weights,
                    ep_routed,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    a_scales=ep_scales,
                    benchmark_live_tokens=ep_benchmark_live_tokens,
                )
            else:
                self.experts = PreparedRoutedExperts(s.ffn_hc.normalized, weights.experts.experts, s.router.ids,
                    s.router.weights, s.routed, session=session, name=name + ".experts", workspace=workspace,
                    router_plan=self.router.plan, **ep_experts_kwargs)
            attn_hc_in = s.attention.output if self.dp_ep else s.attention_output
            if self.split_mhc:
                ffn_weights = _mhc_weights(weights, "ffn", "ffn_norm")
                self.ffn_hc = SplitLaggedMHC(
                    (attn_hc_in, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    ffn_weights,
                    session=session, workspace=workspace,
                    experts=None if (use_ffn_fused_mhc or self.dp_ep) else self.experts,
                    compile_post_y=not use_ffn_fused_mhc,
                    **options)
                if use_ffn_fused_mhc:
                    self.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                        (s.attention.output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        ffn_weights,
                        runtime=runtime, session=session, norm_eps=text["rms_norm_eps"],
                        has_addend=False, release_dependents=True, experts=self.experts,
                    )
                    self.attention_reduce = self.ffn_fused_mhc
                    self.fused_mhc_runtime = runtime
            else:
                self.ffn_hc = PreparedMHC((attn_hc_in, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    _mhc_weights(weights, "ffn", "ffn_norm"), s.ffn_hc, session=session, name=name + ".ffn_hc", workspace=workspace,
                    pre_mix=s.attn_mix, pre_out=s.pre_mix, **options)
            shared_norm = (
                s.ffn_hc.normalized[:self.ep_strip_tokens]
                if (self.dp_ep and self.ep_num_strips > 1)
                else s.ffn_hc.normalized
            )
            shared_scratch = s.shared.rows(self.ep_strip_tokens) if (self.dp_ep and self.ep_num_strips > 1) else s.shared
            self.shared = PreparedMLP(shared_norm, weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared", workspace=workspace,
                swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto")
            self.concurrent_shared = None
            if not self.dp_ep and mode in ("decode", "verify", "draft") and s.ffn_hc.normalized.shape[0] <= 128 and workspace.overlap:
                rows = s.ffn_hc.normalized.shape[0]
                self.concurrent_shared = ConcurrentSharedExpert(self.shared,
                    parallel_plans=(self.router_projection.plan, self.router.plan, self.experts.plan),
                    session=session, workspace=workspace,
                    defer_launch=(rows <= 4) or (rows > 64))
            self.mlp_reduce = (
                None if self.dp_ep
                else PreparedAllReduce(s.mlp_partial, s.mlp_output, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".mlp_reduce", has_addend=True)
            )
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output, s.ffn_hc.residual,
                s.ffn_hc.post, s.ffn_hc.comb, s.residual, session=session, name=name + ".post")

        if self.attention_hc is not None:
            self.attention_hc.functional()
        if self.attn_fused_mhc is not None:
            self.attn_fused_mhc.functional(session=session)
        if self.row_shard_dma:
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    self.kv_gather_0.functional(session=session)
                    self.kv_gather_1.functional(session=session)
                else:
                    self.cr_kv_gather_0.functional(session=session)
                    self.cr_kv_gather_1.functional(session=session)
            else:
                self.cr_attn_gather_0.functional(session=session)
                if self.cr_attn_gather_1 is not None:
                    self.cr_attn_gather_1.functional(session=session)
                else:
                    self.attn_gather_1.functional(session=session)
                self.cr_att_0.functional(session=session)
                self.cr_att_1.functional(session=session)
            if self.ffn_packed_gather:
                self.cr_ffn_packed_0.functional(session=session)
                self.cr_ffn_packed_1.functional(session=session)
            else:
                self.cr_ffn_vals_0.functional(session=session)
                self.cr_ffn_meta_0.functional(session=session)
                self.cr_ffn_vals_1.functional(session=session)
                self.cr_ffn_meta_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
        elif self.row_shard_roce:
            if self.attn_gather is not None:
                self.attn_gather.functional(session=session)
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if getattr(self, "cr_ffn_vals", None) is not None:
                self.cr_ffn_vals.functional(session=session)
            else:
                self.ffn_vals_gather.functional(session=session)
            self.ffn_meta_gather.functional(session=session)
            self.mlp_reduce.functional(session=session)
        elif self.pipelined_ffn:
            if self.cr_att_0 is not None:
                self.cr_att_0.functional(session=session)
            else:
                self.att_reduce_0.functional(session=session)
            self.cr_att_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
        else:
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if self.mlp_reduce is not None:
                self.mlp_reduce.functional(session=session)
        self.ffn_hc.functional()
        self.router_projection.functional(session=session)
        self.router.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is None:
            self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        if self.post is not None:
            self.post.functional()
        self.has_image_mask = self.image_mask is not None
        register_finalizer(session, self.release_examples)

    def release_examples(self):
        self.scratch = self.metadata = self.image_mask = None
        if self.concurrent_shared is not None:
            self.shared = None

    def _prepare_attn_shard(self, normalized):
        if self.attn_quantizer_plan is None:
            return normalized
        from b12x.quantization import mxfp8

        local_vals = torch.empty(self.attn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
        local_srows = torch.empty(self.attn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
        local_smma = torch.empty(self.attn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
        mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.attn_quantizer_plan)
        return torch.cat(
            (local_vals.view(torch.bfloat16), local_srows.view(normalized.shape[0], -1).view(torch.bfloat16)),
            dim=1,
        )

    def _unpack_attn_gathered(self, packed_full):
        if self.attn_quantizer_plan is None:
            return packed_full, None
        full_rows = packed_full.shape[0]
        full_vals = packed_full[:, :self.attn_vals_bf16_cols].contiguous().view(torch.float8_e4m3fn)
        hidden = full_vals.shape[1]
        full_srows_2d = packed_full[:, self.attn_vals_bf16_cols:].contiguous().view(torch.uint8)
        full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        return full_vals, (full_vals, full_srows, full_smma)

    def _prepare_ffn_shard(self, normalized, mask, num_valid_tokens):
        logits = self.router_projection(normalized)
        route = self.router(logits, image_mask=mask, num_valid_tokens=num_valid_tokens)
        if getattr(self, "ffn_packed_gather", False):
            from b12x.quantization import mxfp8

            local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
            local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
            local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
            mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
            return _pack_ffn_shard(local_vals, local_srows, route.ids, route.weights)
        packed_routes = RouteRecord.empty(route.ids.shape[0], route.ids.shape[1], route.ids.device)
        packed_routes.write(route.ids, route.weights)
        if self.ffn_quantizer_plan is not None:
            from b12x.quantization import mxfp8

            local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
            local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
            local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
            mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
            local_meta = torch.cat(
                (local_srows.view(normalized.shape[0], -1).view(torch.bfloat16), packed_routes.packed),
                dim=1,
            )
            return local_vals.view(torch.bfloat16), local_meta
        return normalized, packed_routes.packed

    def _gather_kv_shard(self, gather, kv_sh, *, dependencies=()):
        s_tok, kv_cols = kv_sh.shape
        factor = kv_cols // 512
        send = kv_sh if factor == 1 else kv_sh.view(s_tok * factor, 512)
        wv_cols = gather(send, dependencies=dependencies)
        if getattr(gather, "single", False):
            return wv_cols if factor == 1 else wv_cols.view(s_tok, kv_cols)
        if factor == 1:
            return wv_cols.view(s_tok, self.world_size, 512).permute(1, 0, 2).contiguous().view(self.half_tokens, 512)
        return (
            wv_cols.view(s_tok, factor, self.world_size, 512)
            .permute(2, 0, 1, 3)
            .contiguous()
            .view(self.half_tokens, kv_cols)
        )

    def _run_ffn_gathered(self, vals_full_bf16, meta_full=None, *, token_scale=None):
        steering = getattr(self, "steering", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if getattr(self, "ffn_packed_gather", False):
            hidden = 2 * self.ffn_vals_bf16_cols
            full_vals, full_srows, full_smma, route_ids, route_weights = _unpack_ffn_gathered(
                vals_full_bf16, hidden=hidden, top_k=self.ffn_top_k
            )
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            routed = self.experts(full_vals, route_ids, route_weights,
                                  a_scales=full_srows, router_logits=None,
                                  selected_logits=None, image_mask=None)
            if steering is None and getattr(self.shared, "supports_residual", False):
                return self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            return routed + shared, route_ids
        full_rows = vals_full_bf16.shape[0]
        if self.ffn_quantizer_plan is not None:
            full_vals = vals_full_bf16.view(torch.float8_e4m3fn)
            hidden = full_vals.shape[1]
            full_srows_2d = meta_full[:, :self.ffn_meta_scale_cols].contiguous().view(torch.uint8)
            full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
            full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            route_words = meta_full[:, self.ffn_meta_scale_cols:].contiguous().view(torch.int32)
            top_k = route_words.shape[1] // 2
            route_ids = torch.empty((full_rows, top_k), dtype=torch.int32, device=meta_full.device)
            route_weights = torch.empty((full_rows, top_k), dtype=torch.float32, device=meta_full.device)
            RouteRecord(route_words).read(route_ids, route_weights)
            routed = self.experts(full_vals, route_ids, route_weights,
                                  a_scales=full_srows, router_logits=None,
                                  selected_logits=None, image_mask=None)
            if steering is None and getattr(self.shared, "supports_residual", False):
                return self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            return routed + shared, route_ids
        route_words = meta_full.contiguous().view(torch.int32)
        top_k = route_words.shape[1] // 2
        route_ids = torch.empty((full_rows, top_k), dtype=torch.int32, device=meta_full.device)
        route_weights = torch.empty((full_rows, top_k), dtype=torch.float32, device=meta_full.device)
        RouteRecord(route_words).read(route_ids, route_weights)
        routed = self.experts(vals_full_bf16, route_ids, route_weights,
                              router_logits=None, selected_logits=None, image_mask=None)
        if steering is None and getattr(self.shared, "supports_residual", False):
            return self.shared(vals_full_bf16, residual=routed), route_ids
        shared = self.shared(vals_full_bf16)
        if steering is not None:
            shared = steer_shared_expert(shared, steering, token_scale)
        return routed + shared, route_ids

    def _run_row_shard_dma(self, incoming, pre_mix, metadata, indices, selection, *,
                           window_cache=None, image_mask=None, engram_projected=None,
                           engram_gathered=None, engram_overlap=None, engram_project=None,
                           ffn_engram_overlaps=None, shard_inputs=None):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None:
            if token_scale is None:
                raise ValueError("steering-enabled decoder layer requires per-token scale")
            scale_a_sh = torch.index_select(token_scale, 0, self.shard_rows_a)
            scale_b_sh = torch.index_select(token_scale, 0, self.shard_rows_b)
            scale_a_full = token_scale[:self.half_tokens]
            scale_b_full = token_scale[self.half_tokens:]
        else:
            scale_a_sh = scale_b_sh = scale_a_full = scale_b_full = None
        incoming_post = getattr(self, "incoming_post", None)
        deferred_engram = False
        engram_proj = None
        if self.engram is not None:
            if incoming_post is not None and self.pipelined_attn_hc:
                out_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                if engram_projected is not None:
                    engram_proj = engram_projected
                    deferred_engram = True
                elif engram_gathered is not None:
                    engram_proj = self.engram.project_gathered(engram_gathered)
                    deferred_engram = True
                else:
                    # Synchronous Engram fallback must drain the in-flight DMA channel first.
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, out_a)
                    out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                    mixed = self.engram(torch.cat((out_a, out_b), dim=0), metadata)
                    incoming = (mixed[:s_tok], mixed[s_tok:])
            else:
                res_cat = torch.cat(incoming, dim=0)
                if engram_gathered is not None:
                    mixed = self.engram.mix(res_cat, self.engram.project_gathered(engram_gathered), metadata)
                elif engram_projected is not None:
                    mixed = self.engram.mix(res_cat, engram_projected, metadata)
                else:
                    mixed = self.engram(res_cat, metadata)
                incoming = (mixed[:s_tok], mixed[s_tok:])
        pre_mix_a, pre_mix_b = pre_mix
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
            mask_a = torch.index_select(image_mask, 0, self.shard_rows_a)
            mask_b = torch.index_select(image_mask, 0, self.shard_rows_b)
        else:
            mask_a = mask_b = None
        valid_a = (metadata.live_counts[:1] - self.shard_offset_a).clamp(0, s_tok).to(torch.int32)
        valid_b = (metadata.live_counts[:1] - self.shard_offset_b).clamp(0, s_tok).to(torch.int32)
        ffn_packed = getattr(self, "ffn_packed_gather", False)

        def _start_ffn_gather(half_idx, shard_data, *, dep, anchors=()):
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                return _start_concurrent(
                    cr_packed, shard_data, dependencies=(dep,), copy_input=False, anchors=anchors
                )
            vals_sh, meta_sh = shard_data
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            p_vals = _start_concurrent(cr_vals, vals_sh, dependencies=(dep,), copy_input=False)
            p_meta = _start_concurrent(
                cr_meta, meta_sh, dependencies=(p_vals.output,), copy_input=False, anchors=anchors
            )
            return p_vals, p_meta

        def _finish_ffn_gather(half_idx, pending, dep):
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                full_packed = cr_packed.finish(pending, dep)
                return full_packed, None, full_packed
            p_vals, p_meta = pending
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            vals_full = cr_vals.finish(p_vals, dep)
            meta_full = cr_meta.finish(p_meta, vals_full)
            return vals_full, meta_full, meta_full

        def _ffn_shard_dep(shard_data):
            return shard_data if ffn_packed else shard_data[1]

        def _ffn_pending_output(pending):
            return pending.output if ffn_packed else pending[1].output

        def _run_attn_hc_half_b(mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b):
            if deferred_engram:
                out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                src_b = self.engram.mix_half(out_b, engram_proj[s_tok:], metadata, 1)
                return self.attention_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
            return self.attention_hc(
                mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)

        if getattr(self, "row_shard_attention", False):
            sh_kw_a = {"half_idx": 0, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            sh_kw_b = {"half_idx": 1, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            mla_kw = {"shard_inputs": shard_inputs} if shard_inputs is not None else {}
            if self.pipelined_attn == "mla_wo" and getattr(self, "p2p_kv_gather", False):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                kv_a_full = self._gather_kv_shard(self.kv_gather_0, kv_a_sh)
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b, anchors=(mlp_b,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_b_full = self._gather_kv_shard(self.kv_gather_1, kv_b_sh, dependencies=(kv_a_full,))
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            elif self.pipelined_attn == "mla_wo":
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, kv_a_sh)
                    p_kv_a = _start_concurrent(
                        self.cr_kv_gather_0, kv_a_sh, dependencies=(mlp_b,), copy_input=False, anchors=(mlp_b,)
                    )
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                    q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                else:
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    p_kv_a = _start_concurrent(
                        self.cr_kv_gather_0, kv_a_sh, dependencies=(kv_a_sh,), copy_input=False, anchors=(src_b,)
                    )
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = self.attention_hc(
                        src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_a_full = self.cr_kv_gather_0.finish(p_kv_a, kv_b_sh)
                p_kv_b = _start_concurrent(
                    self.cr_kv_gather_1, kv_b_sh, dependencies=(kv_a_full,), copy_input=False, anchors=(kv_a_full,)
                )
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                kv_b_full = self.cr_kv_gather_1.finish(p_kv_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=kv_b_full, anchors=(kv_b_full,))
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            elif getattr(self, "p2p_kv_gather", False):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                wv_a_full = self._gather_kv_shard(self.kv_gather_0, wv_a_sh)
                wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                att_a = self.attention.run_shard_mla_wo(
                    q_a, wv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b, anchors=(mlp_b,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                wv_b_full = self._gather_kv_shard(self.kv_gather_1, wv_b_sh, dependencies=(wv_a_full,))
                att_b = self.attention.run_shard_mla_wo(
                    q_b, wv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            else:
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, wv_a_sh)
                    p_kv_a = _start_concurrent(
                        self.cr_kv_gather_0, wv_a_sh, dependencies=(mlp_b,), copy_input=False, anchors=(mlp_b,)
                    )
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                    q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                else:
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    p_kv_a = _start_concurrent(
                        self.cr_kv_gather_0, wv_a_sh, dependencies=(wv_a_sh,), copy_input=False, anchors=(src_b,)
                    )
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = self.attention_hc(
                        src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                wv_a_full = self.cr_kv_gather_0.finish(p_kv_a, wv_b_sh)
                p_kv_b = _start_concurrent(
                    self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full,), copy_input=False, anchors=(wv_a_full,)
                )
                wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                att_a = self.attention.run_shard_mla_wo(
                    q_a, wv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                wv_b_full = self.cr_kv_gather_1.finish(p_kv_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full, anchors=(wv_b_full,))
                att_b = self.attention.run_shard_mla_wo(
                    q_b, wv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
        else:
            if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                mlp_b = self.cr_att_0.finish(p_mlp_b, attn_a_sh)
                p_ag_a = _start_concurrent(
                    self.cr_attn_gather_0, attn_a_sh, dependencies=(mlp_b,), copy_input=False, anchors=(mlp_b,)
                )
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            else:
                src_a, src_b = incoming
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a_sh = self.attention_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                p_ag_a = _start_concurrent(
                    self.cr_attn_gather_0, attn_a_sh, dependencies=(attn_a_sh,), copy_input=False, anchors=(src_b,)
                )
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = self.attention_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            norm_a = self.cr_attn_gather_0.finish(p_ag_a, attn_b_sh)
            if self.pipelined_attn == "full":
                p_ag_b = _start_concurrent(
                    self.cr_attn_gather_1, attn_b_sh, dependencies=(norm_a,), copy_input=False, anchors=(norm_a,)
                )
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                src_a_att, enc_a_att = self._unpack_attn_gathered(norm_a)
                out_a = self.attention.run_half(
                    src_a_att, metadata, selection, indices=indices, window_cache=wc, half_idx=0,
                    qkv_encoded_bases=enc_a_att)
                norm_b = self.cr_attn_gather_1.finish(p_ag_b, out_a)
                p_att_a = _start_concurrent(
                    self.cr_att_0, out_a, dependencies=(norm_b,), copy_input=False, anchors=(norm_b,)
                )
                src_b_att, enc_b_att = self._unpack_attn_gathered(norm_b)
                out_b = self.attention.run_half(
                    src_b_att, metadata, selection, indices=indices, window_cache=wc, half_idx=1,
                    qkv_encoded_bases=enc_b_att)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)
                attention_normalized = src_a_att
            else:
                norm_b = self.attn_gather_1(attn_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                attention_normalized = normalized
                pending_engram = None
                if engram_overlap is not None:
                    prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                    if prepare_engram is not None:
                        engram_state["engram"] = prepare_engram
                        if use_gather:
                            engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                        else:
                            engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                    begin, end = bounds
                    slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                    eng_src = (
                        slice_fn(engram_state["partial"], begin, end)
                        if slice_fn is not None else engram_state["partial"][begin:end]
                    )
                    pending_engram = _start_concurrent(
                        cr_engram, eng_src, dependencies=(normalized,), copy_input=False, anchors=(normalized,)
                    )
                prefix_state = self.attention.run_prefix(normalized, metadata, selection,
                    indices=indices, window_cache=window_cache)
                _, wc, selection, _, _, kv_records = prefix_state
                out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0)
                att0_deps = ()
                if pending_engram is not None:
                    engram_chunk = cr_engram.finish(pending_engram, out_a)
                    engram_state["chunks"].append(engram_chunk)
                    att0_deps = (engram_chunk,)
                att0_anchors = (prefix_state[0],) if isinstance(prefix_state[0], torch.Tensor) else ()
                p_att_a = _start_concurrent(
                    self.cr_att_0, out_a, dependencies=att0_deps, copy_input=False, anchors=att0_anchors
                )
                out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
                records = (wc, kv_records)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)

            p_att_b = _start_concurrent(
                self.cr_att_1, out_b, dependencies=(att_a,), copy_input=False, anchors=(att_a,)
            )
            if steering is not None:
                att_a = steer_attention(att_a, steering, scale_a_sh)
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
            ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
            att_b = self.cr_att_1.finish(p_att_b, _ffn_shard_dep(ffn_a_sh))

            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=att_b, anchors=(att_b,))
            if steering is not None:
                att_b = steer_attention(att_b, steering, scale_b_sh)
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
            ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
            vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))

        ffn_eng_0 = ffn_engram_overlaps[0] if ffn_engram_overlaps else None
        ffn_eng_1 = ffn_engram_overlaps[1] if ffn_engram_overlaps and len(ffn_engram_overlaps) > 1 else None
        eng_src_0 = None
        if ffn_eng_0 is not None:
            prep_e0, cr_e0, (b0, e0), st_e0, use_g0 = ffn_eng_0
            if prep_e0 is not None:
                st_e0["engram"] = prep_e0
                st_e0["partial"] = (
                    prep_e0.lookup_local(attention_normalized, metadata)
                    if use_g0 else prep_e0.project(attention_normalized, metadata).view(-1, 5120)
                )
            slice_fn_0 = getattr(st_e0.get("engram"), "slice_exchange_chunk", None)
            eng_src_0 = (
                slice_fn_0(st_e0["partial"], b0, e0)
                if slice_fn_0 is not None else st_e0["partial"][b0:e0]
            )
        p_ffn_b = _start_ffn_gather(
            1, ffn_b_sh, dep=ffn_a_dep, anchors=() if ffn_eng_0 is not None else (vals_a_full,)
        )
        p_eng_0 = None
        if ffn_eng_0 is not None:
            p_eng_0 = _start_concurrent(
                cr_e0,
                eng_src_0,
                dependencies=(_ffn_pending_output(p_ffn_b),),
                copy_input=False,
                anchors=(vals_a_full,),
            )
        partial_a, _ = (
            self._run_ffn_gathered(vals_a_full, meta_a_full, token_scale=scale_a_full)
            if steering is not None else self._run_ffn_gathered(vals_a_full, meta_a_full)
        )
        vals_b_full, meta_b_full, mlp0_dep = _finish_ffn_gather(1, p_ffn_b, partial_a)
        if p_eng_0 is not None:
            eng_chunk_0 = cr_e0.finish(p_eng_0, mlp0_dep)
            st_e0["chunks"].append(eng_chunk_0)
            mlp0_dep = eng_chunk_0

        eng_src_1 = None
        if ffn_eng_1 is not None:
            prep_e1, cr_e1, (b1, e1), st_e1, use_g1 = ffn_eng_1
            if prep_e1 is not None:
                st_e1["engram"] = prep_e1
                st_e1["partial"] = (
                    prep_e1.lookup_local(attention_normalized, metadata)
                    if use_g1 else prep_e1.project(attention_normalized, metadata).view(-1, 5120)
                )
            slice_fn_1 = getattr(st_e1.get("engram"), "slice_exchange_chunk", None)
            eng_src_1 = (
                slice_fn_1(st_e1["partial"], b1, e1)
                if slice_fn_1 is not None else st_e1["partial"][b1:e1]
            )
        p_mlp_a = _start_concurrent(
            self.cr_mlp_0,
            partial_a,
            dependencies=(mlp0_dep,),
            copy_input=False,
            anchors=() if ffn_eng_1 is not None else (vals_b_full,),
        )
        p_eng_1 = None
        if ffn_eng_1 is not None:
            p_eng_1 = _start_concurrent(
                cr_e1,
                eng_src_1,
                dependencies=(p_mlp_a.output,),
                copy_input=False,
                anchors=(vals_b_full,),
            )
        partial_b, _ = (
            self._run_ffn_gathered(vals_b_full, meta_b_full, token_scale=scale_b_full)
            if steering is not None else self._run_ffn_gathered(vals_b_full, meta_b_full)
        )
        mlp_a = self.cr_mlp_0.finish(p_mlp_a, partial_b)
        mlp1_dep = mlp_a
        if p_eng_1 is not None:
            eng_chunk_1 = cr_e1.finish(p_eng_1, mlp_a)
            st_e1["chunks"].append(eng_chunk_1)
            mlp1_dep = eng_chunk_1

        mlp1_anchors = (mlp_a,) if (self.defer_mlp_b or self.post is not None) else ()
        p_mlp_b = _start_concurrent(
            self.cr_mlp_1, partial_b, dependencies=(mlp1_dep,), copy_input=False, anchors=mlp1_anchors
        )
        if self.defer_mlp_b and self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a)
            if engram_project is not None:
                consumer_engram, engram_state = engram_project
                engram_state["projected"] = consumer_engram.project_gathered(engram_state["chunks"])
            incoming = (out_a, p_mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        elif self.defer_mlp_b:
            incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        elif self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a)
            finish_dep = out_a
            if engram_project is not None:
                consumer_engram, engram_state = engram_project
                projected = consumer_engram.project_gathered(engram_state["chunks"])
                engram_state["projected"] = projected
                finish_dep = projected
            mlp_b = self.cr_mlp_1.finish(p_mlp_b, finish_dep)
            out_b = self.post(mlp_b, res_b, post_b, comb_b)
            incoming = (out_a, out_b)
            next_mix = (next_mix_a, next_mix_b)
        else:
            mlp_b = self.cr_mlp_1.finish(p_mlp_b, res_a)
            incoming = (mlp_a, res_a, post_a, comb_a, mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        return incoming, next_mix, records, selection

    def _run_row_shard_roce(self, incoming, pre_mix, metadata, indices, selection, *,
                            window_cache=None, image_mask=None, engram_projected=None,
                            engram_gathered=None, ffn_engram_overlaps=None, shard_inputs=None):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if self.engram is not None:
            if engram_gathered is not None:
                incoming = (self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered), metadata),)
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata),)
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, norm_sh = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        if self.row_shard_attn:
            attn_kw = {} if shard_inputs is None else {"shard_inputs": shard_inputs}
            attention_output, records, selection = self.attention(
                norm_sh, metadata, selection, indices=indices, window_cache=window_cache, **attn_kw)
        else:
            norm_full = self.attn_gather(norm_sh)
            attended, records, selection = self.attention(
                norm_full, metadata, selection, indices=indices, window_cache=window_cache)
            attention_output = self.attention_reduce(attended)
        if steering is not None:
            scale_sh = torch.index_select(token_scale, 0, self.shard_rows)
            attention_output = steer_attention(attention_output, steering, scale_sh)
        next_mix = torch.empty_like(attn_mix)
        residual, post, comb, ffn_norm_sh = self.ffn_hc(
            attention_output, residual, post, comb, pre_mix=attn_mix, pre_out=next_mix)
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
            mask_sh = (image_mask if image_mask.shape[0] == s_tok
                       else torch.index_select(image_mask, 0, self.shard_rows))
        else:
            mask_sh = None
        valid_sh = (metadata.live_counts[:1] - self.shard_offset).clamp(0, s_tok).to(torch.int32)
        if getattr(self, "cr_ffn_vals", None) is not None and not getattr(self, "ffn_packed_gather", False):
            if self.ffn_quantizer_plan is not None:
                from b12x.quantization import mxfp8

                local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=ffn_norm_sh.device)
                local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=ffn_norm_sh.device)
                local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=ffn_norm_sh.device)
                mxfp8.quantize_dense_rows(ffn_norm_sh, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
                vals_sh = local_vals.view(torch.bfloat16)
                p_vals = self.cr_ffn_vals.start(vals_sh, clone=False, anchors=(ffn_norm_sh,))
            else:
                p_vals = self.cr_ffn_vals.start(ffn_norm_sh, clone=False, anchors=(ffn_norm_sh,))
            logits = self.router_projection(ffn_norm_sh)
            route = self.router(logits, image_mask=mask_sh, num_valid_tokens=valid_sh)
            packed_routes = RouteRecord.empty(route.ids.shape[0], route.ids.shape[1], route.ids.device)
            packed_routes.write(route.ids, route.weights)
            if self.ffn_quantizer_plan is not None:
                meta_sh = torch.cat(
                    (local_srows.view(ffn_norm_sh.shape[0], -1).view(torch.bfloat16), packed_routes.packed),
                    dim=1,
                )
            else:
                meta_sh = packed_routes.packed
            vals_full = self.cr_ffn_vals.finish(p_vals, meta_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        else:
            vals_sh, meta_sh = self._prepare_ffn_shard(ffn_norm_sh, mask_sh, valid_sh)
            vals_full = self.ffn_vals_gather(vals_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        pending_engrams = []
        if ffn_engram_overlaps:
            for prep_e, cr_e, _, st_e, use_g in ffn_engram_overlaps:
                if prep_e is not None:
                    st_e["engram"] = prep_e
                    st_e["partial"] = (
                        prep_e.lookup_local(meta_full, metadata)
                        if use_g else prep_e.project(meta_full, metadata).view(-1, 5120)
                    )
            eng_dep = meta_full
            last_eng = len(ffn_engram_overlaps) - 1
            for eng_idx, (_, cr_e, (b_e, e_e), st_e, _) in enumerate(ffn_engram_overlaps):
                slice_fn = getattr(st_e.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(st_e["partial"], b_e, e_e)
                    if slice_fn is not None else st_e["partial"][b_e:e_e]
                )
                p_eng = _start_concurrent(
                    cr_e,
                    eng_src,
                    dependencies=(eng_dep,),
                    copy_input=False,
                    anchors=(vals_full,) if eng_idx == last_eng else (),
                )
                pending_engrams.append((cr_e, p_eng, st_e))
                eng_dep = p_eng.output
        partial, _ = (
            self._run_ffn_gathered(vals_full, meta_full, token_scale=token_scale)
            if steering is not None else self._run_ffn_gathered(vals_full, meta_full)
        )
        if pending_engrams:
            mlp_dep = partial
            for cr_e, p_eng, st_e in pending_engrams:
                eng_chunk = cr_e.finish(p_eng, mlp_dep)
                st_e["chunks"].append(eng_chunk)
                mlp_dep = eng_chunk
            mlp_sh = self.mlp_reduce(partial, dependencies=(mlp_dep,))
        else:
            mlp_sh = self.mlp_reduce(partial)
        incoming = ((self.post(mlp_sh, residual, post, comb),) if self.post is not None
                    else (mlp_sh, residual, post, comb))
        return incoming, next_mix, records, selection

    def __call__(self, incoming, pre_mix, metadata, indices, selection, *, boundary=None, window_cache=None,
                 image_mask=None, engram_projected=None, engram_gathered=None, engram_overlap=None,
                 engram_project=None, ffn_engram_overlaps=None, shard_inputs=None, has_draft_ctx: bool = False):
        if getattr(self, "row_shard_dma", False):
            return self._run_row_shard_dma(incoming, pre_mix, metadata, indices, selection,
                window_cache=window_cache, image_mask=image_mask, engram_projected=engram_projected,
                engram_gathered=engram_gathered, engram_overlap=engram_overlap, engram_project=engram_project,
                ffn_engram_overlaps=ffn_engram_overlaps, shard_inputs=shard_inputs)
        if getattr(self, "row_shard_roce", False):
            return self._run_row_shard_roce(incoming, pre_mix, metadata, indices, selection,
                window_cache=window_cache, image_mask=image_mask,
                engram_projected=engram_projected, engram_gathered=engram_gathered,
                ffn_engram_overlaps=ffn_engram_overlaps, shard_inputs=shard_inputs)
        if self.engram is not None:
            if engram_gathered is not None:
                incoming = (self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered), metadata),)
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata),)
        h = getattr(self, "half_tokens", 0)
        pipelined_attn = getattr(self, "pipelined_attn", None)
        pipelined_attn_hc = getattr(self, "pipelined_attn_hc", False)
        pipelined_ffn = getattr(self, "pipelined_ffn", False)
        if pipelined_attn == "full":
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0)
                mlp_b = self.cr_att_0.finish(p_mlp_b, out_a)
                p_att_a = self.cr_att_0.start(out_a, dependencies=(mlp_b,), anchors=(mlp_b,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                out_b = self.attention.run_half(norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1)
            else:
                src = incoming[0]
                attn_mix_a = torch.empty_like(pre_mix[:h])
                res_a, post_a, comb_a, norm_a = self.attention_hc(src[:h], pre_mix=pre_mix[:h], pre_out=attn_mix_a)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0)
                p_att_a = self.cr_att_0.start(out_a, dependencies=(out_a,), anchors=(src,))
                attn_mix_b = torch.empty_like(pre_mix[h:])
                res_b, post_b, comb_b, norm_b = self.attention_hc(src[h:], pre_mix=pre_mix[h:], pre_out=attn_mix_b)
                out_b = self.attention.run_half(norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1)
            records = (wc, None)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a = self.cr_att_0.finish(p_att_a, out_b)
        elif pipelined_attn == "mla_wo":
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                mlp_b = self.cr_att_0.finish(p_mlp_b, norm_a)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                normalized = torch.cat((norm_a, norm_b), dim=0)
            else:
                attn_mix = torch.empty_like(pre_mix)
                residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
                res_a, res_b = residual[:h], residual[h:]
                post_a, post_b = post[:h], post[h:]
                comb_a, comb_b = comb[:h], comb[h:]
                attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    if use_gather:
                        engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                    else:
                        engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False, anchors=(normalized,)
                )
            prefix_state = self.attention.run_prefix(normalized, metadata, selection,
                indices=indices, window_cache=window_cache)
            _, wc, selection, _, _, kv_records = prefix_state
            out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0)
            att0_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, out_a)
                engram_state["chunks"].append(engram_chunk)
                att0_deps = (engram_chunk,)
            att0_anchors = (prefix_state[0],) if isinstance(prefix_state[0], torch.Tensor) else ()
            p_att_a = self.cr_att_0.start(out_a, dependencies=att0_deps, anchors=att0_anchors)
            out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
            records = (wc, kv_records)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a = self.cr_att_0.finish(p_att_a, out_b)
        else:
            pending_attn_hc = None
            attn_prequant_v = attn_prequant_s = None
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                mlp_b = self.cr_att_1.finish(p_mlp_b, norm_a)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                normalized = torch.cat((norm_a, norm_b), dim=0)
                residual = post = comb = attn_mix = None
            elif boundary is None:
                if getattr(self, "split_mhc", False):
                    if len(incoming) == 5 and getattr(self, "attn_fused_mhc", None) is not None:
                        prev_routed, prev_shared, prev_res, prev_post, prev_comb = incoming
                        residual, normalized, attn_prequant_v, attn_prequant_s = self.attn_fused_mhc(
                            prev_routed, prev_res, prev_post, prev_comb,
                            pre_mix=pre_mix, input_addend=prev_shared,
                        )
                    else:
                        residual, normalized, attn_prequant_v, attn_prequant_s = self.attention_hc.post_y_norm(
                            *incoming, pre_mix=pre_mix)
                    if getattr(self, "ffn_fused_mhc", None) is not None or getattr(self, "dp_ep", False):
                        sinkhorn_anchors = (
                            (attn_prequant_v, attn_prequant_s)
                            if attn_prequant_v is not None and attn_prequant_s is not None
                            else ()
                        )
                        pending_attn_hc = self.attention_hc.start_sinkhorn(
                            residual, normalized, anchors=sinkhorn_anchors
                        )
                    post = comb = attn_mix = None
                else:
                    attn_mix = torch.empty_like(pre_mix)
                    residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
            else:
                (residual, post, comb, normalized), attn_mix = boundary
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    if use_gather:
                        engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                    else:
                        engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False, anchors=(normalized,)
                )
            attn_kwargs = {}
            if attn_prequant_v is not None and attn_prequant_s is not None:
                hidden = normalized.shape[1]
                qkv_srows = attn_prequant_s.view(1, normalized.shape[0], hidden // 32)
                qkv_smma = pack_mxfp8_scale_mma(attn_prequant_s, hidden)
                attn_kwargs["qkv_encoded_bases"] = (
                    attn_prequant_v.view(torch.float8_e4m3fn),
                    qkv_srows,
                    qkv_smma,
                )
            attended, records, selection = self.attention(normalized, metadata, selection,
                indices=indices, window_cache=window_cache, **attn_kwargs)
            att_reduce_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, attended)
                engram_state["chunks"].append(engram_chunk)
                att_reduce_deps = (engram_chunk,)
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
        else:
            image_mask = None
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if pipelined_ffn:
            if self.pipelined_attn is None:
                if not self.pipelined_attn_hc:
                    res_a, res_b = residual[:h], residual[h:]
                    post_a, post_b = post[:h], post[h:]
                    comb_a, comb_b = comb[:h], comb[h:]
                    attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
                att_a = self.att_reduce_0(attended[:h], dependencies=att_reduce_deps)
                out_b = attended[h:]
            p_att_b = self.cr_att_1.start(out_b, dependencies=(att_a,), anchors=(att_a,))
            if steering is not None:
                att_a = steer_attention(att_a, steering, token_scale[:h])
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, norm_a = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
            valid = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            mask_a = None if image_mask is None else image_mask[:h]
            logits_a = self.router_projection(norm_a)
            route_a_kwargs = {"num_valid_tokens": valid.clamp(0, h).to(torch.int32)} if valid is not None else {}
            route_a = self.router(logits_a, image_mask=mask_a, **route_a_kwargs)
            ids_a, weights_a = self._ep_local_routes(route_a.ids, route_a.weights)
            routed_a = self.experts(norm_a, ids_a, weights_a,
                router_logits=None if getattr(self, "ep_local_only", False) else logits_a,
                selected_logits=None if getattr(self, "ep_local_only", False) else route_a.selected_logits,
                image_mask=mask_a)
            if steering is None and getattr(self.shared, "supports_residual", False):
                partial_a = self.shared(norm_a, residual=routed_a)
            else:
                shared_a = self.shared(norm_a)
                if steering is not None:
                    shared_a = steer_shared_expert(shared_a, steering, token_scale[:h])
                partial_a = routed_a + shared_a
            att_b = self.cr_att_1.finish(p_att_b, partial_a)

            p_mlp_a = self.cr_mlp_0.start(partial_a, dependencies=(att_b,), anchors=(att_b,))
            if steering is not None:
                att_b = steer_attention(att_b, steering, token_scale[h:])
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, norm_b = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
            mask_b = None if image_mask is None else image_mask[h:]
            logits_b = self.router_projection(norm_b)
            route_b_kwargs = {"num_valid_tokens": (valid - h).clamp(0, h).to(torch.int32)} if valid is not None else {}
            route_b = self.router(logits_b, image_mask=mask_b, **route_b_kwargs)
            ids_b, weights_b = self._ep_local_routes(route_b.ids, route_b.weights)
            routed_b = self.experts(norm_b, ids_b, weights_b,
                router_logits=None if getattr(self, "ep_local_only", False) else logits_b,
                selected_logits=None if getattr(self, "ep_local_only", False) else route_b.selected_logits,
                image_mask=mask_b)
            if steering is None and getattr(self.shared, "supports_residual", False):
                partial_b = self.shared(norm_b, residual=routed_b)
            else:
                shared_b = self.shared(norm_b)
                if steering is not None:
                    shared_b = steer_shared_expert(shared_b, steering, token_scale[h:])
                partial_b = routed_b + shared_b
            mlp_a = self.cr_mlp_0.finish(p_mlp_a, partial_b)

            mlp1_anchors = (mlp_a,) if (self.defer_mlp_b or self.post is not None) else (res_a,)
            p_mlp_b = self.cr_mlp_1.start(partial_b, dependencies=(mlp_a,), anchors=mlp1_anchors)
            if self.defer_mlp_b:
                incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
                next_mix = (next_mix_a, next_mix_b)
            elif self.post is not None:
                out_a = self.post(mlp_a, res_a, post_a, comb_a)
                finish_dep = out_a
                if engram_project is not None:
                    consumer_engram, engram_state = engram_project
                    projected = consumer_engram.project_gathered(engram_state["chunks"])
                    engram_state["projected"] = projected
                    finish_dep = projected
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, finish_dep)
                out_b = self.post(mlp_b, res_b, post_b, comb_b)
                incoming = (torch.cat((out_a, out_b), dim=0),)
            else:
                res_full = torch.cat((res_a, res_b), dim=0)
                post_full = torch.cat((post_a, post_b), dim=0)
                comb_full = torch.cat((comb_a, comb_b), dim=0)
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, res_full)
                mlp_full = torch.cat((mlp_a, mlp_b), dim=0)
                incoming = (mlp_full, res_full, post_full, comb_full)
            return incoming, next_mix, records, selection

        if getattr(self, "split_mhc", False):
            if getattr(self, "dp_ep", False):
                if self.attention_hc is not None:
                    if pending_attn_hc is None:
                        pending_attn_hc = self.attention_hc.start_sinkhorn(residual, attended)
                    if steering is not None:
                        attended = steer_attention(attended, steering, token_scale)
                    post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
                elif steering is not None:
                    attended = steer_attention(attended, steering, token_scale)
                residual, normalized, _, _ = self.ffn_hc.post_y_norm(
                    attended, residual, post, comb, pre_mix=attn_mix
                )
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, normalized)
                router_logits = self.router_projection(normalized)
                live_local = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
                router_kwargs = {"num_valid_tokens": live_local} if live_local is not None else {}
                route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
                output = self._run_dp_ep_ffn(
                    normalized, route.ids, route.weights,
                    live_local=live_local, steering=steering, token_scale=token_scale,
                    dependencies=(pending_ffn_hc.pre_out,),
                )
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                incoming = (
                    (self.post(output, residual, post, comb),)
                    if self.post is not None
                    else (output, residual, post, comb)
                )
                return incoming, next_mix, records, selection
            if getattr(self, "ffn_fused_mhc", None) is not None:
                if pending_attn_hc is None:
                    pending_attn_hc = self.attention_hc.start_sinkhorn(residual, attended)
                if steering is not None:
                    attended = steer_attention(attended, steering, token_scale)
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
                residual, normalized, prequant_v, prequant_s = self.ffn_fused_mhc(
                    attended, residual, post, comb, pre_mix=attn_mix, dependencies=att_reduce_deps)
                pending_ffn_hc = (
                    self.ffn_hc.start_sinkhorn(residual, normalized)
                    if getattr(self, "defer_mlp_reduce", False) else None
                )
            else:
                pending_attn_hc = self.attention_hc.start_sinkhorn(residual, attended)
                att_deps = (*att_reduce_deps, pending_attn_hc.pre_out)
                attention_output = self.attention_reduce(attended, dependencies=att_deps)
                if steering is not None:
                    attention_output = steer_attention(attention_output, steering, token_scale)
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attention_output)
                residual, normalized, prequant_v, prequant_s = self.ffn_hc.post_y_norm(
                    attention_output, residual, post, comb, pre_mix=attn_mix)
                pending_ffn_hc = None
            pending = None if self.concurrent_shared is None else self.concurrent_shared.start(normalized)
            router_logits = self.router_projection(normalized)
            router_kwargs = ({"num_valid_tokens": metadata.live_counts[:1]}
                             if getattr(self, "has_valid_tokens", False) else {})
            route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
            expert_kwargs = dict(router_kwargs)
            if has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False):
                expert_kwargs["has_draft_ctx"] = True
            route_ids, route_weights = self._ep_local_routes(route.ids, route.weights)
            routed = self.experts(normalized, route_ids, route_weights,
                                  router_logits=None if getattr(self, "ep_local_only", False) else router_logits,
                                  selected_logits=None if getattr(self, "ep_local_only", False) else route.selected_logits,
                                  image_mask=image_mask,
                                  prequant_a_values=prequant_v, prequant_a_scales=prequant_s, **expert_kwargs)
            if pending_ffn_hc is not None:
                shared = (self.shared(normalized) if self.concurrent_shared is None
                          else self.concurrent_shared.finish(pending, routed))
                if steering is not None:
                    shared = steer_shared_expert(shared, steering, token_scale)
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, shared)
                incoming = (routed, shared, residual, post, comb)
            else:
                if (steering is None
                        and self.concurrent_shared is None
                        and not getattr(self.mlp_reduce, "fused_addend", False)
                        and getattr(self.shared, "supports_residual", False)):
                    summed = self.shared(normalized, residual=routed)
                    pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, summed)
                    output = self.mlp_reduce(summed, dependencies=(pending_ffn_hc.pre_out,))
                else:
                    shared = (self.shared(normalized) if self.concurrent_shared is None
                              else self.concurrent_shared.finish(pending, routed))
                    if steering is not None:
                        shared = steer_shared_expert(shared, steering, token_scale)
                    pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, shared, routed)
                    output = (self.mlp_reduce(routed, addend=shared, dependencies=(pending_ffn_hc.pre_out,))
                              if getattr(self.mlp_reduce, "fused_addend", False)
                              else self.mlp_reduce(routed + shared, dependencies=(pending_ffn_hc.pre_out,)))
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                incoming = ((self.post(output, residual, post, comb),) if self.post is not None
                            else (output, residual, post, comb))
            return incoming, next_mix, records, selection

        if getattr(self, "dp_ep", False):
            if steering is not None:
                attended = steer_attention(attended, steering, token_scale)
            next_mix = torch.empty_like(attn_mix)
            residual, post, comb, normalized = self.ffn_hc(attended, residual, post, comb,
                pre_mix=attn_mix, pre_out=next_mix)
            router_logits = self.router_projection(normalized)
            live_local = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            router_kwargs = {"num_valid_tokens": live_local} if live_local is not None else {}
            route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
            output = self._run_dp_ep_ffn(
                normalized, route.ids, route.weights,
                live_local=live_local, steering=steering, token_scale=token_scale,
            )
            incoming = ((self.post(output, residual, post, comb),) if self.post is not None
                        else (output, residual, post, comb))
            return incoming, next_mix, records, selection

        attention_output = (self.attention_reduce(attended, dependencies=att_reduce_deps)
                            if att_reduce_deps else self.attention_reduce(attended))
        if steering is not None:
            attention_output = steer_attention(attention_output, steering, token_scale)
        next_mix = torch.empty_like(attn_mix)
        residual, post, comb, normalized = self.ffn_hc(attention_output, residual, post, comb,
            pre_mix=attn_mix, pre_out=next_mix)
        pending = None if self.concurrent_shared is None else self.concurrent_shared.start(normalized)
        router_logits = self.router_projection(normalized)
        router_kwargs = ({"num_valid_tokens": metadata.live_counts[:1]}
                         if getattr(self, "has_valid_tokens", False) else {})
        route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
        expert_kwargs = dict(router_kwargs)
        if has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False):
            expert_kwargs["has_draft_ctx"] = True
        route_ids, route_weights = self._ep_local_routes(route.ids, route.weights)
        routed = self.experts(normalized, route_ids, route_weights,
                              router_logits=None if getattr(self, "ep_local_only", False) else router_logits,
                              selected_logits=None if getattr(self, "ep_local_only", False) else route.selected_logits,
                              image_mask=image_mask, **expert_kwargs)
        if (steering is None
                and self.concurrent_shared is None
                and not getattr(self.mlp_reduce, "fused_addend", False)
                and getattr(self.shared, "supports_residual", False)):
            output = self.mlp_reduce(self.shared(normalized, residual=routed))
        else:
            shared = (self.shared(normalized) if self.concurrent_shared is None
                      else self.concurrent_shared.finish(pending, routed))
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            output = (self.mlp_reduce(routed, addend=shared)
                      if getattr(self.mlp_reduce, "fused_addend", False) else self.mlp_reduce(routed + shared))
        incoming = ((self.post(output, residual, post, comb),) if self.post is not None
                    else (output, residual, post, comb))
        return incoming, next_mix, records, selection

    def _ep_local_routes(self, route_ids, route_weights):
        if not getattr(self, "ep_local_only", False):
            return route_ids, route_weights
        if getattr(getattr(self, "router", None), "ep_local_fused", False):
            return route_ids, route_weights
        return filter_local_ep_routes(
            route_ids,
            route_weights,
            rank=self.ep_rank_tensor,
            world_size=self.world_size,
            total_experts=self.ep_total_experts,
            layout=self.ep_expert_layout,
        )

    def _run_dp_ep_ffn(
        self,
        normalized,
        route_ids,
        route_weights,
        *,
        live_local=None,
        steering=None,
        token_scale=None,
        dependencies=(),
    ):
        """Run EP-MoE + Shared MLP across 1 strip or sequential strips."""
        num_strips = getattr(self, "ep_num_strips", 1)
        if num_strips <= 1:
            ep_pending = self.ep_a2a.start_dispatch(
                normalized, route_ids, route_weights, live_local=live_local, dependencies=dependencies
            )
            shared = self.shared(normalized)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                ep_pending, dependencies=(shared,)
            )
            ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
            live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
            ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
            return self.ep_a2a.combine(ep_out, addend=shared, live_local=live_local)

        s_tok = self.ep_strip_tokens
        total_tokens = normalized.shape[0]
        outputs = []
        prev_out = None
        for idx in range(num_strips):
            start = idx * s_tok
            end = min(start + s_tok, total_tokens)
            strip_len = end - start
            norm_s = normalized[start:end]
            ids_s = route_ids[start:end]
            weights_s = route_weights[start:end]
            scale_s = None if steering is None else token_scale[start:end]
            if strip_len < s_tok:
                pad_rows = s_tok - strip_len
                norm_s = torch.nn.functional.pad(norm_s, (0, 0, 0, pad_rows))
                ids_s = torch.nn.functional.pad(ids_s, (0, 0, 0, pad_rows), value=-1)
                weights_s = torch.nn.functional.pad(weights_s, (0, 0, 0, pad_rows))
                if scale_s is not None:
                    pad_spec = (0, pad_rows) if scale_s.ndim == 1 else (0, 0, 0, pad_rows)
                    scale_s = torch.nn.functional.pad(scale_s, pad_spec)
                if live_local is None:
                    tail_live = getattr(self, "ep_tail_live", None)
                    if tail_live is None:
                        raise RuntimeError(
                            f"PreparedLayer missing pre-allocated ep_tail_live for tail strip of {strip_len} tokens"
                        )
                    live_s = tail_live
                else:
                    live_s = (live_local - start).clamp(0, strip_len).to(torch.int32)
            else:
                live_s = None if live_local is None else (live_local - start).clamp(0, s_tok).to(torch.int32)
            # dependencies enforces TorchInductor graph ordering and is intentionally unread in eager custom ops.
            deps = tuple(dependencies) if prev_out is None else (prev_out,)
            ep_pending = self.ep_a2a.start_dispatch(
                norm_s, ids_s, weights_s, live_local=live_s, dependencies=deps
            )
            shared_s = self.shared(norm_s)
            if steering is not None:
                shared_s = steer_shared_expert(shared_s, steering, scale_s)
            ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                ep_pending, dependencies=(shared_s,)
            )
            ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
            live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
            ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
            prev_out = self.ep_a2a.combine(ep_out, addend=shared_s, live_local=live_s)
            outputs.append(prev_out[:strip_len] if strip_len < s_tok else prev_out)
        return torch.cat(outputs, dim=0)


class PreparedDecoder:
    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, runtime,
                 vocabulary_runtime, coordinator, session, name, workspace,
                 vision=None, mla_compute_mode="auto", scoring=None, vocabulary_parallel=False, examples=None,
                 suffix_runtime=None, kv_runtime=None, encoder_only=False, row_shard_prefill=False,
                 row_shard_attention=False, lookahead_inputs=None, compact_logits=False,
                 dp_ep: bool = False, ep_runtime=None,
                 ep_dispatch_codec: str = "mxfp8",
                 ep_hetero_recv_tokens: int = 0,
                 ep_local_only: bool = False,
                 ep_expert_layout: str = "interleaved",
                 ep_rank_tensor: torch.Tensor | None = None):
        self.dp_ep = bool(dp_ep and ep_runtime is not None and weights.shard.world_size > 1)
        self.ep_local_only = bool(ep_local_only and not self.dp_ep and weights.shard.world_size > 1)
        if self.ep_local_only and ep_rank_tensor is None:
            ep_rank_tensor = persistent_copy(
                torch.tensor([weights.shard.rank], dtype=torch.int32, device=scratch.residual.device)
            )
            record_numeric_tensor(ep_rank_tensor)
        if self.dp_ep:
            row_shard_prefill = False
            row_shard_attention = False
            vocabulary_parallel = False
            vocabulary_runtime = None
        elif self.ep_local_only:
            row_shard_prefill = False
            row_shard_attention = False
        if scratch.local_logits.dtype != torch.float32 or scratch.logits.dtype != torch.float32:
            raise ValueError("DeepSeek target vocabulary logits require FP32 storage")
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        self._offload_runtime = None
        if weights.layers and getattr(
            getattr(getattr(weights.layers[0], "experts", None), "experts", None),
            "_is_offloaded_layer_scales",
            False,
        ):
            from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

            self._offload_runtime = TieredMoeRuntime.from_weights(weights)
        self.mode = mode
        self.encoder_only = bool(encoder_only)
        self._compact_logits_requested = bool(compact_logits)
        self.compact_logits = False
        self.vision = vision if mode == "prefill" and metadata.starts.numel() == 1 else None
        self.table_requests = PreparedTableRequests(
            tables, metadata, pool, session=session, name=name + ".table_requests",
            lookahead_inputs=lookahead_inputs if mode == "prefill" else None,
        )
        decoder_start = weights.config.decoder_start
        if self.encoder_only:
            if mode != "prefill" or decoder_start is None or scoring is not None:
                raise ValueError("encoder-only prefill requires a non-scored prefill with a decoder boundary")
            if (any(layer.engram is not None for layer in weights.layers[decoder_start:])
                    or any(source.layer > decoder_start for source in weights.config.sources)):
                raise ValueError("encoder-only prefill requires Engram and compressed KV sources before its boundary")
        self.packing = None
        if (not self.encoder_only and mode == "prefill" and metadata.starts.numel() > 1
                and metadata.max_query_tokens > 128
                and decoder_start is not None and scoring is None):
            raise ValueError(
                "packed multi-request prefill requires max_query_tokens <= 128 until per-request suffix replay is implemented"
            )
        if (not self.encoder_only and mode == "prefill" and metadata.starts.numel() == 1
                and metadata.positions.numel() > 128
                and decoder_start is not None and scoring is None):
            if (any(layer.engram is not None for layer in weights.layers[decoder_start:])
                    or any(source.layer > decoder_start for source in weights.config.sources)):
                raise ValueError("decoder suffix replay requires Engram and compressed KV sources before its boundary")
            self.packing = PreparedDecoderSuffix(metadata)
        self.output_metadata = metadata if self.packing is None else self.packing.metadata
        output_world = 1 if self.dp_ep else weights.shard.world_size
        suffix_include_engram = not self.ep_local_only
        if self.packing is None:
            self.output_scratch = scratch
        elif examples is None:
            self.output_scratch = Scratch.allocate(
                128, scratch.hidden.shape[0], output_world, scratch.embedding.device,
                include_engram=suffix_include_engram)
        else:
            output_key = ("decoder.output_scratch", scratch.hidden.shape[0],
                          output_world, scratch.embedding.device, suffix_include_engram)
            if output_key not in examples:
                examples[output_key] = Scratch.allocate(
                    128, scratch.hidden.shape[0], output_world, scratch.embedding.device,
                    include_engram=suffix_include_engram)
            self.output_scratch = examples[output_key]
        if suffix_runtime is not None and not _runtime_accepts(suffix_runtime, self.output_scratch.attention.output):
            suffix_runtime = None
        self.dfly2_indices = (not self.encoder_only and weights.draft is not None
                              and isinstance(weights.config.draft, DFly2Config))
        if self.dfly2_indices:
            self.aux_layers = ()
            self.index_capture_layers = weights.config.draft.target_index_layers
            if self.packing is not None and any(layer <= decoder_start for layer in self.index_capture_layers):
                raise ValueError("bounded decoder index capture requires DFly2 layers after its global-KV boundary")
            self.auxiliary_shape = (self.output_metadata.token_ids.numel(), len(self.index_capture_layers),
                                    weights.config.draft.index_topk)
            self.auxiliary_dtype = torch.int32
            self.auxiliary = torch.zeros(self.auxiliary_shape, dtype=torch.int32, device=metadata.positions.device)
        else:
            self.index_capture_layers = ()
            self.aux_layers = () if (self.encoder_only or weights.draft is None) else weights.config.draft.target_layers
            if self.packing is not None and any(layer <= decoder_start for layer in self.aux_layers):
                raise ValueError("bounded decoder feedback requires draft target layers after its global-KV boundary")
            self.auxiliary_shape = (0, 0) if self.encoder_only else (self.output_metadata.token_ids.numel(), len(self.aux_layers) * 5120)
            self.auxiliary_dtype = torch.bfloat16
            self.auxiliary = None if self.encoder_only else torch.zeros(self.auxiliary_shape, dtype=torch.bfloat16, device=metadata.positions.device)
        self.safe_tokens = torch.zeros_like(metadata.token_ids) if self.vision is not None else metadata.token_ids
        self.embedding = PreparedEmbedding(weights.embedding, self.safe_tokens, scratch.embedding,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        self.rotary = Rotary(weights.config, scratch.embedding.device)
        self.window_commit = None
        if mode == "verify":
            verify_staging = declaration_tensor(
                examples,
                "verify.window_staging",
                (len(weights.layers), metadata.state_rows.numel(), (128 + metadata.max_query_tokens) * 528),
                torch.uint8,
                metadata.state_rows.device,
            )
            self.window_commit = PreparedRingCommit(pool.reserved_backing,
                [pool.layout.region(f"layer{index}.window").offset for index in range(len(weights.layers))],
                metadata.state_rows, metadata.starts,
                token_capacity=metadata.max_query_tokens,
                window_tokens=128, record_bytes=528, staging=verify_staging)
        ratios = weights.config.text["compress_ratios"][:len(weights.layers)]
        prefix_ratios = ratios if (self.packing is None and not self.encoder_only) else ratios[:decoder_start + 1]
        self.window_metadata = AttentionIndices(metadata, mode=mode,
            tokens=metadata.positions.numel(),
            page_size=128 if mode == "decode" else 128 + metadata.max_query_tokens, width=128,
            ratios=set(prefix_ratios) - {0})
        self.suffix_window_metadata = None
        if self.packing is not None:
            self.suffix_window_metadata = AttentionIndices(self.output_metadata, mode=mode,
                tokens=self.output_metadata.positions.numel(),
                page_size=128 + self.output_metadata.max_query_tokens, width=128,
                replay_start=self.packing.replay_start, ratios=set(ratios[decoder_start:]) - {0})

        def _layer_runtime(index):
            if self.packing is not None and index >= decoder_start and suffix_runtime is not None:
                return suffix_runtime
            return runtime

        def _layer_tokens(index):
            if self.packing is not None and index >= decoder_start:
                return self.output_scratch.attention.output.shape[0]
            return scratch.attention.output.shape[0]

        can_overlap = isinstance(workspace, ScratchArena) and workspace.overlap and mode == "prefill"
        encoder_tokens = scratch.attention.output.shape[0]
        world = weights.shard.world_size
        roce_overlap = _is_roce_overlap_runtime(runtime)
        self.row_shard_dma = (
            bool(row_shard_prefill)
            and mode == "prefill"
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and can_overlap
            and (_is_dma_runtime(runtime) or roce_overlap)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 1024
            and (not roce_overlap or encoder_tokens >= _min_roce_overlap_tokens(scratch.residual.device))
            and encoder_tokens % (2 * world) == 0
            and (encoder_tokens // (2 * world)) % 128 == 0
            and (
                not roce_overlap
                or all(
                    layer.engram is None or "projection_full" in layer.engram
                    for layer in weights.layers[:decoder_start]
                )
            )
            and PreparedReduceScatter.fits(
                runtime, scratch.attention.output[:encoder_tokens // 2],
                scratch.attention_output[:encoder_tokens // (2 * world)])
            and PreparedGatherShards.fits(
                runtime, scratch.attention_hc.normalized[:encoder_tokens // (2 * world)],
                scratch.attention_hc.normalized[:encoder_tokens // 2])
        )
        layer_pipelined = [
            can_overlap
            and self._offload_runtime is None
            and (
                _is_dma_runtime(_layer_runtime(i))
                or (self.row_shard_dma and i < decoder_start and _is_roce_overlap_runtime(_layer_runtime(i)))
            )
            and _layer_tokens(i) >= 1024
            and _layer_tokens(i) % 2 == 0
            for i in range(len(weights.layers))
        ]
        self.half_tokens = encoder_tokens // 2
        roce_shard_tokens = encoder_tokens // world if world > 1 else 0
        self.row_shard_roce = (
            bool(row_shard_prefill)
            and mode == "prefill"
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and not self.row_shard_dma
            and runtime is not None
            and not _is_dma_runtime(runtime)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 512
            and encoder_tokens % world == 0
            and roce_shard_tokens % 128 == 0
            and all(
                layer.engram is None or "projection_full" in layer.engram
                for layer in weights.layers[:decoder_start]
            )
            and PreparedReduceScatter.fits(
                runtime, scratch.attention.output,
                scratch.attention_output[:roce_shard_tokens])
            and PreparedGatherShards.fits(
                runtime, scratch.attention_hc.normalized[:roce_shard_tokens],
                scratch.attention_hc.normalized)
            and PreparedChunkedGatherShards.fits(
                runtime, scratch.residual[:roce_shard_tokens],
                scratch.residual)
        )
        if self.row_shard_dma:
            self.shard_tokens = self.half_tokens // world
        elif self.row_shard_roce:
            self.shard_tokens = roce_shard_tokens
        else:
            self.shard_tokens = 0
        rep_attn = getattr(weights, "replicated_attention", None)
        mla_wo_kv_fits = True
        if self.row_shard_dma and any("compressor" in layer.attention and ratios[i] == 2
                                      for i, layer in enumerate(weights.layers[:decoder_start])):
            dev = scratch.residual.device
            mla_wo_kv_in = declaration_tensor(examples, "row_shard.kv_pack_in.2560",
                                              (self.shard_tokens, 2560), torch.bfloat16, dev)
            mla_wo_kv_out = declaration_tensor(examples, "row_shard.kv_pack_out_a.2560",
                                               (self.half_tokens, 2560), torch.bfloat16, dev)
            mla_wo_kv_fits = PreparedGatherShards.fits(runtime, mla_wo_kv_in, mla_wo_kv_out)
        self.row_shard_attention = (
            bool(row_shard_attention)
            and self.row_shard_dma
            and rep_attn is not None
            and all(i in rep_attn for i in range(decoder_start))
            and PreparedGatherShards.fits(
                runtime,
                scratch.attention.window_values[:self.shard_tokens],
                scratch.attention.window_values[:self.half_tokens],
            )
            and mla_wo_kv_fits
        )
        self.row_shard_roce_attn = False
        roce_attn_scratch = None
        roce_window_target = None
        if self.row_shard_roce and bool(row_shard_attention):
            dev = scratch.residual.device
            roce_window_local = declaration_tensor(
                examples, "row_shard_roce.window_local", (roce_shard_tokens, 512), torch.bfloat16, dev)
            roce_window_target = declaration_tensor(
                examples, "row_shard_roce.window_full", (encoder_tokens, 512), torch.bfloat16, dev)
            has_rep_attn = (
                rep_attn is not None
                and all(i in rep_attn for i in range(decoder_start))
            ) or all(
                {"q_b_full", "output_full", "sink_full"} <= set(layer.attention)
                for layer in weights.layers[:decoder_start]
            )
            if has_rep_attn and PreparedGatherShards.fits(runtime, roce_window_local, roce_window_target):
                self.row_shard_roce_attn = True
                roce_attn_scratch = AttentionScratch.allocate(
                    encoder_tokens, world, dev, shard_rows=roce_shard_tokens, examples=examples)
        kv_layer_runtime = (
            kv_runtime
            if (self.row_shard_attention
                and kv_runtime is not None
                and getattr(kv_runtime, "world_size", 0) == world
                and 0 < self.shard_tokens <= getattr(kv_runtime, "max_batch_size", 0)
                and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512)
            else None
        )
        self.shard_rows = self.shard_offset = None
        if self.row_shard_dma:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = r * self.shard_tokens
            self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_rows_b = persistent_copy(torch.arange(self.half_tokens + s0, self.half_tokens + s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            self.shard_offset_b = persistent_copy(torch.tensor([self.half_tokens + s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b)
        elif self.row_shard_roce:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = r * self.shard_tokens
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows, self.shard_offset)
        else:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            shared_shard_rows = None
        self.layers, carry, prev_defer_mlp_b = [], False, False
        self.engram_overlaps = {}
        self.ffn_engram_overlaps = {}
        self.engram_consumers = {}
        self.engram_projects = {}
        active_layers = weights.layers[:decoder_start] if self.encoder_only else weights.layers
        layer_examples = {} if (self.dp_ep and examples is None) else examples
        for index, layer in enumerate(active_layers):
            boundary = replay_start = None
            layer_scratch, layer_metadata = scratch, metadata
            layer_runtime = _layer_runtime(index)
            if self.packing is not None and index >= decoder_start:
                layer_scratch, layer_metadata = self.output_scratch, self.output_metadata
                replay_start = self.packing.replay_start
                if index == decoder_start:
                    boundary = PreparedDecoderBoundary(index, layer, scratch, layer_scratch, self.packing,
                        pool, self.rotary, carry=carry, session=session, name=f"{name}.layer{index}", workspace=workspace,
                        window_metadata=self.suffix_window_metadata,
                        source_indices=self.window_metadata,
                        row_shard_dma=self.row_shard_dma, row_shard_roce=self.row_shard_roce,
                        shard=weights.shard, runtime=runtime, coordinator=coordinator, examples=examples)
                    layer = replace(layer, attention={key: value for key, value in layer.attention.items()
                                                      if key not in ("compressor", "index_k", "index_norm")})
            defer = (index + 1 < len(weights.layers) and weights.layers[index + 1].engram is None
                     and index + 1 not in self.aux_layers)
            pipelined_ffn = layer_pipelined[index]
            layer_row_shard_dma = self.row_shard_dma and index < decoder_start and pipelined_ffn
            layer_row_shard_roce = self.row_shard_roce and index < decoder_start
            layer_row_shard_roce_attn = layer_row_shard_roce and self.row_shard_roce_attn
            pipelined_attn = None
            if pipelined_ffn and boundary is None:
                if "compressor" not in layer.attention and "index_q" not in layer.attention:
                    pipelined_attn = "full"
                else:
                    pipelined_attn = "mla_wo"
            pipelined_attn_hc = prev_defer_mlp_b
            next_has_boundary = (self.packing is not None or self.encoder_only) and index + 1 == decoder_start
            next_engram_defer = False
            if (layer_row_shard_dma and not defer and index + 1 < len(active_layers)
                    and weights.layers[index + 1].engram is not None
                    and index + 1 not in self.aux_layers
                    and layer_pipelined[index + 1] and not next_has_boundary
                    and _is_dma_runtime(_layer_runtime(index + 1)) and world > 1):
                next_idx = index + 1
                next_rt = _layer_runtime(next_idx)
                local_eng_cols = 6144 // world
                max_eng_rows = getattr(next_rt, "shard_capacity", 0) // (local_eng_cols * 2)
                max_bytes = getattr(next_rt, "max_bytes", 0)
                max_a2a_rows = (
                    min(max_eng_rows, max_bytes // (world * local_eng_cols * 2))
                    if PreparedAllToAll is not None and max_bytes > 0
                    else 0
                )
                if next_idx == 1:
                    target_count = 1
                else:
                    prev_eng = max((i for i in range(next_idx) if weights.layers[i].engram is not None), default=-1)
                    target_count = sum(
                        1 for t in range(max(2, prev_eng + 1), next_idx - 1)
                        if getattr(self.layers[t], "row_shard_dma", False)
                        and getattr(self.layers[t], "ffn_compute_plans", ())
                        and t not in self.ffn_engram_overlaps
                        and t not in self.engram_overlaps
                    )
                min_eng_chunks = 2 if next_idx == 1 else 4
                if max_a2a_rows >= 1:
                    total_a2a_rows = encoder_tokens // world
                    needed_chunks = max(min_eng_chunks, (total_a2a_rows + max_a2a_rows - 1) // max_a2a_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
                elif max_eng_rows >= 1:
                    needed_chunks = max(min_eng_chunks, (encoder_tokens + max_eng_rows - 1) // max_eng_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
            defer_mlp_b = (pipelined_ffn and (defer or next_engram_defer)
                           and index + 1 < len(active_layers)
                           and layer_pipelined[index + 1] and not next_has_boundary)
            overlap_engram = (
                can_overlap
                and (
                    _is_dma_runtime(layer_runtime)
                    or ((layer_row_shard_dma or layer_row_shard_roce) and row_shard_surfaces(layer_runtime))
                )
                and layer.engram is not None and weights.shard.world_size > 1
                and (index >= 1 if (layer_row_shard_dma or layer_row_shard_roce) else index >= 8)
                and ((self.packing is None and not self.encoder_only) or index < decoder_start)
            )
            engram_min_chunks = (2 if index == 1 else 4) if (overlap_engram and layer_row_shard_dma) else 1
            layer_kv_factor = 1
            if pipelined_attn == "mla_wo" and "compressor" in layer.attention:
                layer_kv_factor = 5 if ratios[index] == 2 else 2
            layer_kv_runtime = (
                kv_layer_runtime
                if (kv_layer_runtime is not None
                    and self.row_shard_attention and layer_row_shard_dma
                    and pipelined_attn in ("full", "mla_wo") and pipelined_attn_hc
                    and self.shard_tokens * layer_kv_factor <= getattr(kv_layer_runtime, "max_batch_size", 0))
                else None
            )
            incoming_post = (
                self.layers[index - 1].post
                if (pipelined_attn_hc and not carry and layer_row_shard_dma and layer.engram is not None)
                else None
            )
            prepared_layer = PreparedLayer(index, layer, tables, layer_scratch, layer_metadata, pool, self.rotary,
                shard=weights.shard, mode=mode, runtime=layer_runtime,
                coordinator=coordinator, session=session, name=f"{name}.layer{index}", workspace=workspace,
                carry=carry, defer_post=defer, boundary=boundary, replay_start=replay_start,
                window_staging=None if self.window_commit is None else self.window_commit.staging[index],
                mla_compute_mode=mla_compute_mode,
                window_metadata=(self.window_metadata if layer_metadata is metadata else self.suffix_window_metadata),
                examples=layer_examples, pipelined_ffn=pipelined_ffn, pipelined_attn_hc=pipelined_attn_hc,
                defer_mlp_b=defer_mlp_b, defer_engram_reduce=overlap_engram, pipelined_attn=pipelined_attn,
                row_shard_dma=layer_row_shard_dma, row_shard_roce=layer_row_shard_roce,
                row_shard_attn=layer_row_shard_roce_attn,
                shard_rows=shared_shard_rows if (layer_row_shard_dma or layer_row_shard_roce) else None,
                replicated_attention=(
                    rep_attn.get(index)
                    if rep_attn is not None and (
                        (self.row_shard_attention and layer_row_shard_dma and pipelined_attn in ("full", "mla_wo"))
                        or layer_row_shard_roce_attn
                    )
                    else None
                ),
                kv_runtime=layer_kv_runtime,
                engram_min_gather_chunks=engram_min_chunks,
                incoming_post=incoming_post,
                shard_attention_scratch=roce_attn_scratch if layer_row_shard_roce_attn else None,
                window_target=roce_window_target if layer_row_shard_roce_attn else None,
                steering=None if getattr(weights, "steering", None) is None else weights.steering.layers.get(index),
                dp_ep=self.dp_ep, ep_runtime=ep_runtime,
                ep_dispatch_codec=ep_dispatch_codec,
                ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                ep_local_only=self.ep_local_only,
                ep_expert_layout=ep_expert_layout,
                ep_rank_tensor=ep_rank_tensor)
            if pipelined_attn_hc:
                prev_reduce = self.layers[index - 1].cr_mlp_1.reduce
                prev_plan = prev_reduce.plan
                prev_reserve_sms = collectives._collective_reserve_sms(getattr(prev_reduce, "runtime", None))
                if (prepared_layer.engram is not None
                        and getattr(prepared_layer.engram, "mix_plan", None) is not None):
                    workspace.register_parallel(prev_plan, prepared_layer.engram.mix_plan,
                                                reserve_sms=prev_reserve_sms)
                if getattr(prepared_layer.attention_hc, "plan", None) is not None:
                    workspace.register_parallel(prev_plan, prepared_layer.attention_hc.plan,
                                                reserve_sms=prev_reserve_sms)
                if pipelined_attn == "full" or getattr(prepared_layer, "row_shard_attention", False):
                    for plan in prepared_layer.attention.plans():
                        workspace.register_parallel(prev_plan, plan, reserve_sms=prev_reserve_sms)
                if getattr(prepared_layer, "p2p_kv_gather", False):
                    workspace.register_parallel(prev_plan, prepared_layer.kv_gather_0.plan,
                                                reserve_sms=prev_reserve_sms)
                    for plan in getattr(prepared_layer, "shard_prep_plans", ()):
                        workspace.register_parallel(prev_plan, plan, reserve_sms=prev_reserve_sms)
            if overlap_engram and prepared_layer.engram is not None:
                engram = prepared_layer.engram
                if engram.use_all_gather:
                    parts = engram.gather_parts
                    bounds = engram.gather_bounds
                    cr_engram_cls = (
                        ConcurrentGatherShards
                        if parts and isinstance(parts[0], PreparedGatherShards)
                        else (
                            ConcurrentAllToAll
                            if getattr(engram, "use_all_to_all", False) and ConcurrentAllToAll is not None
                            else ConcurrentAllGather
                        )
                    )
                    placed = False
                    if layer_row_shard_dma or layer_row_shard_roce:
                        prev_engram_idx = max(
                            (i for i in range(index) if weights.layers[i].engram is not None),
                            default=-1,
                        )
                        if layer_row_shard_dma:
                            start_target = 0 if index == 1 else max(2, prev_engram_idx + 1)
                            stop_target = index if index == 1 else index - 1
                            target_attr = "row_shard_dma"
                        else:
                            start_target = max(0, prev_engram_idx + 1)
                            stop_target = index
                            target_attr = "row_shard_roce"
                        ffn_targets = [
                            t for t in range(start_target, stop_target)
                            if getattr(self.layers[t], target_attr, False)
                            and getattr(self.layers[t], "ffn_compute_plans", ())
                            and t not in self.ffn_engram_overlaps
                            and t not in self.engram_overlaps
                        ]
                        if len(parts) <= len(ffn_targets):
                            chosen_slots = [(t,) for t in ffn_targets[-len(parts):]]
                        elif len(parts) <= 2 * len(ffn_targets):
                            needed_layers = (len(parts) + 1) // 2
                            chosen_layers = ffn_targets[-needed_layers:]
                            flat_slots = [t for t in chosen_layers for _ in range(2)][:len(parts)]
                            chosen_slots = [(t,) for t in flat_slots]
                        else:
                            chosen_slots = None
                        if chosen_slots is not None:
                            for ordinal, ((target,), part, bound) in enumerate(
                                zip(chosen_slots, parts, bounds, strict=True)
                            ):
                                cr_part = _make_concurrent(
                                    cr_engram_cls, part, workspace=workspace, session=session,
                                    parallel_plans=self.layers[target].ffn_compute_plans,
                                    copy_input=False,
                                ).functional(session=session)
                                self.ffn_engram_overlaps.setdefault(target, []).append(
                                    (index, engram if ordinal == 0 else None, cr_part, bound, True)
                                )
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    else:
                        mla_wo_targets = [
                            t for t in range(2, index)
                            if self.layers[t].pipelined_attn == "mla_wo"
                            and not getattr(self.layers[t], "row_shard_attention", False)
                            and t not in self.engram_overlaps
                        ]
                        non_pipe_targets = [t for t in range(2, index)
                                            if self.layers[t].pipelined_attn is None and t not in self.engram_overlaps]
                        candidates = mla_wo_targets if len(mla_wo_targets) >= len(parts) else non_pipe_targets
                        if len(candidates) >= len(parts):
                            chosen = candidates[-len(parts):]
                            for ordinal, (target, part, bound) in enumerate(zip(chosen, parts, bounds, strict=True)):
                                cr_part = _make_concurrent(
                                    cr_engram_cls, part, workspace=workspace, session=session,
                                    parallel_plans=self.layers[target].attention.plans(),
                                    copy_input=False,
                                ).functional(session=session)
                                self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, True)
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    if placed:
                        prev_layer = self.layers[index - 1]
                        if prev_layer.pipelined_ffn and prev_layer.post is not None:
                            self.engram_projects[index - 1] = (index, engram)
                            prev_reduce = prev_layer.cr_mlp_1.reduce
                            prev_reserve_sms = collectives._collective_reserve_sms(
                                getattr(prev_reduce, "runtime", None)
                            )
                            workspace.register_parallel(prev_reduce.plan, engram.projection.plan,
                                                        reserve_sms=prev_reserve_sms)
                            if getattr(engram.projection, "quantizer_plan", None) is not None:
                                workspace.register_parallel(prev_reduce.plan,
                                                            engram.projection.quantizer_plan,
                                                            reserve_sms=prev_reserve_sms)
                    else:
                        for part in parts:
                            part.functional(session=session)
                elif engram.reduce is not None:
                    parts = engram.reduce.parts
                    bounds = engram.reduce.bounds
                    start_layer = index - 1 - len(parts)
                    if (start_layer >= 2
                            and all(self.layers[target].pipelined_attn is None and target not in self.engram_overlaps
                                    for target in range(start_layer, index - 1))):
                        for ordinal, (part, bound) in enumerate(zip(parts, bounds, strict=True)):
                            target = start_layer + ordinal
                            cr_part = ConcurrentAllReduce(part, workspace=workspace, session=session,
                                parallel_plans=self.layers[target].attention.plans()).functional(session=session)
                            self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, False)
                        engram.reduce.functional(session=session)
                        self.engram_consumers[index] = (len(parts), False)
                    else:
                        engram.reduce.functional(session=session)
            self.layers.append(prepared_layer)
            carry = defer
            prev_defer_mlp_b = defer_mlp_b
        _link_fused_mhc_layers(self.layers)
        self.encoder_boundary = None
        if self.encoder_only:
            self.encoder_boundary = PreparedDecoderBoundary(
                decoder_start, weights.layers[decoder_start], scratch, None, None,
                pool, self.rotary, carry=carry, session=session,
                name=f"{name}.layer{decoder_start}", workspace=workspace,
                window_metadata=None, source_indices=self.window_metadata,
                row_shard_dma=self.row_shard_dma, row_shard_roce=self.row_shard_roce,
                shard=weights.shard, runtime=runtime, coordinator=coordinator, examples=examples,
            )
            self.scoring = self.head = self.head_hidden = self.local_logits = None
            self.compact_head = False
        else:
            self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
                vocabulary=129280, session=session, coordinator=coordinator, name=name + ".prompt",
                logits_dtype=torch.float32)
            self._prepare_head(vocabulary_parallel=vocabulary_parallel, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, name=name, workspace=workspace)
        self.window_metadata.functional()
        if self.suffix_window_metadata is not None:
            self.suffix_window_metadata.functional()
            self.packing.functional()
        self.staging_shape = None if self.window_commit is None else tuple(self.window_commit.staging.shape)
        if self.window_commit is not None:
            self.window_commit.functional()
        register_finalizer(session, self.release_outputs)

    def _prepare_head(self, *, vocabulary_parallel, vocabulary_runtime, coordinator, session, name, workspace=None):
        scratch, weights = self.scratch, self.weights
        self.compact_head = scratch.hidden.shape[0] > self.output_metadata.token_ids.numel()
        head_rows = self.output_metadata.token_ids.numel() if self.compact_head else scratch.hidden.shape[0]
        self.head_hidden = scratch.hidden[:head_rows]
        self.compact_logits = bool(
            getattr(self, "_compact_logits_requested", False) and vocabulary_parallel and self.compact_head
        )
        if self.compact_logits:
            local_slice = scratch.local_logits[:head_rows]
            self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, local_slice,
                local_slice, runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                name=name + ".head", row_indices=None, gather=False, workspace=workspace)
            self.local_logits = local_slice
            self.head.functional(session=session, dynamic_indices=False)
            return
        head_output = scratch.logits
        if vocabulary_parallel and self.compact_head:
            # Declare expanded local logits independently of the physical projection rows.
            head_output = scratch.logits.view(-1)[:scratch.local_logits.numel()].view_as(scratch.local_logits)
        dp_ep = getattr(self, "dp_ep", False)
        self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, scratch.local_logits[:head_rows],
            head_output, runtime=None if dp_ep else vocabulary_runtime, coordinator=coordinator,
            session=session, name=name + ".head",
            row_indices=self.output_metadata.sample_indices if self.compact_head else None,
            gather=not vocabulary_parallel and not dp_ep,
            workspace=workspace)

        self.local_logits = self.head.output if vocabulary_parallel else scratch.local_logits
        self.head.functional(session=session, dynamic_indices=True)

    def release_outputs(self):
        self.scratch = self.metadata = self.output_scratch = self.output_metadata = None
        self.auxiliary = self.safe_tokens = self.head_hidden = self.local_logits = None

    @property
    def accepts_draft_ctx(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(rt is not None and getattr(rt, "uses_draft_ctx", False))

    @property
    def accepts_draft_surv(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(getattr(rt, "config", None), "predictor_mode", None) == "learned"
        )

    @property
    def supports_early_embed_prefetch(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        emb_weight = getattr(getattr(self, "weights", None), "embedding", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(rt, "supports_early_embed_prefetch", False)
            and emb_weight is not None
        )

    def prefetch_early_from_draft(
        self,
        token_ids: torch.Tensor,
        draft_ctx: torch.Tensor,
        *,
        spec_width: int,
        draft_surv: torch.Tensor | None = None,
    ) -> bool:
        if not self.supports_early_embed_prefetch:
            return False
        kw = {"draft_ctx": draft_ctx, "spec_width": spec_width}
        if draft_surv is not None:
            kw["draft_surv"] = draft_surv
        return bool(
            self._offload_runtime.prefetch_early_from_tokens(
                token_ids,
                self.weights.embedding,
                **kw,
            )
        )

    def __call__(
        self,
        metadata,
        *,
        draft_ctx: torch.Tensor | None = None,
        draft_surv: torch.Tensor | None = None,
        skip_embed_prefetch: bool = False,
    ):
        source_metadata = metadata
        if getattr(self.weights, "steering", None) is not None and getattr(metadata, "steering_scale", None) is None:
            raise ValueError("steering-enabled decoder requires per-token scale metadata")
        raw_history = self.table_requests(metadata)
        tokens = (metadata.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
                  if self.vision is not None else metadata.token_ids)
        embedding = self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(metadata, embedding)
        offload_runtime = getattr(self, "_offload_runtime", None)
        if offload_runtime is not None and self.mode in ("decode", "verify"):
            offload_runtime.prepare_step_context(
                embedding,
                metadata.live_counts[:1],
                draft_ctx=draft_ctx,
                draft_surv=draft_surv,
                skip_embed_prefetch=skip_embed_prefetch,
            )
        has_draft_ctx = draft_ctx is not None
        if getattr(self, "row_shard_dma", False):
            s_tok = self.shard_tokens
            res_a = torch.index_select(embedding, 0, self.shard_rows_a)[:, None, :].expand(-1, 4, -1).contiguous()
            res_b = torch.index_select(embedding, 0, self.shard_rows_b)[:, None, :].expand(-1, 4, -1).contiguous()
            incoming = (res_a, res_b)
            pre_mix_a = torch.zeros((s_tok, 4), dtype=torch.float32, device=embedding.device)
            pre_mix_a[:, 0].fill_(1)
            pre_mix_b = torch.zeros((s_tok, 4), dtype=torch.float32, device=embedding.device)
            pre_mix_b[:, 0].fill_(1)
            pre_mix = (pre_mix_a, pre_mix_b)
        elif getattr(self, "row_shard_roce", False):
            s_tok = self.shard_tokens
            res_sh = torch.index_select(embedding, 0, self.shard_rows)[:, None, :].expand(-1, 4, -1).contiguous()
            incoming = (res_sh,)
            pre_mix = torch.zeros((s_tok, 4), dtype=torch.float32, device=embedding.device)
            pre_mix[:, 0].fill_(1)
        else:
            residual = embedding[:, None, :].expand(-1, 4, -1).contiguous()
            pre_mix = torch.zeros((embedding.shape[0], 4), dtype=torch.float32, device=embedding.device)
            pre_mix[:, 0].fill_(1)
            incoming = (residual,)
        indices = self.window_metadata(metadata)
        shard_inputs = None
        if getattr(self, "row_shard_attention", False) and isinstance(indices, AttentionGeometry):
            ra, rb = self.shard_rows_a, self.shard_rows_b
            sh_angles = {
                key: (torch.index_select(val, 0, ra), torch.index_select(val, 0, rb))
                for key, val in (indices.angles or {}).items()
                if key[1] == 0
            }
            sh_idx_len = sh_comp_len = sh_pt = active_a = None
            if 2 in indices.ratios:
                r2 = indices.ratios[2]
                sh_idx_len = (torch.index_select(r2.index_lengths, 0, ra), torch.index_select(r2.index_lengths, 0, rb))
                sh_comp_len = (torch.index_select(r2.lengths, 0, ra), torch.index_select(r2.lengths, 0, rb))
                sh_pt = (
                    torch.index_select(metadata.token_page_table, 0, ra),
                    torch.index_select(metadata.token_page_table, 0, rb),
                )
                active_a = r2.lengths[:self.half_tokens].amax().view(1)
            shard_inputs = ShardAttentionInputs(
                window_indices=(
                    torch.index_select(indices.window_indices, 0, ra),
                    torch.index_select(indices.window_indices, 0, rb),
                ),
                window_lengths=(
                    torch.index_select(indices.window_lengths, 0, ra),
                    torch.index_select(indices.window_lengths, 0, rb),
                ),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                active_width_a=active_a,
            )
        elif getattr(self, "row_shard_roce_attn", False) and isinstance(indices, AttentionGeometry):
            rs = self.shard_rows
            decoder_start = self.weights.config.decoder_start
            sh_angles = {
                key: torch.index_select(val, 0, rs)
                for key, val in (indices.angles or {}).items()
                if key[1] == 0
            }
            sh_idx_len = {
                ratio: torch.index_select(geom.index_lengths, 0, rs)
                for ratio, geom in indices.ratios.items()
            }
            sh_comp_len = {
                ratio: torch.index_select(geom.lengths, 0, rs)
                for ratio, geom in indices.ratios.items()
            }
            sh_pt = torch.index_select(metadata.token_page_table, 0, rs) if indices.ratios else None
            needs_req = any(
                getattr(getattr(layer, "attention", None), "use_request_page_table", False)
                for layer in self.layers[:decoder_start]
            )
            sh_req = torch.index_select(metadata.requests, 0, rs) if needs_req else None
            shard_inputs = ShardAttentionInputs(
                window_indices=torch.index_select(indices.window_indices, 0, rs),
                window_lengths=torch.index_select(indices.window_lengths, 0, rs),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                requests=sh_req,
            )
        if getattr(self, "row_shard_attention", False):
            selection = ((None, None), None, None)
        else:
            selection_rows = self.shard_tokens if getattr(self, "row_shard_roce_attn", False) else embedding.shape[0]
            selection = (torch.full((selection_rows, 512), -1, dtype=torch.int32, device=embedding.device), None, None)
        staging = (None if self.staging_shape is None else torch.empty(
            self.staging_shape, dtype=torch.uint8, device=embedding.device))
        if self.encoder_only:
            auxiliary = None
            aux_inputs = None
        elif self.dfly2_indices or not self.aux_layers:
            auxiliary = torch.empty(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=embedding.device)
            aux_inputs = None
        else:
            auxiliary = None
            aux_inputs = [None] * len(self.aux_layers)
        suffix, records = None, []
        has_image_mask = any(layer.has_image_mask for layer in self.layers)
        image_mask = metadata.token_ids >= 129280 if has_image_mask else None
        image_mask_sh = (
            torch.index_select(image_mask, 0, self.shard_rows)
            if image_mask is not None and getattr(self, "row_shard_roce", False)
            else None
        )
        engram_states = {consumer: {"partial": None, "chunks": []} for consumer in self.engram_consumers}
        decoder_start = self.weights.config.decoder_start
        for index, layer in enumerate(self.layers):
            boundary = None
            if layer.boundary is not None:
                suffix, state, attn_mix = layer.boundary(incoming, pre_mix, metadata, indices,
                                                        layer.attention.selectors[0])
                metadata = suffix.metadata
                indices = self.suffix_window_metadata(metadata, replay_start=suffix.replay_start)
                boundary = state, attn_mix
                selection = (torch.full((metadata.positions.numel(), 512), -1,
                                       dtype=torch.int32, device=embedding.device), None, None)
                image_mask = metadata.token_ids >= 129280 if has_image_mask else None
            if aux_inputs is not None and index in self.aux_layers:
                aux_inputs[self.aux_layers.index(index)] = incoming[0]
            engram_projected = None
            engram_gathered = None
            if index in engram_states:
                if "projected" in engram_states[index]:
                    engram_projected = engram_states[index]["projected"]
                elif self.engram_consumers[index][1]:
                    engram_gathered = engram_states[index]["chunks"]
                else:
                    engram_projected = torch.cat(engram_states[index]["chunks"], dim=0).view(incoming[0].shape[0], 25600)
            engram_overlap = None
            if index in self.engram_overlaps:
                consumer, prepare_engram, cr_part, bound, use_gather = self.engram_overlaps[index]
                engram_overlap = (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
            ffn_engram_overlaps = None
            if index in self.ffn_engram_overlaps:
                ffn_engram_overlaps = tuple(
                    (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
                    for consumer, prepare_engram, cr_part, bound, use_gather in self.ffn_engram_overlaps[index]
                )
            engram_project = None
            if index in self.engram_projects:
                consumer, consumer_engram = self.engram_projects[index]
                engram_project = (consumer_engram, engram_states[consumer])
            layer_kw = {}
            if ffn_engram_overlaps is not None:
                layer_kw["ffn_engram_overlaps"] = ffn_engram_overlaps
            if shard_inputs is not None and (decoder_start is None or index < decoder_start):
                layer_kw["shard_inputs"] = shard_inputs
            if has_draft_ctx:
                layer_kw["has_draft_ctx"] = True
            layer_image_mask = image_mask_sh if getattr(layer, "row_shard_roce", False) else image_mask
            incoming, pre_mix, record, selection = layer(incoming, pre_mix, metadata, indices, selection,
                boundary=boundary, window_cache=None if staging is None else staging[index],
                image_mask=layer_image_mask, engram_projected=engram_projected, engram_gathered=engram_gathered,
                engram_overlap=engram_overlap, engram_project=engram_project, **layer_kw)
            if self.index_capture_layers and index in self.index_capture_layers:
                column = self.index_capture_layers.index(index)
                auxiliary[:, column, :].copy_(selection[0])
            records.append(record)
        if self.encoder_only:
            self.encoder_boundary(incoming, pre_mix, metadata, indices)
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
            return None, None, None, (staging, tuple(records), raw_history)
        residual, = incoming
        samples = metadata.sample_indices
        head_residual = residual if self.compact_head else residual[samples]
        head_mix = pre_mix if self.compact_head else pre_mix[samples]
        collapsed = (head_residual.float() * head_mix[:, :, None]).sum(1).bfloat16()
        if self.scoring is not None:
            collapsed = (residual.float() * pre_mix[:, :, None]).sum(1).bfloat16()
            normalized = torch.empty_like(collapsed)
            normalize(collapsed, self.weights.norm, normalized, self.weights.config.text["rms_norm_eps"])
            self.scoring(normalized)
            hidden = normalized[samples]
        else:
            hidden = torch.empty_like(collapsed)
            normalize(collapsed, self.weights.norm, hidden, self.weights.config.text["rms_norm_eps"])
        logits = self.head(hidden, row_indices=samples if (self.compact_head and not self.compact_logits) else None)
        if self.compact_head and not self.compact_logits:
            hidden = hidden[samples]
        if aux_inputs is not None:
            parts = [_mean_four_streams_bf16(residual_in) for residual_in in aux_inputs]
            auxiliary = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            if suffix is not None:
                auxiliary = torch.where(suffix.live[:, None], auxiliary, 0)
        if self.mode != "verify":
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        return hidden, logits, auxiliary, (staging, tuple(records), raw_history)

    def commit(self, counts, records, metadata):
        if self.window_commit is None:
            raise ValueError("accepted decoder commits require verification staging")
        staging, layers, raw_history = records
        self.window_commit(counts, staging=staging, rows=metadata.state_rows, starts=metadata.starts)
        for layer, record in zip(self.layers, layers, strict=True):
            layer.attention.commit_pending(counts, record, metadata)
        self.table_requests.commit(counts, raw_history, metadata)
