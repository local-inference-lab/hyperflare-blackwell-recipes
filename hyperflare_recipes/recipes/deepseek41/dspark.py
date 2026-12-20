# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block drafts conditioned on accepted target states, with sequential Markov logits."""

from __future__ import annotations

import dataclasses
from functools import partial
from weakref import WeakKeyDictionary

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.ds41_mxfp4_megakernel import PreparedDS41Mxfp4Megakernel
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.global_kv_index import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexBroadcast,
)
from hyperflare_recipes.components.global_kv_tap import (
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    _fast_rmsnorm_cuda,
    dequantize_dsv41_global_kv_cpu,
)
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mhc import MHCWeights, PreparedMHC, PreparedMHCPost
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedMhcAllReducePostYNorm,
    SplitLaggedMHC,
    pack_mxfp8_scale_mma,
)
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import (
    PreparedRouter,
    PreparedRoutedExperts,
    record_routed_expert_tensors,
    release_unused_csf_scale_templates,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import (
    AttentionGeometry,
    AttentionIndices,
    PreparedAttention,
    Rotary,
    collapse_rmsnorm,
    normalize,
    resolve_split_swa_h24,
)
from .decoder import (
    PreparedLayer,
    _link_cute_megakernel_post_norm_layers,
    _link_fused_mhc_layers,
    _mhc_weights,
    _roce_split_mhc_max_tokens,
    allocate_mma_pads,
    initial_mix,
    mma_pad_layouts,
    persistent_mma_pads,
)
from .pool import PAGE_TOKENS
from .tp3_policy import DeepSeek41TP3Policy

# Logit of a token outside a trimmed draft vocabulary (finite so block-wise max/LSE stay defined).
DRAFT_FILL = -1e30

_REAL_PREPARED_LAYER = PreparedLayer

_DRAFT_HEAD_ACT_SCALES: WeakKeyDictionary[object, dict[tuple[str, int | None, float], torch.Tensor]] = (
    WeakKeyDictionary()
)


def _persistent_draft_head_act_scale(device: torch.device, value: float) -> torch.Tensor:
    """Allocate a 4-byte persistent FP32 activation_global_scale tensor in CoreStorage."""
    from ignition.preparation.persistent import active_core_storage, persistent_empty

    dev = torch.device(device)
    storage = active_core_storage()
    if storage is not None and dev.type == "cuda":
        by_key = _DRAFT_HEAD_ACT_SCALES.setdefault(storage, {})
        key = (dev.type, dev.index, float(value))
        cached = by_key.get(key)
        if cached is None:
            cached = persistent_empty((1,), torch.float32, dev)
            cached.fill_(float(value))
            by_key[key] = cached
        return cached
    return torch.full((1,), float(value), dtype=torch.float32, device=dev)



@triton.jit
def _slice_draft_tail_inputs_kernel(
    Indices,
    AttIn,
    ResIn,
    PostIn,
    CombIn,
    MixIn,
    AttOut,
    ResOut,
    PostOut,
    CombOut,
    MixOut,
    ATT_STRIDE,
    RES_STRIDE,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather attention output and mHC tensors for retained final-layer FFN rows."""
    out_row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    src_row = tl.load(Indices + out_row).to(tl.int64)
    if part == 4:
        src = AttIn + src_row * ATT_STRIDE
        dst = AttOut + out_row * HIDDEN
        for off in tl.static_range(0, HIDDEN, BLOCK_D):
            c = off + tl.arange(0, BLOCK_D)
            m = c < HIDDEN
            tl.store(dst + c, tl.load(src + c, mask=m), mask=m)
        c4 = tl.arange(0, 4)
        tl.store(PostOut + out_row * 4 + c4, tl.load(PostIn + src_row * 4 + c4))
        tl.store(MixOut + out_row * 4 + c4, tl.load(MixIn + src_row * 4 + c4))
        c16 = tl.arange(0, 16)
        tl.store(CombOut + out_row * 16 + c16, tl.load(CombIn + src_row * 16 + c16))
    else:
        p64 = part.to(tl.int64)
        src = ResIn + src_row * RES_STRIDE + p64 * HIDDEN
        dst = ResOut + (out_row * 4 + p64) * HIDDEN
        for off in tl.static_range(0, HIDDEN, BLOCK_D):
            c = off + tl.arange(0, BLOCK_D)
            m = c < HIDDEN
            tl.store(dst + c, tl.load(src + c, mask=m), mask=m)



def _slice_draft_tail_inputs(
    indices: torch.Tensor,
    attended: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    attn_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather final-layer attention output and mHC state rows at ``indices``."""
    idx_c = indices.to(torch.int64).contiguous()
    head_rows = int(idx_c.numel())
    hidden = int(attended.shape[1])
    att_c = attended.contiguous()
    res_c = residual.contiguous()
    post_c = post.contiguous()
    comb_c = comb.contiguous()
    mix_c = attn_mix.contiguous()
    if att_c.is_cuda:
        att_out = torch.empty((head_rows, hidden), dtype=att_c.dtype, device=att_c.device)
        res_out = torch.empty((head_rows, 4, hidden), dtype=res_c.dtype, device=res_c.device)
        post_out = torch.empty((head_rows, 4), dtype=post_c.dtype, device=post_c.device)
        comb_out = torch.empty((head_rows, 4, 4), dtype=comb_c.dtype, device=comb_c.device)
        mix_out = torch.empty((head_rows, 4), dtype=mix_c.dtype, device=mix_c.device)
        block_d = min(1024, max(64, triton.next_power_of_2(hidden)))
        torch.library.wrap_triton(_slice_draft_tail_inputs_kernel)[(head_rows, 5)](
            idx_c,
            att_c,
            res_c,
            post_c,
            comb_c,
            mix_c,
            att_out,
            res_out,
            post_out,
            comb_out,
            mix_out,
            att_c.stride(0),
            res_c.stride(0),
            HIDDEN=hidden,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return att_out, res_out, post_out, comb_out, mix_out
    return (
        att_c.index_select(0, idx_c),
        res_c.index_select(0, idx_c),
        post_c.index_select(0, idx_c),
        comb_c.index_select(0, idx_c),
        mix_c.index_select(0, idx_c),
    )



class _PreparedDraftAttentionStage:
    """Full-block attention stage for a split draft layer, separated from its FFN stage."""

    engram = None
    post = None
    boundary = None
    cute_megakernel = None
    cute_megakernel_full_layer = False
    mega_post_norm_fused = False
    attn_fused_mhc_deferred_mega = False
    prev_ffn_hc = None

    def __init__(
        self,
        index: int,
        weights,
        scratch,
        metadata,
        pool,
        rotary: Rotary,
        *,
        shard,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        carry: bool,
        mla_compute_mode: str = "auto",
        window_metadata=None,
        examples=None,
        policy: DeepSeek41TP3Policy | None = None,
        prev_full_layer_mega: bool = False,
        prev_ffn_mega: bool = False,
    ) -> None:
        s, text = scratch, pool.config.text
        self.carry = bool(carry)
        tokens = int(s.attention.output.shape[0])
        source = s.residual
        options = dict(
            rms_eps=text["rms_norm_eps"],
            norm_eps=text["rms_norm_eps"],
            hc_eps=text["hc_eps"],
            sinkhorn_iters=text["hc_sinkhorn_iters"],
        )
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn, supports_split_lagged

        self.split_mhc = (
            runtime is not None
            and shard.world_size > 1
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (not collectives._roce(runtime) or tokens <= _roce_split_mhc_max_tokens(compile_readonly_fn_sinkhorn))
            and supports_split_lagged(
                source.device, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype
            )
        )
        self.attn_fused_mhc = None
        self.mega_post_norm_fused = False
        self.attn_fused_mhc_deferred_mega = False
        self.prev_ffn_hc = None
        incoming = ((s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,))
        if self.split_mhc:
            self.attention_hc = SplitLaggedMHC(
                incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                session=session,
                workspace=workspace,
                **options,
            )
            if (
                carry
                and not prev_full_layer_mega
                and PreparedFusedMhcAllReducePostYNorm.fits(
                    runtime,
                    tokens,
                    source.shape[-1],
                    weights.residual["attn_norm.weight"].dtype,
                    device=source.device,
                )
            ):
                self.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    incoming,
                    _mhc_weights(weights, "attn", "attn_norm"),
                    runtime=runtime,
                    session=session,
                    norm_eps=text["rms_norm_eps"],
                    has_addend=(not prev_ffn_mega),
                    release_dependents=True,
                )
        else:
            self.attention_hc = PreparedMHC(
                incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                s.attention_hc,
                session=session,
                name=name + ".attn_hc",
                workspace=workspace,
                pre_mix=s.pre_mix,
                pre_out=s.attn_mix,
                **options,
            )
        self.attention = PreparedAttention(
            index,
            weights.attention,
            s.attention_hc.normalized,
            s.attention,
            metadata,
            pool,
            rotary,
            mode="draft",
            world=shard.world_size,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            mla_compute_mode=mla_compute_mode,
            window_metadata=window_metadata,
            examples=examples,
            policy=policy,
        )
        self.attention_hc.functional()
        if self.attn_fused_mhc is not None:
            self.attn_fused_mhc.functional(session=session)

    def __call__(self, incoming, pre_mix, metadata, indices, selection, *, mma_pads=None):
        prequant_qkv_bases = None
        pending_attn_hc = None
        if self.split_mhc:
            prev_ffn_hc = getattr(self, "prev_ffn_hc", None)
            if len(incoming) == 3 and getattr(self, "mega_post_norm_fused", False):
                residual, normalized, prequant_qkv_bases = incoming
                attn_pq_0 = attn_pq_1 = None
            elif (
                len(incoming) == 3
                and self.attn_fused_mhc is not None
                and getattr(self.attn_fused_mhc, "wait_sinkhorn_flag", False)
                and prev_ffn_hc is not None
            ):
                prev_routed, prev_shared, prev_res = incoming
                pending_prev_ffn = prev_ffn_hc.start_sinkhorn(
                    prev_res,
                    prev_shared,
                    prev_routed,
                    done_flag=self.attn_fused_mhc.sinkhorn_done_flag,
                )
                residual, normalized, attn_pq_0, attn_pq_1 = self.attn_fused_mhc(
                    prev_routed,
                    prev_res,
                    pending_prev_ffn.post_out,
                    pending_prev_ffn.comb_out,
                    pre_mix=pending_prev_ffn.pre_out,
                    input_addend=prev_shared,
                    sinkhorn_done_flag=self.attn_fused_mhc.sinkhorn_done_flag,
                )
                join_anchors = (
                    residual,
                    normalized,
                    *(x for x in (attn_pq_0, attn_pq_1) if x is not None),
                )
                prev_ffn_hc.finish_sinkhorn(pending_prev_ffn, residual, anchors=join_anchors)
            elif len(incoming) == 5 and self.attn_fused_mhc is not None:
                prev_routed, prev_shared, prev_res, prev_post, prev_comb = incoming
                residual, normalized, attn_pq_0, attn_pq_1 = self.attn_fused_mhc(
                    prev_routed,
                    prev_res,
                    prev_post,
                    prev_comb,
                    pre_mix=pre_mix,
                    input_addend=prev_shared,
                )
            elif (
                len(incoming) == 4
                and getattr(self, "attn_fused_mhc_deferred_mega", False)
                and self.attn_fused_mhc is not None
            ):
                prev_mlp, prev_res, prev_post, prev_comb = incoming
                residual, normalized, attn_pq_0, attn_pq_1 = self.attn_fused_mhc(
                    prev_mlp, prev_res, prev_post, prev_comb, pre_mix=pre_mix,
                )
            else:
                residual, normalized, attn_pq_0, attn_pq_1 = self.attention_hc.post_y_norm(
                    *incoming, pre_mix=pre_mix, mma_pads=mma_pads
                )
            if isinstance(attn_pq_0, tuple):
                prequant_qkv_bases = attn_pq_0
                sinkhorn_anchors = tuple(t for t in attn_pq_0 if isinstance(t, torch.Tensor))
            elif attn_pq_0 is not None and attn_pq_1 is not None:
                hidden = normalized.shape[1]
                qkv_smma = pack_mxfp8_scale_mma(attn_pq_1, hidden)
                qkv_srows = attn_pq_1.view(1, normalized.shape[0], hidden // 32)
                prequant_qkv_bases = (attn_pq_0.view(torch.float8_e4m3fn), qkv_srows, qkv_smma)
                sinkhorn_anchors = (attn_pq_0, attn_pq_1)
            elif prequant_qkv_bases is not None:
                sinkhorn_anchors = tuple(t for t in prequant_qkv_bases if isinstance(t, torch.Tensor))
            else:
                sinkhorn_anchors = ()
            pending_attn_hc = self.attention_hc.start_sinkhorn(residual, normalized, anchors=sinkhorn_anchors)
            post = comb = attn_mix = None
        else:
            attn_mix = torch.empty_like(pre_mix)
            residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        attn_kwargs = {}
        if prequant_qkv_bases is not None:
            attn_kwargs["qkv_encoded_bases"] = prequant_qkv_bases
        if mma_pads is not None:
            attn_kwargs["mma_pads"] = mma_pads
        attended, records, selection = self.attention(normalized, metadata, selection, indices=indices, **attn_kwargs)
        if pending_attn_hc is not None:
            post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
        return attended, residual, post, comb, attn_mix, records, selection


_PreparedDraftFinalAttention = _PreparedDraftAttentionStage


class _PreparedDraftFFNStage:
    """Draft-layer attention reduce, optional pre-FFN GlobalKVTap, MoE + shared FFN, and mHC post."""

    fused_router = None
    cute_megakernel = None
    cute_megakernel_full_layer = False
    ffn_megakernel = None
    defer_mlp_reduce = False
    defer_ffn_sinkhorn = False
    post = None
    fused_mhc_runtime = None

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool,
        *,
        shard,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        head_rows: int,
        rows: int,
        active_per_row: int,
        slice_start: int = 0,
        examples=None,
        pre_ffn_tap_weights=None,
        defer_post: bool = False,
        policy: DeepSeek41TP3Policy | None = None,
    ) -> None:
        del examples
        self.head_rows = int(head_rows)
        self.rows = int(rows)
        self.active_per_row = int(active_per_row)
        self.slice_start = int(slice_start)
        self.has_pre_ffn_tap = pre_ffn_tap_weights is not None
        self._tap_in_norm = None if pre_ffn_tap_weights is None else pre_ffn_tap_weights.in_norm
        self.defer_post = bool(defer_post)
        self.defer_mlp_reduce = False
        self.defer_ffn_sinkhorn = False
        self.cute_megakernel = None
        self.cute_megakernel_full_layer = False
        self.ffn_megakernel = None
        s = scratch.rows(self.head_rows, self.head_rows)
        text = pool.config.text
        self._norm_eps = float(text["rms_norm_eps"])
        source = s.residual
        options = dict(
            rms_eps=text["rms_norm_eps"],
            norm_eps=text["rms_norm_eps"],
            hc_eps=text["hc_eps"],
            sinkhorn_iters=text["hc_sinkhorn_iters"],
        )
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn, supports_split_lagged

        self.split_mhc = (
            runtime is not None
            and shard.world_size > 1
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (
                not collectives._roce(runtime)
                or self.head_rows <= _roce_split_mhc_max_tokens(compile_readonly_fn_sinkhorn)
            )
            and supports_split_lagged(
                source.device, self.head_rows, source.shape[-1], weights.residual["ffn_norm.weight"].dtype
            )
        )
        self.fused_mhc_runtime = runtime if self.split_mhc else None
        live_counts = getattr(metadata, "live_counts", None)
        self.has_valid_tokens = live_counts is not None and (self.rows == 1 or int(live_counts.numel()) >= 2)
        init_valid = None
        if self.has_valid_tokens:
            init_valid = (
                (live_counts[:1] - self.slice_start).clamp(0, self.active_per_row).to(torch.int32)
                if self.rows == 1
                else (live_counts[1:2] * self.active_per_row).clamp(0, self.head_rows).to(torch.int32)
            )

        _mega_min_rows = int(getattr(policy.decode, "cute_megakernel_min_rows", 1)) if policy is not None else 1
        _mega_max_rows = int(policy.decode.cute_megakernel_max_rows) if policy is not None else 0
        use_ffn_mega = bool(
            policy is not None
            and policy.decode.use_cute_megakernel
            and policy.decode.cute_megakernel_draft
            and _mega_min_rows <= self.head_rows <= _mega_max_rows
            and PreparedDS41Mxfp4Megakernel.fits(
                s.ffn_hc.normalized,
                weights.experts,
                top_k=s.router.ids.shape[1],
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                swiglu_limit=text["swiglu_limit"],
                enabled=True,
                max_rows=_mega_max_rows,
            )
        )
        if use_ffn_mega:
            self.router_projection = None
            self.router = None
            self.fused_router = None
            self.experts = None
            self.shared = None
            self.concurrent_shared = None
            record_routed_expert_tensors(weights.experts.experts)
            if getattr(weights.experts.experts, "has_csf_blocks", False) and isinstance(workspace, ScratchArena):
                workspace.register_preparation_release(
                    partial(release_unused_csf_scale_templates, weights.experts.experts)
                )
            self.cute_megakernel = PreparedDS41Mxfp4Megakernel(
                s.ffn_hc.normalized,
                weights.experts,
                session=session,
                top_k=s.router.ids.shape[1],
                routed_scaling_factor=text["routed_scaling_factor"],
                swiglu_limit=text["swiglu_limit"],
                has_image_mask=False,
                has_valid_tokens=self.has_valid_tokens,
                score_func=text["scoring_func"],
                use_pdl=True,
            )
        else:
            router_weight = weights.experts.router
            self.fused_router = None
            self.router_projection = UnquantizedProjection(
                s.ffn_hc.normalized, router_weight, s.router_logits, session=session, name=name + ".router"
            )
            self.router = PreparedRouter(
                s.router_logits,
                s.router,
                session=session,
                name=name + ".topk",
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"],
                correction_bias=getattr(weights.experts, "correction", None),
                num_valid_tokens=init_valid,
            )
            router_plan = self.router.plan
            self.experts = PreparedRoutedExperts(
                s.ffn_hc.normalized,
                weights.experts.experts,
                s.router.ids,
                s.router.weights,
                s.routed,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=router_plan,
                prequant_mxfp8=self.split_mhc,
            )
            self.shared = PreparedMLP(
                s.ffn_hc.normalized,
                weights.experts.shared,
                s.shared.gate_up,
                s.shared.intermediate,
                s.shared.output,
                session=session,
                name=name + ".shared",
                workspace=workspace,
                swiglu_limit=text["swiglu_limit"],
                round_silu=False,
                activation_mode="auto",
            )
            self.concurrent_shared = None
            if self.head_rows <= 512 and isinstance(workspace, ScratchArena) and workspace.overlap:
                shared_parallel_plans = (self.router_projection.plan, self.router.plan, self.experts.plan)
                self.concurrent_shared = ConcurrentSharedExpert(
                    self.shared,
                    parallel_plans=shared_parallel_plans,
                    session=session,
                    workspace=workspace,
                    defer_launch=(self.head_rows <= 4) or (self.head_rows > 64),
                )

        self.tap_fused_mhc = None
        self.tap_hc = None
        self.attn_post = None
        self.ffn_fused_mhc = None
        ffn_weights = _mhc_weights(weights, "ffn", "ffn_norm")
        if self.has_pre_ffn_tap:
            if self.split_mhc:
                tap_mhc_weights = MHCWeights(
                    fn=ffn_weights.fn,
                    scale=ffn_weights.scale,
                    base=ffn_weights.base,
                    norm=pre_ffn_tap_weights.in_norm,
                )
                use_tap_fused_mhc = PreparedFusedMhcAllReducePostYNorm.fits(
                    runtime,
                    self.head_rows,
                    source.shape[-1],
                    pre_ffn_tap_weights.in_norm.dtype,
                    device=source.device,
                )
                if use_tap_fused_mhc:
                    self.tap_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                        (s.attention.output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        tap_mhc_weights,
                        runtime=runtime,
                        session=session,
                        norm_eps=text["rms_norm_eps"],
                        has_addend=False,
                        emit_mxfp8=False,
                        release_dependents=True,
                        experts=None,
                    )
                    self.attention_reduce = self.tap_fused_mhc
                else:
                    self.attention_reduce = PreparedAllReduce(
                        s.attention.output,
                        s.attention_output,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".attention_reduce",
                    )
                    self.tap_hc = SplitLaggedMHC(
                        (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        tap_mhc_weights,
                        session=session,
                        workspace=workspace,
                        experts=None,
                        compile_post_y=True,
                        **options,
                    )
                self.ffn_hc = SplitLaggedMHC(
                    (s.residual,),
                    ffn_weights,
                    session=session,
                    workspace=workspace,
                    experts=None if self.cute_megakernel is not None else self.experts,
                    compile_post_y=True,
                    **options,
                )
            else:
                self.attention_reduce = PreparedAllReduce(
                    s.attention.output,
                    s.attention_output,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attention_reduce",
                )
                self.attn_post = PreparedMHCPost(
                    s.attention_output,
                    s.attention_hc.residual,
                    s.attention_hc.post,
                    s.attention_hc.comb,
                    s.residual,
                    session=session,
                    name=name + ".attn_post",
                )
                self.ffn_hc = PreparedMHC(
                    (s.residual,),
                    ffn_weights,
                    s.ffn_hc,
                    session=session,
                    name=name + ".ffn_hc",
                    workspace=workspace,
                    pre_mix=s.attn_mix,
                    pre_out=s.pre_mix,
                    **options,
                )
        else:
            use_ffn_fused_mhc = self.split_mhc and PreparedFusedMhcAllReducePostYNorm.fits(
                runtime,
                self.head_rows,
                source.shape[-1],
                weights.residual["ffn_norm.weight"].dtype,
                device=source.device,
            )
            self.attention_reduce = (
                None
                if use_ffn_fused_mhc
                else PreparedAllReduce(
                    s.attention.output,
                    s.attention_output,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attention_reduce",
                )
            )
            if self.split_mhc:
                self.ffn_hc = SplitLaggedMHC(
                    (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    ffn_weights,
                    session=session,
                    workspace=workspace,
                    experts=None if (use_ffn_fused_mhc or self.cute_megakernel is not None) else self.experts,
                    compile_post_y=not use_ffn_fused_mhc,
                    **options,
                )
                if use_ffn_fused_mhc:
                    self.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                        (s.attention.output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        ffn_weights,
                        runtime=runtime,
                        session=session,
                        norm_eps=text["rms_norm_eps"],
                        has_addend=False,
                        release_dependents=True,
                        early_release_dependents=(self.cute_megakernel is not None),
                        experts=None if self.cute_megakernel is not None else self.experts,
                    )
                    self.attention_reduce = self.ffn_fused_mhc
            else:
                self.ffn_hc = PreparedMHC(
                    (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    ffn_weights,
                    s.ffn_hc,
                    session=session,
                    name=name + ".ffn_hc",
                    workspace=workspace,
                    pre_mix=s.attn_mix,
                    pre_out=s.pre_mix,
                    **options,
                )

        self.mlp_reduce = PreparedAllReduce(
            s.mlp_partial,
            s.mlp_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".mlp_reduce",
            has_addend=(self.cute_megakernel is None),
        )
        self.post = (
            None
            if self.defer_post
            else PreparedMHCPost(
                s.mlp_output,
                s.ffn_hc.residual,
                s.ffn_hc.post,
                s.ffn_hc.comb,
                s.residual,
                session=session,
                name=name + ".post",
            )
        )
        self.attention_reduce.functional(session=session)
        if self.tap_hc is not None:
            self.tap_hc.functional()
        if self.attn_post is not None:
            self.attn_post.functional()
        self.mlp_reduce.functional(session=session)
        self.ffn_hc.functional()
        if self.cute_megakernel is None:
            if self.fused_router is not None:
                self.fused_router.functional(session=session)
            else:
                self.router_projection.functional(session=session)
                self.router.functional(session=session)
            self.experts.functional(session=session)
            if self.concurrent_shared is None:
                self.shared.functional(session=session)
            else:
                self.concurrent_shared.functional(session=session)
        if self.post is not None:
            self.post.functional()
        register_finalizer(session, self._release_examples)

    def _release_examples(self):
        if self.concurrent_shared is not None:
            self.shared = None

    def _apply_pre_ffn_tap(self, x_norm, h_mid, metadata, pre_ffn_tap_ctx):
        if pre_ffn_tap_ctx is None:
            return h_mid
        tap, tap_positions, starts, page_table, global_kv_indices, idx_state = pre_ffn_tap_ctx
        return tap.forward_pre_ffn_4lane(
            x_norm,
            h_mid,
            positions=tap_positions,
            starts=starts,
            page_table=page_table,
            selected_indices=global_kv_indices,
            index_table=None if global_kv_indices is not None else idx_state.indices,
            state_rows=None if global_kv_indices is not None else metadata.state_rows,
        )

    def __call__(self, attended, residual, post, comb, attn_mix, metadata, *, pre_ffn_tap_ctx=None):
        if self.has_valid_tokens:
            if self.rows == 1:
                valid = (metadata.live_counts[:1] - self.slice_start).clamp(0, self.active_per_row).to(torch.int32)
            else:
                valid = (metadata.live_counts[1:2] * self.active_per_row).clamp(0, self.head_rows).to(torch.int32)
            router_kwargs = {"num_valid_tokens": valid}
        else:
            valid = None
            router_kwargs = {}
        fused_router = getattr(self, "fused_router", None)
        if self.split_mhc:
            if self.has_pre_ffn_tap:
                if self.tap_fused_mhc is not None:
                    h_mid, x_norm, _, _ = self.tap_fused_mhc(
                        attended, residual, post, comb, pre_mix=attn_mix,
                    )
                else:
                    attention_output = self.attention_reduce(attended)
                    h_mid, x_norm, _, _ = self.tap_hc.post_y_norm(
                        attention_output, residual, post, comb, pre_mix=attn_mix,
                    )
                h_mid = self._apply_pre_ffn_tap(x_norm, h_mid, metadata, pre_ffn_tap_ctx)
                residual, normalized, prequant_v, prequant_s = self.ffn_hc.post_y_norm(
                    h_mid, pre_mix=attn_mix,
                )
            elif self.ffn_fused_mhc is not None:
                residual, normalized, prequant_v, prequant_s = self.ffn_fused_mhc(
                    attended, residual, post, comb, pre_mix=attn_mix,
                )
            else:
                attention_output = self.attention_reduce(attended)
                residual, normalized, prequant_v, prequant_s = self.ffn_hc.post_y_norm(
                    attention_output, residual, post, comb, pre_mix=attn_mix,
                )

            if self.cute_megakernel is not None:
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, normalized)
                partial = self.cute_megakernel(normalized, num_valid_tokens=valid)
                if self.post is None and self.defer_mlp_reduce:
                    post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, partial)
                    return (partial, residual, post, comb), next_mix
                output = self.mlp_reduce(partial, dependencies=(pending_ffn_hc.pre_out,))
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                if self.post is not None:
                    return self.post(output, residual, post, comb), next_mix
                return (output, residual, post, comb), next_mix

            defer_reduce = self.post is None and self.defer_mlp_reduce
            pending_ffn_hc = (
                self.ffn_hc.start_sinkhorn(residual, normalized)
                if (defer_reduce and not self.defer_ffn_sinkhorn)
                else None
            )
            pending = None if self.concurrent_shared is None else self.concurrent_shared.start(normalized)
            if fused_router is not None:
                router_logits, route = fused_router(normalized, **router_kwargs)
            else:
                router_logits = self.router_projection(normalized)
                route = self.router(router_logits, **router_kwargs)
            prequant_kw = (
                {"prequant_a_values": prequant_v, "prequant_a_scales": prequant_s}
                if prequant_v is not None
                else {}
            )
            routed = self.experts(
                normalized,
                route.ids,
                route.weights,
                router_logits=router_logits,
                selected_logits=route.selected_logits,
                **router_kwargs,
                **prequant_kw,
            )
            if defer_reduce:
                shared = (
                    self.shared(normalized)
                    if self.concurrent_shared is None
                    else self.concurrent_shared.finish(pending, routed)
                )
                if self.defer_ffn_sinkhorn:
                    return (routed, shared, residual), None
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, shared)
                return (routed, shared, residual, post, comb), next_mix
            if (
                self.concurrent_shared is None
                and not getattr(self.mlp_reduce, "fused_addend", False)
                and getattr(self.shared, "supports_residual", False)
            ):
                summed = self.shared(normalized, residual=routed)
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, summed)
                output = self.mlp_reduce(summed, dependencies=(pending_ffn_hc.pre_out,))
            else:
                shared = (
                    self.shared(normalized)
                    if self.concurrent_shared is None
                    else self.concurrent_shared.finish(pending, routed)
                )
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, shared, routed)
                output = (
                    self.mlp_reduce(routed, addend=shared, dependencies=(pending_ffn_hc.pre_out,))
                    if getattr(self.mlp_reduce, "fused_addend", False)
                    else self.mlp_reduce(routed + shared, dependencies=(pending_ffn_hc.pre_out,))
                )
            post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
            if self.post is not None:
                return self.post(output, residual, post, comb), next_mix
            return (output, residual, post, comb), next_mix

        attention_output = self.attention_reduce(attended)
        next_mix = torch.empty_like(attn_mix)
        if self.has_pre_ffn_tap:
            h_mid = self.attn_post(attention_output, residual, post, comb)
            if pre_ffn_tap_ctx is not None:
                tap_positions = pre_ffn_tap_ctx[1]
                _, x_norm = _draft_collapse_and_rmsnorm(
                    h_mid, attn_mix, self._tap_in_norm, self._norm_eps, positions=tap_positions
                )
                h_mid = self._apply_pre_ffn_tap(x_norm, h_mid, metadata, pre_ffn_tap_ctx)
            residual, post, comb, normalized = self.ffn_hc(h_mid, pre_mix=attn_mix, pre_out=next_mix)
        else:
            residual, post, comb, normalized = self.ffn_hc(
                attention_output, residual, post, comb, pre_mix=attn_mix, pre_out=next_mix,
            )
        if self.cute_megakernel is not None:
            partial = self.cute_megakernel(normalized, num_valid_tokens=valid)
            output = self.mlp_reduce(partial)
            if self.post is not None:
                return self.post(output, residual, post, comb), next_mix
            return (output, residual, post, comb), next_mix
        pending = None if self.concurrent_shared is None else self.concurrent_shared.start(normalized)
        if fused_router is not None:
            router_logits, route = fused_router(normalized, **router_kwargs)
        else:
            router_logits = self.router_projection(normalized)
            route = self.router(router_logits, **router_kwargs)
        routed = self.experts(
            normalized,
            route.ids,
            route.weights,
            router_logits=router_logits,
            selected_logits=route.selected_logits,
            **router_kwargs,
        )
        if (
            self.concurrent_shared is None
            and not getattr(self.mlp_reduce, "fused_addend", False)
            and getattr(self.shared, "supports_residual", False)
        ):
            output = self.mlp_reduce(self.shared(normalized, residual=routed))
        else:
            shared = (
                self.shared(normalized)
                if self.concurrent_shared is None
                else self.concurrent_shared.finish(pending, routed)
            )
            output = (
                self.mlp_reduce(routed, addend=shared)
                if getattr(self.mlp_reduce, "fused_addend", False)
                else self.mlp_reduce(routed + shared)
            )
        if self.post is not None:
            return self.post(output, residual, post, comb), next_mix
        return (output, residual, post, comb), next_mix


_PreparedDraftSlicedFFN = _PreparedDraftFFNStage



class PreparedDraft:
    host_rows = None
    glue_pass2 = False
    mma_pad_layouts = ()
    _mma_pads = None
    draft_columns = None
    logit_slice = None
    logit_pre_sliced = False
    head_hidden_pre_sliced = False
    final_attention = None
    final_ffn = None
    mid_attention = None
    mid_ffn = None
    post_mid_layers = ()
    tap_placement = "post_mtp2"
    _tail_pre_indexed = False

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name,
        workspace,
        mla_compute_mode="auto",
        vocabulary_parallel=False,
        examples=None,
        logit_slice: tuple[int, int] | None = None,
        backbone=None,
        policy: DeepSeek41TP3Policy | None = None,
        push_v2_peer_ptrs=None,
        global_kv_index_state: GlobalKVIndexState | None = None,
        use_global_kv_tap: bool = True,
        slice_final_ffn: bool = True,
        block_size: int | None = None,
    ):
        if scratch.local_logits.dtype != torch.bfloat16 or scratch.logits.dtype != torch.bfloat16:
            raise ValueError("DSpark proposal vocabulary logits require BF16 storage")
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        self.policy = policy
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        if backbone is not None:
            if (
                not isinstance(backbone, PreparedDraft)
                or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                or getattr(backbone, "weights", None) is not weights
            ):
                raise ValueError("draft backbone geometry must match caller scratch and weights")

        rows = int(metadata.starts.numel())
        total_positions = int(metadata.positions.numel())
        if block_size is not None:
            if type(block_size) is not int or block_size <= 0:
                raise ValueError(f"draft block_size must be a positive integer, got {block_size!r}")
            if rows <= 0 or total_positions != rows * block_size or int(scratch.hidden.shape[0]) != total_positions:
                raise ValueError(
                    f"draft block_size={block_size} requires metadata positions ({total_positions}) and "
                    f"scratch rows ({int(scratch.hidden.shape[0])}) equal to batch ({rows}) * block_size"
                )
            block = block_size
        elif rows > 0 and total_positions % rows == 0:
            block = total_positions // rows
        else:
            block = int(metadata.max_query_tokens)
        self.block_size = block

        if logit_slice is not None:
            if rows <= 0 or total_positions % rows != 0:
                raise ValueError("draft logit_slice requires metadata positions divisible by batch rows")
            if (
                not isinstance(logit_slice, tuple)
                or len(logit_slice) != 2
                or type(logit_slice[0]) is not int
                or type(logit_slice[1]) is not int
            ):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= block):
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {block}")
            active_per_row = stop - start
            head_rows = rows * active_per_row
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            head_scratch_in = scratch.hidden[:head_rows]
            head_local_out = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            start = 0
            stop = block
            active_per_row = block
            head_rows = int(scratch.hidden.shape[0])
            self.logit_slice = None
            self.logit_pre_sliced = False
            head_scratch_in = scratch.hidden
            head_local_out = scratch.local_logits
            head_out = scratch.logits

        draft_rows = int(scratch.hidden.shape[0])
        tap_weights = getattr(weights.draft, "global_kv_tap", None) if use_global_kv_tap else None
        tap_placement = (
            str(getattr(tap_weights, "placement", "post_mtp2"))
            if tap_weights is not None
            else "post_mtp2"
        )
        if tap_placement not in ("post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"):
            raise ValueError(f"Unsupported GlobalKVTap placement {tap_placement!r}")
        if tap_placement == "pre_mtp1_ffn" and len(weights.draft.layers) < 2:
            raise ValueError("pre_mtp1_ffn GlobalKVTap requires at least 2 draft layers")
        self.tap_placement = tap_placement

        use_draft_mega = bool(
            policy is not None
            and policy.decode.use_cute_megakernel
            and policy.decode.cute_megakernel_draft
            and int(getattr(policy.decode, "cute_megakernel_min_rows", 1))
            <= draft_rows
            <= int(policy.decode.cute_megakernel_max_rows)
        )
        split_mid = bool(
            tap_placement == "pre_mtp1_ffn"
            and PreparedLayer is _REAL_PREPARED_LAYER
            and len(weights.draft.layers) >= 2
            and (backbone is None or getattr(backbone, "mid_attention", None) is not None)
        )
        split_final = bool(
            (slice_final_ffn or tap_placement == "pre_mtp2_ffn")
            and (not use_draft_mega or tap_placement == "pre_mtp2_ffn")
            and PreparedLayer is _REAL_PREPARED_LAYER
            and len(weights.draft.layers) > (2 if split_mid else 0)
            and (backbone is None or getattr(backbone, "final_attention", None) is not None)
        )
        self._tail_pre_indexed = bool(split_final and self.logit_slice is not None and active_per_row < block)
        self.mid_attention = None
        self.mid_ffn = None
        self.post_mid_layers = ()
        self.final_attention = None
        self.final_ffn = None
        tap_max_rows = total_positions if tap_placement == "pre_mtp1_ffn" else head_rows

        if backbone is not None:
            self.host_rows = backbone.host_rows
            self.embedding = backbone.embedding
            self.split_swa_h24 = bool(getattr(backbone, "split_swa_h24", False))
            self.glue_pass2 = backbone.glue_pass2
            self.window_metadata = backbone.window_metadata
            self.layers = backbone.layers
            self.mid_attention = getattr(backbone, "mid_attention", None)
            self.mid_ffn = getattr(backbone, "mid_ffn", None)
            self.post_mid_layers = getattr(backbone, "post_mid_layers", ())
            self.mma_pad_layouts = backbone.mma_pad_layouts
            self._mma_pads = backbone._mma_pads
            self._rotary = getattr(backbone, "_rotary", None)
            if split_final:
                self.final_attention = backbone.final_attention
                if (
                    getattr(backbone, "logit_slice", None) == self.logit_slice
                    and getattr(backbone, "final_ffn", None) is not None
                    and getattr(backbone, "tap_placement", "post_mtp2") == tap_placement
                ):
                    self.final_ffn = backbone.final_ffn
                else:
                    last_idx = len(weights.draft.layers) - 1
                    self.final_ffn = _PreparedDraftSlicedFFN(
                        weights.draft.layers[last_idx],
                        scratch,
                        metadata,
                        pool,
                        shard=weights.shard,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.layer{last_idx}",
                        workspace=workspace,
                        head_rows=head_rows,
                        rows=rows,
                        active_per_row=active_per_row,
                        slice_start=start,
                        examples=examples,
                        pre_ffn_tap_weights=tap_weights if tap_placement == "pre_mtp2_ffn" else None,
                        defer_post=False,
                        policy=policy,
                    )
            self.global_kv_index_state = (
                global_kv_index_state
                if global_kv_index_state is not None
                else getattr(backbone, "global_kv_index_state", None)
            )
            backbone_tap = getattr(backbone, "global_kv_tap", None)
            if tap_weights is None:
                self.global_kv_tap = None
            elif backbone_tap is not None and getattr(backbone_tap, "_mla_rows", None) in (None, tap_max_rows):
                self.global_kv_tap = backbone_tap
            else:
                kv_page = (
                    backbone_tap.latent_page
                    if backbone_tap is not None
                    else pool.pages[f"layer{tap_weights.kv_source_layer}.latent_page"]
                )
                rotary = (
                    self._rotary
                    if self._rotary is not None
                    else Rotary(weights.config, scratch.embedding.device)
                )
                self._rotary = rotary
                self.global_kv_tap = PreparedGlobalKVTap(
                    tap_weights,
                    kv_page,
                    rotary,
                    eps=weights.config.text["rms_norm_eps"],
                    page_size=PAGE_TOKENS,
                    session=session,
                    name=f"{name}.global_kv_tap",
                    workspace=workspace,
                    max_rows=tap_max_rows,
                )
        else:
            self.host_rows = (
                HostRowGather(
                    weights.embedding,
                    rows=metadata.token_ids.numel(),
                    noise_token=weights.config.draft.noise_token,
                )
                if policy is not None and policy.memory.embed_rows
                else None
            )
            self.embedding = None if self.host_rows is not None else PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                num_rows=metadata.live_counts[:1],
                session=session,
                name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)
            rotary = Rotary(weights.config, scratch.embedding.device)
            self._rotary = rotary
            self.split_swa_h24 = resolve_split_swa_h24(
                scratch=scratch,
                tokens=total_positions,
                mode="draft",
                max_query_tokens=metadata.max_query_tokens,
                mla_compute_mode=mla_compute_mode,
                device=metadata.positions.device,
            )
            self.glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)
            page_size = 128 + metadata.max_query_tokens
            self.window_metadata = AttentionIndices(
                metadata,
                mode="draft",
                tokens=total_positions,
                page_size=page_size,
                width=page_size,
                **({"compact_slots": True} if self.split_swa_h24 else {}),
            )
            if split_mid:
                mid_idx = 1
                last_idx = len(weights.draft.layers) - 1
                pre_layers: list[PreparedLayer] = []
                for i in range(mid_idx):
                    pre_layers.append(
                        PreparedLayer(
                            i,
                            weights.draft.layers[i],
                            None,
                            scratch,
                            metadata,
                            pool,
                            rotary,
                            shard=weights.shard,
                            mode="draft",
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.layer{i}",
                            workspace=workspace,
                            carry=i > 0,
                            defer_post=True,
                            mla_compute_mode=mla_compute_mode,
                            window_metadata=self.window_metadata,
                            examples=examples,
                            policy=policy,
                            push_v2_peer_ptrs=push_v2_peer_ptrs,
                            prev_full_layer_mega=bool(
                                i > 0 and getattr(pre_layers[i - 1], "cute_megakernel_full_layer", False)
                            ),
                        )
                    )
                self.layers = tuple(pre_layers)
                prev_mega_before_mid = bool(
                    len(self.layers) > 0 and getattr(self.layers[-1], "cute_megakernel_full_layer", False)
                )
                prev_ffn_mega_before_mid = bool(
                    len(self.layers) > 0
                    and getattr(self.layers[-1], "cute_megakernel", None) is not None
                    and not getattr(self.layers[-1], "cute_megakernel_full_layer", False)
                )
                self.mid_attention = _PreparedDraftAttentionStage(
                    mid_idx,
                    weights.draft.layers[mid_idx],
                    scratch,
                    metadata,
                    pool,
                    rotary,
                    shard=weights.shard,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{mid_idx}",
                    workspace=workspace,
                    carry=mid_idx > 0,
                    mla_compute_mode=mla_compute_mode,
                    window_metadata=self.window_metadata,
                    examples=examples,
                    policy=policy,
                    prev_full_layer_mega=prev_mega_before_mid,
                    prev_ffn_mega=prev_ffn_mega_before_mid,
                )
                _link_fused_mhc_layers((*self.layers, self.mid_attention))
                _link_cute_megakernel_post_norm_layers((*self.layers, self.mid_attention))
                mid_has_more = mid_idx < last_idx
                self.mid_ffn = _PreparedDraftFFNStage(
                    weights.draft.layers[mid_idx],
                    scratch,
                    metadata,
                    pool,
                    shard=weights.shard,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{mid_idx}",
                    workspace=workspace,
                    head_rows=total_positions,
                    rows=rows,
                    active_per_row=block,
                    slice_start=0,
                    examples=examples,
                    pre_ffn_tap_weights=tap_weights,
                    defer_post=mid_has_more,
                    policy=policy,
                )
                if split_final:
                    post_layers: list[PreparedLayer] = []
                    for i in range(mid_idx + 1, last_idx):
                        prev_obj = post_layers[-1] if post_layers else self.mid_ffn
                        prev_is_full_mega = bool(getattr(prev_obj, "cute_megakernel_full_layer", False))
                        prev_is_ffn_mega = bool(
                            getattr(prev_obj, "cute_megakernel", None) is not None and not prev_is_full_mega
                        )
                        post_layers.append(
                            PreparedLayer(
                                i,
                                weights.draft.layers[i],
                                None,
                                scratch,
                                metadata,
                                pool,
                                rotary,
                                shard=weights.shard,
                                mode="draft",
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{name}.layer{i}",
                                workspace=workspace,
                                carry=True,
                                defer_post=True,
                                mla_compute_mode=mla_compute_mode,
                                window_metadata=self.window_metadata,
                                examples=examples,
                                policy=policy,
                                push_v2_peer_ptrs=push_v2_peer_ptrs,
                                prev_full_layer_mega=prev_is_full_mega,
                                prev_ffn_mega=prev_is_ffn_mega,
                            )
                        )
                    self.post_mid_layers = tuple(post_layers)
                    prev_before_final = self.post_mid_layers[-1] if self.post_mid_layers else self.mid_ffn
                    prev_full_before_final = bool(getattr(prev_before_final, "cute_megakernel_full_layer", False))
                    prev_ffn_before_final = bool(
                        getattr(prev_before_final, "cute_megakernel", None) is not None and not prev_full_before_final
                    )
                    self.final_attention = _PreparedDraftFinalAttention(
                        last_idx,
                        weights.draft.layers[last_idx],
                        scratch,
                        metadata,
                        pool,
                        rotary,
                        shard=weights.shard,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.layer{last_idx}",
                        workspace=workspace,
                        carry=True,
                        mla_compute_mode=mla_compute_mode,
                        window_metadata=self.window_metadata,
                        examples=examples,
                        policy=policy,
                        prev_full_layer_mega=prev_full_before_final,
                        prev_ffn_mega=prev_ffn_before_final,
                    )
                    _link_fused_mhc_layers((self.mid_ffn, *self.post_mid_layers, self.final_attention))
                    if self.post_mid_layers:
                        _link_cute_megakernel_post_norm_layers((*self.post_mid_layers, self.final_attention))
                    self.final_ffn = _PreparedDraftSlicedFFN(
                        weights.draft.layers[last_idx],
                        scratch,
                        metadata,
                        pool,
                        shard=weights.shard,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.layer{last_idx}",
                        workspace=workspace,
                        head_rows=head_rows,
                        rows=rows,
                        active_per_row=active_per_row,
                        slice_start=start,
                        examples=examples,
                        pre_ffn_tap_weights=None,
                        defer_post=False,
                        policy=policy,
                    )
                else:
                    post_layers = []
                    for i in range(mid_idx + 1, len(weights.draft.layers)):
                        prev_obj = post_layers[-1] if post_layers else self.mid_ffn
                        prev_is_full_mega = bool(getattr(prev_obj, "cute_megakernel_full_layer", False))
                        prev_is_ffn_mega = bool(
                            getattr(prev_obj, "cute_megakernel", None) is not None and not prev_is_full_mega
                        )
                        post_layers.append(
                            PreparedLayer(
                                i,
                                weights.draft.layers[i],
                                None,
                                scratch,
                                metadata,
                                pool,
                                rotary,
                                shard=weights.shard,
                                mode="draft",
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{name}.layer{i}",
                                workspace=workspace,
                                carry=True,
                                defer_post=i + 1 < len(weights.draft.layers),
                                mla_compute_mode=mla_compute_mode,
                                window_metadata=self.window_metadata,
                                examples=examples,
                                policy=policy,
                                push_v2_peer_ptrs=push_v2_peer_ptrs,
                                prev_full_layer_mega=prev_is_full_mega,
                                prev_ffn_mega=prev_is_ffn_mega,
                            )
                        )
                    self.post_mid_layers = tuple(post_layers)
                    if self.post_mid_layers:
                        _link_fused_mhc_layers((self.mid_ffn, *self.post_mid_layers))
                        _link_cute_megakernel_post_norm_layers(self.post_mid_layers)
            elif split_final:
                last_idx = len(weights.draft.layers) - 1
                pre_layers = []
                for i, layer in enumerate(weights.draft.layers[:-1]):
                    pre_layers.append(
                        PreparedLayer(
                            i,
                            layer,
                            None,
                            scratch,
                            metadata,
                            pool,
                            rotary,
                            shard=weights.shard,
                            mode="draft",
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.layer{i}",
                            workspace=workspace,
                            carry=i > 0,
                            defer_post=True,
                            mla_compute_mode=mla_compute_mode,
                            window_metadata=self.window_metadata,
                            examples=examples,
                            policy=policy,
                            push_v2_peer_ptrs=push_v2_peer_ptrs,
                            prev_full_layer_mega=bool(
                                i > 0 and getattr(pre_layers[i - 1], "cute_megakernel_full_layer", False)
                            ),
                        )
                    )
                self.layers = tuple(pre_layers)
                prev_full_before_final = bool(
                    len(self.layers) > 0 and getattr(self.layers[-1], "cute_megakernel_full_layer", False)
                )
                prev_ffn_before_final = bool(
                    len(self.layers) > 0
                    and getattr(self.layers[-1], "cute_megakernel", None) is not None
                    and not prev_full_before_final
                )
                self.final_attention = _PreparedDraftFinalAttention(
                    last_idx,
                    weights.draft.layers[last_idx],
                    scratch,
                    metadata,
                    pool,
                    rotary,
                    shard=weights.shard,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{last_idx}",
                    workspace=workspace,
                    carry=last_idx > 0,
                    mla_compute_mode=mla_compute_mode,
                    window_metadata=self.window_metadata,
                    examples=examples,
                    policy=policy,
                    prev_full_layer_mega=prev_full_before_final,
                    prev_ffn_mega=prev_ffn_before_final,
                )
                _link_fused_mhc_layers((*self.layers, self.final_attention))
                _link_cute_megakernel_post_norm_layers((*self.layers, self.final_attention))
                self.final_ffn = _PreparedDraftSlicedFFN(
                    weights.draft.layers[last_idx],
                    scratch,
                    metadata,
                    pool,
                    shard=weights.shard,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{last_idx}",
                    workspace=workspace,
                    head_rows=head_rows,
                    rows=rows,
                    active_per_row=active_per_row,
                    slice_start=start,
                    examples=examples,
                    pre_ffn_tap_weights=tap_weights if tap_placement == "pre_mtp2_ffn" else None,
                    defer_post=False,
                    policy=policy,
                )
            else:
                draft_layers: list[PreparedLayer] = []
                for i, layer in enumerate(weights.draft.layers):
                    draft_layers.append(
                        PreparedLayer(
                            i,
                            layer,
                            None,
                            scratch,
                            metadata,
                            pool,
                            rotary,
                            shard=weights.shard,
                            mode="draft",
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.layer{i}",
                            workspace=workspace,
                            carry=i > 0,
                            defer_post=i + 1 < len(weights.draft.layers),
                            mla_compute_mode=mla_compute_mode,
                            window_metadata=self.window_metadata,
                            examples=examples,
                            policy=policy,
                            push_v2_peer_ptrs=push_v2_peer_ptrs,
                            prev_full_layer_mega=bool(
                                i > 0 and getattr(draft_layers[i - 1], "cute_megakernel_full_layer", False)
                            ),
                        )
                    )
                self.layers = tuple(draft_layers)
                _link_fused_mhc_layers(self.layers)
                _link_cute_megakernel_post_norm_layers(self.layers)
            all_attn_owners = tuple(
                owner
                for owner in (
                    *self.layers,
                    self.mid_attention,
                    *self.post_mid_layers,
                    self.final_attention,
                )
                if owner is not None
            )
            self.mma_pad_layouts = (
                mma_pad_layouts(
                    layer.attention
                    for layer in all_attn_owners
                    if getattr(layer, "attention", None) is not None
                )
                if policy is not None and policy.decode.mma_pad_once
                else ()
            )
            self._mma_pads = persistent_mma_pads(self.mma_pad_layouts, scratch.embedding.device)
            if tap_weights is not None:
                kv_page_key = f"layer{tap_weights.kv_source_layer}.latent_page"
                if kv_page_key not in pool.pages:
                    raise KeyError(f"GlobalKVTap requires read-only target KV page {kv_page_key!r}")
                self.global_kv_tap = PreparedGlobalKVTap(
                    tap_weights,
                    pool.pages[kv_page_key],
                    rotary,
                    eps=weights.config.text["rms_norm_eps"],
                    page_size=PAGE_TOKENS,
                    session=session,
                    name=f"{name}.global_kv_tap",
                    workspace=workspace,
                    max_rows=tap_max_rows,
                )
            else:
                self.global_kv_tap = None
            self.global_kv_index_state = global_kv_index_state

        self.head_hidden_pre_sliced = bool(
            self.logit_slice is not None
            and (
                self._tail_pre_indexed
                or (self.global_kv_tap is not None and self.tap_placement == "post_mtp2")
            )
        )
        all_layers = tuple(
            owner
            for owner in (
                *self.layers,
                self.mid_attention,
                *self.post_mid_layers,
                self.final_attention,
            )
            if owner is not None
        )
        self._needs_initial_selection_fill = any(
            getattr(getattr(layer, "attention", None), "ratio", 0)
            or getattr(getattr(layer, "attention", None), "dfly_indexed", False)
            for layer in all_layers
        )
        if backbone is not None and getattr(backbone, "_initial_pre_mix", None) is not None:
            self._initial_pre_mix = backbone._initial_pre_mix
        else:
            init_pm = torch.zeros((total_positions, 4), dtype=torch.float32, device=scratch.embedding.device)
            init_pm[:, 0].fill_(1)
            self._initial_pre_mix = persistent_copy(init_pm)
            record_numeric_tensor(self._initial_pre_mix)
        self.head_hidden = torch.zeros_like(scratch.hidden)
        self.logit_shape, self.logit_dtype = tuple(head_out.shape), head_out.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(head_local_out.shape), head_local_out.dtype
        record_numeric_tensor(weights.draft.norm)
        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        self.draft_head = head
        self.draft_columns = getattr(weights.draft, "draft_columns", None)
        local_logits = head_local_out
        if self.draft_columns is not None:
            if not vocabulary_parallel or local_logits.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError("trimmed draft_vocab requires vocabulary-parallel FP32/BF16 draft logits")
            local_logits = torch.empty(
                (local_logits.shape[0], self.draft_columns.numel()),
                dtype=local_logits.dtype,
                device=local_logits.device,
            )
        head_kwargs = {}
        if (
            weights.draft.draft_head is not None
            and policy is not None
            and policy.decode.draft_head_auto_act
            and int(head_scratch_in.shape[0]) > 8
        ):
            from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

            head_kwargs["activation_mode"] = "auto"
            if isinstance(head, NVFP4LinearWeight) and head.activation_global_scale is None:
                head = dataclasses.replace(
                    head,
                    activation_global_scale=_persistent_draft_head_act_scale(
                        head_scratch_in.device, policy.decode.draft_head_act_scale
                    ),
                )
        self.head = PreparedVocabularyProjection(
            head_scratch_in,
            head,
            local_logits,
            head_out,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            workspace=workspace,
            gather=not vocabulary_parallel,
            **head_kwargs,
        ).functional(session=session)
        if backbone is None:
            self.window_metadata.functional()
        register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None

    def run_backbone(self, metadata, *, precomputed_embedding=None, global_kv_indices=None):
        """Execute draft layers, optional global-KV tap, and final RMSNorm before the draft LM head."""
        if self.glue_pass2:
            metadata = dataclasses.replace(metadata, state_rows=torch.ops.flare.snapshot(metadata.state_rows))
        if precomputed_embedding is not None:
            embedding = precomputed_embedding
        elif self.host_rows is not None:
            embedding = self.host_rows(metadata.token_ids, metadata.live_counts[:1])
        else:
            embedding = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        incoming = (embedding[:, None, :].expand(-1, 4, -1).contiguous(),)
        indices = (
            self.window_metadata(metadata, emit_pre_mix=True)
            if (embedding.is_cuda and isinstance(self.window_metadata, AttentionIndices))
            else self.window_metadata(metadata)
        )
        if isinstance(indices, AttentionGeometry) and indices.pre_mix is not None:
            pre_mix = indices.pre_mix
        else:
            init_pm = getattr(self, "_initial_pre_mix", None)
            if init_pm is not None and init_pm.shape[0] == embedding.shape[0]:
                pre_mix = init_pm
            else:
                pre_mix = initial_mix(embedding.shape[0], embedding.device, functional=self.glue_pass2)
        if getattr(self, "_needs_initial_selection_fill", False):
            selection = (
                torch.full((embedding.shape[0], 512), -1, dtype=torch.int32, device=embedding.device),
                None,
                None,
            )
        else:
            selection = (None, None, None)
        mma_pads = (
            self._mma_pads
            if self._mma_pads is not None
            else allocate_mma_pads(self.mma_pad_layouts, embedding.device)
        )
        layer_kw = {} if mma_pads is None else {"mma_pads": mma_pads}
        for layer in self.layers:
            incoming, pre_mix, _, selection = layer(incoming, pre_mix, metadata, indices, selection, **layer_kw)

        batch = int(metadata.starts.numel())
        logit_slice = getattr(self, "logit_slice", None)
        tap = getattr(self, "global_kv_tap", None)
        tap_placement = getattr(self, "tap_placement", "post_mtp2")
        eps = float(self.weights.config.text["rms_norm_eps"])
        draft_norm_w = self.weights.draft.norm
        idx_state = getattr(self, "global_kv_index_state", None)
        has_tap_indices = global_kv_indices is not None or idx_state is not None

        if self.mid_attention is not None:
            mid_attended, mid_residual, mid_post, mid_comb, mid_attn_mix, _, selection = self.mid_attention(
                incoming, pre_mix, metadata, indices, selection, **layer_kw
            )
            mid_tap_ctx = (
                (tap, metadata.positions, metadata.starts, metadata.page_table, global_kv_indices, idx_state)
                if (tap is not None and has_tap_indices and tap_placement == "pre_mtp1_ffn")
                else None
            )
            mid_out, pre_mix = self.mid_ffn(
                mid_attended,
                mid_residual,
                mid_post,
                mid_comb,
                mid_attn_mix,
                metadata,
                pre_ffn_tap_ctx=mid_tap_ctx,
            )
            incoming = mid_out if self.mid_ffn.defer_post else (mid_out,)
            for layer in self.post_mid_layers:
                incoming, pre_mix, _, selection = layer(incoming, pre_mix, metadata, indices, selection, **layer_kw)

        if self.final_attention is not None:
            attended, residual, post, comb, attn_mix, _, selection = self.final_attention(
                incoming, pre_mix, metadata, indices, selection, **layer_kw
            )
            if self._tail_pre_indexed:
                start, stop = logit_slice
                slice_idx = metadata.sample_indices.view(batch, -1)[:, start:stop].reshape(-1)
                attended, residual, post, comb, attn_mix = _slice_draft_tail_inputs(
                    slice_idx, attended, residual, post, comb, attn_mix
                )
                tap_positions = metadata.positions[slice_idx]
            else:
                # Rows entering final_ffn are in raw order when not pre-indexed.
                tap_positions = metadata.positions
            final_tap_ctx = (
                (tap, tap_positions, metadata.starts, metadata.page_table, global_kv_indices, idx_state)
                if (tap is not None and has_tap_indices and tap_placement == "pre_mtp2_ffn")
                else None
            )
            residual, next_mix = self.final_ffn(
                attended,
                residual,
                post,
                comb,
                attn_mix,
                metadata,
                pre_ffn_tap_ctx=final_tap_ctx,
            )
            if not self._tail_pre_indexed:
                residual = residual[metadata.sample_indices]
                next_mix = next_mix[metadata.sample_indices]
                tap_positions = metadata.positions[metadata.sample_indices]
            if tap is not None and has_tap_indices and tap_placement == "post_mtp2":
                k_sel = (
                    int(global_kv_indices.shape[1])
                    if global_kv_indices is not None
                    else int(idx_state.indices.shape[1])
                )
                if residual.is_cuda and tap._can_use_fused_draft_tail(int(residual.shape[0]), k_sel):
                    head_input, hidden = tap.forward_fused_draft_tail(
                        residual,
                        next_mix,
                        draft_norm_weight=draft_norm_w,
                        positions=tap_positions,
                        starts=metadata.starts,
                        page_table=metadata.page_table,
                        selected_indices=global_kv_indices,
                        index_table=None if global_kv_indices is not None else idx_state.indices,
                        state_rows=None if global_kv_indices is not None else metadata.state_rows,
                    )
                    return head_input.view(batch, -1, head_input.shape[-1]), hidden
                head_input = (residual.float() * next_mix[:, :, None]).sum(1).bfloat16()
                kv_idx = global_kv_indices if global_kv_indices is not None else idx_state.load(metadata.state_rows)
                head_input = head_input + tap(
                    head_input,
                    positions=tap_positions,
                    starts=metadata.starts,
                    page_table=metadata.page_table,
                    selected_indices=kv_idx,
                )
                hidden = _fast_rmsnorm_cuda(head_input, draft_norm_w, eps) if head_input.is_cuda else None
                if hidden is None:
                    hidden = torch.empty_like(head_input)
                    normalize(head_input, draft_norm_w, hidden, eps)
                return head_input.view(batch, -1, head_input.shape[-1]), hidden
            head_input, hidden = _draft_collapse_and_rmsnorm(residual, next_mix, draft_norm_w, eps)
            return head_input.view(batch, -1, head_input.shape[-1]), hidden

        residual, = incoming
        if tap is not None and tap_placement == "post_mtp2":
            if logit_slice is not None:
                start, stop = logit_slice
                sel_idx = metadata.sample_indices.view(batch, -1)[:, start:stop].reshape(-1)
            else:
                sel_idx = metadata.sample_indices
            res_sel = residual[sel_idx]
            mix_sel = pre_mix[sel_idx]
            tap_positions = metadata.positions[sel_idx]
            if has_tap_indices:
                k_sel = (
                    int(global_kv_indices.shape[1])
                    if global_kv_indices is not None
                    else int(idx_state.indices.shape[1])
                )
                if res_sel.is_cuda and tap._can_use_fused_draft_tail(int(res_sel.shape[0]), k_sel):
                    head_input, hidden = tap.forward_fused_draft_tail(
                        res_sel,
                        mix_sel,
                        draft_norm_weight=draft_norm_w,
                        positions=tap_positions,
                        starts=metadata.starts,
                        page_table=metadata.page_table,
                        selected_indices=global_kv_indices,
                        index_table=None if global_kv_indices is not None else idx_state.indices,
                        state_rows=None if global_kv_indices is not None else metadata.state_rows,
                    )
                    return head_input.view(batch, -1, head_input.shape[-1]), hidden
                head_input = (res_sel.float() * mix_sel[:, :, None]).sum(1).bfloat16()
                kv_idx = global_kv_indices if global_kv_indices is not None else idx_state.load(metadata.state_rows)
                head_input = head_input + tap(
                    head_input,
                    positions=tap_positions,
                    starts=metadata.starts,
                    page_table=metadata.page_table,
                    selected_indices=kv_idx,
                )
                hidden = _fast_rmsnorm_cuda(head_input, draft_norm_w, eps) if head_input.is_cuda else None
                if hidden is None:
                    hidden = torch.empty_like(head_input)
                    normalize(head_input, draft_norm_w, hidden, eps)
                return head_input.view(batch, -1, head_input.shape[-1]), hidden
            head_input, hidden = _draft_collapse_and_rmsnorm(res_sel, mix_sel, draft_norm_w, eps)
            return head_input.view(batch, -1, head_input.shape[-1]), hidden

        slice_range = None
        if logit_slice is not None:
            start, stop = logit_slice
            if batch <= 0 or metadata.sample_indices.numel() % batch != 0:
                raise ValueError(
                    f"sample_indices length {metadata.sample_indices.numel()} is not divisible by rows {batch}"
                )
            block = metadata.sample_indices.numel() // batch
            slice_range = (start, stop, block)
        head_hidden, hidden = collapse_rmsnorm(
            residual,
            pre_mix,
            draft_norm_w,
            eps,
            indices=metadata.sample_indices,
            write_unnormed=True,
            slice_range=slice_range,
        )
        return head_hidden.view(batch, -1, head_hidden.shape[-1]), hidden

    def run_head(self, head_input):
        """Project normalized draft hidden states through the draft LM head."""
        logits = self.head(head_input)
        if self.draft_columns is not None:
            full = torch.full(
                (logits.shape[0], self.local_logit_shape[1]),
                DRAFT_FILL,
                dtype=logits.dtype,
                device=logits.device,
            )
            logits = full.index_copy(1, self.draft_columns, logits)
        return logits

    def __call__(self, metadata, *, precomputed_embedding=None, global_kv_indices=None):
        head_hidden, head_input = self.run_backbone(
            metadata,
            precomputed_embedding=precomputed_embedding,
            global_kv_indices=global_kv_indices,
        )
        batch = int(metadata.starts.numel())
        features = {
            "head_hidden": head_hidden,
            "normed_hidden": head_input.view(batch, -1, head_input.shape[-1]),
        }
        return self.run_head(head_input), None, features

