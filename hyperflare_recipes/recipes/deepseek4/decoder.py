# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vision-aware routed experts and non-lagged manifold hyperconnections."""

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dspark import PreparedFeedbackCapture
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.expert_overlap import (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    ConcurrentSharedExpert,
    SharedExpertScheduleTrial,
    bind_shared_expert_schedule,
    build_moe_schedule_trial,
    child_plans_digest,
    collect_shared_expert_schedule_plans,
    default_shared_expert_schedule,
    make_shared_expert_schedule_key,
    register_shared_expert_schedule_target,
    schedule_launch_order,
    session_autotune_enabled,
    weight_format_signature,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mhc import (
    MHCScratch,
    MHCWeights,
    PreparedMHC,
    PreparedMHCHead,
    PreparedMHCPost,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.rotary import CompressedRotary as Rotary
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionIndices, AttentionScratch, PreparedAttention


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    residual: torch.Tensor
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
    head_residual: torch.Tensor
    collapsed: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    def rows(self, tokens, samples):
        def select(value, count):
            if isinstance(value, torch.Tensor):
                return value[:count]
            return type(value)(*(select(getattr(value, f.name), count) for f in fields(value)))
        sampled = ("head_residual", "collapsed", "hidden", "local_logits", "logits")
        return type(self)(*(select(getattr(self, f.name), samples if f.name in sampled else tokens)
                            for f in fields(self)))

    @classmethod
    def allocate(cls, tokens, samples, world, device, *, blocks=8192, experts=256, top_k=6):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)
        return cls(zeros(tokens, 4096), zeros(tokens, 4, 4096),
            MHCScratch.allocate(tokens, 4096, device), MHCScratch.allocate(tokens, 4096, device),
            AttentionScratch.allocate(tokens, world, device, blocks=blocks), zeros(tokens, 4096),
            MLPScratch.allocate(tokens, 4096, 2048 // world, device), zeros(tokens, experts, dtype=torch.float32),
            RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            zeros(tokens, 4096), zeros(tokens, 4096), zeros(tokens, 4096), zeros(samples, 4, 4096),
            zeros(samples, 4096), zeros(samples, 4096), zeros(samples, 129280 // world), zeros(samples, 129280))



class PreparedRouting:
    def __init__(self, weights, scratch, metadata, *, mode, session, name):
        self.token_experts = weights.token_experts
        self.prefill = mode == "prefill"
        self.image_mask = self.prefill and weights.token_experts is None
        mask = torch.zeros(metadata.token_ids.shape, dtype=torch.bool, device=metadata.token_ids.device)
        self.text = (None if weights.token_experts is not None else PreparedRouter(
            scratch.router_logits, scratch.router, session=session, name=name + ".text",
            score_func="sqrtsoftplus", renormalize=True, routed_scaling_factor=1.5,
            correction_bias=weights.correction,
            image_correction_bias=weights.vision_correction if self.image_mask else None,
            image_mask=mask if self.image_mask else None,
            num_valid_tokens=metadata.live_counts[:1]).functional(session=session))
        self.vision = None
        if self.prefill and self.text is None:
            routes = RouterScratch.allocate(scratch.router_logits.shape[0], scratch.router_logits.device,
                                            experts=scratch.router_logits.shape[1], top_k=6)
            self.vision = PreparedRouter(scratch.router_logits, routes, session=session, name=name + ".vision",
                score_func="sqrtsoftplus", renormalize=True, routed_scaling_factor=1.5,
                correction_bias=weights.vision_correction,
                num_valid_tokens=metadata.live_counts[:1]).functional(session=session)

    def __call__(self, logits, metadata):
        tokens = metadata.token_ids
        live = metadata.live_counts[:1]
        if self.text is not None:
            routes = self.text(logits, image_mask=tokens >= 129280 if self.image_mask else None,
                               num_valid_tokens=live)
        else:
            ids = self.token_experts[tokens.clamp(0, 129279)]
            selected = F.softplus(logits).sqrt().gather(1, ids.long())
            weights = selected / selected.sum(-1, keepdim=True) * 1.5
            routes = RouterScratch(torch.zeros_like(weights), ids, weights)
        if self.vision is not None:
            vision = self.vision(logits, num_valid_tokens=live)
            image = tokens[:, None] >= 129280
            routes = RouterScratch(routes.selected_logits, torch.where(image, vision.ids, routes.ids),
                                   torch.where(image, vision.weights, routes.weights))
        if self.prefill:
            routes = RouterScratch(routes.selected_logits,
                torch.where(metadata.positions[:, None] >= 0, routes.ids, -1), routes.weights)
        return routes


class _ExpertReduction(PreparedAllReduce):
    """Reuse the final routed temporary after its last independent consumer."""

    def __call__(self, source, output=None, *, dependencies=(), addend=None, live_rows=None):
        disjoint = (
            addend is not None
            and not torch.compiler.is_compiling()
            and source is not addend
            and source.untyped_storage() is not addend.untyped_storage()
        )
        if (
            disjoint
            and not self.fused_addend
            and not self.dynamic_live_rows
            and self.output is None
            and output is None
            and source.is_contiguous()
            and (self.output_layout is None or source.stride() == self.output_layout[1])
            and source.shape == addend.shape
            and source.dtype == addend.dtype
        ):
            if self.single:
                return torch.add(source, addend, out=source)
            # The collective still needs disjoint input and output buffers.
            torch.add(source, addend, out=source)
            addend = None
        return super().__call__(
            source, output, dependencies=dependencies, addend=addend, live_rows=live_rows
        )


class PreparedLayer:
    def __init__(
        self,
        index,
        weights,
        scratch,
        metadata,
        pool,
        rotary,
        *,
        shard,
        mode,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        carry,
        defer_post,
        visible=None,
        indices=None,
        examples=None,
        tune_overlap: bool = True,
    ):
        s, text = scratch, pool.config.text
        self.carry = carry
        options = {
            "rms_eps": text["rms_norm_eps"],
            "norm_eps": text["rms_norm_eps"],
            "hc_eps": text["hc_eps"],
            "sinkhorn_iters": text["hc_sinkhorn_iters"],
        }

        def mhc_weights(kind, norm):
            r = weights.residual
            return MHCWeights(
                r[f"hc_{kind}_fn"], r[f"hc_{kind}_scale"], r[f"hc_{kind}_base"], r[norm + ".weight"]
            )

        incoming = (s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (s.residual,)
        self.attention_hc = PreparedMHC(
            incoming,
            mhc_weights("attn", "attn_norm"),
            s.attention_hc,
            session=session,
            name=name + ".attn_hc",
            workspace=workspace,
            max_rows_per_call=2048 if mode == "prefill" and carry else None,
            **options,
        ).functional()
        self.attention = PreparedAttention(
            index,
            weights.attention,
            s.attention_hc.normalized,
            s.attention,
            metadata,
            pool,
            rotary,
            mode=mode,
            world=shard.world_size,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            visible=visible,
            indices=indices,
            examples=examples,
        )
        self.attention_reduce = PreparedAllReduce(
            s.attention.output,
            s.attention_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".attention_reduce",
        ).functional(session=session)
        self.ffn_hc = PreparedMHC(
            (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
            mhc_weights("ffn", "ffn_norm"),
            s.ffn_hc,
            session=session,
            name=name + ".ffn_hc",
            workspace=workspace,
            max_rows_per_call=2048 if mode == "prefill" else None,
            **options,
        ).functional()
        ffn = weights.experts
        self.router_projection = UnquantizedProjection(
            s.ffn_hc.normalized,
            ffn.router,
            s.router_logits,
            session=session,
            name=name + ".router",
        ).functional(session=session)
        self.router = PreparedRouting(ffn, s, metadata, mode=mode, session=session, name=name + ".route")
        self.experts = PreparedRoutedExperts(
            s.ffn_hc.normalized,
            ffn.experts,
            s.router.ids,
            s.router.weights,
            s.routed,
            session=session,
            name=name + ".experts",
            workspace=workspace,
        )
        self.shared = PreparedMLP(
            s.ffn_hc.normalized,
            ffn.shared,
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
        self._tokens = int(s.ffn_hc.normalized.shape[0])
        self._hidden = int(s.ffn_hc.normalized.shape[1])
        self._device = s.ffn_hc.normalized.device
        self._mode = str(mode)
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        overlap = self._tokens >= 2048 if mode == "prefill" else self._tokens <= 256
        default_defer = mode == "prefill" or self._tokens <= 8
        if overlap and self.router.text is not None and workspace.overlap:
            parallel_plans = (self.router_projection.plan, self.router.text.plan, self.experts.plan)
            if self.router.vision is not None:
                parallel_plans += (self.router.vision.plan,)
            self._overlap_owner = ConcurrentSharedExpert(
                self.shared,
                parallel_plans=parallel_plans,
                session=session,
                workspace=workspace,
                defer_launch=default_defer,
            )
        self.experts.functional(session=session)
        if self._overlap_owner is None:
            self.shared.functional(session=session)
        else:
            self._overlap_owner.functional(session=session)
        self.mlp_reduce = _ExpertReduction(
            s.mlp_partial,
            s.mlp_output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".mlp_reduce",
            has_addend=True,
        ).functional(session=session)
        if self._overlap_owner is not None:
            is_offloaded = (
                getattr(ffn.experts, "_is_offloaded_layer_scales", False)
                or getattr(self.experts, "_is_offloaded_layer_scales", False)
                or getattr(self.experts, "_is_tiered_routed_experts", False)
            )
            default_schedule = default_shared_expert_schedule(overlap=True, defer_launch=default_defer)
            register_schedule = bool(
                tune_overlap and mode != "prefill" and self._tokens <= 256
                and session_autotune_enabled(session) and not is_offloaded
            )
            bind_shared_expert_schedule(self, default_schedule, release_unused_owner=not register_schedule)
            if register_schedule:
                schedule_key = make_shared_expert_schedule_key(
                    hidden=self._hidden,
                    sh_intermediate=int(s.shared.intermediate.shape[-1]),
                    rows=self._tokens,
                    device=self._device,
                    routed_signature={
                        "recipe": "deepseek4",
                        "cls": "PreparedLayer",
                        "mode": self._mode,
                        "num_experts": int(ffn.experts.num_experts),
                        "top_k": int(s.router.ids.shape[1]),
                        "routed_intermediate": int(ffn.experts.intermediate_size),
                        "world_size": int(shard.world_size),
                        "default_defer": bool(default_defer),
                        "shared_supports_residual": bool(getattr(self.shared, "supports_residual", False)),
                        "fuse_residual": not getattr(self.mlp_reduce, "fused_addend", False),
                        "swiglu_limit": None if text["swiglu_limit"] is None else float(text["swiglu_limit"]),
                        "experts_format": weight_format_signature(ffn.experts),
                        "shared_gate_up_format": weight_format_signature(getattr(ffn.shared, "gate_up", None)),
                        "shared_down_format": weight_format_signature(getattr(ffn.shared, "down", None)),
                        "router_dtype": str(ffn.router.dtype),
                        "correction_dtype": None if ffn.correction is None else str(ffn.correction.dtype),
                    },
                )
                register_shared_expert_schedule_target(
                    session,
                    key=schedule_key,
                    default_schedule=default_schedule,
                    make_trial=self._build_schedule_trial,
                    apply_schedule=self.apply_shared_expert_schedule,
                    plan_signature=self._schedule_plan_digest,
                )
        self.post = (
            None
            if defer_post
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

        if self.post is not None:
            self.post.functional()

    def _require_schedule_inputs(self, num_valid_tokens):
        if self.router.text is None:
            raise ValueError("PreparedLayer._run_schedule requires a prepared text router")
        if num_valid_tokens is None:
            raise ValueError("PreparedLayer._run_schedule requires num_valid_tokens")

    def _run_ffn(
        self,
        normalized,
        *,
        overlap,
        launch_order,
        metadata=None,
        num_valid_tokens=None,
        fuse_residual: bool = False,
        use_text_router: bool = False,
    ):
        if use_text_router:
            self._require_schedule_inputs(num_valid_tokens)
        pending = None if overlap is None else overlap.start(normalized, launch_order=launch_order)
        logits = self.router_projection(normalized)
        if use_text_router:
            routes = self.router.text(logits, num_valid_tokens=num_valid_tokens)
        else:
            routes = self.router(logits, metadata)
        routed = self.experts(normalized, routes.ids, routes.weights)
        if pending is None and fuse_residual and getattr(self.shared, "supports_residual", False):
            return self.shared(normalized, residual=routed)
        shared = (
            self.shared(normalized) if pending is None
            else overlap.finish(pending, routed, launch_order=launch_order)
        )
        return routed, shared

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        bind_shared_expert_schedule(self, schedule)

    def _run_schedule(
        self,
        source,
        *,
        schedule: str,
        num_valid_tokens: torch.Tensor,
        fuse_residual: bool = False,
    ):
        self._require_schedule_inputs(num_valid_tokens)
        launch_order = schedule_launch_order(schedule)
        overlap = None if launch_order is None else self._overlap_owner
        if launch_order is not None and overlap is None:
            raise ValueError(
                f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner"
            )
        return self._run_ffn(
            source,
            overlap=overlap,
            launch_order=launch_order,
            num_valid_tokens=num_valid_tokens,
            fuse_residual=fuse_residual,
            use_text_router=True,
        )

    def _schedule_plans(self):
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_projection,
            router_role="router",
            router=self.router.text,
            experts=self.experts,
            shared=self.shared,
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self,
            tokens=self._tokens,
            hidden=self._hidden,
            device=self._device,
            plans=self._schedule_plans(),
            has_num_valid_tokens=True,
            live_arg_name="num_valid_tokens",
            signature_kind="decode",
            run_kwargs={"fuse_residual": not getattr(self.mlp_reduce, "fused_addend", False)},
        )

    def __call__(self, incoming, metadata, indices):
        residual, post, comb, source = self.attention_hc(*incoming)
        attended, records = self.attention(source, metadata, indices)
        attended = self.attention_reduce(attended)
        residual, post, comb, normalized = self.ffn_hc(attended, residual, post, comb)
        ffn_out = self._run_ffn(
            normalized,
            overlap=self.concurrent_shared,
            launch_order=None,
            metadata=metadata,
            fuse_residual=not getattr(self.mlp_reduce, "fused_addend", False),
        )
        if isinstance(ffn_out, tuple):
            routed, shared = ffn_out
            output = self.mlp_reduce(routed, addend=shared)
        else:
            output = ffn_out if self.mlp_reduce.single else self.mlp_reduce(ffn_out)
        if self.post is None:
            return (output, residual, post, comb), records
        result = self.post(output, residual, post, comb, torch.empty_like(residual))
        return result, records


class PreparedDecoder:
    sample: bool = True

    def __init__(
        self,
        weights,
        vision,
        scratch,
        metadata,
        pool,
        *,
        mode,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name,
        workspace,
        scoring=None,
        examples=None,
        sample=True,
        tune_overlap: bool = True,
    ):
        if not sample and mode != "prefill":
            raise ValueError("DeepSeek V4 non-sampling decoder requires prefill mode")
        self.weights, self.scratch, self.pool = weights, scratch, pool
        self.mode, self.vision = mode, vision
        self.sample = bool(sample)
        self.aux_layers = () if weights.draft is None else weights.config.draft.target_layers
        self.feedback = (PreparedFeedbackCapture(metadata, len(self.aux_layers) * 4096,
            compact_prefill=mode == "prefill") if self.aux_layers else None)
        feedback_rows = min(128, metadata.token_ids.numel()) if mode == "prefill" else metadata.token_ids.numel()
        self.auxiliary = (None if self.feedback is None else torch.empty(
            (feedback_rows, len(self.aux_layers) * 4096), dtype=torch.bfloat16, device=scratch.embedding.device))
        safe_tokens = torch.zeros_like(metadata.token_ids)
        self.embedding = PreparedEmbedding(
            weights.embedding,
            safe_tokens,
            scratch.embedding,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=name + ".embedding",
        ).functional(session=session, dynamic_inputs=True)
        self.rotary = Rotary(weights.config, scratch.embedding.device)
        self.layers, carry = [], False
        visible = None if vision is None or mode != "prefill" else vision.visible(metadata)
        self.indices = AttentionIndices(
            metadata, mode=mode, tokens=metadata.token_ids.numel(), visible=visible
        )
        for index, layer in enumerate(weights.layers):
            defer = index + 1 < len(weights.layers) and index not in self.aux_layers
            self.layers.append(
                PreparedLayer(
                    index,
                    layer,
                    scratch,
                    metadata,
                    pool,
                    self.rotary,
                    shard=weights.shard,
                    mode=mode,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{index}",
                    workspace=workspace,
                    carry=carry,
                    defer_post=defer,
                    visible=visible,
                    indices=self.indices,
                    examples=examples,
                    tune_overlap=tune_overlap,
                )
            )
            carry = defer
        if self.sample:
            self.collapse = PreparedMHCHead(
                scratch.head_residual,
                weights.head_mix,
                scratch.collapsed,
                rms_eps=weights.config.text["rms_norm_eps"],
                hc_eps=weights.config.text["hc_eps"],
                session=session,
                name=name + ".collapse",
            ).functional()
            self.norm = PreparedRMSNorm(
                scratch.collapsed,
                weights.norm,
                scratch.hidden,
                eps=weights.config.text["rms_norm_eps"],
                session=session,
                name=name + ".norm",
            ).functional()
        else:
            self.collapse = self.norm = None
        self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
            vocabulary=129280, session=session, coordinator=coordinator, name=name + ".prompt")
        self.score_collapse = None if self.scoring is None else PreparedMHCHead(scratch.residual,
            weights.head_mix, scratch.embedding, rms_eps=weights.config.text["rms_norm_eps"],
            hc_eps=weights.config.text["hc_eps"], session=session, name=name + ".prompt_collapse").functional()
        self.score_norm = None if self.scoring is None else PreparedRMSNorm(scratch.embedding,
            weights.norm, scratch.embedding, eps=weights.config.text["rms_norm_eps"], session=session,
            name=name + ".prompt_norm").functional()
        self.head = (
            PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                workspace=workspace,
            ).functional(session=session)
            if self.sample
            else None
        )
        self.indices.functional()

    def release_outputs(self):
        self.scratch = self.auxiliary = None

    def __call__(self, metadata):
        m = metadata
        embedding = self.embedding(token_ids=m.token_ids.clamp(0, 129279), num_rows=m.live_counts[:1])
        if self.vision is not None and self.mode == "prefill":
            self.vision.inject(m, embedding)
        residual = embedding[:, None, :].expand(-1, 4, -1).clone()
        visible = None if self.vision is None or self.mode != "prefill" else self.vision.visible(m)
        indices = self.indices(m, visible=visible)
        capture = None if self.feedback is None else self.feedback.begin(m)
        records = []
        incoming = (residual,)
        for index, layer in enumerate(self.layers):
            result, record = layer(incoming, m, indices)
            records.append(record)
            incoming = result if isinstance(result, tuple) else (result,)
            if index in self.aux_layers:
                self.feedback(capture, result, self.aux_layers.index(index) * 4096)
        residual = result
        if self.scoring is not None:
            self.scoring(self.score_norm(self.score_collapse(residual)))
        if not self.sample:
            return None, None, None if capture is None else capture[0], tuple(records)
        hidden = self.norm(self.collapse(residual[m.sample_indices]))
        return hidden, self.head(hidden), None if capture is None else capture[0], tuple(records)

    def commit(self, counts, records, metadata):
        for layer, record in zip(self.layers, records, strict=True):
            layer.attention.commit(counts, record, metadata)
