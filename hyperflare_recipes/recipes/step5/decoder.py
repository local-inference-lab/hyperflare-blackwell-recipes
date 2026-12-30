# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Step-5 layers with FP32 residuals, expert overlap, and vocabulary sharding."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
)
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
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
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionScratch, PreparedAttention


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    residual: torch.Tensor
    attention: AttentionScratch
    dense: MLPScratch
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    experts: torch.Tensor
    partial: torch.Tensor
    reduced: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, context, device):
        c = config.text

        def zeros(rows, columns, dtype=torch.bfloat16):
            return torch.zeros((rows, columns), dtype=dtype, device=device)

        width = config.vocabulary_partition(shard)[2]
        embedding, local_embedding = zeros(tokens, config.hidden), zeros(tokens, config.hidden // shard.world_size)
        normalized, residual = zeros(tokens, config.hidden), zeros(tokens, config.hidden, torch.float32)
        reduced = zeros(tokens, config.hidden, torch.float32)
        attention = AttentionScratch.allocate(config, shard, tokens, context, device, requests=samples)
        dense = MLPScratch.allocate(tokens, config.hidden, c["intermediate_size"] // shard.world_size, device)
        shared = MLPScratch.allocate(tokens, config.hidden, c["share_expert_dim"] // shard.world_size, device)
        router_logits = zeros(tokens, c["moe_num_experts"], torch.float32)
        router = RouterScratch.allocate(tokens, device, experts=c["moe_num_experts"], top_k=c["moe_top_k"])
        experts = zeros(tokens, config.hidden)
        partial = zeros(tokens, config.hidden, torch.float32)
        return cls(
            embedding, local_embedding, normalized, residual, attention, dense, shared,
            router_logits, router, experts, partial, reduced, zeros(samples, config.hidden),
            zeros(samples, width), zeros(samples, config.vocabulary),
        )

    def rows(self, tokens, samples):
        return type(self)(*(getattr(self, field).rows(tokens) if field in ("attention", "dense", "shared", "router")
            else getattr(self, field)[:samples if field in ("hidden", "local_logits", "logits") else tokens]
            for field in self.__dataclass_fields__))


class PreparedFeedForward(torch.nn.Module):
    def __init__(self, layer, weights, config, scratch, *, runtime, coordinator, session, name, workspace, overlap,
                 reduce_output=True, activation_mode="auto", num_valid_tokens=None,
                 prefill: bool = False, tune_overlap: bool = True):
        super().__init__()
        source = scratch.normalized
        self._tokens = int(source.shape[0])
        self._hidden = int(source.shape[1])
        self._device = source.device
        self._prefill = bool(prefill)
        self._activation_mode = str(activation_mode)
        self._has_num_valid_tokens = weights.experts is not None and num_valid_tokens is not None
        self.dynamic_valid_tokens = self._has_num_valid_tokens
        self._overlap_owner = None
        self._overlap_finalized = False
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        self._schedule_handle = None

        c = config.text
        routed = weights.experts is not None
        mlp_scratch = scratch.shared if routed else scratch.dense
        swiglu_limit = c["swiglu_limits_shared" if routed else "swiglu_limits"][layer]
        self.mlp = PreparedMLP(
            source, weights.mlp, mlp_scratch.gate_up, mlp_scratch.intermediate, mlp_scratch.output,
            session=session, name=name + ".shared" if routed else name + ".dense", workspace=workspace,
            swiglu_limit=swiglu_limit, round_silu=False, clamp_after_silu=True, activation_mode=activation_mode,
        )
        self.experts = self.router_projection = self.router = None
        if routed:
            self.router_projection = UnquantizedProjection(
                source, weights.router, scratch.router_logits, session=session, name=name + ".router"
            )
            self.router = PreparedRouter(
                scratch.router_logits, scratch.router, session=session, name=name + ".route",
                score_func="sigmoid", renormalize=True, routed_scaling_factor=c["moe_router_scaling_factor"],
                correction_bias=weights.correction, num_valid_tokens=num_valid_tokens,
            )
            self.experts = PreparedRoutedExperts(
                source, weights.experts, scratch.router.ids, scratch.router.weights,
                scratch.experts, session=session, name=name + ".experts", workspace=workspace,
                router_plan=self.router.plan,
            )
            if overlap and self._tokens <= 256:
                self._overlap_owner = ConcurrentSharedExpert(
                    self.mlp, parallel_plans=(self.router_projection.plan, self.router.plan, self.experts.plan),
                    session=session, workspace=workspace,
                )
                bind_shared_expert_schedule(self, default_shared_expert_schedule(overlap=True, defer_launch=False),
                    release_unused_owner=False)
                sh_intermediate = int(mlp_scratch.intermediate.shape[-1])

                def finalize_overlap():
                    if self._overlap_finalized:
                        return
                    self._overlap_finalized = True
                    # The routed expert finalizer binds the selected kernel before this callback.
                    binding = getattr(self.experts, "binding", None)
                    default_defer = self._tokens <= 2 and binding is not None and binding.implementation == "micro"
                    default_schedule = default_shared_expert_schedule(overlap=True, defer_launch=default_defer)
                    is_offloaded = (
                        getattr(weights.experts, "_is_offloaded_layer_scales", False)
                        or getattr(self.experts, "_is_offloaded_layer_scales", False)
                        or getattr(self.experts, "_is_tiered_routed_experts", False)
                    )
                    register_schedule = bool(tune_overlap and session_autotune_enabled(session) and not is_offloaded)
                    bind_shared_expert_schedule(self, default_schedule, release_unused_owner=not register_schedule)
                    if not register_schedule or self._schedule_handle is not None:
                        return
                    schedule_key = make_shared_expert_schedule_key(
                        hidden=self._hidden, sh_intermediate=sh_intermediate, rows=self._tokens, device=self._device,
                        routed_signature={
                            "recipe": "step5",
                            "cls": "PreparedFeedForward",
                            "prefill": self._prefill,
                            "num_experts": int(c["moe_num_experts"]),
                            "top_k": int(c["moe_top_k"]),
                            "routed_intermediate": int(weights.experts.intermediate_size),
                            "default_defer": bool(default_defer),
                            "has_num_valid_tokens": self._has_num_valid_tokens,
                            "activation_mode": self._activation_mode,
                            "routed_scaling_factor": float(c["moe_router_scaling_factor"]),
                            "swiglu_limit_shared": None if swiglu_limit is None else float(swiglu_limit),
                            "experts_format": weight_format_signature(weights.experts),
                            "shared_gate_up_format": weight_format_signature(getattr(weights.mlp, "gate_up", None)),
                            "shared_down_format": weight_format_signature(getattr(weights.mlp, "down", None)),
                            "router_dtype": str(weights.router.dtype),
                            "correction_dtype": None if weights.correction is None else str(weights.correction.dtype),
                        },
                    )
                    self._schedule_handle = register_shared_expert_schedule_target(
                        session, key=schedule_key, default_schedule=default_schedule,
                        make_trial=self._build_schedule_trial, apply_schedule=self.apply_shared_expert_schedule,
                        plan_signature=self._schedule_plan_digest,
                    )

                # PreparedRoutedExperts.__init__ registers _bind (setting binding), while
                # experts.functional() registers _finalize_functional (clearing binding = None).
                register_finalizer(session, finalize_overlap, workspace=workspace)
                self._overlap_owner.functional(session=session)
            else:
                self.mlp.functional(session=session)
            self.router_projection.functional(session=session)
            self.router.functional(session=session)
            self.experts.functional(session=session)
        else:
            self.mlp.functional(session=session)
        self.reduction = (
            PreparedAllReduce(
                scratch.partial, scratch.reduced, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".reduce",
            ).functional(session=session)
            if reduce_output else None
        )

    @property
    def concurrent(self):
        return self.concurrent_shared

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        bind_shared_expert_schedule(self, schedule)

    def _schedule_plans(self):
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_projection, router_role="router", router=self.router,
            experts=self.experts, shared=self.mlp,
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self, tokens=self._tokens, hidden=self._hidden, device=self._device, plans=self._schedule_plans(),
            has_num_valid_tokens=self._has_num_valid_tokens, live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._prefill else "decode",
        )

    def _run_routed_and_shared(self, hidden, *, overlap, launch_order, num_valid_tokens=None):
        pending = overlap.start(hidden, launch_order=launch_order) if overlap is not None else None
        routes = self.router(self.router_projection(hidden), num_valid_tokens=num_valid_tokens)
        routed = self.experts(hidden, routes.ids, routes.weights)
        shared = (
            self.mlp(hidden)
            if overlap is None
            else overlap.finish(pending if pending is not None else hidden, routed, launch_order=launch_order)
        )
        return routed, shared

    def _run_schedule(self, source, *, schedule: str, num_valid_tokens: torch.Tensor | None = None):
        if self.experts is None:
            raise ValueError("PreparedFeedForward._run_schedule requires routed experts")
        if self._has_num_valid_tokens and num_valid_tokens is None:
            raise ValueError("PreparedFeedForward._run_schedule requires num_valid_tokens")
        launch_order = schedule_launch_order(schedule)
        overlap = None if launch_order is None else self._overlap_owner
        if launch_order is not None and overlap is None:
            raise ValueError(f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner")
        return self._run_routed_and_shared(source, overlap=overlap, launch_order=launch_order,
                                           num_valid_tokens=num_valid_tokens)

    def forward(self, hidden, *, num_valid_tokens=None):
        if self.experts is None:
            projected = self.mlp(hidden)
            if self.reduction is None:
                return projected
            return self.reduction(projected.float()).bfloat16()
        routed, shared = self._run_routed_and_shared(
            hidden, overlap=self.concurrent_shared, launch_order=None, num_valid_tokens=num_valid_tokens
        )
        partial = shared.float() + routed.float()
        if self.reduction is None:
            return partial
        return self.reduction(partial)


class PreparedDecoderLayer(torch.nn.Module):
    def __init__(self, weights, attention, feed_forward, scratch, epsilon, *, session, name, accumulate=False,
                 runtime=None, coordinator=None, input_normalized=False, next_norm=None, final_add=False):
        super().__init__()
        self.attention, self.feed_forward = attention, feed_forward
        self.input_norm = (
            None if input_normalized else PreparedRMSNorm(
                scratch.residual, weights.input_norm, scratch.normalized, eps=epsilon,
                session=session, name=name + ".input_norm", zero_centered=True,
                residual=scratch.reduced if accumulate else None,
            ).functional()
        )
        self.fused_attention = attention.reduction is None
        if self.fused_attention:
            self.post_attention_norm = PreparedAllReduceRMSNorm(
                scratch.attention.projected_output, scratch.residual, weights.post_attention_norm,
                scratch.normalized, eps=epsilon, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".attention_reduce_norm", zero_centered=True,
                reduction_dtype=torch.bfloat16,
            ).functional(session=session)
        else:
            self.post_attention_norm = PreparedRMSNorm(
                scratch.residual, weights.post_attention_norm, scratch.normalized, eps=epsilon,
                session=session, name=name + ".post_attention_norm", zero_centered=True,
                residual=scratch.attention.projected_output,
            ).functional()
        mlp_output = scratch.dense.output if weights.experts is None else scratch.partial
        self.output_norm = (
            None if next_norm is None else PreparedAllReduceRMSNorm(
                mlp_output, scratch.residual, next_norm, scratch.normalized, eps=epsilon,
                runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_reduce_norm",
                zero_centered=True, reduction_dtype=torch.bfloat16 if weights.experts is None else None,
            ).functional(session=session)
        )
        self.output_add = (
            None if (next_norm is not None or not final_add) else PreparedAllReduceAdd(
                mlp_output, scratch.residual, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".mlp_reduce_add",
                reduction_dtype=torch.bfloat16 if weights.experts is None else None,
            ).functional(session=session)
        )

    def forward(self, residual, metadata, update=None):
        hidden = update if self.input_norm is None else self.input_norm(residual, update)
        attended, record = self.attention(hidden, metadata)
        normalized = (self.post_attention_norm(attended, residual) if self.fused_attention
                      else self.post_attention_norm(residual, attended))
        num_valid = metadata.live_counts[:1] if self.feed_forward.dynamic_valid_tokens else None
        update = self.feed_forward(normalized, num_valid_tokens=num_valid)
        if self.output_norm is not None:
            return self.output_norm(update, residual), record
        if self.output_add is not None:
            self.output_add(update, residual)
            return None, record
        return update, record


class PreparedDecoder:
    def __init__(self, weights, scratch, metadata, pool, *, mode, runtime, embedding_runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, overlap=True, vision=None, scoring=None,
                 return_embedded=False, tune_overlap: bool = True):
        self.weights, self.scratch, self.pool = weights, scratch, pool
        self.vision = vision if mode == "prefill" else None
        self.has_draft = weights.draft is not None
        self.return_embedded = bool(return_embedded)
        self.auxiliary = torch.zeros_like(scratch.embedding) if self.has_draft else None
        self.embedding = PreparedShardedEmbedding(
            weights.embedding, metadata.token_ids, scratch.local_embedding, scratch.embedding,
            runtime=embedding_runtime, coordinator=coordinator, session=session,
            name=name + ".embedding", num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.layers = []
        fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            common = {"runtime": runtime, "coordinator": coordinator, "session": session, "workspace": workspace}
            attention = PreparedAttention(
                index, w, weights.config, weights.shard, scratch.normalized, scratch.attention,
                metadata, pool, mode=mode, name=prefix + ".attention", reduce_output=not fused, **common,
            )
            next_norm = weights.layers[index + 1].input_norm if fused and index + 1 < len(weights.layers) else None
            final_add = fused and next_norm is None
            feed_forward = PreparedFeedForward(
                index, w, weights.config, scratch, name=prefix + ".mlp", overlap=overlap,
                reduce_output=not (next_norm is not None or final_add),
                num_valid_tokens=metadata.live_counts[:1], prefill=mode == "prefill",
                tune_overlap=tune_overlap, **common,
            )
            self.layers.append(PreparedDecoderLayer(
                w, attention, feed_forward, scratch, weights.config.text["rms_norm_eps"],
                session=session, name=prefix, accumulate=index > 0, runtime=runtime, coordinator=coordinator,
                input_normalized=fused and index > 0, next_norm=next_norm, final_add=final_add,
            ))
        sampled_hidden = torch.empty_like(scratch.hidden)
        self.norm = PreparedRMSNorm(
            sampled_hidden, weights.norm, scratch.hidden, eps=weights.config.text["rms_norm_eps"],
            session=session, name=name + ".norm", zero_centered=True,
        ).functional()
        self.scoring = (
            None if scoring is None else scoring.prepare(
                scratch.embedding, weights.head, vocabulary=weights.config.text["vocab_size"],
                session=session, coordinator=coordinator, name=name + ".prompt",
            )
        )
        self.score_norm = (
            None if self.scoring is None else PreparedRMSNorm(
                scratch.embedding, weights.norm, scratch.embedding, eps=weights.config.text["rms_norm_eps"],
                session=session, name=name + ".prompt_norm", zero_centered=True,
            ).functional()
        )
        self.head = PreparedVocabularyProjection(
            scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
        ).functional(session=session)

    def release_outputs(self):
        self.scratch = self.auxiliary = None

    def __call__(self, metadata):
        local = self.embedding.lookup(metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(metadata, local)
        embedded = self.embedding.gather(local)
        residual = embedded.float()
        update = None
        records = []
        for layer in self.layers:
            update, record = layer(residual, metadata, update)
            if record is not None:
                records.append(record)
            if layer.output_norm is None and layer.output_add is None:
                # Dense blocks narrow their reduced output before residual addition.
                update = update.float()
        if update is not None:
            residual.add_(update)
        narrowed = residual.bfloat16() if (self.has_draft or self.scoring is not None) else None
        # The checkpoint narrows the residual before its final normalization.
        sampled = self.norm(
            narrowed[metadata.sample_indices] if narrowed is not None else residual[metadata.sample_indices].bfloat16()
        )
        if self.scoring is not None:
            self.scoring(self.score_norm(narrowed))
        logits = self.head(sampled)
        auxiliary = ((narrowed, embedded) if self.return_embedded else narrowed) if self.has_draft else None
        return sampled, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, record in zip(self.layers, records, strict=True):
            layer.attention.commit(counts, record, metadata)
