# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical MiMo residual layers with prepared attention, experts and vocabulary shards."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedAttention


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    dense: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    reduced: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device, *, buffers=None):
        from ignition.preparation.scratch import GraphBufferPool

        c = config.text
        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()
        def zeros(rows, columns, dtype=torch.bfloat16, *, cursor=buffers):
            return cursor.zeros((rows, columns), dtype)
        embedding, normalized = zeros(tokens, c["hidden_size"]), zeros(tokens, c["hidden_size"])
        reduced = zeros(tokens, c["hidden_size"])
        attn, ffn = buffers.fork(), buffers.fork()
        attention = AttentionScratch.allocate(config, shard, tokens, device, requests=samples, buffers=attn)
        dense = MLPScratch.allocate(tokens, c["hidden_size"], c["intermediate_size"] // shard.world_size, device, buffers=ffn)
        router_logits = zeros(tokens, c["n_routed_experts"], torch.float32, cursor=ffn)
        router = RouterScratch.allocate(tokens, device, experts=c["n_routed_experts"], top_k=c["num_experts_per_tok"], buffers=ffn)
        buffers.join(attn, ffn)
        return cls(embedding, normalized, attention, dense, router_logits, router, reduced,
            zeros(samples, c["hidden_size"]), zeros(samples, c["vocab_size"] // shard.world_size),
            zeros(samples, c["vocab_size"]))

    def rows(self, tokens, samples):
        return type(self)(self.embedding[:tokens], self.normalized[:tokens], self.attention,
            self.dense.rows(tokens), self.router_logits[:tokens], self.router.rows(tokens), self.reduced[:tokens],
            self.hidden[:samples], self.local_logits[:samples], self.logits[:samples])


class PreparedFeedForward(torch.nn.Module):
    def __init__(self, weights, config, scratch, *, runtime, coordinator, session, name, workspace,
                 num_valid_tokens=None, reduce_output=True):
        super().__init__()
        # The construction value declares the routing plan's valid-token mode; every
        # invocation passes its own packed span's count from the forward's metadata.
        self.has_valid_tokens = num_valid_tokens is not None
        self.dense = self.router_projection = self.router = self.experts = None
        source, output = scratch.normalized, scratch.dense.output
        if weights.mlp is not None:
            self.dense = PreparedMLP(source, weights.mlp, scratch.dense.gate_up, scratch.dense.intermediate,
                output, session=session, name=name, workspace=workspace).functional(session=session)
        else:
            self.router_projection = UnquantizedProjection(source, weights.router, scratch.router_logits,
                                                           session=session, name=name + ".gate").functional(session=session)
            c = config.text
            self.router = PreparedRouter(scratch.router_logits, scratch.router, session=session,
                name=name + ".route", score_func=c["scoring_func"], renormalize=c["norm_topk_prob"],
                routed_scaling_factor=c.get("routed_scaling_factor") or 1., correction_bias=weights.correction,
                num_valid_tokens=num_valid_tokens).functional(session=session)
            self.experts = PreparedRoutedExperts(source, weights.experts, scratch.router.ids, scratch.router.weights,
                output, session=session, name=name + ".experts", workspace=workspace,
                router_plan=self.router.plan).functional(session=session)
        self.reduction = (PreparedAllReduce(output, scratch.reduced, runtime=runtime,
                                            coordinator=coordinator, session=session, name=name + ".reduce").functional(session=session)
                          if reduce_output else None)

    def functional(self, *, session):
        """Return a feed-forward whose temporaries are invocation-local values.

        The members functionalize during construction with the preparation
        session: the routed experts' binding creation and its functional
        teardown must register on that session in construction order, so a
        later session-less release pass observes their results instead of
        repeating them. This call keeps the decoder's lifecycle uniform and
        stays idempotent for members whose outputs are already unbound.
        """
        if self.dense is not None:
            self.dense.functional(session=session)
        else:
            self.router_projection.functional(session=session)
            self.router.functional(session=session)
            self.experts.functional(session=session)
        if self.reduction is not None:
            self.reduction.functional(session=session)
        return self

    def forward(self, hidden_states, metadata):
        if self.dense is not None:
            output = self.dense(hidden_states)
        else:
            valid = metadata.live_counts[:1] if self.has_valid_tokens else None
            routes = self.router(self.router_projection(hidden_states), num_valid_tokens=valid)
            output = self.experts(hidden_states, routes.ids, routes.weights, num_valid_tokens=valid)
        if self.reduction is None:
            return output
        return self.reduction(output).view_as(hidden_states)


class _FusedDecoderLayer:
    def __init__(self, attention, mlp, weights, scratch, epsilon, *, runtime, coordinator, session, name,
                 first, next_norm):
        self.self_attn, self.mlp = attention, mlp
        self.input_norm = (PreparedRMSNorm(scratch.embedding, weights.input_norm, scratch.normalized,
            eps=epsilon, session=session, name=name + ".input_norm").functional() if first else None)
        # The attention and feed-forward outputs are per-call values; the fused
        # reduce-norm collectives take them as invocation sources and allocate their
        # normalized results inside the forward. The reduce-norm's source
        # declaration shares the attention scratch's o_proj example instead of one
        # fresh tensor per fused layer per graph.
        attended = scratch.attention.partial[:scratch.embedding.shape[0]]
        self.post_attention_norm = PreparedAllReduceRMSNorm(attended, scratch.embedding,
            weights.post_attention_norm, scratch.normalized, eps=epsilon, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".attention_reduce_norm").functional(session=session)
        self.output_norm = (None if next_norm is None else PreparedAllReduceRMSNorm(
            scratch.dense.output, scratch.embedding, next_norm, scratch.normalized, eps=epsilon, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".mlp_reduce_norm").functional(session=session))
        self.output_add = (PreparedAllReduceAdd(scratch.dense.output, scratch.embedding, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".mlp_reduce_add").functional(session=session)
            if next_norm is None else None)

    def __call__(self, residual, normalized, metadata):
        hidden = self.input_norm(residual) if self.input_norm is not None else normalized
        attended, record = self.self_attn(hidden, metadata)
        normalized = self.post_attention_norm(attended, residual)
        mlp_out = self.mlp(normalized, metadata)
        if self.output_norm is not None:
            return residual, self.output_norm(mlp_out, residual), record
        self.output_add(mlp_out, residual)
        return residual, None, record


def canonical_norm(norm_type, weight, eps):
    with torch.device("meta"):
        module = norm_type(weight.numel(), eps=eps)
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return module.eval()


class PreparedDecoder:
    def __init__(self, weights, environment, scratch, metadata, pool, *, mode, runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, scoring=None):
        layer_type, norm_type = environment.canonical
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        self.mode = mode
        # Verification rounds record every layer's projected rows so accepting a
        # prefix can write them into the requests' circular histories.
        self.verify = mode == "verify"
        self.vision = environment.vision if mode == "prefill" else None
        c = weights.config.text
        self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, scratch.embedding,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding")
        self.fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.dense.output)
        self.layers = []
        for index, layer_weights in enumerate(weights.layers):
            attention = PreparedAttention(index, layer_weights, weights.config, weights.shard,
                scratch.normalized, scratch.attention, metadata, pool, mode=mode, runtime=runtime,
                coordinator=coordinator, session=session, name=f"{name}.layer{index}.attention",
                workspace=workspace, reduce_output=not self.fused)
            mlp = PreparedFeedForward(layer_weights, weights.config, scratch, runtime=runtime,
                coordinator=coordinator, session=session, name=f"{name}.layer{index}.mlp", workspace=workspace,
                num_valid_tokens=metadata.live_counts[:1], reduce_output=not self.fused)
            if self.fused:
                next_norm = weights.layers[index + 1].input_norm if index + 1 < len(weights.layers) else None
                self.layers.append(_FusedDecoderLayer(attention, mlp, layer_weights, scratch,
                    c["layernorm_epsilon"], runtime=runtime, coordinator=coordinator, session=session,
                    name=f"{name}.layer{index}", first=index == 0, next_norm=next_norm))
            else:
                # Populate the canonical layer's execution modules without constructing unloaded expert tensors.
                layer = layer_type.__new__(layer_type)
                torch.nn.Module.__init__(layer)
                layer.self_attn = attention
                layer.mlp = mlp
                layer.input_layernorm = canonical_norm(norm_type, layer_weights.input_norm, c["layernorm_epsilon"])
                layer.post_attention_layernorm = canonical_norm(norm_type, layer_weights.post_attention_norm,
                                                                c["layernorm_epsilon"])
                self.layers.append(layer.eval())
        self.norm = canonical_norm(norm_type, weights.norm, c["layernorm_epsilon"])
        self.target_layers = () if weights.draft is None else weights.config.draft.target_layers
        # The draft context reads the tap's column width as a declaration; the
        # tensor itself is construction-only. The forward allocates its own
        # per-call rows and the width survives as an int after release.
        self.auxiliary_width = len(self.target_layers) * c["hidden_size"]
        self.auxiliary = torch.zeros((scratch.embedding.shape[0], self.auxiliary_width),
                                     dtype=torch.bfloat16, device=scratch.embedding.device)
        self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
            vocabulary=weights.config.text["vocab_size"], session=session, coordinator=coordinator,
            name=name + ".prompt", workspace=workspace)
        self.head = PreparedVocabularyProjection(scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head")

    def __call__(self, metadata, *, records=None):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(metadata, hidden)
        auxiliary = (torch.empty((hidden.shape[0], self.auxiliary_width),
                                dtype=torch.bfloat16, device=hidden.device)
                     if self.target_layers else None)
        verification = [] if self.verify else None
        normalized = None
        for index, layer in enumerate(self.layers):
            if self.fused:
                hidden, normalized, record = layer(hidden, normalized, metadata)
            else:
                # Compose the canonical layer's residual arithmetic: its forward passes
                # Transformers kwargs into `self_attn`, which cannot carry per-call
                # metadata, so the decoder applies the norms and residual sums itself.
                residual = hidden
                hidden = layer.input_layernorm(hidden)
                attended, record = layer.self_attn(hidden, metadata)
                hidden = residual + attended
                residual = hidden
                hidden = layer.post_attention_layernorm(hidden)
                hidden = residual + layer.mlp(hidden, metadata)
            if verification is not None:
                verification.append(record)
            if self.target_layers and index in self.target_layers:
                column = self.target_layers.index(index) * hidden.shape[-1]
                auxiliary[:, column:column + hidden.shape[-1]].copy_(hidden)
        normalized = self.norm(hidden)
        if self.scoring is not None:
            # Prompt scoring consumes every normalized row per call.
            self.scoring(normalized)
        # The returned hidden and the vocabulary head's input are the sampled
        # rows: one row per logical sample (one for prefill, one per request for
        # decode, one per verification slot for packed rounds). The speculative
        # round groups them by request and the generation maps them to request
        # state rows, so the sample-row layout is the shared output contract.
        # The gather is call-local: functionalization unbinds decoder scratch
        # before capture, so every call output is an invocation-local value.
        sampled = normalized[metadata.sample_indices]
        logits = self.head(sampled)
        return sampled, logits, auxiliary, verification

    def functional(self, *, session):
        """Return a decoder whose temporaries are invocation-local values.

        The embedding token ids, layer modules, prompt scoring, and vocabulary
        head take their invocation inputs per call, and per-call values no
        longer flow through decoder-owned scratch. The draft context reads the
        auxiliary tap's width before this call, so the construction example
        frees here and the width survives as an integer.
        """
        self.embedding.functional(session=session, dynamic_inputs=True)
        for layer in self.layers:
            layer.self_attn.functional(session=session)
            layer.mlp.functional(session=session)
        # Prompt scoring functionalizes during its prepare(); the head unbinds its
        # projection destinations here.
        self.head.functional(session=session)
        self.scratch = self.metadata = self.auxiliary = None
        return self

    def release_outputs(self, *, session=None):
        """Speculative rounds call this after preparing; functionalization is idempotent."""
        return self.functional(session=session)

    def commit(self, counts, records, metadata):
        # Each layer committed its own projected rows during verification; the
        # records arrive in layer order and each layer writes its own pair.
        for layer, record in zip(self.layers, records):
            layer.self_attn.commit(counts, record, metadata)

    def scratch_tensors(self):
        return ()
