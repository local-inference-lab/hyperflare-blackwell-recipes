# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mini layer visits and cross-pass message execution with independent cache histories."""

from types import SimpleNamespace

import torch

from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedChunkedAllReduce
from hyperflare_recipes.components.inkling2_router_ops import (
    PreparedInkling2SplitKRouter,
    splitk_router_eligible,
)
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
from ignition.preparation.examples import declaration_tensor

from .decoder import PreparedDecoder, PreparedLayer, ResidualState, reduction_dtype
from .loop import PreparedCrossPassRouter, PreparedMessageGate, PreparedSharedQKVNormCat
from .residual import PreparedResidualMix
from .vocabulary import PreparedLogits, embedding_rows, head_rows


class PreparedLoopLayer(PreparedLayer):
    splitk_router = None

    def __init__(self, layer, weights, text, pool, metadata, reduction, reduction_dtype, *, mode, tokens,
                 session, workspace, name, examples=None, cache_layer=None, messages=False,
                 core_offset=0, num_cross_pass_streams=0):
        super().__init__(layer, weights, text, pool, metadata, reduction, reduction_dtype,
            mode=mode, tokens=tokens, session=session, workspace=workspace, name=name,
            examples=examples, cache_layer=cache_layer)
        self.gates = None
        self.shared_qkv_cat = None
        if messages:
            norms = weights.input_norms if len(weights.input_norms) == 3 else weights.input_norms * 3
            base = 4 * core_offset
            ctrl = weights.controllers
            if len(weights.input_norms) == 1:
                self.shared_qkv_cat = PreparedSharedQKVNormCat(weights.input_norms[0],
                    base_stream=base, num_streams=num_cross_pass_streams, tokens=tokens,
                    hidden=text.hidden, eps=text.eps, device=weights.router.device, examples=examples,
                    gates=(ctrl.q, ctrl.k, ctrl.v))
            if self.shared_qkv_cat is not None and (
                self.shared_qkv_cat.use_fused_decode or self.shared_qkv_cat.use_fused_prefill
            ):
                mlp_gate = PreparedMessageGate(ctrl.mlp, weights.mlp_norm, stream_idx=base + 3,
                    num_streams=num_cross_pass_streams, tokens=tokens, hidden=text.hidden, eps=text.eps,
                    examples=examples)
                self.gates = (None, None, None, mlp_gate)
            else:
                self.gates = tuple(PreparedMessageGate(gate_w, norm_w, stream_idx=base + i,
                    num_streams=num_cross_pass_streams, tokens=tokens, hidden=text.hidden, eps=text.eps,
                    examples=examples) for i, (gate_w, norm_w) in enumerate(
                    zip((ctrl.q, ctrl.k, ctrl.v, ctrl.mlp), (*norms, weights.mlp_norm), strict=True)))

    def _build_router(self, source, weights, text, metadata, *, tokens, session, name, example, examples=None):
        if splitk_router_eligible(source, weights.router, weights.correction, text.experts_per_token):
            self.router_dtype = weights.router.dtype
            self.router_projection = None
            self.router = None
            self.splitk_router = PreparedInkling2SplitKRouter(
                source, weights.router, weights.correction,
                session=session, name=name + ".splitk_router", route_scale=text.route_scale,
                num_valid_tokens=metadata.live_counts[:1], examples=examples,
            ).functional(session=session)
            return None
        self.splitk_router = None
        return super()._build_router(source, weights, text, metadata, tokens=tokens, session=session,
                                     name=name, example=example, examples=examples)

    def _route(self, mlp_input, metadata):
        if self.splitk_router is not None:
            return self.splitk_router(mlp_input, num_valid_tokens=metadata.live_counts[:1])
        return super()._route(mlp_input, metadata)

    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        del source, routes, mode, example
        return PreparedSiTUExperts(weights.experts, tokens=tokens, top_k=self.text.experts_per_token,
                                   session=session, workspace=workspace, name=f"{name}.experts")

    def forward(self, state, metadata, cross_pass=None, verify_batch=None):
        t, m = self.text, metadata
        if cross_pass is None:
            streams = (tuple(norm(state.partial) for norm in self.input_norms) if self.input_mix is None
                       else self.input_mix((*state.blocks, state.partial)))
        else:
            n0, n1, probs = cross_pass
            dests = self.input_mix.mix((*state.blocks, state.partial))
            if self.shared_qkv_cat is not None:
                h = dests[0]
                if self.shared_qkv_cat.use_fused_decode:
                    streams = self.shared_qkv_cat.forward_fused(h, n0, n1, probs)
                elif self.shared_qkv_cat.use_fused_prefill:
                    streams = self.shared_qkv_cat.apply_fused_prefill(h, n0, n1, probs)
                else:
                    cat_q, cat_k, cat_v = self.shared_qkv_cat(h, n0, n1, probs)
                    if self.shared_qkv_cat.use_fused_mix:
                        streams = self.shared_qkv_cat.mix_qkv(
                            h, n0, n1, probs,
                            self.gates[0].compute_fg(cat_q),
                            self.gates[1].compute_fg(cat_k),
                            self.gates[2].compute_fg(cat_v),
                        )
                    else:
                        streams = (
                            self.gates[0].apply_with_cat(h, cat_q, n0, n1, probs),
                            self.gates[1].apply_with_cat(h, cat_k, n0, n1, probs),
                            self.gates[2].apply_with_cat(h, cat_v, n0, n1, probs),
                        )
            else:
                streams = tuple(gate(dest, n0, n1, probs)
                                for gate, dest in zip(self.gates[:3], dests, strict=True))
        _, attention_partial, attention_values = self.attention.attend(streams, m, verify_batch=verify_batch)
        attention_raw = self._reduce_hidden(attention_partial)
        fused_decode = self.mode == "decode" and attention_raw.shape[0] == m.state_rows.numel()
        attention, attention_previous = self._apply_hidden_conv(
            self.attention_convolution, attention_raw, m,
            fused_decode=fused_decode, verify_batch=verify_batch, slot_offset=0,
        )
        sources = (*state.blocks, state.partial, attention) if self.layer % t.residual_block == 0 else (*state.blocks, state.partial)
        options = {} if self.layer % t.residual_block == 0 else dict(addend=attention)
        if cross_pass is None:
            mlp_input = self.mlp_mix(sources, **options)[0]
        else:
            n0, n1, probs = cross_pass
            mlp_input = self.gates[3](self.mlp_mix.mix(sources, **options)[0], n0, n1, probs)
        return self._finish_mlp_layer(
            state, mlp_input, attention, attention_raw, attention_previous, attention_values, m,
            fused_decode=fused_decode, verify_batch=verify_batch,
        )


class PreparedLoopDecoder(PreparedDecoder):
    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime, vocabulary_runtime, coordinator, examples=None, vision_state=None,
                 vocabulary_parallel=False, compact_logits=False, sample=True, **kwargs):
        del tables, kwargs
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Inkling 2 compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("non-sampling decoders require prefill")
        self.weights, self.pool, self.mode, self.scratch = weights, pool, mode, scratch
        self.vision_state, self.vocabulary_parallel = vision_state, vocabulary_parallel
        self.compact_logits = bool(compact_logits)
        self.sample = bool(sample)
        self.need_output = self.sample or weights.draft is not None
        text, tokens, samples = weights.config.text, scratch.tokens, scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.decoder." + role, shape, dtype, device)
        # Traced forwards read this attribute, never the runtime, which compile workers see as a placeholder.
        self.reduction_dtype = reduction_dtype(runtime)
        partial = example("partial", (tokens, text.hidden), self.reduction_dtype)
        self.reduce = (None if runtime is None else PreparedChunkedAllReduce(partial,
            example("reduced", partial.shape, self.reduction_dtype),
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduction").functional(session=session))
        self.visits = text.visits
        core_start, core_end = text.loop.core_start, text.loop.core_end
        bank_sources = (core_end - core_start) // text.residual_block
        if bank_sources != 2:
            raise ValueError(f"PreparedCrossPassRouter requires 2 core residual blocks, got {bank_sources}")
        if weights.cross_pass_queries_t is not None:
            self.cross_pass_router = PreparedCrossPassRouter(
                queries_all_t=weights.cross_pass_queries_t, tokens=tokens, hidden=text.hidden,
                eps=text.eps, examples=examples)
        else:
            queries_all = torch.cat([weights.layers[i].message_queries for i in range(core_start, core_end)], dim=0)
            self.cross_pass_router = PreparedCrossPassRouter(
                queries_all, tokens=tokens, hidden=text.hidden, eps=text.eps, examples=examples)
        num_streams = self.cross_pass_router.num_streams
        self.layers = [PreparedLoopLayer(index, weights.layers[index], text, pool, metadata, self.reduce,
            self.reduction_dtype, mode=mode, tokens=tokens, session=session, workspace=workspace,
            name=f"{name}.visit{visit}", examples=examples, cache_layer=visit, messages=pass_index > 0,
            core_offset=index - core_start if pass_index > 0 else 0,
            num_cross_pass_streams=num_streams if pass_index > 0 else 0)
            for visit, (index, pass_index) in enumerate(self.visits)]
        head_cols = head_rows(weights.head)
        if self.sample:
            logit_tokens = tokens if self.compact_logits else samples
            self.logits = PreparedLogits(weights.head, text, weights.rank, tokens=logit_tokens,
                                         session=session, name=name + ".logits", workspace=workspace, examples=examples)
            local = example("local_logits", (logit_tokens, head_cols), torch.float32)
            gathered = example("gathered_logits", (logit_tokens, head_cols * weights.world), torch.float32)
            self.gather = (None if vocabulary_runtime is None else PreparedAllGather(local.view(torch.bfloat16),
                gathered.view(torch.bfloat16), runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                name=name + ".logit_gather").functional(session=session))
            self.head = SimpleNamespace(gather=SimpleNamespace(runtime=vocabulary_runtime))
        else:
            self.logits = self.gather = self.head = None
        self.first_token = torch.full((1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device)
        self.context_capture = None
        if weights.draft is not None and hasattr(weights.config.draft, "attention"):
            from hyperflare_recipes.components.dflash2 import PreparedContextCapture

            draft_cfg = weights.config.draft
            self.context_capture = PreparedContextCapture(
                metadata, text.hidden * len(draft_cfg.target_layers), draft_cfg.attention.window,
                compact_prefill=(mode == "prefill"),
            ).functional()
            self.auxiliary = example("dflash_auxiliary", self.context_capture.shape)
        else:
            self.auxiliary = (example("auxiliary", (tokens, len(weights.config.draft.taps), text.hidden))
                              if weights.draft is not None else None)
        self.local_logits = scratch.local_logits[:tokens] if self.compact_logits else scratch.local_logits
        embedded = example("embedded", (tokens, text.hidden))
        self.embedding_norm = PreparedTorchRMSNorm(embedded, weights.embedding_norm, example("normalized_embedding", embedded.shape),
            eps=text.eps, session=session, name=name + ".embedding_norm").functional(session=session)
        self.output_mix = (
            PreparedResidualMix(embedded, weights.output_query, (weights.final_norm,),
                sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps, session=session, name=name + ".output_mix", examples=examples)
            if self.need_output else None
        )
        self._verify_batch = self._init_batched_verify_commit(pool, text, metadata, tokens, device, examples)

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        if self.reduce is None:
            hidden = embedded
        else:
            hidden = self.reduce(embedded if embedded.dtype == self.reduction_dtype else embedded.to(self.reduction_dtype))
            if hidden.dtype != torch.bfloat16:
                hidden = hidden.to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        state, records, taps = ResidualState((), hidden), [], []
        capture = self.context_capture.begin(m) if self.context_capture is not None else None
        dflash_taps = () if self.context_capture is None else w.config.draft.target_layers
        slabs = self._alloc_verify_slabs(hidden.device)
        prelude = cross_pass = None
        for visit, (layer, (index, pass_index)) in enumerate(zip(self.layers, self.visits, strict=True)):
            if t.loop is not None and index == t.loop.core_start:
                if pass_index == 0:
                    prelude = state
                else:
                    s0, s1 = (*state.blocks[len(prelude.blocks) + 1:], state.partial)
                    cross_pass = self.cross_pass_router(s0, s1)
                    state = prelude
            if self.context_capture is not None:
                if visit in dflash_taps:
                    self.context_capture(capture, state.partial, dflash_taps.index(visit) * t.hidden)
            elif w.draft is not None and visit in w.config.draft.taps:
                taps.append(state.partial)
            if slabs is not None:
                vbatch = slabs.for_layer(visit, self._verify_batch.local_indices[visit])
                state, _ = layer(state, m, cross_pass if pass_index > 0 else None, verify_batch=vbatch)
            else:
                state, record = layer(state, m, cross_pass if pass_index > 0 else None)
                if self.mode == "verify":
                    records.append(record)
                del record
        commit_records = slabs if slabs is not None else tuple(records)
        if not self.need_output:
            return None, None, None, commit_records
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if self.context_capture is not None:
            final_tap = len(self.visits)
            if final_tap in dflash_taps:
                self.context_capture(capture, normalized, dflash_taps.index(final_tap) * t.hidden)
            auxiliary = capture[0]
        else:
            if w.draft is not None:
                taps.append(normalized)
            auxiliary = torch.stack(taps, dim=1) if taps else None
        if not self.sample:
            return None, None, auxiliary, commit_records
        if self.compact_logits:
            local = self.logits(normalized)
            return normalized, local, auxiliary, commit_records
        sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        if self.vocabulary_parallel:
            logits = local
        elif self.gather is None:
            logits = local[:, :t.valid_vocabulary].contiguous()
        else:
            logits = self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, :t.valid_vocabulary].contiguous()
        return sampled_hidden, logits, auxiliary, commit_records
