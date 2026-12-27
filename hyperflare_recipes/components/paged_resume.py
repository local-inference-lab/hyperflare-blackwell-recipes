# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sample from a cached normalized hidden state without consuming a token."""

import torch

from hyperflare_recipes.components.bpe_shadow_guard import apply_bpe_shadow_guard_slots
from hyperflare_recipes.components.collectives import PreparedAllReduce, prepare_sampling_broadcast
from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery
from hyperflare_recipes.components.resume import PreparedResumeState
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import PreparedSampling
from hyperflare_recipes.components.bf12_csr import with_bf12_csr_compilation_variant
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection


class PreparedResume:
    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")
    bpe_shadow_guard = None
    _bpe_shadow_grammar_wait = None
    completion_hook = None

    def __init__(
        self,
        weights,
        requests,
        pool,
        inputs,
        records,
        frame,
        sequence,
        *,
        rows,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name,
        activation_mode="a16",
        logits_dtype=torch.bfloat16,
        workspace=None,
        grammar_delivery=None,
        bpe_shadow_guard=None,
        completion_hook=None,
    ):
        if logits_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("resume logits require BF16 or FP32 storage")
        self.requests, self.inputs, self.sequence, self._rows = requests, inputs, sequence, rows
        self.bpe_shadow_guard = (
            bpe_shadow_guard
            if (bpe_shadow_guard is not None and bpe_shadow_guard.enabled)
            else None
        )
        self.completion_hook = completion_hook
        self.grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery)
        self.state = PreparedResumeState(
            requests,
            pool.last_hidden,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            world_size=weights.shard.world_size,
            state_rows=inputs.request_state_rows,
        )
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".validation",
        )
        def empty(shape):
            return torch.empty(shape, dtype=logits_dtype, device=pool.backing.device)
        self.local_logits = empty((rows, weights.head.shape[0] if isinstance(weights.head, torch.Tensor)
                                   else weights.head.out_features))
        self.logits = empty((rows, requests.vocab_size))
        self.projection = PreparedVocabularyProjection(
            self.state.hidden,
            weights.head,
            self.local_logits,
            self.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            activation_mode=activation_mode,
            workspace=workspace,
        ).functional(session=session)
        args = (
            requests,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            records,
            frame,
            sequence,
        )
        self.completion = PreparedSampling(
            self.logits,
            *args,
            grammar_delivery=False if self.grammar_delivery is None else self.grammar_delivery,
        )
        self.completion.prepare()
        prepare_sampling_broadcast(self.completion, runtime=vocabulary_runtime, session=session,
            coordinator=coordinator, name=name + ".sampling")
        self.completion.functional(session=session)
        self._bpe_shadow_grammar_wait = None
        if self.bpe_shadow_guard is not None and getattr(self.completion, "_grammar_wait", None) is not None:
            self._bpe_shadow_grammar_wait = self.completion._grammar_wait
            self.completion._grammar_wait = None
        self.validation.functional(session=session)
        self.state.functional()
        self.local_logits = self.logits = None
        self.compilation_variant = with_bf12_csr_compilation_variant(
            "sample.g" if self.grammar_delivery is not None else "sample",
            weights.head,
        )

    def __call__(self):
        self.forward()

    def forward(self):
        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        if self.grammar_delivery is not None:
            publish_single_token_grammar_proposals(
                self.requests,
                self.inputs.row_slot_ids[:self._rows],
                self.inputs.row_generations[:self._rows],
                self.inputs.live_rows,
                self.sequence,
                grammar_delivery=self.grammar_delivery,
            )
        logits = self.projection(hidden)
        if self.bpe_shadow_guard is not None:
            if self._bpe_shadow_grammar_wait is not None:
                self._bpe_shadow_grammar_wait(logits)
            apply_bpe_shadow_guard_slots(
                logits,
                self.bpe_shadow_guard,
                self.requests,
                self.inputs.row_slot_ids[: self._rows],
                self.inputs.row_generations[: self._rows],
                self.inputs.live_rows,
                grammar_delivery=self.grammar_delivery,
            )
        if self.completion_hook is not None:
            self.completion_hook.on_resume(
                logits,
                requests=self.requests,
                inputs=self.inputs,
                rows=self._rows,
            )
        self.completion.run(logits)
        return hidden, logits
