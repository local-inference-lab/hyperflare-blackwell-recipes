# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse-Glimmer dense decoder (52 layers, SwiGLU MLP, EXL3/BF16 head + softcap)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.muse_glimmer_kernels import (
    op_exl3_down_post_ffn_res,
    op_exl3_down_sandwich_qkvg,
    op_exl3_in_norm_qkvg,
    op_exl3_oproj_sandwich_mlp,
    op_exl3_post_swiglu_pre_had128,
)
from hyperflare_recipes.components.paged_resume import PreparedResume as _PreparedResume
from hyperflare_recipes.components.trellis_linear import (
    PreparedTrellisProjection,
    TrellisStaging,
    _device_sm_count,
    trellis_c_tmp_elements,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedAttention
from .model import decoder_layer, norm


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor
    mlp_gate: torch.Tensor
    mlp_up: torch.Tensor
    mlp_act: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor
    trellis: TrellisStaging | None = None

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        buffers=None,
        allocate_trellis_staging: bool = True,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        local_hidden = config.hidden // shard.world_size
        local_inter = config.intermediate // shard.world_size
        _, _, vocab_width = config.vocabulary_partition(shard)

        embedding = zeros((tokens, config.hidden))
        local_embedding = embedding if shard.world_size == 1 else zeros((tokens, local_hidden))
        normalized = zeros((tokens, config.hidden))

        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            shard,
            tokens,
            device,
            requests=samples,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
        )
        feedforward_cursor = buffers.fork()
        mlp_gate_up = (
            feedforward_cursor.zeros((0, 0), torch.bfloat16)
            if config.is_exl3
            else feedforward_cursor.zeros((tokens, 2 * local_inter), torch.bfloat16)
        )
        mlp_gate = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_up = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        # PreparedFeedForward computes silu(gate) * up functionally and passes mlp_act only as a
        # declaration operand to down_proj, never writing it concurrently with mlp_gate.
        mlp_act = mlp_gate if config.is_exl3 else feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_partial = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        mlp_output = mlp_partial if shard.world_size == 1 else feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        root_buffers.join(attention_cursor, feedforward_cursor)

        trellis = None
        if config.is_exl3 and allocate_trellis_staging:
            max_in_elems = max(tokens * max(config.hidden, local_inter), samples * config.hidden)
            max_out_elems = max(tokens * max(config.hidden, local_inter), samples * vocab_width)
            sms = _device_sm_count(torch.device(device))
            c_tmp_elems = max(
                trellis_c_tmp_elements(tokens, max(config.hidden, local_inter), sms=sms),
                trellis_c_tmp_elements(samples, vocab_width, sms=sms),
            )
            trellis = TrellisStaging.allocate(
                max_in_elems,
                max_out_elems,
                device,
                c_tmp_elements=c_tmp_elems,
                buffers=root_buffers,
            )

        return cls(
            embedding=embedding,
            local_embedding=local_embedding,
            normalized=normalized,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_gate=mlp_gate,
            mlp_up=mlp_up,
            mlp_act=mlp_act,
            mlp_partial=mlp_partial,
            mlp_output=mlp_output,
            hidden=root_buffers.zeros((samples, config.hidden), torch.bfloat16),
            local_logits=root_buffers.zeros((samples, vocab_width), torch.bfloat16),
            logits=root_buffers.zeros((samples, config.vocabulary), torch.bfloat16),
            trellis=trellis,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            local_embedding=self.local_embedding[:tokens],
            normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=self.mlp_gate_up[:tokens] if self.mlp_gate_up.shape[0] else self.mlp_gate_up,
            mlp_gate=self.mlp_gate[:tokens],
            mlp_up=self.mlp_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_partial=self.mlp_partial[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
            trellis=self.trellis,
        )


class PreparedFeedForward(torch.nn.Module):
    """Functional dense SwiGLU MLP supporting EXL3 separate gate/up/down and BF16 fused gate_up/down."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ) -> None:
        super().__init__()
        self._mlp_weights = weights
        if weights.mlp_gate_up is not None:
            self.gate_up = prepare_projection(
                scratch.normalized,
                weights.mlp_gate_up,
                scratch.mlp_gate_up,
                session=session,
                name=name + ".gate_up",
                workspace=workspace,
                staging=scratch.trellis,
            ).functional(session=session)
            self.gate_proj = self.up_proj = None
        else:
            self.gate_up = None
            self.gate_proj = prepare_projection(
                scratch.normalized,
                weights.mlp_gate,
                scratch.mlp_gate,
                session=session,
                name=name + ".gate_proj",
                workspace=workspace,
                staging=scratch.trellis,
            ).functional(session=session)
            self.up_proj = prepare_projection(
                scratch.normalized,
                weights.mlp_up,
                scratch.mlp_up,
                session=session,
                name=name + ".up_proj",
                workspace=workspace,
                staging=scratch.trellis,
            ).functional(session=session)
        self.down_proj = prepare_projection(
            scratch.mlp_act,
            weights.mlp_down,
            scratch.mlp_partial,
            session=session,
            name=name + ".down_proj",
            workspace=workspace,
            staging=scratch.trellis,
        ).functional(session=session)
        self.reduction = (
            None
            if runtime is None
            else PreparedAllReduce(
                scratch.mlp_partial,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            ).functional(session=session)
        )

    def forward_raw_from_rotated(self, gate_in: torch.Tensor, up_in: torch.Tensor) -> torch.Tensor:
        """Run fused EXL3 MLP from pre-rotated FP16 gate_in/up_in through post-SwiGLU-pre-Had128 to raw FP16 down_raw."""
        gate_raw = self.gate_proj.run_from_rotated_raw(gate_in)
        up_raw = self.up_proj.run_from_rotated_raw(up_in)
        w = self._mlp_weights
        down_in = op_exl3_post_swiglu_pre_had128(
            gate_raw,
            up_raw,
            w.mlp_gate.svh,
            w.mlp_up.svh,
            w.mlp_down.suh,
        )
        return self.down_proj.run_from_rotated_raw(down_in)

    def forward_from_rotated(self, gate_in: torch.Tensor, up_in: torch.Tensor) -> torch.Tensor:
        """Run fused EXL3 MLP from pre-rotated FP16 gate_in/up_in through post-SwiGLU-pre-Had128 and down_proj."""
        gate_raw = self.gate_proj.run_from_rotated_raw(gate_in)
        up_raw = self.up_proj.run_from_rotated_raw(up_in)
        w = self._mlp_weights
        down_in = op_exl3_post_swiglu_pre_had128(
            gate_raw,
            up_raw,
            w.mlp_gate.svh,
            w.mlp_up.svh,
            w.mlp_down.suh,
        )
        out = self.down_proj.run_from_rotated(down_in)
        if self.reduction is not None:
            out = self.reduction(out)
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        if self.gate_up is not None:
            projected = self.gate_up(flat)
            gate, up = projected.chunk(2, dim=-1)
        else:
            gate = self.gate_proj(flat)
            up = self.up_proj(flat)
        act = (F.silu(gate) * up).contiguous()
        out = self.down_proj(act)
        if self.reduction is not None:
            out = self.reduction(out)
        return out.view_as(hidden_states)


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
        scoring=None,
        vocabulary_parallel: bool = False,
    ) -> None:
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self._trellis_staging = scratch.trellis
        c = weights.config.text
        if weights.shard.world_size == 1:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        else:
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.local_embedding,
                scratch.embedding,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        self.embedding_norm = norm("rms", dimension=c["hidden_size"], eps=c["rms_norm_eps"], with_scale=False)
        self.layers = []
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedAttention(
                index,
                w,
                weights.config,
                weights.shard,
                scratch.normalized,
                scratch.attention,
                metadata,
                pool,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                trellis_staging=scratch.trellis,
                buffers=buffers,
            )
            feedforward = PreparedFeedForward(
                w,
                scratch,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
            )
            self.layers.append(decoder_layer(weights.config, w, attention, feedforward))
        self.norm = norm("rms", weights.norm, dimension=c["hidden_size"], eps=c["rms_norm_eps"])
        self.target_layers = () if weights.draft is None else weights.config.draft.target_layers
        self.context_capture = None
        if self.target_layers:
            from hyperflare_recipes.components.dflash2 import PreparedContextCapture

            self.context_capture = PreparedContextCapture(
                metadata,
                len(self.target_layers) * c["hidden_size"],
                weights.config.draft.attention.window,
                compact_prefill=mode == "prefill",
            ).functional()
        self.auxiliary_shape = (
            (scratch.embedding.shape[0], 0)
            if self.context_capture is None
            else self.context_capture.shape
        )
        self.auxiliary = (
            None
            if self.context_capture is None
            else torch.zeros(self.auxiliary_shape, dtype=torch.bfloat16, device=scratch.embedding.device)
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=weights.config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        if self.scoring is not None:
            self.scoring.parts = [
                (
                    start,
                    count,
                    SoftcappedProjection(projection, c["output_multiplier"], c["final_logit_softcapping"]),
                    reduction,
                )
                for start, count, projection, reduction in self.scoring.parts
            ]
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            weights.head,
            scratch.local_logits,
            scratch.local_logits if self.vocabulary_parallel else scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            gather=not self.vocabulary_parallel,
            buffers=buffers,
        ).functional(session=session)
        self.local_logits = (
            scratch.local_logits
            if (self.vocabulary_parallel or weights.shard.world_size > 1)
            else scratch.logits
        )
        self.output_multiplier = float(c["output_multiplier"])
        self.softcap = float(c["final_logit_softcapping"])
        self.eps_post = float(c["post_norm_eps"])
        self.eps_pre = float(c["rms_norm_eps"])
        dev = scratch.normalized.device
        self._use_fused_exl3_layer = (
            weights.config.is_exl3
            and weights.shard.world_size == 1
            and int(c["hidden_size"]) * 2 <= 48 * 1024
            and float(c["post_norm_eps"]) == 1e-8
            and float(c["rms_norm_eps"]) == 1e-5
            and dev.type == "cuda"
            and torch.cuda.get_device_capability(dev) in ((12, 0), (12, 1))
            and all(
                layer.self_attn.projection is None
                and isinstance(layer.self_attn.q_proj, PreparedTrellisProjection)
                and isinstance(layer.self_attn.k_proj, PreparedTrellisProjection)
                and isinstance(layer.self_attn.v_proj, PreparedTrellisProjection)
                and isinstance(layer.self_attn.gate_proj, PreparedTrellisProjection)
                and isinstance(layer.self_attn.output_projection, PreparedTrellisProjection)
                and isinstance(layer.mlp.gate_proj, PreparedTrellisProjection)
                and isinstance(layer.mlp.up_proj, PreparedTrellisProjection)
                and isinstance(layer.mlp.down_proj, PreparedTrellisProjection)
                for layer in self.layers
            )
        )

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None
        self.metadata = None
        self.local_logits = None

    def __call__(self, metadata=None):
        m = self.metadata if metadata is None else metadata
        hidden = self.embedding_norm(
            self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        )
        capture = None if self.context_capture is None else self.context_capture.begin(m)
        records = [] if self.mode == "verify" else None
        if self._use_fused_exl3_layer:
            flat_res = hidden.reshape(-1, hidden.shape[-1])
            w0 = self.weights.layers[0]
            q_in, k_in, v_in, g_in = op_exl3_in_norm_qkvg(
                flat_res,
                w0.input_norm,
                w0.q_proj.suh,
                w0.k_proj.suh,
                w0.v_proj.suh,
                w0.gate_proj.suh,
                eps_pre=self.eps_pre,
            )
            num_layers = len(self.layers)
            for index, layer in enumerate(self.layers):
                layer_records = [] if records is not None else None
                layer.self_attn._active_metadata = m
                layer.self_attn._active_records = layer_records
                try:
                    w = self.weights.layers[index]
                    o_raw = layer.self_attn.forward_raw_from_rotated(q_in, k_in, v_in, g_in)
                    res_out, gate_in, up_in = op_exl3_oproj_sandwich_mlp(
                        o_raw,
                        w.output.svh,
                        w.post_attention_norm,
                        flat_res,
                        w.pre_feedforward_norm,
                        w.mlp_gate.suh,
                        w.mlp_up.suh,
                    )
                    down_raw = layer.mlp.forward_raw_from_rotated(gate_in, up_in)
                    if index + 1 < num_layers:
                        wn = self.weights.layers[index + 1]
                        flat_res, q_in, k_in, v_in, g_in = op_exl3_down_sandwich_qkvg(
                            down_raw,
                            w.mlp_down.svh,
                            w.post_feedforward_norm,
                            res_out,
                            wn.input_norm,
                            wn.q_proj.suh,
                            wn.k_proj.suh,
                            wn.v_proj.suh,
                            wn.gate_proj.suh,
                            eps_post=self.eps_post,
                            eps_pre=self.eps_pre,
                        )
                    else:
                        flat_res = op_exl3_down_post_ffn_res(
                            down_raw,
                            w.mlp_down.svh,
                            w.post_feedforward_norm,
                            res_out,
                            eps_post=self.eps_post,
                        )
                    hidden = flat_res.view_as(hidden)
                finally:
                    layer.self_attn._active_metadata = None
                    layer.self_attn._active_records = None
                if records is not None:
                    records.append(layer_records[0] if layer_records else None)
                if capture is not None and index in self.target_layers:
                    column = self.target_layers.index(index) * hidden.shape[-1]
                    capture = self.context_capture(capture, hidden, column)
        else:
            for index, layer in enumerate(self.layers):
                layer_records = [] if records is not None else None
                layer.self_attn._active_metadata = m
                layer.self_attn._active_records = layer_records
                try:
                    hidden = layer(hidden)
                finally:
                    layer.self_attn._active_metadata = None
                    layer.self_attn._active_records = None
                if records is not None:
                    records.append(layer_records[0] if layer_records else None)
                if capture is not None and index in self.target_layers:
                    column = self.target_layers.index(index) * hidden.shape[-1]
                    capture = self.context_capture(capture, hidden, column)
        auxiliary = None if capture is None else capture[0]
        if self.scoring is not None:
            normalized = self.norm(hidden)
            self.scoring(normalized)
            sampled = normalized[m.sample_indices].contiguous()
        else:
            sampled = self.norm(hidden[m.sample_indices]).contiguous()
        logits = self.head(sampled)
        logits = torch.tanh(logits * self.output_multiplier / self.softcap) * self.softcap
        return sampled, logits, auxiliary, records

    def commit(self, counts: torch.Tensor, records=None, metadata=None) -> None:
        if records is None:
            return
        for layer, record in zip(self.layers, records, strict=True):
            if record is not None:
                layer.self_attn.commit(counts, record, metadata=metadata)

    def scratch_tensors(self):
        trellis = () if self._trellis_staging is None else self._trellis_staging.scratch_tensors()
        return (
            *trellis,
            *(layer.self_attn.scratch_tensors() for layer in self.layers),
        )


class SoftcappedProjection:
    def __init__(self, projection, multiplier: float, softcap: float) -> None:
        self.projection = projection
        self.multiplier = float(multiplier)
        self.softcap = float(softcap)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        value = self.projection(source)
        return torch.tanh(value * self.multiplier / self.softcap) * self.softcap


class PreparedResume(_PreparedResume):
    def __init__(self, weights, *args, **kwargs) -> None:
        super().__init__(weights, *args, **kwargs)
        c = weights.config.text
        self.projection = SoftcappedProjection(
            self.projection, c["output_multiplier"], c["final_logit_softcapping"]
        )
