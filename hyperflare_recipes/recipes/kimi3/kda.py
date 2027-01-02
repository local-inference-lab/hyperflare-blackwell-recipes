# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 KDA with fused input projections and a full-rank output gate."""

from types import SimpleNamespace

import torch
from b12x.preparation import PreparedCall
from b12x.sequence import gdn_decode, kda_prefill, short_conv
from b12x.sequence.gdn_decode import gdn_decode_out as kda_decode_out
from b12x.sequence.kda_prefill import kda_prefill_out

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.recurrent import prepare_sequence_binding
from hyperflare_recipes.components.kda_speculation import _record, _record_fused, register_recording
from .examples import declaration_tensor
from ignition.preparation.tuning import declare, register_finalizer
from hyperflare_recipes.components.recurrent import run_short_conv

from .projections import prepare_projection


class PreparedKDA:
    def __init__(self, weights, source, state, metadata, *, mode, eps, session, name, workspace, buffers, records=None,
                 chunk_rows=None):
        mode = "decode" if mode == "verify" else mode
        self.recording, self.state, self.metadata = records is not None, state, metadata
        self.weights, self.eps = weights, eps
        tokens, hidden = source.shape
        if chunk_rows is not None and (mode != "prefill" or not 0 < chunk_rows < tokens or tokens % chunk_rows):
            raise ValueError("KDA chunked projections require prefill with chunk_rows dividing tokens")
        self.tokens, self.chunk_rows, self.fused = tokens, chunk_rows, None
        heads, width = state.recurrent.shape[1], state.recurrent.shape[1] * 128
        device = source.device

        def buffer(key, channels):
            role = 'kimi.hidden_output' if key == 'output' else 'kda.' + key
            return declaration_tensor(buffers, role, (tokens, channels), torch.bfloat16, device)

        self.heads, self.width = heads, width

        self.forget = buffer("forget_input", 128)
        raw_g = buffer("raw_g", width)
        mixed = buffer("mixed", 3 * width)
        recurrence, gated = buffer("recurrence", width), buffer("gated", width)
        columns = (4 * width + 128 + heads + 7) // 8 * 8
        self.input = buffer("input", columns)
        qkv, self.forget_source, gate, beta, _ = self.input.split(
            (3 * width, 128, width, heads, columns - 4 * width - 128 - heads), dim=-1)
        self.direct_forget = (
            tokens <= (64 if isinstance(weights["forget"], torch.Tensor) else 32)
            and self.forget_source.ndim == 2
            and self.forget_source.stride(1) == 1
            and self.forget_source.stride(0) % 8 == 0
            and self.forget_source.data_ptr() % 16 == 0
        )
        forget_decl = self.forget_source if self.direct_forget else self.forget
        proj_rows = tokens if chunk_rows is None else chunk_rows
        output_decl = buffer("output", hidden)
        self.projections = {key: prepare_projection(x, weights[key], y, session=session,
            name=name + "." + key, workspace=workspace) for key, x, y in (
                ("input", source[:proj_rows], self.input[:proj_rows]), ("forget", forget_decl, raw_g),
                ("output", gated[:proj_rows], output_decl[:proj_rows]))}
        sequences = metadata.query_start_loc.numel() - 1
        conv_args = dict(x=qkv, conv_weight=weights["convolution"], query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots, state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens, num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
            conv_state=state.convolution, out=mixed)
        caps = short_conv.Caps(device=device, mode=mode, channels=3 * width, kernel_size=4,
            max_tokens=tokens, max_seqs=sequences, max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=state.convolution.shape[-1] - 3)
        plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**conv_args))
        self.conv_plan = plan
        prepare_sequence_binding(plan, conv_args, session=session, name=name + ".conv", mode=mode,
            public_bind=short_conv.bind, bind_plan=True, workspace=workspace,
            set_binding=lambda binding: setattr(self, "convolution", binding))
        recurrent = state.recurrent if records is None else state.recurrent[:records[0].shape[0]]
        self.recurrent_state = recurrent
        common = dict(raw_g=raw_g.view(tokens, heads, 128), raw_beta=beta, A_log=weights["A_log"],
            dt_bias=weights["dt_bias"].view(heads, 128), recurrent_state=recurrent,
            num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
            output=(gated if mode == "decode" else recurrence).view(tokens, heads, 128))
        self.options, self.mode = {"lower_bound": -5.0}, mode
        if mode == "decode":
            self.options["eps"] = eps
            caps = gdn_decode.Caps(device=device, max_tokens=tokens, max_seqs=sequences,
                max_state_slots=recurrent.shape[0], key_heads=heads, value_heads=heads,
                state_index_columns=metadata.state_indices.shape[1], gate_activation="sigmoid", null_state_index=0,
                recover_speculative_state=records is not None)
            args = dict(common, mixed_qkv=mixed, z=gate.view(tokens, heads, 128), norm_weight=weights["norm"],
                query_start_loc=metadata.query_start_loc, num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices)
            if records is not None:
                args.update(correction_cache=records[0], kg_cache=records[1])
                self.handle = register_recording(self)
            plan = gdn_decode.plan(caps, invocation=gdn_decode.invocation_from_tensors(caps, **args))
            bind, method = gdn_decode.bind_kda, "bind_kda"
        else:
            caps = kda_prefill.Caps(device=device, max_tokens=tokens, max_seqs=sequences,
                max_state_slots=state.recurrent.shape[0], heads=heads, null_state_index=0)
            q, k, v = (x.view(tokens, heads, 128) for x in mixed.split(width, dim=-1))
            args = dict(common, q=q, k=k, v=v, cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices, final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices, checkpoint_offsets=metadata.checkpoint_offsets)
            plan = kda_prefill.plan(caps, invocation=kda_prefill.invocation_from_tensors(**args))
            bind, method = kda_prefill.bind, "bind"
            self.norm = PreparedGatedRMSNorm(recurrence.view(tokens, heads, 128), gate.view(tokens, heads, 128),
                weights["norm"], gated.view(tokens, heads, 128), metadata.num_tokens, eps=eps)
        self.plan = plan
        prepare_sequence_binding(plan, args, session=session, name=name + ".recurrence", mode=mode,
            public_bind=bind, bind_method=method, workspace=workspace, run_options=self.options,
            set_binding=lambda binding: setattr(self, "recurrence", binding))
        self.fused_plan = None
        if self.recording:
            try:
                self.fused_plan = gdn_decode.plan_kda_fused_verify(
                    self.plan,
                    self.conv_plan,
                    conv_weight=weights["convolution"],
                    norm_weight=weights["norm"],
                    conv_state=state.convolution,
                )
            except ValueError as error:
                import warnings

                warnings.warn(f"KDA fused verify disabled for this layer: {error}", stacklevel=2)
            else:
                declare(
                    session,
                    (
                        self.fused_plan.request(
                            name=name + ".fused_verify",
                            prepare_call=lambda _state: PreparedCall(run=lambda: None),
                        ),
                    ),
                )
        for projection in self.projections.values():
            projection.functional(session=session)
        if mode == "prefill":
            self.norm.functional(session=session, dynamic_live=True)
        register_finalizer(session, self._finalize)
        if workspace is not None:
            workspace.register_preparation_release(self._release_bindings)

    def _finalize(self):
        self.conv_bytes = self.conv_plan.scratch_specs()[0].nbytes
        self.recurrence_bytes = sum(spec.nbytes for spec in self.plan.scratch_specs())
        if self.recording and self.fused_plan is not None:
            try:
                self.fused = gdn_decode.prepare_kda_fused_verify(
                    self.recurrence,
                    self.convolution,
                    retain_examples=False,
                    plan=self.fused_plan,
                )
            except ValueError as error:
                import warnings

                warnings.warn(f"KDA fused verify disabled for this layer: {error}", stacklevel=2)
        self.input = self.forget = self.forget_source = self.metadata = None

    def _release_bindings(self):
        self.convolution = self.recurrence = None

    def input_plans(self):
        proj = self.projections["input"]
        return tuple(p for p in (proj.plan, getattr(proj, "quantizer_plan", None)) if p is not None)

    def output_plans(self):
        proj = self.projections["output"]
        return tuple(p for p in (proj.plan, getattr(proj, "quantizer_plan", None)) if p is not None)

    def all_plans(self):
        forget = self.projections["forget"]
        forget_plans = tuple(p for p in (forget.plan, getattr(forget, "quantizer_plan", None)) if p is not None)
        fused = (self.fused_plan,) if self.fused_plan is not None else ()
        return (*self.input_plans(), *self.output_plans(), *forget_plans, self.conv_plan, self.plan, *fused)

    def project_input_chunk(self, source_chunk):
        return self.projections["input"](source_chunk)

    def project_output_chunk(self, gated_chunk):
        return self.projections["output"](gated_chunk)

    def run_core(self, projected, metadata, *, records=None):
        """Run forget projection, short convolution, recurrence, and gated RMSNorm over full projected rows."""
        if metadata is None:
            raise ValueError("KDA execution requires invocation metadata")
        if self.recording and records is None:
            raise ValueError("KDA verification requires invocation records")
        tokens, heads, width = projected.shape[0], self.heads, self.width
        qkv, forget, gate, beta, _ = projected.split(
            (3 * width, 128, width, heads, projected.shape[1] - 4 * width - 128 - heads), dim=-1)
        if tokens == 1 or self.direct_forget:
            forget_input = forget
        else:
            forget_input = torch.empty((tokens, 128), dtype=projected.dtype, device=projected.device)
            forget_input.copy_(forget)
        raw_g = self.projections["forget"](forget_input).view(tokens, heads, 128)
        gate = gate.view(tokens, heads, 128)
        if self.recording and self.fused is not None:
            output = torch.empty((tokens, heads, 128), dtype=projected.dtype, device=projected.device)
            _record_fused([qkv, raw_g, beta, gate, self.weights["A_log"], self.weights["dt_bias"].view(heads, 128),
                self.weights["norm"], self.weights["convolution"], metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.accepted_tokens, metadata.state_indices,
                metadata.num_seqs, metadata.num_tokens], self.recurrent_state, output, *records,
                self.state.convolution, self.handle)
            return output.reshape(tokens, -1)
        mixed = torch.empty((tokens, 3 * width), dtype=projected.dtype, device=projected.device)
        conv_scratch = torch.empty(self.conv_bytes, dtype=torch.uint8, device=projected.device)
        run_short_conv(self.conv_plan, x=qkv, conv_weight=self.weights["convolution"],
            query_start_loc=metadata.query_start_loc, state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh, num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
            conv_state=self.state.convolution, out=mixed, scratch=conv_scratch)
        output = torch.empty((tokens, heads, 128), dtype=projected.dtype, device=projected.device)
        dt_bias = self.weights["dt_bias"].view(heads, 128)
        if self.recording:
            scratch = torch.empty(self.recurrence_bytes, dtype=torch.uint8, device=projected.device)
            _record([mixed, raw_g, beta, gate, self.weights["A_log"], dt_bias, self.weights["norm"],
                metadata.query_start_loc, metadata.accepted_tokens, metadata.state_indices,
                metadata.num_seqs, metadata.num_tokens], self.recurrent_state, output,
                *records, scratch, self.handle)
        elif self.mode == "decode":
            kda_decode_out(mixed, raw_g, beta, gate, self.weights["A_log"], dt_bias,
                self.weights["norm"], self.recurrent_state, metadata.query_start_loc,
                metadata.accepted_tokens, metadata.state_indices, metadata.num_seqs,
                metadata.num_tokens, output, self.eps, 128 ** -.5, -5.0, self.plan.handle)
        else:
            scratch = torch.empty(self.recurrence_bytes, dtype=torch.uint8, device=projected.device)
            q, k, v = (value.view(tokens, heads, 128) for value in mixed.split(width, dim=-1))
            kda_prefill_out([q, k, v, raw_g, beta, self.weights["A_log"], dt_bias,
                metadata.query_start_loc, metadata.initial_state_indices, metadata.final_state_indices,
                metadata.checkpoint_state_indices, metadata.checkpoint_offsets, metadata.num_seqs,
                metadata.num_tokens], scratch, self.recurrent_state, output,
                self.plan.handle, -5.0, None, 1e-6, None, None)
            output = self.norm(output, gate, live=metadata.num_tokens)
        return output.reshape(tokens, -1)

    def __call__(self, source, metadata=None, *, records=None):
        if metadata is None:
            raise ValueError("KDA execution requires invocation metadata")
        if self.recording and records is None:
            raise ValueError("KDA verification requires invocation records")
        if self.chunk_rows is None:
            projected = self.projections["input"](source)
            gated = self.run_core(projected, metadata, records=records)
            return self.projections["output"](gated)
        step = self.chunk_rows
        projected = torch.cat([self.project_input_chunk(source[b:b + step]) for b in range(0, source.shape[0], step)], dim=0)
        gated = self.run_core(projected, metadata, records=records)
        return torch.cat([self.project_output_chunk(gated[b:b + step]) for b in range(0, gated.shape[0], step)], dim=0)

    def run_fused(self, reads, recurrent_state, output, corrections, keys_gates, convolution_state):
        (qkv, raw_g, raw_beta, z, A_log, dt_bias, norm_weight, conv_weight, query_start_loc,
         convolution_slots, fresh, accepted_tokens, state_indices, num_seqs, num_tokens) = reads
        binding = SimpleNamespace(raw_g=raw_g, raw_beta=raw_beta, A_log=A_log, dt_bias=dt_bias,
            recurrent_state=recurrent_state, query_start_loc=query_start_loc, state_indices=state_indices,
            num_accepted_tokens=accepted_tokens,
            num_seqs=num_seqs, num_tokens=num_tokens, output=output, z=z, norm_weight=norm_weight,
            correction_cache=corrections, kg_cache=keys_gates)
        convolution = SimpleNamespace(x=qkv, conv_weight=conv_weight, state_slot_ids=convolution_slots,
            state_is_fresh=fresh, num_accepted_tokens=accepted_tokens, conv_state=convolution_state,
            query_start_loc=query_start_loc, num_seqs=num_seqs, num_tokens=num_tokens)
        self.fused.run_dynamic(binding, convolution, scale=128 ** -.5, lower_bound=-5.0, eps=self.eps)

    def run_recorded(self, reads, recurrent_state, output, corrections, keys_gates, scratch):
        (mixed_qkv, raw_g, raw_beta, z, A_log, dt_bias, norm_weight, query_start_loc,
         num_accepted_tokens, state_indices, num_seqs, num_tokens) = reads
        binding = gdn_decode.bind_kda(self.plan, scratch=scratch,
            mixed_qkv=mixed_qkv, raw_g=raw_g, raw_beta=raw_beta, z=z, A_log=A_log,
            dt_bias=dt_bias, norm_weight=norm_weight, recurrent_state=recurrent_state,
            query_start_loc=query_start_loc, num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices, num_seqs=num_seqs, num_tokens=num_tokens,
            output=output, correction_cache=corrections, kg_cache=keys_gates)
        gdn_decode.run_kda(binding, lower_bound=-5.0, eps=self.eps)
