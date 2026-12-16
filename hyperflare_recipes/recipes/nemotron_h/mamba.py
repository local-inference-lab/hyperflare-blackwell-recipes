# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mamba-2 projection, causal convolution, SSD, and grouped gated norm."""

import torch
from b12x.sequence import short_conv

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mamba import PreparedMambaScan, PreparedMambaUpdate
from hyperflare_recipes.components.mamba_speculation import PreparedMambaVerification
from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
from hyperflare_recipes.components.recurrent import prepare_sequence_binding, run_short_conv
from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena


def _metadata(metadata):
    return {name: getattr(metadata, name) for name in (
        "query_start_loc", "convolution_slots", "fresh", "accepted_tokens", "state_indices",
        "initial_state_indices", "final_state_indices", "num_seqs", "num_tokens")}


class PreparedMamba:
    def __init__(self, weights, source, state, metadata, config, *, mode, session, name, workspace,
                 shard=None, runtime=None, coordinator=None,
                 replay=None, records=None, verification_width=1, examples=None, tree_mode=False):
        c, tokens = config.text, source.shape[0]
        heads = config.local_mamba_heads(shard)
        dim, n, groups = c["mamba_head_dim"], c["ssm_state_size"], config.local_n_groups(shard)
        width, channels = config.local_mamba_width(shard), config.local_convolution_width(shard)

        def buffer(role, columns):
            return declaration_tensor(examples, "nemotron.target.mamba." + role,
                                      (tokens, columns), torch.bfloat16, source.device)

        input_weight = weights["input"]
        self.split_input = isinstance(input_weight, dict)
        if self.split_input:
            gate = buffer("gate", width)
            xbc_dt = buffer("xbc_dt", channels + heads)
            xbc, dt = xbc_dt.split((channels, heads), dim=-1)
            self.input = None
            self.input_gate = prepare_projection(source, input_weight["gate"], gate, session=session,
                name=name + ".input_gate", activation_mode="auto", workspace=workspace)
            self.input_xbc_dt = prepare_projection(source, input_weight["xbc_dt"], xbc_dt, session=session,
                name=name + ".input_xbc_dt", activation_mode="auto", workspace=workspace)
        else:
            projected = buffer("projected", width + channels + heads)
            gate, xbc, dt = projected.split((width, channels, heads), dim=-1)
            self.input = prepare_projection(source, input_weight, projected, session=session,
                name=name + ".input", activation_mode="auto", workspace=workspace)
            self.input_gate = self.input_xbc_dt = None
        mixed, output = buffer("mixed", channels), buffer("output", config.hidden)
        partial = buffer("partial", config.hidden) if runtime is not None else output
        recurrence, gated = buffer("recurrence", width), buffer("gated", width)
        self.output = prepare_projection(gated, weights["output"], partial, session=session,
            name=name + ".output", activation_mode="auto", workspace=workspace)
        self.reduce = None if runtime is None else PreparedAllReduce(
            partial, output, runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduce")
        sequences = metadata.query_start_loc.numel() - 1
        self.tree_mode = bool(tree_mode)
        self.verification_width = int(verification_width)
        if mode == "verify" and self.tree_mode:
            self.convolution_plan = None
        else:
            args = dict(x=xbc, conv_weight=weights["convolution"], conv_bias=weights["convolution_bias"],
                query_start_loc=metadata.query_start_loc, state_slot_ids=metadata.convolution_slots,
                state_is_fresh=metadata.fresh, num_accepted_tokens=metadata.accepted_tokens,
                num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens,
                conv_state=state.convolution, out=mixed)
            conv_mode = "decode" if mode == "verify" else mode
            caps = short_conv.Caps(device=source.device, mode=conv_mode, channels=channels, kernel_size=c["conv_kernel"],
                max_tokens=tokens, max_seqs=sequences, max_state_slots=state.convolution.shape[0],
                max_speculative_tokens=state.convolution.shape[-1] - c["conv_kernel"] + 1, round_before_silu=False)
            self.convolution_plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**args))
            prepare_sequence_binding(self.convolution_plan, args, session=session, name=name + ".convolution",
                mode=conv_mode, public_bind=short_conv.bind, bind_plan=True, workspace=workspace,
                set_binding=lambda binding: None)
        x, B, C = mixed.split((width, groups * n, groups * n), dim=-1)
        delta = _metadata(metadata)
        recurrence_args = dict(x=x.view(tokens, heads, dim), B=B.view(tokens, groups, n), C=C.view(tokens, groups, n),
            dt=dt, A=weights["A"], D=weights["D"], dt_bias=weights["dt_bias"], recurrent_state=state.recurrent,
            cu_seqlens=metadata.query_start_loc, initial_state_indices=delta["initial_state_indices"],
            final_state_indices=delta["final_state_indices"], state_is_fresh=delta["fresh"],
            num_seqs=delta["num_seqs"], num_tokens=delta["num_tokens"], out=recurrence.view(tokens, heads, dim))
        self.mode = mode
        if mode == "verify":
            if replay is None or records is None:
                raise ValueError("Mamba verification requires replay state and continuation records")
            ring_start = torch.empty((replay.backing.shape[0],), dtype=torch.int32, device=source.device)
            pending_count = torch.empty_like(ring_start)
            self.recurrence = PreparedMambaVerification(recurrence_args, records, ring_start, pending_count,
                delta["final_state_indices"], width=verification_width, session=session,
                workspace=workspace, name=name + ".verification", has_tree_mask=self.tree_mode)
        elif mode == "decode":
            self.recurrence = PreparedMambaUpdate(recurrence_args, session=session, name=name + ".state_update")
        else:
            self.recurrence = PreparedMambaScan(recurrence_args, session=session, name=name + ".scan", workspace=workspace)
        self.norm = PreparedGatedRMSNorm(recurrence.view(tokens, groups, width // groups),
            gate.view(tokens, groups, width // groups), weights["output_norm"].view(groups, width // groups),
            gated.view(tokens, groups, width // groups), metadata.num_tokens, eps=c["layer_norm_epsilon"],
            activation="silu", norm_before_gate=False, session=session, name=name + ".gated_norm")
        overlap_max_tokens = 16 if torch.cuda.get_device_capability(source.device) == (12, 1) else 64
        self.concurrent_gate = None
        if (self.split_input and tokens <= overlap_max_tokens and isinstance(workspace, ScratchArena) and workspace.overlap
                and isinstance(self.input_gate, (QuantizedProjection, UnquantizedProjection))
                and self.input_gate.bias is None):
            parallel = [self.input_xbc_dt.plan]
            if self.convolution_plan is not None:
                parallel.append(self.convolution_plan)
            if getattr(self.recurrence, "plan", None) is not None:
                parallel.append(self.recurrence.plan)
            self.concurrent_gate = ConcurrentProjectionChain(
                (self.input_gate,), parallel_plans=parallel, session=session, workspace=workspace,
            )
        self.layer_weights = {key: weights[key] for key in ("convolution", "convolution_bias", "A", "D", "dt_bias")}
        self.heads, self.dim, self.groups, self.dstate = heads, dim, groups, n
        self.width, self.channels = width, channels

    def functional(self, *, session):
        if self.split_input:
            if self.concurrent_gate is not None:
                self.concurrent_gate.functional(session=session)
            else:
                self.input_gate.functional(session=session)
            self.input_xbc_dt.functional(session=session)
        else:
            self.input.functional(session=session)
        self.output.functional(session=session)
        if self.reduce is not None:
            self.reduce.functional(session=session)
        self.norm.functional(session=session, dynamic_live=True)
        return self

    def __call__(self, source, metadata, state, *, records=None, replay_state=None, tree_parent=None, tree_mask=None):
        c = self.layer_weights
        width, channels, heads, dim = self.width, self.channels, self.heads, self.dim
        pending_gate = None
        if self.split_input:
            if self.concurrent_gate is not None:
                pending_gate = self.concurrent_gate.start(source)
            xbc_dt = self.input_xbc_dt(source)
            tokens = xbc_dt.shape[0]
            xbc, dt = xbc_dt.split((channels, heads), dim=-1)
            out_dtype, out_device = xbc_dt.dtype, xbc_dt.device
        else:
            projection = self.input(source)
            tokens = projection.shape[0]
            gate, xbc, dt = projection.split((width, channels, heads), dim=-1)
            out_dtype, out_device = projection.dtype, projection.device
        delta = _metadata(metadata)
        if tree_parent is not None:
            from .litetree import run_tree_short_conv

            mixed = run_tree_short_conv(
                xbc, c["convolution"], c["convolution_bias"], state.convolution,
                delta["query_start_loc"], delta["convolution_slots"], delta["fresh"],
                tree_parent, max_width=self.verification_width,
            )
        else:
            mixed = torch.empty((tokens, channels), dtype=out_dtype, device=out_device)
            spec, = self.convolution_plan.scratch_specs()
            scratch = torch.empty(spec.nbytes, dtype=torch.uint8, device=out_device)
            run_short_conv(self.convolution_plan, scratch=scratch, x=xbc,
                conv_weight=c["convolution"], conv_bias=c["convolution_bias"],
                query_start_loc=delta["query_start_loc"], state_slot_ids=delta["convolution_slots"],
                state_is_fresh=delta["fresh"], num_accepted_tokens=delta["accepted_tokens"],
                num_seqs=delta["num_seqs"], num_tokens=delta["num_tokens"], conv_state=state.convolution,
                out=mixed)
        groups, dstate = self.groups, self.dstate
        x, B, C = mixed.split((width, groups * dstate, groups * dstate), dim=-1)
        recurrence = torch.empty((tokens, heads, dim), dtype=out_dtype, device=out_device)
        recurrence_args = dict(x=x.view(tokens, heads, dim), B=B.view(tokens, groups, dstate),
            C=C.view(tokens, groups, dstate), dt=dt, A=c["A"], D=c["D"], dt_bias=c["dt_bias"],
            recurrent_state=state.recurrent, cu_seqlens=metadata.query_start_loc,
            initial_state_indices=delta["initial_state_indices"], final_state_indices=delta["final_state_indices"],
            state_is_fresh=delta["fresh"], num_seqs=delta["num_seqs"], num_tokens=delta["num_tokens"],
            out=recurrence)
        if self.mode == "verify":
            if records is None or replay_state is None:
                raise ValueError("Mamba verification requires replay records and round-local metadata")
            recurrent = self.recurrence(recurrence_args, records, replay_state[0], replay_state[1],
                                        delta["final_state_indices"], tree_mask=tree_mask)
        else:
            recurrent = self.recurrence(recurrence_args)
        if self.split_input:
            gate = (self.input_gate(source) if pending_gate is None
                    else self.concurrent_gate.finish(pending_gate, recurrent))
        norm_shape = (tokens, self.groups, width // self.groups)
        gated = self.norm(recurrent.view(norm_shape), gate.view(norm_shape), live=metadata.num_tokens)
        output = self.output(gated.flatten(1))
        return output if self.reduce is None else self.reduce(output)
