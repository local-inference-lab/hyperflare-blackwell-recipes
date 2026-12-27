# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mamba-2 projection, causal convolution, SSD, and grouped gated norm."""

import torch
from b12x.sequence import short_conv

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.gated_norm import (
    PreparedGatedRMSNorm,
    supports_fused_gated_rmsnorm_nvfp4,
)
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mamba import PreparedMambaScan, PreparedMambaUpdate
from hyperflare_recipes.components.mamba_speculation import PreparedMambaVerification
from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
from hyperflare_recipes.components.recurrent import DeltaMetadata, prepare_sequence_binding, run_short_conv
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena

from .overlap_tuning import (
    MAMBA_OVERLAP_RACE_MAX_TOKENS,
    OVERLAP_SCHEDULE_OVERLAPPED,
    OVERLAP_SCHEDULE_SERIAL,
    OVERLAP_SCHEDULES,
    ProjectionOverlapTrial,
    child_plans_digest,
    collect_projection_plans,
    default_mamba_overlap_schedule,
    make_bf16_input_patterns,
    make_projection_overlap_key,
    mark_projection_overlap_functional,
    register_projection_overlap_target,
    session_autotune_enabled,
    weight_format_signature,
)


def _metadata(metadata):
    return {name: getattr(metadata, name) for name in (
        "query_start_loc", "convolution_slots", "fresh", "accepted_tokens", "state_indices",
        "initial_state_indices", "final_state_indices", "num_seqs", "num_tokens")}


class _MambaOverlapForward:
    def __init__(self, mamba, source_buf, output_buf, metadata, state, schedule, *,
                 records=None, replay_state=None, tree_parent=None, tree_mask=None):
        self.mamba = mamba
        self.source_buf = source_buf
        self.output_buf = output_buf
        self.metadata = metadata
        self.state = state
        self.schedule = schedule
        self.records = records
        self.replay_state = replay_state
        self.tree_parent = tree_parent
        self.tree_mask = tree_mask

    def __call__(self):
        result = self.mamba._run_overlap_schedule(
            self.source_buf,
            self.metadata,
            self.state,
            schedule=self.schedule,
            records=self.records,
            replay_state=self.replay_state,
            tree_parent=self.tree_parent,
            tree_mask=self.tree_mask,
        )
        self.output_buf.copy_(result)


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
        default_schedule = default_mamba_overlap_schedule(tokens, source.device)
        autotune_overlap = session_autotune_enabled(session)
        base_eligible = (
            self.split_input
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and isinstance(self.input_gate, (QuantizedProjection, UnquantizedProjection))
            and self.input_gate.bias is None
        )
        overlap_eligible = base_eligible and (
            tokens <= MAMBA_OVERLAP_RACE_MAX_TOKENS
            if autotune_overlap
            else default_schedule == OVERLAP_SCHEDULE_OVERLAPPED
        )
        from b12x.gemm.blockscaled import NVFP4LinearWeight

        out_weight = weights["output"]
        norm_head_dim = width // groups
        self._fused_nvfp4_output = (
            not overlap_eligible
            and isinstance(out_weight, NVFP4LinearWeight)
            and getattr(out_weight, "activation_global_scale", None) is not None
            and (tokens >= 128 or getattr(session, "native_dense_activations", False))
            and workspace is not None
            and supports_fused_gated_rmsnorm_nvfp4(
                source.device,
                m=tokens,
                num_heads=groups,
                head_dim=norm_head_dim,
                gate_activation="silu",
                weight_dtype=weights["output_norm"].dtype,
            )
        )
        nvfp4_enc = None
        if self._fused_nvfp4_output:
            from b12x.quantization import nvfp4

            sf_shape = nvfp4.fused_gated_rmsnorm_nvfp4_scale_shape(tokens, groups, norm_head_dim)
            nvfp4_enc = (
                declaration_tensor(
                    examples, "nemotron.target.mamba.gated_fp4", (tokens, width // 2), torch.uint8, source.device
                ),
                declaration_tensor(
                    examples, "nemotron.target.mamba.gated_sf", sf_shape, torch.uint8, source.device
                ),
            )
            self.output = QuantizedProjection(
                gated,
                out_weight,
                partial,
                session=session,
                name=name + ".output",
                activation_mode="quantized",
                workspace=workspace,
                encoded=nvfp4_enc,
            )
        else:
            self.output = prepare_projection(gated, out_weight, partial, session=session,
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
        self.norm = PreparedGatedRMSNorm(
            recurrence.view(tokens, groups, norm_head_dim),
            gate.view(tokens, groups, norm_head_dim),
            weights["output_norm"].view(groups, norm_head_dim),
            None if self._fused_nvfp4_output else gated.view(tokens, groups, norm_head_dim),
            metadata.num_tokens,
            eps=c["layer_norm_epsilon"],
            activation="silu",
            norm_before_gate=False,
            session=session,
            name=name + ".gated_norm",
            encoded=nvfp4_enc,
            global_scale=out_weight.activation_global_scale if self._fused_nvfp4_output else None,
        )
        self.layer_weights = {key: weights[key] for key in ("convolution", "convolution_bias", "A", "D", "dt_bias")}
        self.heads, self.dim, self.groups, self.dstate = heads, dim, groups, n
        self.width, self.channels = width, channels
        self._tokens = int(tokens)
        self._hidden = int(source.shape[1])
        self._device = source.device
        self._sequences = int(sequences)
        self._index_dtype = metadata.initial_state_indices.dtype
        self._conv_slot_dtype = metadata.convolution_slots.dtype
        self._overlap_owner = None
        self._overlap_handle = None
        self._overlap_workspace = None
        self._trial_state = None
        self._trial_records = None
        self.concurrent_gate = None
        self.overlap_schedule = OVERLAP_SCHEDULE_SERIAL

        if overlap_eligible:
            parallel = [self.input_xbc_dt.plan]
            if self.convolution_plan is not None:
                parallel.append(self.convolution_plan)
            if getattr(self.recurrence, "plan", None) is not None:
                parallel.append(self.recurrence.plan)
            overlap_owner = ConcurrentProjectionChain(
                (self.input_gate,), parallel_plans=parallel, session=session, workspace=workspace,
            )
            if autotune_overlap:
                self._overlap_owner = overlap_owner
                self._overlap_workspace = workspace
                self._trial_state = state
                self._trial_records = records
                self.overlap_schedule = default_schedule
                self.concurrent_gate = (
                    overlap_owner if default_schedule == OVERLAP_SCHEDULE_OVERLAPPED else None
                )
                overlap_key = make_projection_overlap_key(
                    kind="mamba_input_gate",
                    rows=tokens,
                    hidden=source.shape[1],
                    device=source.device,
                    signature={
                        "recipe": "nemotron_h",
                        "cls": "PreparedMamba",
                        "mode": str(mode),
                        "tree_mode": self.tree_mode,
                        "verification_width": self.verification_width,
                        "ring_length": (
                            int(records[0].shape[2])
                            if (mode == "verify" and records is not None)
                            else 0
                        ),
                        "sequences": int(sequences),
                        "heads": int(heads),
                        "dim": int(dim),
                        "groups": int(groups),
                        "dstate": int(n),
                        "width": int(width),
                        "channels": int(channels),
                        "conv_kernel": int(c["conv_kernel"]),
                        "conv_cols": int(state.convolution.shape[-1]),
                        "world_size": 1 if shard is None else int(shard.world_size),
                        "gate_format": weight_format_signature(input_weight["gate"]),
                        "xbc_dt_format": weight_format_signature(input_weight["xbc_dt"]),
                        "state_dtype": str(state.recurrent.dtype),
                        "conv_dtype": str(state.convolution.dtype),
                    },
                )
                state_slots = int(state.convolution.shape[0])
                active_seqs = (
                    1
                    if mode == "prefill"
                    else min(tokens, int(sequences), max(1, state_slots - 1))
                )
                used_slots = active_seqs + 1
                conv_slot_bytes = (
                    int(state.convolution[0].numel()) * state.convolution.element_size()
                )
                ssm_slot_bytes = (
                    int(state.recurrent[0].numel()) * state.recurrent.element_size()
                )
                rec_slot_bytes = (
                    sum(int(r[0].numel()) * r.element_size() for r in records)
                    if (mode == "verify" and records is not None)
                    else 0
                )
                estimated_trial_bytes = (
                    (tokens * source.shape[1] * 5 + tokens * width) * 2
                    + used_slots * (2 * (conv_slot_bytes + ssm_slot_bytes) + rec_slot_bytes)
                )
                self._overlap_handle = register_projection_overlap_target(
                    session,
                    key=overlap_key,
                    default_schedule=default_schedule,
                    make_trial=self._build_overlap_trial,
                    apply_schedule=self.apply_overlap_schedule,
                    plan_signature=self._overlap_plan_digest,
                    numerics="bf16-mamba-gate-overlap-v1",
                    estimated_trial_bytes=estimated_trial_bytes,
                    workspace=workspace,
                    coordinator=coordinator,
                )
            else:
                self.concurrent_gate = overlap_owner
                self.overlap_schedule = OVERLAP_SCHEDULE_OVERLAPPED

    def functional(self, *, session):
        if self.split_input:
            overlap = self._overlap_owner if self._overlap_owner is not None else self.concurrent_gate
            if overlap is not None:
                overlap.functional(session=session)
            else:
                self.input_gate.functional(session=session)
            self.input_xbc_dt.functional(session=session)
        else:
            self.input.functional(session=session)
        self.output.functional(session=session)
        if self.reduce is not None:
            self.reduce.functional(session=session)
        self.norm.functional(session=session, dynamic_live=True)
        if self._overlap_handle is not None:
            mark_projection_overlap_functional(
                session, self._overlap_handle, workspace=self._overlap_workspace
            )
        return self

    def apply_overlap_schedule(self, schedule: str) -> None:
        """Bind the selected gate-projection schedule and release preparation-only references."""
        if schedule not in OVERLAP_SCHEDULES:
            raise ValueError(f"unsupported Mamba overlap schedule: {schedule!r}")
        owner = self._overlap_owner if self._overlap_owner is not None else self.concurrent_gate
        if schedule == OVERLAP_SCHEDULE_OVERLAPPED:
            if owner is None:
                raise ValueError("cannot enable Mamba overlap without a prepared ConcurrentProjectionChain")
            self.concurrent_gate = owner
        else:
            self.concurrent_gate = None
        self.overlap_schedule = schedule
        self._overlap_owner = None
        self._overlap_handle = None
        self._overlap_workspace = None
        self._trial_state = None
        self._trial_records = None

    def _overlap_plans(self) -> tuple[tuple[str, object], ...]:
        return collect_projection_plans(
            ("input_gate", self.input_gate),
            ("input_xbc_dt", self.input_xbc_dt),
            extra_plans=(
                ("convolution", self.convolution_plan),
                ("recurrence", getattr(self.recurrence, "plan", None)),
            ),
        )

    def _overlap_plan_digest(self) -> str:
        return child_plans_digest(self._overlap_plans())

    def _run_recurrence_and_norm(
        self,
        source,
        metadata,
        state,
        *,
        overlap,
        records=None,
        replay_state=None,
        tree_parent=None,
        tree_mask=None,
    ):
        c = self.layer_weights
        width, channels, heads, dim = self.width, self.channels, self.heads, self.dim
        pending_gate = None
        if self.split_input:
            if overlap is not None:
                pending_gate = overlap.start(source)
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
                    else overlap.finish(pending_gate, recurrent))
        norm_shape = (tokens, self.groups, width // self.groups)
        return self.norm(recurrent.view(norm_shape), gate.view(norm_shape), live=metadata.num_tokens)

    def _run_overlap_schedule(
        self,
        source,
        metadata,
        state,
        *,
        schedule: str,
        records=None,
        replay_state=None,
        tree_parent=None,
        tree_mask=None,
    ):
        if schedule == OVERLAP_SCHEDULE_SERIAL:
            overlap = None
        elif schedule == OVERLAP_SCHEDULE_OVERLAPPED:
            overlap = self._overlap_owner if self._overlap_owner is not None else self.concurrent_gate
            if overlap is None:
                raise ValueError("cannot run overlapped Mamba schedule without an active overlap owner")
        else:
            raise ValueError(f"unsupported Mamba overlap schedule: {schedule!r}")
        return self._run_recurrence_and_norm(
            source,
            metadata,
            state,
            overlap=overlap,
            records=records,
            replay_state=replay_state,
            tree_parent=tree_parent,
            tree_mask=tree_mask,
        ).flatten(1)

    def _build_overlap_trial(self) -> ProjectionOverlapTrial:
        state = self._trial_state
        if state is None:
            raise RuntimeError("Mamba overlap trial requires preparation state before schedule binding")
        device = self._device
        tokens, hidden, width = self._tokens, self._hidden, self.width
        sequences = self._sequences
        state_slots = int(state.convolution.shape[0])
        if state_slots < 2:
            raise ValueError(f"Mamba overlap trial requires at least 2 state slots, got {state_slots}")

        source_buf, bench_patterns, holdout_patterns = make_bf16_input_patterns(tokens, hidden, device)
        output_buf = torch.empty((tokens, width), dtype=torch.bfloat16, device=device)

        trial_meta = DeltaMetadata.allocate(sequences, device)
        if self.mode == "prefill":
            active_seqs = 1
            lengths = [tokens] + [0] * (sequences - 1)
        elif self.mode == "decode":
            active_seqs = min(tokens, sequences, state_slots - 1)
            lengths = [1] * active_seqs + [0] * (sequences - active_seqs)
        else:
            active_seqs = min(sequences, state_slots - 1, tokens)
            live_tokens = min(tokens, active_seqs * self.verification_width)
            q, rem = divmod(live_tokens, active_seqs)
            lengths = [q + (i < rem) for i in range(active_seqs)] + [0] * (sequences - active_seqs)

        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
        active_tokens = cu[-1]
        trial_meta.query_start_loc.copy_(torch.tensor(cu, dtype=torch.int32, device=device))
        slots_list = [i + 1 if i < active_seqs else -1 for i in range(sequences)]
        trial_meta.convolution_slots.copy_(torch.tensor(slots_list, dtype=self._conv_slot_dtype, device=device))
        idx_tensor = torch.tensor(slots_list, dtype=self._index_dtype, device=device)
        trial_meta.initial_state_indices.copy_(idx_tensor)
        trial_meta.final_state_indices.copy_(idx_tensor)
        trial_meta.fresh.zero_()
        trial_meta.accepted_tokens.fill_(1)
        trial_meta.num_seqs.fill_(active_seqs)
        trial_meta.num_tokens.fill_(active_tokens)

        used_slots = active_seqs + 1
        conv_gen = torch.Generator(device=device).manual_seed(821)
        init_conv = torch.randn(
            (used_slots, *state.convolution.shape[1:]),
            generator=conv_gen,
            dtype=state.convolution.dtype,
            device=device,
        )
        init_conv.mul_(0.1)
        init_conv[0].zero_()

        ssm_gen = torch.Generator(device=device).manual_seed(822)
        init_ssm = torch.randn(
            (used_slots, *state.recurrent.shape[1:]),
            generator=ssm_gen,
            dtype=state.recurrent.dtype,
            device=device,
        )
        init_ssm.mul_(0.1)
        init_ssm[0].zero_()

        records = self._trial_records if self.mode == "verify" else None
        replay_state = None
        tree_parent = None
        tree_mask = None
        ring_half = 0
        extra_nbytes = 0
        if self.mode == "verify":
            if records is None:
                raise RuntimeError("Mamba verify overlap trial requires replay records")
            ring_slots = int(records[0].shape[0])
            ring_half = int(records[0].shape[2]) // 2
            ring_start = torch.zeros((ring_slots,), dtype=torch.int32, device=device)
            pending_count = torch.full((ring_slots,), ring_half, dtype=torch.int32, device=device)
            replay_state = (ring_start, pending_count)
            extra_nbytes += ring_start.nbytes + pending_count.nbytes
            if self.tree_mode:
                parent_cpu = torch.full((tokens,), -1, dtype=torch.int32)
                mask_cpu = torch.zeros((tokens,), dtype=torch.int32)
                for s in range(active_seqs):
                    q0, q1 = cu[s], cu[s + 1]
                    for t in range(q1 - q0):
                        parent_cpu[q0 + t] = -1 if t == 0 else t - 1
                        mask_cpu[q0 + t] = (1 << (t + 1)) - 1
                tree_parent = parent_cpu.to(device=device)
                tree_mask = mask_cpu.to(device=device)
                extra_nbytes += tree_parent.nbytes + tree_mask.nbytes

        saved: dict[str, object] = {}

        def prepare_state() -> None:
            saved["conv"] = state.convolution[:used_slots].detach().to(device="cpu", copy=True)
            saved["ssm"] = state.recurrent[:used_slots].detach().to(device="cpu", copy=True)
            if records is not None:
                saved["records"] = tuple(
                    r[:used_slots].detach().to(device="cpu", copy=True) for r in records
                )

        def reset_state() -> None:
            state.convolution[:used_slots].copy_(init_conv)
            state.recurrent[:used_slots].copy_(init_ssm)
            if replay_state is not None:
                replay_state[0].zero_()
                replay_state[1].fill_(ring_half)
            output_buf.fill_(float("nan"))

        def cleanup() -> None:
            if "conv" in saved:
                state.convolution[:used_slots].copy_(saved["conv"])
            if "ssm" in saved:
                state.recurrent[:used_slots].copy_(saved["ssm"])
            if records is not None and "records" in saved:
                for dst, src in zip(records, saved["records"], strict=True):
                    dst[:used_slots].copy_(src)
            saved.clear()

        def make_producer(pattern: torch.Tensor):
            def _produce() -> None:
                source_buf.copy_(pattern)
                reset_state()

            return _produce

        bench_producers = tuple(make_producer(p) for p in bench_patterns)
        holdout_producers = tuple(make_producer(p) for p in holdout_patterns)

        def build_candidate_forward(schedule: str):
            return _MambaOverlapForward(
                self,
                source_buf,
                output_buf,
                trial_meta,
                state,
                schedule,
                records=records,
                replay_state=replay_state,
                tree_parent=tree_parent,
                tree_mask=tree_mask,
            )

        resident_bytes = (
            source_buf.nbytes
            + output_buf.nbytes
            + sum(t.nbytes for t in bench_patterns)
            + sum(t.nbytes for t in holdout_patterns)
            + init_conv.nbytes
            + init_ssm.nbytes
            + extra_nbytes
        )
        return ProjectionOverlapTrial(
            build_candidate_forward=build_candidate_forward,
            plans=self._overlap_plans(),
            output_tensor=output_buf,
            produce_inputs=bench_producers,
            holdout_producers=holdout_producers,
            reset_output=reset_state,
            prepare_state=prepare_state,
            cleanup=cleanup,
            resident_bytes=resident_bytes,
            signature_kind="prefill" if self.mode == "prefill" else "decode",
            numerics="bf16-mamba-gate-overlap-v1",
        )

    def __call__(self, source, metadata, state, *, records=None, replay_state=None, tree_parent=None, tree_mask=None):
        gated = self._run_recurrence_and_norm(
            source,
            metadata,
            state,
            overlap=self.concurrent_gate,
            records=records,
            replay_state=replay_state,
            tree_parent=tree_parent,
            tree_mask=tree_mask,
        )
        if self._fused_nvfp4_output:
            output = self.output(source, encoded_bases=gated, prequantized=True)
        else:
            output = self.output(gated.flatten(1))
        return output if self.reduce is None else self.reduce(output)
