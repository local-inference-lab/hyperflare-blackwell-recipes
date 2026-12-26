# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Ling-3.3-flash Kimi Delta Attention (no_kda_lora=True, safe_gate=-5.0)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.sequence import gdn_decode, kda_prefill, short_conv
from b12x.sequence.gdn_decode import gdn_decode_out as kda_decode_out
from b12x.sequence.kda_prefill import kda_prefill_out

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import (
    UnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.recurrent import (
    DeltaState,
    prepare_sequence_binding,
    run_short_conv,
)
from .state import shared_decl
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tuning import register_finalizer


@weight_container(
    (
        "qkv_proj",
        "f_proj",
        "g_proj",
        "b_proj",
        "o_proj",
        "convolution",
        "A_log",
        "dt_bias",
        "o_norm",
    )
)
@dataclass(frozen=True)
class KDALayerWeights:
    """One rank's head-sharded weights for a Ling-3.3-flash KDA layer (no_kda_lora=True)."""

    qkv_proj: object  # BlockFP8Weight or Tensor [3 * H_local * 128, 4096]
    f_proj: object  # BlockFP8Weight or Tensor [H_local * 128, 4096]
    g_proj: object  # BlockFP8Weight or Tensor [H_local * 128, 4096]
    b_proj: torch.Tensor  # BF16 [H_local, 4096]
    o_proj: object  # BlockFP8Weight or Tensor [4096, H_local * 128]
    convolution: torch.Tensor  # BF16 [3 * H_local * 128, 4] (concatenated q/k/v_conv1d)
    A_log: torch.Tensor  # FP32 [H_local]
    dt_bias: torch.Tensor  # FP32 [H_local * 128]
    o_norm: torch.Tensor  # BF16 [128]


@dataclass(frozen=True)
class KDAMetadata:
    """Device metadata for b12x short_conv + kda_prefill / gdn_decode."""

    query_start_loc: torch.Tensor  # [sequences + 1] int32
    convolution_slots: torch.Tensor  # [sequences] int64
    fresh: torch.Tensor  # [sequences] bool
    accepted_tokens: torch.Tensor  # [sequences] int32
    state_indices: torch.Tensor  # [sequences, 1] int64 (decode)
    initial_state_indices: torch.Tensor  # [sequences] int64 (prefill)
    final_state_indices: torch.Tensor  # [sequences] int64 (prefill)
    checkpoint_state_indices: torch.Tensor  # [0] int64
    checkpoint_offsets: torch.Tensor  # [S] int32
    num_seqs: torch.Tensor  # [1] int32
    num_tokens: torch.Tensor  # [1] int32

    @classmethod
    def allocate(cls, sequences: int, device: torch.device | str) -> KDAMetadata:
        return cls(
            query_start_loc=torch.zeros(
                (sequences + 1,), dtype=torch.int32, device=device
            ),
            convolution_slots=torch.zeros(
                (sequences,), dtype=torch.int64, device=device
            ),
            fresh=torch.zeros((sequences,), dtype=torch.bool, device=device),
            accepted_tokens=torch.ones((sequences,), dtype=torch.int32, device=device),
            state_indices=torch.zeros((sequences, 1), dtype=torch.int64, device=device),
            initial_state_indices=torch.zeros(
                (sequences,), dtype=torch.int64, device=device
            ),
            final_state_indices=torch.zeros(
                (sequences,), dtype=torch.int64, device=device
            ),
            checkpoint_state_indices=torch.zeros(
                (sequences,), dtype=torch.int64, device=device
            ),
            checkpoint_offsets=torch.zeros(
                (sequences,), dtype=torch.int32, device=device
            ),
            num_seqs=torch.zeros((1,), dtype=torch.int32, device=device),
            num_tokens=torch.zeros((1,), dtype=torch.int32, device=device),
        )


class PreparedLingKDA:
    """Prepared Ling-3.3-flash KDA branch using b12x short_conv, kda_prefill, and gdn_decode.

    Ling-3.3-flash uses ``no_kda_lora=True`` (direct ``f_proj`` and ``g_proj``),
    ``kda_safe_gate=True``, ``kda_lower_bound=-5.0``, ``short_conv_kernel_size=4``,
    and sigmoid-gated per-head RMSNorm (``o_norm``).
    """

    def __init__(
        self,
        weights: KDALayerWeights,
        source: torch.Tensor,
        state: DeltaState,
        metadata: KDAMetadata,
        *,
        mode: str,
        eps: float = 1e-6,
        lower_bound: float = -5.0,
        session,
        name: str,
        workspace,
    ):
        if mode not in ("prefill", "decode"):
            raise ValueError(
                f"PreparedLingKDA mode must be 'prefill' or 'decode', got {mode!r}"
            )
        tokens, hidden = source.shape
        device = source.device
        heads = int(weights.A_log.numel())
        width = heads * 128
        sequences = int(metadata.query_start_loc.numel()) - 1

        self.weights = weights
        self.state = state
        self.mode = mode
        self.heads = heads
        self.width = width
        self.eps = float(eps)
        self.lower_bound = float(lower_bound)

        qkv_decl = shared_decl(
            session, "kda.0", (tokens, 3 * width), torch.bfloat16, device
        )
        f_decl = shared_decl(session, "kda.1f", (tokens, width), torch.bfloat16, device)
        g_decl = shared_decl(session, "kda.1g", (tokens, width), torch.bfloat16, device)
        beta_decl = shared_decl(
            session, "kda.2", (tokens, heads), torch.bfloat16, device
        )
        mixed_decl = shared_decl(
            session, "kda.3", (tokens, 3 * width), torch.bfloat16, device
        )
        recurrence_decl = shared_decl(
            session, "kda.4", (tokens, width), torch.bfloat16, device
        )
        gated_decl = shared_decl(
            session, "kda.5", (tokens, width), torch.bfloat16, device
        )
        out_decl = shared_decl(
            session, "kda.6", (tokens, hidden), torch.bfloat16, device
        )

        self.qkv_proj = prepare_projection(
            source,
            weights.qkv_proj,
            qkv_decl,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
        ).functional(session=session)
        self.f_proj = prepare_projection(
            source,
            weights.f_proj,
            f_decl,
            session=session,
            name=f"{name}.f",
            workspace=workspace,
        ).functional(session=session)
        self.g_proj = prepare_projection(
            source,
            weights.g_proj,
            g_decl,
            session=session,
            name=f"{name}.g",
            workspace=workspace,
        ).functional(session=session)
        self.b_proj = UnquantizedProjection(
            source, weights.b_proj, beta_decl, session=session, name=f"{name}.b"
        ).functional(session=session)
        self.o_proj = prepare_projection(
            gated_decl,
            weights.o_proj,
            out_decl,
            session=session,
            name=f"{name}.o",
            workspace=workspace,
        ).functional(session=session)

        conv_args = dict(
            x=qkv_decl,
            conv_weight=weights.convolution,
            query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            conv_state=state.convolution,
            out=mixed_decl,
        )
        conv_caps = short_conv.Caps(
            device=device,
            mode=mode,
            channels=3 * width,
            kernel_size=4,
            max_tokens=tokens,
            max_seqs=sequences,
            max_state_slots=state.convolution.shape[0],
            max_speculative_tokens=state.convolution.shape[-1] - 3,
        )
        self.conv_plan = short_conv.plan(
            conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args)
        )
        prepare_sequence_binding(
            self.conv_plan,
            conv_args,
            session=session,
            name=f"{name}.conv",
            mode=mode,
            public_bind=short_conv.bind,
            bind_plan=True,
            workspace=workspace,
            set_binding=lambda binding: setattr(self, "convolution_binding", binding),
        )

        raw_g_decl = shared_decl(
            session, "kda.7", (tokens, width), torch.bfloat16, device
        )
        gate_decl = shared_decl(
            session, "kda.8", (tokens, width), torch.bfloat16, device
        )
        common = dict(
            raw_g=raw_g_decl.view(tokens, heads, 128),
            raw_beta=beta_decl,
            A_log=weights.A_log,
            dt_bias=weights.dt_bias.view(heads, 128),
            recurrent_state=state.recurrent,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            output=(gated_decl if mode == "decode" else recurrence_decl).view(
                tokens, heads, 128
            ),
        )
        run_options = {"lower_bound": self.lower_bound}
        if mode == "decode":
            run_options["eps"] = self.eps
            rec_caps = gdn_decode.Caps(
                device=device,
                max_tokens=tokens,
                max_seqs=sequences,
                max_state_slots=state.recurrent.shape[0],
                key_heads=heads,
                value_heads=heads,
                state_index_columns=metadata.state_indices.shape[1],
                gate_activation="sigmoid",
                null_state_index=0,
            )
            rec_args = dict(
                common,
                mixed_qkv=mixed_decl,
                z=gate_decl.view(tokens, heads, 128),
                norm_weight=weights.o_norm,
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            self.plan = gdn_decode.plan(
                rec_caps,
                invocation=gdn_decode.invocation_from_tensors(rec_caps, **rec_args),
            )
            bind_fn, bind_method = gdn_decode.bind_kda, "bind_kda"
            self.norm = None
        else:
            rec_caps = kda_prefill.Caps(
                device=device,
                max_tokens=tokens,
                max_seqs=sequences,
                max_state_slots=state.recurrent.shape[0],
                heads=heads,
                null_state_index=0,
            )
            q_decl, k_decl, v_decl = (
                x.view(tokens, heads, 128) for x in mixed_decl.split(width, dim=-1)
            )
            rec_args = dict(
                common,
                q=q_decl,
                k=k_decl,
                v=v_decl,
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            self.plan = kda_prefill.plan(
                rec_caps, invocation=kda_prefill.invocation_from_tensors(**rec_args)
            )
            bind_fn, bind_method = kda_prefill.bind, "bind"
            self.norm = PreparedGatedRMSNorm(
                recurrence_decl.view(tokens, heads, 128),
                gate_decl.view(tokens, heads, 128),
                weights.o_norm,
                gated_decl.view(tokens, heads, 128),
                metadata.num_tokens,
                eps=self.eps,
                session=session,
                name=f"{name}.o_norm",
            ).functional(session=session, dynamic_live=True)

        prepare_sequence_binding(
            self.plan,
            rec_args,
            session=session,
            name=f"{name}.recurrence",
            mode=mode,
            public_bind=bind_fn,
            bind_method=bind_method,
            workspace=workspace,
            run_options=run_options,
            set_binding=lambda binding: setattr(self, "recurrence_binding", binding),
        )
        self.conv_bytes = 0
        self.recurrence_bytes = 0
        self._scratch_finalized = False
        register_finalizer(session, self._finalize_scratch)
        if workspace is not None:
            workspace.register_preparation_release(self._release_bindings)

    def _finalize_scratch(self) -> None:
        conv_specs = tuple(self.conv_plan.scratch_specs())
        rec_specs = tuple(self.plan.scratch_specs())
        if len(conv_specs) > 1 or len(rec_specs) > 1:
            raise ValueError(
                f"PreparedLingKDA expects at most one scratch spec per plan, "
                f"got conv={len(conv_specs)}, recurrence={len(rec_specs)}"
            )
        self.conv_bytes = sum(spec.nbytes for spec in conv_specs)
        self.recurrence_bytes = sum(spec.nbytes for spec in rec_specs)
        self._scratch_finalized = True

    def _release_bindings(self) -> None:
        self.convolution_binding = None
        self.recurrence_binding = None

    def __call__(self, source: torch.Tensor, metadata: KDAMetadata) -> torch.Tensor:
        if not self._scratch_finalized:
            raise RuntimeError(
                "PreparedLingKDA invoked before session.tune() finalized scratch sizes"
            )
        tokens = source.shape[0]
        device = source.device
        heads, width = self.heads, self.width

        qkv = self.qkv_proj(source)
        raw_g = self.f_proj(source).view(tokens, heads, 128)
        gate = self.g_proj(source).view(tokens, heads, 128)
        beta = self.b_proj(source)

        mixed = torch.empty_like(qkv)
        conv_scratch = torch.empty(self.conv_bytes, dtype=torch.uint8, device=device)
        run_short_conv(
            self.conv_plan,
            x=qkv,
            conv_weight=self.weights.convolution,
            query_start_loc=metadata.query_start_loc,
            state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh,
            num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs,
            num_tokens=metadata.num_tokens,
            conv_state=self.state.convolution,
            out=mixed,
            scratch=conv_scratch,
        )

        output = torch.empty((tokens, heads, 128), dtype=source.dtype, device=device)
        dt_bias = self.weights.dt_bias.view(heads, 128)
        if self.mode == "decode":
            kda_decode_out(
                mixed,
                raw_g,
                beta,
                gate,
                self.weights.A_log,
                dt_bias,
                self.weights.o_norm,
                self.state.recurrent,
                metadata.query_start_loc,
                metadata.accepted_tokens,
                metadata.state_indices,
                metadata.num_seqs,
                metadata.num_tokens,
                output,
                self.eps,
                128**-0.5,
                self.lower_bound,
                self.plan.handle,
            )
        else:
            rec_scratch = torch.empty(
                self.recurrence_bytes, dtype=torch.uint8, device=device
            )
            q, k, v = (
                x.contiguous().view(tokens, heads, 128)
                for x in mixed.split(width, dim=-1)
            )
            kda_prefill_out(
                [
                    q,
                    k,
                    v,
                    raw_g,
                    beta,
                    self.weights.A_log,
                    dt_bias,
                    metadata.query_start_loc,
                    metadata.initial_state_indices,
                    metadata.final_state_indices,
                    metadata.checkpoint_state_indices,
                    metadata.checkpoint_offsets,
                    metadata.num_seqs,
                    metadata.num_tokens,
                ],
                rec_scratch,
                self.state.recurrent,
                output,
                self.plan.handle,
                self.lower_bound,
                None,
                self.eps,
                None,
                None,
            )
            output = self.norm(output, gate, live=metadata.num_tokens)
        return self.o_proj(output.reshape(tokens, width))
