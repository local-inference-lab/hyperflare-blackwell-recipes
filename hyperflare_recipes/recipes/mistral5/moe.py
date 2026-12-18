# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Shortcut Latent MoE layers for Mistral 5 (routed W4A8 + shared MXFP8)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import MoEConfig
from .mlp import PreparedUngatedMLP, UngatedMLPScratch
from .weights import LatentMoEWeights


@dataclass(frozen=True)
class LatentMoEScratch:
    """Caller-owned graph scratch reusable across serialized Shortcut Latent MoE layers."""

    router_logits: torch.Tensor
    routes: RouterScratch
    latent: torch.Tensor
    expert_out: torch.Tensor
    reduced_expert_out: torch.Tensor
    normed_latent: torch.Tensor
    routed_output: torch.Tensor
    shared: UngatedMLPScratch
    reduced_shared_output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        moe: MoEConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        routed_buffers=None,
        shared_buffers=None,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
    ) -> LatentMoEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("LatentMoEScratch token capacity must be a positive integer")
        if world_size <= 0 or moe.shared_intermediate_dim % world_size:
            raise ValueError(
                f"shared_intermediate_dim={moe.shared_intermediate_dim} must be divisible by world_size={world_size}"
            )

        def make_routed(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if routed_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return routed_buffers.zeros(shape, dtype)

        def make_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if shared_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return shared_buffers.zeros(shape, dtype)

        expert_out = make_routed((tokens, moe.expert_latent_dim), torch.bfloat16)
        reduced_expert_out = (
            expert_out if world_size == 1 else make_routed((tokens, moe.expert_latent_dim), torch.bfloat16)
        )
        shared = UngatedMLPScratch.allocate(
            tokens,
            hidden,
            moe.shared_intermediate_dim // world_size,
            device,
            buffers=shared_buffers,
            allocate_w2_mx=allocate_w2_mx,
            allocate_intermediate=allocate_intermediate,
        )
        reduced_shared_output = shared.output if world_size == 1 else make_shared((tokens, hidden), torch.bfloat16)
        return cls(
            router_logits=make_routed((tokens, moe.num_experts), torch.float32),
            routes=RouterScratch.allocate(
                tokens,
                device,
                experts=moe.num_experts,
                top_k=moe.num_experts_per_tok,
                buffers=routed_buffers,
            ),
            latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            expert_out=expert_out,
            reduced_expert_out=reduced_expert_out,
            normed_latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            routed_output=make_routed((tokens, hidden), torch.bfloat16),
            shared=shared,
            reduced_shared_output=reduced_shared_output,
        )

    def rows(self, tokens: int) -> LatentMoEScratch:
        if type(tokens) is not int or not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("LatentMoEScratch rows exceed allocated capacity")
        return LatentMoEScratch(
            router_logits=self.router_logits[:tokens],
            routes=self.routes.rows(tokens),
            latent=self.latent[:tokens],
            expert_out=self.expert_out[:tokens],
            reduced_expert_out=self.reduced_expert_out[:tokens],
            normed_latent=self.normed_latent[:tokens],
            routed_output=self.routed_output[:tokens],
            shared=self.shared.rows(tokens),
            reduced_shared_output=self.reduced_shared_output[:tokens],
        )


class PreparedLatentMoE:
    """Prepared Mistral 5 Shortcut Latent MoE with decoupled routed and shared execution.

    With ``shortcut_moe_pos1=True``, the routed branch consumes the pre-mixer
    shortcut wide-residual read and can execute concurrently with the mixer on a
    side stream, while the shared expert consumes the post-mixer FFN read.

    Routed path:
      ``gate [512, 3072]`` (FP32 logits) -> normalized sigmoid + score-space
      ``router_biases`` (``top_k=10, routed_scale=3.16``);
      ``routed_expert_down_proj [768, 3072]`` -> ``b12x.moe.fused_moe`` W4A8
      ``clamped_relu2`` (scale 16.0) -> TP all-reduce (768-wide when TP > 1)
      -> ``routed_expert_norm`` RMSNorm(768) -> ``routed_expert_up_proj [3072, 768]``.

    Shared path:
      ``PreparedUngatedMLP`` (``I=4096//tp``, MXFP8, ``clamped_relu2`` 16.0)
      -> TP all-reduce (when TP > 1).
    """

    def __init__(
        self,
        weights: LatentMoEWeights,
        moe: MoEConfig,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        scratch: LatentMoEScratch,
        *,
        session: PreparationSession,
        name: str,
        routed_workspace: ScratchArena | torch.Tensor | None,
        shared_workspace: ScratchArena | torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded=None,
        activation_mode: str = "auto",
        reserve_sms: int = 0,
        runtime=None,
        coordinator=None,
    ) -> None:
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported MoE renorm_strategy: {moe.renorm_strategy!r}")
        if moe.router_bias_space != "score":
            raise ValueError(f"PreparedLatentMoE requires score-space router bias, got {moe.router_bias_space!r}")
        if shortcut_source.ndim != 2 or ffn_source.ndim != 2:
            raise ValueError("PreparedLatentMoE sources must be 2D [tokens, dim] tensors")
        if shortcut_source.shape != ffn_source.shape or shortcut_source.dtype != torch.bfloat16:
            raise ValueError("PreparedLatentMoE requires matching BF16 shortcut and FFN sources")
        if not hasattr(weights.experts, "plan"):
            raise TypeError(
                "PreparedLatentMoE requires b12x-prepared experts (load with prepare_b12x=True)"
            )

        self.weights = weights
        self.moe = moe
        self.device = shortcut_source.device
        self.tokens = int(shortcut_source.shape[0])
        self.hidden = int(shortcut_source.shape[1])
        self.scratch = scratch
        self.num_valid_tokens = num_valid_tokens
        shared_ws = routed_workspace if shared_workspace is None else shared_workspace
        has_tp = runtime is not None and getattr(runtime, "world_size", 1) > 1

        if weights.router_biases is not None:
            record_numeric_tensor(weights.router_biases)
        if weights.routed_expert_norm is not None:
            record_numeric_tensor(weights.routed_expert_norm)

        self.proj_gate = UnquantizedProjection(
            shortcut_source,
            weights.gate,
            scratch.router_logits,
            session=session,
            name=f"{name}.gate",
        )
        self.router = PreparedRouter(
            scratch.router_logits,
            scratch.routes,
            session=session,
            name=f"{name}.router",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=float(moe.routed_scale),
            correction_bias=weights.router_biases,
            num_valid_tokens=num_valid_tokens,
        )
        self.proj_down = UnquantizedProjection(
            shortcut_source,
            weights.routed_expert_down_proj,
            scratch.latent,
            session=session,
            name=f"{name}.routed_down",
        )
        self.experts = PreparedRoutedExperts(
            scratch.latent,
            weights.experts,
            scratch.routes.ids,
            scratch.routes.weights,
            scratch.expert_out,
            session=session,
            name=f"{name}.experts",
            workspace=routed_workspace,
            reserve_sms=reserve_sms,
        )
        self.routed_all_reduce = (
            PreparedAllReduce(
                scratch.expert_out,
                scratch.reduced_expert_out,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.routed_all_reduce",
            )
            if has_tp
            else None
        )
        self.routed_norm = (
            PreparedTorchRMSNorm(
                scratch.reduced_expert_out,
                weights.routed_expert_norm,
                scratch.normed_latent,
                eps=norm_eps,
                session=session,
                name=f"{name}.routed_norm",
            )
            if moe.expert_latent_rms_norm
            else None
        )
        up_source = scratch.normed_latent if self.routed_norm is not None else scratch.reduced_expert_out
        self.proj_up = UnquantizedProjection(
            up_source,
            weights.routed_expert_up_proj,
            scratch.routed_output,
            session=session,
            name=f"{name}.routed_up",
        )

        self.shared_mlp = PreparedUngatedMLP(
            ffn_source,
            weights.shared_experts.w1,
            weights.shared_experts.w2,
            scratch.shared.projected,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=shared_ws,
            clamp_scale=clamp_scale,
            activation_mode=activation_mode,
            encoded=shared_encoded,
            w2_mx=scratch.shared.w2_mx,
        )
        self.shared_all_reduce = (
            PreparedAllReduce(
                scratch.shared.output,
                scratch.reduced_shared_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.shared_all_reduce",
            )
            if has_tp
            else None
        )
        self._routed_functional = False
        self._shared_functional = False

    @property
    def has_routed_collective(self) -> bool:
        return self.routed_all_reduce is not None

    def functional(
        self,
        *,
        session: PreparationSession,
        routed: bool = True,
        shared: bool = True,
    ) -> PreparedLatentMoE:
        """Convert routed and/or shared subgraphs to functional invocation-local storage."""
        if routed and not self._routed_functional:
            self._routed_functional = True
            self.proj_gate.functional(session=session)
            self.router.functional(session=session)
            self.proj_down.functional(session=session)
            self.experts.functional(session=session)
            if self.routed_all_reduce is not None:
                self.routed_all_reduce.functional(session=session)
            if self.routed_norm is not None:
                self.routed_norm.functional(session=session)
            self.proj_up.functional(session=session)
        if shared and not self._shared_functional:
            self._shared_functional = True
            self.shared_mlp.functional(session=session)
            if self.shared_all_reduce is not None:
                self.shared_all_reduce.functional(session=session)
        if self._routed_functional and self._shared_functional:
            self.scratch = None
        return self

    def run_routed_local(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute rank-local routed MoE up to latent reduction (zero collectives)."""
        if self._routed_functional:
            logits = self.proj_gate(shortcut_source)
            valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
            routes = self.router(logits, num_valid_tokens=valid)
            latent = self.proj_down(shortcut_source)
            return self.experts(latent, routes.ids, routes.weights, output=output)

        if num_valid_tokens is not None and num_valid_tokens is not self.num_valid_tokens:
            raise ValueError("Runtime num_valid_tokens override requires functional routed MoE")
        logits = self.proj_gate(shortcut_source)
        self.router(logits)
        self.proj_down(shortcut_source)
        local = self.experts()
        if output is not None and output is not local:
            output.copy_(local)
            return output
        return local

    def finish_routed(
        self,
        local_latent: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-reduce (if TP > 1), normalize, and up-project routed latent outputs."""
        reduced = local_latent if self.routed_all_reduce is None else self.routed_all_reduce(local_latent)
        normed = reduced if self.routed_norm is None else self.routed_norm(reduced)
        return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

    def run_routed(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the full routed branch (router -> latent down -> experts -> norm -> up)."""
        local = self.run_routed_local(shortcut_source, num_valid_tokens=num_valid_tokens)
        return self.finish_routed(local, output=output)

    def run_shared(
        self,
        ffn_source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the post-mixer shared expert MLP and optional TP all-reduce."""
        if self.shared_all_reduce is None:
            return self.shared_mlp(ffn_source, encoded_bases=encoded_bases, output=output)
        local = self.shared_mlp(ffn_source, encoded_bases=encoded_bases)
        reduced = self.shared_all_reduce(local)
        if output is not None and output is not reduced:
            output.copy_(reduced)
            return output
        return reduced

    def __call__(
        self,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both routed and shared branches serially and return ``(routed_out, shared_out)``."""
        routed = self.run_routed(shortcut_source, num_valid_tokens=num_valid_tokens)
        shared = self.run_shared(ffn_source, encoded_bases=shared_encoded_bases)
        return routed, shared


__all__ = [
    "LatentMoEScratch",
    "PreparedLatentMoE",
]
