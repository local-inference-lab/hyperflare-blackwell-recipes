# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 single-GEMV residual-ridge shadow router lookahead for persistent TMA prefetch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

RouterKind = Literal["sigmoid_bias", "softmax", "sqrtsoftplus"]
_ROUTER_KIND_CODES: dict[str, int] = {
    "sigmoid_bias": 0,
    "softmax": 1,
    "sqrtsoftplus": 2,
}
SHADOW_LOOKAHEAD_WS_BYTES = 40 << 20  # Matches flashinfer.gemm.gemm_base.DEFAULT_WORKSPACE_SIZE (40 MiB).


def fit_residual_ridge_shadow_head(
    source_hidden: torch.Tensor,
    target_hidden: torch.Tensor,
    target_router_weight: torch.Tensor,
    *,
    ridge_lambda: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a folded single-GEMV residual-ridge shadow head mapping ``source_hidden`` to target router logits.

    Solves ``min ||(X_src - mean) W_delta - (Y_tgt - X_src W_tgt^T - mean)||_F^2 + lam ||W_delta||_F^2``
    in FP32 and algebraically folds ``W_eff = W_tgt + W_delta^T`` so serving executes a single
    BF16 linear projection ``F.linear(h_src, W_eff, b_eff)`` with zero extra operators.
    """
    if source_hidden.ndim != 2 or target_hidden.ndim != 2 or target_router_weight.ndim != 2:
        raise ValueError("source_hidden, target_hidden, and target_router_weight must be 2D tensors")
    if source_hidden.shape != target_hidden.shape:
        raise ValueError(
            f"source_hidden shape {tuple(source_hidden.shape)} must match target_hidden {tuple(target_hidden.shape)}"
        )
    num_samples, hidden_size = source_hidden.shape
    num_experts, weight_hidden = target_router_weight.shape
    if weight_hidden != hidden_size:
        raise ValueError(
            f"target_router_weight hidden dim {weight_hidden} does not match activations {hidden_size}"
        )
    if num_samples < 2:
        raise ValueError("fit_residual_ridge_shadow_head requires at least 2 calibration samples")
    if ridge_lambda <= 0.0:
        raise ValueError(f"ridge_lambda must be positive, got {ridge_lambda}")

    dev = target_router_weight.device
    x_src = source_hidden.to(device=dev, dtype=torch.float32)
    x_dst = target_hidden.to(device=dev, dtype=torch.float32)
    w_dst = target_router_weight.to(device=dev, dtype=torch.float32)  # [E, H]

    y_residual = (x_dst - x_src) @ w_dst.T  # [N, E]
    x_mean = x_src.mean(dim=0, keepdim=True)
    y_mean = y_residual.mean(dim=0, keepdim=True)
    x_centered = x_src - x_mean
    y_centered = y_residual - y_mean

    # Use dual form when N < H to solve an [N, N] system instead of [H, H].
    if num_samples < hidden_size:
        gram = x_centered @ x_centered.T
        gram.diagonal().add_(float(ridge_lambda))
        alpha = torch.linalg.solve(gram, y_centered)
        w_delta = x_centered.T @ alpha  # [H, E]
    else:
        cov = x_centered.T @ x_centered
        cov.diagonal().add_(float(ridge_lambda))
        w_delta = torch.linalg.solve(cov, x_centered.T @ y_centered)  # [H, E]

    b_eff = (y_mean - x_mean @ w_delta).squeeze(0).contiguous()  # [E] FP32
    w_eff = (w_dst + w_delta.T).to(dtype=torch.bfloat16).contiguous()  # [E, H] BF16
    assert w_eff.shape == (num_experts, hidden_size)
    assert b_eff.shape == (num_experts,)
    return w_eff, b_eff


@dataclass(frozen=True)
class ShadowLookaheadConfig:
    """Configuration for captured single-GEMV cross-layer shadow lookahead."""

    target_layer_idx: int
    num_host_experts: int
    top_k: int = 16
    max_prefetch: int = 2
    router_kind: RouterKind = "sigmoid_bias"
    shadow_admit: bool = True

    def __post_init__(self):
        if type(self.target_layer_idx) is not int or self.target_layer_idx < 0:
            raise ValueError("target_layer_idx must be a nonnegative integer")
        if type(self.num_host_experts) is not int or self.num_host_experts < 1:
            raise ValueError("num_host_experts must be a positive integer")
        if type(self.top_k) is not int or not 1 <= self.top_k <= 32:
            raise ValueError("top_k must be in [1, 32]")
        if type(self.max_prefetch) is not int or not 1 <= self.max_prefetch <= 4:
            raise ValueError("max_prefetch must be in [1, 4]")
        if self.router_kind not in _ROUTER_KIND_CODES:
            raise ValueError(f"unsupported router_kind: {self.router_kind!r}")
        if type(self.shadow_admit) is not bool:
            raise ValueError("shadow_admit must be a bool")

    @property
    def router_kind_code(self) -> int:
        return _ROUTER_KIND_CODES[self.router_kind]


class PreparedShadowLookahead:
    """CUDA-graph-capturable 1-GEMV shadow lookahead publisher targeting a downstream MoE layer.

    Projects a source hidden state through a single BF16 folded weight matrix (either raw
    target router weights or offline residual-ridge calibrated weights) and publishes up to
    ``max_prefetch`` cold target experts into ``MoverQueueHeader``'s lock-free urgent mailbox.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        config: ShadowLookaheadConfig,
        kernel_cache: Path,
        logit_bias: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        reuse_tensors: bool = False,
    ):
        if weight.ndim != 2 or not weight.is_cuda:
            raise ValueError("PreparedShadowLookahead weight must be a 2D CUDA tensor [E, H]")
        num_experts, hidden_size = int(weight.shape[0]), int(weight.shape[1])
        if num_experts > 1024:
            raise ValueError(f"shadow lookahead supports up to 1024 experts, got {num_experts}")
        if config.num_host_experts > num_experts:
            raise ValueError("config.num_host_experts cannot exceed weight expert count")
        if config.top_k > num_experts:
            raise ValueError("config.top_k cannot exceed weight expert count")
        if logit_bias is not None and (logit_bias.shape != (num_experts,) or logit_bias.device != weight.device):
            raise ValueError("logit_bias must have shape (num_experts,) on the same device as weight")
        if correction_bias is not None and (
            correction_bias.shape != (num_experts,) or correction_bias.device != weight.device
        ):
            raise ValueError("correction_bias must have shape (num_experts,) on the same device as weight")

        self.config = config
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.device = weight.device
        self.binding = prepare_mover(Path(kernel_cache))

        if reuse_tensors and weight.dtype == torch.bfloat16 and weight.is_contiguous():
            self.weight = weight
        else:
            self.weight = persistent_copy(weight.to(dtype=torch.bfloat16).contiguous())
            record_numeric_tensor(self.weight)
        if logit_bias is None:
            self.logit_bias = None
        elif reuse_tensors and logit_bias.dtype == torch.bfloat16 and logit_bias.is_contiguous():
            self.logit_bias = logit_bias
        else:
            self.logit_bias = persistent_copy(logit_bias.to(dtype=torch.bfloat16).contiguous())
            record_numeric_tensor(self.logit_bias)
        if correction_bias is None:
            self.correction_bias = None
        elif reuse_tensors and correction_bias.dtype == torch.float32 and correction_bias.is_contiguous():
            self.correction_bias = correction_bias
        else:
            self.correction_bias = persistent_copy(correction_bias.to(dtype=torch.float32).contiguous())
            record_numeric_tensor(self.correction_bias)

    def run(
        self,
        hidden_states: torch.Tensor,
        *,
        target_live_slot_map: torch.Tensor,
        queue_header: torch.Tensor,
        positions: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
        workspace_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute shadow logits and publish cold lookahead candidates into the mover urgent mailbox."""
        if hidden_states.ndim != 2:
            raise ValueError(
                f"shadow lookahead hidden_states must be 2D [rows, hidden], got shape {tuple(hidden_states.shape)}"
            )
        if (out_logits is None) != (workspace_buffer is None):
            raise ValueError(
                "shadow lookahead requires both out_logits and workspace_buffer or neither"
            )
        x = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
        rows = int(x.shape[0])
        experts = int(self.weight.shape[0])
        if int(x.shape[1]) != int(self.weight.shape[1]):
            raise ValueError(
                f"shadow lookahead hidden dim ({int(x.shape[1])}) does not match weight ({int(self.weight.shape[1])})"
            )
        if out_logits is not None and workspace_buffer is not None:
            from flashinfer.gemm import mm_bf16

            if out_logits.ndim != 2 or out_logits.dtype != torch.bfloat16:
                raise ValueError(
                    f"shadow lookahead out_logits must be 2D bfloat16, got {out_logits.dtype}{tuple(out_logits.shape)}"
                )
            if not out_logits.is_contiguous():
                raise ValueError("shadow lookahead out_logits must be contiguous")
            if rows > int(out_logits.shape[0]) or experts > int(out_logits.shape[1]):
                raise ValueError(
                    f"shadow lookahead output ({rows}, {experts}) exceeds workspace {tuple(out_logits.shape)}"
                )
            logits = out_logits.view(-1)[: rows * experts].view(rows, experts)
            mm_bf16(
                x,
                self.weight.T,
                out=logits,
                out_dtype=torch.bfloat16,
                backend="cublaslt",
                workspace_buffer=workspace_buffer,
            )
            if self.logit_bias is not None:
                logits.add_(self.logit_bias)
        else:
            logits = F.linear(x, self.weight, self.logit_bias)
        self.binding.launch_shadow_lookahead_publish(
            logits,
            self.correction_bias,
            target_live_slot_map,
            queue_header,
            self.config.target_layer_idx,
            self.config.num_host_experts,
            self.config.top_k,
            self.config.max_prefetch,
            self.config.router_kind_code,
            self.config.shadow_admit,
            positions,
            valid_mask,
        )
        return logits


class ShadowLookaheadWorkspace:
    """Persistent logits and cuBLASLt workspace shared across serialized shadow lookahead calls."""

    def __init__(self, *, max_rows: int, max_experts: int, device, workspace_bytes: int = SHADOW_LOOKAHEAD_WS_BYTES):
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("shadow lookahead workspace requires positive max_rows")
        if type(max_experts) is not int or not 1 <= max_experts <= 1024:
            raise ValueError("shadow lookahead workspace requires max_experts in [1, 1024]")
        if type(workspace_bytes) is not int or workspace_bytes < 1024:
            raise ValueError("shadow lookahead workspace requires workspace_bytes >= 1024")
        resolved = torch.device(device)
        with torch.cuda.device(resolved):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("shadow lookahead workspace must be allocated before capture")
            self.out_logits = persistent_empty((max_rows, max_experts), torch.bfloat16, resolved)
            self.workspace_buffer = persistent_empty((workspace_bytes,), torch.uint8, resolved)
        self.max_rows = max_rows
        self.max_experts = max_experts
        self.device = self.out_logits.device


@torch.library.custom_op(
    "flare::sm103_shadow_lookahead",
    mutates_args=("queue_header", "out_logits", "workspace_buffer"),
)
def _shadow_lookahead_op(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    logit_bias: torch.Tensor | None,
    correction_bias: torch.Tensor | None,
    target_live_slot_map: torch.Tensor,
    queue_header: torch.Tensor,
    positions: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    out_logits: torch.Tensor,
    workspace_buffer: torch.Tensor,
    target_layer_idx: int,
    num_host_experts: int,
    top_k: int,
    max_prefetch: int,
    router_kind_code: int,
    shadow_admit: bool,
    aux_stream: int,
    kernel_cache: str,
) -> None:
    from flashinfer.gemm import mm_bf16

    binding = prepare_mover(Path(kernel_cache))
    rows = int(hidden_states.shape[0])
    experts = int(weight.shape[0])
    if rows > int(out_logits.shape[0]) or experts > int(out_logits.shape[1]):
        raise ValueError(
            f"shadow lookahead output ({rows}, {experts}) exceeds workspace {tuple(out_logits.shape)}"
        )
    if not out_logits.is_contiguous():
        raise ValueError("shadow lookahead out_logits must be contiguous")
    logits = out_logits.view(-1)[: rows * experts].view(rows, experts)

    def _launch() -> None:
        mm_bf16(
            hidden_states,
            weight.T,
            out=logits,
            out_dtype=torch.bfloat16,
            backend="cublaslt",
            workspace_buffer=workspace_buffer,
        )
        if logit_bias is not None:
            logits.add_(logit_bias)
        binding.launch_shadow_lookahead_publish(
            logits,
            correction_bias,
            target_live_slot_map,
            queue_header,
            target_layer_idx,
            num_host_experts,
            top_k,
            max_prefetch,
            router_kind_code,
            shadow_admit,
            positions,
            valid_mask,
        )

    if aux_stream != 0:
        main = torch.cuda.current_stream(hidden_states.device)
        auxiliary = torch.cuda.ExternalStream(aux_stream, device=hidden_states.device)
        auxiliary.wait_stream(main)
        with torch.cuda.stream(auxiliary):
            _launch()
    else:
        _launch()


@_shadow_lookahead_op.register_fake
def _shadow_lookahead_op_fake(
    hidden_states, weight, logit_bias, correction_bias, target_live_slot_map, queue_header,
    positions, valid_mask, out_logits, workspace_buffer, target_layer_idx, num_host_experts, top_k,
    max_prefetch, router_kind_code, shadow_admit, aux_stream, kernel_cache,
):
    pass


@torch.library.custom_op("flare::sm103_shadow_lookahead_join", mutates_args=("anchor",))
def _shadow_lookahead_join_op(
    anchor: torch.Tensor,
    hidden_states: torch.Tensor,
    positions: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    aux_stream: int,
) -> None:
    del hidden_states, positions, valid_mask
    if aux_stream != 0:
        torch.cuda.current_stream(anchor.device).wait_stream(
            torch.cuda.ExternalStream(aux_stream, device=anchor.device)
        )


@_shadow_lookahead_join_op.register_fake
def _shadow_lookahead_join_op_fake(anchor, hidden_states, positions, valid_mask, aux_stream):
    pass


def run_sm103_shadow_lookahead(
    hidden_states: torch.Tensor,
    *,
    weight: torch.Tensor,
    logit_bias: torch.Tensor | None,
    correction_bias: torch.Tensor | None,
    target_live_slot_map: torch.Tensor,
    queue_header: torch.Tensor,
    positions: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    out_logits: torch.Tensor,
    workspace_buffer: torch.Tensor,
    config: ShadowLookaheadConfig,
    aux_stream: int,
    kernel_cache: str,
) -> None:
    """Invoke the TorchInductor-safe shadow lookahead custom op (optionally on ``aux_stream``)."""
    _shadow_lookahead_op(
        hidden_states,
        weight,
        logit_bias,
        correction_bias,
        target_live_slot_map,
        queue_header,
        positions,
        valid_mask,
        out_logits,
        workspace_buffer,
        config.target_layer_idx,
        config.num_host_experts,
        config.top_k,
        config.max_prefetch,
        config.router_kind_code,
        config.shadow_admit,
        int(aux_stream),
        str(kernel_cache),
    )


def join_sm103_shadow_lookahead(
    anchor: torch.Tensor,
    hidden_states: torch.Tensor,
    valid_mask: torch.Tensor | None,
    aux_stream: int,
    *,
    positions: torch.Tensor | None = None,
) -> None:
    """Join ``aux_stream`` back to the main stream so ``ScratchArena`` retains shadow inputs until drain."""
    if aux_stream != 0:
        _shadow_lookahead_join_op(anchor, hidden_states, positions, valid_mask, int(aux_stream))
