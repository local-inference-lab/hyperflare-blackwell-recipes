# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic FITQ 2.0 prepared routed-expert runtime and custom op."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hyperflare_recipes.components.fitq2_moe_kernel import (
    DEFAULT_PREFILL_THRESHOLD,
    required_scratch_bytes,
)

try:
    from ignition.preparation.rebuild_manifest import weight_container
except ImportError:  # CPU-only test imports without the preparation package
    def weight_container(_field_names, *, tuned=()):
        def _decorate(cls):
            return cls
        return _decorate


@weight_container(("stream_slab", "s_row_slab", "signs_slab", "descs"))
@dataclass(frozen=True, eq=False)
class Fitq2PreparedExperts:
    """Resident per-layer FITQ 2.0 routed-expert slabs stored in CoreStorage."""

    layer: int
    rank: int
    world_size: int
    num_experts: int
    hidden_size: int
    local_intermediate_size: int
    top_k: int
    swiglu_limit: float
    gate_up_rot_in_log2: int
    gate_up_in_signs_offset: int
    stream_slab: Any  # torch.Tensor (int32/uint32 on CUDA, persistent)
    s_row_slab: Any   # torch.Tensor (float32 on CUDA, persistent)
    signs_slab: Any   # torch.Tensor (int32/uint32 on CUDA, persistent)
    descs: Any        # torch.Tensor (uint8 [E*2, 32] on CUDA, persistent)
    use_a16_decode: bool = False
    prefill_threshold: int = DEFAULT_PREFILL_THRESHOLD
    sidecar_weights_sha256: str = ""
    kernel_cache: str = ""
    _is_fitq2_experts: bool = True
    has_csf_blocks: bool = False
    # Fixed-shape offset-0 head views sharing each persistent slab's exact data_ptr(), plus a
    # fixed-shape [hidden_size // 32] view for shared gate_up input signs on rotated layers.
    # Passing these into the AOT-compiled custom op lets one compiled layer template serve
    # all 40 MoE layers even though variable-bitrate FITQ 2.0 stream_slab lengths differ per layer.
    stream_slab_head: Any = None
    s_row_slab_head: Any = None
    signs_slab_head: Any = None
    gate_up_in_signs: Any = None

    def __post_init__(self) -> None:
        if self.stream_slab_head is None and self.stream_slab is not None:
            object.__setattr__(self, "stream_slab_head", self.stream_slab[:1])
        if self.s_row_slab_head is None and self.s_row_slab is not None:
            object.__setattr__(self, "s_row_slab_head", self.s_row_slab[:1])
        if self.signs_slab_head is None and self.signs_slab is not None:
            object.__setattr__(self, "signs_slab_head", self.signs_slab[:1])
        if self.gate_up_in_signs is None and self.signs_slab is not None:
            if self.gate_up_rot_in_log2 > 0 and self.gate_up_in_signs_offset >= 0:
                sign_words = int(self.hidden_size) // 32
                off = int(self.gate_up_in_signs_offset)
                if off + sign_words > int(self.signs_slab.numel()):
                    raise ValueError(
                        f"gate_up_in_signs_offset={off} + hidden_size//32={sign_words} "
                        f"exceeds signs_slab length {int(self.signs_slab.numel())}"
                    )
                object.__setattr__(self, "gate_up_in_signs", self.signs_slab[off : off + sign_words])
            else:
                object.__setattr__(self, "gate_up_in_signs", self.signs_slab[:0])

    @property
    def intermediate_size(self) -> int:
        return self.local_intermediate_size

    @property
    def device(self):
        return self.stream_slab.device


def has_fitq2_experts(experts: object) -> bool:
    """Return True when ``experts`` is a resident FITQ 2.0 routed-expert slab container."""
    return bool(getattr(experts, "_is_fitq2_experts", False))


try:
    import torch  # noqa: F401
except ImportError:
    torch = None  # type: ignore[assignment]


_FITQ2_EXEC_OP_REGISTERED = False


def _ensure_fitq2_exec_op() -> None:
    """Register Dynamo/CompilePool-safe Python custom_op wrapping the C++ FITQ 2.0 CUDA extension."""
    global _FITQ2_EXEC_OP_REGISTERED
    if _FITQ2_EXEC_OP_REGISTERED or torch is None:
        return
    from hyperflare_recipes.components.fitq2_moe_kernel import initialize as init_fitq2_kernel

    @torch.library.custom_op(
        "flare::fitq2_moe_exec",
        mutates_args=("scratch", "output"),
    )
    def _fitq2_moe_exec(
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        stream_slab: torch.Tensor,
        s_row_slab: torch.Tensor,
        signs_slab: torch.Tensor,
        gate_up_in_signs: torch.Tensor,
        descs: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        hidden_size: int,
        local_intermediate_size: int,
        num_experts: int,
        gate_up_rot_in_log2: int,
        swiglu_limit: float,
        routed_scaling_factor: float,
        use_a16_decode: bool,
        prefill_threshold: int,
        kernel_cache: str,
    ) -> None:
        op = getattr(torch.ops.flare, "fitq2_moe_forward", None)
        if op is None:
            if not kernel_cache:
                raise RuntimeError(
                    "flare::fitq2_moe_forward is not registered; initialize FITQ 2.0 kernels with a "
                    "non-empty kernel_cache before serving"
                )
            mod = init_fitq2_kernel(kernel_cache)
            mod.fitq2_moe_forward(
                x,
                topk_ids,
                topk_weights,
                stream_slab,
                s_row_slab,
                signs_slab,
                gate_up_in_signs,
                descs,
                scratch,
                output,
                hidden_size,
                local_intermediate_size,
                num_experts,
                gate_up_rot_in_log2,
                swiglu_limit,
                routed_scaling_factor,
                use_a16_decode,
                prefill_threshold,
            )
            return
        op(
            x,
            topk_ids,
            topk_weights,
            stream_slab,
            s_row_slab,
            signs_slab,
            gate_up_in_signs,
            descs,
            scratch,
            output,
            hidden_size,
            local_intermediate_size,
            num_experts,
            gate_up_rot_in_log2,
            swiglu_limit,
            routed_scaling_factor,
            use_a16_decode,
            prefill_threshold,
        )

    @_fitq2_moe_exec.register_fake
    def _fake_fitq2_moe_exec(
        x,
        topk_ids,
        topk_weights,
        stream_slab,
        s_row_slab,
        signs_slab,
        gate_up_in_signs,
        descs,
        scratch,
        output,
        hidden_size,
        local_intermediate_size,
        num_experts,
        gate_up_rot_in_log2,
        swiglu_limit,
        routed_scaling_factor,
        use_a16_decode,
        prefill_threshold,
        kernel_cache,
    ) -> None:
        pass

    _FITQ2_EXEC_OP_REGISTERED = True


if torch is not None:
    _ensure_fitq2_exec_op()


@dataclass(frozen=True)
class _Fitq2MemoryRequirements:
    scratch_nbytes: int


@dataclass(frozen=True)
class _Fitq2ScratchPlan:
    scratch_nbytes: int

    def memory_requirements(self) -> _Fitq2MemoryRequirements:
        return _Fitq2MemoryRequirements(self.scratch_nbytes)


class PreparedFitq2RoutedExperts:
    """Prepared FITQ 2.0 routed-expert execution mirroring ``PreparedRoutedExperts``."""

    def __init__(
        self,
        source,
        experts: Fitq2PreparedExperts,
        ids,
        weights,
        output,
        *,
        session,
        name: str,
        workspace=None,
        router_plan=None,
        a4_prefill=False,
        a4_prefill_terms: int | None = None,
        routing=None,
        router=None,
        route_output=None,
        activation_mode=None,
        a_scales=None,
        reserve_sms: int = 0,
        exact_reserve_sms: bool = False,
        skip_zero_scatter: bool = False,
        async_csf_decode: bool = False,
        moe_asym_csf: bool = False,
        prequant_mxfp8: bool = False,
        weight_pack: str | None = None,
    ):
        import torch
        from ignition.preparation.scratch import ScratchArena
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        from ignition.preparation.tuning import register_finalizer

        del (
            router_plan,
            a4_prefill,
            a4_prefill_terms,
            routing,
            route_output,
            activation_mode,
            a_scales,
            reserve_sms,
            exact_reserve_sms,
            skip_zero_scatter,
            async_csf_decode,
            moe_asym_csf,
            prequant_mxfp8,
            weight_pack,
        )

        if source.ndim != 2 or source.shape[1] != experts.hidden_size or ids.ndim != 2:
            raise ValueError("FITQ 2.0 routed experts require [tokens, hidden] source and [tokens, top_k] routes")

        for t in (experts.stream_slab, experts.s_row_slab, experts.signs_slab, experts.descs):
            record_numeric_tensor(t)

        self.source = source
        self.experts = experts
        self.ids = ids
        self.weights = weights
        self.output = output
        self.output_source = output
        self.router = router
        self.grouped_output = False
        self.w4a8_weight_pack = None
        self.reserve_sms = 0
        self.integrated_routing = False
        self.accepts_prequant_mxfp8 = False
        self.accepts_prequant_a4 = False
        self.supports_preinit_scatter = False
        self.supports_w1_scale_reuse = False
        self.supports_async_csf_decode = False
        self.async_csf_reuses_across_halves = False
        self.preparation_arena = workspace
        self.hidden_size = int(experts.hidden_size)
        self.num_experts = experts.num_experts
        self.top_k = int(ids.shape[1])

        num_tokens = int(source.shape[0])
        run_prefill = num_tokens > int(experts.prefill_threshold)
        run_a16 = (not run_prefill) and bool(experts.use_a16_decode)
        self.scratch_nbytes = required_scratch_bytes(
            num_tokens,
            experts.hidden_size,
            experts.local_intermediate_size,
            experts.num_experts,
            self.top_k,
            include_prefill=run_prefill,
            include_a16=run_a16,
        )
        self.workspace_nbytes = self.scratch_nbytes
        self.plan = _Fitq2ScratchPlan(self.scratch_nbytes)
        self.scale_plan = None
        self.scratch = None
        if isinstance(workspace, ScratchArena):
            workspace.reserve(self.scratch_nbytes)

        source_device = source.device

        def finalize():
            if self.output is None:
                return
            if isinstance(workspace, ScratchArena):
                if getattr(workspace, "nbytes", 0) >= self.scratch_nbytes:
                    self.scratch = workspace.views(((self.scratch_nbytes,), torch.uint8))[0]
                else:
                    self.scratch = torch.empty((self.scratch_nbytes,), dtype=torch.uint8, device=source_device)
            elif isinstance(workspace, torch.Tensor) and workspace.numel() >= self.scratch_nbytes:
                self.scratch = workspace.view(torch.uint8)[: self.scratch_nbytes]
            else:
                self.scratch = torch.empty((self.scratch_nbytes,), dtype=torch.uint8, device=source_device)

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session):
        """Switch to functional execution where callers supply source/ids/weights per invocation."""
        from ignition.preparation.tuning import register_finalizer

        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = self.output_source = self.source = self.ids = self.weights = None
            if self.router is not None:
                self.router.functional(session=session)
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        self.scratch = None
        self.preparation_arena = None

    def route(self, logits, *, image_mask=None, num_valid_tokens=None):
        return self.router(logits, image_mask=image_mask, num_valid_tokens=num_valid_tokens)

    def _run_op(self, x, ids, weights, output, scratch):
        import torch

        ex = self.experts
        # PreparedRouter already multiplies `weights` by `routed_scaling_factor`, so pass 1.0 here.
        # Pass fixed-shape 1-element head views so one AOT-compiled template works across all 40 layers
        # while the full persistent slabs remain owned on `self.experts` for CoreStorage export.
        torch.ops.flare.fitq2_moe_exec(
            x,
            ids,
            weights,
            ex.stream_slab_head,
            ex.s_row_slab_head,
            ex.signs_slab_head,
            ex.gate_up_in_signs,
            ex.descs,
            scratch,
            output,
            int(ex.hidden_size),
            int(ex.local_intermediate_size),
            int(ex.num_experts),
            int(ex.gate_up_rot_in_log2),
            float(ex.swiglu_limit),
            1.0,
            bool(ex.use_a16_decode),
            int(ex.prefill_threshold),
            str(ex.kernel_cache),
        )
        return output

    def __call__(
        self,
        source=None,
        ids=None,
        weights=None,
        *,
        router_logits=None,
        selected_logits=None,
        image_mask=None,
        num_valid_tokens=None,
        output=None,
        **kwargs,
    ):
        del router_logits, selected_logits, image_mask, num_valid_tokens
        if kwargs:
            raise TypeError(
                f"PreparedFitq2RoutedExperts.__call__ got unexpected keyword arguments: {sorted(kwargs)}"
            )
        import torch

        if self.output is None:
            if source is None or ids is None or weights is None:
                raise ValueError("functional FITQ 2.0 experts require source, expert IDs, and route weights")
            shape, stride, dtype = self.output_layout
            if output is None:
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            elif (
                tuple(output.shape) != shape
                or output.stride() != stride
                or output.dtype != dtype
                or output.device != source.device
            ):
                raise ValueError("caller-provided expert output must match prepared output_layout and device")
            scratch = torch.empty((self.scratch_nbytes,), dtype=torch.uint8, device=source.device)
            return self._run_op(source, ids, weights, output, scratch)

        if output is not None:
            raise ValueError("output argument is only supported for functional FITQ 2.0 experts")
        x = self.source if source is None else source
        r_ids = self.ids if ids is None else ids
        r_weights = self.weights if weights is None else weights
        if self.scratch is None:
            self.scratch = torch.empty((self.scratch_nbytes,), dtype=torch.uint8, device=x.device)
        return self._run_op(x, r_ids, r_weights, self.output, self.scratch)
