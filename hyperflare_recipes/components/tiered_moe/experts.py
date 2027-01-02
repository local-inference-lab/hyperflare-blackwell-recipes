# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedTieredRoutedExperts dispatch over SM120 direct-pool NVFP4 or staged b12x."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession, PreparedCall
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_add_bf16_if_active,
    _op_bind_bvt33_hits,
    _op_bvt33_tiled_plan,
    _op_bvt33_tiled_wave_prepare,
    _op_demand_and_remap,
    _op_demand_and_wait,
    _op_expand_csf_scales,
    _op_fork_direct_prefetch,
    _op_fork_predict_shadow_recur_handle,
    _op_prefill_plan,
    _op_prefill_prefetch_tile,
    _op_prefill_wave_prepare,
    _op_tile_prepare,
    _op_trellis_tiled_plan,
    _op_trellis_tiled_wave_prepare,
    _op_wait_and_bind_bvt33,
    _op_wait_and_bind_p8,
    _op_wait_and_gather,
    _op_wait_only,
    precompile_staged_csf_scales,
    register_pred_params,
    require_nvfp4_w1_rows,
    validate_and_slice_resident_csf,
)
from hyperflare_recipes.components.tiered_moe.packer import (
    OffloadedBvt33Layer,
    OffloadedLayerScales,
    OffloadedTrellisLayer,
)
from hyperflare_recipes.components.tiered_moe.runtime import (
    TieredMoeRuntime,
    direct_pool_nvfp4_probe_kwargs,
    direct_pool_nvfp4_slab_compatible,
    direct_pool_nvfp4_w13_layout,
)

# Positional tail arguments appended to ``_op_wait_and_bind_p8``:
# (device_pool, trellis_unpack_scratch, ram_slot_byte_off, atoms_per_expert, hidden_size, enable_ram_writeback).
_P8_UNPACK_ARITY = 6
_ENABLE_RAM_WRITEBACK_ARG_INDEX = 5


def _sync_eager_cuda_stream(source: torch.Tensor) -> None:
    """Drain device-side wait in eager mode before staged b12x calls cudaMemsetAsync.

    Skipped under torch.compile, fake-proxy tracing (``make_fx``), and CUDA graph
    capture/replay where topological node ordering prevents Blackwell Copy-Engine
    head-of-line blocking.
    """
    if (
        source.is_cuda
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and not torch.cuda.is_current_stream_capturing()
    ):
        torch.cuda.current_stream(source.device).synchronize()


def _direct_pool_scratch_nbytes(specs: Any) -> int:
    """Validate that a direct-pool plan declares one byte workspace and return its size."""
    if len(specs) != 1 or specs[0].dtype != torch.uint8:
        raise ValueError("direct-pool experts require one prepared byte workspace")
    return int(specs[0].nbytes)


class PreparedTieredRoutedExperts:
    """Drop-in replacement for PreparedRoutedExperts backed by TieredMoeRuntime."""

    _is_tiered_routed_experts: ClassVar[bool] = True
    _use_direct_pool_w4a8_decode: bool = False
    _is_trellis_p8: bool = False
    _is_bvt33: bool = False
    accepts_draft_ctx: ClassVar[bool] = True
    _is_functional: bool = True

    @property
    def _is_varrate(self) -> bool:
        return bool(self._is_trellis_p8 or self._is_bvt33)

    @classmethod
    def from_offloaded_scales(
        cls,
        source: torch.Tensor,
        experts: OffloadedLayerScales | OffloadedTrellisLayer | OffloadedBvt33Layer,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
        exact_reserve_sms: bool = False,
        skip_zero_scatter: bool = False,
        async_csf_decode: bool = False,
        moe_asym_csf: bool = False,
        spec_width: int | None = None,
        prequant_mxfp8: bool = False,
        weight_pack: str | None = None,
        local_ids: torch.Tensor | None = None,
        local_weights: torch.Tensor | None = None,
    ) -> PreparedTieredRoutedExperts:
        """Construct from offloaded layer scales/descriptors via ``PreparedRoutedExperts.__new__``."""
        del skip_zero_scatter
        runtime = experts.runtime
        if runtime is None or experts.layer < 0:
            raise RuntimeError(
                "OffloadedLayerScales must be bound to a TieredMoeRuntime before preparing routed experts"
            )
        if router is not None or route_output is not None or a_scales is not None:
            raise ValueError(
                "tiered MoE offloading does not support integrated routing, route_output, or prequantized a_scales"
            )
        if routing is not None or activation_mode is not None:
            raise ValueError(
                "tiered MoE offloading does not support custom routing specs or activation_mode overrides"
            )
        if async_csf_decode or moe_asym_csf:
            raise ValueError(
                "tiered MoE offloading does not support async_csf_decode or moe_asym_csf"
            )
        effective_width = min(int(source.shape[0]), 8) if spec_width is None else spec_width
        return cls(
            source,
            runtime,
            experts.layer,
            ids,
            weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=router_plan,
            a4_prefill=a4_prefill,
            a4_prefill_terms=a4_prefill_terms,
            reserve_sms=reserve_sms,
            exact_reserve_sms=exact_reserve_sms,
            spec_width=effective_width,
            prequant_mxfp8=prequant_mxfp8,
            weight_pack=weight_pack,
            local_ids=local_ids,
            local_weights=local_weights,
        )

    def __init__(
        self,
        source: torch.Tensor,
        runtime: TieredMoeRuntime,
        layer: int,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        reserve_sms: int = 0,
        exact_reserve_sms: bool = False,
        spec_width: int = 1,
        prequant_mxfp8: bool = False,
        weight_pack: str | None = None,
        local_ids: torch.Tensor | None = None,
        local_weights: torch.Tensor | None = None,
    ) -> None:
        from hyperflare_recipes.components.moe import (
            resolve_moe_reserve_sms,
            validate_a4_prefill_terms,
        )

        reserve_sms = resolve_moe_reserve_sms(
            workspace, reserve_sms, exact_reserve_sms=bool(exact_reserve_sms)
        )
        validate_a4_prefill_terms(a4_prefill_terms, a4_prefill=bool(a4_prefill))
        self.preparation_arena = workspace
        self.scratch: torch.Tensor | None = None
        self.workspace_nbytes: int | None = None
        self._is_functional = False
        self._bound_source: torch.Tensor | None = source
        self._bound_ids: torch.Tensor | None = ids
        self._bound_weights: torch.Tensor | None = weights
        self._bound_output: torch.Tensor | None = output
        self.runtime = runtime
        self.stream_handle = runtime.stream_handle
        self.layer = layer
        self._is_layer_zero = layer == 0
        self._layer_handle = int(layer)
        self._is_trellis_p8 = bool(getattr(runtime, "is_trellis_p8", False))
        self._is_bvt33 = bool(getattr(runtime, "is_bvt33", False))
        if self._is_varrate:
            self._slab_bytes = 0
            self._b_w1 = 0
            self._b_w2 = 0
            self._b_w1s = 0
            self._b_w2s = 0
        else:
            self._slab_bytes = runtime.layout.slab_bytes
            self._b_w1 = runtime.layout.b_w1
            self._b_w2 = runtime.layout.b_w2
            self._b_w1s = runtime.layout.b_w1s
            self._b_w2s = runtime.layout.b_w2s
        self._atoms_per_expert = int(getattr(runtime.layout, "atoms_per_expert", 0))
        self._atom_bytes = int(getattr(runtime.layout, "atom_bytes", 0))
        self._sfb_bytes = int(getattr(runtime.layout, "sfb_aligned_bytes", 0))
        self._hidden_size = int(runtime.config.hidden_size)
        self._i_atom = int(getattr(runtime.layout, "i_atom", 0))
        self._n64_repack = int(bool(getattr(runtime.layout, "n64_repack", False)))
        from hyperflare_recipes.components.weights import (
            W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            normalize_w4a8_weight_pack,
        )

        actual_weight_pack = normalize_w4a8_weight_pack(
            getattr(getattr(runtime, "layout", None), "weight_pack", None)
        )
        if weight_pack is not None:
            expected_weight_pack = normalize_w4a8_weight_pack(weight_pack)
            if actual_weight_pack != expected_weight_pack:
                raise ValueError(
                    f"PreparedTieredRoutedExperts weight_pack={expected_weight_pack!r} does not match "
                    f"tiered MoE layout weight_pack={actual_weight_pack!r}"
                )
        self.w4a8_weight_pack = actual_weight_pack
        self._canonical_presplit = int(actual_weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)
        self.spec_width = spec_width
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        max_dec_toks = getattr(runtime.config, "max_decode_tokens", 8)
        if runtime.config.predictor_mode == "none" and self._is_varrate:
            # Demand-only TrellisMX P8 / BVT33 never runs the MAX_T=8 lookahead predictor scratch,
            # so any batch whose worst-case active experts fit within s_active_decode runs in a
            # single decode pass instead of falling into multi-wave tiled prefill.
            max_dec_toks = max(max_dec_toks, runtime.config.s_active_decode // max(1, self.top_k))
        self.is_tiled_prefill = (self.tokens * self.top_k > runtime.config.s_active_decode) or (self.tokens > max_dec_toks)
        self.s_active = runtime.config.s_active_prefill if self.is_tiled_prefill else runtime.config.s_active_decode
        self.reduces_into_shared = False
        self._supports_defer_join = True

        # Snapshot immutable tensor lists for clean AOT compilation.
        lay = runtime.layer_scales[layer]
        self._bvt33_w1_offsets_0: torch.Tensor | None = None
        self._bvt33_w2_offsets_0: torch.Tensor | None = None
        self._bvt33_w1_offsets_1: torch.Tensor | None = None
        self._bvt33_w2_offsets_1: torch.Tensor | None = None
        if self._is_trellis_p8:
            assert isinstance(lay, OffloadedTrellisLayer)
            self._layer_scales_list: list[torch.Tensor] = []
            self._layer_w13_base_upload: torch.Tensor | None = lay.p8_runtime.w13_expert_base_upload
            self._layer_w2_base: torch.Tensor | None = lay.p8_runtime.w2_expert_base
        elif self._is_bvt33:
            assert isinstance(lay, OffloadedBvt33Layer)
            bvt_rt = lay.bvt33_runtime
            if bvt_rt is None:
                raise RuntimeError(f"OffloadedBvt33Layer layer {layer} has no bound BVT33 runtime")
            self._layer_scales_list = []
            self._layer_w13_base_upload = None
            self._layer_w2_base = None
            if int(getattr(bvt_rt, "num_atoms", 1)) == 2:
                self._bvt33_w1_offsets_0 = bvt_rt.w1_offsets_atoms[0]
                self._bvt33_w2_offsets_0 = bvt_rt.w2_offsets_atoms[0]
                self._bvt33_w1_offsets_1 = bvt_rt.w1_offsets_atoms[1]
                self._bvt33_w2_offsets_1 = bvt_rt.w2_offsets_atoms[1]
            else:
                self._bvt33_w1_offsets_0 = bvt_rt.w1_expert_offsets
                self._bvt33_w2_offsets_0 = bvt_rt.w2_expert_offsets
        else:
            self._layer_scales_list = [
                lay.a1_gscale, lay.w1_alphas, lay.a2_gscale, lay.w2_alphas,
            ]
            self._layer_w13_base_upload = None
            self._layer_w2_base = None
        self._tl_dma, self._tl_nvme = runtime.horizons_for_layer(layer)
        # Dynamo unbacked SymInt guards assert 0 <= handle; map disabled (-1) horizons to 0 and
        # let ops.py restore -1 when w_router_nvme is None.
        self._tl_dma_handle = max(0, int(self._tl_dma))
        self._tl_nvme_handle = max(0, int(self._tl_nvme))
        pred_routers = getattr(runtime, "pred_router_weights", runtime.router_weights)
        self._w_router_dma = (
            pred_routers[self._tl_dma]
            if 0 <= self._tl_dma < len(pred_routers)
            else None
        )
        self._bias_dma = (
            runtime.router_biases[self._tl_dma]
            if 0 <= self._tl_dma < len(runtime.router_biases)
            else None
        )
        self._w_router_nvme = (
            pred_routers[self._tl_nvme]
            if 0 <= self._tl_nvme < len(pred_routers)
            else None
        )
        self._bias_nvme = (
            runtime.router_biases[self._tl_nvme]
            if 0 <= self._tl_nvme < len(runtime.router_biases)
            else None
        )
        self._has_tl_dma = bool(self._tl_dma >= 0 and self._w_router_dma is not None)
        if runtime.config.predictor_mode == "learned" and layer in runtime.layer_pred_weights:
            self._pred_weights_list: list[torch.Tensor | None] = runtime.layer_pred_weights[layer]
            self._pred_meta = runtime.layer_pred_meta.get(layer, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0))
            self._shadow_shared_weights: list[torch.Tensor] = runtime.shadow_shared_weights
            self._inv_h_scale = runtime.layer_inv_h_scale.get(layer, 1.0)
            self._pred_params_handle = register_pred_params(self._inv_h_scale, *self._pred_meta)
        else:
            self._pred_weights_list = []
            self._pred_meta = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
            self._shadow_shared_weights = []
            self._inv_h_scale = 1.0
            self._pred_params_handle = 0
        w_eff = min(max(self.spec_width, self.tokens), 8)
        self._w_eff = w_eff
        dma_hi = 40 if runtime.config.num_experts >= 512 else 16
        nvme_hi = 36 if runtime.config.num_experts >= 512 else 18
        self._m_dma = max(8, min(dma_hi, int(round(self.top_k * (0.90 + 0.35 * (w_eff - 1))))))
        self._m_nvme = max(10, min(nvme_hi, int(round(self.top_k * (1.05 + 0.35 * (w_eff - 1))))))

        # Evaluate zero-copy SM120 NVFP4 direct-pool eligibility before allocating any staging buffer.
        hidden = int(source.shape[1])
        inter = int(runtime.config.intermediate_size)
        impl_plan = getattr(runtime.layout, "template_impl_plan", None)
        activation = str(getattr(impl_plan, "activation", "silu"))
        w13_layout = direct_pool_nvfp4_w13_layout(runtime.layout)
        swiglu_limit = getattr(impl_plan, "swiglu_limit", None)
        swiglu_clamp_after_silu = bool(getattr(impl_plan, "swiglu_clamp_after_silu", False))
        swiglu_alpha = getattr(impl_plan, "swiglu_alpha", None)
        swiglu_beta = getattr(impl_plan, "swiglu_beta", None)
        w1_csf = None if self._is_varrate else getattr(lay, "w1_csf", None)
        w2_csf = None if self._is_varrate else getattr(lay, "w2_csf", None)
        self._csf_resident = bool(w1_csf is not None and w2_csf is not None)
        if (w1_csf is None) != (w2_csf is None):
            raise ValueError(f"layer {layer}: w1_csf and w2_csf must both be set or both None")
        layout_csf_resident = bool(getattr(runtime.layout, "csf_resident_scales", False))
        if not self._is_varrate and self._csf_resident != layout_csf_resident:
            raise ValueError(
                f"layer {layer}: resident CSF scales ({self._csf_resident}) "
                f"disagree with layout.csf_resident_scales ({layout_csf_resident})"
            )
        if self._csf_resident and (self._b_w1s != 0 or self._b_w2s != 0):
            raise ValueError(
                f"layer {layer}: resident CSF scales require 2-tensor offload slabs "
                f"(b_w1s=0, b_w2s=0), got {(self._b_w1s, self._b_w2s)}"
            )
        self._csf_w1s: torch.Tensor | None = w1_csf
        self._csf_w2s: torch.Tensor | None = w2_csf
        self._csf_destination = int(getattr(runtime.layout, "csf_destination", 0)) if self._csf_resident else 0
        self._direct_pool_inter = inter
        self._direct_pool_hidden = hidden
        self._dp_off_w1s = 0 if self._csf_resident else (self._b_w1 + self._b_w2)
        self._dp_off_w2s = 0 if self._csf_resident else (self._b_w1 + self._b_w2 + self._b_w1s)
        self._direct_pool_prefill_tile_m = 64
        self._direct_pool_prefill_share_a1 = False
        self._direct_pool_prefill_wave_cap = 0
        self._direct_pool_prefill_k_max = 0

        allow_direct_pool = bool(getattr(runtime, "direct_pool_nvfp4", False))
        base_direct_pool_ok = (
            not self._is_varrate
            and not a4_prefill
            and self._csf_destination == 0
            and source.dtype == torch.bfloat16
            and ids.dtype in (torch.int32, torch.int64)
            and direct_pool_nvfp4_slab_compatible(
                runtime.layout,
                hidden=hidden,
                inter=inter,
                device=source.device,
                csf_resident=self._csf_resident,
            )
        )

        prefill_probe_kwargs, decode_probe_kwargs = direct_pool_nvfp4_probe_kwargs(
            impl_plan, csf_resident=self._csf_resident
        )
        self._use_direct_pool_decode = (
            not self.is_tiled_prefill
            and allow_direct_pool
            and base_direct_pool_ok
            and weights.dtype in (torch.float32, torch.bfloat16)
            and fused_moe.nvfp4_decode_tc_direct_pool_supported(
                k=hidden,
                inter=inter,
                m=self.tokens,
                top_k=self.top_k,
                activation=activation,
                w13_layout=w13_layout,
                **decode_probe_kwargs,
            )
        )
        self._use_direct_pool_prefill = (
            self.is_tiled_prefill
            and allow_direct_pool
            and base_direct_pool_ok
            and weights.dtype in (torch.float32, torch.bfloat16)
            and hasattr(runtime, "prefill_expert_tile_base")
            and fused_moe.nvfp4_prefill_direct_pool_supported(
                k=hidden,
                inter=inter,
                m=self.tokens,
                top_k=self.top_k,
                activation=activation,
                w13_layout=w13_layout,
                source_tile_m=self._direct_pool_prefill_tile_m,
                **prefill_probe_kwargs,
            )
        )
        outer_plan = getattr(runtime.layout, "template_outer_plan", None)
        outer_act = getattr(outer_plan, "activation", None)
        w4a8_activation = (
            str(outer_act.nonlinearity)
            if (outer_act is not None and getattr(outer_act, "nonlinearity", None) is not None)
            else activation
        )
        w4a8_relu2_clamp = (
            getattr(outer_act, "relu2_clamp_scale", None)
            if outer_act is not None
            else getattr(impl_plan, "relu2_clamp_scale", None)
        )
        w4a8_swiglu_limit = (
            swiglu_limit if swiglu_limit is not None else getattr(outer_act, "swiglu_limit", None)
        )
        w4a8_weight_pack = "canonical_presplit" if self._canonical_presplit else "standard"
        allow_direct_pool_w4a8 = bool(getattr(runtime, "direct_pool_w4a8_decode", False))
        self._use_direct_pool_w4a8_decode = (
            not self.is_tiled_prefill
            and allow_direct_pool_w4a8
            and not self._is_varrate
            and not self._use_direct_pool_decode
            and not self._csf_resident
            and source.dtype == torch.bfloat16
            and ids.dtype in (torch.int32, torch.int64)
            and weights.dtype == torch.float32
            and hasattr(fused_moe, "w4a8_tiny_decode_direct_pool_supported")
            and fused_moe.w4a8_tiny_decode_direct_pool_supported(
                k=hidden,
                inter=inter,
                m=self.tokens,
                top_k=self.top_k,
                num_experts=runtime.config.num_experts,
                activation=w4a8_activation,
                weight_pack=w4a8_weight_pack,
                swiglu_limit=w4a8_swiglu_limit,
                relu2_clamp_scale=w4a8_relu2_clamp,
            )
        )
        if self._csf_resident:
            assert self._csf_w1s is not None and self._csf_w2s is not None
            self._csf_w1_rows = require_nvfp4_w1_rows(activation, inter)
            self._csf_w1s_view, self._csf_w2s_view = validate_and_slice_resident_csf(
                self._csf_w1s,
                self._csf_w2s,
                hidden=hidden,
                inter=inter,
                num_experts=runtime.config.num_experts,
                device=source.device,
                activation=activation,
            )
        else:
            self._csf_w1_rows = 0
            self._csf_w1s_view = None
            self._csf_w2s_view = None

        if self._use_direct_pool_decode:
            self.staged = None
            self._example_local_ids = None
            self._example_local_weights = None
            # nvfp4_decode_tc launches non-cooperative multi-tile kernels without an
            # SM-reservation parameter, so it does not forward reserve_sms or register
            # a cooperative SM budget with ScratchArena.
            self.plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
                fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
                    max_tokens=self.tokens,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    top_k=self.top_k,
                    num_experts=runtime.config.num_experts,
                    ids_dtype=ids.dtype,
                    weights_dtype=weights.dtype,
                    activation=activation,
                    w13_layout=w13_layout,
                    per_expert_a1=int(lay.a1_gscale.numel()) > 1,
                    per_expert_a2=int(lay.a2_gscale.numel()) > 1,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    fast_math=True,
                    csf_inline_scales=self._csf_resident,
                ),
                device=source.device,
            )
            dp_plan = self.plan
            dp_slab_bytes = self._slab_bytes
            dp_off_w1 = 0
            dp_off_w2 = self._b_w1
            dp_off_w1s = self._dp_off_w1s
            dp_off_w2s = self._dp_off_w2s
            dp_scales = self._layer_scales_list
            dp_w1s_csf = self._csf_w1s_view
            dp_w2s_csf = self._csf_w2s_view
            dp_csf_validated = self._csf_resident

            def prepare_decode_call(state):
                scratch = planned_scratch(dp_plan.scratch_specs(), workspace)
                prime_ids = torch.zeros_like(ids)
                prime_weights = torch.full_like(weights, 1.0 / self.top_k)
                prime_ac = torch.zeros((1,), dtype=torch.int32, device=source.device)
                prime_ae = torch.zeros((1,), dtype=torch.int32, device=source.device)
                prime_slots = torch.zeros((1,), dtype=torch.int32, device=source.device)
                return PreparedCall(
                    run=lambda: state.run(
                        a=source,
                        local_ids=prime_ids,
                        local_weights=prime_weights,
                        device_pool=runtime.device_pool,
                        active_count=prime_ac,
                        active_expert_ids=prime_ae,
                        gather_src_slots=prime_slots,
                        a1_gscale=dp_scales[0],
                        w1_alphas=dp_scales[1],
                        a2_gscale=dp_scales[2],
                        w2_alphas=dp_scales[3],
                        scratch=scratch,
                        output=output,
                        slab_bytes=dp_slab_bytes,
                        off_w1=dp_off_w1,
                        off_w2=dp_off_w2,
                        off_w1s=dp_off_w1s,
                        off_w2s=dp_off_w2s,
                        w1s_csf=dp_w1s_csf,
                        w2s_csf=dp_w2s_csf,
                        csf_scales_validated=dp_csf_validated,
                    ),
                    owners=prime_owners(
                        workspace, scratch, prime_ids, prime_weights, prime_ac, prime_ae, prime_slots,
                    ),
                )

            declare(session, (dp_plan.request(name=name, prepare_call=prepare_decode_call),))

            def finalize_decode():
                specs = dp_plan.scratch_specs()
                self.workspace_nbytes = _direct_pool_scratch_nbytes(specs)
                self.scratch = planned_scratch(specs, workspace)

            register_finalizer(session, finalize_decode, workspace=workspace)
        elif self._use_direct_pool_w4a8_decode:
            self.staged = None
            if local_ids is not None:
                if (
                    tuple(local_ids.shape) != (self.tokens, self.top_k)
                    or local_ids.dtype != ids.dtype
                    or local_ids.device != source.device
                ):
                    raise ValueError("PreparedTieredRoutedExperts local_ids must match ids shape/dtype on device")
                self._example_local_ids = local_ids
            else:
                self._example_local_ids = torch.zeros_like(ids)
            if local_weights is not None:
                if (
                    tuple(local_weights.shape) != (self.tokens, self.top_k)
                    or local_weights.dtype != weights.dtype
                    or local_weights.device != source.device
                ):
                    raise ValueError("PreparedTieredRoutedExperts local_weights must match weights shape/dtype on device")
                self._example_local_weights = local_weights
            else:
                self._example_local_weights = torch.zeros_like(weights)
            self.plan = fused_moe.plan_w4a8_tiny_decode_direct_pool(
                fused_moe.W4a8TinyDecodeDirectPoolInvocation(
                    max_tokens=self.tokens,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    top_k=self.top_k,
                    num_experts=runtime.config.num_experts,
                    ids_dtype=ids.dtype,
                    weights_dtype=weights.dtype,
                    activation=w4a8_activation,
                    swiglu_limit=w4a8_swiglu_limit,
                    relu2_clamp_scale=w4a8_relu2_clamp,
                    weight_pack=w4a8_weight_pack,
                ),
                device=source.device,
            )
            dp_plan = self.plan
            dp_slab_bytes = self._slab_bytes
            dp_off_w1 = 0
            dp_off_w2 = self._b_w1
            dp_off_w1s = self._b_w1 + self._b_w2
            dp_off_w2s = self._b_w1 + self._b_w2 + self._b_w1s

            def prepare_w4a8_decode_call(state):
                scratch = planned_scratch(dp_plan.scratch_specs(), workspace)
                prime_ids = torch.zeros_like(ids)
                prime_weights = torch.zeros_like(weights)
                prime_ac = torch.zeros((1,), dtype=torch.int32, device=source.device)
                prime_slots = torch.zeros((runtime.config.s_active_max,), dtype=torch.int32, device=source.device)
                prime_wcs = torch.full((runtime.config.s_active_max,), -1, dtype=torch.int32, device=source.device)
                return PreparedCall(
                    run=lambda: state.run(
                        a=source,
                        local_ids=prime_ids,
                        local_weights=prime_weights,
                        device_pool=runtime.device_pool,
                        active_count=prime_ac,
                        gather_src_slots=prime_slots,
                        wait_comp_slots=prime_wcs,
                        scratch=scratch,
                        output=output,
                        slab_bytes=dp_slab_bytes,
                        off_w1=dp_off_w1,
                        off_w2=dp_off_w2,
                        off_w1s=dp_off_w1s,
                        off_w2s=dp_off_w2s,
                        filter_mode=0,
                        zero_output=True,
                    ),
                    owners=prime_owners(
                        workspace, scratch, prime_ids, prime_weights, prime_ac, prime_slots, prime_wcs,
                    ),
                )

            declare(session, (dp_plan.request(name=name, prepare_call=prepare_w4a8_decode_call),))

            def finalize_w4a8_decode():
                specs = dp_plan.scratch_specs()
                self.workspace_nbytes = _direct_pool_scratch_nbytes(specs)
                self.scratch = planned_scratch(specs, workspace)

            register_finalizer(session, finalize_w4a8_decode, workspace=workspace)
        elif self._use_direct_pool_prefill:
            self.staged = None
            self._example_local_ids = None
            self._example_local_weights = None
            E = runtime.config.num_experts
            self._direct_pool_prefill_share_a1 = bool(
                lay.a1_gscale.numel() == 1
                or torch.all(lay.a1_gscale == lay.a1_gscale[0]).item()
            )
            self._direct_pool_prefill_wave_cap = int(runtime.prefill_wave_cap)
            max_active = min(E, self.tokens * self.top_k)
            self._direct_pool_prefill_k_max = (
                max_active + self._direct_pool_prefill_wave_cap - 1
            ) // self._direct_pool_prefill_wave_cap

            self.plan = fused_moe.plan_nvfp4_prefill_direct_pool(
                fused_moe.Nvfp4PrefillDirectPoolInvocation(
                    max_tokens=self.tokens,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    top_k=self.top_k,
                    num_experts=E,
                    ids_dtype=ids.dtype,
                    weights_dtype=weights.dtype,
                    w13_layout=w13_layout,
                    source_tile_m=self._direct_pool_prefill_tile_m,
                    share_a1_gscale=self._direct_pool_prefill_share_a1,
                    per_expert_a2=int(lay.a2_gscale.numel()) > 1,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    fast_math=True,
                    csf_inline_scales=self._csf_resident,
                    reserve_sms=reserve_sms,
                ),
                device=source.device,
            )
            if isinstance(workspace, ScratchArena):
                workspace.register_cooperative_plan(self.plan, reserve_sms=reserve_sms)
            dp_plan = self.plan
            dp_slab_bytes = self._slab_bytes
            dp_off_w1 = 0
            dp_off_w2 = self._b_w1
            dp_off_w1s = self._dp_off_w1s
            dp_off_w2s = self._dp_off_w2s
            dp_scales = self._layer_scales_list
            dp_w1s_csf = self._csf_w1s_view
            dp_w2s_csf = self._csf_w2s_view
            dp_csf_validated = self._csf_resident

            def prepare_prefill_call(state):
                scratch = planned_scratch(dp_plan.scratch_specs(), workspace)
                prime_ids = torch.zeros_like(ids)
                prime_weights = torch.full_like(weights, 1.0 / self.top_k)
                prime_tile_base = torch.zeros((E + 1,), dtype=torch.int32, device=source.device)
                prime_slot_map = torch.full((E,), -1, dtype=torch.int32, device=source.device)
                prime_active = torch.zeros((1,), dtype=torch.int32, device=source.device)

                def _run_prime():
                    state.run_prepare(
                        a=source,
                        topk_ids=prime_ids,
                        topk_weights=prime_weights,
                        a1_gscale=dp_scales[0],
                        scratch=scratch,
                        expert_tile_base=prime_tile_base,
                        output=output,
                    )
                    state.run_wave(
                        device_pool=runtime.device_pool,
                        expert_tile_base=prime_tile_base,
                        slot_map=prime_slot_map,
                        active_flag=prime_active,
                        w1_alphas=dp_scales[1],
                        a2_gscale=dp_scales[2],
                        w2_alphas=dp_scales[3],
                        scratch=scratch,
                        output=output,
                        slab_bytes=dp_slab_bytes,
                        off_w1=dp_off_w1,
                        off_w2=dp_off_w2,
                        off_w1s=dp_off_w1s,
                        off_w2s=dp_off_w2s,
                        w1s_csf=dp_w1s_csf,
                        w2s_csf=dp_w2s_csf,
                        csf_scales_validated=dp_csf_validated,
                    )

                return PreparedCall(
                    run=_run_prime,
                    owners=prime_owners(
                        workspace, scratch, prime_ids, prime_weights, prime_tile_base, prime_slot_map, prime_active,
                    ),
                )

            declare(session, (dp_plan.request(name=name, prepare_call=prepare_prefill_call),))

            def finalize_prefill():
                specs = dp_plan.scratch_specs()
                self.workspace_nbytes = _direct_pool_scratch_nbytes(specs)
                self.scratch = planned_scratch(specs, workspace)

            register_finalizer(session, finalize_prefill, workspace=workspace)
        else:
            if local_ids is not None:
                if (
                    tuple(local_ids.shape) != (self.tokens, self.top_k)
                    or local_ids.dtype != torch.int32
                    or local_ids.device != source.device
                ):
                    raise ValueError("PreparedTieredRoutedExperts local_ids must be int32 [tokens, top_k] on device")
                self._example_local_ids = local_ids
            else:
                self._example_local_ids = torch.zeros((self.tokens, self.top_k), dtype=torch.int32, device=source.device)
            if local_weights is not None:
                if (
                    tuple(local_weights.shape) != (self.tokens, self.top_k)
                    or local_weights.dtype != torch.float32
                    or local_weights.device != source.device
                ):
                    raise ValueError("PreparedTieredRoutedExperts local_weights must be float32 [tokens, top_k] on device")
                self._example_local_weights = local_weights
            else:
                self._example_local_weights = torch.full(
                    (self.tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=source.device,
                )
            if self._is_trellis_p8:
                staged_weights = runtime.trellis_layer_experts[layer]
            elif self._is_bvt33:
                staged_weights = runtime.bvt33_layer_experts[layer]
            else:
                staged_weights = (
                    runtime.ensure_staging(min_slots=self.s_active)
                    if hasattr(runtime, "ensure_staging")
                    else runtime.staged_experts_weights
                )
            self.staged = PreparedRoutedExperts(
                source,
                staged_weights,
                self._example_local_ids,
                self._example_local_weights,
                output,
                session=session,
                name=name,
                workspace=workspace,
                router_plan=None,  # ids/weights are rewritten by tiered_moe_demand_and_remap before b12x runs.
                a4_prefill=False if self._is_varrate else a4_prefill,
                a4_prefill_terms=None if self._is_varrate else a4_prefill_terms,
                reserve_sms=reserve_sms,
                exact_reserve_sms=exact_reserve_sms,
                prequant_mxfp8=False if self._is_varrate else prequant_mxfp8,
            )
            if not self._is_varrate:
                stg_w1 = getattr(runtime, "stg_w1", None)
                if stg_w1 is not None and self.s_active > stg_w1.shape[0]:
                    raise RuntimeError(
                        f"PreparedTieredRoutedExperts s_active={self.s_active} exceeds staging capacity {stg_w1.shape[0]}"
                    )
            self.plan = self.staged.plan
            if self._csf_resident:
                assert self._csf_w1s is not None and self._csf_w2s is not None
                self._staged_csf_programs = precompile_staged_csf_scales(
                    self._csf_w1s,
                    self._csf_w2s,
                    hidden=hidden,
                    inter=inter,
                    num_experts=runtime.config.num_experts,
                    activation=activation,
                    csf_destination=self._csf_destination,
                )

    @property
    def binding(self):
        return getattr(self.staged, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        return bool(getattr(self.staged, "accepts_prequant_mxfp8", False))

    def functional(self, *, session: PreparationSession):
        self._is_functional = True
        self._bound_source = None
        self._bound_ids = None
        self._bound_weights = None
        self._bound_output = None
        if self.staged is not None:
            self.staged.functional(session=session)
        elif self._use_direct_pool_decode or self._use_direct_pool_w4a8_decode or self._use_direct_pool_prefill:
            register_finalizer(
                session, self._finalize_direct_pool_functional, workspace=self.preparation_arena
            )
        self._example_local_ids = None
        self._example_local_weights = None
        return self

    @property
    def can_split_demand(self) -> bool:
        """True when single-pass demand-fetch can launch before input projection (``predictor_mode='none'``)."""
        return (
            (self.staged is not None or self._use_direct_pool_w4a8_decode)
            and not self._is_trellis_p8
            and not self._use_direct_pool_decode
            and not self._use_direct_pool_prefill
            and not self.is_tiled_prefill
            and self.runtime.config.predictor_mode == "none"
        )

    def _varrate_demand_extra(self) -> tuple[Any, ...]:
        if not self._is_varrate:
            return ()
        rt = self.runtime
        return (
            rt.vram_slot_byte_off,
            rt.ram_slot_byte_off,
            rt.expert_rate_all,
            rt.rate_bytes,
            rt.num_rates,
            1,
        )

    def _run_bvt33_overlapped_hit_miss(
        self,
        source: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        pred_order_dep: torch.Tensor,
    ) -> torch.Tensor:
        """Execute BVT33 decode with 2-pass hit/miss PCIe Gen5 overlap (or single-pass fallback)."""
        assert self.staged is not None
        assert self._bvt33_w1_offsets_0 is not None and self._bvt33_w2_offsets_0 is not None
        rt = self.runtime
        assert (
            rt.vram_slot_byte_off is not None
            and rt.expert_rate_all is not None
            and rt.rate_w1_bytes is not None
            and rt.rate_atom_bytes is not None
        )
        E = rt.config.num_experts
        if (
            self._is_functional
            and not self.is_tiled_prefill
            and getattr(self.staged, "supports_preinit_scatter", False)
        ):
            # Pass 1 (BEFORE DMA wait): bind ready VRAM hits (>= 0) and misses (-1), then run
            # hits on GPU overlapped with PCIe Gen5 DMA for cold misses.
            _op_bind_bvt33_hits(
                rt.dir_meta,
                rt.active_count,
                rt._active_reads,
                rt.vram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_w1_bytes,
                rt.rate_atom_bytes,
                self._bvt33_w1_offsets_0,
                self._bvt33_w2_offsets_0,
                local_ids,
                self._layer_handle,
                E,
                rt.cache_dir,
                self._bvt33_w1_offsets_1,
                self._bvt33_w2_offsets_1,
            )
            out_hits = self.staged(
                source,
                local_ids,
                local_weights,
                skip_zero_scatter=False,
            )
            # Wait for cold misses and bind ONLY misses (>= 0), setting hits to -1.
            # Passing out_hits as pred_order_dep enforces Pass 1 -> Wait -> Pass 2 order in FX/AOT.
            _op_wait_and_bind_bvt33(
                rt.dir_meta,
                rt._state_reads,
                rt.active_count,
                rt._active_reads,
                rt.vram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_w1_bytes,
                rt.rate_atom_bytes,
                self._bvt33_w1_offsets_0,
                self._bvt33_w2_offsets_0,
                local_ids,
                out_hits,
                self._layer_handle,
                E,
                rt.cache_dir,
                self._bvt33_w1_offsets_1,
                self._bvt33_w2_offsets_1,
                1,
            )
            _sync_eager_cuda_stream(source)
            # Pass 2 (AFTER DMA wait): accumulate cold misses into out_hits (< 1 us exit when 0 misses).
            return self.staged(
                source,
                local_ids,
                local_weights,
                output=out_hits,
                skip_zero_scatter=True,
            )
        _op_wait_and_bind_bvt33(
            rt.dir_meta,
            rt._state_reads,
            rt.active_count,
            rt._active_reads,
            rt.vram_slot_byte_off,
            rt.expert_rate_all,
            rt.rate_w1_bytes,
            rt.rate_atom_bytes,
            self._bvt33_w1_offsets_0,
            self._bvt33_w2_offsets_0,
            local_ids,
            pred_order_dep,
            self._layer_handle,
            E,
            rt.cache_dir,
            self._bvt33_w1_offsets_1,
            self._bvt33_w2_offsets_1,
            0,
        )
        _sync_eager_cuda_stream(source)
        if not self._is_functional:
            return self.staged()
        return self.staged(source, local_ids, local_weights)

    def launch_demand(
        self,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Push exact demand transfers and remap route IDs ahead of latent projection."""
        if not self.can_split_demand:
            raise RuntimeError("split demand launch requires single-pass staged tiered MoE with predictor_mode='none'")
        rt = self.runtime
        E = rt.config.num_experts
        if not self._is_functional:
            assert self._example_local_ids is not None and self._example_local_weights is not None
            local_ids = self._example_local_ids
            local_weights = self._example_local_weights
        else:
            local_ids = torch.empty_like(ids)
            local_weights = torch.empty_like(weights)
        demand_extra = self._varrate_demand_extra()
        _op_demand_and_remap(
            rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
            ids, weights, num_valid_tokens,
            local_ids, local_weights,
            self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
            self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
            *demand_extra,
        )
        return local_ids, local_weights

    def _run_direct_pool_w4a8(
        self,
        source: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        *,
        filter_mode: int = 0,
        zero_output: bool = True,
        out_dp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rt = self.runtime
        scratch = self._direct_pool_scratch(source.device)
        if out_dp is None:
            if not self._is_functional and self._bound_output is not None:
                out_dp = self._bound_output
            else:
                out_dp = torch.empty(
                    (self.tokens, self._direct_pool_hidden), dtype=source.dtype, device=source.device
                )
        torch.ops.b12x.prepared_w4a8_tiny_decode_direct_pool(
            source,
            local_ids,
            local_weights,
            rt.device_pool,
            rt.active_count,
            rt._active_reads[1],
            rt._active_reads[2],
            scratch,
            out_dp,
            self._slab_bytes,
            0,
            self._b_w1,
            self._b_w1 + self._b_w2,
            self._b_w1 + self._b_w2 + self._b_w1s,
            self.plan.handle,
            int(filter_mode),
            bool(zero_output),
        )
        return out_dp

    def finish_staged(
        self,
        source: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        *,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Wait on pending demand transfers and execute staged or direct-pool W4A8 experts."""
        if not self.can_split_demand or (self.staged is None and not self._use_direct_pool_w4a8_decode):
            raise RuntimeError("finish_staged requires single-pass tiered MoE with predictor_mode='none'")
        if not self._is_functional:
            if (
                source is not self._bound_source
                or local_ids is not self._example_local_ids
                or local_weights is not self._example_local_weights
            ):
                raise ValueError("bound PreparedTieredRoutedExperts requires its bound source and local route buffers")
            if prequant_a_values is not None or prequant_a_scales is not None:
                raise ValueError("bound PreparedTieredRoutedExperts does not accept prequantized activation inputs")
        elif (self._use_direct_pool_w4a8_decode or self._is_bvt33) and (
            prequant_a_values is not None or prequant_a_scales is not None
        ):
            raise ValueError("direct-pool W4A8 / BVT33 decode does not accept prequantized activation inputs")
        rt = self.runtime
        E = rt.config.num_experts
        if self._is_bvt33:
            return self._run_bvt33_overlapped_hit_miss(source, local_ids, local_weights, rt.feat_scratch)
        if self._use_direct_pool_w4a8_decode:
            # Pass 1 (BEFORE wait): compute all already-resident VRAM hits while PCIe DMA transfers misses.
            out_dp = self._run_direct_pool_w4a8(
                source, local_ids, local_weights, filter_mode=1, zero_output=True
            )
            _op_wait_only(
                rt.dir_meta, rt._state_reads, rt.active_count,
                [rt._active_reads[0], *rt._active_reads[2:]],
                rt._active_reads[1],
                local_ids, rt.feat_scratch,
                self._layer_handle, E, rt.cache_dir,
            )
            _sync_eager_cuda_stream(source)
            # Pass 2 (AFTER wait): compute newly arrived cold misses and accumulate into out_dp.
            return self._run_direct_pool_w4a8(
                source, local_ids, local_weights, filter_mode=2, zero_output=False, out_dp=out_dp
            )
        _op_wait_and_gather(
            rt.dir_meta, rt._state_reads, rt.device_pool, rt.active_count, rt._active_reads,
            rt.staging_tensors, self._layer_scales_list,
            local_ids, rt.feat_scratch,
            self._layer_handle, E, self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
            self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
            self._hidden_size, self._i_atom, self._n64_repack, self._canonical_presplit,
        )
        _sync_eager_cuda_stream(source)
        self._expand_staged_csf_scales(rt)
        if not self._is_functional:
            return self.staged()
        return self.staged(
            source,
            local_ids,
            local_weights,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
        )

    def _finalize_direct_pool_functional(self) -> None:
        self.workspace_nbytes = _direct_pool_scratch_nbytes(self.plan.scratch_specs())
        self.scratch = None
        self.preparation_arena = None

    def _direct_pool_scratch(self, device: torch.device) -> torch.Tensor:
        if self.scratch is not None:
            return self.scratch
        if self.workspace_nbytes is None:
            raise RuntimeError("direct-pool experts must be finalized before execution")
        return torch.empty((self.workspace_nbytes,), dtype=torch.uint8, device=device)

    def _expand_staged_csf_scales(self, rt: TieredMoeRuntime) -> None:
        if not self._csf_resident:
            return
        assert self._csf_w1s_view is not None and self._csf_w2s_view is not None
        assert (
            rt.stg_csf_exp_w1s is not None
            and rt.stg_csf_exp_w2s is not None
            and rt.stg_csf_active_ids is not None
        )
        _op_expand_csf_scales(
            self._csf_w1s_view,
            self._csf_w2s_view,
            rt.active_count,
            rt._active_reads[0],
            rt._active_reads[1],
            rt.stg_csf_active_ids,
            rt.staging_tensors[2],
            rt.staging_tensors[3],
            rt.stg_csf_exp_w1s,
            rt.stg_csf_exp_w2s,
            rt.config.num_experts,
            self._direct_pool_hidden,
            self._direct_pool_inter,
            self._csf_w1_rows,
            self.s_active,
            rt.cache_dir,
            self._csf_destination,
        )

    def __call__(
        self,
        source: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        predictor_hidden: torch.Tensor | None = None,
        defer_join: bool = False,
        has_draft_ctx: bool = False,
        prefill_acc: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[Any, ...] | None]:
        del router_logits, selected_logits, image_mask
        if a_scales is not None:
            raise ValueError("tiered MoE offloading does not support prequantized a_scales inputs")
        if not self._is_functional:
            source = self._bound_source if source is None else source
            ids = self._bound_ids if ids is None else ids
            weights = self._bound_weights if weights is None else weights
        if source is None or ids is None or weights is None:
            raise ValueError("functional PreparedTieredRoutedExperts requires source, ids, and weights")
        rt = self.runtime
        E = rt.config.num_experts
        pred_source = source if predictor_hidden is None else predictor_hidden
        if self._is_varrate:
            var_args: tuple[Any, ...] = (
                rt.vram_slot_byte_off,
                rt.ram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_bytes,
                rt.num_rates,
            )
            demand_extra: tuple[Any, ...] = (*var_args, 1)
            if self._is_trellis_p8:
                p8_unpack_args: tuple[Any, ...] = (
                    (
                        rt.device_pool,
                        rt.trellis_unpack_scratch,
                        rt.ram_slot_byte_off,
                        self._atoms_per_expert,
                        self._hidden_size,
                        1,
                    )
                    if self._atoms_per_expert > 1
                    else (None, None, None, self._atoms_per_expert, self._hidden_size, 0)
                )
            else:
                p8_unpack_args = ()
        else:
            var_args = ()
            demand_extra = ()
            p8_unpack_args = ()

        if not self.is_tiled_prefill:
            if not self._is_functional and (self.staged is not None or self._use_direct_pool_w4a8_decode) and not self._is_trellis_p8:
                assert self._example_local_ids is not None and self._example_local_weights is not None
                local_ids = self._example_local_ids
                local_weights = self._example_local_weights
            else:
                local_ids = torch.empty_like(ids)
                local_weights = torch.empty_like(weights)
            use_direct_pool = (
                (self._use_direct_pool_decode or self._use_direct_pool_w4a8_decode)
                and prequant_a_values is None
                and prequant_a_scales is None
            )
            if not use_direct_pool and self.staged is None:
                raise RuntimeError("direct-pool decode does not accept prequantized MXFP8 activations")

            def _run_direct_pool() -> torch.Tensor:
                if self._use_direct_pool_w4a8_decode:
                    return self._run_direct_pool_w4a8(source, local_ids, local_weights)
                scratch = self._direct_pool_scratch(source.device)
                out_dp = torch.empty(
                    (self.tokens, self._direct_pool_hidden), dtype=source.dtype, device=source.device
                )
                torch.ops.b12x.prepared_nvfp4_decode_tc_direct_pool(
                    source,
                    local_ids,
                    local_weights,
                    rt.device_pool,
                    rt.active_count,
                    rt._active_reads[0],
                    rt._active_reads[1],
                    self._layer_scales_list[0],
                    self._layer_scales_list[1],
                    self._layer_scales_list[2],
                    self._layer_scales_list[3],
                    scratch,
                    out_dp,
                    self._slab_bytes,
                    0,
                    self._b_w1,
                    self._dp_off_w1s,
                    self._dp_off_w2s,
                    self.plan.handle,
                    self._csf_w1s_view,
                    self._csf_w2s_view,
                    self._csf_resident,
                )
                return out_dp

            # Single-token small-slab (< 8 MiB) direct-pool decode runs faster through the fused
            # demand_and_wait kernel than launching the 16-kernel lookahead predictor and fork/join
            # synchronization per layer for one token; multi-token (B >= 2, MTP w >= 2) and
            # large-slab decode amortize the predictor cleanly across tokens or long transfers.
            skip_single_tok_pred = (
                use_direct_pool
                and self.tokens == 1
                and self._slab_bytes < (8 << 20)
            )
            do_pred = (
                rt.config.predictor_mode != "none"
                and not skip_single_tok_pred
                and self._has_tl_dma
            )
            if not do_pred:
                if use_direct_pool:
                    _op_demand_and_wait(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                        self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                    )
                    if self._use_direct_pool_w4a8_decode:
                        _sync_eager_cuda_stream(source)
                    out = _run_direct_pool()
                elif self._is_trellis_p8:
                    assert self.staged is not None
                    assert self._layer_w13_base_upload is not None and self._layer_w2_base is not None
                    assert rt.vram_slot_byte_off is not None and rt.expert_rate_all is not None and rt.rate_bytes is not None
                    _op_demand_and_remap(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                        self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                        *demand_extra,
                    )
                    _op_wait_and_bind_p8(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        rt.vram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes,
                        self._layer_w13_base_upload, self._layer_w2_base,
                        local_ids, rt.feat_scratch,
                        self._layer_handle, E, rt.cache_dir,
                        *p8_unpack_args,
                    )
                    out = self.staged(
                        source,
                        local_ids,
                        local_weights,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                    )
                elif self._is_bvt33:
                    _op_demand_and_remap(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                        self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                        *demand_extra,
                    )
                    out = self._run_bvt33_overlapped_hit_miss(
                        source, local_ids, local_weights, rt.feat_scratch,
                    )
                else:
                    assert self.staged is not None
                    _op_tile_prepare(
                        rt.dir_meta, rt._state_reads, rt.device_pool,
                        rt.active_count, rt._active_reads,
                        rt.staging_tensors, self._layer_scales_list,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1,
                        self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                        self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                        self._hidden_size, self._i_atom, self._n64_repack, self._canonical_presplit,
                    )
                    _sync_eager_cuda_stream(source)
                    self._expand_staged_csf_scales(rt)
                    if not self._is_functional:
                        if source is not self._bound_source:
                            raise ValueError("bound PreparedTieredRoutedExperts requires its bound source tensor")
                        if prequant_a_values is not None or prequant_a_scales is not None:
                            raise ValueError("bound PreparedTieredRoutedExperts does not accept prequantized inputs")
                        out = self.staged()
                    else:
                        out = self.staged(
                            source,
                            local_ids,
                            local_weights,
                            prequant_a_values=prequant_a_values,
                            prequant_a_scales=prequant_a_scales,
                        )
                return (out, None) if defer_join else out

            # 1. Push DEMAND transfers for any Layer l misses immediately.
            _op_demand_and_remap(
                rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                *demand_extra,
            )

            # 2. Fork concurrent CUDA-Graph branch so the lookahead predictor (l -> l+k_dma, l+k_nvme)
            #    overlaps with Layer l's wait + Routed Experts compute (and optional
            #    post-MoE projections/collectives when defer_join is enabled).
            if rt.config.predictor_mode == "learned":
                step_fn = getattr(rt, "step_shadow_params", None)
                if step_fn is not None:
                    kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = step_fn(has_draft_ctx)
                else:
                    kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = (0, 0, 0, 0)
                _op_fork_predict_shadow_recur_handle(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, ids, weights, num_valid_tokens,
                    local_ids, self._shadow_shared_weights, self._pred_weights_list,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self._layer_handle, self._tl_dma_handle, self._m_dma, self._tl_nvme_handle, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight,
                    self._pred_params_handle, self.top_k,
                    self.stream_handle, rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                    kv_slot_offset,
                    start_slot,
                    run_l0_gru if self._is_layer_zero else 0,
                    l0_add_ctx if self._is_layer_zero else 0,
                    *var_args,
                )
            else:
                _op_fork_direct_prefetch(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, num_valid_tokens, local_ids,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self._tl_dma_handle, self._m_dma, self._tl_nvme_handle, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight, self.stream_handle, rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                    *var_args,
                )

            if use_direct_pool:
                # 3. Wait for any Layer l misses without copying slabs into staging.
                _op_wait_only(
                    rt.dir_meta, rt._state_reads, rt.active_count,
                    [rt._active_reads[0], *rt._active_reads[2:]],
                    rt._active_reads[1],
                    local_ids, rt.feat_scratch,
                    self._layer_handle, E, rt.cache_dir,
                )
                if self._use_direct_pool_w4a8_decode:
                    _sync_eager_cuda_stream(source)
                # 4. Run zero-copy direct-pool decode MoE directly over device_pool.
                out = _run_direct_pool()
            elif self._is_trellis_p8:
                assert self.staged is not None
                assert self._layer_w13_base_upload is not None and self._layer_w2_base is not None
                assert rt.vram_slot_byte_off is not None and rt.expert_rate_all is not None and rt.rate_bytes is not None
                # 3. Wait for any Layer l misses and bind zero-copy P8 pointers into device_pool.
                #    Disable lazy RAM writeback here because the lookahead predictor stream
                #    (issue_prefetch_kernel) is concurrently mutating the AsyncTransfer ring
                #    (hdr->cmd_tail / dir_meta[9,11]); startup canonicalization and non-overlapped
                #    prefill/decode paths handle canonical RAM population without ring contention.
                if p8_unpack_args:
                    assert len(p8_unpack_args) == _P8_UNPACK_ARITY, (
                        f"unexpected p8_unpack_args arity {len(p8_unpack_args)} != {_P8_UNPACK_ARITY}"
                    )
                    overlapped_p8_unpack_args = (
                        *p8_unpack_args[:_ENABLE_RAM_WRITEBACK_ARG_INDEX],
                        0,
                        *p8_unpack_args[_ENABLE_RAM_WRITEBACK_ARG_INDEX + 1 :],
                    )
                else:
                    overlapped_p8_unpack_args = p8_unpack_args
                _op_wait_and_bind_p8(
                    rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                    rt.vram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes,
                    self._layer_w13_base_upload, self._layer_w2_base,
                    local_ids, rt.feat_scratch,
                    self._layer_handle, E, rt.cache_dir,
                    *overlapped_p8_unpack_args,
                )
                # 4. Run unmodified b12x TrellisMX P8 Routed Experts directly over device_pool.
                out = self.staged(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )
            elif self._is_bvt33:
                assert self.staged is not None
                assert self._bvt33_w1_offsets_0 is not None and self._bvt33_w2_offsets_0 is not None
                assert (
                    rt.vram_slot_byte_off is not None
                    and rt.expert_rate_all is not None
                    and rt.rate_w1_bytes is not None
                    and rt.rate_atom_bytes is not None
                )
                # 3. Wait for any Layer l misses and bind zero-copy int64 BVT33 offsets into device_pool.
                _op_wait_and_bind_bvt33(
                    rt.dir_meta,
                    rt._state_reads,
                    rt.active_count,
                    rt._active_reads,
                    rt.vram_slot_byte_off,
                    rt.expert_rate_all,
                    rt.rate_w1_bytes,
                    rt.rate_atom_bytes,
                    self._bvt33_w1_offsets_0,
                    self._bvt33_w2_offsets_0,
                    local_ids,
                    rt.feat_scratch,
                    self._layer_handle,
                    E,
                    rt.cache_dir,
                    self._bvt33_w1_offsets_1,
                    self._bvt33_w2_offsets_1,
                    0,
                )
                _sync_eager_cuda_stream(source)
                # 4. Run BVT33 Routed Experts directly over device_pool (single-launch dual-atom kernel).
                out = self.staged() if not self._is_functional else self.staged(source, local_ids, local_weights)
            else:
                assert self.staged is not None
                # 3. Wait for any Layer l misses and gather active experts into shared S_active staging.
                _op_wait_and_gather(
                    rt.dir_meta, rt._state_reads, rt.device_pool, rt.active_count, rt._active_reads,
                    rt.staging_tensors, self._layer_scales_list,
                    local_ids, rt.feat_scratch,
                    self._layer_handle, E, self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                    self._hidden_size, self._i_atom, self._n64_repack, self._canonical_presplit,
                )
                self._expand_staged_csf_scales(rt)
                # 4. Run unmodified b12x Routed Experts over the contiguous S_active staging buffer.
                out = self.staged(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )

            pending = (pred_source, ids, weights, None)
            if defer_join:
                return out, pending

            # 5. Join concurrent predictor stream before Layer l+1 begins.
            #    Pass pred_source, ids, and weights so Inductor keeps their transient buffers
            #    alive across the asynchronous auxiliary-stream window (pred_num_valid is persistent).
            rt.join_pending_predict(pending, out)
            return out

        if self._use_direct_pool_prefill:
            if prequant_a_values is not None or prequant_a_scales is not None:
                raise RuntimeError("direct-pool NVFP4 prefill does not accept prequantized MXFP8 activations")
            scratch = self._direct_pool_scratch(source.device)
            out = torch.empty(
                (self.tokens, self._direct_pool_hidden), dtype=source.dtype, device=source.device
            )
            torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_prepare(
                source,
                ids,
                weights,
                self._layer_scales_list[0],
                scratch,
                rt.prefill_expert_tile_base,
                out,
                self.plan.handle,
                num_valid_tokens,
            )
            _op_prefill_plan(
                rt.dir_meta,
                rt._state_reads,
                rt.prefill_expert_tile_base,
                out,
                rt.prefill_slot_map,
                rt.prefill_active_flag,
                rt.prefill_cold_experts,
                rt.prefill_cold_count,
                rt.prefill_wave_slots,
                rt.prefill_wave_comp,
                rt.prefill_wave_cookies,
                rt.prefill_wave_rslots,
                self._layer_handle,
                E,
                self._direct_pool_prefill_wave_cap,
                rt.cache_dir,
                getattr(rt, "prefill_wave_n_cmds", None),
                self._atoms_per_expert,
                self._atom_bytes,
                self._sfb_bytes,
            )
            # Pass 0: compute all VRAM-resident experts directly from DEVICE_POOL while Cold Wave 0 transfers overlap.
            torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_wave(
                rt.device_pool,
                rt.prefill_expert_tile_base,
                rt.prefill_slot_map,
                rt.prefill_active_flag,
                self._layer_scales_list[1],
                self._layer_scales_list[2],
                self._layer_scales_list[3],
                scratch,
                out,
                self._slab_bytes,
                0,
                self._b_w1,
                self._dp_off_w1s,
                self._dp_off_w2s,
                self.plan.handle,
                self._csf_w1s_view,
                self._csf_w2s_view,
                self._csf_resident,
            )
            # Waves 0..K_max-1: enqueue wave w+1 into alternate bypass buffer, wait for wave w, and accumulate into out.
            for wave_idx in range(self._direct_pool_prefill_k_max):
                _op_prefill_wave_prepare(
                    rt.dir_meta,
                    rt._state_reads,
                    out,
                    rt.prefill_slot_map,
                    rt.prefill_active_flag,
                    rt.prefill_cold_experts,
                    rt.prefill_cold_count,
                    rt.prefill_wave_slots,
                    rt.prefill_wave_comp,
                    rt.prefill_wave_cookies,
                    rt.prefill_wave_rslots,
                    self._layer_handle,
                    E,
                    wave_idx,
                    self._direct_pool_prefill_wave_cap,
                    rt.cache_dir,
                    getattr(rt, "prefill_wave_n_cmds", None),
                    self._atoms_per_expert,
                    self._atom_bytes,
                    self._sfb_bytes,
                )
                torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_wave(
                    rt.device_pool,
                    rt.prefill_expert_tile_base,
                    rt.prefill_slot_map,
                    rt.prefill_active_flag,
                    self._layer_scales_list[1],
                    self._layer_scales_list[2],
                    self._layer_scales_list[3],
                    scratch,
                    out,
                    self._slab_bytes,
                    0,
                    self._b_w1,
                    self._dp_off_w1s,
                    self._dp_off_w2s,
                    self.plan.handle,
                    self._csf_w1s_view,
                    self._csf_w2s_view,
                    self._csf_resident,
                )
            return (out, None) if defer_join else out

        if self._is_trellis_p8:
            # Resident-first zero-stall Pass 0 + overlapped Cold Waves over DEVICE_POOL.
            # Pass 0 computes all VRAM-resident experts while Cold Wave 0 transfers asynchronously
            # over PCIe into bypass_ring; empty waves exit in ~0.5 us with zero GDDR7 accumulation.
            assert self.staged is not None
            assert self._layer_w13_base_upload is not None and self._layer_w2_base is not None
            assert (
                rt.vram_slot_byte_off is not None
                and rt.ram_slot_byte_off is not None
                and rt.expert_rate_all is not None
                and rt.rate_bytes is not None
            )
            wave_cap = max(1, min(E, int(rt.prefill_wave_cap)))
            max_active = min(E, self.tokens * self.top_k)
            k_max = max(1, (max_active + wave_cap - 1) // wave_cap)
            pass0_ids = torch.empty_like(ids)
            pass0_weights = torch.empty_like(weights)
            wave_ids = torch.empty_like(ids)
            wave_weights = torch.empty_like(weights)
            wave_n_cmds = getattr(rt, "prefill_wave_n_cmds", None)
            _op_trellis_tiled_plan(
                rt.dir_meta,
                rt._state_reads,
                ids,
                weights,
                num_valid_tokens,
                pass0_ids,
                pass0_weights,
                rt.prefill_cold_experts,
                rt.prefill_cold_count,
                rt.prefill_wave_slots,
                rt.prefill_wave_comp,
                rt.prefill_wave_cookies,
                rt.prefill_wave_rslots,
                rt.vram_slot_byte_off,
                rt.ram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_bytes,
                self._layer_w13_base_upload,
                self._layer_w2_base,
                self._layer_handle,
                E,
                wave_cap,
                rt.cache_dir,
                wave_n_cmds,
                self._atoms_per_expert,
            )
            out = self.staged(
                source,
                pass0_ids,
                pass0_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
            )
            wave_dev_pool = rt.device_pool if self._atoms_per_expert > 1 else None
            wave_unpack_scratch = rt.trellis_unpack_scratch if self._atoms_per_expert > 1 else None
            wave_writeback = 1 if self._atoms_per_expert > 1 else 0
            for wave_idx in range(k_max):
                _op_trellis_tiled_wave_prepare(
                    rt.dir_meta,
                    rt._state_reads,
                    out,
                    ids,
                    weights,
                    num_valid_tokens,
                    wave_ids,
                    wave_weights,
                    rt.prefill_active_flag,
                    rt.active_count,
                    rt._active_reads,
                    rt.prefill_cold_experts,
                    rt.prefill_cold_count,
                    rt.prefill_wave_slots,
                    rt.prefill_wave_comp,
                    rt.prefill_wave_cookies,
                    rt.prefill_wave_rslots,
                    rt.vram_slot_byte_off,
                    rt.ram_slot_byte_off,
                    rt.expert_rate_all,
                    rt.rate_bytes,
                    self._layer_w13_base_upload,
                    self._layer_w2_base,
                    self._layer_handle,
                    E,
                    wave_idx,
                    wave_cap,
                    rt.cache_dir,
                    wave_n_cmds,
                    wave_dev_pool,
                    wave_unpack_scratch,
                    self._atoms_per_expert,
                    self._hidden_size,
                    wave_writeback,
                )
                part = self.staged(
                    source,
                    wave_ids,
                    wave_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )
                _op_add_bf16_if_active(out, part, rt.prefill_active_flag, rt.cache_dir)
            return (out, None) if defer_join else out

        if self._is_bvt33:
            # Zero-copy wave-batched BVT33 prefill: Pass 0 (hits) + overlapped Cold Waves over DEVICE_POOL.
            # Zero unpack kernel required: canonical LCM=2 atoms are consumed directly by BVT33 kernels.
            assert self.staged is not None
            assert self._bvt33_w1_offsets_0 is not None and self._bvt33_w2_offsets_0 is not None
            assert (
                rt.vram_slot_byte_off is not None
                and rt.ram_slot_byte_off is not None
                and rt.expert_rate_all is not None
                and rt.rate_bytes is not None
                and rt.rate_w1_bytes is not None
                and rt.rate_atom_bytes is not None
            )
            wave_cap = max(1, min(E, int(rt.prefill_wave_cap)))
            max_active = min(E, self.tokens * self.top_k)
            k_max = max(1, (max_active + wave_cap - 1) // wave_cap)
            pass0_ids = torch.empty_like(ids)
            pass0_weights = torch.empty_like(weights)
            wave_ids = torch.empty_like(ids)
            wave_weights = torch.empty_like(weights)
            wave_n_cmds = getattr(rt, "prefill_wave_n_cmds", None)
            _op_bvt33_tiled_plan(
                rt.dir_meta,
                rt._state_reads,
                ids,
                weights,
                num_valid_tokens,
                pass0_ids,
                pass0_weights,
                rt.prefill_cold_experts,
                rt.prefill_cold_count,
                rt.prefill_wave_slots,
                rt.prefill_wave_comp,
                rt.prefill_wave_cookies,
                rt.prefill_wave_rslots,
                rt.vram_slot_byte_off,
                rt.ram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_bytes,
                rt.rate_w1_bytes,
                rt.rate_atom_bytes,
                self._bvt33_w1_offsets_0,
                self._bvt33_w2_offsets_0,
                self._layer_handle,
                E,
                wave_cap,
                rt.cache_dir,
                self._bvt33_w1_offsets_1,
                self._bvt33_w2_offsets_1,
                wave_n_cmds,
                self._atoms_per_expert,
            )
            out = self.staged(source, pass0_ids, pass0_weights)
            for wave_idx in range(k_max):
                _op_bvt33_tiled_wave_prepare(
                    rt.dir_meta,
                    rt._state_reads,
                    out,
                    ids,
                    weights,
                    num_valid_tokens,
                    wave_ids,
                    wave_weights,
                    rt.prefill_active_flag,
                    rt.active_count,
                    rt._active_reads,
                    rt.prefill_cold_experts,
                    rt.prefill_cold_count,
                    rt.prefill_wave_slots,
                    rt.prefill_wave_comp,
                    rt.prefill_wave_cookies,
                    rt.prefill_wave_rslots,
                    rt.vram_slot_byte_off,
                    rt.ram_slot_byte_off,
                    rt.expert_rate_all,
                    rt.rate_bytes,
                    rt.rate_w1_bytes,
                    rt.rate_atom_bytes,
                    self._bvt33_w1_offsets_0,
                    self._bvt33_w2_offsets_0,
                    self._layer_handle,
                    E,
                    wave_idx,
                    wave_cap,
                    rt.cache_dir,
                    self._bvt33_w1_offsets_1,
                    self._bvt33_w2_offsets_1,
                    wave_n_cmds,
                    self._atoms_per_expert,
                )
                part = self.staged(source, wave_ids, wave_weights)
                _op_add_bf16_if_active(out, part, rt.prefill_active_flag, rt.cache_dir)
            return (out, None) if defer_join else out

        # Staged prefill chunk-tiled path (non-direct-pool formats such as MXFP4 or a4_prefill).
        assert self.staged is not None
        if not self._is_functional:
            if source is not self._bound_source:
                raise ValueError("bound PreparedTieredRoutedExperts requires its bound source tensor")
            if prequant_a_values is not None or prequant_a_scales is not None:
                raise ValueError("bound PreparedTieredRoutedExperts does not accept prequantized inputs")
            assert self._example_local_ids is not None and self._example_local_weights is not None
            assert self._bound_output is not None
            local_ids = self._example_local_ids
            local_weights = self._example_local_weights
            if (
                prefill_acc is None
                or tuple(prefill_acc.shape) != tuple(self._bound_output.shape)
                or prefill_acc.dtype != torch.float32
                or prefill_acc.device != source.device
            ):
                raise ValueError(
                    "bound tiled prefill PreparedTieredRoutedExperts requires a pre-allocated "
                    f"float32 prefill_acc buffer of shape {tuple(self._bound_output.shape)} on {source.device}"
                )
            acc: torch.Tensor | None = prefill_acc
        else:
            local_ids = torch.empty_like(ids)
            local_weights = torch.empty_like(weights)
            acc = None

        for tile_start in range(0, E, self.s_active):
            tile_end = min(E, tile_start + self.s_active)
            _op_tile_prepare(
                rt.dir_meta, rt._state_reads, rt.device_pool,
                rt.active_count, rt._active_reads,
                rt.staging_tensors, self._layer_scales_list,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self._layer_handle, E, self.s_active, tile_start, tile_end,
                self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                self._hidden_size, self._i_atom, self._n64_repack, self._canonical_presplit,
            )
            _sync_eager_cuda_stream(source)
            if tile_end < E:
                _op_prefill_prefetch_tile(
                    rt.dir_meta, rt._state_reads,
                    rt.staging_tensors[0], local_ids,
                    ids, num_valid_tokens,
                    self._layer_handle, E, tile_end, min(E, tile_end + self.s_active),
                    rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                )
            self._expand_staged_csf_scales(rt)
            if not self._is_functional:
                part = self.staged()
                assert acc is not None
                if tile_start == 0:
                    acc.copy_(part)
                else:
                    acc.add_(part)
            else:
                part = self.staged(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )
                if acc is None:
                    acc = part.float()
                else:
                    acc.add_(part.float())
        assert acc is not None
        if not self._is_functional:
            assert self._bound_output is not None
            self._bound_output.copy_(acc)
            return (self._bound_output, None) if defer_join else self._bound_output
        out = acc.to(source.dtype)
        return (out, None) if defer_join else out
