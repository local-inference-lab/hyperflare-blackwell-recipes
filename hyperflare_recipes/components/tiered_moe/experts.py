# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedTieredRoutedExperts dispatch over SM120 direct-pool NVFP4 or staged b12x."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession, PreparedCall
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.draft import DraftLayer, draft_inputs, draft_wave_rows
from hyperflare_recipes.components.tiered_moe.macro import Stream, collect, reduce_fc2
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_add_bf16_if_active,
    _op_demand_and_remap,
    _op_demand_and_wait,
    _op_expand_csf_scales,
    _op_fork_direct_prefetch,
    _op_fork_predict_shadow_recur_handle,
    _op_prefill_plan,
    _op_prefill_prefetch_tile,
    _op_prefill_wave_prepare,
    _op_fork_router_mix,
    _op_router_mix,
    _op_tile_prepare,
    _op_trellis_tiled_plan,
    _op_trellis_tiled_wave_prepare,
    _op_join_wait,
    _op_split_p8,
    _op_wait_and_bind_p8,
    _op_wait_and_gather,
    _op_wait_only,
    precompile_staged_csf_scales,
    register_pred_params,
    require_nvfp4_w1_rows,
    validate_and_slice_resident_csf,
)
from hyperflare_recipes.components.tiered_moe.packer import (
    OffloadedLayerScales,
    OffloadedTrellisLayer,
    TieredMoeConfig,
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


@dataclass(frozen=True)
class PrepackedP8:
    """Input prepared by the persistent pre-FFN kernel and space for the post-FFN routes."""

    scratch: torch.Tensor
    config: Any
    routes: torch.Tensor

    def project(self, p8, ids, weights):
        routes, _ = p8.run_routed_fc1_fc2(
            weights, ids, scratch=self.scratch, config=self.config, prepacked_input=True,
        )
        return routes

    def collect(self, part: torch.Tensor, ids: torch.Tensor, *, first: bool) -> torch.Tensor:
        # Each wave owns disjoint (token, top-k) pairs. A skipped pair's scratch can
        # contain any bits, including two packed FP16 values in one FP32 word.
        words = part.view(torch.int32)
        dst = self.routes.view(torch.int32).view_as(words)
        if first:
            dst.zero_()
        torch.where(ids.reshape(-1, 1) >= 0, words, dst, out=dst)
        return dst.view(part.dtype)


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


class _WaitBranch:
    def __init__(self, device: torch.device):
        from hyperflare_recipes.components.side_streams import side_stream

        self.stream_handle = int(side_stream(device, "tiered-moe-wait", high_priority=True).cuda_stream)


def _requires_tiling(config: TieredMoeConfig, tokens: int, top_k: int, *, variable_rate: bool) -> bool:
    max_rows = getattr(config, "max_decode_tokens", 8)
    # Demand-only variable-rate loads do not use the predictor's row scratch.
    if variable_rate and config.predictor_mode == "none":
        max_rows = max(max_rows, config.s_active_decode // max(1, top_k))
    return tokens * top_k > config.s_active_decode or tokens > max_rows


class PreparedDraftExperts:
    """Run one native W4A8 plan on compact, row-bounded waves of DSpark routes."""

    mask_draft_padding: ClassVar[bool] = True

    def __init__(
        self, source, experts: DraftLayer, ids, weights, output, *, session: PreparationSession,
        name: str, workspace=None, router_plan=None, reserve_sms: int = 0, prequant_mxfp8: bool = False, routing=None,
    ):
        if prequant_mxfp8 or ids.shape[1] != 3 or output.ndim != 2:
            raise ValueError("tiered draft expects BF16 input, three routes, and token output")
        rt = self.runtime = experts.runtime
        self._layer_handle = experts.layer
        self.experts_per_layer = experts.num_experts
        self.sizes = experts.plane_bytes()
        self.scales = [
            experts.a1_gscale, experts.w1_alphas, experts.a2_gscale, experts.w2_alphas,
            rt.vram_slot_byte_off, experts.w1_blockscale, experts.w2_blockscale,
        ]
        staged = experts.staged(rt.device_pool, rt.config.s_active_max)
        self.capacity = staged.num_experts
        self.rows = n = draft_wave_rows(source.shape[0], self.capacity, ids.shape[1])
        self.staged = PreparedRoutedExperts(
            source[:n], staged, ids[:n], weights[:n], output[:n],
            session=session, name=name, workspace=workspace, reserve_sms=reserve_sms, router_plan=None, routing=routing,
        )
        self.plan = self.staged.plan

    def functional(self, *, session: PreparationSession):
        self.staged.functional(session=session)
        return self

    def __call__(
        self, source, ids, weights, *, router_logits=None, selected_logits=None, image_mask=None, num_valid_tokens=None,
    ):
        rt = self.runtime
        row, experts = rt.config.num_layers, rt.config.num_experts
        source, ids, weights, pad = draft_inputs(
            source, ids, weights, num_valid_tokens,
            layer=self._layer_handle, experts=self.experts_per_layer, rows=self.rows,
        )
        outputs = []
        for start in range(0, source.shape[0], self.rows):
            wave = slice(start, start + self.rows)
            local_ids = torch.empty_like(ids[wave])
            local_weights = torch.empty_like(weights[wave])
            _op_demand_and_remap(
                rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                ids[wave], weights[wave], None, local_ids, local_weights,
                row, experts, self.capacity, -1, -1, rt.cache_dir, 0, 0, 0,
                rt.vram_slot_byte_off, rt.ram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes, rt.num_rates,
                decayed_admission=rt.config.decayed_admission,
                rate_slabs=rt.rate_slabs, latency_profile=rt.config.latency_profile,
            )
            # b12x captures the pool views in its plan. Keep the prior reader ahead of any overwrite.
            _op_wait_and_gather(
                rt.dir_meta, rt._state_reads, rt.device_pool, rt.active_count, rt._active_reads,
                [], self.scales, local_ids, outputs[-1] if outputs else source,
                row, experts, self.sizes[0] + self.sizes[1], *self.sizes, rt.cache_dir,
                rate_slabs=rt.rate_slabs,
            )
            _sync_eager_cuda_stream(source)
            outputs.append(self.staged(source[wave], local_ids, local_weights))
        result = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return result[:-pad] if pad else result


class PreparedTieredRoutedExperts:
    """Drop-in replacement for PreparedRoutedExperts backed by TieredMoeRuntime."""

    _is_tiered_routed_experts: ClassVar[bool] = True
    dense_l2 = None
    _use_direct_pool_w4a8_decode: bool = False
    accepts_draft_ctx: ClassVar[bool] = True
    _is_functional: bool = True

    @classmethod
    def from_offloaded_scales(
        cls,
        source: torch.Tensor,
        experts: OffloadedLayerScales | OffloadedTrellisLayer,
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
        spec_width: int | None = None,
        prequant_mxfp8: bool = False,
        weight_pack: str | None = None,
        local_ids: torch.Tensor | None = None,
        local_weights: torch.Tensor | None = None,
    ) -> PreparedTieredRoutedExperts:
        """Construct from ``OffloadedLayerScales`` via ``PreparedRoutedExperts.__new__``."""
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
        persistent_p8: bool = False,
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
        self._derived_scales = self._is_trellis_p8 and getattr(runtime.config, "derived_scales", False)
        self._has_size_classes = getattr(runtime, "has_size_classes", False)
        self.tracks_decode_demand = self._has_size_classes and (
            getattr(runtime, "demand_window", None) is not None
            or getattr(runtime, "rate_slabs", None) is not None
        )
        if self._has_size_classes:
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
        self.is_tiled_prefill = _requires_tiling(runtime.config, self.tokens, self.top_k, variable_rate=self._has_size_classes)
        self.s_active = runtime.config.s_active_prefill if self.is_tiled_prefill else runtime.config.s_active_decode
        single_pass = getattr(runtime.config, "single_pass_trellis_experts", False)
        self._wide_demand = (
            self._has_size_classes and self.is_tiled_prefill and single_pass and 16 < self.tokens <= 64
            and runtime.config.s_active_max >= 2
        )
        direct = self._has_size_classes and (not self.is_tiled_prefill or self._wide_demand)
        self.request_before_shared = (
            direct and getattr(runtime.config, "request_before_shared", False)
        )
        self.defer_shared_launch = self.request_before_shared and getattr(runtime.config, "defer_shared_launch", False)
        self._trellis_projection = None
        projection_rows = 64 if single_pass else 16
        if self._is_trellis_p8 and direct and self.tokens <= projection_rows and getattr(runtime.config, "fuse_trellis_experts", False):
            from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts

            self._trellis_projection = PreparedTrellisExperts(
                runtime.layer_scales[layer].p8_runtime, self.tokens, runtime.cache_dir,
                pool_bytes=runtime.trellis_pool_bytes,
            )
        self.wait_branch = (
            _WaitBranch(runtime.device)
            if direct and getattr(runtime.config, "concurrent_wait", False)
            else None
        )
        self.reduces_into_shared = False
        self._supports_defer_join = True

        # Snapshot immutable tensor lists for clean AOT compilation.
        lay = runtime.layer_scales[layer]
        if self._is_trellis_p8:
            assert isinstance(lay, OffloadedTrellisLayer)
            self._layer_scales_list: list[torch.Tensor] = []
            self._layer_p8 = lay.p8_runtime
            self._layer_w13_base_upload: torch.Tensor | None = lay.p8_runtime.w13_expert_base_upload
            self._layer_w2_base: torch.Tensor | None = lay.p8_runtime.w2_expert_base
            self._layer_scale_component_packed: torch.Tensor | None = lay.scale_component_packed
        else:
            self._layer_scales_list = [
                lay.a1_gscale, lay.w1_alphas, lay.a2_gscale, lay.w2_alphas,
            ]
            self._layer_p8 = None
            self._layer_w13_base_upload = None
            self._layer_w2_base = None
            self._layer_scale_component_packed = None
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
        w1_csf = None if self._is_trellis_p8 else getattr(lay, "w1_csf", None)
        w2_csf = None if self._is_trellis_p8 else getattr(lay, "w2_csf", None)
        self._csf_resident = bool(w1_csf is not None and w2_csf is not None)
        if (w1_csf is None) != (w2_csf is None):
            raise ValueError(f"layer {layer}: w1_csf and w2_csf must both be set or both None")
        layout_csf_resident = bool(getattr(runtime.layout, "csf_resident_scales", False))
        if not self._is_trellis_p8 and self._csf_resident != layout_csf_resident:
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
            not self._is_trellis_p8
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
            and not self._is_trellis_p8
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

        if persistent_p8:
            if not self._is_trellis_p8 or self._atoms_per_expert > 1:
                raise ValueError("persistent P8 requires unsplit TrellisMX experts")
            if self._trellis_projection is not None or getattr(runtime.config, "resident_first", False):
                raise ValueError("persistent P8 requires a single b12x route reduction")
            # The persistent layer declares the FC1/FC2 plan and owns its workspace.
            self.staged = self.plan = None
            self.functional(session=session)
        elif self._use_direct_pool_decode:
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
                a4_prefill=False if self._is_trellis_p8 else a4_prefill,
                a4_prefill_terms=None if self._is_trellis_p8 else a4_prefill_terms,
                reserve_sms=reserve_sms,
                exact_reserve_sms=exact_reserve_sms,
                prequant_mxfp8=False if self._is_trellis_p8 else prequant_mxfp8,
            )
            if not self._is_trellis_p8:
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

        self.stream = None

    @property
    def binding(self):
        return getattr(self.staged, "binding", None)

    def prepare_packed_suffix(self, *, session):
        if not self._is_trellis_p8 or self.tokens != 128 or self.staged is None:
            raise ValueError("packed suffixes require a 128-row P8 plan")
        self.stream = Stream(self.staged, self.tokens, session=session, macro=False)

    def prepare_macro(self, source, ids, weights, output, *, session, name):
        """Group multiple attention tiles into one P8 FC1/FC2 token permutation."""
        self.macro_staged = PreparedRoutedExperts(
            source, self.runtime.trellis_layer_experts[self.layer], ids, weights, output,
            session=session, name=name, workspace=self.preparation_arena,
        )
        self.macro_staged.functional(session=session)
        self.stream = Stream(self.macro_staged, source.shape[0], session=session, macro=True)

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
        _op_demand_and_remap(
            rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
            ids, weights, num_valid_tokens,
            local_ids, local_weights,
            self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
            self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
            decayed_admission=getattr(rt.config, "decayed_admission", False),
            latency_profile=getattr(rt.config, "latency_profile", False),
        )
        return local_ids, local_weights

    def mix_router(self, residual, ffn_comb, attention_comb, attention_pre, live, *, coefficient_stream=None):
        rt = self.runtime
        # Attention publishes this layer's history. The feed-forward mix reads
        # the destination's preceding nonempty visit. Both mixes of a forward
        # use the same stream, so its order separates that read from the write.
        estimate = residual.new_empty((self.tokens, rt.config.hidden_size))
        inputs = (residual, ffn_comb, attention_comb, attention_pre, live, rt.shadow_state, estimate, self.layer)
        if coefficient_stream is None:
            _op_router_mix(*inputs, rt.cache_dir)
        else:
            _op_fork_router_mix(*inputs, coefficient_stream, self.stream_handle, rt.cache_dir)
        return estimate

    def forecast_residents(self, residual, comb, pre, live, norm, *, coefficient_stream=None, anchors=()):
        """Score this layer's residents before attention. Readers of ``anchors`` are submitted after the forecast."""
        estimate = self.mix_router(residual, None, comb, pre, live, coefficient_stream=coefficient_stream)
        self.predict_router(estimate, live, estimate, kind=0, early_norm=norm)
        for anchor in anchors:
            order_barrier(anchor, [estimate, self.runtime.feat_scratch])
        return estimate

    def predict_router(self, source, live, ids, *, kind, early_norm=None):
        rt = self.runtime
        target = self.layer + kind
        _op_fork_direct_prefetch(
            rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
            source, live, ids, rt.router_weights[target], rt.router_biases[target], None, None,
            target, 0, 0, 0, 1, rt.config.router_score_code, rt.config.max_bg_inflight,
            self.stream_handle, rt.cache_dir, self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
            rt.vram_slot_byte_off, rt.ram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes, rt.num_rates,
            kind, rt.config.router_threshold, self.top_k, rate_slabs=rt.rate_slabs, early_norm=early_norm,
            latency_profile=getattr(rt.config, "latency_profile", False),
        )

    def _run_p8(self, source, ids, weights, unpack_args, prequant_values, prequant_scales, prepacked=None,
                *, groups=None, accumulator=None):
        rt = self.runtime
        gate_up = self._layer_w13_base_upload
        down = self._layer_w2_base
        assert gate_up is not None and down is not None

        fused = getattr(self, "_trellis_projection", None)
        if fused is not None and (prequant_values is not None or prequant_scales is not None):
            raise ValueError("fused TrellisMX experts require BF16 activations")

        def project(route_ids, route_weights, packed=None):
            if fused is not None and packed is None:
                return fused(source, route_ids, route_weights)
            if getattr(self, "_derived_scales", False):
                from . import derived
                route_ids = derived.expand(rt, self._layer_p8, route_ids)
            if packed is not None:
                out = packed.project(self._layer_p8, route_ids, route_weights)
            else:
                out = self.staged(
                    source, route_ids, route_weights, prequant_a_values=prequant_values,
                    prequant_a_scales=prequant_scales,
                )
            if getattr(self, "_derived_scales", False):
                derived.clear(self._layer_p8, out)
            return out

        def wait(target_gate_up, target_down, *stream, after=None):
            _op_wait_and_bind_p8(
                rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                rt.vram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes,
                target_gate_up, target_down, ids, rt.feat_scratch if after is None else after,
                self._layer_handle, rt.config.num_experts, rt.cache_dir,
                *unpack_args, *stream, rate_slabs=getattr(rt, "rate_slabs", None),
            )

        if not getattr(rt.config, "resident_first", False):
            wait(gate_up, down)
            _sync_eager_cuda_stream(source)
            return project(ids, weights, prepacked)

        if fused is not None and rt.config.single_pass_trellis_experts:
            from hyperflare_recipes.components.tiered_moe.arrival import prepare_arrivals

            # Capture the completion tickets before the directory can retire them.
            snapshot = prepare_arrivals(
                rt, self._layer_handle, ids, weights, resident=rt.vram_slot if groups is not None else None,
            )
            stream = self.wait_branch.stream_handle
            wait(gate_up, down, stream, after=snapshot[2])
            result = fused(source, ids, weights, arrivals=snapshot, groups=groups, accumulator=accumulator)
            _op_join_wait(rt.dir_meta, gate_up, down, result, stream)
            return result

        hits, hit_weights = torch.empty_like(ids), torch.empty_like(weights)
        misses, miss_weights = torch.empty_like(ids), torch.empty_like(weights)
        _op_split_p8(
            rt.dir_meta, rt.active_count, rt._active_reads, rt.vram_slot_needs_unpack,
            rt.vram_slot_byte_off, rt.expert_rate_all, rt.rate_bytes, gate_up, down,
            ids, weights, hits, hit_weights, misses, miss_weights, self._layer_handle, rt.cache_dir,
        )

        def project_ready():
            if fused is not None:
                return fused(source, hits, hit_weights, save=True)
            return project(hits, hit_weights)

        if self.wait_branch is None:
            first = project_ready()
            wait(gate_up, down)
        else:
            # Wait writes addresses for every active route, including resident hits.
            # Keep those writes separate from the running projection.
            next_gate_up, next_down = torch.zeros_like(gate_up), torch.zeros_like(down)
            stream = self.wait_branch.stream_handle
            wait(next_gate_up, next_down, stream)
            first = project_ready()
            _op_join_wait(rt.dir_meta, next_gate_up, next_down, first, stream)
            gate_up.copy_(next_gate_up)
            down.copy_(next_down)
        if fused is not None:
            return fused(source, misses, weights, resident_ids=hits, saved=first)
        return first + project(misses, miss_weights)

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
        elif self._use_direct_pool_w4a8_decode and (
            prequant_a_values is not None or prequant_a_scales is not None
        ):
            raise ValueError("direct-pool W4A8 decode does not accept prequantized activation inputs")
        rt = self.runtime
        E = rt.config.num_experts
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
        early_forecast: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        on_demand: Callable[[torch.Tensor], None] | None = None,
        defer_join: bool = False,
        has_draft_ctx: bool = False,
        decode: bool = False,
        prefill_acc: torch.Tensor | None = None,
        prepacked_p8: PrepackedP8 | None = None,
        borrowed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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
        if prepacked_p8 is not None and (not self._is_trellis_p8 or self.staged is not None):
            raise ValueError("prepacked P8 requires a persistent TrellisMX plan")
        if self._has_size_classes:
            var_args: tuple[Any, ...] = (
                rt.vram_slot_byte_off,
                rt.ram_slot_byte_off,
                rt.expert_rate_all,
                rt.rate_bytes,
                rt.num_rates,
            )
            demand_extra: tuple[Any, ...] = (*var_args, 2 if getattr(rt.config, "grouped_demand", False) else 1)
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
            var_args = ()
            demand_extra = ()
            p8_unpack_args = ()

        if self.is_tiled_prefill and self._wide_demand and self.stream is None:
            # Keep hits out of the transfer list. Join each pass before the
            # next demand can recycle any of its bypass or admitted slots.
            cap = min(rt.config.s_active_max, 2 * rt.prefill_wave_cap)
            groups = torch.empty(E + 1, dtype=torch.int32, device=ids.device)
            out = torch.zeros_like(source)
            for wave in range((min(E, ids.numel()) + cap - 1) // cap):
                local_ids = torch.empty_like(ids)
                local_weights = torch.empty_like(weights)
                _op_demand_and_remap(
                    rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                    ids, weights, num_valid_tokens, local_ids, local_weights,
                    self._layer_handle, E, cap, -1, -1, rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes, *demand_extra,
                    decayed_admission=rt.config.decayed_admission, rate_slabs=rt.rate_slabs,
                    groups=groups, wave=wave, reuse_bypass_slots=rt.config.reuse_bypass_slots,
                    latency_profile=rt.config.latency_profile,
                )
                if not wave and self.dense_l2 is not None:
                    self.dense_l2.experts(local_ids, rt.active_count, rt.wait_comp_slots, rt.gather_src_slots)
                if not wave and on_demand is not None:
                    on_demand(local_ids)
                out = self._run_p8(
                    source, local_ids, local_weights, p8_unpack_args, prequant_a_values, prequant_a_scales,
                    groups=groups, accumulator=out,
                )
            return (out, None) if defer_join else out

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
            if not use_direct_pool and self.staged is None and prepacked_p8 is None:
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
            do_pred = early_forecast is not None or (
                rt.config.predictor_mode in ("learned", "direct")
                and not skip_single_tok_pred
                and (not self._has_size_classes or self.tokens <= getattr(rt, "prediction_rows", 8))
                and self._has_tl_dma
            )
            slabs = getattr(rt, "rate_slabs", None)
            refill = getattr(rt, "refill", None) if self.tokens <= 16 and (slabs is None or decode) else None
            if self._has_size_classes or do_pred:
                admission = {"decayed_admission": True} if getattr(rt.config, "decayed_admission", False) else {}
                if decode and self.tracks_decode_demand and rt.demand_window is not None:
                    admission["demand_window"] = rt.demand_window
                if refill is not None:
                    admission["refill"] = refill
                if slabs is not None:
                    admission["rate_slabs"] = slabs
                    admission["reuse_bypass_slots"] = rt.config.reuse_bypass_slots
                if getattr(rt.config, "latency_profile", False):
                    admission["latency_profile"] = True
                snapshot = self.dense_l2.misses if self.dense_l2 is not None else None
                if snapshot is not None:
                    admission["l2_misses"] = snapshot
                _op_demand_and_remap(
                    rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                    ids, weights, num_valid_tokens,
                    local_ids, local_weights,
                    self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                    self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                    *demand_extra, **admission,
                )
                if self.dense_l2 is not None:
                    self.dense_l2.experts(local_ids, rt.active_count, rt.wait_comp_slots, rt.gather_src_slots)
                if on_demand is not None:
                    on_demand(local_ids)
            if not do_pred:
                if use_direct_pool:
                    _op_demand_and_wait(
                        rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                        ids, weights, num_valid_tokens,
                        local_ids, local_weights,
                        self._layer_handle, E, self.s_active, -1, -1, rt.cache_dir,
                        self._atoms_per_expert, self._atom_bytes, self._sfb_bytes,
                        decayed_admission=getattr(rt.config, "decayed_admission", False),
                    )
                    if self.dense_l2 is not None:
                        self.dense_l2.experts(local_ids, rt.active_count, rt.wait_comp_slots, rt.gather_src_slots)
                    if self._use_direct_pool_w4a8_decode:
                        _sync_eager_cuda_stream(source)
                    out = _run_direct_pool()
                elif self._is_trellis_p8:
                    out = self._run_p8(
                        source, local_ids, local_weights, p8_unpack_args, prequant_a_values, prequant_a_scales, prepacked_p8,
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
                    if self.dense_l2 is not None:
                        self.dense_l2.experts(local_ids, rt.active_count, rt.wait_comp_slots, rt.gather_src_slots)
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
                if refill is not None and slabs is None:
                    rt.idle_refill(self._layer_handle, self.tokens, out)
                return (out, None) if defer_join else out

            # 2. Fork concurrent CUDA-Graph branch so the lookahead predictor (l -> l+k_dma, l+k_nvme)
            #    overlaps with Layer l's wait + Routed Experts compute (and optional
            #    post-MoE projections/collectives when defer_join is enabled).
            if early_forecast is not None:
                # The forecast always masks padding, independent of the demand mask.
                pred_source, norm, live = early_forecast()
                self.predict_router(pred_source, live, local_ids, kind=1, early_norm=norm)
            elif rt.config.predictor_mode == "learned":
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
                    *var_args, rate_slabs=getattr(rt, "rate_slabs", None),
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
                out = self._run_p8(
                    source, local_ids, local_weights, overlapped_p8_unpack_args, prequant_a_values, prequant_a_scales, prepacked_p8,
                )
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
            if refill is not None and slabs is None:
                pending += (self._layer_handle, self.tokens)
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
            if self.dense_l2 is not None:
                self.dense_l2.experts(out, rt.prefill_cold_count)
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
            # Pass 0 computes resident experts while the first cold bank is in flight.
            assert self.staged is not None or prepacked_p8 is not None
            assert self._layer_w13_base_upload is not None and self._layer_w2_base is not None
            assert (
                rt.vram_slot_byte_off is not None
                and rt.ram_slot_byte_off is not None
                and rt.expert_rate_all is not None
                and rt.rate_bytes is not None
            )
            stream = self.stream
            if prepacked_p8 is None and ids.shape[0] != self.tokens and (
                stream is None or not (
                    (self.tokens == 128 and borrowed is None)
                    or (rt.config.prefill_tile == self.tokens and borrowed is not None)
                )
                or ids.shape[0] % self.tokens or ids.shape[0] % stream.rows or defer_join
            ):
                raise ValueError("stationary prefill requires complete P8 stripes and a valid workspace")
            wave_cap = rt.config.prefill_ring_slots // 2 if stream is not None else max(1, min(E, int(rt.prefill_wave_cap)))
            max_active = min(E, ids.numel())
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

            if self.dense_l2 is not None:
                self.dense_l2.experts(pass0_ids, rt.prefill_cold_count)

            if getattr(self, "_derived_scales", False):
                from . import derived
                pass0_ids = derived.expand(rt, self._layer_p8, pass0_ids)

            def run_p8(route_ids, route_weights):
                if prepacked_p8 is not None:
                    return prepacked_p8.project(self._layer_p8, route_ids, route_weights)
                return self.staged(
                    source, route_ids, route_weights, prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )

            if stream is not None:
                if prequant_a_values is not None or prequant_a_scales is not None:
                    raise ValueError("streaming P8 expects BF16 source rows")
                out, lanes, scratch = stream.allocate(source, borrowed)
                seen = torch.zeros_like(ids)
                collect(
                    source, ids, pass0_ids, pass0_weights, self._layer_w13_base_upload, self._layer_w2_base,
                    scratch, lanes, seen, stream.rows, stream.handle, rt.cache_dir,
                )
            else:
                out = run_p8(pass0_ids, pass0_weights)
                if prepacked_p8 is not None:
                    out = prepacked_p8.collect(out, pass0_ids, first=True)
            wave_dev_pool = rt.device_pool if self._atoms_per_expert > 1 else None
            wave_unpack_scratch = rt.trellis_unpack_scratch if self._atoms_per_expert > 1 else None
            wave_writeback = 1 if self._atoms_per_expert > 1 else 0
            for wave_idx in range(k_max):
                _op_trellis_tiled_wave_prepare(
                    rt.dir_meta,
                    rt._state_reads,
                    seen if stream is not None else out,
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
                _sync_eager_cuda_stream(source)
                ready_ids = wave_ids
                if getattr(self, "_derived_scales", False):
                    ready_ids = derived.expand(rt, self._layer_p8, wave_ids)
                if stream is not None:
                    collect(
                        source, ids, ready_ids, wave_weights, self._layer_w13_base_upload, self._layer_w2_base,
                        scratch, lanes, seen, stream.rows, stream.handle, rt.cache_dir,
                    )
                    continue
                part = run_p8(ready_ids, wave_weights)
                if prepacked_p8 is not None:
                    prepacked_p8.collect(part, ready_ids, first=False)
                else:
                    _op_add_bf16_if_active(out, part, rt.prefill_active_flag, rt.cache_dir)
            if stream is not None:
                assert self._layer_scale_component_packed is not None
                reduce_fc2(
                    lanes, ids, pass0_ids, seen, weights, num_valid_tokens,
                    self._layer_scale_component_packed, out, torch.empty_like(ids, dtype=torch.int8),
                    128 if self.tokens == 128 else min(ids.shape[0], 8192), rt.prefill_wave_cap, False, rt.cache_dir,
                )
            if getattr(self, "_derived_scales", False):
                derived.clear(self._layer_p8, out)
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
            if tile_start == 0 and self.dense_l2 is not None:
                self.dense_l2.experts(local_ids, rt.active_count, rt.wait_comp_slots, rt.gather_src_slots)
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
