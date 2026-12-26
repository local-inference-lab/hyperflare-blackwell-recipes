# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime pool ownership, startup tuning graph, predictor upload, and recipe attachment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.offload_placement import PlacementProfile
from hyperflare_recipes.components.tiered_moe.draft import DRAFT_SLOT_REFS, append_draft_directory
from hyperflare_recipes.components.tiered_moe.macro import Lease
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_embed_prefetch,
    _op_idle_refill,
    _op_join_predict,
    _op_set_tok_surv,
    _op_shadow_init_ctx,
    init_varrate,
    nvfp4_w1_rows,
)
from hyperflare_recipes.components.tiered_moe.prefetch import calibration_mode
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    DEFAULT_PREDICTOR_MODELS,
    DEFAULT_PREDICTOR_REPOSITORY,
    EMBED_RESHAPER_KEYS,
    ExpertSlabLayout,
    OffloadedLayerScales,
    OffloadedTrellisLayer,
    SHADOW_ATTN_DIM,
    SHADOW_CTX_KEYS,
    SHADOW_LAYER_KEYS,
    SHADOW_LAYER_QUANT_KEYS,
    SHADOW_SHARED_KEYS,
    SizeClassLayout,
    TieredExpertExtentPacker,
    TieredMoeConfig,
    TrellisSlabLayout,
    default_predictor_revision,
    quantize_rowwise_int8_packed,
    resolve_predictor_weights,
    trellis_min_dummy_pool_bytes,
    validate_offload_checkpoint,
)
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from hyperflare_recipes.components.trellis_prefill import EncoderWorkspace
from ignition.components import async_transfer
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor


# Cap persistent multi-atom TrellisMX unpack scratch to 16 concurrent slots (~141 MiB/GPU
# at 8.85 MiB/slab vs ~1.13 GiB at s_active_max=128); 192-CTA phase1+phase2 unpack the first
# min(K, 16) slabs at full GDDR7 bandwidth, and overflow handles any K > 16 tail.
TRELLIS_UNPACK_SCRATCH_SLOTS = 16


def _w4a8_layout_activation(layout: Any) -> str | None:
    outer_plan = getattr(layout, "template_outer_plan", None)
    outer_act = getattr(outer_plan, "activation", None)
    impl_plan = getattr(layout, "template_impl_plan", None)
    if outer_act is not None and getattr(outer_act, "nonlinearity", None) is not None:
        return str(outer_act.nonlinearity)
    if impl_plan is not None and getattr(impl_plan, "activation", None) is not None:
        return str(impl_plan.activation)
    return None


def direct_pool_w4a8_slab_compatible(
    layout: Any,
    *,
    hidden: int,
    inter: int,
    device: torch.device | str | None = None,
    csf_resident: bool = False,
) -> bool:
    """Return whether a single-slab W4A8 layout supports zero-copy SM120 tiny_decode direct-pool."""
    if csf_resident:
        return False
    if int(getattr(layout, "atoms_per_expert", 0)) != 0:
        return False
    if bool(getattr(layout, "n64_repack", False)):
        return False
    rep_spec = getattr(layout, "template_rep_spec", None)
    if (
        rep_spec is None
        or getattr(rep_spec, "quant_mode", None) != "w4a8_mx"
        or tuple(getattr(rep_spec, "field_names", ())) != ("w13_rp", "w2_rp", "w13_sfb", "w2_sfb")
    ):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(dev)
        if major < 12:
            return False
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    fp4_dt = getattr(torch, "float4_e2m1fn_x2", None)
    valid_w_dts = tuple(dt for dt in (torch.uint8, torch.int32, fp4_dt) if dt is not None)
    valid_s_dts = tuple(dt for dt in (torch.uint8, torch.int32, e8m0_dt) if dt is not None)
    if getattr(layout, "w1_dtype", None) not in valid_w_dts or getattr(layout, "w2_dtype", None) not in valid_w_dts:
        return False
    if getattr(layout, "w1s_dtype", None) not in valid_s_dts or getattr(layout, "w2s_dtype", None) not in valid_s_dts:
        return False
    activation = _w4a8_layout_activation(layout)
    if activation not in ("silu", "clamped_relu2"):
        return False
    is_gated = activation != "clamped_relu2"
    if is_gated and direct_pool_nvfp4_w13_layout(layout) != "w31":
        return False
    if hidden <= 0 or inter <= 0 or hidden % 256 != 0 or inter % 32 != 0:
        return False
    kt13 = hidden // 128
    inter_stride = (2 * inter) if is_gated else inter
    nt13 = -(-inter_stride // 256)
    kt2 = -(-inter // 128)
    nt2 = hidden // 256
    exp_w1 = nt13 * kt13 * 16384
    exp_w2 = nt2 * kt2 * 16384
    exp_w1s = nt13 * kt13 * 1024
    exp_w2s = nt2 * kt2 * 1024
    b_w1 = int(getattr(layout, "b_w1", 0))
    b_w2 = int(getattr(layout, "b_w2", 0))
    b_w1s = int(getattr(layout, "b_w1s", 0))
    b_w2s = int(getattr(layout, "b_w2s", 0))
    slab_bytes = int(getattr(layout, "slab_bytes", 0))
    if (b_w1, b_w2, b_w1s, b_w2s) != (exp_w1, exp_w2, exp_w1s, exp_w2s):
        return False
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = b_w1 + b_w2
    off_w2s = b_w1 + b_w2 + b_w1s
    if (
        slab_bytes <= 0
        or (slab_bytes % 256) != 0
        or (slab_bytes % 16) != 0
        or any((off % 16) != 0 for off in (off_w1, off_w2, off_w1s, off_w2s))
        or (b_w1 + b_w2 + b_w1s + b_w2s) > slab_bytes
    ):
        return False
    return True


def probe_direct_pool_w4a8_support(
    config: TieredMoeConfig,
    layout: ExpertSlabLayout,
    device: torch.device | str | None,
) -> tuple[bool, bool]:
    """Probe SM120+ direct-pool W4A8 tiny_decode support across decode token counts.

    Returns ``(any_decode_supported, all_decode_supported)`` after probing every
    ``m`` in ``range(1, min(max_decode_tokens, 16) + 1)``.
    ``any_decode_supported`` is True when the slab is compatible and at least one
    probed ``m <= 16`` passes, enabling direct-pool W4A8 for supported decode
    capacities even when ``max_decode_tokens > 16``.
    ``all_decode_supported`` is True only when ``1 <= max_decode_tokens <= 16``
    and every ``m`` in ``range(1, max_decode_tokens + 1)`` passes.
    """
    hidden = int(config.hidden_size)
    inter = int(config.intermediate_size)
    csf_resident = bool(getattr(layout, "csf_resident_scales", False))
    if not direct_pool_w4a8_slab_compatible(
        layout,
        hidden=hidden,
        inter=inter,
        device=device,
        csf_resident=csf_resident,
    ):
        return False, False
    if not hasattr(fused_moe, "w4a8_tiny_decode_direct_pool_supported"):
        return False, False
    activation = _w4a8_layout_activation(layout)
    if activation is None:
        return False, False
    outer_plan = getattr(layout, "template_outer_plan", None)
    outer_act = getattr(outer_plan, "activation", None)
    impl_plan = getattr(layout, "template_impl_plan", None)
    relu2_clamp = (
        getattr(outer_act, "relu2_clamp_scale", None)
        if outer_act is not None
        else getattr(impl_plan, "relu2_clamp_scale", None)
    )
    swiglu_limit = getattr(impl_plan, "swiglu_limit", None)
    if swiglu_limit is None and outer_act is not None:
        swiglu_limit = getattr(outer_act, "swiglu_limit", None)
    weight_pack = (
        "canonical_presplit"
        if getattr(layout, "weight_pack", "standard") == "canonical_presplit"
        else "standard"
    )
    max_decode = int(config.max_decode_tokens)
    if max_decode < 1:
        return False, False
    probe_limit = min(max_decode, 16)
    supported_ms = [
        bool(
            fused_moe.w4a8_tiny_decode_direct_pool_supported(
                k=hidden,
                inter=inter,
                m=m,
                top_k=int(config.top_k),
                num_experts=int(config.num_experts),
                activation=activation,
                weight_pack=weight_pack,
                swiglu_limit=swiglu_limit,
                relu2_clamp_scale=relu2_clamp,
            )
        )
        for m in range(1, probe_limit + 1)
    ]
    any_ok = any(supported_ms)
    all_ok = max_decode <= 16 and all(supported_ms)
    return any_ok, all_ok


def direct_pool_nvfp4_w13_layout(layout: ExpertSlabLayout) -> str:
    """Return effective FC1 gate/up layout for direct-pool kernels ('w13' when slabs were normalized in place)."""
    impl_plan = getattr(layout, "template_impl_plan", None)
    w13_layout = str(getattr(impl_plan, "w13_layout", "w13"))
    if getattr(layout, "template_w13_normalized", False) and w13_layout == "w31":
        return "w13"
    return w13_layout


def direct_pool_nvfp4_probe_kwargs(
    impl_plan: Any,
    *,
    csf_resident: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``(prefill_kwargs, decode_kwargs)`` for b12x direct-pool NVFP4 support probes."""
    swiglu_limit = getattr(impl_plan, "swiglu_limit", None)
    swiglu_clamp_after_silu = bool(getattr(impl_plan, "swiglu_clamp_after_silu", False))
    swiglu_alpha = getattr(impl_plan, "swiglu_alpha", None)
    swiglu_beta = getattr(impl_plan, "swiglu_beta", None)
    base_kwargs: dict[str, Any] = {"csf_inline_scales": True} if csf_resident else {}
    if swiglu_alpha is not None:
        base_kwargs["swiglu_alpha"] = swiglu_alpha
    if swiglu_beta is not None:
        base_kwargs["swiglu_beta"] = swiglu_beta
    prefill_kwargs = dict(base_kwargs)
    decode_kwargs = dict(base_kwargs)
    if swiglu_limit is not None:
        decode_kwargs["swiglu_limit"] = swiglu_limit
    if swiglu_clamp_after_silu:
        decode_kwargs["swiglu_clamp_after_silu"] = swiglu_clamp_after_silu
    return prefill_kwargs, decode_kwargs


def direct_pool_nvfp4_slab_compatible(
    layout: ExpertSlabLayout,
    *,
    hidden: int,
    inter: int,
    device: torch.device,
    csf_resident: bool,
) -> bool:
    """Return True when ``layout`` satisfies the SM120+ direct-pool NVFP4 slab contract."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if getattr(layout, "atoms_per_expert", 0) > 0:
        return False
    if getattr(layout, "template_rep_spec", None) is not None:
        return False
    if csf_resident and int(getattr(layout, "csf_destination", 0)) != 0:
        return False
    impl_plan = getattr(layout, "template_impl_plan", None)
    quant_modes = getattr(impl_plan, "quant_modes", ())
    activation = str(getattr(impl_plan, "activation", "silu"))
    w1_rows = nvfp4_w1_rows(activation, inter)
    if w1_rows is None:
        return False
    b_w1 = int(layout.b_w1)
    b_w2 = int(layout.b_w2)
    b_w1s = int(layout.b_w1s)
    b_w2s = int(layout.b_w2s)
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = 0 if csf_resident else b_w1 + b_w2
    off_w2s = 0 if csf_resident else b_w1 + b_w2 + b_w1s
    scales_ok = (
        (b_w1s == 0 and b_w2s == 0)
        if csf_resident
        else (
            b_w1s == w1_rows * (hidden // 16)
            and b_w2s == hidden * (inter // 16)
        )
    )
    return bool(
        "nvfp4" in quant_modes
        and getattr(layout, "w1_dtype", None) == torch.uint8
        and getattr(layout, "w2_dtype", None) == torch.uint8
        and b_w1 == w1_rows * (hidden // 2)
        and b_w2 == hidden * (inter // 2)
        and scales_ok
        and int(layout.slab_bytes) % 256 == 0
        and all(off % 16 == 0 for off in (off_w1, off_w2, off_w1s, off_w2s))
    )


def supports_direct_pool_nvfp4(
    config: TieredMoeConfig,
    layout: ExpertSlabLayout,
    device: torch.device,
) -> bool:
    """Return True when layout and b12x support SM120+ direct-pool NVFP4 (gates both prefill and decode; each layer also probes its own geometry)."""
    hidden = int(config.hidden_size)
    inter = int(config.intermediate_size)
    csf_resident = bool(getattr(layout, "csf_resident_scales", False))
    if not direct_pool_nvfp4_slab_compatible(
        layout, hidden=hidden, inter=inter, device=device, csf_resident=csf_resident
    ):
        return False
    impl_plan = getattr(layout, "template_impl_plan", None)
    activation = str(getattr(impl_plan, "activation", "silu"))
    w13_layout = direct_pool_nvfp4_w13_layout(layout)
    prefill_kwargs, decode_kwargs = direct_pool_nvfp4_probe_kwargs(
        impl_plan, csf_resident=csf_resident
    )
    if fused_moe.nvfp4_prefill_direct_pool_supported(
        k=hidden,
        inter=inter,
        m=16,
        top_k=config.top_k,
        activation=activation,
        w13_layout=w13_layout,
        source_tile_m=64,
        **prefill_kwargs,
    ):
        return True
    return bool(
        fused_moe.nvfp4_decode_tc_direct_pool_supported(
            k=hidden,
            inter=inter,
            m=1,
            top_k=config.top_k,
            activation=activation,
            w13_layout=w13_layout,
            **decode_kwargs,
        )
    )


def _create_dedicated_stream(device: torch.device) -> tuple[int, Any]:
    """Create a high-priority non-blocking CUDA stream outside PyTorch's round-robin pool."""
    from cuda.bindings import driver as cuda

    with torch.cuda.device(device):
        pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
        if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
            status, handle = cuda.cuStreamCreateWithPriority(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest,
            )
        else:
            status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cannot create tiered MoE prefetch stream: {status}")
    return int(handle), handle


def _iter_layer_children(weights: Any, *, include_mtp: bool = False) -> Any:
    """Yield child modules/tensors inside ``weights.layers`` or ``weights.blocks`` (and optional ``weights.mtp``)."""
    layer_containers = getattr(weights, "layers", None) or getattr(weights, "blocks", ())
    for layer in layer_containers:
        children = (
            layer.values() if isinstance(layer, Mapping)
            else (vars(layer).values() if hasattr(layer, "__dict__") else ())
        )
        # An early return from from_weights closes this generator. Delegating
        # to a dict iterator makes Dynamo trace a close method it does not have.
        for child in children:
            yield child
    if include_mtp:
        mtp = getattr(weights, "mtp", None)
        if mtp is not None:
            children = (
                mtp.values() if isinstance(mtp, Mapping)
                else (vars(mtp).values() if hasattr(mtp, "__dict__") else ())
            )
            for child in children:
                yield child


class TieredMoeRuntime:
    """Owns Helios AsyncTransfer pools, 3-tier GPU directory, predictors, and optional staging."""

    def __init__(
        self,
        config: TieredMoeConfig,
        packer: TieredExpertExtentPacker,
        *,
        router_weights: tuple[torch.Tensor, ...],
        router_biases: tuple[torch.Tensor | None, ...] | None = None,
        device: torch.device,
        kernel_cache: Path,
        core_storage: Any,
        placement: PlacementProfile | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.cache_dir = str(Path(kernel_cache).resolve())
        dir_path, self.seg_paths, self.layout = packer.finalize()
        if dir_path is None:
            raise RuntimeError("TieredMoeRuntime requires a finalized directory.bin artifact")
        self.is_trellis_p8 = isinstance(self.layout, TrellisSlabLayout)
        if self.is_trellis_p8:
            try:
                from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_p8_external_experts
                from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend
            except ImportError as exc:
                raise RuntimeError(
                    "TrellisMX P8 tiered MoE offload requires FlashInfer with "
                    "prepare_trellismx_p8_external_experts (local-inference-lab/flashinfer#228)."
                ) from exc
        self.directory_layers = config.num_layers + int(bool(packer.draft_layers))
        if packer.draft_layers:
            dir_path, self.seg_paths, self.layout = append_draft_directory(
                dir_path, self.seg_paths, self.layout, tuple(d.segment for d in packer.draft_layers),
                config.num_layers, config.num_experts,
            )
            for draft in packer.draft_layers:
                draft.bind_runtime(self)
        self.dir_path = dir_path
        self.seg_names: tuple[str, ...] = packer.segment_names
        self.has_size_classes = isinstance(self.layout, SizeClassLayout)
        if config.single_prefill_bank and not self.has_size_classes:
            raise ValueError("single-bank prefill requires a size-class expert pool")
        if config.cross_layer_slabs and (not self.has_size_classes or self.layout.atoms_per_expert > 1):
            raise ValueError("cross-layer slabs require single-extent size classes")
        if placement is not None:
            if not self.has_size_classes or (config.world_size != 1 and not config.cross_layer_slabs):
                raise ValueError("--offload-placement-profile requires TP1 size classes or TP2 cross-layer slabs")
            placement.check_rates(self.layout.rate_bytes, [row.tolist() for row in packer.expert_rates_cpu],
                                  world_size=config.world_size)
        self.layer_scales: tuple[OffloadedLayerScales | OffloadedTrellisLayer, ...] = (
            tuple(packer.trellis_layers) if self.is_trellis_p8 else tuple(packer.layer_scales)
        )
        for scales in self.layer_scales:
            scales.bind_runtime(self)
        self.router_weights = tuple(w.contiguous() for w in router_weights)
        pred_hidden = (
            int(self.router_weights[0].shape[1])
            if (self.router_weights and self.router_weights[0].ndim == 2)
            else int(config.hidden_size)
        )
        self.pred_hidden = pred_hidden
        use_int8_router = (
            config.predictor_mode in ("learned", "direct")
            and pred_hidden >= 64
            and (pred_hidden % 32) == 0
            and all(w.ndim == 2 and w.dtype == torch.bfloat16 for w in self.router_weights)
        )
        if use_int8_router:
            self.pred_router_weights = tuple(
                persistent_copy(quantize_rowwise_int8_packed(w)) for w in self.router_weights
            )
            for t in self.pred_router_weights:
                record_numeric_tensor(t)
        else:
            self.pred_router_weights = self.router_weights
        self.router_biases = (
            tuple(b.contiguous() if b is not None else None for b in router_biases)
            if router_biases is not None
            else (None,) * config.num_layers
        )
        if config.predictor_mode == "router" and (
            not self.has_size_classes or any(b is None for b in self.router_biases)
        ):
            raise ValueError("router prediction requires size classes and a correction bias for each gate")
        self.mod = init_tiered_kernel(Path(self.cache_dir))
        if config.latency_profile:
            # Specialize admission in the planner, request and refill kernels.
            # Both modules must be ready before the first capture.
            init_tiered_kernel(Path(self.cache_dir), latency_profile=True)

        L, E = config.num_layers, config.num_experts
        total_experts = self.directory_layers * E
        self.atoms_per_expert = int(getattr(self.layout, "atoms_per_expert", 0))
        self.atom_bytes = int(getattr(self.layout, "atom_bytes", 0))
        self.sfb_bytes = int(getattr(self.layout, "sfb_aligned_bytes", 0))
        self.i_atom = int(getattr(self.layout, "i_atom", 0))
        self.n64_repack = int(bool(getattr(self.layout, "n64_repack", False)))
        self.canonical_presplit = int(getattr(self.layout, "weight_pack", "standard") == "canonical_presplit")
        self.control_bytes = (
            async_transfer.HEADER_BYTES
            + config.ring_capacity * async_transfer.COMMAND_BYTES
            + config.completion_slots * 8
        )
        self.prefill_wave_cap = config.prefill_wave_cap
        self.lease = None
        self.encoder_workspace = None
        if config.prefill_tile:
            if (
                not self.is_trellis_p8 or self.atoms_per_expert > 1 or config.world_size != 1
                or (E, config.top_k, config.hidden_size, config.intermediate_size) != (384, 6, 5120, 2304)
                or self.prefill_wave_cap < 32 or config.prefill_ring_slots not in (24, 32) or core_storage is None
            ):
                raise ValueError("streaming prefill requires single-extent TP1 P8 with six routes and at least 64 slots")
            # Shared slots can contain encoder experts at any offset, including the decoder prefix.
            if not config.cross_layer_slabs:
                bypass_bytes = config.s_active_max * self.layout.max_slab_bytes if packer.draft_layers else 0
                self.lease = Lease.allocate(core_storage, config.macro_tokens, bypass_bytes=bypass_bytes)
            else:
                self.encoder_workspace = EncoderWorkspace(config.macro_tokens, self.device)

        # 1. Runtime-sized DEVICE_POOL (back only prep capacity during capture so oversized models export on 1 GPU).
        # Cap the virtual reservation to at most 192 GiB (and 1/4 of the rank's core VMM window)
        # so multi-hundred-GiB TP1 expert pools leave headroom for ContinuationPool dynamic regions.
        if config.prefill_workspace and (
            core_storage is None or not self.is_trellis_p8 or packer.draft_layers or self.atoms_per_expert not in (0, 1)
        ):
            raise ValueError("the prefill workspace requires an exported single-extent TrellisMX target")
        if self.has_size_classes:
            assert isinstance(self.layout, SizeClassLayout)
            self.slab_bytes = 0
            self.direct_pool_nvfp4 = False
            self.direct_pool_w4a8_decode = False
            self.all_decode_direct_pool_w4a8 = False
            unit_bytes = 2 << 20  # 2 MiB VMM unit granularity for exact variable-rate packing
            max_units = self.layout.pool_bytes // unit_bytes
            prep_bytes = min(
                self.layout.total_model_bytes,
                max(config.s_active_max, 64) * self.layout.max_slab_bytes,
            )
            min_dummy_bytes = (
                trellis_min_dummy_pool_bytes(E, config.hidden_size, config.intermediate_size) if self.is_trellis_p8 else 0
            )
            prep_units = min(
                max_units,
                max((min_dummy_bytes + unit_bytes - 1) // unit_bytes, (prep_bytes + unit_bytes - 1) // unit_bytes),
            )
            if self.lease is not None:
                prep_units = max(prep_units, (self.lease.end + unit_bytes - 1) // unit_bytes)
            if config.prefill_workspace:
                from .prefill_workspace import pool_bounds

                prep_units, max_units = pool_bounds(config, self.layout, unit_bytes, prep_units, max_units)
            pool_shape = (prep_units, unit_bytes)
            pool_units = prep_units
            pool_maximum = max_units
        else:
            assert isinstance(self.layout, ExpertSlabLayout)
            slab_bytes = self.layout.slab_bytes
            self.slab_bytes = int(slab_bytes)
            self.direct_pool_nvfp4 = supports_direct_pool_nvfp4(config, self.layout, self.device)
            self.direct_pool_w4a8_decode, self.all_decode_direct_pool_w4a8 = (
                probe_direct_pool_w4a8_support(config, self.layout, self.device)
            )
            prep_slots = min(total_experts, max(config.s_active_max, 64))
            pool_shape = (prep_slots, slab_bytes)
            pool_units = prep_slots
            pool_maximum = total_experts
            unit_bytes = slab_bytes

        if core_storage is not None:
            vmm_cap_bytes = min(192 << 30, core_storage.RESERVATION_BYTES // 4)
            pool_maximum = min(pool_maximum, max(pool_units, vmm_cap_bytes // unit_bytes))
            self.device_pool = core_storage.device_allocate(
                "tiered_moe_device_pool",
                shape=pool_shape,
                dtype=torch.uint8,
                group="DEVICE_POOL",
                maximum=pool_maximum,
                units=pool_units,
                minimum=pool_units,
            )
            self.control_region = core_storage.host_allocate(
                "tiered_moe_control",
                shape=(self.control_bytes,),
                dtype=torch.uint8,
            )
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = False  # Owned by core_storage.host_regions.
        else:
            from ignition.preparation.storage_views import MappedHostAllocation

            self.device_pool = persistent_zeros(pool_shape, dtype=torch.uint8, device=self.device)
            self.control_region = MappedHostAllocation((self.control_bytes,), torch.uint8, self.device)
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = True

        if packer.draft_layers:
            # Non-live W4A8 tuning can read staging before the first demand fills its planes.
            prefix = (config.s_active_max // 2) * self.layout.max_slab_bytes
            self.device_pool.view(-1)[:prefix].zero_()

        # 2. Persistent completion slots, slot-ownership tracker, directory metadata, and startup status buffer.
        self.num_rates = len(self.layout.rate_bytes) if self.has_size_classes else 1
        dir_meta_len = 16 + 4 * L * (1 + self.num_rates) if self.has_size_classes else (16 + 4 * L)
        if packer.draft_layers:
            dir_meta_len += 4 * (1 + self.num_rates) + DRAFT_SLOT_REFS
        self.device_completions = persistent_zeros((config.completion_slots,), dtype=torch.int64, device=self.device)
        self.comp_slot_expected = persistent_zeros((config.completion_slots,), dtype=torch.int64, device=self.device)
        self.dir_meta = persistent_zeros((dir_meta_len,), dtype=torch.int64, device=self.device)
        self.trellis_pool_bytes: torch.Tensor | None = None
        if self.is_trellis_p8 and config.fuse_trellis_experts:
            # Warmup uses the preparation mapping. The startup graph publishes
            # the size mapped by Helios before any expert offsets are consumed.
            self.trellis_pool_bytes = persistent_copy(
                torch.tensor([self.device_pool.nbytes], dtype=torch.int64, device=self.device)
            )
            record_numeric_tensor(self.trellis_pool_bytes)
        self.init_status = persistent_zeros((1,), dtype=torch.int32, device=self.device)

        # 3. Persistent 3-tier directory state (~10 MiB total across L * E experts and max_slots).
        self.max_vram_slots = total_experts
        self.max_ram_slots = total_experts
        self.vram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_is_bypass = persistent_zeros((total_experts,), dtype=torch.int32, device=self.device)
        self.inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.ram_inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.refill = None
        if config.idle_refill:
            if not self.has_size_classes:
                raise ValueError("idle refill requires size classes")
            # Shared slabs track eight outstanding refills. Per-layer pools keep passing copies here.
            tail = 4 if config.cross_layer_slabs else 4 * total_experts
            self.refill = persistent_zeros((2 + 2 * 1024 + tail,), dtype=torch.int64, device=self.device)
            record_numeric_tensor(self.refill)
        self.rate_slabs = None
        if config.cross_layer_slabs:
            # Padded rate boundaries, slot IDs, owners, generations, passing copies and victim keys.
            # Per layer and size: two int32 bounds and four owner/generation records.
            # One int32 ticket per layer tracks outstanding early transfers.
            saved = 0
            if config.saved_victims:
                saved = self.directory_layers * 8 * 9 + (self.directory_layers + 1) // 2
            words = 5 + 7 * total_experts + 8 * 8 * 2 + saved
            self.rate_slabs = persistent_zeros((words,), dtype=torch.int64, device=self.device)
            record_numeric_tensor(self.rate_slabs)
        history = config.decayed_eviction or config.idle_refill or config.cross_layer_slabs
        admit_shape = (8, total_experts) if history else (total_experts,)
        self.admit_score = persistent_zeros(admit_shape, dtype=torch.int32, device=self.device)
        self.demand_window = None
        if config.window_eviction:
            self.demand_window = persistent_zeros((L, 1 + 2 * E), dtype=torch.int64, device=self.device)
            record_numeric_tensor(self.demand_window)

        self.vram_owner = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_last_use = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_pin_step = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_slot_comp = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_slot_cookie = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)

        self.ram_owner = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_last_use = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)
        self.ram_slot_comp = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot_cookie = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)

        self.vram_slot_n_cmds = persistent_zeros((self.max_vram_slots,), dtype=torch.uint8, device=self.device)
        self.ram_slot_n_cmds = persistent_zeros((self.max_ram_slots,), dtype=torch.uint8, device=self.device)
        self.inflight_n_cmds = persistent_zeros((total_experts,), dtype=torch.uint8, device=self.device)
        self.ram_inflight_n_cmds = persistent_zeros((total_experts,), dtype=torch.uint8, device=self.device)
        self.ram_slot_format = persistent_zeros((self.max_ram_slots,), dtype=torch.uint8, device=self.device)
        self.vram_slot_needs_unpack = persistent_zeros((self.max_vram_slots,), dtype=torch.uint8, device=self.device)

        if self.has_size_classes:
            assert isinstance(self.layout, SizeClassLayout)
            rates = list(packer.expert_rates_cpu)
            if packer.draft_layers:
                rates.append(torch.full((E,), self.layout.rate_bytes.index(self.layout.max_slab_bytes), dtype=torch.int32))
            self.expert_rate_all: torch.Tensor | None = persistent_copy(
                torch.cat(rates).to(device=self.device, dtype=torch.int32).contiguous()
            )
            self.rate_bytes: torch.Tensor | None = persistent_copy(
                torch.tensor(self.layout.rate_bytes, dtype=torch.int64, device=self.device)
            )
            self.vram_slot_byte_off: torch.Tensor | None = persistent_zeros(
                (self.max_vram_slots,), dtype=torch.int64, device=self.device,
            )
            self.ram_slot_byte_off: torch.Tensor | None = persistent_zeros(
                (self.max_ram_slots,), dtype=torch.int64, device=self.device,
            )
            for t in (self.expert_rate_all, self.rate_bytes, self.vram_slot_byte_off, self.ram_slot_byte_off):
                record_numeric_tensor(t)
            if self.atoms_per_expert > 1:
                unpack_slots = min(config.s_active_max, TRELLIS_UNPACK_SCRATCH_SLOTS)
                self.trellis_unpack_scratch: torch.Tensor | None = persistent_empty(
                    (unpack_slots, self.layout.max_slab_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
                record_numeric_tensor(self.trellis_unpack_scratch)
            else:
                self.trellis_unpack_scratch = None
        else:
            self.expert_rate_all = None
            self.rate_bytes = None
            self.vram_slot_byte_off = None
            self.ram_slot_byte_off = None
            self.trellis_unpack_scratch = None

        self.state_tensors: list[torch.Tensor] = [
            self.control_tensor, self.device_completions, self.dir_meta,
            self.vram_slot, self.ram_slot,
            self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
            self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
            self.admit_score,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
            self.vram_slot_n_cmds, self.ram_slot_n_cmds, self.inflight_n_cmds, self.ram_inflight_n_cmds,
            self.ram_slot_format, self.vram_slot_needs_unpack,
            self.comp_slot_expected,
        ]
        self._state_reads: list[torch.Tensor] = [
            t for i, t in enumerate(self.state_tensors) if i != 2
        ]
        for t in self.state_tensors[1:]:
            record_numeric_tensor(t)

        # Validate and load optional knapsack priorities and ShadowRecurDepthAttn / Embed-Reshaper weights
        # before allocating GPU buffers so missing or malformed checkpoints fail fast.
        self.k_dma = config.k_dma
        self.k_nvme = config.k_nvme
        raw_ckpt: dict[str, torch.Tensor] | None = None
        self.residency_plan: torch.Tensor | None = None
        schema_info = {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
        if config.predictor_weights_path is not None:
            weights_path = Path(config.predictor_weights_path)
            if not weights_path.exists():
                raise FileNotFoundError(f"offload predictor weights not found: {weights_path}")
            raw_ckpt = load_file(str(weights_path))
            if "knapsack.fixed_residency" in raw_ckpt:
                from hyperflare_recipes.components.trellis_residency import prepare_residency

                if config.cross_layer_slabs:
                    raise ValueError("cross-layer slabs require mutable residency")
                if placement is not None:
                    raise ValueError("--offload-placement-profile conflicts with knapsack.fixed_residency")
                if packer.draft_layers:
                    raise ValueError("tiered draft experts require mutable TrellisMX residency")
                if not self.has_size_classes or config.world_size != 1 or self.atoms_per_expert > 1:
                    raise ValueError("fixed residency requires a standalone TP1 size-class pool")
                plan = prepare_residency(raw_ckpt, packer.expert_rates_cpu, self.layout.rate_bytes)
                self.residency_plan = persistent_copy(plan.to(device=self.device))
                record_numeric_tensor(self.residency_plan)
            schema_info = validate_offload_checkpoint(
                raw_ckpt,
                num_layers=L,
                num_experts=E,
                hidden_size=pred_hidden,
                require_shadow_recur=(config.predictor_mode == "learned"),
            )

        # 4. Small per-step scratch buffers for active list, wait cookies, prefill waves, and predictors.
        S_max = config.s_active_max
        self.active_count = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.active_expert_ids = persistent_copy(torch.full((S_max,), -1, dtype=torch.int32, device=self.device))
        self.gather_src_slots = persistent_zeros((S_max,), dtype=torch.int32, device=self.device)
        self.wait_comp_slots = persistent_copy(torch.full((S_max,), -1, dtype=torch.int32, device=self.device))
        self.wait_cookies = persistent_zeros((S_max,), dtype=torch.int64, device=self.device)
        # The second row marks H2D groups with separate gate/up and down completions.
        split = self.is_trellis_p8 and config.cross_layer_slabs and config.single_pass_trellis_experts
        self.wait_n_cmds = persistent_zeros((2, S_max) if split else (S_max,), dtype=torch.uint8, device=self.device)
        self.active_tensors: list[torch.Tensor] = [
            self.active_count, self.active_expert_ids, self.gather_src_slots,
            self.wait_comp_slots, self.wait_cookies, self.wait_n_cmds,
        ]
        self._active_reads: list[torch.Tensor] = self.active_tensors[1:]

        # Size-class pools use two banks of wave_cap entries, even for fully cold prompts.
        wave_buf_len = 2 * (self.prefill_wave_cap if self.has_size_classes else min(E, config.s_active_max))
        self.prefill_expert_tile_base = persistent_zeros((E + 1,), dtype=torch.int32, device=self.device)
        self.prefill_slot_map = persistent_copy(torch.full((E,), -1, dtype=torch.int32, device=self.device))
        self.prefill_active_flag = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.prefill_cold_experts = persistent_zeros((E,), dtype=torch.int32, device=self.device)
        self.prefill_cold_count = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        # Bank zero can carry an ordered prefix into the next layer.
        # Retain the exact 16-expert handoff for tensor-parallel shards.
        read_ahead = (
            self.has_size_classes and config.prefill_workspace and self.prefill_wave_cap in (48, 64)
            and 0 < config.decoder_start < config.num_layers
        )
        # Dynamo can trace one stage with a symbolic layer number. The GPU
        # decides whether the next layer belongs to the same graph. Keep
        # the encoder boundary outside the mutable handoff words.
        slots = [-1] * wave_buf_len
        if read_ahead:
            lead = 32 if config.world_size == 1 else 16
            slots.extend([-1] * (lead + 2) + [config.decoder_start])
        self.prefill_wave_slots = persistent_copy(torch.tensor(slots, dtype=torch.int32, device=self.device))
        self.prefill_wave_comp = persistent_copy(torch.full((wave_buf_len,), -1, dtype=torch.int32, device=self.device))
        self.prefill_wave_cookies = persistent_zeros((wave_buf_len,), dtype=torch.int64, device=self.device)
        self.prefill_wave_rslots = persistent_copy(torch.full((wave_buf_len,), -1, dtype=torch.int32, device=self.device))
        self.prefill_wave_n_cmds = persistent_zeros((wave_buf_len,), dtype=torch.uint8, device=self.device)
        self.prefill_wave_tensors: tuple[torch.Tensor, ...] = (
            self.prefill_expert_tile_base,
            self.prefill_slot_map,
            self.prefill_active_flag,
            self.prefill_cold_experts,
            self.prefill_cold_count,
            self.prefill_wave_slots,
            self.prefill_wave_comp,
            self.prefill_wave_cookies,
            self.prefill_wave_rslots,
            self.prefill_wave_n_cmds,
        )

        router = config.predictor_mode == "router"
        self.prediction_rows = rows = config.prediction_rows if self.has_size_classes else 8
        if config.predictor_mode == "learned":
            d_model = schema_info["d_model"]
            d_feat = max(d_model, schema_info["max_embed_r"], 8)
            self.feat_scratch = persistent_zeros((2, rows, d_feat), dtype=torch.bfloat16, device=self.device)
            # Both horizons keep all logits. The eight-row tiles share temporary projections
            # and use one extra word for the live row count in the second tile.
            words = 2 * rows * E + 4 * 8 * d_model + 2 * 8 * 512 + int(rows > 8)
            self.logits_scratch = persistent_zeros(
                (words,), dtype=torch.float32, device=self.device,
            )
            self.shadow_state = persistent_zeros((rows, d_model), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros(
                (rows // 8 * (L + 1), 2, 8, SHADOW_ATTN_DIM), dtype=torch.float32, device=self.device,
            )
        elif router or config.predictor_mode == "direct":
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            # A private arrival counter selects combined scoring and issue.
            # The latency profile uses the separate score launch.
            combine = router and config.early_router and not config.latency_profile
            words = (rows + 1 if router else 16) * E + int(combine)
            self.logits_scratch = persistent_zeros((words,), dtype=torch.float32, device=self.device)
            # Router mode has no learned state. Each layer owns a mean 4x4 attention mix and four pre weights.
            state_shape = (L, 20) if config.early_router else (1,)
            self.shadow_state = persistent_zeros(state_shape, dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        else:
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_state = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        self.pred_num_valid = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.step_tok_surv = persistent_zeros((rows,), dtype=torch.float32, device=self.device)
        self.pred_scratch: list[torch.Tensor] = [
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid, self.step_tok_surv,
        ]
        self._pred_reads: list[torch.Tensor] = self.pred_scratch[1:]
        for t in (*self.active_tensors, *self.prefill_wave_tensors, *self.pred_scratch):
            record_numeric_tensor(t)

        # 5. Bind zero-copy external-pool P8 experts (TrellisMX) OR optional contiguous S_max staging buffer.
        self.trellis_layer_experts: tuple[fused_moe.PreparedExperts, ...] = ()
        self.stg_w1: torch.Tensor | None = None
        self.stg_w2: torch.Tensor | None = None
        self.stg_w1s: torch.Tensor | None = None
        self.stg_w2s: torch.Tensor | None = None
        self.stg_a1g: torch.Tensor | None = None
        self.stg_w1a: torch.Tensor | None = None
        self.stg_a2g: torch.Tensor | None = None
        self.stg_w2a: torch.Tensor | None = None
        self.stg_rep_workspace: torch.Tensor | None = None
        self.stg_csf_exp_w1s: torch.Tensor | None = None
        self.stg_csf_exp_w2s: torch.Tensor | None = None
        self.stg_csf_active_ids: torch.Tensor | None = None
        self.staging_tensors: list[torch.Tensor] = []
        self.staged_experts_weights: fused_moe.PreparedExperts | None = None
        if self.is_trellis_p8:
            backend = in_tree_p8_backend()
            attached_layers: list[fused_moe.PreparedExperts] = []
            for lay in self.layer_scales:
                assert isinstance(lay, OffloadedTrellisLayer)
                p8_rt = lay.p8_runtime
                p8_rt.bind_external_stream_pool(self.device_pool)
                attached = prepare_trellismx_p8_external_experts(
                    p8_rt,
                    lay.sidecar_metadata,
                    top_k=lay.top_k,
                    global_intermediate_size=lay.global_intermediate_size,
                    backend=backend,
                )
                attached_layers.append(attached)
            self.trellis_layer_experts = tuple(attached_layers)
            # Release the packer's temporary placeholder pool now that every layer references device_pool.
            if torch.cuda.is_available():
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
        elif not self.has_size_classes and not self.direct_pool_nvfp4 and not self.direct_pool_w4a8_decode:
            self.ensure_staging()

        # 6. Upload validated knapsack weights, priority order, and ShadowRecurDepthAttn / Embed-Reshaper tensors.
        self.use_int8_pred: bool = False
        self.shadow_shared_weights: list[torch.Tensor] = []
        self.shadow_ctx_weights: list[torch.Tensor | None] = []
        self.has_ctx_predictor: bool = False
        self.ctx_mode: int = 0
        self.has_ctx_h0_null: bool = False
        self.layer_pred_weights: dict[int, list[torch.Tensor | None]] = {}
        self.layer_pred_meta: dict[int, tuple[float, float, float, float, float, float, int]] = {}
        self.layer_inv_h_scale: dict[int, float] = {}
        self.embed_pred_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.embed_pred_ctx_weights: dict[int, torch.Tensor | None] = {}
        self.embed_pred_meta: dict[int, tuple[float, float, float, int, int, float]] = {}
        layer_w_cpu = torch.full((L,), 1.0 / L, dtype=torch.float32)
        prio_cpu = torch.arange(E, dtype=torch.int32).unsqueeze(0).expand(L, E).contiguous()

        if raw_ckpt is not None:
            if "knapsack.layer_weights" in raw_ckpt:
                layer_w_cpu = raw_ckpt["knapsack.layer_weights"].float().contiguous()
            if "knapsack.priority_order" in raw_ckpt:
                prio_cpu = raw_ckpt["knapsack.priority_order"].to(torch.int32).contiguous()
            if "predictor.k_dma" in raw_ckpt:
                self.k_dma = max(1, int(raw_ckpt["predictor.k_dma"].reshape(-1)[0].item()))
            if "predictor.k_nvme" in raw_ckpt:
                self.k_nvme = max(1, int(raw_ckpt["predictor.k_nvme"].reshape(-1)[0].item()))

            if config.predictor_mode == "learned":
                if config.cross_layer_slabs and self.k_dma != 1:
                    raise ValueError("cross-layer slabs require a one-layer DMA horizon")
                d_model = schema_info["d_model"]
                e_dim = schema_info["e_dim"]
                r_ins_ok = all(
                    int(raw_ckpt[f"L{layer_i}.lora_a"].shape[0]) >= 64
                    and (int(raw_ckpt[f"L{layer_i}.lora_a"].shape[0]) % 16) == 0
                    for layer_i in range(L - 1)
                )
                use_int8_pred = (
                    config.hidden_size >= 64
                    and (config.hidden_size % 16) == 0
                    and d_model >= 64
                    and (d_model % 16) == 0
                    and e_dim >= 64
                    and (e_dim % 16) == 0
                    and r_ins_ok
                )
                self.use_int8_pred = use_int8_pred
                for sk in SHADOW_SHARED_KEYS:
                    raw_t = raw_ckpt[sk].to(device=self.device, dtype=torch.bfloat16).contiguous()
                    if use_int8_pred and raw_t.ndim == 2:
                        t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                    else:
                        t = persistent_copy(raw_t)
                    record_numeric_tensor(t)
                    self.shadow_shared_weights.append(t)
                for layer_i in range(L - 1):
                    items: list[torch.Tensor | None] = []
                    for k in SHADOW_LAYER_KEYS:
                        full_k = f"L{layer_i}.{k}"
                        if full_k in raw_ckpt:
                            raw_t = raw_ckpt[full_k].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            if use_int8_pred and k in SHADOW_LAYER_QUANT_KEYS and raw_t.ndim == 2:
                                t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                            else:
                                t = persistent_copy(raw_t)
                            record_numeric_tensor(t)
                            items.append(t)
                        else:
                            items.append(None)
                    self.layer_pred_weights[layer_i] = items
                    meta_k = f"L{layer_i}.meta"
                    if meta_k in raw_ckpt:
                        m = raw_ckpt[meta_k].float().tolist()
                        use_cal = calibration_mode(m[2], config.prefetch_policy)
                        self.layer_pred_meta[layer_i] = (
                            float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), use_cal,
                        )
                        if len(m) >= 7:
                            self.layer_inv_h_scale[layer_i] = float(m[6])
                    else:
                        self.layer_pred_meta[layer_i] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
                    if config.cross_layer_slabs and self.layer_pred_meta[layer_i][-1] != 2:
                        raise ValueError(f"cross-layer slabs require calibrated prediction at layer {layer_i}")
                if "ctx.norm_w" in raw_ckpt:
                    self.has_ctx_predictor = True
                    ctx_items: list[torch.Tensor | None] = []
                    for ck in (*SHADOW_CTX_KEYS, "ctx.h0_gate", "ctx.h0_null"):
                        if ck in raw_ckpt:
                            tc = persistent_copy(raw_ckpt[ck].to(device=self.device, dtype=torch.bfloat16).contiguous())
                            record_numeric_tensor(tc)
                            ctx_items.append(tc)
                        else:
                            ctx_items.append(None)
                    self.shadow_ctx_weights = ctx_items
                    self.has_ctx_h0_null = ctx_items[6] is not None
                    if "ctx.meta" in raw_ckpt:
                        self.ctx_mode = int(round(float(raw_ckpt["ctx.meta"].float().reshape(-1)[0].item())))
                    else:
                        self.ctx_mode = 0
                # Only the recurrent head follows a demand that pins all live readers.
                for el in range(min(L, 4)):
                    if not config.cross_layer_slabs and f"embed_L{el}.fc1_w" in raw_ckpt:
                        ed_list = []
                        for k in EMBED_RESHAPER_KEYS:
                            t = persistent_copy(
                                raw_ckpt[f"embed_L{el}.{k}"].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            )
                            record_numeric_tensor(t)
                            ed_list.append(t)
                        self.embed_pred_weights[el] = tuple(ed_list)
                        ctx_wk = f"embed_L{el}.fc1_ctx_w"
                        if ctx_wk in raw_ckpt:
                            tcw = persistent_copy(
                                raw_ckpt[ctx_wk].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            )
                            record_numeric_tensor(tcw)
                            self.embed_pred_ctx_weights[el] = tcw
                        else:
                            self.embed_pred_ctx_weights[el] = None
                        em_k = f"embed_L{el}.meta"
                        if em_k in raw_ckpt:
                            em = raw_ckpt[em_k].float().tolist()
                            top_k_m = int(round(em[3])) if len(em) >= 4 else 0
                            gamma_ctx = float(em[4]) if len(em) >= 5 else 0.0
                            self.embed_pred_meta[el] = (
                                float(em[0]), float(em[1]), float(em[2]),
                                calibration_mode(em[1], config.prefetch_policy), top_k_m, gamma_ctx,
                            )
                        else:
                            self.embed_pred_meta[el] = (1.0, 0.0, 0.0, 0, 0, 0.0)

        if placement is not None:
            layer_w_cpu = torch.tensor(placement.layer_weights, dtype=torch.float32)
            prio_cpu = torch.tensor(placement.priority_order, dtype=torch.int32)
        if packer.draft_layers:
            if layer_w_cpu.shape != (L,) or prio_cpu.shape != (L, E):
                raise ValueError("tiered draft requires target-only placement tables")
            prio_cpu = torch.cat((prio_cpu, torch.arange(E, dtype=torch.int32).view(1, E)))
        self.layer_weights = persistent_copy(layer_w_cpu.to(device=self.device))
        self.priority_order = persistent_copy(prio_cpu.to(device=self.device))
        self.pinned_draft_ids: torch.Tensor | None = None
        record_numeric_tensor(self.layer_weights)
        record_numeric_tensor(self.priority_order)

        # Dedicated high-priority CUDA stream outside PyTorch's pool for concurrent predictor overlap.
        # Named `stream_handle` so Ignition's AOT ForwardCache rebinds it across runs.
        if config.predictor_mode != "none":
            self.stream_handle, self._prefetch_stream_raw = _create_dedicated_stream(self.device)
        else:
            self.stream_handle, self._prefetch_stream_raw = 0, None
        if config.prefill_workspace:
            from .prefill_workspace import PrefillWorkspace

            core_storage.register_capture_workspace(PrefillWorkspace(self))
        self._init_graph: Any = None
        self._closed = False

    def ensure_staging(self, *, min_slots: int | None = None) -> fused_moe.PreparedExperts:
        """Lazily allocate the shared contiguous S_max staging buffer for staged fallback paths."""
        if self.staged_experts_weights is not None:
            if (
                min_slots is not None
                and self.stg_w1 is not None
                and int(self.stg_w1.shape[0]) < int(min_slots)
            ):
                raise RuntimeError(
                    f"TieredMoeRuntime staging buffer was initialized with {int(self.stg_w1.shape[0])} slots, "
                    f"smaller than required min_slots={int(min_slots)}"
                )
            return self.staged_experts_weights

        use_prefill_only_staging = bool(
            getattr(self, "all_decode_direct_pool_w4a8", False)
            and self.config.max_decode_tokens <= 16
            and (min_slots is None or int(min_slots) <= self.config.s_active_prefill)
        )
        base_s_max = self.config.s_active_prefill if use_prefill_only_staging else self.config.s_active_max
        S_max = max(base_s_max, int(min_slots)) if min_slots is not None else base_s_max
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)

        def _alloc_staging(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
            # Back float8_e8m0fnu and float8_e4m3fn staging scale buffers with uint8 storage for
            # Inductor custom-op mutation compatibility (wait_and_gather and _op_expand_csf_scales)
            # while exposing the typed view to b12x.
            if dtype == torch.float8_e4m3fn or (e8m0_dtype is not None and dtype == e8m0_dtype):
                raw = persistent_empty(shape, dtype=torch.uint8, device=self.device)
                return raw.view(dtype), raw
            tensor = persistent_empty(shape, dtype=dtype, device=self.device)
            return tensor, tensor

        self.stg_w1, stg_w1_mut = _alloc_staging((S_max, *self.layout.w1_shape), self.layout.w1_dtype)
        self.stg_w2, stg_w2_mut = _alloc_staging((S_max, *self.layout.w2_shape), self.layout.w2_dtype)
        self.stg_w1s, stg_w1s_mut = _alloc_staging((S_max, *self.layout.w1s_shape), self.layout.w1s_dtype)
        self.stg_w2s, stg_w2s_mut = _alloc_staging((S_max, *self.layout.w2s_shape), self.layout.w2s_dtype)
        self.stg_a1g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w1a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_a2g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w2a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.staging_tensors = [
            stg_w1_mut, stg_w2_mut, stg_w1s_mut, stg_w2s_mut,
            self.stg_a1g, self.stg_w1a, self.stg_a2g, self.stg_w2a,
        ]
        for t in self.staging_tensors:
            record_numeric_tensor(t)
        if getattr(self.layout, "csf_resident_scales", False):
            self.stg_csf_exp_w1s = persistent_empty(
                (self.config.num_experts, *self.layout.w1s_shape),
                dtype=torch.uint8,
                device=self.device,
            )
            self.stg_csf_exp_w2s = persistent_empty(
                (self.config.num_experts, *self.layout.w2s_shape),
                dtype=torch.uint8,
                device=self.device,
            )
            self.stg_csf_active_ids = persistent_copy(
                torch.full((S_max,), -1, dtype=torch.int32, device=self.device)
            )
            record_numeric_tensor(self.stg_csf_exp_w1s)
            record_numeric_tensor(self.stg_csf_exp_w2s)
            record_numeric_tensor(self.stg_csf_active_ids)

        impl_updates: dict[str, Any] = {"num_experts": S_max}
        if getattr(self.layout, "csf_resident_scales", False) and hasattr(
            self.layout.template_impl_plan, "csf_inline_scales"
        ):
            impl_updates["csf_inline_scales"] = False
        stg_impl_plan = replace(self.layout.template_impl_plan, **impl_updates)
        outer_updates: dict[str, Any] = {
            "geometry": replace(self.layout.template_outer_plan.geometry, num_experts=S_max),
            "_impl": stg_impl_plan,
        }
        if getattr(self.layout, "csf_resident_scales", False) and hasattr(
            self.layout.template_outer_plan, "scale_compression"
        ):
            outer_updates["scale_compression"] = None
        stg_outer_plan = replace(self.layout.template_outer_plan, **outer_updates)
        stg_rep = None
        self.stg_rep_workspace = None
        if self.layout.template_rep_spec is not None:
            spec = self.layout.template_rep_spec
            rep_kwargs: dict[str, Any] = {
                spec.field_names[0]: self.stg_w1,
                spec.field_names[1]: self.stg_w2,
                spec.field_names[2]: self.stg_w1s,
                spec.field_names[3]: self.stg_w2s,
                "num_experts": S_max,
                **spec.scalar_meta,
            }
            if spec.has_global_scales:
                rep_kwargs["w13_global_scale"] = self.stg_w1a
                rep_kwargs["w2_global_scale"] = self.stg_w2a
            if spec.workspace_spec is not None:
                ws_shape, ws_dtype = spec.workspace_spec
                self.stg_rep_workspace = persistent_zeros(ws_shape, dtype=ws_dtype, device=self.device)
                record_numeric_tensor(self.stg_rep_workspace)
                rep_kwargs["workspace"] = self.stg_rep_workspace
            stg_rep = spec.rep_cls(
                quant_mode=spec.quant_mode,
                layout=spec.layout,
                value=spec.val_cls(**rep_kwargs),
            )
        stg_impl = self.layout.template_impl_type(
            plan=stg_impl_plan,
            a1_gscale=self.stg_a1g, w1_fp4=self.stg_w1, w1_blockscale=self.stg_w1s, w1_alphas=self.stg_w1a,
            a2_gscale=self.stg_a2g, w2_fp4=self.stg_w2, w2_blockscale=self.stg_w2s, w2_alphas=self.stg_w2a,
            representation=stg_rep,
            **({"a4_prefill_scales": True} if getattr(self.layout, "template_a4_prefill_scales", False) else {}),
            **({"w13_normalized": True} if getattr(self.layout, "template_w13_normalized", False) else {}),
        )
        self.staged_experts_weights = fused_moe.PreparedExperts(plan=stg_outer_plan, _impl=stg_impl)
        return self.staged_experts_weights

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        """Register Helios AsyncTransfer and TuningGraph buffers in the execution buffer map."""
        buffers["tiered_moe_device_pool"] = self.device_pool
        buffers["tiered_moe_control"] = self.control_tensor
        buffers["tiered_moe_device_completions"] = self.device_completions
        buffers["tiered_moe_dir_meta"] = self.dir_meta
        buffers["tiered_moe_init_status"] = self.init_status

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Exclude runtime-initialized staging and scratch buffers from the exported core snapshot."""
        tensors: list[torch.Tensor] = []
        if self.rate_slabs is not None:
            tensors.append(self.rate_slabs)
        if self.refill is not None:
            tensors.append(self.refill)
        if self.demand_window is not None:
            tensors.append(self.demand_window)
        if self.lease is not None:
            tensors.append(self.lease.shadow)
        if self.encoder_workspace is not None:
            tensors.extend(self.encoder_workspace.buffers)
        if self.has_size_classes:
            assert self.vram_slot_byte_off is not None and self.ram_slot_byte_off is not None
            tensors.extend((self.vram_slot_byte_off, self.ram_slot_byte_off))
            if self.trellis_unpack_scratch is not None:
                tensors.append(self.trellis_unpack_scratch)
            for lay in self.layer_scales:
                p8_rt = getattr(lay, "p8_runtime", None)
                if p8_rt is not None:
                    tensors.extend((p8_rt.w13_expert_base_upload, p8_rt.w2_expert_base))
        elif self.stg_w1 is not None:
            assert self.stg_w2 is not None and self.stg_w1s is not None and self.stg_w2s is not None
            tensors.extend((self.stg_w1, self.stg_w2, self.stg_w1s, self.stg_w2s))
            if self.stg_rep_workspace is not None:
                tensors.append(self.stg_rep_workspace)
            if self.stg_csf_exp_w1s is not None:
                tensors.append(self.stg_csf_exp_w1s)
            if self.stg_csf_exp_w2s is not None:
                tensors.append(self.stg_csf_exp_w2s)
            if self.stg_csf_active_ids is not None:
                tensors.append(self.stg_csf_active_ids)
        for tensor in self.prefill_wave_tensors:
            # Reset both banks and any mutable handoff at startup. The
            # appended encoder boundary must survive the core snapshot.
            if tensor is self.prefill_wave_slots and tensor.numel() > self.prefill_wave_comp.numel():
                tensor = tensor[:-1]
            tensors.append(tensor)
        tensors.extend((
            self.wait_n_cmds,
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid, self.step_tok_surv,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
            self.vram_slot_n_cmds, self.ram_slot_n_cmds, self.inflight_n_cmds, self.ram_inflight_n_cmds,
            self.ram_slot_format, self.vram_slot_needs_unpack,
        ))
        return tuple((t.data_ptr(), t.numel() * t.element_size()) for t in tensors)

    def async_transfer_channel(self) -> AsyncTransferChannel:
        """Build the Helios Execution.async_transfers manifest entry."""
        max_ram = self.config.max_host_pool_bytes
        if self.config.cross_layer_slabs and max_ram and max_ram < self.layout.pool_bytes:
            raise ValueError("cross-layer slabs require a host pool covering every expert extent")
        if max_ram == 0:
            if self.has_size_classes:
                assert isinstance(self.layout, SizeClassLayout)
                max_ram = self.layout.pool_bytes if self.config.cross_layer_slabs else self.layout.total_model_bytes
            else:
                assert isinstance(self.layout, ExpertSlabLayout)
                max_ram = self.config.num_layers * self.config.num_experts * self.layout.slab_bytes
        extra: dict[str, Any] = {}
        if self.seg_names:
            extra["extent_segment_names"] = self.seg_names
        return AsyncTransferChannel(
            name=self.config.channel_name,
            device_pool="tiered_moe_device_pool",
            control_buffer="tiered_moe_control",
            control_offset=0,
            control_bytes=self.control_bytes,
            device_completions_buffer="tiered_moe_device_completions",
            device_completions_offset=0,
            completion_slots=self.config.completion_slots,
            ring_capacity=self.config.ring_capacity,
            max_host_pool_bytes=max_ram,
            alignment=ALIGN_4K,
            extent_directory=str(self.dir_path),
            extent_segments=tuple(str(p) for p in self.seg_paths),
            **extra,
        )

    def pin_draft_experts(self, ids: tuple[int, ...] | None) -> None:
        """Keep DSpark row IDs in the startup graph across device-pool resizes."""
        if ids is None:
            return
        if (self.config.world_size != 1 or self.rate_slabs is None or self.config.num_experts != 384
                or self.directory_layers != self.config.num_layers + 1):
            raise ValueError("pinned DSpark requires TP1 shared slabs with a 384-expert draft row")
        if (len(ids) != 200 or any(type(e) is not int or not 0 <= e < 384 for e in ids)
                or tuple(sorted(set(ids))) != ids
                or tuple(sum(e // 128 == layer for e in ids) for layer in range(3)) != (100, 64, 36)):
            raise ValueError("expected sorted, unique DSpark IDs with 100, 64 and 36 per layer")
        self.pinned_draft_ids = persistent_copy(torch.tensor(ids, dtype=torch.int32, device=self.device))
        record_numeric_tensor(self.pinned_draft_ids)

    def build_startup_tuning_graph(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: tuple[str, ...],
    ) -> tuple[dict[str, TuningGraph], dict[str, tuple[TunedBinding, ...]]]:
        """Capture tiered_moe_init into a startup TuningGraph executed after Helios maps pools."""
        L, E = self.directory_layers, self.config.num_experts
        min_bypass = max(self.config.s_active_max, self.config.top_k * 8)
        if self.lease is not None:
            min_bypass = (min_bypass, self.config.decoder_start, self.lease.end)
        atoms_per_expert = self.atoms_per_expert
        atom_bytes = self.atom_bytes
        sfb_bytes = self.sfb_bytes
        i_atom = self.i_atom
        n64_repack = self.n64_repack
        canonical_presplit = self.canonical_presplit
        workspace_end = 0
        if self.config.prefill_workspace:
            from .prefill_workspace import END as workspace_end

        def _launch():
            if self.config.early_router:
                self.shadow_state.zero_()
            if self.demand_window is not None:
                self.demand_window.zero_()
            if self.refill is not None:
                self.refill.zero_()
            if self.has_size_classes:
                assert self.expert_rate_all is not None and self.rate_bytes is not None
                assert self.vram_slot_byte_off is not None and self.ram_slot_byte_off is not None
                init_varrate(
                    self.mod, self.state_tensors, self.layer_weights, self.priority_order,
                    self.expert_rate_all, self.rate_bytes, self.vram_slot_byte_off, self.ram_slot_byte_off,
                    self.init_status, L, E, self.num_rates, self.max_vram_slots, self.max_ram_slots,
                    min_bypass, self.config.s_active_max, self.device_pool, self.trellis_unpack_scratch,
                    atoms_per_expert, self.config.hidden_size,
                    pool_bytes_out=self.trellis_pool_bytes, residency_plan=self.residency_plan,
                    rate_slabs=self.rate_slabs, pinned_draft_ids=self.pinned_draft_ids,
                    workspace_end=workspace_end,
                )
                if atoms_per_expert > 1 and getattr(self.config, "single_pass_trellis_experts", False):
                    # Raw multi-atom loads require unpacking after DMA. Polling the completion
                    # alone is sufficient only with a fully canonical backing tier.
                    self.mod.tiered_moe_check_backing(
                        self.dir_meta, self.vram_slot, self.ram_slot,
                        self.vram_slot_needs_unpack, self.ram_slot_format, self.init_status,
                    )
            else:
                assert isinstance(self.layout, ExpertSlabLayout)
                self.mod.tiered_moe_init(
                    self.control_tensor, self.device_completions, self.dir_meta,
                    self.layer_weights, self.priority_order,
                    self.vram_slot, self.ram_slot,
                    self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
                    self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
                    self.admit_score,
                    self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
                    self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
                    self.init_status,
                    L, E, self.layout.slab_bytes, self.max_vram_slots, self.max_ram_slots,
                    min_bypass, self.config.s_active_max,
                    self.vram_slot_n_cmds, self.ram_slot_n_cmds,
                    self.inflight_n_cmds, self.ram_inflight_n_cmds,
                    self.ram_slot_format, self.vram_slot_needs_unpack,
                    self.device_pool, self.stg_w1, self.stg_w2,
                    atoms_per_expert, atom_bytes, sfb_bytes,
                    self.layout.b_w1, self.layout.b_w2,
                    self.config.hidden_size, i_atom, n64_repack,
                    self.comp_slot_expected, canonical_presplit,
                )

        with torch.cuda.stream(stream):
            _launch()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
            _launch()
        stream.synchronize()
        if core_storage is not None:
            record_export_graph(graph, core_storage)
        self._init_graph = graph
        tuner = TuningGraph(
            graph=graph,
            outputs=("tiered_moe_dir_meta",),
            status_buffer="tiered_moe_init_status",
        )
        binding = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
        bindings = {name: (binding,) for name in serving_graph_names}
        return {"tiered_moe_init": tuner}, bindings

    @classmethod
    def from_weights(cls, weights: Any) -> TieredMoeRuntime | None:
        """Recover the bound runtime from any offloaded layer container held inside ``weights``."""
        offloaded_types = (OffloadedLayerScales, OffloadedTrellisLayer)
        layer_containers = getattr(weights, "layers", None) or getattr(weights, "blocks", ())
        for layer in layer_containers:
            if isinstance(layer, offloaded_types) and layer.runtime is not None:
                return layer.runtime
        for child in _iter_layer_children(weights, include_mtp=True):
            if isinstance(child, offloaded_types) and child.runtime is not None:
                return child.runtime
            experts = getattr(child, "experts", None)
            if isinstance(experts, offloaded_types) and experts.runtime is not None:
                return experts.runtime
        return None

    @property
    def uses_draft_ctx(self) -> bool:
        """True when loaded predictor weights consume speculative draft context."""
        if self.config.predictor_mode != "learned":
            return False
        if self.has_ctx_predictor:
            return True
        if any(w is not None for w in self.embed_pred_ctx_weights.values()):
            return True
        return any(len(m) >= 6 and m[5] != 0.0 for m in self.embed_pred_meta.values())

    @property
    def supports_early_embed_prefetch(self) -> bool:
        """True when loaded v2 predictor weights support propose()-stage early ``embed_prefetch``."""
        return bool(
            self.uses_draft_ctx
            and self.embed_pred_weights
            and any(el < self.k_dma or el < self.k_nvme for el in self.embed_pred_weights)
        )

    def step_shadow_params(self, has_draft_ctx: bool) -> tuple[int, int, int, int]:
        """Return ``(kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx)`` for this step."""
        if not self.has_ctx_predictor:
            return (0, 0, 0, 0)
        if has_draft_ctx:
            return (
                1,
                0,
                1 if self.ctx_mode == 1 else 0,
                1 if self.ctx_mode == 2 else 0,
            )
        return (
            1,
            1,
            1 if (self.ctx_mode == 1 and self.has_ctx_h0_null) else 0,
            0,
        )

    def prepare_step_context(
        self,
        embedding: torch.Tensor,
        num_valid_tokens: torch.Tensor | None,
        *,
        draft_ctx: torch.Tensor | None = None,
        draft_surv: torch.Tensor | None = None,
        spec_width: int | None = None,
        skip_embed_prefetch: bool = False,
    ) -> None:
        """Initialize optional Slot-0 draft context, per-token survival weights, and run ``embed_prefetch``."""
        if self.config.predictor_mode != "learned":
            return
        if embedding.shape[0] > getattr(self, "prediction_rows", 8):
            # A demand-only step must not reuse the last draft's confidence.
            if embedding.shape[0] <= self.config.max_decode_tokens:
                _op_set_tok_surv(
                    self.dir_meta,
                    self.feat_scratch,
                    self._pred_reads,
                    None,
                    None,
                    self.cache_dir,
                )
            return
        _op_set_tok_surv(
            self.dir_meta,
            self.feat_scratch,
            self._pred_reads,
            draft_surv.float().contiguous() if draft_surv is not None else None,
            num_valid_tokens,
            self.cache_dir,
        )
        if self.has_ctx_predictor and (draft_ctx is not None or (self.ctx_mode == 1 and self.has_ctx_h0_null)):
            _op_shadow_init_ctx(
                self.dir_meta,
                self._state_reads,
                self.feat_scratch,
                self._pred_reads,
                draft_ctx,
                num_valid_tokens,
                self.shadow_ctx_weights,
                self.shadow_shared_weights[10],
                self.shadow_shared_weights[12],
                self.ctx_mode,
                int(embedding.shape[0]),
                self.cache_dir,
            )
        if not skip_embed_prefetch:
            self.embed_prefetch(
                embedding,
                num_valid_tokens,
                draft_ctx=draft_ctx,
                spec_width=spec_width,
            )

    def prefetch_early_from_tokens(
        self,
        token_ids: torch.Tensor,
        embedding_weight: torch.Tensor,
        *,
        draft_ctx: torch.Tensor,
        draft_surv: torch.Tensor | None = None,
        spec_width: int,
    ) -> bool:
        """Look up candidate token embeddings and launch early-layer ``embed_prefetch``."""
        if not self.supports_early_embed_prefetch:
            return False
        flat_ids = token_ids.reshape(-1)
        if flat_ids.shape[0] > getattr(self, "prediction_rows", 8):
            return False
        if (
            draft_ctx.ndim != 2
            or draft_ctx.shape[0] < flat_ids.shape[0]
            or draft_ctx.shape[1] != embedding_weight.shape[1]
        ):
            return False
        safe_ids = flat_ids.long().clamp(0, embedding_weight.shape[0] - 1)
        emb = torch.nn.functional.embedding(safe_ids, embedding_weight)
        if not emb.is_contiguous():
            emb = emb.contiguous()
        ctx = draft_ctx if draft_ctx.is_contiguous() else draft_ctx.contiguous()
        _op_set_tok_surv(
            self.dir_meta,
            self.feat_scratch,
            self._pred_reads,
            draft_surv.float().contiguous() if draft_surv is not None else None,
            None,
            self.cache_dir,
        )
        self.embed_prefetch(
            emb,
            None,
            draft_ctx=ctx,
            spec_width=spec_width,
        )
        return True

    def embed_prefetch(
        self,
        embedding: torch.Tensor,
        num_valid_tokens: torch.Tensor | None,
        *,
        draft_ctx: torch.Tensor | None = None,
        spec_width: int | None = None,
    ) -> None:
        """Pre-warm Layers 0..3 from token embeddings right after the embedding lookup."""
        if self.config.predictor_mode != "learned" or not self.embed_pred_weights:
            return
        if embedding.shape[0] > getattr(self, "prediction_rows", 8) and (
            self.has_size_classes or embedding.shape[0] > self.config.max_decode_tokens
        ):
            return  # Decode / low-concurrency speculative path only.
        if (
            embedding.shape[0] == 1
            and (
                getattr(self, "direct_pool_nvfp4", False)
                or getattr(self, "direct_pool_w4a8_decode", False)
            )
            and getattr(self, "slab_bytes", 0) < (8 << 20)
        ):
            return  # Single-token small-slab direct-pool decode skips per-token lookahead overhead.
        width = min(int(embedding.shape[0]), 8) if spec_width is None else spec_width
        dma_hi = 36 if self.config.num_experts >= 512 else 14
        nvme_hi = 32 if self.config.num_experts >= 512 else 16
        m_dma = max(8, min(dma_hi, int(round(self.config.top_k * (0.85 + 0.30 * max(width - 1, 0))))))
        m_nvme = max(10, min(nvme_hi, int(round(self.config.top_k * (1.00 + 0.30 * max(width - 1, 0))))))
        atoms_per_expert = int(getattr(self, "atoms_per_expert", 0))
        atom_bytes = int(getattr(self, "atom_bytes", 0))
        sfb_bytes = int(getattr(self, "sfb_bytes", 0))
        embed_ctx_weights = getattr(self, "embed_pred_ctx_weights", {})
        var_args = (
            (
                self.vram_slot_byte_off,
                self.ram_slot_byte_off,
                self.expert_rate_all,
                self.rate_bytes,
                self.num_rates,
            )
            if getattr(self, "has_size_classes", False)
            else ()
        )
        for el in sorted(self.embed_pred_weights):
            m_dma_el = m_dma if el < self.k_dma else 0
            m_nvme_el = m_nvme if el < self.k_nvme else 0
            if m_dma_el == 0 and m_nvme_el == 0:
                continue
            fc1_w, fc1_b, fc2_w, fc2_b = self.embed_pred_weights[el]
            meta = self.embed_pred_meta.get(el, (1.0, 0.0, 0.0, 0, 0, 0.0))
            gamma_e, cal_a, cal_b, use_cal, top_k_m = meta[:5]
            gamma_ctx = meta[5] if len(meta) >= 6 else 0.0
            fc1_ctx_w = embed_ctx_weights.get(el) if draft_ctx is not None else None
            eff_ctx = draft_ctx if (draft_ctx is not None and (fc1_ctx_w is not None or gamma_ctx != 0.0)) else None
            eff_gamma_ctx = gamma_ctx if eff_ctx is not None else 0.0
            extra_tail: tuple[Any, ...] = (
                (eff_ctx, fc1_ctx_w, eff_gamma_ctx, *var_args)
                if (eff_ctx is not None or fc1_ctx_w is not None or eff_gamma_ctx != 0.0 or var_args)
                else ()
            )
            _op_embed_prefetch(
                self.dir_meta, self._state_reads, self.feat_scratch, self._pred_reads,
                embedding, num_valid_tokens,
                fc1_w, fc1_b, fc2_w, fc2_b,
                self.pred_router_weights[el], self.router_biases[el],
                el, m_dma_el, m_nvme_el, width, self.config.router_score_code,
                self.config.max_bg_inflight, gamma_e, cal_a, cal_b, use_cal, top_k_m, self.cache_dir,
                atoms_per_expert, atom_bytes, sfb_bytes,
                *extra_tail,
            )

    def horizons_for_layer(self, layer: int) -> tuple[int, int]:
        L = self.config.num_layers
        tl_dma = (layer + self.k_dma) if (layer + self.k_dma < L) else ((layer + 1) if (layer + 1 < L) else -1)
        tl_nvme = (layer + self.k_nvme) if (layer + self.k_nvme < L) else -1
        return tl_dma, tl_nvme

    def join_pending_predict(
        self, pending: tuple[Any, ...], dep: torch.Tensor, *, resident_estimate: torch.Tensor | None = None,
    ) -> None:
        """Join an asynchronous predictor branch started by an earlier layer before dependent work."""
        pred_source, ids, weights, num_valid_tokens = pending[:4]
        _op_join_predict(
            self.dir_meta, self.feat_scratch,
            pred_source, ids, weights, num_valid_tokens,
            dep, self.stream_handle, resident_estimate,
        )
        if len(pending) == 6:
            self.idle_refill(pending[4], pending[5], dep)

    def idle_refill(self, layer: int, rows: int, result: torch.Tensor, *, concurrent: bool = False) -> None:
        """Load idle slots after ``result``. A concurrent refill runs on the prediction stream until the next join."""
        _op_idle_refill(
            self.dir_meta, self._state_reads, self.active_tensors, self.refill, result,
            self.vram_slot_byte_off, self.ram_slot_byte_off, self.expert_rate_all, self.rate_bytes,
            layer, self.config.num_experts, rows, self.config.refill_window_us, self.atoms_per_expert, self.cache_dir,
            self.rate_slabs, self.stream_handle if concurrent else 0, self.config.latency_profile,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Omit non-picklable CUDA/Cython handles when Ignition serializes forwards for AOT workers."""
        state = self.__dict__.copy()
        for key in (
            "mod",
            "_prefetch_stream_raw",
            "control_region",
            "_init_graph",
            "staged_experts_weights",
            "trellis_layer_experts",
            "layer_scales",
            "layout",
        ):
            state[key] = None
        return state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._init_graph is not None:
            self._init_graph.reset()
            self._init_graph = None
        if self._prefetch_stream_raw is not None:
            from cuda.bindings import driver as cuda

            with torch.cuda.device(self.device):
                cuda.cuStreamDestroy(self._prefetch_stream_raw)
            self._prefetch_stream_raw = None
        if self._owns_control_region and self.control_region is not None:
            self.control_region.close()
            self.control_region = None


TIERED_MOE_NAMESPACE_KEYS = ("tiered_moe_offload", "tiered_moe_weights")


class TieredMoeAttachment:
    """Recipe-agnostic preparation lifecycle wrapper for tiered MoE offloading.

    Always returns an instance from :meth:`configure` (an inactive no-op when
    ``params.enabled`` is ``False``), keeping recipe ``bootstrap.py`` free of
    repeated configuration, buffer-registration, tuning-graph, and teardown glue.
    """

    def __init__(
        self,
        params: Any,
        config: TieredMoeConfig | None = None,
        packer: TieredExpertExtentPacker | None = None,
        *,
        slab_packer: TieredExpertExtentPacker | None = None,
        kernel_cache: Path | None = None,
    ) -> None:
        self.params = params
        self.config = config
        self.packer = packer
        self.slab_packer = slab_packer
        self.kernel_cache = kernel_cache
        self.runtime: TieredMoeRuntime | None = None

    @property
    def enabled(self) -> bool:
        return self.packer is not None

    @property
    def shares_resident_slabs(self) -> bool:
        return self.slab_packer is not None

    @property
    def uses_canonical_w4a8_atoms(self) -> bool:
        active = self.packer if self.packer is not None else self.slab_packer
        return bool(active is not None and active.uses_canonical_atoms)

    @property
    def uses_canonical_trellis_atoms(self) -> bool:
        active = self.packer if self.packer is not None else self.slab_packer
        return bool(active is not None and active.uses_canonical_trellis_atoms)

    @property
    def resident_layer_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if self.slab_packer is None:
            return []
        return self.slab_packer.resident_layer_weights

    @property
    def canonical_w4a8_layout(self) -> ExpertSlabLayout | None:
        active = self.packer if self.packer is not None else self.slab_packer
        if active is not None and active.uses_canonical_atoms:
            return active.layout
        return None

    @property
    def trellis_layout(self) -> TrellisSlabLayout | None:
        active = self.packer if self.packer is not None else self.slab_packer
        if active is not None and active.trellis_layout is not None:
            return active.trellis_layout
        return None

    @classmethod
    def resolve_parameters(
        cls,
        params: Any,
        *,
        model_tag: str,
        hub_cache: Path | str | None = None,
        world_size: int | None = None,
    ) -> Any:
        """Resolve predictor mode and download pinned Hugging Face weights once before rank launch."""
        if params is None or not params.enabled:
            return params
        mode = (
            params.resolved_predictor_mode(world_size=world_size)
            if hasattr(params, "resolved_predictor_mode")
            else params.predictor_mode
        )
        effective_tag = model_tag or getattr(params, "default_predictor_model", None)
        fetch_knapsack = bool(
            hasattr(params, "uses_default_knapsack")
            and params.uses_default_knapsack(world_size=world_size)
        )
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=effective_tag,
            hub_cache=hub_cache,
            include_default_knapsack=fetch_knapsack,
        )
        updates: dict[str, Any] = {
            "predictor_mode": mode,
            "predictor_weights": None if weights_path is None else str(weights_path),
        }
        if (
            getattr(params, "default_predictor_model", None) is not None
            and effective_tag
            and effective_tag != params.default_predictor_model
        ):
            updates["default_predictor_model"] = effective_tag
        return replace(params, **updates)

    @staticmethod
    def checkpoint_key_for(manifest: Any) -> str | None:
        """Return a cryptographic content digest identifying the checkpoint's tensor payloads.

        Hashes the full on-disk bytes of every checkpoint shard (parallelized across shards)
        when ``manifest.snapshot`` and shard relative paths are present, so modifying any byte
        in any expert tensor invalidates extent reuse even when safetensors headers and file
        sizes stay unchanged. Remote manifests without cryptographic content digests return
        ``None`` (refusing unverified reuse). Header-only synthetic stubs without ``snapshot``
        fall back to a ``hdr:``-prefixed digest that separates default cache paths without
        qualifying for blind canonical segment reuse.
        """
        from concurrent.futures import ThreadPoolExecutor
        import hashlib
        import os

        shards = getattr(manifest, "shards", None)
        if not shards:
            return None

        snapshot = getattr(manifest, "snapshot", None)
        shard_rel_paths = [getattr(shard, "path", None) for shard in shards]
        if snapshot is not None and all(isinstance(p, str) and p for p in shard_rel_paths):
            snapshot_dir = Path(snapshot)
            try:
                from ignition.preparation.checkpoint_source import source_for
            except Exception:
                source_for = None

            resolved_entries: list[tuple[str, str, Path | None, str | None]] = []
            for shard, rel in zip(shards, shard_rel_paths, strict=True):
                full_path = snapshot_dir / rel
                hdr = str(getattr(shard, "header_sha256", "") or "")
                remote = source_for(full_path) if source_for is not None else None
                if remote is not None:
                    remote_name = remote.name(full_path)
                    info = remote.files.get(remote_name, {})
                    remote_sha = info.get("sha256")
                    if not isinstance(remote_sha, str) or len(remote_sha) < 32:
                        return None
                    resolved_entries.append((rel, hdr, None, remote_sha))
                elif full_path.is_file():
                    resolved_entries.append((rel, hdr, full_path, None))
                else:
                    return None

            local_indices = [i for i, entry in enumerate(resolved_entries) if entry[2] is not None]
            local_digests: dict[int, str] = {}
            if local_indices:
                def _hash_one(idx: int) -> tuple[int, str]:
                    path = resolved_entries[idx][2]
                    assert path is not None
                    with path.open("rb") as fh:
                        return idx, hashlib.file_digest(fh, "sha256").hexdigest()

                if len(local_indices) == 1:
                    i0, d0 = _hash_one(local_indices[0])
                    local_digests[i0] = d0
                else:
                    workers = min(len(local_indices), max(2, min(16, os.cpu_count() or 4)))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for idx, digest in pool.map(_hash_one, local_indices):
                            local_digests[idx] = digest

            combined = hashlib.sha256()
            for idx, (rel, hdr, _path, remote_sha) in enumerate(resolved_entries):
                content_sha = remote_sha if remote_sha is not None else local_digests[idx]
                combined.update(f"{rel}\0{hdr}\0{content_sha}\n".encode())
            return f"sha256:{combined.hexdigest()[:32]}"

        headers = [getattr(shard, "header_sha256", "") for shard in shards]
        if not any(headers):
            return None
        return f"hdr:{hashlib.sha256('\0'.join(headers).encode()).hexdigest()[:16]}"

    @classmethod
    def _resolve_checkpoint_key(
        cls,
        *,
        checkpoint_key: str | None,
        manifest: Any,
        rank: int,
        world_size: int,
        group: Any,
        checkpoint_key_salt: str | None = None,
    ) -> str | None:
        resolved = checkpoint_key
        if resolved is None and manifest is not None:
            if group is not None and world_size > 1:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    payload: list[str | None] = [cls.checkpoint_key_for(manifest) if rank == 0 else None]
                    dist.broadcast_object_list(payload, group_src=0, group=group)
                    resolved = payload[0]
                else:
                    resolved = cls.checkpoint_key_for(manifest)
            else:
                resolved = cls.checkpoint_key_for(manifest)
        if resolved is not None and checkpoint_key_salt:
            return f"sha256:{hashlib.sha256(f'{resolved}:{checkpoint_key_salt}'.encode()).hexdigest()[:16]}"
        return resolved

    @staticmethod
    def _manifest_has_preencoded_mxfp4_csf(manifest: Any) -> bool:
        """Return True when ``manifest`` metadata indicates pre-encoded MXFP4 CSF (``w31``) experts.

        Inspects only already-loaded safetensors headers and ``config.json`` without reading or
        hashing any shard payload bytes.
        """
        if manifest is None:
            return False
        tensors = getattr(manifest, "tensors", None)
        tensor_names = tensors.keys() if isinstance(tensors, Mapping) else ()
        has_csf32_tensor = False
        for name in tensor_names:
            if not isinstance(name, str):
                continue
            if name.endswith((".mxfp4_csf_fixed", ".mxfp4_csf_exceptions")):
                return True
            if name.endswith(".csf32_bases"):
                has_csf32_tensor = True
        metadata_path = getattr(manifest, "metadata_path", None)
        if metadata_path is not None:
            cfg_path = Path(metadata_path) / "config.json"
            if cfg_path.is_file():
                try:
                    raw = json.loads(cfg_path.read_text())
                except Exception:
                    raw = None
                if isinstance(raw, Mapping):
                    text_cfg = raw.get("text_config")
                    for qcfg in (
                        raw.get("quantization_config"),
                        text_cfg.get("quantization_config") if isinstance(text_cfg, Mapping) else None,
                    ):
                        if not isinstance(qcfg, Mapping):
                            continue
                        if str(qcfg.get("quant_method", "")).lower() == "mxfp4_csf":
                            return True
                        is_mxfp4_cfg = (
                            str(qcfg.get("format", "")).lower() == "mxfp4-pack-quantized"
                            or str(qcfg.get("scale_fmt", "")).lower() == "ue8m0"
                            or (
                                str(qcfg.get("expert_dtype", "")).lower() == "fp4"
                                and qcfg.get("weight_block_size") == [32, 32]
                            )
                        )
                        if is_mxfp4_cfg:
                            encoding = qcfg.get("weight_scale_encoding")
                            if (
                                (isinstance(encoding, str) and encoding.lower().startswith("csf"))
                                or bool(getattr(manifest, "compressed_scales", None))
                                or has_csf32_tensor
                            ):
                                return True
        return False

    @classmethod
    def configure(
        cls,
        params: Any,
        *,
        model_tag: str,
        num_layers: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        kernel_cache: Path,
        hub_cache: Path | str | None = None,
        checkpoint_key: str | None = None,
        manifest: Any = None,
        group: Any = None,
        checkpoint_key_salt: str | None = None,
        external_experts: bool = False,
        s_active_decode: int = 64,
        s_active_prefill: int = 64,
        single_prefill_bank: bool = False,
        max_decode_tokens: int = 8,
        wide_prediction: bool = False,
        grouped_demand: bool = False,
        is_sigmoid_router: bool = False,
        router_score_mode: str | None = None,
        k_dma: int = 2,
        k_nvme: int = 4,
        rank: int = 0,
        world_size: int = 1,
        lcm_shards: int | None = None,
        include_mtp: bool = False,
    ) -> TieredMoeAttachment:
        use_rank_subdir = world_size > 1 or (lcm_shards is not None and lcm_shards > 1)
        needs_extents = params is not None and (
            bool(params.enabled) or getattr(params, "extents_dir", None) is not None
        )
        if not needs_extents:
            return cls(params)
        if getattr(params, "window_eviction", False) and not external_experts:
            raise ValueError("--offload-window-eviction requires TrellisMX expert slabs")
        if getattr(params, "cross_layer_slabs", False):
            if not external_experts:
                raise ValueError("--offload-cross-layer-slabs requires external expert sizes")
            # A single atom per rank already is a complete local extent.
            if lcm_shards == world_size:
                lcm_shards = None
        if not external_experts and cls._manifest_has_preencoded_mxfp4_csf(manifest):
            if params.enabled:
                raise ValueError("tiered MoE offload does not support pre-encoded MXFP4 CSF checkpoints")
            if lcm_shards is not None and lcm_shards > 1:
                # Pre-encoded MXFP4 CSF checkpoints use w13_layout="w31" and cannot share canonical
                # w13 atoms; fall back to unshared resident weights before hashing checkpoint shards.
                return cls(params)
            raise ValueError("shared slab extents do not support pre-encoded MXFP4 CSF checkpoints")
        checkpoint_key = cls._resolve_checkpoint_key(
            checkpoint_key=checkpoint_key,
            manifest=manifest,
            rank=rank,
            world_size=world_size,
            group=group,
            checkpoint_key_salt=checkpoint_key_salt,
        )
        if not params.enabled:
            base_extents_dir = Path(params.extents_dir)
            extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}" if use_rank_subdir else base_extents_dir
            cfg = TieredMoeConfig(
                num_layers=num_layers,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                extents_dir=extents_dir,
                predictor_mode="none",
                predictor_weights_path=None,
                s_active_decode=s_active_decode,
                s_active_prefill=s_active_prefill,
                max_decode_tokens=max_decode_tokens,
                is_sigmoid_router=is_sigmoid_router,
                router_score_mode=router_score_mode,
                k_dma=k_dma,
                k_nvme=k_nvme,
                rank=rank,
                world_size=world_size,
                lcm_shards=lcm_shards,
                shared_base_dir=base_extents_dir,
                model_tag=model_tag,
                checkpoint_key=checkpoint_key,
                include_mtp=bool(include_mtp),
            )
            return cls(
                params,
                cfg,
                packer=None,
                slab_packer=TieredExpertExtentPacker(cfg, lcm_shards=lcm_shards),
                kernel_cache=kernel_cache,
            )
        mode = (
            params.resolved_predictor_mode(world_size=world_size)
            if hasattr(params, "resolved_predictor_mode")
            else params.predictor_mode
        )
        effective_tag = model_tag or getattr(params, "default_predictor_model", None) or ""
        fetch_knapsack = bool(
            hasattr(params, "uses_default_knapsack")
            and params.uses_default_knapsack(world_size=world_size)
        )
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=effective_tag or None,
            hub_cache=hub_cache,
            include_default_knapsack=fetch_knapsack,
        )
        safe_key = checkpoint_key.replace(":", "-") if checkpoint_key else None
        default_subdir = f"{effective_tag}-{safe_key}" if safe_key else effective_tag
        base_extents_dir = (
            Path(params.extents_dir)
            if params.extents_dir is not None
            else Path(kernel_cache) / "tiered-moe-extents" / default_subdir
        )
        extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}" if use_rank_subdir else base_extents_dir
        cfg = TieredMoeConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            extents_dir=extents_dir,
            predictor_mode=mode,
            predictor_weights_path=weights_path,
            decayed_eviction=getattr(params, "decayed_eviction", False),
            decayed_admission=getattr(params, "decayed_admission", False),
            idle_refill=getattr(params, "idle_refill", False),
            refill_window_us=getattr(params, "refill_window_us", 2800),
            request_before_shared=getattr(params, "request_before_shared", False),
            defer_shared_launch=getattr(params, "defer_shared_launch", False),
            defer_predict_join=getattr(params, "defer_predict_join", False),
            resident_first=getattr(params, "resident_first", False),
            concurrent_wait=getattr(params, "concurrent_wait", False),
            fuse_trellis_experts=getattr(params, "fuse_trellis_experts", False),
            single_pass_trellis_experts=getattr(params, "single_pass_trellis_experts", False),
            prefetch_policy=getattr(params, "prefetch_policy", "adaptive"),
            router_threshold=getattr(params, "router_threshold", 1.1),
            early_router=getattr(params, "early_router", False),
            wide_prediction=wide_prediction,
            grouped_demand=grouped_demand,
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
            single_prefill_bank=single_prefill_bank,
            max_decode_tokens=max_decode_tokens,
            is_sigmoid_router=is_sigmoid_router,
            router_score_mode=router_score_mode,
            k_dma=k_dma,
            k_nvme=k_nvme,
            rank=rank,
            world_size=world_size,
            lcm_shards=lcm_shards,
            shared_base_dir=base_extents_dir,
            model_tag=effective_tag,
            checkpoint_key=checkpoint_key,
            include_mtp=bool(include_mtp),
            window_eviction=getattr(params, "window_eviction", False),
            cross_layer_slabs=getattr(params, "cross_layer_slabs", False),
            derived_scales=getattr(params, "derived_scales", False),
            prefill_workspace=getattr(params, "prefill_workspace", False),
            reuse_bypass_slots=getattr(params, "reuse_bypass_slots", False),
            saved_victims=getattr(params, "saved_victims", False),
            latency_profile=getattr(params, "latency_profile", False),
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=lcm_shards, group=group, kernel_cache=kernel_cache)
        return cls(params, cfg, packer, kernel_cache=kernel_cache)

    @staticmethod
    def identity_fields_for(
        params: Any,
        *,
        lcm_shards: int | None = None,
        model_tag: str | None = None,
        world_size: int | None = None,
    ) -> dict[str, str]:
        """Return deterministic forward-cache identity fields when offloading is enabled."""
        if params is None or not params.enabled:
            return {}
        mode = (
            params.resolved_predictor_mode(world_size=world_size)
            if hasattr(params, "resolved_predictor_mode")
            else params.predictor_mode
        )
        weights_id = str(params.predictor_weights) if params.predictor_weights is not None else ""
        fetch_knapsack = bool(
            hasattr(params, "uses_default_knapsack")
            and params.uses_default_knapsack(world_size=world_size)
        )
        if not weights_id and (mode == "learned" or fetch_knapsack):
            default_tag = model_tag or getattr(params, "default_predictor_model", None)
            if default_tag and (mode == "learned" or default_tag in DEFAULT_PREDICTOR_MODELS):
                weights_id = (
                    f"{DEFAULT_PREDICTOR_REPOSITORY}@{default_predictor_revision(default_tag)}:"
                    f"{default_tag}/model.safetensors"
                )
        flags = (
            "idle_refill", "cross_layer_slabs", "reuse_bypass_slots", "derived_scales", "saved_victims",
            "prefill_workspace", "latency_profile",
            "decayed_eviction", "decayed_admission", "request_before_shared",
            "defer_shared_launch", "defer_predict_join", "resident_first", "concurrent_wait",
            "fuse_trellis_experts", "single_pass_trellis_experts",
            "early_router",
        )
        options = {f"tiered_moe_{key}": "1" for key in flags if getattr(params, key, False)}
        if getattr(params, "idle_refill", False):
            options["tiered_moe_refill_window_us"] = str(params.refill_window_us)
        if getattr(params, "prefetch_policy", "adaptive") != "adaptive":
            options["tiered_moe_prefetch_policy"] = params.prefetch_policy
        fields = {
            "tiered_moe_offload": mode,
            "tiered_moe_weights": weights_id,
            **options,
        }
        if getattr(params, "window_eviction", False):
            fields["tiered_moe_window_eviction"] = "32:4"
        if lcm_shards is not None and lcm_shards > 1:
            fields["tiered_moe_lcm_shards"] = str(int(lcm_shards))
        if mode == "router":
            fields["tiered_moe_router_threshold"] = str(getattr(params, "router_threshold", 1.1))
        if getattr(params, "placement_profile", None) is not None:
            fields["tiered_moe_placement_sha256"] = params.placement_sha256
            fields["tiered_moe_placement_rate_sha256"] = params.placement_rate_sha256
        return fields

    def identity_fields(self) -> dict[str, str]:
        lcm_shards = None if self.config is None else self.config.lcm_shards
        model_tag = None if self.config is None else (self.config.model_tag or None)
        world_size = None if self.config is None else self.config.world_size
        fields = self.identity_fields_for(
            self.params, lcm_shards=lcm_shards, model_tag=model_tag, world_size=world_size,
        )
        if not fields:
            return fields
        layout = self.canonical_w4a8_layout
        if layout is not None:
            fields["tiered_moe_lcm_shards"] = str(int(layout.lcm_shards))
            fields["tiered_moe_atoms_per_expert"] = str(int(layout.atoms_per_expert))
            fields["tiered_moe_atom_bytes"] = str(int(layout.atom_bytes))
            fields["tiered_moe_sfb_bytes"] = str(int(layout.sfb_aligned_bytes))
            fields["tiered_moe_n64_repack"] = str(int(bool(layout.n64_repack)))
        else:
            trellis_layout = self.trellis_layout
            if trellis_layout is not None:
                fields["tiered_moe_format"] = "trellismx_p8"
                if self.config is not None:
                    if self.config.wide_prediction:
                        fields["tiered_moe_wide_prediction"] = "1"
                    if self.config.grouped_demand:
                        fields["tiered_moe_grouped_demand"] = "1"
                    if self.config.single_prefill_bank:
                        fields["tiered_moe_single_prefill_bank"] = "1"
                    if self.config.max_decode_tokens != 8:
                        fields["tiered_moe_max_decode_tokens"] = str(self.config.max_decode_tokens)
                fields["tiered_moe_trellis_rates"] = ",".join(str(b) for b in trellis_layout.rate_bytes)
                if trellis_layout.lcm_shards > 1:
                    fields["tiered_moe_lcm_shards"] = str(int(trellis_layout.lcm_shards))
                fields["tiered_moe_atoms_per_expert"] = str(int(trellis_layout.atoms_per_expert))
        active_layout = layout or (None if self.packer is None else getattr(self.packer, "layout", None))
        if active_layout is not None:
            from hyperflare_recipes.components.weights import (
                W4A8_WEIGHT_PACK_STANDARD,
                normalize_w4a8_weight_pack,
            )

            weight_pack = normalize_w4a8_weight_pack(getattr(active_layout, "weight_pack", None))
            if weight_pack != W4A8_WEIGHT_PACK_STANDARD:
                fields["tiered_moe_weight_pack"] = weight_pack
        if self.packer is not None and self.packer.layout is not None and self.packer.layout.csf_resident_scales:
            fields["tiered_moe_csf_resident"] = "1"
            if int(self.packer.layout.csf_destination) != 0:
                fields["tiered_moe_csf_destination"] = str(int(self.packer.layout.csf_destination))
        return fields

    def bind_weights(
        self,
        weights: Any,
        *,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Discover offloaded MoE layers in ``weights``, extract their routers, and bind the runtime.

        No-op when offloading is disabled (never inspects ``weights``).
        """
        if not self.enabled:
            if self.slab_packer is not None:
                from b12x.moe import fused_moe

                assert self.config is not None
                include_mtp = bool(getattr(self.config, "include_mtp", False))
                resident: list[fused_moe.PreparedExperts] = []
                for child in _iter_layer_children(weights, include_mtp=include_mtp):
                    experts = child if isinstance(child, fused_moe.PreparedExperts) else getattr(child, "experts", None)
                    if isinstance(experts, fused_moe.PreparedExperts):
                        resident.append(experts)
                if len(resident) != self.config.num_layers:
                    raise ValueError(
                        f"expected {self.config.num_layers} resident MoE layers in weights, found {len(resident)}"
                    )
                if (
                    self.slab_packer.lcm_shards is not None
                    and self.slab_packer.lcm_shards > 1
                    and resident
                ):
                    from .packer import _is_mxfp4_layer, _is_w4a8_mxfp4_layer, _trellismx_p8_runtime

                    def _is_non_canonical_mxfp4_csf(experts: fused_moe.PreparedExperts) -> bool:
                        if _trellismx_p8_runtime(experts) is not None:
                            return False
                        impl = getattr(experts, "_impl", None)
                        return (
                            impl is not None
                            and getattr(impl, "nvfp4_csf", None) is not None
                            and _is_mxfp4_layer(impl)
                            and not _is_w4a8_mxfp4_layer(impl, allow_missing_sfb=True)
                        )

                    if any(_is_non_canonical_mxfp4_csf(experts) for experts in resident):
                        # Pre-encoded MXFP4 CSF checkpoints (for example w13_layout="w31")
                        # cannot share canonical w13 MXFP4 atoms; fall back cleanly to unshared
                        # resident weights rather than failing after loading all layers.
                        self.slab_packer.close()
                        self.slab_packer = None
                        return None
                for layer_idx, experts in enumerate(resident):
                    self.slab_packer.attach_resident_layer(layer_idx, experts)
                self.slab_packer.finalize()
            return None
        include_mtp = bool(getattr(self.config, "include_mtp", False))
        discovered: list[tuple[int, torch.Tensor, torch.Tensor | None]] = []
        for child in _iter_layer_children(weights, include_mtp=include_mtp):
            experts = getattr(child, "experts", None)
            if isinstance(experts, (OffloadedLayerScales, OffloadedTrellisLayer)):
                router = getattr(child, "router", None)
                if router is None:
                    router = getattr(child, "gate", None)
                if router is None:
                    raise ValueError(
                        f"offloaded MoE layer {experts.layer} container lacks a 'router' or 'gate' tensor"
                    )
                bias = getattr(child, "correction", None)
                if bias is None:
                    bias = getattr(child, "router_biases", None)
                discovered.append((experts.layer, router, bias))
        discovered.sort(key=lambda item: item[0])
        assert self.config is not None
        if len(discovered) != self.config.num_layers:
            raise ValueError(
                f"expected {self.config.num_layers} offloaded MoE layers in weights, found {len(discovered)}"
            )
        router_weights = tuple(router for _, router, _ in discovered)
        has_biases = any(bias is not None for _, _, bias in discovered)
        router_biases = tuple(bias for _, _, bias in discovered) if has_biases else None
        return self.bind_routers(
            router_weights,
            router_biases=router_biases,
            device=device,
            core_storage=core_storage,
        )

    def bind_routers(
        self,
        router_weights: Sequence[torch.Tensor],
        *,
        router_biases: Sequence[torch.Tensor | None] | None = None,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Finalize packed extents, allocate runtime pools, and bind scales to the runtime."""
        if not self.enabled:
            return None
        assert self.config is not None and self.packer is not None and self.kernel_cache is not None
        placement = None
        if getattr(self.params, "placement_profile", None) is not None:
            placement = PlacementProfile.read(self.params.placement_profile)
            if (placement.sha256 != self.params.placement_sha256
                    or placement.rate_sha256 != self.params.placement_rate_sha256):
                raise ValueError("--offload-placement-profile changed after parameter resolution")
        self.runtime = TieredMoeRuntime(
            self.config,
            self.packer,
            placement=placement,
            router_weights=tuple(router_weights),
            router_biases=None if router_biases is None else tuple(router_biases),
            device=device,
            kernel_cache=self.kernel_cache,
            core_storage=core_storage,
        )
        return self.runtime

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        if self.runtime is not None:
            self.runtime.register_buffers(buffers)

    def export_kwargs(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: Sequence[str],
        tuning_graphs: Mapping[str, TuningGraph] | None = None,
        tuned_bindings: Mapping[str, tuple[TunedBinding, ...]] | None = None,
        async_transfers: tuple[AsyncTransferChannel, ...] = (),
        repack_flag: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Build and merge startup tuning graphs, bindings, and async-transfer channels."""
        merged_graphs = {} if tuning_graphs is None else dict(tuning_graphs)
        merged_bindings = {} if tuned_bindings is None else dict(tuned_bindings)
        merged_channels = tuple(async_transfers)
        if self.runtime is not None:
            new_graphs, new_bindings = self.runtime.build_startup_tuning_graph(
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(serving_graph_names),
            )
            merged_graphs.update(new_graphs)
            for name, bindings in new_bindings.items():
                merged_bindings[name] = (*merged_bindings.get(name, ()), *bindings)
            merged_channels = (*merged_channels, self.runtime.async_transfer_channel())
        result: dict[str, Any] = {
            "tuning_graphs": merged_graphs,
            "tuned_bindings": merged_bindings,
            "async_transfers": merged_channels,
        }
        if self.slab_packer is not None:
            result["strided_initializers"] = self.slab_packer.build_strided_initializers(
                repack_flag=repack_flag,
            )
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        ranges: list[tuple[int, int]] = []
        if self.runtime is not None:
            ranges.extend(self.runtime.zero_ranges())
        if self.slab_packer is not None:
            ranges.extend(self.slab_packer.resident_zero_ranges())
        return tuple(ranges)

    def resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close_resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()
        if self.packer is not None:
            self.packer.close()
        if self.slab_packer is not None:
            self.slab_packer.close()
