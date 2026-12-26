# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 persistent post-attention decode megakernel component for DeepSeek-V4.1.

Wires ``b12x.decode`` (single-launch W4A8 MXFP4 Dense/CSF and 3-stage PDL
TrellisMX P8) into DeepSeek-V4.1 decoder and DSpark draft layers while:

- Reusing the existing single-channel ``PCIeOneshotAllReduce`` Lamport IPC
  channel from ``runtime`` with zero duplicate IPC allocations.
- Keeping persistent self-resetting barrier/epoch scratch isolated from
  ``ScratchArena`` aliasing (allocated once per unique layout via
  ``persistent_zeros``) so multi-layer execution and CUDA-graph replay never
  corrupt monotonic barrier epochs.
- Allocating ephemeral W4A8 ``work_buf`` (``layout.work_bytes``) transiently
  in ``__call__`` from PyTorch's shared CUDA graph pool (zero persistent VRAM),
  and allocating TrellisMX Stage-2 ``P8NativeTPMoE`` workspace through
  ``ScratchArena`` via ``Plan`` memory requirements (falling back to a
  transient tensor when invoked standalone without a ``ScratchArena``).
- Declaring all Lamport phase variants ``(False, 0)``, ``(True, 0)``,
  ``(True, 1)`` (and P8 Stage-2 compile jobs) on ``PreparationSession`` so
  ``--compile-workers`` compiles them in parallel prior to graph capture.
- Wrapping execution in Ignition AOT-traceable custom ops with ``register_fake``,
  ``WeakValueDictionary`` handle dispatch (matching ``.*handle`` unbacked source
  rules for staged template reuse), and explicit dependency tensors for strict
  ordering after side-stream Engram collectives.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import itertools
import weakref
from weakref import WeakKeyDictionary

import torch
from b12x.decode import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    GB202_MID_M_MAX_TOKENS,
    LAMPORT_NUM_BANKS,
    TrellisMXPreFfnKernel,
    W4A8DecodeLayerKernel,
    compile_trellismx_decode_post_ffn,
    compile_trellismx_decode_pre_ffn,
    compile_w4a8_decode_layer,
    configure_l2_persistence,
    decode_channel_sentinel_params,
    init_trellismx_decode_scratch,
    init_w4a8_decode_scratch,
    is_supported as _b12x_decode_is_supported,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
)
from b12x._lib.utils.device import require_min_compute_sms
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.preparation import (
    get_active_sm_count,
    CompileJob,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    PreparedCall,
    TuningContract,
    load_programs,
)
from b12x.preparation.types import MemoryRequirements, PersistentMemory, Plan
from b12x.quantization import mxfp8

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.mhc_overlap import _resolve_oneshot_channel
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.persistent import active_core_storage, persistent_zeros
from ignition.preparation.scratch import ScratchArena, planned_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

__all__ = [
    "EPILOGUE_COLLAPSE_FINAL_NORM",
    "EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED",
    "EPILOGUE_FUSED_NEXT_PRE_ATTN",
    "EPILOGUE_POST_ONLY",
    "PERSISTENT_DECODE_TUNING",
    "PersistentDecodePlanConfig",
    "PersistentDecodePlanQuery",
    "PersistentDecodeSpec",
    "PreparedPersistentDecodeLayer",
    "inspect_persistent_decode_layer",
    "link_persistent_decode_layers",
]

_PERSISTENT_DECODE_OWNERS: weakref.WeakValueDictionary[int, "PreparedPersistentDecodeLayer"] = (
    weakref.WeakValueDictionary()
)
_PERSISTENT_DECODE_HANDLES = itertools.count()

# A 128-row TrellisMX layout alone would retain 74 MiB of offload pool space.
_TIERED_TILE_ROWS = 32

# Persistent pre-zeroed barrier/control scratch keyed by CoreStorage and layout.
_CORE_PERSISTENT_SCRATCH: WeakKeyDictionary[object, dict[tuple, torch.Tensor]] = WeakKeyDictionary()


# ---------------------------------------------------------------------------
# Dedicated b12x.preparation TuningContract for persistent decode layers
# ---------------------------------------------------------------------------


def _compile_max_tokens_bucket(max_tokens: int, world_size: int) -> int:
    """Align compiled persistent decode cubin capacity to regime boundaries.

    Every compiled kernel accepts runtime ``rows <= max_tokens`` with zero overhead;
    bucketing aligns with transport and occupancy regime boundaries (TP4: 2/8/16/32/64/96,
    TP3: 2/4/8/16/32/64/96) to avoid compiling dozens of redundant cubins per export.
    """
    m = int(max_tokens)
    ws = int(world_size)
    if m <= 2:
        return 2
    if ws == 3 and m <= 4:
        return 4
    if m <= 8:
        return 8
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 64:
        return 64
    return min(GB202_MID_M_MAX_TOKENS, max(96, ((m + 31) // 32) * 32))


@dataclass(frozen=True, kw_only=True)
class PersistentDecodePlanQuery:
    """Complete immutable specialization query for a persistent decode layer plan."""

    backend: str  # "w4a8" | "trellismx_p8"
    hidden_size: int
    inter_local: int
    experts: int
    top_k: int
    local_groups: int
    rank_dim: int
    group_width: int
    shared_inter: int
    world_size: int
    max_tokens: int
    weight_pack: str
    csf_inline: bool
    wire_mode: str
    mlp_transport: str = "bypass"
    epilogue_mode: int
    has_attn_fn: bool
    run_ffn_fn: bool
    write_stream_mean: bool
    has_token_scale: bool
    fuse_inv_rope: bool
    fn_is_bf16: bool
    norm_is_bf16: bool
    score_func: str
    renormalize: bool
    has_correction_bias: bool
    has_image_bias: bool
    has_valid_tokens: bool
    bias_is_bf16: bool
    rms_eps: float
    hc_eps: float
    norm_eps: float
    sinkhorn_iters: int
    swiglu_limit: float | None
    emit_next_mxfp8: bool
    num_banks: int
    p8_input_mode: str = "1plane"
    rp2_stride: int = 0
    fp16_route_output: bool = False
    p8_backend_identity: str = ""
    p8_options_identity: str = ""


@dataclass(frozen=True, kw_only=True)
class PersistentDecodePlanConfig:
    """Execution config for persistent decode plans."""

    transport: str = "bypass"  # "bypass" | "oneshot" | "rsag"
    use_pdl: bool = True
    p8_fc1_warps: int = 4
    p8_fc1_stages: int = 2


_PLAN_KNOBS = (
    Knob(name="transport", values=("bypass", "oneshot", "rsag"), binding=ParameterBinding.COMPILE),
    Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),
    Knob(name="p8_fc1_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
    Knob(name="p8_fc1_stages", values=(2, 3), binding=ParameterBinding.COMPILE),
)


def _encode_plan_query(query: PersistentDecodePlanQuery) -> dict[str, object]:
    return {f.name: getattr(query, f.name) for f in fields(PersistentDecodePlanQuery)}


def _encode_plan_config(config: PersistentDecodePlanConfig) -> dict[str, object]:
    return {
        "transport": str(config.transport),
        "use_pdl": bool(config.use_pdl),
        "p8_fc1_warps": int(config.p8_fc1_warps),
        "p8_fc1_stages": int(config.p8_fc1_stages),
    }


def _decode_plan_config(payload: FrozenMapping) -> PersistentDecodePlanConfig:
    return PersistentDecodePlanConfig(
        transport=str(payload["transport"]),
        use_pdl=bool(payload["use_pdl"]),
        p8_fc1_warps=int(payload["p8_fc1_warps"]),
        p8_fc1_stages=int(payload["p8_fc1_stages"]),
    )


def _validate_plan_query(query, _device=None) -> None:
    if not isinstance(query, PersistentDecodePlanQuery):
        raise TypeError("query must be a PersistentDecodePlanQuery")
    if query.backend not in ("w4a8", "trellismx_p8"):
        raise ValueError(f"unsupported persistent decode backend {query.backend!r}")
    if query.world_size not in (1, 2, 3, 4):
        raise ValueError(f"unsupported persistent decode world_size {query.world_size}")
    if query.mlp_transport not in ("bypass", "oneshot", "rsag"):
        raise ValueError(f"invalid persistent decode mlp_transport {query.mlp_transport!r}")
    if query.world_size == 1 and query.mlp_transport != "bypass":
        raise ValueError("world_size==1 requires mlp_transport='bypass'")
    if not 1 <= query.max_tokens <= GB202_MID_M_MAX_TOKENS:
        raise ValueError(f"max_tokens {query.max_tokens} out of [1, {GB202_MID_M_MAX_TOKENS}]")


def _validate_plan_config(query, config, _device=None) -> None:
    if not isinstance(config, PersistentDecodePlanConfig):
        raise TypeError("config must be a PersistentDecodePlanConfig")
    if config.transport not in ("bypass", "oneshot", "rsag"):
        raise ValueError(f"invalid persistent decode transport {config.transport!r}")
    if query.world_size == 1 and config.transport != "bypass":
        raise ValueError("world_size==1 requires transport='bypass'")
    if config.p8_fc1_warps not in (4, 8):
        raise ValueError(f"invalid p8_fc1_warps {config.p8_fc1_warps!r}")
    if config.p8_fc1_stages not in (2, 3):
        raise ValueError(f"invalid p8_fc1_stages {config.p8_fc1_stages!r}")


def _default_plan_config(query: PersistentDecodePlanQuery, _device=None) -> PersistentDecodePlanConfig:
    bucket_m = _compile_max_tokens_bucket(query.max_tokens, query.world_size)
    transport, _ = resolve_tile_ar_transport(
        bucket_m, query.world_size, wire_mode=query.wire_mode
    )
    p8_warps = 8 if (query.backend == "trellismx_p8" and query.p8_input_mode == "rp2") else 4
    return PersistentDecodePlanConfig(
        transport=transport,
        use_pdl=True,
        p8_fc1_warps=p8_warps,
        p8_fc1_stages=2,
    )


def _plan_parameter_space(query: PersistentDecodePlanQuery, device=None) -> ParameterSpace:
    cfg = _default_plan_config(query, device)
    race_p8 = query.backend == "trellismx_p8" and query.p8_input_mode == "rp2"
    return ParameterSpace.create(
        _PLAN_KNOBS,
        values={
            "transport": (cfg.transport,),
            "use_pdl": (cfg.use_pdl,),
            "p8_fc1_warps": (4, 8) if race_p8 else (4,),
            "p8_fc1_stages": (2, 3) if race_p8 else (2,),
        },
    )


PERSISTENT_DECODE_TUNING = TuningContract(
    component_id="decode.persistent",
    query_schema_version=2,
    config_schema_version=2,
    query_fields=frozenset(f.name for f in fields(PersistentDecodePlanQuery)),
    config_fields=frozenset(f.name for f in fields(PersistentDecodePlanConfig)),
    encode_query=_encode_plan_query,
    encode_config=_encode_plan_config,
    decode_config=_decode_plan_config,
    validate_query=_validate_plan_query,
    validate_config=_validate_plan_config,
    default_config=_default_plan_config,
    knobs=_PLAN_KNOBS,
    parameters=_plan_parameter_space,
)


@dataclass(frozen=True)
class _PreparedPersistentState:
    """Materialized runners and tuned P8 launch configuration for a persistent decode plan."""

    runners: dict[tuple[bool, int], object]
    p8_config: object | None = None


# ---------------------------------------------------------------------------
# Eligibility inspection & weight layout extraction (fail-closed, zero repack)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PersistentDecodeSpec:
    """Validated static specification for a persistent post-attention decode layer."""

    backend: str  # "w4a8" | "trellismx_p8"
    device: torch.device
    hidden_size: int
    inter_local: int
    experts: int
    top_k: int
    local_groups: int
    active_wo_groups: int
    rank_dim: int
    group_width: int
    shared_inter: int
    world_size: int
    rank: int
    max_tokens: int
    compile_max_tokens: int
    weight_pack: str
    csf_inline: bool
    transport: str
    mlp_transport: str
    wire_mode: str
    num_banks: int
    shard_packs: int
    fn_is_bf16: bool
    norm_is_bf16: bool
    bias_is_bf16: bool
    score_func: str
    renormalize: bool
    routed_scaling_factor: float
    rms_eps: float
    hc_eps: float
    norm_eps: float
    sinkhorn_iters: int
    swiglu_limit: float | None
    has_correction_bias: bool
    has_image_bias: bool
    has_valid_tokens: bool
    fuse_inv_rope: bool
    p8_input_mode: str = "1plane"
    rp2_stride: int = 0
    fp16_route_output: bool = False
    p8_config: object | None = None


def _is_physical_wo_a_values(t: torch.Tensor, local_groups: int, rank_dim: int, group_width: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype == torch.float8_e4m3fn
        and tuple(t.shape) == (rank_dim, group_width, local_groups)
        and t.permute(2, 0, 1).is_contiguous()
    )


def _is_physical_scale_mma(
    t: torch.Tensor,
    *,
    expected_rows: int,
    expected_cols: int,
    expected_groups: int,
    device: torch.device,
) -> bool:
    expected_m_tiles = (int(expected_rows) + 127) // 128
    expected_k_tiles = (int(expected_cols) + 127) // 128
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.device == device
        and t.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and tuple(t.shape) == (32, 4, expected_m_tiles, 4, expected_k_tiles, int(expected_groups))
        and t.permute(5, 2, 4, 0, 1, 3).is_contiguous()
    )


def _check_channel_eligibility(
    runtime,
    *,
    world_size: int,
    rank: int,
    max_tokens: int,
    hidden_size: int,
    wire_mode: str,
) -> tuple[str, str, str, int, int] | None:
    """Return ``(transport, mlp_transport, eff_wire, num_banks, shard_packs)`` or None if incompatible.

    Never mutates ``PCIeOneshotAllReduce`` eager slot counters during inspection.
    """
    if world_size == 1:
        return ("bypass", "bypass", "bf16", 1, 0)
    if runtime is None or collectives._roce(runtime):
        return None
    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return None
    if int(getattr(channel, "world_size", -1)) != world_size or int(getattr(channel, "rank", -1)) != rank:
        return None
    ext = getattr(channel, "_ext", None)
    ptr = getattr(channel, "_ptr", None)
    if ext is None or ptr is None:
        return None
    try:
        state = ext._state(ptr)
    except Exception:
        return None
    if (
        getattr(state, "eager_tables", None) is None
        or getattr(state, "eager_buffer_bytes", None) is None
        or int(getattr(state, "plain_payload_ready_region_packs", 0)) <= 0
    ):
        return None
    shard_packs = int(state.eager_buffer_bytes) // 16
    if shard_packs <= 0:
        return None
    try:
        transport, eff_wire = resolve_tile_ar_transport(
            max_tokens, world_size, wire_mode=wire_mode, kind="attn"
        )
        mlp_transport, _ = resolve_tile_ar_transport(
            max_tokens, world_size, wire_mode=wire_mode, kind="mlp"
        )
        num_banks, _bank_stride, _ag_off = tile_ar_bank_geometry(
            max_tokens,
            hidden_size,
            shard_packs,
            two_shot=(transport == "rsag" or mlp_transport == "rsag"),
        )
    except Exception:
        return None
    # Require >= 3 Lamport banks so Phase 1 (Attn-AR), Phase 4 (MLP-AR), and the next
    # layer's Phase 1 always target disjoint banks in both eager and CUDA-graph modes.
    if num_banks < LAMPORT_NUM_BANKS:
        return None
    return (transport, mlp_transport, eff_wire, int(num_banks), int(shard_packs))


def _check_inline_csf_payloads(
    decoder,
    *,
    num_experts: int,
    hidden_size: int,
    inter_local: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Verify inline 1-bit CSF payloads match ``W4A8DecodeLayerKernel.CsfInlineReader``."""
    first_plane = getattr(decoder, "first", None)
    second_plane = getattr(decoder, "second", None)
    if first_plane is None or second_plane is None:
        return None
    first = getattr(first_plane, "scales", None)
    second = getattr(second_plane, "scales", None)
    if first is None or second is None:
        return None
    for payload, exp_rows, exp_cols, exp_sections in (
        (first, inter_local, hidden_size // 32, 2),
        (second, hidden_size, inter_local // 32, 1),
    ):
        storage = getattr(payload, "storage", None)
        if not isinstance(storage, torch.Tensor) or not storage.is_cuda or storage.dtype != torch.uint8:
            return None
        if storage.device != device or storage.ndim != 1 or not storage.is_contiguous():
            return None
        if getattr(payload, "quantization", None) != "mxfp4":
            return None
        if not bool(getattr(payload, "native_codes", False)):
            return None
        if int(getattr(payload, "group_record_bytes", 0)) != 3:
            return None
        if int(getattr(payload, "sections", 0)) != exp_sections:
            return None
        if int(getattr(payload, "rows", 0)) != exp_rows:
            return None
        if int(getattr(payload, "columns", 0)) != exp_cols:
            return None
        if int(getattr(payload, "num_experts", 0)) != num_experts * exp_sections:
            return None
        dest = int(getattr(payload, "destination", -1))
        # Destination 2 (row * 4 + col) and 3 (row * nc + col) are byte-identical whenever cols % 4 == 0.
        if dest != 3 and not (dest == 2 and exp_cols % 4 == 0):
            return None
    return (first.storage, second.storage)


def _draft_experts_resident(w13: torch.Tensor, w2: torch.Tensor, host_ranges) -> bool:
    # A mapped HostRegion exposes a CUDA view with the same address as its CPU view.
    return not any(
        start <= t.data_ptr() < end for start, end in host_ranges for t in (w13, w2)
    )


def _tiered_p8_experts(layer, device: torch.device):
    """Resolve only the live attachment bound to this layer's unsplit TP1 pool."""
    from hyperflare_recipes.components.tiered_moe.packer import OffloadedTrellisLayer

    if not isinstance(layer, OffloadedTrellisLayer):
        return None
    rt = layer.runtime
    p8 = layer.p8_runtime
    i = layer.layer
    if (
        rt is None
        or not rt.is_trellis_p8
        or rt.config.world_size != 1
        or rt.atoms_per_expert > 1
        or not 0 <= i < len(rt.trellis_layer_experts)
        or rt.layer_scales[i] is not layer
        or p8 is None
        or not p8.external_stream_pool
        or rt.device_pool.device != device
        or p8.w13_stream.data_ptr() != rt.device_pool.data_ptr()
        or p8.w2_stream.data_ptr() != rt.device_pool.data_ptr()
    ):
        return None
    return rt.trellis_layer_experts[i]


def _inspect_trellismx_p8(
    experts,
    *,
    tokens: int,
    hidden_size: int,
    top_k: int,
    device: torch.device,
    external_runtime=None,
    tiled: bool = False,
) -> tuple[str, int, bool, object, object] | None:
    """Inspect a live TrellisMX P8 attachment without compiling kernels eagerly."""
    try:
        from b12x.moe._shared.p8.p8_native_kernel import (
            _select_arm,
            _use_fp16_route_output,
        )
        from b12x.moe._shared.p8.plan import arm_capabilities, arm_key
        from b12x.moe.fused_moe.trellismx_p8 import (
            TrellisMxP8Query,
            _direct_tokens,
            _p8_default_config,
            trellismx_p8_attachment,
        )
        from b12x.preparation import DeviceIdentity
    except Exception:
        return None

    entry = trellismx_p8_attachment(experts)
    if entry is None:
        return None
    try:
        attachment = entry.require_live()
    except Exception:
        return None
    p8_moe = attachment.runtime
    if external_runtime is not None:
        if p8_moe is not external_runtime:
            return None
    elif getattr(p8_moe, "external_stream_pool", False):
        return None
    if not (bool(getattr(p8_moe, "full_coupled", False)) and bool(getattr(p8_moe, "deterministic_output", False))):
        return None
    if hidden_size % 512 != 0:
        return None
    contract = attachment.contract
    if int(contract.top_k) != int(top_k) or int(contract.hidden_size) != int(hidden_size):
        return None
    if int(contract.intermediate_size) <= 0 or int(contract.intermediate_size) % 128 != 0:
        return None
    if torch.device(contract.device) != device:
        return None

    spec = attachment.program_spec()
    direct_tokens = _direct_tokens(spec)
    p8_query = TrellisMxP8Query(
        backend=attachment.backend.identity,
        package=attachment.backend.package,
        options=attachment.options.identity,
        num_experts=contract.num_experts,
        hidden_size=contract.hidden_size,
        intermediate_size=contract.intermediate_size,
        top_k=contract.top_k,
        num_tokens=int(tokens),
        bits=contract.bits,
        rate_set=contract.rate_set,
        direct_tokens=direct_tokens,
        mac_pin=0 if spec.mac_override is None else int(spec.mac_override),
        grouped_tile_pin=int(spec.grouped_tile_m),
        csf_inline_scales=bool(spec.csf_inline_scales),
        alphabet=contract.alphabet,
    )
    try:
        cap = tuple(int(v) for v in torch.cuda.get_device_capability(device))
        active_sms = int(get_active_sm_count(device))
    except Exception:
        return None
    if active_sms <= 0:
        return None
    dev_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=cap,
        sm_count=active_sms,
        product_name="cuda",
    )
    p8_config = _p8_default_config(p8_query, dev_id)
    l_spec = p8_moe.launch_spec(p8_config)
    materialized, small_m = _select_arm(l_spec, int(tokens))
    tile_m = int(arm_key(l_spec, materialized, small_m, expected_m=int(tokens))[2])
    is_rp2, is_m16_1plane, is_m64_prefill = arm_capabilities(
        l_spec, small_m=small_m, materialized=materialized, tile_m=tile_m
    )
    if not (is_rp2 or is_m16_1plane or is_m64_prefill):
        return None
    if tiled:
        # Keep short final tiles on the same one-plane layout as the full tile.
        if is_rp2:
            return None
        p8_config = replace(p8_config, arm="grouped", grouped_tile_m=tile_m)
    p8_input_mode = "rp2" if is_rp2 else "1plane"
    rp2_stride = int(l_spec.rp2_stride) if is_rp2 else 0
    fp16_route_output = bool(_use_fp16_route_output(l_spec, materialized, small_m, tile_m))
    return (p8_input_mode, rp2_stride, fp16_route_output, p8_config, attachment)


def inspect_persistent_decode_layer(
    weights,
    *,
    text_config: dict,
    shard,
    tokens: int,
    mode: str,
    runtime,
    device: torch.device,
    max_tokens_cap: int = 96,
    wire_mode: str = "bf16",
    has_valid_tokens: bool = False,
    has_image_mask: bool = False,
    tiered_offload: bool = False,
    steering=None,
    boundary=None,
    fuse_inv_rope: bool = True,
    top_k: int | None = None,
) -> tuple[PersistentDecodeSpec, dict[str, torch.Tensor | None], object | None] | None:
    """Validate eligibility and extract zero-repack tensor references, or return None."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if mode not in ("decode", "verify", "draft"):
        return None
    if steering is not None or boundary is not None:
        return None
    tokens = int(tokens)
    cap = min(int(max_tokens_cap), GB202_MID_M_MAX_TOKENS)
    if tokens <= 0 or tokens > cap:
        return None
    world_size = int(getattr(shard, "world_size", 1))
    rank = int(getattr(shard, "rank", 0))
    if world_size not in (1, 2, 3, 4) or not (0 <= rank < world_size):
        return None
    if wire_mode != "bf16":
        return None
    compile_max_tokens = _compile_max_tokens_bucket(tokens, world_size)
    try:
        if tiered_offload and (world_size != 1 or torch.cuda.get_device_capability(dev) != (12, 0)):
            return None
        if int(get_active_sm_count(dev)) <= 0:
            return None
    except Exception:
        return None

    hidden_size = int(text_config["hidden_size"])
    top_k = int(text_config["num_experts_per_tok"]) if top_k is None else int(top_k)
    score_func = str(text_config["scoring_func"])
    if score_func not in ("sigmoid", "softmax", "sqrtsoftplus"):
        return None
    renormalize = bool(text_config["norm_topk_prob"])
    routed_scaling_factor = float(text_config["routed_scaling_factor"])
    rms_eps = float(text_config["rms_norm_eps"])
    norm_eps = float(text_config["rms_norm_eps"])
    hc_eps = float(text_config["hc_eps"])
    sinkhorn_iters = int(text_config["hc_sinkhorn_iters"])
    swiglu_limit = text_config.get("swiglu_limit", None)
    if swiglu_limit is not None:
        swiglu_limit = float(swiglu_limit)

    experts_container = getattr(weights, "experts", None)
    if experts_container is None or getattr(experts_container, "hot_map", None) is not None:
        return None
    experts_obj = getattr(experts_container, "experts", None)
    if experts_obj is None:
        return None
    offloaded = bool(getattr(experts_obj, "_is_offloaded_layer_scales", False))
    graph_tokens = tokens
    if offloaded:
        if not tiered_offload or mode == "draft":
            return None
        experts_obj = _tiered_p8_experts(experts_obj, dev)
        if experts_obj is None:
            return None
        tokens = min(tokens, _TIERED_TILE_ROWS)
        compile_max_tokens = _compile_max_tokens_bucket(tokens, world_size)

    # Validate channel BEFORE touching weights (zero IPC mutation!).
    ch_info = _check_channel_eligibility(
        runtime,
        world_size=world_size,
        rank=rank,
        max_tokens=compile_max_tokens,
        hidden_size=hidden_size,
        wire_mode=wire_mode,
    )
    if ch_info is None:
        return None
    transport, mlp_transport, eff_wire, num_banks, shard_packs = ch_info

    # Validate attention output WOProjectionMXFP8Weights (uses scale_mma natively!).
    attn_dict = getattr(weights, "attention", None)
    if not isinstance(attn_dict, dict):
        return None
    out_w = attn_dict.get("output")
    wo_a = getattr(out_w, "wo_a", None)
    wo_b = getattr(out_w, "wo_b", None)
    if wo_a is None or wo_b is None:
        return None
    wo_a_w = getattr(wo_a, "values", None)
    wo_a_s = getattr(wo_a, "scale_mma", None)
    wo_b_w = getattr(wo_b, "values", None)
    wo_b_s = getattr(wo_b, "scale_mma", None)
    if any(t is None for t in (wo_a_w, wo_a_s, wo_b_w, wo_b_s)):
        return None
    local_groups = int(getattr(out_w, "groups", 0) or 0)
    rank_dim = int(getattr(out_w, "rank", 0) or 0)
    group_width = int(getattr(out_w, "group_width", 0) or 0)
    if local_groups <= 0 or rank_dim <= 0 or rank_dim % 32 != 0 or group_width <= 0 or group_width % 128 != 0:
        return None
    if group_width % 512 != 0:
        return None
    if not _is_physical_wo_a_values(wo_a_w, local_groups, rank_dim, group_width):
        return None
    if not _is_physical_scale_mma(
        wo_a_s,
        expected_rows=rank_dim,
        expected_cols=group_width,
        expected_groups=local_groups,
        device=dev,
    ):
        return None
    if (
        not isinstance(wo_b_w, torch.Tensor)
        or not wo_b_w.is_cuda
        or wo_b_w.dtype != torch.float8_e4m3fn
        or tuple(wo_b_w.shape) != (hidden_size, local_groups * rank_dim)
        or not wo_b_w.is_contiguous()
    ):
        return None
    if not _is_physical_scale_mma(
        wo_b_s,
        expected_rows=hidden_size,
        expected_cols=local_groups * rank_dim,
        expected_groups=1,
        device=dev,
    ):
        return None
    if wo_a_w.device != dev or wo_b_w.device != dev:
        return None

    total_o_groups = int(text_config.get("o_groups", 8))
    if hasattr(shard, "padded_partition"):
        g_first, g_last = shard.padded_partition(total_o_groups)
        active_wo_groups = min(local_groups, max(0, min(total_o_groups, int(g_last)) - int(g_first)))
    else:
        active_wo_groups = local_groups
    if active_wo_groups <= 0:
        return None

    # Validate shared expert MXFP8 weights (unpadded in_features required).
    shared_w = getattr(experts_container, "shared", None)
    if shared_w is None:
        shared_inter = 0
        sh_gu_w = sh_gu_s = sh_down_w = sh_down_s = None
    else:
        if not isinstance(shared_w, MLPWeights):
            return None
        gu = shared_w.gate_up
        dn = shared_w.down
        if not (isinstance(gu, MXFP8LinearWeight) and isinstance(dn, MXFP8LinearWeight)):
            return None
        shared_inter = int(dn.in_features)
        if (
            shared_inter <= 0
            or shared_inter % 64 != 0
            or int(gu.in_features) != hidden_size
            or int(gu.padded_in_features) != hidden_size
            or int(gu.out_features) != 2 * shared_inter
            or int(dn.out_features) != hidden_size
            or int(dn.padded_in_features) != shared_inter
        ):
            return None
        sh_gu_w = gu.weight.values
        sh_gu_s = gu.weight.scale_mma
        sh_down_w = dn.weight.values
        sh_down_s = dn.weight.scale_mma
        if (
            not sh_gu_w.is_cuda
            or not sh_down_w.is_cuda
            or sh_gu_w.device != dev
            or sh_down_w.device != dev
            or sh_gu_w.dtype != torch.float8_e4m3fn
            or sh_down_w.dtype != torch.float8_e4m3fn
            or tuple(sh_gu_w.shape) != (2 * shared_inter, hidden_size)
            or tuple(sh_down_w.shape) != (hidden_size, shared_inter)
            or not sh_gu_w.is_contiguous()
            or not sh_down_w.is_contiguous()
            or not _is_physical_scale_mma(
                sh_gu_s,
                expected_rows=2 * shared_inter,
                expected_cols=hidden_size,
                expected_groups=1,
                device=dev,
            )
            or not _is_physical_scale_mma(
                sh_down_s,
                expected_rows=hidden_size,
                expected_cols=shared_inter,
                expected_groups=1,
                device=dev,
            )
        ):
            return None

    # Validate router & correction biases.
    router_w = getattr(experts_container, "router", None)
    if (
        not isinstance(router_w, torch.Tensor)
        or not router_w.is_cuda
        or router_w.device != dev
        or router_w.dtype != torch.bfloat16
        or router_w.ndim != 2
        or int(router_w.shape[1]) != hidden_size
        or not router_w.is_contiguous()
    ):
        return None
    num_experts = int(router_w.shape[0])
    correction_bias = getattr(experts_container, "correction", None)
    image_bias = getattr(experts_container, "vision_correction", None) if has_image_mask else None
    bias_dtype = torch.float32
    for b_name, b_t in (("correction", correction_bias), ("vision_correction", image_bias)):
        del b_name
        if b_t is None:
            continue
        if (
            not isinstance(b_t, torch.Tensor)
            or not b_t.is_cuda
            or b_t.device != dev
            or b_t.dtype not in (torch.float32, torch.bfloat16)
            or tuple(b_t.shape) != (num_experts,)
            or not b_t.is_contiguous()
        ):
            return None
        bias_dtype = b_t.dtype
    if correction_bias is not None and image_bias is not None and correction_bias.dtype != image_bias.dtype:
        return None
    bias_is_bf16 = bias_dtype == torch.bfloat16

    # Validate residual / mHC / norm weights.
    residual = getattr(weights, "residual", None)
    if not isinstance(residual, dict):
        return None
    try:
        attn_fn = residual["hc_attn_fn"]
        attn_scale = residual["hc_attn_scale"]
        attn_bias = residual["hc_attn_base"]
        ffn_fn = residual["hc_ffn_fn"]
        ffn_scale = residual["hc_ffn_scale"]
        ffn_bias = residual["hc_ffn_base"]
        ffn_norm_w = residual["ffn_norm.weight"]
    except KeyError:
        return None
    for t in (attn_fn, attn_scale, attn_bias, ffn_fn, ffn_scale, ffn_bias, ffn_norm_w):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != dev or not t.is_contiguous():
            return None
    if (
        tuple(attn_fn.shape) != (24, 4 * hidden_size)
        or tuple(ffn_fn.shape) != (24, 4 * hidden_size)
        or attn_fn.dtype not in (torch.bfloat16, torch.float32)
        or ffn_fn.dtype != attn_fn.dtype
        or tuple(attn_scale.shape) != (3,)
        or tuple(ffn_scale.shape) != (3,)
        or attn_scale.dtype != torch.float32
        or ffn_scale.dtype != torch.float32
        or tuple(attn_bias.shape) != (24,)
        or tuple(ffn_bias.shape) != (24,)
        or attn_bias.dtype != torch.float32
        or ffn_bias.dtype != torch.float32
        or tuple(ffn_norm_w.shape) != (hidden_size,)
        or ffn_norm_w.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    fn_is_bf16 = attn_fn.dtype == torch.bfloat16
    norm_is_bf16 = ffn_norm_w.dtype == torch.bfloat16

    # Detect backend: TrellisMX P8 vs W4A8 MXFP4 (Dense or inline CSF).
    tmx = _inspect_trellismx_p8(
        experts_obj,
        tokens=tokens,
        hidden_size=hidden_size,
        top_k=top_k,
        device=dev,
        external_runtime=experts_container.experts.p8_runtime if offloaded else None,
        tiled=graph_tokens > tokens,
    )
    if offloaded and tmx is None:
        return None
    if tmx is not None:
        p8_input_mode, rp2_stride, fp16_route_output, p8_config, p8_attachment = tmx
        inter_local = int(p8_attachment.contract.intermediate_size)
        if int(p8_attachment.contract.num_experts) != num_experts:
            return None
        if not _b12x_decode_is_supported(
            dev,
            hidden_size=hidden_size,
            inter_local=inter_local,
            shared_inter=shared_inter,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            world_size=world_size,
            max_tokens=compile_max_tokens,
            backend="trellismx_p8",
        ):
            return None
        spec = PersistentDecodeSpec(
            backend="trellismx_p8",
            device=dev,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=num_experts,
            top_k=top_k,
            local_groups=local_groups,
            active_wo_groups=active_wo_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=shared_inter,
            world_size=world_size,
            rank=rank,
            max_tokens=tokens,
            compile_max_tokens=compile_max_tokens,
            weight_pack="trellismx_p8",
            csf_inline=False,
            transport=transport,
            mlp_transport=mlp_transport,
            wire_mode=eff_wire,
            num_banks=num_banks,
            shard_packs=shard_packs,
            fn_is_bf16=fn_is_bf16,
            norm_is_bf16=norm_is_bf16,
            bias_is_bf16=bias_is_bf16,
            score_func=score_func,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
            sinkhorn_iters=sinkhorn_iters,
            swiglu_limit=swiglu_limit,
            has_correction_bias=correction_bias is not None,
            has_image_bias=image_bias is not None,
            has_valid_tokens=bool(has_valid_tokens),
            fuse_inv_rope=bool(fuse_inv_rope),
            p8_input_mode=p8_input_mode,
            rp2_stride=rp2_stride,
            fp16_route_output=fp16_route_output,
            p8_config=p8_config,
        )
        tensors: dict[str, torch.Tensor | None] = {
            "wo_a_w": wo_a_w,
            "wo_a_s": wo_a_s,
            "wo_b_w": wo_b_w,
            "wo_b_s": wo_b_s,
            "attn_fn": attn_fn,
            "attn_scale": attn_scale,
            "attn_bias": attn_bias,
            "ffn_norm_w": ffn_norm_w,
            "ffn_fn": ffn_fn,
            "ffn_scale": ffn_scale,
            "ffn_bias": ffn_bias,
            "router_w": router_w,
            "correction_bias": correction_bias,
            "image_bias": image_bias,
            "sh_gu_w": sh_gu_w,
            "sh_gu_s": sh_gu_s,
            "sh_down_w": sh_down_w,
            "sh_down_s": sh_down_s,
            "w13_rp": None,
            "w13_sfb": None,
            "alpha13": None,
            "w2_rp": None,
            "w2_sfb": None,
            "alpha2": None,
        }
        return (spec, tensors, p8_attachment)

    # W4A8 MXFP4 path (Dense or inline 1-bit CSF).
    impl = getattr(experts_obj, "_impl", experts_obj)
    rep = getattr(impl, "representation", None)
    rep_val = None if rep is None else getattr(rep, "value", None)
    if rep is None or rep_val is None or getattr(rep, "quant_mode", None) != "w4a8_mx":
        return None
    if getattr(rep_val, "source_format", None) != "fp4_e8m0_k32":
        return None
    if getattr(rep_val, "w13_layout", None) not in ("w13", "w31"):
        return None
    if getattr(impl, "activation", None) != "silu":
        return None
    inter_local = int(getattr(rep_val, "intermediate_size", 0) or 0)
    if int(getattr(rep_val, "num_experts", 0) or 0) != num_experts:
        return None
    if int(getattr(rep_val, "hidden_size", 0) or 0) != hidden_size:
        return None
    if bool(getattr(rep_val, "n64_repack", False)) != (inter_local % 128 == 64):
        return None
    weight_pack = str(getattr(rep_val, "weight_pack", ""))
    if weight_pack not in ("canonical_presplit", "standard"):
        return None
    if not _b12x_decode_is_supported(
        dev,
        hidden_size=hidden_size,
        inter_local=inter_local,
        shared_inter=shared_inter,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        world_size=world_size,
        max_tokens=compile_max_tokens,
        backend="w4a8",
    ):
        return None

    w13_rp = getattr(rep_val, "w13_rp", None)
    w2_rp = getattr(rep_val, "w2_rp", None)
    alpha13 = getattr(impl, "w1_alphas", None)
    alpha2 = getattr(impl, "w2_alphas", None)
    if any(
        not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != dev or not t.is_contiguous()
        for t in (w13_rp, w2_rp, alpha13, alpha2)
    ):
        return None
    if mode == "draft":
        host_ranges = (
            (r.address, r.address + r.extent)
            for r in getattr(active_core_storage(), "host_regions", ())
            if not r.closed
        )
        if not _draft_experts_resident(w13_rp, w2_rp, host_ranges):
            return None
    if alpha13.dtype != torch.float32 or alpha2.dtype != torch.float32:
        return None

    csf_decoder = getattr(impl, "nvfp4_csf", None)
    if csf_decoder is not None:
        csf_bufs = _check_inline_csf_payloads(
            csf_decoder,
            num_experts=num_experts,
            hidden_size=hidden_size,
            inter_local=inter_local,
            device=dev,
        )
        if csf_bufs is None:
            return None
        w13_sfb, w2_sfb = csf_bufs
        csf_inline = True
    else:
        w13_sfb = getattr(rep_val, "w13_sfb", None)
        w2_sfb = getattr(rep_val, "w2_sfb", None)
        if any(
            not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != dev or not t.is_contiguous()
            for t in (w13_sfb, w2_sfb)
        ):
            return None
        csf_inline = False

    spec = PersistentDecodeSpec(
        backend="w4a8",
        device=dev,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=num_experts,
        top_k=top_k,
        local_groups=local_groups,
        active_wo_groups=active_wo_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=rank,
        max_tokens=tokens,
        compile_max_tokens=compile_max_tokens,
        weight_pack=weight_pack,
        csf_inline=csf_inline,
        transport=transport,
        mlp_transport=mlp_transport,
        wire_mode=eff_wire,
        num_banks=num_banks,
        shard_packs=shard_packs,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        bias_is_bf16=bias_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        has_correction_bias=correction_bias is not None,
        has_image_bias=image_bias is not None,
        has_valid_tokens=bool(has_valid_tokens),
        fuse_inv_rope=bool(fuse_inv_rope),
    )
    tensors = {
        "wo_a_w": wo_a_w,
        "wo_a_s": wo_a_s,
        "wo_b_w": wo_b_w,
        "wo_b_s": wo_b_s,
        "attn_fn": attn_fn,
        "attn_scale": attn_scale,
        "attn_bias": attn_bias,
        "ffn_norm_w": ffn_norm_w,
        "ffn_fn": ffn_fn,
        "ffn_scale": ffn_scale,
        "ffn_bias": ffn_bias,
        "router_w": router_w,
        "correction_bias": correction_bias,
        "image_bias": image_bias,
        "sh_gu_w": sh_gu_w,
        "sh_gu_s": sh_gu_s,
        "sh_down_w": sh_down_w,
        "sh_down_s": sh_down_s,
        "w13_rp": w13_rp,
        "w13_sfb": w13_sfb,
        "alpha13": alpha13,
        "w2_rp": w2_rp,
        "w2_sfb": w2_sfb,
        "alpha2": alpha2,
    }
    return (spec, tensors, None)


# ---------------------------------------------------------------------------
# Persistent pre-zeroed scratch management (never aliased by ScratchArena!)
# ---------------------------------------------------------------------------


def _compute_scratch_layout(
    spec: PersistentDecodeSpec,
    *,
    has_attn_fn: bool,
    run_ffn_fn: bool,
    max_tokens: int | None = None,
):
    eff_max_tokens = int(spec.max_tokens if max_tokens is None else max_tokens)
    if spec.backend == "trellismx_p8":
        return TrellisMXPreFfnKernel(
            hidden_size=spec.hidden_size,
            experts=spec.experts,
            top_k=spec.top_k,
            local_groups=spec.local_groups,
            rank_dim=spec.rank_dim,
            group_width=spec.group_width,
            shared_inter=spec.shared_inter,
            world_size=spec.world_size,
            rank=0,
            max_tokens=eff_max_tokens,
            transport=spec.transport,
            wire_mode=spec.wire_mode,
            p8_input_mode=spec.p8_input_mode,
            rp2_stride=spec.rp2_stride,
            has_token_scale=False,
            fuse_inv_rope=spec.fuse_inv_rope,
            fn_is_bf16=spec.fn_is_bf16,
            norm_is_bf16=spec.norm_is_bf16,
            score_func=spec.score_func,
            renormalize=spec.renormalize,
            has_correction_bias=spec.has_correction_bias,
            has_image_bias=spec.has_image_bias,
            has_valid_tokens=spec.has_valid_tokens,
            bias_is_bf16=spec.bias_is_bf16,
            rms_eps=spec.rms_eps,
            hc_eps=spec.hc_eps,
            norm_eps=spec.norm_eps,
            sinkhorn_iters=spec.sinkhorn_iters,
            num_banks=spec.num_banks,
        ).scratch_layout()
    return W4A8DecodeLayerKernel(
        hidden_size=spec.hidden_size,
        inter_local=spec.inter_local,
        experts=spec.experts,
        top_k=spec.top_k,
        local_groups=spec.local_groups,
        rank_dim=spec.rank_dim,
        group_width=spec.group_width,
        shared_inter=spec.shared_inter,
        world_size=spec.world_size,
        rank=0,
        max_tokens=eff_max_tokens,
        weight_pack=spec.weight_pack,
        csf_inline=spec.csf_inline,
        transport=spec.transport,
        wire_mode=spec.wire_mode,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        fuse_inv_rope=spec.fuse_inv_rope,
        fn_is_bf16=spec.fn_is_bf16,
        norm_is_bf16=spec.norm_is_bf16,
        score_func=spec.score_func,
        renormalize=spec.renormalize,
        has_correction_bias=spec.has_correction_bias,
        has_image_bias=spec.has_image_bias,
        has_valid_tokens=spec.has_valid_tokens,
        bias_is_bf16=spec.bias_is_bf16,
        rms_eps=spec.rms_eps,
        hc_eps=spec.hc_eps,
        norm_eps=spec.norm_eps,
        sinkhorn_iters=spec.sinkhorn_iters,
        swiglu_limit=spec.swiglu_limit,
        num_banks=spec.num_banks,
    ).scratch_layout()


def _scratch_layout_key(backend: str, layout) -> tuple:
    if backend == "w4a8":
        return (
            backend,
            int(layout.sync_bytes),
            int(layout.sync_cnt_off),
            int(layout.sync_sense_off),
            int(layout.sync_tree_off),
            int(layout.epoch_word_off),
            int(layout.wo_splitk_flags_off),
            int(layout.wo_tile_ready_off),
            int(layout.fn0_arrive_off),
            int(layout.fn1_arrive_off),
            int(layout.router_counter_off),
            int(layout.sh_fc1_splitk_flags_off),
            int(layout.fc1_splitk_flags_off),
            int(layout.fc2_tile_arrive_off),
            int(layout.mlp_tile_pushed_off),
            int(layout.ffn_dag_ctrl_off),
            int(layout.fc1_exp_cnt_off),
            int(layout.fc1_exp_sense_off),
        )
    return (backend, tuple(getattr(layout, f.name) for f in fields(layout)))


def _allocate_persistent_scratch(
    backend: str,
    layout,
    device: torch.device,
    *,
    local_pool: dict[tuple, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Allocate (or reuse) a pre-zeroed persistent scratch tensor isolated from ScratchArena.

    For ``backend == "w4a8"``, only the tiny self-resetting control/barrier region
    (``layout.sync_bytes``, ~200-310 KiB) is kept persistent while all activation
    and split-K intermediates (``layout.work_bytes``) are allocated transiently in
    ``__call__`` from PyTorch's shared CUDA graph pool.
    """
    dev = torch.device(device)
    alloc_bytes = int(layout.sync_bytes) if backend == "w4a8" else int(layout.total_bytes)
    key = (dev.type, dev.index, _scratch_layout_key(backend, layout))
    storage = active_core_storage()
    if storage is not None and dev.type == "cuda":
        by_key = _CORE_PERSISTENT_SCRATCH.setdefault(storage, {})
        cached = by_key.get(key)
        if cached is not None:
            return cached
        buf = persistent_zeros((alloc_bytes,), torch.uint8, dev)
        if backend == "trellismx_p8":
            init_trellismx_decode_scratch(buf, layout)
        else:
            init_w4a8_decode_scratch(buf, layout)
        by_key[key] = buf
        return buf
    if local_pool is not None and key in local_pool:
        return local_pool[key]
    buf = torch.zeros((alloc_bytes,), dtype=torch.uint8, device=dev)
    if backend == "trellismx_p8":
        init_trellismx_decode_scratch(buf, layout)
    else:
        init_w4a8_decode_scratch(buf, layout)
    if local_pool is not None:
        local_pool[key] = buf
    return buf


# ---------------------------------------------------------------------------
# Ignition AOT-compatible custom ops (with register_fake + handle dispatch)
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "flare::persistent_w4a8_decode_layer",
    mutates_args=(
        "scratch",
        "work_scratch",
        "resid_out",
        "next_pre_mix",
        "next_y_norm",
        "next_y_fp8",
        "next_y_sf_rows",
        "next_y_sf_mma",
        "stream_mean",
        "head_hidden",
    ),
)
def _persistent_w4a8_decode_layer_op(
    attn_out: torch.Tensor,
    resid_in: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    token_scale: torch.Tensor | None,
    attn_post_in: torch.Tensor | None,
    attn_comb_in: torch.Tensor | None,
    attn_pre_in: torch.Tensor | None,
    ffn_post_in: torch.Tensor | None,
    ffn_comb_in: torch.Tensor | None,
    scratch: torch.Tensor,
    work_scratch: torch.Tensor,
    resid_out: torch.Tensor,
    next_pre_mix: torch.Tensor,
    next_y_norm: torch.Tensor | None,
    next_y_fp8: torch.Tensor | None,
    next_y_sf_rows: torch.Tensor | None,
    next_y_sf_mma: torch.Tensor | None,
    stream_mean: torch.Tensor | None,
    head_hidden: torch.Tensor | None,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    owner = _PERSISTENT_DECODE_OWNERS[int(handle)]
    owner.run_eager(
        attn_out=attn_out,
        resid_in=resid_in,
        positions=positions,
        cos_sin=cos_sin,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        token_scale=token_scale,
        attn_post_in=attn_post_in,
        attn_comb_in=attn_comb_in,
        attn_pre_in=attn_pre_in,
        ffn_post_in=ffn_post_in,
        ffn_comb_in=ffn_comb_in,
        scratch=scratch,
        work_scratch=work_scratch,
        p8_scratch=None,
        resid_out=resid_out,
        next_pre_mix=next_pre_mix,
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        stream_mean=stream_mean,
        head_hidden=head_hidden,
    )


@_persistent_w4a8_decode_layer_op.register_fake
def _fake_persistent_w4a8_decode_layer_op(
    attn_out,
    resid_in,
    positions,
    cos_sin,
    image_mask,
    num_valid_tokens,
    token_scale,
    attn_post_in,
    attn_comb_in,
    attn_pre_in,
    ffn_post_in,
    ffn_comb_in,
    scratch,
    work_scratch,
    resid_out,
    next_pre_mix,
    next_y_norm,
    next_y_fp8,
    next_y_sf_rows,
    next_y_sf_mma,
    stream_mean,
    head_hidden,
    dependencies,
    handle,
):
    pass


def _tiered_ffn_views(layout, scratch: torch.Tensor, rows: int, hidden: int, route_bytes: int):
    # Stage 1 leaves the router input in BF16. WO split-K partials are dead
    # here, so cold waves can accumulate raw routes there.
    normalized = scratch.narrow(0, layout.y_ffn_norm_off, rows * hidden * 2)
    if layout.wo_splitk_off + route_bytes > layout.wo_local_off:
        raise ValueError("persistent P8 routes exceed the WO split-K workspace")
    routes = scratch.narrow(0, layout.wo_splitk_off, route_bytes)
    return normalized.view(torch.bfloat16).view(rows, hidden), routes


def _store_mma_tile(dst: torch.Tensor, tile: torch.Tensor, start: int, rows: int) -> None:
    # MMA scales interleave four 32-row groups in each 128-row block.
    dst[..., :rows, start // _TIERED_TILE_ROWS, :].copy_(tile[..., :rows, 0, :])


@torch.library.custom_op(
    "flare::persistent_trellismx_decode_layer",
    mutates_args=(
        "scratch",
        "p8_scratch",
        "tiered_dir",
        "pred_tok",
        "resid_out",
        "next_pre_mix",
        "next_y_norm",
        "next_y_fp8",
        "next_y_sf_rows",
        "next_y_sf_mma",
        "stream_mean",
        "head_hidden",
    ),
)
def _persistent_trellismx_decode_layer_op(
    attn_out: torch.Tensor,
    resid_in: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    token_scale: torch.Tensor | None,
    ffn_post_in: torch.Tensor | None,
    ffn_comb_in: torch.Tensor | None,
    scratch: torch.Tensor,
    p8_scratch: torch.Tensor,
    resid_out: torch.Tensor,
    next_pre_mix: torch.Tensor,
    next_y_norm: torch.Tensor | None,
    next_y_fp8: torch.Tensor | None,
    next_y_sf_rows: torch.Tensor | None,
    next_y_sf_mma: torch.Tensor | None,
    stream_mean: torch.Tensor | None,
    head_hidden: torch.Tensor | None,
    dependencies: list[torch.Tensor],
    handle: int,
    tiered_dir: torch.Tensor | None = None,
    pred_tok: torch.Tensor | None = None,
    has_draft_ctx: bool = False,
) -> None:
    del dependencies, pred_tok
    owner = _PERSISTENT_DECODE_OWNERS[int(handle)]
    m = resid_in.shape[0]
    block = m if tiered_dir is None else _TIERED_TILE_ROWS
    mma = next_y_sf_mma
    if m > block and mma is not None:
        mma = torch.empty_like(mma)
    for start in range(0, m, block):
        rows = min(block, m - start)
        sl = slice(start, start + rows)
        valid = num_valid_tokens
        if m > block and valid is not None:
            valid = (valid - start).clamp_(0, rows)

        def tile(t):
            return t if t is None or m <= block else t[sl]

        owner.run_eager(
            attn_out=tile(attn_out),
            resid_in=tile(resid_in),
            positions=tile(positions),
            cos_sin=cos_sin,
            image_mask=tile(image_mask),
            num_valid_tokens=valid,
            token_scale=tile(token_scale),
            attn_post_in=None,
            attn_comb_in=None,
            attn_pre_in=None,
            ffn_post_in=tile(ffn_post_in),
            ffn_comb_in=tile(ffn_comb_in),
            scratch=scratch,
            work_scratch=None,
            p8_scratch=p8_scratch,
            resid_out=tile(resid_out),
            next_pre_mix=tile(next_pre_mix),
            next_y_norm=tile(next_y_norm),
            next_y_fp8=tile(next_y_fp8),
            next_y_sf_rows=None if next_y_sf_rows is None else next_y_sf_rows[:, sl],
            next_y_sf_mma=mma,
            stream_mean=tile(stream_mean),
            head_hidden=tile(head_hidden),
            has_draft_ctx=has_draft_ctx,
        )
        if mma is not next_y_sf_mma:
            _store_mma_tile(next_y_sf_mma, mma, start, rows)


@_persistent_trellismx_decode_layer_op.register_fake
def _fake_persistent_trellismx_decode_layer_op(
    attn_out,
    resid_in,
    positions,
    cos_sin,
    image_mask,
    num_valid_tokens,
    token_scale,
    ffn_post_in,
    ffn_comb_in,
    scratch,
    p8_scratch,
    resid_out,
    next_pre_mix,
    next_y_norm,
    next_y_fp8,
    next_y_sf_rows,
    next_y_sf_mma,
    stream_mean,
    head_hidden,
    dependencies,
    handle,
    tiered_dir=None,
    pred_tok=None,
    has_draft_ctx=False,
):
    pass


# ---------------------------------------------------------------------------
# PreparedPersistentDecodeLayer
# ---------------------------------------------------------------------------


class PreparedPersistentDecodeLayer:
    """Prepared SM120 persistent post-attention decode layer (W4A8 MXFP4 or TrellisMX P8)."""

    def __init__(
        self,
        spec: PersistentDecodeSpec,
        tensors: dict[str, torch.Tensor | None],
        *,
        runtime,
        p8_attachment=None,
        tiered_experts=None,
        epilogue_mode: int = EPILOGUE_POST_ONLY,
        has_attn_fn: bool = True,
        run_ffn_fn: bool = True,
        write_stream_mean: bool = False,
        has_token_scale: bool = False,
        emit_next_mxfp8: bool = False,
        next_norm_w: torch.Tensor | None = None,
    ) -> None:
        if spec.backend == "trellismx_p8" and not has_attn_fn:
            raise ValueError("TrellisMXPreFfnKernel requires has_attn_fn=True")
        self.spec = spec
        self.backend = spec.backend
        self.device = spec.device
        self.hidden_size = spec.hidden_size
        self.inter_local = spec.inter_local
        self.experts = spec.experts
        self.top_k = spec.top_k
        self.local_groups = spec.local_groups
        self.active_wo_groups = spec.active_wo_groups
        self.rank_dim = spec.rank_dim
        self.group_width = spec.group_width
        self.shared_inter = spec.shared_inter
        self.world_size = spec.world_size
        self.rank = spec.rank
        self.max_tokens = spec.max_tokens
        self.compile_max_tokens = int(spec.compile_max_tokens)
        self.weight_pack = spec.weight_pack
        self.csf_inline = spec.csf_inline
        self.transport = spec.transport
        self.mlp_transport = spec.mlp_transport
        self.wire_mode = spec.wire_mode
        self.num_banks = spec.num_banks
        self.shard_packs = spec.shard_packs
        self.fn_is_bf16 = spec.fn_is_bf16
        self.norm_is_bf16 = spec.norm_is_bf16
        self.norm_dtype = torch.bfloat16 if spec.norm_is_bf16 else torch.float32
        self.bias_is_bf16 = spec.bias_is_bf16
        self.score_func = spec.score_func
        self.renormalize = spec.renormalize
        self.routed_scaling_factor = spec.routed_scaling_factor
        self.rms_eps = spec.rms_eps
        self.hc_eps = spec.hc_eps
        self.norm_eps = spec.norm_eps
        self.sinkhorn_iters = spec.sinkhorn_iters
        self.swiglu_limit = spec.swiglu_limit
        self.has_correction_bias = spec.has_correction_bias
        self.has_image_bias = spec.has_image_bias
        self.has_valid_tokens = spec.has_valid_tokens
        self.fuse_inv_rope = spec.fuse_inv_rope
        self.p8_input_mode = spec.p8_input_mode
        self.rp2_stride = spec.rp2_stride
        self.fp16_route_output = spec.fp16_route_output
        self.p8_config = spec.p8_config

        # Epilogue / linking attributes (may be refined by link_persistent_decode_layers before declare_plans).
        self.epilogue_mode = int(epilogue_mode)
        self.has_attn_fn = bool(has_attn_fn)
        self.run_ffn_fn = bool(run_ffn_fn)
        self.write_stream_mean = bool(write_stream_mean)
        self.has_token_scale = bool(has_token_scale)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8 and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN)

        # Static weight tensors (recorded for Ignition numeric/weight provenance tracking).
        self.wo_a_w = tensors["wo_a_w"]
        self.wo_a_s = tensors["wo_a_s"]
        self.wo_b_w = tensors["wo_b_w"]
        self.wo_b_s = tensors["wo_b_s"]
        self.attn_fn = tensors["attn_fn"]
        self.attn_scale = tensors["attn_scale"]
        self.attn_bias = tensors["attn_bias"]
        self.ffn_norm_w = tensors["ffn_norm_w"]
        self.ffn_fn = tensors["ffn_fn"]
        self.ffn_scale = tensors["ffn_scale"]
        self.ffn_bias = tensors["ffn_bias"]
        self.router_w = tensors["router_w"]
        self.correction_bias = tensors["correction_bias"]
        self.image_bias = tensors["image_bias"]
        self.sh_gu_w = tensors["sh_gu_w"]
        self.sh_gu_s = tensors["sh_gu_s"]
        self.sh_down_w = tensors["sh_down_w"]
        self.sh_down_s = tensors["sh_down_s"]
        self.w13_rp = tensors["w13_rp"]
        self.w13_sfb = tensors["w13_sfb"]
        self.alpha13 = tensors["alpha13"]
        self.w2_rp = tensors["w2_rp"]
        self.w2_sfb = tensors["w2_sfb"]
        self.alpha2 = tensors["alpha2"]
        self.next_norm_w = next_norm_w

        for t in (
            self.wo_a_w,
            self.wo_a_s,
            self.wo_b_w,
            self.wo_b_s,
            self.attn_fn,
            self.attn_scale,
            self.attn_bias,
            self.ffn_norm_w,
            self.ffn_fn,
            self.ffn_scale,
            self.ffn_bias,
            self.router_w,
            self.correction_bias,
            self.image_bias,
            self.sh_gu_w,
            self.sh_gu_s,
            self.sh_down_w,
            self.sh_down_s,
            self.w13_rp,
            self.w13_sfb,
            self.alpha13,
            self.w2_rp,
            self.w2_sfb,
            self.alpha2,
            self.next_norm_w,
        ):
            if t is not None:
                record_numeric_tensor(t)

        # Runtime & preparation state (stripped in __getstate__ for clean forward_metadata pickling).
        self.runtime = runtime
        self._p8_attachment = p8_attachment
        self._tiered_experts = tiered_experts
        # The predictor and directory ops use these two tensors to order updates.
        tiered = None if tiered_experts is None else tiered_experts.runtime
        self.tiered_dir = None if tiered is None else tiered.dir_meta
        self.pred_tok = None if tiered is None else tiered.feat_scratch
        self.plan: Plan | None = None
        self._declared = False
        self._runners: dict[tuple[bool, int], object] = {}
        self.layout = _compute_scratch_layout(
            self.spec,
            has_attn_fn=self.has_attn_fn,
            run_ffn_fn=self.run_ffn_fn,
            max_tokens=self.compile_max_tokens,
        )
        self.scratch: torch.Tensor | None = None
        self.work_scratch_nbytes: int = 0
        self.p8_scratch: torch.Tensor | None = None
        self.p8_scratch_nbytes: int = 0
        self._l2_configured_key: tuple[int, int, int] | None = None

        # Handle attribute matching Ignition AOT's unbacked-source `.*handle` rule.
        self.handle = next(_PERSISTENT_DECODE_HANDLES)
        _PERSISTENT_DECODE_OWNERS[self.handle] = self

    def __getstate__(self):
        state = dict(self.__dict__)
        state["runtime"] = None
        state["_p8_attachment"] = None
        state["_tiered_experts"] = None
        state["plan"] = None
        state["_runners"] = {}
        state["_l2_configured_key"] = None
        return state

    def __setstate__(self, state):
        # Unpickled guard/cache snapshots have no live runtime or compiled runners;
        # keep the handle number without overwriting the live owner in _PERSISTENT_DECODE_OWNERS.
        self.__dict__.update(state)

    def configure_epilogue(
        self,
        *,
        epilogue_mode: int,
        next_norm_w: torch.Tensor | None = None,
        emit_next_mxfp8: bool = False,
        write_stream_mean: bool = False,
    ) -> None:
        """Update epilogue / aux-capture linking before ``declare_plans``."""
        if self._declared:
            raise RuntimeError("cannot reconfigure persistent decode epilogue after plan declaration")
        self.epilogue_mode = int(epilogue_mode)
        self.write_stream_mean = bool(write_stream_mean)
        self.emit_next_mxfp8 = bool(
            emit_next_mxfp8 and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
        )
        if self.epilogue_mode != EPILOGUE_POST_ONLY:
            if next_norm_w is None:
                raise ValueError(f"epilogue_mode={self.epilogue_mode} requires next_norm_w")
            if (
                not isinstance(next_norm_w, torch.Tensor)
                or next_norm_w.device != self.device
                or next_norm_w.dtype != self.norm_dtype
                or tuple(next_norm_w.shape) != (self.hidden_size,)
                or not next_norm_w.is_contiguous()
            ):
                raise ValueError("next_norm_w must match persistent decode hidden_size, device, and norm dtype")
            record_numeric_tensor(next_norm_w)
            self.next_norm_w = next_norm_w
        else:
            self.next_norm_w = None

    def _lamport_phases(self) -> tuple[tuple[bool, int], ...]:
        return ((False, 0),) if self.world_size == 1 else ((False, 0), (True, 0), (True, 1))

    def _w4a8_kwargs(self, cfg: PersistentDecodePlanConfig, *, device_slot_selection: bool, slot_bias: int) -> dict:
        mlp_transport, _ = resolve_tile_ar_transport(
            self.compile_max_tokens,
            self.world_size,
            wire_mode=self.wire_mode,
            transport_override=("bypass" if cfg.transport == "bypass" else None),
            kind="mlp",
        )
        return {
            "hidden_size": self.hidden_size,
            "inter_local": self.inter_local,
            "experts": self.experts,
            "top_k": self.top_k,
            "local_groups": self.local_groups,
            "rank_dim": self.rank_dim,
            "group_width": self.group_width,
            "shared_inter": self.shared_inter,
            "world_size": self.world_size,
            "rank": self.rank,
            "max_tokens": self.compile_max_tokens,
            "weight_pack": self.weight_pack,
            "csf_inline": self.csf_inline,
            "transport": cfg.transport,
            "mlp_transport": mlp_transport,
            "wire_mode": self.wire_mode,
            "epilogue_mode": self.epilogue_mode,
            "has_attn_fn": self.has_attn_fn,
            "run_ffn_fn": self.run_ffn_fn,
            "write_stream_mean": self.write_stream_mean,
            "has_token_scale": self.has_token_scale,
            "fuse_inv_rope": self.fuse_inv_rope,
            "fn_is_bf16": self.fn_is_bf16,
            "norm_is_bf16": self.norm_is_bf16,
            "score_func": self.score_func,
            "renormalize": self.renormalize,
            "has_correction_bias": self.has_correction_bias,
            "has_image_bias": self.has_image_bias,
            "has_valid_tokens": self.has_valid_tokens,
            "bias_is_bf16": self.bias_is_bf16,
            "rms_eps": self.rms_eps,
            "hc_eps": self.hc_eps,
            "norm_eps": self.norm_eps,
            "sinkhorn_iters": self.sinkhorn_iters,
            "swiglu_limit": self.swiglu_limit,
            "emit_next_mxfp8": self.emit_next_mxfp8,
            "device_slot_selection": bool(device_slot_selection),
            "slot_bias": int(slot_bias) & 1 if device_slot_selection else 0,
            "num_banks": self.num_banks,
            "ffn_only": False,
            "use_pdl": bool(cfg.use_pdl),
        }

    def _trellismx_pre_kwargs(
        self, cfg: PersistentDecodePlanConfig, *, device_slot_selection: bool, slot_bias: int
    ) -> dict:
        return {
            "hidden_size": self.hidden_size,
            "experts": self.experts,
            "top_k": self.top_k,
            "local_groups": self.local_groups,
            "rank_dim": self.rank_dim,
            "group_width": self.group_width,
            "shared_inter": self.shared_inter,
            "world_size": self.world_size,
            "rank": self.rank,
            "max_tokens": self.compile_max_tokens,
            "transport": cfg.transport,
            "wire_mode": self.wire_mode,
            "p8_input_mode": self.p8_input_mode,
            "rp2_stride": self.rp2_stride,
            "has_token_scale": self.has_token_scale,
            "fuse_inv_rope": self.fuse_inv_rope,
            "fn_is_bf16": self.fn_is_bf16,
            "norm_is_bf16": self.norm_is_bf16,
            "score_func": self.score_func,
            "renormalize": self.renormalize,
            "has_correction_bias": self.has_correction_bias,
            "has_image_bias": self.has_image_bias,
            "has_valid_tokens": self.has_valid_tokens,
            "bias_is_bf16": self.bias_is_bf16,
            "rms_eps": self.rms_eps,
            "hc_eps": self.hc_eps,
            "norm_eps": self.norm_eps,
            "sinkhorn_iters": self.sinkhorn_iters,
            "swiglu_limit": self.swiglu_limit,
            "device_slot_selection": bool(device_slot_selection),
            "slot_bias": int(slot_bias) & 1 if device_slot_selection else 0,
            "num_banks": self.num_banks,
            "use_pdl": bool(cfg.use_pdl),
        }

    def _trellismx_post_kwargs(
        self, cfg: PersistentDecodePlanConfig, *, device_slot_selection: bool, slot_bias: int
    ) -> dict:
        mlp_transport, mlp_wire = resolve_tile_ar_transport(
            self.compile_max_tokens,
            self.world_size,
            wire_mode=self.wire_mode,
            transport_override=("bypass" if cfg.transport == "bypass" else None),
            kind="mlp",
        )
        return {
            "hidden_size": self.hidden_size,
            "experts": self.experts,
            "top_k": self.top_k,
            "local_groups": self.local_groups,
            "rank_dim": self.rank_dim,
            "shared_inter": self.shared_inter,
            "world_size": self.world_size,
            "rank": self.rank,
            "max_tokens": self.compile_max_tokens,
            "fp16_route_output": self.fp16_route_output,
            "transport": mlp_transport,
            "wire_mode": mlp_wire,
            "epilogue_mode": self.epilogue_mode,
            "run_ffn_fn": self.run_ffn_fn,
            "write_stream_mean": self.write_stream_mean,
            "fn_is_bf16": self.fn_is_bf16,
            "norm_is_bf16": self.norm_is_bf16,
            "rms_eps": self.rms_eps,
            "hc_eps": self.hc_eps,
            "norm_eps": self.norm_eps,
            "sinkhorn_iters": self.sinkhorn_iters,
            "emit_next_mxfp8": self.emit_next_mxfp8,
            "device_slot_selection": bool(device_slot_selection),
            "slot_bias": int(slot_bias) & 1 if device_slot_selection else 0,
            "num_banks": self.num_banks,
            "use_pdl": bool(cfg.use_pdl),
        }

    def declare_plans(
        self,
        session,
        *,
        workspace,
        name: str,
        local_scratch_pool: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        """Declare compile jobs & memory requirements on ``PreparationSession``."""
        if self._declared:
            return
        self._declared = True
        self.layout = _compute_scratch_layout(
            self.spec,
            has_attn_fn=self.has_attn_fn,
            run_ffn_fn=self.run_ffn_fn,
            max_tokens=self.compile_max_tokens,
        )
        self.scratch = _allocate_persistent_scratch(
            self.backend, self.layout, self.device, local_pool=local_scratch_pool
        )
        p8_att = self._p8_attachment
        p8_backend_id = "" if p8_att is None else str(p8_att.backend.identity)
        p8_options_id = "" if p8_att is None else str(p8_att.options.identity)

        query = PersistentDecodePlanQuery(
            backend=self.backend,
            hidden_size=self.hidden_size,
            inter_local=self.inter_local,
            experts=self.experts,
            top_k=self.top_k,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            group_width=self.group_width,
            shared_inter=self.shared_inter,
            world_size=self.world_size,
            max_tokens=(
                self.compile_max_tokens if self.backend == "w4a8" else self.max_tokens
            ),
            weight_pack=self.weight_pack,
            csf_inline=self.csf_inline,
            wire_mode=self.wire_mode,
            mlp_transport=self.mlp_transport,
            epilogue_mode=self.epilogue_mode,
            has_attn_fn=self.has_attn_fn,
            run_ffn_fn=self.run_ffn_fn,
            write_stream_mean=self.write_stream_mean,
            has_token_scale=self.has_token_scale,
            fuse_inv_rope=self.fuse_inv_rope,
            fn_is_bf16=self.fn_is_bf16,
            norm_is_bf16=self.norm_is_bf16,
            score_func=self.score_func,
            renormalize=self.renormalize,
            has_correction_bias=self.has_correction_bias,
            has_image_bias=self.has_image_bias,
            has_valid_tokens=self.has_valid_tokens,
            bias_is_bf16=self.bias_is_bf16,
            rms_eps=self.rms_eps,
            hc_eps=self.hc_eps,
            norm_eps=self.norm_eps,
            sinkhorn_iters=self.sinkhorn_iters,
            swiglu_limit=self.swiglu_limit,
            emit_next_mxfp8=self.emit_next_mxfp8,
            num_banks=self.num_banks,
            p8_input_mode=self.p8_input_mode,
            rp2_stride=self.rp2_stride,
            fp16_route_output=self.fp16_route_output,
            p8_backend_identity=p8_backend_id,
            p8_options_identity=p8_options_id,
        )
        race_p8_rp2 = (
            self.backend == "trellismx_p8"
            and self._tiered_experts is None
            and self.p8_input_mode == "rp2"
            and p8_att is not None
            and self.p8_config is not None
        )

        def _effective_p8_config(cfg: PersistentDecodePlanConfig):
            if not race_p8_rp2:
                return self.p8_config
            return replace(
                self.p8_config,
                fc1_warps=int(cfg.p8_fc1_warps),
                fc1_pipeline_stages=int(cfg.p8_fc1_stages),
            )

        fixed_cfg = PersistentDecodePlanConfig(
            transport=self.transport,
            use_pdl=True,
            p8_fc1_warps=(
                int(getattr(self.p8_config, "fc1_warps", 4))
                if self.p8_config is not None
                else 4
            ),
            p8_fc1_stages=(
                int(getattr(self.p8_config, "fc1_pipeline_stages", 2))
                if self.p8_config is not None
                else 2
            ),
        )
        phases = self._lamport_phases()
        scratch_key = (
            "decode.persistent_scratch",
            self.device.index,
            _scratch_layout_key(self.backend, self.layout),
        )
        scratch_bytes = (
            int(self.layout.sync_bytes)
            if self.backend == "w4a8"
            else int(self.layout.total_bytes)
        )

        def _compile_jobs(cfg: PersistentDecodePlanConfig, _device) -> tuple[CompileJob, ...]:
            # Runtime rank & slot_mode mean all ranks and Lamport phases share ONE cubin!
            jobs: list[CompileJob] = []
            if self.backend == "trellismx_p8":
                pre_kw = self._trellismx_pre_kwargs(
                    cfg, device_slot_selection=True, slot_bias=0
                )
                pre_kw["rank"] = 0
                post_kw = self._trellismx_post_kwargs(
                    cfg, device_slot_selection=True, slot_bias=0
                )
                post_kw["rank"] = 0
                jobs.append(
                    CompileJob.create(
                        "b12x.decode._trellismx_layer:compile_trellismx_decode_pre_ffn",
                        CompileJob.DEVICE_ORDINAL,
                        **pre_kw,
                    )
                )
                jobs.append(
                    CompileJob.create(
                        "b12x.decode._trellismx_layer:compile_trellismx_decode_post_ffn",
                        CompileJob.DEVICE_ORDINAL,
                        **post_kw,
                    )
                )
                if p8_att is not None:
                    jobs.extend(
                        p8_att.compile_jobs(self.max_tokens, _effective_p8_config(cfg))
                    )
            else:
                w4_kw = self._w4a8_kwargs(
                    cfg, device_slot_selection=True, slot_bias=0
                )
                w4_kw["rank"] = 0
                jobs.append(
                    CompileJob.create(
                        "b12x.decode._w4a8_layer:compile_w4a8_decode_layer",
                        CompileJob.DEVICE_ORDINAL,
                        **w4_kw,
                    )
                )
            return tuple(jobs)

        def _memory_requirements(cfg: PersistentDecodePlanConfig, _device) -> MemoryRequirements:
            persistent_entries = [PersistentMemory(scratch_key, scratch_bytes, scratch_bytes)]
            scratch_specs: tuple = ()
            if self.backend == "trellismx_p8" and p8_att is not None:
                scratch_specs = p8_att.runtime.scratch_specs(
                    self.device, self.max_tokens, config=_effective_p8_config(cfg)
                )
                persistent_entries.append(
                    PersistentMemory(
                        ("moe.trellismx_p8", p8_att.backend.identity, p8_att.token),
                        int(p8_att.resident_nbytes),
                        int(p8_att.resident_nbytes),
                    )
                )
            return MemoryRequirements(scratch=scratch_specs, persistent=tuple(persistent_entries))

        def _materialize(selection, device):
            ordinal = int(device.ordinal)
            cfg = fixed_cfg if selection is None else selection.config
            eff_p8 = _effective_p8_config(cfg)
            runners: dict[tuple[bool, int], object] = {}
            if self.backend == "trellismx_p8":
                for dev_sel, bias in phases:
                    pre_r = compile_trellismx_decode_pre_ffn(
                        ordinal,
                        **self._trellismx_pre_kwargs(
                            cfg, device_slot_selection=dev_sel, slot_bias=bias
                        ),
                    )
                    post_r = compile_trellismx_decode_post_ffn(
                        ordinal,
                        **self._trellismx_post_kwargs(
                            cfg, device_slot_selection=dev_sel, slot_bias=bias
                        ),
                    )
                    load_programs(pre_r)
                    load_programs(post_r)
                    if hasattr(pre_r, "_refresh_measured_bpsm"):
                        pre_r._refresh_measured_bpsm()
                    if hasattr(post_r, "_refresh_measured_bpsm"):
                        post_r._refresh_measured_bpsm()
                    runners[(dev_sel, bias)] = (pre_r, post_r)
                if p8_att is not None:
                    from b12x.moe._shared.p8.plan import launch_spec

                    factory = p8_att.programs[0]
                    p8_spec = launch_spec(p8_att.program_spec(), eff_p8)
                    programs = CompileJob.create(
                        factory, p8_spec, int(self.max_tokens), int(ordinal)
                    ).invoke()
                    load_programs(programs)
                    p8_att.runtime.install_compiled_programs(
                        programs, int(self.max_tokens), eff_p8
                    )
            else:
                for dev_sel, bias in phases:
                    runner = compile_w4a8_decode_layer(
                        ordinal,
                        **self._w4a8_kwargs(
                            cfg, device_slot_selection=dev_sel, slot_bias=bias
                        ),
                    )
                    load_programs(runner)
                    if hasattr(runner, "_refresh_measured_bpsm"):
                        runner._refresh_measured_bpsm()
                    runners[(dev_sel, bias)] = runner
            return _PreparedPersistentState(runners=runners, p8_config=eff_p8)

        self.plan = Plan(
            contract=PERSISTENT_DECODE_TUNING,
            query=query,
            invocation=FrozenMapping({"epilogue_mode": self.epilogue_mode}),
            _compile_jobs=_compile_jobs,
            _memory_requirements=_memory_requirements,
            _materialize=_materialize,
            override=None if race_p8_rp2 else fixed_cfg,
            _device=self.device,
        )

        def _prepare_call(_state):
            # Persistent scratch stays owned by the plan; private benchmark fixtures do not.
            return PreparedCall(run=lambda: None, owners=(self.scratch,))

        def _benchmark_call(state: _PreparedPersistentState):
            eff_p8 = state.p8_config
            p8_specs = p8_att.runtime.scratch_specs(
                self.device, self.max_tokens, config=eff_p8
            )
            nbytes = int(p8_specs[0].nbytes)
            m = int(self.max_tokens)

            def _make_p8_bench_inputs():
                gen = torch.Generator(device="cpu")
                gen.manual_seed(0x5EED + m * 31 + self.experts)
                logits = torch.randn(
                    (m, self.experts), generator=gen, dtype=torch.float32
                )
                ti = (
                    torch.topk(logits, self.top_k, dim=-1)
                    .indices.to(device=self.device, dtype=torch.int32)
                    .contiguous()
                )
                tw = torch.full(
                    (m, self.top_k),
                    1.0 / float(self.top_k),
                    dtype=torch.float32,
                    device=self.device,
                )
                scratch = torch.zeros(
                    (nbytes,), dtype=torch.uint8, device=self.device
                )
                return tw, ti, scratch

            tw, ti, bench_scratch = benchmark_resource(
                session,
                (
                    "decode.persistent_p8_bench",
                    self.device.index,
                    m,
                    self.experts,
                    self.top_k,
                    nbytes,
                ),
                _make_p8_bench_inputs,
            )
            return PreparedCall(
                run=lambda: p8_att.runtime.run_routed_fc1_fc2(
                    tw,
                    ti,
                    scratch=bench_scratch,
                    config=eff_p8,
                    prepacked_input=True,
                ),
                produce=bench_scratch.zero_,
                output=bench_scratch,
                owners=(tw, ti, bench_scratch),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call if race_p8_rp2 else None,
                ),
            ),
        )

        def _finalize():
            prepared = self.plan.prepared
            prepared_state = None if prepared is None else prepared.state
            if prepared_state is None:
                from b12x.preparation.types import require_prepared

                prepared_state = require_prepared(
                    self.plan, "decode.persistent", self.device
                )
            if isinstance(prepared_state, _PreparedPersistentState):
                self._runners = dict(prepared_state.runners)
                if prepared_state.p8_config is not None:
                    self.p8_config = prepared_state.p8_config
            else:
                self._runners = dict(prepared_state)
            if self.backend == "w4a8":
                # Keep ephemeral W4A8 work_buf out of persistent ScratchArena slabs:
                # allocating transiently inside __call__ pulls directly from PyTorch's
                # shared CUDA graph pool (0 MiB net persistent VRAM across buckets & layers).
                self.work_scratch_nbytes = int(self.layout.work_bytes)
            elif self.backend == "trellismx_p8":
                specs = self.plan.scratch_specs()
                if specs:
                    self.p8_scratch_nbytes = int(specs[0].nbytes)
                    if isinstance(workspace, ScratchArena) and self._tiered_experts is None:
                        self.p8_scratch = planned_scratch(specs, workspace)
                    else:
                        self.p8_scratch = None

        register_finalizer(session, _finalize, workspace=workspace)

    def functional(self, *, session=None):
        del session
        return self

    def _resolve_ipc_params(self) -> tuple[dict[str, int], tuple[bool, int]]:
        if self.world_size == 1:
            return (
                {
                    "peer_table_address": 0,
                    "signal_table_address": 0,
                    "shard_packs": 0,
                    "region_packs": 0,
                    "bank_stride_packs": 0,
                    "ag_off_packs": 0,
                },
                (False, 0),
            )
        channel = _resolve_oneshot_channel(self.runtime)
        if channel is None:
            for_stream = getattr(self.runtime, "for_stream", None)
            if (
                callable(for_stream)
                and getattr(self.runtime, "algorithm", None) == "oneshot"
                and getattr(self.runtime, "single_channel", False)
            ):
                channel = for_stream()
            if channel is None:
                raise RuntimeError(
                    "PreparedPersistentDecodeLayer requires a live single-channel PCIeOneshotAllReduce"
                )
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_sel, slot_bias = (
            decode_channel_sentinel_params(channel)
        )
        num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
            self.compile_max_tokens,
            self.hidden_size,
            shard_packs,
            two_shot=(self.transport == "rsag" or self.mlp_transport == "rsag"),
        )
        if num_banks != self.num_banks:
            raise RuntimeError(
                f"PCIe channel bank count changed from compiled {self.num_banks} to {num_banks}"
            )
        phase = (bool(dev_sel), int(slot_bias) & 1 if dev_sel else 0)
        return (
            {
                "peer_table_address": int(peer_tbl),
                "signal_table_address": int(sig_tbl),
                "shard_packs": int(shard_packs),
                "region_packs": int(region_packs),
                "bank_stride_packs": int(bank_stride),
                "ag_off_packs": int(ag_off),
            },
            phase,
        )

    def _ensure_l2_persistence(self, scratch: torch.Tensor) -> None:
        # Skip during CUDA graph capture: b12x.decode.configure_l2_persistence calls
        # cuCtxSetLimit (which invalidates stream capture), and sticky stream-level
        # access policy windows must not leak onto downstream captured nodes.
        if not scratch.is_cuda or torch.cuda.is_current_stream_capturing():
            return
        stream = torch.cuda.current_stream(scratch.device)
        key = (
            int(stream.cuda_stream),
            int(scratch.data_ptr()),
            int(scratch.numel() * scratch.element_size()),
        )
        if self._l2_configured_key == key:
            return
        self._l2_configured_key = key
        configure_l2_persistence(scratch, stream=stream)

    def _record_active_sm_requirement(self) -> None:
        """Record the co-resident SM count required by the non-cooperative spin-barrier grid."""
        if self.device.type != "cuda":
            return
        stream = torch.cuda.current_stream(self.device)
        active_sms = max(1, int(get_active_sm_count(self.device, stream=stream)))
        require_min_compute_sms(
            active_sms,
            device=self.device,
            stream=stream,
            owner=(
                "PreparedPersistentDecodeLayer(trellismx_p8)"
                if self.backend == "trellismx_p8"
                else "PreparedPersistentDecodeLayer(w4a8)"
            ),
        )

    def run_eager(
        self,
        *,
        attn_out: torch.Tensor,
        resid_in: torch.Tensor,
        positions: torch.Tensor | None,
        cos_sin: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        num_valid_tokens: torch.Tensor | None,
        token_scale: torch.Tensor | None,
        attn_post_in: torch.Tensor | None,
        attn_comb_in: torch.Tensor | None,
        attn_pre_in: torch.Tensor | None,
        ffn_post_in: torch.Tensor | None,
        ffn_comb_in: torch.Tensor | None,
        scratch: torch.Tensor,
        work_scratch: torch.Tensor | None,
        p8_scratch: torch.Tensor | None,
        resid_out: torch.Tensor,
        next_pre_mix: torch.Tensor,
        next_y_norm: torch.Tensor | None,
        next_y_fp8: torch.Tensor | None,
        next_y_sf_rows: torch.Tensor | None,
        next_y_sf_mma: torch.Tensor | None,
        stream_mean: torch.Tensor | None,
        head_hidden: torch.Tensor | None,
        has_draft_ctx: bool = False,
    ) -> None:
        if not self._runners:
            raise RuntimeError(
                "PreparedPersistentDecodeLayer was invoked before PreparationSession finalization"
            )
        self._ensure_l2_persistence(work_scratch if work_scratch is not None else scratch)
        self._record_active_sm_requirement()
        img_mask_u8 = None
        if image_mask is not None and self.has_image_bias:
            img_mask_u8 = (
                image_mask.contiguous().view(torch.uint8)
                if image_mask.dtype == torch.bool
                else image_mask.contiguous().to(torch.uint8)
            )
        valid_i32 = None
        if num_valid_tokens is not None and self.has_valid_tokens:
            valid_i32 = (
                num_valid_tokens.contiguous()
                if num_valid_tokens.dtype == torch.int32
                else num_valid_tokens.to(torch.int32).contiguous()
            )
        pos_i64 = None
        if positions is not None and self.fuse_inv_rope:
            pos_i64 = (
                positions.contiguous()
                if positions.dtype == torch.int64
                else positions.to(torch.int64).contiguous()
            )
        cs_f32 = None
        if cos_sin is not None and self.fuse_inv_rope:
            cs_f32 = cos_sin if cos_sin.dtype == torch.float32 else cos_sin.to(torch.float32)

        if self.backend == "trellismx_p8":
            if self._p8_attachment is None or p8_scratch is None:
                raise RuntimeError("TrellisMX persistent decode requires live P8 runtime and p8_scratch")
            p8_moe = self._p8_attachment.runtime
            m = int(resid_in.shape[0])
            views = p8_moe.scratch_views(m, p8_scratch, config=self.p8_config)
            # Resolve IPC independently for Stage 1 and Stage 3 so eager mode gets distinct slots
            # while CUDA-graph capture mode stays synchronized via the GPU Lamport epoch.
            pre_ipc, pre_phase = self._resolve_ipc_params()
            pre_runner, _ = self._runners[pre_phase]
            topk_weights, topk_ids = pre_runner(
                attn_out=attn_out.contiguous(),
                resid_in=resid_in.contiguous(),
                wo_a_w=self.wo_a_w,
                wo_a_s=self.wo_a_s,
                wo_b_w=self.wo_b_w,
                wo_b_s=self.wo_b_s,
                attn_fn=self.attn_fn,
                attn_scale=self.attn_scale,
                attn_bias=self.attn_bias,
                ffn_norm_w=self.ffn_norm_w,
                router_w=self.router_w,
                gate_up_suh=views["gate_up_suh"],
                p8_packed_a=views["packed_a"],
                p8_scale_flat=views["scale_flat"],
                scratch=scratch,
                positions=pos_i64,
                cos_sin=cs_f32,
                token_scale=token_scale if self.has_token_scale else None,
                correction_bias=self.correction_bias,
                image_bias=self.image_bias,
                image_mask=img_mask_u8,
                num_valid_tokens=valid_i32,
                sh_gu_w=self.sh_gu_w,
                sh_gu_s=self.sh_gu_s,
                routed_scaling_factor=self.routed_scaling_factor,
                active_wo_groups=self.active_wo_groups,
                **pre_ipc,
            )
            if self._tiered_experts is None:
                route_output, _ = p8_moe.run_routed_fc1_fc2(
                    topk_weights,
                    topk_ids,
                    scratch=p8_scratch,
                    config=self.p8_config,
                    prepacked_input=True,
                )
            else:
                from hyperflare_recipes.components.tiered_moe.experts import PrepackedP8

                normalized, routes = _tiered_ffn_views(
                    self.layout, scratch, m, self.hidden_size, views["route_output"].nbytes
                )
                route_output = self._tiered_experts(
                    normalized,
                    topk_ids,
                    topk_weights,
                    num_valid_tokens=valid_i32,
                    has_draft_ctx=has_draft_ctx,
                    decode=True,
                    prepacked_p8=PrepackedP8(p8_scratch, self.p8_config, routes),
                )
            post_ipc, post_phase = self._resolve_ipc_params()
            _, post_runner = self._runners[post_phase]
            post_runner(
                route_output=route_output,
                down_svh=views["down_svh"],
                resid_out=resid_out,
                scratch=scratch,
                rows=m,
                sh_down_w=self.sh_down_w,
                sh_down_s=self.sh_down_s,
                ffn_fn=self.ffn_fn if self.run_ffn_fn else None,
                ffn_scale=self.ffn_scale if self.run_ffn_fn else None,
                ffn_bias=self.ffn_bias if self.run_ffn_fn else None,
                ffn_post_in=ffn_post_in if not self.run_ffn_fn else None,
                ffn_comb_in=ffn_comb_in if not self.run_ffn_fn else None,
                next_norm_w=self.next_norm_w,
                next_y_norm=next_y_norm,
                next_y_fp8=next_y_fp8,
                next_y_sf_rows=next_y_sf_rows,
                next_y_sf_mma=next_y_sf_mma,
                next_pre_mix=next_pre_mix,
                stream_mean=stream_mean,
                head_hidden=head_hidden,
                **post_ipc,
            )
            return

        # Single-launch W4A8 MXFP4 (Dense or inline CSF).
        ipc_kwargs, phase = self._resolve_ipc_params()
        runner = self._runners[phase]
        runner(
            attn_out=attn_out.contiguous(),
            resid_in=resid_in.contiguous(),
            resid_out=resid_out,
            w13_rp=self.w13_rp,
            w13_sfb=self.w13_sfb,
            alpha13=self.alpha13,
            w2_rp=self.w2_rp,
            w2_sfb=self.w2_sfb,
            alpha2=self.alpha2,
            router_w=self.router_w,
            scratch=scratch,
            work_scratch=work_scratch,
            positions=pos_i64,
            cos_sin=cs_f32,
            wo_a_w=self.wo_a_w,
            wo_a_s=self.wo_a_s,
            wo_b_w=self.wo_b_w,
            wo_b_s=self.wo_b_s,
            attn_fn=self.attn_fn if self.has_attn_fn else None,
            attn_scale=self.attn_scale if self.has_attn_fn else None,
            attn_bias=self.attn_bias if self.has_attn_fn else None,
            attn_post_in=attn_post_in if not self.has_attn_fn else None,
            attn_comb_in=attn_comb_in if not self.has_attn_fn else None,
            attn_pre_in=attn_pre_in if not self.has_attn_fn else None,
            ffn_norm_w=self.ffn_norm_w,
            token_scale=token_scale if self.has_token_scale else None,
            ffn_fn=self.ffn_fn if self.run_ffn_fn else None,
            ffn_scale=self.ffn_scale if self.run_ffn_fn else None,
            ffn_bias=self.ffn_bias if self.run_ffn_fn else None,
            ffn_post_in=ffn_post_in if not self.run_ffn_fn else None,
            ffn_comb_in=ffn_comb_in if not self.run_ffn_fn else None,
            next_norm_w=self.next_norm_w,
            correction_bias=self.correction_bias,
            image_bias=self.image_bias,
            image_mask=img_mask_u8,
            num_valid_tokens=valid_i32,
            sh_gu_w=self.sh_gu_w,
            sh_gu_s=self.sh_gu_s,
            sh_down_w=self.sh_down_w,
            sh_down_s=self.sh_down_s,
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
            stream_mean=stream_mean,
            head_hidden=head_hidden,
            routed_scaling_factor=self.routed_scaling_factor,
            active_wo_groups=self.active_wo_groups,
            **ipc_kwargs,
        )

    def __call__(
        self,
        attn_out: torch.Tensor,
        resid_in: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        cos_sin: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        attn_post_in: torch.Tensor | None = None,
        attn_comb_in: torch.Tensor | None = None,
        attn_pre_in: torch.Tensor | None = None,
        ffn_post_in: torch.Tensor | None = None,
        ffn_comb_in: torch.Tensor | None = None,
        dependencies: tuple[torch.Tensor, ...] | list[torch.Tensor] = (),
        has_draft_ctx: bool = False,
        mma_pads: tuple[torch.Tensor, ...] | None = None,
        out_resid: torch.Tensor | None = None,
        out_pre_mix: torch.Tensor | None = None,
        out_y_norm: torch.Tensor | None = None,
        out_y_fp8: torch.Tensor | None = None,
        out_y_sf_rows: torch.Tensor | None = None,
        out_y_sf_mma: torch.Tensor | None = None,
        out_stream_mean: torch.Tensor | None = None,
        out_head_hidden: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Traceable Ignition AOT entrypoint returning all produced tensors."""
        m = int(resid_in.shape[0])
        h = self.hidden_size
        dev = resid_in.device
        resid_out = (
            out_resid
            if out_resid is not None
            else torch.empty((m, 4, h), dtype=torch.bfloat16, device=dev)
        )
        next_pre_mix = (
            out_pre_mix
            if out_pre_mix is not None
            else torch.empty((m, 4), dtype=torch.float32, device=dev)
        )
        next_y_norm = (
            (out_y_norm if out_y_norm is not None else torch.empty((m, h), dtype=torch.bfloat16, device=dev))
            if self.epilogue_mode != EPILOGUE_POST_ONLY
            else None
        )
        next_y_fp8 = next_y_sf_rows = next_y_sf_mma = None
        if self.emit_next_mxfp8 and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN:
            vals_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(m, h)
            next_y_fp8 = (
                out_y_fp8
                if out_y_fp8 is not None
                else torch.empty(vals_shape, dtype=torch.float8_e4m3fn, device=dev)
            )
            next_y_sf_rows = (
                out_y_sf_rows
                if out_y_sf_rows is not None
                else torch.empty(rows_shape, dtype=torch.uint8, device=dev)
            )
            if out_y_sf_mma is not None:
                # Caller-owned carry buffer is already zero-padded for m % 128 != 0; the
                # kernel only updates rows 0..m-1, preserving the zero-padded tail in-place.
                next_y_sf_mma = out_y_sf_mma
            else:
                pad = None
                if m % 128 != 0:
                    for candidate in mma_pads or ():
                        if tuple(candidate.shape) == tuple(mma_shape) and candidate.dtype == torch.uint8:
                            pad = candidate
                            break
                if pad is not None:
                    next_y_sf_mma = pad
                else:
                    next_y_sf_mma = (
                        torch.empty(mma_shape, dtype=torch.uint8, device=dev)
                        if m % 128 == 0
                        else torch.zeros(mma_shape, dtype=torch.uint8, device=dev)
                    )
        stream_mean = (
            (out_stream_mean if out_stream_mean is not None else torch.empty((m, h), dtype=torch.bfloat16, device=dev))
            if self.write_stream_mean
            else None
        )
        head_hidden = (
            (out_head_hidden if out_head_hidden is not None else torch.empty((m, h), dtype=torch.bfloat16, device=dev))
            if self.epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED
            else None
        )

        if self.scratch is None:
            raise RuntimeError("PreparedPersistentDecodeLayer requires declare_plans() before execution")
        dep_list = [t for t in dependencies if isinstance(t, torch.Tensor)]

        if self.backend == "trellismx_p8":
            # Production exports allocate p8_scratch via ScratchArena; standalone non-arena
            # invocations fall back to an ephemeral local buffer.
            p8_buf = (
                self.p8_scratch
                if self.p8_scratch is not None
                else torch.empty((max(self.p8_scratch_nbytes, 1),), dtype=torch.uint8, device=dev)
            )
            _persistent_trellismx_decode_layer_op(
                attn_out,
                resid_in,
                positions if self.fuse_inv_rope else None,
                cos_sin if self.fuse_inv_rope else None,
                image_mask if self.has_image_bias else None,
                num_valid_tokens if self.has_valid_tokens else None,
                token_scale if self.has_token_scale else None,
                ffn_post_in if not self.run_ffn_fn else None,
                ffn_comb_in if not self.run_ffn_fn else None,
                self.scratch,
                p8_buf,
                resid_out,
                next_pre_mix,
                next_y_norm,
                next_y_fp8,
                next_y_sf_rows,
                next_y_sf_mma,
                stream_mean,
                head_hidden,
                dep_list,
                self.handle,
                self.tiered_dir,
                self.pred_tok,
                has_draft_ctx,
            )
        else:
            # Transient W4A8 workspace allocated from PyTorch's shared CUDA graph pool
            # (reused across sequential layers and buckets with 0 MiB persistent VRAM).
            work_buf = torch.empty(
                (max(self.work_scratch_nbytes or int(self.layout.work_bytes), 1),),
                dtype=torch.uint8,
                device=dev,
            )
            _persistent_w4a8_decode_layer_op(
                attn_out,
                resid_in,
                positions if self.fuse_inv_rope else None,
                cos_sin if self.fuse_inv_rope else None,
                image_mask if self.has_image_bias else None,
                num_valid_tokens if self.has_valid_tokens else None,
                token_scale if self.has_token_scale else None,
                attn_post_in if not self.has_attn_fn else None,
                attn_comb_in if not self.has_attn_fn else None,
                attn_pre_in if not self.has_attn_fn else None,
                ffn_post_in if not self.run_ffn_fn else None,
                ffn_comb_in if not self.run_ffn_fn else None,
                self.scratch,
                work_buf,
                resid_out,
                next_pre_mix,
                next_y_norm,
                next_y_fp8,
                next_y_sf_rows,
                next_y_sf_mma,
                stream_mean,
                head_hidden,
                dep_list,
                self.handle,
            )
        return (
            resid_out,
            next_pre_mix,
            next_y_norm,
            next_y_fp8,
            next_y_sf_rows,
            next_y_sf_mma,
            stream_mean,
            head_hidden,
        )


# ---------------------------------------------------------------------------
# Multi-layer linking helper (called by PreparedDecoder & PreparedDraft)
# ---------------------------------------------------------------------------


def _next_qkv_accepts_prequant(layer) -> bool:
    attn = getattr(layer, "attention", None)
    projs = None if attn is None else getattr(attn, "projections", None)
    if not isinstance(projs, dict):
        return False
    qkv = projs.get("qkv_a")
    return isinstance(qkv, QuantizedProjection) and getattr(qkv, "encoded_layout", None) is not None


def link_persistent_decode_layers(
    layers,
    layer_weights,
    *,
    session,
    workspace,
    name: str,
    aux_layers: tuple[int, ...] = (),
    final_norm_weight: torch.Tensor | None = None,
    final_epilogue_mode: int | None = None,
) -> bool:
    """Link adjacent persistent decode layers, configure epilogues/aux capture, and declare plans.

    Returns True if at least one layer uses persistent decode.
    """
    if final_epilogue_mode not in (None, EPILOGUE_POST_ONLY, EPILOGUE_FUSED_NEXT_PRE_ATTN):
        raise ValueError(
            "link_persistent_decode_layers supports final_epilogue_mode in "
            f"(None, EPILOGUE_POST_ONLY, EPILOGUE_FUSED_NEXT_PRE_ATTN), got {final_epilogue_mode!r}"
        )
    aux_set = frozenset(int(i) for i in aux_layers)
    local_scratch_pool: dict[tuple, torch.Tensor] = {}
    any_persistent = False
    num_layers = len(layers)
    for idx, layer in enumerate(layers):
        pd: PreparedPersistentDecodeLayer | None = getattr(layer, "persistent_decode", None)
        if pd is None:
            continue
        any_persistent = True
        write_mean = (idx + 1) in aux_set
        if idx == num_layers - 1:
            if (
                final_epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                and final_norm_weight is not None
                and isinstance(final_norm_weight, torch.Tensor)
                and final_norm_weight.is_cuda
                and final_norm_weight.device == pd.device
                and final_norm_weight.dtype == pd.norm_dtype
                and tuple(final_norm_weight.shape) == (pd.hidden_size,)
                and final_norm_weight.is_contiguous()
            ):
                pd.configure_epilogue(
                    epilogue_mode=final_epilogue_mode,
                    next_norm_w=final_norm_weight,
                    emit_next_mxfp8=False,
                    write_stream_mean=write_mean,
                )
            else:
                pd.configure_epilogue(
                    epilogue_mode=EPILOGUE_POST_ONLY,
                    next_norm_w=None,
                    emit_next_mxfp8=False,
                    write_stream_mean=write_mean,
                )
        else:
            nxt = layers[idx + 1]
            if bool(getattr(nxt, "persistent_incoming", False)):
                nxt_norm = layer_weights[idx + 1].residual["attn_norm.weight"]
                emit_fp8 = _next_qkv_accepts_prequant(nxt)
                pd.configure_epilogue(
                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                    next_norm_w=nxt_norm,
                    emit_next_mxfp8=emit_fp8,
                    write_stream_mean=write_mean,
                )
            else:
                pd.configure_epilogue(
                    epilogue_mode=EPILOGUE_POST_ONLY,
                    next_norm_w=None,
                    emit_next_mxfp8=False,
                    write_stream_mean=write_mean,
                )
        pd.declare_plans(
            session,
            workspace=workspace,
            name=f"{name}.layer{idx}.persistent_decode",
            local_scratch_pool=local_scratch_pool,
        )
    return any_persistent
