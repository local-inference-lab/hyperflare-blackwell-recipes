# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 split-lagged mHC overlapped with sublayer PCIe or RoCE AllReduce (+ fused MXFP8 quant)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import inspect
import itertools
import math
import weakref

import torch

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.mhc import MHCWeights
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer


def _supports_readonly_fn_done_flag() -> bool:
    """Return True when ``b12x`` ``compile_readonly_fn_sinkhorn`` supports GPU ``done_flag`` signaling."""
    try:
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn
    except ImportError:
        return False
    try:
        return "has_done_flag" in inspect.signature(compile_readonly_fn_sinkhorn).parameters
    except (TypeError, ValueError):
        return False


def _supports_readonly_fn_fused_m18() -> bool:
    """Return True when ``b12x`` supports single-launch ``ReadOnlyFnFusedM18`` via ``arrive_counter``."""
    try:
        from b12x.norm import mhc as _split_lagged
    except ImportError:
        return False
    return bool(getattr(_split_lagged, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", False))


_FUSED_MHC_AR_OWNERS: weakref.WeakValueDictionary[
    int, "PreparedFusedMhcAllReducePostYNorm | PreparedFusedNonLaggedMhcAllReduce"
] = weakref.WeakValueDictionary()
_FUSED_MHC_AR_HANDLES = itertools.count()
_NONLAGGED_MHC_RUNNERS: dict[tuple, object] = {}

# Measured SM120 winning token ranges (min_tokens, max_tokens) per TP world size
# for the two-kernel fused non-lagged mHC AllReduce path. Topologies outside this
# table stay on the standalone AllReduce + mHC path.
NONLAGGED_AR_MHC_TOKEN_BOUNDS: dict[int, tuple[int, int]] = {
    2: (1, 64),
    4: (1, 4),
}


def nonlagged_mhc_allreduce_token_bounds(world_size: int) -> tuple[int, int] | None:
    """Return the measured ``(min_tokens, max_tokens)`` activation range for ``world_size``."""
    return NONLAGGED_AR_MHC_TOKEN_BOUNDS.get(world_size)


def _is_roce_or_dma_runtime(runtime) -> bool:
    if runtime is None:
        return True
    try:
        from ignition.components import roce

        if isinstance(runtime, roce.AllReduce):
            return True
    except ImportError:
        pass
    try:
        from b12x.comm import pcie

        if isinstance(runtime, pcie.DmaAllReduce):
            return True
    except ImportError:
        pass
    return False


def _resolve_oneshot_channel(runtime):
    """Return the single-channel PCIe oneshot channel backing ``runtime``, or ``None``."""
    if _is_roce_or_dma_runtime(runtime):
        return None
    algorithm = getattr(runtime, "algorithm", None)
    if algorithm is not None:
        if algorithm != "oneshot" or not getattr(runtime, "single_channel", False):
            return None
        for_stream = getattr(runtime, "for_stream", None)
        if for_stream is None:
            return None
        try:
            return for_stream()
        except Exception:
            return None
    if hasattr(runtime, "_ext") and hasattr(runtime, "_ptr"):
        return runtime
    return None


def _valid_peer_pointers(pointers, count: int) -> bool:
    return (isinstance(pointers, tuple) and len(pointers) == count
            and all(type(ptr) is int and 0 < ptr < 1 << 64 and ptr % 16 == 0 for ptr in pointers))


def _channel_sentinel_capacity_bytes(channel) -> int | None:
    """Return the Lamport-sentinel payload capacity in bytes, or ``None`` if unavailable."""
    ext = getattr(channel, "_ext", None)
    ptr = getattr(channel, "_ptr", None)
    if ext is None or ptr is None:
        return None
    get_state = getattr(ext, "_state", None)
    if get_state is None:
        return None
    try:
        state = get_state(ptr)
    except Exception:
        return None
    # The captured kernel selects the second table by adding one table stride
    # to the first address. Inspect both slots without advancing the channel.
    try:
        from b12x.comm.pcie.pcie_oneshot import _POINTER_TABLE_BYTES, _SIGNAL_BYTES
    except ImportError:
        return None

    world = getattr(channel, "world_size", None)
    rank = getattr(channel, "rank", None)
    tables = getattr(state, "eager_tables", None)
    peers = getattr(state, "eager_ptrs", None)
    signals = getattr(state, "signal_ptrs", None)
    signal_table = getattr(state, "signal_table_address", None)
    cap = getattr(state, "eager_buffer_bytes", None)
    ready_packs = getattr(state, "plain_payload_ready_region_packs", None)
    identity_valid = (
        type(world) is int
        and world >= 2
        and type(rank) is int
        and 0 <= rank < world
        and getattr(state, "rank", None) == rank
        and getattr(state, "world_size", None) == world
    )
    tables_and_signals_valid = (
        _valid_peer_pointers(tables, 2)
        and tables[1] - tables[0] == _POINTER_TABLE_BYTES
        and _valid_peer_pointers((signal_table,), 1)
        and _valid_peer_pointers(signals, world)
    )
    peer_slots_agree = (
        isinstance(peers, tuple)
        and len(peers) == 2
        and peers == getattr(channel, "_eager_ptrs", None)
        and all(_valid_peer_pointers(slot, world) for slot in peers)
    )
    capacity_and_alignment_valid = (
        type(cap) is int
        and cap > 0
        and cap % 16 == 0
        and type(ready_packs) is int
        and ready_packs > 0
    )
    if not (
        identity_valid
        and tables_and_signals_valid
        and peer_slots_agree
        and capacity_and_alignment_valid
    ):
        return None
    # Each slot includes the transport prefix and one incoming sentinel
    # shard per rank. The launch limit only bounds bytes within one shard.
    slot_bytes = ready_packs * 16 + world * cap
    ranges = [(ptr, ptr + slot_bytes) for slot in peers for ptr in slot]
    ranges.extend((ptr, ptr + _SIGNAL_BYTES) for ptr in signals)
    ranges.extend((ptr, ptr + _POINTER_TABLE_BYTES) for ptr in (signal_table, *tables))
    ranges.sort()
    if ranges[-1][1] > 1 << 64 or any(end > start for (_, end), (start, _) in itertools.pairwise(ranges)):
        return None
    channel_max = getattr(channel, "max_size", None)
    if channel_max is not None:
        cap = min(cap, int(channel_max))
    return cap if cap > 0 else None


_USES_PIPE_RING2_CACHE: dict[object, bool] = {}
_FUNC_SLEEP_NS_CACHE: dict[object, bool] = {}
_ROCE_REQUIRED_INTRINSICS = (
    "atomic_add_relaxed_gpu_u32",
    "fence_sc_gpu",
    "fence_sc_sys",
    "ld_global_v4_u32",
    "ld_relaxed_gpu_u64",
    "ld_relaxed_sys_v4_u32",
    "spin_until_eq_acquire_gpu_u64",
    "spin_until_eq_acquire_sys_u64",
    "st_global_v4_u32",
    "st_relaxed_sys_u32",
    "st_relaxed_sys_u64",
    "st_release_gpu_u64",
    "u32_as_f32",
)
_ROCE_POSITIVE_INT_ATTRS = (
    "max_size",
    "_slot_bytes",
    "_blocks",
    "_recv_base",
    "_flag_base",
    "_send_base",
    "_ctrl_base",
    "_epoch_address",
    "_poison_address",
    "_oneshot_ready_address",
)


def _callable_has_param(fn, param_name: str, cache: dict[object, bool]) -> bool:
    """Return True when ``fn`` accepts ``param_name``, memoized by callable/method identity."""
    owner = getattr(fn, "__self__", None)
    func = getattr(fn, "__func__", fn)
    key = (type(owner), func) if owner is not None else func
    try:
        cached = cache.get(key)
    except TypeError:
        cached = None
        key = None
    if cached is not None:
        return cached
    try:
        has_param = param_name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        has_param = False
    if key is not None:
        cache[key] = has_param
    return has_param


def _roce_uses_pipe(runtime, nbytes: int) -> bool:
    """Return True when ``runtime`` routes an ``nbytes`` non-ring2 all-reduce to two-shot."""
    uses_pipe = getattr(runtime, "_uses_pipe", None)
    if not callable(uses_pipe):
        return False
    if _callable_has_param(uses_pipe, "ring2_eligible", _USES_PIPE_RING2_CACHE):
        return bool(uses_pipe(nbytes, ring2_eligible=False))
    return bool(uses_pipe(nbytes))


def _roce_resolve_mhc_use_pdl(runtime, use_pdl: bool | None) -> bool:
    """Resolve SM90+ PDL enablement for the fused RoCE mHC all-reduce kernel."""
    major, _ = torch.cuda.get_device_capability(runtime.device)
    if use_pdl is None:
        return major >= 12
    if bool(use_pdl) and major < 9:
        raise ValueError("RoCE fused mHC PDL requires SM90 or newer")
    return bool(use_pdl)


def _roce_mhc_launcher_args(
    runtime,
    hidden: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    has_addend: bool,
    emit_mxfp8: bool,
    release_dependents: bool,
    use_pdl: bool | None,
    wait_sinkhorn_flag: bool = False,
    has_l2_prefetch: bool = False,
) -> tuple[tuple[object, ...], dict[str, bool]]:
    """Build normalized positional and keyword arguments for fused RoCE mHC launchers."""
    norm_eps_f = float(norm_eps)
    if not math.isfinite(norm_eps_f) or norm_eps_f < 0.0:
        raise ValueError(
            f"RoCE fused mHC requires finite non-negative norm_eps, got {norm_eps}"
        )
    use_pdl_b = _roce_resolve_mhc_use_pdl(runtime, use_pdl)
    release_b = bool(release_dependents) and use_pdl_b
    device_index = int(runtime.device.index or 0)
    positional: tuple[object, ...] = (
        int(runtime.world_size),
        int(runtime.rank),
        int(hidden),
        norm_eps_f,
        norm_dtype,
        int(runtime._layout.slots),
        int(runtime._layout.flag_stride),
        int(runtime.rail_count),
        device_index,
    )
    kwargs = {
        "has_addend": bool(has_addend),
        "emit_mxfp8": bool(emit_mxfp8),
        "release_dependents": release_b,
        "use_pdl": use_pdl_b,
        "wait_sinkhorn_flag": bool(wait_sinkhorn_flag),
    }
    if has_l2_prefetch:
        kwargs["has_l2_prefetch"] = True
    return positional, kwargs


def _is_roce_allreduce_instance(runtime) -> bool:
    """Return True when ``runtime`` is an ``ignition.components.roce.AllReduce`` instance."""
    if runtime is None:
        return False
    try:
        from ignition.components import roce
    except ImportError:
        return False
    return isinstance(runtime, roce.AllReduce)


def _is_roce_fused_mhc_runtime(runtime) -> bool:
    """Return True when ``runtime`` is a live RoCE one-shot runtime supporting fused mHC."""
    if runtime is None or getattr(runtime, "_closed", False):
        return False
    if getattr(runtime, "_proxy", None) is None:
        return False
    try:
        from b12x.comm.roce import (
            _cute_intrinsics as _roce_cute_intrinsics,
            _oneshot_cute as _roce_oneshot_cute,
        )
        from ignition.components import roce
    except ImportError:
        return False
    if not isinstance(runtime, roce.AllReduce):
        return False
    host_sleep = getattr(_roce_oneshot_cute, "HOST_POLL_SLEEP_NS", None)
    gpu_sleep = getattr(_roce_oneshot_cute, "GPU_WAKE_SLEEP_NS", None)
    pack_bytes = getattr(_roce_oneshot_cute, "PACK_BYTES", None)
    if (
        type(host_sleep) is not int
        or host_sleep < 0
        or type(gpu_sleep) is not int
        or gpu_sleep < 0
        or type(pack_bytes) is not int
        or pack_bytes != 16
    ):
        return False
    for name in _ROCE_REQUIRED_INTRINSICS:
        if not callable(getattr(_roce_cute_intrinsics, name, None)):
            return False
    for spin_name in ("spin_until_eq_acquire_sys_u64", "spin_until_eq_acquire_gpu_u64"):
        spin_fn = getattr(_roce_cute_intrinsics, spin_name, None)
        if not _callable_has_param(spin_fn, "sleep_ns", _FUNC_SLEEP_NS_CACHE):
            return False
    layout = getattr(runtime, "_layout", None)
    if (
        layout is None
        or getattr(layout, "slots", None) != 2
        or getattr(layout, "flag_stride", 0) <= 0
    ):
        return False
    for attr in _ROCE_POSITIVE_INT_ATTRS:
        value = getattr(runtime, attr, None)
        if type(value) is not int or value <= 0:
            return False
    spin_limit = getattr(runtime, "spin_limit", None)
    if type(spin_limit) is not int or spin_limit < 0:
        return False
    lock = getattr(runtime, "_lock", None)
    if not (
        callable(getattr(lock, "__enter__", None))
        and callable(getattr(lock, "__exit__", None))
    ):
        return False
    return (
        callable(getattr(runtime, "_counter_addresses", None))
        and callable(getattr(runtime, "_order_stream", None))
        and callable(getattr(runtime, "_mark_stream", None))
        and callable(getattr(runtime, "check_health", None))
    )


def _roce_runtime_identity_valid(runtime) -> bool:
    """Return True when ``runtime`` exposes valid device, world_size, rank, and rail_count."""
    world_size = getattr(runtime, "world_size", None)
    rank = getattr(runtime, "rank", None)
    rail_count = getattr(runtime, "rail_count", None)
    device = getattr(runtime, "device", None)
    return (
        isinstance(device, torch.device)
        and type(world_size) is int
        and 2 <= world_size <= 16
        and type(rank) is int
        and 0 <= rank < world_size
        and type(rail_count) is int
        and rail_count > 0
    )


def _roce_geometry_supported(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
) -> bool:
    """Check fused RoCE mHC geometry and payload thresholds on an already-verified runtime."""
    tokens_i = int(tokens)
    hidden_i = int(hidden)
    if tokens_i < 1 or hidden_i <= 0 or hidden_i % 32 != 0:
        return False
    if norm_dtype not in (torch.bfloat16, torch.float32):
        return False
    if not _roce_runtime_identity_valid(runtime):
        return False
    payload_bytes = tokens_i * hidden_i * 2
    if (
        payload_bytes > int(runtime.max_size)
        or payload_bytes > int(runtime._slot_bytes)
        or _roce_uses_pipe(runtime, payload_bytes)
    ):
        return False
    from hyperflare_recipes.components import _roce_mhc_post_y_norm_cute

    try:
        _roce_mhc_post_y_norm_cute._mhc_launch_geometry(
            hidden_i, int(runtime.world_size), int(runtime.rail_count)
        )
    except ValueError:
        return False
    return True


def roce_supports_mhc_post_y_norm(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
) -> bool:
    """Return True when fused RoCE one-shot all-reduce + mHC post-Y RMSNorm fits ``runtime``."""
    if not _is_roce_allreduce_instance(runtime):
        return False
    if getattr(runtime, "_closed", False) or getattr(runtime, "_proxy", None) is None:
        raise RuntimeError("RoCE runtime is closed")
    if not _is_roce_fused_mhc_runtime(runtime):
        return False
    return _roce_geometry_supported(runtime, tokens, hidden, norm_dtype)


def roce_prepare_mhc_post_y_norm(
    runtime,
    hidden: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    has_addend: bool = False,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool | None = None,
    wait_sinkhorn_flag: bool = False,
    has_l2_prefetch: bool = False,
):
    """Compile and return the fused RoCE one-shot + mHC post-Y RMSNorm launcher."""
    if not _is_roce_allreduce_instance(runtime):
        raise ValueError("RoCE fused mHC requires a live RoCE one-shot runtime")
    if getattr(runtime, "_closed", False) or getattr(runtime, "_proxy", None) is None:
        raise RuntimeError("RoCE runtime is closed")
    if not _is_roce_fused_mhc_runtime(runtime) or not _roce_runtime_identity_valid(runtime):
        raise ValueError("RoCE fused mHC requires a live RoCE one-shot runtime")
    from hyperflare_recipes.components import _roce_mhc_post_y_norm_cute

    pos, kw = _roce_mhc_launcher_args(
        runtime,
        hidden,
        norm_eps,
        norm_dtype,
        has_addend=has_addend,
        emit_mxfp8=emit_mxfp8,
        release_dependents=release_dependents,
        use_pdl=use_pdl,
        wait_sinkhorn_flag=wait_sinkhorn_flag,
        has_l2_prefetch=has_l2_prefetch,
    )
    with torch.cuda.device(runtime.device):
        return _roce_mhc_post_y_norm_cute.get_launcher(*pos, **kw)


def _validate_fused_mhc_operands(
    x: torch.Tensor,
    input_addend: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None,
    y: torch.Tensor | None,
    a_values: torch.Tensor | None,
    a_scales: torch.Tensor | None,
    *,
    device: torch.device,
    norm_dtypes: tuple[torch.dtype, ...],
    emit_mxfp8: bool,
    sinkhorn_done_flag: torch.Tensor | None = None,
    require_outputs: bool = False,
    expected_hidden: int | None = None,
    max_tokens: int | None = None,
    expected_has_addend: bool | None = None,
    expected_wait_sinkhorn_flag: bool | None = None,
    owner: str = "RoCE fused mHC",
) -> tuple[int, int]:
    """Validate fused AllReduce + mHC post-Y RMSNorm tensor shapes, dtypes, and alignment."""
    if residual.ndim != 3 or residual.shape[1] != 4 or (
        expected_hidden is not None and residual.shape[2] != expected_hidden
    ):
        hidden_desc = str(expected_hidden) if expected_hidden is not None else "hidden"
        raise ValueError(
            f"{owner} residual requires shape [tokens, 4, {hidden_desc}], "
            f"got {tuple(residual.shape)}"
        )
    tokens = int(residual.shape[0])
    hidden = int(residual.shape[2])
    if max_tokens is not None and (tokens <= 0 or tokens > max_tokens):
        raise ValueError(
            f"{owner} requires 1 <= tokens <= {max_tokens}, got {tokens}"
        )
    _check_fused_mhc_operand(
        "x", x, shape=(tokens, hidden), dtypes=(torch.bfloat16,), device=device, align=16
    )
    if expected_has_addend is True:
        if input_addend is None:
            raise ValueError(f"{owner} with has_addend=True requires input_addend")
    elif expected_has_addend is False and input_addend is not None:
        raise ValueError(
            f"{owner} with has_addend=False does not accept input_addend"
        )
    if input_addend is not None:
        _check_fused_mhc_operand(
            "input_addend",
            input_addend,
            shape=(tokens, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
        )
    _check_fused_mhc_operand(
        "residual",
        residual,
        shape=(tokens, 4, hidden),
        dtypes=(torch.bfloat16,),
        device=device,
        align=16,
    )
    _check_fused_mhc_operand(
        "prev_post",
        prev_post,
        shape=(tokens, 4),
        dtypes=(torch.float32,),
        device=device,
        align=4,
    )
    _check_fused_mhc_operand(
        "prev_comb",
        prev_comb,
        shape=(tokens, 4, 4),
        dtypes=(torch.float32,),
        device=device,
        align=4,
    )
    _check_fused_mhc_operand(
        "pre_mix",
        pre_mix,
        shape=(tokens, 4),
        dtypes=(torch.float32,),
        device=device,
        align=4,
    )
    _check_fused_mhc_operand(
        "norm_weight",
        norm_weight,
        shape=(hidden,),
        dtypes=norm_dtypes,
        device=device,
        align=4,
    )
    if require_outputs or out is not None:
        _check_fused_mhc_operand(
            "out",
            out,
            shape=(tokens, 4, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
        )
    if require_outputs or y is not None:
        _check_fused_mhc_operand(
            "y",
            y,
            shape=(tokens, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
        )
    if emit_mxfp8:
        if require_outputs and (a_values is None or a_scales is None):
            raise ValueError(
                f"{owner} with emit_mxfp8=True requires a_values and a_scales"
            )
        if a_values is not None:
            _check_fused_mhc_operand(
                "a_values",
                a_values,
                shape=(tokens, hidden),
                dtypes=(torch.uint8, torch.float8_e4m3fn),
                device=device,
                align=16,
            )
        if a_scales is not None:
            _check_fused_mhc_operand(
                "a_scales",
                a_scales,
                shape=(tokens, hidden // 32),
                dtypes=(torch.uint8, torch.float8_e8m0fnu),
                device=device,
                align=16,
            )
    elif a_values is not None or a_scales is not None:
        raise ValueError(
            f"{owner} with emit_mxfp8=False does not accept a_values or a_scales"
        )
    if expected_wait_sinkhorn_flag is True:
        if sinkhorn_done_flag is None:
            raise ValueError(
                f"{owner} with wait_sinkhorn_flag=True requires sinkhorn_done_flag"
            )
    elif expected_wait_sinkhorn_flag is False and sinkhorn_done_flag is not None:
        raise ValueError(
            f"{owner} with wait_sinkhorn_flag=False does not accept sinkhorn_done_flag"
        )
    if sinkhorn_done_flag is not None:
        _check_fused_mhc_operand(
            "sinkhorn_done_flag",
            sinkhorn_done_flag,
            shape=(1,),
            dtypes=(torch.int32, torch.uint32),
            device=device,
            align=4,
        )
    return tokens, hidden


def _roce_all_reduce_mhc_post_y_norm_core(
    runtime,
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    *,
    norm_eps: float,
    input_addend: torch.Tensor | None = None,
    a_values: torch.Tensor | None = None,
    a_scales: torch.Tensor | None = None,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool | None = None,
    sinkhorn_done_flag: torch.Tensor | None = None,
    pf0: torch.Tensor | None = None,
    pf1: torch.Tensor | None = None,
    pf2: torch.Tensor | None = None,
    has_l2_prefetch: bool | None = None,
    stream: object = None,
    launcher=None,
    validate_operands: bool = True,
    expected_key: tuple[object, ...] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Execute fused RoCE one-shot all-reduce + mHC post-Y RMSNorm [+ MXFP8]."""
    from b12x.preparation import get_active_sm_count
    from hyperflare_recipes.components import _roce_mhc_post_y_norm_cute

    with runtime._lock:
        runtime.check_health()
        device = runtime.device
        emit_mxfp8_b = bool(emit_mxfp8)
        has_addend = input_addend is not None
        wait_sinkhorn_flag = sinkhorn_done_flag is not None
        has_any_pf = pf0 is not None or pf1 is not None or pf2 is not None
        has_l2_prefetch_b = (
            has_any_pf if has_l2_prefetch is None else bool(has_l2_prefetch)
        )
        if not has_l2_prefetch_b and has_any_pf:
            raise ValueError(
                "RoCE fused mHC with has_l2_prefetch=False does not accept prefetch tensors"
            )
        for pf_idx, pf_t in enumerate((pf0, pf1, pf2)):
            if pf_t is not None:
                if pf_t.device != device or not pf_t.is_contiguous():
                    raise ValueError(
                        f"RoCE fused mHC prefetch tensor pf{pf_idx} must be contiguous on {device}"
                    )
        if validate_operands:
            if residual.ndim != 3 or residual.shape[1] != 4:
                raise ValueError(
                    "RoCE fused mHC residual requires shape [tokens, 4, hidden], "
                    f"got {tuple(residual.shape)}"
                )
            tokens = int(residual.shape[0])
            hidden = int(residual.shape[2])
            if not roce_supports_mhc_post_y_norm(
                runtime, tokens, hidden, norm_weight.dtype
            ):
                raise ValueError(
                    f"RoCE fused mHC geometry tokens={tokens}, hidden={hidden}, "
                    f"norm_dtype={norm_weight.dtype} is not supported on this runtime"
                )
            _validate_fused_mhc_operands(
                x,
                input_addend,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                norm_weight,
                out,
                y,
                a_values,
                a_scales,
                device=device,
                norm_dtypes=(torch.bfloat16, torch.float32),
                emit_mxfp8=emit_mxfp8_b,
                sinkhorn_done_flag=sinkhorn_done_flag,
                require_outputs=False,
                owner="RoCE fused mHC",
            )
        else:
            tokens = int(residual.shape[0])
            hidden = int(residual.shape[2])

        if launcher is None or expected_key is None:
            pos, kw = _roce_mhc_launcher_args(
                runtime,
                hidden,
                norm_eps,
                norm_weight.dtype,
                has_addend=has_addend,
                emit_mxfp8=emit_mxfp8_b,
                release_dependents=release_dependents,
                use_pdl=use_pdl,
                wait_sinkhorn_flag=wait_sinkhorn_flag,
                has_l2_prefetch=has_l2_prefetch_b,
            )
            expected_key = _roce_mhc_post_y_norm_cute.launcher_process_key(*pos, **kw)
        else:
            pos = kw = None
        nbytes = tokens * hidden * 2
        context = (
            torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        )
        with torch.cuda.device(device), context:
            capturing = torch.cuda.is_current_stream_capturing()
            if launcher is not None:
                launcher_key = getattr(launcher, "_process_key", None)
                if launcher_key is not None and launcher_key != expected_key:
                    raise ValueError(
                        "RoCE fused mHC post-Y norm launcher does not match runtime or operand configuration"
                    )
                if capturing:
                    from b12x._lib.compile_plan import DeferredCuTeKernel

                    for dep in getattr(launcher, "__b12x_dependencies__", ()):
                        if isinstance(dep, DeferredCuTeKernel) and dep._resolved is None:
                            raise RuntimeError(
                                "RoCE fused mHC post-Y norm launcher has unloaded deferred programs during CUDA graph capture"
                            )
            else:
                if capturing and not _roce_mhc_post_y_norm_cute.is_launcher_prepared(
                    *pos, **kw
                ):
                    raise RuntimeError(
                        "RoCE fused mHC post-Y norm launcher was not prepared for CUDA graph capture"
                    )
                launcher = _roce_mhc_post_y_norm_cute.get_launcher(*pos, **kw)
            if out is None:
                out = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
            if y is None:
                y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            if emit_mxfp8_b:
                if a_values is None:
                    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
                if a_scales is None:
                    a_scales = torch.empty(
                        (tokens, hidden // 32), dtype=torch.uint8, device=device
                    )
            runtime._order_stream(capturing)
            max_blocks = int(runtime._blocks)
            if wait_sinkhorn_flag:
                active_sms = get_active_sm_count(
                    device, stream=torch.cuda.current_stream(device)
                )
                if active_sms >= 2 and max_blocks >= active_sms:
                    max_blocks = 1 << ((active_sms - 1).bit_length() - 1)
            any_l2_prefetch = bool(
                has_l2_prefetch_b
                and (pf0 is not None or pf1 is not None or pf2 is not None)
            )
            grid_blocks = _roce_mhc_post_y_norm_cute._mhc_grid_blocks(
                tokens,
                max_blocks,
                has_l2_prefetch=any_l2_prefetch,
            )
            stage_counter, tail_counter = runtime._counter_addresses(grid_blocks)
            prefetch_launch_kwargs = (
                {
                    "pf0_address": 0 if pf0 is None else int(pf0.data_ptr()),
                    "pf0_nbytes": 0 if pf0 is None else int(pf0.nbytes),
                    "pf1_address": 0 if pf1 is None else int(pf1.data_ptr()),
                    "pf1_nbytes": 0 if pf1 is None else int(pf1.nbytes),
                    "pf2_address": 0 if pf2 is None else int(pf2.data_ptr()),
                    "pf2_nbytes": 0 if pf2 is None else int(pf2.nbytes),
                }
                if has_l2_prefetch_b
                else {}
            )
            launcher(
                x.data_ptr(),
                residual.data_ptr(),
                prev_post.data_ptr(),
                prev_comb.data_ptr(),
                pre_mix.data_ptr(),
                norm_weight.data_ptr(),
                out.data_ptr(),
                y.data_ptr(),
                tokens,
                nbytes,
                runtime._recv_base,
                runtime._flag_base,
                runtime._send_base,
                runtime._ctrl_base,
                runtime._slot_bytes,
                runtime._epoch_address,
                stage_counter,
                tail_counter,
                runtime._oneshot_ready_address,
                runtime._poison_address,
                runtime.spin_limit,
                grid_blocks,
                addend_address=0 if input_addend is None else input_addend.data_ptr(),
                a_values_address=0 if a_values is None else a_values.data_ptr(),
                a_scales_address=0 if a_scales is None else a_scales.data_ptr(),
                sinkhorn_done_flag_address=(
                    0 if sinkhorn_done_flag is None else sinkhorn_done_flag.data_ptr()
                ),
                **prefetch_launch_kwargs,
            )
            runtime._mark_stream(capturing)
    if not capturing:
        runtime.check_health()
    return out, y, a_values, a_scales


def roce_all_reduce_mhc_post_y_norm(
    runtime,
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    *,
    norm_eps: float,
    input_addend: torch.Tensor | None = None,
    a_values: torch.Tensor | None = None,
    a_scales: torch.Tensor | None = None,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool | None = None,
    sinkhorn_done_flag: torch.Tensor | None = None,
    pf0: torch.Tensor | None = None,
    pf1: torch.Tensor | None = None,
    pf2: torch.Tensor | None = None,
    has_l2_prefetch: bool | None = None,
    stream: object = None,
    launcher=None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run fused RoCE one-shot all-reduce + mHC post-Y RMSNorm [+ MXFP8] on ``runtime``."""
    return _roce_all_reduce_mhc_post_y_norm_core(
        runtime,
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        norm_eps=norm_eps,
        input_addend=input_addend,
        a_values=a_values,
        a_scales=a_scales,
        emit_mxfp8=emit_mxfp8,
        release_dependents=release_dependents,
        use_pdl=use_pdl,
        sinkhorn_done_flag=sinkhorn_done_flag,
        pf0=pf0,
        pf1=pf1,
        pf2=pf2,
        has_l2_prefetch=has_l2_prefetch,
        stream=stream,
        launcher=launcher,
        validate_operands=True,
    )


_DEFAULT_ROCE_ALL_REDUCE = roce_all_reduce_mhc_post_y_norm


def _fused_mhc_allreduce_channel_fits(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
    *,
    device: torch.device | None,
    max_tokens: int,
    supports_fn,
    min_tokens: int = 1,
) -> bool:
    """Validate single-channel PCIe oneshot sentinel capacity and device support."""
    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return False

    tokens = int(tokens)
    hidden = int(hidden)
    if not (min_tokens <= tokens <= max_tokens) or hidden <= 0 or hidden % 8 != 0:
        return False

    world_size = getattr(runtime, "world_size", None)
    rank = getattr(runtime, "rank", None)
    if (
        type(world_size) is not int
        or world_size != getattr(channel, "world_size", None)
        or type(rank) is not int
        or rank != getattr(channel, "rank", None)
    ):
        return False

    payload_bytes = tokens * hidden * 2
    runtime_max = getattr(runtime, "max_size", None)
    if runtime_max is not None and payload_bytes > int(runtime_max):
        return False

    sentinel_cap = _channel_sentinel_capacity_bytes(channel)
    if sentinel_cap is None or payload_bytes > sentinel_cap:
        return False

    target_device = device if device is not None else getattr(channel, "device", None)
    if (
        target_device is None
        or target_device != getattr(channel, "device", None)
        or target_device != getattr(runtime, "device", None)
    ):
        return False

    return bool(supports_fn(target_device, tokens, hidden, norm_dtype, world_size))


def supports_fused_mhc_allreduce(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
    *,
    device: torch.device | None = None,
) -> bool:
    """Return True when fused AllReduce + mHC post-Y RMSNorm fits (PCIe Lamport or RoCE one-shot)."""
    if _is_roce_fused_mhc_runtime(runtime):
        runtime_device = getattr(runtime, "device", None)
        target_device = device if device is not None else runtime_device
        if (
            target_device is None
            or runtime_device is None
            or target_device != runtime_device
        ):
            return False
        return roce_supports_mhc_post_y_norm(runtime, tokens, hidden, norm_dtype)

    try:
        from b12x.norm import mhc as _split_lagged
    except ImportError:
        return False

    supports_fn = getattr(_split_lagged, "supports_cluster_allreduce_post_y_norm", None)
    compile_fn = getattr(_split_lagged, "compile_cluster_allreduce_post_y_norm", None)
    params_fn = getattr(_split_lagged, "oneshot_channel_sentinel_params", None)
    if supports_fn is None or compile_fn is None or params_fn is None:
        return False

    max_tokens = int(getattr(_split_lagged, "CLUSTER_AR_MHC_MAX_TOKENS", 32))
    return _fused_mhc_allreduce_channel_fits(
        runtime,
        tokens,
        hidden,
        norm_dtype,
        device=device,
        max_tokens=max_tokens,
        supports_fn=supports_fn,
    )


def pack_mxfp8_scale_mma(scale_rows: torch.Tensor, hidden: int) -> torch.Tensor:
    """Swizzle row-major ``[tokens, hidden // 32]`` UE8M0 scales into b12x MMA tile layout.

    When ``tokens`` is not a multiple of 128, pads trailing rows with neutral UE8M0
    unit scales (127) before swizzling into ``[1, m_tiles, hidden // 128, 32, 4, 4]``.
    """
    hidden = int(hidden)
    if scale_rows.ndim != 2 or scale_rows.shape[1] != hidden // 32 or hidden % 128 != 0:
        raise ValueError("pack_mxfp8_scale_mma requires [tokens, hidden // 32] with hidden % 128 == 0")
    rows = scale_rows.shape[0]
    padded_rows = ((rows + 127) // 128) * 128
    if padded_rows != rows:
        padded = torch.full(
            (padded_rows, scale_rows.shape[1]),
            127,
            dtype=scale_rows.dtype,
            device=scale_rows.device,
        )
        padded[:rows].copy_(scale_rows)
        scale_rows = padded
    m_tiles, k_tiles = padded_rows // 128, hidden // 128
    return (
        scale_rows.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(1, m_tiles, k_tiles, 32, 4, 4)
    )


def _cluster_size_for_tokens(tokens: int) -> int:
    from b12x.norm import mhc as _split_lagged

    selector = getattr(_split_lagged, "split_lagged_cluster_size", None)
    return 8 if selector is None else int(selector(tokens))


def _allreduce_cluster_size_for_tokens(tokens: int) -> int:
    from b12x.norm import mhc as _split_lagged

    selector = getattr(_split_lagged, "cluster_allreduce_cluster_size", None)
    if selector is not None:
        return int(selector(tokens))
    return _cluster_size_for_tokens(tokens)


def _fn_sinkhorn_bucket(tokens: int) -> int | None:
    from b12x.norm import mhc as _split_lagged

    limit = int(getattr(_split_lagged, "SPLIT_LAGGED_MAX_TOKENS", 8))
    if limit <= 8:
        return None
    return 8 if int(tokens) <= 8 else limit


def _compile_fn_sinkhorn(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    tokens: int,
    *,
    has_done_flag: bool = False,
):
    from b12x.norm.mhc import compile_readonly_fn_sinkhorn

    bucket = _fn_sinkhorn_bucket(tokens)
    extra_kwargs = {"has_done_flag": True} if has_done_flag else {}
    if bucket is None:
        return compile_readonly_fn_sinkhorn(
            ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, **extra_kwargs
        ), None
    return (
        compile_readonly_fn_sinkhorn(
            ordinal,
            hidden,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            max_tokens=bucket,
            **extra_kwargs,
        ),
        bucket,
    )


@torch.library.custom_op("flare::mhc_cluster_post_y_norm", mutates_args=("out", "y"))
def _mhc_cluster_post_y_norm(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor | None,
    prev_comb: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    pre_only: bool,
    norm_eps: float,
) -> None:
    from b12x.norm.mhc import compile_cluster_post_y_norm

    runner = compile_cluster_post_y_norm(
        int(residual.device.index or 0),
        int(residual.shape[-1]),
        pre_only,
        norm_eps,
        norm_weight.dtype,
        cluster_size=_cluster_size_for_tokens(int(residual.shape[0])),
        emit_mxfp8=False,
    )
    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        stream=torch.cuda.current_stream(residual.device),
    )


@_mhc_cluster_post_y_norm.register_fake
def _fake_mhc_cluster_post_y_norm(
    x, residual, prev_post, prev_comb, pre_mix, norm_weight, out, y, pre_only, norm_eps
):
    pass


@torch.library.custom_op(
    "flare::mhc_cluster_post_y_norm_mxfp8",
    mutates_args=("out", "y", "a_values", "a_scales"),
)
def _mhc_cluster_post_y_norm_mxfp8(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor | None,
    prev_comb: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
    pre_only: bool,
    norm_eps: float,
) -> None:
    from b12x.norm.mhc import compile_cluster_post_y_norm

    runner = compile_cluster_post_y_norm(
        int(residual.device.index or 0),
        int(residual.shape[-1]),
        pre_only,
        norm_eps,
        norm_weight.dtype,
        cluster_size=_cluster_size_for_tokens(int(residual.shape[0])),
        emit_mxfp8=True,
    )
    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        a_values=a_values,
        a_scales=a_scales,
        stream=torch.cuda.current_stream(residual.device),
    )


@_mhc_cluster_post_y_norm_mxfp8.register_fake
def _fake_mhc_cluster_post_y_norm_mxfp8(
    x,
    residual,
    prev_post,
    prev_comb,
    pre_mix,
    norm_weight,
    out,
    y,
    a_values,
    a_scales,
    pre_only,
    norm_eps,
):
    pass


@torch.library.custom_op(
    "flare::mhc_cluster_post_y_norm_mxfp8_dense",
    mutates_args=("out", "y", "a_values", "a_scales", "a_scales_mma"),
)
def _mhc_cluster_post_y_norm_mxfp8_dense(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor | None,
    prev_comb: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
    a_scales_mma: torch.Tensor,
    pre_only: bool,
    norm_eps: float,
    min_amax: float,
) -> None:
    from b12x.norm.mhc import compile_cluster_post_y_norm

    runner = compile_cluster_post_y_norm(
        int(residual.device.index or 0),
        int(residual.shape[-1]),
        pre_only,
        norm_eps,
        norm_weight.dtype,
        cluster_size=_cluster_size_for_tokens(int(residual.shape[0])),
        emit_mxfp8=True,
        emit_mxfp8_dense=True,
        min_amax=min_amax,
    )
    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        a_values=a_values,
        a_scales=a_scales,
        a_scales_mma=a_scales_mma,
        stream=torch.cuda.current_stream(residual.device),
    )


@_mhc_cluster_post_y_norm_mxfp8_dense.register_fake
def _fake_mhc_cluster_post_y_norm_mxfp8_dense(
    x,
    residual,
    prev_post,
    prev_comb,
    pre_mix,
    norm_weight,
    out,
    y,
    a_values,
    a_scales,
    a_scales_mma,
    pre_only,
    norm_eps,
    min_amax,
):
    pass


@torch.library.custom_op(
    "flare::start_mhc_fn_sinkhorn",
    mutates_args=(
        "partials",
        "pre_out",
        "post_out",
        "comb_out",
        "arrive_counter",
        "done_flag",
    ),
)
def _start_mhc_fn_sinkhorn(
    residual_out: torch.Tensor,
    trigger: torch.Tensor,
    trigger2: torch.Tensor | None,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    partials: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    stream: int,
    arrive_counter: torch.Tensor | None = None,
    done_flag: torch.Tensor | None = None,
) -> None:
    main = torch.cuda.current_stream(residual_out.device)
    auxiliary = torch.cuda.ExternalStream(stream, device=residual_out.device)
    auxiliary.wait_stream(main)
    runner, _ = _compile_fn_sinkhorn(
        int(residual_out.device.index or 0),
        int(residual_out.shape[-1]),
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        int(residual_out.shape[0]),
        has_done_flag=done_flag is not None,
    )
    run_kwargs: dict[str, object] = {"stream": auxiliary}
    if arrive_counter is not None:
        run_kwargs["arrive_counter"] = arrive_counter
    if done_flag is not None:
        run_kwargs["done_flag"] = done_flag
    with torch.cuda.stream(auxiliary):
        runner(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_out,
            post_out,
            comb_out,
            **run_kwargs,
        )


@_start_mhc_fn_sinkhorn.register_fake
def _fake_start_mhc_fn_sinkhorn(
    residual_out,
    trigger,
    trigger2,
    fn,
    scale,
    bias,
    partials,
    pre_out,
    post_out,
    comb_out,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    stream,
    arrive_counter=None,
    done_flag=None,
):
    pass


@torch.library.custom_op(
    "flare::join_mhc_fn_sinkhorn",
    mutates_args=(
        "dependency",
        "partials",
        "pre_out",
        "post_out",
        "comb_out",
        "arrive_counter",
        "done_flag",
    ),
)
def _join_mhc_fn_sinkhorn(
    residual_out: torch.Tensor,
    dependency: torch.Tensor,
    partials: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    stream: int,
    arrive_counter: torch.Tensor | None = None,
    done_flag: torch.Tensor | None = None,
) -> None:
    torch.cuda.current_stream(residual_out.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=residual_out.device)
    )


@_join_mhc_fn_sinkhorn.register_fake
def _fake_join_mhc_fn_sinkhorn(
    residual_out,
    dependency,
    partials,
    pre_out,
    post_out,
    comb_out,
    stream,
    arrive_counter=None,
    done_flag=None,
):
    pass


@torch.library.custom_op(
    "flare::cluster_mhc_allreduce_post_y_norm",
    mutates_args=("out", "y", "a_values", "a_scales", "sinkhorn_done_flag"),
)
def _cluster_mhc_allreduce_post_y_norm(
    x: torch.Tensor,
    input_addend: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    a_values: torch.Tensor | None,
    a_scales: torch.Tensor | None,
    dependencies: list[torch.Tensor],
    handle: int,
    sinkhorn_done_flag: torch.Tensor | None = None,
    pf0: torch.Tensor | None = None,
    pf1: torch.Tensor | None = None,
    pf2: torch.Tensor | None = None,
) -> None:
    owner = _FUSED_MHC_AR_OWNERS[handle]
    owner._launch(
        x,
        input_addend,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        a_values,
        a_scales,
        sinkhorn_done_flag=sinkhorn_done_flag,
        pf0=pf0,
        pf1=pf1,
        pf2=pf2,
    )


@_cluster_mhc_allreduce_post_y_norm.register_fake
def _fake_cluster_mhc_allreduce_post_y_norm(
    x,
    input_addend,
    residual,
    prev_post,
    prev_comb,
    pre_mix,
    norm_weight,
    out,
    y,
    a_values,
    a_scales,
    dependencies,
    handle,
    sinkhorn_done_flag=None,
    pf0=None,
    pf1=None,
    pf2=None,
):
    pass


_SPLIT_MHC_RUNNERS: dict[tuple, object] = {}


@dataclass(frozen=True)
class PendingMHCSinkhorn:
    residual_out: torch.Tensor
    partials: torch.Tensor
    pre_out: torch.Tensor
    post_out: torch.Tensor
    comb_out: torch.Tensor
    arrive_counter: torch.Tensor | None = None
    done_flag: torch.Tensor | None = None


class SplitLaggedMHC:
    """Split lagged mHC for SM120 decode, verify, and draft (up to b12x's supported M).

    Stage 1 (``post_y_norm``) runs ``ClusterMhcPostYNorm`` on the main stream to
    produce ``(residual_out, normalized)`` and optionally pre-quantized MXFP8
    ``(a_values, a_scales)`` for MXFP8 GEMMs or compact W4A8 micro routed experts.

    Stage 2 (``start_sinkhorn`` / ``finish_sinkhorn``) runs ``ReadOnlyFnPartialM8``
    (M <= 8) or ``ReadOnlyFnPartial`` (9 <= M <= SPLIT_LAGGED_MAX_TOKENS) and
    ``_SplitFinalize`` on ``workspace.auxiliary_stream`` concurrently with the
    sublayer's tensor-parallel AllReduce.
    """

    dense_projection = None
    emit_mxfp8_dense = False
    mxfp8_min_amax = 0.0
    dense_encoded_layout = None

    def __init__(
        self,
        inputs,
        weights: MHCWeights,
        *,
        session,
        workspace: ScratchArena,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_eps: float,
        experts=None,
        emit_mxfp8: bool = False,
        compile_post_y: bool = True,
        emit_done_flag: bool = False,
    ):
        from b12x.norm.mhc import (
            split_lagged_partials_shape,
            supports_split_lagged,
        )

        self.pre_only = len(inputs) == 1
        if len(inputs) not in (1, 4):
            raise ValueError("SplitLaggedMHC requires 1 (pre) or 4 (post_pre) inputs")
        residual = inputs[0 if self.pre_only else 1]
        if (
            residual.ndim != 3
            or residual.shape[1] != 4
            or residual.dtype != torch.bfloat16
        ):
            raise ValueError(
                "SplitLaggedMHC residual requires BF16 [tokens, 4, hidden]"
            )
        if not isinstance(workspace, ScratchArena) or not workspace.overlap:
            raise ValueError("SplitLaggedMHC requires an overlapping ScratchArena")
        tokens, _, hidden = residual.shape
        if not supports_split_lagged(
            residual.device, tokens, hidden, weights.norm.dtype
        ):
            raise ValueError("SplitLaggedMHC geometry or device is not supported")
        if (
            weights.fn.shape != (24, 4 * hidden)
            or weights.fn.dtype != torch.float32
            or weights.scale.shape != (3,)
            or weights.scale.dtype != torch.float32
            or weights.base.shape != (24,)
            or weights.base.dtype != torch.float32
            or weights.norm.shape != (hidden,)
            or weights.norm.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("SplitLaggedMHC weights must match mHC contract")
        for tensor in (weights.fn, weights.scale, weights.base, weights.norm):
            record_numeric_tensor(tensor)

        self.weights = weights
        self.device = residual.device
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.norm_eps = float(norm_eps)
        from hyperflare_recipes.components.side_streams import side_stream

        self.partials_shape = split_lagged_partials_shape(self.tokens, self.hidden)
        self.stream = (
            side_stream(self.device, "mhc")
            if self.device.type == "cuda"
            else workspace.auxiliary_stream
        )
        self.stream_handle = int(self.stream.cuda_stream)
        self.experts = experts
        self.dense_projection = None
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.emit_mxfp8_dense = False
        self.mxfp8_min_amax = 0.0
        self.dense_encoded_layout = None
        self.compile_post_y = bool(compile_post_y)
        self.emit_done_flag = bool(emit_done_flag)
        if self.emit_done_flag and not _supports_readonly_fn_done_flag():
            raise ValueError(
                "SplitLaggedMHC emit_done_flag=True requires b12x compile_readonly_fn_sinkhorn has_done_flag support"
            )
        self.arrive_counter = (
            persistent_zeros((1,), torch.int32, self.device)
            if (self.emit_done_flag or _supports_readonly_fn_fused_m18())
            else None
        )
        self._finalized = False
        register_finalizer(session, self._finalize)

    def functional(self):
        return self

    def _compile_and_load_sinkhorn(self, *, emit_done: bool | None = None):
        from b12x.preparation import load_programs

        ordinal = int(self.device.index or 0)
        emit_done_b = (
            bool(getattr(self, "emit_done_flag", False))
            if emit_done is None
            else bool(emit_done)
        )
        fn_sink, bucket = _compile_fn_sinkhorn(
            ordinal,
            self.hidden,
            self.rms_eps,
            self.hc_eps,
            self.sinkhorn_iters,
            self.tokens,
            has_done_flag=emit_done_b,
        )
        load_programs(fn_sink)
        _SPLIT_MHC_RUNNERS[
            (
                "fn_sink",
                ordinal,
                self.hidden,
                self.rms_eps,
                self.hc_eps,
                self.sinkhorn_iters,
                bucket,
                emit_done_b,
            )
        ] = fn_sink

    def enable_done_flag(self) -> None:
        """Enable GPU-L2 done_flag signaling for concurrent RoCE fused mHC overlap."""
        if not _supports_readonly_fn_done_flag():
            raise ValueError(
                "SplitLaggedMHC emit_done_flag=True requires b12x compile_readonly_fn_sinkhorn has_done_flag support"
            )
        already_enabled = bool(getattr(self, "emit_done_flag", False))
        if getattr(self, "_finalized", False) and not already_enabled:
            self._compile_and_load_sinkhorn(emit_done=True)
        arrive_counter = getattr(self, "arrive_counter", None)
        if arrive_counter is None:
            arrive_counter = persistent_zeros((1,), torch.int32, self.device)
        self.arrive_counter = arrive_counter
        self.emit_done_flag = True

    def _finalize(self):
        from b12x.moe.fused_moe import supports_prequant_mxfp8
        from b12x.preparation import load_programs
        from b12x.norm.mhc import compile_cluster_post_y_norm

        if self.experts is not None and not getattr(
            self.experts, "integrated_routing", False
        ):
            accepts_prequant_dx = getattr(self.experts, "accepts_prequant_mxfp8", None)
            self.emit_mxfp8 = bool(
                self.emit_mxfp8
                or (
                    accepts_prequant_dx is not False
                    and supports_prequant_mxfp8(self.experts.plan, self.tokens)
                )
            )
        self.experts = None
        if (
            self.dense_projection is not None
            and getattr(self.dense_projection, "quantizer_plan", None) is not None
            and getattr(self.dense_projection, "encoded_layout", None) is not None
        ):
            self.emit_mxfp8_dense = True
            self.emit_mxfp8 = False
            self.mxfp8_min_amax = float(
                getattr(self.dense_projection, "mxfp8_min_amax", None) or 0.0
            )
            self.dense_encoded_layout = self.dense_projection.encoded_layout
        self.dense_projection = None
        ordinal = int(self.device.index or 0)
        if self.compile_post_y:
            cluster_size = _cluster_size_for_tokens(self.tokens)
            emit_any_mxfp8 = self.emit_mxfp8 or self.emit_mxfp8_dense
            dense_kw = (
                {"emit_mxfp8_dense": True, "min_amax": self.mxfp8_min_amax}
                if self.emit_mxfp8_dense
                else {}
            )
            post_y = compile_cluster_post_y_norm(
                ordinal,
                self.hidden,
                self.pre_only,
                self.norm_eps,
                self.weights.norm.dtype,
                cluster_size=cluster_size,
                emit_mxfp8=emit_any_mxfp8,
                **dense_kw,
            )
            load_programs(post_y)
            _SPLIT_MHC_RUNNERS[
                (
                    "post_y",
                    ordinal,
                    self.hidden,
                    self.pre_only,
                    self.norm_eps,
                    self.weights.norm.dtype,
                    cluster_size,
                    emit_any_mxfp8,
                    self.emit_mxfp8_dense,
                    self.mxfp8_min_amax,
                )
            ] = post_y
        self._compile_and_load_sinkhorn()
        self._finalized = True

    def post_y_norm(self, *inputs, pre_mix: torch.Tensor, mma_pads=None):
        if self.pre_only:
            (residual,) = inputs
            x = prev_post = prev_comb = None
        else:
            x, residual, prev_post, prev_comb = inputs
        tokens, _, hidden = residual.shape
        device = residual.device
        out = torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=device)
        y = torch.empty((tokens, hidden), dtype=residual.dtype, device=device)
        if self.emit_mxfp8_dense:
            from hyperflare_recipes.components.mla_norm_quant import dense_bases_with_pads

            a_values, a_scales, a_scales_mma = dense_bases_with_pads(
                self.dense_encoded_layout, device, mma_pads
            )
            _mhc_cluster_post_y_norm_mxfp8_dense(
                x,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                self.weights.norm,
                out,
                y,
                a_values,
                a_scales,
                a_scales_mma,
                self.pre_only,
                self.norm_eps,
                self.mxfp8_min_amax,
            )
            return out, y, (a_values, a_scales, a_scales_mma), None
        if self.emit_mxfp8:
            a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
            a_scales = torch.empty(
                (tokens, hidden // 32), dtype=torch.uint8, device=device
            )
            _mhc_cluster_post_y_norm_mxfp8(
                x,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                self.weights.norm,
                out,
                y,
                a_values,
                a_scales,
                self.pre_only,
                self.norm_eps,
            )
            return out, y, a_values, a_scales
        _mhc_cluster_post_y_norm(
            x,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            self.weights.norm,
            out,
            y,
            self.pre_only,
            self.norm_eps,
        )
        return out, y, None, None

    def start_sinkhorn(
        self,
        residual_out: torch.Tensor,
        trigger: torch.Tensor,
        trigger2: torch.Tensor | None = None,
        *,
        anchors=(),
        done_flag: torch.Tensor | None = None,
    ) -> PendingMHCSinkhorn:
        emit_done = bool(getattr(self, "emit_done_flag", False))
        if emit_done and done_flag is None:
            raise ValueError(
                "SplitLaggedMHC prepared with emit_done_flag=True requires done_flag"
            )
        if not emit_done and done_flag is not None:
            raise ValueError(
                "SplitLaggedMHC prepared with emit_done_flag=False does not accept done_flag"
            )
        tokens = residual_out.shape[0]
        device = residual_out.device
        partials = torch.empty(self.partials_shape, dtype=torch.float32, device=device)
        pre_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
        post_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
        comb_out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
        arrive_counter = getattr(self, "arrive_counter", None)
        _start_mhc_fn_sinkhorn(
            residual_out,
            trigger,
            trigger2,
            self.weights.fn,
            self.weights.scale,
            self.weights.base,
            partials,
            pre_out,
            post_out,
            comb_out,
            self.rms_eps,
            self.hc_eps,
            self.sinkhorn_iters,
            self.stream_handle,
            arrive_counter,
            done_flag,
        )
        order_barrier(trigger, [pre_out])
        if trigger2 is not None:
            order_barrier(trigger2, [pre_out])
        for anchor in anchors:
            order_barrier(anchor, [pre_out])
        return PendingMHCSinkhorn(
            residual_out,
            partials,
            pre_out,
            post_out,
            comb_out,
            arrive_counter=arrive_counter,
            done_flag=done_flag,
        )

    def finish_sinkhorn(
        self,
        pending: PendingMHCSinkhorn,
        dependency: torch.Tensor,
        *,
        anchors=(),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _join_mhc_fn_sinkhorn(
            pending.residual_out,
            dependency,
            pending.partials,
            pending.pre_out,
            pending.post_out,
            pending.comb_out,
            self.stream_handle,
            pending.arrive_counter,
            pending.done_flag,
        )
        for anchor in anchors:
            order_barrier(anchor, [pending.pre_out])
        return pending.post_out, pending.comb_out, pending.pre_out


def _check_fused_mhc_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    align: int,
    owner: str = "PreparedFusedMhcAllReducePostYNorm",
) -> None:
    if tensor.device != device:
        raise ValueError(f"{owner} {name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(
            f"{owner} {name} requires dtype in {dtypes}, got {tensor.dtype}"
        )
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"{owner} {name} requires shape {shape}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{owner} {name} must be row-major contiguous")
    if tensor.numel() > 0 and tensor.data_ptr() % align != 0:
        raise ValueError(f"{owner} {name} must be {align}-byte aligned")


class PreparedFusedMhcAllReducePostYNorm:
    """Fused AllReduce + mHC post-Y RMSNorm for lagged mHC (PCIe Lamport or RoCE one-shot).

    Replaces a standalone single-channel PCIe ``OneshotAllReduce`` or RoCE
    ``RoceOneshotAllReduce`` (with optional BF16 input addend) followed by
    ``ClusterMhcPostYNorm`` (with optional bit-exact MXFP8 quantization and
    SM90+/SM120 programmatic dependent launch) in a single kernel launch without
    writing or reading the intermediate ``[tokens, hidden]`` BF16 reduced
    activation in HBM.

    During preparation finalization, PCIe runtimes pre-compile and load all
    Lamport double-buffer phase variants ``(device_slot_selection=False,
    slot_bias=0)`` (pre-capture warmup) and ``(device_slot_selection=True,
    slot_bias in {0, 1})`` (CUDA graph capture) so graph capture performs zero
    compilation and tracks the live channel epoch identically to
    ``PCIeOneshotAllReduce``; RoCE runtimes pre-compile and load one
    ``roce_prepare_mhc_post_y_norm`` launcher bound to the runtime's ABI-15
    double-buffered pinned slots.
    """

    @staticmethod
    def fits(
        runtime,
        tokens: int,
        hidden: int,
        norm_dtype: torch.dtype,
        *,
        device: torch.device | None = None,
    ) -> bool:
        return supports_fused_mhc_allreduce(
            runtime, tokens, hidden, norm_dtype, device=device
        )

    def __init__(
        self,
        inputs,
        weights: MHCWeights,
        *,
        runtime,
        session,
        norm_eps: float,
        has_addend: bool = False,
        emit_mxfp8: bool = False,
        release_dependents: bool = True,
        early_release_dependents: bool = False,
        experts=None,
        wait_sinkhorn_flag: bool = False,
    ):
        if len(inputs) != 4:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm requires 4 post_pre inputs "
                "(x, residual, prev_post, prev_comb)"
            )
        x, residual, prev_post, prev_comb = inputs
        if (
            residual.ndim != 3
            or residual.shape[1] != 4
            or residual.dtype != torch.bfloat16
        ):
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm residual requires BF16 [tokens, 4, hidden]"
            )
        tokens, _, hidden = residual.shape
        if x.shape != (tokens, hidden) or x.dtype != torch.bfloat16:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm branch input requires BF16 [tokens, hidden]"
            )
        if prev_post.shape != (tokens, 4) or prev_post.dtype != torch.float32:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm prev_post requires FP32 [tokens, 4]"
            )
        if prev_comb.shape != (tokens, 4, 4) or prev_comb.dtype != torch.float32:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm prev_comb requires FP32 [tokens, 4, 4]"
            )
        if weights.norm.shape != (hidden,) or weights.norm.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm norm weight requires BF16 or FP32 [hidden]"
            )
        if not self.fits(
            runtime, tokens, hidden, weights.norm.dtype, device=residual.device
        ):
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm runtime, geometry, or fused kernel support is unavailable"
            )
        record_numeric_tensor(weights.norm)

        self.runtime = runtime
        self.weights = weights
        self.device = residual.device
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.world_size = int(runtime.world_size)
        self.rank = int(runtime.rank)
        self.norm_eps = float(norm_eps)
        self.has_addend = bool(has_addend)
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.release_dependents = bool(release_dependents)
        self.experts = experts
        self.dense_projection = None
        self._is_roce = _is_roce_fused_mhc_runtime(runtime)
        self.wait_sinkhorn_flag = bool(wait_sinkhorn_flag)
        if self.wait_sinkhorn_flag and not self._is_roce:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm wait_sinkhorn_flag requires a live RoCE one-shot runtime"
            )
        self.sinkhorn_done_flag = (
            persistent_zeros((1,), torch.int32, self.device)
            if self.wait_sinkhorn_flag
            else None
        )
        self.prefetch_tensors: tuple[torch.Tensor, ...] = ()
        self.has_l2_prefetch = False
        self._roce_runner = None
        self._roce_expected_key = None
        self._runners: dict[tuple[bool, int], object] = {}
        self._finalized = False
        self.handle = next(_FUSED_MHC_AR_HANDLES)
        _FUSED_MHC_AR_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

    def _prepare_roce_runner(
        self,
        *,
        wait_sinkhorn_flag: bool | None = None,
        has_l2_prefetch: bool | None = None,
    ):
        from b12x.preparation import load_programs

        wait_b = (
            self.wait_sinkhorn_flag
            if wait_sinkhorn_flag is None
            else bool(wait_sinkhorn_flag)
        )
        prefetch_b = (
            self.has_l2_prefetch
            if has_l2_prefetch is None
            else bool(has_l2_prefetch)
        )
        extra_kwargs: dict[str, bool] = {}
        if wait_b:
            extra_kwargs["wait_sinkhorn_flag"] = True
        if prefetch_b:
            extra_kwargs["has_l2_prefetch"] = True
        runner = roce_prepare_mhc_post_y_norm(
            self.runtime,
            self.hidden,
            self.norm_eps,
            self.weights.norm.dtype,
            has_addend=self.has_addend,
            emit_mxfp8=self.emit_mxfp8,
            release_dependents=self.release_dependents,
            **extra_kwargs,
        )
        load_programs(runner)
        return runner

    def set_l2_prefetch_tensors(self, tensors) -> bool:
        """Bind up to three persistent weight tensors for RoCE poll-RTT TMA L2 prefetch."""
        if not self._is_roce:
            return False
        from hyperflare_recipes.components._l2_prefetch_cute import (
            collect_prefetch_tensors,
        )

        valid = collect_prefetch_tensors(tensors, device=self.device, max_count=3)
        if not valid:
            return False
        already_enabled = self.has_l2_prefetch
        runner = self._roce_runner
        if self._finalized and not already_enabled:
            runner = self._prepare_roce_runner(has_l2_prefetch=True)
        self._roce_runner = runner
        self._roce_expected_key = getattr(runner, "_process_key", None)
        self.prefetch_tensors = valid
        self.has_l2_prefetch = True
        return True

    def enable_wait_sinkhorn_flag(self) -> None:
        """Enable GPU-L2 Sinkhorn done-flag synchronization on this RoCE fused mHC boundary."""
        if not self._is_roce:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm wait_sinkhorn_flag requires a live RoCE one-shot runtime"
            )
        already_enabled = self.wait_sinkhorn_flag
        runner = self._roce_runner
        if self._finalized and not already_enabled:
            runner = self._prepare_roce_runner(wait_sinkhorn_flag=True)
        flag = self.sinkhorn_done_flag
        if flag is None:
            flag = persistent_zeros((1,), torch.int32, self.device)
        self._roce_runner = runner
        self._roce_expected_key = getattr(runner, "_process_key", None)
        self.sinkhorn_done_flag = flag
        self.wait_sinkhorn_flag = True

    def _channel(self):
        channel = _resolve_oneshot_channel(self.runtime)
        if channel is None:
            raise RuntimeError(
                "PreparedFusedMhcAllReducePostYNorm requires a live single-channel PCIe oneshot channel"
            )
        return channel

    def functional(self, *, session=None):
        return self

    def _transport(self) -> str:
        from b12x.norm import mhc as _split_lagged

        selector = getattr(_split_lagged, "cluster_allreduce_transport", None)
        return "auto" if selector is None else str(selector(self.tokens, self.world_size))

    def _compile_variant(self, device_slot_selection: bool, slot_bias: int):
        from b12x.norm.mhc import compile_cluster_allreduce_post_y_norm

        ordinal = int(self.device.index or 0)
        cluster_size = _allreduce_cluster_size_for_tokens(self.tokens)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        extra_kwargs: dict[str, object] = {}
        try:
            params = inspect.signature(compile_cluster_allreduce_post_y_norm).parameters
        except (TypeError, ValueError):
            params = ()
        if "transport" in params:
            extra_kwargs["transport"] = self._transport()
        return compile_cluster_allreduce_post_y_norm(
            ordinal,
            self.hidden,
            self.world_size,
            self.rank,
            self.norm_eps,
            self.weights.norm.dtype,
            cluster_size=cluster_size,
            emit_mxfp8=self.emit_mxfp8,
            has_addend=self.has_addend,
            device_slot_selection=device_slot_selection,
            slot_bias=bias,
            release_dependents=self.release_dependents,
            **extra_kwargs,
        )

    def _finalize(self):
        from b12x.moe.fused_moe import supports_prequant_mxfp8
        from b12x.preparation import load_programs

        if self.experts is not None and not getattr(
            self.experts, "integrated_routing", False
        ):
            accepts_prequant_dx = getattr(self.experts, "accepts_prequant_mxfp8", None)
            self.emit_mxfp8 = bool(
                self.emit_mxfp8
                or (
                    accepts_prequant_dx is not False
                    and supports_prequant_mxfp8(self.experts.plan, self.tokens)
                )
            )
        self.experts = None
        if (
            not self.emit_mxfp8
            and self.dense_projection is not None
            and getattr(self.dense_projection, "encoded_layout", None) is not None
        ):
            self.emit_mxfp8 = True
        self.dense_projection = None
        if self._is_roce:
            runner = self._prepare_roce_runner()
            self._roce_runner = runner
            self._roce_expected_key = getattr(runner, "_process_key", None)
            self._finalized = True
            return
        ordinal = int(self.device.index or 0)
        cluster_size = _allreduce_cluster_size_for_tokens(self.tokens)
        transport = self._transport()
        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            runner = self._compile_variant(dev_sel, bias)
            load_programs(runner)
            self._runners[(dev_sel, bias)] = runner
            _SPLIT_MHC_RUNNERS[
                (
                    "fused_ar_post_y",
                    ordinal,
                    self.hidden,
                    self.world_size,
                    self.rank,
                    self.norm_eps,
                    self.weights.norm.dtype,
                    cluster_size,
                    self.emit_mxfp8,
                    self.has_addend,
                    dev_sel,
                    bias,
                    self.release_dependents,
                    transport,
                )
            ] = runner
        self._finalized = True

    def _validate_operands(
        self,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        a_values: torch.Tensor | None,
        a_scales: torch.Tensor | None,
        *,
        max_tokens: int,
        sinkhorn_done_flag: torch.Tensor | None = None,
        expected_wait_sinkhorn_flag: bool | None = None,
    ) -> int:
        tokens, _ = _validate_fused_mhc_operands(
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values,
            a_scales,
            device=self.device,
            norm_dtypes=(self.weights.norm.dtype,),
            emit_mxfp8=self.emit_mxfp8,
            sinkhorn_done_flag=sinkhorn_done_flag,
            require_outputs=True,
            expected_hidden=self.hidden,
            max_tokens=max_tokens,
            expected_has_addend=self.has_addend,
            expected_wait_sinkhorn_flag=expected_wait_sinkhorn_flag,
            owner="PreparedFusedMhcAllReducePostYNorm",
        )
        return tokens

    def _validate_roce_launch(
        self,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        a_values: torch.Tensor | None,
        a_scales: torch.Tensor | None,
        *,
        sinkhorn_done_flag: torch.Tensor | None = None,
    ) -> None:
        if not _is_roce_fused_mhc_runtime(self.runtime):
            raise RuntimeError(
                "PreparedFusedMhcAllReducePostYNorm requires a live RoCE runtime with fused mHC support"
            )
        if (
            getattr(self.runtime, "rank", None),
            getattr(self.runtime, "world_size", None),
            getattr(self.runtime, "device", None),
        ) != (self.rank, self.world_size, self.device):
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm RoCE runtime does not match the prepared rank, world size, and device"
            )
        if self._roce_runner is None:
            raise RuntimeError(
                "PreparedFusedMhcAllReducePostYNorm requires finalization before launch"
            )
        tokens = self._validate_operands(
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values,
            a_scales,
            max_tokens=self.tokens,
            sinkhorn_done_flag=sinkhorn_done_flag,
            expected_wait_sinkhorn_flag=self.wait_sinkhorn_flag,
        )
        if not _roce_geometry_supported(
            self.runtime, tokens, self.hidden, norm_weight.dtype
        ):
            raise ValueError(
                f"PreparedFusedMhcAllReducePostYNorm geometry tokens={tokens}, hidden={self.hidden}, "
                f"norm_dtype={norm_weight.dtype} is not supported by the RoCE runtime"
            )

    def _validate_runtime_launch(
        self,
        channel,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        a_values: torch.Tensor | None,
        a_scales: torch.Tensor | None,
    ) -> None:
        from b12x.norm import mhc as _split_lagged

        max_tokens = int(getattr(_split_lagged, "CLUSTER_AR_MHC_MAX_TOKENS", 32))
        tokens = self._validate_operands(
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values,
            a_scales,
            max_tokens=min(self.tokens, max_tokens),
        )
        hidden = self.hidden
        payload_bytes = tokens * hidden * 2
        runtime_max = getattr(self.runtime, "max_size", None)
        if runtime_max is not None and payload_bytes > int(runtime_max):
            raise ValueError(
                f"PreparedFusedMhcAllReducePostYNorm payload ({payload_bytes} bytes) "
                f"exceeds runtime max_size ({int(runtime_max)} bytes)"
            )
        if (getattr(channel, "rank", None), getattr(channel, "world_size", None), getattr(channel, "device", None)) != (self.rank, self.world_size, self.device):
            raise ValueError("fused mHC channel does not match the prepared rank and device")
        required_phases = ((False, 0), (True, 0), (True, 1))
        if any(self._runners.get(phase) is None for phase in required_phases):
            raise RuntimeError("fused mHC requires all channel phases to be prepared before launch")
        sentinel_cap = _channel_sentinel_capacity_bytes(channel)
        if sentinel_cap is None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm requires live Lamport sentinel storage"
            )
        if payload_bytes > sentinel_cap:
            raise ValueError(
                f"PreparedFusedMhcAllReducePostYNorm payload ({payload_bytes} bytes) "
                f"exceeds live sentinel shard capacity ({sentinel_cap} bytes)"
            )

    def _launch(
        self,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        a_values: torch.Tensor | None,
        a_scales: torch.Tensor | None,
        *,
        sinkhorn_done_flag: torch.Tensor | None = None,
        pf0: torch.Tensor | None = None,
        pf1: torch.Tensor | None = None,
        pf2: torch.Tensor | None = None,
    ) -> None:
        if self._is_roce:
            self._validate_roce_launch(
                x,
                input_addend,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                norm_weight,
                out,
                y,
                a_values,
                a_scales,
                sinkhorn_done_flag=sinkhorn_done_flag,
            )
            extra_roce_kwargs: dict[str, object] = {}
            if self.wait_sinkhorn_flag:
                extra_roce_kwargs["sinkhorn_done_flag"] = sinkhorn_done_flag
            if self.has_l2_prefetch:
                extra_roce_kwargs["pf0"] = pf0
                extra_roce_kwargs["pf1"] = pf1
                extra_roce_kwargs["pf2"] = pf2
                extra_roce_kwargs["has_l2_prefetch"] = True
            elif pf0 is not None or pf1 is not None or pf2 is not None:
                raise ValueError(
                    "PreparedFusedMhcAllReducePostYNorm with has_l2_prefetch=False does not accept prefetch tensors"
                )
            if roce_all_reduce_mhc_post_y_norm is _DEFAULT_ROCE_ALL_REDUCE:
                _roce_all_reduce_mhc_post_y_norm_core(
                    self.runtime,
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    pre_mix,
                    norm_weight,
                    out,
                    y,
                    norm_eps=self.norm_eps,
                    input_addend=input_addend,
                    a_values=a_values,
                    a_scales=a_scales,
                    emit_mxfp8=self.emit_mxfp8,
                    release_dependents=self.release_dependents,
                    launcher=self._roce_runner,
                    validate_operands=False,
                    expected_key=self._roce_expected_key,
                    **extra_roce_kwargs,
                )
            else:
                roce_all_reduce_mhc_post_y_norm(
                    self.runtime,
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    pre_mix,
                    norm_weight,
                    out,
                    y,
                    norm_eps=self.norm_eps,
                    input_addend=input_addend,
                    a_values=a_values,
                    a_scales=a_scales,
                    emit_mxfp8=self.emit_mxfp8,
                    release_dependents=self.release_dependents,
                    launcher=self._roce_runner,
                    **extra_roce_kwargs,
                )
            return
        if sinkhorn_done_flag is not None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm with wait_sinkhorn_flag=False does not accept sinkhorn_done_flag"
            )

        from b12x.norm.mhc import oneshot_channel_sentinel_params

        channel = self._channel()
        self._validate_runtime_launch(
            channel,
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values,
            a_scales,
        )
        (
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            device_slot_selection,
            slot_bias,
        ) = oneshot_channel_sentinel_params(channel)
        key = (bool(device_slot_selection), int(slot_bias) & 1 if device_slot_selection else 0)
        runner = self._runners[key]
        stream = (
            torch.cuda.current_stream(residual.device)
            if residual.device.type == "cuda"
            else None
        )
        runner(
            peer_table_address,
            signal_table_address,
            x,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            shard_packs=shard_packs,
            payload_ready_region_packs=payload_ready_region_packs,
            input_addend=input_addend,
            a_values=a_values,
            a_scales=a_scales,
            stream=stream,
        )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        *,
        pre_mix: torch.Tensor,
        input_addend: torch.Tensor | None = None,
        dependencies=(),
        sinkhorn_done_flag: torch.Tensor | None = None,
    ):
        if self.has_addend and input_addend is None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm with has_addend=True requires input_addend"
            )
        if not self.has_addend and input_addend is not None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm with has_addend=False does not accept input_addend"
            )
        if self.wait_sinkhorn_flag:
            if sinkhorn_done_flag is None:
                sinkhorn_done_flag = self.sinkhorn_done_flag
            if sinkhorn_done_flag is None:
                raise ValueError(
                    "PreparedFusedMhcAllReducePostYNorm with wait_sinkhorn_flag=True requires sinkhorn_done_flag"
                )
        elif sinkhorn_done_flag is not None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm with wait_sinkhorn_flag=False does not accept sinkhorn_done_flag"
            )
        if residual.ndim != 3 or residual.shape[1] != 4:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm residual requires [tokens, 4, hidden]"
            )
        tokens, _, hidden = residual.shape
        device = residual.device
        out = torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=device)
        y = torch.empty((tokens, hidden), dtype=residual.dtype, device=device)
        if self.emit_mxfp8:
            a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
            a_scales = torch.empty(
                (tokens, hidden // 32), dtype=torch.uint8, device=device
            )
        else:
            a_values = None
            a_scales = None
        if self.has_l2_prefetch and self.prefetch_tensors:
            pfs = self.prefetch_tensors
            pf0 = pfs[0] if len(pfs) > 0 else None
            pf1 = pfs[1] if len(pfs) > 1 else None
            pf2 = pfs[2] if len(pfs) > 2 else None
            _cluster_mhc_allreduce_post_y_norm(
                x,
                input_addend,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                self.weights.norm,
                out,
                y,
                a_values,
                a_scales,
                list(dependencies),
                self.handle,
                sinkhorn_done_flag,
                pf0,
                pf1,
                pf2,
            )
        else:
            _cluster_mhc_allreduce_post_y_norm(
                x,
                input_addend,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                self.weights.norm,
                out,
                y,
                a_values,
                a_scales,
                list(dependencies),
                self.handle,
                sinkhorn_done_flag,
            )
        return out, y, a_values, a_scales


def link_fused_mhc_sublayer(
    producer_hc,
    fused_mhc,
) -> bool:
    """Enable RTT-hidden GPU-L2 Sinkhorn signaling between ``producer_hc`` and ``fused_mhc``."""
    if (
        not isinstance(producer_hc, SplitLaggedMHC)
        or not isinstance(fused_mhc, PreparedFusedMhcAllReducePostYNorm)
        or not getattr(fused_mhc, "_is_roce", False)
        or not _supports_readonly_fn_done_flag()
    ):
        return False
    prev_emit = bool(getattr(producer_hc, "emit_done_flag", False))
    prev_counter = getattr(producer_hc, "arrive_counter", None)
    producer_hc.enable_done_flag()
    try:
        fused_mhc.enable_wait_sinkhorn_flag()
    except Exception:
        producer_hc.emit_done_flag = prev_emit
        producer_hc.arrive_counter = prev_counter
        raise
    return True


def link_fused_mhc_layers(layers) -> None:
    """Defer FFN AllReduce into the following layer's fused AllReduce+mHC when both fit.

    When both layers share a live RoCE one-shot runtime and ``b12x`` supports
    GPU-L2 Sinkhorn ``done_flag`` signaling, also defer ``prev_layer.ffn_hc``
    Sinkhorn to execute concurrently with ``next_layer.attn_fused_mhc``'s RoCE
    NIC poll RTT rather than overlapping with ``prev_layer``'s MoE FFN.
    """
    for prev_layer, next_layer in zip(layers, layers[1:]):
        next_attn = getattr(next_layer, "attn_fused_mhc", None)
        if (
            getattr(prev_layer, "split_mhc", False)
            and prev_layer.post is None
            and getattr(next_layer, "split_mhc", False)
            and next_layer.carry
            and next_layer.engram is None
            and next_attn is not None
            and getattr(prev_layer, "fused_mhc_runtime", None) is next_attn.runtime
            and getattr(next_attn, "has_addend", True)
        ):
            prev_layer.defer_mlp_reduce = True
            if link_fused_mhc_sublayer(
                getattr(prev_layer, "ffn_hc", None), next_attn
            ):
                prev_layer.defer_ffn_sinkhorn = True
                next_layer.prev_ffn_hc = prev_layer.ffn_hc


def _resolve_nonlagged_mhc_public_api():
    """Return the public ``b12x.norm.mhc`` non-lagged fused AllReduce symbols, or ``None``."""
    try:
        from b12x.norm import mhc as _mhc_public

        supports_fn = getattr(_mhc_public, "supports_nonlagged_allreduce_mhc", None)
        if supports_fn is None:
            return None
        compile_fn = getattr(_mhc_public, "compile_nonlagged_allreduce_mhc", None)
        max_tokens = getattr(_mhc_public, "NONLAGGED_AR_MHC_MAX_TOKENS", None)
        partial_cols = getattr(_mhc_public, "NONLAGGED_AR_MHC_PARTIAL_COLS", None)
        partials_shape_fn = getattr(_mhc_public, "nonlagged_ar_mhc_partials_shape", None)
        params_fn = getattr(_mhc_public, "oneshot_channel_sentinel_params", None)
    except (ImportError, AttributeError):
        return None

    if (
        compile_fn is None
        or max_tokens is None
        or partial_cols is None
        or partials_shape_fn is None
        or params_fn is None
    ):
        return None

    return (
        int(max_tokens),
        int(partial_cols),
        compile_fn,
        partials_shape_fn,
        supports_fn,
    )


def fused_nonlagged_mhc_allreduce_fits(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
    *,
    device: torch.device | None = None,
    sinkhorn_iters: int | None = None,
    _ignore_token_bounds: bool = False,
) -> bool:
    """Return True when two-kernel PDL fused Lamport AllReduce + non-lagged mHC fits."""
    if sinkhorn_iters is not None and (
        type(sinkhorn_iters) is not int or sinkhorn_iters < 1
    ):
        return False
    if int(hidden) <= 0 or int(hidden) % 32 != 0:
        return False
    api = _resolve_nonlagged_mhc_public_api()
    if api is None:
        return False
    kernel_max_tokens, _, _, partials_shape_fn, supports_fn = api
    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return False
    world_size = getattr(runtime, "world_size", None)
    if type(world_size) is not int or world_size < 2:
        return False
    if _ignore_token_bounds:
        min_tokens = 1
        max_tokens = kernel_max_tokens
    else:
        bounds = nonlagged_mhc_allreduce_token_bounds(world_size)
        if bounds is None:
            return False
        min_tokens, policy_max_tokens = bounds
        max_tokens = min(kernel_max_tokens, policy_max_tokens)
    if int(tokens) < min_tokens or int(tokens) > max_tokens:
        return False
    target_device = device if device is not None else getattr(channel, "device", None)
    if target_device is not None and not isinstance(target_device, torch.device):
        try:
            target_device = torch.device(target_device)
        except Exception:
            return False
    if isinstance(target_device, torch.device) and target_device.type == "cuda":
        try:
            if torch.cuda.get_device_capability(target_device) != (12, 0):
                return False
            from b12x.preparation import get_active_sm_count

            sm_count = int(get_active_sm_count(target_device))
            if sm_count <= 0:
                return False
            _, _, splits = partials_shape_fn(int(tokens), int(hidden), sm_count)
            if int(splits) <= 0:
                return False
        except Exception:
            return False
    return _fused_mhc_allreduce_channel_fits(
        runtime,
        tokens,
        hidden,
        norm_dtype,
        device=device,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        supports_fn=supports_fn,
    )


@torch.library.custom_op(
    "flare::nonlagged_mhc_allreduce_post_pre",
    mutates_args=("partials", "out", "post_out", "comb_out", "y"),
)
def _nonlagged_mhc_allreduce_post_pre(
    x: torch.Tensor,
    input_addend: torch.Tensor | None,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    partials: torch.Tensor,
    out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    y: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    owner = _FUSED_MHC_AR_OWNERS[handle]
    owner._launch(
        x,
        input_addend,
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_weight,
        partials,
        out,
        post_out,
        comb_out,
        y,
    )


@_nonlagged_mhc_allreduce_post_pre.register_fake
def _fake_nonlagged_mhc_allreduce_post_pre(
    x,
    input_addend,
    residual,
    prev_post,
    prev_comb,
    fn,
    scale,
    bias,
    norm_weight,
    partials,
    out,
    post_out,
    comb_out,
    y,
    dependencies,
    handle,
):
    pass


class PreparedFusedNonLaggedMhcAllReduce:
    """Fused Lamport-sentinel PCIe AllReduce + non-lagged mHC post_pre + Gram RMSNorm.

    Replaces a standalone single-channel PCIe ``OneshotAllReduce`` (with optional
    BF16 input addend) followed by non-lagged ``PreparedMHC`` (``post_pre``) with
    two SM120 PDL-chained kernels that overlap peer PCIe transfers with ``fn`` and
    ``residual`` loads and avoid materializing the reduced ``[tokens, hidden]``
    activation in HBM.

    Pre-compiles and loads all Lamport double-buffer phase variants
    ``(device_slot_selection=False, slot_bias=0)`` and
    ``(device_slot_selection=True, slot_bias in {0, 1})`` during preparation
    finalization so CUDA graph capture performs zero compilation and tracks the
    live channel epoch identically to ``PCIeOneshotAllReduce``.
    """

    @staticmethod
    def fits(
        runtime,
        tokens: int,
        hidden: int,
        norm_dtype: torch.dtype,
        *,
        device: torch.device | None = None,
        sinkhorn_iters: int | None = None,
        _ignore_token_bounds: bool = False,
    ) -> bool:
        return fused_nonlagged_mhc_allreduce_fits(
            runtime,
            tokens,
            hidden,
            norm_dtype,
            device=device,
            sinkhorn_iters=sinkhorn_iters,
            _ignore_token_bounds=_ignore_token_bounds,
        )

    def __init__(
        self,
        inputs,
        weights: MHCWeights,
        *,
        runtime,
        session,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_eps: float,
        has_addend: bool = False,
        release_dependents: bool = True,
        _ignore_token_bounds: bool = False,
    ):
        owner = type(self).__name__
        api = _resolve_nonlagged_mhc_public_api()
        if api is None:
            raise ValueError(
                f"{owner} runtime, geometry, or b12x build is not supported"
            )
        _, partial_cols, _, partials_shape_fn, _ = api

        if len(inputs) != 4:
            raise ValueError(
                f"{owner} requires 4 post_pre inputs (x, residual, prev_post, prev_comb)"
            )
        x, residual, prev_post, prev_comb = inputs
        if (
            residual.ndim != 3
            or residual.shape[1] != 4
            or residual.dtype != torch.bfloat16
        ):
            raise ValueError(f"{owner} residual requires BF16 [tokens, 4, hidden]")
        tokens, _, hidden = residual.shape
        if x.shape != (tokens, hidden) or x.dtype != torch.bfloat16:
            raise ValueError(f"{owner} branch input requires BF16 [tokens, hidden]")
        if prev_post.shape != (tokens, 4) or prev_post.dtype != torch.float32:
            raise ValueError(f"{owner} prev_post requires FP32 [tokens, 4]")
        if prev_comb.shape != (tokens, 4, 4) or prev_comb.dtype != torch.float32:
            raise ValueError(f"{owner} prev_comb requires FP32 [tokens, 4, 4]")
        if (
            weights.fn.shape != (24, 4 * hidden)
            or weights.fn.dtype != torch.float32
            or weights.scale.shape != (3,)
            or weights.scale.dtype != torch.float32
            or weights.base.shape != (24,)
            or weights.base.dtype != torch.float32
            or weights.norm.shape != (hidden,)
            or weights.norm.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(f"{owner} weights must match mHC contract")
        if type(sinkhorn_iters) is not int or sinkhorn_iters < 1:
            raise ValueError(
                f"{owner} requires positive integer sinkhorn_iters, got {sinkhorn_iters!r}"
            )
        if not self.fits(
            runtime,
            tokens,
            hidden,
            weights.norm.dtype,
            device=residual.device,
            sinkhorn_iters=sinkhorn_iters,
            _ignore_token_bounds=_ignore_token_bounds,
        ):
            raise ValueError(
                f"{owner} runtime, geometry, or b12x build is not supported"
            )
        for tensor in (weights.fn, weights.scale, weights.base, weights.norm):
            record_numeric_tensor(tensor)

        self.runtime = runtime
        self.weights = weights
        self.device = residual.device
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.world_size = int(runtime.world_size)
        self.rank = int(runtime.rank)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = sinkhorn_iters
        self.norm_eps = float(norm_eps)
        self.has_addend = bool(has_addend)
        self.release_dependents = bool(release_dependents)
        self.partial_cols = int(partial_cols)
        self._active_sm_count: int | None = None
        if self.device.type == "cuda":
            from b12x.preparation import get_active_sm_count

            sm_count = int(get_active_sm_count(self.device))
            if sm_count <= 0:
                raise ValueError(
                    f"{owner} requires positive active SM count, got {sm_count}"
                )
            _, partial_cols_cuda, splits = partials_shape_fn(
                self.tokens, self.hidden, sm_count
            )
            if int(splits) <= 0:
                raise ValueError(
                    f"{owner} requires positive split count for "
                    f"tokens={self.tokens}, hidden={self.hidden}, active_sms={sm_count}"
                )
            self._active_sm_count = sm_count
            self.partial_cols = int(partial_cols_cuda)
            self.splits = int(splits)
        else:
            self.splits = self.hidden // 32
        self._runners: dict[tuple[bool, int], object] = {}
        self.handle = next(_FUSED_MHC_AR_HANDLES)
        _FUSED_MHC_AR_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

    def _channel(self):
        channel = _resolve_oneshot_channel(self.runtime)
        if channel is None:
            raise RuntimeError(
                f"{type(self).__name__} requires a live single-channel PCIe oneshot channel"
            )
        return channel

    def functional(self, *, session=None):
        return self

    def _runner_cache_key(self, device_slot_selection: bool, slot_bias: int) -> tuple:
        ordinal = int(self.device.index or 0)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        return (
            self.device.type,
            ordinal,
            self._active_sm_count,
            self.hidden,
            self.world_size,
            self.rank,
            self.tokens,
            self.rms_eps,
            self.hc_eps,
            self.norm_eps,
            self.sinkhorn_iters,
            self.weights.norm.dtype,
            self.has_addend,
            bool(device_slot_selection),
            bias,
            self.release_dependents,
        )

    def _compile_variant(self, device_slot_selection: bool, slot_bias: int):
        api = _resolve_nonlagged_mhc_public_api()
        if api is None:
            raise ValueError(
                f"{type(self).__name__} runtime, geometry, or b12x build is not supported"
            )
        _, _, compile_nonlagged_allreduce_mhc, _, _ = api

        ordinal = int(self.device.index or 0)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        extra_kwargs: dict[str, object] = {}
        if self._active_sm_count is not None:
            try:
                params = inspect.signature(compile_nonlagged_allreduce_mhc).parameters
            except (TypeError, ValueError):
                params = ()
            if "available_sms" in params:
                extra_kwargs["available_sms"] = self._active_sm_count
        return compile_nonlagged_allreduce_mhc(
            ordinal,
            self.hidden,
            self.world_size,
            self.rank,
            self.tokens,
            self.rms_eps,
            self.hc_eps,
            self.norm_eps,
            self.sinkhorn_iters,
            self.weights.norm.dtype,
            has_allreduce=True,
            has_addend=self.has_addend,
            device_slot_selection=device_slot_selection,
            slot_bias=bias,
            release_dependents=self.release_dependents,
            **extra_kwargs,
        )

    def _finalize(self) -> None:
        from b12x.preparation import load_programs

        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            key = self._runner_cache_key(dev_sel, bias)
            runner = _NONLAGGED_MHC_RUNNERS.get(key)
            if runner is None:
                runner = self._compile_variant(dev_sel, bias)
                _NONLAGGED_MHC_RUNNERS[key] = runner
            load_programs(runner)
            self._runners[(dev_sel, bias)] = runner

    def _check_addend_arg(self, input_addend: torch.Tensor | None) -> None:
        owner = type(self).__name__
        if self.has_addend and input_addend is None:
            raise ValueError(f"{owner} with has_addend=True requires input_addend")
        if not self.has_addend and input_addend is not None:
            raise ValueError(
                f"{owner} with has_addend=False does not accept input_addend"
            )

    def _validate_runtime_launch(
        self,
        channel,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor,
        norm_weight: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        y: torch.Tensor,
    ) -> None:
        owner = type(self).__name__
        if (
            residual.ndim != 3
            or residual.shape[1] != 4
            or residual.shape[2] != self.hidden
        ):
            raise ValueError(
                f"{owner} residual requires shape [tokens, 4, {self.hidden}], "
                f"got {tuple(residual.shape)}"
            )
        tokens = int(residual.shape[0])
        if tokens != self.tokens:
            raise ValueError(f"{owner} requires tokens == {self.tokens}, got {tokens}")
        hidden = self.hidden
        device = self.device
        _check_fused_mhc_operand(
            "x",
            x,
            shape=(tokens, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
        )
        self._check_addend_arg(input_addend)
        if input_addend is not None:
            _check_fused_mhc_operand(
                "input_addend",
                input_addend,
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                device=device,
                align=16,
                owner=owner,
            )
        _check_fused_mhc_operand(
            "residual",
            residual,
            shape=(tokens, 4, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "prev_post",
            prev_post,
            shape=(tokens, 4),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "prev_comb",
            prev_comb,
            shape=(tokens, 4, 4),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "norm_weight",
            norm_weight,
            shape=(hidden,),
            dtypes=(self.weights.norm.dtype,),
            device=device,
            align=2 if self.weights.norm.dtype == torch.bfloat16 else 4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "fn",
            fn,
            shape=(24, 4 * hidden),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "scale",
            scale,
            shape=(3,),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "bias",
            bias,
            shape=(24,),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "partials",
            partials,
            shape=(tokens, self.partial_cols, self.splits),
            dtypes=(torch.float32,),
            device=device,
            align=16,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "out",
            out,
            shape=(tokens, 4, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "post_out",
            post_out,
            shape=(tokens, 4),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "comb_out",
            comb_out,
            shape=(tokens, 4, 4),
            dtypes=(torch.float32,),
            device=device,
            align=4,
            owner=owner,
        )
        _check_fused_mhc_operand(
            "y",
            y,
            shape=(tokens, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
        )
        payload_bytes = tokens * hidden * 2
        runtime_max = getattr(self.runtime, "max_size", None)
        if runtime_max is not None and payload_bytes > int(runtime_max):
            raise ValueError(
                f"{owner} payload ({payload_bytes} bytes) "
                f"exceeds runtime max_size ({int(runtime_max)} bytes)"
            )
        if (
            getattr(channel, "rank", None),
            getattr(channel, "world_size", None),
            getattr(channel, "device", None),
        ) != (self.rank, self.world_size, self.device):
            raise ValueError(
                f"{owner} channel does not match the prepared rank and device"
            )
        required_phases = ((False, 0), (True, 0), (True, 1))
        if any(self._runners.get(phase) is None for phase in required_phases):
            raise RuntimeError(
                f"{owner} missing precompiled runner for one or more channel phases; "
                "finalize preparation before execution"
            )
        sentinel_cap = _channel_sentinel_capacity_bytes(channel)
        if sentinel_cap is None:
            raise ValueError(f"{owner} requires live Lamport sentinel storage")
        if payload_bytes > sentinel_cap:
            raise ValueError(
                f"{owner} payload ({payload_bytes} bytes) "
                f"exceeds live sentinel shard capacity ({sentinel_cap} bytes)"
            )

    def _launch(
        self,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor,
        norm_weight: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        y: torch.Tensor,
    ) -> None:
        from b12x.norm.mhc import oneshot_channel_sentinel_params

        channel = self._channel()
        self._validate_runtime_launch(
            channel,
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
        )
        (
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            device_slot_selection,
            slot_bias,
        ) = oneshot_channel_sentinel_params(channel)
        key = (
            bool(device_slot_selection),
            int(slot_bias) & 1 if device_slot_selection else 0,
        )
        runner = self._runners[key]
        stream = (
            torch.cuda.current_stream(residual.device)
            if residual.device.type == "cuda"
            else None
        )
        runner(
            peer_table_address,
            signal_table_address,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            shard_packs=shard_packs,
            payload_ready_region_packs=payload_ready_region_packs,
            input_addend=input_addend,
            stream=stream,
        )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        *,
        input_addend: torch.Tensor | None = None,
        dependencies=(),
    ):
        self._check_addend_arg(input_addend)
        if residual.ndim != 3 or residual.shape[1] != 4:
            raise ValueError(
                f"{type(self).__name__} residual requires [tokens, 4, hidden]"
            )
        tokens, _, hidden = residual.shape
        device = residual.device
        partials = torch.empty(
            (tokens, self.partial_cols, self.splits),
            dtype=torch.float32,
            device=device,
        )
        out = torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=device)
        post_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
        comb_out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
        y = torch.empty((tokens, hidden), dtype=residual.dtype, device=device)
        _nonlagged_mhc_allreduce_post_pre(
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            self.weights.fn,
            self.weights.scale,
            self.weights.base,
            self.weights.norm,
            partials,
            out,
            post_out,
            comb_out,
            y,
            list(dependencies),
            self.handle,
        )
        return out, post_out, comb_out, y


def fused_nonlagged_mhc_deferrable(prev_layer, runtime) -> bool:
    """Return True when ``prev_layer`` can hand off its unreduced FFN output to a fused next layer."""
    return (
        prev_layer is not None
        and runtime is not None
        and not getattr(prev_layer, "pipelined", False)
        and getattr(prev_layer, "post", object()) is None
        and getattr(prev_layer, "fused_mhc_runtime", None) is runtime
    )


def link_fused_nonlagged_mhc_layers(layers) -> None:
    """Defer serial decode FFN AllReduce into the following layer's fused non-lagged mHC."""
    for prev_layer, next_layer in zip(layers, layers[1:]):
        attn_fused = getattr(next_layer, "attn_fused_mhc", None)
        if (
            attn_fused is not None
            and not getattr(next_layer, "pipelined", False)
            and getattr(next_layer, "has_carry", False)
            and fused_nonlagged_mhc_deferrable(prev_layer, attn_fused.runtime)
        ):
            prev_layer.defer_mlp_reduce = True
        elif (
            getattr(prev_layer, "mlp_reduce", object()) is None
            and not getattr(prev_layer, "pipelined", False)
        ):
            raise RuntimeError(
                "serial decode layer omitted mlp_reduce declaration without a following fused non-lagged mHC layer"
            )
    if (
        layers
        and getattr(layers[-1], "mlp_reduce", object()) is None
        and not getattr(layers[-1], "pipelined", False)
    ):
        raise RuntimeError(
            "final serial decode layer omitted mlp_reduce declaration without a following layer"
        )
