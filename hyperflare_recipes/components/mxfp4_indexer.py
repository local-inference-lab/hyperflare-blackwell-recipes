# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared MXFP4 sparse selection, fused Q-RoPE quantization, and persistent merge state."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import inspect
import threading
import weakref
from functools import cache, lru_cache, partial
from weakref import WeakKeyDictionary

import torch
import triton
import triton.language as tl
from b12x.attention import dsa_indexer as dsa
from b12x.preparation import PreparedCall, require_prepared
from b12x.preparation.types import plan_from_handle

from hyperflare_recipes.fixtures.mxfp4_indexer import acquire_inputs, benchmark_call
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

_DSA_MERGE_STATE_LOCK = threading.Lock()
_PERSISTENT_DSA_MERGE_STATE: WeakKeyDictionary = WeakKeyDictionary()
_SESSION_DSA_MERGE_STATE: WeakKeyDictionary = WeakKeyDictionary()
_SESSION_INDEXERS: WeakKeyDictionary = WeakKeyDictionary()
_STORAGE_INDEXERS: WeakKeyDictionary = WeakKeyDictionary()


def _inspect_callable_accepts_kwargs(
    fn,
    names: tuple[str, ...],
    allow_var_keyword: bool,
) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if allow_var_keyword and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(name in params for name in names)


@lru_cache(maxsize=64)
def _cached_callable_accepts_kwargs(
    fn,
    names: tuple[str, ...],
    allow_var_keyword: bool,
) -> bool:
    return _inspect_callable_accepts_kwargs(fn, names, allow_var_keyword)


def _callable_accepts_kwargs(
    fn,
    names: tuple[str, ...],
    *,
    allow_var_keyword: bool = False,
) -> bool:
    target = fn.__func__ if inspect.ismethod(fn) else fn
    try:
        return _cached_callable_accepts_kwargs(target, names, allow_var_keyword)
    except TypeError:
        return _inspect_callable_accepts_kwargs(fn, names, allow_var_keyword)


def _dsa_caps_supports_field(name: str) -> bool:
    if dataclasses.is_dataclass(dsa.Caps):
        return any(field.name == name for field in dataclasses.fields(dsa.Caps))
    return _callable_accepts_kwargs(dsa.Caps, (name,))


def _bind_accepts_request_ids(fn) -> bool:
    return _callable_accepts_kwargs(fn, ("request_ids",))


def supports_wide_mxfp4_indexer() -> bool:
    """Return True when the installed b12x MXFP4 indexer supports wide multi-query batches."""
    return _bind_accepts_request_ids(dsa.bind)


def supports_mxfp4_request_ids() -> bool:
    """Return True when public ``b12x.attention.dsa_indexer.bind`` accepts ``request_ids``."""
    return _bind_accepts_request_ids(dsa.bind)


@cache
def _dsa_quantize_supports_angles() -> bool:
    return _callable_accepts_kwargs(dsa.quantize_q_mxfp4, ("angles",))


@cache
def _dsa_bind_supports_request_mapping() -> bool:
    return _callable_accepts_kwargs(dsa.bind, ("request_ids", "query_start_loc"))


def _dsa_supports_persistent_merge_state() -> bool:
    return _callable_accepts_kwargs(dsa.bind, ("persistent_merge_state",)) and _dsa_caps_supports_field(
        "persistent_merge_state"
    )


def _require_dsa_dcp_extension(
    feature: str,
    caps_field: str | None,
    bind_kwargs: tuple[str, ...],
    bind_fn=None,
    *,
    check_invocation: bool = False,
) -> None:
    target_bind = dsa.bind if bind_fn is None else bind_fn
    caps_ok = True if caps_field is None else _dsa_caps_supports_field(caps_field)
    bind_ok = _callable_accepts_kwargs(target_bind, bind_kwargs)
    inv_ok = (
        True
        if not check_invocation
        else _callable_accepts_kwargs(dsa.invocation_from_tensors, bind_kwargs, allow_var_keyword=True)
    )
    if not (caps_ok and bind_ok and inv_ok):
        missing: list[str] = []
        if not caps_ok and caps_field:
            missing.append(f"dsa.Caps.{caps_field}")
        if not bind_ok:
            missing.append(", ".join(bind_kwargs))
        if not inv_ok:
            missing.append(f"dsa.invocation_from_tensors({', '.join(bind_kwargs)})")
        raise RuntimeError(f"{feature} requires b12x dsa_indexer support for {' and '.join(missing)}")


def _state_uses_multiquery(state) -> bool:
    return (
        getattr(state, "multiquery_dense", None) is not None
        or getattr(state, "multiquery_hierarchical", None) is not None
    )


def _layout_merge_state_elements(layout, state=None) -> int:
    for obj in (state, layout):
        if obj is None:
            continue
        numel = getattr(obj, "merge_state_numel", None)
        if callable(numel):
            return int(numel())
        if numel is not None:
            return int(numel)
    return 0


def _state_needs_persistent_merge_state(state) -> int:
    if state is None or not _dsa_supports_persistent_merge_state():
        return 0
    numel = _layout_merge_state_elements(getattr(state, "layout", None), state=state)
    if numel <= 0:
        return 0
    operands = getattr(getattr(state, "query", None), "operands", None)
    has_declared_pms = bool((isinstance(operands, dict) or hasattr(operands, "get")) and operands.get("persistent_merge_state") is not None)
    if has_declared_pms:
        return numel
    if _state_uses_multiquery(state):
        return 0
    caps = getattr(state, "caps", None)
    if getattr(caps, "candidate_topk_blocks", 0):
        return 0
    return numel


def _indexer_scratch_specs(plan_or_layout, *, persistent_merge_state: bool = False):
    fn = plan_or_layout.scratch_specs
    if persistent_merge_state:
        try:
            if "persistent_merge_state" in inspect.signature(fn).parameters:
                return fn(persistent_merge_state=True)
        except (TypeError, ValueError):
            pass
    return fn()


def shared_dsa_merge_state(device, *, min_elements: int, like=None, session=None) -> torch.Tensor:
    """Return one shared persistent zero-initialized 1D int32 ``merge_state`` buffer for ``device``.

    When ``CoreStorage`` is active on CUDA, the buffer is allocated via ``persistent_zeros``
    and tracked in ``_PERSISTENT_DSA_MERGE_STATE`` so ``dsa_merge_state_zero_ranges()`` exports
    its zero-init span. Outside ``CoreStorage`` (e.g. standalone unit tests), an active
    weakrefable preparation ``session`` is required so buffer lifetime is bounded to the session.
    """
    from torch._subclasses.fake_tensor import FakeTensor

    needed = max(int(min_elements), 1)
    if like is not None and (isinstance(like, FakeTensor) or getattr(like, "is_meta", False)):
        return like.new_zeros((needed,), dtype=torch.int32)
    dev = torch.device(device)
    try:
        from ignition.preparation.persistent import active_core_storage, persistent_zeros
    except ImportError:
        storage = None
        persistent_zeros = None
    else:
        storage = active_core_storage()
    dev_key = (dev.type, dev.index)
    with _DSA_MERGE_STATE_LOCK:
        if storage is not None and dev.type == "cuda":
            by_dev = _PERSISTENT_DSA_MERGE_STATE.setdefault(storage, {})
            bufs = by_dev.setdefault(dev_key, [])
            buf = bufs[-1] if bufs else None
            if buf is None or int(buf.numel()) < needed:
                buf = persistent_zeros((needed,), torch.int32, dev)
                bufs.append(buf)
            return buf
        if session is None:
            raise RuntimeError(
                "shared_dsa_merge_state requires an active CoreStorage or preparation session"
            )
        try:
            by_dev = _SESSION_DSA_MERGE_STATE.setdefault(session, {})
        except TypeError as exc:
            raise RuntimeError(
                "shared_dsa_merge_state requires a weakrefable preparation session when CoreStorage is inactive"
            ) from exc
        buf = by_dev.get(dev_key)
        if buf is None or int(buf.numel()) < needed:
            buf = torch.zeros((needed,), dtype=torch.int32, device=dev)
            by_dev[dev_key] = buf
        return buf


def dsa_merge_state_zero_ranges(device=None) -> tuple[tuple[int, int], ...]:
    """Return ``(address, nbytes)`` zero-init ranges for persistent DSA ``merge_state`` buffers."""
    try:
        from ignition.preparation.disposable import storage_ranges
        from ignition.preparation.persistent import active_core_storage
    except ImportError:
        return ()
    storage = active_core_storage()
    if storage is None:
        return ()
    target = None if device is None else torch.device(device)
    with _DSA_MERGE_STATE_LOCK:
        by_dev = _PERSISTENT_DSA_MERGE_STATE.get(storage)
        if not by_dev:
            return ()
        tensors = [
            buf
            for (dtype_str, idx), bufs in by_dev.items()
            if target is None or (dtype_str == target.type and (target.index is None or idx == target.index))
            for buf in bufs
        ]
    return tuple(storage_ranges(tensors)) if tensors else ()


def _expand_page_table(
    page_table: torch.Tensor,
    rows: int,
    *,
    request_ids: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    pt_rows = page_table.shape[0]
    if request_ids is not None:
        req_idx = request_ids.long().clamp(0, pt_rows - 1)
    else:
        row_idx = torch.arange(rows, dtype=query_start_loc.dtype, device=query_start_loc.device)
        req_idx = torch.searchsorted(query_start_loc[1:], row_idx, right=True).clamp(0, pt_rows - 1).long()
    return page_table[req_idx].contiguous()


def bind_mxfp4_state(state, *, scratch, persistent_merge_state=None, **arguments):
    call_args = dict(arguments)
    request_ids = call_args.pop("request_ids", None)
    query_start_loc = call_args.pop("query_start_loc", None)
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("specify at most one of request_ids or query_start_loc")
    if request_ids is not None or query_start_loc is not None:
        rows = call_args["q_mxfp4"].shape[0]
        pt_rows = call_args["page_table"].shape[0]
        if _state_uses_multiquery(state):
            if request_ids is not None:
                call_args["request_ids"] = request_ids
            if query_start_loc is not None:
                call_args["query_start_loc"] = query_start_loc
        elif pt_rows not in (1, rows):
            call_args["page_table"] = _expand_page_table(
                call_args["page_table"], rows, request_ids=request_ids, query_start_loc=query_start_loc
            )
    if persistent_merge_state is not None and _dsa_supports_persistent_merge_state():
        call_args["persistent_merge_state"] = persistent_merge_state
    return state.bind(scratch=scratch, **call_args)


def _bind_mxfp4_plan(
    plan,
    *,
    scratch,
    q_mxfp4,
    q_scales,
    query_weights,
    index_k_cache,
    page_table,
    cache_lengths,
    active_width,
    output_indices,
    candidate_indices,
    candidate_lengths,
    candidate_output,
    candidate_output_lengths,
    request_ids=None,
    query_start_loc=None,
    persistent_merge_state=None,
    output_scores=None,
    output_block_indices=None,
    output_block_scores=None,
    force_newest_rows=None,
):
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("specify at most one of request_ids or query_start_loc")
    base = dict(
        scratch=scratch,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=output_indices,
        candidate_indices=candidate_indices,
        candidate_lengths=candidate_lengths,
        candidate_output=candidate_output,
        candidate_output_lengths=candidate_output_lengths,
    )
    dcp_kwargs: list[str] = []
    if output_scores is not None:
        base["output_scores"] = output_scores
    if output_block_indices is not None:
        base["output_block_indices"] = output_block_indices
        dcp_kwargs.append("output_block_indices")
    if output_block_scores is not None:
        base["output_block_scores"] = output_block_scores
        dcp_kwargs.append("output_block_scores")
    if force_newest_rows is not None:
        base["force_newest_rows"] = force_newest_rows
        dcp_kwargs.append("force_newest_rows")
    extra_pms = (
        {"persistent_merge_state": persistent_merge_state}
        if persistent_merge_state is not None and _dsa_supports_persistent_merge_state()
        else {}
    )
    state = None
    use_state_bind = False
    req_kwargs: dict[str, object] = {}
    if request_ids is not None or query_start_loc is not None:
        state = require_prepared(plan, "attention.dsa_indexer", q_mxfp4.device)
        if not _state_uses_multiquery(state):
            raise RuntimeError(
                "request mapping binding requires a multiquery MXFP4 indexer state; "
                "bind caller-owned per-token pages with request_ids=None and query_start_loc=None instead"
            )
        if _dsa_bind_supports_request_mapping():
            req_kwargs = {"request_ids": request_ids, "query_start_loc": query_start_loc}
        elif request_ids is not None:
            if not supports_mxfp4_request_ids():
                raise ValueError("request_ids requires public b12x dsa.bind request_ids support")
            req_kwargs = {"request_ids": request_ids}
        else:
            use_state_bind = True
            req_kwargs = {"request_ids": request_ids, "query_start_loc": query_start_loc}
    if dcp_kwargs:
        _require_dsa_dcp_extension(
            "MXFP4 indexer DCP kwargs",
            None,
            tuple(dcp_kwargs),
            bind_fn=state.bind if use_state_bind else None,
        )
    if not use_state_bind:
        return dsa.bind(plan, **base, **req_kwargs, **extra_pms)
    runtime_binding = state.bind(**base, **req_kwargs, **extra_pms)
    return dsa.Binding(
        plan=plan,
        runtime=runtime_binding,
        q_fp8=None,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=index_k_cache,
        output_indices=output_indices,
        output_scores=output_scores,
    )


@torch.library.custom_op("flare::index_quantize", mutates_args=("packed", "scales"))
def _quantize(query: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, handle: int) -> None:
    dsa.quantize_q_mxfp4(plan_from_handle(handle), query, q_mxfp4=packed, q_scales=scales)


@_quantize.register_fake
def _quantize_fake(query, packed, scales, handle):
    pass


@triton.jit
def _quantize_q_mxfp4_with_rope_kernel(
    Q,
    ANGLES,
    OUT_Q,
    OUT_SC,
    TOTAL_HEADS,
    HEADS: tl.constexpr,
):
    """Fused tail-64 split Q-RoPE + MXFP4 (E2M1 + UE8M0) query quantization for DS41 indexer."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= TOTAL_HEADS:
        return
    tok = pid // HEADS
    q_base = pid * 128
    out_q_base = pid * 64
    out_sc_base = pid * 4
    ang_base = tok * 64
    k = tl.arange(0, 16)
    min_amax = tl.full([], 6.0 * (2.0**-126), tl.float32)
    inv_six = tl.full([], 1.0 / 6.0, tl.float32)

    for g in tl.static_range(4):
        col_even = g * 32 + k * 2
        a = tl.load(Q + q_base + col_even).to(tl.float32)
        b = tl.load(Q + q_base + col_even + 1).to(tl.float32)
        if g >= 2:
            ang_k = (g - 2) * 16 + k
            cos = tl.load(ANGLES + ang_base + ang_k)
            sin = tl.load(ANGLES + ang_base + 32 + ang_k)
            v_even = (a * cos - b * sin).to(tl.bfloat16).to(tl.float32)
            v_odd = (a * sin + b * cos).to(tl.bfloat16).to(tl.float32)
        else:
            v_even = a
            v_odd = b
        amax = tl.maximum(tl.max(tl.maximum(tl.abs(v_even), tl.abs(v_odd)), axis=0), min_amax)
        scale = amax * inv_six
        bits = scale.to(tl.uint32, bitcast=True)
        has_mant = (bits & 0x007FFFFF) != 0
        bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
        ue8m0 = (bits >> 23) & 0xFF
        inv_sf = ((254 - ue8m0) << 23).to(tl.float32, bitcast=True)
        s_even = v_even * inv_sf
        s_odd = v_odd * inv_sf
        packed_u16 = tl.inline_asm_elementwise(
            asm="{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u16.u8 $0, b; }",
            constraints="=h,f,f",
            args=[s_even, s_odd],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        tl.store(OUT_Q + out_q_base + g * 16 + k, packed_u16.to(tl.uint8))
        tl.store(OUT_SC + out_sc_base + g, ue8m0.to(tl.uint8))


def _quantize_q_mxfp4_with_rope_cpu(
    query: torch.Tensor, angles: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> None:
    """Bit-exact CPU reference for fused tail-64 split Q-RoPE + MXFP4 (E2M1 + UE8M0) quantization."""
    q = query.to(torch.float32).clone()
    cos = angles[:, None, :32]
    sin = angles[:, None, 32:64]
    a = q[:, :, 64::2].clone()
    b = q[:, :, 65::2].clone()
    q[:, :, 64::2] = (a * cos - b * sin).to(torch.bfloat16).to(torch.float32)
    q[:, :, 65::2] = (a * sin + b * cos).to(torch.bfloat16).to(torch.float32)
    q_grp = q.view(q.shape[0], q.shape[1], 4, 32)
    amax = q_grp.abs().amax(dim=-1).clamp_min(6.0 * (2.0**-126))
    scale = (amax * (1.0 / 6.0)).to(torch.float32)
    bits = scale.view(torch.int32)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = torch.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = ((bits >> 23) & 0xFF).to(torch.int32)
    scales.copy_(ue8m0.to(torch.uint8))
    inv_sf = ((254 - ue8m0) << 23).to(torch.int32).view(torch.float32)
    scaled = q_grp * inv_sf.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs().clamp(max=6.0)
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=query.device)
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for idx in range(7):
        mid = mids[idx]
        above = (mag > mid) if (idx % 2 == 0) else (mag >= mid)
        code = torch.where(above, torch.full_like(code, idx + 1), code)
    nibbles = sign | code
    even = nibbles[..., 0::2]
    odd = nibbles[..., 1::2]
    packed.copy_((even | (odd << 4)).view(q.shape[0], q.shape[1], 64))


def quantize_q_mxfp4_with_rope(
    query: torch.Tensor,
    angles: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    plan=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse tail-64 split Q-RoPE into MXFP4 query quantization."""
    if plan is not None and _dsa_quantize_supports_angles():
        return dsa.quantize_q_mxfp4(plan, query, q_mxfp4=packed, q_scales=scales, angles=angles)
    if query.is_cuda:
        total_heads = query.shape[0] * query.shape[1]
        if total_heads > 0:
            _quantize_q_mxfp4_with_rope_kernel[(total_heads,)](
                query, angles, packed, scales, total_heads, HEADS=query.shape[1], num_warps=1
            )
        return packed, scales
    _quantize_q_mxfp4_with_rope_cpu(query, angles, packed, scales)
    return packed, scales


@torch.library.custom_op("flare::index_quantize_rope", mutates_args=("packed", "scales"))
def _quantize_with_rope(
    query: torch.Tensor,
    angles: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    handle: int,
) -> None:
    plan = None if handle < 0 else plan_from_handle(handle)
    quantize_q_mxfp4_with_rope(query, angles, packed, scales, plan=plan)


@_quantize_with_rope.register_fake
def _quantize_with_rope_fake(query, angles, packed, scales, handle):
    pass


@torch.library.custom_op("flare::index_cache_write", mutates_args=("cache",))
def _write(keys: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, handle: int) -> None:
    dsa.quantize_write_index_k_mxfp4(plan_from_handle(handle), keys, index_k_cache=cache, slot_mapping=slots)


@_write.register_fake
def _write_fake(keys, cache, slots, handle):
    pass


@torch.library.custom_op(
    "flare::mxfp4_index",
    mutates_args=(
        "output",
        "scratch",
        "candidates_out",
        "counts_out",
        "merge_state",
        "output_scores",
        "output_block_indices",
        "output_block_scores",
    ),
)
def _select(
    query: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    active: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor,
    candidates: torch.Tensor | None,
    counts: torch.Tensor | None,
    candidates_out: torch.Tensor | None,
    counts_out: torch.Tensor | None,
    request_ids: torch.Tensor | None,
    handle: int,
    query_start_loc: torch.Tensor | None = None,
    merge_state: torch.Tensor | None = None,
    output_scores: torch.Tensor | None = None,
    output_block_indices: torch.Tensor | None = None,
    output_block_scores: torch.Tensor | None = None,
    force_newest_rows: torch.Tensor | None = None,
) -> None:
    binding = _bind_mxfp4_plan(
        plan_from_handle(handle),
        scratch=scratch,
        q_mxfp4=query,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=cache,
        page_table=pages,
        cache_lengths=lengths,
        active_width=active,
        output_indices=output,
        candidate_indices=candidates,
        candidate_lengths=counts,
        candidate_output=candidates_out,
        candidate_output_lengths=counts_out,
        request_ids=request_ids,
        query_start_loc=query_start_loc,
        persistent_merge_state=merge_state,
        output_scores=output_scores,
        output_block_indices=output_block_indices,
        output_block_scores=output_block_scores,
        force_newest_rows=force_newest_rows,
    )
    dsa.run(binding)


@_select.register_fake
def _select_fake(
    query,
    scales,
    weights,
    cache,
    pages,
    lengths,
    active,
    output,
    scratch,
    candidates,
    counts,
    candidates_out,
    counts_out,
    request_ids,
    handle,
    query_start_loc=None,
    merge_state=None,
    output_scores=None,
    output_block_indices=None,
    output_block_scores=None,
    force_newest_rows=None,
):
    pass


def _dispatch_select(
    *core_args,
    query_start_loc=None,
    merge_state=None,
    output_scores=None,
    output_block_indices=None,
    output_block_scores=None,
    force_newest_rows=None,
) -> None:
    if (
        output_scores is not None
        or output_block_indices is not None
        or output_block_scores is not None
        or force_newest_rows is not None
    ):
        _select(
            *core_args,
            query_start_loc,
            merge_state,
            output_scores,
            output_block_indices,
            output_block_scores,
            force_newest_rows,
        )
    elif merge_state is not None or query_start_loc is not None:
        _select(*core_args, query_start_loc, merge_state)
    else:
        _select(*core_args)


def _assemble_select_outputs(
    output,
    output_scores,
    candidates_out,
    counts_out,
    output_block_indices,
    output_block_scores,
    *,
    emit_block_outputs: bool,
    include_legacy_candidates: bool,
):
    """Return the select output tuple; emit_block_outputs uses a fixed 6-tuple with None in unused middle slots."""
    if emit_block_outputs:
        return (
            output,
            output_scores,
            candidates_out,
            counts_out,
            output_block_indices,
            output_block_scores,
        )
    if output_scores is not None:
        return (
            (output, output_scores)
            if candidates_out is None
            else (output, output_scores, candidates_out, counts_out)
        )
    if include_legacy_candidates and candidates_out is not None:
        return (output, candidates_out, counts_out)
    return output


class PreparedMXFP4Indexer:
    def __init__(
        self,
        query,
        weights,
        cache,
        pages,
        lengths,
        active,
        output,
        *,
        page_size,
        session,
        name,
        workspace,
        candidates=None,
        counts=None,
        candidates_out=None,
        counts_out=None,
        output_scores=None,
        output_block_indices=None,
        output_block_scores=None,
        force_newest_rows=None,
        emit_block_outputs: bool = False,
        dynamic_force_newest: bool = False,
        request_ids=None,
        query_start_loc=None,
        token_pages=None,
        select_cache=None,
        buffers=None,
        mode="decode",
        examples=None,
        example_role=None,
        persistent_merge_state_max_rows: int = 0,
    ):
        if isinstance(persistent_merge_state_max_rows, bool) or persistent_merge_state_max_rows < 0:
            raise ValueError(
                "persistent_merge_state_max_rows must be a non-negative integer, "
                f"got {persistent_merge_state_max_rows!r}"
            )
        if request_ids is not None and query_start_loc is not None:
            raise ValueError("specify at most one of request_ids or query_start_loc")
        self.has_request_ids = request_ids is not None
        self.has_request_mapping = request_ids is not None or query_start_loc is not None
        self.uses_multiquery = False
        self._device = query.device
        self._session = session
        self._mode = mode
        self.merge_state = None
        if session is not None:
            try:
                _SESSION_INDEXERS.setdefault(session, []).append(weakref.ref(self))
            except TypeError:
                pass
        try:
            from ignition.preparation.persistent import active_core_storage
        except ImportError:
            active_storage = None
        else:
            active_storage = active_core_storage()
        if active_storage is not None:
            try:
                _STORAGE_INDEXERS.setdefault(active_storage, []).append(weakref.ref(self))
            except TypeError:
                pass
        if request_ids is not None:
            if not supports_mxfp4_request_ids():
                raise ValueError("request_ids requires public b12x dsa.bind request_ids support")
            if pages.ndim != 2 or pages.shape[0] < 1:
                raise ValueError("request_ids requires a non-empty 2D page_table")
            if (
                request_ids.ndim != 1
                or request_ids.shape[0] != query.shape[0]
                or request_ids.dtype != torch.int32
                or request_ids.device != query.device
                or not request_ids.is_contiguous()
            ):
                raise ValueError("request_ids must be contiguous int32 [rows] on the query device")
        if token_pages is not None and (
            token_pages.ndim != 2
            or token_pages.shape != (query.shape[0], pages.shape[1])
            or token_pages.dtype != torch.int32
            or token_pages.device != query.device
        ):
            raise ValueError("token_pages must be int32 [rows, blocks] on the query device")
        self.token_pages = token_pages
        self.query, self.cache, self.output = query, cache, output
        self.select_cache = cache if select_cache is None else select_cache
        self._requires_explicit_cache = select_cache is not None and select_cache is not cache
        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared indexer declarations require an explicit operand role")
        packed, scales = (*query.shape[:-1], 64), (*query.shape[:-1], 4)
        if examples is not None:
            self.packed = declaration_tensor(examples, example_role + ".packed", packed, torch.uint8, query.device)
            self.scales = declaration_tensor(examples, example_role + ".scales", scales, torch.uint8, query.device)
        elif buffers is None:
            self.packed = torch.zeros(packed, dtype=torch.uint8, device=query.device)
            self.scales = torch.full(scales, 127, dtype=torch.uint8, device=query.device)
        else:
            self.packed = buffers.zeros(packed, torch.uint8)
            self.scales = buffers.full(scales, 127, torch.uint8)
        if persistent_merge_state_max_rows > 0 and not _dsa_supports_persistent_merge_state():
            raise RuntimeError(
                "persistent_merge_state_max_rows > 0 requires public b12x dsa.Caps and dsa.bind "
                "persistent_merge_state support"
            )
        self._declared_persistent_merge_state = bool(
            candidates_out is None
            and mode != "prefill"
            and persistent_merge_state_max_rows > 0
            and query.shape[0] <= persistent_merge_state_max_rows
        )
        self.has_output_scores = output_scores is not None
        self.emit_block_outputs = bool(emit_block_outputs)
        self.dynamic_force_newest = bool(dynamic_force_newest)
        if self.emit_block_outputs and (output_block_indices is None or output_block_scores is None):
            raise ValueError("emit_block_outputs=True requires output_block_indices and output_block_scores")
        if not self.emit_block_outputs and (output_block_indices is not None or output_block_scores is not None):
            raise ValueError("output_block_indices and output_block_scores require emit_block_outputs=True")
        if self.dynamic_force_newest and force_newest_rows is None:
            raise ValueError("dynamic_force_newest=True requires force_newest_rows")
        if not self.dynamic_force_newest and force_newest_rows is not None:
            raise ValueError("force_newest_rows requires dynamic_force_newest=True")
        caps_extra = (
            {"persistent_merge_state": True}
            if self._declared_persistent_merge_state
            else {}
        )
        required_dcp_operands: list[str] = []
        if self.emit_block_outputs:
            _require_dsa_dcp_extension(
                "emit_block_outputs=True",
                "emit_block_outputs",
                ("output_block_indices", "output_block_scores"),
                check_invocation=True,
            )
            caps_extra["emit_block_outputs"] = True
            required_dcp_operands.extend(("output_block_indices", "output_block_scores"))
        if self.dynamic_force_newest:
            _require_dsa_dcp_extension(
                "dynamic_force_newest=True",
                "dynamic_force_newest",
                ("force_newest_rows",),
                check_invocation=True,
            )
            caps_extra["dynamic_force_newest"] = True
            required_dcp_operands.append("force_newest_rows")
        caps = dsa.Caps(
            device=query.device,
            num_q_heads=query.shape[1],
            max_q_rows=query.shape[0],
            max_page_table_width=pages.shape[1],
            topk=512,
            page_size=page_size,
            cache_format="mxfp4",
            mode=mode,
            max_candidates=0 if candidates is None else candidates.shape[1],
            candidate_topk_blocks=0 if candidates_out is None else candidates_out.shape[1] // 8,
            **caps_extra,
        )
        self.arguments = dict(
            q_mxfp4=self.packed,
            q_scales=self.scales,
            query_weights=weights,
            index_k_cache=self.select_cache,
            page_table=pages,
            cache_lengths=lengths,
            active_width=active,
            output_indices=output,
            candidate_indices=candidates,
            candidate_lengths=counts,
            candidate_output=candidates_out,
            candidate_output_lengths=counts_out,
        )
        if output_scores is not None:
            self.arguments["output_scores"] = output_scores
        if output_block_indices is not None:
            self.arguments["output_block_indices"] = output_block_indices
        if output_block_scores is not None:
            self.arguments["output_block_scores"] = output_block_scores
        if force_newest_rows is not None:
            self.arguments["force_newest_rows"] = force_newest_rows
        if request_ids is not None:
            self.arguments["request_ids"] = request_ids
        if query_start_loc is not None:
            self.arguments["query_start_loc"] = query_start_loc
        invocation_args = dict(self.arguments)
        if self._declared_persistent_merge_state:
            invocation_args["persistent_merge_state"] = torch.empty((1,), dtype=torch.int32, device=query.device)
        invocation = dsa.invocation_from_tensors(caps, **invocation_args)
        if required_dcp_operands:
            operands = (
                invocation.get("operands")
                if isinstance(invocation, Mapping)
                else getattr(invocation, "operands", None)
            )
            if not isinstance(operands, Mapping):
                raise RuntimeError(
                    "MXFP4 indexer DCP operands require b12x dsa_indexer invocation_from_tensors to return "
                    f"an operands mapping containing {', '.join(required_dcp_operands)}"
                )
            dropped = [operand for operand in required_dcp_operands if operands.get(operand) is None]
            if dropped:
                raise RuntimeError(
                    "MXFP4 indexer DCP operands require b12x dsa_indexer invocation_from_tensors support for "
                    f"{', '.join(dropped)}"
                )
        self.plan = dsa.plan(caps, invocation=invocation)
        self.workspace = workspace

        declaration = self.arguments
        declared_pms = self._declared_persistent_merge_state

        def prepare(state):
            need_pms = _state_needs_persistent_merge_state(state) if declared_pms else 0
            scratch = planned_scratch(
                _indexer_scratch_specs(state.layout, persistent_merge_state=need_pms > 0), workspace
            )
            inputs = acquire_inputs(state, declaration, session)
            arguments = inputs.bind_arguments(state)
            merge_state = (
                torch.zeros((need_pms,), dtype=torch.int32, device=inputs.query.device) if need_pms > 0 else None
            )
            binding = bind_mxfp4_state(state, scratch=scratch, persistent_merge_state=merge_state, **arguments)

            def run():
                state.quantize_query(inputs.query, q_mxfp4=arguments["q_mxfp4"], q_scales=arguments["q_scales"])
                state.run(binding)

            owners = (
                prime_owners(workspace, inputs, scratch, binding)
                if merge_state is None
                else prime_owners(workspace, inputs, scratch, binding, merge_state)
            )
            return PreparedCall(run=run, owners=owners)

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=prepare,
                    benchmark_call=partial(benchmark_call, arguments=declaration, session=session, workspace=workspace),
                ),
            ),
        )
        register_finalizer(session, self.rebind, workspace=workspace)

    def _resolve_multiquery(self) -> bool:
        if not getattr(self, "has_request_mapping", getattr(self, "has_request_ids", False)):
            return False
        state = require_prepared(self.plan, "attention.dsa_indexer", self._device)
        return _state_uses_multiquery(state)

    def _resolve_merge_state(self):
        if not self._declared_persistent_merge_state:
            self.merge_state = None
            return None
        state = require_prepared(self.plan, "attention.dsa_indexer", self._device)
        need = _state_needs_persistent_merge_state(state)
        if need <= 0:
            self.merge_state = None
            return None
        session_max = need
        peer_refs: list = []
        if self._session is not None:
            try:
                peer_refs.extend(_SESSION_INDEXERS.get(self._session, ()))
            except TypeError:
                pass
        try:
            from ignition.preparation.persistent import active_core_storage
        except ImportError:
            storage = None
        else:
            storage = active_core_storage()
        if storage is not None:
            try:
                peer_refs.extend(_STORAGE_INDEXERS.get(storage, ()))
            except TypeError:
                pass
        seen: set[int] = {id(self)}
        for ref in peer_refs:
            other = ref()
            if (
                other is None
                or id(other) in seen
                or not getattr(other, "_declared_persistent_merge_state", False)
                or other._device != self._device
            ):
                continue
            seen.add(id(other))
            try:
                other_state = require_prepared(other.plan, "attention.dsa_indexer", other._device)
            except Exception:
                continue
            session_max = max(session_max, _state_needs_persistent_merge_state(other_state))
        self.merge_state = shared_dsa_merge_state(
            self._device, min_elements=session_max, session=self._session
        )
        return self.merge_state

    def rebind(self):
        self._resolve_merge_state()
        self.scratch = planned_scratch(
            _indexer_scratch_specs(self.plan, persistent_merge_state=self.merge_state is not None),
            self.workspace,
        )
        self.uses_multiquery = self._resolve_multiquery()

    def write_keys(self, keys, slots):
        _write(keys, self.cache, slots, self.plan.handle)

    def functional(self, *, session):
        self.layouts = {
            key: None if value is None else (tuple(value.shape), tuple(value.stride()), value.dtype)
            for key, value in self.arguments.items()
            if key in (
                "q_mxfp4",
                "q_scales",
                "output_indices",
                "output_scores",
                "candidate_output",
                "candidate_output_lengths",
                "output_block_indices",
                "output_block_scores",
            )
        }
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.uses_multiquery = self._resolve_multiquery()
        self._resolve_merge_state()
        specs = _indexer_scratch_specs(self.plan, persistent_merge_state=self.merge_state is not None)
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in specs)
        self.query = self.output = self.packed = self.scales = self.arguments = self.workspace = self.scratch = None
        self.token_pages = None
        if self.select_cache is not self.cache:
            self.select_cache = None

    def __call__(
        self,
        query=None,
        weights=None,
        pages=None,
        lengths=None,
        active=None,
        *,
        candidates=None,
        counts=None,
        quantized=None,
        output=None,
        output_scores=None,
        output_block_indices=None,
        output_block_scores=None,
        force_newest_rows=None,
        request_ids=None,
        query_start_loc=None,
        token_pages=None,
        cache=None,
    ):
        if request_ids is not None and query_start_loc is not None:
            raise ValueError("specify at most one of request_ids or query_start_loc")
        emit_block_outputs = getattr(self, "emit_block_outputs", False)
        dynamic_force_newest = getattr(self, "dynamic_force_newest", False)
        if not emit_block_outputs and (output_block_indices is not None or output_block_scores is not None):
            raise ValueError("output_block_indices and output_block_scores require emit_block_outputs=True")
        if not dynamic_force_newest and force_newest_rows is not None:
            raise ValueError("force_newest_rows requires dynamic_force_newest=True")
        select_cache = getattr(self, "select_cache", None)
        active_cache = cache if cache is not None else (getattr(self, "cache", None) if select_cache is None else select_cache)
        if self.arguments is None:
            if getattr(self, "_requires_explicit_cache", False) and cache is None:
                raise ValueError(
                    "functional MXFP4 indexer prepared with distinct select_cache requires explicit cache= on call"
                )
            if dynamic_force_newest and force_newest_rows is None:
                raise ValueError(
                    "functional MXFP4 indexer prepared with dynamic_force_newest=True requires force_newest_rows"
                )
            has_call_mapping = request_ids is not None or query_start_loc is not None
            has_prepared_mapping = getattr(self, "has_request_mapping", getattr(self, "has_request_ids", False))
            if not has_prepared_mapping and has_call_mapping:
                raise ValueError("indexer request_ids must match the prepared contract")
            if self.uses_multiquery:
                if not has_call_mapping:
                    raise ValueError("indexer request_ids must match the prepared contract")
                active_pages, active_req_ids, active_qsl = pages, request_ids, query_start_loc
            elif has_call_mapping:
                if token_pages is not None:
                    active_pages, active_req_ids, active_qsl = token_pages, None, None
                elif pages.shape[0] == 1:
                    active_pages, active_req_ids, active_qsl = pages, None, None
                else:
                    raise ValueError(
                        "non-multiquery MXFP4 indexer requires caller-owned per-token pages "
                        "(pass token_pages or pages=token_page_table with request_ids=None)"
                    )
            else:
                active_pages, active_req_ids, active_qsl = pages, None, None
            dev = weights.device if query is None else query.device

            def allocate(name):
                layout = self.layouts[name]
                if layout is None:
                    return None
                return torch.empty_strided(layout[0], layout[1], dtype=layout[2], device=dev)

            if quantized is None:
                packed, scales = allocate("q_mxfp4"), allocate("q_scales")
                _quantize(query, packed, scales, self.plan.handle)
            else:
                packed, scales = quantized
            if output is None:
                output = allocate("output_indices")
            if output_scores is None and getattr(self, "has_output_scores", False):
                output_scores = allocate("output_scores")
            candidates_out, counts_out = allocate("candidate_output"), allocate("candidate_output_lengths")
            if emit_block_outputs:
                if output_block_indices is None:
                    output_block_indices = allocate("output_block_indices")
                if output_block_scores is None:
                    output_block_scores = allocate("output_block_scores")
            scratch, = (torch.empty(shape, dtype=dtype, device=dev) for shape, dtype in self.scratch_layout)
            merge_state = getattr(self, "merge_state", None)
            _dispatch_select(
                packed,
                scales,
                weights,
                active_cache,
                active_pages,
                lengths,
                active,
                output,
                scratch,
                candidates,
                counts,
                candidates_out,
                counts_out,
                active_req_ids,
                self.plan.handle,
                query_start_loc=active_qsl,
                merge_state=merge_state,
                output_scores=output_scores,
                output_block_indices=output_block_indices,
                output_block_scores=output_block_scores,
                force_newest_rows=force_newest_rows,
            )
            return _assemble_select_outputs(
                output,
                output_scores,
                candidates_out,
                counts_out,
                output_block_indices,
                output_block_scores,
                emit_block_outputs=emit_block_outputs,
                include_legacy_candidates=True,
            )
        _quantize(self.query, self.packed, self.scales, self.plan.handle)
        a = self.arguments
        has_prepared_mapping = getattr(self, "has_request_mapping", getattr(self, "has_request_ids", False))
        if has_prepared_mapping and not self.uses_multiquery:
            eager_pages = self.token_pages if self.token_pages is not None else a["page_table"]
            if eager_pages.shape[0] not in (1, self.query.shape[0]):
                raise ValueError("non-multiquery eager MXFP4 indexer requires token_pages or broadcast page_table")
            eager_req_ids = None
            eager_qsl = None
        else:
            eager_pages = a["page_table"]
            eager_req_ids = a.get("request_ids")
            eager_qsl = a.get("query_start_loc")
        merge_state = getattr(self, "merge_state", None)
        eager_scores = a.get("output_scores") if output_scores is None else output_scores
        eager_blk_idx = a.get("output_block_indices") if output_block_indices is None else output_block_indices
        eager_blk_sc = a.get("output_block_scores") if output_block_scores is None else output_block_scores
        eager_fnr = a.get("force_newest_rows") if force_newest_rows is None else force_newest_rows
        _dispatch_select(
            self.packed,
            self.scales,
            a["query_weights"],
            active_cache,
            eager_pages,
            a["cache_lengths"],
            a["active_width"],
            self.output,
            self.scratch,
            a["candidate_indices"],
            a["candidate_lengths"],
            a["candidate_output"],
            a["candidate_output_lengths"],
            eager_req_ids,
            self.plan.handle,
            query_start_loc=eager_qsl,
            merge_state=merge_state,
            output_scores=eager_scores,
            output_block_indices=eager_blk_idx,
            output_block_scores=eager_blk_sc,
            force_newest_rows=eager_fnr,
        )
        return _assemble_select_outputs(
            self.output,
            eager_scores,
            a["candidate_output"],
            a["candidate_output_lengths"],
            eager_blk_idx,
            eager_blk_sc,
            emit_block_outputs=emit_block_outputs,
            include_legacy_candidates=False,
        )
