# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native ``b12x`` CuTe DSL SM120 persistent megakernels for DS41 MXFP4 (TP=3 & TP=4).

Provides two clean policy-driven components with ZERO raw ``brrr/`` C++/CUDA files
and ZERO environment-variable sprawl:

1. :class:`PreparedDS41Mxfp4Megakernel` (``W4A8PersistentFFNMegakernel``):
   Fuses Router GEMV + Top-K + Coalesce + Routed W4A8 MoE (FC1+SwiGLU+FC2+TopKSum)
   + Early MXFP8 Shared Expert (Gate/Up+SwiGLU+Down) + Residual Add into ONE single
   persistent native CuTe DSL kernel launch for decode/verify/draft batches
   (``M = 1..96``, tiered regimes ``max_rows in (8, 16, 96)``).

2. :class:`PreparedDS41FullLayerMegakernel` (``W4A8PersistentLayerMegakernel``):
   Fuses the ENTIRE post-attention decoder layer tail (``invRoPE + wo_a + wo_b +
   Push-v2 Attention P2P AllReduce + Post-Attn mHC + FFN mHC Sinkhorn-20 + Pre-FFN
   RMSNorm + W4A8 MoE + Early Shared Expert + Push-v2 MLP P2P AllReduce``) into ONE
   single persistent native CuTe DSL kernel launch (``M = 1..96``, TP=3 & TP=4,
   Target 384E + Draft 128E, dense & inline CSF scales).

Both components read rank-local CSF ``w13_sfb`` / ``w2_sfb`` storage via the
per-rank owner handle rather than as Dynamo-guarded tensor inputs so variable
per-rank CSF compressed byte lengths never trigger cross-rank shape guard
mismatches when loading rank-0 compiled forwards on ranks ``1..TP-1``.
"""

from __future__ import annotations

import inspect
import itertools
import weakref

import torch

try:
    import cuda.bindings.driver as _cu_driver
except ImportError:
    _cu_driver = None

from b12x.gemm.blockscaled import MXFP8LinearWeight
try:
    from b12x.moe.persistent import (
        LAYER_MAX_ROWS,
        LAYER_SUPPORTED_INTERS,
        LAYER_SUPPORTED_OA,
        PERSISTENT_FFN_HIDDEN,
        PERSISTENT_FFN_MAX_ROWS,
        PERSISTENT_FFN_SUPPORTED_INTERS,
        PUSH_V2_SUPPORTED_WORLD_SIZES,
        compile_w4a8_persistent_ffn,
        compile_w4a8_persistent_layer,
        default_oa_for_intermediate,
        launch_w4a8_persistent_ffn,
        launch_w4a8_persistent_layer,
        pack_peer_ptrs_tensor,
        persistent_ffn_workspace_nbytes,
        persistent_layer_workspace_nbytes,
        resolve_layer_max_rows,
        resolve_regime_max_rows,
    )

    _HAS_PERSISTENT_MOE = True
except ImportError:
    _HAS_PERSISTENT_MOE = False
    LAYER_MAX_ROWS = 96
    LAYER_SUPPORTED_INTERS = ()
    LAYER_SUPPORTED_OA = ()
    PERSISTENT_FFN_HIDDEN = 5120
    PERSISTENT_FFN_MAX_ROWS = 96
    PERSISTENT_FFN_SUPPORTED_INTERS = ()
    PUSH_V2_SUPPORTED_WORLD_SIZES = ()
    compile_w4a8_persistent_ffn = None
    compile_w4a8_persistent_layer = None
    default_oa_for_intermediate = None
    launch_w4a8_persistent_ffn = None
    launch_w4a8_persistent_layer = None
    pack_peer_ptrs_tensor = None
    persistent_ffn_workspace_nbytes = None
    persistent_layer_workspace_nbytes = None
    resolve_layer_max_rows = None
    resolve_regime_max_rows = None
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer


_HANDLES = itertools.count(1)
_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_LOGGED_REJECTIONS: set[str] = set()
_LOGGED_ACTIVATIONS: set[tuple] = set()
_VALID_W4A8_WEIGHT_PACKS: tuple[str, ...] = ("standard", "canonical_presplit")


def _resolve_w4a8_weight_pack(val) -> str | None:
    """Extract and validate ``val.weight_pack`` (defaulting to ``'standard'`` when absent)."""
    raw = getattr(val, "weight_pack", "standard")
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    return norm if norm in _VALID_W4A8_WEIGHT_PACKS else None


def _fn_accepts_kwarg(fn, name: str) -> bool:
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def supports_w4a8_canonical_presplit() -> bool:
    """Return True when active b12x exposes W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT and weight_pack kwargs."""
    if not _HAS_PERSISTENT_MOE:
        return False
    from .weights import _has_w4a8_canonical_presplit_constant

    if not _has_w4a8_canonical_presplit_constant():
        return False
    return all(
        _fn_accepts_kwarg(fn, "weight_pack")
        for fn in (
            compile_w4a8_persistent_ffn,
            launch_w4a8_persistent_ffn,
            compile_w4a8_persistent_layer,
            launch_w4a8_persistent_layer,
        )
    )


def _weight_pack_kwargs(fn, weight_pack: str) -> dict[str, str]:
    """Return ``{'weight_pack': weight_pack}`` if accepted, or fail closed on unsupported canonical_presplit."""
    if _fn_accepts_kwarg(fn, "weight_pack"):
        return {"weight_pack": weight_pack}
    if weight_pack != "standard":
        raise ValueError(
            f"W4A8 weight_pack={weight_pack!r} requires a FlashInfer/b12x build with "
            "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT and weight_pack support"
        )
    return {}


def select_pool_workspace_owner(layers):
    """Return the full-layer megakernel needing the largest forward-local ``pool0`` workspace."""
    best = None
    best_nbytes = -1
    for layer in layers:
        if not getattr(layer, "cute_megakernel_full_layer", False):
            continue
        mega = getattr(layer, "cute_megakernel", None)
        if mega is None or not getattr(mega, "uses_pool_workspace", False):
            continue
        nbytes = int(mega.workspace_nbytes)
        if nbytes > best_nbytes:
            best = mega
            best_nbytes = nbytes
    return best


@torch.library.custom_op("flare::ds41_zero_layer_ws", mutates_args=("workspace",))
def _zero_layer_ws(workspace: torch.Tensor) -> None:
    """Zero a forward-local persistent-layer workspace via hardware cudaMemsetAsync."""
    if (
        _cu_driver is not None
        and workspace.is_cuda
        and workspace.is_contiguous()
        and workspace.nbytes > 0
    ):
        with torch.cuda.device(workspace.device):
            cu_stream = _cu_driver.CUstream(
                torch.cuda.current_stream(workspace.device).cuda_stream
            )
            res = _cu_driver.cuMemsetD8Async(
                workspace.data_ptr(), 0, workspace.nbytes, cu_stream
            )
        if res[0] != _cu_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD8Async failed for layer workspace: {res[0]}")
        return
    workspace.zero_()


@_zero_layer_ws.register_fake
def _zero_layer_ws_fake(workspace):
    pass


def _resolve_ffn_regime(tokens: int) -> int:
    return int(resolve_regime_max_rows(int(tokens)))


def _shared_ffn_workspace(
    device: torch.device,
    session,
    intermediate: int,
    max_rows: int,
) -> torch.Tensor:
    """Share one self-resetting persistent FFN workspace per ``(session, device, intermediate, regime)``."""
    nbytes = int(persistent_ffn_workspace_nbytes(intermediate, max_rows))
    if session is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        return ws
    cache = getattr(session, "_ds41_mxfp4_mega_workspaces", None)
    if cache is None:
        cache = {}
        session._ds41_mxfp4_mega_workspaces = cache
    key = (int(device.index or 0), int(intermediate), int(max_rows))
    ws = cache.get(key)
    if ws is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        cache[key] = ws
    return ws


def _shared_layer_workspace(
    device: torch.device,
    session,
    intermediate: int,
    max_rows: int,
    oa: int,
) -> torch.Tensor:
    """Share one self-resetting persistent full-layer workspace per ``(session, device, intermediate, regime, oa)``."""
    nbytes = int(
        persistent_layer_workspace_nbytes(
            intermediate=intermediate,
            max_rows=max_rows,
            oa=oa,
            full_tail=True,
        )
    )
    if session is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        return ws
    cache = getattr(session, "_ds41_mxfp4_layer_workspaces", None)
    if cache is None:
        cache = {}
        session._ds41_mxfp4_layer_workspaces = cache
    key = (int(device.index or 0), int(intermediate), int(max_rows), int(oa))
    ws = cache.get(key)
    if ws is None:
        ws = persistent_zeros((nbytes,), dtype=torch.uint8, device=device)
        record_numeric_tensor(ws)
        cache[key] = ws
    return ws


def _reject(device: torch.device, tokens: int, reason: str, *, tag: str = "DS41-MEGA") -> bool:
    if (
        int(device.index or 0) == 0
        and 1 <= tokens <= PERSISTENT_FFN_MAX_ROWS
        and (tag, reason) not in _LOGGED_REJECTIONS
    ):
        _LOGGED_REJECTIONS.add((tag, reason))
        print(f"[{tag}] Skipping M={tokens}: {reason}", flush=True)
    return False


def _validate_csf_inline_planes(
    csf_dec,
    *,
    num_experts: int,
    hidden: int,
    intermediate: int,
    device: torch.device,
) -> tuple[bool, str]:
    """Validate that ``nvfp4_csf`` matches ``W4A8PersistentFFNMegakernel``'s inline CSF reader."""
    first = getattr(csf_dec, "first", None)
    second = getattr(csf_dec, "second", None)
    if first is None or second is None:
        return False, "nvfp4_csf missing first/second planes"
    # N=576 (N % 128 == 64) uses destination=3; 128-aligned widths (N=768, 1152, 2304) use
    # destination=2 (bit-identical storage bytes to destination=3 since rows % 128 == 0 and
    # cols % 4 == 0). Field [8] is the standalone decoder's shared_exceptions tuning flag
    # (0 or 1); storage bytes are identical for both and CsfInlineReader / CsfDirectPlane
    # read both cleanly.
    expected_dest = 3 if (intermediate % 128) == 64 else 2
    expected_first_0 = (
        2 * intermediate,
        hidden // 32,
        1,
        9,
        intermediate,
        hidden // 32,
        num_experts,
        8,
        0,
        expected_dest,
        2,
    )
    expected_first_1 = (*expected_first_0[:8], 1, expected_dest, 2)
    expected_second_0 = (
        hidden,
        intermediate // 32,
        1,
        9,
        hidden,
        intermediate // 32,
        num_experts,
        8,
        0,
        expected_dest,
        1,
    )
    expected_second_1 = (*expected_second_0[:8], 1, expected_dest, 1)
    first_geom = getattr(first, "geometry", None)
    second_geom = getattr(second, "geometry", None)
    if (
        first_geom not in (expected_first_0, expected_first_1)
        or second_geom not in (expected_second_0, expected_second_1)
    ):
        return (
            False,
            f"csf geometry mismatch first={first_geom} (want {expected_first_0} or {expected_first_1}) "
            f"second={second_geom} (want {expected_second_0} or {expected_second_1})",
        )
    s1 = getattr(getattr(first, "scales", None), "storage", None)
    s2 = getattr(getattr(second, "scales", None), "storage", None)
    if (
        not isinstance(s1, torch.Tensor)
        or not isinstance(s2, torch.Tensor)
        or s1.device != device
        or s2.device != device
        or not s1.is_contiguous()
        or not s2.is_contiguous()
    ):
        return False, "csf storage tensors invalid or non-contiguous"
    return True, ""


def _as_uint8_view_if_e8m0(tensor: torch.Tensor) -> torch.Tensor:
    # TorchInductor pattern_matcher skips auto_functionalized_v2 nodes with float8_e8m0fnu
    # inputs; view(torch.uint8) preserves identical UntypedStorage and data_ptr() with zero
    # extra memory.
    if tensor.dtype == torch.float8_e8m0fnu:
        return tensor.view(torch.uint8)
    return tensor


def _allowed_shared_down_strides(inter: int) -> tuple[int, ...]:
    """Return valid ``shared.down.padded_in_features`` K strides for local intermediate ``inter``."""
    if inter == 576:
        return (576, 640)
    padded_128 = ((int(inter) + 127) // 128) * 128
    return tuple(dict.fromkeys((int(inter), padded_128, padded_128 + 128)))


def _fallback_oa_for_intermediate(inter: int) -> int | None:
    """Canonical DS41 attention-output width ``oa`` for TP=4 (576), TP=3 (768), TP=2 (1152), TP=1 (2304)."""
    return {576: 2048, 768: 3072, 1152: 4096, 2304: 8192}.get(int(inter))


def _resolve_ffn_cps(tokens: int, max_rows: int, experts: int, csf_inline: bool) -> int:
    """Match ``launch_w4a8_persistent_ffn``'s occupancy policy so validation and launch align."""
    return 2 if (csf_inline or max_rows > 8 or (experts == 384 and tokens == 8)) else 1


def _validate_ffn_weights(
    source: torch.Tensor,
    expert_weights,
    *,
    top_k: int,
    score_func: str,
    renormalize: bool,
    swiglu_limit: float | None,
    max_rows: int,
    supported_inters: tuple[int, ...] | None = None,
    ctas_per_sm: int | None = None,
    tag: str = "DS41-MEGA",
) -> tuple[bool, int]:
    """Shared validation for both FFN-only and full-layer CuTe persistent megakernels."""
    if (
        source.device.type != "cuda"
        or source.ndim != 2
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
    ):
        return False, 0
    tokens, hidden = int(source.shape[0]), int(source.shape[1])
    row_limit = min(int(max_rows), PERSISTENT_FFN_MAX_ROWS)
    if not (1 <= tokens <= row_limit):
        return False, 0
    cap = torch.cuda.get_device_capability(source.device)
    if cap != (12, 0):
        return _reject(source.device, tokens, f"cap={cap}", tag=tag), 0
    if hidden != PERSISTENT_FFN_HIDDEN:
        return _reject(source.device, tokens, f"hidden={hidden}", tag=tag), 0
    if score_func not in ("sqrtsoftplus", "sigmoid") or not renormalize or swiglu_limit is None:
        return (
            _reject(
                source.device,
                tokens,
                f"score_func={score_func!r} renorm={renormalize} swiglu_limit={swiglu_limit}",
                tag=tag,
            ),
            0,
        )
    router = getattr(expert_weights, "router", None)
    cb = getattr(expert_weights, "correction", None)
    if router is None or not isinstance(router, torch.Tensor):
        return False, 0
    experts = int(router.shape[0]) if router.ndim == 2 else -1
    if (
        router.ndim != 2
        or router.dtype != torch.bfloat16
        or not router.is_contiguous()
        or router.shape[1] != PERSISTENT_FFN_HIDDEN
        or (experts, int(top_k)) not in ((384, 6), (128, 3))
        or cb is None
        or cb.dtype != torch.float32
        or not cb.is_contiguous()
        or tuple(cb.shape) != (experts,)
    ):
        return (
            _reject(
                source.device,
                tokens,
                f"router={tuple(router.shape)}/{router.dtype} top_k={top_k} "
                f"cb={None if cb is None else (tuple(cb.shape), cb.dtype)}",
                tag=tag,
            ),
            0,
        )
    vcb = getattr(expert_weights, "vision_correction", None)
    if vcb is not None and (
        vcb.dtype != torch.float32 or not vcb.is_contiguous() or tuple(vcb.shape) != (experts,)
    ):
        return _reject(source.device, tokens, f"vcb={tuple(vcb.shape)}/{vcb.dtype}", tag=tag), 0

    routed = getattr(expert_weights, "experts", None)
    impl = getattr(routed, "_impl", None)
    if impl is None:
        return _reject(source.device, tokens, f"routed_impl=None ({type(routed).__name__})", tag=tag), 0
    rep = getattr(impl, "representation", None)
    val = None if rep is None else getattr(rep, "value", None)
    inter = None if val is None else getattr(val, "intermediate_size", None)
    valid_inters = PERSISTENT_FFN_SUPPORTED_INTERS if supported_inters is None else supported_inters
    if inter not in valid_inters:
        return _reject(source.device, tokens, f"intermediate={inter}", tag=tag), 0
    expected_n64 = (inter % 128) == 64
    weight_pack = _resolve_w4a8_weight_pack(val)
    if weight_pack == "canonical_presplit" and not supports_w4a8_canonical_presplit():
        return (
            _reject(
                source.device,
                tokens,
                "canonical_presplit requires b12x W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT support",
                tag=tag,
            ),
            0,
        )
    if (
        weight_pack is None
        or bool(getattr(val, "n64_repack", False)) != expected_n64
        or getattr(val, "source_format", None) != "fp4_e8m0_k32"
        or getattr(val, "hidden_size", None) != PERSISTENT_FFN_HIDDEN
        or getattr(val, "num_experts", None) != experts
        or getattr(val, "w13_layout", None) != "w13"
    ):
        return (
            _reject(
                source.device,
                tokens,
                f"rep fmt={getattr(val, 'source_format', None)} H={getattr(val, 'hidden_size', None)} "
                f"N={inter} n64={getattr(val, 'n64_repack', None)} pack={getattr(val, 'weight_pack', None)!r} "
                f"E={getattr(val, 'num_experts', None)} layout={getattr(val, 'w13_layout', None)}",
                tag=tag,
            ),
            0,
        )
    w13_rp = getattr(val, "w13_rp", None)
    w2_rp = getattr(val, "w2_rp", None)
    if (
        not isinstance(w13_rp, torch.Tensor)
        or not isinstance(w2_rp, torch.Tensor)
        or not w13_rp.is_contiguous()
        or not w2_rp.is_contiguous()
    ):
        return _reject(source.device, tokens, "w13_rp/w2_rp missing or non-contiguous", tag=tag), 0

    csf_dec = getattr(impl, "nvfp4_csf", None)
    cps = (
        int(ctas_per_sm)
        if ctas_per_sm is not None
        else _resolve_ffn_cps(tokens, _resolve_ffn_regime(tokens), experts, csf_dec is not None)
    )
    sm_count = torch.cuda.get_device_properties(source.device).multi_processor_count
    min_grid = 160 if experts == 384 else 120
    grid_ctas = sm_count * cps
    if grid_ctas < min_grid:
        return (
            _reject(
                source.device,
                tokens,
                f"grid_ctas={grid_ctas} (sm_count={sm_count}, cps={cps}) < {min_grid}",
                tag=tag,
            ),
            0,
        )
    if csf_dec is not None:
        ok, reason = _validate_csf_inline_planes(
            csf_dec,
            num_experts=experts,
            hidden=hidden,
            intermediate=inter,
            device=source.device,
        )
        if not ok:
            return _reject(source.device, tokens, reason, tag=tag), 0
    else:
        w13_sfb = getattr(val, "w13_sfb", None)
        w2_sfb = getattr(val, "w2_sfb", None)
        if (
            not isinstance(w13_sfb, torch.Tensor)
            or not isinstance(w2_sfb, torch.Tensor)
            or not w13_sfb.is_contiguous()
            or not w2_sfb.is_contiguous()
        ):
            return _reject(source.device, tokens, "dense w13_sfb/w2_sfb missing or non-contiguous", tag=tag), 0

    shared = getattr(expert_weights, "shared", None)
    gu = getattr(shared, "gate_up", None)
    dn = getattr(shared, "down", None)
    if not isinstance(gu, MXFP8LinearWeight) or not isinstance(dn, MXFP8LinearWeight):
        return (
            _reject(
                source.device,
                tokens,
                f"shared types gu={type(gu).__name__} dn={type(dn).__name__}",
                tag=tag,
            ),
            0,
        )
    allowed_strides = _allowed_shared_down_strides(inter)
    if (
        gu.out_features != 2 * inter
        or gu.in_features != PERSISTENT_FFN_HIDDEN
        or gu.padded_in_features != PERSISTENT_FFN_HIDDEN
        or dn.out_features != PERSISTENT_FFN_HIDDEN
        or dn.in_features != inter
        or dn.padded_in_features not in allowed_strides
        or gu.weight.values.dtype != torch.float8_e4m3fn
        or dn.weight.values.dtype != torch.float8_e4m3fn
        or not gu.weight.values.is_contiguous()
        or not dn.weight.values.is_contiguous()
        or gu.weight.scale_mma.storage_offset() != 0
        or dn.weight.scale_mma.storage_offset() != 0
    ):
        return (
            _reject(
                source.device,
                tokens,
                f"shared N={inter} gu=({gu.out_features},{gu.in_features},{gu.padded_in_features}) "
                f"dn=({dn.out_features},{dn.in_features},{dn.padded_in_features}) "
                f"off=({gu.weight.scale_mma.storage_offset()},{dn.weight.scale_mma.storage_offset()})",
                tag=tag,
            ),
            0,
        )
    return True, int(inter)


@torch.library.custom_op(
    "flare::ds41_mxfp4_ffn_megakernel",
    mutates_args=("workspace", "out"),
)
def _run_ds41_mxfp4_ffn_megakernel(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    out: torch.Tensor,
    handle: int,
) -> None:
    # Read w13_sfb / w2_sfb from the rank-local owner rather than passing them as
    # Dynamo-guarded tensor inputs: under CSF compression their 1-D byte length
    # varies per rank, which would otherwise trigger cross-rank BindingMismatch
    # guards when loading rank-0 compiled forwards on ranks 1..TP-1.
    owner: PreparedDS41Mxfp4Megakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch(
        y_norm=y_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        w13_rp=w13_rp,
        w13_sfb=owner.w13_sfb,
        w2_rp=w2_rp,
        w2_sfb=owner.w2_sfb,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        out=out,
    )


@_run_ds41_mxfp4_ffn_megakernel.register_fake
def _fake_ds41_mxfp4_ffn_megakernel(
    y_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    w13_rp,
    w2_rp,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    out,
    handle,
):
    pass


class PreparedDS41Mxfp4Megakernel:
    """Native ``b12x`` CuTe DSL persistent SM120 FFN megakernel for DS41 MXFP4 (``M = 1..96``).

    Supports:
    - TP=4 (``intermediate=576``, ``n64_repack=True``) and TP=3 (``intermediate=768``, ``n64_repack=False``)
    - Tiered row regimes ``max_rows in (8, 16, 96)``
    - Both dense scales (``csf_inline=False``) and inline CSF scales (``csf_inline=True``)
    - Target ``(E=384, K=6)`` and DSpark draft ``(E=128, K=3)``
    - Both ``sqrtsoftplus`` and ``sigmoid`` routing, optional vision correction bias + image mask,
      device-side ``num_valid_tokens`` / ``positions`` padding skip, and SM120 PDL chaining.
    """

    @staticmethod
    def fits(
        source: torch.Tensor,
        expert_weights,
        *,
        top_k: int,
        score_func: str,
        renormalize: bool,
        swiglu_limit: float | None,
        enabled: bool = True,
        max_rows: int = PERSISTENT_FFN_MAX_ROWS,
    ) -> bool:
        if not enabled or not _HAS_PERSISTENT_MOE:
            return False
        ok, _ = _validate_ffn_weights(
            source,
            expert_weights,
            top_k=top_k,
            score_func=score_func,
            renormalize=renormalize,
            swiglu_limit=swiglu_limit,
            max_rows=max_rows,
            tag="DS41-MEGA",
        )
        return ok

    def __init__(
        self,
        source: torch.Tensor,
        expert_weights,
        *,
        session,
        top_k: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        has_image_mask: bool,
        has_valid_tokens: bool,
        score_func: str = "sqrtsoftplus",
        use_pdl: bool = True,
    ):
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.max_rows = _resolve_ffn_regime(self.tokens)
        self.experts = int(expert_weights.router.shape[0])
        self.top_k = int(top_k)
        self.score_func = str(score_func)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.has_image_mask = bool(has_image_mask)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.use_pdl = bool(use_pdl)

        self.w_router = expert_weights.router
        self.correction_bias = expert_weights.correction
        self.vision_correction_bias = (
            expert_weights.vision_correction if self.has_image_mask else None
        )

        impl = expert_weights.experts._impl
        rep_val = impl.representation.value
        weight_pack = _resolve_w4a8_weight_pack(rep_val)
        if weight_pack is None:
            raise ValueError(f"unsupported W4A8 weight_pack {getattr(rep_val, 'weight_pack', None)!r}")
        if weight_pack == "canonical_presplit" and not supports_w4a8_canonical_presplit():
            raise ValueError(
                "W4A8 weight_pack='canonical_presplit' requires FlashInfer/b12x with "
                "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT support"
            )
        self.weight_pack = weight_pack
        self.intermediate = int(rep_val.intermediate_size)
        self.w13_rp = rep_val.w13_rp
        self.w2_rp = rep_val.w2_rp

        csf_dec = getattr(impl, "nvfp4_csf", None)
        self.csf_inline = csf_dec is not None
        if self.csf_inline:
            self.w13_sfb = _as_uint8_view_if_e8m0(csf_dec.first.scales.storage)
            self.w2_sfb = _as_uint8_view_if_e8m0(csf_dec.second.scales.storage)
        else:
            self.w13_sfb = _as_uint8_view_if_e8m0(rep_val.w13_sfb)
            self.w2_sfb = _as_uint8_view_if_e8m0(rep_val.w2_sfb)

        # Match launch_w4a8_persistent_ffn's tuned occupancy policy so compile/load/launch align.
        self.cps = _resolve_ffn_cps(self.tokens, self.max_rows, self.experts, self.csf_inline)

        gu = expert_weights.shared.gate_up
        dn = expert_weights.shared.down
        self.sh_gu_vals = gu.weight.values
        self.sh_gu_scale_mma = _as_uint8_view_if_e8m0(gu.weight.scale_mma)
        self.sh_dn_vals = dn.weight.values
        self.sh_dn_scale_mma = _as_uint8_view_if_e8m0(dn.weight.scale_mma)
        self.sh_dn_k_stride = int(dn.padded_in_features)

        for t in (
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            self.w13_rp,
            self.w13_sfb,
            self.w2_rp,
            self.w2_sfb,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
        ):
            if t is not None:
                record_numeric_tensor(t)

        self.workspace = _shared_ffn_workspace(
            self.device, session, self.intermediate, self.max_rows
        )
        self._compiled = None
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        if session is not None:
            register_finalizer(session, self._finalize)

        act_key = (
            "ffn",
            self.tokens,
            self.max_rows,
            self.experts,
            self.top_k,
            self.intermediate,
            self.csf_inline,
            self.cps,
            self.weight_pack,
        )
        if int(self.device.index or 0) == 0 and act_key not in _LOGGED_ACTIVATIONS:
            _LOGGED_ACTIVATIONS.add(act_key)
            print(
                f"[DS41-MEGA] Activated native CuTe persistent FFN megakernel: "
                f"M={self.tokens} (regime={self.max_rows}) N={self.intermediate} "
                f"E={self.experts} K={self.top_k} csf_inline={self.csf_inline} "
                f"cps={self.cps} has_img={self.has_image_mask} "
                f"has_valid={self.has_valid_tokens} sh_dn_k={self.sh_dn_k_stride} "
                f"weight_pack={self.weight_pack}",
                flush=True,
            )

    def _compile(self):
        return compile_w4a8_persistent_ffn(
            int(self.device.index or 0),
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            intermediate=self.intermediate,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            csf_inline=self.csf_inline,
            **_weight_pack_kwargs(compile_w4a8_persistent_ffn, self.weight_pack),
        )

    def _finalize(self):
        from b12x.preparation import load_programs

        compiled = self._compile()
        load_programs(compiled)
        self._compiled = compiled

    def functional(self, *, session=None):
        del session
        return self

    def _launch(
        self,
        *,
        y_norm: torch.Tensor,
        w_router: torch.Tensor,
        correction_bias: torch.Tensor,
        vision_correction_bias: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        num_valid_tokens: torch.Tensor | None,
        positions: torch.Tensor | None,
        w13_rp: torch.Tensor,
        w13_sfb: torch.Tensor,
        w2_rp: torch.Tensor,
        w2_sfb: torch.Tensor,
        sh_gu_vals: torch.Tensor,
        sh_gu_scale_mma: torch.Tensor,
        sh_dn_vals: torch.Tensor,
        sh_dn_scale_mma: torch.Tensor,
        workspace: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            vision_correction_bias=vision_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            positions=positions,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            workspace=workspace,
            out=out,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            intermediate=self.intermediate,
            max_rows=self.max_rows,
            sh_dn_k_stride=self.sh_dn_k_stride,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            csf_inline=self.csf_inline,
            **_weight_pack_kwargs(launch_w4a8_persistent_ffn, self.weight_pack),
        )

    def __call__(
        self,
        y_norm: torch.Tensor,
        *,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.empty_like(y_norm)
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            if image_mask.dtype == torch.bool and image_mask.is_contiguous():
                im_u8 = image_mask.view(torch.uint8)
            else:
                im_u8 = image_mask.to(torch.uint8).contiguous()
        _run_ds41_mxfp4_ffn_megakernel(
            y_norm,
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            im_u8,
            num_valid_tokens if self.has_valid_tokens else None,
            positions,
            self.w13_rp,
            self.w2_rp,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
            self.workspace,
            out,
            self.handle,
        )
        return out


@torch.library.custom_op(
    "flare::ds41_mxfp4_layer_megakernel",
    mutates_args=("workspace", "combined_out", "resid1", "ffn_pre", "ffn_post", "ffn_comb"),
)
def _run_ds41_mxfp4_layer_megakernel(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    handle: int,
) -> None:
    # Read rank-local CSF scales and Push-v2 P2P inbox pointers from the owner handle
    # so rank-0 compiled forwards remain shape/guard identical across all TP ranks.
    owner: PreparedDS41FullLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        w13_rp=w13_rp,
        w2_rp=w2_rp,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
    )


@_run_ds41_mxfp4_layer_megakernel.register_fake
def _fake_ds41_mxfp4_layer_megakernel(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    w13_rp,
    w2_rp,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::ds41_mxfp4_layer_post_norm",
    mutates_args=(
        "workspace",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
    ),
)
def _run_ds41_mxfp4_layer_post_norm(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41FullLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        w13_rp=w13_rp,
        w2_rp=w2_rp,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        pm_next_norm=pm_next_norm,
        pm_next_resid=pm_next_resid,
        pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=None,
        pm_next_a_smma=None,
        pm_norm_eps=pm_norm_eps,
        pm_min_amax=pm_min_amax,
    )


@_run_ds41_mxfp4_layer_post_norm.register_fake
def _fake_ds41_mxfp4_layer_post_norm(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    w13_rp,
    w2_rp,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    pm_next_norm,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    pm_next_resid,
    pm_next_norm_out,
    pm_norm_eps,
    pm_min_amax,
    handle,
):
    pass


@torch.library.custom_op(
    "flare::ds41_mxfp4_layer_post_norm_mxfp8",
    mutates_args=(
        "workspace",
        "combined_out",
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "pm_next_resid",
        "pm_next_norm_out",
        "pm_next_a_vals",
        "pm_next_a_smma",
    ),
)
def _run_ds41_mxfp4_layer_post_norm_mxfp8(
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_vals: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    wo_b_vals: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    vision_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    positions: torch.Tensor | None,
    w13_rp: torch.Tensor,
    w2_rp: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    pm_next_norm: torch.Tensor,
    combined_out: torch.Tensor,
    resid1: torch.Tensor,
    ffn_pre: torch.Tensor,
    ffn_post: torch.Tensor,
    ffn_comb: torch.Tensor,
    pm_next_resid: torch.Tensor,
    pm_next_norm_out: torch.Tensor,
    pm_next_a_vals: torch.Tensor,
    pm_next_a_smma: torch.Tensor,
    pm_norm_eps: float,
    pm_min_amax: float,
    handle: int,
) -> None:
    owner: PreparedDS41FullLayerMegakernel = _OWNERS[handle]  # type: ignore[assignment]
    owner._launch(
        o_attn=o_attn,
        cos_sin=cos_sin,
        wo_a_vals=wo_a_vals,
        wo_a_scale_mma=wo_a_scale_mma,
        wo_b_vals=wo_b_vals,
        wo_b_scale_mma=wo_b_scale_mma,
        resid0=resid0,
        attn_post=attn_post,
        attn_comb=attn_comb,
        attn_pre=attn_pre,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_norm=ffn_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        w13_rp=w13_rp,
        w2_rp=w2_rp,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        workspace=workspace,
        combined_out=combined_out,
        resid1=resid1,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        pm_next_norm=pm_next_norm,
        pm_next_resid=pm_next_resid,
        pm_next_norm_out=pm_next_norm_out,
        pm_next_a_vals=pm_next_a_vals,
        pm_next_a_smma=pm_next_a_smma,
        pm_norm_eps=pm_norm_eps,
        pm_min_amax=pm_min_amax,
    )


@_run_ds41_mxfp4_layer_post_norm_mxfp8.register_fake
def _fake_ds41_mxfp4_layer_post_norm_mxfp8(
    o_attn,
    cos_sin,
    wo_a_vals,
    wo_a_scale_mma,
    wo_b_vals,
    wo_b_scale_mma,
    resid0,
    attn_post,
    attn_comb,
    attn_pre,
    fn,
    hc_scale,
    hc_base,
    ffn_norm,
    w_router,
    correction_bias,
    vision_correction_bias,
    image_mask,
    num_valid_tokens,
    positions,
    w13_rp,
    w2_rp,
    sh_gu_vals,
    sh_gu_scale_mma,
    sh_dn_vals,
    sh_dn_scale_mma,
    workspace,
    pm_next_norm,
    combined_out,
    resid1,
    ffn_pre,
    ffn_post,
    ffn_comb,
    pm_next_resid,
    pm_next_norm_out,
    pm_next_a_vals,
    pm_next_a_smma,
    pm_norm_eps,
    pm_min_amax,
    handle,
):
    pass


def _extract_wo_parts(output_weight, *, supported_oa: tuple[int, ...] | None = None):
    """Extract MXFP8 ``(wo_a_vals, wo_a_smma, wo_b_vals, wo_b_smma, oa_dim)`` or ``None``."""
    wo_a = getattr(output_weight, "wo_a", None)
    wo_b = getattr(output_weight, "wo_b", None)
    if wo_a is None or wo_b is None:
        return None
    if isinstance(wo_a, MXFP8LinearWeight):
        wo_a_rows = wo_a.weight
    else:
        wo_a_rows = wo_a
    if isinstance(wo_b, MXFP8LinearWeight):
        wo_b_rows = wo_b.weight
        oa_dim = int(wo_b.in_features)
    else:
        wo_b_rows = wo_b
        oa_dim = int(getattr(wo_b_rows, "values", torch.empty(0, 0)).shape[-1])
    a_vals = getattr(wo_a_rows, "values", None)
    a_smma = getattr(wo_a_rows, "scale_mma", None)
    b_vals = getattr(wo_b_rows, "values", None)
    b_smma = getattr(wo_b_rows, "scale_mma", None)
    valid_oa = LAYER_SUPPORTED_OA if supported_oa is None else supported_oa
    if (
        not isinstance(a_vals, torch.Tensor)
        or not isinstance(a_smma, torch.Tensor)
        or not isinstance(b_vals, torch.Tensor)
        or not isinstance(b_smma, torch.Tensor)
        or a_vals.dtype != torch.float8_e4m3fn
        or b_vals.dtype != torch.float8_e4m3fn
        or oa_dim not in valid_oa
    ):
        return None
    # wo_projection packs multi-group wo_a as [rank, group_width, groups] permuted from
    # contiguous [groups, rank, group_width]; unwrap zero-copy back to physical [oa, 4096].
    if a_vals.ndim == 3 and not a_vals.is_contiguous():
        a_phys = a_vals.permute(2, 0, 1)
        if not a_phys.is_contiguous():
            return None
        a_vals = a_phys.view(a_phys.shape[0] * a_phys.shape[1], a_phys.shape[2])
    elif not a_vals.is_contiguous():
        return None
    if not b_vals.is_contiguous():
        return None
    if a_vals.shape != (oa_dim, 4096) or b_vals.shape != (5120, oa_dim):
        return None
    a_smma_u8 = _as_uint8_view_if_e8m0(a_smma)
    b_smma_u8 = _as_uint8_view_if_e8m0(b_smma)
    if a_smma_u8.ndim == 6 and not a_smma_u8.is_contiguous():
        a_smma_phys = a_smma_u8.permute(5, 2, 4, 0, 1, 3)
        if a_smma_phys.is_contiguous():
            a_smma_u8 = a_smma_phys
    if b_smma_u8.ndim == 6 and not b_smma_u8.is_contiguous():
        b_smma_phys = b_smma_u8.permute(5, 2, 4, 0, 1, 3)
        if b_smma_phys.is_contiguous():
            b_smma_u8 = b_smma_phys
    return a_vals, a_smma_u8, b_vals, b_smma_u8, oa_dim


class PreparedDS41FullLayerMegakernel:
    """Native ``b12x`` CuTe DSL full-tail persistent SM120 layer megakernel (``M = 1..96``).

    Fuses ``invRoPE + wo_a + wo_b + Push-v2 Attn AR + Post-Attn mHC + FFN mHC Sinkhorn-20
    + Pre-FFN RMSNorm + W4A8 MoE + Early Shared Expert + Push-v2 MLP AR`` into ONE single
    persistent CuTe DSL launch (zero raw ``.cu`` extensions).
    """

    @staticmethod
    def fits(
        source: torch.Tensor,
        layer_weights,
        *,
        top_k: int,
        score_func: str,
        renormalize: bool,
        swiglu_limit: float | None,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        enabled: bool = True,
        max_rows: int = LAYER_MAX_ROWS,
    ) -> bool:
        if not enabled or not _HAS_PERSISTENT_MOE:
            return False
        if int(world_size) not in PUSH_V2_SUPPORTED_WORLD_SIZES:
            return _reject(source.device, int(source.shape[0]), f"unsupported world_size={world_size}", tag="DS41-LAYER-MEGA")
        if int(world_size) > 1 and allreduce_peer_ptrs is None:
            return _reject(source.device, int(source.shape[0]), "missing push_v2 allreduce_peer_ptrs", tag="DS41-LAYER-MEGA")
        ok, inter = _validate_ffn_weights(
            source,
            layer_weights.experts,
            top_k=top_k,
            score_func=score_func,
            renormalize=renormalize,
            swiglu_limit=swiglu_limit,
            max_rows=min(int(max_rows), LAYER_MAX_ROWS),
            supported_inters=LAYER_SUPPORTED_INTERS,
            ctas_per_sm=2,
            tag="DS41-LAYER-MEGA",
        )
        if not ok:
            return False
        attn_w = getattr(layer_weights, "attention", None)
        if not isinstance(attn_w, dict) or "output" not in attn_w:
            return _reject(source.device, int(source.shape[0]), "missing attention['output']", tag="DS41-LAYER-MEGA")
        wo_parts = _extract_wo_parts(attn_w["output"], supported_oa=LAYER_SUPPORTED_OA)
        if wo_parts is None:
            return _reject(source.device, int(source.shape[0]), "attention['output'] is not packed MXFP8 wo_a/wo_b", tag="DS41-LAYER-MEGA")
        oa_dim = wo_parts[4]
        try:
            expected_oa = (
                default_oa_for_intermediate(inter)
                if default_oa_for_intermediate is not None
                else _fallback_oa_for_intermediate(inter)
            )
        except ValueError:
            expected_oa = None
        if expected_oa is None or oa_dim != expected_oa:
            return _reject(source.device, int(source.shape[0]), f"oa_dim={oa_dim} != expected {expected_oa} for inter={inter}", tag="DS41-LAYER-MEGA")
        res_w = getattr(layer_weights, "residual", None)
        if not isinstance(res_w, dict):
            return _reject(source.device, int(source.shape[0]), "missing residual weight dict", tag="DS41-LAYER-MEGA")
        for key in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight"):
            if key not in res_w:
                return _reject(source.device, int(source.shape[0]), f"missing residual key {key!r}", tag="DS41-LAYER-MEGA")
        return True

    def __init__(
        self,
        source: torch.Tensor,
        layer_weights,
        *,
        session,
        top_k: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        has_image_mask: bool,
        has_valid_tokens: bool,
        rank: int = 0,
        world_size: int = 1,
        allreduce_peer_ptrs=None,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
        score_func: str = "sqrtsoftplus",
        use_pdl: bool = True,
    ):
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.max_rows = int(resolve_layer_max_rows(self.tokens))
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.norm_eps = float(norm_eps)
        self.hc_eps = float(hc_eps)
        self.score_func = str(score_func)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.has_image_mask = bool(has_image_mask)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.use_pdl = bool(use_pdl)

        expert_weights = layer_weights.experts
        self.experts = int(expert_weights.router.shape[0])
        self.top_k = int(top_k)
        self.w_router = expert_weights.router
        self.correction_bias = expert_weights.correction
        self.vision_correction_bias = (
            expert_weights.vision_correction if self.has_image_mask else None
        )

        impl = expert_weights.experts._impl
        rep_val = impl.representation.value
        weight_pack = _resolve_w4a8_weight_pack(rep_val)
        if weight_pack is None:
            raise ValueError(f"unsupported W4A8 weight_pack {getattr(rep_val, 'weight_pack', None)!r}")
        if weight_pack == "canonical_presplit" and not supports_w4a8_canonical_presplit():
            raise ValueError(
                "W4A8 weight_pack='canonical_presplit' requires FlashInfer/b12x with "
                "W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT support"
            )
        self.weight_pack = weight_pack
        self.intermediate = int(rep_val.intermediate_size)
        self.w13_rp = rep_val.w13_rp
        self.w2_rp = rep_val.w2_rp

        csf_dec = getattr(impl, "nvfp4_csf", None)
        self.csf_inline = csf_dec is not None
        if self.csf_inline:
            self.w13_sfb = _as_uint8_view_if_e8m0(csf_dec.first.scales.storage)
            self.w2_sfb = _as_uint8_view_if_e8m0(csf_dec.second.scales.storage)
        else:
            self.w13_sfb = _as_uint8_view_if_e8m0(rep_val.w13_sfb)
            self.w2_sfb = _as_uint8_view_if_e8m0(rep_val.w2_sfb)

        gu = expert_weights.shared.gate_up
        dn = expert_weights.shared.down
        self.sh_gu_vals = gu.weight.values
        self.sh_gu_scale_mma = _as_uint8_view_if_e8m0(gu.weight.scale_mma)
        self.sh_dn_vals = dn.weight.values
        self.sh_dn_scale_mma = _as_uint8_view_if_e8m0(dn.weight.scale_mma)

        wo_parts = _extract_wo_parts(layer_weights.attention["output"])
        assert wo_parts is not None
        self.wo_a_vals, self.wo_a_scale_mma, self.wo_b_vals, self.wo_b_scale_mma, self.oa = wo_parts

        res_w = layer_weights.residual
        self.fn = res_w["hc_ffn_fn"]
        self.hc_scale = res_w["hc_ffn_scale"]
        self.hc_base = res_w["hc_ffn_base"]
        self.ffn_norm = res_w["ffn_norm.weight"]
        self.fuse_post_mhc = False

        self.allreduce_peer_ptrs = (
            pack_peer_ptrs_tensor(allreduce_peer_ptrs, device=self.device)
            if (self.world_size > 1 and allreduce_peer_ptrs is not None and not isinstance(allreduce_peer_ptrs, torch.Tensor))
            else allreduce_peer_ptrs
        )
        self.cps = 2

        for t in (
            self.wo_a_vals,
            self.wo_a_scale_mma,
            self.wo_b_vals,
            self.wo_b_scale_mma,
            self.fn,
            self.hc_scale,
            self.hc_base,
            self.ffn_norm,
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            self.w13_rp,
            self.w13_sfb,
            self.w2_rp,
            self.w2_sfb,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
        ):
            if t is not None:
                record_numeric_tensor(t)

        self.workspace_nbytes = int(
            persistent_layer_workspace_nbytes(
                intermediate=self.intermediate,
                max_rows=self.max_rows,
                oa=self.oa,
            )
        )
        # On TP > 1 (world_size > 1), Push-v2 epochs live in the persistent IPC inbox rather
        # than in `ws`, and each layer self-resets every control counter and atomic accumulator
        # before returning. Allocate `ws` once per forward in graph-local `pool0` and zero it
        # before Layer 0 via `flare::ds41_zero_layer_ws` (hardware `cudaMemsetAsync`),
        # recovering ~46 MiB/rank of persistent VRAM with zero pool0 growth.
        self.uses_pool_workspace = bool(self.world_size > 1)
        if self.uses_pool_workspace:
            self.workspace = None
        else:
            self.workspace = _shared_layer_workspace(
                self.device, session, self.intermediate, self.max_rows, self.oa
            )
        self._compiled = None
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        if session is not None:
            register_finalizer(session, self._finalize)

        act_key = (
            "layer",
            self.tokens,
            self.max_rows,
            self.experts,
            self.top_k,
            self.intermediate,
            self.oa,
            self.world_size,
            self.csf_inline,
            self.weight_pack,
        )
        if int(self.device.index or 0) == 0 and act_key not in _LOGGED_ACTIVATIONS:
            _LOGGED_ACTIVATIONS.add(act_key)
            print(
                f"[DS41-LAYER-MEGA] Activated native CuTe persistent FULL-LAYER megakernel: "
                f"M={self.tokens} (regime={self.max_rows}) N={self.intermediate} oa={self.oa} "
                f"TP={self.world_size} E={self.experts} K={self.top_k} csf_inline={self.csf_inline} "
                f"weight_pack={self.weight_pack}",
                flush=True,
            )

    def _compile(self, *, fuse_post_mhc: bool | None = None):
        eff_fuse = self.fuse_post_mhc if fuse_post_mhc is None else bool(fuse_post_mhc)
        return compile_w4a8_persistent_layer(
            mode="full_tail",
            num_experts=self.experts,
            top_k=self.top_k,
            hidden=self.hidden,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            csf_inline=self.csf_inline,
            world_size=self.world_size,
            fuse_post_mhc=eff_fuse,
            inbox_max_rows=LAYER_MAX_ROWS if self.world_size > 1 else self.max_rows,
            **_weight_pack_kwargs(compile_w4a8_persistent_layer, self.weight_pack),
            device=int(self.device.index or 0),
        )

    def _finalize(self):
        from b12x.preparation import load_programs

        compiled = self._compile(fuse_post_mhc=self.fuse_post_mhc)
        load_programs(compiled)
        self._compiled = compiled
        self._compiled_fuse_post_mhc = bool(self.fuse_post_mhc)

    def allocate_pool_workspace(self, device: torch.device) -> torch.Tensor:
        """Allocate a forward-local layer workspace in ``pool0`` and zero it via cudaMemsetAsync."""
        ws = torch.empty((self.workspace_nbytes,), dtype=torch.uint8, device=device)
        _zero_layer_ws(ws)
        return ws

    def functional(self, *, session=None):
        del session
        return self

    def _launch(self, **kwargs) -> None:
        pm_next_resid = kwargs.get("pm_next_resid")
        pm_next_norm_out = kwargs.get("pm_next_norm_out")
        want_fuse = pm_next_resid is not None or pm_next_norm_out is not None
        compiled = (
            self._compiled
            if (self._compiled is not None and getattr(self, "_compiled_fuse_post_mhc", False) == want_fuse)
            else None
        )
        launch_w4a8_persistent_layer(
            mode="full_tail",
            w_router=kwargs["w_router"],
            correction_bias=kwargs["correction_bias"],
            w13_rp=kwargs["w13_rp"],
            w13_sfb=self.w13_sfb,
            w2_rp=kwargs["w2_rp"],
            w2_sfb=self.w2_sfb,
            sh_gu_vals=kwargs["sh_gu_vals"],
            sh_gu_scale_mma=kwargs["sh_gu_scale_mma"],
            sh_dn_vals=kwargs["sh_dn_vals"],
            sh_dn_scale_mma=kwargs["sh_dn_scale_mma"],
            ws=kwargs["workspace"],
            combined_out=kwargs["combined_out"],
            o_attn=kwargs["o_attn"],
            cos_sin=kwargs["cos_sin"],
            wo_a_vals=kwargs["wo_a_vals"],
            wo_a_scale_mma=kwargs["wo_a_scale_mma"],
            wo_b_vals=kwargs["wo_b_vals"],
            wo_b_scale_mma=kwargs["wo_b_scale_mma"],
            resid0=kwargs["resid0"],
            attn_post=kwargs["attn_post"],
            attn_comb=kwargs["attn_comb"],
            attn_pre=kwargs["attn_pre"],
            fn=kwargs["fn"],
            hc_scale=kwargs["hc_scale"],
            hc_base=kwargs["hc_base"],
            ffn_norm=kwargs["ffn_norm"],
            resid1=kwargs["resid1"],
            ffn_pre=kwargs["ffn_pre"],
            ffn_post=kwargs["ffn_post"],
            ffn_comb=kwargs["ffn_comb"],
            vision_correction_bias=kwargs["vision_correction_bias"],
            image_mask=kwargs["image_mask"],
            num_valid_tokens=kwargs["num_valid_tokens"],
            positions=kwargs["positions"],
            pm_next_norm=kwargs.get("pm_next_norm"),
            pm_next_resid=pm_next_resid,
            pm_next_norm_out=pm_next_norm_out,
            pm_next_a_vals=kwargs.get("pm_next_a_vals"),
            pm_next_a_smma=kwargs.get("pm_next_a_smma"),
            pm_norm_eps=kwargs.get("pm_norm_eps"),
            pm_min_amax=float(kwargs.get("pm_min_amax", 0.0)),
            num_experts=self.experts,
            top_k=self.top_k,
            intermediate=self.intermediate,
            oa=self.oa,
            max_rows=self.max_rows,
            routed_scaling_factor=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            ctas_per_sm=self.cps,
            use_pdl=self.use_pdl,
            score_func=self.score_func,
            csf_inline=self.csf_inline,
            allreduce_peer_ptrs=self.allreduce_peer_ptrs,
            rank=self.rank,
            world_size=self.world_size,
            inbox_max_rows=LAYER_MAX_ROWS if self.world_size > 1 else self.max_rows,
            **_weight_pack_kwargs(launch_w4a8_persistent_layer, self.weight_pack),
            compiled=compiled,
        )

    def run_post_norm(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        next_norm: torch.Tensor,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        dense_encoded_layout=None,
        mma_pads=None,
        norm_eps: float | None = None,
        min_amax: float = 0.0,
        out_residual: torch.Tensor | None = None,
        out_normalized: torch.Tensor | None = None,
        out_qkv_bases=None,
        out_pre_mix: torch.Tensor | None = None,
        token_scale=None,
        workspace: torch.Tensor | None = None,
    ):
        """Run full-layer tail + fused Post-FFN mHC + next-layer Pre-Attn RMSNorm (+ optional MXFP8 quant)."""
        if token_scale is not None:
            raise ValueError("W4A8 persistent layer megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        ws = self.workspace if workspace is None else workspace
        if ws is None:
            ws = self.allocate_pool_workspace(dev)
        combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
        resid1 = torch.empty_like(residual)
        ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev) if out_pre_mix is None else out_pre_mix
        ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        next_resid = torch.empty_like(residual) if out_residual is None else out_residual
        next_norm_out = (
            torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            if out_normalized is None
            else out_normalized
        )
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            if image_mask.dtype == torch.bool and image_mask.is_contiguous():
                im_u8 = image_mask.view(torch.uint8)
            else:
                im_u8 = image_mask.to(torch.uint8).contiguous()
        eff_eps = self.norm_eps if norm_eps is None else float(norm_eps)
        if out_qkv_bases is not None or dense_encoded_layout is not None:
            if out_qkv_bases is not None:
                a_values, a_scales, a_scales_mma = out_qkv_bases
            else:
                from hyperflare_recipes.components.mla_norm_quant import dense_bases_with_pads

                a_values, a_scales, a_scales_mma = dense_bases_with_pads(
                    dense_encoded_layout, dev, mma_pads
                )
            _run_ds41_mxfp4_layer_post_norm_mxfp8(
                o_attn,
                angles,
                self.wo_a_vals,
                self.wo_a_scale_mma,
                self.wo_b_vals,
                self.wo_b_scale_mma,
                residual,
                post,
                comb,
                attn_mix,
                self.fn,
                self.hc_scale,
                self.hc_base,
                self.ffn_norm,
                self.w_router,
                self.correction_bias,
                self.vision_correction_bias,
                im_u8,
                num_valid_tokens if self.has_valid_tokens else None,
                positions,
                self.w13_rp,
                self.w2_rp,
                self.sh_gu_vals,
                self.sh_gu_scale_mma,
                self.sh_dn_vals,
                self.sh_dn_scale_mma,
                ws,
                next_norm,
                combined_out,
                resid1,
                ffn_pre,
                ffn_post,
                ffn_comb,
                next_resid,
                next_norm_out,
                a_values,
                a_scales_mma,
                eff_eps,
                float(min_amax),
                self.handle,
            )
            prequant_qkv_bases = (a_values, a_scales, a_scales_mma)
        else:
            _run_ds41_mxfp4_layer_post_norm(
                o_attn,
                angles,
                self.wo_a_vals,
                self.wo_a_scale_mma,
                self.wo_b_vals,
                self.wo_b_scale_mma,
                residual,
                post,
                comb,
                attn_mix,
                self.fn,
                self.hc_scale,
                self.hc_base,
                self.ffn_norm,
                self.w_router,
                self.correction_bias,
                self.vision_correction_bias,
                im_u8,
                num_valid_tokens if self.has_valid_tokens else None,
                positions,
                self.w13_rp,
                self.w2_rp,
                self.sh_gu_vals,
                self.sh_gu_scale_mma,
                self.sh_dn_vals,
                self.sh_dn_scale_mma,
                ws,
                next_norm,
                combined_out,
                resid1,
                ffn_pre,
                ffn_post,
                ffn_comb,
                next_resid,
                next_norm_out,
                eff_eps,
                float(min_amax),
                self.handle,
            )
            prequant_qkv_bases = None
        return (next_resid, next_norm_out, prequant_qkv_bases), ffn_pre

    def run_full_layer(
        self,
        attended: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        attn_mix: torch.Tensor,
        positions: torch.Tensor | None,
        *,
        angles: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        out=None,
        token_scale=None,
        workspace: torch.Tensor | None = None,
    ):
        if token_scale is not None:
            raise ValueError("W4A8 persistent layer megakernel does not support non-None token_scale")
        o_attn = attended.reshape(attended.shape[0], -1)
        m = int(residual.shape[0])
        dev = residual.device
        ws = self.workspace if workspace is None else workspace
        if ws is None:
            ws = self.allocate_pool_workspace(dev)
        if out is not None:
            combined_out, resid1, ffn_post, ffn_comb, ffn_pre = out
        else:
            combined_out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=dev)
            resid1 = torch.empty_like(residual)
            ffn_pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
            ffn_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        im_u8 = None
        if image_mask is not None and self.has_image_mask:
            if image_mask.dtype == torch.bool and image_mask.is_contiguous():
                im_u8 = image_mask.view(torch.uint8)
            else:
                im_u8 = image_mask.to(torch.uint8).contiguous()
        _run_ds41_mxfp4_layer_megakernel(
            o_attn,
            angles,
            self.wo_a_vals,
            self.wo_a_scale_mma,
            self.wo_b_vals,
            self.wo_b_scale_mma,
            residual,
            post,
            comb,
            attn_mix,
            self.fn,
            self.hc_scale,
            self.hc_base,
            self.ffn_norm,
            self.w_router,
            self.correction_bias,
            self.vision_correction_bias,
            im_u8,
            num_valid_tokens if self.has_valid_tokens else None,
            positions,
            self.w13_rp,
            self.w2_rp,
            self.sh_gu_vals,
            self.sh_gu_scale_mma,
            self.sh_dn_vals,
            self.sh_dn_scale_mma,
            ws,
            combined_out,
            resid1,
            ffn_pre,
            ffn_post,
            ffn_comb,
            self.handle,
        )
        return combined_out, (resid1, ffn_post, ffn_comb), ffn_pre


def link_cute_megakernel_post_norm_layers(layers) -> int:
    """Fuse next-layer Post-FFN mHC + Pre-Attn RMSNorm (+ MXFP8 quant) into full-layer megakernel J_PN."""
    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC

    linked = 0
    for prev_layer, next_layer in zip(layers, layers[1:]):
        next_hc = getattr(next_layer, "attention_hc", None)
        mega = getattr(prev_layer, "cute_megakernel", None)
        if (
            mega is not None
            and getattr(prev_layer, "cute_megakernel_full_layer", False)
            and prev_layer.post is None
            and getattr(next_layer, "split_mhc", False)
            and isinstance(next_hc, SplitLaggedMHC)
            and getattr(next_layer, "carry", False)
            and not next_hc.pre_only
            and getattr(next_hc, "experts", None) is None
            and getattr(next_layer, "engram", None) is None
            and getattr(next_layer, "boundary", None) is None
            and getattr(next_layer, "attn_fused_mhc", None) is None
        ):
            prev_layer.mega_post_norm_hc = next_hc
            next_layer.mega_post_norm_fused = True
            next_hc.compile_post_y = False
            mega.fuse_post_mhc = True
            linked += 1
    return linked
