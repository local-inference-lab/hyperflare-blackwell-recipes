# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 split-lagged mHC overlapped with sublayer PCIe AllReduce (+ fused MXFP8 quant)."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import itertools
import weakref

import torch

from hyperflare_recipes.components.mhc import MHCWeights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer


_FUSED_MHC_AR_OWNERS: weakref.WeakValueDictionary[int, "_PreparedFusedMhcAllReduceBase"] = (
    weakref.WeakValueDictionary()
)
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
    if (
        getattr(state, "eager_tables", None) is None
        or getattr(state, "eager_buffer_bytes", None) is None
        or int(getattr(state, "plain_payload_ready_region_packs", 0)) <= 0
    ):
        return None
    cap = int(state.eager_buffer_bytes)
    channel_max = getattr(channel, "max_size", None)
    if channel_max is not None:
        cap = min(cap, int(channel_max))
    return cap if cap > 0 else None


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

    world_size = getattr(runtime, "world_size", getattr(channel, "world_size", 0))
    if not isinstance(world_size, int) or world_size < 2:
        return False

    payload_bytes = tokens * hidden * 2
    runtime_max = getattr(runtime, "max_size", None)
    if runtime_max is not None and payload_bytes > int(runtime_max):
        return False

    sentinel_cap = _channel_sentinel_capacity_bytes(channel)
    if sentinel_cap is None or payload_bytes > sentinel_cap:
        return False

    target_device = (
        device
        if device is not None
        else getattr(channel, "device", getattr(runtime, "device", None))
    )
    if target_device is None:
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
    """Return True when b12x fused Lamport-sentinel AllReduce + ClusterMhcPostYNorm fits."""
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
):
    from b12x.norm.mhc import compile_readonly_fn_sinkhorn

    bucket = _fn_sinkhorn_bucket(tokens)
    if bucket is None:
        return compile_readonly_fn_sinkhorn(
            ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters
        ), None
    return (
        compile_readonly_fn_sinkhorn(
            ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, max_tokens=bucket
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
    "flare::start_mhc_fn_sinkhorn",
    mutates_args=("partials", "pre_out", "post_out", "comb_out"),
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
    )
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
            stream=auxiliary,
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
):
    pass


@torch.library.custom_op(
    "flare::join_mhc_fn_sinkhorn",
    mutates_args=("partials", "pre_out", "post_out", "comb_out"),
)
def _join_mhc_fn_sinkhorn(
    residual_out: torch.Tensor,
    dependency: torch.Tensor,
    partials: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    stream: int,
) -> None:
    torch.cuda.current_stream(residual_out.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=residual_out.device)
    )


@_join_mhc_fn_sinkhorn.register_fake
def _fake_join_mhc_fn_sinkhorn(
    residual_out, dependency, partials, pre_out, post_out, comb_out, stream
):
    pass


@torch.library.custom_op(
    "flare::cluster_mhc_allreduce_post_y_norm",
    mutates_args=("out", "y", "a_values", "a_scales"),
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
        self.partials_shape = split_lagged_partials_shape(self.tokens, self.hidden)
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.experts = experts
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.compile_post_y = bool(compile_post_y)
        register_finalizer(session, self._finalize)

    def functional(self):
        return self

    def _finalize(self):
        from b12x.moe.fused_moe import supports_prequant_mxfp8
        from b12x.preparation import load_programs
        from b12x.norm.mhc import compile_cluster_post_y_norm

        if self.experts is not None and not getattr(
            self.experts, "integrated_routing", False
        ):
            self.emit_mxfp8 = bool(
                self.emit_mxfp8
                or supports_prequant_mxfp8(self.experts.plan, self.tokens)
            )
        self.experts = None
        ordinal = int(self.device.index or 0)
        if self.compile_post_y:
            cluster_size = _cluster_size_for_tokens(self.tokens)
            post_y = compile_cluster_post_y_norm(
                ordinal,
                self.hidden,
                self.pre_only,
                self.norm_eps,
                self.weights.norm.dtype,
                cluster_size=cluster_size,
                emit_mxfp8=self.emit_mxfp8,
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
                    self.emit_mxfp8,
                )
            ] = post_y
        fn_sink, bucket = _compile_fn_sinkhorn(
            ordinal,
            self.hidden,
            self.rms_eps,
            self.hc_eps,
            self.sinkhorn_iters,
            self.tokens,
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
            )
        ] = fn_sink

    def post_y_norm(self, *inputs, pre_mix: torch.Tensor):
        if self.pre_only:
            (residual,) = inputs
            x = prev_post = prev_comb = None
        else:
            x, residual, prev_post, prev_comb = inputs
        tokens, _, hidden = residual.shape
        device = residual.device
        out = torch.empty((tokens, 4, hidden), dtype=residual.dtype, device=device)
        y = torch.empty((tokens, hidden), dtype=residual.dtype, device=device)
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
    ) -> PendingMHCSinkhorn:
        tokens = residual_out.shape[0]
        device = residual_out.device
        partials = torch.empty(self.partials_shape, dtype=torch.float32, device=device)
        pre_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
        post_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
        comb_out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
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
        )
        return PendingMHCSinkhorn(residual_out, partials, pre_out, post_out, comb_out)

    def finish_sinkhorn(
        self, pending: PendingMHCSinkhorn, dependency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _join_mhc_fn_sinkhorn(
            pending.residual_out,
            dependency,
            pending.partials,
            pending.pre_out,
            pending.post_out,
            pending.comb_out,
            self.stream_handle,
        )
        return pending.post_out, pending.comb_out, pending.pre_out


def _check_fused_mhc_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    align: int,
    owner: str,
) -> None:
    if tensor.device != device:
        raise ValueError(
            f"{owner} {name} must be on {device}, got {tensor.device}"
        )
    if tensor.dtype not in dtypes:
        raise ValueError(
            f"{owner} {name} requires dtype in {dtypes}, got {tensor.dtype}"
        )
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"{owner} {name} requires shape {shape}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(
            f"{owner} {name} must be row-major contiguous"
        )
    if tensor.numel() > 0 and tensor.data_ptr() % align != 0:
        raise ValueError(
            f"{owner} {name} must be {align}-byte aligned"
        )


class _PreparedFusedMhcAllReduceBase:
    """Shared Lamport-sentinel PCIe AllReduce + mHC preparation, validation, and launch base."""

    _fits_helper_name: str = ""

    @classmethod
    def fits(
        cls,
        runtime,
        tokens: int,
        hidden: int,
        norm_dtype: torch.dtype,
        *,
        device: torch.device | None = None,
        **kwargs,
    ) -> bool:
        return globals()[cls._fits_helper_name](
            runtime, tokens, hidden, norm_dtype, device=device, **kwargs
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
        release_dependents: bool = True,
        fits_kwargs: dict | None = None,
    ):
        owner = type(self).__name__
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
            raise ValueError(
                f"{owner} residual requires BF16 [tokens, 4, hidden]"
            )
        tokens, _, hidden = residual.shape
        if x.shape != (tokens, hidden) or x.dtype != torch.bfloat16:
            raise ValueError(
                f"{owner} branch input requires BF16 [tokens, hidden]"
            )
        if prev_post.shape != (tokens, 4) or prev_post.dtype != torch.float32:
            raise ValueError(
                f"{owner} prev_post requires FP32 [tokens, 4]"
            )
        if prev_comb.shape != (tokens, 4, 4) or prev_comb.dtype != torch.float32:
            raise ValueError(
                f"{owner} prev_comb requires FP32 [tokens, 4, 4]"
            )
        self._validate_weights(weights, hidden)
        if not self.fits(
            runtime,
            tokens,
            hidden,
            weights.norm.dtype,
            device=residual.device,
            **(fits_kwargs or {}),
        ):
            raise ValueError(
                f"{owner} runtime, geometry, or b12x build is not supported"
            )
        self._record_weights(weights)

        self.runtime = runtime
        self.weights = weights
        self.device = residual.device
        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.world_size = int(runtime.world_size)
        self.rank = int(runtime.rank)
        self.norm_eps = float(norm_eps)
        self.has_addend = bool(has_addend)
        self.release_dependents = bool(release_dependents)
        self._runners: dict[tuple[bool, int], object] = {}
        self.handle = next(_FUSED_MHC_AR_HANDLES)
        _FUSED_MHC_AR_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

    def _validate_weights(self, weights: MHCWeights, hidden: int) -> None:
        if weights.norm.shape != (hidden,) or weights.norm.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError(
                f"{type(self).__name__} norm weight requires BF16 or FP32 [hidden]"
            )

    def _record_weights(self, weights: MHCWeights) -> None:
        record_numeric_tensor(weights.norm)

    def _channel(self):
        channel = _resolve_oneshot_channel(self.runtime)
        if channel is None:
            raise RuntimeError(
                f"{type(self).__name__} requires a live single-channel PCIe oneshot channel"
            )
        return channel

    def functional(self, *, session=None):
        return self

    def _check_addend_arg(self, input_addend: torch.Tensor | None) -> None:
        owner = type(self).__name__
        if self.has_addend and input_addend is None:
            raise ValueError(f"{owner} with has_addend=True requires input_addend")
        if not self.has_addend and input_addend is not None:
            raise ValueError(f"{owner} with has_addend=False does not accept input_addend")

    def _check_call_inputs(
        self,
        residual: torch.Tensor,
        input_addend: torch.Tensor | None,
    ) -> tuple[int, int, torch.device]:
        self._check_addend_arg(input_addend)
        if residual.ndim != 3 or residual.shape[1] != 4:
            raise ValueError(
                f"{type(self).__name__} residual requires [tokens, 4, hidden]"
            )
        tokens, _, hidden = residual.shape
        return tokens, hidden, residual.device

    def _on_variant_compiled(self, dev_sel: bool, bias: int, runner) -> None:
        pass

    def _compile_all_variants(self) -> None:
        from b12x.preparation import load_programs

        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            runner = self._compile_variant(dev_sel, bias)
            load_programs(runner)
            self._runners[(dev_sel, bias)] = runner
            self._on_variant_compiled(dev_sel, bias, runner)

    def _finalize(self):
        self._compile_all_variants()

    def _validate_common_launch(
        self,
        channel,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        norm_weight: torch.Tensor,
        *,
        norm_align: int,
    ) -> int:
        owner = type(self).__name__
        if residual.ndim != 3 or residual.shape[1] != 4 or residual.shape[2] != self.hidden:
            raise ValueError(
                f"{owner} residual requires shape [tokens, 4, {self.hidden}], "
                f"got {tuple(residual.shape)}"
            )
        tokens = int(residual.shape[0])
        self._validate_token_count(tokens)
        hidden = self.hidden
        device = self.device
        _check_fused_mhc_operand(
            "x", x, shape=(tokens, hidden), dtypes=(torch.bfloat16,), device=device, align=16, owner=owner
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
            align=norm_align,
            owner=owner,
        )

        payload_bytes = tokens * hidden * 2
        runtime_max = getattr(self.runtime, "max_size", None)
        if runtime_max is not None and payload_bytes > int(runtime_max):
            raise ValueError(
                f"{owner} payload ({payload_bytes} bytes) "
                f"exceeds runtime max_size ({int(runtime_max)} bytes)"
            )
        sentinel_cap = _channel_sentinel_capacity_bytes(channel)
        if sentinel_cap is None:
            raise ValueError(
                f"{owner} requires live Lamport sentinel storage"
            )
        if payload_bytes > sentinel_cap:
            raise ValueError(
                f"{owner} payload ({payload_bytes} bytes) "
                f"exceeds live sentinel shard capacity ({sentinel_cap} bytes)"
            )
        return tokens

    def _resolve_launch(
        self,
        channel,
        residual: torch.Tensor,
        *,
        allow_lazy_compile: bool,
    ):
        from b12x.norm.mhc import oneshot_channel_sentinel_params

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
        runner = self._runners.get(key)
        if runner is None:
            if not allow_lazy_compile:
                raise RuntimeError(
                    f"{type(self).__name__} missing precompiled runner for "
                    f"device_slot_selection={key[0]}, slot_bias={key[1]}; finalize preparation before execution"
                )
            runner = self._compile_variant(key[0], key[1])
            self._runners[key] = runner
        stream = (
            torch.cuda.current_stream(residual.device)
            if residual.device.type == "cuda"
            else None
        )
        return (
            runner,
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            stream,
        )


class PreparedFusedMhcAllReducePostYNorm(_PreparedFusedMhcAllReduceBase):
    """Fused Lamport-sentinel PCIe AllReduce + ``ClusterMhcPostYNorm`` for lagged mHC.

    Replaces a standalone single-channel PCIe ``OneshotAllReduce`` (with optional
    BF16 input addend) followed by ``ClusterMhcPostYNorm`` (with optional bit-exact
    MXFP8 quantization and SM120 PDL dependent launch release) in a single kernel
    launch without writing or reading the intermediate ``[tokens, hidden]`` BF16
    reduced activation in HBM.

    Pre-compiles and loads all Lamport double-buffer phase variants
    ``(device_slot_selection=False, slot_bias=0)`` (pre-capture warmup) and
    ``(device_slot_selection=True, slot_bias in {0, 1})`` (CUDA graph capture)
    during preparation finalization so graph capture performs zero compilation
    and tracks the live channel epoch identically to ``PCIeOneshotAllReduce``.
    """

    _fits_helper_name = "supports_fused_mhc_allreduce"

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
        experts=None,
    ):
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.experts = experts
        super().__init__(
            inputs,
            weights,
            runtime=runtime,
            session=session,
            norm_eps=norm_eps,
            has_addend=has_addend,
            release_dependents=release_dependents,
        )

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

    def _on_variant_compiled(self, dev_sel: bool, bias: int, runner) -> None:
        ordinal, cluster_size, transport = self._finalize_cache_meta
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

    def _finalize(self):
        from b12x.moe.fused_moe import supports_prequant_mxfp8

        if self.experts is not None and not getattr(
            self.experts, "integrated_routing", False
        ):
            self.emit_mxfp8 = bool(
                self.emit_mxfp8
                or supports_prequant_mxfp8(self.experts.plan, self.tokens)
            )
        self.experts = None
        self._finalize_cache_meta = (
            int(self.device.index or 0),
            _allreduce_cluster_size_for_tokens(self.tokens),
            self._transport(),
        )
        self._compile_all_variants()

    def _validate_token_count(self, tokens: int) -> None:
        from b12x.norm import mhc as _split_lagged

        max_tokens = int(getattr(_split_lagged, "CLUSTER_AR_MHC_MAX_TOKENS", 32))
        if tokens <= 0 or tokens > self.tokens or tokens > max_tokens:
            raise ValueError(
                f"PreparedFusedMhcAllReducePostYNorm requires 1 <= tokens <= "
                f"{min(self.tokens, max_tokens)}, got {tokens}"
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
        owner = type(self).__name__
        tokens = self._validate_common_launch(
            channel, x, input_addend, residual, prev_post, prev_comb, norm_weight, norm_align=4
        )
        hidden = self.hidden
        device = self.device
        _check_fused_mhc_operand(
            "pre_mix",
            pre_mix,
            shape=(tokens, 4),
            dtypes=(torch.float32,),
            device=device,
            align=4,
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
            "y",
            y,
            shape=(tokens, hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
        )
        if self.emit_mxfp8:
            if a_values is None or a_scales is None:
                raise ValueError(
                    "PreparedFusedMhcAllReducePostYNorm with emit_mxfp8=True requires a_values and a_scales"
                )
            _check_fused_mhc_operand(
                "a_values",
                a_values,
                shape=(tokens, hidden),
                dtypes=(torch.uint8, torch.float8_e4m3fn),
                device=device,
                align=16,
                owner=owner,
            )
            _check_fused_mhc_operand(
                "a_scales",
                a_scales,
                shape=(tokens, hidden // 32),
                dtypes=(torch.uint8, torch.float8_e8m0fnu),
                device=device,
                align=16,
                owner=owner,
            )
        elif a_values is not None or a_scales is not None:
            raise ValueError(
                "PreparedFusedMhcAllReducePostYNorm with emit_mxfp8=False does not accept a_values or a_scales"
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
    ) -> None:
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
            runner,
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            stream,
        ) = self._resolve_launch(channel, residual, allow_lazy_compile=True)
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
    ):
        tokens, hidden, device = self._check_call_inputs(residual, input_addend)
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
        )
        return out, y, a_values, a_scales


def link_fused_mhc_layers(layers) -> None:
    """Defer FFN AllReduce into the following layer's fused AllReduce+mHC when both fit."""
    for prev_layer, next_layer in zip(layers, layers[1:]):
        if (
            getattr(prev_layer, "split_mhc", False)
            and prev_layer.post is None
            and getattr(next_layer, "split_mhc", False)
            and next_layer.carry
            and next_layer.engram is None
            and getattr(next_layer, "attn_fused_mhc", None) is not None
            and getattr(prev_layer, "fused_mhc_runtime", None)
            is next_layer.attn_fused_mhc.runtime
        ):
            prev_layer.defer_mlp_reduce = True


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
    ignore_token_bounds: bool = False,
) -> bool:
    """Return True when two-kernel PDL fused Lamport AllReduce + non-lagged mHC fits."""
    if sinkhorn_iters is not None and (type(sinkhorn_iters) is not int or sinkhorn_iters < 1):
        return False
    if int(hidden) <= 0 or int(hidden) % 32 != 0:
        return False
    api = _resolve_nonlagged_mhc_public_api()
    if api is None:
        return False
    kernel_max_tokens, _, _, _, supports_fn = api
    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return False
    world_size = getattr(runtime, "world_size", getattr(channel, "world_size", 0))
    if not isinstance(world_size, int) or world_size < 2:
        return False
    if ignore_token_bounds:
        min_tokens = 1
        max_tokens = kernel_max_tokens
    else:
        bounds = nonlagged_mhc_allreduce_token_bounds(world_size)
        if bounds is None:
            return False
        min_tokens, policy_max_tokens = bounds
        max_tokens = min(kernel_max_tokens, policy_max_tokens)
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


class PreparedFusedNonLaggedMhcAllReduce(_PreparedFusedMhcAllReduceBase):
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

    _fits_helper_name = "fused_nonlagged_mhc_allreduce_fits"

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
        ignore_token_bounds: bool = False,
    ):
        api = _resolve_nonlagged_mhc_public_api()
        if api is None:
            raise ValueError(
                "PreparedFusedNonLaggedMhcAllReduce runtime, geometry, or b12x build is not supported"
            )
        _, partial_cols, _, partials_shape_fn, _ = api

        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        if type(sinkhorn_iters) is not int or sinkhorn_iters < 1:
            raise ValueError(
                f"PreparedFusedNonLaggedMhcAllReduce requires positive integer sinkhorn_iters, got {sinkhorn_iters!r}"
            )
        self.sinkhorn_iters = sinkhorn_iters
        self.partial_cols = int(partial_cols)
        super().__init__(
            inputs,
            weights,
            runtime=runtime,
            session=session,
            norm_eps=norm_eps,
            has_addend=has_addend,
            release_dependents=release_dependents,
            fits_kwargs={
                "sinkhorn_iters": sinkhorn_iters,
                "ignore_token_bounds": ignore_token_bounds,
            },
        )
        if self.device.type == "cuda":
            sm_count = int(
                torch.cuda.get_device_properties(self.device).multi_processor_count
            )
            _, partial_cols_cuda, splits = partials_shape_fn(
                self.tokens, self.hidden, sm_count
            )
            self.partial_cols = int(partial_cols_cuda)
            self.splits = int(splits)
        else:
            self.splits = self.hidden // 32

    def _validate_weights(self, weights: MHCWeights, hidden: int) -> None:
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
            raise ValueError(
                "PreparedFusedNonLaggedMhcAllReduce weights must match mHC contract"
            )

    def _record_weights(self, weights: MHCWeights) -> None:
        for tensor in (weights.fn, weights.scale, weights.base, weights.norm):
            record_numeric_tensor(tensor)

    def _runner_cache_key(self, device_slot_selection: bool, slot_bias: int) -> tuple:
        ordinal = int(self.device.index or 0)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        return (
            self.device.type,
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
            self.has_addend,
            bool(device_slot_selection),
            bias,
            self.release_dependents,
        )

    def _compile_all_variants(self) -> None:
        from b12x.preparation import load_programs

        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            key = self._runner_cache_key(dev_sel, bias)
            runner = _NONLAGGED_MHC_RUNNERS.get(key)
            if runner is None:
                runner = self._compile_variant(dev_sel, bias)
                load_programs(runner)
                _NONLAGGED_MHC_RUNNERS[key] = runner
            self._runners[(dev_sel, bias)] = runner

    def _compile_variant(self, device_slot_selection: bool, slot_bias: int):
        api = _resolve_nonlagged_mhc_public_api()
        if api is None:
            raise ValueError(
                "PreparedFusedNonLaggedMhcAllReduce runtime, geometry, or b12x build is not supported"
            )
        _, _, compile_nonlagged_allreduce_mhc, _, _ = api

        ordinal = int(self.device.index or 0)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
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
        )

    def _validate_token_count(self, tokens: int) -> None:
        if tokens != self.tokens:
            raise ValueError(
                f"PreparedFusedNonLaggedMhcAllReduce requires tokens == {self.tokens}, got {tokens}"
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
        self._validate_common_launch(
            channel,
            x,
            input_addend,
            residual,
            prev_post,
            prev_comb,
            norm_weight,
            norm_align=2 if self.weights.norm.dtype == torch.bfloat16 else 4,
        )
        device = self.device
        tokens = self.tokens
        _check_fused_mhc_operand(
            "fn",
            fn,
            shape=(24, 4 * self.hidden),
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
            shape=(tokens, 4, self.hidden),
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
            shape=(tokens, self.hidden),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
            owner=owner,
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
            runner,
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            stream,
        ) = self._resolve_launch(channel, residual, allow_lazy_compile=False)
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
        tokens, hidden, device = self._check_call_inputs(residual, input_addend)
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
        elif getattr(prev_layer, "mlp_reduce", object()) is None and not getattr(prev_layer, "pipelined", False):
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
