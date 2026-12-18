# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Selective dense MXFP8 epilogue helpers (SwiGLU+quant, K=64 packing, residual, Q-RoPE).

Uses the public ``b12x.gemm.blockscaled``, ``b12x.gemm.wo_projection``, and
``b12x.quantization.mxfp8`` epilogue contracts. Each fusion is gated to the
row-count regimes where it improves latency on SM120/SM121 while preserving
bit-exact BF16 output parity.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import replace

import torch
from b12x import gemm
from b12x.gemm import blockscaled, wo_projection
from b12x.preparation import PreparedCall, get_num_sm
from b12x.preparation.types import plan_from_handle
from b12x.quantization import mxfp8

try:
    from b12x.quantization import nvfp4
except ImportError:
    nvfp4 = None
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena, prime_owners, scratch_storage
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.rotary import _rotate_grouped

# Measured SM120 row-count cutoffs for DenseGemmKernel tail-64 Q-RoPE.
# Beyond these thresholds the epilogue proxy-fence and shared-memory read-modify-write
# cost more than a standalone Triton grouped rotary kernel.
# 1280 covers TP3 PREFILL=7680 row-sharded attention shards (st = 7680 / (2 * 3) = 1280).
DENSE_ROPE_MAX_ROWS_QB = 1280
DENSE_ROPE_MAX_ROWS_INDEX_Q = 128

# In auto activation mode, M <= 28 uses MXFP8 A16 TC-GEMV without quantizing activations.
# From M >= 29, dense MXFP8 execution quantizes activations and benefits from fused SwiGLU+quant.
SWIGLU_QUANT_MIN_AUTO_ROWS = 29


def uses_quantized_dense_activation(
    rows: int,
    *,
    activation_mode: str,
    session,
    device: torch.device | str | None = None,
    min_auto_rows: int = SWIGLU_QUANT_MIN_AUTO_ROWS,
) -> bool:
    """Return True when SM120/SM121 dense MXFP8 execution quantizes activations for ``rows``."""
    if activation_mode == "a16":
        return False
    if device is not None and sm103_projection.is_sm103(device):
        return False
    if activation_mode == "quantized":
        return True
    if activation_mode == "auto":
        if bool(getattr(session, "native_dense_activations", False)):
            return True
        return int(rows) >= min_auto_rows
    return False

# In auto activation mode, M <= 80 admits SM120 NVFP4 A16 TC-GEMV candidates.
# Beyond 80 rows, ungated relu2 NVFP4 wins across M >= 81 (1.06x-1.40x vs eager
# relu2 + QuantizedProjection), while gated silu_and_mul / swigluoai NVFP4
# regresses at M = 81..192 on dense FFN shapes (0.95x-1.00x) and crosses over to
# consistent wins at M >= 256 (1.03x-1.09x vs hyperconnection.run_swiglu +
# QuantizedProjection). Explicit quantized / native_dense_activations mode enables
# fusion for all M >= 1.
NVFP4_FUSED_ACT_MIN_AUTO_ROWS = 81
NVFP4_FUSED_GATED_MIN_AUTO_ROWS = 256

FUSED_SWIGLU_DOWN_COMPONENT = blockscaled.SWIGLU_DOWN_COMPONENT
FusedSwiGLUDownQuery = blockscaled.SwiGLUDownQuery
_FusedSwiGLUDownState = blockscaled.SwiGLUDownState

# Keyed by (plan_handle, head_dim, rope_dim, rope_split, rope_inverse).
_DENSE_ROPE_RUNNERS: dict[
    tuple[int, int, int, bool, bool], blockscaled.DenseRopeRunner
] = {}


def supports_swiglu_quantize_rows() -> bool:
    """True when b12x exposes the fused SwiGLU -> BF16 round -> MXFP8 row quantizer."""
    return bool(getattr(blockscaled, "SUPPORTS_SWIGLU_QUANTIZE_ROWS", False))


def supports_swiglu_quant_mtail_127() -> bool:
    """True when b12x MXFP8 row and SwiGLU quantizers fill M-tail and K-tail scale_mma with UE8M0 127."""
    return bool(getattr(blockscaled, "SUPPORTS_SWIGLU_QUANT_MTAIL_127", False))


def supports_k_alignment_64() -> bool:
    """True when b12x supports K-alignment 64 for MXFP8 weights and dense rows."""
    return bool(getattr(blockscaled, "SUPPORTS_K_ALIGNMENT_64", False))


def supports_dense_residual_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports an opt-in BF16 residual addend."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_RESIDUAL_EPILOGUE", False))


def supports_dense_rope_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports opt-in tail-64 Q-RoPE."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_ROPE_EPILOGUE", False))


def supports_wo_quantize_c_multirow() -> bool:
    """True when b12x wo_projection generalizes fused wo_a quantize_c beyond M <= 8."""
    return bool(getattr(wo_projection, "SUPPORTS_QUANTIZE_C_MULTIROW", False))


def should_fuse_dense_rope(rows: int, *, head_dim: int, rope_dim: int = 64) -> bool:
    """Gate DenseGemmKernel tail-64 Q-RoPE strictly to measured winning regimes."""
    if type(rows) is not int or rows <= 0 or int(rope_dim) != 64:
        return False
    if int(head_dim) == 512:
        return rows <= DENSE_ROPE_MAX_ROWS_QB
    if int(head_dim) == 128:
        return rows <= DENSE_ROPE_MAX_ROWS_INDEX_Q
    return False


def should_pack_unpadded_k64(in_features: int, device) -> bool:
    """True when a 64-aligned non-128-aligned MXFP8 weight should pack with k_alignment=64."""
    return (
        in_features > 0
        and in_features % 64 == 0
        and in_features % 128 != 0
        and supports_k_alignment_64()
        and supports_swiglu_quantize_rows()
        and not sm103_projection.is_sm103(device)
    )


def dense_rows_storage_shapes_aligned(
    rows: int, columns: int, *, k_alignment: int = 128
) -> tuple[tuple[int, ...], ...]:
    """Return MXFP8 dense-row physical base shapes for 64- or 128-aligned K."""
    if k_alignment == 128:
        return mxfp8.dense_rows_storage_shapes(rows, columns)
    return mxfp8.dense_rows_storage_shapes(rows, columns, k_alignment=k_alignment)


def _scale_mma_physical_base(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return contiguous uint8 physical storage backing a canonical 6D MMA scale view."""
    if scale_mma.device.type == "cuda":
        return mxfp8.dense_scale_storage(scale_mma)
    row_tiles, k_tiles = int(scale_mma.shape[2]), int(scale_mma.shape[4])
    physical_shape = (1, row_tiles, k_tiles, 32, 4, 4)
    physical_stride = (row_tiles * k_tiles * 512, k_tiles * 512, 512, 16, 4, 1)
    return scale_mma.view(torch.uint8).as_strided(physical_shape, physical_stride)


def _scale_mma_view_from_physical(scale_mma_base: torch.Tensor) -> torch.Tensor:
    """Build the canonical 6D UE8M0 MMA view over physical [1, row_tiles, k_tiles, 32, 4, 4] storage."""
    return scale_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)


def _evict_dense_rope_runner(
    key: tuple[int, int, int, bool, bool], expected_entry: object
) -> None:
    if _DENSE_ROPE_RUNNERS.get(key) is expected_entry:
        _DENSE_ROPE_RUNNERS.pop(key, None)


def _resolve_dense_rope_runner(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
    rope_inverse: bool = False,
) -> blockscaled.DenseRopeRunner | None:
    key = (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    )
    entry = _DENSE_ROPE_RUNNERS.get(key)
    try:
        plan = plan_from_handle(plan_handle)
    except (KeyError, ValueError, RuntimeError):
        plan = None
    if plan is not None:
        current_lowering = blockscaled.dense_rope_lowering(plan)
        if current_lowering is None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
            return None
        if entry is None or entry.lowering != current_lowering:
            if register_dense_gemm_rope(
                plan,
                head_dim=head_dim,
                rope_dim=rope_dim,
                rope_split=rope_split,
                rope_inverse=rope_inverse,
            ):
                entry = _DENSE_ROPE_RUNNERS.get(key)
            else:
                _DENSE_ROPE_RUNNERS.pop(key, None)
                return None
    return entry


def register_dense_gemm_rope(
    plan,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    """Precompile a fused tail-64 Q-RoPE DenseGemm runner when ``plan`` is in a winning regime."""
    head_dim, rope_dim = int(head_dim), int(rope_dim)
    handle = getattr(plan, "handle", None)
    key = (
        None
        if handle is None
        else (int(handle), head_dim, rope_dim, bool(rope_split), bool(rope_inverse))
    )
    if not supports_dense_rope_epilogue():
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    lowering = blockscaled.dense_rope_lowering(plan)
    if (
        lowering is None
        or tuple(getattr(lowering, "mma_tiler_mn", ()) or ()) == (128, 256)
        or not should_fuse_dense_rope(int(lowering.m), head_dim=head_dim, rope_dim=rope_dim)
    ):
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    assert key is not None
    existing = _DENSE_ROPE_RUNNERS.get(key)
    if existing is not None and existing.lowering == lowering:
        return True
    rope_runner = blockscaled.prepare_dense_rope(
        plan,
        head_dim=head_dim,
        rope_dim=rope_dim,
        rope_split=rope_split,
        rope_inverse=rope_inverse,
    )
    if rope_runner is None:
        _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    _DENSE_ROPE_RUNNERS[key] = rope_runner
    try:
        weakref.finalize(plan, _evict_dense_rope_runner, key, rope_runner)
    except TypeError:
        pass
    return True


def has_dense_gemm_rope(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    return (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    ) in _DENSE_ROPE_RUNNERS


def run_encoded_dense_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
) -> bool:
    """Launch precompiled DenseGemm with fused Q-RoPE over preencoded MXFP8 bases."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    return blockscaled.run_encoded_dense_rope(
        rope_runner,
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        angles,
        stream=stream,
    )


def run_quantized_dense_rope(
    source: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
) -> bool:
    """Quantize BF16 rows using the prepared blockscaled quantizer and launch fused Q-RoPE DenseGemm."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    plan = plan_from_handle(plan_handle)
    return blockscaled.run_quantized_dense_rope(
        rope_runner,
        plan,
        source,
        weight_values,
        weight_scales,
        output,
        workspace,
        angles,
        stream=stream,
    )


@torch.library.custom_op(
    "flare::mxfp8_encoded_projection_rope",
    mutates_args=("output", "workspace"),
)
def _mxfp8_encoded_projection_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
) -> None:
    stream = (
        torch.cuda.current_stream(values_base.device)
        if values_base.device.type == "cuda"
        else None
    )
    if run_encoded_dense_rope(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        angles,
        head_dim,
        rope_dim,
        rope_split=rope_split,
        stream=stream,
    ):
        return
    from b12x import gemm

    gemm.mxfp8_mm_bases(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        workspace,
        plan=plan_from_handle(plan_handle),
    )
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view,
        angles,
        view.stride(0),
        view.stride(1),
        head_dim - rope_dim,
        heads,
        1,
        rope_split,
        per_cta,
        num_warps=1,
    )


@_mxfp8_encoded_projection_rope.register_fake
def _fake_mxfp8_encoded_projection_rope(
    values_base,
    mma_base,
    weight_values,
    weight_mma_base,
    output,
    workspace,
    plan_handle,
    angles,
    head_dim,
    rope_dim,
    rope_split,
):
    pass


def run_encoded_projection_rope(
    projection,
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    angles: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    weight=None,
) -> torch.Tensor:
    """Run a functional preencoded MXFP8 projection with fused Q-RoPE when registered."""
    shape, stride, dtype = projection.output_layout
    output = torch.empty_strided(shape, stride, dtype=dtype, device=values_base.device)
    workspace = torch.empty(
        projection.workspace_nbytes, dtype=torch.uint8, device=values_base.device
    )
    if weight is None:
        w_values, w_scales = projection.parts[0], projection.parts[1]
    else:
        from hyperflare_recipes.components.linear import mxfp8_scale_mma_storage

        packed = weight.weight
        w_values = packed.values
        w_scales = mxfp8_scale_mma_storage(packed.scale_mma)
        if not w_scales.is_contiguous():
            raise ValueError("dense MXFP8 MMA scales must be contiguous in F8_128x4 layout")
    _mxfp8_encoded_projection_rope(
        values_base,
        mma_base,
        w_values,
        w_scales,
        output,
        workspace,
        projection.plan.handle,
        angles,
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
    )
    return output


def _can_fuse_residual(residual: torch.Tensor, output: torch.Tensor) -> bool:
    return (
        residual.is_contiguous()
        and residual.dtype == output.dtype
        and residual.shape == output.shape
        and residual.device == output.device
    )


def _device_sm_count(device: torch.device, session=None) -> int:
    if device.type == "cuda":
        return int(get_num_sm(device))
    identity = getattr(session, "device_identity", None)
    if identity is not None and getattr(identity, "sm_count", None) is not None:
        return int(identity.sm_count)
    return 170


def supports_fused_swiglu_down(
    intermediate: torch.Tensor,
    down_weight,
    output: torch.Tensor,
    *,
    activation_mode: str,
    down_bias,
    session,
) -> bool:
    """True when PreparedMLP should fuse SwiGLU + MXFP8 quantization with its MXFP8 down projection."""
    if not supports_swiglu_quantize_rows():
        return False
    if down_bias is not None or not isinstance(
        down_weight, blockscaled.MXFP8LinearWeight
    ):
        return False
    if sm103_projection.is_sm103(intermediate.device):
        return False
    if (
        intermediate.ndim != 2
        or output.ndim != 2
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    rows, width = int(intermediate.shape[0]), int(intermediate.shape[1])
    out_features = int(output.shape[1])
    padded_k = int(down_weight.padded_in_features)
    if (
        rows <= 0
        or width != int(down_weight.in_features)
        or out_features != int(down_weight.out_features)
        or padded_k < width
        or padded_k % 64 != 0
        or out_features % 8 != 0
    ):
        return False
    if padded_k % 128 != 0 and not supports_k_alignment_64():
        return False
    if not uses_quantized_dense_activation(
        rows,
        activation_mode=activation_mode,
        session=session,
        device=intermediate.device,
    ):
        return False
    return blockscaled.supports_swiglu_down_policy(
        rows,
        out_features,
        padded_k,
        sm_count=_device_sm_count(intermediate.device, session),
    )


def is_fused_swiglu_down_plan(plan_handle: int) -> bool:
    try:
        return plan_from_handle(plan_handle).component_id == FUSED_SWIGLU_DOWN_COMPONENT
    except (KeyError, ValueError, RuntimeError):
        return False


def run_fused_swiglu_down(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    *,
    residual: torch.Tensor | None = None,
    stream=None,
    streamk_workspace: torch.Tensor | None = None,
) -> None:
    """Execute a prepared fused SwiGLU+quant -> MXFP8 DenseGemm (+ optional residual)."""
    extra_kwargs = (
        {"streamk_workspace": streamk_workspace}
        if streamk_workspace is not None
        else {}
    )
    blockscaled.run_swiglu_down(
        plan_from_handle(plan_handle),
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        residual=residual,
        stream=stream,
        **extra_kwargs,
    )


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
    )


@_swiglu_mxfp8_down_op.register_fake
def _fake_swiglu_mxfp8_down_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_sk",
    mutates_args=("values", "scale_rows", "scale_mma", "streamk_workspace", "output"),
)
def _swiglu_mxfp8_down_sk_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    streamk_workspace: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        streamk_workspace=streamk_workspace,
    )


@_swiglu_mxfp8_down_sk_op.register_fake
def _fake_swiglu_mxfp8_down_sk_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    streamk_workspace,
    weight_values,
    weight_mma_base,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_residual",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_residual_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    residual: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        residual=residual,
    )


@_swiglu_mxfp8_down_residual_op.register_fake
def _fake_swiglu_mxfp8_down_residual_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    residual,
    output,
    plan_handle,
):
    pass


def allocate_mxfp8_activation_bases(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
    *,
    fill_mtail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous MXFP8 activation bases; fill padded MMA scale rows with UE8M0 1.0 when needed."""
    (val_shape, val_dtype), (row_shape, row_dtype), (mma_shape, mma_dtype) = (
        encoded_layout
    )
    values = torch.empty(val_shape, dtype=val_dtype, device=device)
    scale_rows = torch.empty(row_shape, dtype=row_dtype, device=device)
    if rows % 128 == 0 or not fill_mtail:
        scale_mma = torch.empty(mma_shape, dtype=mma_dtype, device=device)
    else:
        scale_mma = torch.full(mma_shape, 127, dtype=mma_dtype, device=device)
    return values, scale_rows, scale_mma


def _mxfp8_activation_bases_nbytes(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> int:
    """Return the 256-byte-aligned byte capacity needed for the three MXFP8 activation bases."""
    return sum(
        (math.prod(shape) * dtype.itemsize + 255) // 256 * 256
        for shape, dtype in encoded_layout
    )


def mxfp8_bases_from_byte_buffer(
    storage: torch.Tensor,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    *,
    fill_mtail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice 256-byte-aligned MXFP8 activation bases from a contiguous uint8 byte buffer."""
    views = []
    offset = 0
    for shape, dtype in encoded_layout:
        size = math.prod(shape) * dtype.itemsize
        views.append(storage.narrow(0, offset, size).view(dtype).reshape(shape))
        offset += (size + 255) // 256 * 256
    values, scale_rows, scale_mma = views
    if rows % 128 != 0 and fill_mtail and storage.device.type != "meta":
        scale_mma.fill_(127)
    return values, scale_rows, scale_mma


def _mxfp8_bases_from_workspace(
    workspace,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
    *,
    fill_mtail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice declaration or bound MXFP8 activation bases from preparation workspace when available."""
    if isinstance(workspace, ScratchArena):
        values, scale_rows, scale_mma = workspace.views(*encoded_layout)
        if rows % 128 != 0 and fill_mtail and device.type != "meta":
            scale_mma.fill_(127)
        return values, scale_rows, scale_mma
    if (
        isinstance(workspace, torch.Tensor)
        and workspace.dtype == torch.uint8
        and workspace.ndim == 1
        and workspace.is_contiguous()
        and workspace.device == device
        and workspace.nbytes >= _mxfp8_activation_bases_nbytes(encoded_layout)
    ):
        return mxfp8_bases_from_byte_buffer(
            workspace, encoded_layout, rows, fill_mtail=fill_mtail
        )
    return allocate_mxfp8_activation_bases(
        encoded_layout, rows, device, fill_mtail=fill_mtail
    )


def _align_streamk_nbytes(nbytes: int) -> int:
    """Round Stream-K workspace byte requirement up to a 4-byte float32 boundary."""
    raw = int(nbytes)
    return 0 if raw <= 0 else ((raw + 3) // 4) * 4


def _carve_sk_workspace(
    ref_ws,
    bases_nbytes: int,
    sk_bytes: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Slice or allocate a 4-byte-aligned float32 Stream-K workspace disjoint from bases."""
    aligned_sk = _align_streamk_nbytes(sk_bytes)
    if aligned_sk <= 0:
        return None
    if bases_nbytes < 0 or bases_nbytes % 4 != 0:
        raise ValueError(
            f"Stream-K workspace offset must be a non-negative multiple of 4, got {bases_nbytes}"
        )
    if isinstance(ref_ws, ScratchArena):
        _, sk_u8 = ref_ws.views(
            ((bases_nbytes,), torch.uint8), ((aligned_sk,), torch.uint8)
        )
        return sk_u8.view(torch.float32)
    if isinstance(ref_ws, torch.Tensor):
        if (
            ref_ws.dtype != torch.uint8
            or ref_ws.ndim != 1
            or not ref_ws.is_contiguous()
            or ref_ws.device != device
        ):
            raise ValueError(
                "fused SwiGLU down tensor workspace must be a contiguous 1D uint8 tensor on the target device"
            )
        if ref_ws.nbytes < bases_nbytes + aligned_sk:
            raise ValueError(
                f"fused SwiGLU down workspace ({ref_ws.nbytes} B) is smaller than "
                f"bases ({bases_nbytes} B) + Stream-K scratch ({aligned_sk} B)"
            )
        return ref_ws.narrow(0, bases_nbytes, aligned_sk).view(torch.float32)
    if ref_ws is None:
        return torch.empty(aligned_sk // 4, dtype=torch.float32, device=device)
    raise TypeError(
        f"unsupported fused SwiGLU down workspace type: {type(ref_ws).__name__}"
    )


class PreparedFusedSwiGLUDown:
    """Fused SwiGLU -> BF16 round -> MXFP8 quantization -> DenseGemm down projection.

    Replaces separate hyperconnection.run_swiglu + activation quantization + down
    projection when the down weight is MXFP8 and the row count is in the quantized
    regime. Supports unpadded K%64==0 weights (k_alignment=64) and an optional
    BF16 residual addend fused into the non-Stream-K GEMM epilogue. When b12x
    autotuning selects a Stream-K (``uses_128x256``) candidate, residual addends
    are applied via an explicit post-GEMM BF16 ``output + residual`` add
    (introducing a BF16 round-trip instead of FP32 epilogue accumulation);
    autotune benchmarks include the residual path so Stream-K only wins when
    the combined GEMM + unfused residual add beats the fused residual kernel.
    """

    is_fused_swiglu_down = True
    streamk_nbytes: int = 0

    def __init__(
        self,
        gate_up: torch.Tensor,
        weight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        limit: float = float("inf"),
        round_silu: bool = True,
        clamp_after_silu: bool = False,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
    ) -> None:
        self.weight = weight
        self.output = output
        self.bias = None
        self.workspace = workspace
        self.preparation_arena = (
            workspace if isinstance(workspace, ScratchArena) else None
        )
        self.quantizer_plan = None
        self.encoded = None
        self.rows = int(gate_up.shape[0])
        self.width = int(gate_up.shape[1]) // 2
        self.padded_k = int(weight.padded_in_features)
        self.out_features = int(weight.out_features)
        self.k_alignment = 64 if self.padded_k % 128 != 0 else 128
        self.supports_residual = supports_dense_residual_epilogue()
        packed = weight.weight
        self.parts = (packed.values, _scale_mma_physical_base(packed.scale_mma), None)
        for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
            if tensor is not None:
                record_numeric_tensor(tensor)

        # Discard the row-scale shape: downstream DenseGemm consumes scale_mma
        # exclusively and write_scale_rows=False (flashinfer#342) leaves the
        # scale_rows slot untouched, so a minimal (1, 1) placeholder suffices.
        val_shape, _unused_row_shape, mma_shape = dense_rows_storage_shapes_aligned(
            self.rows, self.padded_k, k_alignment=self.k_alignment
        )
        self.encoded_layout = (
            (val_shape, torch.float8_e4m3fn),
            ((1, 1), torch.uint8),  # Intentional placeholder for write_scale_rows=False.
            (mma_shape, torch.uint8),
        )
        device = gate_up.device
        sm_count_decl = _device_sm_count(device, session)
        bases_nbytes = _mxfp8_activation_bases_nbytes(self.encoded_layout)
        self._bases_nbytes = bases_nbytes
        self.streamk_nbytes = 0
        self.streamk_workspace = None
        self.encoded_bases = _mxfp8_bases_from_workspace(
            workspace,
            self.encoded_layout,
            self.rows,
            device,
            fill_mtail=not supports_swiglu_quant_mtail_127(),
        )
        limit_finite = limit != float("inf")
        query = FusedSwiGLUDownQuery(
            rows=self.rows,
            width=self.width,
            padded_k=self.padded_k,
            out_features=self.out_features,
            limit_finite=limit_finite,
            limit=float(limit) if limit_finite else 0.0,
            round_silu=bool(round_silu),
            clamp_after_silu=bool(clamp_after_silu),
            swiglu_alpha=float(swiglu_alpha),
            swiglu_beta=float(swiglu_beta),
            residual_capable=self.supports_residual,
            write_scale_rows=False,
        )
        self._query = query
        self._sm_count = sm_count_decl
        self.plan = blockscaled.plan_swiglu_down(
            query, device=device, scratch_bytes=bases_nbytes
        )
        encoded_layout = self.encoded_layout
        rows = self.rows
        self._decl_refs: list[object] = [gate_up, output, workspace, self.parts]
        decl_refs = self._decl_refs

        def _prepare_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace,
                encoded_layout,
                rows,
                device,
                fill_mtail=not supports_swiglu_quant_mtail_127(),
            )
            sk_ws = _carve_sk_workspace(
                ref_workspace, bases_nbytes, self.streamk_bytes_for_state(state), device
            )
            sk_kw = {"streamk_workspace": sk_ws} if sk_ws is not None else {}
            return PreparedCall(
                run=lambda: state.run(
                    ref_gate_up,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    ref_output,
                    **sk_kw,
                ),
                owners=prime_owners(
                    ref_workspace,
                    ref_gate_up,
                    ref_output,
                    *active_bases,
                    *((sk_ws,) if sk_ws is not None else ()),
                    ref_parts[0],
                    ref_parts[1],
                ),
            )

        def _benchmark_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            bench_residual = self.supports_residual and ref_output.is_contiguous()

            def make_inputs():
                trial_gate_up = torch.empty_like(ref_gate_up)
                trial_output = torch.empty_like(ref_output)
                trial_residual = torch.empty_like(ref_output) if bench_residual else None
                return trial_gate_up, trial_output, trial_residual

            trial_gate_up, trial_output, trial_residual = benchmark_resource(
                session, ("fused_swiglu_down", name), make_inputs
            )
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace,
                encoded_layout,
                rows,
                device,
                fill_mtail=not supports_swiglu_quant_mtail_127(),
            )
            sk_ws = _carve_sk_workspace(
                ref_workspace, bases_nbytes, self.streamk_bytes_for_state(state), device
            )
            run_kw = {}
            if sk_ws is not None:
                run_kw["streamk_workspace"] = sk_ws
            if trial_residual is not None:
                # Benchmark residual-capable plans with a residual addend so autotune compares
                # non-Stream-K fused FP32 residual against Stream-K + unfused BF16 output.add_.
                run_kw["residual"] = trial_residual

            def produce():
                trial_gate_up.fill_(0.25)
                if trial_residual is not None:
                    trial_residual.fill_(0.25)
            return PreparedCall(
                run=lambda: state.run(
                    trial_gate_up,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    trial_output,
                    **run_kw,
                ),
                produce=produce,
                output=trial_output,
                owners=(
                    trial_gate_up,
                    trial_output,
                    *((trial_residual,) if trial_residual is not None else ()),
                    *prime_owners(
                        ref_workspace,
                        *active_bases,
                        *((sk_ws,) if sk_ws is not None else ()),
                        ref_parts[0],
                        ref_parts[1],
                    ),
                ),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )
        self.output_layout = None

        def _finalize_preparation() -> None:
            decl_refs[:] = [None, None, None, None]
            _, self.streamk_nbytes = self.scratch_layout()
            if self.output is None:
                self.encoded_bases = None
                self.streamk_workspace = None
                self.workspace = None
                self.preparation_arena = None
            elif isinstance(self.workspace, ScratchArena):
                self.encoded_bases = _mxfp8_bases_from_workspace(
                    self.workspace,
                    self.encoded_layout,
                    self.rows,
                    device,
                    fill_mtail=not supports_swiglu_quant_mtail_127(),
                )
                self.streamk_workspace = _carve_sk_workspace(
                    self.workspace, bases_nbytes, self.streamk_nbytes, device
                )
            elif self.streamk_nbytes > 0:
                self.streamk_workspace = _carve_sk_workspace(
                    self.workspace, bases_nbytes, self.streamk_nbytes, device
                )

        register_finalizer(
            session, _finalize_preparation, workspace=self.preparation_arena
        )

    def streamk_bytes_for_state(self, state) -> int:
        """Return 4-byte-aligned Stream-K scratch bytes required by ``state`` (0 when inactive)."""
        if state is None or not getattr(state, "uses_128x256", False):
            return 0
        streamk_bytes_fn = getattr(blockscaled, "swiglu_down_streamk_bytes", None)
        if streamk_bytes_fn is None:
            raise RuntimeError(
                "Stream-K SwiGLU-down state (uses_128x256=True) requires "
                "b12x.gemm.blockscaled.swiglu_down_streamk_bytes (flashinfer#342)"
            )
        return _align_streamk_nbytes(
            streamk_bytes_fn(
                self._query.rows,
                self._query.out_features,
                self._query.padded_k,
                self._sm_count,
                "cutedsl_128x256_k64",
            )
        )

    def scratch_layout(self) -> tuple[int, int]:
        """Return ``(bases_nbytes, aligned_streamk_nbytes)`` for this prepared projection."""
        bases_nbytes = int(self._bases_nbytes)
        prepared_state = getattr(getattr(self.plan, "_prepared", None), "state", None)
        if prepared_state is not None:
            return bases_nbytes, self.streamk_bytes_for_state(prepared_state)
        total_req = int(self.plan.memory_requirements().scratch_nbytes)
        return bases_nbytes, _align_streamk_nbytes(max(total_req - bases_nbytes, 0))

    @classmethod
    def scratch_layout_of(cls, projection) -> tuple[int, int]:
        """Return ``(bases_nbytes, aligned_streamk_nbytes)`` for a prepared fused SwiGLU-down projection."""
        if isinstance(projection, cls):
            return projection.scratch_layout()
        bases_nbytes = int(getattr(projection, "_bases_nbytes", 0))
        if bases_nbytes <= 0:
            bases_nbytes = _mxfp8_activation_bases_nbytes(projection.encoded_layout)
        sk_nbytes = int(getattr(projection, "streamk_nbytes", 0))
        if sk_nbytes <= 0:
            total_req = int(projection.plan.memory_requirements().scratch_nbytes)
            sk_nbytes = max(total_req - bases_nbytes, 0)
        return bases_nbytes, _align_streamk_nbytes(sk_nbytes)

    def functional(self, *, session):
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self.encoded_bases = None
            self.streamk_workspace = None
            self.workspace = None
            register_finalizer(
                session, self._finalize_functional, workspace=self.preparation_arena
            )
        return self

    def _finalize_functional(self) -> None:
        self._decl_refs[:] = [None, None, None, None]
        self.encoded_bases = None
        self.streamk_workspace = None
        self.workspace = None
        self.preparation_arena = None

    def __call__(
        self, gate_up: torch.Tensor, *, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(
                shape, stride, dtype=dtype, device=gate_up.device
            )
            values, scale_rows, scale_mma = allocate_mxfp8_activation_bases(
                self.encoded_layout,
                int(gate_up.shape[0]),
                gate_up.device,
                fill_mtail=not supports_swiglu_quant_mtail_127(),
            )
            aligned_sk = _align_streamk_nbytes(self.streamk_nbytes)
            sk_ws = (
                torch.empty(
                    aligned_sk // 4,
                    dtype=torch.float32,
                    device=gate_up.device,
                )
                if aligned_sk > 0
                else None
            )
        else:
            values, scale_rows, scale_mma = self.encoded_bases
            sk_ws = self.streamk_workspace
        # Fused FP32-accumulated residual epilogue is only supported on the non-Stream-K kernel;
        # when Stream-K is active (sk_ws is not None), run the Stream-K op and apply an explicit
        # BF16 ``output + residual`` add (with a BF16 round-trip between GEMM output and add).
        if (
            residual is not None
            and self.supports_residual
            and _can_fuse_residual(residual, output)
            and sk_ws is None
        ):
            _swiglu_mxfp8_down_residual_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                residual,
                output,
                self.plan.handle,
            )
            return output
        if sk_ws is not None:
            _swiglu_mxfp8_down_sk_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                sk_ws,
                self.parts[0],
                self.parts[1],
                output,
                self.plan.handle,
            )
        else:
            _swiglu_mxfp8_down_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                output,
                self.plan.handle,
            )
        if residual is not None:
            return output + residual
        return output


def supports_fused_act_nvfp4_down(
    intermediate: torch.Tensor,
    down_weight,
    output: torch.Tensor,
    *,
    activation: str,
    activation_mode: str,
    down_bias,
    activation_scale: torch.Tensor | None = None,
    session=None,
    round_silu: bool = True,
    clamp_after_silu: bool = False,
) -> bool:
    """True when an MLP should fuse activation + NVFP4 quantization into ``nvfp4_mm_bases``."""
    if (
        nvfp4 is None
        or not getattr(nvfp4, "SUPPORTS_FUSED_ACT_NVFP4", False)
        or not hasattr(gemm, "nvfp4_mm_bases")
    ):
        return False
    if down_bias is not None or not isinstance(
        down_weight, blockscaled.NVFP4LinearWeight
    ):
        return False
    if sm103_projection.is_sm103(intermediate.device):
        return False
    if intermediate.device.type == "cuda" and not nvfp4.is_supported(
        intermediate.device
    ):
        return False
    if activation not in ("silu_and_mul", "swigluoai", "relu2"):
        return False
    if activation in ("silu_and_mul", "swigluoai") and (
        not round_silu or clamp_after_silu
    ):
        return False
    if (
        intermediate.ndim != 2
        or output.ndim != 2
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    eff_scale = (
        getattr(down_weight, "activation_global_scale", None)
        if activation_scale is None
        else activation_scale
    )
    if eff_scale is None or eff_scale.numel() != 1:
        return False
    rows, width = int(intermediate.shape[0]), int(intermediate.shape[1])
    out_features = int(output.shape[1])
    if (
        rows <= 0
        or width < 64
        or width > 32768
        or width % 64 != 0
        or width != int(down_weight.in_features)
        or width != int(down_weight.padded_in_features)
        or out_features != int(down_weight.out_features)
        or out_features % 8 != 0
    ):
        return False
    if activation_mode == "a16":
        return False
    native = activation_mode == "auto" and getattr(
        session, "native_dense_activations", False
    )
    quantized_mode = activation_mode == "quantized" or native
    min_auto_rows = (
        NVFP4_FUSED_ACT_MIN_AUTO_ROWS
        if activation == "relu2"
        else NVFP4_FUSED_GATED_MIN_AUTO_ROWS
    )
    if not quantized_mode and rows < min_auto_rows:
        return False
    return True


def supports_fused_act_mxfp8_down(
    intermediate: torch.Tensor,
    down_weight,
    output: torch.Tensor,
    *,
    activation: str,
    activation_mode: str,
    down_bias,
    activation_scale: torch.Tensor | None = None,
    session=None,
) -> bool:
    """True when an ungated MLP should fuse ReLU2 + MXFP8 quantization into ``mxfp8_mm_bases``."""
    if not getattr(mxfp8, "SUPPORTS_FUSED_ACT_MXFP8", False):
        return False
    if (
        down_bias is not None
        or activation_scale is not None
        or not isinstance(down_weight, blockscaled.MXFP8LinearWeight)
    ):
        return False
    if sm103_projection.is_sm103(intermediate.device):
        return False
    if intermediate.device.type == "cuda" and not mxfp8.is_supported(
        intermediate.device
    ):
        return False
    if activation != "relu2":
        return False
    if (
        intermediate.ndim != 2
        or output.ndim != 2
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    rows, width = int(intermediate.shape[0]), int(intermediate.shape[1])
    out_features = int(output.shape[1])
    if (
        rows <= 0
        or width < 128
        or width > 32768
        or width % 128 != 0
        or width != int(down_weight.in_features)
        or width != int(down_weight.padded_in_features)
        or out_features != int(down_weight.out_features)
        or out_features % 8 != 0
    ):
        return False
    return uses_quantized_dense_activation(
        rows,
        activation_mode=activation_mode,
        session=session,
        device=intermediate.device,
    )


class PreparedFusedActDown:
    """Single-launch SM120 fused activation + NVFP4/MXFP8 quantization feeding DenseGemm.

    Eliminates the intermediate ``[M, I]`` BF16 write and read between FC1 and FC2
    for gated (``silu_and_mul``, ``swigluoai``) and ungated (``relu2``) dense or
    shared-expert MLPs on SM120/SM121 with PDL overlap.
    """

    is_fused_act_down = True
    supports_residual = False

    def __init__(
        self,
        source: torch.Tensor,
        weight,
        output: torch.Tensor,
        *,
        activation: str,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        use_pdl: bool = True,
    ) -> None:
        self.weight = weight
        self.output = output
        self.bias = None
        self.activation = str(activation)
        self.swiglu_limit = swiglu_limit
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.workspace = workspace
        self.preparation_arena = (
            workspace if isinstance(workspace, ScratchArena) else None
        )
        self.rows = int(source.shape[0])
        self.width = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.recipe = (
            "nvfp4"
            if isinstance(weight, blockscaled.NVFP4LinearWeight)
            else "mxfp8"
        )
        device = source.device
        self.output_layout = None
        self.workspace_nbytes = None

        if self.recipe == "nvfp4":
            if nvfp4 is None:
                raise ImportError(
                    "b12x.quantization.nvfp4 is required for NVFP4 PreparedFusedActDown"
                )
            if self.activation not in ("silu_and_mul", "swigluoai", "relu2"):
                raise ValueError(
                    f"unsupported NVFP4 fused activation: {self.activation!r}"
                )
            from b12x._lib.intrinsics.reference import (
                as_grouped_scale_view as _as_grouped_scale_view,
            )
        else:
            if self.activation != "relu2":
                raise ValueError(
                    f"unsupported MXFP8 fused activation: {self.activation!r}"
                )
            if activation_scale is not None:
                raise ValueError(
                    "PreparedFusedActDown(mxfp8) does not support activation_scale"
                )
            _as_grouped_scale_view = None

        def _validate_tensor_workspace(tensor: torch.Tensor, req_bytes: int = 0) -> None:
            if (
                tensor.dtype != torch.uint8
                or tensor.ndim != 1
                or not tensor.is_contiguous()
                or tensor.device != device
                or (tensor.nbytes > 0 and tensor.data_ptr() % 4 != 0)
                or tensor.nbytes % 4 != 0
            ):
                raise ValueError(
                    "fused activation down tensor workspace must be a 4-byte-aligned "
                    "contiguous 1D uint8 tensor on the target device"
                )
            aligned = _align_streamk_nbytes(req_bytes)
            if tensor.nbytes < aligned:
                raise ValueError(
                    f"fused activation down workspace ({tensor.nbytes} B) is smaller "
                    f"than required candidate workspace ({aligned} B)"
                )

        if workspace is not None and not isinstance(
            workspace, (ScratchArena, torch.Tensor)
        ):
            raise TypeError(
                f"unsupported fused activation down workspace type: {type(workspace).__name__}"
            )
        if isinstance(workspace, torch.Tensor):
            _validate_tensor_workspace(workspace)
            query_workspace_nbytes: int | None = int(workspace.nbytes)
        else:
            query_workspace_nbytes = None

        def _fused_act_bases_from_workspace(ref_workspace):
            if isinstance(ref_workspace, ScratchArena):
                return ref_workspace.views(*self.encoded_layout)
            return tuple(
                torch.empty(shape, dtype=dtype, device=device)
                for shape, dtype in self.encoded_layout
            )

        def _make_lhs_views(active_q, active_sf):
            if self.recipe == "nvfp4":
                return (
                    active_q.view(self.rows, self.width // 2, 1),
                    _as_grouped_scale_view(
                        active_sf.reshape(1, -1), self.rows, self.width
                    ),
                )
            return (
                active_q.view(self.rows, self.width, 1),
                _scale_mma_view_from_physical(active_sf),
            )

        if self.recipe == "nvfp4":
            eff_act_scale = (
                weight.activation_global_scale
                if activation_scale is None
                else activation_scale
            )
            if eff_act_scale is None:
                raise ValueError(
                    "PreparedFusedActDown(nvfp4) requires an activation_global_scale"
                )
            self.activation_scale = eff_act_scale.reshape(1)
            w_values, w_scales, w_gs, _ = blockscaled.weight_parts(weight)
            w_scale_bytes = blockscaled.scale_storage(
                w_scales, self.out_features, self.width, 16
            )
            w_gs_1 = w_gs.reshape(1)
            w_scale = (
                (1.0 / w_gs_1)
                if weight.global_scale_kind == "reciprocal"
                else w_gs_1
            )
            alpha_val = torch.where(
                self.activation_scale != 0,
                w_scale / self.activation_scale,
                torch.zeros_like(self.activation_scale),
            )
            self.alpha = persistent_copy(alpha_val.contiguous())
            self.parts = (w_values, w_scale_bytes, self.alpha)
            for tensor in (w_values, w_scale_bytes, w_gs, self.activation_scale, self.alpha):
                record_numeric_tensor(tensor)

            q_shape = (self.rows, self.width // 2)
            sf_shape = nvfp4.fused_act_nvfp4_scale_shape(
                self.rows, self.width, scale_layout="swizzled_128x4"
            )
            self.encoded_layout = (
                (q_shape, torch.uint8),
                (sf_shape, torch.uint8),
            )
            q_decl, sf_decl = _fused_act_bases_from_workspace(workspace)
            self.encoded_bases = (q_decl, sf_decl)
            # NVFP4 fused-act uses "w31" for [gate, up] (gate first, then up).
            self.act_plan = nvfp4.plan_fused_act(
                nvfp4.FusedActCaps(
                    device=device,
                    max_m=self.rows,
                    intermediate_size=self.width,
                    activation=self.activation,
                    w13_layout="w31",
                    scale_layout="swizzled_128x4",
                    use_pdl=bool(use_pdl),
                )
            )
            raw_a = _make_lhs_views(q_decl, sf_decl)
            raw_b = (w_values.view(self.out_features, self.width // 2, 1), w_scales)
            raw_out = output.view(self.rows, self.out_features, 1)
            query = blockscaled.query_from_call(
                raw_a,
                raw_b,
                out=raw_out,
                alpha=self.alpha,
                ab_dtype="float4_e2m1fn",
                sf_dtype="float8_e4m3fn",
                sf_vec_size=16,
            )
            query = replace(
                query,
                workspace_form="provided",
                workspace_nbytes=query_workspace_nbytes,
            )
            self.plan = blockscaled.plan(query)
        else:
            self.activation_scale = None
            self.alpha = None
            packed = weight.weight
            w_values = packed.values
            w_scale_bytes = _scale_mma_physical_base(packed.scale_mma)
            self.parts = (w_values, w_scale_bytes, None)
            for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
                if tensor is not None:
                    record_numeric_tensor(tensor)

            val_shape, _, mma_shape = mxfp8.dense_rows_storage_shapes(
                self.rows, self.width
            )
            self.encoded_layout = (
                (val_shape, torch.float8_e4m3fn),
                (mma_shape, torch.uint8),
            )
            q_decl, sf_decl = _fused_act_bases_from_workspace(workspace)
            self.encoded_bases = (q_decl, sf_decl)
            # MXFP8 fused-act uses "w13" for [gate, up] (gate first, then up).
            self.act_plan = mxfp8.plan_fused_act(
                mxfp8.FusedActCaps(
                    device=device,
                    max_m=self.rows,
                    intermediate_size=self.width,
                    activation=self.activation,
                    w13_layout="w13",
                    scale_layout="swizzled_128x4",
                    emit_scale_rows=False,
                    use_pdl=bool(use_pdl),
                )
            )
            raw_a = _make_lhs_views(q_decl, sf_decl)
            raw_b = (w_values.view(self.out_features, self.width, 1), packed.scale_mma)
            raw_out = output.view(self.rows, self.out_features, 1)
            query = blockscaled.query_from_call(
                raw_a,
                raw_b,
                out=raw_out,
                ab_dtype="float8_e4m3fn",
                sf_dtype="float8_e8m0fnu",
                sf_vec_size=32,
            )
            query = replace(
                query,
                workspace_form="provided",
                workspace_nbytes=query_workspace_nbytes,
            )
            self.plan = blockscaled.plan(query)

        self.quantizer_plan = self.act_plan
        self._oai_kwargs: dict[str, float] = {}
        if self.activation == "swigluoai":
            if self.swiglu_limit is not None:
                self._oai_kwargs["swiglu_limit"] = self.swiglu_limit
            if self.swiglu_alpha is not None:
                self._oai_kwargs["swiglu_alpha"] = self.swiglu_alpha
            if self.swiglu_beta is not None:
                self._oai_kwargs["swiglu_beta"] = self.swiglu_beta
        act_kwargs: dict[str, object] = dict(self._oai_kwargs)
        if self.recipe == "nvfp4":
            act_kwargs["global_scale"] = self.activation_scale

        self._decl_refs: list[object] = [
            source,
            output,
            workspace,
            raw_b,
        ]
        decl_refs = self._decl_refs

        def _candidate_workspace(ref_workspace, req_bytes: int = 0):
            if isinstance(ref_workspace, ScratchArena):
                return ref_workspace.tensor
            if isinstance(ref_workspace, torch.Tensor):
                _validate_tensor_workspace(ref_workspace, req_bytes)
                return ref_workspace
            if ref_workspace is None:
                aligned = _align_streamk_nbytes(req_bytes)
                return torch.empty(aligned, dtype=torch.uint8, device=device)
            raise TypeError(
                f"unsupported fused activation down workspace type: {type(ref_workspace).__name__}"
            )

        def _prepare_act(state):
            ref_source, _, ref_workspace, _ = decl_refs
            if ref_source is None:
                raise RuntimeError(
                    "fused activation declaration examples were already released"
                )
            if isinstance(ref_workspace, ScratchArena):
                active_q, active_sf = _fused_act_bases_from_workspace(ref_workspace)
                return PreparedCall(
                    run=lambda: state.run(ref_source, active_q, active_sf, **act_kwargs),
                    owners=prime_owners(ref_workspace, ref_source, active_q, active_sf),
                )
            active_q, active_sf = tuple(
                torch.empty(shape, dtype=dtype, device=device)
                for shape, dtype in self.encoded_layout
            )
            return PreparedCall(
                run=lambda: state.run(ref_source, active_q, active_sf, **act_kwargs),
                owners=(),
                priming_owners=(active_q, active_sf),
            )

        def _prepare_gemm(state):
            _, ref_output, ref_workspace, ref_raw_b = decl_refs
            if ref_output is None:
                raise RuntimeError(
                    "fused activation GEMM declaration examples were already released"
                )
            req_ws = int(getattr(state, "required_workspace", 0))
            storage = _candidate_workspace(ref_workspace, req_ws)
            if isinstance(ref_workspace, ScratchArena) and req_ws == 0:
                active_q, active_sf = _fused_act_bases_from_workspace(ref_workspace)
                priming = ()
                owners = prime_owners(ref_workspace, storage, active_q, active_sf)
            else:
                active_q, active_sf = tuple(
                    torch.empty(shape, dtype=dtype, device=device)
                    for shape, dtype in self.encoded_layout
                )
                priming = (active_q, active_sf)
                owners = prime_owners(ref_workspace, storage)
            active_lhs = _make_lhs_views(active_q, active_sf)
            active_out = ref_output.view(self.rows, self.out_features, 1)
            return PreparedCall(
                run=lambda: state.run(
                    *active_lhs,
                    *ref_raw_b,
                    self.alpha,
                    active_out,
                    storage.view(torch.float32),
                    torch.bfloat16,
                    None,
                ),
                owners=owners,
                priming_owners=priming,
            )

        def _benchmark_gemm(state):
            _, ref_output, ref_workspace, ref_raw_b = decl_refs
            if ref_output is None:
                raise RuntimeError(
                    "fused activation GEMM declaration examples were already released"
                )

            def make_inputs():
                if self.recipe == "nvfp4":
                    tq = torch.empty(q_shape, dtype=torch.uint8, device=device)
                    tsf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
                    # 0x22 packs two +1.0 E2M1 nibbles; 0x38 is E4M3 1.0.
                    seed_q = torch.full(q_shape, 0x22, dtype=torch.uint8, device=device)
                    seed_sf = torch.full(sf_shape, 0x38, dtype=torch.uint8, device=device)
                else:
                    tq = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
                    tsf = torch.empty(mma_shape, dtype=torch.uint8, device=device)
                    seed_q = torch.ones(val_shape, dtype=torch.float8_e4m3fn, device=device)
                    seed_sf = torch.full(mma_shape, 127, dtype=torch.uint8, device=device)
                lhs = _make_lhs_views(tq, tsf)
                return tq, tsf, (seed_q, seed_sf), lhs, torch.empty_like(ref_output)

            tq, tsf, seeds, lhs, trial_out = benchmark_resource(
                session, (f"fused_act_{self.recipe}_down", name), make_inputs
            )
            req_ws = int(getattr(state, "required_workspace", 0))
            storage = _candidate_workspace(ref_workspace, req_ws)

            def produce():
                tq.copy_(seeds[0])
                tsf.copy_(seeds[1])

            return PreparedCall(
                run=lambda: state.run(
                    *lhs,
                    *ref_raw_b,
                    self.alpha,
                    trial_out.view(self.rows, self.out_features, 1),
                    storage.view(torch.float32),
                    torch.bfloat16,
                    None,
                ),
                produce=produce,
                output=trial_out,
                owners=(tq, tsf, seeds, trial_out, *prime_owners(ref_workspace, storage)),
            )

        declare(
            session,
            (
                self.act_plan.request(
                    name=f"{name}.act_quant",
                    prepare_call=_prepare_act,
                ),
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_gemm,
                    benchmark_call=_benchmark_gemm,
                ),
            ),
        )

        def _finalize_preparation() -> None:
            ref_workspace = decl_refs[2]
            decl_refs[:] = [None] * len(decl_refs)
            if self.output is None:
                self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
                self.workspace = None
                self.encoded_bases = None
                self.preparation_arena = None
            else:
                nbytes = self.plan.memory_requirements().scratch_nbytes
                self.workspace = scratch_storage(
                    ref_workspace, nbytes=nbytes, device=device
                )
                # Keep bound activation bases disjoint from ScratchArena so trimming
                # and freezing to plan scratch cannot fail and bound ConcurrentSharedExpert
                # cannot alias main-stream scratch at arena offset 0.
                self.encoded_bases = tuple(
                    torch.empty(shape, dtype=dtype, device=device)
                    for shape, dtype in self.encoded_layout
                )

        register_finalizer(
            session,
            _finalize_preparation,
            workspace=self.preparation_arena,
        )

    def functional(self, *, session):
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self.encoded_bases = None
            self.workspace = None
            register_finalizer(
                session, self._finalize_functional, workspace=self.preparation_arena
            )
        return self

    def _finalize_functional(self) -> None:
        self._decl_refs[:] = [None] * len(self._decl_refs)
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.encoded_bases = None
        self.preparation_arena = None

    def __call__(
        self, source: torch.Tensor, *, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError(
                    "functional PreparedFusedActDown requires preparation before execution"
                )
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(
                shape, stride, dtype=dtype, device=source.device
            )
            workspace = torch.empty(
                self.workspace_nbytes, dtype=torch.uint8, device=source.device
            )
            q_a = torch.empty(
                self.encoded_layout[0][0],
                dtype=self.encoded_layout[0][1],
                device=source.device,
            )
            sf_a = torch.empty(
                self.encoded_layout[1][0],
                dtype=self.encoded_layout[1][1],
                device=source.device,
            )
        else:
            output = self.output
            workspace = self.workspace
            q_a, sf_a = self.encoded_bases

        if self.recipe == "nvfp4":
            nvfp4.run_fused_act(
                plan=self.act_plan,
                x=source,
                fp4_out=q_a,
                scale_out=sf_a,
                global_scale=self.activation_scale,
                **self._oai_kwargs,
            )
            gemm.nvfp4_mm_bases(
                q_a,
                sf_a,
                self.parts[0],
                self.parts[1],
                self.alpha,
                output,
                workspace,
                plan=self.plan,
            )
        else:
            mxfp8.run_fused_act(
                plan=self.act_plan,
                x=source,
                q_out=q_a,
                scale_out=sf_a,
                **self._oai_kwargs,
            )
            gemm.mxfp8_mm_bases(
                q_a,
                sf_a,
                self.parts[0],
                self.parts[1],
                output,
                workspace,
                plan=self.plan,
            )
        return output if residual is None else output + residual
