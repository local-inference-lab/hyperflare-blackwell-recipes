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

import torch
from b12x.gemm import blockscaled, wo_projection
from b12x.preparation import PreparedCall, get_num_sm
from b12x.preparation.types import plan_from_handle
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena, prime_owners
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
    if activation_mode == "a16":
        return False
    native = activation_mode == "auto" and getattr(
        session, "native_dense_activations", False
    )
    quantized_mode = activation_mode == "quantized" or native
    if not quantized_mode and rows < SWIGLU_QUANT_MIN_AUTO_ROWS:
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
) -> None:
    """Execute a prepared fused SwiGLU+quant -> MXFP8 DenseGemm (+ optional residual)."""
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous MXFP8 activation bases; fill padded MMA scale rows with UE8M0 1.0."""
    (val_shape, val_dtype), (row_shape, row_dtype), (mma_shape, mma_dtype) = (
        encoded_layout
    )
    values = torch.empty(val_shape, dtype=val_dtype, device=device)
    scale_rows = torch.empty(row_shape, dtype=row_dtype, device=device)
    if rows % 128 == 0:
        scale_mma = torch.empty(mma_shape, dtype=mma_dtype, device=device)
    else:
        scale_mma = torch.full(mma_shape, 127, dtype=mma_dtype, device=device)
    return values, scale_rows, scale_mma


def allocate_zeroed_mxfp8_dense_rows(
    rows: int,
    columns: int,
    device: torch.device,
    *,
    buffers=None,
):
    """Allocate zeroed MXFP8 dense rows with UE8M0 1.0 (127) scales for preparation examples."""
    from b12x.quantization import mxfp8

    shapes = mxfp8.dense_rows_storage_shapes(rows, columns)
    bases = tuple(
        torch.zeros(shape, dtype=dtype, device=device)
        if buffers is None
        else buffers.zeros(shape, dtype)
        for shape, dtype in zip(
            shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True
        )
    )
    bases[1].fill_(127)
    bases[2].fill_(127)
    return mxfp8.dense_rows_from_bases(*bases)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice 256-byte-aligned MXFP8 activation bases from a contiguous uint8 byte buffer."""
    views = []
    offset = 0
    for shape, dtype in encoded_layout:
        size = math.prod(shape) * dtype.itemsize
        views.append(storage.narrow(0, offset, size).view(dtype).reshape(shape))
        offset += (size + 255) // 256 * 256
    values, scale_rows, scale_mma = views
    if rows % 128 != 0 and storage.device.type != "meta":
        scale_mma.fill_(127)
    return values, scale_rows, scale_mma


def _mxfp8_bases_from_workspace(
    workspace,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice declaration or bound MXFP8 activation bases from preparation workspace when available."""
    if isinstance(workspace, ScratchArena):
        values, scale_rows, scale_mma = workspace.views(*encoded_layout)
        if rows % 128 != 0 and device.type != "meta":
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
        return mxfp8_bases_from_byte_buffer(workspace, encoded_layout, rows)
    return allocate_mxfp8_activation_bases(encoded_layout, rows, device)


class PreparedFusedSwiGLUDown:
    """Fused SwiGLU -> BF16 round -> MXFP8 quantization -> DenseGemm down projection.

    Replaces separate hyperconnection.run_swiglu + activation quantization + down
    projection when the down weight is MXFP8 and the row count is in the quantized
    regime. Supports unpadded K%64==0 weights (k_alignment=64) and an optional
    BF16 residual addend fused into the GEMM epilogue.
    """

    is_fused_swiglu_down = True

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
        bases_nbytes = _mxfp8_activation_bases_nbytes(self.encoded_layout)
        self.encoded_bases = _mxfp8_bases_from_workspace(
            workspace, self.encoded_layout, self.rows, device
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
                ref_workspace, encoded_layout, rows, device
            )
            return PreparedCall(
                run=lambda: state.run(
                    ref_gate_up,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    ref_output,
                ),
                owners=prime_owners(
                    ref_workspace,
                    ref_gate_up,
                    ref_output,
                    *active_bases,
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
                ref_workspace, encoded_layout, rows, device
            )
            run_kw = {"residual": trial_residual} if trial_residual is not None else {}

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
            if self.output is None:
                self.encoded_bases = None
                self.workspace = None
                self.preparation_arena = None
            elif isinstance(self.workspace, ScratchArena):
                self.encoded_bases = _mxfp8_bases_from_workspace(
                    self.workspace, self.encoded_layout, self.rows, device
                )

        register_finalizer(
            session, _finalize_preparation, workspace=self.preparation_arena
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
        self._decl_refs[:] = [None, None, None, None]
        self.encoded_bases = None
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
                self.encoded_layout, int(gate_up.shape[0]), gate_up.device
            )
        else:
            values, scale_rows, scale_mma = self.encoded_bases
        if (
            residual is not None
            and self.supports_residual
            and _can_fuse_residual(residual, output)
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
