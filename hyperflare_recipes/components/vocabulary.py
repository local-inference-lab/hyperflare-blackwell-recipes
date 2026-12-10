# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded projection followed by native PCIe logit gathering."""

import torch

from ignition.preparation.persistent import persistent_empty

from hyperflare_recipes.components.collectives import PreparedAllGather
from .linear import QuantizedProjection, UnquantizedProjection


class WidenedQuantizedProjection:
    """A projection of BF16 rows by a packed weight, delivered as FP32 rows.

    A packed-weight kernel accumulates in FP32 and stores BF16. This projection
    widens that BF16 result, so a consumer of FP32 logits binds a quantized vocabulary
    shard with the output layout it gives an unquantized one. `rounded` is the BF16
    declaration storage of the kernel's output, `[rows, weight.out_features]`.

    A Q8_0 shard of one to six rows with at least 512 output columns, declared for
    `a16` activations on an SM120 device, binds the SM120 Q8_0 GEMV launch, which
    writes those BF16 rows from one read of the resident packed tile; every other
    declaration binds the b12x blockscaled plan. Both routes widen into the caller's
    FP32 output.
    """

    def __init__(self, source, weight, output, *, session, name, activation_mode="a16", workspace=None,
                 rounded=None, plan_override=None):
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened projection requires BF16 kernel output storage of the FP32 output's shape")
        from .decode_gemv_q8_cute import Q8CuteProjection, cute_supported

        self.output = output
        self.dtype = output.dtype
        if plan_override is None and activation_mode == "a16" and cute_supported(source, weight, rounded):
            # One SM120 Q8_0 GEMV launch writes the BF16 rows this projection widens;
            # every other declaration keeps b12x's blockscaled plan.
            self.projection = Q8CuteProjection(source, weight, rounded, name=name,
                                               kernel_cache=getattr(session, "kernel_cache", None))
        else:
            self.projection = QuantizedProjection(source, weight, rounded, session=session, name=name,
                                                  activation_mode=activation_mode, workspace=workspace,
                                                  plan_override=plan_override)

    def functional(self, *, session):
        """Allocate the kernel's BF16 output and the FP32 result inside each forward."""
        self.projection.functional(session=session)
        self.output = None
        return self

    def __call__(self, source):
        projected = self.projection(source)
        return projected.float() if self.output is None else self.output.copy_(projected)


class PreparedVocabularyProjection:
    """Project replicated hidden rows with a contiguous vocabulary weight shard.

    Local and full-vocabulary outputs are caller-owned. Every rank participates
    in the gather; the recipe chooses which rank samples from the full logits.
    A quantized shard, such as an NVFP4 draft head, runs as a b12x A16 projection.
    A shorter gathered output takes the leading rows of the complete local projection.
    Unquantized shards honor the output buffer's arithmetic contract; BF16
    checkpoint weights can accumulate and produce logits in FP32.
    Optional row indices expand gathered physical rows into caller-owned sample
    slots after communication, avoiding repeated projection and transfer. With
    ``gather=False``, consumers receive the local projection directly and own
    any distributed normalization or sampling. Indexed local projections require
    a disjoint caller-owned local output with one row per logical sample.
    """

    def __init__(self, source, weight, local_output, output, *, runtime, session,
                 coordinator, name, activation_mode="a16", buffers=None, row_indices=None, workspace=None, gather=True,
                 plan_override=None):
        rows = source.shape[0]
        if row_indices is None and (not 0 < output.shape[0] <= rows or not gather and output.shape[0] != rows):
            raise ValueError("vocabulary output must cover the projected rows or a gathered prefix")
        if row_indices is not None and (row_indices.dtype != torch.int64
                or row_indices.device != source.device or row_indices.shape != (output.shape[0],)
                or output.shape[0] < rows):
            raise ValueError("vocabulary row indices require one device int64 index per expanded output row")
        from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight

        self.row_indices = row_indices
        if isinstance(weight, torch.Tensor):
            if plan_override is not None:
                raise ValueError("vocabulary projection plan_override requires a quantized head weight")
            self.projection = UnquantizedProjection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        elif isinstance(weight, TensorFP8Weight):
            if plan_override is not None:
                raise ValueError("vocabulary projection plan_override is not supported for TensorFP8Weight")
            self.projection = TensorFP8Projection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        else:
            if local_output.dtype == torch.float32:
                self.projection = WidenedQuantizedProjection(source, weight, local_output,
                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,
                    plan_override=plan_override)
            else:
                self.projection = QuantizedProjection(source, weight, local_output,
                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,
                    plan_override=plan_override)
        self.local_only = not gather
        if self.local_only:
            self.output = local_output if row_indices is None else output
            if row_indices is not None:
                if (output.shape != (row_indices.numel(), local_output.shape[1])
                        or output.dtype != local_output.dtype or output.device != local_output.device
                        or not output.is_contiguous() or not local_output.is_contiguous()):
                    raise ValueError("local vocabulary row expansion requires contiguous matching local-column outputs")
                if (output.data_ptr() < local_output.data_ptr() + local_output.nbytes
                        and local_output.data_ptr() < output.data_ptr() + output.nbytes):
                    raise ValueError("local vocabulary row expansion requires disjoint physical and logical storage")
            return
        world = 1 if runtime is None else runtime.world_size
        columns = local_output.shape[1] * world
        if columns < output.shape[1]:
            raise ValueError("vocabulary shards must cover every output token")
        self.gather_rows = min(rows, output.shape[0])
        self.gather_columns = columns
        max_rows = None if runtime is None else getattr(runtime, "max_batch_size", None)
        if max_rows is None or self.gather_rows <= max_rows:
            self.gather_chunk = self.gather_rows
            self.gather_remainder = 0
        else:
            if max_rows < 1:
                raise ValueError("vocabulary gather runtime max_batch_size must be positive")
            self.gather_chunk = max_rows
            self.gather_remainder = self.gather_rows % max_rows
        def _alloc_gather(shape):
            return (
                torch.empty(shape, dtype=output.dtype, device=output.device)
                if buffers is None
                else buffers.zeros(shape, output.dtype)
            )

        self.gathered = (
            output[:self.gather_rows]
            if columns == output.shape[1]
            else _alloc_gather((self.gather_rows, columns))
        )
        gather_dst = (
            self.gathered
            if self.gather_chunk >= self.gather_rows
            else self.gathered[:self.gather_chunk]
        )
        self.gather = PreparedAllGather(local_output[:self.gather_chunk], gather_dst, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.gather")
        if self.gather_remainder:
            tail_start = self.gather_rows - self.gather_remainder
            self.gather_tail = PreparedAllGather(
                local_output[tail_start:self.gather_rows],
                self.gathered[tail_start:self.gather_rows],
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather.tail",
            )
        else:
            self.gather_tail = None
        self.output = output
        self.padded = columns != output.shape[1]

    def functional(self, *, session, dynamic_indices=False):
        """Return local or gathered logits without retaining projection destinations."""
        if dynamic_indices:
            self.row_indices = None
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.projection.functional(session=session)
            self.output = None
            if not self.local_only:
                self.gather.functional(session=session)
                if self.gather_tail is not None:
                    self.gather_tail.functional(session=session)
                self.gathered = None
        return self

    def __call__(self, source, *, row_indices=None):
        row_indices = self.row_indices if row_indices is None else row_indices
        if self.output is None:
            projected = self.projection(source)
            if self.local_only:
                return projected if row_indices is None else projected[row_indices]
            if self.gather_chunk >= self.gather_rows:
                gathered = self.gather(projected[:self.gather_rows])
            else:
                full_end = self.gather_rows - self.gather_remainder
                gathered = torch.empty(
                    (self.gather_rows, self.gather_columns),
                    dtype=projected.dtype,
                    device=source.device,
                )
                for start in range(0, full_end, self.gather_chunk):
                    self.gather(
                        projected[start:start + self.gather_chunk],
                        output=gathered[start:start + self.gather_chunk],
                    )
                if self.gather_remainder:
                    self.gather_tail(
                        projected[full_end:self.gather_rows],
                        output=gathered[full_end:self.gather_rows],
                    )
            if row_indices is None and not self.padded:
                return gathered
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            selected = gathered[:, :shape[1]] if row_indices is None else gathered[row_indices, :shape[1]]
            return output.copy_(selected)
        if self.local_only:
            projected = self.projection(source)
            if row_indices is not None:
                self.output.copy_(projected[row_indices])
            return self.output
        projected = self.projection(source)
        if self.gather_chunk >= self.gather_rows:
            gathered = self.gather(projected[:self.gather_rows])
        else:
            full_end = self.gather_rows - self.gather_remainder
            for start in range(0, full_end, self.gather_chunk):
                self.gather(
                    projected[start:start + self.gather_chunk],
                    output=self.gathered[start:start + self.gather_chunk],
                )
            if self.gather_remainder:
                self.gather_tail(
                    projected[full_end:self.gather_rows],
                    output=self.gathered[full_end:self.gather_rows],
                )
            gathered = self.gathered
        if row_indices is not None:
            # Indexed reads materialize before the overlapping destination write.
            self.output.copy_(gathered[row_indices, :self.output.shape[1]])
        elif self.padded:
            self.output.copy_(gathered[:, :self.output.shape[1]])
        return self.output


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _quantize_nvfp4_blocks(rows: int, columns: int, *, device, rows_per_chunk: int, max_abs: torch.Tensor, read_chunk):
    """Pack chunk-dequantized FP32 [chunk, columns] rows into an uncalibrated NVFP4LinearWeight."""
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    global_scale = (6.0 * 448.0) / max_abs.float().clamp_min(1e-8)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, columns // 16), dtype=torch.float8_e4m3fn, device=device)
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        block = read_chunk(start, end).view(-1, columns // 16, 16)
        scale = (block.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
        effective = scale.float() / global_scale
        quantized = block / torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
        codes = (
            torch.bucketize(quantized.abs(), bounds, out_int32=True).to(torch.uint8)
            | ((quantized < 0).to(torch.uint8) << 3)
        )
        codes = codes.view(-1, columns)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = scale.view(-1, columns // 16)
    gain = persistent_empty((1,), dtype=torch.float32, device=device)
    gain.copy_((1.0 / global_scale).reshape(1).float())
    return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty), recipe="nvfp4",
                       global_scale=gain, global_scale_kind="multiplier", allocate=persistent_empty)


@torch.no_grad()
def nvfp4_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] head or vocabulary shard to NVFP4 for draft proposals.

    E4M3 scales cover 16 values and one amax-derived FP32 gain covers the shard. A
    proposal distribution only has to be the q that generated it, so verification
    keeps the BF16 head and stays exact.
    """
    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    # Swizzled scales pad rows to 128; a TP4 vocabulary shard holds 38,720.
    if weight.dtype != torch.bfloat16 or columns % 128 or rows % 64 or not weight.is_contiguous():
        raise ValueError("NVFP4 draft head requires a contiguous BF16 head of 64-aligned rows and 128-aligned columns")
    max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
    return _quantize_nvfp4_blocks(
        rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
        read_chunk=lambda start, end: weight[start:end].float(),
    )


@torch.no_grad()
def nvfp4_draft_projection(weight, *, rows_per_chunk: int = 1024):
    """Quantize a BF16, MXFP8, or block-FP8 draft projection weight to NVFP4 without full BF16 materialization."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from .block_fp8 import BlockFP8Weight

    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft projection conversion requires a positive chunk size")
    if isinstance(weight, torch.Tensor):
        if (weight.ndim != 2 or weight.dtype != torch.bfloat16
                or weight.shape[1] % 128 or weight.shape[0] % 64 or not weight.is_contiguous()):
            raise ValueError(
                "NVFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows and 128-aligned columns"
            )
        rows, columns = weight.shape
        max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: weight[start:end].float(),
        )
    if isinstance(weight, MXFP8LinearWeight):
        vals_fp8 = weight.weight.values
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D MXFP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or columns % 128 or rows % 64
                or not vals_fp8.is_contiguous() or weight.padded_in_features != columns
                or weight.in_features != columns):
            raise ValueError(
                "NVFP4 draft projection requires contiguous MXFP8 storage of 64-aligned rows and 128-aligned columns"
            )
        if weight.weight.scale_rows is None:
            raise ValueError("NVFP4 draft projection requires MXFP8 weights with retained scale_rows")
        scales_e8m0 = weight.weight.scale_rows.view(torch.uint8).reshape(rows, columns // 32)
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 32, 32).abs().amax(-1)
            scale = torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0)
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 32, 32)
                * torch.exp2(scales_e8m0[start:end].to(torch.float32) - 127.0).unsqueeze(-1)
            ),
        )
    if isinstance(weight, BlockFP8Weight):
        vals_fp8 = weight.values
        scales_fp32 = weight.scales
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D block-FP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (vals_fp8.dtype != torch.float8_e4m3fn or scales_fp32.dtype != torch.float32
                or rows % 128 or columns % 128
                or not vals_fp8.is_contiguous() or not scales_fp32.is_contiguous()
                or scales_fp32.device != device
                or scales_fp32.shape != (rows // 128, columns // 128)):
            raise ValueError(
                "NVFP4 draft projection requires contiguous block-FP8 storage with 128-aligned dimensions and FP32 scales"
            )
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            block_max = vals_fp8[start:end].float().view(-1, columns // 128, 128).abs().amax(-1)
            row_blocks = torch.arange(start, end, device=device) // 128
            scale = scales_fp32[row_blocks].abs()
            max_abs = torch.maximum(max_abs, (block_max * scale).amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: (
                vals_fp8[start:end].float().view(-1, columns // 128, 128)
                * scales_fp32[torch.arange(start, end, device=device) // 128].unsqueeze(-1)
            ),
        )
    raise ValueError(
        f"NVFP4 draft projection requires BF16, MXFP8LinearWeight, or BlockFP8Weight; got {type(weight).__name__}"
    )


@torch.no_grad()
def mxfp8_draft_head(weight: torch.Tensor, *, rows_per_chunk: int = 1024):
    """Quantize a BF16 [vocab, hidden] vocabulary or proposal head shard to MXFP8.

    Each 32-value input block uses E4M3 values and a power-of-two scale rounded
    upward from its maximum magnitude. Chunking bounds conversion storage.
    """
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from b12x.gemm.blockscaled import pack_weight

    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.shape[0] % 64 or weight.shape[1] % 128):
        raise ValueError("MXFP8 draft head requires contiguous BF16 storage with 64-aligned rows and 128-aligned columns")
    if rows_per_chunk < 1:
        raise ValueError("MXFP8 draft head conversion requires a positive chunk size")
    rows, columns = weight.shape
    values = persistent_empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scales = persistent_empty((rows, columns // 32), dtype=torch.uint8, device=weight.device)
    for start in range(0, rows, rows_per_chunk):
        block = quantize_mxfp8_rows_torch(weight[start:start + rows_per_chunk])
        values[start:start + rows_per_chunk].copy_(block.values)
        scales[start:start + rows_per_chunk].copy_(block.scale_rows.view(torch.uint8).reshape(-1, columns // 32))
    return pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)
