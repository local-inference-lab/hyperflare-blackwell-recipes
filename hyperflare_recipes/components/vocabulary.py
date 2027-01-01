# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded projection followed by native PCIe logit gathering."""

import torch

from ignition.preparation.persistent import persistent_empty

from hyperflare_recipes.components.collectives import PreparedAllGather
from .linear import QuantizedProjection, UnquantizedProjection


class WidenedQuantizedProjection:
    """A b12x projection of BF16 rows by a packed weight, delivered as FP32 rows.

    b12x's packed-weight kernels accumulate in FP32 and store BF16. This projection
    widens that BF16 result, so a consumer of FP32 logits binds a quantized vocabulary
    shard with the output layout it gives an unquantized one. `rounded` is the BF16
    declaration storage of the kernel's output, `[rows, weight.out_features]`.
    """

    def __init__(self, source, weight, output, *, session, name, activation_mode="a16", workspace=None,
                 rounded=None, plan_override=None):
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError("widened projection requires an FP32 [rows, out_features] output")
        if rounded is None:
            rounded = torch.empty(output.shape, dtype=torch.bfloat16, device=output.device)
        elif rounded.shape != output.shape or rounded.dtype != torch.bfloat16 or rounded.device != output.device:
            raise ValueError("widened projection requires BF16 kernel output storage of the FP32 output's shape")
        self.output = output
        self.dtype = output.dtype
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
        from .bf12_csr import BF12CSRProjection, is_bf12_csr_weight
        from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight

        self.row_indices = row_indices
        if isinstance(weight, torch.Tensor):
            if plan_override is not None:
                raise ValueError("vocabulary projection plan_override requires a quantized head weight")
            self.projection = UnquantizedProjection(source, weight, local_output,
                session=session, name=f"{name}.projection")
        elif is_bf12_csr_weight(weight):
            self.projection = BF12CSRProjection(source, weight, local_output,
                session=session, name=f"{name}.projection", plan_override=plan_override)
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
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Candidate multipliers applied to the amax / 6.0 E4M3 block scale. Evaluating
# 1.0 first guarantees every 16-element block achieves weighted MSE <= RTN.
_NVFP4_SCALE_MULTIPLIERS = (
    1.0,
    0.65, 0.6875, 0.725, 0.7625, 0.80, 0.8375, 0.875, 0.9125, 0.95, 0.9875,
    1.025, 1.0625, 1.10, 1.1375, 1.175, 1.2125, 1.25, 1.2875, 1.325, 1.3625,
    1.40, 1.4375, 1.475, 1.5125, 1.55,
)


@torch.no_grad()
def norm_channel_importance(norm_weight: torch.Tensor) -> torch.Tensor:
    """Build a data-free per-channel MSE importance vector from a pre-head RMSNorm weight.

    Magnitudes are clamped at their median floor and normalized before squaring so
    channels with near-zero norm weights retain baseline precision while outlier
    channels receive proportional MSE priority during NVFP4 block-scale selection.
    """
    if not isinstance(norm_weight, torch.Tensor) or norm_weight.ndim != 1 or norm_weight.numel() == 0:
        raise ValueError("norm_channel_importance requires a non-empty 1D RMSNorm weight tensor")
    mag = norm_weight.float().abs()
    if not bool(torch.isfinite(mag).all()):
        raise ValueError("norm_channel_importance requires finite RMSNorm weights")
    floor = mag.median().clamp_min(1e-6)
    return (mag.clamp_min(floor) / floor).pow(2)


def _validate_channel_importance(channel_importance: torch.Tensor | None, columns: int, device) -> torch.Tensor | None:
    if channel_importance is None:
        return None
    if not isinstance(channel_importance, torch.Tensor) or channel_importance.ndim != 1:
        raise ValueError("NVFP4 channel_importance must be a 1D tensor")
    if channel_importance.shape[0] != columns:
        raise ValueError(
            f"NVFP4 channel_importance length {channel_importance.shape[0]} does not match columns {columns}"
        )
    weights = channel_importance.to(device=device, dtype=torch.float32)
    if not bool((torch.isfinite(weights) & (weights > 0)).all()):
        raise ValueError("NVFP4 channel_importance must contain finite strictly positive values")
    return weights.reshape(1, columns // 16, 16)


def _quantize_nvfp4_tensors(
    rows: int,
    columns: int,
    *,
    device,
    rows_per_chunk: int,
    max_abs: torch.Tensor,
    read_chunk,
    channel_importance: torch.Tensor | None = None,
    _col_weights: torch.Tensor | None = None,
):
    """Quantize chunk-dequantized FP32 [chunk, columns] rows into NVFP4 nibbles, E4M3 scales, and gain.

    Selects each 16-element block scale by searching candidate multipliers around
    amax / 6.0 and keeping the E4M3 scale with minimal (optionally channel-weighted) MSE.
    """
    col_weights = (
        _col_weights
        if _col_weights is not None
        else _validate_channel_importance(channel_importance, columns, device)
    )
    global_scale = (6.0 * 448.0) / max_abs.float().clamp_min(1e-8)
    values = persistent_empty((rows, columns // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, columns // 16), dtype=torch.float8_e4m3fn, device=device)
    bounds = torch.tensor(_E2M1_BOUNDS, device=device)
    levels = torch.tensor(_E2M1_LEVELS, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        block = read_chunk(start, end).view(-1, columns // 16, 16)
        abs_block = block.abs()
        base_scale = (abs_block.amax(-1) / 6.0) * global_scale
        neg_bit = (block < 0).to(torch.uint8) << 3
        best_err: torch.Tensor | None = None
        best_scale: torch.Tensor | None = None
        best_mag: torch.Tensor | None = None
        for mult in _NVFP4_SCALE_MULTIPLIERS:
            scale = (base_scale * mult).clamp(max=448.0).to(torch.float8_e4m3fn)
            effective = scale.float() / global_scale
            safe_eff = torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
            mag_codes = torch.bucketize(abs_block / safe_eff, bounds, out_int32=True)
            # Dequantized sign matches block sign, so (deq - block)^2 == (deq_abs - abs_block)^2.
            diff_sq = (levels[mag_codes] * effective.unsqueeze(-1) - abs_block).pow(2)
            if col_weights is not None:
                diff_sq = diff_sq * col_weights
            err = diff_sq.sum(dim=-1)
            mag_u8 = mag_codes.to(torch.uint8)
            if best_err is None:
                best_err = err
                best_scale = scale
                best_mag = mag_u8
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, scale, best_scale)
                best_mag = torch.where(better.unsqueeze(-1), mag_u8, best_mag)
        assert best_scale is not None and best_mag is not None
        codes = (best_mag | neg_bit).view(-1, columns)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = best_scale.view(-1, columns // 16)
    gain = persistent_empty((1,), dtype=torch.float32, device=device)
    gain.copy_((1.0 / global_scale).reshape(1).float())
    return values, scales, gain


def _quantize_nvfp4_blocks(
    rows: int,
    columns: int,
    *,
    device,
    rows_per_chunk: int,
    max_abs: torch.Tensor,
    read_chunk,
    channel_importance: torch.Tensor | None = None,
    _col_weights: torch.Tensor | None = None,
):
    """Pack chunk-dequantized FP32 [chunk, columns] rows into an NVFP4LinearWeight."""
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    values, scales, gain = _quantize_nvfp4_tensors(
        rows, columns, device=device, rows_per_chunk=rows_per_chunk, max_abs=max_abs, read_chunk=read_chunk,
        channel_importance=channel_importance, _col_weights=_col_weights,
    )
    return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty), recipe="nvfp4",
                       global_scale=gain, global_scale_kind="multiplier", allocate=persistent_empty)


@torch.no_grad()
def _nvfp4_draft_head_tensors(
    weight: torch.Tensor,
    *,
    rows_per_chunk: int = 1024,
    alignment: torch.Tensor | None = None,
    channel_scale: torch.Tensor | None = None,
    max_abs: torch.Tensor | None = None,
    channel_importance: torch.Tensor | None = None,
):
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("NVFP4 draft head conversion requires a positive chunk size")
    # Swizzled scales pad rows to 128; a TP4 vocabulary shard holds 38,720.
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.dtype != torch.bfloat16
        or weight.shape[1] % 128
        or weight.shape[0] % 64
        or not weight.is_contiguous()
    ):
        raise ValueError("NVFP4 draft head requires a contiguous BF16 head of 64-aligned rows and 128-aligned columns")
    rows, columns = weight.shape
    col_weights = _validate_channel_importance(channel_importance, columns, weight.device)
    if max_abs is not None:
        if not isinstance(max_abs, torch.Tensor) or max_abs.ndim != 0 or max_abs.device != weight.device:
            raise ValueError("NVFP4 draft head max_abs must be a scalar tensor on the weight device")
        max_abs = max_abs.float()
        if not max_abs.isfinite() or max_abs.item() < 0:
            raise ValueError("transformed NVFP4 draft head weights must be finite")
    if alignment is None and channel_scale is None:
        if max_abs is None:
            max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
            for start in range(0, rows, rows_per_chunk):
                max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
        return _quantize_nvfp4_tensors(
            rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: weight[start:end].float(),
            _col_weights=col_weights,
        )
    from .draft_wsp_realign import transform_weight_chunk, validate_weight_transform

    alignment_t, scale = validate_weight_transform(
        columns, device=weight.device, alignment=alignment, channel_scale=channel_scale,
    )
    if max_abs is None:
        max_abs = torch.zeros((), dtype=torch.float32, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            transformed = transform_weight_chunk(
                weight[start:start + rows_per_chunk], alignment_t=alignment_t, channel_scale=scale,
            )
            max_abs = torch.maximum(max_abs, transformed.abs().amax())
        if not max_abs.isfinite():
            raise ValueError("transformed NVFP4 draft head weights must be finite")
    return _quantize_nvfp4_tensors(
        rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
        read_chunk=lambda start, end: transform_weight_chunk(
            weight[start:end], alignment_t=alignment_t, channel_scale=scale,
        ),
        _col_weights=col_weights,
    )


@torch.no_grad()
def nvfp4_draft_head(
    weight: torch.Tensor,
    *,
    rows_per_chunk: int = 1024,
    channel_importance: torch.Tensor | None = None,
    alignment: torch.Tensor | None = None,
    channel_scale: torch.Tensor | None = None,
    max_abs: torch.Tensor | None = None,
):
    """Quantize a BF16 [vocab, hidden] head or vocabulary shard to NVFP4 for draft proposals.

    E4M3 scales cover 16 values (selected per block to minimize weighted MSE) and one
    amax-derived FP32 gain covers the shard. A proposal distribution only has to be
    the q that generated it, so verification keeps the BF16 head and stays exact.
    Optional export-time ``alignment`` and ``channel_scale`` transforms stream per
    chunk without materializing a dense copy of the vocabulary head. Pass a
    precomputed scalar ``max_abs`` when the caller already reduced transformed
    per-channel maxima for this shard.
    """
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    values, scales, gain = _nvfp4_draft_head_tensors(
        weight,
        rows_per_chunk=rows_per_chunk,
        alignment=alignment,
        channel_scale=channel_scale,
        max_abs=max_abs,
        channel_importance=channel_importance,
    )
    return pack_weight(values, swizzle_block_scale(scales, allocate=persistent_empty), recipe="nvfp4",
                       global_scale=gain, global_scale_kind="multiplier", allocate=persistent_empty)


@torch.no_grad()
def nvfp4_draft_projection(
    weight,
    *,
    rows_per_chunk: int = 1024,
    channel_importance: torch.Tensor | None = None,
):
    """Quantize a BF16, MXFP8, block-FP8, or tensor-FP8 draft projection weight to NVFP4 without full BF16 materialization."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from .block_fp8 import BlockFP8Weight
    from .tensor_fp8 import TensorFP8Weight

    if rows_per_chunk < 1:
        raise ValueError("NVFP4 draft projection conversion requires a positive chunk size")
    if isinstance(weight, torch.Tensor):
        if (weight.ndim != 2 or weight.dtype != torch.bfloat16
                or weight.shape[1] % 128 or weight.shape[0] % 64 or not weight.is_contiguous()):
            raise ValueError(
                "NVFP4 draft projection requires a contiguous BF16 matrix with 64-aligned rows and 128-aligned columns"
            )
        rows, columns = weight.shape
        col_weights = _validate_channel_importance(channel_importance, columns, weight.device)
        max_abs = torch.zeros((), dtype=weight.dtype, device=weight.device)
        for start in range(0, rows, rows_per_chunk):
            max_abs = torch.maximum(max_abs, weight[start:start + rows_per_chunk].abs().amax())
        return _quantize_nvfp4_blocks(
            rows, columns, device=weight.device, rows_per_chunk=rows_per_chunk, max_abs=max_abs,
            read_chunk=lambda start, end: weight[start:end].float(),
            _col_weights=col_weights,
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
        col_weights = _validate_channel_importance(channel_importance, columns, device)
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
            _col_weights=col_weights,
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
        col_weights = _validate_channel_importance(channel_importance, columns, device)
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
            _col_weights=col_weights,
        )
    if isinstance(weight, TensorFP8Weight):
        packed = weight.packed
        vals_fp8 = packed.values
        if vals_fp8.ndim != 2:
            raise ValueError("NVFP4 draft projection requires 2D tensor-FP8 values")
        rows, columns = vals_fp8.shape
        device = vals_fp8.device
        if (
            vals_fp8.dtype != torch.float8_e4m3fn
            or columns % 128
            or rows % 64
            or not vals_fp8.is_contiguous()
            or packed.padded_in_features != columns
            or packed.in_features != columns
        ):
            raise ValueError(
                "NVFP4 draft projection requires contiguous tensor-FP8 storage of 64-aligned rows and 128-aligned columns"
            )
        output_scale = packed.output_scale
        input_scale = weight.input_scale
        if (
            output_scale.dtype != torch.float32
            or output_scale.numel() != 1
            or input_scale.dtype != torch.float32
            or input_scale.numel() != 1
        ):
            raise ValueError("NVFP4 draft projection requires scalar FP32 tensor-FP8 scales")
        out_s = output_scale.reshape(()).to(device=device, dtype=torch.float32)
        in_s = input_scale.reshape(()).to(device=device, dtype=torch.float32)
        if not bool((torch.isfinite(out_s) & (out_s > 0) & torch.isfinite(in_s) & (in_s > 0)).all()):
            raise ValueError("NVFP4 draft projection requires finite positive tensor-FP8 scales")
        # packed.output_scale stores weight_scale * input_scale; divide to recover exact weight_scale.
        weight_scale = out_s / in_s
        if not bool((torch.isfinite(weight_scale) & (weight_scale > 0)).all()):
            raise ValueError("NVFP4 draft projection requires finite positive tensor-FP8 weight scale")
        col_weights = _validate_channel_importance(channel_importance, columns, device)
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            max_abs = torch.maximum(max_abs, vals_fp8[start:end].float().abs().amax() * weight_scale)
        return _quantize_nvfp4_blocks(
            rows,
            columns,
            device=device,
            rows_per_chunk=rows_per_chunk,
            max_abs=max_abs,
            read_chunk=lambda start, end: vals_fp8[start:end].float() * weight_scale,
            _col_weights=col_weights,
        )
    raise ValueError(
        "NVFP4 draft projection requires BF16, MXFP8LinearWeight, BlockFP8Weight, or TensorFP8Weight; "
        f"got {type(weight).__name__}"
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
