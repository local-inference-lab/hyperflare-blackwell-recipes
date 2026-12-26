# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fit and fold draft-only projections before block-16 NVFP4 packing.

Use paired rows at the actual linear input, after any normalization. Fit each
auxiliary tap separately for a split fc, or fit the concatenated input for a
joint fc. For an embedding/hidden eh_proj, transform just the hidden columns.
Never replace a shared target norm or lm_head with the draft copy, and do not
smooth a draft norm whose output feeds additional uncompensated consumers (such
as a selector or recursive draft hidden state). Single-consumer draft norms
(for example DSpark draft norms before a draft head, or hidden-branch norms
before eh_proj) can fold channel scales directly.

For TP-sharded vocabulary heads, ``realign_nvfp4_draft_head`` computes local
per-shard maxima with ``channel_absmax(..., alignment=...)``, reduces the
elementwise maximum across ranks when a process group is provided, derives
identical scales with ``compute_smoothquant_scales`` and ``fold_norm_scale``,
and streams ``alignment`` and ``channel_scale`` directly into
``vocabulary.nvfp4_draft_head`` without materializing a dense copy of the
vocabulary weight.

Only the existing norm and packed projection belong in the prepared model. The
folds are algebraic identities for the explicit map, not a guarantee of
recovering reference states or preserving logits through rounding and
quantization.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DraftHeadCalibration:
    """Paired post-norm calibration states and hyperparameters for draft-head folding."""

    quantized: torch.Tensor
    reference: torch.Tensor
    ridge: float = 0.01
    alpha: float = 0.5
    sha256: str = ""


def _check(value: torch.Tensor, name: str, ndim: int = 2) -> None:
    if (
        value.ndim != ndim
        or not value.numel()
        or value.dtype
        not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
    ):
        raise ValueError(f"{name} must be a nonempty rank-{ndim} floating-point tensor")
    # Avoid a vocabulary-sized boolean temporary for a head or its folded copy.
    low, high = torch.aminmax(value)
    if not (low.isfinite() & high.isfinite()):
        raise ValueError(f"{name} must be finite")


def _check_chunk_size(rows_per_chunk: int) -> None:
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be a positive integer")


def _channel_max(value: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(value, dim=0)
    return torch.maximum(-low, high).double()


def _parse_safetensors_metadata(raw_bytes: bytes) -> dict[str, object]:
    header_len = int.from_bytes(raw_bytes[:8], "little")
    header = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    metadata = header.get("__metadata__")
    return metadata if isinstance(metadata, dict) else {}


def _parse_scalar(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, object],
    key: str,
    default: float,
) -> float:
    in_tensors = key in tensors
    in_metadata = key in metadata
    if in_tensors and in_metadata:
        raise ValueError(
            f"draft head calibration defines {key!r} in both tensors and __metadata__"
        )
    if in_tensors:
        tensor = tensors[key]
        if tensor.ndim != 0 or tensor.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                f"draft head calibration {key!r} must be a 0D floating-point tensor"
            )
        return float(tensor.item())
    if in_metadata:
        raw = metadata[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                f"draft head calibration __metadata__[{key!r}] must be a float string"
            )
        try:
            return float(raw)
        except ValueError as error:
            raise ValueError(
                f"draft head calibration __metadata__[{key!r}] must be a float string, got {raw!r}"
            ) from error
    return default


@torch.no_grad()
def load_draft_head_calibration(
    path: str | Path,
    *,
    device: torch.device | str | None = None,
) -> DraftHeadCalibration:
    """Load and validate a safetensors draft-head calibration artifact.

    Requires 2-D floating-point ``quantized_states`` and ``reference_states``
    tensors. Optional ``ridge`` (default ``0.01``) and ``alpha`` (default
    ``0.5``) hyperparameters may be encoded either as 0-D floating-point
    tensors or as float strings in safetensors header ``__metadata__`` (defining
    the same key in both fails closed).
    """
    from safetensors.torch import load as load_safetensors

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"draft head calibration file does not exist: {resolved.name}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    tensors = load_safetensors(raw_bytes)
    metadata = _parse_safetensors_metadata(raw_bytes)
    allowed = {"quantized_states", "reference_states", "ridge", "alpha"}
    unexpected = sorted(set(tensors) - allowed)
    if unexpected:
        raise ValueError(f"unexpected draft head calibration tensor keys: {unexpected}")
    missing = sorted({"quantized_states", "reference_states"} - set(tensors))
    if missing:
        raise ValueError(f"draft head calibration missing required tensors: {missing}")

    quantized = tensors["quantized_states"]
    reference = tensors["reference_states"]
    ridge = _parse_scalar(tensors, metadata, "ridge", 0.01)
    alpha = _parse_scalar(tensors, metadata, "alpha", 0.5)
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _check(quantized, "quantized states")
    _check(reference, "reference states")
    if quantized.shape != reference.shape:
        raise ValueError(
            "paired states must have the same [rows, channels] shape and device"
        )
    if device is not None:
        target_device = torch.device(device)
        quantized = quantized.to(device=target_device)
        reference = reference.to(device=target_device)
    return DraftHeadCalibration(
        quantized=quantized,
        reference=reference,
        ridge=ridge,
        alpha=alpha,
        sha256=digest,
    )


@torch.no_grad()
def fit_wsp_alignment(
    quantized: torch.Tensor,
    reference: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Fit the FP64 row map A from dequantized target X to reference Y.

    Minimize ||X A - Y||_F^2 / rows + ridge * ||A - I||_F^2. The identity
    prior leaves unobserved directions unchanged. With zero ridge, use the
    minimum-norm correction at numerical rank.
    """
    if isinstance(ridge, bool) or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    _check(quantized, "quantized states")
    _check(reference, "reference states")
    if quantized.shape != reference.shape or quantized.device != reference.device:
        raise ValueError(
            "paired states must have the same [rows, channels] shape and device"
        )

    x, y = quantized.double(), reference.double()
    penalty = float(ridge) * x.shape[0]
    if not math.isfinite(penalty):
        raise ValueError("ridge * rows must be finite")

    # Solve for A - I without squaring the condition number in X.T @ X.
    u, singular, vh = torch.linalg.svd(x, full_matrices=False)
    if penalty:
        gain = singular / (singular.square() + penalty)
    else:
        cutoff = singular[0] * max(x.shape) * torch.finfo(x.dtype).eps
        gain = torch.where(singular > cutoff, singular.reciprocal(), 0.0)
    alignment = vh.T @ (gain[:, None] * (u.T @ (y - x)))
    alignment.diagonal().add_(1)
    _check(alignment, "alignment")
    return alignment


@torch.no_grad()
def validate_weight_transform(
    columns: int,
    *,
    device: torch.device,
    alignment: torch.Tensor | None = None,
    channel_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate optional streaming alignment and per-channel scales for a weight matrix."""
    alignment_t = None
    if alignment is not None:
        _check(alignment, "alignment")
        if alignment.shape != (columns, columns) or alignment.device != device:
            raise ValueError(
                "alignment must be square on the weight input channels and device"
            )
        alignment_t = alignment.double().T

    scale = None
    if channel_scale is not None:
        _check(channel_scale, "channel scale", 1)
        if channel_scale.shape != (columns,) or channel_scale.device != device:
            raise ValueError(
                "channel scale must match weight input channels and device"
            )
        if channel_scale.amin().item() <= 0:
            raise ValueError("channel scale must be strictly positive")
        scale = channel_scale.double()

    return alignment_t, scale


@torch.no_grad()
def _transform_weight_chunk_fp64(
    chunk: torch.Tensor,
    *,
    alignment_t: torch.Tensor | None = None,
    channel_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = chunk.double()
    if alignment_t is not None:
        rows = rows @ alignment_t
    if channel_scale is not None:
        rows = rows * channel_scale
    return rows


@torch.no_grad()
def transform_weight_chunk(
    chunk: torch.Tensor,
    *,
    alignment_t: torch.Tensor | None = None,
    channel_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply validated FP64 alignment and channel scaling to one row chunk, returning FP32.

    Callers validate finiteness once across the pass-1 max reduction instead of
    synchronizing per chunk.
    """
    return _transform_weight_chunk_fp64(
        chunk, alignment_t=alignment_t, channel_scale=channel_scale
    ).float()


@torch.no_grad()
def channel_absmax(
    weight: torch.Tensor,
    *,
    alignment: torch.Tensor | None = None,
    rows_per_chunk: int = 1024,
) -> torch.Tensor:
    """Compute FP64 per-input-channel maxima of ``weight`` (or ``weight @ alignment.T``).

    Streams ``rows_per_chunk`` rows at a time without materializing a dense
    transformed copy. Reduce local shard maxima with elementwise max across
    tensor-parallel ranks before computing SmoothQuant scales.
    """
    _check_chunk_size(rows_per_chunk)
    _check(weight, "weight")
    alignment_t, _ = validate_weight_transform(
        weight.size(1), device=weight.device, alignment=alignment
    )
    maximum = torch.zeros(weight.size(1), dtype=torch.float64, device=weight.device)
    for start in range(0, weight.size(0), rows_per_chunk):
        chunk = _transform_weight_chunk_fp64(
            weight[start : start + rows_per_chunk], alignment_t=alignment_t
        )
        maximum = torch.maximum(maximum, _channel_max(chunk))
    _check(maximum, "channel absmax", 1)
    return maximum


@torch.no_grad()
def compute_smoothquant_scales(
    activations: torch.Tensor,
    weight_max: torch.Tensor,
    *,
    alpha: float,
) -> torch.Tensor:
    """Compute FP64 per-channel SmoothQuant scales from activations and weight maxima.

    For ``s = max(abs(X))**alpha / weight_max**(1 - alpha)``, leave channels
    with a maximum at or below the draft packer's 1e-8 floor at 1.0. Pass
    TP-reduced global ``weight_max`` so every rank computes the same scale.
    """
    if isinstance(alpha, bool) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _check(activations, "activations")
    _check(weight_max, "weight max", 1)
    if (
        weight_max.numel() != activations.size(1)
        or weight_max.device != activations.device
    ):
        raise ValueError(
            "weight max and activations must share input channels and device"
        )
    if weight_max.amin().item() < 0:
        raise ValueError("weight max must be nonnegative")

    x = _channel_max(activations)
    w = weight_max.double()
    active = (x > 1e-8) & (w > 1e-8)
    scale = torch.ones_like(x)
    scale[active] = x[active].pow(alpha) / w[active].pow(1 - alpha)
    _check(scale, "channel scale", 1)
    return scale


@torch.no_grad()
def fold_norm_scale(
    norm_weight: torch.Tensor,
    channel_scale: torch.Tensor,
    *,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Fold per-channel scales into a bias-free norm gain in its original dtype.

    Use ``zero_centered=False`` for multiplicative gains ``w`` (returns
    ``w / scale``) and ``zero_centered=True`` for ``1 + w`` RMSNorm gains
    (returns ``(1 + w) / scale - 1``). Zero-centered folding requires FP32 or
    FP64 ``norm_weight`` because casting ``(1 + w) / scale - 1`` back to BF16
    or FP16 suffers catastrophic cancellation near ``-1.0`` on large-scale
    outlier channels.
    """
    if not isinstance(zero_centered, bool):
        raise ValueError("zero_centered must be a bool")
    _check(norm_weight, "norm weight", 1)
    if zero_centered and norm_weight.dtype in (torch.bfloat16, torch.float16):
        raise ValueError(
            "zero_centered norm folding requires FP32 or FP64 norm weights to avoid cancellation near -1"
        )
    _, scale = validate_weight_transform(
        norm_weight.numel(), device=norm_weight.device, channel_scale=channel_scale
    )
    if zero_centered:
        folded = ((1.0 + norm_weight.double()) / scale - 1.0).to(norm_weight.dtype)
    else:
        folded = (norm_weight.double() / scale).to(norm_weight.dtype)
    _check(folded, "folded norm weight", 1)
    return folded


@torch.no_grad()
def realign_nvfp4_draft_head(
    norm_weight: torch.Tensor,
    head_weight: torch.Tensor,
    calibration: DraftHeadCalibration,
    *,
    group=None,
    rows_per_chunk: int = 1024,
) -> tuple[torch.Tensor, object]:
    """Fit WSP + SmoothQuant on a multiplicative draft norm and pack its sole NVFP4 head.

    When ``group`` is provided, reduces per-shard ``channel_absmax`` with
    elementwise max across tensor-parallel ranks so every rank folds identical
    channel scales into its replicated draft norm weight before streaming
    ``head_weight`` into ``vocabulary.nvfp4_draft_head``.
    """
    from .vocabulary import nvfp4_draft_head

    alignment = fit_wsp_alignment(
        calibration.quantized, calibration.reference, ridge=calibration.ridge
    )
    local_max = channel_absmax(
        head_weight, alignment=alignment, rows_per_chunk=rows_per_chunk
    )
    if group is not None:
        use_cpu = (
            hasattr(dist, "get_backend")
            and dist.is_initialized()
            and dist.get_backend(group) == "gloo"
        )
        reduced = local_max.clone().cpu() if use_cpu else local_max.clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.MAX, group=group)
        weight_max = reduced.to(device=head_weight.device)
    else:
        weight_max = local_max
    scale = compute_smoothquant_scales(
        calibration.quantized, weight_max, alpha=calibration.alpha
    )
    folded_norm = fold_norm_scale(norm_weight, scale)
    # Because scale > 0 is row-invariant and FP64->FP32 rounding is monotone on
    # nonnegative magnitudes, (local_max * scale).float().amax() equals the
    # pass-1 scalar max_abs bit-for-bit, avoiding a redundant full-vocab GEMM.
    shard_max_abs = (local_max * scale.double()).float().amax()
    packed_head = nvfp4_draft_head(
        head_weight,
        rows_per_chunk=rows_per_chunk,
        alignment=alignment,
        channel_scale=scale,
        max_abs=shard_max_abs,
    )
    return folded_norm, packed_head
