# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in byte-saving weight formats for Hy4.1-flash: MXFP8 SWA kv_b and host embedding.

These are the three load-time levers the community Hy4-flash recipe uses that the
serving default does not: each is opt-in.  Two are lossless, one is NOT:

* Host-mapped embed_tokens is bit-exact vs the default (unpack/reference verified
  on int16 patterns, -0.0, subnormals, inf, NaN).
* **MXFP8 SWA kv_b is LOSSY** (FP16 weights rounded to E4M3 with E8M0 block
  scales, ~2.65% rel. weight error before any capability effect).  It trades bits
  for error and is therefore an explicit opt-in CLI flag
  (``--swa-kv-quantization mxfp8``, default off) whose help string tells the
  operator to gate on KLD before promoting — the same instrument that parked the
  dense-NVFP4 core.  Do not describe it as "preserves the default numerics".

* MXFP8 SWA ``kv_b_proj``: the 30 sliding-window ``kv_b_proj`` FP16 matrices are
  packed as E4M3 values with E8M0 K/32 block scales at load time.  On SM120/121
  ``BatchedQuantizedProjection`` runs the per-head absorption/expansion with
  b12x's ``gemm.bmm`` MXFP8 kernel (qualified geometries N-major ``(192, 512)``
  and K-major ``(512, 256)``).  ``dequantize_mxfp8_weight`` and
  ``split_mxfp8_kv_b`` are the CPU-usable torch reference.
* Host-mapped ``embed_tokens``: park the 708 MiB BF16 table in device-visible
  mapped host memory through ``core_storage.host_allocate`` (or
  ``MappedHostAllocation``) and gather rows with
  :class:`hyperflare_recipes.components.host_embedding.HostRowGather`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Public option sets for the recipe parameter declaration.
SWA_KV_QUANTIZATION_CHOICES = ("mxfp8",)
# b12x's MXFP8 BMM (`BatchedQuantizedProjection`) requires SM120/SM121
# (RTX PRO 6000 Blackwell); recipe validation should reject the flag on any
# other GPU capability.
MXFP8_SWA_KV_SM_CAPABILITIES = ((12, 0), (12, 1))

EMBED_TOKENS_ROWS = 120_832
EMBED_TOKENS_HIDDEN = 3072

# ---------------------------------------------------------------------------
# MXFP8 packing for sliding-window kv_b_proj weights
# ---------------------------------------------------------------------------

_MXFP8_SCALE_VEC_SIZE = 32
_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


@dataclass(frozen=True)
class Mxfp8Weight:
    """CPU-usable MXFP8 matrix container matching b12x's packed-weight fields.

    On CUDA the loader returns ``b12x.gemm.blockscaled.MXFP8LinearWeight``; this
    container carries the same compact planes for CPU parity tests and mirrors
    ``shape``/``device``/``weight.values``/``weight.scale_rows`` accessors.
    """

    values: torch.Tensor  # [N, K] float8_e4m3fn
    scale_rows: torch.Tensor  # [N, K // 32] uint8 (E8M0)
    out_features: int
    in_features: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def weight(self) -> "Mxfp8Weight":
        return self


def quantize_bf16_to_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(values_fp8[N,K], scales_u8[N,K/32])`` for a finite BF16 matrix.

    Uses the same OCP MXFP8 rule as ``b12x.gemm._shared.wo_mxfp8._scale_u8_from_max_abs``
    and the recipe's existing EXL3 dense path: E8M0 scale is
    ``ceil(log2(block_absmax / 448))``, values clamp to +-448 before E4M3
    conversion.  All-zero blocks encode scale byte 127 (2^0) with zero values,
    matching ``b12x``'s ``_scale_u8_from_max_abs``.
    """
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise ValueError(
            "MXFP8 packing requires a 2D BF16 matrix, got "
            f"{weight.dtype} {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or cols <= 0 or cols % _MXFP8_SCALE_VEC_SIZE:
        raise ValueError(
            f"MXFP8 packing requires positive rows and 32-aligned columns, got {(rows, cols)}")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("MXFP8 packing requires finite BF16 weights")
    blocked = weight.to(torch.float32).reshape(rows, cols // _MXFP8_SCALE_VEC_SIZE, _MXFP8_SCALE_VEC_SIZE)
    max_abs = blocked.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0, max_abs / _FP8_E4M3_MAX, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe)).clamp(-127, 127)
    scale_u8 = (exponent + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(max_abs), exponent.to(torch.int32))
    quant = (blocked / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    values = quant.to(torch.float8_e4m3fn).reshape(rows, cols).contiguous()
    return values, scale_u8.contiguous()


def _decode_e8m0_scales(scales: torch.Tensor) -> torch.Tensor:
    """E8M0 byte -> FP32 power-of-two scale (byte 0 is 2^-127, 127 is 2^0)."""
    if scales.dtype == torch.uint8:
        exponent = scales.to(torch.int32) - 127
    elif scales.dtype == torch.float8_e8m0fnu:
        exponent = scales.view(torch.uint8).to(torch.int32) - 127
    else:
        raise ValueError(f"MXFP8 scales must be uint8 or float8_e8m0fnu, got {scales.dtype}")
    return torch.ldexp(torch.ones(exponent.shape, dtype=torch.float32, device=scales.device), exponent)


def dequantize_mxfp8_rows(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode ``values_fp8[N,K]`` + ``scales[N,K/32]`` to FP32 ``[N,K]``."""
    if values.dtype == torch.uint8:
        values = values.view(torch.float8_e4m3fn)
    if values.ndim != 2 or values.dtype != torch.float8_e4m3fn:
        raise ValueError(f"MXFP8 values must be 2D float8_e4m3fn, got {values.dtype} {tuple(values.shape)}")
    rows, cols = int(values.shape[0]), int(values.shape[1])
    if cols % _MXFP8_SCALE_VEC_SIZE:
        raise ValueError(f"MXFP8 values width must be 32-aligned, got {cols}")
    if scales.ndim == 3 and int(scales.shape[0]) == 1:
        scales = scales[0]
    if tuple(scales.shape) != (rows, cols // _MXFP8_SCALE_VEC_SIZE):
        raise ValueError(
            f"MXFP8 scales must be {(rows, cols // _MXFP8_SCALE_VEC_SIZE)}, got {tuple(scales.shape)}")
    factors = _decode_e8m0_scales(scales)
    return (values.to(torch.float32).reshape(rows, -1, _MXFP8_SCALE_VEC_SIZE)
            * factors.unsqueeze(-1)).reshape(rows, cols)


@dataclass(frozen=True)
class PackedKvBProjection:
    """Serving-side wrapper for a packed sliding-window ``kv_b_proj`` weight.

    A dataclass so Ignition's ``declared_views`` manifest walker traverses its
    ``packed`` weight (a b12x ``MXFP8LinearWeight`` or the CPU ``Mxfp8Weight``)
    and classifies the values and scale planes as stored weight bytes.  It
    delegates the b12x fields (``weight``/``out_features``/``in_features``
    /``shape``) and provides the ``view(...)[:, :192]`` split that
    ``model.static_layer_weights`` calls on every ``kv_b_proj``.  Slices return
    marker halves; the decoder derives the real ``(values, scales)`` per-head
    pairs from this wrapper with :func:`split_mxfp8_kv_b` rather than trusting
    the marker's shape.
    """

    packed: object
    heads: int

    @property
    def weight(self):
        inner = getattr(self.packed, "weight", self.packed)
        return inner

    @property
    def out_features(self) -> int:
        return int(self.packed.out_features)

    @property
    def in_features(self) -> int:
        return int(self.packed.in_features)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        device = getattr(self.packed, "device", None)
        if device is not None:
            return device
        inner = getattr(self.packed, "weight", None)
        if inner is not None and isinstance(getattr(inner, "values", None), torch.Tensor):
            return inner.values.device
        raise AttributeError("packed kv_b_proj has no device")

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if len(shape) != 3 or int(shape[0]) != self.heads:
            raise ValueError(f"packed kv_b_proj view must be [heads, 448, 512], got {shape}")
        return _PackedKvBHeadsView(self)


class _PackedKvBHeadsView:
    def __init__(self, owner: PackedKvBProjection):
        self.owner = owner

    def __getitem__(self, item):
        if not isinstance(item, tuple) or len(item) != 2 or item[0] != slice(None):
            raise IndexError("packed kv_b_proj view only supports [:, slice]")
        sl = item[1]
        if not isinstance(sl, slice) or sl.step not in (None, 1):
            raise IndexError(f"unsupported packed kv_b_proj slice {sl!r}")
        start = 0 if sl.start is None else sl.start
        stop = 448 if sl.stop is None else sl.stop
        if (start, stop) == (0, 192):
            return PackedKvBHalf(self.owner, kind="key")
        if (start, stop) == (192, 448):
            return PackedKvBHalf(self.owner, kind="value")
        raise IndexError(f"unsupported packed kv_b_proj slice {sl!r}")


class PackedKvBHalf:
    """Marker half returned by slicing a packed kv_b_proj view."""

    def __init__(self, owner: PackedKvBProjection, *, kind: str):
        self.owner = owner
        self.kind = kind

    def contiguous(self) -> "PackedKvBHalf":
        return self

    def transpose(self, *dims) -> "PackedKvBHalf":
        return self


def is_packed_mxfp8_weight(weight) -> bool:
    """True when ``weight`` is a packed MXFP8 matrix (CPU container or b12x packed weight)."""
    if isinstance(weight, (Mxfp8Weight, PackedKvBProjection)):
        return True
    if isinstance(weight, torch.Tensor):
        return False
    inner = getattr(weight, "weight", None)
    return inner is not None and hasattr(inner, "values") and hasattr(inner, "scale_mma")


def mxfp8_parts(weight) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(values, scale_rows)`` for any supported packed MXFP8 weight."""
    if isinstance(weight, Mxfp8Weight):
        return weight.values, weight.scale_rows
    if isinstance(weight, PackedKvBProjection):
        weight = weight.packed
    inner = getattr(weight, "weight", None)
    if inner is not None and hasattr(inner, "values") and hasattr(inner, "scale_rows"):
        values = inner.values
        scales = inner.scale_rows
        if scales is None:
            from b12x.quantization.mxfp8 import materialize_mxfp8_scale_rows

            scales = materialize_mxfp8_scale_rows(inner)
        return values, scales
    raise TypeError(f"expected a packed MXFP8 weight, got {type(weight).__name__}")


def dequantize_mxfp8_weight(weight, *, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """Dequantize a packed MXFP8 weight to ``dtype`` for reference/oracle paths."""
    values, scales = mxfp8_parts(weight)
    out = dequantize_mxfp8_rows(values, scales)
    if device is not None:
        out = out.to(device=device)
    return out.to(dtype=dtype)


def pack_mxfp8_weight(weight: torch.Tensor, *, allocate=None):
    """Pack a BF16 matrix as MXFP8 for serving.

    On CUDA this returns b12x's persistent ``MXFP8LinearWeight`` (values plus
    retained row scales and swizzled MMA scales).  On CPU it returns the
    reference :class:`Mxfp8Weight` container carrying the compact planes.
    """
    values, scales = quantize_bf16_to_mxfp8(weight)
    rows, cols = int(values.shape[0]), int(values.shape[1])
    if weight.is_cuda:
        from b12x.gemm.blockscaled import pack_weight
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        packed = pack_weight(values, scales, recipe="mxfp8", allocate=allocate,
                             retain_scale_rows=True)
        inner = getattr(packed, "weight", packed)
        for plane in (getattr(inner, "values", None), getattr(inner, "scale_rows", None),
                      getattr(inner, "scale_mma", None)):
            if isinstance(plane, torch.Tensor):
                record_numeric_tensor(plane)
        return packed
    return Mxfp8Weight(values=values, scale_rows=scales,
                       out_features=rows, in_features=cols)


def is_packed_mxfp8_rhs(weight) -> bool:
    """True when ``weight`` is a packed MXP8 BMM operand pair ``(values, scales)``."""
    return (isinstance(weight, tuple) and len(weight) == 2
            and all(isinstance(part, torch.Tensor) for part in weight)
            and weight[0].dtype == torch.float8_e4m3fn
            and weight[1].dtype in (torch.uint8, torch.float8_e8m0fnu))


def absorbed_query_mxfp8(q_nope: torch.Tensor, key_half) -> torch.Tensor:
    """Torch reference for MXFP8 ``kv_b_proj[:192]`` query absorption.

    ``key_half`` is the split key pair ``(values [H,192,512], scales [H,192,16])``.
    Mirrors ``decoder.absorbed_query`` on the dequantized key half.
    """
    values, scales = key_half
    key = dequantize_mxfp8_rows(
        values.reshape(-1, values.shape[-1]),
        scales.reshape(-1, scales.shape[-1]),
    ).reshape(values.shape)
    return torch.einsum("rhd,hdk->rhk", q_nope.float(), key.float()).to(torch.bfloat16)


def expand_values_mxfp8(latent_out: torch.Tensor, value_half) -> torch.Tensor:
    """Torch reference for MXFP8 ``kv_b_proj[192:]`` value expansion.

    ``value_half`` is the split value pair ``(values [H,256,512], scales [H,256,16])``.
    Mirrors ``decoder.expand_values`` on the dequantized value half.
    """
    values, scales = value_half
    value = dequantize_mxfp8_rows(
        values.reshape(-1, values.shape[-1]),
        scales.reshape(-1, scales.shape[-1]),
    ).reshape(values.shape)
    return torch.einsum("rhk,hvk->rhv", latent_out.float(), value.float()).to(torch.bfloat16)


def split_mxfp8_kv_b(weight, heads: int):
    """Split packed interleaved ``kv_b_proj`` ``[H*(192+256), 512]`` into per-head halves.

    Returns ``((key_values, key_scales), (value_values, value_scales))`` with
    ``key_*`` shaped ``[H, 192, 512]`` / ``[H, 192, 16]`` (N-major BMM operand)
    and ``value_*`` shaped ``[H, 256, 512]`` / ``[H, 256, 16]`` (K-major).
    """
    values, scales = mxfp8_parts(weight)
    rows, cols = int(values.shape[0]), int(values.shape[1])
    expected = int(heads) * (192 + 256)
    if rows != expected or cols != 512:
        raise ValueError(
            f"packed kv_b_proj must be [{expected}, 512] for {heads} heads, got {(rows, cols)}")
    if scales.ndim == 3 and int(scales.shape[0]) == 1:
        scales = scales[0]
    values = values.reshape(heads, 192 + 256, 512)
    scales = scales.reshape(heads, 192 + 256, 512 // _MXFP8_SCALE_VEC_SIZE)
    key = (values[:, :192], scales[:, :192])
    value = (values[:, 192:], scales[:, 192:])
    return key, value


def mxfp8_resident_bytes(rows: int, cols: int) -> int:
    """Resident bytes of b12x ``MXFP8LinearWeight``: values + row scales + swizzled scales."""
    if cols % 32 or rows % 128 or cols % 128:
        # Swizzled MMA scale storage pads the row and column grids to 128.
        padded_rows = (rows + 127) // 128 * 128
        padded_cols = (cols + 127) // 128 * 128
    else:
        padded_rows, padded_cols = rows, cols
    values = rows * cols
    scale_rows = rows * (cols // 32)
    scale_mma = 32 * 4 * (padded_rows // 128) * 4 * (padded_cols // 128)
    return values + scale_rows + scale_mma


def swa_kv_mxfp8_savings(*, layers: int = 30, heads: int = 64, cols: int = 512) -> int:
    """Resident bytes saved by MXFP8-packing the sliding-window ``kv_b_proj`` weights."""
    rows = heads * (192 + 256)
    bf16 = rows * cols * 2
    return max(0, layers * (bf16 - mxfp8_resident_bytes(rows, cols)))


def mxfp8_bmm_kernel_available(device=None) -> bool:
    """True when the installed b12x exposes the SM120/121 MXFP8 BMM kernel."""
    try:
        from b12x import gemm

        return bool(gemm.is_bmm_supported(device))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Host-mapped embedding helper
# ---------------------------------------------------------------------------

HOST_EMBEDDED_ATTR = "_hy41_host_embedded"
HOST_EMBEDDING_OWNER_ATTR = "_hy41_host_embedding_owner"


def embed_tokens_bytes(rows: int = EMBED_TOKENS_ROWS, hidden: int = EMBED_TOKENS_HIDDEN) -> int:
    return rows * hidden * 2


def park_embedding_on_host(tensor: torch.Tensor, device: torch.device, *, host_allocator=None):
    """Copy a BF16 embedding table into device-visible mapped host memory.

    Returns ``(device_view, owner)``.  When ``host_allocator`` is given (the
    ``core_storage.host_allocate`` passed to the loader), the region is owned
    by core storage; otherwise a standalone ``MappedHostAllocation`` owns it.
    """
    if host_allocator is not None:
        region = host_allocator("embed_tokens.weight", tuple(tensor.shape), tensor.dtype)
        region.device_view.copy_(tensor)
        return region.device_view, region
    if device.type != "cuda":
        raise ValueError("host-mapped embedding requires a CUDA device or an explicit host allocator")
    from ignition.preparation.storage_views import MappedHostAllocation

    owner = MappedHostAllocation(tuple(tensor.shape), tensor.dtype, device)
    owner.device_view.copy_(tensor)
    return owner.device_view, owner


def mark_host_embedded(tensor: torch.Tensor, owner=None) -> torch.Tensor:
    """Tag a device-view tensor so the decoder can choose the host row gather."""
    setattr(tensor, HOST_EMBEDDED_ATTR, True)
    setattr(tensor, HOST_EMBEDDING_OWNER_ATTR, owner)
    return tensor


def is_host_embedded(tensor: object) -> bool:
    return bool(getattr(tensor, HOST_EMBEDDED_ATTR, False))


def host_embedding_gather(table: torch.Tensor, *, rows: int):
    """Build the ``HostRowGather`` a decoder uses for a host-mapped embedding table."""
    from hyperflare_recipes.components.host_embedding import HostRowGather

    return HostRowGather(table, rows=rows)


class HostEmbeddingLookup:
    """Drop-in for ``PreparedEmbedding`` backed by a host-mapped BF16 table.

    Same ``(token_ids=, num_rows=)`` call contract and zero-inactive-rows
    semantics as ``components.embedding.PreparedEmbedding``, but rows are read
    from device-visible mapped host memory through ``HostRowGather``, so the
    708 MiB table never resides in VRAM.  Works on CPU (the gather has a CPU
    branch) for parity tests.
    """

    def __init__(self, table: torch.Tensor, *, rows: int):
        if not is_host_embedded(table):
            raise ValueError("HostEmbeddingLookup requires a table tagged by mark_host_embedded")
        self.table = table
        self.rows = int(rows)
        self.gather = host_embedding_gather(table, rows=self.rows)

    def functional(self, *, session, dynamic_inputs: bool = True):
        del session, dynamic_inputs
        return self

    def __call__(self, ids: torch.Tensor | None = None, *, token_ids: torch.Tensor | None = None,
                 num_rows: torch.Tensor | None = None) -> torch.Tensor:
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        if ids is None:
            raise ValueError("HostEmbeddingLookup requires token IDs")
        return self.gather(ids, num_rows)


def prepare_embedding(weight: torch.Tensor, ids: torch.Tensor, output: torch.Tensor, *, session,
                      name: str, num_rows=None):
    """Select the embedding backend: ``HostEmbeddingLookup`` for host-mapped tables.

    Otherwise constructs the normal device ``PreparedEmbedding``.  This is the
    one call site a decoder needs to swap to enable ``--host-embedding``.
    """
    if is_host_embedded(weight):
        return HostEmbeddingLookup(weight, rows=int(ids.numel())).functional(session=session)
    from hyperflare_recipes.components.embedding import PreparedEmbedding

    return PreparedEmbedding(weight, ids, output, session=session, name=name, num_rows=num_rows)


__all__ = [
    "EMBED_TOKENS_HIDDEN",
    "EMBED_TOKENS_ROWS",
    "HOST_EMBEDDED_ATTR",
    "HostEmbeddingLookup",
    "MXFP8_SWA_KV_SM_CAPABILITIES",
    "Mxfp8Weight",
    "PackedKvBHalf",
    "PackedKvBProjection",
    "SWA_KV_QUANTIZATION_CHOICES",
    "absorbed_query_mxfp8",
    "dequantize_mxfp8_rows",
    "dequantize_mxfp8_weight",
    "embed_tokens_bytes",
    "expand_values_mxfp8",
    "is_host_embedded",
    "is_packed_mxfp8_rhs",
    "is_packed_mxfp8_weight",
    "mark_host_embedded",
    "mxfp8_bmm_kernel_available",
    "mxfp8_parts",
    "mxfp8_resident_bytes",
    "pack_mxfp8_weight",
    "park_embedding_on_host",
    "prepare_embedding",
    "quantize_bf16_to_mxfp8",
    "split_mxfp8_kv_b",
    "swa_kv_mxfp8_savings",
]
