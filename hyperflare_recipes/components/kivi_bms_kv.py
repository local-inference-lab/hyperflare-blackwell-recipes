# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed KIVI 3-bit KV cache quantization with SealKV Block-Mean Subtraction (BMS).

Each flushed ``block_size``-token block (default 64) stores:

- **Keys**: per-channel asymmetric 3-bit quantization along the sequence block after
  subtracting a quantized per-channel block mean (BMS), eliminating channel DC bias
  before 3-bit range coding.
- **Values**: per-token asymmetric 3-bit quantization along ``head_dim`` (in groups of
  ``value_group_size``) after subtracting the same per-channel block mean along the
  sequence block, removing cross-token channel offsets from per-token value residuals.
- **Bit packing**: exact 8-values-to-3-bytes (24-bit) packing with zero wasted bits
  (3.000 bits/element for codes), plus compact FP16 scales/zero-points and SealKV
  INT4 offset-binary (or FP16) block-mean records.
- **Streaming residual buffer**: recent tokens stay in BF16 and flush in exact
  ``block_size`` increments so incremental token-by-token append matches batch
  quantization bit-for-bit.
- **Self-speculative verification**: ``coda_verify_draft_logits`` verifies tokens
  drafted from a quantized VRAM cache against exact target logits from lossless host
  or BF16 KV storage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    _HAS_TRITON = False


KIVI_BMS_BITS = 3
KIVI_BMS_QMAX = (1 << KIVI_BMS_BITS) - 1  # 7
KIVI_BMS_DEFAULT_BLOCK_SIZE = 64
KIVI_BMS_DEFAULT_RESIDUAL_LENGTH = 64
KIVI_BMS_DEFAULT_MEAN_BITS = 4
KIVI_BMS_DEFAULT_VALUE_GROUP_SIZE = 64
_NVFP4_BLOCK_SIZE = 16
_GIB = 1 << 30


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@dataclass(frozen=True)
class KiviBmsConfig:
    """Configuration for packed KIVI 3-bit + SealKV BMS KV cache compression."""

    block_size: int = KIVI_BMS_DEFAULT_BLOCK_SIZE
    residual_length: int = KIVI_BMS_DEFAULT_RESIDUAL_LENGTH
    value_group_size: int | None = KIVI_BMS_DEFAULT_VALUE_GROUP_SIZE
    bms_mean_bits: Literal[4, 16] = KIVI_BMS_DEFAULT_MEAN_BITS
    sink_tokens: int = 0
    enable_bms: bool = True

    def __post_init__(self) -> None:
        if type(self.block_size) is not int or self.block_size <= 0 or self.block_size % 8 != 0:
            raise ValueError(
                f"block_size must be a positive multiple of 8, got {self.block_size!r}"
            )
        if type(self.residual_length) is not int or self.residual_length < 0:
            raise ValueError(
                f"residual_length must be a non-negative integer, got {self.residual_length!r}"
            )
        if self.value_group_size is not None and (
            type(self.value_group_size) is not int
            or self.value_group_size <= 0
            or self.value_group_size % 8 != 0
        ):
            raise ValueError(
                f"value_group_size must be None or a positive multiple of 8, got {self.value_group_size!r}"
            )
        if self.bms_mean_bits not in (4, 16):
            raise ValueError(
                f"bms_mean_bits must be 4 or 16, got {self.bms_mean_bits!r}"
            )
        if type(self.sink_tokens) is not int or self.sink_tokens < 0:
            raise ValueError(
                f"sink_tokens must be a non-negative integer, got {self.sink_tokens!r}"
            )
        if type(self.enable_bms) is not bool:
            raise TypeError(f"enable_bms must be a bool, got {type(self.enable_bms).__name__}")

    def resolved_value_group_size(self, head_dim: int) -> int:
        """Return the effective per-token value quantization group size for ``head_dim``."""
        if type(head_dim) is not int or head_dim <= 0 or head_dim % 8 != 0:
            raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim!r}")
        group = head_dim if self.value_group_size is None else self.value_group_size
        if head_dim % group != 0:
            raise ValueError(
                f"value_group_size ({group}) must divide head_dim ({head_dim})"
            )
        return group


# ---------------------------------------------------------------------------
# Compression & memory-geometry calculator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KvMemoryGeometry:
    """Exact storage geometry for one KV cache format across ``num_layers`` attention layers."""

    format_name: str
    kv_heads: int
    head_dim: int
    num_layers: int
    page_tokens: int
    bytes_per_block_per_layer: int
    bytes_per_page: int
    bytes_per_token: float
    bits_per_element: float
    pages_per_gib: float
    tokens_per_gib: float
    compression_ratio_vs_bf16: float


def kivi_bms_block_bytes(
    *,
    kv_heads: int,
    head_dim: int,
    config: KiviBmsConfig | None = None,
) -> int:
    """Return exact packed device bytes for one ``block_size``-token K+V block in one layer."""
    cfg = config or KiviBmsConfig()
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive integer, got {kv_heads!r}")
    v_group = cfg.resolved_value_group_size(head_dim)
    num_v_groups = head_dim // v_group
    block_size = cfg.block_size

    # Packed 3-bit codes: 8 values -> 3 bytes (exact 3.0 bits/elem).
    key_code_bytes = kv_heads * head_dim * (block_size // 8) * 3
    value_code_bytes = kv_heads * block_size * (head_dim // 8) * 3

    # FP16 scale + FP16 zero-point.
    key_meta_bytes = kv_heads * head_dim * 2 * 2
    value_meta_bytes = kv_heads * block_size * num_v_groups * 2 * 2

    # SealKV BMS per-channel block mean records for both K and V.
    if not cfg.enable_bms:
        bms_bytes_per_tensor = 0
    elif cfg.bms_mean_bits == 4:
        # INT4 offset-binary nibbles (head_dim // 2 bytes) + 1 FP16 scale per head.
        bms_bytes_per_tensor = kv_heads * (head_dim // 2) + kv_heads * 2
    else:
        bms_bytes_per_tensor = kv_heads * head_dim * 2

    return (
        key_code_bytes
        + key_meta_bytes
        + value_code_bytes
        + value_meta_bytes
        + 2 * bms_bytes_per_tensor
    )


def kivi_bms_page_specs(
    prefix: str,
    *,
    page_tokens: int,
    kv_heads: int,
    head_dim: int,
    config: KiviBmsConfig | None = None,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Return byte-plane page specs for one paged KIVI 3-bit + BMS KV layer."""
    cfg = config or KiviBmsConfig()
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % cfg.block_size != 0:
        raise ValueError(
            f"page_tokens ({page_tokens!r}) must be a positive multiple of block_size ({cfg.block_size})"
        )
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive integer, got {kv_heads!r}")
    v_group = cfg.resolved_value_group_size(head_dim)
    num_blocks = page_tokens // cfg.block_size
    num_v_groups = head_dim // v_group

    specs: list[tuple[str, tuple[int, ...]]] = [
        (f"{prefix}.key_codes", (num_blocks * kv_heads * head_dim * (cfg.block_size // 8) * 3,)),
        (f"{prefix}.key_scales", (num_blocks * kv_heads * head_dim * 2,)),
        (f"{prefix}.key_zeros", (num_blocks * kv_heads * head_dim * 2,)),
        (f"{prefix}.value_codes", (num_blocks * kv_heads * cfg.block_size * (head_dim // 8) * 3,)),
        (f"{prefix}.value_scales", (num_blocks * kv_heads * cfg.block_size * num_v_groups * 2,)),
        (f"{prefix}.value_zeros", (num_blocks * kv_heads * cfg.block_size * num_v_groups * 2,)),
    ]
    if cfg.enable_bms:
        if cfg.bms_mean_bits == 4:
            mean_bytes = num_blocks * kv_heads * (head_dim // 2)
            scale_bytes = num_blocks * kv_heads * 2
            specs.extend([
                (f"{prefix}.key_bms_means", (mean_bytes,)),
                (f"{prefix}.key_bms_scales", (scale_bytes,)),
                (f"{prefix}.value_bms_means", (mean_bytes,)),
                (f"{prefix}.value_bms_scales", (scale_bytes,)),
            ])
        else:
            mean_bytes = num_blocks * kv_heads * head_dim * 2
            specs.extend([
                (f"{prefix}.key_bms_means", (mean_bytes,)),
                (f"{prefix}.value_bms_means", (mean_bytes,)),
            ])
    return tuple(specs)


def paged_block_byte_offset(
    page_index: int,
    block_in_page: int,
    *,
    blocks_per_page: int,
    block_stride_bytes: int,
) -> int:
    """Compute an exact arbitrary-precision (64-bit safe) byte offset into a paged KV plane."""
    if page_index < 0:
        raise ValueError(f"page_index must be non-negative, got {page_index}")
    if not 0 <= block_in_page < blocks_per_page:
        raise ValueError(
            f"block_in_page ({block_in_page}) must be in [0, {blocks_per_page})"
        )
    if blocks_per_page <= 0 or block_stride_bytes <= 0:
        raise ValueError("blocks_per_page and block_stride_bytes must be positive")
    return (int(page_index) * int(blocks_per_page) + int(block_in_page)) * int(block_stride_bytes)


def kv_memory_geometry(
    format_name: Literal["bf16", "fp8", "nvfp4", "kivi3_bms"],
    *,
    kv_heads: int,
    head_dim: int,
    num_layers: int = 1,
    page_tokens: int = 128,
    config: KiviBmsConfig | None = None,
) -> KvMemoryGeometry:
    """Compute exact bytes/token, pages/GiB, and BF16 compression ratio for a KV format."""
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive integer, got {kv_heads!r}")
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim!r}")
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive integer, got {num_layers!r}")
    if type(page_tokens) is not int or page_tokens <= 0:
        raise ValueError(f"page_tokens must be a positive integer, got {page_tokens!r}")

    bf16_bytes_per_token_layer = 2 * kv_heads * head_dim * 2
    if format_name == "bf16":
        block_tokens = page_tokens
        block_bytes_layer = page_tokens * bf16_bytes_per_token_layer
    elif format_name == "fp8":
        block_tokens = page_tokens
        block_bytes_layer = page_tokens * 2 * kv_heads * head_dim
    elif format_name == "nvfp4":
        if head_dim % _NVFP4_BLOCK_SIZE != 0:
            raise ValueError(f"nvfp4 requires head_dim divisible by {_NVFP4_BLOCK_SIZE}")
        block_tokens = page_tokens
        block_bytes_layer = page_tokens * 2 * kv_heads * (
            head_dim // 2 + head_dim // _NVFP4_BLOCK_SIZE
        )
    elif format_name == "kivi3_bms":
        cfg = config or KiviBmsConfig()
        if page_tokens % cfg.block_size != 0:
            raise ValueError(
                f"kivi3_bms requires page_tokens ({page_tokens}) divisible by block_size ({cfg.block_size})"
            )
        block_tokens = cfg.block_size
        block_bytes_layer = kivi_bms_block_bytes(kv_heads=kv_heads, head_dim=head_dim, config=cfg)
    else:
        raise ValueError(
            f"unsupported KV format {format_name!r}; expected 'bf16', 'fp8', 'nvfp4', or 'kivi3_bms'"
        )

    blocks_per_page = page_tokens // block_tokens
    bytes_per_page = blocks_per_page * block_bytes_layer * num_layers
    bytes_per_token = bytes_per_page / page_tokens
    elements_per_token = 2 * kv_heads * head_dim * num_layers
    bits_per_element = (bytes_per_token * 8.0) / elements_per_token
    pages_per_gib = _GIB / bytes_per_page
    tokens_per_gib = _GIB / bytes_per_token
    bf16_bytes_per_token = bf16_bytes_per_token_layer * num_layers
    ratio = bf16_bytes_per_token / bytes_per_token

    return KvMemoryGeometry(
        format_name=format_name,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_layers=num_layers,
        page_tokens=page_tokens,
        bytes_per_block_per_layer=block_bytes_layer,
        bytes_per_page=bytes_per_page,
        bytes_per_token=bytes_per_token,
        bits_per_element=bits_per_element,
        pages_per_gib=pages_per_gib,
        tokens_per_gib=tokens_per_gib,
        compression_ratio_vs_bf16=ratio,
    )


def compare_kv_formats(
    *,
    kv_heads: int,
    head_dim: int,
    num_layers: int = 1,
    page_tokens: int = 128,
    config: KiviBmsConfig | None = None,
) -> dict[str, KvMemoryGeometry]:
    """Compare BF16, FP8, NVFP4, and KIVI 3-bit + BMS memory geometry side by side."""
    return {
        fmt: kv_memory_geometry(
            fmt,
            kv_heads=kv_heads,
            head_dim=head_dim,
            num_layers=num_layers,
            page_tokens=page_tokens,
            config=config,
        )
        for fmt in ("bf16", "fp8", "nvfp4", "kivi3_bms")
    }


def effective_pcie_offload_amortization(
    acceptance_length_tau: float,
    *,
    wire_compression_ratio: float = 1.454,
    reload_fraction: float = 1.0,
) -> float:
    """Compute effective PCIe KV offload amortization ``(tau * wire_compression) / reload_fraction``."""
    if acceptance_length_tau <= 0.0:
        raise ValueError(f"acceptance_length_tau must be positive, got {acceptance_length_tau}")
    if wire_compression_ratio <= 0.0:
        raise ValueError(f"wire_compression_ratio must be positive, got {wire_compression_ratio}")
    if not 0.0 < reload_fraction <= 1.0:
        raise ValueError(f"reload_fraction must be in (0, 1], got {reload_fraction}")
    return (acceptance_length_tau * wire_compression_ratio) / reload_fraction


# ---------------------------------------------------------------------------
# Exact 3-bit bit packing (8 values <-> 3 bytes, zero wasted bits)
# ---------------------------------------------------------------------------


def pack_3bit(codes: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack integer codes in ``[0, 7]`` along the last dimension into exact 3-byte/8-value ``uint8``.

    Non-aligned last-dimension lengths are zero-padded to the next multiple of 8; the
    returned ``num_values`` preserves the exact logical length for ``unpack_3bit``.
    """
    if codes.ndim < 1:
        raise ValueError("pack_3bit requires a tensor with at least 1 dimension")
    if codes.is_floating_point() or codes.is_complex() or codes.dtype == torch.bool:
        raise TypeError(f"pack_3bit requires an integer tensor, got {codes.dtype}")
    num_values = int(codes.shape[-1])
    if num_values == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device), 0
    if bool((codes < 0).any().item()) or bool((codes > KIVI_BMS_QMAX).any().item()):
        raise ValueError(f"pack_3bit codes must lie in [0, {KIVI_BMS_QMAX}]")

    c = codes.to(torch.int32)
    pad = (-num_values) % 8
    if pad:
        c = F.pad(c, (0, pad), value=0)
    groups = c.shape[-1] // 8
    g = c.reshape(*codes.shape[:-1], groups, 8)
    word = (
        g[..., 0]
        | (g[..., 1] << 3)
        | (g[..., 2] << 6)
        | (g[..., 3] << 9)
        | (g[..., 4] << 12)
        | (g[..., 5] << 15)
        | (g[..., 6] << 18)
        | (g[..., 7] << 21)
    )
    b0 = (word & 0xFF).to(torch.uint8)
    b1 = ((word >> 8) & 0xFF).to(torch.uint8)
    b2 = ((word >> 16) & 0xFF).to(torch.uint8)
    packed = torch.stack((b0, b1, b2), dim=-1).reshape(*codes.shape[:-1], groups * 3).contiguous()
    return packed, num_values


def unpack_3bit(packed: torch.Tensor, num_values: int) -> torch.Tensor:
    """Unpack 3-byte/8-value ``uint8`` codes back to ``uint8`` values in ``[0, 7]``."""
    if packed.ndim < 1:
        raise ValueError("unpack_3bit requires a tensor with at least 1 dimension")
    if packed.dtype != torch.uint8:
        raise TypeError(f"unpack_3bit requires torch.uint8, got {packed.dtype}")
    if type(num_values) is not int or num_values < 0:
        raise ValueError(f"num_values must be a non-negative integer, got {num_values!r}")
    if num_values == 0:
        if packed.shape[-1] != 0:
            raise ValueError(f"expected 0 packed bytes for num_values=0, got {packed.shape[-1]}")
        return torch.empty((*packed.shape[:-1], 0), dtype=torch.uint8, device=packed.device)

    expected_groups = (num_values + 7) // 8
    expected_bytes = expected_groups * 3
    if packed.shape[-1] != expected_bytes:
        raise ValueError(
            f"packed last dimension ({packed.shape[-1]}) does not match expected {expected_bytes}"
            f" bytes for num_values={num_values}"
        )
    g = packed.reshape(*packed.shape[:-1], expected_groups, 3).to(torch.int32)
    word = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=packed.device)
    codes = ((word.unsqueeze(-1) >> shifts) & 0x7).to(torch.uint8)
    return codes.reshape(*packed.shape[:-1], expected_groups * 8)[..., :num_values].contiguous()


# ---------------------------------------------------------------------------
# SealKV BMS mean record codec (Appendix H Eq. 10 INT4 offset-binary or FP16)
# ---------------------------------------------------------------------------


def encode_bms_mean(
    mean: torch.Tensor,
    *,
    mean_bits: Literal[4, 16] = 4,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Encode per-channel block means ``[..., head_dim]`` as INT4 offset-binary or FP16.

    Returns ``(encoded_means, block_scales, reconstructed_mean_f32)``.
    Subtracting ``reconstructed_mean_f32`` before 3-bit quantization absorbs mean-coding
    rounding error directly into the quantized residual.
    """
    if mean.ndim < 1:
        raise ValueError("encode_bms_mean requires a tensor with at least 1 dimension")
    mean_f = mean.float()
    if mean_bits == 16:
        enc = mean_f.to(torch.float16).contiguous()
        return enc, None, enc.float()
    if mean_bits != 4:
        raise ValueError(f"mean_bits must be 4 or 16, got {mean_bits!r}")
    head_dim = int(mean_f.shape[-1])
    if head_dim % 2 != 0:
        raise ValueError(f"INT4 BMS mean encoding requires even head_dim, got {head_dim}")

    max_abs = mean_f.abs().amax(dim=-1, keepdim=True)
    scales_fp16 = (max_abs * (1.0 / 7.0)).to(torch.float16)
    scales_f = scales_fp16.float()
    nonzero = scales_f > 0.0
    safe_scales = torch.where(nonzero, scales_f, torch.ones_like(scales_f))
    u = torch.where(
        nonzero,
        torch.clamp(torch.round(mean_f / safe_scales) + 8.0, 0.0, 15.0),
        torch.full_like(mean_f, 8.0),
    )
    u_u8 = u.to(torch.uint8)
    lo = u_u8[..., 0::2]
    hi = u_u8[..., 1::2]
    packed = (lo | (hi << 4)).contiguous()
    reconstructed = torch.where(nonzero, scales_f * (u - 8.0), torch.zeros_like(mean_f))
    return packed, scales_fp16.contiguous(), reconstructed


def decode_bms_mean(
    encoded: torch.Tensor,
    scales: torch.Tensor | None,
    *,
    mean_bits: Literal[4, 16] = 4,
) -> torch.Tensor:
    """Decode encoded BMS mean records back to ``float32 [..., head_dim]``."""
    if mean_bits == 16:
        if encoded.dtype != torch.float16:
            raise TypeError(f"FP16 BMS mean record must be float16, got {encoded.dtype}")
        return encoded.float()
    if mean_bits != 4:
        raise ValueError(f"mean_bits must be 4 or 16, got {mean_bits!r}")
    if encoded.dtype != torch.uint8:
        raise TypeError(f"INT4 BMS mean record must be uint8, got {encoded.dtype}")
    if scales is None or scales.dtype != torch.float16:
        raise TypeError("INT4 BMS mean record requires float16 block scales")
    lo = (encoded & 0x0F).float()
    hi = ((encoded >> 4) & 0x0F).float()
    u = torch.stack((lo, hi), dim=-1).reshape(*encoded.shape[:-1], encoded.shape[-1] * 2)
    scales_f = scales.float()
    return torch.where(scales_f > 0.0, scales_f * (u - 8.0), torch.zeros_like(u))


# ---------------------------------------------------------------------------
# Packed block container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KiviBmsBlock:
    """Packed storage for ``num_blocks`` full ``block_size``-token KIVI 3-bit + BMS blocks.

    Tensor shapes (``B=batch, H=kv_heads, N=num_blocks, T=block_size, D=head_dim,
    G=D // value_group_size``):

    - ``key_codes``: ``uint8 [B, H, N, D, (T // 8) * 3]``
    - ``key_scales`` / ``key_zeros``: ``float16 [B, H, N, D]``
    - ``value_codes``: ``uint8 [B, H, N, T, (D // 8) * 3]``
    - ``value_scales`` / ``value_zeros``: ``float16 [B, H, N, T, G]``
    - ``key_bms_means`` / ``value_bms_means``: ``uint8 [B, H, N, D // 2]`` (4-bit) or
      ``float16 [B, H, N, D]`` (16-bit), or ``None`` when ``enable_bms=False``.
    - ``key_bms_scales`` / ``value_bms_scales``: ``float16 [B, H, N, 1]`` (4-bit BMS) or ``None``.
    """

    key_codes: torch.Tensor
    key_scales: torch.Tensor
    key_zeros: torch.Tensor
    value_codes: torch.Tensor
    value_scales: torch.Tensor
    value_zeros: torch.Tensor
    key_bms_means: torch.Tensor | None
    key_bms_scales: torch.Tensor | None
    value_bms_means: torch.Tensor | None
    value_bms_scales: torch.Tensor | None
    config: KiviBmsConfig
    head_dim: int

    @property
    def batch_size(self) -> int:
        return int(self.key_codes.shape[0])

    @property
    def kv_heads(self) -> int:
        return int(self.key_codes.shape[1])

    @property
    def num_blocks(self) -> int:
        return int(self.key_codes.shape[2])

    @property
    def num_tokens(self) -> int:
        return self.num_blocks * self.config.block_size

    @property
    def device(self) -> torch.device:
        return self.key_codes.device

    @property
    def nbytes(self) -> int:
        total = (
            self.key_codes.numel() * self.key_codes.element_size()
            + self.key_scales.numel() * self.key_scales.element_size()
            + self.key_zeros.numel() * self.key_zeros.element_size()
            + self.value_codes.numel() * self.value_codes.element_size()
            + self.value_scales.numel() * self.value_scales.element_size()
            + self.value_zeros.numel() * self.value_zeros.element_size()
        )
        for opt in (
            self.key_bms_means,
            self.key_bms_scales,
            self.value_bms_means,
            self.value_bms_scales,
        ):
            if opt is not None:
                total += opt.numel() * opt.element_size()
        return total

    def dequantize(self, *, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize packed blocks back to ``(keys, values)`` of shape ``[B, H, N*T, D]``."""
        return dequantize_kivi_bms_blocks(self, dtype=dtype)

    @staticmethod
    def concat(blocks: list[KiviBmsBlock]) -> KiviBmsBlock:
        """Concatenate non-empty ``KiviBmsBlock`` objects along the block dimension."""
        if not blocks:
            raise ValueError("cannot concatenate an empty list of KiviBmsBlock")
        if len(blocks) == 1:
            return blocks[0]
        first = blocks[0]
        for blk in blocks[1:]:
            if blk.config != first.config or blk.head_dim != first.head_dim:
                raise ValueError("all concatenated KiviBmsBlock objects must share config and head_dim")
        return KiviBmsBlock(
            key_codes=torch.cat([b.key_codes for b in blocks], dim=2).contiguous(),
            key_scales=torch.cat([b.key_scales for b in blocks], dim=2).contiguous(),
            key_zeros=torch.cat([b.key_zeros for b in blocks], dim=2).contiguous(),
            value_codes=torch.cat([b.value_codes for b in blocks], dim=2).contiguous(),
            value_scales=torch.cat([b.value_scales for b in blocks], dim=2).contiguous(),
            value_zeros=torch.cat([b.value_zeros for b in blocks], dim=2).contiguous(),
            key_bms_means=(
                None
                if first.key_bms_means is None
                else torch.cat([b.key_bms_means for b in blocks], dim=2).contiguous()
            ),
            key_bms_scales=(
                None
                if first.key_bms_scales is None
                else torch.cat([b.key_bms_scales for b in blocks], dim=2).contiguous()
            ),
            value_bms_means=(
                None
                if first.value_bms_means is None
                else torch.cat([b.value_bms_means for b in blocks], dim=2).contiguous()
            ),
            value_bms_scales=(
                None
                if first.value_bms_scales is None
                else torch.cat([b.value_bms_scales for b in blocks], dim=2).contiguous()
            ),
            config=first.config,
            head_dim=first.head_dim,
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_kv_inputs(
    keys: torch.Tensor,
    values: torch.Tensor,
    config: KiviBmsConfig,
    *,
    require_block_aligned: bool,
) -> tuple[int, int, int, int, int]:
    if keys.ndim != 4 or values.ndim != 4:
        raise ValueError(
            f"keys and values must be rank-4 [batch, kv_heads, seq_len, head_dim],"
            f" got {tuple(keys.shape)} and {tuple(values.shape)}"
        )
    if keys.shape != values.shape:
        raise ValueError(f"keys shape {tuple(keys.shape)} does not match values shape {tuple(values.shape)}")
    if keys.device != values.device:
        raise ValueError(f"keys device ({keys.device}) does not match values device ({values.device})")
    batch, kv_heads, seq_len, head_dim = (int(s) for s in keys.shape)
    v_group = config.resolved_value_group_size(head_dim)
    if require_block_aligned and (seq_len == 0 or seq_len % config.block_size != 0):
        raise ValueError(
            f"seq_len ({seq_len}) must be a positive multiple of block_size ({config.block_size})"
        )
    if seq_len > 0:
        if not bool(torch.isfinite(keys).all().item()):
            raise ValueError("keys tensor contains NaN or Inf values")
        if not bool(torch.isfinite(values).all().item()):
            raise ValueError("values tensor contains NaN or Inf values")
    return batch, kv_heads, seq_len, head_dim, v_group


# ---------------------------------------------------------------------------
# Exact PyTorch reference oracle (CPU + CUDA fallback)
# ---------------------------------------------------------------------------


def quantize_kivi_bms_blocks_ref(
    keys: torch.Tensor,
    values: torch.Tensor,
    config: KiviBmsConfig | None = None,
) -> KiviBmsBlock:
    """Reference PyTorch implementation of KIVI 3-bit + SealKV BMS block quantization."""
    cfg = config or KiviBmsConfig()
    batch, kv_heads, seq_len, head_dim, v_group = _validate_kv_inputs(
        keys, values, cfg, require_block_aligned=True
    )
    num_blocks = seq_len // cfg.block_size
    num_v_groups = head_dim // v_group

    kf = keys.float().reshape(batch, kv_heads, num_blocks, cfg.block_size, head_dim)
    vf = values.float().reshape(batch, kv_heads, num_blocks, cfg.block_size, head_dim)

    if cfg.enable_bms:
        k_mu = kf.mean(dim=3)  # [B, H, N, D]
        k_bms_means, k_bms_scales, k_mu_hat = encode_bms_mean(k_mu, mean_bits=cfg.bms_mean_bits)
        kf = kf - k_mu_hat.unsqueeze(3)

        v_mu = vf.mean(dim=3)
        v_bms_means, v_bms_scales, v_mu_hat = encode_bms_mean(v_mu, mean_bits=cfg.bms_mean_bits)
        vf = vf - v_mu_hat.unsqueeze(3)
    else:
        k_bms_means = k_bms_scales = v_bms_means = v_bms_scales = None

    # Keys: per-channel asymmetric 3-bit along block_size (dim=3).
    k_min = kf.amin(dim=3)  # [B, H, N, D]
    k_max = kf.amax(dim=3)
    k_zeros = k_min.to(torch.float16).contiguous()
    k_zero_f = k_zeros.float()
    k_rng = (k_max - k_zero_f).clamp(min=0.0)
    k_scales = torch.where(k_rng > 0.0, k_rng * (1.0 / float(KIVI_BMS_QMAX)), torch.zeros_like(k_rng)).to(
        torch.float16
    ).contiguous()
    k_scale_f = k_scales.float()
    k_nonzero = k_scale_f > 0.0
    k_safe_scale = torch.where(k_nonzero, k_scale_f, torch.ones_like(k_scale_f))
    # Transpose to [B, H, N, D, T] so packing groups 8 consecutive sequence codes per channel.
    k_q = torch.where(
        k_nonzero.unsqueeze(-1),
        torch.clamp(
            torch.round((kf.transpose(3, 4) - k_zero_f.unsqueeze(-1)) / k_safe_scale.unsqueeze(-1)),
            0.0,
            float(KIVI_BMS_QMAX),
        ),
        torch.zeros((batch, kv_heads, num_blocks, head_dim, cfg.block_size), device=keys.device),
    ).to(torch.uint8)
    key_codes, _ = pack_3bit(k_q)

    # Values: per-token asymmetric 3-bit along head_dim in groups of v_group.
    vg = vf.reshape(batch, kv_heads, num_blocks, cfg.block_size, num_v_groups, v_group)
    v_min = vg.amin(dim=-1)  # [B, H, N, T, G]
    v_max = vg.amax(dim=-1)
    v_zeros = v_min.to(torch.float16).contiguous()
    v_zero_f = v_zeros.float()
    v_rng = (v_max - v_zero_f).clamp(min=0.0)
    v_scales = torch.where(v_rng > 0.0, v_rng * (1.0 / float(KIVI_BMS_QMAX)), torch.zeros_like(v_rng)).to(
        torch.float16
    ).contiguous()
    v_scale_f = v_scales.float()
    v_nonzero = v_scale_f > 0.0
    v_safe_scale = torch.where(v_nonzero, v_scale_f, torch.ones_like(v_scale_f))
    v_q = torch.where(
        v_nonzero.unsqueeze(-1),
        torch.clamp(
            torch.round((vg - v_zero_f.unsqueeze(-1)) / v_safe_scale.unsqueeze(-1)),
            0.0,
            float(KIVI_BMS_QMAX),
        ),
        torch.zeros_like(vg),
    ).reshape(batch, kv_heads, num_blocks, cfg.block_size, head_dim).to(torch.uint8)
    value_codes, _ = pack_3bit(v_q)

    return KiviBmsBlock(
        key_codes=key_codes,
        key_scales=k_scales,
        key_zeros=k_zeros,
        value_codes=value_codes,
        value_scales=v_scales,
        value_zeros=v_zeros,
        key_bms_means=k_bms_means,
        key_bms_scales=k_bms_scales,
        value_bms_means=v_bms_means,
        value_bms_scales=v_bms_scales,
        config=cfg,
        head_dim=head_dim,
    )


def dequantize_kivi_bms_blocks_ref(
    block: KiviBmsBlock,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch dequantizer returning ``(keys, values)`` of shape ``[B, H, N*T, D]``."""
    cfg = block.config
    batch, kv_heads, num_blocks = block.batch_size, block.kv_heads, block.num_blocks
    head_dim = block.head_dim
    v_group = cfg.resolved_value_group_size(head_dim)
    num_v_groups = head_dim // v_group

    # Keys: unpack [B, H, N, D, T] -> dequantize -> transpose to [B, H, N, T, D].
    k_q = unpack_3bit(block.key_codes, cfg.block_size).float()
    k_deq = k_q * block.key_scales.float().unsqueeze(-1) + block.key_zeros.float().unsqueeze(-1)
    k_deq = k_deq.transpose(3, 4)
    if cfg.enable_bms:
        assert block.key_bms_means is not None
        k_mu = decode_bms_mean(block.key_bms_means, block.key_bms_scales, mean_bits=cfg.bms_mean_bits)
        k_deq = k_deq + k_mu.unsqueeze(3)

    # Values: unpack [B, H, N, T, D] -> dequantize per group -> add BMS mean.
    v_q = unpack_3bit(block.value_codes, head_dim).float()
    v_deq = (
        v_q.reshape(batch, kv_heads, num_blocks, cfg.block_size, num_v_groups, v_group)
        * block.value_scales.float().unsqueeze(-1)
        + block.value_zeros.float().unsqueeze(-1)
    ).reshape(batch, kv_heads, num_blocks, cfg.block_size, head_dim)
    if cfg.enable_bms:
        assert block.value_bms_means is not None
        v_mu = decode_bms_mean(
            block.value_bms_means, block.value_bms_scales, mean_bits=cfg.bms_mean_bits
        )
        v_deq = v_deq + v_mu.unsqueeze(3)

    seq_len = num_blocks * cfg.block_size
    return (
        k_deq.reshape(batch, kv_heads, seq_len, head_dim).to(dtype).contiguous(),
        v_deq.reshape(batch, kv_heads, seq_len, head_dim).to(dtype).contiguous(),
    )


# ---------------------------------------------------------------------------
# SM120 / CUDA Triton kernels (64-bit offset arithmetic throughout)
# ---------------------------------------------------------------------------


if _HAS_TRITON:

    @triton.jit
    def _pack_8x3bit_to_3bytes(q_u32):
        """Pack a ``[..., 8]`` uint32 tensor of 3-bit codes into three ``uint8`` byte tensors."""
        # Shape (..., 8) -> split even/odd recursively into 8 individual lanes c0..c7.
        even, odd = tl.split(tl.reshape(q_u32, (q_u32.shape[0], q_u32.shape[1], 4, 2)))
        e04, e26 = tl.split(tl.reshape(even, (q_u32.shape[0], q_u32.shape[1], 2, 2)))
        o15, o37 = tl.split(tl.reshape(odd, (q_u32.shape[0], q_u32.shape[1], 2, 2)))
        c0, c4 = tl.split(e04)
        c2, c6 = tl.split(e26)
        c1, c5 = tl.split(o15)
        c3, c7 = tl.split(o37)
        word = (
            c0
            | (c1 << 3)
            | (c2 << 6)
            | (c3 << 9)
            | (c4 << 12)
            | (c5 << 15)
            | (c6 << 18)
            | (c7 << 21)
        )
        b0 = (word & 0xFF).to(tl.uint8)
        b1 = ((word >> 8) & 0xFF).to(tl.uint8)
        b2 = ((word >> 16) & 0xFF).to(tl.uint8)
        return b0, b1, b2

    @triton.jit
    def _unpack_3bytes_to_8x3bit_f32(b0, b1, b2):
        """Unpack three ``uint8 [R, G]`` byte tensors into ``float32 [R, G * 8]`` codes in ``[0, 7]``."""
        word = b0.to(tl.uint32) | (b1.to(tl.uint32) << 8) | (b2.to(tl.uint32) << 16)
        c0 = (word & 0x7).to(tl.float32)
        c1 = ((word >> 3) & 0x7).to(tl.float32)
        c2 = ((word >> 6) & 0x7).to(tl.float32)
        c3 = ((word >> 9) & 0x7).to(tl.float32)
        c4 = ((word >> 12) & 0x7).to(tl.float32)
        c5 = ((word >> 15) & 0x7).to(tl.float32)
        c6 = ((word >> 18) & 0x7).to(tl.float32)
        c7 = ((word >> 21) & 0x7).to(tl.float32)
        r_dim: tl.constexpr = b0.shape[0]
        g_dim: tl.constexpr = b0.shape[1]
        even = tl.reshape(tl.join(tl.join(c0, c4), tl.join(c2, c6)), (r_dim, g_dim, 4))
        odd = tl.reshape(tl.join(tl.join(c1, c5), tl.join(c3, c7)), (r_dim, g_dim, 4))
        return tl.reshape(tl.join(even, odd), (r_dim, g_dim * 8))

    @triton.jit
    def _kivi_bms_quantize_key_kernel(
        k_ptr,
        key_codes_ptr,
        key_scales_ptr,
        key_zeros_ptr,
        bms_means_ptr,
        bms_scales_ptr,
        stride_in_blk,
        stride_in_t,
        stride_in_d,
        stride_code_blk,
        stride_meta_blk,
        stride_bms_mean_blk,
        stride_bms_scale_blk,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_D: tl.constexpr,
        ENABLE_BMS: tl.constexpr,
        BMS_MEAN_BITS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        in_blk_base = pid * stride_in_blk
        code_blk_base = pid * stride_code_blk
        meta_blk_base = pid * stride_meta_blk
        bms_mean_base = pid * stride_bms_mean_blk
        bms_scale_base = pid * stride_bms_scale_blk

        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        d_tile = tl.arange(0, TILE_D).to(tl.int64)
        g_offs = tl.arange(0, BLOCK_T // 8).to(tl.int64)
        packed_t_bytes: tl.constexpr = (BLOCK_T // 8) * 3
        inv_t: tl.constexpr = 1.0 / BLOCK_T

        # Pass 1 (INT4 BMS only): compute block-wide max |mean| across all HEAD_DIM channels.
        bms_scale_f32 = 0.0
        if ENABLE_BMS and BMS_MEAN_BITS == 4:
            max_abs_mu = 0.0
            for d_start in tl.static_range(0, HEAD_DIM, TILE_D):
                d_offs = d_start + d_tile
                ptrs = in_blk_base + t_offs[:, None] * stride_in_t + d_offs[None, :] * stride_in_d
                tile = tl.load(k_ptr + ptrs).to(tl.float32)
                mu = tl.sum(tile, axis=0) * inv_t
                tile_max = tl.max(tl.abs(mu), axis=0)
                max_abs_mu = tl.maximum(max_abs_mu, tile_max)
            bms_scale_fp16 = (max_abs_mu * (1.0 / 7.0)).to(tl.float16)
            tl.store(bms_scales_ptr + bms_scale_base, bms_scale_fp16)
            bms_scale_f32 = bms_scale_fp16.to(tl.float32)

        # Pass 2: subtract BMS mean, quantize per-channel along BLOCK_T, and pack 3-bit codes.
        for d_start in tl.static_range(0, HEAD_DIM, TILE_D):
            d_offs = d_start + d_tile
            ptrs = in_blk_base + t_offs[:, None] * stride_in_t + d_offs[None, :] * stride_in_d
            tile = tl.load(k_ptr + ptrs).to(tl.float32)

            if ENABLE_BMS:
                mu = tl.sum(tile, axis=0) * inv_t
                if BMS_MEAN_BITS == 4:
                    safe_s = tl.where(bms_scale_f32 > 0.0, bms_scale_f32, 1.0)
                    u = tl.where(
                        bms_scale_f32 > 0.0,
                        tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(mu, safe_s)) + 8.0, 0.0), 15.0),
                        8.0,
                    )
                    mu_hat = tl.where(bms_scale_f32 > 0.0, bms_scale_f32 * (u - 8.0), 0.0)
                    u_lo, u_hi = tl.split(tl.reshape(u.to(tl.uint8), (TILE_D // 2, 2)))
                    packed_mean = (u_lo | (u_hi << 4)).to(tl.uint8)
                    mean_offs = (d_start // 2) + tl.arange(0, TILE_D // 2).to(tl.int64)
                    tl.store(bms_means_ptr + bms_mean_base + mean_offs, packed_mean)
                else:
                    mu_fp16 = mu.to(tl.float16)
                    tl.store(bms_means_ptr + bms_mean_base + d_offs, mu_fp16)
                    mu_hat = mu_fp16.to(tl.float32)
                tile = tile - mu_hat[None, :]

            k_min = tl.min(tile, axis=0)
            k_max = tl.max(tile, axis=0)
            z_fp16 = k_min.to(tl.float16)
            z_f32 = z_fp16.to(tl.float32)
            rng = tl.maximum(k_max - z_f32, 0.0)
            s_fp16 = tl.where(rng > 0.0, rng * (1.0 / 7.0), 0.0).to(tl.float16)
            s_f32 = s_fp16.to(tl.float32)
            safe_ks = tl.where(s_f32 > 0.0, s_f32, 1.0)

            tl.store(key_zeros_ptr + meta_blk_base + d_offs, z_fp16)
            tl.store(key_scales_ptr + meta_blk_base + d_offs, s_fp16)

            q = tl.where(
                s_f32[None, :] > 0.0,
                tl.minimum(
                    tl.maximum(
                        tl.extra.cuda.libdevice.rint(tl.div_rn(tile - z_f32[None, :], safe_ks[None, :])),
                        0.0,
                    ),
                    7.0,
                ),
                0.0,
            ).to(tl.uint32)
            q_dt = tl.reshape(tl.trans(q), (TILE_D, BLOCK_T // 8, 8))
            b0, b1, b2 = _pack_8x3bit_to_3bytes(q_dt)
            byte_base = code_blk_base + d_offs[:, None] * packed_t_bytes + g_offs[None, :] * 3
            tl.store(key_codes_ptr + byte_base + 0, b0)
            tl.store(key_codes_ptr + byte_base + 1, b1)
            tl.store(key_codes_ptr + byte_base + 2, b2)

    @triton.jit
    def _kivi_bms_dequantize_key_kernel(
        key_codes_ptr,
        key_scales_ptr,
        key_zeros_ptr,
        bms_means_ptr,
        bms_scales_ptr,
        out_ptr,
        stride_code_blk,
        stride_meta_blk,
        stride_bms_mean_blk,
        stride_bms_scale_blk,
        stride_out_blk,
        stride_out_t,
        stride_out_d,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_D: tl.constexpr,
        ENABLE_BMS: tl.constexpr,
        BMS_MEAN_BITS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        code_blk_base = pid * stride_code_blk
        meta_blk_base = pid * stride_meta_blk
        bms_mean_base = pid * stride_bms_mean_blk
        bms_scale_base = pid * stride_bms_scale_blk
        out_blk_base = pid * stride_out_blk

        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        d_tile = tl.arange(0, TILE_D).to(tl.int64)
        g_offs = tl.arange(0, BLOCK_T // 8).to(tl.int64)
        packed_t_bytes: tl.constexpr = (BLOCK_T // 8) * 3

        bms_scale_f32 = 0.0
        if ENABLE_BMS and BMS_MEAN_BITS == 4:
            bms_scale_f32 = tl.load(bms_scales_ptr + bms_scale_base).to(tl.float32)

        for d_start in tl.static_range(0, HEAD_DIM, TILE_D):
            d_offs = d_start + d_tile
            byte_base = code_blk_base + d_offs[:, None] * packed_t_bytes + g_offs[None, :] * 3
            b0 = tl.load(key_codes_ptr + byte_base + 0)
            b1 = tl.load(key_codes_ptr + byte_base + 1)
            b2 = tl.load(key_codes_ptr + byte_base + 2)
            q_dt = _unpack_3bytes_to_8x3bit_f32(b0, b1, b2)  # [TILE_D, BLOCK_T]

            s_f32 = tl.load(key_scales_ptr + meta_blk_base + d_offs).to(tl.float32)
            z_f32 = tl.load(key_zeros_ptr + meta_blk_base + d_offs).to(tl.float32)
            deq_dt = q_dt * s_f32[:, None] + z_f32[:, None]

            if ENABLE_BMS:
                if BMS_MEAN_BITS == 4:
                    mean_offs = (d_start // 2) + tl.arange(0, TILE_D // 2).to(tl.int64)
                    packed_mean = tl.load(bms_means_ptr + bms_mean_base + mean_offs)
                    u_lo = (packed_mean & 0x0F).to(tl.float32)
                    u_hi = ((packed_mean >> 4) & 0x0F).to(tl.float32)
                    u = tl.reshape(tl.join(u_lo, u_hi), (TILE_D,))
                    mu_hat = tl.where(bms_scale_f32 > 0.0, bms_scale_f32 * (u - 8.0), 0.0)
                else:
                    mu_hat = tl.load(bms_means_ptr + bms_mean_base + d_offs).to(tl.float32)
                deq_dt = deq_dt + mu_hat[:, None]

            out_ptrs = out_blk_base + t_offs[:, None] * stride_out_t + d_offs[None, :] * stride_out_d
            tl.store(out_ptr + out_ptrs, tl.trans(deq_dt))

    @triton.jit
    def _kivi_bms_quantize_value_kernel(
        v_ptr,
        val_codes_ptr,
        val_scales_ptr,
        val_zeros_ptr,
        bms_means_ptr,
        bms_scales_ptr,
        stride_in_blk,
        stride_in_t,
        stride_in_d,
        stride_code_blk,
        stride_meta_blk,
        stride_bms_mean_blk,
        stride_bms_scale_blk,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_GROUP: tl.constexpr,
        ENABLE_BMS: tl.constexpr,
        BMS_MEAN_BITS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        in_blk_base = pid * stride_in_blk
        code_blk_base = pid * stride_code_blk
        meta_blk_base = pid * stride_meta_blk
        bms_mean_base = pid * stride_bms_mean_blk
        bms_scale_base = pid * stride_bms_scale_blk

        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        g_tile = tl.arange(0, V_GROUP).to(tl.int64)
        sub_g_offs = tl.arange(0, V_GROUP // 8).to(tl.int64)
        num_v_groups: tl.constexpr = HEAD_DIM // V_GROUP
        packed_d_bytes: tl.constexpr = (HEAD_DIM // 8) * 3
        inv_t: tl.constexpr = 1.0 / BLOCK_T

        bms_scale_f32 = 0.0
        if ENABLE_BMS and BMS_MEAN_BITS == 4:
            max_abs_mu = 0.0
            for vg in tl.static_range(0, num_v_groups):
                d_offs = vg * V_GROUP + g_tile
                ptrs = in_blk_base + t_offs[:, None] * stride_in_t + d_offs[None, :] * stride_in_d
                tile = tl.load(v_ptr + ptrs).to(tl.float32)
                mu = tl.sum(tile, axis=0) * inv_t
                max_abs_mu = tl.maximum(max_abs_mu, tl.max(tl.abs(mu), axis=0))
            bms_scale_fp16 = (max_abs_mu * (1.0 / 7.0)).to(tl.float16)
            tl.store(bms_scales_ptr + bms_scale_base, bms_scale_fp16)
            bms_scale_f32 = bms_scale_fp16.to(tl.float32)

        for vg in tl.static_range(0, num_v_groups):
            d_start = vg * V_GROUP
            d_offs = d_start + g_tile
            ptrs = in_blk_base + t_offs[:, None] * stride_in_t + d_offs[None, :] * stride_in_d
            tile = tl.load(v_ptr + ptrs).to(tl.float32)  # [BLOCK_T, V_GROUP]

            if ENABLE_BMS:
                mu = tl.sum(tile, axis=0) * inv_t
                if BMS_MEAN_BITS == 4:
                    safe_s = tl.where(bms_scale_f32 > 0.0, bms_scale_f32, 1.0)
                    u = tl.where(
                        bms_scale_f32 > 0.0,
                        tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(mu, safe_s)) + 8.0, 0.0), 15.0),
                        8.0,
                    )
                    mu_hat = tl.where(bms_scale_f32 > 0.0, bms_scale_f32 * (u - 8.0), 0.0)
                    u_lo, u_hi = tl.split(tl.reshape(u.to(tl.uint8), (V_GROUP // 2, 2)))
                    packed_mean = (u_lo | (u_hi << 4)).to(tl.uint8)
                    mean_offs = (d_start // 2) + tl.arange(0, V_GROUP // 2).to(tl.int64)
                    tl.store(bms_means_ptr + bms_mean_base + mean_offs, packed_mean)
                else:
                    mu_fp16 = mu.to(tl.float16)
                    tl.store(bms_means_ptr + bms_mean_base + d_offs, mu_fp16)
                    mu_hat = mu_fp16.to(tl.float32)
                tile = tile - mu_hat[None, :]

            v_min = tl.min(tile, axis=1)  # [BLOCK_T]
            v_max = tl.max(tile, axis=1)
            z_fp16 = v_min.to(tl.float16)
            z_f32 = z_fp16.to(tl.float32)
            rng = tl.maximum(v_max - z_f32, 0.0)
            s_fp16 = tl.where(rng > 0.0, rng * (1.0 / 7.0), 0.0).to(tl.float16)
            s_f32 = s_fp16.to(tl.float32)
            safe_vs = tl.where(s_f32 > 0.0, s_f32, 1.0)

            meta_offs = meta_blk_base + t_offs * num_v_groups + vg
            tl.store(val_zeros_ptr + meta_offs, z_fp16)
            tl.store(val_scales_ptr + meta_offs, s_fp16)

            q = tl.where(
                s_f32[:, None] > 0.0,
                tl.minimum(
                    tl.maximum(
                        tl.extra.cuda.libdevice.rint(tl.div_rn(tile - z_f32[:, None], safe_vs[:, None])),
                        0.0,
                    ),
                    7.0,
                ),
                0.0,
            ).to(tl.uint32)
            q_tg = tl.reshape(q, (BLOCK_T, V_GROUP // 8, 8))
            b0, b1, b2 = _pack_8x3bit_to_3bytes(q_tg)
            byte_base = code_blk_base + t_offs[:, None] * packed_d_bytes + ((d_start // 8) + sub_g_offs[None, :]) * 3
            tl.store(val_codes_ptr + byte_base + 0, b0)
            tl.store(val_codes_ptr + byte_base + 1, b1)
            tl.store(val_codes_ptr + byte_base + 2, b2)

    @triton.jit
    def _kivi_bms_dequantize_value_kernel(
        val_codes_ptr,
        val_scales_ptr,
        val_zeros_ptr,
        bms_means_ptr,
        bms_scales_ptr,
        out_ptr,
        stride_code_blk,
        stride_meta_blk,
        stride_bms_mean_blk,
        stride_bms_scale_blk,
        stride_out_blk,
        stride_out_t,
        stride_out_d,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_GROUP: tl.constexpr,
        ENABLE_BMS: tl.constexpr,
        BMS_MEAN_BITS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        code_blk_base = pid * stride_code_blk
        meta_blk_base = pid * stride_meta_blk
        bms_mean_base = pid * stride_bms_mean_blk
        bms_scale_base = pid * stride_bms_scale_blk
        out_blk_base = pid * stride_out_blk

        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        g_tile = tl.arange(0, V_GROUP).to(tl.int64)
        sub_g_offs = tl.arange(0, V_GROUP // 8).to(tl.int64)
        num_v_groups: tl.constexpr = HEAD_DIM // V_GROUP
        packed_d_bytes: tl.constexpr = (HEAD_DIM // 8) * 3

        bms_scale_f32 = 0.0
        if ENABLE_BMS and BMS_MEAN_BITS == 4:
            bms_scale_f32 = tl.load(bms_scales_ptr + bms_scale_base).to(tl.float32)

        for vg in tl.static_range(0, num_v_groups):
            d_start = vg * V_GROUP
            d_offs = d_start + g_tile
            byte_base = code_blk_base + t_offs[:, None] * packed_d_bytes + ((d_start // 8) + sub_g_offs[None, :]) * 3
            b0 = tl.load(val_codes_ptr + byte_base + 0)
            b1 = tl.load(val_codes_ptr + byte_base + 1)
            b2 = tl.load(val_codes_ptr + byte_base + 2)
            q_td = _unpack_3bytes_to_8x3bit_f32(b0, b1, b2)  # [BLOCK_T, V_GROUP]

            meta_offs = meta_blk_base + t_offs * num_v_groups + vg
            s_f32 = tl.load(val_scales_ptr + meta_offs).to(tl.float32)
            z_f32 = tl.load(val_zeros_ptr + meta_offs).to(tl.float32)
            deq = q_td * s_f32[:, None] + z_f32[:, None]

            if ENABLE_BMS:
                if BMS_MEAN_BITS == 4:
                    mean_offs = (d_start // 2) + tl.arange(0, V_GROUP // 2).to(tl.int64)
                    packed_mean = tl.load(bms_means_ptr + bms_mean_base + mean_offs)
                    u_lo = (packed_mean & 0x0F).to(tl.float32)
                    u_hi = ((packed_mean >> 4) & 0x0F).to(tl.float32)
                    u = tl.reshape(tl.join(u_lo, u_hi), (V_GROUP,))
                    mu_hat = tl.where(bms_scale_f32 > 0.0, bms_scale_f32 * (u - 8.0), 0.0)
                else:
                    mu_hat = tl.load(bms_means_ptr + bms_mean_base + d_offs).to(tl.float32)
                deq = deq + mu_hat[None, :]

            out_ptrs = out_blk_base + t_offs[:, None] * stride_out_t + d_offs[None, :] * stride_out_d
            tl.store(out_ptr + out_ptrs, deq)


def _can_use_triton(device: torch.device, block_size: int, head_dim: int, v_group: int) -> bool:
    return (
        _HAS_TRITON
        and device.type == "cuda"
        and _is_power_of_two(block_size)
        and block_size >= 8
        and block_size <= 128
        and _is_power_of_two(head_dim)
        and head_dim >= 16
        and head_dim <= 512
        and _is_power_of_two(v_group)
        and v_group >= 16
        and v_group <= 256
    )


def quantize_kivi_bms_blocks(
    keys: torch.Tensor,
    values: torch.Tensor,
    config: KiviBmsConfig | None = None,
) -> KiviBmsBlock:
    """Quantize block-aligned ``keys`` and ``values`` ``[B, H, N*block_size, D]`` into ``KiviBmsBlock``.

    Uses fused SM120/CUDA Triton kernels with 64-bit pointer arithmetic on GPU for
    power-of-two block and head dimensions, and the exact PyTorch reference otherwise.
    """
    cfg = config or KiviBmsConfig()
    batch, kv_heads, seq_len, head_dim, v_group = _validate_kv_inputs(
        keys, values, cfg, require_block_aligned=True
    )
    if not _can_use_triton(keys.device, cfg.block_size, head_dim, v_group):
        return quantize_kivi_bms_blocks_ref(keys, values, cfg)

    num_blocks = seq_len // cfg.block_size
    total_blocks = batch * kv_heads * num_blocks
    num_v_groups = head_dim // v_group
    device = keys.device

    k_in = keys.contiguous().view(total_blocks, cfg.block_size, head_dim)
    v_in = values.contiguous().view(total_blocks, cfg.block_size, head_dim)

    packed_t_bytes = (cfg.block_size // 8) * 3
    packed_d_bytes = (head_dim // 8) * 3

    key_codes = torch.empty((batch, kv_heads, num_blocks, head_dim, packed_t_bytes), dtype=torch.uint8, device=device)
    key_scales = torch.empty((batch, kv_heads, num_blocks, head_dim), dtype=torch.float16, device=device)
    key_zeros = torch.empty((batch, kv_heads, num_blocks, head_dim), dtype=torch.float16, device=device)

    value_codes = torch.empty((batch, kv_heads, num_blocks, cfg.block_size, packed_d_bytes), dtype=torch.uint8, device=device)
    value_scales = torch.empty((batch, kv_heads, num_blocks, cfg.block_size, num_v_groups), dtype=torch.float16, device=device)
    value_zeros = torch.empty((batch, kv_heads, num_blocks, cfg.block_size, num_v_groups), dtype=torch.float16, device=device)

    if cfg.enable_bms:
        if cfg.bms_mean_bits == 4:
            key_bms_means = torch.empty((batch, kv_heads, num_blocks, head_dim // 2), dtype=torch.uint8, device=device)
            key_bms_scales = torch.empty((batch, kv_heads, num_blocks, 1), dtype=torch.float16, device=device)
            value_bms_means = torch.empty((batch, kv_heads, num_blocks, head_dim // 2), dtype=torch.uint8, device=device)
            value_bms_scales = torch.empty((batch, kv_heads, num_blocks, 1), dtype=torch.float16, device=device)
            bms_mean_stride = head_dim // 2
            bms_scale_stride = 1
        else:
            key_bms_means = torch.empty((batch, kv_heads, num_blocks, head_dim), dtype=torch.float16, device=device)
            key_bms_scales = None
            value_bms_means = torch.empty((batch, kv_heads, num_blocks, head_dim), dtype=torch.float16, device=device)
            value_bms_scales = None
            bms_mean_stride = head_dim
            bms_scale_stride = 0
    else:
        key_bms_means = key_bms_scales = value_bms_means = value_bms_scales = None
        bms_mean_stride = 0
        bms_scale_stride = 0

    dummy_mean = key_codes
    dummy_scale = key_scales
    tile_d = min(head_dim, 64)

    _kivi_bms_quantize_key_kernel[(total_blocks,)](
        k_in,
        key_codes,
        key_scales,
        key_zeros,
        key_bms_means if key_bms_means is not None else dummy_mean,
        key_bms_scales if key_bms_scales is not None else dummy_scale,
        k_in.stride(0),
        k_in.stride(1),
        k_in.stride(2),
        head_dim * packed_t_bytes,
        head_dim,
        bms_mean_stride,
        bms_scale_stride,
        BLOCK_T=cfg.block_size,
        HEAD_DIM=head_dim,
        TILE_D=tile_d,
        ENABLE_BMS=cfg.enable_bms,
        BMS_MEAN_BITS=cfg.bms_mean_bits,
    )

    _kivi_bms_quantize_value_kernel[(total_blocks,)](
        v_in,
        value_codes,
        value_scales,
        value_zeros,
        value_bms_means if value_bms_means is not None else dummy_mean,
        value_bms_scales if value_bms_scales is not None else dummy_scale,
        v_in.stride(0),
        v_in.stride(1),
        v_in.stride(2),
        cfg.block_size * packed_d_bytes,
        cfg.block_size * num_v_groups,
        bms_mean_stride,
        bms_scale_stride,
        BLOCK_T=cfg.block_size,
        HEAD_DIM=head_dim,
        V_GROUP=v_group,
        ENABLE_BMS=cfg.enable_bms,
        BMS_MEAN_BITS=cfg.bms_mean_bits,
    )

    return KiviBmsBlock(
        key_codes=key_codes,
        key_scales=key_scales,
        key_zeros=key_zeros,
        value_codes=value_codes,
        value_scales=value_scales,
        value_zeros=value_zeros,
        key_bms_means=key_bms_means,
        key_bms_scales=key_bms_scales,
        value_bms_means=value_bms_means,
        value_bms_scales=value_bms_scales,
        config=cfg,
        head_dim=head_dim,
    )


def dequantize_kivi_bms_blocks(
    block: KiviBmsBlock,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ``KiviBmsBlock`` back to ``(keys, values)`` of shape ``[B, H, N*block_size, D]``."""
    cfg = block.config
    head_dim = block.head_dim
    v_group = cfg.resolved_value_group_size(head_dim)
    if not _can_use_triton(block.device, cfg.block_size, head_dim, v_group):
        return dequantize_kivi_bms_blocks_ref(block, dtype=dtype)

    batch, kv_heads, num_blocks = block.batch_size, block.kv_heads, block.num_blocks
    total_blocks = batch * kv_heads * num_blocks
    num_v_groups = head_dim // v_group
    packed_t_bytes = (cfg.block_size // 8) * 3
    packed_d_bytes = (head_dim // 8) * 3
    bms_mean_stride = (head_dim // 2 if cfg.bms_mean_bits == 4 else head_dim) if cfg.enable_bms else 0
    bms_scale_stride = 1 if (cfg.enable_bms and cfg.bms_mean_bits == 4) else 0

    k_out = torch.empty((batch, kv_heads, num_blocks * cfg.block_size, head_dim), dtype=dtype, device=block.device)
    v_out = torch.empty((batch, kv_heads, num_blocks * cfg.block_size, head_dim), dtype=dtype, device=block.device)
    k_view = k_out.view(total_blocks, cfg.block_size, head_dim)
    v_view = v_out.view(total_blocks, cfg.block_size, head_dim)

    dummy_mean = block.key_codes
    dummy_scale = block.key_scales
    tile_d = min(head_dim, 64)

    _kivi_bms_dequantize_key_kernel[(total_blocks,)](
        block.key_codes,
        block.key_scales,
        block.key_zeros,
        block.key_bms_means if block.key_bms_means is not None else dummy_mean,
        block.key_bms_scales if block.key_bms_scales is not None else dummy_scale,
        k_view,
        head_dim * packed_t_bytes,
        head_dim,
        bms_mean_stride,
        bms_scale_stride,
        k_view.stride(0),
        k_view.stride(1),
        k_view.stride(2),
        BLOCK_T=cfg.block_size,
        HEAD_DIM=head_dim,
        TILE_D=tile_d,
        ENABLE_BMS=cfg.enable_bms,
        BMS_MEAN_BITS=cfg.bms_mean_bits,
    )

    _kivi_bms_dequantize_value_kernel[(total_blocks,)](
        block.value_codes,
        block.value_scales,
        block.value_zeros,
        block.value_bms_means if block.value_bms_means is not None else dummy_mean,
        block.value_bms_scales if block.value_bms_scales is not None else dummy_scale,
        v_view,
        cfg.block_size * packed_d_bytes,
        cfg.block_size * num_v_groups,
        bms_mean_stride,
        bms_scale_stride,
        v_view.stride(0),
        v_view.stride(1),
        v_view.stride(2),
        BLOCK_T=cfg.block_size,
        HEAD_DIM=head_dim,
        V_GROUP=v_group,
        ENABLE_BMS=cfg.enable_bms,
        BMS_MEAN_BITS=cfg.bms_mean_bits,
    )

    return k_out, v_out


# ---------------------------------------------------------------------------
# Streaming residual-buffer KV cache
# ---------------------------------------------------------------------------


class KiviBmsKvCache:
    """Streaming single-layer KV cache with BF16 sink/residual windows and packed KIVI 3-bit + BMS blocks.

    Appending tokens fills the optional lossless ``sink_tokens`` prefix first, buffers
    subsequent tokens in BF16 ``residual``, and flushes full ``block_size``-token blocks
    whenever ``residual_len >= residual_length + block_size`` (or ``>= block_size`` when
    ``residual_length == 0``). This guarantees bit-exact equivalence between incremental
    decode and batch prefill.
    """

    def __init__(
        self,
        config: KiviBmsConfig | None = None,
        *,
        residual_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config or KiviBmsConfig()
        self.residual_dtype = residual_dtype
        self._sink_keys: torch.Tensor | None = None
        self._sink_values: torch.Tensor | None = None
        self._blocks: list[KiviBmsBlock] = []
        self._residual_keys: torch.Tensor | None = None
        self._residual_values: torch.Tensor | None = None
        self._shape_prefix: tuple[int, int, int] | None = None  # (batch, kv_heads, head_dim)
        self._device: torch.device | None = None

    @property
    def sink_len(self) -> int:
        return 0 if self._sink_keys is None else int(self._sink_keys.shape[2])

    @property
    def packed_len(self) -> int:
        return sum(b.num_tokens for b in self._blocks)

    @property
    def num_packed_blocks(self) -> int:
        return sum(b.num_blocks for b in self._blocks)

    @property
    def residual_len(self) -> int:
        return 0 if self._residual_keys is None else int(self._residual_keys.shape[2])

    @property
    def seq_len(self) -> int:
        return self.sink_len + self.packed_len + self.residual_len

    @property
    def packed_nbytes(self) -> int:
        return sum(b.nbytes for b in self._blocks)

    @property
    def nbytes(self) -> int:
        total = self.packed_nbytes
        for tensor in (self._sink_keys, self._sink_values, self._residual_keys, self._residual_values):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    @property
    def bf16_equivalent_nbytes(self) -> int:
        if self._shape_prefix is None:
            return 0
        batch, kv_heads, head_dim = self._shape_prefix
        return 2 * batch * kv_heads * self.seq_len * head_dim * 2

    @property
    def compression_ratio_vs_bf16(self) -> float:
        if self.nbytes == 0:
            return 1.0
        return self.bf16_equivalent_nbytes / self.nbytes

    def packed_blocks_consolidated(self) -> KiviBmsBlock | None:
        """Return all flushed packed blocks as a single contiguous ``KiviBmsBlock``."""
        if not self._blocks:
            return None
        if len(self._blocks) > 1:
            self._blocks = [KiviBmsBlock.concat(self._blocks)]
        return self._blocks[0]

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append ``keys`` and ``values`` of shape ``[batch, kv_heads, t, head_dim]``."""
        batch, kv_heads, t_new, head_dim, _ = _validate_kv_inputs(
            keys, values, self.config, require_block_aligned=False
        )
        if t_new == 0:
            return
        prefix = (batch, kv_heads, head_dim)
        if self._shape_prefix is None:
            self._shape_prefix = prefix
            self._device = keys.device
        elif self._shape_prefix != prefix:
            raise ValueError(
                f"appended shape prefix {prefix} does not match cache prefix {self._shape_prefix}"
            )
        elif self._device != keys.device:
            raise ValueError(
                f"appended device {keys.device} does not match cache device {self._device}"
            )

        k_in = keys.to(self.residual_dtype).contiguous()
        v_in = values.to(self.residual_dtype).contiguous()
        offset = 0

        # 1. Fill optional lossless sink window first.
        sink_need = self.config.sink_tokens - self.sink_len
        if sink_need > 0:
            take = min(sink_need, t_new)
            ks, vs = k_in[:, :, :take, :], v_in[:, :, :take, :]
            if self._sink_keys is None:
                self._sink_keys = ks.contiguous()
                self._sink_values = vs.contiguous()
            else:
                assert self._sink_values is not None
                self._sink_keys = torch.cat((self._sink_keys, ks), dim=2).contiguous()
                self._sink_values = torch.cat((self._sink_values, vs), dim=2).contiguous()
            offset = take

        if offset >= t_new:
            return

        # 2. Append remaining tokens to BF16 residual buffer.
        kr, vr = k_in[:, :, offset:, :], v_in[:, :, offset:, :]
        if self._residual_keys is None:
            self._residual_keys = kr.contiguous()
            self._residual_values = vr.contiguous()
        else:
            assert self._residual_values is not None
            self._residual_keys = torch.cat((self._residual_keys, kr), dim=2).contiguous()
            self._residual_values = torch.cat((self._residual_values, vr), dim=2).contiguous()

        # 3. Flush full block_size chunks that exceed residual_length.
        res_len = self.residual_len
        excess = res_len - self.config.residual_length
        n_flush_blocks = excess // self.config.block_size
        if n_flush_blocks > 0:
            flush_tokens = n_flush_blocks * self.config.block_size
            assert self._residual_keys is not None and self._residual_values is not None
            k_flush = self._residual_keys[:, :, :flush_tokens, :].contiguous()
            v_flush = self._residual_values[:, :, :flush_tokens, :].contiguous()
            self._blocks.append(quantize_kivi_bms_blocks(k_flush, v_flush, self.config))
            if flush_tokens == res_len:
                self._residual_keys = None
                self._residual_values = None
            else:
                self._residual_keys = self._residual_keys[:, :, flush_tokens:, :].contiguous()
                self._residual_values = self._residual_values[:, :, flush_tokens:, :].contiguous()

    def materialize(self, *, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full ``(keys, values)`` ``[B, H, seq_len, D]`` across sink, packed blocks, and residual."""
        if self._shape_prefix is None:
            raise ValueError("cannot materialize an empty KiviBmsKvCache")
        out_dtype = self.residual_dtype if dtype is None else dtype
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self._sink_keys is not None:
            assert self._sink_values is not None
            k_parts.append(self._sink_keys.to(out_dtype))
            v_parts.append(self._sink_values.to(out_dtype))
        consolidated = self.packed_blocks_consolidated()
        if consolidated is not None:
            k_blk, v_blk = dequantize_kivi_bms_blocks(consolidated, dtype=out_dtype)
            k_parts.append(k_blk)
            v_parts.append(v_blk)
        if self._residual_keys is not None:
            assert self._residual_values is not None
            k_parts.append(self._residual_keys.to(out_dtype))
            v_parts.append(self._residual_values.to(out_dtype))
        if len(k_parts) == 1:
            return k_parts[0].contiguous(), v_parts[0].contiguous()
        return torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous()

    def sdpa(
        self,
        query: torch.Tensor,
        *,
        is_causal: bool = False,
        scale: float | None = None,
    ) -> torch.Tensor:
        """Compute grouped-query scaled dot-product attention against the materialized cache.

        ``query`` has shape ``[batch, num_q_heads, q_len, head_dim]``.
        """
        if query.ndim != 4:
            raise ValueError(f"query must be rank-4 [B, Hq, Q, D], got {tuple(query.shape)}")
        k_full, v_full = self.materialize(dtype=query.dtype)
        num_q_heads = int(query.shape[1])
        num_kv_heads = int(k_full.shape[1])
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            )
        repeat = num_q_heads // num_kv_heads
        if repeat > 1:
            k_full = k_full.repeat_interleave(repeat, dim=1)
            v_full = v_full.repeat_interleave(repeat, dim=1)
        return F.scaled_dot_product_attention(
            query,
            k_full,
            v_full,
            is_causal=is_causal,
            scale=scale,
        )


# ---------------------------------------------------------------------------
# Self-speculative verification helper (Coda-Quant draft VRAM -> exact verify)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodaVerifyResult:
    """Result of verifying ``gamma`` draft tokens against lossless target logits."""

    accepted_count: int
    emitted_tokens: torch.Tensor
    bonus_or_correction_token: int
    all_accepted: bool
    mean_kl_full: float
    mean_kl_top_k: float


def compute_logit_kl(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    *,
    top_k: int = 20,
) -> tuple[float, float]:
    """Compute mean ``D_KL(p_target || p_draft)`` over full vocabulary and renormalized top-``k``."""
    if target_logits.shape != draft_logits.shape:
        raise ValueError(
            f"target_logits shape {tuple(target_logits.shape)} != draft_logits shape {tuple(draft_logits.shape)}"
        )
    if target_logits.ndim < 1:
        raise ValueError("logits must have at least 1 dimension")
    vocab = int(target_logits.shape[-1])
    if type(top_k) is not int or not 1 <= top_k <= vocab:
        raise ValueError(f"top_k ({top_k}) must be in [1, {vocab}]")

    t_f = target_logits.float()
    d_f = draft_logits.float()
    log_p = F.log_softmax(t_f, dim=-1)
    log_q = F.log_softmax(d_f, dim=-1)
    p = log_p.exp()
    kl_full = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).mean()

    top_idx = torch.topk(t_f, k=top_k, dim=-1).indices
    t_k = torch.gather(t_f, -1, top_idx)
    d_k = torch.gather(d_f, -1, top_idx)
    lp_k = F.log_softmax(t_k, dim=-1)
    lq_k = F.log_softmax(d_k, dim=-1)
    kl_top_k = (lp_k.exp() * (lp_k - lq_k)).sum(dim=-1).clamp(min=0.0).mean()
    return float(kl_full.item()), float(kl_top_k.item())


def coda_verify_draft_logits(
    draft_tokens: torch.Tensor,
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    uniform_samples: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    top_k_kl: int = 20,
) -> CodaVerifyResult:
    """Verify ``gamma`` tokens drafted from quantized VRAM KV against lossless target logits.

    Parameters
    ----------
    draft_tokens:
        1-D integer tensor of length ``gamma`` containing the proposed token IDs.
    draft_logits:
        2-D tensor of shape ``[gamma, vocab]`` produced by the quantized KV drafter.
    target_logits:
        2-D tensor of shape ``[gamma + 1, vocab]`` (or ``[gamma, vocab]`` when bonus
        sampling is omitted; ``[gamma + 1, vocab]`` is standard for batched verification
        of ``gamma`` draft tokens plus the bonus position).
    temperature:
        ``0.0`` selects exact greedy verification (exact argmax prefix match); positive
        values run exact lossless speculative rejection sampling.
    uniform_samples:
        Optional ``[gamma]`` float tensor in ``[0, 1)`` for deterministic rejection
        sampling checks.
    generator:
        Optional ``torch.Generator`` used when ``temperature > 0`` and ``uniform_samples``
        is omitted.
    top_k_kl:
        Support size for top-k KL diagnostic reporting (clamped to ``vocab``).
    """
    if draft_tokens.ndim != 1:
        raise ValueError(f"draft_tokens must be 1-D [gamma], got shape {tuple(draft_tokens.shape)}")
    gamma = int(draft_tokens.shape[0])
    if gamma <= 0:
        raise ValueError("draft_tokens must be non-empty")
    if draft_logits.ndim != 2 or int(draft_logits.shape[0]) != gamma:
        raise ValueError(
            f"draft_logits must have shape [{gamma}, vocab], got {tuple(draft_logits.shape)}"
        )
    vocab = int(draft_logits.shape[1])
    if target_logits.ndim != 2 or int(target_logits.shape[1]) != vocab:
        raise ValueError(
            f"target_logits must have shape [{gamma} or {gamma + 1}, {vocab}],"
            f" got {tuple(target_logits.shape)}"
        )
    target_rows = int(target_logits.shape[0])
    if target_rows not in (gamma, gamma + 1):
        raise ValueError(
            f"target_logits first dimension must be {gamma} or {gamma + 1}, got {target_rows}"
        )
    if temperature < 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and >= 0, got {temperature}")

    eff_top_k = min(top_k_kl, vocab)
    kl_full, kl_top_k = compute_logit_kl(target_logits[:gamma], draft_logits, top_k=eff_top_k)

    device = target_logits.device
    d_toks = draft_tokens.to(device=device, dtype=torch.long)

    if temperature == 0.0:
        target_argmax = torch.argmax(target_logits, dim=-1)
        mismatches = torch.nonzero(d_toks != target_argmax[:gamma], as_tuple=False)
        if mismatches.numel() == 0:
            accepted = gamma
            all_accepted = True
            if target_rows == gamma + 1:
                bonus = int(target_argmax[gamma].item())
                emitted = torch.cat((d_toks, target_argmax[gamma : gamma + 1]), dim=0)
            else:
                bonus = int(d_toks[-1].item())
                emitted = d_toks.clone()
        else:
            accepted = int(mismatches[0].item())
            all_accepted = False
            bonus = int(target_argmax[accepted].item())
            emitted = torch.cat((d_toks[:accepted], target_argmax[accepted : accepted + 1]), dim=0)
        return CodaVerifyResult(
            accepted_count=accepted,
            emitted_tokens=emitted,
            bonus_or_correction_token=bonus,
            all_accepted=all_accepted,
            mean_kl_full=kl_full,
            mean_kl_top_k=kl_top_k,
        )

    # Exact lossless speculative rejection sampling (temperature > 0).
    p_draft = F.softmax(draft_logits.float() / temperature, dim=-1)
    p_target = F.softmax(target_logits.float() / temperature, dim=-1)

    if uniform_samples is not None:
        if uniform_samples.shape != (gamma,):
            raise ValueError(
                f"uniform_samples must have shape ({gamma},), got {tuple(uniform_samples.shape)}"
            )
        u = uniform_samples.to(device=device, dtype=torch.float32)
    else:
        u = torch.rand((gamma,), device=device, dtype=torch.float32, generator=generator)

    accepted = 0
    all_accepted = True
    correction_token: int | None = None
    for idx in range(gamma):
        tok = int(d_toks[idx].item())
        pt = p_target[idx, tok]
        pd = p_draft[idx, tok].clamp(min=1e-30)
        accept_prob = torch.minimum(pt / pd, torch.ones_like(pt))
        if float(u[idx].item()) < float(accept_prob.item()):
            accepted += 1
        else:
            all_accepted = False
            residual = (p_target[idx] - p_draft[idx]).clamp(min=0.0)
            res_sum = float(residual.sum().item())
            if res_sum > 0.0:
                residual = residual / res_sum
                correction_token = int(torch.multinomial(residual, 1, generator=generator).item())
            else:
                correction_token = int(torch.multinomial(p_target[idx], 1, generator=generator).item())
            break

    if all_accepted:
        if target_rows == gamma + 1:
            bonus = int(torch.multinomial(p_target[gamma], 1, generator=generator).item())
            emitted = torch.cat((d_toks, torch.tensor([bonus], device=device, dtype=torch.long)), dim=0)
        else:
            bonus = int(d_toks[-1].item())
            emitted = d_toks.clone()
    else:
        assert correction_token is not None
        bonus = correction_token
        emitted = torch.cat(
            (d_toks[:accepted], torch.tensor([bonus], device=device, dtype=torch.long)), dim=0
        )

    return CodaVerifyResult(
        accepted_count=accepted,
        emitted_tokens=emitted,
        bonus_or_correction_token=bonus,
        all_accepted=all_accepted,
        mean_kl_full=kl_full,
        mean_kl_top_k=kl_top_k,
    )
