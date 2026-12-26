# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless expansion of square-block UE8M0 scales into native MXFP8 rows."""

from dataclasses import replace
import inspect

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, _aligned_range
from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty


def _pack_mxfp8_pair_persistent(rows):
    """Copy ``(values, scale_mma)`` into one 512B-aligned persistent buffer for downstream zero-copy consumption.

    The one-time staging copy packs transient per-projection packing buffers into a single
    contiguous persistent allocation so downstream prepack/gather paths can consume the
    ``(values, scale_mma)`` pair without further copies; the transient inputs are released
    when this helper returns.
    """
    vals = rows.values
    scale_mma = rows.scale_mma
    if scale_mma is None:
        return rows
    vals_phys = vals.permute(2, 0, 1) if vals.ndim == 3 else vals
    sc_phys = scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not vals_phys.is_contiguous() or not sc_phys.is_contiguous():
        raise ValueError("contiguous MXFP8 pair packing requires contiguous values and F8_128x4 scale_mma")
    v_bytes = vals_phys.numel() * vals_phys.element_size()
    s_bytes = sc_phys.numel() * sc_phys.element_size()
    if v_bytes % 512 != 0 or s_bytes % 512 != 0:
        raise ValueError(f"contiguous MXFP8 pair requires 512B-aligned planes, got {v_bytes} B and {s_bytes} B")
    buf = persistent_empty((v_bytes + s_bytes,), dtype=torch.uint8, device=vals_phys.device, alignment=512)
    buf[:v_bytes].copy_(vals_phys.view(torch.uint8).reshape(-1))
    buf[v_bytes:].copy_(sc_phys.view(torch.uint8).reshape(-1))
    new_vals_phys = buf[:v_bytes].view(vals_phys.dtype).view(vals_phys.shape)
    new_vals = new_vals_phys.permute(1, 2, 0) if vals.ndim == 3 else new_vals_phys
    new_sc = buf[v_bytes:].view(sc_phys.dtype).view(sc_phys.shape).permute(3, 4, 1, 5, 2, 0)
    updates = {
        "values": new_vals,
        "scale_mma": new_sc,
        "scale_rows": persistent_copy(rows.scale_rows) if rows.scale_rows is not None else None,
    }
    if hasattr(rows, "values_tiled"):
        vt = rows.values_tiled
        updates["values_tiled"] = persistent_copy(vt) if vt is not None else None
    return replace(rows, **updates)


def _untiled_allocate(shape, dtype, device, **kwargs):
    # b12x's tile-major WO copies have 5D shape [L, N/tile, K/128, tile, 128] (float8_e4m3fn);
    # keep them transient when values_tiled will be dropped, while keeping every other packing
    # allocation (2D/3D values, scale_rows, 6D scale_mma) in persistent storage.
    shape = tuple(shape)
    if len(shape) == 5 and dtype == torch.float8_e4m3fn:
        return torch.empty(shape, dtype=dtype, device=device)
    return persistent_empty(shape, dtype, device, **kwargs)


def _wo_allocate(*, tiled: bool, retain_scale_rows: bool):
    if tiled and retain_scale_rows:
        return persistent_empty
    if not tiled and retain_scale_rows:
        return _untiled_allocate

    def allocate(shape, dtype, device, **kwargs):
        shape = tuple(shape)
        if not tiled and len(shape) == 5 and dtype == torch.float8_e4m3fn:
            return torch.empty(shape, dtype=dtype, device=device)
        if not retain_scale_rows and len(shape) == 3 and dtype == torch.float8_e8m0fnu:
            return torch.empty(shape, dtype=dtype, device=device)
        return persistent_empty(shape, dtype, device, **kwargs)

    return allocate


class BlockFP8WeightLoader(DirectWeightLoader):
    def __init__(
        self,
        manifest,
        device,
        *,
        prefixes=None,
        progress=None,
        progress_label: str = "Load weights",
        retain_linear_scale_rows: bool = True,
    ):
        super().__init__(
            manifest,
            device,
            prefixes=prefixes,
            progress=progress,
            progress_label=progress_label,
        )
        self.retain_linear_scale_rows = bool(retain_linear_scale_rows)

    def _shared_column_reads(self):
        return None

    @property
    def block_size(self):
        shape = self.config.quantization["weight_block_size"]
        if shape not in ([32, 32], [128, 128]):
            raise ValueError("native FP8 loading requires square block-32 or block-128 scales")
        return shape[0]

    def load_linear_group(
        self,
        prefixes,
        *,
        row_ranges=None,
        column_range=None,
        pad=False,
        temporary=False,
        k_alignment=128,
        contiguous_pair: bool = False,
    ):
        """Pack aligned checkpoint slices, optionally zero-padding beyond their source extents."""
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else row_ranges
        pack_transient = temporary or contiguous_pair
        parts = [
            self._dense_blocks(
                prefix,
                rows=rows,
                columns=column_range,
                pad=pad,
                temporary=pack_transient or len(prefixes) > 1,
                k_alignment=k_alignment,
            )
            for prefix, rows in zip(prefixes, ranges, strict=True)
        ]
        packed = self._pack_blocks(parts, dim=0, temporary=pack_transient, k_alignment=k_alignment)
        if contiguous_pair and not temporary:
            return replace(packed, weight=_pack_mxfp8_pair_persistent(packed.weight))
        return packed

    def load_linear_columns(self, prefix, column_ranges, *, rows=None, contiguous_pair: bool = False):
        """Gather aligned input-column ranges without changing checkpoint values or scales."""
        column_ranges = tuple(column_ranges)
        if not column_ranges:
            raise ValueError("a projection requires at least one input-column range")
        shared = self._shared_column_reads() if rows is None and len(column_ranges) > 1 else None
        if shared is not None:
            self._require_open()
            weight, scale = self._sources[f"{prefix}.weight"], self._sources[f"{prefix}.scale"]
            block = self.block_size
            if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
                raise ValueError(f"{prefix}: expected native FP8 dense weights")
            n, k = weight.shape
            if scale.dtype != torch.float8_e8m0fnu:
                raise ValueError(f"{prefix}: expected UE8M0 scales")
            if scale.shape == ((n + block - 1) // block, (k + block - 1) // block):
                rblk, cblk = block, block
            elif scale.shape == (n, (k + 31) // 32):
                rblk, cblk = 1, 32
            else:
                raise ValueError(
                    f"{prefix}: expected UE8M0 scales for ({block},{block}) or (1,32) blocks, got {scale.shape}"
                )
            parts = []
            ranges = []
            read_ranges = []
            outs = []
            padded_k = -(-k // cblk) * cblk
            for columns in column_ranges:
                c0, c1 = _aligned_range(columns, padded_k, cblk)
                values = torch.empty((n, c1 - c0), dtype=weight.dtype, device=self.device)
                scales = torch.empty(
                    (-(-n // rblk), -(-(c1 - c0) // cblk)),
                    dtype=torch.uint8,
                    device=self.device,
                )
                c_first = min(c0, k)
                c_last = min(c1, k)
                if c1 > k:
                    values[:, c_last - c0:].zero_()
                    scales.fill_(127)
                ranges.append((c0, c1))
                read_ranges.append((c_first, c_last))
                outs.append(values if c1 <= k else values[:, :c_last - c_first])
                parts.append((values, scales, rblk, cblk))
            shared.read_column_ranges(self, weight, read_ranges, outs)
            for (c0, c1), (_, scales, _, _) in zip(ranges, parts, strict=True):
                sr = -(-n // rblk)
                nc = max(0, min(c1, k) - c0)
                sc = -(-nc // cblk)
                if sr and sc:
                    self._copy(scales[:sr, :sc], scale[:sr, c0 // cblk:c0 // cblk + sc].view(torch.uint8))
            packed = self._pack_blocks(parts, dim=1, temporary=contiguous_pair)
            if contiguous_pair:
                return replace(packed, weight=_pack_mxfp8_pair_persistent(packed.weight))
            return packed
        parts = [
            self._dense_blocks(
                prefix,
                rows=rows,
                columns=columns,
                temporary=contiguous_pair or len(column_ranges) > 1,
            )
            for columns in column_ranges
        ]
        packed = self._pack_blocks(parts, dim=1, temporary=contiguous_pair)
        if contiguous_pair:
            return replace(packed, weight=_pack_mxfp8_pair_persistent(packed.weight))
        return packed

    def _pack_blocks(self, parts, *, dim, temporary=False, k_alignment=128):
        from b12x.gemm.blockscaled import pack_weight

        self._session.flush()
        columns = sum(part[0].shape[1] for part in parts) if dim == 1 else parts[0][0].shape[1]
        concatenate = torch.cat if temporary or columns % k_alignment else persistent_cat
        values = concatenate([p[0] for p in parts], dim=dim) if len(parts) > 1 else parts[0][0]
        retain_rows = bool(getattr(self, "retain_linear_scale_rows", True))
        # Keep expanded row scales transient when dropped (retain_scale_rows=False) so they never
        # leak into the persistent weight pool, and persistent when retained so strict transient()
        # scopes exit with zero pinned allocations.
        scale_cat = torch.cat if (temporary or not retain_rows) else concatenate
        scales = scale_cat(
            [
                p[1].repeat_interleave(p[2], dim=0).repeat_interleave(p[3] // 32, dim=1)
                for p in parts
            ],
            dim=dim,
        )
        options = {} if temporary else {"allocate": persistent_empty}
        if not retain_rows:
            options["retain_scale_rows"] = False
        if k_alignment != 128:
            options["k_alignment"] = k_alignment
        return pack_weight(values, scales, recipe="mxfp8", **options)

    def _dense_blocks(self, prefix, *, rows=None, columns=None, pad=False, temporary=True, k_alignment=128):
        self._require_open()
        weight, scale = self._sources[f"{prefix}.weight"], self._sources[f"{prefix}.scale"]
        block = self.block_size
        if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
            raise ValueError(f"{prefix}: expected native FP8 dense weights")
        n, k = weight.shape
        if scale.dtype != torch.float8_e8m0fnu:
            raise ValueError(f"{prefix}: expected UE8M0 scales")
        if scale.shape == ((n + block - 1) // block, (k + block - 1) // block):
            rblk, cblk = block, block
        elif scale.shape == (n, (k + 31) // 32):
            rblk, cblk = 1, 32
        else:
            raise ValueError(
                f"{prefix}: expected UE8M0 scales for ({block},{block}) or (1,32) blocks, got {scale.shape}"
            )
        r0, r1 = _aligned_range(rows, max(n, rows[1]) if pad and rows else n, rblk)
        c0, c1 = _aligned_range(columns, max(k, columns[1]) if pad and columns else k, cblk)
        allocate = torch.empty if temporary or (c1 - c0) % k_alignment else persistent_empty
        values = allocate((r1 - r0, c1 - c0), dtype=weight.dtype, device=self.device)
        scales = torch.empty(((r1 - r0) // rblk, (c1 - c0) // cblk), dtype=torch.uint8, device=self.device)
        nr, nc = max(0, min(r1, n) - r0), max(0, min(c1, k) - c0)
        if nr != r1 - r0 or nc != c1 - c0:
            values.zero_()
            scales.fill_(127)
        shared = (
            self._shared_column_reads()
            if rows is None and columns is not None and r0 == 0 and nr == n
            else None
        )
        if shared is not None:
            c_first = min(c0, k)
            c_last = min(c1, k)
            shared.read_columns(self, weight, (c_first, c_last), values[:nr, :c_last - c_first])
            if nr and nc:
                sr, sc = -(-nr // rblk), -(-nc // cblk)
                self._copy(scales[:sr, :sc], scale[r0 // rblk:r0 // rblk + sr,
                                                 c0 // cblk:c0 // cblk + sc].view(torch.uint8))
        elif nr and nc:
            sr, sc = -(-nr // rblk), -(-nc // cblk)
            self._copy(values[:nr, :nc], weight[r0:r0 + nr, c0:c0 + nc])
            self._copy(scales[:sr, :sc], scale[r0 // rblk:r0 // rblk + sr,
                                             c0 // cblk:c0 // cblk + sc].view(torch.uint8))
        return values, scales, rblk, cblk

    def load_attention_output(
        self,
        prefix,
        groups,
        *,
        pad=False,
        tiled: bool = True,
        retain_scale_rows: bool = True,
        contiguous_pair: bool = False,
        pack_output=(),
    ):
        """Pack WO-A/WO-B MXFP8 projections with optional zero-copy contiguous ``(values, scale_mma)`` pairing."""
        from b12x.gemm import wo_projection

        # The four-group TP2 WO-A tile duplicate cannot share the packed representation.
        if 2 in pack_output:
            tiled = False
        pack_transient = bool(contiguous_pair or pack_output)
        a, sa, ra, ca = self._dense_blocks(prefix + ".wo_a", rows=groups, pad=pad, temporary=pack_transient)
        b, sb, rb, cb = self._dense_blocks(prefix + ".wo_b", columns=groups, pad=pad, temporary=pack_transient)
        self._session.flush()
        if (ra, ca) != (rb, cb):
            sa = sa.repeat_interleave(ra, dim=0).repeat_interleave(ca // 32, dim=1)
            sb = sb.repeat_interleave(rb, dim=0).repeat_interleave(cb // 32, dim=1)
            ra, ca = 1, 32
        c = self.config.text
        num_groups = (groups[1] - groups[0]) // c["o_lora_rank"]
        group_width = c["num_attention_heads"] * c["head_dim"] // c["o_groups"]
        rank = c["o_lora_rank"]
        hidden = c["hidden_size"]
        pack_kwargs = {
            "groups": num_groups,
            "group_width": group_width,
            "rank": rank,
            "hidden": hidden,
            "block_size": (ra, ca),
            "allocate": torch.empty if pack_transient else _wo_allocate(tiled=tiled, retain_scale_rows=retain_scale_rows),
        }
        if not tiled and "include_tiled" in inspect.signature(wo_projection.pack_weights).parameters:
            pack_kwargs["include_tiled"] = False
        packed = wo_projection.pack_weights(
            a,
            sa.view(torch.float8_e8m0fnu),
            b,
            sb.view(torch.float8_e8m0fnu),
            **pack_kwargs,
        )
        if not pack_transient and tiled and retain_scale_rows:
            return packed
        wo_a = packed.wo_a
        wo_b = packed.wo_b
        if not tiled:
            wo_a = replace(wo_a, values_tiled=None)
            wo_b = replace(wo_b, values_tiled=None)
        if not retain_scale_rows:
            wo_a = replace(wo_a, scale_rows=None)
            wo_b = replace(wo_b, scale_rows=None)
        if pack_output:
            from .packed_output import persist_output

            return persist_output(replace(packed, wo_a=wo_a, wo_b=wo_b), pack_output)
        if pack_transient:
            wo_a = _pack_mxfp8_pair_persistent(wo_a)
            wo_b = _pack_mxfp8_pair_persistent(wo_b)
        return replace(packed, wo_a=wo_a, wo_b=wo_b)

    def load_attention_wo_b(self, prefix, groups, *, pad=False, retain_scale_rows: bool = False):
        """Pack ONLY full/sliced ``wo_b`` MXFP8 rows (``scale_mma`` only, 41.25 MiB/layer on DS41)."""
        from b12x.gemm.blockscaled import pack_mxfp8_linear_weight

        c = self.config.text
        num_groups = (groups[1] - groups[0]) // c["o_lora_rank"]
        rank = c["o_lora_rank"]
        hidden = c["hidden_size"]
        k = num_groups * rank
        k_alignment = 64 if k % 128 != 0 else 128
        b, sb, rb, cb = self._dense_blocks(
            prefix + ".wo_b",
            columns=groups,
            pad=pad,
            temporary=False,
            k_alignment=k_alignment,
        )
        self._session.flush()
        if tuple(b.shape) != (hidden, k):
            raise ValueError(f"{prefix}.wo_b: expected shape {(hidden, k)}, got {tuple(b.shape)}")
        expanded_sb = sb.repeat_interleave(rb, dim=0).repeat_interleave(cb // 32, dim=1)
        if retain_scale_rows:
            expanded_sb = persistent_copy(expanded_sb)
        packed = pack_mxfp8_linear_weight(
            b,
            expanded_sb.view(torch.float8_e8m0fnu),
            allocate=persistent_empty,
            k_alignment=k_alignment,
            retain_scale_rows=bool(retain_scale_rows),
        )
        return packed.weight
