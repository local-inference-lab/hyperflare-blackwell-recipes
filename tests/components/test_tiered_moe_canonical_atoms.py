# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for canonical multi-extent MXFP4 atom packing and multi-TP export variants."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    MAX_CANONICAL_ATOMS_PER_EXPERT,
    ExpertSlabLayout,
    TieredExpertExtentPacker,
    TieredMoeConfig,
    _w4a8_n64_perm_indices,
    repack_w4a8_weight,
    unrepack_w4a8_to_logical,
    unrepack_w4a8_weight,
)
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from ignition.parameters import ParameterContext, UnifiedExportVariant


class _FakeW4A8Value:
    def __init__(
        self,
        *,
        w13_rp: torch.Tensor,
        w2_rp: torch.Tensor,
        w13_sfb: torch.Tensor,
        w2_sfb: torch.Tensor,
        num_experts: int,
        n64_repack: bool,
        source_format: str = "fp4_e8m0_k32",
    ) -> None:
        self.w13_rp = w13_rp
        self.w2_rp = w2_rp
        self.w13_sfb = w13_sfb
        self.w2_sfb = w2_sfb
        self.num_experts = num_experts
        self.n64_repack = n64_repack
        self.source_format = source_format


class _FakeW4A8Rep:
    def __init__(self, *, quant_mode: str, layout: str, value: _FakeW4A8Value) -> None:
        self.quant_mode = quant_mode
        self.layout = layout
        self.value = value


class _FakeW4A8Impl:
    def __init__(
        self,
        *,
        w13_rp: torch.Tensor,
        w2_rp: torch.Tensor,
        w13_sfb: torch.Tensor,
        w2_sfb: torch.Tensor,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        n64_repack: bool,
        source_format: str = "fp4_e8m0_k32",
    ) -> None:
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.nvfp4_csf = None
        self.plan = SimpleNamespace(
            num_experts=num_experts,
            quant_modes=("w4a8_mx",),
            source_format=source_format,
            activation="silu",
            w13_layout="w13",
        )
        self.w1_fp4 = w13_rp
        self.w2_fp4 = w2_rp
        self.w1_blockscale = w13_sfb
        self.w2_blockscale = w2_sfb
        self.a1_gscale = torch.ones((num_experts,), dtype=torch.float32)
        self.w1_alphas = torch.ones((num_experts,), dtype=torch.float32)
        self.a2_gscale = torch.ones((num_experts,), dtype=torch.float32)
        self.w2_alphas = torch.ones((num_experts,), dtype=torch.float32)
        self.representation = _FakeW4A8Rep(
            quant_mode="w4a8_mx",
            layout="w4a8_qmma",
            value=_FakeW4A8Value(
                w13_rp=w13_rp,
                w2_rp=w2_rp,
                w13_sfb=w13_sfb,
                w2_sfb=w2_sfb,
                num_experts=num_experts,
                n64_repack=n64_repack,
                source_format=source_format,
            ),
        )


def _make_fake_w4a8_prepared(
    *,
    w3_u8: torch.Tensor,
    w1_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    w13_sfb: torch.Tensor,
    w2_sfb: torch.Tensor,
    hidden_size: int,
    intermediate_size: int,
    n64_repack: bool,
) -> fused_moe.PreparedExperts:
    num_experts = int(w3_u8.shape[0])
    w13_logical = torch.cat((w3_u8, w1_u8), dim=1).contiguous()
    w13_rp = repack_w4a8_weight(
        w13_logical,
        size_n=2 * intermediate_size,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=intermediate_size,
    )
    w2_rp = repack_w4a8_weight(
        w2_u8,
        size_n=hidden_size,
        size_k=intermediate_size,
        n64_repack=n64_repack,
        group_rows=hidden_size,
    )
    impl = _FakeW4A8Impl(
        w13_rp=w13_rp,
        w2_rp=w2_rp,
        w13_sfb=w13_sfb.contiguous(),
        w2_sfb=w2_sfb.contiguous(),
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n64_repack=n64_repack,
    )
    outer_plan = SimpleNamespace(
        geometry=SimpleNamespace(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
        _impl=impl.plan,
    )
    prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(prepared, "plan", outer_plan)
    object.__setattr__(prepared, "_impl", impl)
    return prepared


def _simulate_strided_initializers(
    specs: tuple,
    target_buffers: dict[int, tuple[torch.Tensor, int]],
) -> None:
    """Apply 2D and 3D ``StridedInitializerSpec`` transfers from segment files into CPU byte buffers."""
    for spec in specs:
        seg_bytes = Path(spec.source_path).read_bytes()
        for field in spec.fields:
            matched = None
            for base_addr, (buf, buf_nbytes) in target_buffers.items():
                if base_addr <= field.address < base_addr + buf_nbytes:
                    matched = (base_addr, buf)
                    break
            assert matched is not None, f"field address {field.address:#x} not found in target buffers"
            base_addr, buf = matched
            flat = buf.view(torch.uint8).reshape(-1)
            rel_dst_base = field.address - base_addr
            inner_count = int(getattr(field, "inner_count", 1))
            inner_src_stride = int(getattr(field, "inner_source_stride", 0))
            inner_dst_stride = int(getattr(field, "inner_destination_stride", 0))
            for r in range(spec.record_count):
                rec_src = spec.source_offset + r * spec.record_stride + field.source_offset
                rec_dst = rel_dst_base + r * field.destination_stride
                for i in range(inner_count):
                    src_off = rec_src + i * inner_src_stride
                    dst_off = rec_dst + i * inner_dst_stride
                    chunk = seg_bytes[src_off : src_off + field.nbytes]
                    assert len(chunk) == field.nbytes
                    flat[dst_off : dst_off + field.nbytes] = torch.frombuffer(
                        bytearray(chunk), dtype=torch.uint8,
                    )


def _unpack_atoms_reference_cpu(
    raw_slab: torch.Tensor,
    *,
    atoms_per_expert: int,
    atom_bytes: int,
    hidden_size: int,
    i_atom: int,
    n64_repack: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation matching ``unpack_canonical_w4a8_slot_range`` in ``unpack_w4a8.cuh``."""
    b_half_atom = i_atom * (hidden_size // 2)
    b_w2_atom = hidden_size * (i_atom // 2)
    i_local = atoms_per_expert * i_atom
    w3_parts = []
    w1_parts = []
    w2_parts = []
    for c in range(atoms_per_expert):
        atom = raw_slab[c * atom_bytes : (c + 1) * atom_bytes]
        w3_parts.append(atom[0:b_half_atom].reshape(i_atom, hidden_size // 2))
        w1_parts.append(atom[b_half_atom : 2 * b_half_atom].reshape(i_atom, hidden_size // 2))
        w2_parts.append(atom[2 * b_half_atom : 2 * b_half_atom + b_w2_atom].reshape(hidden_size, i_atom // 2))
    w13_logical = torch.cat((torch.cat(w3_parts, dim=0), torch.cat(w1_parts, dim=0)), dim=0).unsqueeze(0)
    w2_logical = torch.cat(w2_parts, dim=1).unsqueeze(0)
    w13_rp = repack_w4a8_weight(
        w13_logical,
        size_n=2 * i_local,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=i_local,
    )
    w2_rp = repack_w4a8_weight(
        w2_logical,
        size_n=hidden_size,
        size_k=i_local,
        n64_repack=n64_repack,
        group_rows=hidden_size,
    )
    return w13_rp.squeeze(0), w2_rp.squeeze(0)


def test_unified_export_variants_optional_resident_for_lcm_shards(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    combo = TieredMoeOffloadParameters(
        enabled=True,
        offload_only=False,
        default_predictor_model="deepseek41",
    )
    offload_only = replace(combo, offload_only=True)
    disabled = replace(combo, enabled=False)

    ctx_single = ParameterContext(
        recipe=RECIPE, world_size=4, gpus=sm120 * 4, command="export", lcm_shards=None,
    )
    assert offload_only.unified_export_variants(ctx_single, kernel_cache=tmp_path / "k") is None
    assert disabled.unified_export_variants(ctx_single, kernel_cache=tmp_path / "k") is None

    single_variants = combo.unified_export_variants(ctx_single, kernel_cache=tmp_path / "k")
    assert single_variants is not None and len(single_variants) == 2
    res_single, off_single = single_variants
    assert isinstance(res_single, UnifiedExportVariant)
    assert isinstance(off_single, UnifiedExportVariant)
    assert res_single.label == "resident"
    assert off_single.label == "offload"
    assert res_single.optional_on_capacity_error is False
    assert off_single.optional_on_capacity_error is False
    assert res_single.group.enabled is False
    assert off_single.group.enabled is True
    assert off_single.group.offload_only is True
    assert res_single.group.extents_dir == off_single.group.extents_dir

    # With lcm_shards set (multi-TP unified export), resident variants opt into capacity-error
    # skipping while TP1/TP2/TP4 share one canonical extents directory.
    extents_dirs = set()
    for world_size in (1, 2, 4):
        ctx_lcm = ParameterContext(
            recipe=RECIPE,
            world_size=world_size,
            gpus=sm120 * world_size,
            command="export",
            lcm_shards=4,
        )
        variants = combo.unified_export_variants(ctx_lcm, kernel_cache=tmp_path / "k")
        assert variants is not None and len(variants) == 2
        res_v, off_v = variants
        assert isinstance(res_v, UnifiedExportVariant)
        assert isinstance(off_v, UnifiedExportVariant)
        assert res_v.optional_on_capacity_error is True
        assert off_v.optional_on_capacity_error is False
        assert res_v.group.extents_dir == off_v.group.extents_dir
        extents_dirs.add(res_v.group.extents_dir)
    assert len(extents_dirs) == 1

    # Explicit staging_dir pins the shared extents directory inside the staging tree.
    staging = tmp_path / "staging"
    ctx_stage = ParameterContext(
        recipe=RECIPE, world_size=2, gpus=sm120 * 2, command="export", lcm_shards=4,
    )
    res_st, off_st = combo.unified_export_variants(
        ctx_stage, kernel_cache=tmp_path / "k", staging_dir=staging,
    )
    assert res_st.group.extents_dir == str(staging / "tiered-moe-extents")
    assert off_st.group.extents_dir == str(staging / "tiered-moe-extents")
    assert res_st.optional_on_capacity_error is True
    assert off_st.optional_on_capacity_error is False

    # Root ParameterGroup.unified_export_entries propagates optional_on_capacity_error cleanly.
    root_combo = replace(RECIPE.parameters, tiered_moe_offload=combo)
    entries_lcm = root_combo.unified_export_entries(ctx_stage, kernel_cache=tmp_path / "k", staging_dir=staging)
    assert entries_lcm is not None and len(entries_lcm) == 2
    assert entries_lcm[0].label == "resident" and entries_lcm[0].optional_on_capacity_error is True
    assert entries_lcm[1].label == "offload" and entries_lcm[1].optional_on_capacity_error is False
    plan_lcm = root_combo.unified_export_plan(ctx_stage, kernel_cache=tmp_path / "k", staging_dir=staging)
    assert plan_lcm is not None and len(plan_lcm) == 2
    assert plan_lcm[0][0] == "resident" and plan_lcm[1][0] == "offload"


@pytest.mark.parametrize(
    ("hidden_size", "intermediate_size", "n64_repack"),
    [
        (256, 256, False),
        (256, 512, False),
        (256, 128, True),
        (256, 256, True),
        (512, 576, True),
    ],
)
def test_w4a8_repack_unrepack_roundtrip_and_cuda_formula_equivalence(
    hidden_size: int, intermediate_size: int, n64_repack: bool,
):
    from flashinfer.experimental.b12x.moe.fused_moe._impl import (
        _copy_qweight_to_w4a8_rp_inplace,
        _w4a8_rp_shape,
    )

    gen = torch.Generator().manual_seed(1234 + intermediate_size + int(n64_repack))
    E = 2
    w3_u8 = torch.randint(0, 256, (E, intermediate_size, hidden_size // 2), dtype=torch.uint8, generator=gen)
    w1_u8 = torch.randint(0, 256, (E, intermediate_size, hidden_size // 2), dtype=torch.uint8, generator=gen)
    w2_u8 = torch.randint(0, 256, (E, hidden_size, intermediate_size // 2), dtype=torch.uint8, generator=gen)

    w13_logical = torch.cat((w3_u8, w1_u8), dim=1).contiguous()
    w13_rp = repack_w4a8_weight(
        w13_logical,
        size_n=2 * intermediate_size,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=intermediate_size,
    )
    w2_rp = repack_w4a8_weight(
        w2_u8,
        size_n=hidden_size,
        size_k=intermediate_size,
        n64_repack=n64_repack,
        group_rows=hidden_size,
    )
    if not n64_repack:
        assert tuple(w13_rp.shape) == (E, *_w4a8_rp_shape(2 * intermediate_size, hidden_size))
        assert tuple(w2_rp.shape) == (E, *_w4a8_rp_shape(hidden_size, intermediate_size))
        # Cross-check against b12x's own CPU reference repacker bit-for-bit.
        ref_w13 = torch.empty_like(w13_rp)
        ref_w2 = torch.empty_like(w2_rp)
        for e in range(E):
            _copy_qweight_to_w4a8_rp_inplace(
                ref_w13[e],
                w13_logical[e].view(torch.int32).reshape(2 * intermediate_size, hidden_size // 8),
                size_k=hidden_size,
                size_n=2 * intermediate_size,
            )
            _copy_qweight_to_w4a8_rp_inplace(
                ref_w2[e],
                w2_u8[e].view(torch.int32).reshape(hidden_size, intermediate_size // 8),
                size_k=intermediate_size,
                size_n=hidden_size,
            )
        assert torch.equal(w13_rp, ref_w13)
        assert torch.equal(w2_rp, ref_w2)

    rec_w3, rec_w1, rec_w2 = unrepack_w4a8_to_logical(
        w13_rp,
        w2_rp,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n64_repack=n64_repack,
    )
    assert torch.equal(rec_w3, w3_u8)
    assert torch.equal(rec_w1, w1_u8)
    assert torch.equal(rec_w2, w2_u8)

    # Verify element-by-element agreement with the exact index arithmetic used in unpack_w4a8.cuh.
    if n64_repack:
        for logical_m, repacked_m, rows, g_rows, size_k in (
            (w13_logical[0], w13_rp[0], 2 * intermediate_size, intermediate_size, hidden_size),
            (w2_u8[0], w2_rp[0], hidden_size, hidden_size, intermediate_size),
        ):
            q_cols = size_k // 8
            src_i32 = logical_m.view(torch.int32).reshape(rows, q_cols)
            dst_flat = repacked_m.reshape(-1)
            group_words = g_rows * q_cols
            full_n_tiles = g_rows // 128
            full_n_words = full_n_tiles * 128 * q_cols
            full_k_tiles = q_cols // 16
            sample_indices = sorted(
                {
                    0,
                    1,
                    31,
                    32,
                    127,
                    128,
                    511,
                    1024,
                    2047,
                    2048,
                    min(dst_flat.numel() - 1, full_n_words),
                    min(dst_flat.numel() - 1, group_words),
                    dst_flat.numel() - 1,
                }
            )
            for idx in sample_indices:
                group = idx // group_words
                group_local = idx - group * group_words
                if (g_rows % 128) != 0 and group_local >= full_n_words:
                    nt = full_n_tiles
                    n_rows = g_rows % 128
                    within_n = group_local - full_n_words
                else:
                    nt = group_local // (128 * q_cols)
                    n_rows = 128
                    within_n = group_local - nt * 128 * q_cols
                full_k_words = full_k_tiles * n_rows * 16
                if (q_cols % 16) != 0 and within_n >= full_k_words:
                    kt = full_k_tiles
                    within_kt = within_n - full_k_words
                else:
                    kt = within_n // (n_rows * 16)
                    within_kt = within_n - kt * n_rows * 16
                n32_count = n_rows // 32
                k32 = within_kt // (n32_count * 128)
                within_k32 = within_kt - k32 * n32_count * 128
                n32 = within_k32 // 128
                inner = within_k32 - n32 * 128
                n8 = inner & 3
                combined = inner >> 2
                cgrp = combined & 3
                r8 = combined >> 2
                row = group * g_rows + nt * 128 + n32 * 32 + n8 * 8 + r8
                col = kt * 16 + k32 * 4 + cgrp
                assert int(dst_flat[idx].item()) == int(src_i32[row, col].item())
    else:
        q_cols = hidden_size // 8
        src_i32 = w13_logical[0].view(torch.int32).reshape(2 * intermediate_size, q_cols)
        dst_flat = w13_rp[0].reshape(-1)
        nt = (2 * intermediate_size) // 256
        kt = hidden_size // 128
        for idx in (0, 1, 15, 31, 128, 511, 4095, 4096, dst_flat.numel() - 1):
            in_tile = idx & 4095
            tile_id = idx >> 12
            k_t = tile_id % kt
            n_t = tile_id // kt
            assert n_t < nt
            n8i = in_tile & 3
            tmp = in_tile >> 2
            combined = tmp & 31
            cgrp = combined & 3
            r8 = combined >> 2
            tmp >>= 5
            n8c = tmp & 7
            k32 = tmp >> 3
            row = n_t * 256 + n8c * 32 + n8i * 8 + r8
            col = k_t * 16 + k32 * 4 + cgrp
            assert int(dst_flat[idx].item()) == int(src_i32[row, col].item())


@pytest.mark.parametrize("group_rows", [None, 384])
def test_w4a8_down_projection_has_one_padded_row_group(group_rows):
    from flashinfer.experimental.b12x.moe.fused_moe._impl import _copy_qweight_to_w4a8_rp_inplace

    hidden, inter = 384, 352
    gen = torch.Generator().manual_seed(42)
    w13 = torch.randint(256, (2, 2 * inter, hidden // 2), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(256, (2, hidden, inter // 2), dtype=torch.uint8, generator=gen)
    packed13 = repack_w4a8_weight(w13, size_n=2 * inter, size_k=hidden, n64_repack=False, group_rows=inter)
    packed2 = repack_w4a8_weight(w2, size_n=hidden, size_k=inter, n64_repack=False, group_rows=group_rows)

    # The b12x CPU reference takes complete 256 x 128 tiles. Only W13 splits its row padding.
    padded = torch.nn.functional.pad(w2, (0, (384 - inter) // 2, 0, 512 - hidden))
    expected = torch.empty_like(packed2)
    for dst, src in zip(expected, padded, strict=True):
        _copy_qweight_to_w4a8_rp_inplace(dst, src.view(torch.int32), size_n=512, size_k=384)
    assert torch.equal(packed2, expected)
    up, gate, down = unrepack_w4a8_to_logical(
        packed13, packed2, hidden_size=hidden, intermediate_size=inter, n64_repack=False,
    )
    assert torch.equal(up, w13[:, :inter])
    assert torch.equal(gate, w13[:, inter:])
    assert torch.equal(down, w2)


def test_canonical_multi_extent_packing_across_tp4_tp2_tp1_and_manifest_reuse(tmp_path: Path):
    L, E = 3, 4
    H, I_full, M = 256, 512, 4
    I_atom = I_full // M  # 128
    b_half_atom = I_atom * (H // 2)  # 16384
    b_w2_atom = H * (I_atom // 2)  # 16384
    atom_bytes = 2 * b_half_atom + b_w2_atom  # 49152 == 12 * 4 KiB
    assert atom_bytes % ALIGN_4K == 0

    gen = torch.Generator().manual_seed(2026)
    # Full logical checkpoint weights for L layers.
    full_layers = [
        (
            torch.randint(0, 256, (E, I_full, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, I_full, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, H, I_full // 2), dtype=torch.uint8, generator=gen),
        )
        for _ in range(L)
    ]

    def _sfb_for_shard(layer_idx: int, world_size: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        I_local = I_full // world_size
        g = torch.Generator().manual_seed(9000 + layer_idx * 31 + world_size * 7 + rank)
        w13_sfb = torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=g)
        w2_sfb = torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=g)
        return w13_sfb, w2_sfb

    def _shard_logical(layer_idx: int, world_size: int, rank: int):
        w3_full, w1_full, w2_full = full_layers[layer_idx]
        I_local = I_full // world_size
        r0, r1 = rank * I_local, (rank + 1) * I_local
        return (
            w3_full[:, r0:r1, :].contiguous(),
            w1_full[:, r0:r1, :].contiguous(),
            w2_full[:, :, r0 // 2 : r1 // 2].contiguous(),
        )

    base_dir = tmp_path / "shared_extents"
    # Force multi-segment splits across layer boundaries (5 recs/seg -> [5, 5, 2] for 12 total recs).
    max_seg_bytes = 5 * atom_bytes

    # Step 1: Pack TP4 ranks 0..3 (ranks 0..1 resident via unrepack fallback; ranks 2..3 offload via logical_loader).
    tp4_packers: list[TieredExpertExtentPacker] = []
    for rank in range(4):
        cfg = TieredMoeConfig(
            num_layers=L,
            num_experts=E,
            hidden_size=H,
            intermediate_size=I_full // 4,
            top_k=2,
            extents_dir=base_dir / f"tp4_rank{rank}",
            predictor_mode="none",
            rank=rank,
            world_size=4,
            lcm_shards=M,
            shared_base_dir=base_dir,
            model_tag="deepseek41",
            checkpoint_key="deadbeef12345678",
        )
        packer = TieredExpertExtentPacker(cfg, canonical_segment_max_bytes=max_seg_bytes)
        for l in range(L):
            w3_s, w1_s, w2_s = _shard_logical(l, 4, rank)
            w13_sfb, w2_sfb = _sfb_for_shard(l, 4, rank)
            prepared = _make_fake_w4a8_prepared(
                w3_u8=w3_s,
                w1_u8=w1_s,
                w2_u8=w2_s,
                w13_sfb=w13_sfb,
                w2_sfb=w2_sfb,
                hidden_size=H,
                intermediate_size=I_full // 4,
                n64_repack=True,
            )
            if rank < 2:
                packer.attach_resident_layer(l, prepared)
            else:
                packer.load_or_ingest(
                    l,
                    lambda p=prepared: p,
                    device=torch.device("cpu"),
                    logical_loader=lambda l=l, r=rank: _shard_logical(l, 4, r),
                )
        dir_path, seg_paths, layout = packer.finalize()
        assert packer.uses_canonical_atoms is True
        assert layout.atoms_per_expert == 1
        assert layout.atom_bytes == atom_bytes
        assert layout.i_atom == I_atom
        assert layout.first_atom == rank
        assert layout.n64_repack is True
        assert dir_path.stat().st_size == L * E * 2 * 24
        # 3 atom segments ([5, 5, 2]) + 1 SFB segment (all 12 recs fit in max_seg_bytes).
        assert len(seg_paths) == 4
        assert packer.segment_names == (
            f"shard-{rank:02d}/extents-experts-seg-000",
            f"shard-{rank:02d}/extents-experts-seg-001",
            f"shard-{rank:02d}/extents-experts-seg-002",
            f"tp4/rank-{rank}/extents-experts-sfb-000",
        )
        tp4_packers.append(packer)

    # Verify direct logical_loader vs inverse-repack fallback produce byte-identical atom files.
    alt_base = tmp_path / "alt_compare"
    cfg_alt = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_full // 4, top_k=2,
        extents_dir=alt_base / "tp4_rank0", predictor_mode="none", rank=0, world_size=4,
        lcm_shards=M, shared_base_dir=alt_base, model_tag="deepseek41", checkpoint_key="deadbeef12345678",
    )
    p_alt = TieredExpertExtentPacker(cfg_alt, canonical_segment_max_bytes=max_seg_bytes)
    for l in range(L):
        w3_s, w1_s, w2_s = _shard_logical(l, 4, 0)
        w13_sfb, w2_sfb = _sfb_for_shard(l, 4, 0)
        prep = _make_fake_w4a8_prepared(
            w3_u8=w3_s, w1_u8=w1_s, w2_u8=w2_s, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
            hidden_size=H, intermediate_size=I_full // 4, n64_repack=True,
        )
        p_alt.ingest_layer(
            l, prep, device=torch.device("cpu"), logical_loader=lambda l=l: _shard_logical(l, 4, 0),
        )
    p_alt.finalize()
    def _published_atom_seg(root: Path, c: int, k: int) -> Path:
        meta = json.loads((root / "canonical_mxfp4_atoms" / f"atom_{c:02d}.manifest.json").read_text())
        return root / "canonical_mxfp4_atoms" / meta["segments_dir"] / f"atom_{c:02d}_seg_{k:03d}.bin"

    for k in range(3):
        b_inv = _published_atom_seg(base_dir, 0, k).read_bytes()
        b_dir = _published_atom_seg(alt_base, 0, k).read_bytes()
        assert b_inv == b_dir

    # Record atom segment inode & mtime before TP2 and TP1 reuse them.
    atom_stats_before = {
        (c, k): (
            _published_atom_seg(base_dir, c, k).stat().st_ino,
            _published_atom_seg(base_dir, c, k).stat().st_mtime_ns,
        )
        for c in range(M)
        for k in range(3)
    }

    def _forbidden_logical_loader():
        raise AssertionError("logical_loader must not be called when canonical atoms already exist")

    # Step 2: Pack TP2 (ranks 0..1, C=2) and TP1 (rank 0, C=4) reusing shared atoms without rewriting.
    for world_size in (2, 1):
        C = M // world_size
        I_local = I_full // world_size
        for rank in range(world_size):
            cfg = TieredMoeConfig(
                num_layers=L,
                num_experts=E,
                hidden_size=H,
                intermediate_size=I_local,
                top_k=2,
                extents_dir=base_dir / f"tp{world_size}_rank{rank}",
                predictor_mode="none",
                rank=rank,
                world_size=world_size,
                lcm_shards=M,
                shared_base_dir=base_dir,
                model_tag="deepseek41",
                checkpoint_key="deadbeef12345678",
            )
            packer = TieredExpertExtentPacker(cfg, canonical_segment_max_bytes=max_seg_bytes)
            for l in range(L):
                w3_s, w1_s, w2_s = _shard_logical(l, world_size, rank)
                w13_sfb, w2_sfb = _sfb_for_shard(l, world_size, rank)
                prep = _make_fake_w4a8_prepared(
                    w3_u8=w3_s, w1_u8=w1_s, w2_u8=w2_s, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
                    hidden_size=H, intermediate_size=I_local, n64_repack=False,
                )
                packer.load_or_ingest(
                    l,
                    lambda p=prep: p,
                    device=torch.device("cpu"),
                    logical_loader=_forbidden_logical_loader,
                )
            dir_path, seg_paths, layout = packer.finalize()
            assert packer.uses_canonical_atoms is True
            assert layout.atoms_per_expert == C
            assert layout.first_atom == rank * C
            assert layout.n64_repack is False
            assert dir_path.stat().st_size == L * E * (C + 1) * 24

            expected_names = tuple(
                f"shard-{c:02d}/extents-experts-seg-{k:03d}"
                for c in range(rank * C, (rank + 1) * C)
                for k in range(3)
            ) + (f"tp{world_size}/rank-{rank}/extents-experts-sfb-000",)
            assert packer.segment_names == expected_names

            # Verify directory.bin entries assemble exact raw slabs and unpack identically to w13_rp/w2_rp.
            raw_dir = dir_path.read_bytes()
            entries = list(struct.iter_unpack("<IIQQ", raw_dir))
            assert len(entries) == L * E * (C + 1)
            seg_data = [p.read_bytes() for p in seg_paths]
            for l in range(L):
                w3_s, w1_s, w2_s = _shard_logical(l, world_size, rank)
                w13_sfb, w2_sfb = _sfb_for_shard(l, world_size, rank)
                expected_prep = _make_fake_w4a8_prepared(
                    w3_u8=w3_s, w1_u8=w1_s, w2_u8=w2_s, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
                    hidden_size=H, intermediate_size=I_local, n64_repack=False,
                )
                for e in range(E):
                    exp_idx = l * E + e
                    slab = torch.zeros((layout.slab_bytes,), dtype=torch.uint8)
                    for j in range(C):
                        seg_i, _pad, rel_off, nbytes = entries[exp_idx * (C + 1) + j]
                        assert nbytes == atom_bytes
                        slab[j * atom_bytes : (j + 1) * atom_bytes] = torch.frombuffer(
                            bytearray(seg_data[seg_i][rel_off : rel_off + nbytes]), dtype=torch.uint8,
                        )
                    seg_i, _pad, rel_off, nbytes = entries[exp_idx * (C + 1) + C]
                    assert nbytes == layout.sfb_aligned_bytes
                    slab[C * atom_bytes : C * atom_bytes + nbytes] = torch.frombuffer(
                        bytearray(seg_data[seg_i][rel_off : rel_off + nbytes]), dtype=torch.uint8,
                    )
                    unpacked_w13, unpacked_w2 = _unpack_atoms_reference_cpu(
                        slab,
                        atoms_per_expert=C,
                        atom_bytes=atom_bytes,
                        hidden_size=H,
                        i_atom=I_atom,
                        n64_repack=False,
                    )
                    assert torch.equal(unpacked_w13, expected_prep._impl.w1_fp4[e])
                    assert torch.equal(unpacked_w2, expected_prep._impl.w2_fp4[e])
                    sfb_base = C * atom_bytes
                    assert torch.equal(
                        slab[sfb_base : sfb_base + layout.b_w1s],
                        w13_sfb[e].reshape(-1),
                    )
                    assert torch.equal(
                        slab[sfb_base + layout.b_w1s : sfb_base + layout.b_w1s + layout.b_w2s],
                        w2_sfb[e].reshape(-1),
                    )

    # Confirm zero atom files were rewritten during TP2 and TP1 packing.
    for (c, k), before in atom_stats_before.items():
        st = _published_atom_seg(base_dir, c, k).stat()
        assert (st.st_ino, st.st_mtime_ns) == before


@pytest.mark.parametrize(("world_size", "rank", "n64_repack"), [(4, 2, True), (2, 1, False)])
def test_canonical_resident_strided_initializers_2d_and_3d_scatter_reconstruction(
    tmp_path: Path, world_size: int, rank: int, n64_repack: bool,
):
    L, E = 3, 4
    H, I_full, M = 256, 512, 4
    I_atom = I_full // M
    C = M // world_size
    I_local = I_full // world_size
    atom_bytes = 2 * I_atom * (H // 2) + H * (I_atom // 2)

    gen = torch.Generator().manual_seed(777 + world_size * 10 + rank)
    layers_logical = [
        (
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=gen),
        )
        for _ in range(L)
    ]

    base_dir = tmp_path / f"res_tp{world_size}"
    cfg = TieredMoeConfig(
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_local,
        top_k=2,
        extents_dir=base_dir / f"tp{world_size}_rank{rank}",
        predictor_mode="none",
        rank=rank,
        world_size=world_size,
        lcm_shards=M,
        shared_base_dir=base_dir,
        model_tag="deepseek41",
    )
    # 5 records per segment splits layer 1 across seg 0 and seg 1.
    packer = TieredExpertExtentPacker(cfg, canonical_segment_max_bytes=5 * atom_bytes)
    prepared_layers = []
    for l, (w3_u8, w1_u8, w2_u8, w13_sfb, w2_sfb) in enumerate(layers_logical):
        prep = _make_fake_w4a8_prepared(
            w3_u8=w3_u8,
            w1_u8=w1_u8,
            w2_u8=w2_u8,
            w13_sfb=w13_sfb,
            w2_sfb=w2_sfb,
            hidden_size=H,
            intermediate_size=I_local,
            n64_repack=n64_repack,
        )
        packer.attach_resident_layer(l, prep)
        prepared_layers.append(prep)

    specs = packer.build_strided_initializers()
    assert len(specs) > 0

    # Verify payload naming and 2D-vs-3D field geometry.
    for spec in specs:
        assert spec.payload_name.startswith(("shard-", f"tp{world_size}/rank-{rank}/"))
        if C == 1:
            assert all(int(getattr(f, "inner_count", 1)) == 1 for f in spec.fields)
        elif spec.payload_name.startswith("shard-"):
            assert len(spec.fields) == 3
            assert spec.fields[0].inner_count == 1
            assert spec.fields[1].inner_count == 1
            assert spec.fields[2].inner_count == H

    # Simulate Helios loading all resident tensors from zeroed GPU memory via StridedInitializerSpec.
    target_buffers: dict[int, tuple[torch.Tensor, int]] = {}
    simulated: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for prep in prepared_layers:
        impl = prep._impl
        dst_w13 = torch.zeros_like(impl.w1_fp4)
        dst_w2 = torch.zeros_like(impl.w2_fp4)
        dst_w13_sfb = torch.zeros_like(impl.w1_blockscale)
        dst_w2_sfb = torch.zeros_like(impl.w2_blockscale)
        for orig, dst in (
            (impl.w1_fp4, dst_w13),
            (impl.w2_fp4, dst_w2),
            (impl.w1_blockscale, dst_w13_sfb),
            (impl.w2_blockscale, dst_w2_sfb),
        ):
            target_buffers[int(orig.data_ptr())] = (dst, orig.numel() * orig.element_size())
        simulated.append((dst_w13, dst_w2, dst_w13_sfb, dst_w2_sfb))

    _simulate_strided_initializers(specs, target_buffers)

    for l, ((w3_u8, w1_u8, w2_u8, w13_sfb, w2_sfb), (dst_w13, dst_w2, dst_w13_sfb, dst_w2_sfb)) in enumerate(
        zip(layers_logical, simulated, strict=True)
    ):
        expected_w13_logical = torch.cat((w3_u8, w1_u8), dim=1).contiguous()
        assert torch.equal(dst_w13.view(torch.uint8).reshape_as(expected_w13_logical), expected_w13_logical)
        assert torch.equal(dst_w2.view(torch.uint8).reshape_as(w2_u8), w2_u8)
        assert torch.equal(dst_w13_sfb, w13_sfb)
        assert torch.equal(dst_w2_sfb, w2_sfb)

        # In-place startup repack reproduces the exact b12x W4A8 tensors used by serving graphs.
        repacked_w13 = repack_w4a8_weight(
            dst_w13.view(torch.uint8).reshape(E, 2 * I_local, H // 2),
            size_n=2 * I_local,
            size_k=H,
            n64_repack=n64_repack,
            group_rows=I_local,
        )
        repacked_w2 = repack_w4a8_weight(
            dst_w2.view(torch.uint8).reshape(E, H, I_local // 2),
            size_n=H,
            size_k=I_local,
            n64_repack=n64_repack,
            group_rows=H,
        )
        assert torch.equal(repacked_w13, prepared_layers[l]._impl.w1_fp4)
        assert torch.equal(repacked_w2, prepared_layers[l]._impl.w2_fp4)


def test_attachment_canonical_properties_zero_ranges_and_legacy_fallback(tmp_path: Path):
    L, E, H, I_full, M = 2, 2, 256, 512, 4
    I_local = I_full // 4

    # Invalid lcm_shards validation.
    with pytest.raises(ValueError, match="divisible by world_size"):
        TieredMoeConfig(
            num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=2,
            extents_dir=tmp_path / "bad", world_size=3, lcm_shards=4,
        )

    # Resident canonical attachment exposes uses_canonical_w4a8_atoms and zero_ranges (no unused weight accessor).
    res_params = TieredMoeOffloadParameters(
        enabled=False,
        extents_dir=str(tmp_path / "canon_shared"),
    )
    att_res = TieredMoeAttachment.configure(
        res_params,
        model_tag="deepseek41",
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_local,
        top_k=2,
        kernel_cache=tmp_path / "kernels",
        checkpoint_key="0123456789abcdef",
        rank=0,
        world_size=4,
        lcm_shards=M,
    )
    assert att_res.enabled is False
    assert att_res.shares_resident_slabs is True
    assert att_res.uses_canonical_w4a8_atoms is False  # Not determined until layers are attached.

    gen = torch.Generator().manual_seed(42)
    layers = []
    expected_zero_ranges: list[tuple[int, int]] = []
    for _ in range(L):
        w3_u8 = torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen)
        w1_u8 = torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen)
        w2_u8 = torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=gen)
        w13_sfb = torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=gen)
        w2_sfb = torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=gen)
        prep = _make_fake_w4a8_prepared(
            w3_u8=w3_u8, w1_u8=w1_u8, w2_u8=w2_u8, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
            hidden_size=H, intermediate_size=I_local, n64_repack=True,
        )
        layers.append(SimpleNamespace(experts=SimpleNamespace(experts=prep)))
        impl = prep._impl
        for t in (impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale):
            expected_zero_ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))

    weights = SimpleNamespace(layers=tuple(layers))
    assert att_res.bind_weights(weights, device=torch.device("cpu"), core_storage=None) is None
    assert att_res.uses_canonical_w4a8_atoms is True
    assert isinstance(att_res.canonical_w4a8_layout, ExpertSlabLayout)
    assert not hasattr(att_res, "resident_layer_weights")
    assert not hasattr(att_res.slab_packer, "resident_layer_weights")
    assert att_res.zero_ranges() == tuple(expected_zero_ranges)
    export_kw = att_res.export_kwargs(stream=None, graph_pool=None, core_storage=None, serving_graph_names=())
    assert len(export_kw["strided_initializers"]) > 0

    # Corrupting a shared atom segment causes SHA-256 verification to reject reuse.
    atom_meta = json.loads(
        (tmp_path / "canon_shared" / "canonical_mxfp4_atoms" / "atom_00.manifest.json").read_text()
    )
    atom_seg = (
        tmp_path / "canon_shared" / "canonical_mxfp4_atoms" / atom_meta["segments_dir"] / "atom_00_seg_000.bin"
    )
    raw = bytearray(atom_seg.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    atom_seg.write_bytes(bytes(raw))
    att_corrupt = TieredMoeAttachment.configure(
        res_params,
        model_tag="deepseek41",
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_local,
        top_k=2,
        kernel_cache=tmp_path / "kernels",
        checkpoint_key="0123456789abcdef",
        rank=0,
        world_size=4,
        lcm_shards=M,
    )
    with pytest.raises(ValueError, match="SHA-256 verification"):
        att_corrupt.bind_weights(weights, device=torch.device("cpu"), core_storage=None)

    # Non-MXFP4 layers (NVFP4) preserve single-extent mode even when lcm_shards > 1.
    nvfp4_params = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "nvfp4_shared"))
    att_nv = TieredMoeAttachment.configure(
        nvfp4_params,
        model_tag="qwen38",
        num_layers=1,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
        top_k=2,
        kernel_cache=tmp_path / "kernels",
        rank=0,
        world_size=2,
        lcm_shards=4,
    )
    nv_impl = SimpleNamespace(
        nvfp4_csf=None,
        representation=None,
        plan="impl-plan",
        w1_fp4=torch.randint(0, 256, (2, 32), dtype=torch.uint8, generator=gen),
        w2_fp4=torch.randint(0, 256, (2, 16), dtype=torch.uint8, generator=gen),
        w1_blockscale=torch.randint(0, 256, (2, 16), dtype=torch.uint8, generator=gen),
        w2_blockscale=torch.randint(0, 256, (2, 16), dtype=torch.uint8, generator=gen),
        a1_gscale=torch.ones(2, dtype=torch.float32),
        w1_alphas=torch.ones(2, dtype=torch.float32),
        a2_gscale=torch.ones(2, dtype=torch.float32),
        w2_alphas=torch.ones(2, dtype=torch.float32),
    )
    nv_prep = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(nv_prep, "plan", "outer-plan")
    object.__setattr__(nv_prep, "_impl", nv_impl)
    att_nv.bind_weights(SimpleNamespace(layers=(SimpleNamespace(experts=SimpleNamespace(experts=nv_prep)),)),
                        device=torch.device("cpu"), core_storage=None)
    assert att_nv.uses_canonical_w4a8_atoms is False
    assert att_nv.canonical_w4a8_layout is None
    assert att_nv.slab_packer is not None and att_nv.slab_packer.segment_names == ()


def test_canonical_w13_layout_enforcement_repack_flag_identity_and_close(tmp_path: Path):
    from hyperflare_recipes.components.tiered_moe.packer import _is_mxfp4_layer, _is_w4a8_mxfp4_layer

    L, E, H, I_full, M = 2, 2, 256, 512, 4
    I_tp4 = I_full // 4
    I_tp2 = I_full // 2
    I_tp1 = I_full
    gen = torch.Generator().manual_seed(99)

    def _make_layer(i_local: int, *, n64: bool, w13_layout: str = "w13"):
        w3_u8 = torch.randint(0, 256, (E, i_local, H // 2), dtype=torch.uint8, generator=gen)
        w1_u8 = torch.randint(0, 256, (E, i_local, H // 2), dtype=torch.uint8, generator=gen)
        w2_u8 = torch.randint(0, 256, (E, H, i_local // 2), dtype=torch.uint8, generator=gen)
        w13_sfb = torch.randint(1, 200, (E, 2 * i_local, H // 32), dtype=torch.uint8, generator=gen)
        w2_sfb = torch.randint(1, 200, (E, H, i_local // 32), dtype=torch.uint8, generator=gen)
        prep = _make_fake_w4a8_prepared(
            w3_u8=w3_u8, w1_u8=w1_u8, w2_u8=w2_u8, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
            hidden_size=H, intermediate_size=i_local, n64_repack=n64,
        )
        prep._impl.plan.w13_layout = w13_layout
        return prep

    # w13_layout != "w13" is rejected from canonical W4A8 mode and falls back to single-extent.
    w31_prep = _make_layer(I_tp4, n64=True, w13_layout="w31")
    w13_prep = _make_layer(I_tp4, n64=True, w13_layout="w13")
    assert _is_w4a8_mxfp4_layer(w31_prep._impl) is False
    assert _is_w4a8_mxfp4_layer(w13_prep._impl) is True
    assert _is_mxfp4_layer(w31_prep._impl) is True
    assert _is_mxfp4_layer(w13_prep._impl) is True

    # Explicit None attributes on representation/value must fall back cleanly to plan.
    none_attr_impl = SimpleNamespace(
        representation=SimpleNamespace(
            quant_mode=None,
            value=SimpleNamespace(
                source_format=None,
                w13_rp=w13_prep._impl.representation.value.w13_rp,
                w2_rp=w13_prep._impl.representation.value.w2_rp,
                w13_sfb=w13_prep._impl.representation.value.w13_sfb,
                w2_sfb=w13_prep._impl.representation.value.w2_sfb,
            ),
        ),
        plan=SimpleNamespace(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", w13_layout=None),
    )
    assert _is_mxfp4_layer(none_attr_impl) is True
    assert _is_w4a8_mxfp4_layer(none_attr_impl) is True
    all_none_impl = SimpleNamespace(
        representation=SimpleNamespace(quant_mode=None, value=SimpleNamespace(source_format=None)),
        plan=SimpleNamespace(quant_mode=None, source_format=None, w13_layout=None),
    )
    assert _is_mxfp4_layer(all_none_impl) is False
    assert _is_w4a8_mxfp4_layer(all_none_impl) is False

    cfg_w31 = TieredMoeConfig(
        num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_tp4, top_k=2,
        extents_dir=tmp_path / "w31_ext", world_size=4, rank=0, lcm_shards=M,
    )
    packer_w31 = TieredExpertExtentPacker(cfg_w31)
    packer_w31.attach_resident_layer(0, w31_prep)
    packer_w31.finalize()
    assert packer_w31.uses_canonical_atoms is False

    # build_strided_initializers emits a 4-byte shared/w4a8-repack-flag initializer setting flag=1.
    cfg_flag = TieredMoeConfig(
        num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_tp4, top_k=2,
        extents_dir=tmp_path / "flag_ext", world_size=4, rank=0, lcm_shards=M,
        shared_base_dir=tmp_path / "flag_shared", model_tag="deepseek41",
    )
    packer_flag = TieredExpertExtentPacker(cfg_flag)
    packer_flag.attach_resident_layer(0, w13_prep)
    repack_flag = torch.zeros((1,), dtype=torch.int32)
    specs = packer_flag.build_strided_initializers(repack_flag=repack_flag)
    flag_specs = [s for s in specs if s.payload_name == "shared/w4a8-repack-flag"]
    assert len(flag_specs) == 1
    fs = flag_specs[0]
    assert Path(fs.source_path) == (tmp_path / "flag_shared" / "w4a8_repack_flag.bin").resolve()
    assert fs.record_count == 1 and fs.record_stride == 4 and fs.source_offset == 0
    assert len(fs.fields) == 1 and fs.fields[0].nbytes == 4 and fs.fields[0].destination_stride == 4
    dst_flag = torch.zeros((1,), dtype=torch.int32)
    _simulate_strided_initializers(
        (fs,), {int(repack_flag.data_ptr()): (dst_flag, 4)},
    )
    assert int(dst_flag.item()) == 1
    with pytest.raises(ValueError, match="repack_flag"):
        packer_flag.build_strided_initializers(repack_flag=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="repack_flag"):
        packer_flag.build_strided_initializers(repack_flag=torch.zeros((1,), dtype=torch.int64))

    # Forward-cache identity_fields isolate standalone vs canonical offload and TP1/TP2/TP4 atoms.
    off_params = TieredMoeOffloadParameters(
        enabled=True, predictor_mode="none", extents_dir=str(tmp_path / "id_ext"),
    )
    assert TieredMoeAttachment.identity_fields_for(off_params) != TieredMoeAttachment.identity_fields_for(
        off_params, lcm_shards=4,
    )
    assert "tiered_moe_lcm_shards" not in TieredMoeAttachment.identity_fields_for(off_params)
    assert TieredMoeAttachment.identity_fields_for(off_params, lcm_shards=4)["tiered_moe_lcm_shards"] == "4"

    att_standalone = TieredMoeAttachment.configure(
        off_params, model_tag="deepseek41", num_layers=1, num_experts=E,
        hidden_size=H, intermediate_size=I_tp4, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=4, lcm_shards=None,
    )
    att_tp4 = TieredMoeAttachment.configure(
        off_params, model_tag="deepseek41", num_layers=1, num_experts=E,
        hidden_size=H, intermediate_size=I_tp4, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=4, lcm_shards=4,
    )
    att_tp2 = TieredMoeAttachment.configure(
        off_params, model_tag="deepseek41", num_layers=1, num_experts=E,
        hidden_size=H, intermediate_size=I_tp2, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=2, lcm_shards=4,
    )
    att_tp1 = TieredMoeAttachment.configure(
        off_params, model_tag="deepseek41", num_layers=1, num_experts=E,
        hidden_size=H, intermediate_size=I_tp1, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=1, lcm_shards=4,
    )
    assert att_standalone.identity_fields() != att_tp4.identity_fields()

    assert att_tp4.packer is not None and att_tp2.packer is not None and att_tp1.packer is not None
    att_tp4.packer.ingest_layer(0, _make_layer(I_tp4, n64=True), device=torch.device("cpu"))
    att_tp2.packer.ingest_layer(0, _make_layer(I_tp2, n64=False), device=torch.device("cpu"))
    att_tp1.packer.ingest_layer(0, _make_layer(I_tp1, n64=False), device=torch.device("cpu"))
    ids = [
        att_standalone.identity_fields(),
        att_tp4.identity_fields(),
        att_tp2.identity_fields(),
        att_tp1.identity_fields(),
    ]
    assert len({tuple(sorted(d.items())) for d in ids}) == 4
    assert att_tp4.identity_fields()["tiered_moe_atoms_per_expert"] == "1"
    assert att_tp4.identity_fields()["tiered_moe_n64_repack"] == "1"
    assert att_tp2.identity_fields()["tiered_moe_atoms_per_expert"] == "2"
    assert att_tp2.identity_fields()["tiered_moe_n64_repack"] == "0"
    assert att_tp1.identity_fields()["tiered_moe_atoms_per_expert"] == "4"

    # TieredMoeAttachment.close() closes open packer and slab_packer handles even when runtime is None.
    att_early = TieredMoeAttachment.configure(
        off_params, model_tag="deepseek41", num_layers=L, num_experts=E,
        hidden_size=H, intermediate_size=I_tp4, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=4, lcm_shards=4,
    )
    assert att_early.packer is not None and att_early.runtime is None
    att_early.packer.ingest_layer(0, _make_layer(I_tp4, n64=True), device=torch.device("cpu"))
    open_files = [
        w.file for w in att_early.packer._atom_writers.values() if w.file is not None
    ]
    if att_early.packer._sfb_writer.file is not None:
        open_files.append(att_early.packer._sfb_writer.file)
    assert open_files, "expected open segment file handles before finalize()"
    att_early.close()
    assert all(f.closed for f in open_files)
    assert all(w.file is None for w in att_early.packer._atom_writers.values())
    assert att_early.packer._sfb_writer.file is None

    # Also verify slab_packer closing on legacy single-extent early error.
    att_legacy = TieredMoeAttachment.configure(
        TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "legacy_early")),
        model_tag="qwen38", num_layers=L, num_experts=E,
        hidden_size=H, intermediate_size=I_tp4, top_k=2, kernel_cache=tmp_path / "k",
        rank=0, world_size=4, lcm_shards=None,
    )
    assert att_legacy.slab_packer is not None and att_legacy.runtime is None
    att_legacy.slab_packer.attach_resident_layer(0, _make_layer(I_tp4, n64=True))
    seg_f = att_legacy.slab_packer._cur_seg_file
    assert seg_f is not None and not seg_f.closed
    att_legacy.close()
    assert seg_f.closed and att_legacy.slab_packer._cur_seg_file is None
    att_tp4.close()
    att_tp2.close()
    att_tp1.close()


def test_tiered_moe_runtime_embed_prefetch_preserves_canonical_geometry_across_pickle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AOTInductor worker pickling strips runtime.layout; embed_prefetch must keep atom geometry."""
    import pickle

    from hyperflare_recipes.components.tiered_moe import runtime as tiered_runtime

    rt = object.__new__(tiered_runtime.TieredMoeRuntime)
    rt.config = TieredMoeConfig(
        extents_dir=tmp_path / "extents",
        num_layers=4,
        num_experts=64,
        hidden_size=256,
        intermediate_size=128,
        top_k=4,
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "pred.safetensors",
        max_decode_tokens=8,
    )
    rt.layout = SimpleNamespace(
        slab_bytes=16 << 20,
        atoms_per_expert=2,
        atom_bytes=4 << 20,
        sfb_aligned_bytes=1 << 20,
        i_atom=128,
        n64_repack=False,
    )
    rt.slab_bytes = 16 << 20
    rt.atoms_per_expert = 2
    rt.atom_bytes = 4 << 20
    rt.sfb_bytes = 1 << 20
    rt.i_atom = 128
    rt.n64_repack = 0
    rt.direct_pool_nvfp4 = False
    rt.k_dma = 2
    rt.k_nvme = 3
    rt.cache_dir = "/tmp/fake-kernel-cache"
    rt.dir_meta = torch.zeros(32, dtype=torch.int64)
    rt._state_reads = torch.zeros(4, dtype=torch.int32)
    rt.feat_scratch = torch.zeros(4, dtype=torch.bfloat16)
    rt._pred_reads = torch.zeros(4, dtype=torch.int32)
    w = torch.zeros((4, 4), dtype=torch.bfloat16)
    b = torch.zeros((4,), dtype=torch.bfloat16)
    rt.embed_pred_weights = {0: (w, b, w, b)}
    rt.embed_pred_meta = {0: (1.0, 0.0, 0.0, 0, 4)}
    rt.pred_router_weights = (w,)
    rt.router_biases = (b,)
    # Populate handles that __getstate__ strips for AOTInductor worker processes.
    rt.mod = object()
    rt._prefetch_stream_raw = object()
    rt.control_region = object()
    rt._init_graph = object()
    rt.staged_experts_weights = object()

    unpickled = pickle.loads(pickle.dumps(rt))
    assert unpickled.layout is None
    assert unpickled.atoms_per_expert == 2
    assert unpickled.atom_bytes == (4 << 20)
    assert unpickled.sfb_bytes == (1 << 20)

    recorded: list[tuple[int, int, int]] = []

    def _capture_prefetch(*args):
        recorded.append((int(args[-3]), int(args[-2]), int(args[-1])))

    monkeypatch.setattr(tiered_runtime, "_op_embed_prefetch", _capture_prefetch)
    emb = torch.zeros((2, 256), dtype=torch.bfloat16)
    n_valid = torch.tensor([2], dtype=torch.int32)
    rt.embed_prefetch(emb, n_valid)
    unpickled.embed_prefetch(emb, n_valid)
    assert recorded == [
        (2, 4 << 20, 1 << 20),
        (2, 4 << 20, 1 << 20),
    ]


def _write_minimal_safetensors(path: Path, tensors: dict[str, bytes]) -> str:
    """Write a minimal valid safetensors file and return its header SHA-256."""
    import hashlib

    header: dict[str, object] = {}
    offset = 0
    payload = bytearray()
    for name, raw in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [len(raw)],
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))
    return hashlib.sha256(header_bytes).hexdigest()


def test_checkpoint_key_binds_payload_bytes_and_rebuilds_on_middle_expert_change(tmp_path: Path):
    """Identical safetensors headers with changed middle-expert payload bytes produce distinct keys."""
    L, E, H, I_local, M = 2, 3, 256, 128, 4
    gen = torch.Generator().manual_seed(303)
    layers_a = [
        (
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=gen),
        )
        for _ in range(L)
    ]
    # Checkpoint B mutates ONLY middle expert (expert 1) of layer 1; headers and byte lengths match A.
    layers_b = [
        tuple(t.clone() for t in layer)
        for layer in layers_a
    ]
    layers_b[1][0][1, 0, 0] ^= 0x5A

    snap_a = tmp_path / "ckpt_a"
    snap_b = tmp_path / "ckpt_b"
    hdr_a = _write_minimal_safetensors(
        snap_a / "model.safetensors",
        {f"l{l}.w3": bytes(layers_a[l][0].numpy()) for l in range(L)},
    )
    hdr_b = _write_minimal_safetensors(
        snap_b / "model.safetensors",
        {f"l{l}.w3": bytes(layers_b[l][0].numpy()) for l in range(L)},
    )
    assert hdr_a == hdr_b

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    manifest_a = inspect_indexed_checkpoint(snap_a)
    manifest_b = inspect_indexed_checkpoint(snap_b)
    assert [s.header_sha256 for s in manifest_a.shards] == [s.header_sha256 for s in manifest_b.shards]
    key_a = TieredMoeAttachment.checkpoint_key_for(manifest_a)
    key_b = TieredMoeAttachment.checkpoint_key_for(manifest_b)
    assert key_a is not None and key_a.startswith("sha256:")
    assert key_b is not None and key_b.startswith("sha256:")
    assert key_a != key_b

    # Missing local shard files must return None; synthetic header-only stubs must not qualify for reuse.
    missing_manifest = SimpleNamespace(
        snapshot=tmp_path / "does_not_exist",
        shards=(SimpleNamespace(path="model.safetensors", header_sha256=hdr_a),),
    )
    assert TieredMoeAttachment.checkpoint_key_for(missing_manifest) is None
    hdr_only = SimpleNamespace(shards=(SimpleNamespace(header_sha256=hdr_a),))
    hdr_key = TieredMoeAttachment.checkpoint_key_for(hdr_only)
    assert hdr_key is not None and hdr_key.startswith("hdr:")

    # Reusing the same explicit extents_dir for checkpoint B must rebuild and persist B's middle expert.
    shared_dir = tmp_path / "shared_extents"
    for key, layers in ((key_a, layers_a), (key_b, layers_b)):
        cfg = TieredMoeConfig(
            num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=2,
            extents_dir=shared_dir / "tp4_r0", predictor_mode="none", rank=0, world_size=4,
            lcm_shards=M, shared_base_dir=shared_dir, model_tag="deepseek41", checkpoint_key=key,
        )
        packer = TieredExpertExtentPacker(cfg)
        for l, (w3, w1, w2, w13_s, w2_s) in enumerate(layers):
            prep = _make_fake_w4a8_prepared(
                w3_u8=w3, w1_u8=w1, w2_u8=w2, w13_sfb=w13_s, w2_sfb=w2_s,
                hidden_size=H, intermediate_size=I_local, n64_repack=True,
            )
            packer.load_or_ingest(l, lambda p=prep: p, device=torch.device("cpu"))
        _dir_path, seg_paths, layout = packer.finalize()
        packer.close()

    # Verify the persisted canonical atom bytes for layer 1, expert 1 equal checkpoint B (not A).
    atom_bytes = layout.atom_bytes
    persisted = seg_paths[0].read_bytes()
    rec_offset = (1 * E + 1) * atom_bytes
    b_half = I_local * (H // 2)
    persisted_w3 = torch.frombuffer(bytearray(persisted[rec_offset : rec_offset + b_half]), dtype=torch.uint8)
    assert torch.equal(persisted_w3.reshape(I_local, H // 2), layers_b[1][0][1])
    assert not torch.equal(persisted_w3.reshape(I_local, H // 2), layers_a[1][0][1])


def test_canonical_same_length_corruption_and_middle_expert_mismatch_rejected(tmp_path: Path):
    """Both offload and resident reuse reject same-length segment corruption and middle-expert mismatches."""
    L, E, H, I_local, M = 2, 3, 256, 128, 4
    gen = torch.Generator().manual_seed(404)
    layers = [
        (
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
            torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=gen),
            torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=gen),
        )
        for _ in range(L)
    ]

    def _make_layers(src):
        return [
            _make_fake_w4a8_prepared(
                w3_u8=w3, w1_u8=w1, w2_u8=w2, w13_sfb=w13_s, w2_sfb=w2_s,
                hidden_size=H, intermediate_size=I_local, n64_repack=True,
            )
            for w3, w1, w2, w13_s, w2_s in src
        ]

    base_dir = tmp_path / "integrity"
    ckpt_key = "sha256:0123456789abcdef0123456789abcdef"
    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=2,
        extents_dir=base_dir / "tp4_r0", predictor_mode="none", rank=0, world_size=4,
        lcm_shards=M, shared_base_dir=base_dir, model_tag="deepseek41", checkpoint_key=ckpt_key,
    )
    packer = TieredExpertExtentPacker(cfg)
    for l, prep in enumerate(_make_layers(layers)):
        packer.ingest_layer(l, prep, device=torch.device("cpu"))
    _dir_path, seg_paths, _layout = packer.finalize()
    packer.close()

    # 1. Middle-expert mutation under the same key is rejected by resident full-layer verification.
    mutated = [tuple(t.clone() for t in layer) for layer in layers]
    mutated[1][0][1, 5, 7] ^= 0xFF  # middle expert 1 of layer 1
    res_packer = TieredExpertExtentPacker(cfg)
    mut_preps = _make_layers(mutated)
    res_packer.attach_resident_layer(0, mut_preps[0])
    with pytest.raises(ValueError, match="does not match resident weights"):
        res_packer.attach_resident_layer(1, mut_preps[1])
    res_packer.close()

    # 2. Same-length byte corruption of persisted SFB segment is rejected by offload and resident reuse.
    sfb_seg = seg_paths[-1]
    sfb_orig = sfb_seg.read_bytes()
    sfb_bad = bytearray(sfb_orig)
    sfb_bad[len(sfb_bad) // 2] ^= 0xFF
    sfb_seg.write_bytes(bytes(sfb_bad))
    try:
        off_packer = TieredExpertExtentPacker(cfg)
        with pytest.raises(ValueError, match="SFB segment.*SHA-256 verification"):
            off_packer.ingest_layer(0, _make_layers(layers)[0], device=torch.device("cpu"))
        off_packer.close()
        res_packer2 = TieredExpertExtentPacker(cfg)
        with pytest.raises(ValueError, match="SFB segment.*SHA-256 verification"):
            res_packer2.attach_resident_layer(0, _make_layers(layers)[0])
        res_packer2.close()
    finally:
        sfb_seg.write_bytes(sfb_orig)

    # 3. Same-length byte corruption of persisted atom segment is rejected by offload reuse.
    atom_seg = seg_paths[0]
    atom_orig = atom_seg.read_bytes()
    atom_bad = bytearray(atom_orig)
    atom_bad[len(atom_bad) // 2] ^= 0xFF
    atom_seg.write_bytes(bytes(atom_bad))
    try:
        off_packer2 = TieredExpertExtentPacker(cfg)
        with pytest.raises(ValueError, match="atom segment.*SHA-256 verification"):
            off_packer2.ingest_layer(0, _make_layers(layers)[0], device=torch.device("cpu"))
        off_packer2.close()
    finally:
        atom_seg.write_bytes(atom_orig)


def test_canonical_atomic_generation_interruption_and_scale_replacement(tmp_path: Path):
    """Interrupted rebuild preserves generation A; rebuilding B replaces layer_scales.pt atomically."""
    L, E, H, I_local, M = 2, 3, 256, 128, 4
    gen_a = torch.Generator().manual_seed(501)
    gen_b = torch.Generator().manual_seed(502)

    def _build_checkpoint(gen: torch.Generator, scale_offset: float):
        preps = []
        for l in range(L):
            prep = _make_fake_w4a8_prepared(
                w3_u8=torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
                w1_u8=torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=gen),
                w2_u8=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=gen),
                w13_sfb=torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=gen),
                w2_sfb=torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=gen),
                hidden_size=H, intermediate_size=I_local, n64_repack=True,
            )
            base = scale_offset + l * 10.0
            prep._impl.a1_gscale = torch.tensor([base + e for e in range(E)], dtype=torch.float32)
            prep._impl.w1_alphas = torch.tensor([base + 100.0 + e for e in range(E)], dtype=torch.float32)
            prep._impl.a2_gscale = torch.tensor([base + 200.0 + e for e in range(E)], dtype=torch.float32)
            prep._impl.w2_alphas = torch.tensor([base + 300.0 + e for e in range(E)], dtype=torch.float32)
            preps.append(prep)
        return preps

    preps_a = _build_checkpoint(gen_a, scale_offset=1.0)
    preps_b = _build_checkpoint(gen_b, scale_offset=500.0)
    key_a = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    key_b = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    shared_dir = tmp_path / "gen_test"
    rank_dir = shared_dir / "tp4_r0"

    def _cfg(key: str) -> TieredMoeConfig:
        return TieredMoeConfig(
            num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=2,
            extents_dir=rank_dir, predictor_mode="none", rank=0, world_size=4,
            lcm_shards=M, shared_base_dir=shared_dir, model_tag="deepseek41", checkpoint_key=key,
        )

    # 1. Publish checkpoint A.
    p_a = TieredExpertExtentPacker(_cfg(key_a))
    for l in range(L):
        p_a.ingest_layer(l, preps_a[l], device=torch.device("cpu"))
    dir_a, segs_a, _ = p_a.finalize()
    p_a.close()
    a_manifest_before = (rank_dir / "extents_manifest.json").read_text()
    a_atom_bytes_before = segs_a[0].read_bytes()

    # 2. Start rebuilding checkpoint B over the same extents_dir, ingest only layer 0, then abort via close().
    p_b_abort = TieredExpertExtentPacker(_cfg(key_b))
    p_b_abort.ingest_layer(0, preps_b[0], device=torch.device("cpu"))
    p_b_abort.close()

    # Checkpoint A's live manifest, segments, and cached scales must remain completely untouched.
    assert (rank_dir / "extents_manifest.json").read_text() == a_manifest_before
    assert segs_a[0].read_bytes() == a_atom_bytes_before
    assert not list(rank_dir.glob(".staging_*"))
    assert not list((shared_dir / "canonical_mxfp4_atoms").glob(".staging_*"))

    p_a_verify = TieredExpertExtentPacker(_cfg(key_a))
    scales_a_reused = [
        p_a_verify.load_or_ingest(
            l,
            (lambda l=l: preps_a[l]) if l == 0 else (lambda: (_ for _ in ()).throw(AssertionError("layer 1 must reuse A"))),
            device=torch.device("cpu"),
        )
        for l in range(L)
    ]
    p_a_verify.finalize()
    p_a_verify.close()
    for l in range(L):
        assert torch.equal(scales_a_reused[l].a1_gscale, preps_a[l]._impl.a1_gscale)
        assert torch.equal(scales_a_reused[l].w2_alphas, preps_a[l]._impl.w2_alphas)

    # 3. Complete full rebuild of checkpoint B in the same extents_dir (replacing A's scales and segments).
    p_b1 = TieredExpertExtentPacker(_cfg(key_b))
    scales_b1 = [
        p_b1.load_or_ingest(l, lambda l=l: preps_b[l], device=torch.device("cpu"))
        for l in range(L)
    ]
    dir_b, segs_b, _ = p_b1.finalize()
    p_b1.close()
    assert dir_b != dir_a
    assert not dir_a.parent.exists()  # superseded generation directory cleaned up after atomic publish

    # 4. Second export of checkpoint B reuses cached scales from B's generation (never stale A scales).
    p_b2 = TieredExpertExtentPacker(_cfg(key_b))
    scales_b2 = [
        p_b2.load_or_ingest(
            l,
            (lambda l=l: preps_b[l]) if l == 0 else (lambda: (_ for _ in ()).throw(AssertionError("layer 1 must reuse B"))),
            device=torch.device("cpu"),
        )
        for l in range(L)
    ]
    p_b2.finalize()
    p_b2.close()
    for l in range(L):
        assert torch.equal(scales_b1[l].a1_gscale, preps_b[l]._impl.a1_gscale)
        assert torch.equal(scales_b2[l].a1_gscale, preps_b[l]._impl.a1_gscale)
        assert torch.equal(scales_b2[l].w1_alphas, preps_b[l]._impl.w1_alphas)
        assert torch.equal(scales_b2[l].a2_gscale, preps_b[l]._impl.a2_gscale)
        assert torch.equal(scales_b2[l].w2_alphas, preps_b[l]._impl.w2_alphas)
        assert not torch.equal(scales_b2[l].a1_gscale, preps_a[l]._impl.a1_gscale)


def test_n64_geometry_and_canonical_atom_count_validation(tmp_path: Path):
    """Reject unaligned N64 geometry (such as 144-row groups) and atoms_per_expert > 254."""
    assert MAX_CANONICAL_ATOMS_PER_EXPERT == 254

    # 144 rows per group (16-row tail) with K=128 (q_cols=16) previously divided by zero.
    bad_w = torch.zeros((1, 144, 64), dtype=torch.uint8)
    with pytest.raises(ValueError, match="multiple of 32"):
        repack_w4a8_weight(bad_w, size_n=144, size_k=128, n64_repack=True, group_rows=144)
    with pytest.raises(ValueError, match="multiple of 32"):
        unrepack_w4a8_weight(bad_w.view(torch.int32).reshape(1, -1), size_n=144, size_k=128, n64_repack=True, group_rows=144)
    with pytest.raises(ValueError, match="multiple of 32"):
        _w4a8_n64_perm_indices(144, 144, 16)

    # K not divisible by 32 (q_cols not multiple of 4), non-divisible group_rows, and non-positive dims.
    with pytest.raises(ValueError, match="multiple of 4"):
        _w4a8_n64_perm_indices(64, 64, 2)
    with pytest.raises(ValueError, match="divisible by group_rows"):
        _w4a8_n64_perm_indices(96, 64, 4)
    with pytest.raises(ValueError, match="positive integer"):
        _w4a8_n64_perm_indices(0, 32, 4)

    # Canonical atoms_per_expert = 255 exceeds uint8 transfer count width (255 + 1 = 256 -> wraps to 0).
    H, I_atom = 256, 32  # atom_bytes = 2*32*128 + 256*16 = 12288 (3 * 4 KiB)
    I_local = 255 * I_atom
    cfg_255 = TieredMoeConfig(
        num_layers=1, num_experts=1, hidden_size=H, intermediate_size=I_local, top_k=1,
        extents_dir=tmp_path / "atom255", predictor_mode="none",
        rank=0, world_size=1, lcm_shards=255,
    )
    packer_255 = TieredExpertExtentPacker(cfg_255)
    prep_255 = _make_fake_w4a8_prepared(
        w3_u8=torch.zeros((1, I_local, H // 2), dtype=torch.uint8),
        w1_u8=torch.zeros((1, I_local, H // 2), dtype=torch.uint8),
        w2_u8=torch.zeros((1, H, I_local // 2), dtype=torch.uint8),
        w13_sfb=torch.ones((1, 2 * I_local, H // 32), dtype=torch.uint8),
        w2_sfb=torch.ones((1, H, I_local // 32), dtype=torch.uint8),
        hidden_size=H, intermediate_size=I_local, n64_repack=False,
    )
    with pytest.raises(ValueError, match="exceeds maximum supported count 254"):
        packer_255.ingest_layer(0, prep_255, device=torch.device("cpu"))
    packer_255.close()


def _lazy_checkpoint_key_gloo_worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    snap_dir_str: str,
    kernel_cache_str: str,
    extents_dir_str: str,
    out_queue,
) -> None:
    import hashlib
    import torch.distributed as dist
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    digest_calls = 0
    orig_file_digest = hashlib.file_digest

    def _counting_file_digest(fileobj, digest, *args, **kwargs):
        nonlocal digest_calls
        digest_calls += 1
        return orig_file_digest(fileobj, digest, *args, **kwargs)

    hashlib.file_digest = _counting_file_digest
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        if rank == 0:
            manifest = inspect_indexed_checkpoint(Path(snap_dir_str))
        else:
            # Peer rank intentionally receives an unreadable manifest path: if it tried
            # to hash locally instead of receiving rank 0's broadcast, it would yield None.
            manifest = SimpleNamespace(
                snapshot=Path(snap_dir_str).parent / "missing_peer_snapshot",
                shards=(SimpleNamespace(path="model.safetensors", header_sha256="peer"),),
            )
        # 1. Resident non-shared configure must perform zero shard reads on every rank.
        res_att = TieredMoeAttachment.configure(
            TieredMoeOffloadParameters(enabled=False, extents_dir=None),
            model_tag="deepseek41", num_layers=1, num_experts=4, hidden_size=256,
            intermediate_size=128, top_k=2, kernel_cache=Path(kernel_cache_str),
            manifest=manifest, group=dist.group.WORLD, rank=rank, world_size=world_size,
        )
        reads_after_resident = digest_calls
        # 2. Shared/offload configure must hash only on rank 0 and broadcast to peers.
        off_att = TieredMoeAttachment.configure(
            TieredMoeOffloadParameters(enabled=True, predictor_mode="none", extents_dir=extents_dir_str),
            model_tag="deepseek41", num_layers=1, num_experts=4, hidden_size=256,
            intermediate_size=128, top_k=2, kernel_cache=Path(kernel_cache_str),
            manifest=manifest, group=dist.group.WORLD, rank=rank, world_size=world_size,
        )
        out_queue.put((
            rank,
            res_att.enabled,
            res_att.shares_resident_slabs,
            reads_after_resident,
            digest_calls,
            off_att.config.checkpoint_key if off_att.config is not None else None,
        ))
    finally:
        hashlib.file_digest = orig_file_digest
        dist.destroy_process_group()


def test_checkpoint_key_lazy_for_resident_and_rank0_broadcast_for_tp(tmp_path: Path, monkeypatch):
    """Resident non-shared exports read zero shard bytes; multi-rank offload hashes only on rank 0."""
    import hashlib
    import multiprocessing as mp
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    snap = tmp_path / "ckpt"
    _write_minimal_safetensors(snap / "model.safetensors", {"w": bytes(range(64))})
    manifest = inspect_indexed_checkpoint(snap)

    calls = 0
    orig_file_digest = hashlib.file_digest

    def _counting_file_digest(fileobj, digest, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_file_digest(fileobj, digest, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", _counting_file_digest)

    # 1. Resident non-shared configure skips checkpoint hashing completely (0 file reads).
    att_res = TieredMoeAttachment.configure(
        TieredMoeOffloadParameters(enabled=False, extents_dir=None),
        model_tag="deepseek41", num_layers=1, num_experts=4, hidden_size=256,
        intermediate_size=128, top_k=2, kernel_cache=tmp_path / "kcache",
        manifest=manifest,
    )
    assert not att_res.enabled and not att_res.shares_resident_slabs
    assert calls == 0

    # 2. Single-rank offload lazily computes sha256:... and sanitizes ':' in default extents_dir.
    att_off = TieredMoeAttachment.configure(
        TieredMoeOffloadParameters(enabled=True, predictor_mode="none"),
        model_tag="deepseek41", num_layers=1, num_experts=4, hidden_size=256,
        intermediate_size=128, top_k=2, kernel_cache=tmp_path / "kcache",
        manifest=manifest,
    )
    assert calls == 1
    assert att_off.config is not None
    expected_key = att_off.config.checkpoint_key
    assert expected_key is not None and expected_key.startswith("sha256:")
    assert ":" not in att_off.config.extents_dir.name
    assert expected_key.replace(":", "-") in att_off.config.extents_dir.name

    # 3. Two-rank Gloo group hashes once on rank 0 and broadcasts the exact key to rank 1.
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    rendezvous = (tmp_path / "gloo_rendezvous").as_uri()
    procs = [
        ctx.Process(
            target=_lazy_checkpoint_key_gloo_worker,
            args=(
                rank, 2, rendezvous, str(snap),
                str(tmp_path / f"kcache_r{rank}"), str(tmp_path / "shared_ext"), out_q,
            ),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker process exited with {p.exitcode}"

    results = {}
    for _ in range(2):
        rank, res_en, res_share, reads_res, reads_total, key = out_q.get(timeout=10)
        results[rank] = (res_en, res_share, reads_res, reads_total, key)

    assert results[0] == (False, False, 0, 1, expected_key)
    assert results[1] == (False, False, 0, 0, expected_key)


def test_canonical_dir_w13_normalized_manifest_and_scales_invalidation(tmp_path: Path):
    """Canonical extents_manifest.json and layer_scales.pt persist and validate w13_normalized."""
    L, E, H, I_local, M = 2, 3, 256, 128, 4
    key = "sha256:cccccccccccccccccccccccccccccccc"
    shared_dir = tmp_path / "canon_w13"
    rank_dir = shared_dir / "tp4_r0"

    def _build_preps(*, w13_normalized: bool):
        g = torch.Generator().manual_seed(601)
        preps = []
        for l in range(L):
            prep = _make_fake_w4a8_prepared(
                w3_u8=torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=g),
                w1_u8=torch.randint(0, 256, (E, I_local, H // 2), dtype=torch.uint8, generator=g),
                w2_u8=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, generator=g),
                w13_sfb=torch.randint(1, 200, (E, 2 * I_local, H // 32), dtype=torch.uint8, generator=g),
                w2_sfb=torch.randint(1, 200, (E, H, I_local // 32), dtype=torch.uint8, generator=g),
                hidden_size=H, intermediate_size=I_local, n64_repack=True,
            )
            prep._impl.w13_normalized = w13_normalized
            preps.append(prep)
        return preps

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=2,
        extents_dir=rank_dir, predictor_mode="none", rank=0, world_size=4,
        lcm_shards=M, shared_base_dir=shared_dir, model_tag="deepseek41", checkpoint_key=key,
    )

    preps_false = _build_preps(w13_normalized=False)
    p0 = TieredExpertExtentPacker(cfg)
    for l in range(L):
        p0.ingest_layer(l, preps_false[l], device=torch.device("cpu"))
    dir0, _, _ = p0.finalize()
    p0.close()

    meta0 = json.loads((rank_dir / "extents_manifest.json").read_text())
    scales0 = torch.load(dir0.parent / "layer_scales.pt", map_location="cpu", weights_only=True)
    assert meta0["w13_normalized"] is False
    assert scales0["w13_normalized"] is False

    # Flipping w13_normalized False -> True rejects canonical rank dir reuse and publishes a new generation.
    preps_true = _build_preps(w13_normalized=True)
    p1 = TieredExpertExtentPacker(cfg)
    p1.ingest_layer(0, preps_true[0], device=torch.device("cpu"))
    assert p1._reuse_existing is False
    assert p1.can_reuse_cached_scales(1) is False
    p1.ingest_layer(1, preps_true[1], device=torch.device("cpu"))
    dir1, _, _ = p1.finalize()
    p1.close()
    assert dir1 != dir0
    assert json.loads((rank_dir / "extents_manifest.json").read_text())["w13_normalized"] is True
    assert torch.load(dir1.parent / "layer_scales.pt", map_location="cpu", weights_only=True)["w13_normalized"] is True

    # Matching w13_normalized=True reuses both canonical rank dir and layer_scales.pt.
    p2 = TieredExpertExtentPacker(cfg)
    p2.load_or_ingest(0, lambda: preps_true[0], device=torch.device("cpu"))
    assert p2._reuse_existing is True
    assert p2.can_reuse_cached_scales(1) is True
    p2.load_or_ingest(
        1,
        lambda: (_ for _ in ()).throw(AssertionError("layer 1 must reuse cached canonical scales")),
        device=torch.device("cpu"),
    )
    p2.finalize()
    p2.close()


def _make_fake_w4a8_csf_prepared(
    *,
    w3_u8: torch.Tensor,
    w1_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    hidden_size: int,
    intermediate_size: int,
    n64_repack: bool,
    w13_layout: str = "w13",
    shared_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> fused_moe.PreparedExperts:
    """Build a fake resident MXFP4 CSF ``PreparedExperts`` matching real b12x ``impl.nvfp4_csf`` layout."""
    num_experts = int(w3_u8.shape[0])
    w13_logical = (
        torch.cat((w3_u8, w1_u8), dim=1).contiguous()
        if w13_layout == "w13"
        else torch.cat((w1_u8, w3_u8), dim=1).contiguous()
    )
    w13_rp = repack_w4a8_weight(
        w13_logical,
        size_n=2 * intermediate_size,
        size_k=hidden_size,
        n64_repack=n64_repack,
        group_rows=intermediate_size,
    )
    w2_rp = repack_w4a8_weight(
        w2_u8,
        size_n=hidden_size,
        size_k=intermediate_size,
        n64_repack=n64_repack,
        group_rows=hidden_size,
    )
    if shared_scratch is not None:
        w13_sfb, w2_sfb = shared_scratch
    else:
        # Real b12x MXFP4 CSF aliases impl.w{1,2}_blockscale & rep.value.w{13,2}_sfb to shared scratch.
        w13_sfb = torch.full((1, 32), 0x5A, dtype=torch.uint8)
        w2_sfb = torch.full((1, 32), 0xA5, dtype=torch.uint8)
    impl = _FakeW4A8Impl(
        w13_rp=w13_rp,
        w2_rp=w2_rp,
        w13_sfb=w13_sfb,
        w2_sfb=w2_sfb,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n64_repack=n64_repack,
    )
    impl.plan.w13_layout = w13_layout
    impl.nvfp4_csf = SimpleNamespace(first="csf_w1", second="csf_w2")
    impl.plan.csf_inline_scales = True
    outer_plan = SimpleNamespace(
        geometry=SimpleNamespace(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
        _impl=impl.plan,
    )
    prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(prepared, "plan", outer_plan)
    object.__setattr__(prepared, "_impl", impl)
    return prepared


def test_canonical_lcm12_mxfp4_csf_resident_packing_across_tp3_and_tp4(tmp_path: Path):
    """Canonical LCM=12 resident MXFP4 CSF shares 12 FP4 atoms across TP=4 (C=3, n64) and TP=3 (C=4) with zero SFB or rank artifacts."""
    H = 256
    I_full = 2304  # Exact DS41 moe_intermediate_size: LCM=12 -> I_atom=192, TP=4 -> 576 (n64), TP=3 -> 768.
    M = 12
    E = 4
    L = 2
    gen = torch.Generator().manual_seed(20260411)
    full_layers = [
        (
            torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8),
            torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8),
            torch.randint(0, 256, (E, H, I_full // 2), generator=gen, dtype=torch.uint8),
        )
        for _ in range(L)
    ]

    base_extents_dir = tmp_path / "lcm12_csf"
    payload_names_by_tp: dict[int, set[str]] = {}
    shared_scratch = (
        torch.full((1, 64), 0x3C, dtype=torch.uint8),
        torch.full((1, 64), 0xC3, dtype=torch.uint8),
    )

    for world_size, n64_repack, expect_reuse in ((4, True, False), (3, False, True)):
        I_local = I_full // world_size
        C = M // world_size
        tp_atom_payloads: set[str] = set()
        for rank in range(world_size):
            rank_extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}"
            cfg = TieredMoeConfig(
                num_layers=L,
                num_experts=E,
                hidden_size=H,
                intermediate_size=I_local,
                top_k=2,
                extents_dir=rank_extents_dir,
                shared_base_dir=base_extents_dir,
                rank=rank,
                world_size=world_size,
                checkpoint_key="sha256:" + "a" * 64,
            )
            packer = TieredExpertExtentPacker(cfg, lcm_shards=M)
            prepared_layers = []
            for l_idx in range(L):
                w3_full, w1_full, w2_full = full_layers[l_idx]
                row0, row1 = rank * I_local, (rank + 1) * I_local
                col0, col1 = rank * (I_local // 2), (rank + 1) * (I_local // 2)
                prep = _make_fake_w4a8_csf_prepared(
                    w3_u8=w3_full[:, row0:row1, :].contiguous(),
                    w1_u8=w1_full[:, row0:row1, :].contiguous(),
                    w2_u8=w2_full[:, :, col0:col1].contiguous(),
                    hidden_size=H,
                    intermediate_size=I_local,
                    n64_repack=n64_repack,
                    shared_scratch=shared_scratch,
                )
                packer.attach_resident_layer(l_idx, prep)
                prepared_layers.append(prep)

            assert packer.layout is not None
            assert packer.layout.csf_resident_scales is True
            assert packer.layout.b_w1s == 0
            assert packer.layout.b_w2s == 0
            assert packer.layout.sfb_aligned_bytes == 0
            assert packer.layout.w1s_shape == ()
            assert packer.layout.w2s_shape == ()
            assert packer.layout.atoms_per_expert == C
            assert packer.layout.i_atom == I_full // M
            assert packer._sfb_recs_per_seg is None
            for j in range(C):
                c = rank * C + j
                assert packer._atom_reuse[c] is expect_reuse

            repack_flag = torch.zeros((1,), dtype=torch.int32)
            specs = packer.build_strided_initializers(repack_flag=repack_flag)
            dir_path, seg_paths, layout = packer.finalize()
            assert dir_path is None
            assert packer.finalize()[0] is None
            assert layout.csf_resident_scales is True
            # No SFB segments, no ABI-invalid directory.bin, no incomplete layer_scales.pt, and no rank manifest.
            assert not packer.sfb_dir.exists()
            assert not packer._manifest_path.exists()
            assert not (rank_extents_dir / "directory.bin").exists()
            assert list(rank_extents_dir.iterdir()) == []
            assert len(seg_paths) == C
            assert all("sfb" not in name for name in packer.segment_names)
            sfb_specs = [s for s in specs if "sfb" in (s.payload_name or "")]
            assert sfb_specs == []
            atom_specs = [s for s in specs if (s.payload_name or "").startswith("shard-")]
            assert len(atom_specs) == L * C
            for s in atom_specs:
                tp_atom_payloads.add(s.payload_name)

            # resident_zero_ranges must cover ONLY w1_fp4 and w2_fp4 (never CSF scales / shared scratch).
            zero_ranges = packer.resident_zero_ranges()
            expected_ptrs = {
                int(p._impl.w1_fp4.data_ptr()) for p in prepared_layers
            } | {
                int(p._impl.w2_fp4.data_ptr()) for p in prepared_layers
            }
            assert {ptr for ptr, _ in zero_ranges} == expected_ptrs
            assert int(shared_scratch[0].data_ptr()) not in {ptr for ptr, _ in zero_ranges}
            assert int(shared_scratch[1].data_ptr()) not in {ptr for ptr, _ in zero_ranges}

            # Simulate strided loading into zeroed resident buffers and verify bit-exact reconstruction.
            target_bufs: dict[int, tuple[torch.Tensor, int]] = {
                int(repack_flag.data_ptr()): (repack_flag, 4),
            }
            for prep in prepared_layers:
                impl = prep._impl
                impl.w1_fp4.zero_()
                impl.w2_fp4.zero_()
                target_bufs[int(impl.w1_fp4.data_ptr())] = (impl.w1_fp4, impl.w1_fp4.numel())
                target_bufs[int(impl.w2_fp4.data_ptr())] = (impl.w2_fp4, impl.w2_fp4.numel())
            _simulate_strided_initializers(specs, target_bufs)
            assert int(repack_flag.item()) == 1

            for l_idx, prep in enumerate(prepared_layers):
                w3_full, w1_full, w2_full = full_layers[l_idx]
                row0, row1 = rank * I_local, (rank + 1) * I_local
                col0, col1 = rank * (I_local // 2), (rank + 1) * (I_local // 2)
                w13_loaded = prep._impl.w1_fp4.view(torch.uint8).reshape(E, 2 * I_local, H // 2)
                w2_loaded = prep._impl.w2_fp4.view(torch.uint8).reshape(E, H, I_local // 2)
                assert torch.equal(w13_loaded[:, :I_local, :], w3_full[:, row0:row1, :])
                assert torch.equal(w13_loaded[:, I_local:, :], w1_full[:, row0:row1, :])
                assert torch.equal(w2_loaded, w2_full[:, :, col0:col1])
            packer.close()

        payload_names_by_tp[world_size] = tp_atom_payloads

    # Both TP=4 (4 ranks x 3 atoms) and TP=3 (3 ranks x 4 atoms) reference the exact same 12 canonical atoms!
    assert payload_names_by_tp[4] == {f"shard-{c:02d}/extents-experts-seg-000" for c in range(M)}
    assert payload_names_by_tp[3] == payload_names_by_tp[4]


def test_canonical_mxfp4_csf_rejections_and_recs_per_seg_guard(tmp_path: Path):
    """Offload, non-canonical, and real w31 MXFP4 CSF layers are rejected; _expected_segment_record_counts guards <=0."""
    H = 256
    I_local = 576
    M = 12
    E = 2
    gen = torch.Generator().manual_seed(77)
    w3 = torch.randint(0, 256, (E, I_local, H // 2), generator=gen, dtype=torch.uint8)
    w1 = torch.randint(0, 256, (E, I_local, H // 2), generator=gen, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I_local // 2), generator=gen, dtype=torch.uint8)

    cfg = TieredMoeConfig(
        num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_local,
        top_k=2, extents_dir=tmp_path / "guard", rank=0, world_size=4,
        checkpoint_key="sha256:" + "b" * 64,
    )

    # 1. _expected_segment_record_counts must reject recs_per_seg <= 0 rather than infinite-looping.
    p_guard = TieredExpertExtentPacker(cfg, lcm_shards=M)
    for bad in (0, -1, -16):
        with pytest.raises(ValueError, match="recs_per_seg must be positive"):
            p_guard._expected_segment_record_counts(bad)
    p_guard.close()

    # 2. Both w13 and pre-encoded w31 real b12x MXFP4 CSF (nvfp4_csf != None) are rejected in offload
    #    ingest_layer() and non-canonical attach_resident_layer(), and w31 is also rejected in canonical attach.
    prep_w13_csf = _make_fake_w4a8_csf_prepared(
        w3_u8=w3, w1_u8=w1, w2_u8=w2,
        hidden_size=H, intermediate_size=I_local, n64_repack=True, w13_layout="w13",
    )
    prep_w31_csf = _make_fake_w4a8_csf_prepared(
        w3_u8=w3, w1_u8=w1, w2_u8=w2,
        hidden_size=H, intermediate_size=I_local, n64_repack=True, w13_layout="w31",
    )

    for label, prep in (("w13", prep_w13_csf), ("w31", prep_w31_csf)):
        p_off = TieredExpertExtentPacker(replace(cfg, extents_dir=tmp_path / f"off_{label}"), lcm_shards=M)
        with pytest.raises(ValueError, match="MXFP4 CSF"):
            p_off.ingest_layer(0, prep, device=torch.device("cpu"))
        p_off.close()

        p_off_nc = TieredExpertExtentPacker(replace(cfg, extents_dir=tmp_path / f"off_nc_{label}"), lcm_shards=None)
        with pytest.raises(ValueError, match="MXFP4 CSF"):
            p_off_nc.ingest_layer(0, prep, device=torch.device("cpu"))
        p_off_nc.close()

        p_non_canon = TieredExpertExtentPacker(replace(cfg, extents_dir=tmp_path / f"nc_{label}"), lcm_shards=None)
        with pytest.raises(ValueError, match="MXFP4 CSF"):
            p_non_canon.attach_resident_layer(0, prep)
        p_non_canon.close()

    # Pre-encoded w31 MXFP4 CSF MUST raise the MXFP4 CSF error even when lcm_shards > 1 (never misclassified as NVFP4).
    p_w31_canon = TieredExpertExtentPacker(replace(cfg, extents_dir=tmp_path / "canon_w31"), lcm_shards=M)
    with pytest.raises(ValueError, match="MXFP4 CSF"):
        p_w31_canon.attach_resident_layer(0, prep_w31_csf)
    p_w31_canon.close()


def test_canonical_resident_csf_offload_coexistence_preserves_rank_dir_and_cached_scales(tmp_path: Path):
    """Multi-TP resident(CSF) -> offload -> resident(CSF) -> offload preserves offload rank dir & can_reuse_cached_scales."""
    H = 256
    I_local = 576
    M = 12
    C = M // 4
    E = 2
    L = 2
    gen = torch.Generator().manual_seed(91)
    layers = [
        (
            torch.randint(0, 256, (E, I_local, H // 2), generator=gen, dtype=torch.uint8),
            torch.randint(0, 256, (E, I_local, H // 2), generator=gen, dtype=torch.uint8),
            torch.randint(0, 256, (E, H, I_local // 2), generator=gen, dtype=torch.uint8),
            torch.randint(1, 200, (E, 2 * I_local, H // 32), generator=gen, dtype=torch.uint8),
            torch.randint(1, 200, (E, H, I_local // 32), generator=gen, dtype=torch.uint8),
        )
        for _ in range(L)
    ]

    shared_base = tmp_path / "shared_extents"
    rank_dir = shared_base / "tp4_rank0"
    cfg = TieredMoeConfig(
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_local,
        top_k=2,
        extents_dir=rank_dir,
        shared_base_dir=shared_base,
        rank=0,
        world_size=4,
        checkpoint_key="sha256:" + "e" * 64,
    )

    csf_layers = [
        _make_fake_w4a8_csf_prepared(
            w3_u8=w3, w1_u8=w1, w2_u8=w2,
            hidden_size=H, intermediate_size=I_local, n64_repack=True,
        )
        for w3, w1, w2, _, _ in layers
    ]
    dense_layers = [
        _make_fake_w4a8_prepared(
            w3_u8=w3, w1_u8=w1, w2_u8=w2, w13_sfb=w13_sfb, w2_sfb=w2_sfb,
            hidden_size=H, intermediate_size=I_local, n64_repack=True,
        )
        for w3, w1, w2, w13_sfb, w2_sfb in layers
    ]

    # Step 1: Variant 0 (resident canonical MXFP4 CSF) writes ONLY canonical_mxfp4_atoms/.
    p_res1 = TieredExpertExtentPacker(cfg, lcm_shards=M)
    for l_idx, prep in enumerate(csf_layers):
        p_res1.attach_resident_layer(l_idx, prep)
    res1_dir, res1_segs, res1_layout = p_res1.finalize()
    assert res1_dir is None
    assert p_res1.finalize()[0] is None
    assert res1_layout.csf_resident_scales is True
    assert not p_res1.sfb_dir.exists()
    assert not p_res1._manifest_path.exists()
    assert not (rank_dir / "directory.bin").exists()
    assert list(rank_dir.iterdir()) == []
    assert len(res1_segs) == C
    p_res1.close()

    # Step 2: Variant 1 (offload) reuses all canonical atoms and publishes ABI-valid rank dir + SFB.
    p_off1 = TieredExpertExtentPacker(cfg, lcm_shards=M)
    off1_scales = []
    for l_idx, prep in enumerate(dense_layers):
        off1_scales.append(p_off1.ingest_layer(l_idx, prep, device=torch.device("cpu")))
    assert all(p_off1._atom_reuse[c] is True for c in range(C))
    assert p_off1._sfb_reuse is False
    off1_dir, _, off1_layout = p_off1.finalize()
    assert off1_layout.csf_resident_scales is False
    assert off1_layout.sfb_aligned_bytes > 0
    assert off1_dir.is_file()
    assert off1_dir.stat().st_size == L * E * (C + 1) * 24
    off1_gen_dir = off1_dir.parent
    off1_manifest_bytes = p_off1._manifest_path.read_bytes()
    off1_dir_bytes = off1_dir.read_bytes()
    off1_scales_path = off1_gen_dir / "layer_scales.pt"
    assert off1_scales_path.is_file()
    off1_scales_bytes = off1_scales_path.read_bytes()
    off1_manifest = json.loads(off1_manifest_bytes)
    assert off1_manifest["csf_resident_scales"] is False
    assert off1_manifest["sfb_aligned_bytes"] == off1_layout.sfb_aligned_bytes
    assert torch.load(off1_scales_path, weights_only=True)["csf_resident_scales"] is False
    p_off1.close()

    # Step 3: Variant 0 (resident canonical MXFP4 CSF) runs AGAIN on the exact same tp4_rank0/ dir:
    #         reuses canonical atoms and leaves offload's rank dir, manifest, directory.bin, and layer_scales.pt untouched.
    p_res2 = TieredExpertExtentPacker(cfg, lcm_shards=M)
    for l_idx, prep in enumerate(csf_layers):
        p_res2.attach_resident_layer(l_idx, prep)
    assert all(p_res2._atom_reuse[c] is True for c in range(C))
    assert p_res2._reuse_existing is True
    assert p_res2._rank_old_gen_dir is None
    p_res2.build_strided_initializers()
    res2_dir, _, _ = p_res2.finalize()
    assert res2_dir is None
    p_res2.close()

    assert off1_gen_dir.is_dir()
    assert p_off1._manifest_path.read_bytes() == off1_manifest_bytes
    assert off1_dir.read_bytes() == off1_dir_bytes
    assert off1_scales_path.read_bytes() == off1_scales_bytes

    # Step 4: Variant 1 (offload) runs AGAIN -> full reuse, can_reuse_cached_scales(1) is True,
    #         and load_cached_layer(1) succeeds without reloading layer 1!
    p_off2 = TieredExpertExtentPacker(cfg, lcm_shards=M)
    p_off2.ingest_layer(0, dense_layers[0], device=torch.device("cpu"))
    assert all(p_off2._atom_reuse[c] is True for c in range(C))
    assert p_off2._sfb_reuse is True
    assert p_off2._reuse_existing is True
    assert p_off2.can_reuse_cached_scales(1) is True
    cached_l1 = p_off2.load_cached_layer(1, device=torch.device("cpu"))
    assert torch.equal(cached_l1.a1_gscale, off1_scales[1].a1_gscale)
    assert torch.equal(cached_l1.w1_alphas, off1_scales[1].w1_alphas)
    assert torch.equal(cached_l1.a2_gscale, off1_scales[1].a2_gscale)
    assert torch.equal(cached_l1.w2_alphas, off1_scales[1].w2_alphas)
    off2_dir, _, _ = p_off2.finalize()
    assert off2_dir == off1_dir
    assert off1_gen_dir.is_dir()
    p_off2.close()


def test_tiered_moe_unpack_repack_cuda_guard_and_device_parity_host_harness(tmp_path):
    """Compile all four tiered_moe unpack/repack C++ entrypoints and verify CUDAGuard and operand device parity."""
    import re
    import shutil
    import subprocess

    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable for tiered_moe unpack/repack host harness")

    repo_root = Path(__file__).resolve().parents[2]
    trellis_src = (
        repo_root / "hyperflare_recipes/components/tiered_moe_kernel/csrc/unpack_trellismx.cu"
    ).read_text(encoding="utf-8")
    w4a8_src = (
        repo_root / "hyperflare_recipes/components/tiered_moe_kernel/csrc/unpack_w4a8.cu"
    ).read_text(encoding="utf-8")

    t_start = trellis_src.index("void tiered_moe_unpack_trellismx_from_atoms(")
    t_end = trellis_src.index("}  // namespace tiered_moe", t_start)
    t_snippet = re.sub(r"(\w+)<<<([^>]+)>>>\(", r"\1_launch(\2, ", trellis_src[t_start:t_end])

    w_start = w4a8_src.index("void tiered_moe_unpack_w4a8_from_atoms(")
    w_end = w4a8_src.index("}  // namespace tiered_moe", w_start)
    w_snippet = re.sub(r"(\w+)<<<([^>]+)>>>\(", r"\1_launch(\2, ", w4a8_src[w_start:w_end])

    harness = f"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

static int g_active_dev = 0;
static std::vector<std::tuple<std::string, int, uintptr_t>> g_launches;

namespace c10 {{
template <typename T>
using optional = std::optional<T>;
struct Device {{
    bool cuda;
    int idx;
    bool operator==(const Device& o) const {{ return cuda == o.cuda && idx == o.idx; }}
    int index() const {{ return idx; }}
}};
static std::ostream& operator<<(std::ostream& os, const Device& d) {{
    return os << (d.cuda ? "cuda:" : "cpu:") << d.idx;
}}
namespace cuda {{
struct CUDAGuard {{
    int prev;
    explicit CUDAGuard(Device d) : prev(g_active_dev) {{
        if (!d.cuda) throw std::logic_error("CUDAGuard requires CUDA device");
        g_active_dev = d.idx;
    }}
    ~CUDAGuard() {{ g_active_dev = prev; }}
}};
struct CUDAStream {{
    int dev;
    uintptr_t handle() const {{ return static_cast<uintptr_t>(0x3000 + dev * 0x100); }}
}};
static CUDAStream getCurrentCUDAStream(int dev = -1) {{
    return CUDAStream{{dev >= 0 ? dev : g_active_dev}};
}}
}}  // namespace cuda
}}  // namespace c10

namespace torch {{
enum ScalarType {{ kUInt8 = 1, kInt32 = 2 }};
struct Tensor {{
    c10::Device dev;
    ScalarType st;
    int64_t dims;
    int64_t s0;
    int64_t n;
    int64_t elem_sz;
    bool is_cuda() const {{ return dev.cuda; }}
    c10::Device device() const {{ return dev; }}
    ScalarType scalar_type() const {{ return st; }}
    bool is_contiguous() const {{ return true; }}
    int64_t dim() const {{ return dims; }}
    int64_t size(int) const {{ return s0; }}
    int64_t numel() const {{ return n; }}
    int64_t element_size() const {{ return elem_sz; }}
    void* data_ptr() const {{ return reinterpret_cast<void*>(0x9000); }}
    template <typename T>
    T* data_ptr() const {{ return reinterpret_cast<T*>(0x9000); }}
}};
}}  // namespace torch

template <typename... Args>
static std::string _fmt_msg(Args&&... args) {{
    std::ostringstream oss;
    (oss << ... << args);
    return oss.str();
}}
#define TORCH_CHECK(cond, ...) do {{ if (!(cond)) throw std::runtime_error(_fmt_msg(__VA_ARGS__)); }} while (0)

namespace tiered_moe {{
static void validate_canonical_unpack_geometry(
    int, int64_t, int, int, int, int, int64_t, int64_t, const char*) {{}}
static void validate_w4a8_matrix_geometry(int, int, int, int, int64_t, const char*) {{}}

template <typename... Args>
static void unpack_trellismx_from_atoms_kernel_launch(int, int, int, c10::cuda::CUDAStream s, Args&&...) {{
    g_launches.push_back({{"trellismx", g_active_dev, s.handle()}});
}}
template <typename... Args>
static void unpack_w4a8_from_atoms_kernel_launch(int, int, int, c10::cuda::CUDAStream s, Args&&...) {{
    g_launches.push_back({{"unpack_w4a8", g_active_dev, s.handle()}});
}}
template <typename... Args>
static void repack_w4a8_chunk_to_scratch_kernel_launch(int, int, int, c10::cuda::CUDAStream s, Args&&...) {{
    g_launches.push_back({{"repack_w4a8", g_active_dev, s.handle()}});
}}
template <typename... Args>
static void copy_w4a8_chunk_back_kernel_launch(int, int, int, c10::cuda::CUDAStream s, Args&&...) {{
    g_launches.push_back({{"copy_w4a8", g_active_dev, s.handle()}});
}}
template <typename... Args>
static void finish_w4a8_repack_kernel_launch(int, int, int, c10::cuda::CUDAStream s, Args&&...) {{
    g_launches.push_back({{"finish_w4a8", g_active_dev, s.handle()}});
}}

{t_snippet}
{w_snippet}
}}  // namespace tiered_moe

template <typename F>
static void expect_throws(F&& f) {{
    bool threw = false;
    try {{
        f();
    }} catch (const std::runtime_error&) {{
        threw = true;
    }}
    assert(threw);
}}

int main() {{
    const c10::Device d0{{true, 0}};
    const c10::Device d1{{true, 1}};
    const c10::Device cpu{{false, 0}};
    auto u8 = [](c10::Device d, int64_t rows, int64_t bytes) {{
        return torch::Tensor{{d, torch::kUInt8, 2, rows, bytes, 1}};
    }};
    auto i32 = [](c10::Device d) {{
        return torch::Tensor{{d, torch::kInt32, 1, 1, 1, 4}};
    }};

    g_active_dev = 0;

    // 1. tiered_moe_unpack_trellismx_from_atoms
    tiered_moe::tiered_moe_unpack_trellismx_from_atoms(u8(d1, 2, 2 * 3 * 2 * 4 * 4), u8(d1, 2, 2 * 3 * 2 * 4 * 4), 2, 64);
    assert(g_active_dev == 0 && g_launches.size() == 1);
    assert(std::get<0>(g_launches.back()) == "trellismx" && std::get<1>(g_launches.back()) == 1 && std::get<2>(g_launches.back()) == 0x3100);
    expect_throws([&]() {{
        tiered_moe::tiered_moe_unpack_trellismx_from_atoms(u8(d1, 2, 192), u8(d0, 2, 192), 2, 64);
    }});

    // 2. tiered_moe_unpack_w4a8_from_atoms
    tiered_moe::tiered_moe_unpack_w4a8_from_atoms(u8(d1, 2, 512), u8(d1, 2, 256), u8(d1, 2, 256), 256, 2, 128, 64, 32, 0, 0);
    assert(g_active_dev == 0 && g_launches.size() == 2);
    assert(std::get<0>(g_launches.back()) == "unpack_w4a8" && std::get<1>(g_launches.back()) == 1 && std::get<2>(g_launches.back()) == 0x3100);
    expect_throws([&]() {{
        tiered_moe::tiered_moe_unpack_w4a8_from_atoms(u8(d1, 2, 512), u8(d0, 2, 256), u8(d1, 2, 256), 256, 2, 128, 64, 32, 0, 0);
    }});
    expect_throws([&]() {{
        tiered_moe::tiered_moe_unpack_w4a8_from_atoms(u8(d1, 2, 512), u8(d1, 2, 256), u8(d0, 2, 256), 256, 2, 128, 64, 32, 0, 0);
    }});

    // 3. tiered_moe_repack_w4a8_resident (including optional repack_needed)
    tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), 64, 32, 0, i32(d1), 0);
    assert(g_active_dev == 0 && g_launches.size() == 6);
    for (size_t i = 2; i < 6; ++i) {{
        assert(std::get<1>(g_launches[i]) == 1 && std::get<2>(g_launches[i]) == 0x3100);
    }}
    expect_throws([&]() {{
        tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d0, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), 64, 32, 0, std::nullopt, 0);
    }});
    expect_throws([&]() {{
        tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d1, 2, 256), u8(d0, 2, 256), u8(d1, 2, 256), 64, 32, 0, std::nullopt, 0);
    }});
    expect_throws([&]() {{
        tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), u8(d0, 2, 256), 64, 32, 0, std::nullopt, 0);
    }});
    expect_throws([&]() {{
        tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), 64, 32, 0, i32(d0), 0);
    }});
    expect_throws([&]() {{
        tiered_moe::tiered_moe_repack_w4a8_resident(u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), u8(d1, 2, 256), 64, 32, 0, i32(cpu), 0);
    }});

    // 4. tiered_moe_finish_w4a8_repack
    tiered_moe::tiered_moe_finish_w4a8_repack(i32(d1), i32(d1), i32(d1));
    assert(g_active_dev == 0 && g_launches.size() == 7);
    assert(std::get<0>(g_launches.back()) == "finish_w4a8" && std::get<1>(g_launches.back()) == 1 && std::get<2>(g_launches.back()) == 0x3100);
    expect_throws([&]() {{ tiered_moe::tiered_moe_finish_w4a8_repack(i32(d1), i32(d0), i32(d1)); }});
    expect_throws([&]() {{ tiered_moe::tiered_moe_finish_w4a8_repack(i32(d1), i32(d1), i32(d0)); }});
    expect_throws([&]() {{ tiered_moe::tiered_moe_finish_w4a8_repack(i32(cpu), i32(d1), i32(d1)); }});

    assert(g_launches.size() == 7);
    assert(g_active_dev == 0);
    return 0;
}}
"""
    cpp_path = tmp_path / "tiered_moe_unpack_host_harness.cpp"
    bin_path = tmp_path / "tiered_moe_unpack_host_harness"
    cpp_path.write_text(harness, encoding="utf-8")
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
        check=True,
    )
    subprocess.run([str(bin_path)], check=True)



