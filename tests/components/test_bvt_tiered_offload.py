# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for BVT (HYB-E4M3) tiered MoE offload & canonical LCM=2 atoms."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.bvt_moe import (
    BvtCheckpointSource,
    detect_bvt_checkpoint,
    get_bvt_external_runtime_classes,
    scan_bvt_rate_classes,
)
from hyperflare_recipes.components.moe import _is_bvt_external_experts
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_bind_bvt_hits,
    _op_bvt_tiled_plan,
    _op_bvt_tiled_wave_prepare,
    _op_wait_and_bind_bvt,
)
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    BVT_N32K64_RATE_IDS,
    BVT_N32K64_RATE_K_STEP,
    BVT_N32K64_RATE_S_BITS,
    BvtSlabLayout,
    OffloadedBvtLayer,
    TieredExpertExtentPacker,
    TieredMoeConfig,
    _bvt_runtime,
    _is_bvt_layer,
    _trellismx_p8_runtime,
    bvt_min_dummy_pool_bytes,
    bvt_rate_w1_w2_bytes,
)
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
)
from hyperflare_recipes.recipes.deepseek41.weights import _annotate_bvt_experts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.rebuild_manifest import Opaque, Replicated, lookup_partition as partition_of


DS41_BVT_RATE_CLASSES = ((1, 1), (1, 3), (3, 3), (3, 5), (5, 5), (5, 6), (6, 6))
DS41_EXPECTED_W1_BYTES = {1: 2_949_120, 3: 3_686_400, 5: 4_423_680, 6: 5_160_960}
DS41_EXPECTED_W2_BYTES = {1: 1_474_560, 3: 1_843_200, 5: 2_211_840, 6: 2_580_480}


def _make_bvt_synthetic_fixture(
    *,
    num_layers: int = 2,
    num_experts: int = 8,
    hidden_size: int = 512,
    atom_inter: int = 128,
    lcm_shards: int = 2,
):
    """Build deterministic multi-layer LCM=2 synthetic BVT atom payloads.

    Layer 0 intentionally omits rate class (6, 6), which appears only in Layer 1,
    exercising the global cross-layer rate-class superset contract.
    """
    global_classes = ((1, 1), (1, 3), (3, 5), (6, 6))
    # Layer 0 uses classes 0, 1, 2; Layer 1 uses classes 0, 2, 3.
    layer_rate_assignments = [
        [(1, 1), (3, 5), (1, 3), (1, 1), (3, 5), (1, 3), (1, 1), (3, 5)],
        [(6, 6), (1, 1), (3, 5), (6, 6), (1, 1), (3, 5), (6, 6), (1, 1)],
    ]
    assert len(layer_rate_assignments) == num_layers

    lut_u16 = (torch.arange(8192, dtype=torch.int32) & 0x7E7E).to(torch.uint16)
    atom_data: dict[tuple[int, int], dict[str, object]] = {}
    for layer_idx in range(num_layers):
        pairs = layer_rate_assignments[layer_idx]
        w1_rates = torch.tensor([p[0] for p in pairs], dtype=torch.uint8)
        w2_rates = torch.tensor([p[1] for p in pairs], dtype=torch.uint8)
        for atom_rank in range(lcm_shards):
            w1_chunks = []
            w2_chunks = []
            w1_offs = []
            w2_offs = []
            off1 = 0
            off2 = 0
            for e, (r1, r2) in enumerate(pairs):
                w1_b, w2_b = bvt_rate_w1_w2_bytes(
                    hidden_size, atom_inter, r1, r2, gated=True
                )
                w1_offs.append(off1)
                w2_offs.append(off2)
                fill1 = (layer_idx * 61 + atom_rank * 37 + e * 7 + 1) & 0xFF
                fill2 = (layer_idx * 67 + atom_rank * 41 + e * 11 + 3) & 0xFF
                c1 = torch.full((w1_b,), fill1, dtype=torch.uint8)
                c1[0] = (e + atom_rank * 16) & 0xFF
                c1[-1] = (r1 + layer_idx * 16) & 0xFF
                c2 = torch.full((w2_b,), fill2, dtype=torch.uint8)
                c2[0] = (e + atom_rank * 32) & 0xFF
                c2[-1] = (r2 + layer_idx * 16) & 0xFF
                w1_chunks.append(c1)
                w2_chunks.append(c2)
                off1 += w1_b
                off2 += w2_b
            # Distinct per-atom scales for rank 0 vs rank 1.
            s1 = (
                torch.arange(num_experts * 2 * atom_inter, dtype=torch.float32)
                .reshape(num_experts, 2 * atom_inter)
                * 0.001
                + (atom_rank + 1) * 0.5
                + layer_idx * 0.1
            ).to(torch.float16)
            s2 = (
                torch.arange(num_experts * hidden_size, dtype=torch.float32)
                .reshape(num_experts, hidden_size)
                * 0.001
                + (atom_rank + 1) * 1.25
                + layer_idx * 0.2
            ).to(torch.float16)
            meta = {
                "codec_contract": "bvt_pair_e4m3_v1",
                "tile_layout": "hyb_n32k64",
                "sign_xor_mode": "hash_msb_d2",
                "gated": "1",
                "activation": "silu",
                "apply_h128_in": "1",
                "apply_h128_mid": "1",
                "w2_output_h512_fused": "0",
                "rate_ids": list(BVT_N32K64_RATE_IDS),
                "rate_k_step": list(BVT_N32K64_RATE_K_STEP),
            }
            atom_data[(layer_idx, atom_rank)] = {
                "tensors": {
                    "w1_codes": torch.cat(w1_chunks, dim=0),
                    "w2_codes": torch.cat(w2_chunks, dim=0),
                    "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
                    "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
                    "w1_expert_rates": w1_rates.clone(),
                    "w2_expert_rates": w2_rates.clone(),
                    "w1_row_scales": s1,
                    "w2_row_scales": s2,
                    "pair8k_lut_u16": lut_u16.clone(),
                },
                "metadata": meta,
            }
    return global_classes, atom_data


def test_bvt_rate_byte_math_and_4k_alignment() -> None:
    """Verify exact 4 KiB-aligned byte sizes and C=1/C=2 layout math for DS4.1 geometry."""
    H = 5120
    atom_inter = 1152  # global moe_intermediate_size=2304 / bvt_tp_degree=2

    w1_list: list[int] = []
    w2_list: list[int] = []
    for r1, r2 in DS41_BVT_RATE_CLASSES:
        w1_b, w2_b = bvt_rate_w1_w2_bytes(H, atom_inter, r1, r2, gated=True)
        assert w1_b == DS41_EXPECTED_W1_BYTES[r1]
        assert w2_b == DS41_EXPECTED_W2_BYTES[r2]
        assert w1_b % ALIGN_4K == 0
        assert w2_b % ALIGN_4K == 0
        assert (w1_b + w2_b) % ALIGN_4K == 0
        w1_list.append(w1_b)
        w2_list.append(w2_b)

    atom_list = [a + b for a, b in zip(w1_list, w2_list, strict=True)]
    for atoms_per_expert in (1, 2):
        rate_bytes = tuple(atoms_per_expert * b for b in atom_list)
        layout = BvtSlabLayout(
            rate_classes=DS41_BVT_RATE_CLASSES,
            rate_w1_bytes=tuple(w1_list),
            rate_w2_bytes=tuple(w2_list),
            rate_atom_bytes=tuple(atom_list),
            rate_bytes=rate_bytes,
            max_slab_bytes=max(rate_bytes),
            total_model_bytes=sum(rate_bytes),
            atoms_per_expert=atoms_per_expert,
            first_atom=0,
            lcm_shards=2,
            atom_intermediate_size=atom_inter,
        )
        assert len(layout.rate_classes) == 7
        assert layout.atoms_per_expert == atoms_per_expert
        assert layout.atom_intermediate_size * layout.atoms_per_expert == atom_inter * atoms_per_expert
        for cls_idx, (r1, r2) in enumerate(DS41_BVT_RATE_CLASSES):
            w1_b = DS41_EXPECTED_W1_BYTES[r1]
            w2_b = DS41_EXPECTED_W2_BYTES[r2]
            atom_b = w1_b + w2_b
            assert layout.rate_w1_bytes[cls_idx] == w1_b
            assert layout.rate_w2_bytes[cls_idx] == w2_b
            assert layout.rate_atom_bytes[cls_idx] == atom_b
            assert layout.rate_bytes[cls_idx] == atoms_per_expert * atom_b
            assert layout.rate_bytes[cls_idx] % ALIGN_4K == 0
            # Verify C=1 and C=2 slot offset math matches CUDA kernel bind_bvt_expert_offsets.
            base = (65 << 30) + cls_idx * layout.rate_bytes[cls_idx]
            w1_0 = base
            w2_0 = base + layout.rate_w1_bytes[cls_idx]
            assert w2_0 - w1_0 == w1_b
            if atoms_per_expert == 2:
                w1_1 = base + layout.rate_atom_bytes[cls_idx]
                w2_1 = base + layout.rate_atom_bytes[cls_idx] + layout.rate_w1_bytes[cls_idx]
                assert w1_1 - w2_0 == w2_b
                assert w2_1 - w1_1 == w1_b
                assert (w2_1 + w2_b) - base == layout.rate_bytes[cls_idx]

    assert bvt_min_dummy_pool_bytes(layout.rate_bytes) >= (
        2 * (DS41_EXPECTED_W1_BYTES[6] + DS41_EXPECTED_W2_BYTES[6])
    )


def test_offloaded_bvt_layer_serializable_roundtrip() -> None:
    """Verify OffloadedBvtLayer preserves both per-atom scales and metadata across serialization."""
    E, H, inter = 8, 256, 128
    s1_a0 = torch.randn((E, 2 * inter), dtype=torch.float16)
    s1_a1 = torch.randn((E, 2 * inter), dtype=torch.float16) + 2.0
    s2_a0 = torch.randn((E, H), dtype=torch.float16)
    s2_a1 = torch.randn((E, H), dtype=torch.float16) - 3.0
    lut = torch.arange(8192, dtype=torch.int32).to(torch.uint16)

    layer = OffloadedBvtLayer(
        w1_expert_rates=torch.tensor([1, 3, 5, 6, 1, 3, 5, 6], dtype=torch.uint8),
        w2_expert_rates=torch.tensor([1, 3, 5, 6, 3, 5, 6, 6], dtype=torch.uint8),
        expert_rate_cls=torch.tensor([0, 2, 4, 6, 1, 3, 5, 6], dtype=torch.int32),
        w1_row_scales_atoms=(s1_a0, s1_a1),
        w2_row_scales_atoms=(s2_a0, s2_a1),
        lut_u16=lut,
        rate_classes=DS41_BVT_RATE_CLASSES,
        rate_w1_bytes=(4096,) * 7,
        rate_atom_bytes=(8192,) * 7,
        bvt_meta={"tile_layout": "hyb_n32k64", "sign_xor_mode": "hash_msb_d2", "gated": True},
        atoms_per_expert=2,
        num_experts=E,
        hidden_size=H,
        intermediate_size=2 * inter,
        global_intermediate_size=2 * inter,
        top_k=6,
        swiglu_limit=7.0,
        routed_scaling_factor=1.0,
        layer=5,
    )
    assert layer._is_offloaded_layer_scales is True
    assert layer._is_bvt is True
    assert not torch.equal(layer.w1_row_scales_atoms[0], layer.w1_row_scales_atoms[1])
    assert not torch.equal(layer.w2_row_scales_atoms[0], layer.w2_row_scales_atoms[1])

    state = layer.to_serializable_state()
    restored = OffloadedBvtLayer.from_serializable_state(state)
    assert restored.layer == 5
    assert restored.atoms_per_expert == 2
    assert restored.routed_scaling_factor == 1.0
    assert restored.bvt_meta == layer.bvt_meta
    assert torch.equal(restored.w1_expert_rates, layer.w1_expert_rates)
    assert torch.equal(restored.w2_expert_rates, layer.w2_expert_rates)
    assert torch.equal(restored.expert_rate_cls, layer.expert_rate_cls)
    assert torch.equal(restored.lut_u16, layer.lut_u16)
    for a in range(2):
        assert torch.equal(restored.w1_row_scales_atoms[a], layer.w1_row_scales_atoms[a])
        assert torch.equal(restored.w2_row_scales_atoms[a], layer.w2_row_scales_atoms[a])


def test_canonical_bvt_lcm2_zero_duplication_across_all_three_deployments(tmp_path: Path) -> None:
    """Verify TP=1 pool (C=2), TP=2 pool (C=1), and TP=2 resident share canonical_bvt_atoms/ with 0 duplication."""
    num_layers, num_experts, H, atom_inter = 2, 8, 512, 128
    global_inter = 2 * atom_inter
    global_classes, atom_data = _make_bvt_synthetic_fixture(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=H,
        atom_inter=atom_inter,
        lcm_shards=2,
    )
    extents_dir = tmp_path / "shared_extents"
    manifest_sha = "b" * 64
    ckpt_key = "ckpt-bvt-test-key"

    load_weight_calls: list[tuple[int, int, bool]] = []

    def _loader(layer_idx: int, atom_rank: int, load_weights: bool = True):
        load_weight_calls.append((layer_idx, atom_rank, bool(load_weights)))
        rec = atom_data[(layer_idx, atom_rank)]
        if load_weights:
            return dict(rec["tensors"]), dict(rec["metadata"])
        slim = {
            k: v
            for k, v in rec["tensors"].items()
            if k not in ("w1_codes", "w2_codes", "w1_expert_offsets", "w2_expert_offsets")
        }
        return slim, dict(rec["metadata"])

    # --- Deployment 1: TP=1 pool (C=2 atoms per expert, creates canonical_bvt_atoms/) ---
    cfg_tp1 = TieredMoeConfig(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=H,
        intermediate_size=global_inter,
        top_k=2,
        extents_dir=extents_dir / "rank_0_of_1",
        rank=0,
        world_size=1,
        lcm_shards=2,
        shared_base_dir=extents_dir,
        checkpoint_key=ckpt_key,
    )
    packer_tp1 = TieredExpertExtentPacker(
        cfg_tp1,
        lcm_shards=2,
        bvt_rate_classes=global_classes,
    )
    tp1_layers = [
        packer_tp1.ingest_bvt_layer(
            li,
            _loader,
            global_intermediate_size=global_inter,
            swiglu_limit=7.0,
            device=torch.device("cpu"),
            manifest_sha256=manifest_sha,
            routed_scaling_factor=1.0,
        )
        for li in range(num_layers)
    ]
    assert packer_tp1.uses_canonical_bvt_atoms
    packer_tp1.finalize()
    packer_tp1.close()

    assert len(tp1_layers) == num_layers
    for li, lay in enumerate(tp1_layers):
        assert lay.atoms_per_expert == 2
        assert not torch.equal(lay.w1_row_scales_atoms[0], lay.w1_row_scales_atoms[1])
        assert torch.equal(lay.w1_row_scales_atoms[0], atom_data[(li, 0)]["tensors"]["w1_row_scales"])
        assert torch.equal(lay.w1_row_scales_atoms[1], atom_data[(li, 1)]["tensors"]["w1_row_scales"])

    canon_dir = extents_dir / "canonical_bvt_atoms"
    assert (canon_dir / "atom_00.manifest.json").is_file()
    assert (canon_dir / "atom_01.manifest.json").is_file()
    seg_files_after_tp1 = sorted(str(p.relative_to(extents_dir)) for p in canon_dir.rglob("atom_*_seg_*.bin"))
    assert len(seg_files_after_tp1) == 2

    # Verify packed 24-byte directory.bin entries for TP=1 (C=2) match exact [w1|w2] atom bytes.
    dir_path = extents_dir / "rank_0_of_1" / "directory.bin"
    assert dir_path.is_file()
    dir_raw = dir_path.read_bytes()
    assert len(dir_raw) == num_layers * num_experts * 2 * 24
    seg0_bytes = (canon_dir / "atom_00_seg_000.bin").read_bytes()
    seg1_bytes = (canon_dir / "atom_01_seg_000.bin").read_bytes()
    for li in range(num_layers):
        for e in range(num_experts):
            idx0 = (li * num_experts + e) * 2
            s0, _pad0, off0, len0 = struct.unpack_from("<IIQQ", dir_raw, idx0 * 24)
            s1, _pad1, off1, len1 = struct.unpack_from("<IIQQ", dir_raw, (idx0 + 1) * 24)
            assert s0 == 0 and s1 == 1 and off0 == off1 and len0 == len1
            assert off0 % ALIGN_4K == 0 and len0 % ALIGN_4K == 0
            for rk, sbytes, off, ln in ((0, seg0_bytes, off0, len0), (1, seg1_bytes, off1, len1)):
                t = atom_data[(li, rk)]["tensors"]
                r1 = int(t["w1_expert_rates"][e].item())
                r2 = int(t["w2_expert_rates"][e].item())
                w1_b, w2_b = bvt_rate_w1_w2_bytes(H, atom_inter, r1, r2, gated=True)
                o1 = int(t["w1_expert_offsets"][e].item())
                o2 = int(t["w2_expert_offsets"][e].item())
                expected = bytes(t["w1_codes"][o1 : o1 + w1_b].numpy().tobytes()) + bytes(
                    t["w2_codes"][o2 : o2 + w2_b].numpy().tobytes()
                )
                assert ln == len(expected)
                assert sbytes[off : off + ln] == expected

    # --- Deployment 2: TP=2 pool (C=1 atom per rank) reuses canonical_bvt_atoms/ with load_weights=False ---
    load_weight_calls.clear()
    for rk in (0, 1):
        cfg_tp2 = TieredMoeConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=H,
            intermediate_size=atom_inter,
            top_k=2,
            extents_dir=extents_dir / f"rank_{rk}_of_2",
            rank=rk,
            world_size=2,
            lcm_shards=2,
            shared_base_dir=extents_dir,
            checkpoint_key=ckpt_key,
        )
        packer_tp2 = TieredExpertExtentPacker(
            cfg_tp2,
            lcm_shards=2,
            bvt_rate_classes=global_classes,
        )
        tp2_layers = [
            packer_tp2.ingest_bvt_layer(
                li,
                _loader,
                global_intermediate_size=global_inter,
                swiglu_limit=7.0,
                device=torch.device("cpu"),
                manifest_sha256=manifest_sha,
                routed_scaling_factor=1.0,
            )
            for li in range(num_layers)
        ]
        packer_tp2.finalize()
        packer_tp2.close()
        for li, lay in enumerate(tp2_layers):
            assert lay.atoms_per_expert == 1
            assert torch.equal(lay.w1_row_scales_atoms[0], atom_data[(li, rk)]["tensors"]["w1_row_scales"])
            assert torch.equal(lay.w2_row_scales_atoms[0], atom_data[(li, rk)]["tensors"]["w2_row_scales"])

    # Every TP=2 pool ingest call MUST reuse canonical atoms without reading weights from checkpoint!
    assert load_weight_calls
    assert all(not lw for _, _, lw in load_weight_calls)
    assert sorted(str(p.relative_to(extents_dir)) for p in canon_dir.rglob("atom_*_seg_*.bin")) == seg_files_after_tp1

    # --- Deployment 3: TP=2 resident attaches directly to shared canonical_bvt_atoms/ ---
    for rk in (0, 1):
        cfg_res = TieredMoeConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=H,
            intermediate_size=atom_inter,
            top_k=2,
            extents_dir=extents_dir / f"resident_rank_{rk}_of_2",
            rank=rk,
            world_size=2,
            lcm_shards=2,
            shared_base_dir=extents_dir,
            checkpoint_key=ckpt_key,
        )
        packer_res = TieredExpertExtentPacker(
            cfg_res,
            lcm_shards=2,
            bvt_rate_classes=global_classes,
        )
        resident_rts = []
        orig_expert_bytes = []
        for li in range(num_layers):
            t_in = atom_data[(li, rk)]["tensors"]
            # Clone to verify in-place rate-group reordering is 0-ULP bit-exact per expert.
            rt = SimpleNamespace(
                is_bvt_pair8k=True,
                hidden=H,
                intermediate=atom_inter,
                experts=num_experts,
                gated=True,
                tile_layout="hyb_n32k64",
                sign_xor_mode="hash_msb_d2",
                sidecar_manifest_sha256=manifest_sha,
                rate_k_step=BVT_N32K64_RATE_K_STEP,
                w1_codes=t_in["w1_codes"].clone(),
                w2_codes=t_in["w2_codes"].clone(),
                w1_expert_offsets=t_in["w1_expert_offsets"].clone(),
                w2_expert_offsets=t_in["w2_expert_offsets"].clone(),
                w1_expert_rates=t_in["w1_expert_rates"].clone(),
                w2_expert_rates=t_in["w2_expert_rates"].clone(),
            )
            per_e = []
            for e in range(num_experts):
                r1 = int(rt.w1_expert_rates[e].item())
                r2 = int(rt.w2_expert_rates[e].item())
                w1_b, w2_b = bvt_rate_w1_w2_bytes(H, atom_inter, r1, r2, gated=True)
                o1 = int(rt.w1_expert_offsets[e].item())
                o2 = int(rt.w2_expert_offsets[e].item())
                per_e.append((rt.w1_codes[o1 : o1 + w1_b].clone(), rt.w2_codes[o2 : o2 + w2_b].clone()))
            orig_expert_bytes.append(per_e)
            packer_res._attach_resident_bvt_layer(li, rt)
            resident_rts.append(rt)

            # Every expert's w1 and w2 bytes must match 0-ULP after in-place rate-group reorder.
            for e in range(num_experts):
                r1 = int(rt.w1_expert_rates[e].item())
                r2 = int(rt.w2_expert_rates[e].item())
                w1_b, w2_b = bvt_rate_w1_w2_bytes(H, atom_inter, r1, r2, gated=True)
                o1 = int(rt.w1_expert_offsets[e].item())
                o2 = int(rt.w2_expert_offsets[e].item())
                assert torch.equal(rt.w1_codes[o1 : o1 + w1_b], per_e[e][0])
                assert torch.equal(rt.w2_codes[o2 : o2 + w2_b], per_e[e][1])

        packer_res.finalize()

        # Verify resident_zero_ranges covers w1_codes and w2_codes.
        zero_ranges = packer_res.resident_zero_ranges()
        assert len(zero_ranges) == 2 * num_layers

        # Verify build_strided_initializers reconstructs exact w1_codes and w2_codes from canonical_bvt_atoms/!
        specs = packer_res.build_strided_initializers()
        # <= len(global_classes) specs per layer (1 combined (w1, w2) StridedInitializerSpec per non-empty rate class).
        assert 0 < len(specs) <= num_layers * len(global_classes)
        buf_map: list[tuple[int, int, bytearray]] = []
        rt_bufs: dict[int, bytearray] = {}
        for rt in resident_rts:
            for t in (rt.w1_codes, rt.w2_codes):
                ba = bytearray(t.numel())
                buf_map.append((int(t.data_ptr()), int(t.data_ptr()) + t.numel(), ba))
                rt_bufs[id(t)] = ba

        for spec in specs:
            src_path = Path(spec.source_path)
            assert src_path.is_file()
            assert src_path.parent == canon_dir
            with src_path.open("rb") as f:
                for row in range(spec.record_count):
                    rec_off = spec.source_offset + row * spec.record_stride
                    for fld in spec.fields:
                        f.seek(rec_off + fld.source_offset)
                        chunk = f.read(fld.nbytes)
                        dst_addr = fld.address + row * fld.destination_stride
                        matched = False
                        for lo, hi, ba in buf_map:
                            if lo <= dst_addr and dst_addr + fld.nbytes <= hi:
                                ba[dst_addr - lo : dst_addr - lo + fld.nbytes] = chunk
                                matched = True
                                break
                        assert matched, f"field address {dst_addr} outside known resident buffers"
        for rt in resident_rts:
            assert bytes(rt_bufs[id(rt.w1_codes)]) == bytes(rt.w1_codes.numpy().tobytes())
            assert bytes(rt_bufs[id(rt.w2_codes)]) == bytes(rt.w2_codes.numpy().tobytes())

        packer_res.close()

    # Still ZERO duplicated weight segment files after all 3 deployments!
    assert sorted(str(p.relative_to(extents_dir)) for p in canon_dir.rglob("atom_*_seg_*.bin")) == seg_files_after_tp1


def test_flashinfer_bvt_external_pool_cpu_contract() -> None:
    """Verify exact CPU import & API alignment with local-inference-lab/flashinfer#1009."""
    try:
        (
            BvtNativeTPMoE,
            BvtMultiAtomTPMoE,
            prepare_bvt_external_experts,
        ) = get_bvt_external_runtime_classes()
    except ImportError:
        pytest.skip("requires local-inference-lab/flashinfer#1009 BVT external-pool runtime")
    p8_mod = pytest.importorskip("b12x.moe.fused_moe.trellismx_p8")
    bvt_attachment = p8_mod.bvt_attachment

    E, H, atom_inter, top_k = 8, 512, 128, 2
    _, atom_data = _make_bvt_synthetic_fixture(
        num_layers=2, num_experts=E, hidden_size=H, atom_inter=atom_inter, lcm_shards=2
    )
    pool = torch.zeros((4 * 1024 * 1024,), dtype=torch.uint8, device="cpu")
    atoms = []
    for rk in (0, 1):
        rec = atom_data[(0, rk)]
        tensors = {
            "w1_expert_rates": rec["tensors"]["w1_expert_rates"],
            "w1_row_scales": rec["tensors"]["w1_row_scales"],
            "w2_expert_rates": rec["tensors"]["w2_expert_rates"],
            "w2_row_scales": rec["tensors"]["w2_row_scales"],
            "pair8k_lut_u16": rec["tensors"]["pair8k_lut_u16"],
        }
        rt = BvtNativeTPMoE(
            tensors,
            dict(rec["metadata"], rank=str(rk), tp_size="2", num_experts=str(E)),
            layer=0,
            tp_rank=rk,
            world_size=2,
            device=torch.device("cpu"),
            topk=top_k,
            hidden=H,
            intermediate=atom_inter,
            gated=True,
            activation="silu",
            swiglu_limit=7.0,
            external_stream_pool=True,
        )
        assert rt.is_external_stream_pool is True
        assert rt.num_atoms == 1
        assert torch.all(rt.w1_expert_offsets == -1)
        assert torch.all(rt.w2_expert_offsets == -1)
        rt.bind_external_stream_pool(pool)
        assert rt.w1_codes.data_ptr() == pool.data_ptr()
        assert rt.w2_codes.data_ptr() == pool.data_ptr()
        atoms.append(rt)

    # Single-atom C=1 prepared bundle (TP=2 pool)
    prep_c1 = prepare_bvt_external_experts(
        atoms[0], top_k=top_k, global_intermediate_size=2 * atom_inter
    )
    assert bvt_attachment(prep_c1) is not None
    assert _bvt_runtime(prep_c1) is atoms[0]
    assert _is_bvt_layer(prep_c1) is True
    assert _trellismx_p8_runtime(prep_c1) is None
    assert _is_bvt_external_experts(prep_c1) is True

    # Multi-atom C=2 prepared bundle (TP=1 pool)
    multi = BvtMultiAtomTPMoE(atoms, tp_rank=0, world_size=1)
    assert multi.num_atoms == 2
    assert multi.is_external_stream_pool is True
    assert multi.total_inter == 2 * atom_inter
    assert len(multi.w1_offsets_atoms) == 2
    assert len(multi.w2_offsets_atoms) == 2
    assert len(multi.w1_scales_atoms) == 2
    assert len(multi.w2_scales_atoms) == 2
    assert not torch.equal(multi.w1_scales_atoms[0], multi.w1_scales_atoms[1])
    multi.bind_external_stream_pool(pool)

    prep_c2 = prepare_bvt_external_experts(
        multi, top_k=top_k, global_intermediate_size=2 * atom_inter
    )
    assert bvt_attachment(prep_c2) is not None
    assert _bvt_runtime(prep_c2) is multi
    assert _is_bvt_layer(prep_c2) is True
    assert _trellismx_p8_runtime(prep_c2) is None
    assert _is_bvt_external_experts(prep_c2) is True


def test_bvt_custom_ops_fake_tensor_mode() -> None:
    """Verify register_fake / FakeTensorMode tracing for all 4 BVT tiered MoE custom ops."""
    E, M, K, R = 16, 4, 6, 7
    S_active = 32

    with FakeTensorMode():
        dir_meta = torch.zeros((64,), dtype=torch.int32)
        state_reads = [torch.zeros((16,), dtype=torch.int32) for _ in range(28)]
        active_count = torch.zeros((1,), dtype=torch.int32)
        active_reads = [torch.zeros((S_active,), dtype=torch.int32) for _ in range(5)]
        vram_slot_byte_off = torch.zeros((64,), dtype=torch.int64)
        ram_slot_byte_off = torch.zeros((64,), dtype=torch.int64)
        expert_rate_all = torch.zeros((2 * E,), dtype=torch.int32)
        rate_bytes = torch.zeros((R,), dtype=torch.int64)
        rate_w1_bytes = torch.zeros((R,), dtype=torch.int64)
        rate_atom_bytes = torch.zeros((R,), dtype=torch.int64)
        w1_off_0 = torch.full((E,), -1, dtype=torch.int64)
        w2_off_0 = torch.full((E,), -1, dtype=torch.int64)
        w1_off_1 = torch.full((E,), -1, dtype=torch.int64)
        w2_off_1 = torch.full((E,), -1, dtype=torch.int64)
        local_ids = torch.zeros((M, K), dtype=torch.int32)
        local_weights = torch.ones((M, K), dtype=torch.float32)
        out = torch.zeros((M, 256), dtype=torch.bfloat16)
        cold_experts = torch.zeros((E,), dtype=torch.int32)
        cold_count = torch.zeros((1,), dtype=torch.int32)
        wave_slots = torch.zeros((32,), dtype=torch.int32)
        wave_comp = torch.zeros((32,), dtype=torch.int32)
        wave_cookies = torch.zeros((32,), dtype=torch.int64)
        wave_rslots = torch.zeros((32,), dtype=torch.int32)
        wave_n_cmds = torch.zeros((32,), dtype=torch.int32)
        active_flag = torch.zeros((1,), dtype=torch.int32)

        # C=1 and C=2 bind_bvt_hits + wait_and_bind_bvt (misses_only=0 and 1)
        for w1_1, w2_1 in ((None, None), (w1_off_1, w2_off_1)):
            _op_bind_bvt_hits(
                dir_meta, active_count, active_reads,
                vram_slot_byte_off, expert_rate_all, rate_w1_bytes, rate_atom_bytes,
                w1_off_0, w2_off_0, local_ids, 0, E, "/tmp/fake", w1_1, w2_1,
            )
            for misses_only in (0, 1):
                _op_wait_and_bind_bvt(
                    dir_meta, state_reads, active_count, active_reads,
                    vram_slot_byte_off, expert_rate_all, rate_w1_bytes, rate_atom_bytes,
                    w1_off_0, w2_off_0, local_ids, out, 0, E, "/tmp/fake",
                    w1_1, w2_1, misses_only,
                )
            _op_bvt_tiled_plan(
                dir_meta, state_reads, local_ids, local_weights, None,
                local_ids, local_weights, cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all,
                rate_bytes, rate_w1_bytes, rate_atom_bytes,
                w1_off_0, w2_off_0, 0, E, 16, "/tmp/fake",
                w1_1, w2_1, wave_n_cmds, 2 if w1_1 is not None else 1,
            )
            _op_bvt_tiled_wave_prepare(
                dir_meta, state_reads, out, local_ids, local_weights, None,
                local_ids, local_weights, active_flag, active_count, active_reads,
                cold_experts, cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all,
                rate_bytes, rate_w1_bytes, rate_atom_bytes,
                w1_off_0, w2_off_0, 0, E, 0, 16, "/tmp/fake",
                w1_1, w2_1, wave_n_cmds, 2 if w1_1 is not None else 1,
            )


def test_deepseek41_bvt_offload_and_unified_lcm2_policy(tmp_path: Path) -> None:
    """Verify DS4.1 recipe/bootstrap/weights policy for BVT TP=2 resident + TP=2/TP=1 pool."""
    # 1. BvtCheckpointSource.require_supported_world_size
    src = BvtCheckpointSource(
        root_dir=tmp_path,
        codec_contract="bvt_pair_e4m3_v1",
        format="bvt_v33_pair8k",
        codebook="e4m3_pair8k",
        tp_degree=2,
        layers=(0,),
        ranks=(0, 1),
        manifest_sha256="c" * 64,
        lut_sha256="d" * 64,
        shards={},
    )
    assert src.require_supported_world_size(2, allow_multi_atom=False) == 1
    assert src.require_supported_world_size(2, allow_multi_atom=True) == 1
    assert src.require_supported_world_size(1, allow_multi_atom=True) == 2
    with pytest.raises(ValueError, match="tp_degree=2"):
        src.require_supported_world_size(1, allow_multi_atom=False)
    with pytest.raises(ValueError, match="must divide"):
        src.require_supported_world_size(3, allow_multi_atom=True)

    # 2. DeepSeek41Parameters world-size filtering, validation, and unified export entries
    fake_ckpt = DeepSeek41Checkpoint(
        alias="ds41-bvt",
        repository="local/ds41-bvt",
        revision="main",
        architecture="deepseek41",
        stored_bytes=120 << 30,
        device_bytes=120 << 30,
        trellismx_sidecar_bytes=95 << 30,
        bvt_tp_degree=2,
    )
    fake_gpu_96g = SimpleNamespace(
        capability=(12, 0), total_bytes=96 << 30, free_bytes=94 << 30, integrated=False, host="local"
    )
    base_params = DeepSeek41Parameters()

    # Resident BVT (offload disabled): only TP=2 allowed; TP=1 rejected.
    ctx_res = ParameterContext(checkpoint=fake_ckpt, gpus=(fake_gpu_96g,) * 4, command="export")
    assert base_params.filter_world_sizes((1, 2, 3, 4), ctx_res) == (2,)
    with pytest.raises(UsageError, match="requires TP=2"):
        base_params.validate(replace(ctx_res, world_size=1))

    # Offload BVT: TP=1 and TP=2 allowed; TP=3 rejected.
    off_params = replace(
        base_params,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True),
    )
    assert off_params.filter_world_sizes((1, 2, 3, 4), ctx_res) == (1, 2)
    off_params.validate(replace(ctx_res, world_size=1))
    off_params.validate(replace(ctx_res, world_size=2))
    with pytest.raises(UsageError, match="dividing 2"):
        off_params.validate(replace(ctx_res, world_size=3))

    # Unified export with --enable-offload --dcp --dcp-degree 2 across TP=1,2:
    unified_params = replace(
        base_params,
        dcp=True,
        dcp_degree=2,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True),
    )
    ctx_uni = ParameterContext(
        checkpoint=fake_ckpt,
        gpus=(fake_gpu_96g,) * 2,
        command="export",
        explicit_flags=frozenset({"--enable-offload", "--dcp", "--dcp-degree"}),
    )
    assert unified_params.filter_world_sizes((1, 2, 3, 4), ctx_uni) == (1, 2)
    # TP=1 validate under unified export must NOT fail on DCP (TP=1 offload strips DCP).
    unified_params.validate(replace(ctx_uni, world_size=1))

    entries_tp2 = unified_params.unified_export_entries(
        replace(ctx_uni, world_size=2), kernel_cache=tmp_path / "kc", staging_dir=tmp_path / "stg",
    )
    assert entries_tp2 is not None
    assert len(entries_tp2) == 2
    assert not entries_tp2[0].parameters.tiered_moe_offload.enabled
    assert entries_tp2[0].parameters.dcp_enabled
    assert entries_tp2[1].parameters.tiered_moe_offload.enabled
    assert entries_tp2[1].parameters.dcp_enabled

    entries_tp1 = unified_params.unified_export_entries(
        replace(ctx_uni, world_size=1), kernel_cache=tmp_path / "kc", staging_dir=tmp_path / "stg",
    )
    assert entries_tp1 is not None
    # Invalid TP=1 resident entry dropped; only TP=1 offload entry remains with DCP stripped!
    assert len(entries_tp1) == 1
    assert entries_tp1[0].parameters.tiered_moe_offload.enabled
    assert not entries_tp1[0].parameters.dcp_enabled
    assert entries_tp1[0].parameters.dcp_degree is None
    assert "--dcp" in entries_tp1[0].strip_flags
    assert "--dcp-degree" in entries_tp1[0].strip_flags

    # 3. PreparationConfig accepts TP=1 for BVT when tiered_moe_offload is enabled, rejects when disabled.
    with pytest.raises(ValueError):
        PreparationConfig(
            devices=(0,),
            parameters=base_params,
            bvt_tp_degree=2,
        )
    cfg_tp1_ok = PreparationConfig(
        devices=(0,),
        parameters=replace(
            base_params,
            tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
        ),
        bvt_tp_degree=2,
    )
    assert cfg_tp1_ok.bvt_tp_degree == 2

    # 4. _annotate_bvt_experts marks per-atom scales/codes/offsets Opaque and rates/LUT Replicated.
    lay = OffloadedBvtLayer(
        w1_expert_rates=torch.zeros((8,), dtype=torch.uint8),
        w2_expert_rates=torch.zeros((8,), dtype=torch.uint8),
        expert_rate_cls=torch.zeros((8,), dtype=torch.int32),
        w1_row_scales_atoms=(
            torch.zeros((8, 64), dtype=torch.float16),
            torch.ones((8, 64), dtype=torch.float16),
        ),
        w2_row_scales_atoms=(
            torch.zeros((8, 128), dtype=torch.float16),
            torch.ones((8, 128), dtype=torch.float16),
        ),
        lut_u16=torch.zeros((8192,), dtype=torch.uint16),
        w2_lut_u16=torch.zeros((4096,), dtype=torch.uint16),
        rate_classes=DS41_BVT_RATE_CLASSES,
        rate_w1_bytes=(4096,) * 7,
        rate_atom_bytes=(8192,) * 7,
        bvt_meta={},
        atoms_per_expert=2,
        num_experts=8,
        hidden_size=128,
        intermediate_size=64,
        global_intermediate_size=64,
        top_k=6,
        swiglu_limit=7.0,
        routed_scaling_factor=1.0,
        layer=0,
    )
    _annotate_bvt_experts(lay)
    assert isinstance(partition_of(lay.w1_row_scales_atoms[0]), Opaque)
    assert isinstance(partition_of(lay.w1_row_scales_atoms[1]), Opaque)
    assert isinstance(partition_of(lay.w2_row_scales_atoms[0]), Opaque)
    assert isinstance(partition_of(lay.w2_row_scales_atoms[1]), Opaque)
    assert isinstance(partition_of(lay.w1_expert_rates), Replicated)
    assert isinstance(partition_of(lay.w2_expert_rates), Replicated)
    assert isinstance(partition_of(lay.lut_u16), Replicated)
    assert isinstance(partition_of(lay.w2_lut_u16), Replicated)


def test_bvt_host_pool_aligns_up_to_2mib_hugepage(tmp_path: Path) -> None:
    """Auto max_host_pool_bytes rounds up to 2 MiB so hugepage floor-alignment keeps 100% RAM backing."""
    from hyperflare_recipes.components.tiered_moe.packer import ExpertSlabLayout
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

    align_2m = 2 << 20
    # Exact DS-4.1 BVT total_model_bytes (160.2967 GiB): 1.83 MiB past a 2 MiB boundary.
    unaligned_total = 172_117_278_720
    assert unaligned_total % align_2m != 0

    bvt_layout = BvtSlabLayout(
        rate_classes=DS41_BVT_RATE_CLASSES,
        rate_w1_bytes=(2_949_120,) * 7,
        rate_w2_bytes=(1_474_560,) * 7,
        rate_atom_bytes=(4_423_680,) * 7,
        rate_bytes=(8_847_360,) * 7,
        max_slab_bytes=8_847_360,
        total_model_bytes=unaligned_total,
        atoms_per_expert=2,
        first_atom=0,
        lcm_shards=2,
        atom_intermediate_size=1152,
    )
    fake_rt = TieredMoeRuntime.__new__(TieredMoeRuntime)
    fake_rt.config = TieredMoeConfig(
        num_layers=40,
        num_experts=384,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        extents_dir=tmp_path,
        max_host_pool_bytes=0,
    )
    fake_rt.is_varrate = True
    fake_rt.layout = bvt_layout
    fake_rt.seg_names = ()
    fake_rt.seg_paths = (tmp_path / "extents-seg-000.bin",)
    fake_rt.dir_path = tmp_path
    fake_rt.control_bytes = 65536

    ch = fake_rt.async_transfer_channel()
    assert ch.max_host_pool_bytes % align_2m == 0
    assert ch.max_host_pool_bytes >= unaligned_total
    assert ch.max_host_pool_bytes - unaligned_total < align_2m
    # Flooring the channel budget back down to 2 MiB (as host-pool pinning does) must stay >= total_model_bytes.
    assert (ch.max_host_pool_bytes // align_2m) * align_2m >= unaligned_total

    # Fixed-slab layout gets the same 2 MiB ceiling guarantee.
    fixed_rt = TieredMoeRuntime.__new__(TieredMoeRuntime)
    fixed_rt.config = TieredMoeConfig(
        num_layers=3,
        num_experts=7,
        top_k=2,
        hidden_size=512,
        intermediate_size=256,
        extents_dir=tmp_path,
        max_host_pool_bytes=0,
    )
    fixed_rt.is_varrate = False
    fixed_layout = ExpertSlabLayout.__new__(ExpertSlabLayout)
    object.__setattr__(fixed_layout, "slab_bytes", 4096 * 37)
    fixed_rt.layout = fixed_layout
    fixed_rt.seg_names = ()
    fixed_rt.seg_paths = (tmp_path / "extents-seg-000.bin",)
    fixed_rt.dir_path = tmp_path
    fixed_rt.control_bytes = 65536
    ch_fixed = fixed_rt.async_transfer_channel()
    raw_fixed = 3 * 7 * (4096 * 37)
    assert ch_fixed.max_host_pool_bytes % align_2m == 0
    assert ch_fixed.max_host_pool_bytes >= raw_fixed
    assert ch_fixed.max_host_pool_bytes - raw_fixed < align_2m


@pytest.mark.skipif(
    not os.environ.get("BVT_RELEASE_CKPT_DIR")
    or not (Path(os.environ["BVT_RELEASE_CKPT_DIR"]) / "bvt_manifest.json").is_file(),
    reason="BVT_RELEASE_CKPT_DIR not set to a BVT checkpoint",
)
def test_release_ckpt_scan_bvt_rate_classes() -> None:
    """Optional pure-CPU smoke test verifying all 40 layers of a BVT checkpoint share 7 rate classes."""
    ckpt = Path(os.environ["BVT_RELEASE_CKPT_DIR"])
    src = detect_bvt_checkpoint(ckpt, world_size=1, allow_multi_atom=True)
    assert src is not None
    assert src.tp_degree == 2
    assert len(src.layers) == 40
    classes = scan_bvt_rate_classes(src, verify_ranks=True)
    assert classes == DS41_BVT_RATE_CLASSES


def test_bvt_tiered_offload_dual2_per_matrix_modes_and_w2_lut_parity(tmp_path: Path, monkeypatch) -> None:
    """Tiered BVT offload supports 10-rate dual-plane sizes, per-matrix sign-XOR, and validated W1/W2 LUTs."""
    from hyperflare_recipes.components.tiered_moe import packer as packer_mod

    H, atom_inter, E = 512, 256, 4
    # 10-rate canonical sizes (including dual-plane {8, 9, 10, 12}) work even with 6-entry rate_ids.
    for rid, expected_sb in ((8, 1280), (9, 1408), (10, 1536), (12, 1152)):
        w1_b, w2_b = bvt_rate_w1_w2_bytes(
            H, atom_inter, rid, rid, gated=True, rate_ids=BVT_N32K64_RATE_IDS, rate_k_step=BVT_N32K64_RATE_K_STEP
        )
        assert w1_b == ((2 * atom_inter) // 32) * (H // 64) * expected_sb
        assert w2_b == (H // 32) * (atom_inter // 64) * expected_sb

    lut_w1 = (torch.arange(4096, dtype=torch.int32) & 0x7E7E).to(torch.uint16)
    lut_w2 = (((torch.arange(4096, dtype=torch.int32) + 9) & 0x7E7E)).to(torch.uint16)

    def _make_dual2_atom_payload(
        *,
        w1_rates: list[int],
        w2_rates: list[int],
        meta_overrides: dict[str, object] | None = None,
        lut_tensor_name: str = "codebook_lut_u8",
        lut_override: torch.Tensor | None = None,
        include_w2_lut: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        w1_parts, w2_parts, w1_offs, w2_offs = [], [], [], []
        c1, c2 = 0, 0
        for r1, r2 in zip(w1_rates, w2_rates, strict=True):
            b1, b2 = bvt_rate_w1_w2_bytes(H, atom_inter, r1, r2, gated=True)
            w1_offs.append(c1)
            w2_offs.append(c2)
            w1_parts.append(torch.zeros((b1,), dtype=torch.uint8))
            w2_parts.append(torch.zeros((b2,), dtype=torch.uint8))
            c1 += b1
            c2 += b2
        tensors: dict[str, torch.Tensor] = {
            "w1_codes": torch.cat(w1_parts),
            "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
            "w1_expert_rates": torch.tensor(w1_rates, dtype=torch.uint8),
            "w1_row_scales": torch.ones((E, 2 * atom_inter), dtype=torch.float16),
            "w2_codes": torch.cat(w2_parts),
            "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
            "w2_expert_rates": torch.tensor(w2_rates, dtype=torch.uint8),
            "w2_row_scales": torch.ones((E, H), dtype=torch.float16),
            lut_tensor_name: (lut_w1.view(torch.uint8) if lut_tensor_name.endswith("_u8") else lut_w1.clone())
            if lut_override is None
            else lut_override,
        }
        if include_w2_lut:
            tensors["w2_codebook_lut_u16"] = lut_w2.clone()
        meta: dict[str, object] = {
            "codec_contract": "bvt_pair_e4m3_v1",
            "tile_layout": "hyb_n32k64",
            "activation": "silu",
            "gated": True,
            "lut": {"tensor_name": lut_tensor_name, "sign_xor_mode": "hash_msb_d2", "lut_entries": 4096},
            "w2_lut": {"tensor_name": "w2_codebook_lut_u16", "sign_xor_mode": "pair_msb_swap", "lut_entries": 4096}
            if include_w2_lut
            else None,
            "rate_ids": list(BVT_N32K64_RATE_IDS),
            "rate_k_step": list(BVT_N32K64_RATE_K_STEP),
            "rate_s_bits": list(BVT_N32K64_RATE_S_BITS),
        }
        if meta_overrides:
            meta.update(meta_overrides)
        return tensors, meta

    monkeypatch.setattr(packer_mod, "_runtime_supported_dual2_rates", lambda: frozenset({8, 9, 10, 12}))

    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        top_k=2,
        hidden_size=H,
        intermediate_size=atom_inter,
        extents_dir=tmp_path / "dual2_ok",
        world_size=1,
        rank=0,
    )
    packer = TieredExpertExtentPacker(cfg)
    payload = _make_dual2_atom_payload(w1_rates=[5, 6, 7, 5], w2_rates=[7, 8, 9, 10])
    layer = packer.ingest_bvt_layer(
        0,
        lambda _l, _a, _nw: payload,
        global_intermediate_size=atom_inter,
        swiglu_limit=10.0,
        device=torch.device("cpu"),
        manifest_sha256="a" * 64,
    )
    assert layer.bvt_meta["sign_xor_mode"] == "hash_msb_d2"
    assert layer.bvt_meta["w1_sign_xor_mode"] == "hash_msb_d2"
    assert layer.bvt_meta["w2_sign_xor_mode"] == "pair_msb_swap"
    assert layer.w2_lut_u16 is not None and torch.equal(layer.w2_lut_u16, lut_w2)
    assert torch.equal(layer.lut_u16, lut_w1)

    restored = OffloadedBvtLayer.from_serializable_state(layer.to_serializable_state(), device="cpu")
    assert restored.w2_lut_u16 is not None and torch.equal(restored.w2_lut_u16, lut_w2)

    # Fail-closed checks:
    # 1. Dual-plane W2 rate with hash_msb_d2 W2 mode must raise.
    bad_mode_cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        top_k=2,
        hidden_size=H,
        intermediate_size=atom_inter,
        extents_dir=tmp_path / "dual2_bad_mode",
        world_size=1,
        rank=0,
    )
    bad_mode_payload = _make_dual2_atom_payload(
        w1_rates=[5, 6, 7, 5],
        w2_rates=[7, 8, 7, 7],
        include_w2_lut=False,
        meta_overrides={"w2_sign_xor_mode": "hash_msb_d2"},
    )
    with pytest.raises(ValueError, match="pair_msb_swap"):
        TieredExpertExtentPacker(bad_mode_cfg).ingest_bvt_layer(
            0,
            lambda _l, _a, _nw: bad_mode_payload,
            global_intermediate_size=atom_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256="b" * 64,
        )

    # 2. E4M3 NaN byte (0x7F) in LUT must raise.
    nan_lut = lut_w1.clone()
    nan_lut[0] = 0x007F
    nan_cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        top_k=2,
        hidden_size=H,
        intermediate_size=atom_inter,
        extents_dir=tmp_path / "dual2_nan_lut",
        world_size=1,
        rank=0,
    )
    nan_payload = _make_dual2_atom_payload(
        w1_rates=[5, 6, 7, 5],
        w2_rates=[7, 7, 7, 7],
        include_w2_lut=False,
        lut_tensor_name="pair8k_lut_u16",
        lut_override=nan_lut,
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        TieredExpertExtentPacker(nan_cfg).ingest_bvt_layer(
            0,
            lambda _l, _a, _nw: nan_payload,
            global_intermediate_size=atom_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256="c" * 64,
        )

    # 3. Delta=3 rates {9, 10} must fail closed when runtime does not advertise them.
    monkeypatch.setattr(packer_mod, "_runtime_supported_dual2_rates", lambda: frozenset({8, 12}))
    d3_cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        top_k=2,
        hidden_size=H,
        intermediate_size=atom_inter,
        extents_dir=tmp_path / "dual2_no_d3",
        world_size=1,
        rank=0,
    )
    with pytest.raises(ValueError, match="delta=3"):
        TieredExpertExtentPacker(d3_cfg).ingest_bvt_layer(
            0,
            lambda _l, _a, _nw: payload,
            global_intermediate_size=atom_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256="d" * 64,
        )

    # 4. Omitting W1 sign_xor_mode while setting W2 sign_xor_mode via w2_lut must NOT leak W2 -> W1
    #    (in either packer.ingest_bvt_layer or TieredMoeRuntime._attach_bvt_layers).
    monkeypatch.setattr(packer_mod, "_runtime_supported_dual2_rates", lambda: frozenset({8, 9, 10, 12}))
    from hyperflare_recipes.components import bvt_moe as bvt_moe_mod
    from hyperflare_recipes.components.tiered_moe import runtime as runtime_mod

    monkeypatch.setattr(bvt_moe_mod, "_runtime_supported_dual2_rates", lambda: frozenset({8, 9, 10, 12}))
    w2_only_cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        top_k=2,
        hidden_size=H,
        intermediate_size=atom_inter,
        extents_dir=tmp_path / "dual2_w2_only_override",
        world_size=1,
        rank=0,
    )
    w2_only_payload = _make_dual2_atom_payload(
        w1_rates=[5, 6, 7, 5],
        w2_rates=[7, 8, 9, 10],
        meta_overrides={
            "lut": {"tensor_name": "codebook_lut_u8", "lut_entries": 4096},
            "w2_lut": {
                "tensor_name": "w2_codebook_lut_u16",
                "sign_xor_mode": "pair_msb_swap",
                "lut_entries": 4096,
            },
        },
    )
    w2_only_packer = TieredExpertExtentPacker(w2_only_cfg)
    w2_only_layer = w2_only_packer.ingest_bvt_layer(
        0,
        lambda _l, _a, _nw: w2_only_payload,
        global_intermediate_size=atom_inter,
        swiglu_limit=10.0,
        device=torch.device("cpu"),
        manifest_sha256="e" * 64,
    )
    w2_only_packer.finalize()
    assert w2_only_layer.bvt_meta["sign_xor_mode"] == "hash_msb_d2"
    assert w2_only_layer.bvt_meta["w1_sign_xor_mode"] == "hash_msb_d2"
    assert w2_only_layer.bvt_meta["w2_sign_xor_mode"] == "pair_msb_swap"
    assert w2_only_packer.bvt_layout is not None
    assert w2_only_packer.bvt_layout.sign_xor_mode == "hash_msb_d2"

    class _FakeCudaLut(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

    created_atoms: list[object] = []
    persisted_tensors: list[torch.Tensor] = []

    class _StubBvtNativeTPMoE:
        def __init__(
            self,
            tensors,
            meta_str,
            *,
            layer,
            tp_rank,
            world_size,
            device,
            topk,
            hidden,
            intermediate,
            gated,
            activation,
            swiglu_limit,
            external_stream_pool=False,
            w1_sign_xor_mode=None,
            w2_sign_xor_mode=None,
            w2_codebook_lut_u16=None,
        ):
            self.tensors = dict(tensors)
            self.meta_str = dict(meta_str)
            self.w1_sign_xor_mode = w1_sign_xor_mode
            self.w2_sign_xor_mode = w2_sign_xor_mode
            self.w2_codebook_lut_u16_arg = w2_codebook_lut_u16
            self.pair8k_lut_u8 = _FakeCudaLut(lut_w1.view(torch.uint8).clone())
            self.w2_lut_u8 = _FakeCudaLut(lut_w2.view(torch.uint8).clone())
            self.w2_codebook_lut_u16 = _FakeCudaLut(lut_w2.clone())
            self.bound_pool = None
            created_atoms.append(self)

        def bind_external_stream_pool(self, pool):
            self.bound_pool = pool

    def _stub_prepare(rt, *, top_k, global_intermediate_size=None):
        return SimpleNamespace(runtime=rt, top_k=top_k, global_intermediate_size=global_intermediate_size)

    monkeypatch.setattr(
        bvt_moe_mod,
        "get_bvt_external_runtime_classes",
        lambda: (_StubBvtNativeTPMoE, None, _stub_prepare),
    )
    monkeypatch.setattr(
        runtime_mod,
        "persistent_zeros",
        lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device),
    )

    def _fake_persistent_copy(t: torch.Tensor) -> torch.Tensor:
        out = t.as_subclass(torch.Tensor).clone()
        persisted_tensors.append(out)
        return out

    monkeypatch.setattr(runtime_mod, "persistent_copy", _fake_persistent_copy)
    monkeypatch.setattr(runtime_mod, "record_numeric_tensor", lambda _t: None)

    # Also strip top-level sign_xor_mode/w1_sign_xor_mode to verify runtime._attach_bvt_layers
    # independently avoids W2 -> W1 leakage on manifests declaring only w2_lut.sign_xor_mode.
    stripped_layer = replace(
        w2_only_layer,
        bvt_meta={
            k: v
            for k, v in w2_only_layer.bvt_meta.items()
            if k not in ("sign_xor_mode", "w1_sign_xor_mode", "w2_sign_xor_mode")
        },
    )
    rt_stub = runtime_mod.TieredMoeRuntime.__new__(runtime_mod.TieredMoeRuntime)
    rt_stub.layout = w2_only_packer.bvt_layout
    rt_stub.config = w2_only_cfg
    rt_stub.device = torch.device("cpu")
    rt_stub.device_pool = torch.zeros((4096,), dtype=torch.uint8)
    rt_stub.layer_scales = (stripped_layer,)

    attached = rt_stub._attach_bvt_layers()
    assert len(attached) == 1
    assert len(created_atoms) == 1
    atom = created_atoms[0]
    assert atom.meta_str["sign_xor_mode"] == "hash_msb_d2"
    assert atom.meta_str.get("w1_sign_xor_mode", "hash_msb_d2") == "hash_msb_d2"
    assert atom.meta_str["w2_sign_xor_mode"] == "pair_msb_swap"
    assert atom.w1_sign_xor_mode == "hash_msb_d2"
    assert atom.w2_sign_xor_mode == "pair_msb_swap"
    assert atom.w2_codebook_lut_u16_arg is not None
    assert torch.equal(atom.w2_codebook_lut_u16_arg, lut_w2)
    assert atom.bound_pool is rt_stub.device_pool
    # All three CUDA-tagged LUT buffers (pair8k_lut_u8, w2_lut_u8, w2_codebook_lut_u16) were persisted.
    assert len(persisted_tensors) == 3
    assert any(t is atom.w2_lut_u8 for t in persisted_tensors)
    assert any(t is atom.w2_codebook_lut_u16 for t in persisted_tensors)

    # Legacy BvtNativeTPMoE lacking w1_sign_xor_mode / w2_sign_xor_mode / w2_codebook_lut_u16 fails closed.
    class _LegacyBvtNativeTPMoE:
        def __init__(self, tensors, meta_str, *, layer, tp_rank, world_size, device, topk, hidden, intermediate, gated, activation, swiglu_limit, external_stream_pool=False):
            pass

    monkeypatch.setattr(
        bvt_moe_mod,
        "get_bvt_external_runtime_classes",
        lambda: (_LegacyBvtNativeTPMoE, None, _stub_prepare),
    )
    with pytest.raises(ValueError, match="w1_sign_xor_mode"):
        rt_stub._attach_bvt_layers()
