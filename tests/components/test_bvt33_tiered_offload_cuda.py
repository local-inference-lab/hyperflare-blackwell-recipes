# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA unit tests for BVT33 zero-unpack offset binding & hit/miss overlapped decode.

Skipped automatically unless ``FLARE_RUN_CUDA_TESTS=1`` and an active CUDA device is available.
Run on SM120/SM121 GPU to verify CUDA kernels + ``local-inference-lab/flashinfer#1009`` end-to-end.
"""

from __future__ import annotations

import os
from pathlib import Path
import struct

import pytest
import torch

from hyperflare_recipes.components.tiered_moe.packer import (
    BVT33_N32K64_RATE_IDS,
    BVT33_N32K64_RATE_K_STEP,
    bvt33_rate_w1_w2_bytes,
)
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="BVT33 tiered offload CUDA tests require FLARE_RUN_CUDA_TESTS=1 and an active CUDA device",
)


def test_bvt33_bind_hits_and_wait_and_bind_65gib_int64_safety(tmp_path: Path) -> None:
    """Verify tiered_moe_bind_bvt33_hits & tiered_moe_wait_and_bind_bvt33 int64 math above 65 GiB."""
    mod = init_tiered_kernel(tmp_path / "kcache")
    dev = torch.device("cuda")
    E = 8
    layer = 0

    rate_w1 = torch.tensor([2_949_120, 3_686_400, 4_423_680, 5_160_960], dtype=torch.int64, device=dev)
    rate_w2 = torch.tensor([1_474_560, 1_843_200, 2_211_840, 2_580_480], dtype=torch.int64, device=dev)
    rate_atom = rate_w1 + rate_w2

    # Slot base offsets intentionally exceed 65 GiB (> 2^32) to prove zero 32-bit truncation.
    base_65g = 65 << 30
    vram_slot_byte_off = torch.tensor(
        [base_65g + i * (16 << 20) for i in range(16)],
        dtype=torch.int64,
        device=dev,
    )
    expert_rate_all = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=dev)

    from ignition.components import async_transfer

    # Active set: 4 experts — 2 ready VRAM hits (wait_comp_slot==-1) and 2 cold misses (comp slots 1, 2).
    active_count = torch.tensor([4], dtype=torch.int32, device=dev)
    active_expert_ids = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)
    gather_src_slots = torch.tensor([1, 4, 6, 9], dtype=torch.int32, device=dev)
    wait_epochs = torch.tensor([-1, 1, -1, 2], dtype=torch.int32, device=dev)
    wait_cookies = torch.tensor([0, 10, 0, 11], dtype=torch.int64, device=dev)

    dir_meta = torch.zeros((64,), dtype=torch.int64, device=dev)
    dir_meta[0] = 1
    control_cpu = torch.zeros((256,), dtype=torch.uint8)
    struct.pack_into(
        "<IIIII",
        control_cpu.numpy(),
        0,
        async_transfer.ABI_VERSION,
        async_transfer.FLAG_DEVICE_COMPLETIONS,
        16,
        64,
        16,
    )
    control = control_cpu.to(dev)
    dev_comp = torch.zeros((64,), dtype=torch.int64, device=dev)
    # Mark DMA completions already finished (>= wait_cookies) so wait_and_bind completes without host pump.
    dev_comp[1] = 10
    dev_comp[2] = 11
    # Ready hits (e=0 -> slot 1, e=5 -> slot 6) reside in VRAM; cold misses (e=2 -> slot 4, e=7 -> slot 9)
    # are inflight and must be retired into vram_slot/vram_owner by wait_and_bind_bvt33.
    vram_slot = torch.full((E,), -1, dtype=torch.int32, device=dev)
    vram_slot[0] = 1
    vram_slot[5] = 6
    ram_slot = torch.full((E,), -1, dtype=torch.int32, device=dev)
    inflight_slot = torch.full((E,), -1, dtype=torch.int32, device=dev)
    inflight_slot[2] = 4
    inflight_slot[7] = 9
    inflight_is_bypass = torch.zeros((E,), dtype=torch.int32, device=dev)
    ram_inflight_slot = torch.full((E,), -1, dtype=torch.int32, device=dev)
    ram_inflight_comp = torch.full((E,), -1, dtype=torch.int32, device=dev)
    vram_owner = torch.full((16,), -1, dtype=torch.int32, device=dev)
    vram_owner[1] = 0
    vram_owner[6] = 5
    vram_slot_comp = torch.full((16,), -1, dtype=torch.int32, device=dev)
    vram_slot_comp[4] = 1
    vram_slot_comp[9] = 2
    ram_owner = torch.full((16,), -1, dtype=torch.int32, device=dev)
    ram_slot_comp = torch.full((16,), -1, dtype=torch.int32, device=dev)

    w1_off_0 = torch.full((E,), -1, dtype=torch.int64, device=dev)
    w2_off_0 = torch.full((E,), -1, dtype=torch.int64, device=dev)
    w1_off_1 = torch.full((E,), -1, dtype=torch.int64, device=dev)
    w2_off_1 = torch.full((E,), -1, dtype=torch.int64, device=dev)

    # Pass 1: bind_bvt33_hits -> hits (e=0, slot=1, r=0; e=5, slot=6, r=1) get >= 0; misses (e=2, 7) get -1.
    mod.tiered_moe_bind_bvt33_hits(
        dir_meta,
        active_count,
        active_expert_ids,
        gather_src_slots,
        wait_epochs,
        vram_slot_byte_off,
        expert_rate_all,
        rate_w1,
        rate_atom,
        w1_off_0,
        w2_off_0,
        layer,
        E,
        w1_off_1,
        w2_off_1,
    )
    torch.cuda.synchronize(dev)

    for e, slot, r in ((0, 1, 0), (5, 6, 1)):
        b = int(vram_slot_byte_off[slot].item())
        assert int(w1_off_0[e].item()) == b
        assert int(w2_off_0[e].item()) == b + int(rate_w1[r].item())
        assert int(w1_off_1[e].item()) == b + int(rate_atom[r].item())
        assert int(w2_off_1[e].item()) == b + int(rate_atom[r].item()) + int(rate_w1[r].item())
    for e in (2, 7):
        assert int(w1_off_0[e].item()) == -1
        assert int(w2_off_0[e].item()) == -1
        assert int(w1_off_1[e].item()) == -1
        assert int(w2_off_1[e].item()) == -1

    # Pass 2: wait_and_bind_bvt33(misses_only=1) -> misses (e=2, 7) get >= 0 & retire inflight; hits (e=0, 5) get -1.
    mod.tiered_moe_wait_and_bind_bvt33(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
        ram_inflight_slot, ram_inflight_comp,
        vram_owner, vram_slot_comp, ram_owner, ram_slot_comp,
        active_count, active_expert_ids, gather_src_slots, wait_epochs, wait_cookies,
        vram_slot_byte_off, expert_rate_all, rate_w1, rate_atom,
        w1_off_0, w2_off_0,
        layer, E,
        w1_off_1, w2_off_1,
        None, None, None, None, None,
        1,
    )
    torch.cuda.synchronize(dev)

    # Verify inflight directory retirement for cold misses (e=2 -> slot 4, e=7 -> slot 9).
    assert int(vram_slot[2].item()) == 4 and int(vram_slot[7].item()) == 9
    assert int(vram_owner[4].item()) == 2 and int(vram_owner[9].item()) == 7
    assert int(vram_slot_comp[4].item()) == -1 and int(vram_slot_comp[9].item()) == -1
    assert int(inflight_slot[2].item()) == -1 and int(inflight_slot[7].item()) == -1

    for e in (0, 5):
        assert int(w1_off_0[e].item()) == -1
        assert int(w2_off_0[e].item()) == -1
        assert int(w1_off_1[e].item()) == -1
        assert int(w2_off_1[e].item()) == -1
    for e, slot, r in ((2, 4, 2), (7, 9, 3)):
        b = int(vram_slot_byte_off[slot].item())
        assert int(w1_off_0[e].item()) == b
        assert int(w2_off_0[e].item()) == b + int(rate_w1[r].item())
        assert int(w1_off_1[e].item()) == b + int(rate_atom[r].item())
        assert int(w2_off_1[e].item()) == b + int(rate_atom[r].item()) + int(rate_w1[r].item())

    # Single-pass: wait_and_bind_bvt33(misses_only=0) -> ALL 4 active experts get >= 0.
    mod.tiered_moe_wait_and_bind_bvt33(
        control, dev_comp, dir_meta,
        vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
        ram_inflight_slot, ram_inflight_comp,
        vram_owner, vram_slot_comp, ram_owner, ram_slot_comp,
        active_count, active_expert_ids, gather_src_slots, wait_epochs, wait_cookies,
        vram_slot_byte_off, expert_rate_all, rate_w1, rate_atom,
        w1_off_0, w2_off_0,
        layer, E,
        w1_off_1, w2_off_1,
        None, None, None, None, None,
        0,
    )
    torch.cuda.synchronize(dev)
    for e, slot, r in ((0, 1, 0), (2, 4, 2), (5, 6, 1), (7, 9, 3)):
        b = int(vram_slot_byte_off[slot].item())
        assert int(w1_off_0[e].item()) == b
        assert int(w2_off_0[e].item()) == b + int(rate_w1[r].item())
        assert int(w1_off_1[e].item()) == b + int(rate_atom[r].item())
        assert int(w2_off_1[e].item()) == b + int(rate_atom[r].item()) + int(rate_w1[r].item())


def test_bvt33_init_varrate_non3_divisible_multi_atom_zero_unpack(tmp_path: Path) -> None:
    """Verify tiered_moe_init_varrate(..., needs_unpack=0) accepts valid non-3-divisible multi-atom BVT33."""
    from ignition.components import async_transfer

    mod = init_tiered_kernel(tmp_path / "kcache")
    dev = torch.device("cuda")
    L, E, C = 1, 8, 2
    H, I_atom = 4096, 1024  # I_atom % 3 != 0
    w1_b, w2_b = bvt33_rate_w1_w2_bytes(H, I_atom, 0, 1, gated=True)
    atom_b = w1_b + w2_b  # 2,621,440 = 640 * 4096
    slab_b = C * atom_b   # 5,242,880; 5,242,880 % (3 * 2 * (H // 16) * 4) == 2048 != 0
    assert (slab_b % (C * 4096)) == 0
    assert (slab_b % (3 * C * (H // 16) * 4)) != 0

    num_rates = 1
    s_active = 4
    min_bypass = s_active
    max_vram_slots = s_active
    max_ram_slots = 1
    ring_cap = 16
    comp_slots = 64

    # Size dev_pool_bytes == min_step_slots * max_slab and host_pool_bytes == 0 so bypass_cap == min_step_slots
    # and persist_vram_bytes == 0 (no startup DMA required; exercises full header & rate_bytes validation).
    dev_pool_bytes = s_active * slab_b
    dev_comp = torch.zeros((comp_slots,), dtype=torch.int64, device=dev)
    control_cpu = torch.zeros((256 + ring_cap * 64,), dtype=torch.uint8)
    struct.pack_into(
        "<IIIIIIQQQQQ",
        control_cpu.numpy(),
        0,
        async_transfer.ABI_VERSION,
        async_transfer.FLAG_DEVICE_COMPLETIONS,
        ring_cap,
        comp_slots,
        L * E * C,
        4096,
        0x10000,
        dev_pool_bytes,
        0,
        dev_comp.data_ptr(),
        0,
    )
    struct.pack_into("<Q", control_cpu.numpy(), 64, 0)
    struct.pack_into("<Q", control_cpu.numpy(), 72, 1)
    struct.pack_into("<QII", control_cpu.numpy(), 128, 0, 1, 0)  # STATE_RUNNING = 1
    control = control_cpu.to(dev)

    dir_meta = torch.zeros((64 + 4 * L * (1 + num_rates),), dtype=torch.int64, device=dev)
    layer_weights = torch.ones((L,), dtype=torch.float32, device=dev)
    priority_order = torch.arange(E, dtype=torch.int32, device=dev).repeat(L)
    expert_rate_all = torch.zeros((L * E,), dtype=torch.int32, device=dev)
    rate_bytes_t = torch.tensor([slab_b], dtype=torch.int64, device=dev)
    vram_slot_byte_off = torch.zeros((max_vram_slots,), dtype=torch.int64, device=dev)
    ram_slot_byte_off = torch.zeros((max_ram_slots,), dtype=torch.int64, device=dev)
    vram_slot = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    ram_slot = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    inflight_slot = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    inflight_is_bypass = torch.zeros((L * E,), dtype=torch.int32, device=dev)
    inflight_comp = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    inflight_cookie = torch.zeros((L * E,), dtype=torch.int64, device=dev)
    ram_inflight_slot = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    ram_inflight_comp = torch.full((L * E,), -1, dtype=torch.int32, device=dev)
    ram_inflight_cookie = torch.zeros((L * E,), dtype=torch.int64, device=dev)
    admit_score = torch.zeros((L * E,), dtype=torch.int32, device=dev)
    vram_owner = torch.full((max_vram_slots,), -1, dtype=torch.int32, device=dev)
    vram_last_use = torch.zeros((max_vram_slots,), dtype=torch.int64, device=dev)
    vram_pin_step = torch.zeros((max_vram_slots,), dtype=torch.int64, device=dev)
    vram_slot_comp = torch.full((max_vram_slots,), -1, dtype=torch.int32, device=dev)
    vram_slot_cookie = torch.zeros((max_vram_slots,), dtype=torch.int64, device=dev)
    ram_owner = torch.full((max_ram_slots,), -1, dtype=torch.int32, device=dev)
    ram_last_use = torch.zeros((max_ram_slots,), dtype=torch.int64, device=dev)
    ram_slot_comp = torch.full((max_ram_slots,), -1, dtype=torch.int32, device=dev)
    ram_slot_cookie = torch.zeros((max_ram_slots,), dtype=torch.int64, device=dev)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=dev)

    # Zero-unpack multi-atom BVT33 (needs_unpack=0) must succeed even when slab_b % (3*C*k_tiles*4) != 0.
    mod.tiered_moe_init_varrate(
        control, dev_comp, dir_meta,
        layer_weights, priority_order,
        expert_rate_all, rate_bytes_t,
        vram_slot_byte_off, ram_slot_byte_off,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        status_out,
        L, E, num_rates, max_vram_slots, max_ram_slots, min_bypass, s_active,
        None, None, None, None, None, None, None, None,
        C, H, 0, None, 0,
    )
    torch.cuda.synchronize(dev)
    assert int(status_out.item()) == 0

    # TrellisMX unpack path (needs_unpack=1) must still reject non-3-plane-divisible rate_bytes.
    status_unpk = torch.full((1,), -1, dtype=torch.int32, device=dev)
    vram_needs_unpk = torch.zeros((max_vram_slots,), dtype=torch.uint8, device=dev)
    dummy_pool = torch.empty((16,), dtype=torch.uint8, device=dev)
    dummy_scratch = torch.empty((1, 16), dtype=torch.uint8, device=dev)
    mod.tiered_moe_init_varrate(
        control, dev_comp, dir_meta,
        layer_weights, priority_order,
        expert_rate_all, rate_bytes_t,
        vram_slot_byte_off, ram_slot_byte_off,
        vram_slot, ram_slot,
        inflight_slot, inflight_is_bypass, inflight_comp, inflight_cookie,
        ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie,
        admit_score,
        vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie,
        ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        status_unpk,
        L, E, num_rates, max_vram_slots, max_ram_slots, min_bypass, s_active,
        None, None, None, None, None, vram_needs_unpk, dummy_pool, dummy_scratch,
        C, H, 0, None, 1,
    )
    torch.cuda.synchronize(dev)
    assert int(status_unpk.item()) == 1


def test_bvt33_dual_atom_hit_miss_two_pass_parity() -> None:
    """Verify 2-pass hit/miss overlap via Bvt33Pair8kMultiAtomTPMoE matches single-pass bit-for-bit."""
    bvt_mod = pytest.importorskip("b12x.moe._shared.p8.bvt33.runtime")
    if not hasattr(bvt_mod, "Bvt33Pair8kMultiAtomTPMoE") or not hasattr(
        bvt_mod, "bvt33_capacity_scratch_nbytes"
    ):
        pytest.skip("requires local-inference-lab/flashinfer#1009 BVT33 multi-atom runtime")
    Bvt33Pair8kNativeTPMoE = bvt_mod.Bvt33Pair8kNativeTPMoE
    Bvt33Pair8kMultiAtomTPMoE = bvt_mod.Bvt33Pair8kMultiAtomTPMoE
    bvt33_capacity_scratch_nbytes = bvt_mod.bvt33_capacity_scratch_nbytes

    dev = torch.device("cuda")
    torch.manual_seed(42)
    E, H, atom_inter, top_k, M = 8, 512, 128, 4, 4
    r1_b, r2_b = bvt33_rate_w1_w2_bytes(H, atom_inter, 3, 3, gated=True)
    atom_b = r1_b + r2_b
    slot_b = 2 * atom_b
    pool = torch.randint(0, 256, (E * slot_b,), dtype=torch.uint8, device=dev)

    meta = {
        "codec_contract": "bvt_pair_e4m3_v1",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "w2_output_h512_fused": "0",
        "rate_ids": str(list(BVT33_N32K64_RATE_IDS)),
        "rate_k_step": str(list(BVT33_N32K64_RATE_K_STEP)),
        "num_experts": str(E),
        "tp_size": "2",
    }
    w1_rates = torch.full((E,), 3, dtype=torch.uint8, device=dev)
    w2_rates = torch.full((E,), 3, dtype=torch.uint8, device=dev)
    atoms = []
    for rk in (0, 1):
        tensors = {
            "w1_expert_rates": w1_rates,
            "w2_expert_rates": w2_rates,
            "w1_row_scales": (torch.randn((E, 2 * atom_inter), device=dev) * 0.05).to(torch.float16),
            "w2_row_scales": (torch.randn((E, H), device=dev) * 0.05).to(torch.float16),
        }
        rt = Bvt33Pair8kNativeTPMoE(
            tensors,
            dict(meta, rank=str(rk)),
            layer=0,
            tp_rank=rk,
            world_size=2,
            device=dev,
            topk=top_k,
            hidden=H,
            intermediate=atom_inter,
            gated=True,
            activation="silu",
            swiglu_limit=7.0,
            external_stream_pool=True,
        )
        rt.bind_external_stream_pool(pool)
        atoms.append(rt)

    multi = Bvt33Pair8kMultiAtomTPMoE(atoms, tp_rank=0, world_size=1)
    multi.bind_external_stream_pool(pool)
    scratch = torch.empty(
        (bvt33_capacity_scratch_nbytes(multi.launch_spec(), M),),
        dtype=torch.uint8,
        device=dev,
    )
    x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 4, 5], [0, 3, 6, 7], [2, 4, 5, 7]],
        dtype=torch.int32,
        device=dev,
    )
    topk_weights = torch.full((M, top_k), 0.25, dtype=torch.float32, device=dev)

    # Single-pass reference: all experts bound.
    for e in range(E):
        base = e * slot_b
        multi.w1_offsets_atoms[0][e] = base
        multi.w2_offsets_atoms[0][e] = base + r1_b
        multi.w1_offsets_atoms[1][e] = base + atom_b
        multi.w2_offsets_atoms[1][e] = base + atom_b + r1_b
    ref = multi(x, topk_weights, topk_ids, scratch=scratch, accumulate_output=False, skip_negative_offsets=True)

    # Two-pass hit/miss overlap: even experts = hits (Pass 1), odd experts = misses (Pass 2).
    for e in range(E):
        if e % 2 == 0:
            base = e * slot_b
            multi.w1_offsets_atoms[0][e] = base
            multi.w2_offsets_atoms[0][e] = base + r1_b
            multi.w1_offsets_atoms[1][e] = base + atom_b
            multi.w2_offsets_atoms[1][e] = base + atom_b + r1_b
        else:
            multi.w1_offsets_atoms[0][e] = -1
            multi.w2_offsets_atoms[0][e] = -1
            multi.w1_offsets_atoms[1][e] = -1
            multi.w2_offsets_atoms[1][e] = -1
    out_2p = multi(x, topk_weights, topk_ids, scratch=scratch, accumulate_output=False, skip_negative_offsets=True)

    for e in range(E):
        if e % 2 == 1:
            base = e * slot_b
            multi.w1_offsets_atoms[0][e] = base
            multi.w2_offsets_atoms[0][e] = base + r1_b
            multi.w1_offsets_atoms[1][e] = base + atom_b
            multi.w2_offsets_atoms[1][e] = base + atom_b + r1_b
        else:
            multi.w1_offsets_atoms[0][e] = -1
            multi.w2_offsets_atoms[0][e] = -1
            multi.w1_offsets_atoms[1][e] = -1
            multi.w2_offsets_atoms[1][e] = -1
    out_2p = multi(
        x, topk_weights, topk_ids, output=out_2p, scratch=scratch, accumulate_output=True, skip_negative_offsets=True
    )
    torch.testing.assert_close(out_2p, ref, rtol=1e-2, atol=1e-2)

    # Edge case: 0 misses on Pass 2 (all offsets == -1) must preserve out_2p identically.
    for a in range(2):
        multi.w1_offsets_atoms[a].fill_(-1)
        multi.w2_offsets_atoms[a].fill_(-1)
    before = out_2p.clone()
    after = multi(
        x, topk_weights, topk_ids, output=out_2p, scratch=scratch, accumulate_output=True, skip_negative_offsets=True
    )
    assert torch.equal(after, before)
