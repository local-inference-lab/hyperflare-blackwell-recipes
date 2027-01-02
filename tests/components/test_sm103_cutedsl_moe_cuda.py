# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA unit and hardware-contract tests for SM103 CuteDSL swap-AB dual-tier Parallax MoE."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest
from safetensors import safe_open
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.sm103_cutedsl_moe import (
    CuteDslDynamicHostTier,
    CuteDslLayerWeights,
    CuteDslPrefillStager,
    NVFP4_4O6_GSCALE_INV,
    PreparedSm103CuteDslMoE,
    allocate_cutedsl_moe_scratch,
    decode_csf32_stacked_numpy,
    up_gate_block16_row_perm_numpy,
    up_gate_block16_rows,
    view_scales_as_mma_layout,
)
from hyperflare_recipes.components.sm103_expert_mover import SM103ExpertMoverRuntime
from hyperflare_recipes.components.sm103_fused_csf_moe_kernel import pack_csf_tma_v2_pair_rows


def _require_sm103():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 GPU required")


@pytest.fixture(scope="module")
def core_storage():
    _require_sm103()
    from ignition.preparation.core_storage import CoreStorage

    storage = CoreStorage(world=1, device=0)
    try:
        yield storage
    finally:
        storage.close()


def _synthetic_layer_pair(
    *,
    quant_format: str,
    num_experts: int,
    hbm_slots: int,
    hidden_size: int,
    intermediate_size: int,
    storage,
    device: torch.device,
    layer_idx: int,
    mover_layer_idx: int,
):
    """Build matched full-HBM and dual-tier CuteDslLayerWeights with deterministic synthetic weights."""
    gen = torch.Generator(device="cpu").manual_seed(1000 + layer_idx)
    is_nvfp4 = quant_format == "nvfp4"
    sf_vec = 16 if is_nvfp4 else 32

    if is_nvfp4:
        # Random valid E2M1 nibbles avoiding -0/saturation anomalies; positive E4M3 scales in [0.25, 2.0].
        w13_raw = torch.randint(0, 256, (num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8, generator=gen)
        w2_raw = torch.randint(0, 256, (num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8, generator=gen)
        s13_raw = torch.randint(0x28, 0x40, (num_experts, 2 * intermediate_size, hidden_size // sf_vec), dtype=torch.uint8, generator=gen)
        s2_raw = torch.randint(0x28, 0x40, (num_experts, hidden_size, intermediate_size // sf_vec), dtype=torch.uint8, generator=gen)
        alpha1 = (torch.rand((num_experts,), generator=gen) * 0.25 + 0.05).to(device=device, dtype=torch.float32)
        alpha2 = (torch.rand((num_experts,), generator=gen) * 0.25 + 0.05).to(device=device, dtype=torch.float32)
        gscale_inv = torch.tensor([NVFP4_4O6_GSCALE_INV], dtype=torch.float32, device=device)
    else:
        w13_raw = (torch.randn((num_experts, 2 * intermediate_size, hidden_size), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        w2_raw = (torch.randn((num_experts, hidden_size, intermediate_size), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        # Valid UE8M0 exponents around 125..128 (0.25..2.0)
        s13_raw = torch.randint(125, 129, (num_experts, 2 * intermediate_size, hidden_size // sf_vec), dtype=torch.uint8, generator=gen)
        s2_raw = torch.randint(125, 129, (num_experts, hidden_size, intermediate_size // sf_vec), dtype=torch.uint8, generator=gen)
        alpha1 = torch.ones((num_experts,), dtype=torch.float32, device=device)
        alpha2 = torch.ones((num_experts,), dtype=torch.float32, device=device)
        gscale_inv = None

    w13_dev = up_gate_block16_rows(w13_raw.to(device))
    w2_dev = w2_raw.to(device).contiguous()
    s13_perm = up_gate_block16_row_perm_numpy(intermediate_size)
    csf_bits = 4 if is_nvfp4 else 1
    csf_np, csf_row_bytes, csf_layout = pack_csf_tma_v2_pair_rows(
        list(s13_raw.numpy()), s13_perm, list(s2_raw.numpy()), None, bits=csf_bits, workers=8
    )
    csf_dev = torch.from_numpy(csf_np).to(device)

    full_layer = CuteDslLayerWeights(
        layer_idx=layer_idx,
        quant_format=quant_format,
        num_experts=num_experts,
        hbm_slots=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w13_hbm=w13_dev,
        w2_hbm=w2_dev,
        csf_hbm=csf_dev,
        csf_row_bytes=csf_row_bytes,
        csf_layout=csf_layout,
        w13_alpha_all=alpha1,
        w2_alpha_all=alpha2,
        gscale_inv=gscale_inv,
        host_tier=None,
        tier_slot_map=torch.arange(num_experts, dtype=torch.int32, device=device),
        mover_layer_idx=-1,
    )

    init_hot = tuple(range(hbm_slots - 2))
    tier = CuteDslDynamicHostTier(
        quant_format=quant_format,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hbm_slots=hbm_slots,
        csf_row_bytes=csf_row_bytes,
        initial_hbm_experts=init_hot,
        storage=storage,
        name=f"test_cdsl_l{layer_idx}",
    )
    tier.w13_host.copy_(w13_dev.cpu())
    tier.w2_host.copy_(w2_dev.cpu())
    tier.csf_host.copy_(torch.from_numpy(csf_np))

    w13_hbm = torch.zeros((hbm_slots, *w13_dev.shape[1:]), dtype=w13_dev.dtype, device=device)
    w2_hbm = torch.zeros((hbm_slots, *w2_dev.shape[1:]), dtype=w2_dev.dtype, device=device)
    csf_hbm = torch.zeros((hbm_slots, csf_row_bytes), dtype=torch.uint8, device=device)
    n_init = len(init_hot)
    w13_hbm[:n_init].copy_(w13_dev[:n_init])
    w2_hbm[:n_init].copy_(w2_dev[:n_init])
    csf_hbm[:n_init].copy_(csf_dev[:n_init])

    dyn_layer = CuteDslLayerWeights(
        layer_idx=layer_idx,
        quant_format=quant_format,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w13_hbm=w13_hbm,
        w2_hbm=w2_hbm,
        csf_hbm=csf_hbm,
        csf_row_bytes=csf_row_bytes,
        csf_layout=csf_layout,
        w13_alpha_all=alpha1,
        w2_alpha_all=alpha2,
        gscale_inv=gscale_inv,
        host_tier=tier,
        tier_slot_map=None,
        mover_layer_idx=mover_layer_idx,
    )
    return full_layer, dyn_layer


def test_up_gate_block16_and_zero_copy_mma_view():
    x = torch.arange(2 * 64 * 4, dtype=torch.uint8).view(2, 64, 4)
    y = up_gate_block16_rows(x)
    # Within first 32 rows: rows 0..15 must be odd source rows (up: 1,3,..,31), rows 16..31 even (gate: 0,2,..,30)
    assert y[0, :16, 0].tolist() == [4 * (2 * j + 1) for j in range(16)]
    assert y[0, 16:32, 0].tolist() == [4 * (2 * j) for j in range(16)]

    raw = torch.zeros((4, 256, 16), dtype=torch.uint8)
    mma = view_scales_as_mma_layout(raw, sf_vec_size=16)
    assert mma.data_ptr() == raw.data_ptr()
    assert mma.shape[-1] == 4


@pytest.mark.parametrize("quant_format", ("nvfp4", "mxfp8"))
def test_sm103_cutedsl_dual_tier_parity_padded_and_graph_capture(quant_format, core_storage, tmp_path):
    _require_sm103()
    device = torch.device("cuda:0")
    E, H, I, K, HBM_SLOTS = 384, 4608, 2304, 8, 64
    kcache = Path.home() / ".cache" / "flare" / "kernels-sm103"
    storage = core_storage
    full_layer, dyn_layer = _synthetic_layer_pair(
        quant_format=quant_format,
        num_experts=E,
        hbm_slots=HBM_SLOTS,
        hidden_size=H,
        intermediate_size=I,
        storage=storage,
        device=device,
        layer_idx=0,
        mover_layer_idx=0,
    )
    shared_scratch = allocate_cutedsl_moe_scratch(
        max_tokens=32,
        num_experts=E,
        max_hbm_slots=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=K,
        device=device,
    )
    torch.manual_seed(42)
    router_w = (torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    corr_bias = (torch.randn((E,), dtype=torch.float32, device=device) * 0.02).contiguous()

    for m in (1, 8, 32):
        full_runner = PreparedSm103CuteDslMoE(
            num_tokens=m,
            num_experts=E,
            hbm_slots=E,
            hidden_size=H,
            intermediate_size=I,
            top_k=K,
            scaling_factor=8.0,
            quant_format=quant_format,
            kernel_cache=kcache,
            device=device,
            full_hbm_only=True,
            shared_scratch=shared_scratch,
        )
        dyn_runner = PreparedSm103CuteDslMoE(
            num_tokens=m,
            num_experts=E,
            hbm_slots=HBM_SLOTS,
            hidden_size=H,
            intermediate_size=I,
            top_k=K,
            scaling_factor=8.0,
            quant_format=quant_format,
            kernel_cache=kcache,
            device=device,
            full_hbm_only=False,
            shared_scratch=shared_scratch,
        )
        x = (torch.randn((m, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
        logits = (x.float() @ router_w.float().T).contiguous()
        pos = torch.arange(m, dtype=torch.int64, device=device)
        if m >= 8:
            pos[-2:] = -1  # Inactive padded rows must produce exact zeros.

        out_full = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        out_dyn = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        use_fused = (m <= 8)
        full_runner.forward_layer(
            x,
            None if use_fused else logits,
            corr_bias,
            full_layer,
            None,
            out_full,
            use_dekker=False,
            positions=pos,
            router_weight=router_w if use_fused else None,
        )
        dyn_runner.forward_layer(
            x,
            None if use_fused else logits,
            corr_bias,
            dyn_layer,
            None,
            out_dyn,
            use_dekker=True,
            positions=pos,
            router_weight=router_w if use_fused else None,
        )
        torch.cuda.synchronize(device)

        if m >= 8:
            assert float(out_full[-2:].abs().max().item()) == 0.0
            assert float(out_dyn[-2:].abs().max().item()) == 0.0
            active_full = out_full[:-2].float()
            active_dyn = out_dyn[:-2].float()
        else:
            active_full = out_full.float()
            active_dyn = out_dyn.float()

        cos = F.cosine_similarity(active_full.flatten(), active_dyn.flatten(), dim=0).item()
        assert cos > 0.9999, f"{quant_format} M={m} full vs dyn cos={cos}"
        assert int(dyn_layer.host_tier.layer_epoch.item()) % 2 == 0

        # Verify CUDA graph capture + replay with zero dynamic allocation growth.
        if m == 8:
            out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=device)
            dyn_runner.forward_layer(
                x, None, corr_bias, dyn_layer, None, out_graph,
                use_dekker=True, positions=pos, router_weight=router_w,
            )
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_allocated(device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                dyn_runner.forward_layer(
                    x, None, corr_bias, dyn_layer, None, out_graph,
                    use_dekker=True, positions=pos, router_weight=router_w,
                )
            g.replay()
            torch.cuda.synchronize(device)
            alloc_after = torch.cuda.memory_allocated(device)
            assert alloc_after == alloc_before, f"dynamic alloc during capture: {alloc_after - alloc_before}B"
            gcos = F.cosine_similarity(out_dyn[:-2].float().flatten(), out_graph[:-2].float().flatten(), dim=0).item()
            assert gcos > 0.9999, f"{quant_format} graph replay mismatch cos={gcos}"
            g.reset()


def test_sm103_cutedsl_heterogeneous_mover_swap_and_selective_stager(core_storage):
    """Verify 8-SM persistent mover live swap on mixed NVFP4 + MXFP8 layers and selective prefill staging."""
    _require_sm103()
    device = torch.device("cuda:0")
    E, H, I, K, HBM_SLOTS = 64, 4608, 2304, 8, 32
    kcache = Path.home() / ".cache" / "flare" / "kernels-sm103"
    storage = core_storage
    full_nv, dyn_nv = _synthetic_layer_pair(
        quant_format="nvfp4", num_experts=E, hbm_slots=HBM_SLOTS,
        hidden_size=H, intermediate_size=I, storage=storage, device=device,
        layer_idx=0, mover_layer_idx=0,
    )
    full_mx, dyn_mx = _synthetic_layer_pair(
        quant_format="mxfp8", num_experts=E, hbm_slots=HBM_SLOTS,
        hidden_size=H, intermediate_size=I, storage=storage, device=device,
        layer_idx=1, mover_layer_idx=1,
    )

    # Verify stager geometry matching: NVFP4 fits, MXFP8 falls back cleanly to Grace C2C.
    stager = CuteDslPrefillStager(
        quant_format="nvfp4",
        num_host_experts=E,
        max_staged_rows=E - HBM_SLOTS + 4,
        hidden_size=H,
        intermediate_size=I,
        max_csf_row_bytes=dyn_nv.csf_row_bytes,
        kernel_cache=kcache,
        device=device,
        num_buffers=1,
    )
    assert stager.supports_layer(dyn_nv)
    assert not stager.supports_layer(dyn_mx)
    assert not stager.supports_layer(full_nv)

    mover = SM103ExpertMoverRuntime(
        [
            (dyn_nv.host_tier, dyn_nv.hbm_mover_planes),
            (dyn_mx.host_tier, dyn_mx.hbm_mover_planes),
        ],
        storage=storage,
        kernel_cache=kcache,
        worker_sm_count=8,
        queue_capacity=64,
    )
    mover_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    # Leave headroom for the 8-SM persistent mover worker so persistent CuTe-DSL grids never
    # deadlock against the live worker on a shared non-Green-Context device.
    compute_sms = max(16, int(torch.cuda.get_device_properties(device).multi_processor_count) - 8)
    M = 4
    M_pre = 128
    runners_m = {}
    runners_pre = {}
    for fmt, cold_loc in (("nvfp4", stager.max_staged_rows), ("mxfp8", E)):
        runners_m[fmt] = (
            PreparedSm103CuteDslMoE(
                num_tokens=M, num_experts=E, hbm_slots=E, hidden_size=H, intermediate_size=I,
                top_k=K, scaling_factor=8.0, quant_format=fmt, kernel_cache=kcache,
                device=device, full_hbm_only=True, compute_sms=compute_sms,
            ),
            PreparedSm103CuteDslMoE(
                num_tokens=M, num_experts=E, hbm_slots=HBM_SLOTS, hidden_size=H, intermediate_size=I,
                top_k=K, scaling_factor=8.0, quant_format=fmt, kernel_cache=kcache,
                device=device, full_hbm_only=False, queue_header=mover.queue_header,
                compute_sms=compute_sms,
            ),
        )
        runners_pre[fmt] = (
            PreparedSm103CuteDslMoE(
                num_tokens=M_pre, num_experts=E, hbm_slots=E, hidden_size=H, intermediate_size=I,
                top_k=K, scaling_factor=8.0, quant_format=fmt, kernel_cache=kcache,
                device=device, full_hbm_only=True, compute_sms=compute_sms,
            ),
            PreparedSm103CuteDslMoE(
                num_tokens=M_pre, num_experts=E, hbm_slots=HBM_SLOTS, hidden_size=H, intermediate_size=I,
                top_k=K, scaling_factor=8.0, quant_format=fmt, kernel_cache=kcache,
                device=device, full_hbm_only=False, queue_header=mover.queue_header,
                cold_local_experts=cold_loc, compute_sms=compute_sms,
            ),
        )

    # Warm up CuTe-DSL compilation and CUDA lazy module loading (including enqueue_swap,
    # Dekker layer_exit, and selective staging) before launching the persistent mover worker.
    x = (torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    logits = torch.full((M, E), -10.0, dtype=torch.float32, device=device)
    for eid in (1, 2, 3, 40, 41, 55, 56, 57):
        logits[:, eid] = 5.0
    corr = torch.zeros((E,), dtype=torch.float32, device=device)
    x_pre = (torch.randn((M_pre, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    logits_pre = torch.randn((M_pre, E), dtype=torch.float32, device=device)
    o_full = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    o_dyn = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    o_full_pre = torch.empty((M_pre, H), dtype=torch.bfloat16, device=device)
    o_dyn_pre = torch.empty((M_pre, H), dtype=torch.bfloat16, device=device)
    host_map0 = torch.empty((E,), dtype=torch.int32, pin_memory=True)
    host_map1 = torch.empty((E,), dtype=torch.int32, pin_memory=True)
    for fmt, fl, dl in (("nvfp4", full_nv, dyn_nv), ("mxfp8", full_mx, dyn_mx)):
        fr, dr = runners_m[fmt]
        fr.forward_layer(x, logits, corr, fl, None, o_full, use_dekker=False)
        dr.forward_layer(x, logits, corr, dl, None, o_dyn, use_dekker=True)
        frp, drp = runners_pre[fmt]
        frp.forward_layer(x_pre, logits_pre, corr, fl, None, o_full_pre, use_dekker=False)
        drp.forward_layer(
            x_pre, logits_pre, corr, dl, None, o_dyn_pre,
            use_dekker=True, prefill_stager=stager, selective_stage=True,
        )
    mover.enqueue_swap(layer_idx=0, expert_in=40, victim_expert=0)
    torch.cuda.synchronize(device)
    mover.reset_runtime_state()
    stager.reset_state()
    torch.cuda.synchronize(device)

    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
    try:
        with torch.cuda.stream(compute_stream):
            # Enqueue cold expert 40 into both layers (NVFP4 layer 0 + MXFP8 layer 1), evicting expert 0.
            mover.enqueue_swap(layer_idx=0, expert_in=40, victim_expert=0)
            mover.enqueue_swap(layer_idx=1, expert_in=40, victim_expert=0)
        compute_stream.synchronize()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with torch.cuda.stream(compute_stream):
                host_map0.copy_(dyn_nv.host_tier.live_slot_map, non_blocking=True)
                host_map1.copy_(dyn_mx.host_tier.live_slot_map, non_blocking=True)
            compute_stream.synchronize()
            if int(host_map0[40]) >= 0 and int(host_map1[40]) >= 0:
                break
            time.sleep(0.01)
        assert int(host_map0[40]) >= 0
        assert int(host_map1[40]) >= 0
        assert int(host_map0[0]) == -1
        assert int(host_map1[0]) == -1

        # Run both layers on inputs routing specifically to newly-promoted expert 40 AND cold expert 55!
        o_full_host = torch.empty((M, H), dtype=torch.bfloat16, pin_memory=True)
        o_dyn_host = torch.empty((M, H), dtype=torch.bfloat16, pin_memory=True)
        o_full_pre_host = torch.empty((M_pre, H), dtype=torch.bfloat16, pin_memory=True)
        o_dyn_pre_host = torch.empty((M_pre, H), dtype=torch.bfloat16, pin_memory=True)
        for fmt, fl, dl in (("nvfp4", full_nv, dyn_nv), ("mxfp8", full_mx, dyn_mx)):
            fr, dr = runners_m[fmt]
            with torch.cuda.stream(compute_stream):
                fr.forward_layer(x, logits, corr, fl, None, o_full, use_dekker=False)
                dr.forward_layer(x, logits, corr, dl, None, o_dyn, use_dekker=True)
                o_full_host.copy_(o_full, non_blocking=True)
                o_dyn_host.copy_(o_dyn, non_blocking=True)
            compute_stream.synchronize()
            cos = F.cosine_similarity(o_full_host.float().flatten(), o_dyn_host.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"post-swap {fmt} parity mismatch cos={cos}"

        # Also verify selective prefill staging via live 8-SM mover on NVFP4 (M=128) and direct C2C on MXFP8.
        for fmt, fl, dl in (("nvfp4", full_nv, dyn_nv), ("mxfp8", full_mx, dyn_mx)):
            fr, dr = runners_pre[fmt]
            with torch.cuda.stream(compute_stream):
                fr.forward_layer(x_pre, logits_pre, corr, fl, None, o_full_pre, use_dekker=False)
                dr.forward_layer(
                    x_pre, logits_pre, corr, dl, None, o_dyn_pre,
                    use_dekker=True, prefill_stager=stager, selective_stage=True,
                )
                o_full_pre_host.copy_(o_full_pre, non_blocking=True)
                o_dyn_pre_host.copy_(o_dyn_pre, non_blocking=True)
            compute_stream.synchronize()
            cos = F.cosine_similarity(
                o_full_pre_host.float().flatten(), o_dyn_pre_host.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, f"prefill {fmt} parity mismatch cos={cos}"
    finally:
        mover.signal_stop()
        mover_stream.synchronize()
        mover.close()


def test_sm103_cutedsl_staging_edge_cases_and_fifo_restart_cuda(core_storage):
    """Verify nonselective fallback/scales, prediction substitution, graph replay after mover stop, and FIFO restart."""
    _require_sm103()
    device = torch.device("cuda:0")
    E, H, I, K, HBM_SLOTS = 64, 4608, 2304, 8, 32
    kcache = Path.home() / ".cache" / "flare" / "kernels-sm103"
    storage = core_storage

    full_nv, dyn_nv = _synthetic_layer_pair(
        quant_format="nvfp4", num_experts=E, hbm_slots=HBM_SLOTS,
        hidden_size=H, intermediate_size=I, storage=storage, device=device,
        layer_idx=10, mover_layer_idx=0,
    )
    mover = SM103ExpertMoverRuntime(
        [(dyn_nv.host_tier, dyn_nv.hbm_mover_planes)],
        storage=storage, kernel_cache=kcache, worker_sm_count=8, queue_capacity=64,
    )
    compute_sms = max(16, int(torch.cuda.get_device_properties(device).multi_processor_count) - 8)
    M = 8
    full_runner = PreparedSm103CuteDslMoE(
        num_tokens=M, num_experts=E, hbm_slots=E, hidden_size=H, intermediate_size=I,
        top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
        device=device, full_hbm_only=True, compute_sms=compute_sms,
    )
    # Two-slot stager exercises both nonselective overflow/below-threshold and predict {A,B} -> route {B,C}.
    stager_2 = CuteDslPrefillStager(
        quant_format="nvfp4", num_host_experts=E, max_staged_rows=2,
        hidden_size=H, intermediate_size=I, max_csf_row_bytes=dyn_nv.csf_row_bytes,
        kernel_cache=kcache, device=device, num_buffers=2,
    )
    dyn_runner = PreparedSm103CuteDslMoE(
        num_tokens=M, num_experts=E, hbm_slots=HBM_SLOTS, hidden_size=H, intermediate_size=I,
        top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
        device=device, full_hbm_only=False, queue_header=mover.queue_header,
        cold_local_experts=2, compute_sms=compute_sms,
    )
    x = (torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    corr = torch.zeros((E,), dtype=torch.float32, device=device)
    # Predict cold {40, 41}, actual route cold {41, 42} (+ 6 resident experts 0..5).
    pred_logits = torch.full((M, E), -10.0, dtype=torch.float32, device=device)
    for eid in (0, 1, 2, 3, 4, 5, 40, 41):
        pred_logits[:, eid] = 5.0
    route_logits = torch.full((M, E), -10.0, dtype=torch.float32, device=device)
    for eid in (0, 1, 2, 3, 4, 5, 41, 42):
        route_logits[:, eid] = 5.0

    o_ref = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    o_out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
    full_runner.forward_layer(x, route_logits, corr, full_nv, None, o_ref, use_dekker=False)

    # 1. Nonselective staging (selective_stage=False) with distinct per-expert scales, below min_cold & overflow.
    mover_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
    try:
        with torch.cuda.stream(compute_stream):
            stager_2.start(mover.queue_header, 0, buf_idx=0, min_cold=8)
            dyn_runner.forward_layer(
                x, route_logits, corr, dyn_nv, None, o_out,
                use_dekker=True, prefill_stager=stager_2, stage_buf_idx=0,
                wait_stage=True, selective_stage=False,
            )
        compute_stream.synchronize()
        cos_ns = F.cosine_similarity(o_ref.float().flatten(), o_out.float().flatten(), dim=0).item()
        assert cos_ns > 0.9999, f"nonselective staging mismatch cos={cos_ns}"

        # 2. Prediction substitution: predict {40, 41}, route {41, 42} with 2 staging slots.
        with torch.cuda.stream(compute_stream):
            dyn_runner.prefetch_prefill_selective(
                pred_logits, corr, dyn_nv, stager_2, stage_buf_idx=1,
            )
            dyn_runner.forward_layer(
                x, route_logits, corr, dyn_nv, None, o_out,
                use_dekker=True, prefill_stager=stager_2, stage_buf_idx=1,
                selective_stage=True, pre_attn_predicted=True,
            )
        compute_stream.synchronize()
        cos_pred = F.cosine_similarity(o_ref.float().flatten(), o_out.float().flatten(), dim=0).item()
        assert cos_pred > 0.9999, f"prediction substitution mismatch cos={cos_pred}"

        # 3. Capture selective graph with worker active, then stop worker and replay (fallback copy must populate).
        with torch.cuda.stream(compute_stream):
            dyn_runner.forward_layer(
                x, route_logits, corr, dyn_nv, None, o_out,
                use_dekker=True, prefill_stager=stager_2, stage_buf_idx=0,
                selective_stage=True,
            )
        compute_stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(compute_stream), torch.cuda.graph(g, stream=compute_stream):
            dyn_runner.forward_layer(
                x, route_logits, corr, dyn_nv, None, o_out,
                use_dekker=True, prefill_stager=stager_2, stage_buf_idx=0,
                selective_stage=True,
            )
        # Fill all 4 FIFO slots, stop worker under queue pressure, replay graph, then relaunch worker & replay again.
        with torch.cuda.stream(compute_stream):
            for i in range(4):
                stager_2.start(mover.queue_header, 0, buf_idx=i % 2, min_cold=1)
        mover.signal_stop()
        mover_stream.synchronize()
        compute_stream.synchronize()

        stager_2.w13[0].zero_()
        stager_2.w2[0].zero_()
        with torch.cuda.stream(compute_stream):
            g.replay()
        compute_stream.synchronize()
        cos_stopped = F.cosine_similarity(o_ref.float().flatten(), o_out.float().flatten(), dim=0).item()
        assert cos_stopped > 0.9999, f"graph replay with stopped mover mismatch cos={cos_stopped}"

        # Relaunch mover after backpressured stop: next ticket must complete without hanging.
        mover.reset_stop_flag()
        mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
        with torch.cuda.stream(compute_stream):
            g.replay()
        compute_stream.synchronize()
        cos_restarted = F.cosine_similarity(o_ref.float().flatten(), o_out.float().flatten(), dim=0).item()
        assert cos_restarted > 0.9999, f"graph replay after mover restart mismatch cos={cos_restarted}"
        g.reset()
    finally:
        mover.signal_stop()
        mover_stream.synchronize()
        mover.close()


def test_sm103_cutedsl_sentinel_nan_padded_rows_and_delta_fallback_cuda(core_storage):
    """Verify cold_ids skip sentinel on Path 2b/3 with NaN padded rows and delta fallback copy beyond max_active_cold."""
    _require_sm103()
    device = torch.device("cuda:0")
    E, H, I, K, HBM_SLOTS = 64, 4608, 2304, 8, 32
    kcache = Path.home() / ".cache" / "flare" / "kernels-sm103"
    storage = core_storage

    full_nv, dyn_nv = _synthetic_layer_pair(
        quant_format="nvfp4", num_experts=E, hbm_slots=HBM_SLOTS,
        hidden_size=H, intermediate_size=I, storage=storage, device=device,
        layer_idx=12, mover_layer_idx=0,
    )
    mover = SM103ExpertMoverRuntime(
        [(dyn_nv.host_tier, dyn_nv.hbm_mover_planes)],
        storage=storage, kernel_cache=kcache, worker_sm_count=8, queue_capacity=64,
    )
    try:
        # 1. Path 2b & Path 3: cold_local_experts (16) < layer.num_host_experts (64) with NaN-filled padded rows.
        M_pad = 8
        stager_16 = CuteDslPrefillStager(
            quant_format="nvfp4", num_host_experts=E, max_staged_rows=16,
            hidden_size=H, intermediate_size=I, max_csf_row_bytes=dyn_nv.csf_row_bytes,
            kernel_cache=kcache, device=device, num_buffers=2,
        )
        full_pad = PreparedSm103CuteDslMoE(
            num_tokens=M_pad, num_experts=E, hbm_slots=E, hidden_size=H, intermediate_size=I,
            top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
            device=device, full_hbm_only=True,
        )
        dyn_pad = PreparedSm103CuteDslMoE(
            num_tokens=M_pad, num_experts=E, hbm_slots=HBM_SLOTS, hidden_size=H, intermediate_size=I,
            top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
            device=device, full_hbm_only=False, queue_header=mover.queue_header,
            cold_local_experts=16,
        )
        x_pad = (torch.randn((M_pad, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
        x_pad[-2:].fill_(float("nan"))
        logits_pad = torch.full((M_pad, E), -10.0, dtype=torch.float32, device=device)
        for eid in (0, 1, 2, 3, 4, 5, 40, 41):
            logits_pad[:, eid] = 5.0
        corr = torch.zeros((E,), dtype=torch.float32, device=device)
        pos_pad = torch.arange(M_pad, dtype=torch.int64, device=device)
        pos_pad[-2:] = -1

        o_ref = torch.empty((M_pad, H), dtype=torch.bfloat16, device=device)
        o_p2b = torch.empty((M_pad, H), dtype=torch.bfloat16, device=device)
        o_p3 = torch.empty((M_pad, H), dtype=torch.bfloat16, device=device)
        full_pad.forward_layer(x_pad, logits_pad, corr, full_nv, None, o_ref, use_dekker=False, positions=pos_pad)
        # Path 2b (no prefill_stager)
        dyn_pad.forward_layer(x_pad, logits_pad, corr, dyn_nv, None, o_p2b, use_dekker=True, positions=pos_pad)
        torch.cuda.synchronize(device)
        assert bool((dyn_pad.cold_ids[-2:] == E).all().item())
        assert bool(torch.isfinite(o_p2b).all().item())
        assert float(o_p2b[-2:].abs().max().item()) == 0.0
        assert F.cosine_similarity(o_ref[:-2].float().flatten(), o_p2b[:-2].float().flatten(), dim=0).item() > 0.9999

        # Path 3 (selective staging with mover stopped -> device-conditioned fallback copy)
        dyn_pad.forward_layer(
            x_pad, logits_pad, corr, dyn_nv, None, o_p3,
            use_dekker=True, prefill_stager=stager_16, stage_buf_idx=0,
            selective_stage=True, positions=pos_pad,
        )
        torch.cuda.synchronize(device)
        assert bool((dyn_pad.cold_ids[-2:] == E).all().item())
        assert bool(torch.isfinite(o_p3).all().item())
        assert float(o_p3[-2:].abs().max().item()) == 0.0
        assert F.cosine_similarity(o_ref[:-2].float().flatten(), o_p3[:-2].float().flatten(), dim=0).item() > 0.9999

        # 2. Delta fallback copy with M * top_k < cold_local_experts and n_pred + d_cnt > max_active_cold.
        # M=2, top_k=8 -> max_active_cold=16; cold_local_experts=32, max_staged_rows=32.
        # Predict 16 cold experts (slots 0..15), then route 4 unpredicted cold experts (delta_dst_offset=16,
        # slots 16..19 -> 16 + 4 = 20 > max_active_cold = 16) with persistent mover stopped.
        M_d = 2
        stager_32 = CuteDslPrefillStager(
            quant_format="nvfp4", num_host_experts=E, max_staged_rows=32,
            hidden_size=H, intermediate_size=I, max_csf_row_bytes=dyn_nv.csf_row_bytes,
            kernel_cache=kcache, device=device, num_buffers=2,
        )
        full_d = PreparedSm103CuteDslMoE(
            num_tokens=M_d, num_experts=E, hbm_slots=E, hidden_size=H, intermediate_size=I,
            top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
            device=device, full_hbm_only=True,
        )
        dyn_d = PreparedSm103CuteDslMoE(
            num_tokens=M_d, num_experts=E, hbm_slots=HBM_SLOTS, hidden_size=H, intermediate_size=I,
            top_k=K, scaling_factor=8.0, quant_format="nvfp4", kernel_cache=kcache,
            device=device, full_hbm_only=False, queue_header=mover.queue_header,
            cold_local_experts=32,
        )
        assert dyn_d.max_active_cold == 16 < stager_32.max_staged_rows
        x_d = (torch.randn((M_d, H), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
        pred_logits_d = torch.full((M_d, E), -10.0, dtype=torch.float32, device=device)
        for eid in range(32, 40):
            pred_logits_d[0, eid] = 5.0
        for eid in range(40, 48):
            pred_logits_d[1, eid] = 5.0
        route_logits_d = torch.full((M_d, E), -10.0, dtype=torch.float32, device=device)
        for eid in (0, 1, 2, 3, 52, 53, 54, 55):
            route_logits_d[:, eid] = 5.0
        o_ref_d = torch.empty((M_d, H), dtype=torch.bfloat16, device=device)
        o_dyn_d = torch.empty((M_d, H), dtype=torch.bfloat16, device=device)
        full_d.forward_layer(x_d, route_logits_d, corr, full_nv, None, o_ref_d, use_dekker=False)
        stager_32.w13[1].zero_()
        stager_32.w2[1].zero_()
        stager_32.csf[1].zero_()
        dyn_d.prefetch_prefill_selective(pred_logits_d, corr, dyn_nv, stager_32, stage_buf_idx=1)
        dyn_d.forward_layer(
            x_d, route_logits_d, corr, dyn_nv, None, o_dyn_d,
            use_dekker=True, prefill_stager=stager_32, stage_buf_idx=1,
            selective_stage=True, pre_attn_predicted=True,
        )
        torch.cuda.synchronize(device)
        assert int(dyn_d.delta_dst_offset.item()) == 16
        assert int(dyn_d.delta_count.item()) == 4
        cos_d = F.cosine_similarity(o_ref_d.float().flatten(), o_dyn_d.float().flatten(), dim=0).item()
        assert cos_d > 0.9999, f"delta fallback copy beyond max_active_cold mismatch cos={cos_d}"
    finally:
        mover.close()


def test_decode_csf32_stacked_bit_exact_on_b0e7afb8():
    csf_ckpt = Path("/data/checkpoints/Inkling-2-Small-b0e7afb8-CSF")
    raw_ckpt = Path("/data/checkpoints/Inkling-2-Small-b0e7afb8")
    if not (csf_ckpt.is_dir() and raw_ckpt.is_dir()):
        pytest.skip("Inkling-2-Small b0e7afb8 checkpoints not present")

    wm_csf = json.loads((csf_ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    wm_raw = json.loads((raw_ckpt / "model.safetensors.index.json").read_text())["weight_map"]

    def _load(ckpt, wm, key):
        with safe_open(str(ckpt / wm[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    for layer_idx, is_nvfp4, vec in ((0, True, 16), (40, False, 32)):
        for proj, rows, cols in (("w13", 4608, 4608 // vec), ("w2", 4608, 2304 // vec)):
            prefix = f"model.llm.layers.{layer_idx}.mlp.experts.{proj}_weight_scale"
            parts = {
                c: _load(csf_ckpt, wm_csf, f"{prefix}.csf32_{c}").numpy()
                for c in ("bases", "codes", "page_bases", "offsets", "exceptions")
            }
            decoded = decode_csf32_stacked_numpy(parts, 384, rows, cols, is_nvfp4=is_nvfp4)
            expected = _load(raw_ckpt, wm_raw, prefix).view(torch.uint8).numpy()
            assert (decoded == expected).all(), f"L{layer_idx} {proj} csf32 mismatch"
