# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA parity and CUDA-graph tests for GLM-5.4 nvfp4_static inline-CSF MoE."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.sm103_cutedsl_moe import (
    CuteDslLayerWeights,
    PreparedSm103CuteDslMoE,
    allocate_cutedsl_moe_scratch,
    pack_up_gate_block16_pair,
)
from hyperflare_recipes.components.sm103_fused_csf_moe_kernel import pack_csf_tma_v2_pair_rows


def _require_sm103():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 GPU required")


def test_pack_up_gate_block16_pair_layout():
    up = torch.arange(32 * 4, dtype=torch.uint8).view(32, 4)
    gate = torch.arange(32 * 4, dtype=torch.uint8).view(32, 4) + 128
    packed = pack_up_gate_block16_pair(up, gate)
    assert packed.shape == (64, 4)
    assert torch.equal(packed[:16], up[:16])
    assert torch.equal(packed[16:32], gate[:16])
    assert torch.equal(packed[32:48], up[16:32])
    assert torch.equal(packed[48:64], gate[16:32])


def test_sm103_glm54_nvfp4_static_inline_csf_fused_router_and_shared_cuda(tmp_path):
    _require_sm103()
    device = torch.device("cuda:0")
    E, H, I, K = 256, 6144, 2048, 8
    kcache = Path(tempfile.gettempdir()) / "flare_kcache"
    kcache.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator(device="cpu").manual_seed(54)
    up_w = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=gen)
    gate_w = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, generator=gen)
    up_s = torch.randint(0x28, 0x40, (E, I, H // 16), dtype=torch.uint8, generator=gen)
    gate_s = torch.randint(0x28, 0x40, (E, I, H // 16), dtype=torch.uint8, generator=gen)
    w2_raw = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=gen)
    s2_raw = torch.randint(0x28, 0x40, (E, H, I // 16), dtype=torch.uint8, generator=gen)

    w13_b16 = pack_up_gate_block16_pair(up_w, gate_w).to(device)
    s13_b16 = pack_up_gate_block16_pair(up_s, gate_s).numpy()
    w2_dev = w2_raw.to(device).contiguous()
    csf_np, csf_row_bytes, csf_layout = pack_csf_tma_v2_pair_rows(
        list(s13_b16), None, list(s2_raw.numpy()), None, bits=4, workers=8
    )
    csf_dev = torch.from_numpy(csf_np).to(device)

    a1_val = 0.002
    a2_vals = (torch.rand((E,), generator=gen) * 0.003 + 0.001).to(device=device, dtype=torch.float32)
    w13_gs = (torch.rand((E,), generator=gen) * 0.005 + 0.002).to(device=device, dtype=torch.float32)
    w2_gs = (torch.rand((E,), generator=gen) * 0.005 + 0.002).to(device=device, dtype=torch.float32)

    layer = CuteDslLayerWeights(
        layer_idx=10,
        quant_format="nvfp4_static",
        num_experts=E,
        hbm_slots=E,
        hidden_size=H,
        intermediate_size=I,
        w13_hbm=w13_b16,
        w2_hbm=w2_dev,
        csf_hbm=csf_dev,
        csf_row_bytes=csf_row_bytes,
        csf_layout=csf_layout,
        w13_alpha_all=(w13_gs * a1_val).contiguous(),
        w13_norm_const_all=(1.0 / a2_vals).contiguous(),
        w2_alpha_all=(w2_gs * a2_vals).contiguous(),
        gscale_inv=torch.tensor([1.0 / a1_val], dtype=torch.float32, device=device),
        host_tier=None,
        tier_slot_map=torch.arange(E, dtype=torch.int32, device=device),
        mover_layer_idx=-1,
        situ_beta=None,
        situ_linear_beta=None,
    )

    scratch = allocate_cutedsl_moe_scratch(
        max_tokens=16, num_experts=E, max_hbm_slots=E, hidden_size=H, intermediate_size=I, top_k=K, device=device
    )
    torch.manual_seed(123)
    router_w = (torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    corr_bias = (torch.randn((E,), dtype=torch.float32, device=device) * 0.02).contiguous()
    shared_w = (torch.randn((H, H), dtype=torch.bfloat16, device=device) * 0.01).contiguous()

    for m in (1, 8):
        runner = PreparedSm103CuteDslMoE(
            num_tokens=m,
            num_experts=E,
            hbm_slots=E,
            hidden_size=H,
            intermediate_size=I,
            top_k=K,
            scaling_factor=2.5,
            quant_format="nvfp4_static",
            kernel_cache=kcache,
            device=device,
            full_hbm_only=True,
            shared_scratch=scratch,
            situ_beta=None,
            situ_linear_beta=None,
        )
        assert runner.supports_fused_bf16_router(router_w)
        x = (torch.randn((m, H), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        logits = (x.float() @ router_w.float().T).contiguous()
        pos = torch.arange(m, dtype=torch.int64, device=device)
        if m == 8:
            pos[-2:] = -1

        out_fused_r = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        out_logits_r = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        out_with_shared = torch.empty((m, H), dtype=torch.bfloat16, device=device)

        runner.forward_layer(x, None, corr_bias, layer, None, out_fused_r, use_dekker=False, positions=pos, router_weight=router_w)
        runner.forward_layer(x, logits, corr_bias, layer, None, out_logits_r, use_dekker=False, positions=pos, router_weight=None)

        def _shared_fn(inp):
            out_s = runner.shared_out
            torch.matmul(inp, shared_w.T, out=out_s)
            if m == 8:
                out_s[-2:].zero_()
            return out_s

        runner.forward_layer(x, None, corr_bias, layer, _shared_fn, out_with_shared, use_dekker=False, positions=pos, router_weight=router_w)
        torch.cuda.synchronize(device)

        live = slice(0, m - 2) if m == 8 else slice(0, m)
        if m == 8:
            assert float(out_fused_r[-2:].abs().max().item()) == 0.0
            assert float(out_with_shared[-2:].abs().max().item()) == 0.0
        cos_router = F.cosine_similarity(out_fused_r[live].float().flatten(), out_logits_r[live].float().flatten(), dim=0).item()
        assert cos_router > 0.999, f"GLM-5.4 fused BF16 router vs FP32 logits cos={cos_router}"

        expected_shared = out_fused_r[live].float() + (x[live] @ shared_w.T).float()
        cos_shared = F.cosine_similarity(out_with_shared[live].float().flatten(), expected_shared.flatten(), dim=0).item()
        assert cos_shared > 0.9999, f"shared overlap mismatch cos={cos_shared}"

        if m == 8:
            out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=device)
            runner.forward_layer(x, None, corr_bias, layer, _shared_fn, out_graph, use_dekker=False, positions=pos, router_weight=router_w)
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_allocated(device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                runner.forward_layer(x, None, corr_bias, layer, _shared_fn, out_graph, use_dekker=False, positions=pos, router_weight=router_w)
            g.replay()
            torch.cuda.synchronize(device)
            alloc_after = torch.cuda.memory_allocated(device)
            g.reset()
            assert alloc_after == alloc_before, f"dynamic alloc during capture: {alloc_after - alloc_before}B"
            gcos = F.cosine_similarity(out_with_shared[live].float().flatten(), out_graph[live].float().flatten(), dim=0).item()
            assert gcos > 0.99999, f"CUDA graph parity cos={gcos}"
            assert float(out_graph[-2:].abs().max().item()) == 0.0
