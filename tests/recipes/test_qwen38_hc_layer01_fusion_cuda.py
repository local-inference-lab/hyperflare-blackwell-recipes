# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM121 CUDA parity and torch.compile tests for HC MXFP8 tile tuning and Layer 0/1 fusions."""

from __future__ import annotations

import os

import pytest
import torch

from b12x.preparation import PreparationSession
from b12x.quantization import mxfp8

from hyperflare_recipes.components.hyperconnection_combine import (
    launch_combine_only_mlp,
    launch_embed_broadcast_down_weff,
    launch_ple_combine_down_no_norm,
    warmup_combine_only_mlp,
    warmup_embed_broadcast_down_weff,
    warmup_ple_combine_down_no_norm,
)
from hyperflare_recipes.components.hyperconnection_gate import (
    PreparedHyperconnectionGate,
    _is_sm121,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or not _is_sm121(torch.device("cuda")),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and SM121 CUDA device",
)


def _reference_grouped_rmsnorm(x: torch.Tensor, gain: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 4-stream grouped RMSNorm returning (normalized_bf16, inv_rms_fp32[M, 4])."""
    rows = x.shape[0]
    hidden = x.shape[1] // 4
    x4 = x.view(rows, 4, hidden).float()
    inv_rms = torch.rsqrt(x4.square().mean(dim=-1) + eps)
    g4 = gain.view(1, 4, hidden).float()
    norm = (x4 * inv_rms.unsqueeze(-1) * g4).to(torch.bfloat16).view(rows, 4 * hidden)
    return norm, inv_rms


def _reference_gate(source: torch.Tensor, weight: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
    rows, _ = source.shape
    hidden = normalized.shape[1] // 4
    logits = (source.float() @ weight.float().t()).to(torch.bfloat16).view(rows, 4, hidden)
    gates = torch.sigmoid(logits.float()).to(torch.bfloat16).float()
    n4 = normalized.view(rows, 4, hidden).float()
    prod = (gates * n4).to(torch.bfloat16).float()
    return (prod.sum(dim=1) * 0.25).to(torch.bfloat16)


def _reference_mxfp8(x_bf16: torch.Tensor):
    return mxfp8.quantize_mxfp8_rows_torch(x_bf16)


def _dequant_from_raw(values_u8: torch.Tensor, scale_rows_u8: torch.Tensor) -> torch.Tensor:
    q = values_u8.squeeze(0) if values_u8.ndim == 3 else values_u8
    sr = scale_rows_u8.squeeze(0) if scale_rows_u8.ndim == 3 else scale_rows_u8
    sr_u8 = sr.view(torch.uint8)
    scale_f32 = torch.pow(2.0, sr_u8.to(torch.float32) - 127.0)
    return (q.to(torch.float32).view(q.shape[0], -1, 32) * scale_f32.unsqueeze(-1)).view_as(q)


@pytest.mark.parametrize("rows", [128, 4096])
@pytest.mark.parametrize("mode", ["mxfp8_only", "bf16_and_mxfp8"])
@pytest.mark.parametrize("emit_scale_rows", [False, True])
def test_hc_gate_from_combined_mxfp8_bh128_parity_and_compile(
    rows: int, mode: str, emit_scale_rows: bool
):
    device = torch.device("cuda")
    torch.manual_seed(101 + rows)
    hidden, rank, streams, eps = 2048, 256, 4, 1e-6

    source = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.2
    weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05
    combined = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    gain = (1.0 + 0.1 * torch.randn((streams * hidden,), dtype=torch.float32, device=device)).contiguous()
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    workspace = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        gate = PreparedHyperconnectionGate(
            source,
            weight,
            combined,
            output,
            workspace,
            session=session,
            name="test_gate",
            allow_triton_gate=True,
            mxfp8_output_mode=mode,
            emit_mxfp8_scale_rows=emit_scale_rows,
        )
        session.prepare(())
        gate.functional(session=session)
        session.freeze()

    if rows >= 4096:
        assert gate._mxfp8_options["BH"] == 128
        assert gate._mxfp8_options["BM"] == 64
    else:
        assert gate._mxfp8_options["BH"] == 64

    norm_ref, inv_rms = _reference_grouped_rmsnorm(combined, gain, eps)
    bf16_ref = _reference_gate(source, weight, norm_ref)
    ref_enc = _reference_mxfp8(bf16_ref)

    @torch.compile(fullgraph=True)
    def run_fn(s, c, ir, g):
        return gate.call_from_combined_mxfp8(s, c, ir, g)

    out_got, (q_got, sr_got, sm_got) = run_fn(source, combined, inv_rms.contiguous(), gain)
    torch.cuda.synchronize(device)

    if mode == "bf16_and_mxfp8":
        torch.testing.assert_close(out_got, bf16_ref, atol=2e-2, rtol=2e-2)
    assert (sr_got is not None) == emit_scale_rows
    sr_ref_u8 = ref_enc.scale_rows.squeeze(0).view(torch.uint8)
    if emit_scale_rows:
        assert (sr_got.squeeze(0).view(torch.uint8).int() - sr_ref_u8.int()).abs().max().item() <= 1
    got_sm_view = mxfp8.dense_scale_view_from_storage(sm_got, rows, hidden).view(torch.uint8)
    ref_sm_view = ref_enc.scale_mma.view(torch.uint8)
    assert got_sm_view.shape == ref_sm_view.shape
    assert (got_sm_view.int() - ref_sm_view.int()).abs().max().item() <= 1
    deq_got = _dequant_from_raw(q_got, sr_got if sr_got is not None else sr_ref_u8)
    deq_ref = _dequant_from_raw(ref_enc.values, sr_ref_u8)
    torch.testing.assert_close(deq_got, deq_ref, atol=5e-2, rtol=5e-2)


def test_enable_bf16_output_preserves_tile_and_rewarms_broadcast_embed():
    device = torch.device("cuda")
    torch.manual_seed(202)
    rows, hidden, rank, streams, eps = 4096, 2048, 256, 4, 1e-6

    source = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.2
    weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05
    embed = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    combined = embed[:, None, :].expand(rows, streams, hidden).reshape(rows, streams * hidden).contiguous()
    gain = (1.0 + 0.1 * torch.randn((streams * hidden,), dtype=torch.float32, device=device)).contiguous()
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    workspace = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        gate = PreparedHyperconnectionGate(
            source,
            weight,
            combined,
            output,
            workspace,
            session=session,
            name="test_gate_enable_bf16",
            allow_triton_gate=True,
            mxfp8_output_mode="mxfp8_only",
            emit_mxfp8_scale_rows=False,
        )
        gate.warmup_broadcast_embed_mxfp8()
        assert gate._mxfp8_options["BM"] == 64
        gate.enable_bf16_output()
        assert gate._mxfp8_options["BM"] == 64
        assert gate._mxfp8_options["WRITE_BF16"] is True
        session.prepare(())
        gate.functional(session=session)
        session.freeze()

    inv_rms = torch.rsqrt(embed.float().square().mean(dim=-1) + eps).contiguous()
    norm_ref, _ = _reference_grouped_rmsnorm(combined, gain, eps)
    bf16_ref = _reference_gate(source, weight, norm_ref)

    out_got, (q_got, sr_got, sm_got) = gate.call_from_embed_mxfp8(source, embed, inv_rms, gain)
    torch.cuda.synchronize(device)
    assert sr_got is None
    assert out_got.shape == (rows, hidden)
    torch.testing.assert_close(out_got, bf16_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("hidden,rank,down_rows", [(2048, 256, 260), (2048, 256, 272), (2560, 320, 324), (2560, 320, 336)])
@pytest.mark.parametrize("rows", [512, 4096])
def test_layer0_embed_broadcast_down_weff_and_gate_parity_and_compile(rows: int, hidden: int, rank: int, down_rows: int):
    device = torch.device("cuda")
    torch.manual_seed(303 + rows + down_rows)
    streams, eps = 4, 1e-6
    active_rows = rank + 4

    embed = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    gain = (1.0 + 0.1 * torch.randn((streams * hidden,), dtype=torch.float32, device=device)).contiguous()
    down_weight = torch.randn((down_rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.02
    gate_weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05

    w_eff = (
        down_weight[:active_rows].float().view(active_rows, streams, hidden) * gain.view(1, streams, hidden)
    ).sum(dim=1).to(torch.bfloat16).contiguous()

    spec = warmup_embed_broadcast_down_weff(rows, hidden, w_eff, eps=eps, device=device)

    src_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    comb_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    out_d = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    ws_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        gate = PreparedHyperconnectionGate(
            src_d,
            gate_weight,
            comb_d,
            out_d,
            ws_d,
            session=session,
            name=f"layer0_gate_h{hidden}_r{rank}",
            allow_triton_gate=True,
            mxfp8_output_mode="bf16_and_mxfp8",
            emit_mxfp8_scale_rows=True,
        )
        gate.warmup_broadcast_embed_mxfp8()
        session.prepare(())
        gate.functional(session=session)
        session.freeze()

    @torch.compile(fullgraph=True)
    def fused_layer0(emb, weff, g):
        res, ir, bn, inj = launch_embed_broadcast_down_weff(emb, weff, spec=spec)
        mixed, encoded = gate.call_from_embed_mxfp8(bn, emb, ir, g)
        return res, mixed, encoded[0], encoded[1], encoded[2], inj

    res_got, mixed_got, q_got, sr_got, sm_got, inj_got = fused_layer0(embed, w_eff, gain)
    torch.cuda.synchronize(device)

    # Canonical reference: 4-stream broadcast -> grouped RMSNorm -> down -> scaled_silu -> gate
    res_ref = embed[:, None, :].expand(rows, streams, hidden).reshape(rows, streams * hidden).contiguous()
    norm_ref, _ = _reference_grouped_rmsnorm(res_ref, gain, eps)
    proj_ref = (norm_ref.float() @ down_weight[:active_rows].float().t()).to(torch.bfloat16)
    s0 = (proj_ref[:, :rank].float() * 0.25).to(torch.bfloat16).float()
    bn_ref = (s0 * torch.sigmoid(s0)).to(torch.bfloat16)
    inj_ref = proj_ref[:, rank:active_rows]
    mixed_ref = _reference_gate(bn_ref, gate_weight, norm_ref)

    assert torch.equal(res_got, res_ref)
    torch.testing.assert_close(inj_got, inj_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(mixed_got, mixed_ref, atol=3e-2, rtol=3e-2)
    deq_got = _dequant_from_raw(q_got, sr_got)
    torch.testing.assert_close(deq_got, mixed_ref.float(), atol=8e-2, rtol=8e-2)


@pytest.mark.parametrize("rows", [512, 4096])
@pytest.mark.parametrize("strided_slices", [False, True])
def test_combine_only_mlp_parity_and_compile(rows: int, strided_slices: bool):
    device = torch.device("cuda")
    torch.manual_seed(404 + rows)
    hidden, streams = 2048, 4

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    routed = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.3
    shared_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.3
    if strided_slices:
        inj_parent = torch.randn((rows, 260), dtype=torch.bfloat16, device=device)
        inj = inj_parent[:, 256:260]
        sg_parent = torch.randn((rows, 8), dtype=torch.bfloat16, device=device)
        shared_gate = sg_parent[:, 3:4]
    else:
        inj = torch.randn((rows, 4), dtype=torch.bfloat16, device=device)
        shared_gate = torch.randn((rows, 1), dtype=torch.bfloat16, device=device)

    spec = warmup_combine_only_mlp(rows, hidden, device=device)

    @torch.compile(fullgraph=True)
    def fused_fn(st, r, sp, sg, ij):
        return launch_combine_only_mlp(st, r, sp, sg, ij, spec=spec)

    got = fused_fn(state, routed, shared_proj, shared_gate, inj)
    torch.cuda.synchronize(device)

    sg_val = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
    block = (routed.float() + (shared_proj.float() * sg_val).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    scale = 2.0 * torch.sigmoid(inj.float() * 0.25)
    ref = (
        state.view(rows, streams, hidden).float() + scale.unsqueeze(-1) * block.unsqueeze(1)
    ).to(torch.bfloat16).view(rows, streams * hidden)

    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("hidden,rank,down_rows", [(2048, 256, 260), (2048, 256, 272), (2560, 320, 324), (2560, 320, 336)])
@pytest.mark.parametrize("rows", [512, 4096])
def test_layer1_ple_combine_down_no_norm_and_gate_parity_and_compile(rows: int, hidden: int, rank: int, down_rows: int):
    device = torch.device("cuda")
    torch.manual_seed(505 + rows + down_rows)
    streams, eps = 4, 1e-6
    active_rows = rank + 4

    residual = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.4
    convolved = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    value = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.3
    sig_gate = torch.sigmoid(torch.randn((rows, streams), dtype=torch.float32, device=device)).to(torch.bfloat16)
    # Include inactive rows marked with sentinel -1.0 (matches _ple_gate_norm_512 contract).
    sig_gate[-32:, :] = -1.0
    gain = (1.0 + 0.1 * torch.randn((streams * hidden,), dtype=torch.float32, device=device)).contiguous()
    down_weight = torch.randn((down_rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.02
    gate_weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05

    spec = warmup_ple_combine_down_no_norm(rows, hidden, gain, down_weight, eps=eps, device=device, lowrank=rank)
    assert len(spec) == 6
    assert spec[1]["BM"] == (16 if rank > 256 else 32)
    assert spec[5] == 3

    src_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    comb_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    out_d = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    ws_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        gate = PreparedHyperconnectionGate(
            src_d,
            gate_weight,
            comb_d,
            out_d,
            ws_d,
            session=session,
            name=f"layer1_gate_h{hidden}_r{rank}",
            allow_triton_gate=True,
            mxfp8_output_mode="bf16_and_mxfp8",
            emit_mxfp8_scale_rows=True,
        )
        session.prepare(())
        gate.functional(session=session)
        session.freeze()

    @torch.compile(fullgraph=True)
    def fused_layer1(res, cnv, val, sg, gn, dw):
        out, ir, bn, inj = launch_ple_combine_down_no_norm(res, cnv, val, sg, gn, dw, spec=spec)
        mixed, encoded = gate.call_from_combined_mxfp8(bn, out, ir, gn)
        return out, mixed, encoded[0], encoded[1], encoded[2], inj

    out_got, mixed_got, q_got, sr_got, sm_got, inj_got = fused_layer1(
        residual, convolved, value, sig_gate, gain, down_weight
    )
    torch.cuda.synchronize(device)

    # Canonical reference: PLE residual add -> grouped RMSNorm -> down -> scaled_silu -> gate
    live = (sig_gate.float() != -1.0).unsqueeze(-1)
    gv = torch.where(
        live,
        (sig_gate.float().unsqueeze(-1) * value.float().unsqueeze(1)).to(torch.bfloat16).float(),
        torch.zeros(1, device=device),
    )
    pv = (gv + convolved.view(rows, streams, hidden).float()).to(torch.bfloat16).float()
    out_ref = (residual.view(rows, streams, hidden).float() + pv).to(torch.bfloat16).view(rows, streams * hidden)
    norm_ref, _ = _reference_grouped_rmsnorm(out_ref, gain, eps)
    proj_ref = (norm_ref.float() @ down_weight[:active_rows].float().t()).to(torch.bfloat16)
    s0 = (proj_ref[:, :rank].float() * 0.25).to(torch.bfloat16).float()
    bn_ref = (s0 * torch.sigmoid(s0)).to(torch.bfloat16)
    inj_ref = proj_ref[:, rank:active_rows]
    mixed_ref = _reference_gate(bn_ref, gate_weight, norm_ref)

    assert torch.equal(out_got, out_ref)
    torch.testing.assert_close(inj_got, inj_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(mixed_got, mixed_ref, atol=3e-2, rtol=3e-2)
    deq_got = _dequant_from_raw(q_got, sr_got)
    torch.testing.assert_close(deq_got, mixed_ref.float(), atol=8e-2, rtol=8e-2)


def test_layer1_ple_combine_down_no_norm_r320_smem_and_cudagraph():
    """R=320 H=2560 M=4096 stays within SM121's 99 KiB SMEM limit and matches reference under CUDAGraph replay."""
    from hyperflare_recipes.components import hyperconnection_combine as combine_mod

    device = torch.device("cuda")
    torch.manual_seed(555)
    rows, hidden, rank, down_rows, streams, eps = 4096, 2560, 320, 336, 4, 1e-6
    active_rows = rank + 4

    hw_smem = combine_mod._device_max_shared_memory_optin(device)
    assert hw_smem is not None and hw_smem > 0

    residual = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.4
    convolved = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.2
    value = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.3
    sig_gate = torch.sigmoid(torch.randn((rows, streams), dtype=torch.float32, device=device)).to(torch.bfloat16)
    sig_gate[-32:, :] = -1.0
    gain = (1.0 + 0.1 * torch.randn((streams * hidden,), dtype=torch.float32, device=device)).contiguous()
    down_weight = torch.randn((down_rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.02

    spec = warmup_ple_combine_down_no_norm(rows, hidden, gain, down_weight, eps=eps, device=device, lowrank=rank)
    assert spec[1]["BM"] == 16
    assert spec[5] == 3
    from ignition.preparation.triton import warmup_triton

    ple_kernel, ple_cfg = combine_mod._PLE_COMBINE_DOWN_KERNELS[spec[5]]
    compiled = warmup_triton(
        ple_kernel.fn,
        (
            residual,
            convolved,
            value,
            sig_gate,
            gain,
            down_weight,
            torch.empty_like(residual),
            torch.empty((rows, streams), dtype=torch.float32, device=device),
            torch.empty((rows, streams, active_rows), dtype=torch.float32, device=device),
            rows,
        ),
        spec[0],
        num_warps=ple_cfg.num_warps,
        num_stages=ple_cfg.num_stages,
        **spec[1],
    )
    assert int(compiled.metadata.shared) <= hw_smem

    @torch.compile(fullgraph=True)
    def run_ple_down(res, cnv, val, sg, gn, dw):
        return launch_ple_combine_down_no_norm(res, cnv, val, sg, gn, dw, spec=spec)

    out_buf = torch.empty_like(residual)
    ir_buf = torch.empty((rows, streams), dtype=torch.float32, device=device)
    bn_buf = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    inj_buf = torch.empty((rows, streams), dtype=torch.bfloat16, device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def step():
        o, ir, bn, inj = run_ple_down(residual, convolved, value, sig_gate, gain, down_weight)
        out_buf.copy_(o)
        ir_buf.copy_(ir)
        bn_buf.copy_(bn)
        inj_buf.copy_(inj)

    with torch.cuda.stream(stream):
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    stream.synchronize()

    out_buf.fill_(float("nan"))
    ir_buf.fill_(float("nan"))
    bn_buf.fill_(float("nan"))
    inj_buf.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()

    live = (sig_gate.float() != -1.0).unsqueeze(-1)
    gv = torch.where(
        live,
        (sig_gate.float().unsqueeze(-1) * value.float().unsqueeze(1)).to(torch.bfloat16).float(),
        torch.zeros(1, device=device),
    )
    pv = (gv + convolved.view(rows, streams, hidden).float()).to(torch.bfloat16).float()
    out_ref = (residual.view(rows, streams, hidden).float() + pv).to(torch.bfloat16).view(rows, streams * hidden)
    norm_ref, ir_ref = _reference_grouped_rmsnorm(out_ref, gain, eps)
    proj_ref = (norm_ref.float() @ down_weight[:active_rows].float().t()).to(torch.bfloat16)
    s0 = (proj_ref[:, :rank].float() * 0.25).to(torch.bfloat16).float()
    bn_ref = (s0 * torch.sigmoid(s0)).to(torch.bfloat16)
    inj_ref = proj_ref[:, rank:active_rows]

    assert torch.equal(out_buf, out_ref)
    torch.testing.assert_close(ir_buf, ir_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(bn_buf, bn_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(inj_buf, inj_ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("emit_bf16", [False, True])
def test_sm121_hc_gate_emit_mxfp8_packed_parity_and_graph_replay(hidden: int, rank: int, emit_bf16: bool):
    """SM121 emit_mxfp8 packed HC gate matches reference MXFP8 values/scales under CUDAGraph replay."""
    device = torch.device("cuda")
    torch.manual_seed(606 + hidden + int(emit_bf16))
    rows, streams = 512, 4
    pack_bf16_cols = (hidden + hidden // 32 + 1) // 2 + 16

    source = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.2
    weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05
    normalized = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    workspace = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        gate = PreparedHyperconnectionGate(
            source,
            weight,
            normalized,
            output,
            workspace,
            session=session,
            name=f"sm121_packed_h{hidden}_r{rank}",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=pack_bf16_cols,
            emit_bf16_with_mxfp8=emit_bf16,
        )
        assert gate.implementation == "triton_bptr_4acc_mxfp8_packed"
        assert gate._evict_mxfp8_norm is True
        session.prepare(())
        gate.functional(session=session)
        session.freeze()

    @torch.compile(fullgraph=True)
    def run_packed(s, n):
        return gate.call_mxfp8_packed(s, n, pack_bf16_cols=pack_bf16_cols)

    # Warm up and capture into CUDAGraph.
    packed_out = torch.empty((rows, pack_bf16_cols), dtype=torch.bfloat16, device=device)
    bf16_out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def step():
        bf16_got, pack_got = run_packed(source, normalized)
        if emit_bf16:
            assert bf16_got is not None
            bf16_out.copy_(bf16_got)
        else:
            assert bf16_got is None
        packed_out.copy_(pack_got)

    with torch.cuda.stream(stream):
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    stream.synchronize()
    packed_out.fill_(float("nan"))
    bf16_out.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()

    bf16_ref = _reference_gate(source, weight, normalized)
    ref_enc = _reference_mxfp8(bf16_ref)
    packed_u8 = packed_out.view(torch.uint8)
    q_got = packed_u8[:, :hidden].view(torch.float8_e4m3fn)
    sr_got = packed_u8[:, hidden : hidden + hidden // 32]
    if not emit_bf16:
        tail_got = packed_u8[:, hidden + hidden // 32 :]
        assert torch.all(tail_got == 0)

    if emit_bf16:
        assert torch.isfinite(bf16_out).all()
        torch.testing.assert_close(bf16_out, bf16_ref, atol=2e-2, rtol=2e-2)
    sr_ref_u8 = ref_enc.scale_rows.squeeze(0).view(torch.uint8)
    assert (sr_got.int() - sr_ref_u8.int()).abs().max().item() <= 1
    deq_got = _dequant_from_raw(q_got, sr_got)
    deq_ref = _dequant_from_raw(ref_enc.values, sr_ref_u8)
    torch.testing.assert_close(deq_got, deq_ref, atol=5e-2, rtol=5e-2)


def test_layer1_ple_combine_down_no_norm_r320_sass_zero_spills():
    """R=320 H=2560 BM=16 cubin compiles with zero stack/spill traffic on GPU."""
    import os
    import re
    import shutil
    import subprocess
    import tempfile
    from ignition.preparation.triton import warmup_triton
    from hyperflare_recipes.components import hyperconnection_combine as combine_mod

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SASS check requires Triton JIT compiler")
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(cuobjdump):
        pytest.skip("cuobjdump not available")

    device = torch.device("cuda", torch.cuda.current_device())
    rows, hidden, rank, down_rows, streams, eps = 2048, 2560, 320, 336, 4, 1e-6
    active_rows = rank + 4
    gain = torch.ones((streams * hidden,), dtype=torch.float32, device=device)
    down_weight = torch.zeros((down_rows, streams * hidden), dtype=torch.bfloat16, device=device)
    spec = warmup_ple_combine_down_no_norm(rows, hidden, gain, down_weight, eps=eps, device=device, lowrank=rank)
    assert spec[1]["BM"] == 16
    assert spec[5] == 3
    ple_kernel, ple_cfg = combine_mod._PLE_COMBINE_DOWN_KERNELS[spec[5]]
    compiled = warmup_triton(
        ple_kernel.fn,
        (
            torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device),
            torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device),
            torch.empty((rows, hidden), dtype=torch.bfloat16, device=device),
            torch.empty((rows, streams), dtype=torch.bfloat16, device=device),
            gain,
            down_weight,
            torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device),
            torch.empty((rows, streams), dtype=torch.float32, device=device),
            torch.empty((rows, streams, active_rows), dtype=torch.float32, device=device),
            rows,
        ),
        spec[0],
        num_warps=ple_cfg.num_warps,
        num_stages=ple_cfg.num_stages,
        **spec[1],
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(compiled.asm["cubin"])
        f.flush()
        ru = subprocess.run(
            [cuobjdump, "--dump-resource-usage", f.name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        sass = subprocess.run(
            [cuobjdump, "--dump-sass", f.name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    m_stk = re.search(r"STACK:(\d+)", ru)
    assert m_stk is not None and int(m_stk.group(1)) == 0, ru
    ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
    assert len(ops) > 0, sass
    assert sum(1 for o in ops if o.startswith("LDL")) == 0
    assert sum(1 for o in ops if o.startswith("STL")) == 0
