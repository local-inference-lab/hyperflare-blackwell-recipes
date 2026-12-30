# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CPU validation tests for no-norm HC combine-down and SM121 from-combined MXFP8 gate."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.quantization import mxfp8

from hyperflare_recipes.components.hyperconnection_combine import (
    launch_tiled_combine_down,
    launch_tiled_combine_down_no_norm,
    warmup_tiled_combine_down,
    warmup_tiled_combine_down_no_norm,
)
from hyperflare_recipes.components.hyperconnection_gate import (
    PreparedHyperconnectionGate,
)


def _require_sm121(rank: int):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 1):
        pytest.skip("from-combined no-norm HC path is scoped to SM121")
    if rank not in (256, 320):
        pytest.skip("SM121 Triton hyperconnection gate is scoped to rank in (256, 320)")
    return device


@pytest.mark.parametrize(
    "hidden,rank,rows",
    [
        (2048, 256, 256),
        (2048, 256, 1024),
        (2048, 256, 4096),
        (2048, 256, 8192),
        (2560, 320, 4096),
        (2560, 320, 8192),
    ],
)
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_no_norm_combine_down_and_from_combined_gate_match_reference(
    hidden: int, rank: int, rows: int, fuse_mlp: bool
):
    device = _require_sm121(rank)
    torch.manual_seed(42 + hidden + rows + int(fuse_mlp))
    streams = 4
    eps = 1e-6

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.25
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0
    down_w = torch.randn((rank + 4, streams * hidden), dtype=torch.bfloat16, device=device) * 0.05
    gate_w = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05

    if fuse_mlp:
        shared_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        # Strided shared_gate (as produced by slicing packed router_and_gate)
        packed_buf = torch.randn((rows, 272), dtype=torch.bfloat16, device=device) * 0.5
        shared_gate = packed_buf[:, 256:257]
    else:
        shared_proj = None
        shared_gate = None

    comb_d = torch.empty_like(state)
    norm_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    out_d = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    ws_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    ref_spec = warmup_tiled_combine_down(
        state, block, inj, gain, down_w, comb_d, norm_d, bot_d,
        eps=eps, has_next_injection=True, fuse_mlp=fuse_mlp,
    )
    nn_spec = warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb_d, bot_d,
        eps=eps, has_next_injection=True, fuse_mlp=fuse_mlp,
    )
    assert len(nn_spec) == 6 and not callable(nn_spec[0])
    from b12x.preparation import get_active_sm_count

    min_pc_sms = 4 if rank == 320 else 3
    if rows < 1024 or get_active_sm_count(device) < min_pc_sms:
        assert "PROD_NUM" not in nn_spec[1]
        assert nn_spec[3]["BM"] == 8
    elif "PROD_NUM" in nn_spec[1]:
        assert nn_spec[1].get("launch_cooperative_grid") is True
        assert nn_spec[3]["BM"] == 1
    else:
        # Clean occupancy-based fallback to lockstep kernel when resident CTAs < grid.
        assert nn_spec[3]["BM"] == 8

    ref_comb, ref_norm, ref_bot, ref_inj = launch_tiled_combine_down(
        state, block, inj, gain, down_w, spec=ref_spec,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    nn_comb, nn_inv_rms, nn_bot, nn_inj = launch_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, spec=nn_spec,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )

    # Independent PyTorch reference (avoiding circular comparison against only the sibling Triton wrapper).
    if fuse_mlp:
        sg = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        blk_eff = (block.float() + (shared_proj.float() * sg).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    else:
        blk_eff = block.float()
    inj_s = 2.0 * torch.sigmoid(inj.float() * (1.0 / streams))
    pt_comb = (
        state.float().view(rows, streams, hidden) + inj_s[:, :, None] * blk_eff[:, None, :]
    ).to(torch.bfloat16)
    pt_inv_rms = torch.rsqrt(pt_comb.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    pt_norm = (pt_comb.float() * pt_inv_rms * gain.view(1, streams, hidden)).to(torch.bfloat16).view(rows, streams * hidden)
    pt_down = (pt_norm.float() @ down_w.float().t()).to(torch.bfloat16)
    pt_scaled = (pt_down[:, :rank].float() * (1.0 / streams)).to(torch.bfloat16).float()
    pt_bot = (pt_scaled * torch.sigmoid(pt_scaled)).to(torch.bfloat16)
    pt_inj = pt_down[:, rank:].contiguous()
    torch.testing.assert_close(nn_comb, pt_comb.view_as(nn_comb), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(nn_bot, pt_bot, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(nn_inj, pt_inj, atol=2e-2, rtol=2e-2)

    torch.testing.assert_close(nn_comb, ref_comb, atol=0.0, rtol=0.0)
    reconstructed_norm = (
        nn_comb.float().view(rows, streams, hidden)
        * nn_inv_rms[:, :, None]
        * gain.view(1, streams, hidden)
    ).to(torch.bfloat16).view_as(ref_norm)
    torch.testing.assert_close(reconstructed_norm, ref_norm, atol=0.0, rtol=0.0)
    torch.testing.assert_close(nn_bot, ref_bot, atol=0.0, rtol=0.0)
    torch.testing.assert_close(nn_inj, ref_inj, atol=0.0, rtol=0.0)

    from b12x.gemm import blockscaled
    from hyperflare_recipes.components.linear import QuantizedProjection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    proj_out_features = 256
    proj_w = blockscaled.pack_weight(
        (torch.randn((proj_out_features, hidden), device=device) * 0.5).to(torch.float8_e4m3fn),
        torch.full((proj_out_features, hidden // 32), 127, dtype=torch.uint8, device=device),
        recipe="mxfp8",
    )
    proj_out_d = torch.empty((rows, proj_out_features), dtype=torch.bfloat16, device=device)
    enc_shapes = mxfp8.dense_rows_storage_shapes(rows, hidden)
    encoded_tpl = mxfp8.dense_rows_from_bases(
        torch.empty(enc_shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.empty(enc_shapes[1], dtype=torch.uint8, device=device),
        torch.empty(enc_shapes[2], dtype=torch.uint8, device=device),
    )

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-no-norm-mxfp8-{rows}-{int(fuse_mlp)}",
        workload_schema="hc-no-norm-mxfp8",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        gate = PreparedHyperconnectionGate(
            bot_d, gate_w, norm_d, out_d, ws_d,
            session=session, name="hc_gate",
            allow_triton_gate=True, mxfp8_output_mode="mxfp8_only",
        )
        gate_no_sr = PreparedHyperconnectionGate(
            bot_d, gate_w, norm_d, out_d, ws_d,
            session=session, name="hc_gate_no_sr",
            allow_triton_gate=True, mxfp8_output_mode="mxfp8_only",
            emit_mxfp8_scale_rows=False,
        )
        preenc_proj = QuantizedProjection(
            out_d, proj_w, proj_out_d,
            session=session, name="preenc_proj",
            workspace=arena, activation_mode="quantized",
            encoded=encoded_tpl,
        )
        ref_proj = QuantizedProjection(
            out_d, proj_w, proj_out_d,
            session=session, name="ref_proj",
            workspace=arena, activation_mode="quantized",
        )
        assert gate.supports_from_combined and gate.outputs_mxfp8
        assert gate_no_sr.supports_from_combined and gate_no_sr.outputs_mxfp8
        gate.functional(session=session)
        gate_no_sr.functional(session=session)
        preenc_proj.functional(session=session)
        ref_proj.functional(session=session)
        session.tune(show_progress=False)

        # Pass the actual computed nn_bot (not ref_bot) through the composed gate path.
        ref_mixed = gate(ref_bot, ref_norm)
        fc_mixed = gate.call_from_combined(nn_bot, nn_comb, nn_inv_rms, gain)
        torch.testing.assert_close(fc_mixed, ref_mixed, atol=2e-2, rtol=2e-2)

        # mxfp8_only mode -> enable_bf16_output -> bf16_and_mxfp8 mode (with and without scale_rows).
        _, enc_only = gate.call_from_combined_mxfp8(nn_bot, nn_comb, nn_inv_rms, gain)
        _, enc_no_sr = gate_no_sr.call_from_combined_mxfp8(nn_bot, nn_comb, nn_inv_rms, gain)
        gate.enable_bf16_output()
        gate_no_sr.enable_bf16_output()
        mx_bf16, enc_both = gate.call_from_combined_mxfp8(nn_bot, nn_comb, nn_inv_rms, gain)
        mx_no_sr_bf16, enc_no_sr_both = gate_no_sr.call_from_combined_mxfp8(nn_bot, nn_comb, nn_inv_rms, gain)

        assert enc_no_sr[1] is None
        assert enc_no_sr_both[1] is None
        torch.testing.assert_close(mx_bf16, fc_mixed, atol=0.0, rtol=0.0)
        torch.testing.assert_close(mx_no_sr_bf16, fc_mixed, atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[0].view(torch.uint8), enc_only[0].view(torch.uint8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[1], enc_only[1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[2], enc_only[2], atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_no_sr[0].view(torch.uint8), enc_both[0].view(torch.uint8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_no_sr[2], enc_both[2], atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_no_sr_both[0].view(torch.uint8), enc_both[0].view(torch.uint8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_no_sr_both[2], enc_both[2], atol=0.0, rtol=0.0)

        # Feed scale_rows=None encoded tuple into a real preencoded QuantizedProjection.
        y_no_sr = preenc_proj(mx_no_sr_bf16, encoded_bases=enc_no_sr)
        y_both = preenc_proj(mx_bf16, encoded_bases=enc_both)
        y_ref = ref_proj(mx_bf16)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(y_no_sr, y_both, atol=0.0, rtol=0.0)
        torch.testing.assert_close(y_no_sr, y_ref, atol=1e-2, rtol=1e-2)

        # Compare fused MXFP8 quantization (values, scale_rows, scale_mma) against b12x reference.
        ref_mx = mxfp8.quantize_mxfp8_rows_torch(mx_bf16)
        torch.testing.assert_close(
            enc_both[0].view(torch.uint8), ref_mx.values.view(torch.uint8), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            enc_both[1], ref_mx.scale_rows.view(torch.uint8), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            enc_both[2].permute(3, 4, 1, 5, 2, 0), ref_mx.scale_mma.view(torch.uint8), atol=0.0, rtol=0.0
        )


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
def test_no_norm_combine_down_preserves_cancellation_boundaries(hidden: int, rank: int):
    device = _require_sm121(rank)
    rows, streams, eps = 1024, 4, 1e-6

    comb_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    norm_d = torch.empty_like(comb_d)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    block = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    inj = torch.zeros((rows, streams), dtype=torch.bfloat16, device=device)

    # Case 1: BF16 normalization boundary cancellation (residual=1.5, alternating gain 1+7/2048 & 1,
    # alternating +1/-1 injection weights in stream 0 -> reference logit is 0).
    state1 = torch.full((rows, streams * hidden), 1.5, dtype=torch.bfloat16, device=device)
    gain1 = torch.ones((streams * hidden,), dtype=torch.float32, device=device)
    gain1[0:hidden:2] = 1.0 + 7.0 / 2048.0
    down_w1 = torch.zeros((rank + 4, streams * hidden), dtype=torch.bfloat16, device=device)
    down_w1[rank, 0:hidden:2] = 1.0
    down_w1[rank, 1:hidden:2] = -1.0

    ref_spec = warmup_tiled_combine_down(
        state1, block, inj, gain1, down_w1, comb_d, norm_d, bot_d, eps=eps, has_next_injection=True
    )
    nn_spec = warmup_tiled_combine_down_no_norm(
        state1, block, inj, gain1, down_w1, comb_d, bot_d, eps=eps, has_next_injection=True
    )
    from b12x.preparation import get_active_sm_count

    min_pc_sms = 4 if rank == 320 else 3
    if get_active_sm_count(device) < min_pc_sms:
        assert "PROD_NUM" not in nn_spec[1]
        assert nn_spec[3]["BM"] == 8
    elif "PROD_NUM" in nn_spec[1]:
        assert nn_spec[1].get("launch_cooperative_grid") is True
        assert nn_spec[3]["BM"] == 1
    else:
        assert nn_spec[3]["BM"] == 8
    _, _, ref_bot1, ref_inj1 = launch_tiled_combine_down(state1, block, inj, gain1, down_w1, spec=ref_spec)
    _, _, nn_bot1, nn_inj1 = launch_tiled_combine_down_no_norm(state1, block, inj, gain1, down_w1, spec=nn_spec)
    torch.testing.assert_close(nn_bot1, ref_bot1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(nn_inj1, ref_inj1, atol=0.0, rtol=0.0)
    assert torch.all(nn_inj1[:, 0] == 0.0)

    # Case 2: Cross-stream FP32 partial cancellation (257 unit weights in stream 0 and 256 -1 weights
    # in stream 1 -> reference logit is 1, whereas BF16 partials would round 257 -> 256 and cancel to 0).
    state2 = torch.ones((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    gain2 = torch.ones((streams * hidden,), dtype=torch.float32, device=device)
    down_w2 = torch.zeros((rank + 4, streams * hidden), dtype=torch.bfloat16, device=device)
    down_w2[rank, :257] = 1.0
    down_w2[rank, hidden : hidden + 256] = -1.0

    _, _, ref_bot2, ref_inj2 = launch_tiled_combine_down(state2, block, inj, gain2, down_w2, spec=ref_spec)
    _, _, nn_bot2, nn_inj2 = launch_tiled_combine_down_no_norm(state2, block, inj, gain2, down_w2, spec=nn_spec)
    torch.testing.assert_close(nn_bot2, ref_bot2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(nn_inj2, ref_inj2, atol=0.0, rtol=0.0)
    assert torch.all(nn_inj2[:, 0] == 1.0)


def test_no_norm_launch_and_gate_from_combined_validate_operands():
    tokens, hidden, rank = 128, 512, 256
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    down_w = torch.zeros((rank + 4, 4 * hidden), dtype=torch.bfloat16)
    valid_spec = (
        (1, 1, 1),
        {"H": hidden, "S": 4, "DOWN_ROWS": rank + 4, "FUSE_MLP": False},
        (1, 1, 1),
        {"R": rank},
        rank + 4,
        tokens,
    )
    with pytest.raises(ValueError, match="contiguous BF16"):
        launch_tiled_combine_down_no_norm(state[: tokens - 1], block, inj, gain, down_w, spec=valid_spec)

    gate = PreparedHyperconnectionGate.__new__(PreparedHyperconnectionGate)
    # Uninitialized gate fixture (matching test_qwen4_fused_triton_prefill's __new__ stub) must not raise.
    assert gate.supports_from_combined is False
    assert gate.outputs_mxfp8 is False
    gate.implementation = "triton_bptr_4acc"
    gate._fc_grid = (1, 1, 1)
    gate._fc_options = {}
    gate._mxfp8_mode = "mxfp8_only"
    gate._mxfp8_options = {"WRITE_BF16": False, "WRITE_SCALE_ROWS": False}
    gate._mxfp8_layout = ()
    gate.rows, gate.rank, gate.hidden, gate.streams = tokens, rank, hidden, 4
    src = torch.zeros((tokens, rank), dtype=torch.bfloat16)
    inv_rms = torch.ones((tokens, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="source"):
        gate.call_from_combined(src[: tokens - 1], state, inv_rms, gain)
    with pytest.raises(ValueError, match="inv_rms"):
        gate.call_from_combined_mxfp8(src, state, inv_rms.to(torch.bfloat16), gain)


def test_decoder_can_stage_excludes_mxfp8_hc_and_sm120_skips_from_combined(monkeypatch):
    from hyperflare_recipes.recipes.qwen38.staged import _decoder_can_stage

    def _make_decoder(outputs_mxfp8: bool):
        layer = (
            SimpleNamespace(gate=SimpleNamespace(outputs_mxfp8=False)),
            object(),
            SimpleNamespace(gate=SimpleNamespace(outputs_mxfp8=outputs_mxfp8)),
            object(),
        )
        return SimpleNamespace(
            _functional_requested=True,
            row_shard_dma=False,
            pipelined_prefill=False,
            layer_outputs=None,
            context_capture=None,
            state=SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object()),
            weights=SimpleNamespace(steering=None),
            layers=[layer] * 4,
        )

    assert _decoder_can_stage(_make_decoder(False)) is True
    assert _decoder_can_stage(_make_decoder(True)) is False

    # Verify SM120 stays on its qualified non-from-combined gate dispatch while SM121 enables it.
    from hyperflare_recipes.components import hyperconnection_gate as hc_gate

    warmed: list[object] = []
    monkeypatch.setattr(hc_gate, "warmup_triton", lambda fn, *a, **kw: warmed.append(fn))

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)

        def is_contiguous(self):
            return True

    source = _FakeCudaTensor((4224, 256))
    weight = _FakeCudaTensor((4 * 512, 256))
    norm = _FakeCudaTensor((4224, 4 * 512))
    out = _FakeCudaTensor((4224, 512))
    ws = _FakeCudaTensor((4224, 4 * 512))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    gate_sm120 = PreparedHyperconnectionGate(
        source, weight, norm, out, ws, session=None, name="g120", allow_triton_gate=True
    )
    assert gate_sm120.supports_from_combined is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: _FakeCudaTensor(a[0], dtype=kw.get("dtype", torch.float32)))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeCudaTensor(a[0], dtype=kw.get("dtype", torch.float32)))
    gate_sm121 = PreparedHyperconnectionGate(
        source, weight, norm, out, ws, session=None, name="g121", allow_triton_gate=True
    )
    assert gate_sm121.supports_from_combined is True
    assert gate_sm121._fc_options["WRITE_MXFP8"] is False
    assert gate_sm121._fc_options["WRITE_BF16"] is True

    # Small SM121 buckets (< 4096) without MXFP8 skip unused from-combined warmup.
    gate_sm121_small = PreparedHyperconnectionGate(
        _FakeCudaTensor((128, 256)), weight, _FakeCudaTensor((128, 4 * 512)),
        _FakeCudaTensor((128, 512)), _FakeCudaTensor((128, 4 * 512)),
        session=None, name="g121_small", allow_triton_gate=True,
    )
    assert gate_sm121_small.supports_from_combined is False

    # hidden % 128 != 0 must not enable mxfp8_output_mode (avoids unwritten K-padding in scale_mma).
    out_192 = _FakeCudaTensor((4224, 192))
    w_192 = _FakeCudaTensor((4 * 192, 256))
    norm_192 = _FakeCudaTensor((4224, 4 * 192))
    ws_192 = _FakeCudaTensor((4224, 4 * 192))
    gate_unaligned_h = PreparedHyperconnectionGate(
        source, w_192, norm_192, out_192, ws_192,
        session=None, name="g121_192", allow_triton_gate=True, mxfp8_output_mode="mxfp8_only",
    )
    assert gate_unaligned_h.supports_from_combined is True
    assert gate_unaligned_h.outputs_mxfp8 is False

    # emit_mxfp8_scale_rows=False disables WRITE_SCALE_ROWS and avoids full scale_rows allocation.
    import b12x.quantization.mxfp8 as b12x_mxfp8

    monkeypatch.setattr(
        b12x_mxfp8,
        "dense_rows_storage_shapes",
        lambda r, h: ((r, h), (r, h // 32), (r // 128, h // 128, 32, 4, 4)),
    )
    gate_no_sr = PreparedHyperconnectionGate(
        source, weight, norm, out, ws,
        session=None, name="g121_nosr", allow_triton_gate=True,
        mxfp8_output_mode="mxfp8_only", emit_mxfp8_scale_rows=False,
    )
    assert gate_no_sr.outputs_mxfp8 is True
    assert gate_no_sr._mxfp8_options["WRITE_MXFP8"] is True
    assert gate_no_sr._mxfp8_options["WRITE_BF16"] is False
    assert gate_no_sr._mxfp8_options["WRITE_SCALE_ROWS"] is False
    gate_no_sr.enable_bf16_output()
    assert gate_no_sr._mxfp8_mode == "bf16_and_mxfp8"
    assert gate_no_sr._mxfp8_options["WRITE_BF16"] is True


def test_prepared_hc_and_moe_mxfp8_runtime_wiring(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod
    from hyperflare_recipes.recipes.qwen38 import moe as moe_mod

    # 1. PreparedHyperconnection.combine_mix_mxfp8_runtime & combine_mix_mlp_mxfp8_runtime wiring.
    seen_calls = []

    def fake_launch_no_norm(state, block, inj, gain, down_w, *, spec, shared_projected=None, shared_gate=None):
        seen_calls.append(("no_norm", shared_projected is not None, shared_gate is not None))
        return state, torch.ones((4, 4)), torch.zeros((4, 256)), inj

    monkeypatch.setattr(hc_mod, "launch_tiled_combine_down_no_norm", fake_launch_no_norm)

    gate_calls = []

    class _FakeGate:
        outputs_mxfp8 = True

        def call_from_combined_mxfp8(self, bot, comb, inv_rms, gain):
            gate_calls.append((bot.shape, comb.shape, inv_rms.shape))
            return torch.zeros((4, 128), dtype=torch.bfloat16), ("v", "sr", "sm")

    following = SimpleNamespace(
        norm_gain=torch.ones(512),
        down=SimpleNamespace(weight=torch.zeros((260, 512), dtype=torch.bfloat16)),
        gate=_FakeGate(),
    )
    hc_attn = object.__new__(hc_mod.PreparedHyperconnection)
    hc_attn.following = following
    hc_attn._triton_tiled_combine_down_no_norm = ("spec",)
    hc_attn._triton_tiled_combine_down_no_norm_mlp = None

    assert hc_attn.produces_mxfp8_mix is True
    assert hc_attn.produces_mxfp8_mix_mlp is False
    res, mixed, enc, next_inj = hc_attn.combine_mix_mxfp8_runtime(
        torch.zeros((4, 512), dtype=torch.bfloat16),
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 4), dtype=torch.bfloat16),
    )
    assert enc == ("v", "sr", "sm")
    assert seen_calls[-1] == ("no_norm", False, False)
    with pytest.raises(RuntimeError, match="combine_mix_mlp_mxfp8_runtime"):
        hc_attn.combine_mix_mlp_mxfp8_runtime(
            torch.zeros((4, 512), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 1), dtype=torch.bfloat16),
            torch.zeros((4, 4), dtype=torch.bfloat16),
        )

    hc_mlp = object.__new__(hc_mod.PreparedHyperconnection)
    hc_mlp.following = following
    hc_mlp._triton_tiled_combine_down_no_norm = None
    hc_mlp._triton_tiled_combine_down_no_norm_mlp = ("spec_mlp",)

    assert hc_mlp.produces_mxfp8_mix is False
    assert hc_mlp.produces_mxfp8_mix_mlp is True
    res2, mixed2, enc2, next_inj2 = hc_mlp.combine_mix_mlp_mxfp8_runtime(
        torch.zeros((4, 512), dtype=torch.bfloat16),
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 1), dtype=torch.bfloat16),
        torch.zeros((4, 4), dtype=torch.bfloat16),
    )
    assert enc2 == ("v", "sr", "sm")
    assert seen_calls[-1] == ("no_norm", True, True)
    with pytest.raises(RuntimeError, match="combine_mix_mxfp8_runtime"):
        hc_mlp.combine_mix_mxfp8_runtime(
            torch.zeros((4, 512), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 4), dtype=torch.bfloat16),
        )
    assert len(gate_calls) == 2

    # 2. PreparedQwenMoe forwards shared_encoded_bases to shared.project_runtime when accepts_encoded.
    seen_shared_enc = []
    moe = object.__new__(moe_mod.PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.router_projection = lambda x: torch.zeros((4, 8), dtype=torch.bfloat16)
    moe.routing = lambda logits, **_kw: SimpleNamespace(ids=torch.zeros((4, 2), dtype=torch.int32), weights=torch.ones((4, 2)))
    moe.experts = lambda x, _ids, _w, **_kw: torch.ones_like(x)
    moe.shared = SimpleNamespace(
        accepts_encoded=True,
        project_runtime=lambda src, *, encoded_bases=None: (
            seen_shared_enc.append(encoded_bases) or torch.zeros_like(src),
            torch.zeros((4, 1), dtype=torch.bfloat16),
        ),
        finish_runtime=lambda proj, gate, routed=None: routed if routed is not None else proj,
    )
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    moe.parts_runtime(src, shared_encoded_bases=("v", "sr", "sm"))
    moe(src, shared_encoded_bases=("v2", "sr2", "sm2"))
    assert seen_shared_enc == [("v", "sr", "sm"), ("v2", "sr2", "sm2")]


def test_prepared_decoder_sm121_hc_mxfp8_dispatch_and_capture_context(monkeypatch):
    """PreparedDecoder wires SM121 HC MXFP8 modes, layer-0/1 shared encoding, tiered cache-only, and DFlash2 taps."""
    import b12x.gemm.blockscaled as blockscaled_mod
    import b12x.quantization.mxfp8 as b12x_mxfp8
    import hyperflare_recipes.components.dflash2 as dflash2_mod
    import hyperflare_recipes.components.embedding as emb_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.hyperconnection_gate as gate_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.qwen38.attention as attn_mod
    import hyperflare_recipes.recipes.qwen38.decoder as dec_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod
    import ignition.components.sampling as sampling_mod
    import ignition.preparation.examples as examples_mod

    class _FakeMXFP8Weight:
        pass

    monkeypatch.setattr(blockscaled_mod, "MXFP8LinearWeight", _FakeMXFP8Weight)
    monkeypatch.setattr(gate_mod, "_is_sm121", lambda _dev: True)
    monkeypatch.setattr(
        b12x_mxfp8,
        "dense_rows_storage_shapes",
        lambda rows, cols: ((rows, cols), (rows, cols // 32), (rows, cols // 32)),
    )
    monkeypatch.setattr(b12x_mxfp8, "dense_rows_from_bases", lambda v, sr, sm: ("mxfp8_example", v.shape))

    records: dict[str, list] = {"hc": [], "attn": [], "moe": [], "enable_bf16": []}

    class _FakeGateObj:
        def __init__(self, name, mode):
            self.name = name
            self.mode = mode
            self.outputs_mxfp8 = mode is not None

        def enable_bf16_output(self):
            records["enable_bf16"].append(self.name)
            if self.mode == "mxfp8_only":
                self.mode = "bf16_and_mxfp8"

    class _FakeHC:
        def __init__(self, module, scratch, *, name, mxfp8_output_mode=None, emit_mxfp8_scale_rows=True, **_kw):
            self.name = name
            self.norm_gain = torch.ones(512)
            self.eps = 1e-6
            self.gate = _FakeGateObj(name, mxfp8_output_mode)
            records["hc"].append((name, mxfp8_output_mode, emit_mxfp8_scale_rows))

        def prepare_combine_norm(self, following, **_kw):
            self.following = following

        def prepare_embed_init(self):
            return False

        def prepare_combine_only_mlp(self):
            return False

    all_inputs_encoded_flag = {"value": True}

    class _FakeAttn:
        def __init__(self, *_args, name, input_encoded=None, cache_only=False, **_kw):
            self.name = name
            self.all_inputs_encoded = all_inputs_encoded_flag["value"]
            self.accepts_input_encoded = True
            records["attn"].append((name, input_encoded is not None, cache_only))

    class _FakeMoe:
        def __init__(self, *_args, name, shared_encoding=None, **_kw):
            self.name = name
            self.experts = SimpleNamespace(reduces_into_shared=False)
            records["moe"].append((name, shared_encoding is not None))

    class _FakePLE:
        def __init__(self, *_args, **_kw):
            pass

        def prepare_residual_down_mix(self, *_args, **_kw):
            return False

        def prepare_residual_norm(self, *_args, **_kw):
            pass

    class _FakeCompletion:
        def __init__(self, *_args, **_kw):
            pass

        def prepare(self):
            pass

    class _FakeContextCapture:
        def __init__(self, _meta, width, window, **_kw):
            self.shape = (window, width)
            self.device = torch.device("cpu")

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _FakeAttn)
    monkeypatch.setattr(attn_mod, "PreparedAttention", _FakeAttn)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _FakeHC)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _FakeMoe)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _FakePLE)
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", _FakeCompletion)
    monkeypatch.setattr(dflash2_mod, "PreparedContextCapture", _FakeContextCapture)
    monkeypatch.setattr(
        examples_mod,
        "declaration_tensor",
        lambda _ex, _k, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device=dev),
    )

    tokens, hidden, lowrank = 8192, 128, 256
    geometry = SimpleNamespace(
        num_hidden_layers=4,
        hidden_size=hidden,
        residual_width=4 * hidden,
        hc_lowrank=lowrank,
        hc_count=4,
        linear_num_value_heads=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=128,
        vocab_size=256,
        dflash_capture_mixed_input=True,
    )

    def _make_inputs(tiered_runtime):
        monkeypatch.setattr(tiered_mod.TieredMoeRuntime, "from_weights", staticmethod(lambda _w: tiered_runtime))
        fake_layers = []
        fake_layer_weights = []
        for idx in range(4):
            hc_mod_stub = SimpleNamespace(input_mix_weight_down=SimpleNamespace(weight=torch.zeros((lowrank, 4 * hidden))))
            ple_stub = SimpleNamespace(
                key_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
                value_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
            )
            fake_layers.append(
                SimpleNamespace(
                    attn_hyper_connection=hc_mod_stub,
                    mlp_hyper_connection=hc_mod_stub,
                    self_attn=SimpleNamespace(),
                    linear_attn=SimpleNamespace(),
                    ple=ple_stub,
                )
            )
            if idx % 4 == 3:
                attn_w = {"qkv_proj": _FakeMXFP8Weight(), "indexer.index_qk_proj": _FakeMXFP8Weight()}
            else:
                attn_w = {"qkv_proj": _FakeMXFP8Weight(), "out_proj": object()}
            moe_w = SimpleNamespace(shared=SimpleNamespace(gate_up=_FakeMXFP8Weight()))
            fake_layer_weights.append(SimpleNamespace(attention=attn_w, moe=moe_w))

        weights = SimpleNamespace(
            geometry=geometry,
            shard=None,
            layers=fake_layer_weights,
            tree=SimpleNamespace(
                model=SimpleNamespace(
                    language_model=SimpleNamespace(
                        layers=fake_layers,
                        embed_tokens=SimpleNamespace(weight=torch.zeros((16, hidden))),
                        hyper_connection_mixer=SimpleNamespace(),
                    )
                ),
                lm_head=SimpleNamespace(weight=torch.zeros((16, hidden))),
            ),
        )
        scratch = SimpleNamespace(
            hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            sample_hidden=torch.zeros((1, hidden), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16),
            embedding=SimpleNamespace(),
            ple=SimpleNamespace(),
            qsa=SimpleNamespace(),
            gdn=SimpleNamespace(),
            moe=SimpleNamespace(),
            hyperconnection=SimpleNamespace(block_input=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        )
        state = SimpleNamespace(
            mode="prefill",
            tokens=tokens,
            rows=1,
            ple=SimpleNamespace(
                token_ids=torch.zeros((tokens,), dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            ),
            gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
            qsa=SimpleNamespace(),
            pool=SimpleNamespace(
                gdn=[None] * 4,
                ple_convolution=None,
                layout=SimpleNamespace(speculative_tokens=0),
            ),
            requests=None,
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((1,), dtype=torch.int32),
                row_generations=torch.zeros((1,), dtype=torch.int32),
                live_rows=torch.ones((1,), dtype=torch.int32),
                sample_enabled=torch.zeros((1,), dtype=torch.int32),
            ),
            prepare_rope_delta=lambda: None,
            prepare_residual=lambda *_a, **_kw: None,
        )
        return weights, scratch, state

    # Case 1: tiered_moe active -> layer 3 (cache_only) attn_hc promotes to bf16_and_mxfp8;
    # layers 0/1 skip attention encoding but still prepare mlp_hc bf16_and_mxfp8 + shared_encoding.
    w1, s1, st1 = _make_inputs(tiered_runtime=object())
    dec1 = dec_mod.PreparedDecoder(
        w1, s1, st1, [None] * 4, None, None, SimpleNamespace(overlap=False),
        None, None, None, session=None, name="dec", sample=False,
    )
    assert dec1.last_layer_cache_only is True
    assert records["hc"] == [
        ("dec.layer0.attn_hc", None, False),
        ("dec.layer0.mlp_hc", "bf16_and_mxfp8", False),
        ("dec.layer1.attn_hc", None, False),
        ("dec.layer1.mlp_hc", "bf16_and_mxfp8", False),
        ("dec.layer2.attn_hc", "mxfp8_only", False),
        ("dec.layer2.mlp_hc", "bf16_and_mxfp8", False),
        ("dec.layer3.attn_hc", "bf16_and_mxfp8", False),
    ]
    assert records["attn"] == [
        ("dec.layer0.gdn", False, False),
        ("dec.layer1.gdn", False, False),
        ("dec.layer2.gdn", True, False),
        ("dec.layer3.qsa", True, True),
    ]
    assert records["moe"] == [
        ("dec.layer0.moe", True),
        ("dec.layer1.moe", True),
        ("dec.layer2.moe", True),
    ]

    # Case 2: DFlash2 mixed-input capture_context promotes layers[tap + 1][0].gate from mxfp8_only.
    draft_cfg = SimpleNamespace(target_layers=(1,), attention=SimpleNamespace(window=16))
    dec1.capture_context(None, draft_cfg)
    assert records["enable_bf16"] == ["dec.layer2.attn_hc"]
    assert dec1.layers[2][0].gate.mode == "bf16_and_mxfp8"

    # Case 3: tiered_moe=None -> layer 3 cache_only stays mxfp8_only.
    for bucket in records.values():
        bucket.clear()
    w2, s2, st2 = _make_inputs(tiered_runtime=None)
    dec_mod.PreparedDecoder(
        w2, s2, st2, [None] * 4, None, None, SimpleNamespace(overlap=False),
        None, None, None, session=None, name="dec2", sample=False,
    )
    assert ("dec2.layer3.attn_hc", "mxfp8_only", False) in records["hc"]

    # Case 4: attention.all_inputs_encoded=False raises RuntimeError when attn_mxfp8_mode is set.
    all_inputs_encoded_flag["value"] = False
    w3, s3, st3 = _make_inputs(tiered_runtime=None)
    with pytest.raises(RuntimeError, match="requires attention.all_inputs_encoded=True"):
        dec_mod.PreparedDecoder(
            w3, s3, st3, [None] * 4, None, None, SimpleNamespace(overlap=False),
            None, None, None, session=None, name="dec3", sample=False,
        )


def test_decoder_sm121_r320_single_gpu_and_mixed_gdn_hc_mxfp8_wiring(monkeypatch):
    """SM121 rank=320 at tokens>=4096 enables HC-MXFP8 on TP=1 (including mixed-precision GDN)
    while rejecting unsupported partial mixes and keeping TP>1 disabled."""
    import b12x.gemm.blockscaled as blockscaled_mod
    import b12x.quantization.mxfp8 as b12x_mxfp8
    import hyperflare_recipes.components.collectives as coll_mod
    import hyperflare_recipes.components.embedding as emb_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.hyperconnection_gate as gate_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.qwen38.attention as attn_mod
    import hyperflare_recipes.recipes.qwen38.decoder as dec_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod
    import ignition.components.sampling as sampling_mod
    import ignition.preparation.examples as examples_mod

    class _FakeMXFP8Weight:
        pass

    monkeypatch.setattr(blockscaled_mod, "MXFP8LinearWeight", _FakeMXFP8Weight)
    monkeypatch.setattr(gate_mod, "_is_sm121", lambda _dev: True)
    monkeypatch.setattr(dec_mod, "_is_dma_runtime", lambda _rt: False)
    monkeypatch.setattr(
        b12x_mxfp8,
        "dense_rows_storage_shapes",
        lambda rows, cols: ((rows, cols), (rows, cols // 32), (rows, cols // 32)),
    )
    monkeypatch.setattr(b12x_mxfp8, "dense_rows_from_bases", lambda v, sr, sm: ("mxfp8_example", v.shape))
    monkeypatch.setattr(tiered_mod.TieredMoeRuntime, "from_weights", staticmethod(lambda _w: None))

    records: dict[str, list] = {"hc": [], "attn": []}

    class _FakeHC:
        def __init__(self, _mod, _sc, *, name, mxfp8_output_mode=None, **_kw):
            self.name = name
            self.norm_gain = torch.ones(512)
            self.eps = 1e-6
            self.gate = SimpleNamespace(outputs_mxfp8=mxfp8_output_mode is not None, mode=mxfp8_output_mode)
            records["hc"].append((name, mxfp8_output_mode))

        def prepare_combine_norm(self, following, **_kw):
            self.following = following

        def prepare_embed_init(self):
            return bool(self.gate.outputs_mxfp8)

        def prepare_combine_only_mlp(self):
            return False

    class _FakeAttn:
        """Mirrors real PreparedGDN / PreparedAttention input-encoding contract."""

        def __init__(
            self,
            _mod,
            weights,
            *_a,
            name,
            input_encoded=None,
            ba_shard_tokens=None,
            allow_partial_input_encoded=False,
            **_kw,
        ):
            assert _mod is not None, f"{name}: received None attention module"
            if "qkv_proj" in weights:
                all_mx = (
                    isinstance(weights.get("qkv_proj"), _FakeMXFP8Weight)
                    and isinstance(weights.get("indexer.index_qk_proj"), _FakeMXFP8Weight)
                )
                self.all_inputs_encoded = input_encoded is not None and all_mx
                self.accepts_input_encoded = self.all_inputs_encoded
            else:
                main_keys = ("in_proj_qkvz",) if "in_proj_qkvz" in weights else ("in_proj_qkv", "in_proj_z")
                can_main = input_encoded is not None and all(
                    isinstance(weights.get(k), _FakeMXFP8Weight) for k in main_keys
                )
                ba_mx = isinstance(weights.get("in_proj_ba"), _FakeMXFP8Weight)
                self.all_inputs_encoded = can_main and ba_mx
                self.accepts_input_encoded = self.all_inputs_encoded or (
                    allow_partial_input_encoded and can_main and not ba_mx and ba_shard_tokens is None
                )
            self.scratch = SimpleNamespace(output=None)
            records["attn"].append((name, input_encoded is not None, self.accepts_input_encoded, self.all_inputs_encoded))

    class _FakeMoe:
        def __init__(self, *_a, **_kw):
            self.experts = SimpleNamespace(reduces_into_shared=False)
            self.output = torch.zeros((1, 1))

    class _FakePLE:
        def __init__(self, *_a, **_kw):
            pass

        def prepare_residual_down_mix(self, layer1_hc, *_a, **_kw):
            return bool(layer1_hc.gate.outputs_mxfp8)

        def prepare_residual_norm(self, *_a, **_kw):
            return False

    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _FakeHC)
    monkeypatch.setattr(attn_mod, "PreparedAttention", _FakeAttn)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _FakeAttn)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _FakeMoe)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _FakePLE)
    monkeypatch.setattr(ple_mod, "_supports_fused_ple_triton", lambda *_a, **_kw: True)
    monkeypatch.setattr(emb_mod, "PreparedEmbedding", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(sampling_mod, "PreparedCompletion", lambda *_a, **_kw: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(coll_mod, "PreparedAllReduce", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(
        examples_mod,
        "declaration_tensor",
        lambda _ex, _k, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device=dev),
    )

    def _build_decoder(runtime):
        records["hc"].clear()
        records["attn"].clear()
        hidden, tokens, lowrank = 2560, 4096, 320
        geometry = SimpleNamespace(
            num_hidden_layers=6,
            hidden_size=hidden,
            residual_width=4 * hidden,
            hc_lowrank=lowrank,
            hc_count=4,
            linear_num_value_heads=24,
            num_experts_per_tok=8,
            shared_expert_intermediate_size=128,
            vocab_size=256,
            dflash_capture_mixed_input=False,
        )
        # PreparedDecoder sets is_qsa = (index % 4 == 3), so layer 3 is QSA and layer 4 is GDN.
        # Layers 0/1 enable HC-MXFP8 for (H=2560, R=320) via supports_sm121_hc_mxfp8_layer01;
        # Layer 2: mixed GDN (MXFP8 in_proj_qkvz + BF16 in_proj_ba) -> bf16_and_mxfp8 on TP=1
        # Layer 3: full QSA (all MXFP8) -> mxfp8_only on TP=1
        # Layer 4: reversed partial GDN (BF16 in_proj_qkvz + MXFP8 in_proj_ba) -> None (must not crash)
        # Layer 5: all-MXFP8 GDN -> mxfp8_only on TP=1
        layer_attn_weights = [
            {"in_proj_qkvz": _FakeMXFP8Weight(), "in_proj_ba": _FakeMXFP8Weight(), "out_proj": _FakeMXFP8Weight()},
            {"in_proj_qkvz": _FakeMXFP8Weight(), "in_proj_ba": _FakeMXFP8Weight(), "out_proj": _FakeMXFP8Weight()},
            {"in_proj_qkvz": _FakeMXFP8Weight(), "in_proj_ba": torch.empty(1), "out_proj": _FakeMXFP8Weight()},
            {"qkv_proj": _FakeMXFP8Weight(), "indexer.index_qk_proj": _FakeMXFP8Weight(), "out_proj": _FakeMXFP8Weight()},
            {"in_proj_qkvz": torch.empty(1), "in_proj_ba": _FakeMXFP8Weight(), "out_proj": _FakeMXFP8Weight()},
            {"in_proj_qkvz": _FakeMXFP8Weight(), "in_proj_ba": _FakeMXFP8Weight(), "out_proj": _FakeMXFP8Weight()},
        ]
        fake_layers = []
        fake_layer_weights = []
        for idx in range(6):
            hc_stub = SimpleNamespace(input_mix_weight_down=SimpleNamespace(weight=torch.zeros((lowrank, 4 * hidden))))
            ple_stub = SimpleNamespace(
                key_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
                value_proj=SimpleNamespace(weight=torch.zeros((1, 1))),
            )
            fake_layers.append(
                SimpleNamespace(
                    attn_hyper_connection=hc_stub,
                    mlp_hyper_connection=hc_stub,
                    linear_attn=None if idx == 3 else SimpleNamespace(),
                    self_attn=SimpleNamespace() if idx == 3 else None,
                    mlp=SimpleNamespace(),
                    ple=ple_stub,
                )
            )
            fake_layer_weights.append(
                SimpleNamespace(
                    attention=layer_attn_weights[idx],
                    moe=SimpleNamespace(shared=SimpleNamespace(gate_up=_FakeMXFP8Weight()), tiered=None),
                )
            )
        weights = SimpleNamespace(
            geometry=geometry,
            shard=None,
            layers=fake_layer_weights,
            tree=SimpleNamespace(
                model=SimpleNamespace(
                    language_model=SimpleNamespace(
                        layers=fake_layers,
                        embed_tokens=SimpleNamespace(weight=torch.zeros((16, hidden))),
                        hyper_connection_mixer=SimpleNamespace(),
                    )
                ),
                lm_head=SimpleNamespace(weight=torch.zeros((16, hidden))),
            ),
        )
        scratch = SimpleNamespace(
            hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            sample_hidden=torch.zeros((1, hidden), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16),
            embedding=SimpleNamespace(),
            ple=SimpleNamespace(),
            qsa=SimpleNamespace(),
            gdn=SimpleNamespace(),
            moe=SimpleNamespace(),
            hyperconnection=SimpleNamespace(block_input=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        )
        state = SimpleNamespace(
            mode="prefill",
            tokens=tokens,
            rows=1,
            ple=SimpleNamespace(
                token_ids=torch.zeros((tokens,), dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            ),
            gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
            qsa=SimpleNamespace(),
            pool=SimpleNamespace(
                gdn=[None] * 6,
                ple_convolution=None,
                layout=SimpleNamespace(speculative_tokens=0),
            ),
            requests=None,
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((1,), dtype=torch.int32),
                row_generations=torch.zeros((1,), dtype=torch.int32),
                live_rows=torch.ones((1,), dtype=torch.int32),
                sample_enabled=torch.zeros((1,), dtype=torch.int32),
            ),
            prepare_rope_delta=lambda: None,
            prepare_residual=lambda *_a, **_kw: None,
        )
        dec_mod.PreparedDecoder(
            weights, scratch, state, [None] * 6, None, None, SimpleNamespace(overlap=False),
            None, None, None, runtime=runtime, session=None, name="dec_r320", sample=False,
        )
        return dict(records["hc"])

    hc_tp1 = _build_decoder(runtime=None)
    assert hc_tp1["dec_r320.layer0.attn_hc"] == "mxfp8_only"
    assert hc_tp1["dec_r320.layer1.attn_hc"] == "mxfp8_only"
    assert hc_tp1["dec_r320.layer2.attn_hc"] == "bf16_and_mxfp8"
    assert hc_tp1["dec_r320.layer3.attn_hc"] == "mxfp8_only"
    assert hc_tp1["dec_r320.layer4.attn_hc"] is None
    assert hc_tp1["dec_r320.layer5.attn_hc"] == "mxfp8_only"

    hc_tp2 = _build_decoder(runtime=SimpleNamespace(world_size=2, rank=0, supports_row_shard_dma=False))
    assert all(mode is None for mode in hc_tp2.values())


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1",
)
def test_sm121_hc_gate_bf16_and_mxfp8_feeds_real_prepared_gdn_parity_and_graph():
    """Real-CUDA SM121 parity & CUDAGraph replay: HC gate (bf16_and_mxfp8, scale_rows=False) -> mixed PreparedGDN."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 (GB10) CUDA required")

    from types import SimpleNamespace

    from b12x.gemm.blockscaled import pack_mxfp8_linear_weight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from b12x.preparation import PreparationSession

    device = torch.device("cuda", 0)
    rows, hidden, rank, streams, eps = 4096, 2560, 320, 4, 1e-6
    k_heads, v_heads = 8, 24
    conv_dim = (2 * k_heads + v_heads) * 128
    v_dim = v_heads * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * v_heads

    g = torch.Generator(device="cpu").manual_seed(32201)

    def _make_mxfp8_weight(out_f: int, in_f: int):
        w_bf16 = (torch.randn((out_f, in_f), generator=g) * 0.04).bfloat16().to(device)
        enc = mxfp8.quantize_mxfp8_rows_torch(w_bf16)
        return pack_mxfp8_linear_weight(enc.values, enc.scale_rows.reshape(out_f, in_f // 32).view(torch.uint8))

    gdn_module = SimpleNamespace(
        hidden_size=hidden,
        num_k_heads=k_heads,
        num_v_heads=v_heads,
        key_dim=k_heads * 128,
        value_dim=v_dim,
        conv_dim=conv_dim,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        rms_norm_eps=eps,
        activation="silu",
        A_log=(torch.randn((v_heads,), generator=g) * 0.1 - 1.0).float().to(device),
        dt_bias=(torch.randn((v_heads,), generator=g) * 0.1).float().to(device),
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.float32, device=device),
            eps=eps,
            variance_epsilon=eps,
            activation="silu",
        ),
        conv1d=SimpleNamespace(
            weight=(torch.randn((conv_dim, 1, 4), generator=g) * 0.1).bfloat16().to(device),
            bias=None,
        ),
    )
    w_qkvz = _make_mxfp8_weight(qkvz_dim, hidden)
    w_ba = (torch.randn((ba_dim, hidden), generator=g) * 0.04).bfloat16().to(device)
    w_out = _make_mxfp8_weight(hidden, v_dim)
    projections = {"in_proj_qkvz": w_qkvz, "in_proj_ba": w_ba, "out_proj": w_out}

    bottleneck = (torch.randn((rows, rank), generator=g) * 0.25).bfloat16().to(device)
    hc_weight = (torch.randn((streams * hidden, rank), generator=g) * 0.05).bfloat16().to(device)
    combined = (torch.randn((rows, streams * hidden), generator=g) * 0.35).bfloat16().to(device)
    norm_gain = (1.0 + 0.1 * torch.randn((streams * hidden,), generator=g)).float().to(device)
    inv_rms = torch.rsqrt(combined.float().view(rows, streams, hidden).square().mean(dim=-1) + eps).contiguous()

    hc_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    hc_ws = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    source = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    gdn_state = GDNState.allocate(2, device, world_size=2)
    gdn_meta = DeltaMetadata.allocate(1, device)
    gdn_scratch = GDNScratch.allocate(rows, device, world_size=2)
    values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, hidden)
    input_encoded = mxfp8.dense_rows_from_bases(
        torch.zeros(values_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(row_shape, dtype=torch.uint8, device=device),
        torch.zeros(mma_shape, dtype=torch.uint8, device=device),
    )

    arena = ScratchArena(device)
    with torch.inference_mode(), PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        hc_gate = PreparedHyperconnectionGate(
            bottleneck,
            hc_weight,
            combined,
            hc_out,
            hc_ws,
            session=session,
            name="sm121_r320_mixed_gdn_gate",
            allow_triton_gate=True,
            mxfp8_output_mode="bf16_and_mxfp8",
            emit_mxfp8_scale_rows=False,
        )
        assert hc_gate.supports_from_combined is True
        assert hc_gate.outputs_mxfp8 is True
        assert hc_gate._mxfp8_options["BM"] == 64
        assert hc_gate._mxfp8_options["BH"] == 128

        gdn_fused = PreparedGDN(
            gdn_module,
            projections,
            source,
            gdn_scratch,
            gdn_state,
            gdn_meta,
            mode="prefill",
            session=session,
            name="sm121_r320_mixed_gdn_fused",
            workspace=arena,
            projection_workspace=arena,
            input_encoded=input_encoded,
            allow_partial_input_encoded=True,
        )
        gdn_ref = PreparedGDN(
            gdn_module,
            projections,
            source,
            gdn_scratch,
            gdn_state,
            gdn_meta,
            mode="prefill",
            session=session,
            name="sm121_r320_mixed_gdn_ref",
            workspace=arena,
            projection_workspace=arena,
        )
        assert gdn_fused.accepts_input_encoded is True
        assert gdn_fused.all_inputs_encoded is False
        assert gdn_fused._input_encoded_keys == frozenset(("in_proj_qkvz",))
        assert gdn_fused.projections["in_proj_qkvz"].quantizer_plan is None
        assert gdn_ref.accepts_input_encoded is False

        hc_gate.functional(session=session)
        gdn_fused.functional(session=session)
        gdn_ref.functional(session=session)
        session.prepare(())
        session.freeze()

        out_qkvz_fused = torch.full((rows, qkvz_dim), float("nan"), dtype=torch.bfloat16, device=device)
        out_ba_fused = torch.full((rows, ba_dim), float("nan"), dtype=torch.bfloat16, device=device)

        def fused_step():
            bf16_x, encoded_bases = hc_gate.call_from_combined_mxfp8(
                bottleneck, combined, inv_rms, norm_gain
            )
            assert encoded_bases[1] is None
            _, _, _, _, p_qkvz, p_ba = gdn_fused.project_input_runtime(
                bf16_x, input_encoded_bases=encoded_bases
            )
            out_qkvz_fused.copy_(p_qkvz)
            out_ba_fused.copy_(p_ba)

        compiled = compile_forward(fused_step)
        compiled()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        torch.cuda.synchronize(device)

        out_qkvz_fused.fill_(float("nan"))
        out_ba_fused.fill_(float("nan"))
        before_allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_allocs

        bf16_ref, _ = hc_gate.call_from_combined_mxfp8(bottleneck, combined, inv_rms, norm_gain)
        _, _, _, _, ref_qkvz, ref_ba = gdn_ref.project_input_runtime(bf16_ref)
        torch.cuda.synchronize(device)

        assert torch.isfinite(out_qkvz_fused).all()
        assert torch.isfinite(out_ba_fused).all()
        torch.testing.assert_close(out_ba_fused, ref_ba, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_qkvz_fused, ref_qkvz, rtol=5e-2, atol=5e-2)
        graph.reset()



@pytest.mark.parametrize(
    "hidden,rank,rows,down_rows,has_next_injection,fuse_mlp",
    [
        (2560, 320, 4100, 336, True, True),
        (2560, 320, 4096, 320, False, False),
        (2560, 320, 16384, 336, True, False),
        (2048, 256, 4100, 272, True, True),
        (2048, 256, 4096, 256, False, False),
        (2048, 256, 16384, 272, True, False),
    ],
)
def test_sm121_pc_combine_down_tail_padded_no_inj_and_cudagraph_replay(
    hidden: int,
    rank: int,
    rows: int,
    down_rows: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    from b12x.preparation import get_active_sm_count
    from cuda.bindings import driver as cuda_drv
    from ignition.preparation.compilation import compile_forward

    device = _require_sm121(rank)
    min_pc_sms = 4 if rank == 320 else 3
    if get_active_sm_count(device) < min_pc_sms:
        pytest.skip(f"SM121 cooperative producer-consumer combine-down requires >= {min_pc_sms} active SMs")

    torch.manual_seed(101 + hidden + rows + int(has_next_injection) + int(fuse_mlp))
    streams = 4
    eps = 1e-6

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.25
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0
    down_w = torch.randn((down_rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.05

    if fuse_mlp:
        shared_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        packed_buf = torch.randn((rows, 272), dtype=torch.bfloat16, device=device) * 0.5
        shared_gate = packed_buf[:, 256:257]
    else:
        shared_proj = None
        shared_gate = None

    comb_d = torch.empty_like(state)
    norm_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)

    ref_spec = warmup_tiled_combine_down(
        state, block, inj, gain, down_w, comb_d, norm_d, bot_d,
        eps=eps, has_next_injection=has_next_injection, fuse_mlp=fuse_mlp,
    )
    nn_spec = warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb_d, bot_d,
        eps=eps, has_next_injection=has_next_injection, fuse_mlp=fuse_mlp,
    )
    assert "PROD_NUM" in nn_spec[1], (
        f"expected cooperative PC path on SM121 with active_sms={get_active_sm_count(device)} "
        f"(rows={rows}, hidden={hidden}, rank={rank})"
    )
    assert nn_spec[1].get("launch_cooperative_grid") is True
    assert nn_spec[3]["BM"] == 1

    out_comb = torch.full_like(state, float("nan"))
    out_inv_rms = torch.full((rows, streams), float("nan"), dtype=torch.float32, device=device)
    out_bot = torch.full((rows, rank), float("nan"), dtype=torch.bfloat16, device=device)
    out_inj = (
        torch.full((rows, streams), float("nan"), dtype=torch.bfloat16, device=device)
        if has_next_injection
        else None
    )

    def pc_step():
        c, ir, b, ni = launch_tiled_combine_down_no_norm(
            state,
            block,
            inj,
            gain,
            down_w,
            spec=nn_spec,
            shared_projected=shared_proj,
            shared_gate=shared_gate,
        )
        out_comb.copy_(c)
        out_inv_rms.copy_(ir)
        out_bot.copy_(b)
        if has_next_injection:
            assert ni is not None
            out_inj.copy_(ni)
        else:
            assert ni is None

    compiled = compile_forward(pc_step)
    compiled()
    torch.cuda.synchronize(device)

    from contextlib import contextmanager
    import threading

    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    track_policies = getattr(_static_triton, "track_capture_cooperative_policies", None)
    if track_policies is None:
        # Mirror ignition.runtime_patches.static_triton's cooperative-policy tracker
        # when running against an older ignition install without that export.
        policy_local = threading.local()

        def _fallback_record_policy(function: int, policy: str) -> None:
            stack = getattr(policy_local, "stack", None)
            if stack:
                stack[-1][int(function)] = policy

        @contextmanager
        def _fallback_track_policies():
            entry: dict[int, str] = {}
            policy_local.stack = [entry]
            try:
                yield entry
            finally:
                policy_local.stack.pop()

        monkeypatch.setattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", policy_local, raising=False)
        monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", _fallback_record_policy, raising=False)
        track_policies = _fallback_track_policies

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as sm_tracker, track_policies() as policy_tracker:
        with torch.cuda.graph(graph):
            compiled()
    torch.cuda.synchronize(device)
    expected_min_sms = 1 + nn_spec[1]["N_SPLIT"]
    assert sm_tracker["min_compute_sms"] == expected_min_sms

    # Verify the captured CUDA Graph preserves CU_LAUNCH_ATTRIBUTE_COOPERATIVE == 1 on the PC kernel node,
    # registers cooperative_grid_policy == "clamp_largest_axis" on that exact CUfunction handle, and introduces no
    # snapshot copy from Inductor mutation fallback.
    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _empty, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_funcs: list[int] = []
    kernel_names: list[bytes] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
            assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
            err_n, name = cuda_drv.cuFuncGetName(params.func)
            assert err_n == cuda_drv.CUresult.CUDA_SUCCESS
            kernel_names.append(bytes(name))
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                coop_funcs.append(int(params.func))
    assert len(coop_funcs) == 1, f"expected 1 cooperative kernel node, got {len(coop_funcs)} ({kernel_names})"
    assert policy_tracker.get(coop_funcs[0]) == "clamp_largest_axis", (
        f"expected cooperative_grid_policy 'clamp_largest_axis' for handle {coop_funcs[0]:#x}, got {policy_tracker!r}"
    )
    assert not any(b"snapshot" in name for name in kernel_names), f"unexpected snapshot node: {kernel_names}"

    ref_comb, ref_norm, ref_bot, ref_inj = launch_tiled_combine_down(
        state,
        block,
        inj,
        gain,
        down_w,
        spec=ref_spec,
        shared_projected=shared_proj,
        shared_gate=shared_gate,
    )

    # Independent PyTorch FP32 reference.
    if fuse_mlp:
        sg_f = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        blk_eff = (block.float() + (shared_proj.float() * sg_f).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    else:
        blk_eff = block.float()
    inj_s = 2.0 * torch.sigmoid(inj.float() * (1.0 / streams))
    pt_comb = (state.float().view(rows, streams, hidden) + inj_s[:, :, None] * blk_eff[:, None, :]).to(torch.bfloat16)
    pt_inv_rms = torch.rsqrt(pt_comb.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    pt_norm = (pt_comb.float() * pt_inv_rms * gain.view(1, streams, hidden)).to(torch.bfloat16).view(rows, streams * hidden)
    out_rows = rank + (streams if has_next_injection else 0)
    pt_down = (pt_norm.float() @ down_w[:out_rows].float().t()).to(torch.bfloat16)
    pt_scaled = (pt_down[:, :rank].float() * (1.0 / streams)).to(torch.bfloat16).float()
    pt_bot = (pt_scaled * torch.sigmoid(pt_scaled)).to(torch.bfloat16)

    # Replay twice from NaN-poisoned outputs to verify zero allocations and clean flag resets.
    for _ in range(2):
        out_comb.fill_(float("nan"))
        out_inv_rms.fill_(float("nan"))
        out_bot.fill_(float("nan"))
        if out_inj is not None:
            out_inj.fill_(float("nan"))
        before_allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_allocs

        torch.testing.assert_close(out_comb, ref_comb, atol=0.0, rtol=0.0)
        reconstructed_norm = (
            out_comb.float().view(rows, streams, hidden)
            * out_inv_rms[:, :, None]
            * gain.view(1, streams, hidden)
        ).to(torch.bfloat16).view_as(ref_norm)
        torch.testing.assert_close(reconstructed_norm, ref_norm, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_bot, ref_bot, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_bot, pt_bot, atol=2e-2, rtol=2e-2)
        if has_next_injection:
            torch.testing.assert_close(out_inj, ref_inj, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out_inj, pt_down[:, rank:].contiguous(), atol=2e-2, rtol=2e-2)

    graph.reset()


@pytest.mark.parametrize(
    "hidden,rank,rows,down_rows,has_next_injection,fuse_mlp,gate_col",
    [
        (2560, 320, 4096, 324, True, False, 0),
        (2048, 256, 4100, 272, True, True, 256),
        (2048, 256, 4100, 272, True, True, 257),
    ],
)
def test_sm121_pc_combine_down_late_residency_drop_cudagraph_fallback_no_compile_in_capture(
    hidden: int,
    rank: int,
    rows: int,
    down_rows: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    gate_col: int,
    monkeypatch: pytest.MonkeyPatch,
):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.preparation import get_active_sm_count
    from cuda.bindings import driver as cuda_drv
    from ignition.preparation.compilation import compile_forward
    import triton.compiler.compiler as triton_compiler

    import hyperflare_recipes.components.hyperconnection_combine as hc_comb

    device = _require_sm121(rank)
    min_pc_sms = 4 if rank == 320 else 3
    if get_active_sm_count(device) < min_pc_sms:
        pytest.skip(f"SM121 cooperative producer-consumer combine-down requires >= {min_pc_sms} active SMs")

    torch.manual_seed(303 + hidden + rows + int(has_next_injection) + int(fuse_mlp) + gate_col)
    streams = 4
    eps = 1e-6

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.25
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0
    down_w = torch.randn((down_rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.05

    if fuse_mlp:
        shared_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        packed_buf = torch.randn((rows, 272), dtype=torch.bfloat16, device=device) * 0.5
        shared_gate = packed_buf[:, gate_col : gate_col + 1]
        if gate_col % 8 != 0:
            assert shared_gate.data_ptr() % 16 != 0
    else:
        shared_proj = None
        shared_gate = None

    comb_d = torch.empty_like(state)
    norm_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)

    ref_spec = warmup_tiled_combine_down(
        state,
        block,
        inj,
        gain,
        down_w,
        comb_d,
        norm_d,
        bot_d,
        eps=eps,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
    )

    # Clear the in-memory JIT cache for the lockstep fallback kernel before cooperative PC warmup
    # so this test fails deterministically if warmup_tiled_combine_down does not prewarm it.
    lockstep_jit = hc_comb._combine_norm_down_tiled_split4_no_norm.fn
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx in lockstep_jit.device_caches:
        lockstep_jit.device_caches[dev_idx][0].clear()

    nn_spec = warmup_tiled_combine_down_no_norm(
        state,
        block,
        inj,
        gain,
        down_w,
        comb_d,
        bot_d,
        eps=eps,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
    )
    assert "PROD_NUM" in nn_spec[1]
    assert nn_spec[1].get("launch_cooperative_grid") is True
    assert nn_spec[3]["BM"] == 1

    out_comb = torch.full_like(state, float("nan"))
    out_inv_rms = torch.full((rows, streams), float("nan"), dtype=torch.float32, device=device)
    out_bot = torch.full((rows, rank), float("nan"), dtype=torch.bfloat16, device=device)
    out_inj = (
        torch.full((rows, streams), float("nan"), dtype=torch.bfloat16, device=device)
        if has_next_injection
        else None
    )

    def pc_step():
        c, ir, b, ni = launch_tiled_combine_down_no_norm(
            state,
            block,
            inj,
            gain,
            down_w,
            spec=nn_spec,
            shared_projected=shared_proj,
            shared_gate=shared_gate,
        )
        out_comb.copy_(c)
        out_inv_rms.copy_(ir)
        out_bot.copy_(b)
        if has_next_injection:
            assert ni is not None
            out_inj.copy_(ni)
        else:
            assert ni is None

    # Eagerly execute once while active_sms >= 1 + n_split (uses cooperative PC, leaving lockstep unexecuted).
    compiled = compile_forward(pc_step)
    compiled()
    torch.cuda.synchronize(device)

    # Simulate a late active-SM residency drop below 1 + n_split right before graph capture.
    # Forbid both Triton compilation and lazy CUDA module loading during capture.
    monkeypatch.setattr(hc_comb, "get_active_sm_count", lambda _dev: 2)

    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("lockstep fallback kernel compiled inside CUDA graph capture")

    def _forbid_init_handles(self):
        if self.module is None:
            raise AssertionError(
                f"uninitialized Triton kernel {self.name!r} loaded module inside CUDA graph capture"
            )

    monkeypatch.setattr(lockstep_jit, "_do_compile", _forbid_compile)
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", _forbid_init_handles)

    capture_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as min_sms_tracker:
        with torch.cuda.graph(graph, stream=capture_stream):
            compiled()
    torch.cuda.synchronize(device)

    assert min_sms_tracker["min_compute_sms"] == 0, (
        f"expected lockstep fallback capture with min_compute_sms == 0, got {min_sms_tracker!r}"
    )
    assert len(lockstep_jit.device_caches[dev_idx][0]) == 1, (
        f"expected 1 cached lockstep specialization across aligned warmup and gate_col={gate_col}, "
        f"got {len(lockstep_jit.device_caches[dev_idx][0])}"
    )

    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _empty, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_nodes = 0
    kernel_names: list[bytes] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
            assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
            err_n, name = cuda_drv.cuFuncGetName(params.func)
            assert err_n == cuda_drv.CUresult.CUDA_SUCCESS
            kernel_names.append(bytes(name))
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                coop_nodes += 1
    assert coop_nodes == 0, f"expected 0 cooperative nodes on late fallback, got {coop_nodes} ({kernel_names})"
    assert any(b"_combine_norm_down_tiled_split4_no_norm" in name for name in kernel_names), (
        f"expected lockstep fallback kernel in captured graph, got {kernel_names}"
    )
    assert not any(b"_combine_norm_down_pc_splitn_no_norm" in name for name in kernel_names), (
        f"unexpected cooperative PC kernel in fallback graph: {kernel_names}"
    )
    assert not any(b"snapshot" in name for name in kernel_names), f"unexpected snapshot node: {kernel_names}"

    # Restore real _init_handles before launching the write_normalized=True reference kernel.
    monkeypatch.undo()
    ref_comb, ref_norm, ref_bot, ref_inj = launch_tiled_combine_down(
        state,
        block,
        inj,
        gain,
        down_w,
        spec=ref_spec,
        shared_projected=shared_proj,
        shared_gate=shared_gate,
    )

    if fuse_mlp:
        sg_f = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        blk_eff = (
            block.float() + (shared_proj.float() * sg_f).to(torch.bfloat16).float()
        ).to(torch.bfloat16).float()
    else:
        blk_eff = block.float()
    inj_s = 2.0 * torch.sigmoid(inj.float() * (1.0 / streams))
    pt_comb = (state.float().view(rows, streams, hidden) + inj_s[:, :, None] * blk_eff[:, None, :]).to(
        torch.bfloat16
    )
    pt_inv_rms = torch.rsqrt(pt_comb.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    pt_norm = (
        (pt_comb.float() * pt_inv_rms * gain.view(1, streams, hidden))
        .to(torch.bfloat16)
        .view(rows, streams * hidden)
    )
    out_rows = rank + (streams if has_next_injection else 0)
    pt_down = (pt_norm.float() @ down_w[:out_rows].float().t()).to(torch.bfloat16)
    pt_scaled = (pt_down[:, :rank].float() * (1.0 / streams)).to(torch.bfloat16).float()
    pt_bot = (pt_scaled * torch.sigmoid(pt_scaled)).to(torch.bfloat16)

    for _ in range(2):
        out_comb.fill_(float("nan"))
        out_inv_rms.fill_(float("nan"))
        out_bot.fill_(float("nan"))
        if out_inj is not None:
            out_inj.fill_(float("nan"))
        before_allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before_allocs

        torch.testing.assert_close(out_comb, ref_comb, atol=0.0, rtol=0.0)
        reconstructed_norm = (
            out_comb.float().view(rows, streams, hidden)
            * out_inv_rms[:, :, None]
            * gain.view(1, streams, hidden)
        ).to(torch.bfloat16).view_as(ref_norm)
        torch.testing.assert_close(reconstructed_norm, ref_norm, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_bot, ref_bot, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_bot, pt_bot, atol=2e-2, rtol=2e-2)
        if has_next_injection:
            torch.testing.assert_close(out_inj, ref_inj, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out_inj, pt_down[:, rank:].contiguous(), atol=2e-2, rtol=2e-2)

    graph.reset()


def test_sm121_pc_combine_down_rejects_unaligned_shared_projected():
    from ignition.preparation.compilation import compile_forward

    rows, hidden, rank, streams = 4096, 2560, 320, 4
    device = _require_sm121(rank)
    eps = 1e-6

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.25
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0
    down_w = torch.randn((rank + streams, streams * hidden), dtype=torch.bfloat16, device=device) * 0.05
    shared_gate = torch.randn((rows, 1), dtype=torch.bfloat16, device=device) * 0.5
    shared_proj_backing = torch.randn((rows * hidden + 1,), dtype=torch.bfloat16, device=device) * 0.5
    unaligned_proj = shared_proj_backing[1:].view(rows, hidden)
    assert unaligned_proj.data_ptr() % 16 != 0

    comb_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    nn_spec = warmup_tiled_combine_down_no_norm(
        state,
        block,
        inj,
        gain,
        down_w,
        comb_d,
        bot_d,
        eps=eps,
        has_next_injection=True,
        fuse_mlp=True,
    )

    with pytest.raises(ValueError, match="16-byte aligned shared_projected"):
        launch_tiled_combine_down_no_norm(
            state,
            block,
            inj,
            gain,
            down_w,
            spec=nn_spec,
            shared_projected=unaligned_proj,
            shared_gate=shared_gate,
        )

    if "PROD_NUM" in nn_spec[1]:
        # Intermediate aligned FakeTensor under compile_forward traces and runs cleanly.
        aligned_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        compiled_aligned = compile_forward(
            lambda: launch_tiled_combine_down_no_norm(
                state,
                block,
                inj,
                gain,
                down_w,
                spec=nn_spec,
                shared_projected=aligned_proj + 0.0,
                shared_gate=shared_gate,
            )
        )
        compiled_aligned()

        # Persistent unaligned view traces without FakeTensor data_ptr() failure,
        # then fails cleanly with ValueError inside _hc_combine_down_pc_splitn on concrete execution.
        with pytest.raises(ValueError, match="16-byte aligned shared_projected"):
            compiled_unaligned = compile_forward(
                lambda: launch_tiled_combine_down_no_norm(
                    state,
                    block,
                    inj,
                    gain,
                    down_w,
                    spec=nn_spec,
                    shared_projected=(shared_proj_backing + 0.0)[1:].view(rows, hidden),
                    shared_gate=shared_gate,
                )
            )
            compiled_unaligned()

    import triton
    # Also exercise compiled lockstep path unconditionally (strip PC keys when present).
    cn_grid, cn_opts, red_grid, red_opts, out_rows, expected_tokens = nn_spec
    if "PROD_NUM" in cn_opts:
        lockstep_opts = {
            k: v
            for k, v in cn_opts.items()
            if k not in ("PROD_NUM", "PROD_DEN", "N_SPLIT", "WINDOW", "launch_cooperative_grid")
        }
        lockstep_grid = (triton.cdiv(rows, lockstep_opts["BM"]) * 4, 1, 1)
        lockstep_red_opts = {**red_opts, "BM": 8}
        lockstep_red_grid = (triton.cdiv(rows, 8), 1, 1)
        lockstep_spec = (lockstep_grid, lockstep_opts, lockstep_red_grid, lockstep_red_opts, out_rows, expected_tokens)
    else:
        lockstep_spec = nn_spec
    with pytest.raises(ValueError, match="16-byte aligned shared_projected"):
        compiled_lockstep_unaligned = compile_forward(
            lambda: launch_tiled_combine_down_no_norm(
                state,
                block,
                inj,
                gain,
                down_w,
                spec=lockstep_spec,
                shared_projected=(shared_proj_backing + 0.0)[1:].view(rows, hidden),
                shared_gate=shared_gate,
            )
        )
        compiled_lockstep_unaligned()

    # Also exercise compiled normalized path (launch_tiled_combine_down) with persistent unaligned view.
    norm_d = torch.empty_like(state)
    norm_spec = warmup_tiled_combine_down(
        state,
        block,
        inj,
        gain,
        down_w,
        comb_d,
        norm_d,
        bot_d,
        eps=eps,
        has_next_injection=True,
        fuse_mlp=True,
        write_normalized=True,
    )
    with pytest.raises(ValueError, match="16-byte aligned shared_projected"):
        compiled_norm_unaligned = compile_forward(
            lambda: launch_tiled_combine_down(
                state,
                block,
                inj,
                gain,
                down_w,
                spec=norm_spec,
                shared_projected=(shared_proj_backing + 0.0)[1:].view(rows, hidden),
                shared_gate=shared_gate,
            )
        )
        compiled_norm_unaligned()

    # Standalone FakeTensorMode (without proxy tracing) must not touch data_ptr().
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.hyperconnection_combine import _validate_tiled_combine_down_launch
    with FakeTensorMode():
        f_state = torch.empty((rows, 4 * hidden), dtype=torch.bfloat16, device=device)
        f_block = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        f_inj = torch.empty((rows, 4), dtype=torch.bfloat16, device=device)
        f_gain = torch.empty((4 * hidden,), dtype=torch.float32, device=device)
        f_down = torch.empty((rank + 4, 4 * hidden), dtype=torch.bfloat16, device=device)
        f_proj = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        f_gate = torch.empty((rows, 1), dtype=torch.bfloat16, device=device)
        _validate_tiled_combine_down_launch(
            f_state,
            f_block,
            f_inj,
            f_gain,
            f_down,
            cn_options=lockstep_spec[1],
            red_options=lockstep_spec[3],
            out_rows=lockstep_spec[4],
            expected_tokens=lockstep_spec[5],
            shared_projected=f_proj,
            shared_gate=f_gate,
        )


def test_qwen38_tiled_combine_down_offset1_block_warmup_matches_aligned_proj_shared(monkeypatch) -> None:
    """Fused warmup with offset-1 block_output must still prewarm aligned PROJ_SHARED fallback."""
    import triton.compiler.compiler as triton_compiler
    from hyperflare_recipes.components import hyperconnection_combine as hc
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_tiled_combine_down_no_norm,
        warmup_tiled_combine_down_no_norm,
    )

    rows, hidden, rank, eps = 4096, 2560, 320, 1e-6
    device = _require_sm121(rank)
    torch.manual_seed(4172)
    state = torch.randn((rows, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block_backing = torch.randn((rows * hidden + 1,), dtype=torch.bfloat16, device=device) * 0.5
    offset1_block = block_backing[1:].view(rows, hidden)
    assert offset1_block.data_ptr() % 16 != 0
    aligned_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    assert aligned_proj.data_ptr() % 16 == 0
    inj = torch.randn((rows, 4), dtype=torch.bfloat16, device=device) * 0.5
    gain = torch.ones((4 * hidden,), dtype=torch.float32, device=device)
    down_w = torch.randn((rank + 4, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.1
    shared_gate = torch.randn((rows, 1), dtype=torch.bfloat16, device=device) * 0.5

    lockstep_jit = hc._combine_norm_down_tiled_split4_no_norm.fn
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx in lockstep_jit.device_caches:
        lockstep_jit.device_caches[dev_idx][0].clear()

    comb_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    spec = warmup_tiled_combine_down_no_norm(
        state,
        offset1_block,
        inj,
        gain,
        down_w,
        comb_d,
        bot_d,
        eps=eps,
        has_next_injection=True,
        fuse_mlp=True,
    )
    assert "PROD_NUM" in spec[1]
    assert len(lockstep_jit.device_caches[dev_idx][0]) == 1

    # Force late residency drop below 1 + n_split so _hc_combine_down_pc_splitn falls back to lockstep,
    # and fail immediately if lockstep JIT recompiles or lazily loads a module.
    monkeypatch.setattr(hc, "get_active_sm_count", lambda _dev: 2)
    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("late lockstep fallback triggered an unprepared Triton compile")
    def _forbid_init_handles(self):
        if self.module is None:
            raise AssertionError(f"uninitialized Triton kernel {self.name!r} loaded module on fallback")
    monkeypatch.setattr(lockstep_jit, "_do_compile", _forbid_compile)
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", _forbid_init_handles)
    comb, inv_rms, bot, next_inj = launch_tiled_combine_down_no_norm(
        state,
        offset1_block,
        inj,
        gain,
        down_w,
        spec=spec,
        shared_projected=aligned_proj,
        shared_gate=shared_gate,
    )
    torch.cuda.synchronize(device)
    assert len(lockstep_jit.device_caches[dev_idx][0]) == 1
    assert torch.isfinite(comb).all() and torch.isfinite(bot).all()


@pytest.mark.parametrize(
    "hidden,rank,n_split,clamped_grids",
    [
        (2560, 320, 3, (96, 88, 87, 80, 64, 44, 17, 4)),
        (2048, 256, 2, (96, 88, 87, 80, 64, 44, 15, 3)),
    ],
)
def test_sm121_pc_combine_down_runtime_clamped_grids_match_reference(
    monkeypatch: pytest.MonkeyPatch,
    hidden: int,
    rank: int,
    n_split: int,
    clamped_grids: tuple[int, ...],
):
    """Launching the same compiled SM121 PC cubin across clamped grid sizes down to 1 + n_split
    preserves 2-block/SM occupancy and bit-exact parity without deadlock or recompilation."""
    from b12x.preparation import get_active_sm_count
    from hyperflare_recipes.components import hyperconnection_combine as hc
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_tiled_combine_down,
        launch_tiled_combine_down_no_norm,
        warmup_tiled_combine_down,
        warmup_tiled_combine_down_no_norm,
    )

    device = _require_sm121(rank)
    active_sms = int(get_active_sm_count(device))
    if active_sms < 1 + n_split:
        pytest.skip(f"SM121 cooperative PC combine-down requires >= {1 + n_split} active SMs")

    rows, streams, eps = 4096, 4, 1e-6
    torch.manual_seed(5640 + hidden + rank)
    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.5
    gain = torch.ones((streams * hidden,), dtype=torch.float32, device=device)
    down_w = torch.randn((rank + streams, streams * hidden), dtype=torch.bfloat16, device=device) * 0.1
    comb_d = torch.empty_like(state)
    norm_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)

    ref_spec = warmup_tiled_combine_down(
        state, block, inj, gain, down_w, comb_d, norm_d, bot_d, eps=eps, has_next_injection=True
    )
    ref_comb, _ref_norm, ref_bot, ref_inj = launch_tiled_combine_down(
        state, block, inj, gain, down_w, spec=ref_spec
    )
    nn_spec = warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb_d, bot_d, eps=eps, has_next_injection=True
    )
    assert "PROD_NUM" in nn_spec[1]
    assert nn_spec[1]["N_SPLIT"] == n_split

    cn_opts = nn_spec[1]
    inv_rms = torch.empty((rows, streams), dtype=torch.float32, device=device)
    partial = torch.empty((rows, streams, rank + streams), dtype=torch.float32, device=device)
    flags = torch.zeros((cn_opts["WINDOW"],), dtype=torch.int32, device=device)
    pc_args = (
        state,
        block,
        block,
        inj,
        inj,
        gain,
        down_w,
        comb_d,
        inv_rms,
        partial,
        flags,
        rows,
        inj.stride(0),
        inj.stride(0),
    )
    compiled = hc.warmup_triton(
        hc._combine_norm_down_pc_splitn_no_norm.fn,
        pc_args,
        (1 + n_split, 1, 1),
        num_warps=hc._TILED_DOWN_NO_NORM_CONFIG.num_warps,
        num_stages=hc._TILED_DOWN_NO_NORM_CONFIG.num_stages,
        **cn_opts,
    )
    bps = hc._pc_compiled_blocks_per_sm(compiled)
    assert bps == 2, f"expected 2 blocks/SM occupancy for dynamic PC kernel, got {bps}"
    max_resident = bps * active_sms

    for g in clamped_grids:
        if g > max_resident:
            continue
        comb_d.fill_(float("nan"))
        inv_rms.fill_(float("nan"))
        partial.fill_(float("nan"))
        flags.zero_()
        compiled[(g, 1, 1)](*pc_args)
        bot_out = torch.full((rows, rank), float("nan"), dtype=torch.bfloat16, device=device)
        inj_out = torch.full((rows, streams), float("nan"), dtype=torch.bfloat16, device=device)
        hc._reduce_down_partial_silu_row1[nn_spec[2]](partial, bot_out, inj_out, rows, **nn_spec[3])
        torch.cuda.synchronize(device)
        assert torch.equal(comb_d, ref_comb), f"combined mismatch at clamped grid={g}"
        assert torch.equal(bot_out, ref_bot), f"bottleneck mismatch at clamped grid={g}"
        assert torch.equal(inj_out, ref_inj), f"next_injection mismatch at clamped grid={g}"

    def _forbid_pc_compile(*_args, **_kwargs):
        raise AssertionError("PC kernel recompiled when active_sms changed")

    monkeypatch.setattr(hc._combine_norm_down_pc_splitn_no_norm.fn, "_do_compile", _forbid_pc_compile)
    for sim_sms in dict.fromkeys((min(active_sms, 40), min(active_sms, 44), 1 + n_split)):
        monkeypatch.setattr(hc, "get_active_sm_count", lambda _dev, s=sim_sms: s)
        c, _ir, b, ni = launch_tiled_combine_down_no_norm(state, block, inj, gain, down_w, spec=nn_spec)
        torch.cuda.synchronize(device)
        assert torch.equal(c, ref_comb)
        assert torch.equal(b, ref_bot)
        assert ni is not None and torch.equal(ni, ref_inj)
