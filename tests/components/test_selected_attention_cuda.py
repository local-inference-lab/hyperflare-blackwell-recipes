# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared sparse GQA and region selection retain capture-stable b12x programs."""

import os

import pytest
import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.region_selection import PreparedRegionSelection
from hyperflare_recipes.components.selected_attention import PreparedSelectedAttention
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")


def check_graph(operation, output, arena, expected, *, arena_backing=None, **tolerance):
    operation()
    torch.testing.assert_close(output, expected, **tolerance)
    compiled = compile_forward(operation)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    baseline = output.clone()
    output.zero_()
    (arena.tensor if arena_backing is None else arena_backing).fill_(0x7f)
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    torch.testing.assert_close(output, baseline, atol=0, rtol=0)
    torch.testing.assert_close(output, expected, **tolerance)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("tokens", [3, 129])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_prepared_selected_attention(tokens, gated, kv_dtype, functional):
    torch.manual_seed(92)
    device = torch.device("cuda:0")
    q = torch.randn(tokens, 8, 192, device=device, dtype=torch.bfloat16)
    k = torch.randn(16, 128, 2, 192, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k, v = k.to(kv_dtype), v.to(kv_dtype)
    pages = torch.arange(16, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(tokens, device=device, dtype=torch.int32)
    positions = torch.full((tokens,), 2047, device=device, dtype=torch.int64)
    positions[-1] = -1
    selected = torch.full((tokens, 2, 4104), -1, device=device, dtype=torch.int32)
    selected[:, 0, :1024] = torch.arange(0, 2048, 2, device=device)
    selected[:, 1, :1024] = torch.arange(1, 2048, 2, device=device)
    output = torch.empty_like(q)
    gate = torch.randn(tokens, 24, device=device, dtype=torch.bfloat16)[:, 8:16] if gated else None
    expected = torch.zeros_like(output)
    for group in range(2):
        idx = selected[0, group, :1024].long()
        keys, values = (x.float().flatten(0, 1)[idx, group] for x in (k, v))
        scores = torch.einsum("thd,kd->thk", q[:, group * 4:(group + 1) * 4].float(), keys) * 192 ** -.5
        expected[:, group * 4:(group + 1) * 4] = torch.softmax(scores, -1) @ values
    expected[-1].zero_()
    if gate is not None:
        expected *= gate.sigmoid()[..., None]
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=True, compile_workers=0) as session:
        operation = PreparedSelectedAttention(q, k, v, pages, requests, positions, selected, output,
            session=session, workspace=arena, name="selected", output_gate=gate)
        session.freeze()
        arena.finalize()
        arena.freeze()
        if functional:
            attention = operation.functional(session=session)
            arena.release_preparation()
            def operation():
                return output.copy_(attention(q, pages, requests, positions, selected, output_gate=gate))
        check_graph(operation, output, arena, expected, rtol=.02, atol=.004)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("tokens", [1, 12, 67])
@pytest.mark.parametrize("first_region", [0, 511, 512, 600])
def test_prepared_region_selection(tokens, first_region, functional):
    torch.manual_seed(621)
    device = torch.device("cuda:0")
    groups, heads = 2, 4
    query = torch.randn(tokens, groups, heads, 256, device=device).to(torch.float8_e4m3fn)
    weights = torch.randn(tokens, groups, heads, device=device)
    weights[:, 0].zero_()
    cache = torch.randn(64, 16, 256, device=device).to(torch.float8_e4m3fn)
    m = Metadata.allocate(tokens, 1, 64, device)
    m.positions.copy_(torch.arange(tokens, device=device) * 8 + first_region * 8)
    m.lengths.fill_(8192)
    m.page_table.copy_(torch.arange(64, device=device))
    if tokens > 1:
        m.positions[-1] = -1
    output = torch.empty(tokens, groups, 512, dtype=torch.int32, device=device)
    expected = torch.full_like(output, -1)
    scores = (torch.einsum("tghd,kd->tghk", query.float(), cache.flatten(0, 1).float()).relu()
              * weights[..., None]).sum(2)
    for row in range(tokens):
        length = max(int(m.positions[row]) // 8, 0)
        for group in range(groups):
            ids = scores[row, group, :length].argsort(descending=True, stable=True)[:512].sort().values
            expected[row, group, :ids.numel()] = ids.int()
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=True, compile_workers=0) as session:
        operation = PreparedRegionSelection(query, weights, cache, m, output, ratio=8,
            session=session, workspace=arena, name="select")
        session.freeze()
        arena.finalize()
        arena.freeze()
        arena_backing = arena.tensor
        if functional:
            selector = operation.functional(session=session)
            assert selector.arguments is None and selector.scratch is None
            arena.release_preparation()

            def operation():
                return output.copy_(selector(query, weights, m))
        check_graph(operation, output, arena, expected, arena_backing=arena_backing, rtol=0, atol=0)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("gated", [False, True])
def test_prepared_selected_attention_fp8_block128_direct_tactic(monkeypatch, gated, functional):
    from dataclasses import replace as _replace
    from hyperflare_recipes.components import selected_attention as sa
    from hyperflare_recipes.components.native_operator import NativeConfig

    torch.manual_seed(93)
    device = torch.device("cuda:0")
    tokens, q_heads, kv_heads, head_dim = 256, 16, 1, 256
    num_pages, page_size, sel_width = 32, 64, 2048
    seq_len = num_pages * page_size

    # Calibrate unit-std attention scores with 3x-4x distinct block-128 and per-token
    # magnitudes so ignored QK (max_abs ~1.48) or swapped block-128 scales (max_abs ~3.94,
    # rms_err ~0.12) fail parity by >15x while valid FP8-TC stays within rms_err ~0.003.
    q = torch.randn(tokens, q_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_bf16 = torch.randn(num_pages, page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_bf16 = torch.randn_like(k_bf16)
    token_scale = torch.linspace(0.6, 1.6, seq_len, device=device, dtype=torch.float32).view(num_pages, page_size, 1, 1)
    k_bf16 = (k_bf16.float() * token_scale).to(torch.bfloat16)
    v_bf16 = (v_bf16.float() * token_scale).to(torch.bfloat16)
    k_bf16[..., :128] = (k_bf16[..., :128].float() * 0.4).to(torch.bfloat16)
    k_bf16[..., 128:] = (k_bf16[..., 128:].float() * 1.2).to(torch.bfloat16)
    v_bf16[..., :128] = (v_bf16[..., :128].float() * 0.4).to(torch.bfloat16)
    v_bf16[..., 128:] = (v_bf16[..., 128:].float() * 1.6).to(torch.bfloat16)

    def quant_block128(t):
        blk = t.float().view(num_pages, page_size, kv_heads, head_dim // 128, 128)
        sc = (blk.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
        q_fp8 = (blk / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view_as(t)
        return q_fp8.contiguous(), sc.contiguous()

    k_cache, k_scales = quant_block128(k_bf16)
    v_cache, v_scales = quant_block128(v_bf16)
    pages = torch.arange(num_pages, device=device, dtype=torch.int32)[None]

    requests = torch.zeros(tokens, device=device, dtype=torch.int32)
    positions = torch.full((tokens,), seq_len - 1, device=device, dtype=torch.int64)
    positions[-1] = -1
    selected = torch.arange(sel_width, device=device, dtype=torch.int32)[None].expand(tokens, sel_width).contiguous()
    output = torch.empty_like(q)
    gate = torch.randn(tokens, q_heads, device=device, dtype=torch.bfloat16) if gated else None

    k_deq = (k_cache.float().view(seq_len, kv_heads, 2, 128) * k_scales.view(seq_len, kv_heads, 2, 1)).view(seq_len, head_dim)
    v_deq = (v_cache.float().view(seq_len, kv_heads, 2, 128) * v_scales.view(seq_len, kv_heads, 2, 1)).view(seq_len, head_dim)
    scores = torch.einsum("thd,kd->thk", q.float(), k_deq) * (head_dim ** -0.5)
    expected = (torch.softmax(scores, -1) @ v_deq).to(torch.bfloat16)
    expected[-1].zero_()
    if gate is not None:
        expected = (expected.float() * gate.float().sigmoid()[..., None]).to(torch.bfloat16)
    assert expected[:-1, :, 128:].float().pow(2).mean().sqrt().item() > 0.05

    # 1) Verify autotune exposes (1, 2, True) on the prepared query and selects a legal tactic.
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=True, compile_workers=0) as session:
        operation = PreparedSelectedAttention(
            q, k_cache, v_cache, pages, requests, positions, selected, output,
            output_gate=gate, key_scales=k_scales, value_scales=v_scales,
            session=session, workspace=arena, name="selected_fp8_block128_auto",
        )
        assert operation.plan.query.supports_fp8_direct is True
        assert (1, 2, True) in sa._tactics(operation.plan.query)
        session.freeze()
        arena.finalize()
        arena.freeze()
        assert operation.plan.selection is not None
        assert operation.plan.selection.config.tactic in ((1, 4, False), (1, 2, False), (1, 1, False), (1, 2, True))

    # 2) Deterministically force (1, 2, True) so FP8-TC parity, scratch poisoning, and
    #    CUDAGraph replay are always verified regardless of host GPU autotune winner.
    monkeypatch.setattr(
        sa,
        "CONTRACT",
        _replace(sa.CONTRACT, default_config=lambda _q, _d=None: NativeConfig((1, 2, True))),
    )
    output_fp8 = torch.empty_like(q)
    arena_fp8 = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        operation = PreparedSelectedAttention(
            q, k_cache, v_cache, pages, requests, positions, selected, output_fp8,
            output_gate=gate, key_scales=k_scales, value_scales=v_scales,
            session=session, workspace=arena_fp8, name="selected_fp8_block128_forced",
        )
        session.freeze()
        arena_fp8.finalize()
        arena_fp8.freeze()
        assert operation.plan.selection is not None
        assert operation.plan.selection.config.tactic == (1, 2, True)
        if functional:
            attention = operation.functional(session=session)
            arena_fp8.release_preparation()
            def run_op():
                return output_fp8.copy_(attention(q, pages, requests, positions, selected, output_gate=gate))
        else:
            run_op = operation
        check_graph(run_op, output_fp8, arena_fp8, expected, rtol=0.05, atol=0.10)
        rms_err = (output_fp8[:-1].float() - expected[:-1].float()).pow(2).mean().sqrt().item()
        cos = torch.nn.functional.cosine_similarity(
            output_fp8[:-1].float().flatten(), expected[:-1].float().flatten(), dim=0
        ).item()
        assert rms_err < 0.01, f"rms_err={rms_err}"
        assert cos > 0.998, f"cos={cos}"


@pytest.mark.parametrize("tokens", [64, 96, 128])
@pytest.mark.parametrize("q_heads", [16, 8])
def test_prepared_selected_attention_m64_to_128_direct_fp8_autotune_and_zero_scratch(
    monkeypatch, tokens, q_heads
):
    """M=64..128 fp8_block128 exposes direct FP8-TC alongside split tactics, preserves split default, and frees scratch when direct is selected."""
    from dataclasses import replace as _replace

    from hyperflare_recipes.components import selected_attention as sa
    from hyperflare_recipes.components.native_operator import NativeConfig

    device = torch.device("cuda")
    torch.manual_seed(300 + tokens + q_heads)
    kv_heads, head_dim, page_size, num_pages, sel_width = 1, 256, 64, 32, 2048
    seq_len = page_size * num_pages

    q = torch.randn(tokens, q_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_bf16 = torch.randn(num_pages, page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_bf16 = torch.randn(num_pages, page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_bf16[..., :128] = (k_bf16[..., :128].float() * 0.5).to(torch.bfloat16)
    k_bf16[..., 128:] = (k_bf16[..., 128:].float() * 1.5).to(torch.bfloat16)
    v_bf16[..., :128] = (v_bf16[..., :128].float() * 0.4).to(torch.bfloat16)
    v_bf16[..., 128:] = (v_bf16[..., 128:].float() * 1.6).to(torch.bfloat16)

    def quant_block128(t):
        blk = t.float().view(num_pages, page_size, kv_heads, head_dim // 128, 128)
        sc = (blk.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
        q_fp8 = (blk / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view_as(t)
        return q_fp8.contiguous(), sc.contiguous()

    k_cache, k_scales = quant_block128(k_bf16)
    v_cache, v_scales = quant_block128(v_bf16)
    pages = torch.arange(num_pages, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(tokens, device=device, dtype=torch.int32)
    positions = torch.full((tokens,), seq_len - 1, device=device, dtype=torch.int64)
    positions[-1] = -1
    selected = torch.arange(sel_width, device=device, dtype=torch.int32)[None].expand(tokens, sel_width).contiguous()

    k_deq = (k_cache.float().view(seq_len, kv_heads, 2, 128) * k_scales.view(seq_len, kv_heads, 2, 1)).view(seq_len, head_dim)
    v_deq = (v_cache.float().view(seq_len, kv_heads, 2, 128) * v_scales.view(seq_len, kv_heads, 2, 1)).view(seq_len, head_dim)
    scores = torch.einsum("thd,kd->thk", q.float(), k_deq) * (head_dim ** -0.5)
    expected = (torch.softmax(scores, -1) @ v_deq).to(torch.bfloat16)
    expected[-1].zero_()

    # 1) autotune=False must keep the existing split default (4, 2, False).
    output_default = torch.empty_like(q)
    arena_default = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        op_default = PreparedSelectedAttention(
            q, k_cache, v_cache, pages, requests, positions, selected, output_default,
            key_scales=k_scales, value_scales=v_scales,
            session=session, workspace=arena_default, name=f"sel_m{tokens}_h{q_heads}_default",
        )
        assert op_default.plan.query.direct is False
        assert op_default.plan.query.allows_direct is True
        assert op_default.plan.query.supports_fp8_direct is True
        assert (1, 2, True) in sa._tactics(op_default.plan.query)
        session.freeze()
        arena_default.finalize()
        arena_default.freeze()
        assert op_default.plan.selection.config.tactic == (4, 2, False)
        assert op_default.plan.scratch_specs()[0].nbytes > 0

    # 2) autotune=True evaluates both split and direct tactics and picks a legal winner.
    output_auto = torch.empty_like(q)
    arena_auto = ScratchArena(device)
    with PreparationSession(device=device, autotune=True, compile_workers=0) as session:
        op_auto = PreparedSelectedAttention(
            q, k_cache, v_cache, pages, requests, positions, selected, output_auto,
            key_scales=k_scales, value_scales=v_scales,
            session=session, workspace=arena_auto, name=f"sel_m{tokens}_h{q_heads}_auto",
        )
        session.freeze()
        arena_auto.finalize()
        arena_auto.freeze()
        chosen = op_auto.plan.selection.config.tactic
        assert chosen in sa._tactics(op_auto.plan.query)
        if chosen[0] == 1:
            assert op_auto.plan.scratch_specs()[0].nbytes == 1
        check_graph(op_auto, output_auto, arena_auto, expected, rtol=0.05, atol=0.10)

    # 3) Deterministically force (1, 2, True) to verify zero scratch and FP8-TC CUDAGraph parity.
    monkeypatch.setattr(
        sa,
        "CONTRACT",
        _replace(sa.CONTRACT, default_config=lambda _q, _d=None: NativeConfig((1, 2, True))),
    )
    output_fp8 = torch.empty_like(q)
    arena_fp8 = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        op_fp8 = PreparedSelectedAttention(
            q, k_cache, v_cache, pages, requests, positions, selected, output_fp8,
            key_scales=k_scales, value_scales=v_scales,
            session=session, workspace=arena_fp8, name=f"sel_m{tokens}_h{q_heads}_fp8",
        )
        session.freeze()
        arena_fp8.finalize()
        arena_fp8.freeze()
        assert op_fp8.plan.selection.config.tactic == (1, 2, True)
        assert op_fp8.plan.scratch_specs()[0].nbytes == 1
        check_graph(op_fp8, output_fp8, arena_fp8, expected, rtol=0.05, atol=0.10)
        rms_err = (output_fp8[:-1].float() - expected[:-1].float()).pow(2).mean().sqrt().item()
        cos = torch.nn.functional.cosine_similarity(
            output_fp8[:-1].float().flatten(), expected[:-1].float().flatten(), dim=0
        ).item()
        assert rms_err < 0.01, f"rms_err={rms_err}"
        assert cos > 0.998, f"cos={cos}"
