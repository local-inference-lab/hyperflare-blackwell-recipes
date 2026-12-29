# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for DeepSeek-V4.1 prefill scratch and PeerStorage reductions.

Covers:
1. In-place Engram residual mix custom ops (``flare::engram_mix_inplace``,
   ``flare::engram_mix_blocks4_inplace``, ``flare::fused_post_engram_mix_blocks4_inplace``),
   capability/tensor-contract guards, ``torch.compile`` AOTAutograd functionalization,
   and ``PreparedEngram`` ``inplace=True`` / default non-mutating / fallback contracts
   across ``mix``, ``mix_half``, ``mix_half_from_post``, and ``__call__``.
2. Per-half resident Engram projection (``PreparedEngram.__init__`` building
   ``projection_half`` + ``project_gathered_half`` dispatch) when
   ``use_projection_gather=False``.
3. ``compact_oneshot`` on TP4 MXFP4 and ``compact_oneshot`` + ``rs_only_dma`` on
   TP2/TP3 TrellisMX (with ``world=4`` kept ``rs_only_dma=False`` for 5-slot ring safety),
   plus ``bootstrap._collective_runtimes`` compact sizing when ``has_dma_prefill=True``.
4. Opt-in SM120 CUDA parity tests (``FLARE_RUN_CUDA_TESTS=1``) at ``hidden=5120`` covering
   CuTe, Triton, aliased ``OUT == STATE``, fused post-mix, and ``torch.compile``.
"""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import bootstrap, decoder, engram as engram_mod
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy


_RUN_CUDA = bool(
    os.environ.get("FLARE_RUN_CUDA_TESTS", "") in ("1", "true", "TRUE")
    and torch.cuda.is_available()
)


def _independent_engram_mix_reference(
    state: torch.Tensor,
    projected: torch.Tensor,
    norm_weight: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Independent per-stream PyTorch reference built on ``F.rms_norm``."""
    tokens = state.shape[0]
    hidden = state.shape[1] // 4
    h = state.reshape(tokens, 4, hidden).float()
    proj = projected.reshape(tokens, 5, hidden).float()
    w = norm_weight.reshape(4, hidden).float()
    v = proj[:, 4, :]
    out_streams = []
    scale = hidden**-0.5
    for stream_id in range(4):
        h_norm = F.rms_norm(h[:, stream_id, :], (hidden,), w[stream_id], eps=eps)
        k_norm = F.rms_norm(proj[:, stream_id, :], (hidden,), None, eps=eps)
        dot = (h_norm * k_norm).sum(dim=-1) * scale
        gate = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp_min(1.0e-6)))
        if mask is not None:
            gate = torch.where(mask, gate, torch.zeros_like(gate))
        out_streams.append(h[:, stream_id, :] + gate.unsqueeze(-1) * v)
    return torch.stack(out_streams, dim=1).to(state.dtype).reshape(tokens, 4 * hidden)


def _fake_run_engram_mix(state_2d, projected, norm_weight, *, eps, plan, out, token_mask):
    out.copy_(_independent_engram_mix_reference(state_2d, projected, norm_weight, token_mask, float(eps)))
    return out


# ---------------------------------------------------------------------------
# 1. In-place Engram custom ops, contract guards, and functionalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_mask", [False, True])
def test_engram_mix_inplace_op_matches_reference_and_mutates_in_place(use_mask: bool):
    torch.manual_seed(7)
    tokens, hidden, eps = 12, 64, 1.0e-6
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16) * 0.5
    projected = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.5
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.3 + 1.0
    mask = None
    if use_mask:
        mask = torch.ones((tokens,), dtype=torch.bool)
        mask[::3] = False

    expected = _independent_engram_mix_reference(state_src, projected, norm_w, mask, eps)
    state_ip = state_src.clone()
    orig_ptr = state_ip.data_ptr()
    engram_mod._engram_mix_inplace_op(state_ip, projected, norm_w, mask, eps)

    assert state_ip.data_ptr() == orig_ptr
    torch.testing.assert_close(state_ip, expected, rtol=0, atol=1e-2)

    # Zero-token invocation is a clean no-op.
    empty_state = torch.empty((0, 4 * hidden), dtype=torch.bfloat16)
    empty_proj = torch.empty((0, 5 * hidden), dtype=torch.bfloat16)
    engram_mod._engram_mix_inplace_op(empty_state, empty_proj, norm_w, None, eps)

    # Non-contiguous and FP32 direct callers fall back cleanly via _engram_mix_flat_cpu.
    wide_state = torch.randn((tokens, 4 * hidden + 8), dtype=torch.float32)
    nc_state = wide_state[:, : 4 * hidden]
    assert not nc_state.is_contiguous()
    nc_expected = _independent_engram_mix_reference(nc_state.clone(), projected.float(), norm_w, mask, eps)
    engram_mod._engram_mix_inplace_op(nc_state, projected.float(), norm_w, mask, eps)
    torch.testing.assert_close(nc_state, nc_expected, rtol=1e-5, atol=1e-5)

    # Shape contract errors fail explicitly.
    with pytest.raises(ValueError, match="projected must have shape"):
        engram_mod._engram_mix_inplace_op(state_ip, projected[:, :-1], norm_w, mask, eps)
    with pytest.raises(ValueError, match="mask must be 1D bool"):
        engram_mod._engram_mix_inplace_op(state_ip, projected, norm_w, torch.ones((tokens,), dtype=torch.int32), eps)


def test_engram_mix_blocks4_inplace_matches_out_of_place_and_mutates_in_place():
    torch.manual_seed(11)
    tokens, hidden, eps = 10, 64, 1.0e-6
    block_out = (5 * hidden) // 4
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16) * 0.5
    blocks = tuple(torch.randn((tokens, block_out), dtype=torch.bfloat16) * 0.5 for _ in range(4))
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.25 + 1.0
    mask = torch.ones((tokens,), dtype=torch.bool)
    mask[-2:] = False

    out_oop = engram_mod._engram_mix_blocks4(
        state_src, blocks, norm_w, mask, eps=eps, use_cute=False, inplace=False
    )
    assert out_oop is not state_src
    state_ip = state_src.clone()
    orig_ptr = state_ip.data_ptr()
    out_ip = engram_mod._engram_mix_blocks4(
        state_ip, blocks, norm_w, mask, eps=eps, use_cute=False, inplace=True
    )

    assert out_ip is state_ip
    assert out_ip.data_ptr() == orig_ptr
    assert torch.equal(out_ip, out_oop)

    # Non-BF16 / non-contiguous inputs to _engram_mix_blocks4(..., inplace=True) fall back out-of-place cleanly.
    fp32_state = state_src.float()
    fp32_before = fp32_state.clone()
    fp32_blocks = tuple(b.float() for b in blocks)
    out_fp32 = engram_mod._engram_mix_blocks4(
        fp32_state, fp32_blocks, norm_w, mask, eps=eps, use_cute=False, inplace=True
    )
    assert out_fp32 is not fp32_state
    assert torch.equal(fp32_state, fp32_before)

    # Non-contiguous direct call to _engram_mix_blocks4_inplace_op falls back cleanly.
    wide_state = torch.randn((tokens, 4 * hidden + 4), dtype=torch.bfloat16)
    wide_state[:, : 4 * hidden].copy_(state_src)
    nc_state = wide_state[:, : 4 * hidden]
    assert not nc_state.is_contiguous()
    engram_mod._engram_mix_blocks4_inplace_op(
        nc_state, blocks[0], blocks[1], blocks[2], blocks[3], norm_w, mask, eps, False, 0
    )
    assert torch.equal(nc_state, out_oop)


def test_engram_mix_inplace_torch_compile_aot_eager_functionalization():
    """Verify AOTAutograd functionalization of mutates_args on 3D .view(rows, -1) inputs."""
    torch.manual_seed(17)
    tokens, hidden, eps = 8, 64, 1.0e-6
    block_out = (5 * hidden) // 4
    src_3d = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16) * 0.4
    proj = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.4
    blocks = tuple(proj[:, i * block_out : (i + 1) * block_out].contiguous() for i in range(4))
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.2 + 1.0
    mask = torch.ones((tokens,), dtype=torch.bool)
    mask[0] = False

    expected = _independent_engram_mix_reference(src_3d.view(tokens, -1), proj, norm_w, mask, eps).view_as(src_3d)

    def flat_fn(s, p, w, m):
        engram_mod._engram_mix_inplace_op(s.view(s.shape[0], -1), p, w, m, eps, False, 0)
        return s

    def blocks4_fn(s, b0, b1, b2, b3, w, m):
        engram_mod._engram_mix_blocks4_inplace_op(s.view(s.shape[0], -1), b0, b1, b2, b3, w, m, eps, False, 0)
        return s

    compiled_flat = torch.compile(flat_fn, backend="aot_eager", fullgraph=True)
    compiled_b4 = torch.compile(blocks4_fn, backend="aot_eager", fullgraph=True)

    for _ in range(2):
        s1 = src_3d.clone()
        p1 = s1.data_ptr()
        r1 = compiled_flat(s1, proj, norm_w, mask)
        assert r1 is s1 and r1.data_ptr() == p1
        torch.testing.assert_close(r1, expected, rtol=0, atol=1e-2)

        s2 = src_3d.clone()
        p2 = s2.data_ptr()
        r2 = compiled_b4(s2, blocks[0], blocks[1], blocks[2], blocks[3], norm_w, mask)
        assert r2 is s2 and r2.data_ptr() == p2
        torch.testing.assert_close(r2, expected, rtol=0, atol=1e-2)


def test_b12x_cute_engram_fn_capability_guards_and_plan_resolution(monkeypatch: pytest.MonkeyPatch):
    # Invalid arguments are rejected before importing b12x.
    assert engram_mod._b12x_cute_engram_fn("unknown_kernel") is None
    assert engram_mod._b12x_cute_engram_fn("engram_mix", streams=2) is None
    assert engram_mod._b12x_cute_engram_fn("engram_mix", dtype=torch.float32) is None
    assert engram_mod._b12x_cute_engram_fn("engram_mix", hidden_size=0) is None

    from b12x.norm import hyperconnection as hc_mod
    from b12x.norm.hyperconnection import _cute as hc_cute_mod

    # When hyperconnection.is_supported() is False, all CuTe lookups fail closed to None.
    monkeypatch.setattr(hc_mod, "is_supported", lambda device=None: False)
    for name in ("engram_mix", "engram_mix_blocks4", "fused_post_engram_mix_blocks4"):
        assert engram_mod._b12x_cute_engram_fn(name, hidden_size=5120, dtype=torch.bfloat16) is None

    # When is_supported() is True, blocks4 and fused_post still require their supports_* predicates.
    monkeypatch.setattr(hc_mod, "is_supported", lambda device=None: True)
    monkeypatch.setattr(hc_mod, "supports_engram_mix_blocks4", lambda **kw: False)
    monkeypatch.setattr(hc_mod, "supports_fused_post_engram_mix_blocks4", lambda **kw: False)
    assert engram_mod._b12x_cute_engram_fn("engram_mix", hidden_size=5120, dtype=torch.bfloat16) is hc_cute_mod.engram_mix
    assert engram_mod._b12x_cute_engram_fn("engram_mix_blocks4", hidden_size=5120, dtype=torch.bfloat16) is None
    assert (
        engram_mod._b12x_cute_engram_fn("fused_post_engram_mix_blocks4", hidden_size=5120, dtype=torch.bfloat16)
        is None
    )

    # Re-enabling supports_* restores dispatch.
    monkeypatch.setattr(hc_mod, "supports_engram_mix_blocks4", lambda **kw: True)
    monkeypatch.setattr(hc_mod, "supports_fused_post_engram_mix_blocks4", lambda **kw: True)
    assert (
        engram_mod._b12x_cute_engram_fn("engram_mix_blocks4", hidden_size=5120, dtype=torch.bfloat16)
        is hc_cute_mod.engram_mix_blocks4
    )
    assert (
        engram_mod._b12x_cute_engram_fn("fused_post_engram_mix_blocks4", hidden_size=5120, dtype=torch.bfloat16)
        is hc_cute_mod.fused_post_engram_mix_blocks4
    )

    # _resolve_hyperconnection_plan checks operation, eps, mask, geometry, and token capacity.
    import b12x.preparation.types as prep_types

    fake_state = SimpleNamespace(
        query=SimpleNamespace(operation="engram_mix", eps=1e-6, token_mask=True),
        caps=SimpleNamespace(streams=4, hidden_size=5120, max_tokens=2048),
        launch=lambda *a, **kw: None,
    )
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda h: ("plan", h))
    monkeypatch.setattr(prep_types, "require_prepared", lambda p, cid, dev: fake_state)

    dev = torch.device("cpu")
    assert engram_mod._resolve_hyperconnection_plan(0, operation="engram_mix", device=dev, tokens=64, hidden=5120, has_mask=True, eps=1e-6) is None
    assert engram_mod._resolve_hyperconnection_plan(42, operation="engram_mix", device=dev, tokens=64, hidden=5120, has_mask=True, eps=1e-6) is fake_state
    assert engram_mod._resolve_hyperconnection_plan(42, operation="engram_mix_blocks4", device=dev, tokens=64, hidden=5120, has_mask=True, eps=1e-6) is None
    assert engram_mod._resolve_hyperconnection_plan(42, operation="engram_mix", device=dev, tokens=64, hidden=5120, has_mask=False, eps=1e-6) is None
    assert engram_mod._resolve_hyperconnection_plan(42, operation="engram_mix", device=dev, tokens=4096, hidden=5120, has_mask=True, eps=1e-6) is None
    assert engram_mod._resolve_hyperconnection_plan(42, operation="engram_mix", device=dev, tokens=64, hidden=5120, has_mask=True, eps=1e-5) is None

    # _fused_post_engram_mix_blocks4_inplace_op rejects non-CUDA tensors explicitly.
    t_bf16 = torch.zeros((4, 64), dtype=torch.bfloat16)
    r_bf16 = torch.zeros((4, 4, 64), dtype=torch.bfloat16)
    p_f32 = torch.zeros((4, 4), dtype=torch.float32)
    c_f32 = torch.zeros((4, 4, 4), dtype=torch.float32)
    blk = torch.zeros((4, 80), dtype=torch.bfloat16)
    nw = torch.ones((256,), dtype=torch.float32)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        engram_mod._fused_post_engram_mix_blocks4_inplace_op(
            t_bf16, r_bf16, p_f32, c_f32, blk, blk, blk, blk, nw, None, 1e-6
        )


def test_prepared_engram_mix_and_mix_half_inplace_contract_and_fallback(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(19)
    tokens, hidden, eps = 8, 64, 1.0e-6
    eng = object.__new__(engram_mod.PreparedEngram)
    eng.row_shard_indices = torch.arange(tokens, dtype=torch.long)
    eng.norm_weight = torch.randn((4 * hidden,), dtype=torch.float32) * 0.2 + 1.0
    eng.eps = eps
    eng.mix_plan = None
    eng.mix_blocks4_plan = None
    eng.use_cute_engram_mix = False
    eng.use_cute_blocks4_mix = False
    eng.supports_fused_post_mix_half = False
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32),
        token_ids=torch.arange(tokens, dtype=torch.int32),
    )
    meta.positions[-1] = -1

    oop_calls: list[tuple[int, torch.dtype]] = []

    def tracking_run_engram_mix(state_2d, projected, norm_weight, *, eps, plan, out, token_mask):
        oop_calls.append((state_2d.shape[0], state_2d.dtype))
        return _fake_run_engram_mix(state_2d, projected, norm_weight, eps=eps, plan=plan, out=out, token_mask=token_mask)

    monkeypatch.setattr(engram_mod.hyperconnection, "run_engram_mix", tracking_run_engram_mix)

    src = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16) * 0.4
    proj = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.4
    mask = (meta.positions >= 0) & (meta.token_ids < 129280)
    expected = _independent_engram_mix_reference(src.view(tokens, -1), proj, eng.norm_weight, mask, eps).view_as(src)

    # Default inplace=False preserves input untouched and allocates a new output via run_engram_mix.
    src_oop = src.clone()
    res_oop = eng.mix(src_oop, proj, meta)
    assert res_oop is not src_oop
    assert torch.equal(src_oop, src)
    assert oop_calls == [(tokens, torch.bfloat16)]
    torch.testing.assert_close(res_oop, expected, rtol=0, atol=1e-2)

    # inplace=True mutates contiguous BF16 input directly without invoking run_engram_mix.
    oop_calls.clear()
    src_ip = src.clone()
    res_ip = eng.mix(src_ip, proj, meta, inplace=True)
    assert res_ip is src_ip
    assert oop_calls == []
    torch.testing.assert_close(res_ip, expected, rtol=0, atol=1e-2)

    # inplace=True fallback on non-contiguous source leaves input intact and falls back to out-of-place.
    wide_buf = torch.randn((tokens, 4, hidden + 4), dtype=torch.bfloat16)
    wide_buf[:, :, :hidden].copy_(src)
    nc_src = wide_buf[:, :, :hidden]
    assert not nc_src.is_contiguous()
    nc_before = nc_src.clone()
    res_nc = eng.mix(nc_src, proj, meta, inplace=True)
    assert res_nc is not nc_src
    assert torch.equal(nc_src, nc_before)
    assert oop_calls == [(tokens, torch.bfloat16)]
    torch.testing.assert_close(res_nc, expected, rtol=0, atol=1e-2)

    # inplace=True fallback on non-BF16 source leaves input intact and falls back to out-of-place.
    oop_calls.clear()
    fp32_src = src.float()
    fp32_before = fp32_src.clone()
    res_fp32 = eng.mix(fp32_src, proj.float(), meta, inplace=True)
    assert res_fp32 is not fp32_src
    assert torch.equal(fp32_src, fp32_before)
    assert oop_calls == [(tokens, torch.float32)]

    # inplace=True fallback on non-contiguous projected leaves input intact.
    oop_calls.clear()
    wide_proj = torch.randn((tokens, 5 * hidden + 4), dtype=torch.bfloat16)
    wide_proj[:, : 5 * hidden].copy_(proj)
    nc_proj = wide_proj[:, : 5 * hidden]
    assert not nc_proj.is_contiguous()
    src_keep = src.clone()
    res_nc_proj = eng.mix(src_keep, nc_proj, meta, inplace=True)
    assert res_nc_proj is not src_keep
    assert torch.equal(src_keep, src)
    assert oop_calls == [(tokens, torch.bfloat16)]

    # mix_half: default inplace=False is non-mutating; inplace=True mutates each half directly.
    half = tokens // 2
    for half_idx in (0, 1):
        sl = slice(0, half) if half_idx == 0 else slice(half, tokens)
        oop_calls.clear()
        h_oop = src[sl].clone()
        h_res_oop = eng.mix_half(h_oop, proj[sl], meta, half_idx, inplace=False)
        assert h_res_oop is not h_oop
        assert torch.equal(h_oop, src[sl])
        assert oop_calls == [(half, torch.bfloat16)]

        oop_calls.clear()
        h_in = src[sl].clone()
        h_res = eng.mix_half(h_in, proj[sl], meta, half_idx, inplace=True)
        assert h_res is h_in
        assert oop_calls == []
        torch.testing.assert_close(h_res, expected[sl], rtol=0, atol=1e-2)

    # mix_half_from_post falls back to fallback_post + mix_half(..., inplace=True) when fused op is unsupported.
    fallback_seen: list[int] = []

    def fake_post(mlp_out, prev_res, prev_post, prev_comb):
        fallback_seen.append(mlp_out.shape[0])
        return prev_res.clone()

    post_out = eng.mix_half_from_post(
        torch.zeros((half, hidden), dtype=torch.bfloat16),
        src[:half].clone(),
        torch.ones((half, 4), dtype=torch.float32),
        torch.eye(4, dtype=torch.float32).expand(half, 4, 4).contiguous(),
        proj[:half],
        meta,
        0,
        fallback_post=fake_post,
        inplace=True,
    )
    assert fallback_seen == [half]
    torch.testing.assert_close(post_out, expected[:half], rtol=0, atol=1e-2)


def test_prepared_engram_call_inplace_unchunked_projected_and_chunked(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(23)
    tokens, hidden, eps = 8, 64, 1.0e-6
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32),
        token_ids=torch.arange(tokens, dtype=torch.int32),
    )
    meta.positions[-1] = -1
    mask = (meta.positions >= 0) & (meta.token_ids < 129280)

    src = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16) * 0.4
    proj = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16) * 0.4
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32) * 0.2 + 1.0
    expected = _independent_engram_mix_reference(src.view(tokens, -1), proj, norm_w, mask, eps).view_as(src)

    oop_calls: list[int] = []

    def tracking_run_engram_mix(state_2d, projected, norm_weight, *, eps, plan, out, token_mask):
        oop_calls.append(state_2d.shape[0])
        return _fake_run_engram_mix(state_2d, projected, norm_weight, eps=eps, plan=plan, out=out, token_mask=token_mask)

    monkeypatch.setattr(engram_mod.hyperconnection, "run_engram_mix", tracking_run_engram_mix)

    def _make_engram(*, chunked: bool):
        eng = object.__new__(engram_mod.PreparedEngram)
        eng.row_shard_indices = None
        eng.norm_weight = norm_w
        eng.eps = eps
        eng.mix_plan = None
        eng.mix_blocks4_plan = None
        eng.use_cute_engram_mix = False
        eng.use_cute_blocks4_mix = False
        eng.use_all_gather = False
        eng.sharded = False
        eng.chunked = chunked
        eng.bounds = ((0, 4), (4, 8)) if chunked else ((0, tokens),)
        eng.lookup_local = lambda s, m: proj
        eng.projection = lambda sub: sub
        return eng

    # 1. Precomputed projected= path (inplace=False vs inplace=True).
    eng_single = _make_engram(chunked=False)
    s_oop = src.clone()
    r_oop = eng_single(s_oop, meta, projected=proj, inplace=False)
    assert r_oop is not s_oop and torch.equal(s_oop, src) and oop_calls == [tokens]
    torch.testing.assert_close(r_oop, expected, rtol=0, atol=1e-2)

    oop_calls.clear()
    s_ip = src.clone()
    r_ip = eng_single(s_ip, meta, projected=proj, inplace=True)
    assert r_ip is s_ip and oop_calls == []
    torch.testing.assert_close(r_ip, expected, rtol=0, atol=1e-2)

    # 2. Unchunked lookup + project path (inplace=False vs inplace=True).
    oop_calls.clear()
    s_u_oop = src.clone()
    r_u_oop = eng_single(s_u_oop, meta, inplace=False)
    assert r_u_oop is not s_u_oop and torch.equal(s_u_oop, src) and oop_calls == [tokens]

    oop_calls.clear()
    s_u_ip = src.clone()
    r_u_ip = eng_single(s_u_ip, meta, inplace=True)
    assert r_u_ip is s_u_ip and oop_calls == []
    torch.testing.assert_close(r_u_ip, expected, rtol=0, atol=1e-2)

    # 3. Chunked path: inplace=False allocates per chunk; inplace=True mutates source in place;
    #    non-BF16 inplace=True falls back out-of-place cleanly.
    eng_chunked = _make_engram(chunked=True)
    oop_calls.clear()
    s_c_oop = src.clone()
    r_c_oop = eng_chunked(s_c_oop, meta, inplace=False)
    assert r_c_oop is not s_c_oop and torch.equal(s_c_oop, src) and oop_calls == [4, 4]
    torch.testing.assert_close(r_c_oop, expected, rtol=0, atol=1e-2)

    oop_calls.clear()
    s_c_ip = src.clone()
    ptr_c = s_c_ip.data_ptr()
    r_c_ip = eng_chunked(s_c_ip, meta, inplace=True)
    assert r_c_ip is s_c_ip and r_c_ip.data_ptr() == ptr_c and oop_calls == []
    torch.testing.assert_close(r_c_ip, expected, rtol=0, atol=1e-2)

    oop_calls.clear()
    s_c_fp32 = src.float()
    s_c_fp32_before = s_c_fp32.clone()
    r_c_fp32 = eng_chunked(s_c_fp32, meta, inplace=True)
    assert r_c_fp32 is not s_c_fp32 and torch.equal(s_c_fp32, s_c_fp32_before) and oop_calls == [4, 4]


# ---------------------------------------------------------------------------
# 2. PreparedEngram.__init__ projection_half construction & dispatch
# ---------------------------------------------------------------------------


def test_prepared_engram_init_builds_projection_half_for_resident_row_shard(monkeypatch: pytest.MonkeyPatch):
    from b12x.comm import pcie

    proj_records: list[dict[str, object]] = []

    class FakeLookup:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeAllToAll:
        @staticmethod
        def fits(*args, **kwargs):
            return True

        def __init__(self, src, dst, **kwargs):
            self.src = src
            self.dst = dst

        def functional(self, **kwargs):
            return self

    class FakeAllGather:
        def __init__(self, src, dst, **kwargs):
            self.src = src
            self.dst = dst

        def functional(self, **kwargs):
            return self

    class FakeGatherShards:
        def __init__(self, src, dst, **kwargs):
            self.src = src
            self.dst = dst

        def functional(self, **kwargs):
            return self

    class FakeQuantizedProjection:
        def __init__(self, inp, weight, out, *, name="", example_role=None, **kwargs):
            self.record = {
                "name": name,
                "example_role": example_role,
                "in_shape": tuple(inp.shape),
                "out_shape": tuple(out.shape),
                "weight": weight,
            }
            proj_records.append(self.record)

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            return x.new_ones((x.shape[0], self.record["out_shape"][1]))

    class FakeDmaRuntime:
        def __init__(self, world_size: int):
            self.world_size = world_size
            self.shard_capacity = 4096 * 6144
            self.max_bytes = 256 << 20

        def all_to_all(self, *args, **kwargs):
            pass

    monkeypatch.setattr(pcie, "DmaAllReduce", FakeDmaRuntime)
    monkeypatch.setattr(engram_mod, "PreparedEngramLookup", FakeLookup)
    monkeypatch.setattr(engram_mod, "PreparedAllToAll", FakeAllToAll)
    monkeypatch.setattr(engram_mod, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(engram_mod, "PreparedGatherShards", FakeGatherShards)
    monkeypatch.setattr(engram_mod, "QuantizedProjection", FakeQuantizedProjection)
    monkeypatch.setattr(
        engram_mod.hyperconnection,
        "plan",
        lambda caps, *, invocation: SimpleNamespace(handle=123, request=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(engram_mod, "declare", lambda session, reqs: None)

    world = 4
    local_cols = 6144 // world
    proj_full_weight = object()
    weights = {
        "projection_full": proj_full_weight,
        "projection": object(),
        "weight": torch.ones((4, 5120), dtype=torch.float32),
    }
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    dma_rt = FakeDmaRuntime(world)
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
    )

    def _build(tokens: int, row_shard):
        proj_records.clear()
        tables = SimpleNamespace(
            columns=torch.arange(0, local_cols, dtype=torch.int64),
            shard=TensorParallelShard(0, world),
            inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, 24 // world), dtype=torch.int64))},
            token_map=(0, 1),
            geometry=object(),
            readiness_runtime=None,
        )
        scratch = engram_mod.EngramScratch.allocate(tokens, "cpu", world=world)
        src = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        out = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        meta = Metadata.allocate(tokens, 1, 10, "cpu")
        return engram_mod.PreparedEngram(
            1,
            weights,
            tables,
            src,
            out,
            meta,
            pool,
            scratch=scratch,
            session=None,
            name="test_eng",
            workspace=None,
            runtime=dma_rt,
            gather_runtime=dma_rt,
            row_shard=row_shard,
            policy=pol_tp4,
        )

    # shard_rows=256 and 2 * shard_rows == mix_tokens (512) -> projection_half created sharing weight by reference.
    eng_half = _build(tokens=2048, row_shard=(0, 1024, 256))
    assert eng_half.use_projection_gather is False
    assert eng_half.projection_half is not None
    half_recs = [r for r in proj_records if r["example_role"] == "engram.projection_half"]
    assert len(half_recs) == 1
    assert half_recs[0]["name"] == "test_eng.projection_half"
    assert half_recs[0]["in_shape"] == (256, 6144)
    assert half_recs[0]["out_shape"] == (256, 25600)
    assert half_recs[0]["weight"] is proj_full_weight
    out_half = eng_half.project_gathered_half(torch.zeros((256, 6144), dtype=torch.bfloat16))
    assert out_half.shape == (256, 25600)

    # shard_rows=128 < 256 -> projection_half is not created.
    eng_small = _build(tokens=1024, row_shard=(0, 512, 128))
    assert eng_small.projection_half is None

    # row_shard=None -> projection_half is not created.
    eng_unsharded = _build(tokens=1024, row_shard=None)
    assert eng_unsharded.projection_half is None


def test_prepared_engram_project_gathered_half_dispatch():
    eng = object.__new__(engram_mod.PreparedEngram)
    eng.projection_half = None
    eng.use_projection_gather = False

    with pytest.raises(RuntimeError, match="half-chunk Engram projection"):
        eng.project_gathered_half(torch.zeros((4, 8)))

    seen = []
    eng.projection_half = lambda x, **kw: (seen.append((tuple(x.shape), kw)), x + 1.0)[1]
    inp = torch.ones((4, 8))
    out = eng.project_gathered_half(inp)
    assert torch.equal(out, inp + 1.0)
    assert seen == [((4, 8), {})]

    # use_projection_gather=True forwards rank_bufs / weight_chunks cleanly.
    eng.use_projection_gather = True
    seen.clear()
    eng.project_gathered_half(inp, rank_bufs="rb")
    eng.project_gathered_half(inp, proj_weight_chunks="wc")
    assert seen == [((4, 8), {"rank_bufs": "rb"}), ((4, 8), {"weight_chunks": "wc"})]


@pytest.mark.parametrize(
    ("mode", "has_engram", "supports_inplace", "expected_kw"),
    [
        ("prefill", True, True, {"inplace": True}),
        ("prefill", True, False, {}),
        ("prefill", False, True, {}),
        ("decode", True, True, {}),
        ("verify", True, True, {}),
        ("draft", True, True, {}),
    ],
)
def test_prepared_layer_engram_inplace_kw_only_active_in_prefill(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    has_engram: bool,
    supports_inplace: bool,
    expected_kw: dict[str, bool],
):
    """Exercise real PreparedLayer.__init__ to verify _engram_inplace_kw is strictly prefill-only."""
    rows = 16
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    def component(*args, **kwargs):
        return Component()

    class FakePreparedEngram:
        def __init__(self, *args, **kwargs):
            self.row_shard = None
            self.supports_inplace_mix = supports_inplace

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "PreparedAllReduce",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
    ):
        monkeypatch.setattr(decoder, name, component)
    monkeypatch.setattr(decoder, "PreparedEngram", FakePreparedEngram)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", component)

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    weights = SimpleNamespace(
        engram=object() if has_engram else None,
        attention=None,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    layer = decoder.PreparedLayer(
        1,
        weights,
        None,
        scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4),
        mode=mode,
        runtime=None,
        coordinator=None,
        session=object(),
        name="layer1",
        workspace=SimpleNamespace(overlap=False),
        carry=False,
        defer_post=True,
    )
    assert layer._engram_inplace_kw == expected_kw


# ---------------------------------------------------------------------------
# 3. Policy matrix & collective runtime compact oneshot sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world", "chunk", "trellismx", "expect_compact", "expect_rs_only", "expect_non_ar_max"),
    [
        (4, 16384, False, True, False, 2048),  # TP4 MXFP4: compact_oneshot ON, rs_only OFF (5-slot ring)
        (3, 18432, False, True, True, 1024),   # TP3 MXFP4: preserved
        (3, 12288, True, True, True, 1024),    # TP3 TrellisMX: compact_oneshot + rs_only_dma ON
        (2, 8192, True, True, True, 1024),     # TP2 TrellisMX: compact_oneshot + rs_only_dma ON
        (4, 16384, True, True, False, 2048),   # TP4 TrellisMX: compact_oneshot ON, rs_only OFF
        (1, 8192, True, False, False, 2048),   # TP1 TrellisMX: unsharded
    ],
)
def test_compact_oneshot_and_rs_only_dma_policy_matrix(
    world: int,
    chunk: int,
    trellismx: bool,
    expect_compact: bool,
    expect_rs_only: bool,
    expect_non_ar_max: int,
):
    sharded = world > 1
    pol = DeepSeek41TP3Policy.resolve(
        world_size=world,
        prefill_chunk_size=chunk,
        row_shard_prefill=sharded,
        row_shard_attention=sharded,
        trellismx=trellismx,
    )
    assert pol.memory.compact_oneshot is expect_compact
    assert pol.prefill.rs_only_dma is expect_rs_only
    assert pol.prefill.non_ar_packed_prefill_max_tokens == expect_non_ar_max


def test_collective_runtimes_compact_oneshot_works_on_tp4_without_rs_only_dma(monkeypatch: pytest.MonkeyPatch):
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    params = replace(
        RECIPE.parameters,
        prefill_chunk=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_prefill_world_sizes=(2, 3, 4),
    )
    cfg = bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=params,
        policy=pol_tp4,
    )
    assert cfg.pcie_all_reduce_tokens >= 512

    seen_ar_tokens: list[int] = []
    seen_dma_ar_capable: list[bool] = []

    monkeypatch.setattr(
        bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, *, max_tokens, hidden_size, ipc=None: (
            seen_ar_tokens.append(int(max_tokens)) or SimpleNamespace(max_tokens=max_tokens)
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, *, max_tokens, hidden_size, ipc=None, **kw: (
            seen_dma_ar_capable.append(True) or SimpleNamespace(max_tokens=max_tokens, all_reduce_capable=True)
        ),
    )
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: SimpleNamespace())

    coord = SimpleNamespace(spans_hosts=False)
    core_storage = SimpleNamespace(peer_storage=None)
    bootstrap._collective_runtimes(
        cfg, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )

    # With persistent_decode enabled at max_tokens=128 on TP=4 (2-shot RS+AG), the
    # oneshot buffer floors to 6 * 128 = 768 tokens for 3 disjoint Lamport banks.
    assert seen_ar_tokens == [6 * pol_tp4.decode.persistent_decode_max_tokens]
    assert seen_dma_ar_capable == [True]

    # Without persistent_decode, compact_oneshot shrinks to ENGRAM_SINGLE_CHUNK_DECODE_TOKENS.
    seen_ar_tokens.clear()
    seen_dma_ar_capable.clear()
    pol_tp4_no_pd = replace(pol_tp4, decode=replace(pol_tp4.decode, persistent_decode=False))
    cfg_no_pd = bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=params,
        policy=pol_tp4_no_pd,
    )
    bootstrap._collective_runtimes(
        cfg_no_pd, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens == [bootstrap.ENGRAM_SINGLE_CHUNK_DECODE_TOKENS]
    assert seen_dma_ar_capable == [True]

    # prompt_logprobs=True must stay conservative and use config.pcie_all_reduce_tokens.
    seen_ar_tokens.clear()
    pl_on = replace(params.prompt_logprobs, enabled=True) if params.prompt_logprobs is not None else SimpleNamespace(enabled=True)
    cfg_pl = replace(cfg_no_pd, parameters=replace(params, prompt_logprobs=pl_on))
    bootstrap._collective_runtimes(
        cfg_pl, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens == [max(cfg_pl.pcie_all_reduce_tokens, bootstrap.ENGRAM_SINGLE_CHUNK_DECODE_TOKENS)]


def test_collective_runtimes_compact_oneshot_3bank_floor_across_tp2_tp3_tp4(
    monkeypatch: pytest.MonkeyPatch,
):
    """compact_oneshot preserves 3 disjoint Lamport banks for persistent_decode across TP=2, TP=3, and TP=4."""
    seen_ar_tokens: list[int] = []
    monkeypatch.setattr(
        bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, *, max_tokens, hidden_size, ipc=None: (
            seen_ar_tokens.append(int(max_tokens)) or SimpleNamespace(max_tokens=max_tokens)
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "_dma_all_reduce_capable_target",
        lambda: ("wrapper", lambda *a, **kw: SimpleNamespace()),
    )
    monkeypatch.setattr(bootstrap, "create_dma_all_reduce_runtime", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: SimpleNamespace())

    coord = SimpleNamespace(spans_hosts=False)
    core_storage = SimpleNamespace(peer_storage=None)
    base_params = replace(
        RECIPE.parameters,
        row_shard_prefill=True,
        row_shard_attention=True,
        row_shard_prefill_world_sizes=(2, 3, 4),
    )

    # TP=2 TrellisMX (1-shot, 1 region/bank): 3 * 1 * 128 = 384 tokens.
    pol_tp2 = DeepSeek41TP3Policy.resolve(
        world_size=2, prefill_chunk_size=8192, row_shard_prefill=True, row_shard_attention=True, trellismx=True
    )
    cfg_tp2 = bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=replace(base_params, prefill_chunk=8192),
        policy=pol_tp2,
        trellismx_sidecar_sha256="a" * 64,
    )
    bootstrap._collective_runtimes(
        cfg_tp2, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens[-1] == 384

    # TP=3 resident (2-shot RS+AG, 2 regions/bank): 3 * 2 * 128 = 768 tokens.
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3, prefill_chunk_size=18432, row_shard_prefill=True, row_shard_attention=True
    )
    cfg_tp3 = bootstrap.PreparationConfig(
        devices=(0, 1, 2),
        parameters=replace(base_params, prefill_chunk=18432),
        policy=pol_tp3,
    )
    bootstrap._collective_runtimes(
        cfg_tp3, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens[-1] == 768

    # Non-bucket capacity 80 aligns to compile bucket 96 -> 3 * 2 * 96 = 576 tokens on TP=3.
    pol_tp3_80 = replace(pol_tp3, decode=replace(pol_tp3.decode, persistent_decode_max_tokens=80))
    cfg_tp3_80 = bootstrap.PreparationConfig(
        devices=(0, 1, 2),
        parameters=replace(base_params, prefill_chunk=18432),
        policy=pol_tp3_80,
    )
    bootstrap._collective_runtimes(
        cfg_tp3_80, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens[-1] == 576

    # TP=4 resident (2-shot RS+AG, 2 regions/bank): 3 * 2 * 128 = 768 tokens.
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4, prefill_chunk_size=16384, row_shard_prefill=True, row_shard_attention=True
    )
    cfg_tp4 = bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(base_params, prefill_chunk=16384),
        policy=pol_tp4,
    )
    bootstrap._collective_runtimes(
        cfg_tp4, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    assert seen_ar_tokens[-1] == 768

    # Low-concurrency non-speculative export (max_concurrency=8, draft_tokens=0) bounds the
    # 3-bank floor to compile_max_tokens_bucket(8, 3)=8 -> 3 * 2 * 8 = 48 (avoiding 768).
    from ignition.parameters import SpeculationParameters

    low_conc_params = replace(
        base_params,
        max_concurrency=8,
        prefill_chunk=18432,
        speculation=SpeculationParameters(draft_tokens=0),
    )
    cfg_tp3_low = bootstrap.PreparationConfig(
        devices=(0, 1, 2),
        parameters=low_conc_params,
        policy=pol_tp3,
    )
    bootstrap._collective_runtimes(
        cfg_tp3_low, None, torch.device("cpu"), coordinator=coord, core_storage=core_storage, verification_samples=1
    )
    expected_low = (
        bootstrap.ENGRAM_SINGLE_CHUNK_DECODE_TOKENS
        if pol_tp3.memory.engram_single_chunk_decode
        else 128
    )
    assert seen_ar_tokens[-1] == expected_low
    assert seen_ar_tokens[-1] < 768


def test_plain_prefill_dynamic_live_rows_threshold_preserves_twoshot_at_256(
    monkeypatch: pytest.MonkeyPatch,
):
    """Plain prefill reductions keep live-row trimming at <=128 and >4 MiB non-DMA, while 256 (2.50 MiB) stays off."""
    from hyperflare_recipes.recipes.deepseek41 import decoder as decoder_mod

    prefill_on = SimpleNamespace(chunked_live_rows_ar=True)
    prefill_off = SimpleNamespace(chunked_live_rows_ar=False)
    oneshot_rt = SimpleNamespace(algorithm="oneshot")
    dma_rt = SimpleNamespace(algorithm="dma")

    monkeypatch.setattr(decoder_mod, "_is_dma_runtime", lambda rt: rt is dma_rt)
    assert decoder_mod._bf16_twoshot_max_bytes() == 4 * 1024 * 1024

    def _eval(tokens: int, *, runtime=oneshot_rt, prefill_pol=prefill_on, mode="prefill",
              use_plain_reduce=True, use_padded_dma=False, use_ffn_fused_mhc=False, has_live_counts=True) -> bool:
        return decoder_mod._should_use_dynamic_live_rows(
            mode=mode,
            tokens=tokens,
            hidden_size=5120,
            element_size=2,
            runtime=runtime,
            prefill_pol=prefill_pol,
            use_plain_reduce=use_plain_reduce,
            use_padded_dma=use_padded_dma,
            use_ffn_fused_mhc=use_ffn_fused_mhc,
            has_live_counts=has_live_counts,
        )

    # tokens <= 128 always enable dynamic live-row trimming regardless of chunked_live_rows_ar.
    assert _eval(64) is True
    assert _eval(128) is True
    assert _eval(128, prefill_pol=prefill_off) is True

    # 256 tokens (2.50 MiB <= 4 MiB) disables dynamic live rows so PCIeTwoShotBF16 stays eligible.
    assert _eval(256) is False

    # 512 tokens (5.00 MiB > 4 MiB) and non-DMA 768 tokens (7.50 MiB > 4 MiB) restore live-row trimming.
    assert _eval(512) is True
    assert _eval(768) is True

    # DMA runtime or chunked_live_rows_ar=False disables >128 live-row trimming.
    assert _eval(512, runtime=dma_rt) is False
    assert _eval(768, runtime=dma_rt) is False
    assert _eval(512, prefill_pol=prefill_off) is False
    assert _eval(768, prefill_pol=prefill_off) is False

    # Existing guards remain fail-closed.
    assert _eval(128, mode="decode") is False
    assert _eval(512, mode="decode") is False
    assert _eval(128, use_plain_reduce=False) is False
    assert _eval(128, use_padded_dma=True) is False
    assert _eval(128, use_ffn_fused_mhc=True) is False
    assert _eval(128, has_live_counts=False) is False

    # Custom BF16_TWOSHOT_TP3_MAX_BYTES export from b12x overrides the default ceiling.
    import b12x.comm.pcie.pcie_allreduce as ar_mod

    monkeypatch.setattr(ar_mod, "BF16_TWOSHOT_TP3_MAX_BYTES", 6 * 1024 * 1024)
    assert decoder_mod._bf16_twoshot_max_bytes() == 6 * 1024 * 1024
    assert _eval(512) is False
    assert _eval(768) is True

    # Single-rank PreparedAllReduce keeps dynamic_live_rows=False even when has_live_rows=True.
    from hyperflare_recipes.components.collectives import PreparedAllReduce

    src = torch.zeros((512, 5120), dtype=torch.bfloat16)
    dst = torch.zeros((512, 5120), dtype=torch.bfloat16)
    single_ar = PreparedAllReduce(
        src, dst, runtime=None, coordinator=None, session=None, name="test.single", has_live_rows=True
    )
    assert single_ar.dynamic_live_rows is False


# ---------------------------------------------------------------------------
# 4. Opt-in SM120 CUDA parity tests (FLARE_RUN_CUDA_TESTS=1) at hidden=5120
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
@pytest.mark.parametrize("use_mask", [False, True])
def test_cuda_engram_mix_inplace_triton_and_cute_parity(use_mask: bool):
    from b12x.norm import hyperconnection
    from b12x.preparation import PreparationSession

    torch.manual_seed(31)
    device = torch.device("cuda:0")
    tokens, hidden, eps = 64, 5120, 1.0e-6
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.4
    projected = torch.randn((tokens, 5 * hidden), dtype=torch.bfloat16, device=device) * 0.4
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32, device=device) * 0.25 + 1.0
    mask = None
    if use_mask:
        mask = torch.ones((tokens,), dtype=torch.bool, device=device)
        mask[::5] = False

    plan = hyperconnection.plan(
        hyperconnection.Caps(device=device, max_tokens=tokens, hidden_size=hidden),
        invocation={"operation": "engram_mix", "eps": eps, "token_mask": use_mask},
    )
    session = PreparationSession()
    out_ref = torch.empty_like(state_src)
    session.prepare(
        (
            plan.request(
                name="test.engram_mix",
                prepare_call=lambda st: engram_mod.PreparedCall(
                    run=lambda: st.launch(
                        state_src, projected, norm_w, state_src if mask is None else mask, out_ref, eps=eps
                    )
                ),
            ),
        )
    )
    hyperconnection.run_engram_mix(
        state_src, projected, norm_w, eps=eps, plan=plan, out=out_ref, token_mask=mask
    )

    # 1. Prepared plan CuTe in-place path.
    s_plan = state_src.clone()
    ptr_plan = s_plan.data_ptr()
    engram_mod._engram_mix_inplace_op(s_plan, projected, norm_w, mask, eps, True, int(plan.handle))
    assert s_plan.data_ptr() == ptr_plan
    assert torch.equal(s_plan, out_ref)

    # 2. Direct CuTe in-place path (plan_handle=0, use_cute=True).
    s_cute = state_src.clone()
    ptr_cute = s_cute.data_ptr()
    engram_mod._engram_mix_inplace_op(s_cute, projected, norm_w, mask, eps, True, 0)
    assert s_cute.data_ptr() == ptr_cute
    assert torch.equal(s_cute, out_ref)

    # 3. Triton flat in-place fallback path (use_cute=False).
    s_triton = state_src.clone()
    ptr_triton = s_triton.data_ptr()
    engram_mod._engram_mix_inplace_op(s_triton, projected, norm_w, mask, eps, False, 0)
    assert s_triton.data_ptr() == ptr_triton
    torch.testing.assert_close(s_triton, out_ref, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
@pytest.mark.parametrize("use_mask", [False, True])
def test_cuda_engram_mix_blocks4_inplace_triton_and_cute_parity(use_mask: bool):
    from b12x.norm import hyperconnection
    from b12x.preparation import PreparationSession

    torch.manual_seed(37)
    device = torch.device("cuda:0")
    tokens, hidden, block_out, eps = 64, 5120, 6400, 1.0e-6
    state_src = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.4
    blocks = tuple(torch.randn((tokens, block_out), dtype=torch.bfloat16, device=device) * 0.4 for _ in range(4))
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32, device=device) * 0.25 + 1.0
    mask = None
    if use_mask:
        mask = torch.ones((tokens,), dtype=torch.bool, device=device)
        mask[::7] = False

    plan = hyperconnection.plan(
        hyperconnection.Caps(device=device, max_tokens=tokens, hidden_size=hidden),
        invocation={"operation": "engram_mix_blocks4", "eps": eps, "token_mask": use_mask},
    )
    session = PreparationSession()
    out_ref = torch.empty_like(state_src)
    session.prepare(
        (
            plan.request(
                name="test.engram_mix_blocks4",
                prepare_call=lambda st: engram_mod.PreparedCall(
                    run=lambda: st.launch(
                        state_src, blocks[0], blocks[1], blocks[2], blocks[3],
                        norm_w, state_src if mask is None else mask, out_ref, eps=eps,
                    )
                ),
            ),
        )
    )
    hyperconnection.engram_mix_blocks4(
        state_src, blocks[0], blocks[1], blocks[2], blocks[3], norm_w,
        eps=eps, out=out_ref, token_mask=mask, streams=4, plan=plan,
    )

    # 1. Prepared plan CuTe in-place path.
    s_plan = state_src.clone()
    ptr_plan = s_plan.data_ptr()
    out_plan = engram_mod._engram_mix_blocks4(
        s_plan, blocks, norm_w, mask, eps=eps, plan=plan, use_cute=True, inplace=True
    )
    assert out_plan is s_plan and out_plan.data_ptr() == ptr_plan
    assert torch.equal(out_plan, out_ref)

    # 2. Direct CuTe in-place path (plan=None, use_cute=True).
    s_cute = state_src.clone()
    ptr_cute = s_cute.data_ptr()
    out_cute = engram_mod._engram_mix_blocks4(
        s_cute, blocks, norm_w, mask, eps=eps, plan=None, use_cute=True, inplace=True
    )
    assert out_cute is s_cute and out_cute.data_ptr() == ptr_cute
    assert torch.equal(out_cute, out_ref)

    # 3. Aliased OUT == STATE Triton blocks4 in-place path (use_cute=False).
    s_triton = state_src.clone()
    ptr_triton = s_triton.data_ptr()
    out_triton = engram_mod._engram_mix_blocks4(
        s_triton, blocks, norm_w, mask, eps=eps, plan=None, use_cute=False, inplace=True
    )
    assert out_triton is s_triton and out_triton.data_ptr() == ptr_triton
    torch.testing.assert_close(out_triton, out_ref, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
def test_cuda_fused_post_and_torch_compile_engram_mix_inplace_parity():
    from b12x.norm import hyperconnection
    from b12x.preparation import PreparationSession

    torch.manual_seed(43)
    device = torch.device("cuda:0")
    tokens, hidden, block_out, eps = 64, 5120, 6400, 1.0e-6
    half = tokens // 2
    x = torch.randn((half, hidden), dtype=torch.bfloat16, device=device) * 0.4
    prev_res = torch.randn((half, 4, hidden), dtype=torch.bfloat16, device=device) * 0.4
    prev_post = torch.randn((half, 4), dtype=torch.float32, device=device) * 0.3
    prev_comb = torch.randn((half, 4, 4), dtype=torch.float32, device=device) * 0.2
    blocks = tuple(torch.randn((half, block_out), dtype=torch.bfloat16, device=device) * 0.4 for _ in range(4))
    proj_flat = torch.cat(blocks, dim=1).contiguous()
    norm_w = torch.randn((4 * hidden,), dtype=torch.float32, device=device) * 0.25 + 1.0
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int32, device=device),
        token_ids=torch.arange(tokens, dtype=torch.int32, device=device),
    )
    meta.positions[0] = -1

    mix_plan = hyperconnection.plan(
        hyperconnection.Caps(device=device, max_tokens=tokens, hidden_size=hidden),
        invocation={"operation": "engram_mix", "eps": eps, "token_mask": True},
    )
    b4_plan = hyperconnection.plan(
        hyperconnection.Caps(device=device, max_tokens=half, hidden_size=hidden),
        invocation={"operation": "engram_mix_blocks4", "eps": eps, "token_mask": True},
    )
    mask_half = (meta.positions[:half] >= 0) & (meta.token_ids[:half] < 129280)
    session = PreparationSession()
    tmp_out = torch.empty((half, 4 * hidden), dtype=torch.bfloat16, device=device)
    session.prepare(
        (
            mix_plan.request(
                name="test.compile_mix",
                prepare_call=lambda st: engram_mod.PreparedCall(
                    run=lambda: st.launch(prev_res.view(half, -1), proj_flat, norm_w, mask_half, tmp_out, eps=eps)
                ),
            ),
            b4_plan.request(
                name="test.compile_b4",
                prepare_call=lambda st: engram_mod.PreparedCall(
                    run=lambda: st.launch(
                        prev_res.view(half, -1), blocks[0], blocks[1], blocks[2], blocks[3],
                        norm_w, mask_half, tmp_out, eps=eps,
                    )
                ),
            ),
        )
    )

    eng = object.__new__(engram_mod.PreparedEngram)
    eng.row_shard_indices = torch.arange(tokens, dtype=torch.long, device=device)
    eng.norm_weight = norm_w
    eng.eps = eps
    eng.mix_plan = mix_plan
    eng.mix_blocks4_plan = b4_plan
    eng.use_cute_engram_mix = True
    eng.use_cute_blocks4_mix = True
    eng.supports_fused_post_mix_half = (
        engram_mod._b12x_cute_engram_fn(
            "fused_post_engram_mix_blocks4", streams=4, hidden_size=hidden, dtype=torch.bfloat16, device=device
        )
        is not None
    )

    # 1. torch.compile(fullgraph=True) on mix_half(..., inplace=True) flat and blocks4.
    ref_flat = eng.mix_half(prev_res.clone(), proj_flat, meta, 0, inplace=False)
    ref_b4 = eng.mix_half(prev_res.clone(), blocks, meta, 0, inplace=False)

    compiled_flat = torch.compile(lambda s, p: eng.mix_half(s, p, meta, 0, inplace=True), fullgraph=True)
    compiled_b4 = torch.compile(
        lambda s, b0, b1, b2, b3: eng.mix_half(s, (b0, b1, b2, b3), meta, 0, inplace=True), fullgraph=True
    )
    for _ in range(3):
        sf = prev_res.clone()
        pf = sf.data_ptr()
        rf = compiled_flat(sf, proj_flat)
        assert rf is sf and rf.data_ptr() == pf
        assert torch.equal(rf, ref_flat)

        sb = prev_res.clone()
        pb = sb.data_ptr()
        rb = compiled_b4(sb, blocks[0], blocks[1], blocks[2], blocks[3])
        assert rb is sb and rb.data_ptr() == pb
        assert torch.equal(rb, ref_b4)

    # 2. Fused post + engram mix blocks4 in-place parity under eager & torch.compile.
    if eng.supports_fused_post_mix_half and hasattr(torch.ops.b12x, "hyperconnection_fused_post_engram_mix_blocks4"):
        ref_post = eng.mix_half_from_post(
            x, prev_res.clone(), prev_post, prev_comb, blocks, meta, 0,
            fallback_post=lambda *a: (_ for _ in ()).throw(AssertionError("unexpected fallback")),
            inplace=False,
        )
        compiled_post = torch.compile(
            lambda x_in, r_in, p_in, c_in, b0, b1, b2, b3: eng.mix_half_from_post(
                x_in, r_in, p_in, c_in, (b0, b1, b2, b3), meta, 0,
                fallback_post=lambda *a: (_ for _ in ()).throw(AssertionError("unexpected fallback")),
                inplace=True,
            ),
            fullgraph=True,
        )
        for _ in range(3):
            sr = prev_res.clone()
            pr = sr.data_ptr()
            rr = compiled_post(x, sr, prev_post, prev_comb, blocks[0], blocks[1], blocks[2], blocks[3])
            assert rr is sr and rr.data_ptr() == pr
            assert torch.equal(rr, ref_post)
