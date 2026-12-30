# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, autotuning, Inductor, and CUDAGraph tests for PreparedTetherCrossAttention."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import PreparationSession
from hyperflare_recipes.components import tether as tether_mod
from hyperflare_recipes.components.tether import (
    PreparedTetherCrossAttention,
    _tether_q_norm_partial_rope_kernel,
)
from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from ignition.preparation.scratch import ScratchArena

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)


def _config(**overrides) -> TetherConfig:
    raw = dict(
        model_type="qwen4_tether",
        tether_version=4,
        hidden_size=2048,
        hc_count=4,
        vocab_size=248320,
        d_draft=2048,
        intermediate_size=4096,
        num_draft_layers=5,
        self_num_heads=16,
        self_head_dim=128,
        use_gdn_state_readout=True,
        target_kv_layer_ids=[11, 19, 27, 35, 39],
        target_gdn_layer_ids=[10, 18, 26, 34, 38],
        use_trilinear_selector=True,
        use_dynamic_conv=True,
        use_ple_ngram=True,
        kv_window_size=1024,
        kv_sink_tokens=16,
    )
    raw.update(overrides)
    return TetherConfig.from_dict(
        raw,
        target_hidden=G.hidden_size,
        target_vocabulary=G.vocab_size,
        target_hc_count=G.hc_count,
        target_qsa_layers=G.qsa_layers,
        target_gdn_layers=G.gdn_layers,
        target_kv_heads=G.num_key_value_heads,
        target_head_dim=G.head_dim,
        target_gdn_k_heads=G.linear_num_key_heads,
        target_gdn_v_heads=G.linear_num_value_heads,
    )


def _identity_weights(device: torch.device):
    eye = torch.eye(2048, dtype=torch.bfloat16, device=device)
    return SimpleNamespace(
        ctx_q_norm=torch.zeros((256,), dtype=torch.bfloat16, device=device),
        ctx_q_proj=eye,
        ctx_o_proj=eye,
    )


def _reference_cross_attention(
    normed: torch.Tensor,
    q_norm_w: torch.Tensor,
    inv_freq: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    before: torch.Tensor,
    active: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    *,
    batch: int,
    k_blk: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    window: int,
    sink: int,
    num_kv_pages: int,
) -> torch.Tensor:
    group = q_heads // kv_heads
    m_q = group * k_blk
    q_g = torch.empty((batch, kv_heads, m_q, head_dim), dtype=torch.bfloat16, device=normed.device)
    _tether_q_norm_partial_rope_kernel[(batch * k_blk, q_heads)](
        normed,
        q_norm_w,
        inv_freq,
        before,
        before,
        q_g,
        1e-6,
        k_blk,
        q_heads,
        kv_heads,
        head_dim,
        32,
        False,
        num_warps=4,
    )
    page_size = int(k_cache.shape[1])
    ks = float(k_descale.item())
    vs = float(v_descale.item())
    out = torch.zeros((batch, k_blk, q_heads, head_dim), dtype=torch.float32, device=normed.device)
    for b in range(batch):
        if not bool(active[b].item()):
            continue
        anc = max(int(before[b].item()) - 1, 0)
        actual_len = min(window, anc + 1)
        offs = torch.arange(actual_len, device=normed.device, dtype=torch.int64)
        if sink > 0:
            seq_pos = torch.where((anc >= window) & (offs >= sink), anc - (window - 1) + offs, offs)
        else:
            seq_pos = torch.where(torch.full_like(offs, anc >= window), anc - (window - 1) + offs, offs)
        blk_num = (seq_pos // page_size).clamp_max(page_table.shape[1] - 1)
        blk_off = seq_pos % page_size
        phys = page_table[b, blk_num].long()
        valid = (phys >= 0) & (phys < num_kv_pages)
        if not bool(valid.any().item()):
            continue
        idx_p = phys[valid]
        idx_o = blk_off[valid]
        key_rows = k_cache[idx_p, idx_o].float().transpose(0, 1)
        val_rows = v_cache[idx_p, idx_o].float().transpose(0, 1)
        scores = (q_g[b].float() @ key_rows.transpose(-1, -2)) * (ks * (head_dim ** -0.5))
        probs = scores.bfloat16().float().softmax(-1)
        ctx = (probs @ val_rows) * vs
        out[b] = ctx.view(q_heads, k_blk, head_dim).transpose(0, 1)
    return out.reshape(batch * k_blk, q_heads * head_dim)


@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_prepared_tether_cross_attention_parity_all_splits(splits, kv_dtype, monkeypatch):
    torch.manual_seed(123 + splits)
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = _config()
    batch, k_blk, page_size = 4, 7, 64
    weights = _identity_weights(device)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32, device=device) / cfg.rotary_dim))
    k_descale = torch.tensor([0.5], dtype=torch.float32, device=device)
    v_descale = torch.tensor([1.25], dtype=torch.float32, device=device)

    # Declare with 1-page cache (mirroring qwen38/bootstrap.py), then rebind to 21 pages.
    init_k = torch.zeros((1, page_size, 2, 256), dtype=kv_dtype, device=device)
    init_v = torch.zeros_like(init_k)
    monkeypatch.setattr(tether_mod, "_tether_default_kv_splits", lambda q, d: splits)
    with PreparationSession(device=device, autotune=False) as session:
        workspace = ScratchArena(device)
        op = PreparedTetherCrossAttention(
            weights,
            SimpleNamespace(main_k_cache=init_k, main_v_cache=init_v),
            k_descale,
            v_descale,
            cfg,
            batch=batch,
            k_blk=k_blk,
            inv_freq=inv_freq,
            max_cache_pages=21,
            examples={},
            session=session,
            name=f"tether.parity.s{splits}",
            workspace=workspace,
        )
        workspace.finalize()

        assert op.splits == splits
        full_k = (torch.randn((21, page_size, 2, 256), device=device) * 0.5).to(kv_dtype)
        full_v = (torch.randn((21, page_size, 2, 256), device=device) * 0.5).to(kv_dtype)
        op.rebind_pages_for_preparation(SimpleNamespace(main_k_cache=full_k, main_v_cache=full_v))

        # Non-16-aligned page_table width (19 columns) tests do_not_specialize on bt_cols/bt_stride_b.
        page_table = torch.arange(19, device=device, dtype=torch.int32).expand(batch, -1).clone()
        page_table[0, 0], page_table[0, 2], page_table[0, 8] = -1, 0, 21
        page_table[1].fill_(-1)
        before = torch.tensor([1101, 63, 1, 204], dtype=torch.int64, device=device)
        active = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)
        normed = torch.randn((batch * k_blk, 2048), dtype=torch.bfloat16, device=device)

        actual = op(normed, page_table=page_table, before=before, active=active, rotary_offsets=None)
        expected = _reference_cross_attention(
            normed,
            weights.ctx_q_norm,
            inv_freq,
            full_k,
            full_v,
            page_table,
            before,
            active,
            k_descale,
            v_descale,
            batch=batch,
            k_blk=k_blk,
            q_heads=8,
            kv_heads=2,
            head_dim=256,
            window=1024,
            sink=16,
            num_kv_pages=21,
        )
        assert not actual.view(batch, k_blk, -1)[1].count_nonzero()
        assert not actual.view(batch, k_blk, -1)[3].count_nonzero()
        torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.01)


def test_prepared_tether_cross_attention_autotune_and_cuda_graph_zero_alloc():
    torch.manual_seed(42)
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = _config()
    batch, k_blk, page_size = 2, 7, 64
    weights = _identity_weights(device)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32, device=device) / cfg.rotary_dim))
    k_descale = torch.tensor([0.75], dtype=torch.float32, device=device)
    v_descale = torch.tensor([1.0], dtype=torch.float32, device=device)

    init_k = torch.zeros((1, page_size, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    init_v = torch.zeros_like(init_k)
    with PreparationSession(device=device, autotune=True) as session:
        workspace = ScratchArena(device)
        op = PreparedTetherCrossAttention(
            weights,
            SimpleNamespace(main_k_cache=init_k, main_v_cache=init_v),
            k_descale,
            v_descale,
            cfg,
            batch=batch,
            k_blk=k_blk,
            inv_freq=inv_freq,
            max_cache_pages=24,
            examples={},
            session=session,
            name="tether.autotune.graph",
            workspace=workspace,
        )
        workspace.finalize()

        assert op.splits in (1, 2, 4, 8, 16)
        full_k = (torch.randn((24, page_size, 2, 256), device=device) * 0.5).to(torch.float8_e4m3fn)
        full_v = (torch.randn((24, page_size, 2, 256), device=device) * 0.5).to(torch.float8_e4m3fn)
        op.rebind_pages_for_preparation(SimpleNamespace(main_k_cache=full_k, main_v_cache=full_v))

        normed = torch.randn((batch * k_blk, 2048), dtype=torch.bfloat16, device=device)
        page_table = torch.arange(18, device=device, dtype=torch.int32).expand(batch, -1).clone()
        before = torch.tensor([1088, 512], dtype=torch.int64, device=device)
        active = torch.tensor([True, True], dtype=torch.bool, device=device)
        out_slot = torch.full((batch * k_blk, 2048), float("nan"), dtype=torch.bfloat16, device=device)

        # Warmup outside capture.
        out_slot.copy_(op(normed, page_table=page_table, before=before, active=active, rotary_offsets=None))
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_slot.copy_(op(normed, page_table=page_table, before=before, active=active, rotary_offsets=None))
        torch.cuda.synchronize()

        for flip in (False, True):
            out_slot.fill_(float("nan"))
            if flip:
                active[1] = False
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == allocated
            expected = _reference_cross_attention(
                normed,
                weights.ctx_q_norm,
                inv_freq,
                full_k,
                full_v,
                page_table,
                before,
                active,
                k_descale,
                v_descale,
                batch=batch,
                k_blk=k_blk,
                q_heads=8,
                kv_heads=2,
                head_dim=256,
                window=1024,
                sink=16,
                num_kv_pages=24,
            )
            torch.testing.assert_close(out_slot.float(), expected, rtol=0.02, atol=0.01)


def test_prepared_tether_cross_attention_torch_compile_inductor():
    torch.manual_seed(99)
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = _config()
    batch, k_blk, page_size = 2, 7, 64
    weights = _identity_weights(device)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32, device=device) / cfg.rotary_dim))
    k_descale = torch.tensor([1.0], dtype=torch.float32, device=device)
    v_descale = torch.tensor([1.0], dtype=torch.float32, device=device)

    full_k = (torch.randn((20, page_size, 2, 256), device=device) * 0.5).to(torch.float8_e4m3fn)
    full_v = (torch.randn((20, page_size, 2, 256), device=device) * 0.5).to(torch.float8_e4m3fn)
    with PreparationSession(device=device, autotune=False) as session:
        workspace = ScratchArena(device)
        op = PreparedTetherCrossAttention(
            weights,
            SimpleNamespace(main_k_cache=full_k, main_v_cache=full_v),
            k_descale,
            v_descale,
            cfg,
            batch=batch,
            k_blk=k_blk,
            inv_freq=inv_freq,
            max_cache_pages=20,
            examples={},
            session=session,
            name="tether.compile.inductor",
            workspace=workspace,
        )
        workspace.finalize()

        normed = torch.randn((batch * k_blk, 2048), dtype=torch.bfloat16, device=device)
        page_table = torch.arange(18, device=device, dtype=torch.int32).expand(batch, -1).clone()
        before = torch.tensor([1024, 256], dtype=torch.int64, device=device)
        active = torch.tensor([True, True], dtype=torch.bool, device=device)

        eager = op(normed, page_table=page_table, before=before, active=active, rotary_offsets=None)
        compiled = torch.compile(
            lambda x, pt, bef, act: op(x, page_table=pt, before=bef, active=act, rotary_offsets=None),
            fullgraph=True,
        )
        inductor_out = compiled(normed, page_table, before, active)
        torch.testing.assert_close(inductor_out, eager, rtol=1e-3, atol=1e-3)


def test_tether_paged_kv_merge_evict_first_ptx_and_parity():
    from hyperflare_recipes.components import tether as tether_mod

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(26022)
    batch, k_blk, q_heads, hkv, d_full, splits = 2, 16, 16, 2, 256, 8
    group = q_heads // hkv
    m_q = group * k_blk
    partial_out = torch.randn((batch, hkv, splits, m_q, d_full), dtype=torch.float32, device=device) * 0.5
    partial_lse = torch.randn((batch, hkv, splits, m_q), dtype=torch.float32, device=device) * 2.0
    active = torch.tensor([True, False], dtype=torch.bool, device=device)
    merged_out = torch.full((batch * k_blk, q_heads, d_full), float("nan"), dtype=torch.bfloat16, device=device)

    compiled = tether_mod._tether_paged_kv_merge_kernel[(batch * m_q, hkv)](
        partial_out,
        partial_lse,
        active,
        merged_out,
        K_BLK=k_blk,
        Q_HEADS=q_heads,
        HKV=hkv,
        M_Q=m_q,
        D_FULL=d_full,
        SPLITS=splits,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    ptx = compiled.asm["ptx"]
    assert any(
        "ld.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        for line in ptx.splitlines()
    )
    assert not any(
        "st.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        for line in ptx.splitlines()
    )

    m_max = partial_lse.max(dim=2, keepdim=True).values
    w = torch.exp(partial_lse - m_max)
    merged_ref = (partial_out * w.unsqueeze(-1)).sum(dim=2) / w.sum(dim=2).unsqueeze(-1)
    # Reshape [B, HKV, GROUP, K_BLK, D] -> [B*K_BLK, HKV*GROUP, D]
    merged_ref = (
        merged_ref.view(batch, hkv, group, k_blk, d_full)
        .permute(0, 3, 1, 2, 4)
        .reshape(batch * k_blk, q_heads, d_full)
    )
    merged_ref[k_blk:] = 0.0
    torch.testing.assert_close(merged_out.float(), merged_ref.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-2)
    assert torch.count_nonzero(merged_out[k_blk:]) == 0
