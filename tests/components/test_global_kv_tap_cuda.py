# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity tests for PreparedGlobalKVTap and batched tree global-KV commit."""

from __future__ import annotations

import math
import os
import random
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.global_kv_index import GlobalKVIndexState
from hyperflare_recipes.components.global_kv_tap import (
    _GLOBAL_KV_TAP_EXTEND_MIN_ROWS,
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    dequantize_packed_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import GlobalKVTapWeights
from hyperflare_recipes.components.tree_kv_commit import (
    TreeKVStageRecord,
    commit_tree_global_kv_batched,
    commit_tree_global_kv_layer,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def test_global_kv_tap_cuda_index_commit_and_dequant_parity():
    """CUDA GlobalKVIndexState tree commits and PreparedGlobalKVTap fallback match CPU oracle."""
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    dim, num_heads, head_dim, q_rank, o_rank = 256, 4, 64, 64, 64
    prefix = "tap"
    tensors = {
        f"{prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16, device=device),
        f"{prefix}.q_down.weight": (torch.randn(q_rank, dim, device=device) * 0.05).bfloat16(),
        f"{prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16, device=device),
        f"{prefix}.q_up.weight": (torch.randn(num_heads * head_dim, q_rank, device=device) * 0.05).bfloat16(),
        f"{prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32, device=device),
        f"{prefix}.o_down.weight": (torch.randn(o_rank, num_heads * head_dim, device=device) * 0.05).bfloat16(),
        f"{prefix}.o_up.weight": (torch.randn(dim, o_rank, device=device) * 0.05).bfloat16(),
    }
    w = GlobalKVTapWeights.from_tensors(tensors, device, prefix=prefix, head_dim=head_dim)
    freqs = torch.zeros((32,), dtype=torch.float32, device=device)
    latent_page = torch.zeros((2, 64 * 288), dtype=torch.uint8, device=device)
    tap = PreparedGlobalKVTap(w, latent_page, freqs, page_size=64, rope_dim=64)

    hidden = torch.randn((4, dim), dtype=torch.bfloat16, device=device)
    pos = torch.arange(4, dtype=torch.int64, device=device)
    kv = torch.randn((2, 8, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    kv_valid = torch.ones((2, 8), dtype=torch.int8, device=device)
    out_cuda = tap.forward_with_dequantized_kv(hidden, positions=pos, kv=kv, kv_valid=kv_valid)

    w_cpu = GlobalKVTapWeights.from_tensors({k: v.cpu() for k, v in tensors.items()}, "cpu", prefix=prefix, head_dim=head_dim)
    tap_cpu = PreparedGlobalKVTap(w_cpu, latent_page.cpu(), freqs.cpu(), page_size=64, rope_dim=64)
    out_cpu = tap_cpu.forward_with_dequantized_kv(hidden.cpu(), positions=pos.cpu(), kv=kv.cpu(), kv_valid=kv_valid.cpu())
    torch.testing.assert_close(out_cuda.cpu(), out_cpu, rtol=2e-2, atol=2e-2)

    state = GlobalKVIndexState.allocate(slots=4, device=device, topk=8)
    sel = torch.arange(32, dtype=torch.int32, device=device).view(4, 8)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
    )
    accepted_path = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    state.commit(sel, torch.tensor([2, 1], dtype=torch.int32, device=device), meta, accepted_path=accepted_path)
    assert state.indices[1].cpu().tolist() == list(range(8, 16))
    assert state.indices[2].cpu().tolist() == list(range(24, 32))


def test_batched6_tree_global_kv_commit_matches_serial_per_layer_commit():
    """Batched 6-layer tree global-KV commit mutates caches/pending state identically to 6 serial commits."""
    device = torch.device("cuda:0")
    torch.manual_seed(23)
    batch, width, slots, pages = 2, 4, 4, 8

    def _make_layer(ratio: int):
        rec_per_page = 128 // ratio
        lat = torch.randint(0, 255, (pages, rec_per_page * 288), dtype=torch.uint8, device=device)
        idx = torch.randint(0, 255, (pages, rec_per_page * 68), dtype=torch.uint8, device=device)
        stage_phys = (pages - 1) * rec_per_page + torch.arange(batch * width, dtype=torch.int32, device=device)
        vals = torch.randn((batch * width, 512), dtype=torch.float32, device=device)
        gates = torch.randn((batch * width, 512), dtype=torch.float32, device=device) if ratio == 2 else None
        pv = torch.zeros((slots, 512), dtype=torch.float32, device=device)
        pg = torch.zeros((slots, 512), dtype=torch.float32, device=device)
        pp = torch.full((slots,), -1, dtype=torch.int64, device=device)
        comp = SimpleNamespace(_resolve_pending_views=lambda pv=pv, pg=pg, pp=pp: (pv, pg, pp))
        gkv = SimpleNamespace(ratio=ratio, writer=SimpleNamespace(cache=lat), compressor=comp)
        rec = TreeKVStageRecord(values=vals, gates=gates, stage_physical_slots=stage_phys)
        indexer = SimpleNamespace(cache=idx)
        return gkv, rec, indexer, (pv, pg, pp)

    r2_batched = [_make_layer(2) for _ in range(3)]
    r1_batched = [_make_layer(1) for _ in range(3)]
    # Snapshot initial buffers to verify real mutation and deep-clone for serial reference comparison.
    r2_before = [(g.writer.cache.clone(), i.cache.clone(), tuple(t.clone() for t in p)) for g, _, i, p in r2_batched]
    r1_before = [(g.writer.cache.clone(), i.cache.clone()) for g, _, i, _ in r1_batched]
    r2_serial = []
    for gkv, rec, ind, (pv, pg, pp) in r2_batched:
        lat_c, idx_c = gkv.writer.cache.clone(), ind.cache.clone()
        pv_c, pg_c, pp_c = pv.clone(), pg.clone(), pp.clone()
        comp_c = SimpleNamespace(_resolve_pending_views=lambda pv=pv_c, pg=pg_c, pp=pp_c: (pv, pg, pp))
        r2_serial.append((SimpleNamespace(ratio=2, writer=SimpleNamespace(cache=lat_c), compressor=comp_c), rec, SimpleNamespace(cache=idx_c), (pv_c, pg_c, pp_c)))
    r1_serial = []
    for gkv, rec, ind, (pv, pg, pp) in r1_batched:
        lat_c, idx_c = gkv.writer.cache.clone(), ind.cache.clone()
        r1_serial.append((SimpleNamespace(ratio=1, writer=SimpleNamespace(cache=lat_c), compressor=None), rec, SimpleNamespace(cache=idx_c), (pv, pg, pp)))

    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
        starts=torch.tensor([4, 7], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
        page_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device),
    )
    counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
    path = torch.tensor([[0, 2, 3, -1], [0, 1, -1, -1]], dtype=torch.int32, device=device)

    launched = commit_tree_global_kv_batched(
        [(g, r, i) for g, r, i, _ in r2_batched],
        [(g, r, i) for g, r, i, _ in r1_batched],
        counts,
        meta,
        path,
    )
    assert launched is True

    for g, r, i, pviews in r2_serial:
        commit_tree_global_kv_layer(
            g.writer.cache, r.stage_physical_slots, counts, meta, path,
            ratio=2, indexer_cache=i.cache, values=r.values, gates=r.gates, pending_views=pviews,
        )
    for g, r, i, _ in r1_serial:
        commit_tree_global_kv_layer(
            g.writer.cache, r.stage_physical_slots, counts, meta, path,
            ratio=1, indexer_cache=i.cache,
        )

    for (gb, _, ib, pvb), (gs, _, is_, pvs), (lat0, idx0, pv0) in zip(
        r2_batched, r2_serial, r2_before, strict=True
    ):
        assert not torch.equal(gb.writer.cache, lat0)
        assert not torch.equal(ib.cache, idx0)
        assert torch.equal(gb.writer.cache, gs.writer.cache)
        assert torch.equal(ib.cache, is_.cache)
        for tb, ts, t0 in zip(pvb, pvs, pv0, strict=True):
            assert not torch.equal(tb, t0)
            assert torch.equal(tb, ts)
    for (gb, _, ib, _), (gs, _, is_, _), (lat0, idx0) in zip(
        r1_batched, r1_serial, r1_before, strict=True
    ):
        assert not torch.equal(gb.writer.cache, lat0)
        assert not torch.equal(ib.cache, idx0)
        assert torch.equal(gb.writer.cache, gs.writer.cache)
        assert torch.equal(ib.cache, is_.cache)


def _right_widen_reference(
    raw_indices: list[int],
    raw_scores: list[float],
    lim: int,
    width: int,
    *,
    k: int = 512,
    short_ctx_bypass: bool = False,
) -> list[int]:
    """Exact Python reference for score-ranked deduplicated right-widening."""
    if width <= 1 or lim <= k or short_ctx_bypass:
        return list(raw_indices[:k]) + [-1] * max(0, k - len(raw_indices))
    best_by_pos: dict[int, float] = {}
    for p_val, s_val in zip(raw_indices[:k], raw_scores[:k]):
        p_int = int(p_val)
        s_flt = float(s_val)
        if 0 <= p_int < lim and not math.isnan(s_flt) and s_flt > float("-inf"):
            s_norm = 0.0 if s_flt == 0.0 else s_flt
            prev = best_by_pos.get(p_int)
            if prev is None or s_norm > prev:
                best_by_pos[p_int] = s_norm
    ordered_peaks = sorted(best_by_pos.items(), key=lambda item: (-item[1], item[0]))
    seen: set[int] = set()
    out: list[int] = []
    for p_int, _ in ordered_peaks:
        for off in range(width):
            nxt = p_int + off
            if nxt >= lim:
                break
            if nxt not in seen:
                seen.add(nxt)
                out.append(nxt)
                if len(out) >= k:
                    return out
    if len(out) < k:
        out.extend([-1] * (k - len(out)))
    return out


class _RecordingOverrideBroadcast:
    """Test double that records the pre-broadcast widened tensor and returns an override."""

    def __init__(self, override: torch.Tensor) -> None:
        self.override = override
        self.last_input: torch.Tensor | None = None

    def __call__(self, term_sel: torch.Tensor) -> torch.Tensor:
        self.last_input = term_sel.clone()
        return self.override


def test_global_kv_index_gather_widen_cuda_parity_adversarial_and_graph():
    """CUDA flare::global_kv_index_gather_widen matches Python reference bit-exactly across 1,000+ rows."""
    device = torch.device("cuda:0")
    topk = 512
    rng = random.Random(20261220)

    def _run_case(
        *,
        batch: int,
        width: int,
        widen_width: int,
        rows_sel: list[list[int]],
        rows_scr: list[list[float]],
        starts_list: list[int],
        counts_list: list[int],
        accepted_path_list: list[list[int]] | None = None,
        broadcast_override: torch.Tensor | None = None,
        tag: str = "",
    ) -> None:
        total_rows = batch * width
        sel = torch.full((total_rows, topk), -1, dtype=torch.int32, device=device)
        scr = torch.full((total_rows, topk), -1.0e9, dtype=torch.float32, device=device)
        qsl = torch.arange(0, total_rows + 1, width, dtype=torch.int32, device=device)
        starts = torch.tensor(starts_list, dtype=torch.int64, device=device)
        counts = torch.tensor(counts_list, dtype=torch.int32, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        meta = SimpleNamespace(query_start_loc=qsl, state_rows=srows, starts=starts)
        has_path = accepted_path_list is not None
        acc_path = (
            torch.tensor(accepted_path_list, dtype=torch.int32, device=device)
            if has_path
            else None
        )
        for b in range(batch):
            cnt = counts_list[b]
            if cnt > 0:
                node_idx = accepted_path_list[b][cnt - 1] if has_path else (cnt - 1)
                row_idx = b * width + node_idx
                sel[row_idx] = torch.tensor(rows_sel[b], dtype=torch.int32, device=device)
                scr[row_idx] = torch.tensor(rows_scr[b], dtype=torch.float32, device=device)

        state = GlobalKVIndexState.allocate(slots=batch + 4, device=device, topk=topk, widen_width=widen_width)
        state.indices.fill_(-777)
        bcast = _RecordingOverrideBroadcast(broadcast_override) if broadcast_override is not None else None
        state.commit(sel, counts, meta, scores=scr, accepted_path=acc_path, broadcast_indices_fn=bcast)

        for b in range(batch):
            cnt = counts_list[b]
            got = state.indices[b + 1].cpu().tolist()
            if cnt <= 0:
                assert got == [-777] * topk, f"{tag} b={b}: inactive request mutated state row"
                continue
            lim = starts_list[b] + cnt
            short_bypass = (starts_list[b] <= topk or lim <= topk) if has_path else (lim <= topk)
            expected = _right_widen_reference(
                rows_sel[b], rows_scr[b], lim, widen_width, k=topk, short_ctx_bypass=short_bypass
            )
            if bcast is not None:
                assert bcast.last_input is not None
                assert bcast.last_input[b].cpu().tolist() == expected
                assert got == broadcast_override[b].cpu().tolist()
            else:
                assert got == expected, f"{tag} b={b} lim={lim} w={widen_width}"

    cases_checked = 0
    for lim in (1, 17, 511, 512, 513, 600, 2048, 32768):
        for widen_width in (1, 3, 4, 8, 16):
            adversarial_rows = [
                ([i if i < lim else -1 for i in range(topk)], [float(topk - i) for i in range(topk)]),
                ([rng.randrange(0, lim) for _ in range(topk)], [1.25] * topk),
                (
                    [max(0, lim - 1 - (i % min(lim, 24))) for i in range(topk)],
                    [-0.0 if (i % 2 == 0) else 0.0 for i in range(topk)],
                ),
                (
                    [
                        -1
                        if (i % 7 == 0)
                        else (lim + 5 if (i % 19 == 0) else ((i * 3) % max(1, min(lim, 90))))
                        for i in range(topk)
                    ],
                    [
                        float("nan")
                        if (i % 13 == 0)
                        else (float("-inf") if (i % 17 == 0) else float((i * 37) % 11 - 5))
                        for i in range(topk)
                    ],
                ),
            ]
            for start_v, cnt_v in ((0, lim), (max(0, lim - 1), 1)):
                if cnt_v <= 0 or (start_v == 0 and cnt_v > 64):
                    continue
                _run_case(
                    batch=4,
                    width=max(1, cnt_v),
                    widen_width=widen_width,
                    rows_sel=[r[0] for r in adversarial_rows],
                    rows_scr=[r[1] for r in adversarial_rows],
                    starts_list=[start_v] * 4,
                    counts_list=[cnt_v] * 4,
                    tag=f"adv_lim{lim}_w{widen_width}_s{start_v}",
                )
                cases_checked += 4

    for cnt_v in (512, 513, 1024):
        _run_case(
            batch=1,
            width=cnt_v,
            widen_width=8,
            rows_sel=[[((i * 11) % cnt_v) for i in range(topk)]],
            rows_scr=[[float((i * 29) % 97) * 0.1 for i in range(topk)]],
            starts_list=[0],
            counts_list=[cnt_v],
            tag=f"prefill_s0_c{cnt_v}",
        )
        cases_checked += 1

    # Tree-verify path bypass at start=512 vs widen at start=513 and inactive request cnt=0.
    _run_case(
        batch=4,
        width=8,
        widen_width=8,
        rows_sel=[
            [((i * 13) % 512) for i in range(topk)],
            [((i * 17) % 513) for i in range(topk)],
            [0] * topk,
            [((i * 23) % 2048) for i in range(topk)],
        ],
        rows_scr=[[float(rng.randint(-20, 20)) * 0.25 for _ in range(topk)] for _ in range(4)],
        starts_list=[512, 513, 2000, 2040],
        counts_list=[4, 5, 0, 8],
        accepted_path_list=[
            [0, 3, 5, 7, 0, 0, 0, 0],
            [0, 2, 6, 4, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 4, 7, 2, 5, 6, 3],
        ],
        tag="tree_verify_has_path",
    )
    cases_checked += 4

    # Rank-0 widen-before-broadcast path for B=8.
    override_b8 = (
        torch.arange(topk, dtype=torch.int32, device=device)[None, :]
        + torch.arange(8, dtype=torch.int32, device=device)[:, None] * 1000
    ).contiguous()
    _run_case(
        batch=8,
        width=8,
        widen_width=8,
        rows_sel=[[rng.randrange(0, 4096) for _ in range(topk)] for _ in range(8)],
        rows_scr=[[rng.uniform(-5.0, 5.0) for _ in range(topk)] for _ in range(8)],
        starts_list=[4096] * 8,
        counts_list=[1, 2, 3, 4, 5, 6, 7, 8],
        broadcast_override=override_b8,
        tag="b8_broadcast",
    )
    cases_checked += 8

    lims_pool = (1, 17, 511, 512, 513, 700, 2048, 8192, 32768)
    widths_pool = (1, 3, 4, 8, 16)
    batches_pool = (1, 2, 4, 8)
    for trial in range(260):
        batch = batches_pool[trial % len(batches_pool)]
        widen_width = widths_pool[trial % len(widths_pool)]
        has_path = trial % 3 == 0
        rows_sel_t, rows_scr_t, starts_t, counts_t, paths_t = [], [], [], [], []
        for _ in range(batch):
            lim = rng.choice(lims_pool)
            cnt = 0 if rng.random() < 0.08 else rng.randint(1, min(8, lim))
            start = max(0, lim - max(1, cnt))
            mode = rng.randrange(4)
            if mode == 0:
                r_sel = [rng.randrange(0, lim) if rng.random() > 0.05 else -1 for _ in range(topk)]
                r_scr = [rng.uniform(-10.0, 10.0) for _ in range(topk)]
            elif mode == 1:
                base = rng.randrange(0, max(1, lim - 64))
                r_sel = [min(lim - 1, base + rng.randrange(0, min(lim, 128))) for _ in range(topk)]
                r_scr = [float(rng.randint(-4, 4)) for _ in range(topk)]
            elif mode == 2:
                lo = max(0, lim - 32)
                r_sel = [rng.randrange(lo, lim) for _ in range(topk)]
                r_scr = [rng.uniform(-1.0, 1.0) for _ in range(topk)]
            else:
                if lim >= topk:
                    r_sel = rng.sample(range(lim), topk)
                else:
                    r_sel = list(range(lim)) + [-1] * (topk - lim)
                    rng.shuffle(r_sel)
                r_scr = [rng.uniform(-50.0, 50.0) for _ in range(topk)]
            rows_sel_t.append(r_sel)
            rows_scr_t.append(r_scr)
            starts_t.append(start)
            counts_t.append(cnt)
            perm = list(range(8))
            rng.shuffle(perm)
            paths_t.append(perm)
        _run_case(
            batch=batch,
            width=8,
            widen_width=widen_width,
            rows_sel=rows_sel_t,
            rows_scr=rows_scr_t,
            starts_list=starts_t,
            counts_list=counts_t,
            accepted_path_list=paths_t if has_path else None,
            tag=f"rand_{trial}",
        )
        cases_checked += batch
    assert cases_checked >= 1000

    # CUDA graph capture and multi-replay with mutated inputs.
    batch, width = 8, 8
    sel_g = torch.randint(0, 4096, (batch * width, topk), dtype=torch.int32, device=device)
    scr_g = torch.randn((batch * width, topk), dtype=torch.float32, device=device)
    qsl_g = torch.arange(0, batch * width + 1, width, dtype=torch.int32, device=device)
    starts_g = torch.full((batch,), 4096, dtype=torch.int64, device=device)
    counts_g = torch.full((batch,), 4, dtype=torch.int32, device=device)
    srows_g = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    meta_g = SimpleNamespace(query_start_loc=qsl_g, state_rows=srows_g, starts=starts_g)
    state_g = GlobalKVIndexState.allocate(slots=16, device=device, topk=topk, widen_width=8)
    state_g.commit(sel_g, counts_g, meta_g, scores=scr_g)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state_g.commit(sel_g, counts_g, meta_g, scores=scr_g)
    torch.cuda.synchronize()
    for step in range(3):
        new_lim = 2048 + step * 1000
        sel_g.copy_(torch.randint(0, new_lim, sel_g.shape, dtype=torch.int32, device=device))
        scr_g.copy_(torch.randn(scr_g.shape, dtype=torch.float32, device=device))
        starts_g.fill_(new_lim - 5)
        counts_g.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        for b in range(batch):
            exp = _right_widen_reference(
                sel_g[b * width + 4].cpu().tolist(),
                scr_g[b * width + 4].cpu().tolist(),
                new_lim,
                8,
                k=topk,
            )
            assert state_g.indices[b + 1].cpu().tolist() == exp
    graph.reset()


def _seed_nvfp4_latent_pages(num_pages: int, page_size: int, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    pages = torch.empty((num_pages, page_size, 288), dtype=torch.uint8, device=device)
    pages[:, :, :256] = torch.randint(0, 256, (num_pages, page_size, 256), dtype=torch.uint8, device=device, generator=gen)
    scales_f = (0.05 + 0.35 * torch.rand((num_pages, page_size, 32), device=device, generator=gen)).to(torch.float8_e4m3fn)
    pages[:, :, 256:288] = scales_f.view(torch.uint8)
    return pages.reshape(num_pages, page_size * 288).contiguous()


def _fp32_tap_delta_reference(
    w: GlobalKVTapWeights,
    freqs: torch.Tensor,
    x_norm: torch.Tensor,
    *,
    positions: torch.Tensor,
    kv: torch.Tensor,
    kv_valid: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    batch, k_sel = int(kv.shape[0]), int(kv.shape[1])
    total_rows = int(x_norm.shape[0])
    m_len = total_rows // batch
    pos64 = positions.to(torch.int64)
    x_f = torch.where((pos64 >= 0).unsqueeze(-1), x_norm.float(), torch.zeros_like(x_norm.float()))
    q_low = x_f @ w.q_down.float().T
    q_low = q_low * torch.rsqrt(q_low.square().mean(-1, keepdim=True) + eps) * w.q_norm.float()
    q = (q_low @ w.q_up.float().T).view(total_rows, w.num_heads, w.head_dim)

    def _rope(t: torch.Tensor, inv: bool) -> torch.Tensor:
        out = t.clone()
        ang = pos64.clamp_min(0).float()[:, None] * freqs[None, :].float()
        cos = torch.cos(ang)[:, None, :]
        sin = torch.sin(ang)[:, None, :] * (-1.0 if inv else 1.0)
        rope = out[..., -64:]
        a, b = rope[..., 0::2], rope[..., 1::2]
        out[..., -64:] = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
        return out

    q = _rope(q, inv=False).view(batch, m_len, w.num_heads, w.head_dim)
    kv_f = kv.float()
    scores = torch.einsum("bmhd,bkd->bmhk", q, kv_f) * (w.head_dim ** -0.5)
    live = pos64.view(batch, m_len) >= 0
    vk = kv_valid.bool()[:, None, :] & live[:, :, None]
    scores = scores.masked_fill(~vk.unsqueeze(2), -float("inf"))
    sink = w.attn_sink.float().view(1, 1, w.num_heads, 1).expand(batch, m_len, w.num_heads, 1)
    probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :k_sel]
    attended = torch.einsum("bmhk,bkd->bmhd", probs, kv_f).reshape(total_rows, w.num_heads, w.head_dim)
    attended = _rope(attended, inv=True).reshape(total_rows, w.num_heads * w.head_dim)
    delta = (attended @ w.o_down.float().T) @ w.o_up.float().T
    return torch.where((pos64 >= 0).unsqueeze(-1), delta, torch.zeros_like(delta))


@torch.no_grad()
def test_global_kv_tap_pre_ffn_4lane_cuda_parity_and_graph():
    """INJECT_4LANE and forward_pre_ffn_4lane match FP32 reference across M in [1..128], overlap, and CUDA graphs."""
    assert _GLOBAL_KV_TAP_EXTEND_MIN_ROWS == 65
    device = torch.device("cuda:0")
    dim, num_heads, head_dim, q_rank, o_rank = 5120, 16, 512, 256, 256
    page_size, num_pages, k_sel = 128, 8, 512
    eps = 1e-6

    gen_w = torch.Generator(device=device).manual_seed(2026)
    prefix = "mtp.2.global_kv_tap"
    tensors = {
        f"{prefix}.in_norm.weight": (0.8 + 0.4 * torch.rand((dim,), dtype=torch.bfloat16, device=device, generator=gen_w)),
        f"{prefix}.q_down.weight": (torch.randn((q_rank, dim), dtype=torch.bfloat16, device=device, generator=gen_w) * (dim ** -0.5)),
        f"{prefix}.q_norm.weight": (0.8 + 0.4 * torch.rand((q_rank,), dtype=torch.bfloat16, device=device, generator=gen_w)),
        f"{prefix}.q_up.weight": (torch.randn((num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=device, generator=gen_w) * (q_rank ** -0.5)),
        f"{prefix}.attn_sink": (torch.randn((num_heads,), dtype=torch.float32, device=device, generator=gen_w) * 0.5 - 1.0),
        f"{prefix}.o_down.weight": (torch.randn((o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=device, generator=gen_w) * ((num_heads * head_dim) ** -0.5)),
        f"{prefix}.o_up.weight": (torch.randn((dim, o_rank), dtype=torch.bfloat16, device=device, generator=gen_w) * (o_rank ** -0.5) * 4.0),
    }
    tap_w = GlobalKVTapWeights.from_tensors(
        tensors, device, prefix=prefix, head_dim=head_dim, placement="pre_mtp2_ffn", index_widen_width=8
    )
    freqs = (10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0)).contiguous()
    latent_page = _seed_nvfp4_latent_pages(num_pages, page_size, device, seed=555)

    for batch, block_size, overlap in (
        (1, 1, False),
        (1, 4, False),
        (1, 8, False),
        (1, 8, True),
        (2, 8, False),
        (4, 8, False),
        (8, 8, False),
        (8, 8, True),
        (16, 8, False),
    ):
        head_rows = batch * block_size
        arena = ScratchArena(device, overlap=overlap)
        idx_state = GlobalKVIndexState.allocate(slots=batch + 4, device=device, topk=k_sel, widen_width=8)
        gen = torch.Generator(device=device).manual_seed(1000 + head_rows + int(overlap))
        for b in range(batch):
            row_idx = torch.randperm(600, device=device, generator=gen)[:k_sel].to(torch.int32)
            row_idx[-16:] = -1
            idx_state.indices[b + 1].copy_(row_idx)
        starts = torch.full((batch,), 600, dtype=torch.int64, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        pt = torch.arange(num_pages, dtype=torch.int32, device=device)[None, :].expand(batch, num_pages).contiguous()
        positions = (
            torch.arange(600, 600 + block_size, dtype=torch.int64, device=device)[None, :]
            .expand(batch, block_size)
            .reshape(-1)
            .contiguous()
        )
        has_pad = block_size >= 4
        if has_pad:
            positions[-1] = -1
        res4 = (torch.randn((head_rows, 4, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.6).contiguous()
        mix = torch.softmax(
            torch.randn((head_rows, 4), dtype=torch.float32, device=device, generator=gen), dim=-1
        ).contiguous()
        _, x_norm = _draft_collapse_and_rmsnorm(res4, mix, tap_w.in_norm, eps, positions=positions)

        with RecordedPreparationSession(
            device=device,
            checkpoint="test-pre-ffn-4lane",
            workload_schema=f"pre-ffn-4lane-b{batch}-m{block_size}-ov{int(overlap)}",
            numerical_policy="checkpoint",
            compile_workers=4,
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            tap = PreparedGlobalKVTap(
                tap_w,
                latent_page,
                freqs,
                eps=eps,
                page_size=page_size,
                session=session,
                name=f"tap_b{batch}_m{block_size}_ov{int(overlap)}",
                workspace=arena,
                max_rows=head_rows,
                k_sel=k_sel,
            )
            session.tune(show_progress=False)

        assert tap._use_fused_small_m is (head_rows <= 64)
        out4 = tap.forward_pre_ffn_4lane(
            x_norm,
            res4,
            positions=positions,
            starts=starts,
            page_table=pt,
            index_table=idx_state.indices,
            state_rows=srows,
        )
        sel_b = idx_state.indices.index_select(0, srows)
        kv_ref, kv_valid_ref = dequantize_packed_global_kv_cpu(
            latent_page.cpu(), pt.cpu(), sel_b.cpu(), starts.cpu(), page_size=page_size
        )
        delta_ref = _fp32_tap_delta_reference(
            tap_w, freqs, x_norm, positions=positions, kv=kv_ref.to(device), kv_valid=kv_valid_ref.to(device), eps=eps
        )
        expected4 = (res4.float() + delta_ref.unsqueeze(1)).to(torch.bfloat16)
        delta_live_max = float(delta_ref[:-1].abs().max().item()) if has_pad else float(delta_ref.abs().max().item())
        assert delta_live_max > 0.05
        if has_pad:
            assert torch.equal(out4[-1], res4[-1])
        max_err = float((out4.float() - expected4.float()).abs().max().item())
        rel_err = float(
            ((out4.float() - expected4.float()).norm() / expected4.float().norm().clamp_min(1e-6)).item()
        )
        assert max_err < 0.04 and rel_err < 5e-3

        if head_rows in (8, 64) and not overlap:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = tap.forward_pre_ffn_4lane(
                    x_norm,
                    res4,
                    positions=positions,
                    starts=starts,
                    page_table=pt,
                    index_table=idx_state.indices,
                    state_rows=srows,
                )
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_g, out4)
            g.reset()
