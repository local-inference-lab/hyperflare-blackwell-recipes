# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 GPU verification for DeepSeek-V4.1 GlobalKVTap pre-FFN placements and L36 score-ranked widening."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import hyperflare_recipes
from hyperflare_recipes.components.global_kv_index import GlobalKVIndexState
from hyperflare_recipes.components.global_kv_tap import (
    _GLOBAL_KV_TAP_EXTEND_MIN_ROWS,
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    dequantize_packed_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import GlobalKVTapWeights
from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tree_ancestor_selection import (
    _run_selector_with_scores,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionGeometry,
    CompressionGeometry,
    IndexSideChain,
    PreparedAttention,
    Rotary,
)
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.pool import PAGE_TOKENS, ContinuationPool
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DecodeFusionPolicy,
    DeepSeek41TP3Policy,
)
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
from ignition.preparation.aot import aot_forward
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.device_binding import bind_device
from ignition.preparation.forward_metadata import dumps, loads
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.source_identity import source_roots
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def _right_widen_reference(
    raw_indices: list[int],
    raw_scores: list[float],
    lim: int,
    width: int,
    *,
    k: int = 512,
) -> list[int]:
    if width <= 1 or lim <= k:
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


def _seed_nvfp4_latent_pages(
    num_pages: int, device: torch.device, *, seed: int = 123
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    pages = torch.empty((num_pages, PAGE_TOKENS, 288), dtype=torch.uint8, device=device)
    pages[:, :, :256] = torch.randint(
        0,
        256,
        (num_pages, PAGE_TOKENS, 256),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    scales_f = (
        0.05
        + 0.35 * torch.rand((num_pages, PAGE_TOKENS, 32), device=device, generator=gen)
    ).to(torch.float8_e4m3fn)
    pages[:, :, 256:288] = scales_f.view(torch.uint8)
    return pages.reshape(num_pages, PAGE_TOKENS * 288).contiguous()


def _make_tap_weights(
    device: torch.device,
    *,
    placement: str = "post_mtp2",
    index_widen_width: int = 1,
    max_batch: int = 15,
    o_up_scale: float = 4.0,
    seed: int = 42,
) -> GlobalKVTapWeights:
    gen = torch.Generator(device=device).manual_seed(seed)
    dim, num_heads, head_dim, q_rank, o_rank = 5120, 16, 512, 256, 256
    prefix = (
        "mtp.1.global_kv_tap" if placement == "pre_mtp1_ffn" else "mtp.2.global_kv_tap"
    )
    tensors = {
        f"{prefix}.in_norm.weight": (
            0.8
            + 0.4
            * torch.rand((dim,), dtype=torch.bfloat16, device=device, generator=gen)
        ),
        f"{prefix}.q_down.weight": (
            torch.randn(
                (q_rank, dim), dtype=torch.bfloat16, device=device, generator=gen
            )
            * (dim**-0.5)
        ),
        f"{prefix}.q_norm.weight": (
            0.8
            + 0.4
            * torch.rand((q_rank,), dtype=torch.bfloat16, device=device, generator=gen)
        ),
        f"{prefix}.q_up.weight": (
            torch.randn(
                (num_heads * head_dim, q_rank),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * (q_rank**-0.5)
        ),
        f"{prefix}.attn_sink": (
            torch.randn((num_heads,), dtype=torch.float32, device=device, generator=gen)
            * 0.5
            - 1.0
        ),
        f"{prefix}.o_down.weight": (
            torch.randn(
                (o_rank, num_heads * head_dim),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * ((num_heads * head_dim) ** -0.5)
        ),
        f"{prefix}.o_up.weight": (
            torch.randn(
                (dim, o_rank), dtype=torch.bfloat16, device=device, generator=gen
            )
            * (o_rank**-0.5)
            * o_up_scale
        ),
    }
    return GlobalKVTapWeights.from_tensors(
        tensors,
        device=device,
        prefix=prefix,
        head_dim=head_dim,
        kv_source_layer=20,
        index_source_layer=36,
        placement=placement,
        index_widen_width=index_widen_width,
        max_batch=max_batch,
    )


def _tap_delta_fp32_reference(
    w: GlobalKVTapWeights,
    freqs: torch.Tensor,
    x_in: torch.Tensor,
    *,
    positions: torch.Tensor,
    kv: torch.Tensor,
    kv_valid: torch.Tensor,
    eps: float,
    pre_normed: bool = False,
) -> torch.Tensor:
    batch, k_sel = int(kv.shape[0]), int(kv.shape[1])
    total_rows = int(x_in.shape[0])
    m_len = total_rows // batch
    pos64 = positions.to(torch.int64)
    x_f = x_in.float()
    if pre_normed:
        x_norm = torch.where((pos64 >= 0).unsqueeze(-1), x_f, torch.zeros_like(x_f))
    else:
        inv = torch.rsqrt(x_f.square().mean(-1, keepdim=True) + eps)
        x_norm = torch.where(
            (pos64 >= 0).unsqueeze(-1),
            x_f * inv * w.in_norm.float(),
            torch.zeros_like(x_f),
        )
    q_low = x_norm @ w.q_down.float().T
    q_low = (
        q_low
        * torch.rsqrt(q_low.square().mean(-1, keepdim=True) + eps)
        * w.q_norm.float()
    )
    q = (q_low @ w.q_up.float().T).view(total_rows, w.num_heads, w.head_dim)

    def _rope(t: torch.Tensor, inv: bool) -> torch.Tensor:
        out = t.clone()
        ang = pos64.clamp_min(0).float()[:, None] * freqs[None, :].float()
        cos = torch.cos(ang)[:, None, :]
        sin = torch.sin(ang)[:, None, :] * (-1.0 if inv else 1.0)
        rope = out[..., -64:]
        a, b = rope[..., 0::2], rope[..., 1::2]
        out[..., -64:] = torch.stack(
            (a * cos - b * sin, a * sin + b * cos), dim=-1
        ).flatten(-2)
        return out

    q = _rope(q, inv=False).view(batch, m_len, w.num_heads, w.head_dim)
    kv_f = kv.float()
    scores = torch.einsum("bmhd,bkd->bmhk", q, kv_f) * (w.head_dim**-0.5)
    live = pos64.view(batch, m_len) >= 0
    vk = kv_valid.bool()[:, None, :] & live[:, :, None]
    scores = scores.masked_fill(~vk.unsqueeze(2), -float("inf"))
    sink = (
        w.attn_sink.float()
        .view(1, 1, w.num_heads, 1)
        .expand(batch, m_len, w.num_heads, 1)
    )
    probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :k_sel]
    attended = torch.einsum("bmhk,bkd->bmhd", probs, kv_f).reshape(
        total_rows, w.num_heads, w.head_dim
    )
    attended = _rope(attended, inv=True).reshape(total_rows, w.num_heads * w.head_dim)
    delta = (attended @ w.o_down.float().T) @ w.o_up.float().T
    return torch.where((pos64 >= 0).unsqueeze(-1), delta, torch.zeros_like(delta))


def _build_metadata(
    *,
    token_ids: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    max_query_tokens: int,
) -> Metadata:
    device = token_ids.device
    batch = int(starts.numel())
    tokens = int(token_ids.numel())
    qsl = torch.arange(
        0, tokens + 1, max_query_tokens, dtype=torch.int32, device=device
    )
    sample_indices = torch.arange(tokens, dtype=torch.int64, device=device)
    requests = (
        torch.arange(batch, dtype=torch.int32, device=device)[:, None]
        .expand(batch, max_query_tokens)
        .reshape(-1)
        .contiguous()
    )
    live_counts = torch.tensor([tokens, batch], dtype=torch.int32, device=device)
    return Metadata(
        token_ids=token_ids,
        positions=positions,
        starts=starts,
        lengths=lengths,
        query_start_loc=qsl,
        page_table=page_table,
        token_page_table=page_table.index_select(0, requests.to(torch.int64)),
        state_rows=state_rows,
        sample_indices=sample_indices,
        requests=requests,
        live_counts=live_counts,
        max_query_tokens=max_query_tokens,
    )


@torch.no_grad()
def test_l36_score_capture_all_5_paths_and_widen8_cuda():
    """All 5 Layer 36 output_scores capture paths produce exact float32 scores and widen-8 commits."""
    device = torch.device("cuda:0")
    page_size, num_pages, ctx_len, rows = 128, 10, 1024, 8
    gen = torch.Generator(device=device).manual_seed(9090)
    k_bf16 = (
        torch.randn(
            (num_pages * page_size, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.4
    )
    index_cache = torch.zeros(
        (num_pages, page_size * 68), dtype=torch.uint8, device=device
    )
    q_bf16 = (
        torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.4
    )
    q_weights = (
        torch.rand((rows, 32), dtype=torch.bfloat16, device=device, generator=gen) + 0.1
    ).contiguous()
    pt_tok = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None, :]
        .expand(rows, num_pages)
        .contiguous()
    )
    cache_lens = torch.full((rows,), ctx_len, dtype=torch.int32, device=device)
    active_w = torch.tensor([ctx_len], dtype=torch.int32, device=device)
    out_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
    arena = ScratchArena(device, overlap=True)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-l36-score-paths",
        workload_schema="l36-score-paths",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        selector = PreparedMXFP4Indexer(
            q_bf16,
            q_weights,
            index_cache,
            pt_tok,
            cache_lens,
            active_w,
            out_idx,
            page_size=page_size,
            session=session,
            name="l36_sel",
            workspace=arena,
            mode="decode",
        ).functional(session=session)
        session.tune(show_progress=False)

    selector.write_keys(
        k_bf16, torch.arange(num_pages * page_size, dtype=torch.int64, device=device)
    )

    def _assert_match(sel_got, scr_got, sel_ref, scr_ref, label: str):
        assert sel_got.shape == (rows, 512)
        if scr_got is not None:
            assert scr_got.shape == (rows, 512)
            assert (
                bool(torch.isfinite(scr_got).all())
                and float(scr_got.abs().max().item()) > 0.0
            )
        for r in range(rows):
            ref_map = {
                int(p): float(s)
                for p, s in zip(sel_ref[r].cpu().tolist(), scr_ref[r].cpu().tolist())
            }
            got_list = sel_got[r].cpu().tolist()
            common = set(got_list) & set(ref_map.keys())
            assert len(common) >= 500, (
                f"{label} row {r}: only {len(common)}/512 common indices"
            )
            if scr_got is not None:
                got_map = {
                    int(p): float(s)
                    for p, s in zip(got_list, scr_got[r].cpu().tolist())
                }
                for p in common:
                    assert got_map[p] == ref_map[p], (
                        f"{label} row {r} pos {p}: {got_map[p]} != {ref_map[p]}"
                    )

    # Path 3: non-tree main stream (with and without output_scores).
    direct_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    sel_direct, scr_direct = selector(
        q_bf16, q_weights, pt_tok, cache_lens, active_w, output_scores=direct_scores
    )
    sel_noscore = selector(q_bf16, q_weights, pt_tok, cache_lens, active_w)
    assert isinstance(sel_noscore, torch.Tensor)
    _assert_match(sel_noscore, None, sel_direct, scr_direct, "non_tree_noscore")

    # Path 1: tree_verify main stream (_run_selector_with_scores).
    res_sel, res_scr, _, _, _, _ = _run_selector_with_scores(
        selector, q_bf16, q_weights, pt_tok, cache_lens, active_w
    )
    _assert_match(res_sel, res_scr, sel_direct, scr_direct, "tree_verify")

    # Path 2: IndexSideChain._run_query_with_selector (capture_scores=True vs False).
    cands_t = (
        torch.arange(ctx_len, dtype=torch.int32, device=device)[None, :]
        .expand(rows, ctx_len)
        .contiguous()
    )
    ccnt_t = torch.full((rows,), ctx_len, dtype=torch.int32, device=device)
    arena_side = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-l36-side-chain",
        workload_schema="l36-side-chain",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as side_session:
        side_session.register_scratch(arena_side)
        sel_cands = PreparedMXFP4Indexer(
            q_bf16,
            q_weights,
            index_cache,
            pt_tok,
            cache_lens,
            active_w,
            out_idx,
            candidates=cands_t,
            counts=ccnt_t,
            page_size=page_size,
            session=side_session,
            name="l36_sel_cands",
            workspace=arena_side,
            mode="decode",
        ).functional(session=side_session)
        side_session.tune(show_progress=False)

    class _FakeIndexQ:
        def allocate(self, dev):
            return (
                torch.empty((rows, 32 * 128), dtype=torch.bfloat16, device=dev),
                torch.empty((1,), dtype=torch.uint8, device=dev),
                (),
            )

        def run_into(self, _qlow, out_iq, _ws, *, encoded_bases=None):
            out_iq.copy_(q_bf16.reshape(rows, 32 * 128))

    class _FakeIndexW:
        def allocate(self, dev):
            return torch.empty((rows, 32), dtype=torch.bfloat16, device=dev)

        def run_into(self, _src, out_w):
            out_w.copy_(q_weights)

    fake_attn = SimpleNamespace(
        selectors=[sel_cands],
        global_kv=None,
        concurrent_query=None,
        index_query=_FakeIndexQ(),
        index_weight=_FakeIndexW(),
        index_angles=SimpleNamespace(split=False, apply=lambda _q, _ang: None),
        index_query_uses_norm_quant=False,
        index_query_dense_rope=False,
        indexer_query_rows=rows,
        index_query_fused_rope=False,
        layer=36,
        candidate_source=20,
        is_candidate_producer=False,
        uses_candidates=True,
        use_request_page_table=False,
    )
    side_with_scores = IndexSideChain(
        fake_attn, device, run_selector_on_side=True, capture_scores=True
    )
    side_no_scores = IndexSideChain(
        fake_attn, device, run_selector_on_side=True, capture_scores=False
    )
    dummy_qlow = torch.zeros((rows, 16), dtype=torch.bfloat16, device=device)
    dummy_src = torch.zeros((rows, 16), dtype=torch.bfloat16, device=device)
    dummy_ang = torch.zeros((rows, 64), dtype=torch.float32, device=device)
    sel_inputs = (pt_tok, cache_lens, active_w, cands_t, ccnt_t, None, None)

    sel_side, scr_side = side_with_scores.finish_selected(
        side_with_scores.start(
            dummy_src, dummy_qlow, dummy_ang, selector_inputs=sel_inputs
        ),
        dummy_qlow,
    )
    _assert_match(sel_side, scr_side, sel_direct, scr_direct, "index_side_scores")
    sel_side_ns = side_no_scores.finish_selected(
        side_no_scores.start(
            dummy_src, dummy_qlow, dummy_ang, selector_inputs=sel_inputs
        ),
        dummy_qlow,
    )
    assert isinstance(sel_side_ns, torch.Tensor)
    _assert_match(sel_side_ns, None, sel_direct, scr_direct, "index_side_noscore")

    # Path 4: PreparedAttention.run_prefix score capture.
    prefix_attn = object.__new__(PreparedAttention)
    prefix_attn.layer = 36
    prefix_attn.ratio = 1
    prefix_attn.dfly_indexed = False
    prefix_attn.mode = "prefill"
    prefix_attn.selectors = [selector]
    prefix_attn.indexer_query_rows = rows
    prefix_attn.capture_output_scores = True
    prefix_attn.is_candidate_producer = False
    prefix_attn.uses_candidates = False
    prefix_attn.use_request_page_table = False
    prefix_attn.dedup_map_indexed = False
    prefix_attn.mla_fused_q_rope = True
    prefix_attn.fused_query_rope = False
    prefix_attn.index_query_fused_rope = False
    prefix_attn.index_query_uses_norm_quant = False
    prefix_attn.fused_mxfp8_wo = False
    prefix_attn.concurrent_query = None
    prefix_attn.index_side = None
    prefix_attn.global_kv = None
    prefix_attn.projections = {
        "qkv_a": lambda _x: torch.zeros(
            (rows, 1280 + 512), dtype=torch.bfloat16, device=device
        )
    }
    prefix_attn.fused_qkv_norm_rope = False
    prefix_attn.norm_quant = None
    prefix_attn.query_norm = lambda x: x
    prefix_attn.window_norm = lambda x: x
    prefix_attn.angles = SimpleNamespace(apply=lambda _v, _a: None)
    prefix_attn._project_q_b_with_rope = lambda *a, **k: torch.zeros(
        (rows, 16, 512), dtype=torch.bfloat16, device=device
    )
    prefix_attn.window_cache = None
    prefix_attn.window_writer = lambda *a, **k: None
    prefix_attn._project_index_q_with_rope = lambda *a, **k: q_bf16
    prefix_attn.index_weight = lambda _x: q_weights
    prefix_meta = SimpleNamespace(
        page_table=pt_tok,
        token_page_table=pt_tok,
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device),
        requests=torch.zeros((rows,), dtype=torch.int32, device=device),
    )
    prefix_geom = CompressionGeometry(
        slots=torch.arange(rows, dtype=torch.int64, device=device),
        lengths=cache_lens,
        index_lengths=cache_lens,
        active_width=active_w,
        position=torch.arange(rows, dtype=torch.int64, device=device),
    )
    prefix_indices = AttentionGeometry(
        window_slots=torch.arange(rows, dtype=torch.int64, device=device),
        window_indices=torch.zeros((rows, 1), dtype=torch.int32, device=device),
        window_lengths=torch.ones((rows,), dtype=torch.int32, device=device),
        window_page_size=128,
        position=torch.arange(rows, dtype=torch.int64, device=device),
        ratios={1: prefix_geom},
        angles={(False, 0): dummy_ang, (True, 0): dummy_ang},
    )
    pref_scores_out = torch.empty((rows, 512), dtype=torch.float32, device=device)
    pref_scores_cap: list[torch.Tensor] = []
    _, _, _, (pref_sel, _, _), _, _ = prefix_attn.run_prefix(
        dummy_src,
        prefix_meta,
        (None, None, None),
        indices=prefix_indices,
        window_cache=torch.zeros((1, 128, 512), dtype=torch.bfloat16, device=device),
        committed_scores_out=pref_scores_out,
        committed_scores_capture=pref_scores_cap,
    )
    _assert_match(pref_sel, pref_scores_out, sel_direct, scr_direct, "run_prefix")
    assert len(pref_scores_cap) == 1 and torch.equal(
        pref_scores_cap[0], pref_scores_out
    )

    # Path 5: GPU widen-8 commit from captured Layer 36 scores slot.
    gkv_gpu = GlobalKVIndexState.allocate(
        slots=16, device=device, topk=512, widen_width=8
    )
    meta_tail = SimpleNamespace(
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device=device),
        state_rows=torch.tensor([3], dtype=torch.int64, device=device),
        starts=torch.tensor([ctx_len - rows], dtype=torch.int64, device=device),
        lengths=torch.tensor([rows], dtype=torch.int32, device=device),
    )
    gkv_gpu.commit(pref_sel, meta_tail.lengths, meta_tail, scores=pref_scores_out)
    exp_l36 = _right_widen_reference(
        pref_sel[-1].cpu().tolist(),
        pref_scores_out[-1].cpu().tolist(),
        ctx_len,
        8,
        k=512,
    )
    assert gkv_gpu.indices[3].cpu().tolist() == exp_l36


@dataclass(frozen=True)
class _CommitMeta:
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor


class _AOTCommitAndPreFFNForward:
    """Module-level callable for Ignition AOT compile/serialize/reload of widen-8 commit + pre-FFN 4-lane tap."""

    def __init__(
        self,
        idx_state: GlobalKVIndexState,
        tap: PreparedGlobalKVTap,
        l36_sel: torch.Tensor,
        l36_scr: torch.Tensor,
        l36_counts: torch.Tensor,
        l36_qsl: torch.Tensor,
        l36_starts: torch.Tensor,
        state_rows: torch.Tensor,
        x_norm: torch.Tensor,
        res4: torch.Tensor,
        positions: torch.Tensor,
        draft_starts: torch.Tensor,
        page_table: torch.Tensor,
        out4: torch.Tensor,
    ) -> None:
        self.idx_state = idx_state
        self.tap = tap
        self.l36_sel = l36_sel
        self.l36_scr = l36_scr
        self.l36_counts = l36_counts
        self.l36_meta = _CommitMeta(
            query_start_loc=l36_qsl,
            state_rows=state_rows,
            starts=l36_starts,
        )
        self.state_rows = state_rows
        self.x_norm = x_norm
        self.res4 = res4
        self.positions = positions
        self.draft_starts = draft_starts
        self.page_table = page_table
        self.out4 = out4

    def __call__(self):
        self.idx_state.commit(
            self.l36_sel, self.l36_counts, self.l36_meta, scores=self.l36_scr
        )
        injected = self.tap.forward_pre_ffn_4lane(
            self.x_norm,
            self.res4,
            positions=self.positions,
            starts=self.draft_starts,
            page_table=self.page_table,
            index_table=self.idx_state.indices,
            state_rows=self.state_rows,
        )
        self.out4.copy_(injected)


@torch.no_grad()
def test_split_mhc_pre_ffn_4lane_chain_and_aot_cuda(tmp_path):
    """SplitLaggedMHC pre-FFN 4-lane chain matches FP32 reference and AOT serialize/reload matches eager."""
    assert _GLOBAL_KV_TAP_EXTEND_MIN_ROWS == 65
    device = torch.device("cuda:0")
    eps = 1e-6
    num_pages, k_sel = 8, 512
    freqs = (
        10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0)
    ).contiguous()
    latent_page = _seed_nvfp4_latent_pages(num_pages, device, seed=555)
    tap_w = _make_tap_weights(
        device, placement="pre_mtp2_ffn", index_widen_width=8, seed=2026
    )

    for sm_b in (2, 8):
        sm_rows = sm_b * 8
        sm_gen = torch.Generator(device=device).manual_seed(6000 + sm_rows)
        sm_att = (
            torch.randn(
                (sm_rows, 5120), dtype=torch.bfloat16, device=device, generator=sm_gen
            )
            * 0.4
        ).contiguous()
        sm_res = (
            torch.randn(
                (sm_rows, 4, 5120),
                dtype=torch.bfloat16,
                device=device,
                generator=sm_gen,
            )
            * 0.5
        ).contiguous()
        sm_post = torch.rand(
            (sm_rows, 4), dtype=torch.float32, device=device, generator=sm_gen
        )
        sm_comb = (
            torch.eye(4, dtype=torch.float32, device=device)[None, :, :]
            .expand(sm_rows, 4, 4)
            .contiguous()
        )
        sm_amix = torch.softmax(
            torch.randn(
                (sm_rows, 4), dtype=torch.float32, device=device, generator=sm_gen
            ),
            dim=-1,
        ).contiguous()
        sm_fn = (
            torch.randn(
                (24, 4 * 5120), dtype=torch.float32, device=device, generator=sm_gen
            )
            * 0.01
        ).contiguous()
        sm_scale = torch.full((3,), 0.1, dtype=torch.float32, device=device)
        sm_base = torch.zeros((24,), dtype=torch.float32, device=device)
        ffn_norm_w = (
            0.8
            + 0.4
            * torch.rand((5120,), dtype=torch.bfloat16, device=device, generator=sm_gen)
        ).contiguous()
        tap_mhc_w = MHCWeights(
            fn=sm_fn, scale=sm_scale, base=sm_base, norm=tap_w.in_norm
        )
        ffn_mhc_w = MHCWeights(fn=sm_fn, scale=sm_scale, base=sm_base, norm=ffn_norm_w)
        sm_idx = GlobalKVIndexState.allocate(
            slots=sm_b + 4, device=device, topk=k_sel, widen_width=8
        )
        sm_idx.indices.copy_(
            torch.arange(k_sel, dtype=torch.int32, device=device)[None, :].expand(
                sm_b + 4, k_sel
            )
        )
        sm_starts = torch.full((sm_b,), 600, dtype=torch.int64, device=device)
        sm_srows = torch.arange(1, sm_b + 1, dtype=torch.int64, device=device)
        sm_pt = (
            torch.arange(num_pages, dtype=torch.int32, device=device)[None, :]
            .expand(sm_b, num_pages)
            .contiguous()
        )
        sm_pos = (
            torch.arange(600, 608, dtype=torch.int64, device=device)[None, :]
            .expand(sm_b, 8)
            .reshape(-1)
            .contiguous()
        )
        sm_arena = ScratchArena(device, overlap=True)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"test-split-mhc-b{sm_b}",
            workload_schema=f"split-mhc-pre-ffn-b{sm_b}",
            numerical_policy="checkpoint",
            compile_workers=4,
            autotune_effort="off",
        ) as sm_sess:
            sm_sess.register_scratch(sm_arena)
            tap_hc = SplitLaggedMHC(
                (sm_att, sm_res, sm_post, sm_comb),
                tap_mhc_w,
                session=sm_sess,
                workspace=sm_arena,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=eps,
                experts=None,
                compile_post_y=True,
            ).functional()
            ffn_hc = SplitLaggedMHC(
                (sm_res,),
                ffn_mhc_w,
                session=sm_sess,
                workspace=sm_arena,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=eps,
                experts=None,
                compile_post_y=True,
            ).functional()
            sm_tap = PreparedGlobalKVTap(
                tap_w,
                latent_page,
                freqs,
                eps=eps,
                page_size=PAGE_TOKENS,
                session=sm_sess,
                name=f"sm_tap_b{sm_b}",
                workspace=sm_arena,
                max_rows=sm_rows,
                k_sel=k_sel,
            )
            sm_sess.tune(show_progress=False)

            h_mid, x_norm_sm, pq0, pq1 = tap_hc.post_y_norm(
                sm_att, sm_res, sm_post, sm_comb, pre_mix=sm_amix
            )
            assert pq0 is None and pq1 is None
            h_mid_t = sm_tap.forward_pre_ffn_4lane(
                x_norm_sm,
                h_mid,
                positions=sm_pos,
                starts=sm_starts,
                page_table=sm_pt,
                index_table=sm_idx.indices,
                state_rows=sm_srows,
            )
            res_out_sm, norm_ffn_sm, _, _ = ffn_hc.post_y_norm(h_mid_t, pre_mix=sm_amix)
            pend_sh = ffn_hc.start_sinkhorn(res_out_sm, norm_ffn_sm)
            f_post, f_comb, f_next_mix = ffn_hc.finish_sinkhorn(pend_sh, norm_ffn_sm)
            assert torch.equal(res_out_sm, h_mid_t)
            assert (
                bool(torch.isfinite(f_post).all())
                and bool(torch.isfinite(f_comb).all())
                and bool(torch.isfinite(f_next_mix).all())
            )
            cf_ref = (h_mid_t.float() * sm_amix[:, :, None]).sum(dim=1)
            nf_ref = (
                cf_ref
                * torch.rsqrt(cf_ref.square().mean(-1, keepdim=True) + eps)
                * ffn_norm_w.float()
            ).to(torch.bfloat16)
            assert (
                float((norm_ffn_sm.float() - nf_ref.float()).abs().max().item()) < 0.04
            )

            if sm_b == 2:
                # AOT compile, serialize, and reload widen-8 commit + forward_pre_ffn_4lane.
                l36_sel = torch.randint(
                    0,
                    700,
                    (sm_rows, k_sel),
                    dtype=torch.int32,
                    device=device,
                    generator=sm_gen,
                )
                l36_scr = torch.randn(
                    (sm_rows, k_sel),
                    dtype=torch.float32,
                    device=device,
                    generator=sm_gen,
                )
                l36_counts = torch.tensor([5, 7], dtype=torch.int32, device=device)
                l36_qsl = torch.arange(
                    0, sm_rows + 1, 8, dtype=torch.int32, device=device
                )
                l36_starts = torch.tensor([700, 720], dtype=torch.int64, device=device)
                out4_aot = torch.empty_like(h_mid)
                mod = _AOTCommitAndPreFFNForward(
                    sm_idx,
                    sm_tap,
                    l36_sel,
                    l36_scr,
                    l36_counts,
                    l36_qsl,
                    l36_starts,
                    sm_srows,
                    x_norm_sm,
                    h_mid,
                    sm_pos,
                    sm_starts,
                    sm_pt,
                    out4_aot,
                )
                mod()
                eager_out = out4_aot.clone()
                eager_idx = sm_idx.indices[1:3].clone()
                recipes_root = Path(hyperflare_recipes.__file__).resolve().parent
                art_path = tmp_path / "aot_widen8_pre_ffn_4lane.bin"
                payload = dumps(mod)
                with (
                    source_roots((("hyperflare_recipes", recipes_root),)),
                    bind_device(device),
                ):
                    loaded_mod = loads(payload)
                    aot_forward(loaded_mod).save_compiled_function(str(art_path))
                assert art_path.is_file() and art_path.stat().st_size > 0
                with art_path.open("rb") as fh, bind_device(device):
                    reloaded = torch.compiler.load_compiled_function(fh)
                sm_idx.indices.fill_(-1)
                out4_aot.zero_()
                reloaded(mod)
                torch.cuda.synchronize()
                assert torch.equal(sm_idx.indices[1:3], eager_idx)
                assert (
                    float((out4_aot.float() - eager_out.float()).abs().max().item())
                    < 1e-3
                )


@torch.no_grad()
def test_full_draft_all_placements_real_checkpoint_cuda():
    """Full 3-layer PreparedDraft parity across post_mtp2, pre_mtp2_ffn, and pre_mtp1_ffn placements."""
    snap_env = os.environ.get("FLARE_DEEPSEEK41_SNAPSHOT")
    if not snap_env or not Path(snap_env).expanduser().is_dir():
        pytest.skip(
            "requires FLARE_DEEPSEEK41_SNAPSHOT pointing to a DeepSeek-V4.1 checkpoint directory"
        )
    ckpt = Path(snap_env).expanduser()
    device = torch.device("cuda:0")
    gc.collect()
    torch.cuda.empty_cache()

    manifest = inspect_indexed_checkpoint(ckpt)
    shard = TensorParallelShard(rank=0, world_size=4)
    head_start, head_stop = shard.padded_partition(129280, alignment=64)
    with DeepSeekWeightLoader(
        manifest, device, shard=shard, prefixes=("embed", "mtp."), dspark=True
    ) as loader:
        cfg = loader.config
        embed_w = loader.load_tensor("embed.weight")
        head_w = embed_w[: head_stop - head_start]
        draft_layers = tuple(
            loader.load_layer(i, draft=True) for i in range(cfg.draft.layers)
        )
        draft_norm = loader.load_tensor(f"mtp.{cfg.draft.layers - 1}.norm.weight")

    eps = float(cfg.text["rms_norm_eps"])
    rotary = Rotary(cfg, device)
    pool = ContinuationPool.allocate(cfg, slots=16, pages=8, device=device, dspark=True)
    pool.backing.zero_()
    pool.pages["layer20.latent_page"].copy_(
        _seed_nvfp4_latent_pages(8, device, seed=777)
    )
    idx_state = GlobalKVIndexState.allocate(
        slots=16, device=device, topk=512, widen_width=8
    )
    idx_state.indices.copy_(
        torch.arange(512, dtype=torch.int32, device=device)[None, :].expand(16, 512)
    )

    tap_post = _make_tap_weights(
        device, placement="post_mtp2", index_widen_width=1, seed=3001
    )
    tap_p2 = _make_tap_weights(
        device, placement="pre_mtp2_ffn", index_widen_width=8, seed=3002
    )
    tap_p1 = _make_tap_weights(
        device, placement="pre_mtp1_ffn", index_widen_width=8, seed=3003
    )
    tap_p2_zero = _make_tap_weights(
        device, placement="pre_mtp2_ffn", index_widen_width=8, o_up_scale=0.0, seed=3002
    )
    tap_p1_zero = _make_tap_weights(
        device, placement="pre_mtp1_ffn", index_widen_width=8, o_up_scale=0.0, seed=3003
    )

    def _make_weights(tap_w):
        return SimpleNamespace(
            config=cfg,
            shard=shard,
            embedding=embed_w,
            head=head_w,
            draft=SimpleNamespace(
                layers=draft_layers,
                norm=draft_norm,
                draft_head=None,
                global_kv_tap=tap_w,
            ),
        )

    weights_by_tag = {
        "no_tap": _make_weights(tap_post),
        "post_mtp2": _make_weights(tap_post),
        "pre_mtp2_ffn": _make_weights(tap_p2),
        "pre_mtp1_ffn": _make_weights(tap_p1),
        "pre_mtp2_zero": _make_weights(tap_p2_zero),
        "pre_mtp1_zero": _make_weights(tap_p1_zero),
    }
    batches = (1, 2, 4, 8)
    inputs_by_b = {}
    for b in batches:
        tokens = b * 8
        sc = DraftScratch.allocate(
            tokens,
            tokens,
            shard.world_size,
            device,
            experts=cfg.draft.experts,
            top_k=cfg.draft.top_k,
        )
        toks = torch.arange(200, 200 + tokens, dtype=torch.int64, device=device) % 10000
        pos = (
            torch.arange(520, 528, dtype=torch.int64, device=device)[None, :]
            .expand(b, 8)
            .reshape(-1)
            .contiguous()
        )
        meta = _build_metadata(
            token_ids=toks,
            positions=pos,
            starts=torch.full((b,), 520, dtype=torch.int64, device=device),
            lengths=torch.full((b,), 8, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            page_table=torch.arange(8, dtype=torch.int32, device=device)[None, :]
            .expand(b, 8)
            .contiguous(),
            max_query_tokens=8,
        )
        inputs_by_b[b] = (sc, meta)

    policy = DeepSeek41TP3Policy(
        world_size=4,
        prefill_chunk_size=128,
        row_shard_prefill=False,
        row_shard_attention=False,
        decode=DecodeFusionPolicy(
            persistent_decode=True,
            persistent_decode_max_tokens=128,
        ),
    )
    arena = ScratchArena(device, overlap=True)
    drafts: dict[tuple[str, int], PreparedDraft] = {}
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-global-kv-tap-placements",
        workload_schema="deepseek41-global-kv-tap-placements",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        for b in batches:
            sc, meta = inputs_by_b[b]
            for tag, use_tap in (
                ("no_tap", False),
                ("post_mtp2", True),
                ("pre_mtp2_ffn", True),
                ("pre_mtp1_ffn", True),
                ("pre_mtp2_zero", True),
                ("pre_mtp1_zero", True),
            ):
                drafts[(tag, b)] = PreparedDraft(
                    weights_by_tag[tag],
                    sc,
                    meta,
                    pool,
                    runtime=None,
                    vocabulary_runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"{tag}_b{b}",
                    workspace=arena,
                    vocabulary_parallel=True,
                    global_kv_index_state=idx_state,
                    use_global_kv_tap=use_tap,
                    slice_final_ffn=True,
                    block_size=8,
                    policy=policy,
                )
        for b in (1, 2):
            sc, meta = inputs_by_b[b]
            for tag in ("post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"):
                drafts[(f"{tag}_s04", b)] = PreparedDraft(
                    weights_by_tag[tag],
                    sc,
                    meta,
                    pool,
                    runtime=None,
                    vocabulary_runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"{tag}_s04_b{b}",
                    workspace=arena,
                    vocabulary_parallel=True,
                    logit_slice=(0, 4),
                    backbone=drafts[(tag, b)],
                    global_kv_index_state=idx_state,
                    use_global_kv_tap=True,
                    slice_final_ffn=True,
                    block_size=8,
                    policy=policy,
                )
        session.tune(show_progress=False)

        for b in batches:
            d_p2 = drafts[("pre_mtp2_ffn", b)]
            d_p1 = drafts[("pre_mtp1_ffn", b)]
            assert d_p2.tap_placement == "pre_mtp2_ffn"
            assert (
                d_p2.final_attention is not None
                and d_p2.final_ffn is not None
                and d_p2.final_ffn.has_pre_ffn_tap
            )
            assert (
                len(d_p2.layers) == 2 and d_p2.layers[0].persistent_decode is not None
            )
            assert d_p2.layers[-1].persistent_decode is not None
            assert d_p1.tap_placement == "pre_mtp1_ffn"
            assert (
                d_p1.mid_attention is not None
                and d_p1.mid_ffn is not None
                and d_p1.mid_ffn.has_pre_ffn_tap
            )
            assert d_p1.mid_ffn.defer_post is True
            assert (
                len(d_p1.layers) == 1 and d_p1.layers[0].persistent_decode is not None
            )
            assert (
                len(d_p1.post_mid_layers) == 1
                and d_p1.post_mid_layers[0].persistent_decode is not None
            )
            assert d_p1.head_hidden_pre_sliced is False

            _, meta = inputs_by_b[b]
            _, _, feat_notap = drafts[("no_tap", b)](meta)
            lg_post, _, feat_post = drafts[("post_mtp2", b)](meta)
            lg_p2, _, feat_p2 = drafts[("pre_mtp2_ffn", b)](meta)
            lg_p1, _, feat_p1 = drafts[("pre_mtp1_ffn", b)](meta)
            _, _, feat_p2z = drafts[("pre_mtp2_zero", b)](meta)
            _, _, feat_p1z = drafts[("pre_mtp1_zero", b)](meta)

            for lg, feat in ((lg_post, feat_post), (lg_p2, feat_p2), (lg_p1, feat_p1)):
                assert bool(torch.isfinite(lg).all()) and bool(
                    torch.isfinite(feat["head_hidden"]).all()
                )
                assert (
                    float(
                        (feat["head_hidden"] - feat_notap["head_hidden"])
                        .abs()
                        .max()
                        .item()
                    )
                    > 1e-2
                )

            p2z_rel = float(
                (
                    (feat_p2z["head_hidden"] - feat_notap["head_hidden"]).float().norm()
                    / feat_notap["head_hidden"].float().norm().clamp_min(1e-6)
                ).item()
            )
            p1z_rel = float(
                (
                    (feat_p1z["head_hidden"] - feat_notap["head_hidden"]).float().norm()
                    / feat_notap["head_hidden"].float().norm().clamp_min(1e-6)
                ).item()
            )
            assert p2z_rel < 2e-2 and p1z_rel < 2e-2

            # Direct FP32 seam check at pre_mtp2_ffn injection point.
            sel_b = idx_state.indices.index_select(0, meta.state_rows)
            kv_ref, kv_valid_ref = dequantize_packed_global_kv_cpu(
                pool.pages["layer20.latent_page"].cpu(),
                meta.page_table.cpu(),
                sel_b.cpu(),
                meta.starts.cpu(),
                page_size=PAGE_TOKENS,
            )
            emb = d_p2.embedding(
                token_ids=meta.token_ids, num_rows=meta.live_counts[:1]
            )
            inc = (emb[:, None, :].expand(-1, 4, -1).contiguous(),)
            pm = torch.zeros((emb.shape[0], 4), dtype=torch.float32, device=device)
            pm[:, 0].fill_(1.0)
            idx = d_p2.window_metadata(meta)
            sel0 = (
                torch.full((emb.shape[0], 512), -1, dtype=torch.int32, device=device),
                None,
                None,
            )
            for layer in d_p2.layers:
                inc, pm, _, sel0 = layer(inc, pm, meta, idx, sel0)
            att2, res2, post2, comb2, amix2, _, _ = d_p2.final_attention(
                inc, pm, meta, idx, sel0
            )
            h_mid2_live = d_p2.final_ffn.attn_post(
                d_p2.final_ffn.attention_reduce(att2), res2, post2, comb2
            )
            _, xn2_live = _draft_collapse_and_rmsnorm(
                h_mid2_live,
                amix2,
                d_p2.final_ffn._tap_in_norm,
                d_p2.final_ffn._norm_eps,
                positions=meta.positions,
            )
            h_mid2_got = d_p2.final_ffn._apply_pre_ffn_tap(
                xn2_live,
                h_mid2_live,
                meta,
                (
                    d_p2.global_kv_tap,
                    meta.positions,
                    meta.starts,
                    meta.page_table,
                    None,
                    idx_state,
                ),
            )
            delta2_ref = _tap_delta_fp32_reference(
                tap_p2,
                rotary.frequencies[True],
                xn2_live,
                positions=meta.positions,
                kv=kv_ref.to(device),
                kv_valid=kv_valid_ref.to(device),
                eps=eps,
                pre_normed=True,
            )
            h_mid2_exp = (h_mid2_live.float() + delta2_ref.unsqueeze(1)).to(
                torch.bfloat16
            )
            seam_rel = float(
                (
                    (h_mid2_got.float() - h_mid2_exp.float()).norm()
                    / h_mid2_exp.float().norm().clamp_min(1e-6)
                ).item()
            )
            assert seam_rel < 5e-3

        for b in (1, 2):
            assert (
                drafts[("pre_mtp2_ffn_s04", b)].final_attention
                is drafts[("pre_mtp2_ffn", b)].final_attention
            )
            assert drafts[("pre_mtp2_ffn_s04", b)].final_ffn.head_rows == b * 4
            assert (
                drafts[("pre_mtp1_ffn_s04", b)].mid_attention
                is drafts[("pre_mtp1_ffn", b)].mid_attention
            )
            assert (
                drafts[("pre_mtp1_ffn_s04", b)].mid_ffn
                is drafts[("pre_mtp1_ffn", b)].mid_ffn
            )
            assert (
                drafts[("pre_mtp1_ffn_s04", b)].global_kv_tap
                is drafts[("pre_mtp1_ffn", b)].global_kv_tap
            )

    weights_by_tag.clear()
    drafts.clear()
    gc.collect()
    torch.cuda.empty_cache()


def test_global_kv_tap_draft_collapse_and_mla_fused_no_optional_aliasing_compiled_cuda():
    """torch.compile(fullgraph=True) parity for _draft_collapse_and_rmsnorm(positions=None) and _forward_b12x_mla_fused(emit_ss=False)."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.global_kv_tap import (
        PreparedGlobalKVTap,
        _draft_collapse_and_rmsnorm,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(913)
    rows, dim = 4, 256
    res4 = torch.randn((rows, 4, dim), dtype=torch.bfloat16, device=device) * 0.2
    mix = torch.softmax(
        torch.randn((rows, 4), dtype=torch.float32, device=device), dim=-1
    )
    norm_w = torch.ones((dim,), dtype=torch.bfloat16, device=device)

    h_e, n_e = _draft_collapse_and_rmsnorm(res4, mix, norm_w, 1e-6, positions=None)

    @torch.compile(fullgraph=True)
    def _compiled_collapse(r, m, w):
        return _draft_collapse_and_rmsnorm(r, m, w, 1e-6, positions=None)

    h_c, n_c = _compiled_collapse(res4, mix, norm_w)
    torch.cuda.synchronize()
    assert torch.equal(h_c, h_e)
    assert torch.equal(n_c, n_e)

    # _forward_b12x_mla_fused with emit_ss=False for both 4-lane injection and plain (no residual) mode.
    batch, m_len, k_sel = 2, 2, 64
    total_rows = batch * m_len
    num_heads, head_dim, q_rank, o_rank = 16, 512, 64, 64
    tap = object.__new__(PreparedGlobalKVTap)
    tap.weights = SimpleNamespace(
        q_down=torch.randn((q_rank, dim), dtype=torch.bfloat16, device=device) * 0.05,
        q_norm=torch.ones((q_rank,), dtype=torch.bfloat16, device=device),
        q_up=torch.randn(
            (num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=device
        )
        * 0.05,
        o_down=torch.randn(
            (o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.05,
        o_up=torch.randn((dim, o_rank), dtype=torch.bfloat16, device=device) * 0.05,
    )
    tap.latent_page = torch.zeros((2, 64 * 288), dtype=torch.uint8, device=device)
    tap.frequencies = torch.linspace(0.01, 1.0, 32, dtype=torch.float32, device=device)
    tap.eps = 1e-6
    tap.page_size = 64
    tap.dim = dim
    tap.head_dim = head_dim
    tap.num_heads = num_heads
    tap.q_rank = q_rank
    tap.o_rank = o_rank
    tap._q_down_split_k = 1
    tap._has_aux_stream = False
    tap._aux_stream_handle = 0
    tap._use_fused_small_m = True
    tap._mla_rows = total_rows
    tap._mla_k_sel = k_sel
    tap._swa_lengths = torch.zeros((total_rows,), dtype=torch.int32, device=device)
    tap._mla = lambda q, *_a, **_kw: q * 0.5

    x_norm = torch.randn((total_rows, dim), dtype=torch.bfloat16, device=device) * 0.2
    positions = torch.tensor([10, 11, 20, 21], dtype=torch.int64, device=device)
    starts = torch.tensor([10, 20], dtype=torch.int64, device=device)
    page_table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    index_table = torch.full((4, k_sel), -1, dtype=torch.int32, device=device)
    index_table[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)

    for use_4lane in (True, False):
        out_e = tap._forward_b12x_mla_fused(
            x_norm,
            positions=positions,
            starts=starts,
            page_table=page_table,
            index_src=index_table,
            state_rows=state_rows,
            use_state_table=True,
            batch=batch,
            k_sel=k_sel,
            residual_4lane=res4 if use_4lane else None,
            residual_add=None,
            draft_norm_weight=None,
        )

        @torch.compile(fullgraph=True)
        def _compiled_fused(xn, r4, pos, st, pt, idx, sr, _flag=use_4lane):
            return tap._forward_b12x_mla_fused(
                xn,
                positions=pos,
                starts=st,
                page_table=pt,
                index_src=idx,
                state_rows=sr,
                use_state_table=True,
                batch=batch,
                k_sel=k_sel,
                residual_4lane=r4 if _flag else None,
                residual_add=None,
                draft_norm_weight=None,
            )

        out_c = _compiled_fused(
            x_norm, res4, positions, starts, page_table, index_table, state_rows
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out_c, out_e, rtol=1e-2, atol=1e-2)
