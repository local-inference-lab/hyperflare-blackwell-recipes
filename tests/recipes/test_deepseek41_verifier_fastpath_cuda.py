# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU verification for DeepSeek-V4.1 tree-verifier fast paths and 32K sparse-selection exactness."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b12x.sequence import engram

from hyperflare_recipes.components.mla_norm_quant import PreparedMLANormQuant
from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tree_ancestor_selection import (
    _build_tree_global_kv_geometry,
    _merge_tree_ancestors_into_selected,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionIndices,
    AttentionScratch,
    PAGE_TOKENS,
    PreparedAttention,
    PreparedGlobalKV,
    Rotary,
)
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.decoder import (
    Scratch,
    _join_aux_mean_cat,
    _launch_aux_mean_cat_cuda,
    _mean_four_streams_bf16,
    _start_aux_mean_cat,
)
from hyperflare_recipes.recipes.deepseek41.engram import PreparedTableRequests, Tables
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.components.collectives import order_barrier
from ignition.components.engram import EngramInputs
from ignition.components.readiness import ReadinessTimings
from ignition.preparation.compilation import compile_forward
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)


def _deepseek41_snapshot_path() -> Path:
    raw = os.environ.get("FLARE_DEEPSEEK41_SNAPSHOT")
    if not raw:
        pytest.skip(
            "Set FLARE_DEEPSEEK41_SNAPSHOT to run checkpoint-backed DeepSeek V4.1 CUDA tests"
        )
    path = Path(raw)
    if not path.exists():
        pytest.skip(f"DeepSeek V4.1 checkpoint not found at {path}")
    return path


def _make_session(device: torch.device, tag: str) -> RecordedPreparationSession:
    return RecordedPreparationSession(
        device=device,
        checkpoint=f"test-verifier-fastpath-{tag}",
        workload_schema="verifier-fastpath",
        numerical_policy="checkpoint",
        compile_workers=2,
        autotune_effort="off",
    )


def _build_metadata(
    *,
    token_ids: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    max_query_tokens: int,
    requests: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    device = positions.device
    total = int(positions.numel())
    batch = int(starts.numel())
    if query_start_loc is None:
        qsl = torch.cat(
            (
                torch.zeros((1,), dtype=torch.int32, device=device),
                lengths.to(torch.int32).cumsum(0, dtype=torch.int32),
            )
        )
    else:
        qsl = query_start_loc.to(torch.int32)
    if requests is None:
        reqs = torch.zeros((total,), dtype=torch.int32, device=device)
        qsl_l = qsl.cpu().tolist()
        for r in range(batch):
            reqs[qsl_l[r] : qsl_l[r + 1]] = r
    else:
        reqs = requests.to(torch.int32)
    token_page_table = page_table.index_select(
        0, reqs.clamp(0, batch - 1).long()
    ).contiguous()
    live_counts = torch.tensor([total, batch], dtype=torch.int32, device=device)
    sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    return SimpleNamespace(
        token_ids=token_ids,
        positions=positions,
        requests=reqs,
        query_start_loc=qsl,
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        sample_indices=sample_indices,
        max_query_tokens=max_query_tokens,
    )


def _synthetic_global_kv_weights(ratio: int, device: torch.device, seed: int) -> dict:
    gen = torch.Generator(device=device).manual_seed(seed)
    comp = {
        "values": (
            torch.randn((512, 5120), generator=gen, device=device, dtype=torch.bfloat16)
            * 0.02
        ),
        "norm": torch.ones((512,), device=device, dtype=torch.float32),
    }
    if ratio == 2:
        comp["gates"] = (
            torch.randn((512, 5120), generator=gen, device=device, dtype=torch.bfloat16)
            * 0.02
        )
    return {
        "compressor": comp,
        "index_k": (
            torch.randn((128, 512), generator=gen, device=device, dtype=torch.bfloat16)
            * 0.05
        ),
        "index_norm": torch.ones((128,), device=device, dtype=torch.bfloat16),
    }


def _minimal_config(layers: int = 21) -> ModelConfig:
    ratios = [0] * layers
    for lid in (2, 8, 14):
        if lid < layers:
            ratios[lid] = 2
    if 20 < layers:
        ratios[20] = 1
    cfg_dict = {
        "hidden_size": 5120,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": layers,
        "compress_ratios": ratios,
        "rope_theta": 10000.0,
        "compress_rope_theta": 1000000.0,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "type": "yarn",
        },
        "window_size": 128,
        "sliding_window": 128,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20],
        "candidate_source_layer_id": 20,
        "qk_rope_head_dim": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 1280,
        "num_attention_heads": 64,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "engram_layer_ids": [1, 13],
        "engram_vocab_size": 101,
        "engram_num_embeddings": [101, 101],
    }
    return ModelConfig(text=cfg_dict, quantization={}, vision=None)


# ---------------------------------------------------------------------------
# 1. Exact 32K Sparse-Selection Merge vs Stock b12x DSAFixedIndexerKernel
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("scratch_mode", ["inplace", "scratch_page"])
@pytest.mark.parametrize("committed_len", [511, 512, 513, 1024, 4096, 16384, 32768])
def test_32k_mxfp4_tree_merge_exactness_vs_b12x(
    ratio: int, scratch_mode: str, committed_len: int
):
    """Exact top-512 selection parity against b12x across 511..32768 keys including low/high/tie ancestors."""
    device = torch.device("cuda:0")
    page_size = PAGE_TOKENS // ratio
    tree_w = 8
    # Branching 8-node tree (root=0, depth up to 5):
    # 0 -> 1 -> 3 -> 5 -> 7
    # 0 -> 2 -> 4 -> 6
    parents_list = [-1, 0, 0, 1, 2, 3, 4, 5]
    depths_list = [0, 1, 1, 2, 2, 3, 3, 4]
    # Start position so committed_len == start // ratio; choose odd start for ratio=2 so root emits too!
    start_pos = committed_len * ratio + (1 if ratio == 2 else 0)
    positions_list = [start_pos + d for d in depths_list]

    # Allocate pages for committed history + staging page + optional extra page for reference causal branches.
    committed_pages = (committed_len + page_size - 1) // page_size
    # Ensure room for current page, next page, scratch page, and reference branch copies.
    max_blocks = committed_pages + 4
    num_pages = max_blocks + 2
    cache_width = page_size * 68
    tree_cache = torch.zeros((num_pages, cache_width), dtype=torch.uint8, device=device)
    ref_cache = torch.zeros((num_pages, cache_width), dtype=torch.uint8, device=device)

    gen = torch.Generator(device=device).manual_seed(1000 + ratio * 100 + committed_len)
    # Populate committed index keys directly in MXFP4 format via b12x write_keys.
    q_ex = torch.zeros((tree_w, 32, 128), dtype=torch.bfloat16, device=device)
    w_ex = torch.zeros((tree_w, 32), dtype=torch.bfloat16, device=device)
    pt_ex = (
        torch.arange(max_blocks, dtype=torch.int32, device=device)[None, :]
        .expand(tree_w, -1)
        .contiguous()
    )
    len_ex = torch.full((tree_w,), committed_len, dtype=torch.int32, device=device)
    active_ex = torch.tensor([committed_len], dtype=torch.int32, device=device)
    out_ex = torch.full((tree_w, 512), -1, dtype=torch.int32, device=device)

    # Single-query reference selector for independent causal branch scoring.
    q_ref_ex = torch.zeros((1, 32, 128), dtype=torch.bfloat16, device=device)
    w_ref_ex = torch.zeros((1, 32), dtype=torch.bfloat16, device=device)
    pt_ref_ex = torch.arange(max_blocks, dtype=torch.int32, device=device)[
        None, :
    ].contiguous()
    len_ref_ex = torch.tensor(
        [committed_len + tree_w], dtype=torch.int32, device=device
    )
    active_ref_ex = torch.tensor(
        [committed_len + tree_w], dtype=torch.int32, device=device
    )
    out_ref_ex = torch.full((1, 512), -1, dtype=torch.int32, device=device)

    arena = ScratchArena(device, overlap=False)
    with _make_session(device, "unit") as session:
        session.register_scratch(arena)
        tree_sel = PreparedMXFP4Indexer(
            q_ex,
            w_ex,
            tree_cache,
            pt_ex,
            len_ex,
            active_ex,
            out_ex,
            page_size=page_size,
            session=session,
            name="tree_sel",
            workspace=arena,
            mode="prefill",
        ).functional(session=session)
        ref_sel = PreparedMXFP4Indexer(
            q_ref_ex,
            w_ref_ex,
            ref_cache,
            pt_ref_ex,
            len_ref_ex,
            active_ref_ex,
            out_ref_ex,
            page_size=page_size,
            session=session,
            name="ref_sel",
            workspace=arena,
            mode="prefill",
        ).functional(session=session)
        session.tune(show_progress=False)

    # Write committed_len random keys into both caches at canonical slots [0, committed_len).
    chunk = 4096
    for off in range(0, committed_len, chunk):
        n = min(chunk, committed_len - off)
        k_chunk = torch.randn(
            (n, 128), generator=gen, device=device, dtype=torch.bfloat16
        )
        slots = torch.arange(off, off + n, dtype=torch.int64, device=device)
        tree_sel.write_keys(k_chunk, slots)
        ref_sel.write_keys(k_chunk, slots)

    # Build tree metadata and staging plan.
    pt_req = torch.arange(max_blocks, dtype=torch.int32, device=device)[
        None, :
    ].contiguous()
    scratch_page_id = (max_blocks - 1) if scratch_mode == "scratch_page" else -1
    meta = _build_metadata(
        token_ids=torch.arange(tree_w, dtype=torch.int64, device=device),
        positions=torch.tensor(positions_list, dtype=torch.int64, device=device),
        starts=torch.tensor([start_pos], dtype=torch.int64, device=device),
        lengths=torch.tensor([tree_w], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        page_table=pt_req,
        max_query_tokens=tree_w,
    )
    tree_parents = torch.tensor(parents_list, dtype=torch.int32, device=device)
    tree_plan = _build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=scratch_page_id
    )

    # Generate queries and weights (mix of positive and negative weights, scaled like DeepSeek V4.1).
    q_bf16 = torch.randn(
        (tree_w, 32, 128), generator=gen, device=device, dtype=torch.bfloat16
    )
    w_bf16 = torch.randn(
        (tree_w, 32), generator=gen, device=device, dtype=torch.bfloat16
    ) * (128**-0.5 * 32**-0.5)

    # Quantize queries once using the exact b12x quantizer.
    q_layout = tree_sel.layouts["q_mxfp4"]
    s_layout = tree_sel.layouts["q_scales"]
    q_packed = torch.empty_strided(
        q_layout[0], q_layout[1], dtype=q_layout[2], device=device
    )
    q_scales = torch.empty_strided(
        s_layout[0], s_layout[1], dtype=s_layout[2], device=device
    )
    from hyperflare_recipes.components.mxfp4_indexer import _quantize as _index_quantize

    _index_quantize(q_bf16, q_packed, q_scales, tree_sel.plan.handle)

    # Pre-run committed primary selection (depends only on committed [0, committed_len)).
    committed_sel = tree_sel(
        q_bf16,
        w_bf16,
        meta.token_page_table,
        tree_plan.committed_lengths,
        tree_plan.active_width,
        quantized=(q_packed, q_scales),
    )

    # Exact MXFP4 dequantized scorer matching b12x's hardware m16n8k64 + 4-lane BF16 reduction.
    _e2m1_lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=device,
        dtype=torch.float32,
    )

    def _exact_mxfp4_ordered_scores(
        tok: int, cache_buf: torch.Tensor, total_keys: int, w_row: torch.Tensor
    ) -> list[int]:
        qp_t = q_packed[tok]
        qs_t = q_scales[tok]
        q_lo = _e2m1_lut[(qp_t & 15).long()]
        q_hi = _e2m1_lut[((qp_t >> 4) & 15).long()]
        q_sf = torch.where(
            qs_t == 0,
            torch.full_like(qs_t, 2.0**-127, dtype=torch.float32),
            (qs_t.to(torch.int32) << 23).view(torch.float32),
        )
        q_f = (
            torch.stack((q_lo, q_hi), dim=-1).reshape(32, 4, 32) * q_sf.unsqueeze(-1)
        ).reshape(32, 128)
        n_pg = (total_keys + page_size - 1) // page_size
        k_data = cache_buf[:n_pg, : page_size * 64].reshape(n_pg * page_size, 64)[
            :total_keys
        ]
        k_sc = cache_buf[:n_pg, page_size * 64 :].reshape(n_pg * page_size, 4)[
            :total_keys
        ]
        k_lo = _e2m1_lut[(k_data & 15).long()]
        k_hi = _e2m1_lut[((k_data >> 4) & 15).long()]
        k_sf = torch.where(
            k_sc == 0,
            torch.full_like(k_sc, 2.0**-127, dtype=torch.float32),
            (k_sc.to(torch.int32) << 23).view(torch.float32),
        )
        k_f = (
            torch.stack((k_lo, k_hi), dim=-1).reshape(total_keys, 4, 32)
            * k_sf.unsqueeze(-1)
        ).reshape(total_keys, 128)
        # Sum 4 groups via (g0+g1)+(g2+g3), matching m16n8k64 2-step MMA accumulation.
        q_g = q_f.view(32, 2, 64)
        k_g = k_f.view(total_keys, 2, 64)
        d01 = torch.matmul(q_g[:, 0, :], k_g[:, 0, :].t())
        d23 = torch.matmul(q_g[:, 1, :], k_g[:, 1, :].t())
        d = d01 + d23
        prod = (
            (torch.relu(d).bfloat16() * w_row[:, None])
            .float()
            .view(4, 4, 2, total_keys)
        )
        tot_r = torch.zeros((4, total_keys), device=device, dtype=torch.float32)
        for ht in range(4):
            tot_r = (tot_r + prod[ht, :, 0, :]) + prod[ht, :, 1, :]
        tot = ((tot_r[0] + tot_r[1]) + (tot_r[2] + tot_r[3])).bfloat16()
        bits = tot.view(torch.uint16).to(torch.int32)
        neg = (bits & 0x8000) != 0
        ord_u16 = torch.where(neg, (bits ^ 0xFFFF) & 0xFFFF, bits ^ 0x8000)
        return ord_u16.cpu().tolist()

    # Helper to verify one scenario of staged keys against stock b12x per-branch causal execution.
    def verify_scenario(
        staged_keys: torch.Tensor,
        scenario_name: str,
        check_anc_presence: str | None = None,
    ):
        tree_sel.write_keys(staged_keys, tree_plan.physical_slots)
        merged = _merge_tree_ancestors_into_selected(
            committed_sel,
            meta,
            tree_parents=tree_parents,
            tree_plan=tree_plan,
            q_mxfp4=q_packed,
            q_scales=q_scales,
            index_weights=w_bf16,
            index_k_cache=tree_cache,
        )

        # Verify every token in the tree against stock b12x running on its independent causal branch.
        anc_l_cpu = tree_plan.anc_logical_slots.cpu().tolist()
        anc_p_cpu = tree_plan.anc_physical_slots.cpu().tolist()
        anc_c_cpu = tree_plan.anc_counts.cpu().tolist()
        phys_to_tok = {
            int(tree_plan.physical_slots[u].item()): u
            for u in range(tree_w)
            if int(tree_plan.physical_slots[u].item()) >= 0
        }

        for tok in range(tree_w):
            acnt = anc_c_cpu[tok]
            # Build contiguous causal history [0, committed_len + acnt) in ref_cache.
            if acnt > 0:
                branch_keys = torch.stack(
                    [staged_keys[phys_to_tok[anc_p_cpu[tok][k]]] for k in range(acnt)],
                    dim=0,
                )
                ref_slots = torch.arange(
                    committed_len,
                    committed_len + acnt,
                    dtype=torch.int64,
                    device=device,
                )
                ref_sel.write_keys(branch_keys, ref_slots)

            ref_len = torch.tensor(
                [committed_len + acnt], dtype=torch.int32, device=device
            )
            ref_act = torch.tensor(
                [committed_len + acnt], dtype=torch.int32, device=device
            )
            expected_sel = (
                ref_sel(
                    q_bf16[tok : tok + 1],
                    w_bf16[tok : tok + 1],
                    pt_req,
                    ref_len,
                    ref_act,
                )[0]
                .cpu()
                .tolist()
            )

            # Map merged logical slots: staged anc_l_cpu[tok][k] -> canonical committed_len + k.
            anc_map = {anc_l_cpu[tok][k]: committed_len + k for k in range(acnt)}
            got_sel = [anc_map.get(v, v) for v in merged[tok].cpu().tolist()]

            # 1. Output must be strictly sorted ascending chronological order (valid entries first, -1 tail).
            got_valid = [v for v in got_sel if v >= 0]
            exp_valid = [v for v in expected_sel if v >= 0]
            assert got_valid == sorted(set(got_valid)), (
                f"[{scenario_name}] non-monotonic/duplicate slots: {got_valid[:16]}"
            )
            assert len(got_valid) == len(exp_valid), (
                f"[{scenario_name}] count mismatch {len(got_valid)} vs {len(exp_valid)}"
            )

            # 2. Exact score-multiset & strict-cutoff equivalence vs stock b12x!
            #    b12x's parallel warp-atomic emit breaks equal-BF16-score ties at the 512th cutoff in
            #    launch order, while _merge_tree_ancestors_into_selected_kernel breaks ties deterministically
            #    by smaller chronological position. Both MUST agree identically on:
            #    (a) the exact sorted multiset of 512 16-bit BF16 scores (0-ULP cutoff agreement!),
            #    (b) 100% of all keys strictly above cutoff, and
            #    (c) 0% of all keys strictly below cutoff.
            if got_sel != expected_sel:
                all_ord = _exact_mxfp4_ordered_scores(
                    tok, ref_cache, committed_len + acnt, w_bf16[tok]
                )
                got_scores = sorted(all_ord[v] for v in got_valid)
                exp_scores = sorted(all_ord[v] for v in exp_valid)
                assert got_scores == exp_scores, (
                    f"[{scenario_name}] ratio={ratio} scratch={scratch_mode} committed={committed_len} tok={tok} acnt={acnt}:\n"
                    f"  score multiset mismatch! only_in_got={set(got_valid) - set(exp_valid)} "
                    f"scores={[hex(all_ord[v]) for v in set(got_valid) - set(exp_valid)]}, "
                    f"only_in_exp={set(exp_valid) - set(got_valid)} "
                    f"scores={[hex(all_ord[v]) for v in set(exp_valid) - set(got_valid)]}"
                )
                cutoff = exp_scores[0]
                for v in set(got_valid) ^ set(exp_valid):
                    assert all_ord[v] == cutoff, (
                        f"[{scenario_name}] non-tie key {v} differed! score={hex(all_ord[v])} != cutoff={hex(cutoff)}"
                    )
                if scenario_name == "exact_cutoff_tie":
                    # Deterministic smaller-position tie-breaking keeps [0..511] over staged ancestors!
                    assert got_valid == list(range(512)), (
                        f"Expected [0..511] on tie, got {got_valid[:10]}..{got_valid[-5:]}"
                    )
            if check_anc_presence == "excluded" and acnt > 0 and committed_len >= 512:
                for k in range(acnt):
                    assert (committed_len + k) not in got_sel, (
                        f"Low-scoring ancestor {committed_len + k} was wrongly included at tok={tok}!"
                    )
            elif check_anc_presence == "included" and acnt > 0:
                for k in range(acnt):
                    assert (committed_len + k) in got_sel, (
                        f"High-scoring ancestor {committed_len + k} was wrongly excluded at tok={tok}!"
                    )

    # (a) Natural random staged keys.
    staged_rand = torch.randn(
        (tree_w, 128), generator=gen, device=device, dtype=torch.bfloat16
    )
    verify_scenario(staged_rand, "natural_random")

    # (b) Deliberately LOW-scoring staged ancestors (zero keys => score == 0.0, strictly below positive scores).
    # Make weights positive so committed random keys score > 0 and zero staged keys score == 0.0.
    w_pos = w_bf16.abs().clamp_min(1e-3).to(torch.bfloat16)
    committed_sel_pos = tree_sel(
        q_bf16,
        w_pos,
        meta.token_page_table,
        tree_plan.committed_lengths,
        tree_plan.active_width,
        quantized=(q_packed, q_scales),
    )
    committed_sel_saved, w_bf16_saved = committed_sel, w_bf16
    committed_sel, w_bf16 = committed_sel_pos, w_pos
    staged_low = torch.zeros((tree_w, 128), device=device, dtype=torch.bfloat16)
    verify_scenario(staged_low, "low_scoring_ancestors", check_anc_presence="excluded")

    # (c) Deliberately HIGH-scoring staged ancestors (large positive alignment with mean query across heads).
    staged_high = (q_bf16.float().mean(dim=1) * 50.0).to(torch.bfloat16)
    verify_scenario(
        staged_high, "high_scoring_ancestors", check_anc_presence="included"
    )
    committed_sel, w_bf16 = committed_sel_saved, w_bf16_saved

    # (d) Exact score tie at the 512th cutoff: test with constant identical keys across all committed + ancestors
    # (only at committed_len == 512 so setup is fast).
    if committed_len == 512 and scratch_mode == "inplace":
        tie_k = torch.ones((committed_len, 128), device=device, dtype=torch.bfloat16)
        tie_slots = torch.arange(committed_len, dtype=torch.int64, device=device)
        tree_sel.write_keys(tie_k, tie_slots)
        ref_sel.write_keys(tie_k, tie_slots)
        tie_committed_sel = tree_sel(
            q_bf16,
            w_pos,
            meta.token_page_table,
            tree_plan.committed_lengths,
            tree_plan.active_width,
            quantized=(q_packed, q_scales),
        )
        committed_sel, w_bf16 = tie_committed_sel, w_pos
        staged_tie = torch.ones((tree_w, 128), device=device, dtype=torch.bfloat16)
        verify_scenario(staged_tie, "exact_cutoff_tie", check_anc_presence="excluded")

    # (e) CUDA-graph capture & replay at 32K.
    if committed_len == 32768 and ratio == 2 and scratch_mode == "inplace":
        tree_sel.write_keys(staged_rand, tree_plan.physical_slots)
        eager_out = _merge_tree_ancestors_into_selected(
            committed_sel_saved,
            meta,
            tree_parents=tree_parents,
            tree_plan=tree_plan,
            q_mxfp4=q_packed,
            q_scales=q_scales,
            index_weights=w_bf16_saved,
            index_k_cache=tree_cache,
        ).clone()
        graph = torch.cuda.CUDAGraph()
        out_slot = {}
        with torch.cuda.graph(graph):
            plan_g = _build_tree_global_kv_geometry(
                meta,
                ratio=ratio,
                tree_parents=tree_parents,
                scratch_page_id=scratch_page_id,
            )
            out_slot["sel"] = _merge_tree_ancestors_into_selected(
                committed_sel_saved,
                meta,
                tree_parents=tree_parents,
                tree_plan=plan_g,
                q_mxfp4=q_packed,
                q_scales=q_scales,
                index_weights=w_bf16_saved,
                index_k_cache=tree_cache,
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_slot["sel"], eager_out)


# ---------------------------------------------------------------------------
# 2. Zero-Recompute commit_tree_path 0-ULP Multi-Step Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("scratch_mode", ["inplace", "scratch_page"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_zero_recompute_commit_tree_path_0ulp_multistep_cuda(
    ratio: int, scratch_mode: str, batch_size: int
):
    """Verify zero-recompute commit_tree_path matches sequential causal global-KV writes bit-for-bit."""
    device = torch.device("cuda:0")
    layer = 2 if ratio == 2 else 20
    cfg = _minimal_config(21)
    rotary = Rotary(cfg, device)
    weights = _synthetic_global_kv_weights(
        ratio, device, seed=200 + ratio * 10 + batch_size
    )

    tree_w = 8
    total_tokens = batch_size * tree_w
    max_pages_per_req = 4
    total_pages = batch_size * max_pages_per_req + 2
    slots = batch_size + 2

    pool_tree = ContinuationPool.allocate(
        cfg, slots=slots, pages=total_pages, device=device
    )
    pool_ref = ContinuationPool.allocate(
        cfg, slots=slots, pages=total_pages, device=device
    )
    for p in (pool_tree, pool_ref):
        p.backing.zero_()
        if ratio == 2:
            p.region(f"layer{layer}.pending_position").fill_(-1)

    arena = ScratchArena(device, overlap=False)
    pt_ex = (
        torch.arange(batch_size * max_pages_per_req, dtype=torch.int32, device=device)
        .view(batch_size, max_pages_per_req)
        .contiguous()
    )
    if scratch_mode == "scratch_page":
        # Shared scratch physical page mapped into the last logical slot of every request.
        pt_ex = torch.cat(
            (
                pt_ex,
                torch.full(
                    (batch_size, 1), total_pages - 1, dtype=torch.int32, device=device
                ),
            ),
            dim=1,
        )
    max_blocks = int(pt_ex.shape[1])
    scratch_page_id = (max_blocks - 1) if scratch_mode == "scratch_page" else -1

    src_tree_ex = torch.zeros((total_tokens, 5120), dtype=torch.bfloat16, device=device)
    sc_tree = AttentionScratch.allocate(total_tokens, 1, device)
    meta_tree_ex = _build_metadata(
        token_ids=torch.zeros((total_tokens,), dtype=torch.int64, device=device),
        positions=torch.zeros((total_tokens,), dtype=torch.int64, device=device),
        starts=torch.zeros((batch_size,), dtype=torch.int64, device=device),
        lengths=torch.full((batch_size,), tree_w, dtype=torch.int32, device=device),
        state_rows=torch.arange(1, batch_size + 1, dtype=torch.int64, device=device),
        page_table=pt_ex,
        max_query_tokens=tree_w,
    )

    src_ref_ex = torch.zeros((1, 5120), dtype=torch.bfloat16, device=device)
    sc_ref = AttentionScratch.allocate(1, 1, device)
    meta_ref_ex = _build_metadata(
        token_ids=torch.zeros((1,), dtype=torch.int64, device=device),
        positions=torch.zeros((1,), dtype=torch.int64, device=device),
        starts=torch.zeros((1,), dtype=torch.int64, device=device),
        lengths=torch.ones((1,), dtype=torch.int32, device=device),
        state_rows=torch.ones((1,), dtype=torch.int64, device=device),
        page_table=pt_ex[:1],
        max_query_tokens=1,
    )

    page_size = PAGE_TOKENS // ratio
    with _make_session(device, "unit") as session:
        session.register_scratch(arena)
        idx_tree = AttentionIndices(
            meta_tree_ex,
            mode="verify",
            tokens=total_tokens,
            page_size=128 + tree_w,
            width=128,
            ratios=(ratio,),
        )
        gkv_tree = PreparedGlobalKV(
            layer,
            weights,
            src_tree_ex,
            sc_tree,
            meta_tree_ex,
            pool_tree,
            rotary,
            session=session,
            name="gkv_tree",
            indices=idx_tree,
            deferred=True,
            tree_verify=True,
        )
        sel_tree = PreparedMXFP4Indexer(
            sc_tree.index_query,
            sc_tree.index_weights,
            pool_tree.pages[f"layer{layer}.index_page"],
            meta_tree_ex.token_page_table,
            idx_tree.compressed(ratio).lengths,
            idx_tree.compressed(ratio).active_width,
            sc_tree.selected,
            page_size=page_size,
            session=session,
            name="sel_tree",
            workspace=arena,
            mode="prefill",
        ).functional(session=session)
        idx_tree.functional()

        idx_ref = AttentionIndices(
            meta_ref_ex,
            mode="decode",
            tokens=1,
            page_size=128,
            width=128,
            ratios=(ratio,),
        )
        gkv_ref = PreparedGlobalKV(
            layer,
            weights,
            src_ref_ex,
            sc_ref,
            meta_ref_ex,
            pool_ref,
            rotary,
            session=session,
            name="gkv_ref",
            indices=idx_ref,
            deferred=False,
            tree_verify=False,
        )
        sel_ref = PreparedMXFP4Indexer(
            sc_ref.index_query,
            sc_ref.index_weights,
            pool_ref.pages[f"layer{layer}.index_page"],
            meta_ref_ex.token_page_table,
            idx_ref.compressed(ratio).lengths,
            idx_ref.compressed(ratio).active_width,
            sc_ref.selected,
            page_size=page_size,
            session=session,
            name="sel_ref",
            workspace=arena,
            mode="decode",
        ).functional(session=session)
        idx_ref.functional()
        session.tune(show_progress=False)

    # Start positions crossing even, odd, and the 128-token page boundary (124..132).
    # For batch_size == 4, make lane 2 inactive (state_row == 0) to verify inactive-lane preservation!
    # Lane 1 starts at odd position 125, so pre-commit position 124 into both pools first to match valid ratio=2 state.
    cur_starts = [124, 124, 0, 126][:batch_size]
    srows_list = [1, 2, 0, 4][:batch_size]
    state_rows_t = torch.tensor(srows_list, dtype=torch.int64, device=device)

    # Pre-seed inactive row 0 with sentinel bytes to confirm commit never touches it.
    if ratio == 2:
        for p in (pool_tree, pool_ref):
            p.region(f"layer{layer}.pending_values")[0].fill_(7.25)
            p.region(f"layer{layer}.pending_gates")[0].fill_(-3.5)
            p.region(f"layer{layer}.pending_position")[0].fill_(999)
    # Advance lane 1 by one even token (pos 124) in BOTH pools so lane 1 starts round 0 at odd position 125 with valid carry!
    if batch_size > 1:
        gen_pre = torch.Generator(device=device).manual_seed(900 + ratio)
        x_pre = torch.randn(
            (1, 5120), generator=gen_pre, device=device, dtype=torch.bfloat16
        )
        meta_pre = _build_metadata(
            token_ids=torch.zeros((1,), dtype=torch.int64, device=device),
            positions=torch.tensor([124], dtype=torch.int64, device=device),
            starts=torch.tensor([124], dtype=torch.int64, device=device),
            lengths=torch.ones((1,), dtype=torch.int32, device=device),
            state_rows=torch.tensor([2], dtype=torch.int64, device=device),
            page_table=pt_ex[1:2],
            max_query_tokens=1,
        )
        geom_pre = idx_ref(meta_pre)
        gkv_ref(
            x_pre,
            sel_ref,
            meta_pre,
            geom_pre.compressed(ratio),
            angles=geom_pre.angles[(True, ratio)],
        )
        pool_tree.backing.copy_(pool_ref.backing)
        for k in pool_ref.pages:
            pool_tree.pages[k].copy_(pool_ref.pages[k])
        cur_starts[1] = 125

    # 5 consecutive multi-step tree rounds with varying topologies & accepted lengths (1..5).
    rounds = [
        # (parents, depths, accepted_paths_per_req, accepted_counts_per_req)
        (
            [-1, 0, 0, 1, 2, 3, 4, 5],
            [0, 1, 1, 2, 2, 3, 3, 4],
            [[0, 2, 4, 6, 0], [0, 1, 3, 5, 7], [0, 1, 0, 0, 0], [0, 2, 4, 0, 0]],
            [4, 5, 0, 3],
        ),
        (
            [-1, 0, 1, 0, 2, 3, 4, 5],
            [0, 1, 2, 1, 3, 2, 4, 3],
            [[0, 0, 0, 0, 0], [0, 3, 5, 7, 0], [0, 0, 0, 0, 0], [0, 1, 2, 4, 6]],
            [1, 4, 0, 5],
        ),
        (
            [-1, 0, 0, 0, 1, 2, 3, 4],
            [0, 1, 1, 1, 2, 2, 2, 3],
            [[0, 1, 4, 7, 0], [0, 2, 5, 0, 0], [0, 0, 0, 0, 0], [0, 3, 6, 0, 0]],
            [4, 3, 0, 3],
        ),
        (
            [-1, 0, 1, 2, 3, 4, 5, 6],
            [0, 1, 2, 3, 4, 5, 6, 7],
            [[0, 1, 0, 0, 0], [0, 1, 2, 3, 4], [0, 0, 0, 0, 0], [0, 1, 2, 0, 0]],
            [2, 5, 0, 3],
        ),
        (
            [-1, 0, 0, 1, 1, 2, 2, 5],
            [0, 1, 1, 2, 2, 2, 2, 3],
            [[0, 2, 5, 7, 0], [0, 1, 4, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            [4, 3, 0, 1],
        ),
    ]

    gen = torch.Generator(device=device).manual_seed(777 + ratio)
    for r_idx, (par_u, dep_u, paths_all, cnts_all) in enumerate(rounds):
        x = torch.randn(
            (total_tokens, 5120), generator=gen, device=device, dtype=torch.bfloat16
        )
        pos_list, par_list = [], []
        for b in range(batch_size):
            st = cur_starts[b]
            for u in range(tree_w):
                pos_list.append(st + dep_u[u] if srows_list[b] > 0 else -1)
                par_list.append(par_u[u])
        meta_t = _build_metadata(
            token_ids=torch.zeros((total_tokens,), dtype=torch.int64, device=device),
            positions=torch.tensor(pos_list, dtype=torch.int64, device=device),
            starts=torch.tensor(cur_starts, dtype=torch.int64, device=device),
            lengths=torch.full((batch_size,), tree_w, dtype=torch.int32, device=device),
            state_rows=state_rows_t,
            page_table=pt_ex,
            max_query_tokens=tree_w,
        )
        tp_t = torch.tensor(par_list, dtype=torch.int32, device=device)
        counts_t = torch.tensor(cnts_all[:batch_size], dtype=torch.int32, device=device)
        path_t = torch.tensor(paths_all[:batch_size], dtype=torch.int32, device=device)

        geom = idx_tree(meta_t, tree_parents=tp_t, scratch_page_id=scratch_page_id)
        rec = gkv_tree.stage_tree(x, sel_tree, meta_t, geom.tree_plan(ratio))

        # Capture commit_tree_path inside a CUDA graph on round 2 to verify graph safety.
        if r_idx == 2:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gkv_tree.commit_tree_path(counts_t, rec, sel_tree, meta_t, path_t)
            g.replay()
            torch.cuda.synchronize()
        else:
            gkv_tree.commit_tree_path(counts_t, rec, sel_tree, meta_t, path_t)

        # Replay exact accepted paths one token at a time on independent reference pool_ref.
        for b in range(batch_size):
            if srows_list[b] == 0:
                continue
            cnt = cnts_all[b]
            for step in range(cnt):
                node = paths_all[b][step]
                tok_idx = b * tree_w + node
                pos_step = cur_starts[b] + step
                meta_1 = _build_metadata(
                    token_ids=torch.zeros((1,), dtype=torch.int64, device=device),
                    positions=torch.tensor(
                        [pos_step], dtype=torch.int64, device=device
                    ),
                    starts=torch.tensor([pos_step], dtype=torch.int64, device=device),
                    lengths=torch.ones((1,), dtype=torch.int32, device=device),
                    state_rows=torch.tensor(
                        [srows_list[b]], dtype=torch.int64, device=device
                    ),
                    page_table=pt_ex[b : b + 1],
                    max_query_tokens=1,
                )
                geom_1 = idx_ref(meta_1)
                gkv_ref(
                    x[tok_idx : tok_idx + 1],
                    sel_ref,
                    meta_1,
                    geom_1.compressed(ratio),
                    angles=geom_1.angles[(True, ratio)],
                )
            cur_starts[b] += cnt

        # Assert 0-ULP bitwise equality across every committed slot of every active request!
        lat_tree = pool_tree.pages[f"layer{layer}.latent_page"]
        lat_ref = pool_ref.pages[f"layer{layer}.latent_page"]
        idx_p_tree = pool_tree.pages[f"layer{layer}.index_page"]
        idx_p_ref = pool_ref.pages[f"layer{layer}.index_page"]
        for b in range(batch_size):
            if srows_list[b] == 0:
                continue
            n_comm = cur_starts[b] // ratio
            # Check all committed slots from initial start (124 // ratio) through n_comm.
            init_start = [124, 125, 0, 126][b]
            for slot_l in range(init_start // ratio, n_comm):
                pg = int(pt_ex[b, slot_l // page_size].item())
                off = slot_l % page_size
                assert torch.equal(
                    lat_tree[pg, off * 288 : (off + 1) * 288],
                    lat_ref[pg, off * 288 : (off + 1) * 288],
                ), f"latent_page mismatch round={r_idx} b={b} slot={slot_l}"
                assert torch.equal(
                    idx_p_tree[pg, off * 64 : (off + 1) * 64],
                    idx_p_ref[pg, off * 64 : (off + 1) * 64],
                ), f"index_page data mismatch round={r_idx} b={b} slot={slot_l}"
                s_base = page_size * 64
                assert torch.equal(
                    idx_p_tree[pg, s_base + off * 4 : s_base + (off + 1) * 4],
                    idx_p_ref[pg, s_base + off * 4 : s_base + (off + 1) * 4],
                ), f"index_page scale mismatch round={r_idx} b={b} slot={slot_l}"

        if ratio == 2:
            pos_tree = pool_tree.region(f"layer{layer}.pending_position")
            pos_ref = pool_ref.region(f"layer{layer}.pending_position")
            assert torch.equal(pos_tree, pos_ref), (
                f"pending_position mismatch at round={r_idx}"
            )
            # Check inactive row 0 sentinel + every row whose pending_position >= 0 (live carry).
            for row_i in range(slots):
                if row_i == 0 or int(pos_ref[row_i].item()) >= 0:
                    for region in ("pending_values", "pending_gates"):
                        assert torch.equal(
                            pool_tree.region(f"layer{layer}.{region}")[row_i],
                            pool_ref.region(f"layer{layer}.{region}")[row_i],
                        ), f"{region}[row={row_i}] mismatch at round={r_idx}"


# ---------------------------------------------------------------------------
# 3. stage_tree Stream Overlap + ConcurrentAttentionAux + Inductor + CUDA Graph
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("layer_id", [2, 20])
@pytest.mark.parametrize("committed_len", [64, 600])
def test_stage_tree_stream_overlap_0ulp_and_cuda_graph(
    layer_id: int, committed_len: int
):
    """Verify overlapped side-stream stage_tree matches serial stage_tree bit-for-bit under compile & CUDA graph."""
    ckpt = _deepseek41_snapshot_path()
    device = torch.device("cuda:0")
    manifest = inspect_indexed_checkpoint(ckpt)
    shard = TensorParallelShard(rank=0, world_size=1)
    with DeepSeekWeightLoader(
        manifest, device, shard=shard, dspark=False, trellismx_source=None
    ) as loader:
        cfg = ModelConfig.load(manifest.metadata_path)
        layer_w = loader.load_layer(layer_id)
    rotary = Rotary(cfg, device)
    ratio = cfg.text["compress_ratios"][layer_id]
    page_size = PAGE_TOKENS // ratio

    tree_w = 8
    start_pos = committed_len * ratio + (1 if ratio == 2 else 0)
    committed_pages = (committed_len + page_size - 1) // page_size
    max_pages = committed_pages + 3

    pool_ser = ContinuationPool.allocate(cfg, slots=2, pages=max_pages, device=device)
    pool_ovl = ContinuationPool.allocate(cfg, slots=2, pages=max_pages, device=device)
    for p in (pool_ser, pool_ovl):
        p.backing.zero_()
        if ratio == 2:
            p.region(f"layer{layer_id}.pending_position").fill_(-1)

    arena_ser = ScratchArena(device, overlap=False)
    arena_ovl = ScratchArena(device, overlap=True)
    pt_ex = torch.arange(max_pages, dtype=torch.int32, device=device)[
        None, :
    ].contiguous()
    meta_ex = _build_metadata(
        token_ids=torch.zeros((tree_w,), dtype=torch.int64, device=device),
        positions=torch.arange(
            start_pos, start_pos + tree_w, dtype=torch.int64, device=device
        ),
        starts=torch.tensor([start_pos], dtype=torch.int64, device=device),
        lengths=torch.tensor([tree_w], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        page_table=pt_ex,
        max_query_tokens=tree_w,
    )

    with (
        RecordedPreparationSession(
            device=device,
            checkpoint=f"test-overlap-ser_l{layer_id}",
            workload_schema="tree-overlap",
            numerical_policy="checkpoint",
            compile_workers=2,
            autotune_effort="off",
        ) as sess_ser,
        RecordedPreparationSession(
            device=device,
            checkpoint=f"test-overlap-ovl_l{layer_id}",
            workload_schema="tree-overlap",
            numerical_policy="checkpoint",
            compile_workers=2,
            autotune_effort="off",
        ) as sess_ovl,
    ):

        def build_attn(session, pool, arena, tag):
            session.register_scratch(arena)
            sc = Scratch.allocate(tree_w, tree_w, 1, device)
            wm = AttentionIndices(
                meta_ex,
                mode="verify",
                tokens=tree_w,
                page_size=128 + tree_w,
                width=128,
                ratios=(ratio,),
            )
            attn = PreparedAttention(
                layer_id,
                layer_w.attention,
                sc.attention_hc.normalized,
                sc.attention,
                meta_ex,
                pool,
                rotary,
                mode="verify",
                world=1,
                session=session,
                name=f"{tag}.attn",
                workspace=arena,
                mla_compute_mode="bf16",
                window_metadata=wm,
                tree_verify=True,
            )
            wm.functional()
            session.tune(show_progress=False)
            return attn, wm

        attn_ser, wm_ser = build_attn(sess_ser, pool_ser, arena_ser, f"ser_l{layer_id}")
        attn_ovl, wm_ovl = build_attn(sess_ovl, pool_ovl, arena_ovl, f"ovl_l{layer_id}")
        assert not attn_ser.overlap_tree_stage
        assert attn_ovl.overlap_tree_stage, (
            f"Expected overlap_tree_stage=True for layer {layer_id}"
        )

        # Seed identical committed compressed history (>512 slots) and window history in both pools.
        gen = torch.Generator(device=device).manual_seed(3030 + layer_id)
        comm_keys = torch.randn(
            (committed_len, 128), generator=gen, device=device, dtype=torch.bfloat16
        )
        comm_lat = torch.randn(
            (committed_len, 512), generator=gen, device=device, dtype=torch.bfloat16
        )
        comm_slots = torch.arange(committed_len, dtype=torch.int64, device=device)
        for off in range(0, committed_len, tree_w):
            attn_ser.selectors[0].write_keys(
                comm_keys[off : off + tree_w], comm_slots[off : off + tree_w]
            )
            attn_ser.global_kv.writer(
                comm_lat[off : off + tree_w], comm_slots[off : off + tree_w]
            )
        pool_ovl.backing.copy_(pool_ser.backing)
        for k in pool_ser.pages:
            pool_ovl.pages[k].copy_(pool_ser.pages[k])

        # Seed realistic pending state for ratio=2 odd start.
        if ratio == 2:
            pv = torch.randn((512,), generator=gen, device=device, dtype=torch.float32)
            pg = torch.randn((512,), generator=gen, device=device, dtype=torch.float32)
            for p in (pool_ser, pool_ovl):
                p.region(f"layer{layer_id}.pending_values")[1].copy_(pv)
                p.region(f"layer{layer_id}.pending_gates")[1].copy_(pg)
                p.region(f"layer{layer_id}.pending_position")[1].fill_(start_pos - 1)

        x_buf = torch.randn(
            (tree_w, 5120), generator=gen, device=device, dtype=torch.bfloat16
        )
        par_buf = torch.tensor(
            [-1, 0, 0, 1, 2, 3, 4, 5], dtype=torch.int32, device=device
        )
        pos_buf = torch.tensor(
            [start_pos + d for d in (0, 1, 1, 2, 2, 3, 3, 4)],
            dtype=torch.int64,
            device=device,
        )
        starts_buf = torch.tensor([start_pos], dtype=torch.int64, device=device)
        meta_run = _build_metadata(
            token_ids=torch.arange(tree_w, dtype=torch.int64, device=device),
            positions=pos_buf,
            starts=starts_buf,
            lengths=torch.tensor([tree_w], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            page_table=pt_ex,
            max_query_tokens=tree_w,
        )
        sel_init = (
            torch.full((tree_w, 512), -1, dtype=torch.int32, device=device),
            None,
            None,
        )

        def forward_ovl():
            idx = wm_ovl(meta_run, tree_parents=par_buf)
            cap = []
            out, rec, sel = attn_ovl(
                x_buf, meta_run, sel_init, indices=idx, committed_selected_capture=cap
            )
            return out, sel[0], cap[0], rec[1].values, rec[1].stage_physical_slots

        compiled_ovl = compile_forward(forward_ovl)
        # Warm up and capture in CUDA graph (exercises Inductor memory planning + session auxiliary streams!).
        _ = compiled_ovl()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with sess_ovl.capture(), torch.cuda.graph(graph):
            g_out, g_sel, g_cap, g_vals, g_slots = compiled_ovl()

        # Replay across 3 different tree topologies and compare 0-ULP against serial execution.
        topologies = [
            ([-1, 0, 0, 1, 2, 3, 4, 5], [0, 1, 1, 2, 2, 3, 3, 4]),
            ([-1, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7]),
            ([-1, 0, 0, 0, 1, 2, 3, 4], [0, 1, 1, 1, 2, 2, 2, 3]),
        ]
        for topo_i, (par_l, dep_l) in enumerate(topologies):
            x_buf.copy_(
                torch.randn(
                    (tree_w, 5120), generator=gen, device=device, dtype=torch.bfloat16
                )
            )
            par_buf.copy_(torch.tensor(par_l, dtype=torch.int32, device=device))
            pos_buf.copy_(
                torch.tensor(
                    [start_pos + d for d in dep_l], dtype=torch.int64, device=device
                )
            )

            # Serial reference.
            idx_s = wm_ser(meta_run, tree_parents=par_buf)
            cap_s = []
            out_s, rec_s, sel_s = attn_ser(
                x_buf,
                meta_run,
                sel_init,
                indices=idx_s,
                committed_selected_capture=cap_s,
            )
            torch.cuda.synchronize()

            # Overlapped CUDA-graph replay.
            graph.replay()
            torch.cuda.synchronize()

            # Staged KV pages and staging slots must be 100% 0-ULP bit-identical!
            assert torch.equal(g_slots, rec_s[1].stage_physical_slots), (
                f"layer={layer_id} topo={topo_i}: stage slots mismatch"
            )
            assert torch.equal(
                pool_ovl.pages[f"layer{layer_id}.latent_page"],
                pool_ser.pages[f"layer{layer_id}.latent_page"],
            ), f"layer={layer_id} topo={topo_i}: latent_page mismatch"
            assert torch.equal(
                pool_ovl.pages[f"layer{layer_id}.index_page"],
                pool_ser.pages[f"layer{layer_id}.index_page"],
            ), f"layer={layer_id} topo={topo_i}: index_page mismatch"
            if committed_len + tree_w <= 512:
                # Non-saturated regime has zero cutoff ties: every output tensor is 100% 0-ULP bit-identical!
                assert torch.equal(g_cap, cap_s[0]), (
                    f"layer={layer_id} topo={topo_i}: committed_selected mismatch"
                )
                assert torch.equal(g_sel, sel_s[0]), (
                    f"layer={layer_id} topo={topo_i}: merged selected mismatch"
                )
                assert torch.equal(g_out, out_s), (
                    f"layer={layer_id} topo={topo_i}: attention output max_diff={(g_out - out_s).abs().max().item()}"
                )
            else:
                # Saturated regime: b12x's parallel top-512 emit can break exact 16-bit BF16 cutoff ties
                # across launches, so check ascending order and tie-only diffs; when selected matches
                # identically, assert 0-ULP bitwise equality on output.
                for t in range(tree_w):
                    got_l = g_sel[t].cpu().tolist()
                    exp_l = sel_s[0][t].cpu().tolist()
                    assert got_l == sorted(set(got_l)), (
                        f"layer={layer_id} topo={topo_i} tok={t}: non-monotonic selected"
                    )
                    sym_diff = len(set(got_l) ^ set(exp_l))
                    assert sym_diff <= 8, (
                        f"layer={layer_id} topo={topo_i} tok={t}: unexpected selected diff ({sym_diff} keys)"
                    )
                    assert int(g_cap[t].max().item()) < committed_len
                if torch.equal(g_sel, sel_s[0]):
                    assert torch.equal(g_out, out_s)
                else:
                    torch.testing.assert_close(
                        g_out.float(), out_s.float(), atol=5e-2, rtol=5e-2
                    )

            # Also verify toggling ONLY overlap_tree_stage on the same attention object.
            attn_ovl.overlap_tree_stage = False
            idx_no_ovl = wm_ovl(meta_run, tree_parents=par_buf)
            out_no_ovl, rec_no_ovl, sel_no_ovl = attn_ovl(
                x_buf, meta_run, sel_init, indices=idx_no_ovl
            )
            attn_ovl.overlap_tree_stage = True
            torch.cuda.synchronize()
            assert torch.equal(g_vals, rec_no_ovl[1].values)
            if torch.equal(g_sel, sel_no_ovl[0]):
                assert torch.equal(g_out, out_no_ovl)
            else:
                torch.testing.assert_close(
                    g_out.float(), out_no_ovl.float(), atol=5e-2, rtol=5e-2
                )


# ---------------------------------------------------------------------------
# 4. Shared mma_pads 0-ULP Parity across C=64 Non-Aligned Buckets
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("tokens", [96, 111, 157, 192, 222, 256])
def test_shared_mma_pads_0ulp_parity_c64_buckets(tokens: int):
    """Verify reusing one shared pre-zeroed mma_pads dict matches fresh-zero mma_pads=None at 0 ULP."""
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(4000 + tokens)
    num_layers = 4
    projs = [
        torch.randn((tokens, 1792), generator=gen, device=device, dtype=torch.bfloat16)
        for _ in range(num_layers)
    ]
    q_weights = [
        torch.ones((1280,), device=device, dtype=torch.bfloat16) * (0.9 + 0.05 * i)
        for i in range(num_layers)
    ]
    kv_weights = [
        torch.ones((512,), device=device, dtype=torch.bfloat16) * (1.1 - 0.05 * i)
        for i in range(num_layers)
    ]

    arena = ScratchArena(device, overlap=False)
    with _make_session(device, "unit") as session:
        session.register_scratch(arena)
        ops = []
        for i in range(num_layers):
            q_out = torch.empty((tokens, 1280), dtype=torch.bfloat16, device=device)
            kv_out = torch.empty((tokens, 512), dtype=torch.bfloat16, device=device)
            op = PreparedMLANormQuant(
                projs[i],
                (q_weights[i], kv_weights[i]),
                q_out,
                kv_out,
                eps=1e-20,
                session=session,
                name=f"nq.{i}",
            ).functional(session=session)
            ops.append(op)
        session.tune(show_progress=False)

    # Allocate ONE shared pre-zeroed mma_pads tuple matching PreparedDecoder's mechanism.
    layouts = {op.padded_mma_layout for op in ops if op.padded_mma_layout is not None}
    shared_mma_pads = tuple(
        torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in layouts
    )

    for i, op in enumerate(ops):
        q_ref, kv_ref, enc_ref = op(projs[i], mma_pads=None)
        q_got, kv_got, enc_got = op(projs[i], mma_pads=shared_mma_pads)
        assert torch.equal(q_got, q_ref), f"tokens={tokens} layer={i}: q_low mismatch"
        assert torch.equal(kv_got, kv_ref), f"tokens={tokens} layer={i}: kv mismatch"
        for b_idx, (a, b) in enumerate(zip(enc_got, enc_ref, strict=True)):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                f"tokens={tokens} layer={i} base={b_idx}: encoded base mismatch"
            )
    # Confirm shared pad tails remained zero after 4 consecutive layers.
    if tokens % 128 != 0:
        assert len(shared_mma_pads) == 1
        # Re-run layer 0 with the same shared buffer and confirm still 0-ULP identical.
        q_ref0, kv_ref0, enc_ref0 = ops[0](projs[0], mma_pads=None)
        q_got0, kv_got0, enc_got0 = ops[0](projs[0], mma_pads=shared_mma_pads)
        assert torch.equal(q_got0, q_ref0)
        assert torch.equal(kv_got0, kv_ref0)
        for a, b in zip(enc_got0, enc_ref0, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# ---------------------------------------------------------------------------
# 5. Decoder Tail (_aux_mean_cat overlap) & Early Tree Engram + Lookahead
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("num_aux", [1, 4, 8, 9])
@pytest.mark.parametrize("use_live_mask", [False, True])
def test_aux_mean_cat_fused_and_stream_overlap_0ulp(num_aux: int, use_live_mask: bool):
    """Verify fused _aux_mean_cat_kernel and side-stream overlap match _mean_four_streams_bf16 + cat bitwise."""
    device = torch.device("cuda:0")
    tokens, hidden = 16, 5120
    gen = torch.Generator(device=device).manual_seed(
        5000 + num_aux * 10 + int(use_live_mask)
    )
    # Mix contiguous and non-contiguous (sliced) residuals.
    aux_inputs = []
    for i in range(num_aux):
        t = torch.randn(
            (tokens, 4, hidden), generator=gen, device=device, dtype=torch.bfloat16
        )
        if i % 2 == 1:
            t = t.transpose(0, 1).contiguous().transpose(0, 1)
        aux_inputs.append(t)
    live_mask = (
        torch.tensor([i < 11 for i in range(tokens)], dtype=torch.bool, device=device)
        if use_live_mask
        else None
    )

    ref_parts = [_mean_four_streams_bf16(r) for r in aux_inputs]
    ref = ref_parts[0] if len(ref_parts) == 1 else torch.cat(ref_parts, dim=1)
    if live_mask is not None:
        ref = torch.where(live_mask[:, None], ref, 0)

    # Direct fused launch.
    out_direct = torch.empty(
        (tokens, num_aux * hidden), dtype=torch.bfloat16, device=device
    )
    _launch_aux_mean_cat_cuda(aux_inputs, out_direct, live_mask, wrap=False)
    assert torch.equal(out_direct.view(torch.int16), ref.view(torch.int16))

    # Overlapped side-stream execution under compile_forward + CUDA graph concurrently with matmul (LM head stand-in).
    arena = ScratchArena(device, overlap=True)
    aux_handle = arena.auxiliary_stream.cuda_stream
    w_head = torch.randn(
        (256, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )
    h_in = torch.randn(
        (tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16
    )

    def overlapped_tail():
        in_c = [t if t.stride(2) == 1 else t.contiguous() for t in aux_inputs]
        lm_c = None if live_mask is None else live_mask.contiguous()
        out = torch.empty(
            (tokens, num_aux * hidden), dtype=torch.bfloat16, device=device
        )
        _start_aux_mean_cat(in_c, out, lm_c, aux_handle)
        order_barrier(h_in, [out])
        logits = torch.matmul(h_in, w_head.t())
        _join_aux_mean_cat(logits, in_c, lm_c, out, aux_handle)
        return logits, out

    compiled = compile_forward(overlapped_tail)
    logits_eager, out_eager = compiled()
    torch.cuda.synchronize()
    assert torch.equal(out_eager.view(torch.int16), ref.view(torch.int16))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_logits, g_out = compiled()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(g_logits, logits_eager)


@torch.no_grad()
@pytest.mark.parametrize("mailbox_kind", ["mapped_host", "device"])
def test_early_tree_engram_publish_and_lookahead_cuda_graph(mailbox_kind: str):
    """Verify publish_tree_early & publish_tree_lookahead produce bit-exact mailboxes & work in CUDA graphs."""
    device = torch.device("cuda:0")
    batch, width = 2, 6
    tokens = batch * width
    geometry = engram.build_geometry(
        layer_ids=(1,), base_table_size=101, compressed_vocab_size=64
    )
    token_map = tuple(range(64))
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    inputs = EngramInputs.allocate(
        tokens, device, timings=ReadinessTimings.allocate(frame, 1)
    )

    def _alloc_mb(size: int):
        if mailbox_kind == "mapped_host":
            return MappedHostAllocation((size,), torch.int64, device)
        buf = torch.zeros((size,), dtype=torch.int64, device=device)
        return SimpleNamespace(device_view=buf, host_view=buf, close=lambda: None)

    mailbox_ref = _alloc_mb(tokens * 24 + 1)
    mailbox_early = _alloc_mb(tokens * 24 + 1)
    prefetch_mb = _alloc_mb(tokens * 24 + 2)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    stored_history = torch.tensor(
        [[0, 0, 0], [10, 11, 12], [20, 21, 22]], dtype=torch.int64, device=device
    )
    pool = SimpleNamespace(region=lambda name: stored_history)
    shard = TensorParallelShard(0, 1)

    token_ids = torch.tensor(
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.int64, device=device
    )
    tree_parents = torch.tensor(
        [-1, 0, 0, 1, 2, 3, -1, 0, 1, 0, 2, 3], dtype=torch.int32, device=device
    )
    starts = torch.tensor([5, 8], dtype=torch.int64, device=device)
    lengths = torch.tensor([width, width], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    pt = torch.zeros((batch, 2), dtype=torch.int32, device=device)
    meta = _build_metadata(
        token_ids=token_ids,
        positions=torch.arange(tokens, dtype=torch.int64, device=device),
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=pt,
        max_query_tokens=width,
    )

    tables_ref = Tables(
        geometry,
        token_map,
        {},
        {1: inputs},
        {1: mailbox_ref},
        sequence,
        shard,
        {1: None},
        None,
    )
    tables_early = Tables(
        geometry,
        token_map,
        {},
        {1: inputs},
        {1: mailbox_early},
        sequence,
        shard,
        {1: None},
        None,
        prefetch_mailboxes={1: prefetch_mb},
    )

    try:
        with _make_session(device, "unit") as session:
            req_ref = PreparedTableRequests(
                tables_ref, meta, pool, session=session, name="tr_ref", tree_verify=True
            )
            req_early = PreparedTableRequests(
                tables_early,
                meta,
                pool,
                session=session,
                name="tr_early",
                tree_verify=True,
            )
            session.tune(show_progress=False)

        # 1. Compare publish_tree_early against req_ref(meta, tree_parents=...).
        mailbox_ref.host_view.fill_(-9)
        mailbox_early.host_view.fill_(-9)
        prefetch_mb.host_view.fill_(-9)

        la_tokens = torch.tensor(
            [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
            dtype=torch.int64,
            device=device,
        )
        la_lengths = torch.tensor([4, 3], dtype=torch.int32, device=device)
        la_parents = torch.tensor(
            [-1, 0, 1, 2, -1, -1, -1, 0, 1, -1, -1, -1],
            dtype=torch.int32,
            device=device,
        )

        raw_ref = req_ref(meta, tree_parents=tree_parents)
        raw_early = req_early.publish_tree_early(
            token_ids=token_ids,
            tree_parents=tree_parents,
            starts=starts,
            state_rows=state_rows,
            lengths=lengths,
            lookahead_token_ids=la_tokens,
            lookahead_query_lengths=la_lengths,
            lookahead_tree_parents=la_parents,
        )
        torch.cuda.synchronize()
        assert torch.equal(raw_early, raw_ref)
        assert torch.equal(mailbox_early.host_view, mailbox_ref.host_view)
        # Advisory prefetch mailbox must have received live_rows = (4 + 3) * 24 = 168 and sequence = 1!
        assert int(prefetch_mb.host_view[-2].item()) == (4 + 3) * 24
        assert int(prefetch_mb.host_view[-1].item()) == 1

        # 2. Verify linear lookahead (without lookahead_tree_parents) also works cleanly.
        sequence.fill_(2)
        prefetch_mb.host_view.fill_(-9)
        req_early.publish_tree_lookahead(
            lookahead_token_ids=la_tokens,
            lookahead_query_lengths=la_lengths,
            starts=starts,
            state_rows=state_rows,
            raw_history=raw_early,
            active_lengths=lengths,
        )
        torch.cuda.synchronize()
        assert int(prefetch_mb.host_view[-2].item()) == (4 + 3) * 24
        assert int(prefetch_mb.host_view[-1].item()) == 2

        # 3. Capture publish_tree_early inside a CUDA graph and replay cleanly with updated sequence & tokens.
        def graph_body():
            return req_early.publish_tree_early(
                token_ids=token_ids,
                tree_parents=tree_parents,
                starts=starts,
                state_rows=state_rows,
                lengths=lengths,
                lookahead_token_ids=la_tokens,
                lookahead_query_lengths=la_lengths,
                lookahead_tree_parents=la_parents,
            )

        compiled = compile_forward(graph_body)
        _ = compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_raw = compiled()

        for gen_id in (3, 4):
            sequence.fill_(gen_id)
            token_ids.add_(1).remainder_(64)
            mailbox_ref.host_view.fill_(-9)
            mailbox_early.host_view.fill_(-9)
            prefetch_mb.host_view.fill_(-9)
            raw_r = req_ref(meta, tree_parents=tree_parents)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(g_raw, raw_r)
            assert torch.equal(mailbox_early.host_view, mailbox_ref.host_view)
            assert int(prefetch_mb.host_view[-1].item()) == gen_id
    finally:
        mailbox_ref.close()
        mailbox_early.close()
        prefetch_mb.close()


def test_tree_kv_commit_and_window_path_compiled_cuda():
    """torch.compile(fullgraph=True) parity for commit_tree_global_kv_layer, batched6, commit_tree_path, and _commit_window_path."""
    from types import SimpleNamespace

    from hyperflare_recipes.components import tree_kv_commit as tkv_mod
    from hyperflare_recipes.recipes.deepseek41 import attention as attn_mod

    device = torch.device("cuda:0")
    torch.manual_seed(911)
    batch, width, num_pages = 2, 4, 6
    total = batch * width
    page_bytes_r1 = 128 * 288
    page_bytes_r2 = 64 * 288

    qsl = torch.tensor([0, width, total], dtype=torch.int32, device=device)
    starts = torch.tensor([4, 7], dtype=torch.int64, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
    path = torch.tensor(
        [[0, 2, 3, -1], [0, 1, -1, -1]], dtype=torch.int32, device=device
    )
    page_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        query_start_loc=qsl,
        starts=starts,
        state_rows=state_rows,
        page_table=page_table,
    )

    # 1. commit_tree_global_kv_layer(ratio=1, indexer_cache=None) + PreparedGlobalKV.commit_tree_path(ratio=1, indexer=None).
    lat_base = torch.randint(
        0, 255, (num_pages, page_bytes_r1), dtype=torch.uint8, device=device
    )
    stage_slots = torch.tensor(
        [4 * 128 + i for i in range(total)], dtype=torch.int64, device=device
    )
    lat_eager = lat_base.clone()
    lat_comp = lat_base.clone()
    lat_attn = lat_base.clone()

    tkv_mod.commit_tree_global_kv_layer(
        lat_eager, stage_slots, counts, meta, path, ratio=1, indexer_cache=None
    )

    @torch.compile(fullgraph=True)
    def _compiled_r1_layer(lat, sl, cnt, pth):
        tkv_mod.commit_tree_global_kv_layer(
            lat, sl, cnt, meta, pth, ratio=1, indexer_cache=None
        )
        return lat

    _compiled_r1_layer(lat_comp, stage_slots, counts, path)

    gkv = object.__new__(attn_mod.PreparedGlobalKV)
    gkv.ratio = 1
    gkv.writer = SimpleNamespace(cache=lat_attn)
    gkv.compressor = SimpleNamespace()
    vals_r1 = torch.randn((total, 512), dtype=torch.bfloat16, device=device)
    rec_r1 = attn_mod._TreeStageRecord(
        values=vals_r1, gates=None, stage_physical_slots=stage_slots
    )

    @torch.compile(fullgraph=True)
    def _compiled_commit_tree_path(cnt, pth):
        gkv.commit_tree_path(cnt, rec_r1, None, meta, pth)
        return gkv.writer.cache

    _compiled_commit_tree_path(counts, path)
    torch.cuda.synchronize()
    assert torch.equal(lat_comp, lat_eager)
    assert torch.equal(lat_attn, lat_eager)

    # 2. commit_tree_global_kv_batched6 with indexer=None on every layer.
    def _make_b6_state():
        torch.manual_seed(912)
        r2_e, r1_e, all_mut = [], [], []
        for _ in range(3):
            lat = torch.randint(
                0, 255, (num_pages, page_bytes_r2), dtype=torch.uint8, device=device
            )
            dpv = torch.zeros((4, 512), dtype=torch.bfloat16, device=device)
            dpg = torch.zeros((4, 512), dtype=torch.bfloat16, device=device)
            dpp = torch.full((4,), -1, dtype=torch.int64, device=device)
            obj = SimpleNamespace(
                ratio=2,
                writer=SimpleNamespace(cache=lat),
                compressor=SimpleNamespace(
                    _resolve_pending_views=lambda dv=dpv, dg=dpg, dp=dpp: (dv, dg, dp)
                ),
            )
            rec = tkv_mod._TreeStageRecord(
                values=torch.randn((total, 512), dtype=torch.bfloat16, device=device),
                gates=torch.randn((total, 512), dtype=torch.bfloat16, device=device),
                stage_physical_slots=torch.tensor(
                    [4 * 64 + i for i in range(total)], dtype=torch.int64, device=device
                ),
            )
            r2_e.append((obj, rec, None))
            all_mut.extend((lat, dpv, dpg, dpp))
        for _ in range(3):
            lat = torch.randint(
                0, 255, (num_pages, page_bytes_r1), dtype=torch.uint8, device=device
            )
            obj = SimpleNamespace(ratio=1, writer=SimpleNamespace(cache=lat))
            rec = tkv_mod._TreeStageRecord(
                values=vals_r1, gates=None, stage_physical_slots=stage_slots
            )
            r1_e.append((obj, rec, None))
            all_mut.append(lat)
        return r2_e, r1_e, all_mut

    r2_e, r1_e, mut_e = _make_b6_state()
    r2_c, r1_c, mut_c = _make_b6_state()
    assert tkv_mod.commit_tree_global_kv_batched6(r2_e, r1_e, counts, meta, path)

    @torch.compile(fullgraph=True)
    def _compiled_b6(cnt, pth):
        ok = tkv_mod.commit_tree_global_kv_batched6(r2_c, r1_c, cnt, meta, pth)
        assert ok
        return mut_c[0]

    _compiled_b6(counts, path)
    torch.cuda.synchronize()
    for te, tc in zip(mut_e, mut_c, strict=True):
        assert torch.equal(tc, te)

    # 3. PreparedAttention.commit(_commit_window_path) compiled parity + NUM_ROWS OOB guard.
    attn_e = object.__new__(attn_mod.PreparedAttention)
    attn_e.window = torch.full((3, 128 * 528), 0x3C, dtype=torch.uint8, device=device)
    attn_e.mode = "verify"
    attn_e.global_kv = None
    attn_c = object.__new__(attn_mod.PreparedAttention)
    attn_c.window = attn_e.window.clone()
    attn_c.mode = "verify"
    attn_c.global_kv = None
    staged_w = torch.randint(
        0, 255, (batch, (128 + width) * 528), dtype=torch.uint8, device=device
    )
    # Row 0 has valid state_row=1 (< NUM_ROWS=3); row 1 has OOB state_row=9 (>= NUM_ROWS=3) and must be masked out.
    meta_oob = SimpleNamespace(
        state_rows=torch.tensor([1, 9], dtype=torch.int64, device=device),
        starts=starts,
    )
    attn_e.commit(counts, (staged_w, None), meta_oob, accepted_path=path)

    @torch.compile(fullgraph=True)
    def _compiled_win(cnt, stg, pth):
        attn_c.commit(cnt, (stg, None), meta_oob, accepted_path=pth)
        return attn_c.window

    _compiled_win(counts, staged_w, path)
    torch.cuda.synchronize()
    assert torch.equal(attn_c.window, attn_e.window)
    assert (attn_c.window[0] == 0x3C).all()
    assert (attn_c.window[2] == 0x3C).all()
    assert not (attn_c.window[1] == 0x3C).all()
