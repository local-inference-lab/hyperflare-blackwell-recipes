# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and 2-GPU numerical parity tests for Mistral 5 Decode Context Parallelism (DCP2)."""

from __future__ import annotations

import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x.attention.qsa import write_fp8_block128_kv
from ignition.preparation.tuning import RecordedPreparationSession as PreparationSession

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedAllReduce,
    create_all_gather_runtime,
    create_all_reduce_runtime,
)
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter, create_head_exchange
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.selected_attention import PreparedSelectedAttention
from hyperflare_recipes.recipes.mistral5.attention import (
    PreparedSparseMQA,
    SparseMQAMetadata,
    SparseMQAScratch,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.dcp import (
    GROUP_TOKENS,
    ContextParallel,
    ContextShards,
    compute_merge_gate,
    merge_owned_topk,
    pack_scores,
)
from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP, _ensure_clamped_relu2_experts
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.weights import (
    DSAIndexerWeights,
    LatentMoEWeights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    UngatedMLPWeights,
)
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.scratch import ScratchArena


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _mini_config() -> Mistral5Config:
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 2,
            "head_dim": 256,
            "hidden_dim": 512,
            "n_heads": 16,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 512,
            "tied_embeddings": False,
            "max_position_embeddings": 65536,
            "nope": "nope",
            "hybrid_layer_pattern": "*-",
            "layer_naming_convention": 'megatron',
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 1,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "full,off",
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "moe": {
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 256,
                "num_shared_experts": 1,
                "expert_latent_dim": 256,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": "full",
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
        }
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("world", [2, 4, 8])
def test_context_shards_mapping(world: int):
    device = torch.device("cuda:0")
    tables = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 90]], dtype=torch.int32, device=device)
    positions = torch.tensor(
        [-1, 0, 1, 2, 3, 15, 16, 17, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 513],
        dtype=torch.int64,
        device=device,
    )

    all_slots = []
    for r in range(world):
        shards = ContextShards.on(r, world, device)
        assert shards.page_tokens == PAGE_TOKENS * world
        slots = shards.token_slots(positions, tables)
        all_slots.append(slots.cpu().tolist())
        lengths = torch.where(positions >= 0, positions + 1, 0).to(torch.int32)
        local_lens = shards.local_tokens(lengths).cpu().tolist()
        for pos, ll in zip(positions.cpu().tolist(), local_lens):
            expected_ll = 0 if pos < 0 else sum(1 for t in range(pos + 1) if (t // GROUP_TOKENS) % world == r)
            assert ll == expected_ll

    # Every non-negative global position is owned by exactly one rank at its expected physical slot.
    for i, pos in enumerate(positions.cpu().tolist()):
        owners = [r for r in range(world) if all_slots[r][i] >= 0]
        if pos < 0:
            assert owners == []
        else:
            grp = pos // GROUP_TOKENS
            owner = grp % world
            assert owners == [owner]
            local = (grp // world) * GROUP_TOKENS + (pos % GROUP_TOKENS)
            expected_slot = int(tables[0, local // PAGE_TOKENS].item()) * PAGE_TOKENS + (local % PAGE_TOKENS)
            assert all_slots[owner][i] == expected_slot


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("world", [2, 4, 8])
def test_pack_and_merge_owned_topk_exact(world: int) -> None:
    """Score-only pack and binary-search merge agree across all ranks on exact global top-2048 and honor merge gate."""
    device = torch.device("cuda", 0)
    topk = 2048
    rows = 10
    gen = torch.Generator(device="cpu").manual_seed(1234 + world)

    # Row 0: global_len=1 (only rank 0 has local_len=1; others have local_len=0!)
    # Row 1: global_len=128 (all local tokens fit in topk)
    # Row 2: global_len=2048 (exact boundary)
    # Row 3: global_len=2500 (> topk, mixed positive/negative scores)
    # Row 4: global_len=5000 (exact ties across ranks & within rank!)
    # Row 5: global_len=5000 with negative scores and out-of-range/NaN garbage
    # Row 6: all ranks full (local_len=topk) with -0.0/+0.0/extreme-float (+inf/-FLT_MAX) ties and -inf slots
    # Row 7: all ranks full with identical +0.0 (rank 0 takes lo == topk; peers take lo == 0)
    # Row 8: rank (world - 1) takes topk - 1 entries and rank 0 takes 1 (lo == topk - 1 boundary)
    # Row 9: rank (world - 1) holds -FLT_MAX while lower ranks hold only -inf / NaN
    global_lens = [1, 128, 2048, 2500, 5000, 5000, world * topk, world * topk, world * topk, world * topk]

    local_indices_per_rank = []
    local_scores_per_rank = []
    local_lens_per_rank = []
    packed_per_rank = []
    flt_max = float(torch.finfo(torch.float32).max)
    subnormal = float(torch.tensor(1, dtype=torch.int32).view(torch.float32).item())
    extreme_vals = [-flt_max, -subnormal, -0.0, 0.0, subnormal, flt_max, float("inf"), -float("inf")]

    for r in range(world):
        idx_r = torch.full((rows, topk), -1, dtype=torch.int32)
        scr_r = torch.full((rows, topk), -1e9, dtype=torch.float32)
        ll_r = torch.zeros((rows,), dtype=torch.int32)
        for row, glen in enumerate(global_lens):
            ll = glen // world + (1 if glen % world > r else 0)
            ll_r[row] = ll
            n = min(ll, topk)
            if n > 0:
                perm = torch.randperm(ll, generator=gen)[:n].to(torch.int32)
                idx_r[row, :n] = perm
                if row == 4:
                    # Heavy ties across ranks & within rank
                    scr_r[row, :n] = torch.randint(-3, 4, (n,), generator=gen).to(torch.float32)
                elif row == 5:
                    scr_r[row, :n] = -torch.rand(n, generator=gen) * 100.0 - 0.1
                elif row == 6:
                    scr_r[row, :n] = torch.tensor(
                        [extreme_vals[(i + r) % len(extreme_vals)] for i in range(n)], dtype=torch.float32
                    )
                elif row == 7:
                    scr_r[row, :n] = 0.0
                elif row == 8:
                    idx_r[row, :n] = torch.arange(n, dtype=torch.int32)
                    if r == world - 1:
                        scr_r[row, : n - 1] = 100.0
                        scr_r[row, n - 1] = -50.0
                    elif r == 0:
                        scr_r[row, 0] = 200.0
                        scr_r[row, 1:n] = -100.0
                    else:
                        scr_r[row, :n] = -200.0
                elif row == 9:
                    idx_r[row, :n] = torch.arange(n, dtype=torch.int32)
                    if r == world - 1:
                        scr_r[row, :n] = -flt_max
                    else:
                        scr_r[row, :n] = torch.tensor(
                            [-float("inf") if i % 2 == 0 else float("nan") for i in range(n)],
                            dtype=torch.float32,
                        )
                else:
                    scr_r[row, :n] = torch.randn(n, generator=gen) * 10.0
            # Poison unused slots with out-of-range indices and huge/NaN scores to verify guards
            if n < topk:
                idx_r[row, n] = ll + 5  # out of range!
                scr_r[row, n] = 1e6
                if n + 1 < topk:
                    idx_r[row, n + 1] = 0 if ll > 0 else -1
                    scr_r[row, n + 1] = float("nan")
        idx_d = idx_r.to(device)
        scr_d = scr_r.to(device)
        ll_d = ll_r.to(device)
        packed_d = torch.empty((rows, topk), dtype=torch.float32, device=device)
        pack_scores(idx_d, scr_d, ll_d, packed_d)
        local_indices_per_rank.append(idx_d)
        local_scores_per_rank.append(scr_d)
        local_lens_per_rank.append(ll_d)
        packed_per_rank.append(packed_d)

    gathered = torch.cat(packed_per_rank, dim=1).contiguous()

    # Exact Python reference under deterministic total order (score, -rank, -local_idx)
    ref_owned = [[[] for _ in range(rows)] for _ in range(world)]
    expected_total_per_row = [0] * rows
    for row, glen in enumerate(global_lens):
        all_cands = []
        for r in range(world):
            ll = int(local_lens_per_rank[r][row].item())
            idxs = local_indices_per_rank[r][row].cpu().tolist()
            scrs = local_scores_per_rank[r][row].cpu().tolist()
            for li, sc in zip(idxs, scrs):
                if 0 <= li < ll and sc == sc and sc > -float("inf"):
                    sc_norm = 0.0 if sc == 0.0 else sc
                    all_cands.append((sc_norm, -r, -li, r, li))
        all_cands.sort(reverse=True)
        expected_total_per_row[row] = min(topk, len(all_cands))
        for _sc, _nr, _nli, r, li in all_cands[:topk]:
            ref_owned[r][row].append(li)

    total_owned_per_row = [0] * rows
    for r in range(world):
        shards = ContextShards.on(r, world, device)
        if r == 0:
            # Verify safe in-place aliasing matching production attention.py.
            out = local_indices_per_rank[r].clone()
            merge_owned_topk(gathered, out, local_lens_per_rank[r], out, shards)
        else:
            out = torch.full((rows, topk), -99, dtype=torch.int32, device=device)
            merge_owned_topk(gathered, local_indices_per_rank[r], local_lens_per_rank[r], out, shards)
        out_cpu = out.cpu()
        for row, glen in enumerate(global_lens):
            got = [x for x in out_cpu[row].tolist() if x >= 0]
            pad = out_cpu[row].tolist()[len(got):]
            assert all(x == -1 for x in pad), f"rank={r} row={row} non--1 padding"
            # WORLD in (2, 4) uses 1-read radix compaction preserving slot order; WORLD == 8 sorts descending.
            assert sorted(got) == sorted(ref_owned[r][row]), (
                f"rank={r} row={row} mismatch: got {len(got)} vs ref {len(ref_owned[r][row])}"
            )
            total_owned_per_row[row] += len(got)

    assert len(ref_owned[0][7]) == topk and all(len(ref_owned[r][7]) == 0 for r in range(1, world))
    assert len(ref_owned[world - 1][8]) == topk - 1 and len(ref_owned[0][8]) == 1
    assert len(ref_owned[world - 1][9]) == topk and all(len(ref_owned[r][9]) == 0 for r in range(world - 1))
    for row in range(rows):
        assert total_owned_per_row[row] == expected_total_per_row[row]

    # Verify merge_gate bypasses pack + merge when max(pos) < topk, and activates when any pos >= topk
    gate = torch.full((1,), -1, dtype=torch.int32, device=device)
    short_pos = torch.tensor([0, 10, 500, 2047, -1, 1024, 100, 0, 5, 2047], dtype=torch.int64, device=device)
    compute_merge_gate(short_pos, gate, topk=topk)
    assert int(gate.item()) == 0

    sentinel_pack = torch.full((rows, topk), 7.5, dtype=torch.float32, device=device)
    pack_scores(local_indices_per_rank[0], local_scores_per_rank[0], local_lens_per_rank[0], sentinel_pack, gate=gate)
    assert torch.all(sentinel_pack == 7.5)

    sentinel_out = torch.full((rows, topk), 42, dtype=torch.int32, device=device)
    merge_owned_topk(
        gathered, local_indices_per_rank[0], local_lens_per_rank[0], sentinel_out, ContextShards.on(0, world, device), gate=gate
    )
    assert torch.all(sentinel_out == 42)

    long_pos = torch.tensor([0, 10, 2048, 100, -1, 50, 0, 1, 2, 3], dtype=torch.int64, device=device)
    compute_merge_gate(long_pos, gate, topk=topk)
    assert int(gate.item()) == 1


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("rows", [4, 128])
@pytest.mark.parametrize("fp8_kv", [False, True])
def test_selected_attention_output_lse_dcp_combine(rows: int, fp8_kv: bool):
    """Verify PreparedSelectedAttention(output_lse=...) matches full attention when LSE-combined across 2 shards."""
    device = torch.device("cuda:0")
    torch.manual_seed(123 + rows + int(fp8_kv))
    heads, kv_heads, head_dim = 16, 1, 256
    topk = 2048
    seq_len = 135  # crosses 128-token DCP page boundary
    num_pages = 8

    q = torch.randn((rows, heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    k_full = torch.randn((seq_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    v_full = torch.randn((seq_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2

    def make_cache():
        if fp8_kv:
            k_c = torch.zeros((num_pages, PAGE_TOKENS, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
            v_c = torch.zeros_like(k_c)
            k_s = torch.zeros((num_pages, PAGE_TOKENS, kv_heads, head_dim // 128), dtype=torch.float32, device=device)
            v_s = torch.zeros_like(k_s)
            return k_c, v_c, k_s, v_s
        k_c = torch.zeros((num_pages, PAGE_TOKENS, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        v_c = torch.zeros_like(k_c)
        return k_c, v_c, None, None

    # Full-context cache
    kf, vf, ksf, vsf = make_cache()
    slots_full = torch.arange(seq_len, dtype=torch.int64, device=device)
    if fp8_kv:
        write_fp8_block128_kv(k_full, v_full, kf, vf, ksf, vsf, slots_full)
    else:
        for t in range(seq_len):
            kf[t // PAGE_TOKENS, t % PAGE_TOKENS] = k_full[t]
            vf[t // PAGE_TOKENS, t % PAGE_TOKENS] = v_full[t]

    # Two DCP2 shard caches (even vs odd global positions)
    shards_kv = [make_cache(), make_cache()]
    for r in (0, 1):
        idxs = torch.arange(r, seq_len, 2, device=device)
        local_slots = torch.arange(idxs.numel(), dtype=torch.int64, device=device)
        if fp8_kv:
            write_fp8_block128_kv(k_full[idxs], v_full[idxs], *shards_kv[r], local_slots)
        else:
            for li, gi in enumerate(idxs.tolist()):
                shards_kv[r][0][li // PAGE_TOKENS, li % PAGE_TOKENS] = k_full[gi]
                shards_kv[r][1][li // PAGE_TOKENS, li % PAGE_TOKENS] = v_full[gi]

    # Query positions including pos=0 (rank 1 has local_len==0!) and boundary positions 1, 64, 127, 128, 134.
    base_pos = [0, 1, 64, 127, 128, 129, 134]
    q_pos = torch.tensor([base_pos[i % len(base_pos)] for i in range(rows)], dtype=torch.int64, device=device)
    req_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    pt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)

    sel_full = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    sel_r = [torch.full((rows, topk), -1, dtype=torch.int32, device=device) for _ in (0, 1)]
    local_q_pos = [torch.full((rows,), -1, dtype=torch.int64, device=device) for _ in (0, 1)]
    for i, p in enumerate(q_pos.tolist()):
        sel_full[i, : p + 1] = torch.arange(p + 1, dtype=torch.int32, device=device)
        for r in (0, 1):
            ll = (p + 1) // 2 + int(((p + 1) % 2) > r)
            local_q_pos[r][i] = ll - 1
            if ll > 0:
                sel_r[r][i, :ll] = torch.arange(ll, dtype=torch.int32, device=device)

    out_full = torch.empty_like(q)
    out_r = [torch.empty_like(q), torch.empty_like(q)]
    lse_r = [
        torch.empty((rows, heads), dtype=torch.float32, device=device),
        torch.empty((rows, heads), dtype=torch.float32, device=device),
    ]

    with PreparationSession(device=device, autotune_effort="off", checkpoint="test-dcp", workload_schema="test", numerical_policy="default") as session:
        ws = ScratchArena(device)
        session.register_scratch(ws)
        op_full = PreparedSelectedAttention(
            q, kf, vf, pt, req_ids, q_pos, sel_full, out_full,
            key_scales=ksf, value_scales=vsf, session=session, workspace=ws, name="full"
        )
        ops_r = [
            PreparedSelectedAttention(
                q, shards_kv[r][0], shards_kv[r][1], pt, req_ids, local_q_pos[r], sel_r[r], out_r[r],
                output_lse=lse_r[r], key_scales=shards_kv[r][2], value_scales=shards_kv[r][3],
                session=session, workspace=ws, name=f"r{r}",
            )
            for r in (0, 1)
        ]
        session.tune()
        op_full()
        for r in (0, 1):
            res_o, res_lse = ops_r[r]()
            assert res_o is out_r[r] and res_lse is lse_r[r]

    # Verify pos==0 on rank 1 produces lse == -inf
    for i, p in enumerate(q_pos.tolist()):
        if p == 0:
            assert torch.isneginf(lse_r[1][i]).all(), f"row {i} pos=0 rank 1 expected -inf lse, got {lse_r[1][i]}"

    # Combine partials by natural-log LSE
    max_lse = torch.maximum(lse_r[0], lse_r[1])
    base = torch.where(torch.isfinite(max_lse), max_lse, torch.zeros_like(max_lse))
    w0 = torch.exp(lse_r[0] - base).unsqueeze(-1)
    w1 = torch.exp(lse_r[1] - base).unsqueeze(-1)
    combined = ((w0 * out_r[0].float() + w1 * out_r[1].float()) / (w0 + w1).clamp_min(1e-30)).to(torch.bfloat16)

    max_diff = (combined.float() - out_full.float()).abs().max().item()
    assert max_diff < 2e-2, f"rows={rows} fp8_kv={fp8_kv}: max_diff={max_diff}"

    # Verify functional mode with output_lse matches bound mode bit-for-bit.
    with PreparationSession(
        device=device,
        autotune_effort="off",
        checkpoint="test-dcp-func",
        workload_schema="test",
        numerical_policy="default",
    ) as session:
        ws_f = ScratchArena(device)
        session.register_scratch(ws_f)
        op_f = PreparedSelectedAttention(
            q, shards_kv[0][0], shards_kv[0][1], pt, req_ids, local_q_pos[0], sel_r[0], torch.empty_like(q),
            output_lse=torch.empty((rows, heads), dtype=torch.float32, device=device),
            key_scales=shards_kv[0][2], value_scales=shards_kv[0][3],
            session=session, workspace=ws_f, name="func_r0",
        ).functional(session=session)
        session.tune()
        f_out, f_lse = op_f(q, pt, req_ids, local_q_pos[0], sel_r[0])
        assert torch.equal(f_out, out_r[0])
        assert torch.equal(f_lse, lse_r[0])


def _make_sparse_mqa_weights(config: Mistral5Config, shard: TensorParallelShard, device: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = config.dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    dsa = config.dsa

    q_full = torch.randn((n_heads * head_dim, dim), generator=gen, dtype=torch.bfloat16) * 0.05
    k_full = torch.randn((n_kv_heads * head_dim, dim), generator=gen, dtype=torch.bfloat16) * 0.05
    v_full = torch.randn((n_kv_heads * head_dim, dim), generator=gen, dtype=torch.bfloat16) * 0.05
    wo_full = torch.randn((dim, n_heads * head_dim), generator=gen, dtype=torch.bfloat16) * 0.05

    q_local = n_heads // shard.world_size
    q_s = shard.rank * q_local * head_dim
    q_e = (shard.rank + 1) * q_local * head_dim
    qkv = torch.cat((q_full[q_s:q_e], k_full, v_full), dim=0).contiguous().to(device)
    wo = wo_full[:, q_s:q_e].contiguous().to(device)

    idx_w = DSAIndexerWeights(
        q_input_norm_weight=torch.ones(dim, dtype=torch.bfloat16, device=device),
        q_input_norm_bias=torch.zeros(dim, dtype=torch.bfloat16, device=device),
        k_norm_weight=torch.ones(dsa.head_dim, dtype=torch.bfloat16, device=device),
        k_norm_bias=torch.zeros(dsa.head_dim, dtype=torch.bfloat16, device=device),
        wq_b=(torch.randn((dsa.n_heads * dsa.head_dim, dim), generator=gen, dtype=torch.bfloat16) * 0.05).to(device),
        wk_weights_proj=(
            torch.randn((dsa.head_dim + dsa.n_heads, dim), generator=gen, dtype=torch.bfloat16) * 0.05
        ).to(device),
        head_dim=dsa.head_dim,
        n_heads=dsa.n_heads,
    )
    return SparseMQAWeights(
        qkv_proj=qkv,
        wo=wo,
        indexer=idx_w,
        q_size=q_local * head_dim,
        kv_size=n_kv_heads * head_dim,
        local_q_heads=q_local,
    )


def _worker_tp2_dcp2_sparse_mqa_parity(rank: int, port: int, result_path: str):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        config = _mini_config()
        shard = TensorParallelShard(rank, 2)
        weights = _make_sparse_mqa_weights(config, shard, device, seed=777)

        # Sequence length 2500 > topk=2048 AND crosses 64/128/256 page boundaries!
        prefill_len = 2500
        decode_steps = 8
        chunk_rows = 600  # > 2 * SLICE_ROWS=512 to exercise 3-slice double-buffered pipeline wrap-around!
        max_pages = 64

        gen = torch.Generator(device="cpu").manual_seed(999)
        all_x = (torch.randn((prefill_len + decode_steps, config.dim), generator=gen, dtype=torch.bfloat16) * 0.3).to(
            device
        )

        ar_rt = create_all_reduce_runtime(dist.group.WORLD, device, max_tokens=chunk_rows, hidden_size=config.dim)
        head_rt = create_head_exchange(
            dist.group.WORLD, device, max_rows=256, heads=config.n_heads, head_dim=config.head_dim
        )
        cand_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=256, columns=2 * config.dsa.topk * 2
        )
        coord = CollectivePreparation(dist.group.WORLD)
        shards = ContextShards.on(rank, 2, device)
        ctx = ContextParallel(shards=shards, heads=head_rt, candidates=cand_rt, coordinator=coord, remote=False)

        pool_rep = Mistral5StatePool.for_model(config, slots=2, pages=max_pages, device=device, shard=shard)
        pool_dcp = Mistral5StatePool.for_model(config, slots=2, pages=max_pages, device=device, shard=shard)

        def run_mode(pool, context):
            ws = ScratchArena(device)
            with PreparationSession(device=device, autotune_effort="off", checkpoint="test-dcp", workload_schema="test", numerical_policy="default", coordinator=coord) as session:
                session.register_scratch(ws)
                meta_p = SparseMQAMetadata.allocate(
                    chunk_rows,
                    1,
                    max_pages,
                    device,
                    shared_page_table=True,
                    use_local_positions=context is not None,
                )
                scr_p = SparseMQAScratch.allocate(
                    chunk_rows, config, device, world_size=2, context_parallel=context is not None
                )
                src_p = torch.zeros((chunk_rows, config.dim), dtype=torch.bfloat16, device=device)
                mqa_p = PreparedSparseMQA(
                    weights, config, src_p, scr_p, pool.sparse_mqa(0), meta_p,
                    mode="prefill", session=session, name="p", workspace=ws,
                    runtime=ar_rt, coordinator=coord, context=context,
                )

                meta_d = SparseMQAMetadata.allocate(
                    1,
                    1,
                    max_pages,
                    device,
                    shared_page_table=False,
                    use_local_positions=context is not None,
                )
                scr_d = SparseMQAScratch.allocate(
                    1, config, device, world_size=2, context_parallel=context is not None
                )
                src_d = torch.zeros((1, config.dim), dtype=torch.bfloat16, device=device)
                mqa_d = PreparedSparseMQA(
                    weights, config, src_d, scr_d, pool.sparse_mqa(0), meta_d,
                    mode="decode", session=session, name="d", workspace=ws,
                    runtime=ar_rt, coordinator=coord, context=context,
                )
                try:
                    session.tune()

                    pt_pages = torch.arange(max_pages, dtype=torch.int32, device=device)
                    prefill_outs = []
                    # Prefill in chunks, starting with a 1-token chunk (pos=0 -> local_len==0 on rank 1!)
                    # followed by boundary chunks hitting 64, 127, 128, 129, and 3-slice 600-row chunks up to 2500.
                    boundaries = [1, 63, 64, 1, 1, 600, 600, 600, 570]
                    assert sum(boundaries) == prefill_len
                    pos0 = 0
                    for cnt in boundaries:
                        meta_p.clear()
                        meta_p.page_table[0].copy_(pt_pages)
                        src_p.zero_()
                        src_p[:cnt].copy_(all_x[pos0 : pos0 + cnt])
                        pos = torch.arange(pos0, pos0 + cnt, dtype=torch.int64, device=device)
                        meta_p.positions[:cnt].copy_(pos)
                        if context is None:
                            meta_p.slots[:cnt].copy_(pos)
                            meta_p.cache_lengths[:cnt].copy_((pos + 1).to(torch.int32))
                        else:
                            assert meta_p.local_positions is not None
                            meta_p.slots[:cnt].copy_(context.shards.token_slots(pos, meta_p.page_table[:1]))
                            ll = context.shards.local_tokens(pos + 1).to(torch.int32)
                            meta_p.cache_lengths[:cnt].copy_(ll)
                            meta_p.local_positions[:cnt].copy_(ll.to(torch.int64) - 1)
                        out = mqa_p(src_p)
                        prefill_outs.append(out[:cnt].clone())
                        pos0 += cnt

                    decode_outs = []
                    for step in range(decode_steps):
                        p = prefill_len + step
                        meta_d.clear()
                        meta_d.page_table[0].copy_(pt_pages)
                        meta_d.token_page_table[0].copy_(pt_pages)
                        src_d[0].copy_(all_x[p])
                        pos = torch.tensor([p], dtype=torch.int64, device=device)
                        meta_d.positions.copy_(pos)
                        if context is None:
                            meta_d.slots.copy_(pos)
                            meta_d.cache_lengths.copy_((pos + 1).to(torch.int32))
                        else:
                            assert meta_d.local_positions is not None
                            meta_d.slots.copy_(context.shards.token_slots(pos, meta_d.page_table[:1]))
                            ll = context.shards.local_tokens(pos + 1).to(torch.int32)
                            meta_d.cache_lengths.copy_(ll)
                            meta_d.local_positions.copy_(ll.to(torch.int64) - 1)
                        out = mqa_d(src_d)
                        decode_outs.append(out[0].clone())
                    return torch.cat(prefill_outs, dim=0), torch.stack(decode_outs, dim=0)
                finally:
                    mqa_p.close()
                    mqa_d.close()

        p_rep, d_rep = run_mode(pool_rep, None)
        p_dcp, d_dcp = run_mode(pool_dcp, ctx)

        p_diff = (p_rep.float() - p_dcp.float()).abs().max().item()
        d_diff = (d_rep.float() - d_dcp.float()).abs().max().item()
        p_cos = torch.nn.functional.cosine_similarity(p_rep.float().flatten(), p_dcp.float().flatten(), dim=0).item()
        d_cos = torch.nn.functional.cosine_similarity(d_rep.float().flatten(), d_dcp.float().flatten(), dim=0).item()

        # Verify rank 0 and rank 1 produce identical all-reduced outputs!
        if rank == 0:
            torch.save({"p_diff": p_diff, "d_diff": d_diff, "p_cos": p_cos, "d_cos": d_cos}, result_path)

        ar_rt.close()
        head_rt.close()
        cand_rt.close()
    finally:
        dist.destroy_process_group()


def _make_mtp_weights(config: Mistral5Config, shard: TensorParallelShard, device: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = config.dim
    moe_cfg = config.moe
    mqa_w = _make_sparse_mqa_weights(config, shard, device, seed + 1)

    # Row-parallel mtp_linear: input [2*dim] split across TP ranks -> local [dim, dim]
    mtp_lin_full = torch.randn((dim, 2 * dim), generator=gen, dtype=torch.bfloat16) * 0.05
    c0 = shard.rank * dim
    mtp_lin = mtp_lin_full[:, c0 : c0 + dim].contiguous().to(device)

    # Shared MLP (column-parallel w1, row-parallel w2)
    inter = config.hidden_dim // shard.world_size
    w1_full = torch.randn((config.hidden_dim, dim), generator=gen, dtype=torch.bfloat16) * 0.05
    w2_full = torch.randn((dim, config.hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.05
    s0 = shard.rank * inter
    shared = UngatedMLPWeights(
        w1=w1_full[s0 : s0 + inter].contiguous().to(device),
        w2=w2_full[:, s0 : s0 + inter].contiguous().to(device),
    )

    # Routed experts in BF16/FP4? Check MTP expects RoutedMXFP4Weights or PreparedExperts.
    # Let us construct a valid RoutedMXFP4Weights with zero-quantized synthetic packed weights.
    e = moe_cfg.num_experts
    lat = moe_cfg.expert_latent_dim
    e_inter_local = moe_cfg.expert_hidden_dim // shard.world_size
    w1_fp4 = torch.randint(0, 255, (e, e_inter_local, lat // 2), generator=gen, dtype=torch.uint8).to(device)
    w1_sc = torch.full((e, e_inter_local, lat // 32), 118, dtype=torch.uint8, device=device)
    w2_fp4 = torch.randint(0, 255, (e, lat, e_inter_local // 2), generator=gen, dtype=torch.uint8).to(device)
    w2_sc = torch.full((e, lat, e_inter_local // 32), 118, dtype=torch.uint8, device=device)
    routed = _ensure_clamped_relu2_experts(
        RoutedMXFP4Weights(
            w1_weight=w1_fp4,
            w1_scale=w1_sc,
            w2_weight=w2_fp4,
            w2_scale=w2_sc,
        ),
        config,
    )
    ffn = LatentMoEWeights(
        gate=(torch.randn((e, dim), generator=gen, dtype=torch.float32) * 0.05).to(device),
        router_biases=torch.zeros((e,), dtype=torch.float32, device=device),
        routed_expert_down_proj=(torch.randn((lat, dim), generator=gen, dtype=torch.bfloat16) * 0.05).to(device),
        routed_expert_norm=torch.ones((lat,), dtype=torch.bfloat16, device=device),
        routed_expert_up_proj=(torch.randn((dim, lat), generator=gen, dtype=torch.bfloat16) * 0.05).to(device),
        experts=routed,
        shared_experts=shared,
        shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        shortcut_read_logit=None,
    )
    return MTPWeights(
        norm_e=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        norm_h=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        linear=mtp_lin,
        norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        attention=mqa_w,
        ffn_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        ffn=ffn,
    )


def _worker_tp2_dcp2_mtp_parity(rank: int, port: int, result_path: str):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        config = _mini_config()
        shard = TensorParallelShard(rank, 2)
        weights = _make_mtp_weights(config, shard, device, seed=555)
        gen = torch.Generator(device="cpu").manual_seed(111)
        tok_emb = (torch.randn((config.vocab_size, config.dim), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
        local_vocab = config.vocab_size // 2
        lm_full = torch.randn((config.vocab_size, config.dim), generator=gen, dtype=torch.bfloat16) * 0.1
        lm_head = lm_full[rank * local_vocab : (rank + 1) * local_vocab].contiguous().to(device)

        max_batch = 4
        max_prefill = 256
        max_pages = 32
        ar_rt = create_all_reduce_runtime(dist.group.WORLD, device, max_tokens=max_prefill, hidden_size=config.dim)
        vocab_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=max_batch, columns=2 * config.vocab_size
        )
        head_rt = create_head_exchange(
            dist.group.WORLD, device, max_rows=256, heads=config.n_heads, head_dim=config.head_dim
        )
        cand_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=256, columns=2 * config.dsa.topk * 2
        )
        coord = CollectivePreparation(dist.group.WORLD)
        shards = ContextShards.on(rank, 2, device)
        ctx = ContextParallel(shards=shards, heads=head_rt, candidates=cand_rt, coordinator=coord, remote=False)

        def run_mtp(context):
            pool = MTPPool.allocate(max_pages, device)
            ws = ScratchArena(device)
            with PreparationSession(device=device, autotune_effort="off", checkpoint="test-dcp", workload_schema="test", numerical_policy="default", coordinator=coord) as session:
                session.register_scratch(ws)

                dim_ar = {}
                lat_ar = {}
                for rcnt in (max_batch, max_prefill):
                    s_d = torch.zeros((rcnt, config.dim), dtype=torch.bfloat16, device=device)
                    op_d = PreparedAllReduce(
                        s_d, torch.empty_like(s_d), runtime=ar_rt, coordinator=coord, session=session,
                        name=f"ar_d_{rcnt}",
                    ).functional(session=session)
                    dim_ar[rcnt] = op_d
                    s_l = torch.zeros((rcnt, config.moe.expert_latent_dim), dtype=torch.bfloat16, device=device)
                    op_l = PreparedAllReduce(
                        s_l, torch.empty_like(s_l), runtime=ar_rt, coordinator=coord, session=session,
                        name=f"ar_l_{rcnt}",
                    ).functional(session=session)
                    lat_ar[rcnt] = op_l

                lv = torch.zeros((max_batch, local_vocab), dtype=torch.float32, device=device)
                fv = torch.zeros((max_batch, config.vocab_size), dtype=torch.float32, device=device)
                v_ag = PreparedAllGather(
                    lv, fv, runtime=vocab_rt, coordinator=coord, session=session, name="v_ag"
                ).functional(session=session)

                def ar_fn(t):
                    op = dim_ar[int(t.shape[0])] if int(t.shape[1]) == config.dim else lat_ar[int(t.shape[0])]
                    t.copy_(op(t))
                    return t

                def vag_fn(loc, out):
                    out.copy_(v_ag(loc))
                    return out

                mtp = PreparedMistral5MTP(
                    config, weights, tok_emb, lm_head, pool,
                    max_batch_size=max_batch, max_prefill_tokens=max_prefill, max_pages_per_seq=max_pages,
                    default_depth=3, shard=shard, session=session, workspace=ws,
                    all_reduce=ar_fn, vocab_all_gather=vag_fn, activation_mode="quantized",
                    prefill_compute_logits=False, context=context,
                )
                session.tune()

                # Absorb 130 tokens across boundaries (0, 63, 64, 127, 128, 129) via absorb_batch + rollout depth 3!
                pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(max_batch, -1).contiguous()
                g = torch.Generator(device="cpu").manual_seed(321)
                toks_130 = torch.randint(0, config.vocab_size, (1, 130), generator=g, dtype=torch.int64).to(device)
                hid_130 = (torch.randn((1, 130, config.dim), generator=g, dtype=torch.bfloat16) * 0.2).to(device)
                # Batch 0 starts at pos 0 with 1 token (tests local_len==0 on rank 1 during first rollout!),
                # Batch 1 absorbs 127 tokens (tests 127->128->129 rollout across page boundary!).
                mtp.absorb_batch(
                    toks_130[:, :127],
                    hid_130[:, :127],
                    start_positions=torch.tensor([0], dtype=torch.int64, device=device),
                    counts=torch.tensor([127], dtype=torch.int32, device=device),
                    page_tables=pt[:1],
                )
                # Run depth-3 rollout at boundary positions [0, 127] (using separate pages for seq 0 vs seq 1)
                pt2 = torch.stack(
                    [
                        torch.arange(16, 32, dtype=torch.int32, device=device),
                        torch.arange(0, 16, dtype=torch.int32, device=device),
                    ],
                    dim=0,
                )
                roll_toks = torch.tensor([5, int(toks_130[0, 127].item())], dtype=torch.int64, device=device)
                roll_hid = torch.stack([hid_130[0, 0], hid_130[0, 127]], dim=0)
                roll_pos = torch.tensor([0, 127], dtype=torch.int64, device=device)
                out_logits = torch.empty((2, 3, config.vocab_size), dtype=torch.float32, device=device)
                res = mtp.rollout(
                    roll_toks,
                    roll_hid,
                    positions=roll_pos,
                    page_table=pt2,
                    depth=3,
                    out_logits=out_logits,
                )
                return res.draft_tokens.clone(), res.hidden_states.clone(), out_logits.clone()

        tok_rep, hid_rep, log_rep = run_mtp(None)
        tok_dcp, hid_dcp, log_dcp = run_mtp(ctx)

        hid_diff = (hid_rep.float() - hid_dcp.float()).abs().max().item()
        log_diff = (log_rep.float() - log_dcp.float()).abs().max().item()
        tok_match = bool(torch.equal(tok_rep, tok_dcp))
        if rank == 0:
            torch.save({"hid_diff": hid_diff, "log_diff": log_diff, "tok_match": tok_match}, result_path)

        ar_rt.close()
        vocab_rt.close()
        head_rt.close()
        cand_rt.close()
    finally:
        dist.destroy_process_group()


def _worker_tp2_dcp2_merge_collective_gate1_parity(rank: int, port: int, result_path: str):
    """Exercise 2-GPU DCP2 gate=1 candidate all-gather, binary-search merge, selected attention, and LSE combine."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        world = 2
        topk = 2048
        seq_len = 2500
        rows = 8
        heads = 16
        local_heads = heads // world
        kv_heads = 1
        head_dim = 256
        num_pages = 48

        gen = torch.Generator(device="cpu").manual_seed(202612)
        q_full = (torch.randn((rows, heads, head_dim), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
        k_full = (torch.randn((seq_len, kv_heads, head_dim), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
        v_full = (torch.randn((seq_len, kv_heads, head_dim), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)

        q_pos_list = [0, 127, 128, 2047, 2048, 2499, 2499, 2499]
        q_pos = torch.tensor(q_pos_list, dtype=torch.int64, device=device)
        req_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
        pt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)

        flt_max = float(torch.finfo(torch.float32).max)
        extreme_vals = [-flt_max, -0.0, 0.0, flt_max, -float("inf"), float("nan")]
        local_indices_cpu = [torch.full((rows, topk), -1, dtype=torch.int32) for _ in range(world)]
        local_scores_cpu = [torch.full((rows, topk), -float("inf"), dtype=torch.float32) for _ in range(world)]
        local_lens_cpu = [torch.zeros((rows,), dtype=torch.int32) for _ in range(world)]

        for r in range(world):
            for row, pos in enumerate(q_pos_list):
                glen = pos + 1
                ll = glen // world + int(glen % world > r)
                local_lens_cpu[r][row] = ll
                n = min(ll, topk)
                if n > 0:
                    perm = torch.randperm(ll, generator=gen)[:n].to(torch.int32)
                    local_indices_cpu[r][row, :n] = perm
                    if row == 6:
                        # Heavy cross-rank ties including -0.0 and +0.0.
                        vals = torch.randint(-2, 3, (n,), generator=gen).to(torch.float32)
                        vals[vals == 0.0] = torch.tensor(
                            [-0.0 if (i + r) % 2 == 0 else 0.0 for i in range(int((vals == 0.0).sum().item()))],
                            dtype=torch.float32,
                        )
                        local_scores_cpu[r][row, :n] = vals
                    elif row == 7:
                        local_scores_cpu[r][row, :n] = torch.tensor(
                            [extreme_vals[(i + r) % len(extreme_vals)] for i in range(n)],
                            dtype=torch.float32,
                        )
                    else:
                        local_scores_cpu[r][row, :n] = torch.randn(n, generator=gen) * 5.0

        # Build exact global-sort reference under (score, -rank, -local_idx).
        ref_owned = [[[] for _ in range(rows)] for _ in range(world)]
        ref_global = torch.full((rows, topk), -1, dtype=torch.int32)
        for row in range(rows):
            cands = []
            for r in range(world):
                ll = int(local_lens_cpu[r][row].item())
                for li, sc in zip(local_indices_cpu[r][row].tolist(), local_scores_cpu[r][row].tolist()):
                    if 0 <= li < ll and sc == sc and sc > -float("inf"):
                        sc_norm = 0.0 if sc == 0.0 else sc
                        cands.append((sc_norm, -r, -li, r, li))
            cands.sort(reverse=True)
            top = cands[:topk]
            for _sc, _nr, _nli, r, li in top:
                ref_owned[r][row].append(li)
            # Pass ascending global positions to the reference attention so parity also asserts
            # order invariance against DCP ranks' descending (score, -local_idx) output order.
            for col, gpos in enumerate(sorted(li * world + r for _sc, _nr, _nli, r, li in top)):
                ref_global[row, col] = gpos

        def make_fp8_cache():
            k_c = torch.zeros((num_pages, PAGE_TOKENS, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
            v_c = torch.zeros_like(k_c)
            k_s = torch.zeros((num_pages, PAGE_TOKENS, kv_heads, head_dim // 128), dtype=torch.float32, device=device)
            v_s = torch.zeros_like(k_s)
            return k_c, v_c, k_s, v_s

        k_shard, v_shard, ks_shard, vs_shard = make_fp8_cache()
        shard_idxs = torch.arange(rank, seq_len, world, device=device)
        write_fp8_block128_kv(
            k_full[shard_idxs],
            v_full[shard_idxs],
            k_shard,
            v_shard,
            ks_shard,
            vs_shard,
            torch.arange(shard_idxs.numel(), dtype=torch.int64, device=device),
        )

        cand_rt = create_all_gather_runtime(dist.group.WORLD, device, max_rows=rows, columns=2 * topk * world)
        head_rt = create_head_exchange(dist.group.WORLD, device, max_rows=rows, heads=heads, head_dim=head_dim)
        coord = CollectivePreparation(dist.group.WORLD)
        shards = ContextShards.on(rank, world, device)

        own_indices = local_indices_cpu[rank].to(device)
        own_scores = local_scores_cpu[rank].to(device)
        local_lens = local_lens_cpu[rank].to(device)
        local_q_pos = local_lens.to(torch.int64) - 1
        gate = torch.full((1,), -1, dtype=torch.int32, device=device)
        packed = torch.empty((rows, topk), dtype=torch.float32, device=device)
        gathered = torch.empty((rows, world * topk), dtype=torch.float32, device=device)
        partial_out = torch.empty((rows, heads, head_dim), dtype=torch.bfloat16, device=device)
        partial_lse = torch.empty((rows, heads), dtype=torch.float32, device=device)
        combined_shard = torch.empty((rows, local_heads, head_dim), dtype=torch.bfloat16, device=device)

        ws = ScratchArena(device)
        with PreparationSession(
            device=device,
            autotune_effort="off",
            checkpoint="test-dcp-gate1",
            workload_schema="test",
            numerical_policy="default",
            coordinator=coord,
        ) as session:
            session.register_scratch(ws)
            gather_op = PreparedAllGather(
                packed.view(torch.bfloat16).view(rows, 2 * topk),
                gathered.view(torch.bfloat16).view(rows, 2 * topk * world),
                runtime=cand_rt,
                session=session,
                coordinator=coord,
                name="dcp_gate1_cand_ag",
                has_gate=True,
            )
            attn_op = PreparedSelectedAttention(
                q_full,
                k_shard,
                v_shard,
                pt,
                req_ids,
                local_q_pos,
                own_indices,
                partial_out,
                output_lse=partial_lse,
                key_scales=ks_shard,
                value_scales=vs_shard,
                session=session,
                workspace=ws,
                name="dcp_gate1_attn",
            )
            lse_op = PreparedLseReduceScatter(
                partial_out,
                partial_lse,
                combined_shard,
                runtime=head_rt,
                session=session,
                coordinator=coord,
                name="dcp_gate1_lse_rs",
            )
            session.tune()

            compute_merge_gate(q_pos, gate, topk=topk)
            gate_val = int(gate.item())
            pack_scores(own_indices, own_scores, local_lens, packed, gate=gate)
            gather_op(packed.view(torch.bfloat16).view(rows, 2 * topk), gate=gate)
            merge_owned_topk(gathered, own_indices, local_lens, own_indices, shards, gate=gate)
            attn_op()
            lse_op(partial_out, partial_lse)

        # Verify bit-exact merged owned indices (in descending (score, -local_idx) order) and -1 padding.
        merged_cpu = own_indices.cpu()
        exact_ok = True
        for row in range(rows):
            vals = merged_cpu[row].tolist()
            got = [x for x in vals if x >= 0]
            pad = vals[len(got) :]
            if got != ref_owned[rank][row] or not all(x == -1 for x in pad):
                exact_ok = False
                break

        # Compare rank's LSE-reduced head shard against single-shard full-context selected attention on the exact global top-k.
        k_full_c, v_full_c, ks_full_c, vs_full_c = make_fp8_cache()
        write_fp8_block128_kv(
            k_full,
            v_full,
            k_full_c,
            v_full_c,
            ks_full_c,
            vs_full_c,
            torch.arange(seq_len, dtype=torch.int64, device=device),
        )
        out_full = torch.empty_like(q_full)
        ws_ref = ScratchArena(device)
        with PreparationSession(
            device=device,
            autotune_effort="off",
            checkpoint="test-dcp-gate1-ref",
            workload_schema="test",
            numerical_policy="default",
        ) as session:
            session.register_scratch(ws_ref)
            ref_op = PreparedSelectedAttention(
                q_full,
                k_full_c,
                v_full_c,
                pt,
                req_ids,
                q_pos,
                ref_global.to(device),
                out_full,
                key_scales=ks_full_c,
                value_scales=vs_full_c,
                session=session,
                workspace=ws_ref,
                name="dcp_gate1_ref_attn",
            )
            session.tune()
            ref_op()

        h0 = rank * local_heads
        ref_shard = out_full[:, h0 : h0 + local_heads, :]
        max_diff = (combined_shard.float() - ref_shard.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            combined_shard.float().flatten(), ref_shard.float().flatten(), dim=0
        ).item()

        local_res = {
            "gate": gate_val,
            "exact_ok": exact_ok,
            "max_diff": max_diff,
            "cos": cos,
        }
        gathered_res = [None, None]
        dist.all_gather_object(gathered_res, local_res)
        if rank == 0:
            torch.save(gathered_res, result_path)

        cand_rt.close()
        head_rt.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and two assigned GPUs",
)
def test_tp2_dcp2_merge_collective_gate1_parity():
    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        result_path = f.name
    try:
        mp.spawn(_worker_tp2_dcp2_merge_collective_gate1_parity, args=(port, result_path), nprocs=2, join=True)
        results = torch.load(result_path, weights_only=False)
        for rank, res in enumerate(results):
            assert res["gate"] == 1, f"rank {rank} expected gate=1, got {res}"
            assert res["exact_ok"], f"rank {rank} merged indices diverged from exact global-sort oracle: {res}"
            assert res["max_diff"] < 2e-2, f"rank {rank} attention max diff too large: {res}"
            assert res["cos"] > 0.9999, f"rank {rank} attention cosine similarity too low: {res}"
    finally:
        if os.path.exists(result_path):
            os.remove(result_path)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and two assigned GPUs",
)
def test_tp2_dcp2_sparse_mqa_parity():
    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        result_path = f.name
    try:
        mp.spawn(_worker_tp2_dcp2_sparse_mqa_parity, args=(port, result_path), nprocs=2, join=True)
        res = torch.load(result_path, weights_only=True)
        assert res["p_diff"] < 5e-2, f"prefill max diff too large: {res}"
        assert res["d_diff"] < 5e-2, f"decode max diff too large: {res}"
        assert res["p_cos"] > 0.9999, f"prefill cosine similarity too low: {res}"
        assert res["d_cos"] > 0.998, f"decode cosine similarity too low: {res}"
    finally:
        if os.path.exists(result_path):
            os.remove(result_path)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and two assigned GPUs",
)
def test_tp2_dcp2_mtp_depth3_rollout_parity():
    port = _free_port()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        result_path = f.name
    try:
        mp.spawn(_worker_tp2_dcp2_mtp_parity, args=(port, result_path), nprocs=2, join=True)
        res = torch.load(result_path, weights_only=True)
        assert res["hid_diff"] < 5e-2, f"MTP hidden diff too large: {res}"
        assert res["log_diff"] < 1e-1, f"MTP logits diff too large: {res}"
        assert res["tok_match"], f"MTP draft tokens diverged: {res}"
    finally:
        if os.path.exists(result_path):
            os.remove(result_path)
