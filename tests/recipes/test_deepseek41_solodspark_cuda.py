# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA verification suite for DeepSeek V4.1 SoloDSpark."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.global_kv_index import GlobalKVIndexState
from hyperflare_recipes.components.global_kv_tap import (
    PreparedGlobalKVTap,
    dequantize_dsv41_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import GlobalKVTapWeights
from hyperflare_recipes.components.litetree import (
    DEFAULT_COST_OPTIMAL_WIDTHS,
    DraftTreeBatch,
    PreparedLiteTreeScorer,
    build_best_first_trees_batched,
    hedge_scores_batched,
    select_cost_optimal_tree_budget,
    truncate_draft_trees_batched,
)
from hyperflare_recipes.components.litetree_weights import LiteTreeWeights
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prediction_carry import (
    DSPARK_NOISE_TOKEN_ID,
    PredictionCarryState,
    extract_topk_carry_from_logits,
)
from hyperflare_recipes.components.rotary import CompressedRotary as Rotary
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeCommit,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vp_markov_shortlists import (
    PreparedVPMarkovShortlists,
    build_markov_coupled_shortlists,
    make_markov_logits_fn,
)
from hyperflare_recipes.components.vp_tree_verifier import (
    PreparedVPTreeVerifier,
    TreeVerificationResult,
    _run_tree_walk_accept,
    gumbel32_cpu,
    sample_and_match_tree_verify,
)
from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _prepare_speculation_catalog,
)
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer, Scratch
from hyperflare_recipes.recipes.deepseek41.engram import (
    _build_tree_engram_history_kernel,
)
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.solodspark import (
    DEFAULT_SM120_TP4_COST_MS,
    PreparedSoloDSparkHeliosRound,
    SoloDSparkTreeRound,
    compute_ratio2_max_odd_nodes,
    use_tree_speculation_for_batch,
)
from hyperflare_recipes.recipes.deepseek41.solodspark_weights import (
    SoloDSparkArtifacts,
    inspect_solodspark_checkpoint,
)
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    DeepSeekWeightLoader,
    ModelConfig,
    ModelWeights,
)
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _require_cuda():
    if not RUN_CUDA:
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 with CUDA available")


def _require_real_ckpt() -> Path:
    _require_cuda()
    raw = os.environ.get("FLARE_DEEPSEEK41_SNAPSHOT")
    if not raw:
        pytest.skip(
            "set FLARE_DEEPSEEK41_SNAPSHOT to run checkpoint-backed DeepSeek V4.1 CUDA tests"
        )
    path = Path(raw)
    if not path.is_dir():
        pytest.skip(f"real DeepSeek-V4.1 checkpoint not found at {path}")
    return path


def _require_solodspark_ckpt() -> Path:
    _require_cuda()
    raw = os.environ.get("FLARE_SOLODSPARK_CHECKPOINT")
    if not raw:
        pytest.skip(
            "set FLARE_SOLODSPARK_CHECKPOINT to run SoloDSpark checkpoint-backed CUDA tests"
        )
    path = Path(raw)
    if not path.is_dir():
        pytest.skip(f"SoloDSpark checkpoint not found at {path}")
    return path


def _add_train_ref_to_path():
    raw = os.environ.get("FLARE_SOLODSPARK_TRAIN_REF_DIR")
    if not raw:
        pytest.skip(
            "set FLARE_SOLODSPARK_TRAIN_REF_DIR to run training-reference parity tests"
        )
    ref_dir = Path(raw)
    if not ref_dir.is_dir():
        pytest.skip(f"training reference utilities not found at {ref_dir}")
    p = str(ref_dir)
    if p not in sys.path:
        sys.path.insert(0, p)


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
    total = int(positions.numel())
    width = total // batch
    qsl = torch.arange(0, total + 1, width, dtype=torch.int32, device=device)
    requests = (
        torch.arange(batch, dtype=torch.int32, device=device)[:, None]
        .expand(batch, width)
        .reshape(-1)
        .contiguous()
    )
    token_page_table = (
        page_table.unsqueeze(1)
        .expand(batch, width, page_table.shape[1])
        .reshape(total, -1)
        .contiguous()
    )
    live_counts = torch.tensor([total, batch], dtype=torch.int32, device=device)
    sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    return Metadata(
        token_ids=token_ids,
        positions=positions,
        requests=requests,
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


@pytest.fixture(scope="module")
def real_two_layer_weights():
    """Load real DeepSeek-V4.1 layers.0 (SWA) and layers.2 (SWA + ratio=2 global KV) on GPU."""
    ckpt = _require_real_ckpt()
    device = torch.device("cuda:0")
    manifest = inspect_indexed_checkpoint(ckpt)
    shard = TensorParallelShard(rank=0, world_size=1)
    with DeepSeekWeightLoader(
        manifest, device, shard=shard, dspark=False, trellismx_source=None
    ) as loader:
        cfg = ModelConfig.load(manifest.metadata_path)
        embed = loader.load_tensor("embed.weight")
        l0 = loader.load_layer(0)
        l2 = loader.load_layer(2)
    return {
        "config": cfg,
        "shard": shard,
        "device": device,
        "embed": embed,
        "l0": l0,
        "l2": l2,
    }


def _run_two_layer_stack(
    layers, window_meta, embed_w, meta, *, tree_parents=None, scratch_page_id=-1
):
    """Run layers (L0, L2) through real PreparedLayer with identity mHC start."""
    device = embed_w.device
    tokens = int(meta.positions.numel())
    x = embed_w[meta.token_ids.clamp(0, embed_w.shape[0] - 1)]
    incoming = (x[:, None, :].expand(-1, 4, -1).contiguous(),)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
    pre_mix[:, 0] = 1.0
    indices = window_meta(
        meta, tree_parents=tree_parents, scratch_page_id=scratch_page_id
    )
    selection = (
        torch.full((tokens, 512), -1, dtype=torch.int32, device=device),
        None,
        None,
    )
    records = []
    for layer in layers:
        incoming, pre_mix, rec, selection = layer(
            incoming, pre_mix, meta, indices, selection
        )
        records.append(rec)
    hidden = (incoming[0].float() * pre_mix[:, :, None]).sum(dim=1).bfloat16()
    return hidden, records


def _run_two_layer_attn_stack(
    layers, window_meta, embed_w, meta, *, tree_parents=None, scratch_page_id=-1
):
    """Run real layers.0 + layers.2 PreparedAttention (deterministic 0-ULP attention + KV)."""
    device = embed_w.device
    tokens = int(meta.positions.numel())
    x = embed_w[meta.token_ids.clamp(0, embed_w.shape[0] - 1)]
    indices = window_meta(
        meta, tree_parents=tree_parents, scratch_page_id=scratch_page_id
    )
    selection = (
        torch.full((tokens, 512), -1, dtype=torch.int32, device=device),
        None,
        None,
    )
    o0, r0, selection = layers[0].attention(x, meta, selection, indices=indices)
    o2, r2, selection = layers[1].attention(o0, meta, selection, indices=indices)
    return o0, o2, (r0, r2)


# ---------------------------------------------------------------------------
# 1. Real-Weight 2-Layer CUDA-Graph Tree Verify + Path SWA + Deferred Global KV
# ---------------------------------------------------------------------------


def test_real_weights_two_layer_tree_verify_cuda_graph_and_deferred_commit(
    real_two_layer_weights,
):
    """Verify exact 0.0 bit-identical tree verify in a CUDA graph with two topologies & deferred commit."""
    rw = real_two_layer_weights
    cfg, shard, device = rw["config"], rw["shard"], rw["device"]
    embed_w, l0_w, l2_w = rw["embed"], rw["l0"], rw["l2"]
    rotary = Rotary(cfg, device)

    max_w = 8
    max_pages = 8
    pool = ContinuationPool.allocate(cfg, slots=4, pages=max_pages, device=device)
    arena = ScratchArena(device, overlap=False)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-solodspark-2layer-tree",
        workload_schema="tree-verify-exactness",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)

        def build_stack(
            tag: str, mode: str, tokens: int, max_q: int, *, tree_verify: bool = False
        ):
            sc = Scratch.allocate(tokens, tokens, shard.world_size, device)
            pt_ex = torch.arange(max_pages, dtype=torch.int32, device=device)[
                None, :
            ].contiguous()
            meta_ex = _build_metadata(
                token_ids=torch.zeros((tokens,), dtype=torch.int64, device=device),
                positions=torch.arange(tokens, dtype=torch.int64, device=device),
                starts=torch.zeros((1,), dtype=torch.int64, device=device),
                lengths=torch.tensor([tokens], dtype=torch.int32, device=device),
                state_rows=torch.tensor([1], dtype=torch.int64, device=device),
                page_table=pt_ex,
                max_query_tokens=max_q,
            )
            page_size = 128 if mode == "decode" else 128 + max_q
            wmeta = AttentionIndices(
                meta_ex,
                mode=mode,
                tokens=tokens,
                page_size=page_size,
                width=128,
                ratios=(2,),
            )
            layers = (
                PreparedLayer(
                    0,
                    l0_w,
                    None,
                    sc,
                    meta_ex,
                    pool,
                    rotary,
                    shard=shard,
                    mode=mode,
                    runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"{tag}.l0",
                    workspace=arena,
                    carry=False,
                    defer_post=True,
                    mla_compute_mode="bf16",
                    window_metadata=wmeta,
                    tree_verify=tree_verify,
                ),
                PreparedLayer(
                    2,
                    l2_w,
                    None,
                    sc,
                    meta_ex,
                    pool,
                    rotary,
                    shard=shard,
                    mode=mode,
                    runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"{tag}.l2",
                    workspace=arena,
                    carry=True,
                    defer_post=False,
                    mla_compute_mode="bf16",
                    window_metadata=wmeta,
                    tree_verify=tree_verify,
                ),
            )
            wmeta.functional()
            return layers, wmeta

        verify_layers, verify_wmeta = build_stack(
            "ver_tree", "verify", max_w, max_w, tree_verify=True
        )
        std_verify_layers, std_verify_wmeta = build_stack(
            "ver_std", "verify", max_w, max_w, tree_verify=False
        )
        decode_layers, decode_wmeta = build_stack("dec1", "decode", 1, 1)
        pf127_layers, pf127_wmeta = build_stack("pf127", "prefill", 127, 127)
        pf112_layers, pf112_wmeta = build_stack("pf112", "prefill", 112, 112)
        session.tune(show_progress=False)

    pt_slot1 = torch.tensor(
        [[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.int32, device=device
    )
    prefix = [100 + (i * 17) % 1000 for i in range(127)]
    tok_a, tok_b, tok_c, tok_d, tok_e, tok_f = 2001, 2002, 2003, 2004, 2005, 2006

    def reset_prefill(plen: int):
        pool.backing.zero_()
        pool.region("layer2.pending_position").fill_(-1)
        pf_l, pf_wm = (
            (pf127_layers, pf127_wmeta) if plen == 127 else (pf112_layers, pf112_wmeta)
        )
        meta_pf = _build_metadata(
            token_ids=torch.tensor(prefix[:plen], dtype=torch.int64, device=device),
            positions=torch.arange(plen, dtype=torch.int64, device=device),
            starts=torch.tensor([0], dtype=torch.int64, device=device),
            lengths=torch.tensor([plen], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            page_table=pt_slot1,
            max_query_tokens=plen,
        )
        _run_two_layer_attn_stack(pf_l, pf_wm, embed_w, meta_pf)

    def std_verify_chain(start_pos: int, chain_toks: list[int], commit_count: int = 0):
        pad = max_w - len(chain_toks)
        meta_s = _build_metadata(
            token_ids=torch.tensor(
                chain_toks + [0] * pad, dtype=torch.int64, device=device
            ),
            positions=torch.tensor(
                [start_pos + i for i in range(max_w)], dtype=torch.int64, device=device
            ),
            starts=torch.tensor([start_pos], dtype=torch.int64, device=device),
            lengths=torch.tensor([len(chain_toks)], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            page_table=pt_slot1,
            max_query_tokens=max_w,
        )
        o0_s, o2_s, rec_s = _run_two_layer_attn_stack(
            std_verify_layers, std_verify_wmeta, embed_w, meta_s
        )
        if commit_count > 0:
            cnt_t = torch.tensor([commit_count], dtype=torch.int32, device=device)
            for layer, rec in zip(std_verify_layers, rec_s):
                layer.attention.commit(cnt_t, rec, meta_s, accepted_path=None)
        return o0_s.clone(), o2_s.clone()

    def decode_one(tok: int, pos: int) -> torch.Tensor:
        meta_d = _build_metadata(
            token_ids=torch.tensor([tok], dtype=torch.int64, device=device),
            positions=torch.tensor([pos], dtype=torch.int64, device=device),
            starts=torch.tensor([pos], dtype=torch.int64, device=device),
            lengths=torch.tensor([1], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            page_table=pt_slot1,
            max_query_tokens=1,
        )
        return _run_two_layer_attn_stack(decode_layers, decode_wmeta, embed_w, meta_d)[
            1
        ][0].clone()

    def snap_state():
        return {
            "win0": pool.window(0)[1].clone(),
            "win2": pool.window(2)[1].clone(),
            "lat0": pool.region("layer2.latent_page")[0].clone(),
            "lat1": pool.region("layer2.latent_page")[1].clone(),
            "idx0": pool.region("layer2.index_page")[0].clone(),
            "idx1": pool.region("layer2.index_page")[1].clone(),
            "pv": pool.region("layer2.pending_values")[1].clone(),
            "pg": pool.region("layer2.pending_gates")[1].clone(),
            "pp": pool.region("layer2.pending_position")[1].clone(),
        }

    # Compute exact reference outputs using standard linear verify (tree_parents=None).
    reset_prefill(127)
    _, ref_abd = std_verify_chain(127, [tok_a, tok_b, tok_d])
    reset_prefill(127)
    _, ref_abf = std_verify_chain(127, [tok_a, tok_b, tok_f])
    reset_prefill(127)
    _, ref_ace = std_verify_chain(127, [tok_a, tok_c, tok_e], commit_count=3)
    ref_state_odd3 = snap_state()
    ref_dec_f130 = decode_one(tok_f, 130)

    reset_prefill(127)
    std_verify_chain(127, [tok_a, tok_c], commit_count=2)
    ref_state_even2 = snap_state()
    ref_dec_e129 = decode_one(tok_e, 129)

    # Restore clean 127-token prefix state and snapshot before tree verify.
    reset_prefill(127)
    snap_before = snap_state()
    assert int(snap_before["pp"].item()) == 126

    # Static graph input buffers for REAL CUDA graph capture + replay with TWO topologies!
    g_toks = torch.zeros((max_w,), dtype=torch.int64, device=device)
    g_pos = torch.full((max_w,), -1, dtype=torch.int64, device=device)
    g_par = torch.full((max_w,), -1, dtype=torch.int32, device=device)
    g_starts = torch.tensor([127], dtype=torch.int64, device=device)
    g_lengths = torch.tensor([max_w], dtype=torch.int32, device=device)
    g_srows = torch.tensor([1], dtype=torch.int64, device=device)
    g_pt = pt_slot1.clone()
    g_meta = _build_metadata(
        token_ids=g_toks,
        positions=g_pos,
        starts=g_starts,
        lengths=g_lengths,
        state_rows=g_srows,
        page_table=g_pt,
        max_query_tokens=max_w,
    )

    def load_topology_1():
        # Topology 1: A(127) -> {B(128)->D(129), C(128)->E(129)}
        g_toks.copy_(
            torch.tensor([tok_a, tok_b, tok_c, tok_d, tok_e, 0, 0, 0], device=device)
        )
        g_pos.copy_(torch.tensor([127, 128, 128, 129, 129, -1, -1, -1], device=device))
        g_par.copy_(
            torch.tensor([-1, 0, 0, 1, 2, -1, -1, -1], dtype=torch.int32, device=device)
        )

    def load_topology_2():
        # Topology 2: A(127) -> {B(128)->{D(129), F(129)}, C(128)->E(129)}
        g_toks.copy_(
            torch.tensor(
                [tok_a, tok_b, tok_c, tok_d, tok_e, tok_f, 0, 0], device=device
            )
        )
        g_pos.copy_(torch.tensor([127, 128, 128, 129, 129, 129, -1, -1], device=device))
        g_par.copy_(
            torch.tensor([-1, 0, 0, 1, 2, 1, -1, -1], dtype=torch.int32, device=device)
        )

    # Test BOTH automatic zero-collision p_last staging (scratch_page_id=-1) and explicit scratch_page_id=2!
    for scratch_pid in (-1, 2):
        load_topology_1()
        _run_two_layer_attn_stack(
            verify_layers,
            verify_wmeta,
            embed_w,
            g_meta,
            tree_parents=g_par,
            scratch_page_id=scratch_pid,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, g_out, _ = _run_two_layer_attn_stack(
                verify_layers,
                verify_wmeta,
                embed_w,
                g_meta,
                tree_parents=g_par,
                scratch_page_id=scratch_pid,
            )

        # Replay Topology 1: exact 0.0 bit-identical on every branch node!
        load_topology_1()
        graph.replay()
        torch.cuda.synchronize()
        out1 = g_out.clone()
        assert (out1[0] - ref_abd[0]).abs().max().item() == 0.0, "node A mismatch"
        assert (out1[1] - ref_abd[1]).abs().max().item() == 0.0, "node B mismatch"
        assert (out1[2] - ref_ace[1]).abs().max().item() == 0.0, "node C mismatch"
        assert (out1[3] - ref_abd[2]).abs().max().item() == 0.0, "node D mismatch"
        assert (out1[4] - ref_ace[2]).abs().max().item() == 0.0, "node E mismatch"

        # Committed KV/window/pending state MUST be byte-for-byte untouched during verify!
        after_v = snap_state()
        for key in ("win0", "win2", "lat0", "idx0", "pv", "pg", "pp"):
            assert torch.equal(after_v[key], snap_before[key]), f"verify mutated {key}"

        # Replay SAME CUDA graph with Topology 2 (different tree structure + branch F!)
        load_topology_2()
        graph.replay()
        torch.cuda.synchronize()
        out2 = g_out.clone()
        assert (out2[3] - ref_abd[2]).abs().max().item() == 0.0, "topo2 node D mismatch"
        assert (out2[4] - ref_ace[2]).abs().max().item() == 0.0, "topo2 node E mismatch"
        assert (out2[5] - ref_abf[2]).abs().max().item() == 0.0, "topo2 node F mismatch"

    # Case A: Deferred path-indexed commit on ODD-ENDING path [A(0), C(2), E(4)] (pos 127, 128, 129)
    load_topology_1()
    _, _, rec_a = _run_two_layer_attn_stack(
        verify_layers,
        verify_wmeta,
        embed_w,
        g_meta,
        tree_parents=g_par,
        scratch_page_id=-1,
    )
    counts_a = torch.tensor([3], dtype=torch.int32, device=device)
    path_a = torch.tensor([[0, 2, 4, 0, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    for layer, rec in zip(verify_layers, rec_a):
        layer.attention.commit(counts_a, rec, g_meta, accepted_path=path_a)
    state_a = snap_state()
    for key in ("win0", "win2", "lat0", "idx0", "pv", "pg", "pp"):
        assert torch.equal(state_a[key], ref_state_odd3[key]), f"Case A {key} mismatch"
    assert torch.equal(state_a["lat1"][:288], ref_state_odd3["lat1"][:288])
    assert torch.equal(state_a["idx1"][:68], ref_state_odd3["idx1"][:68])
    assert (decode_one(tok_f, 130) - ref_dec_f130).abs().max().item() == 0.0, (
        "Case A decode F mismatch"
    )

    # Case B: Restore snapshot, commit EVEN-ENDING path [A(0), C(2)] (pos 127, 128 -> saves pending=128)
    reset_prefill(127)
    load_topology_1()
    _, _, rec_b = _run_two_layer_attn_stack(
        verify_layers,
        verify_wmeta,
        embed_w,
        g_meta,
        tree_parents=g_par,
        scratch_page_id=-1,
    )
    counts_b = torch.tensor([2], dtype=torch.int32, device=device)
    path_b = torch.tensor([[0, 2, 0, 0, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    for layer, rec in zip(verify_layers, rec_b):
        layer.attention.commit(counts_b, rec, g_meta, accepted_path=path_b)
    state_b = snap_state()
    for key in ("win0", "win2", "lat0", "idx0", "pv", "pg", "pp"):
        assert torch.equal(state_b[key], ref_state_even2[key]), f"Case B {key} mismatch"
    assert (decode_one(tok_e, 129) - ref_dec_e129).abs().max().item() == 0.0, (
        "Case B decode E mismatch"
    )

    # Case C: Worst-case same-page start=112 with scratch_page_id=-1 (free_in_p0 = 8 odd slots)
    reset_prefill(112)
    _, ref_112_ace = std_verify_chain(112, [tok_a, tok_c, tok_e])
    reset_prefill(112)
    g_starts.fill_(112)
    g_toks.copy_(
        torch.tensor([tok_a, tok_b, tok_c, tok_d, tok_e, 0, 0, 0], device=device)
    )
    g_pos.copy_(torch.tensor([112, 113, 113, 114, 114, -1, -1, -1], device=device))
    g_par.copy_(
        torch.tensor([-1, 0, 0, 1, 2, -1, -1, -1], dtype=torch.int32, device=device)
    )
    max_odd = compute_ratio2_max_odd_nodes(g_starts, max_budget=16, scratch_page_id=-1)
    assert int(max_odd.item()) == 8
    _, out_112, _ = _run_two_layer_attn_stack(
        verify_layers,
        verify_wmeta,
        embed_w,
        g_meta,
        tree_parents=g_par,
        scratch_page_id=-1,
    )
    assert (out_112[4] - ref_112_ace[2]).abs().max().item() == 0.0, (
        "same-page start=112 mismatch"
    )


# ---------------------------------------------------------------------------
# 2. Branching-Tree Engram History and Path-Indexed DSpark Context Commit
# ---------------------------------------------------------------------------


def test_engram_tree_and_dspark_context_commit():
    """Verify branching-tree Engram 3-hop history and path-indexed DSpark context commit."""
    _require_cuda()
    device = torch.device("cuda:0")

    # Branching-tree Engram 3-hop history kernel exactness
    raw_hist = torch.tensor(
        [[10, 11, 12]], dtype=torch.int64, device=device
    )  # committed history
    # Tree: 0(tok=20) -> 1(tok=21) -> 3(tok=23), 0 -> 2(tok=22) -> 4(tok=24), extra root 5(tok=20)
    toks = torch.tensor([20, 21, 22, 23, 24, 20], dtype=torch.int64, device=device)
    reqs = torch.zeros((6,), dtype=torch.int32, device=device)
    starts_e = torch.tensor([10], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, 6], dtype=torch.int32, device=device)
    parents = torch.tensor([-1, 0, 0, 1, 2, -1], dtype=torch.int32, device=device)
    tok_map = torch.arange(64, dtype=torch.int64, device=device)
    out_hist = torch.empty((6, 3), dtype=torch.int64, device=device)
    _build_tree_engram_history_kernel[(6,)](
        toks,
        raw_hist,
        reqs,
        starts_e,
        qsl,
        parents,
        tok_map,
        out_hist,
        64,
    )
    expected_hist = torch.tensor(
        [
            [10, 11, 12],  # root 0: committed [10, 11, 12]
            [11, 12, 20],  # node 1 (child of 0): [11, 12, tok(0)]
            [11, 12, 20],  # node 2 (child of 0): [11, 12, tok(0)]
            [12, 20, 21],  # node 3 (child of 1): [12, tok(0), tok(1)]
            [12, 20, 22],  # node 4 (child of 2): [12, tok(0), tok(2)] (NOT tok(1)!)
            [10, 11, 12],  # parent=-1 root row: exact committed [10, 11, 12]
        ],
        dtype=torch.int64,
        device=device,
    )
    assert torch.equal(out_hist, expected_hist)

    # DSpark PreparedContext path-indexed commit (commits ONLY accepted tree nodes into draft windows)
    from hyperflare_recipes.components.dspark import (
        _mark_accepted_tree_context_slots_kernel,
    )
    from hyperflare_recipes.components.ring_commit import PreparedRingCommit

    starts = torch.tensor([127], dtype=torch.int64, device=device)
    counts = torch.tensor([3], dtype=torch.int32, device=device)
    acc_path = torch.tensor([[0, 2, 4, 0, 0]], dtype=torch.int32, device=device)
    qsl_ctx = torch.tensor([0, 5], dtype=torch.int32, device=device)
    srows = torch.tensor([1], dtype=torch.int64, device=device)
    out_slots = torch.full((5,), -1, dtype=torch.int64, device=device)
    _mark_accepted_tree_context_slots_kernel[(5, 1)](
        qsl_ctx,
        starts,
        srows,
        counts,
        acc_path,
        out_slots,
        PATH_STRIDE=acc_path.stride(0),
        PATH_WIDTH=int(acc_path.shape[1]),
        MAX_TOKENS=int(out_slots.numel()),
    )
    # Row 0 -> slot 1*128 + 127 = 255; Row 2 -> 1*128 + 0 = 128; Row 4 -> 1*128 + 1 = 129; Rows 1,3 -> -1!
    assert out_slots.tolist() == [255, -1, 128, -1, 129]

    # PreparedRingCommit path-indexed commit across the 128-token circular boundary
    win_ring = torch.zeros((2, 128 * 528), dtype=torch.uint8, device=device)
    staged_ring = torch.zeros((1, 1, (128 + 5) * 528), dtype=torch.uint8, device=device)
    for r in range(5):
        staged_ring[0, 0, (128 + r) * 528 : (128 + r + 1) * 528] = 10 + r
    rc = PreparedRingCommit(
        win_ring,
        (0,),
        srows,
        starts,
        token_capacity=5,
        window_tokens=128,
        record_bytes=528,
    ).functional()
    rc(counts, staging=staged_ring, rows=srows, starts=starts, accepted_path=acc_path)
    assert int(win_ring[1, 127 * 528].item()) == 10  # accepted node 0 -> ring slot 127
    assert int(win_ring[1, 0 * 528].item()) == 12  # accepted node 2 -> ring slot 0
    assert int(win_ring[1, 1 * 528].item()) == 14  # accepted node 4 -> ring slot 1
    assert int(win_ring[1, 2 * 528].item()) == 0  # untouched!


# ---------------------------------------------------------------------------
# 3. LiteTree MurmurHash3 + Hedge + Tree Builder + Default Sampling (T=1.0)
# ---------------------------------------------------------------------------


def test_litetree_murmur_hedge_tree_builder_and_sampling_distribution():
    """Verify Triton hedge/tree parity, unbiased T=1.0 sampling distribution, and Helios CompletionOutputs."""
    _require_cuda()
    _add_train_ref_to_path()
    from litetree_and_hedge import build_best_first_trees, hedge_scores_torch

    device = torch.device("cuda:0")
    torch.manual_seed(123)
    batch, depth, k = 2, 15, 20
    scores_cpu = F.log_softmax(torch.randn(batch, depth, k + 1, k), dim=-1)
    top_lp_cpu = F.log_softmax(torch.randn(batch, depth, k), dim=-1)
    # Unique token IDs per (b, d)
    top_ids_cpu = torch.stack(
        [
            torch.stack([torch.randperm(500)[:k] + 10 for _ in range(depth)])
            for _ in range(batch)
        ]
    ).to(torch.int64)
    seeds_cpu = torch.tensor([424242, 987654321], dtype=torch.int64)
    starts_cpu = torch.tensor([127, 250], dtype=torch.int64)
    roots_cpu = torch.tensor([7, 19], dtype=torch.int64)

    # 1. Exact hedge parity vs external training reference
    for top_p in (0.95, 1.0):
        gpu_h = hedge_scores_batched(
            scores_cpu.to(device),
            top_ids_cpu.to(device),
            top_lp_cpu.to(device),
            seeds_cpu.to(device),
            starts_cpu.to(device),
            w=0.5,
            top_p=top_p,
        ).cpu()
        for b in range(batch):
            ref_h = hedge_scores_torch(
                scores_cpu[b],
                top_ids_cpu[b],
                top_lp_cpu[b],
                int(seeds_cpu[b].item()),
                int(starts_cpu[b].item()),
                w=0.5,
                top_p=top_p,
            )
            assert torch.allclose(gpu_h[b], ref_h, atol=1e-5, rtol=1e-5), (
                f"hedge mismatch at top_p={top_p}"
            )

    # 2. Exact GPU best-first tree parity vs CPU reference (fixed & dynamic budgets + max_odd_nodes)
    gpu_tree = build_best_first_trees_batched(
        scores_cpu.to(device),
        top_ids_cpu.to(device),
        roots_cpu.to(device),
        starts_cpu.to(device),
        max_budget=16,
    )
    ref_toks, ref_pars, _ = build_best_first_trees(
        scores_cpu, top_ids_cpu, roots_cpu, 16
    )
    assert torch.equal(gpu_tree.tokens.cpu(), ref_toks.to(torch.int64))
    assert torch.equal(gpu_tree.parents.cpu(), ref_pars.to(torch.int32))

    # Dynamic budgets [10, 14] + max_odd_nodes=[3, 5] parity between GPU and CPU paths!
    dyn_budgets = torch.tensor([10, 14], dtype=torch.int32)
    dyn_max_odd = torch.tensor([3, 5], dtype=torch.int32)
    gpu_dyn = build_best_first_trees_batched(
        scores_cpu.to(device),
        top_ids_cpu.to(device),
        roots_cpu.to(device),
        starts_cpu.to(device),
        max_budget=16,
        budgets=dyn_budgets.to(device),
        max_odd_nodes=dyn_max_odd.to(device),
    )
    cpu_dyn = build_best_first_trees_batched(
        scores_cpu,
        top_ids_cpu,
        roots_cpu,
        starts_cpu,
        max_budget=16,
        budgets=dyn_budgets,
        max_odd_nodes=dyn_max_odd,
    )
    assert torch.equal(gpu_dyn.tokens.cpu(), cpu_dyn.tokens)
    assert torch.equal(gpu_dyn.parents.cpu(), cpu_dyn.parents)
    assert torch.equal(gpu_dyn.lengths.cpu(), cpu_dyn.lengths)
    for b in range(batch):
        live = gpu_dyn.positions[b] >= 0
        odd_cnt = int(((gpu_dyn.positions[b][live] & 1) == 1).sum().item())
        assert odd_cnt <= int(dyn_max_odd[b].item())
        assert int(gpu_dyn.lengths[b].item()) <= int(dyn_budgets[b].item())

    # 3. Default sampling (T=1.0, top_p=1.0) distribution unbiasedness over 2000 seeds!
    vocab = 32
    n_trials = 2000
    base_logits = torch.tensor(
        [2.2, 1.5, 0.9, 0.3, -0.4, -1.0] + [-3.0] * (vocab - 6),
        dtype=torch.float32,
        device=device,
    )
    target_probs = torch.softmax(base_logits, dim=-1).cpu()
    # Tree: root(0, tok=5) -> child1(1, tok=0), child2(2, tok=1)
    trial_logits = base_logits.view(1, 1, vocab).expand(n_trials, 3, vocab).contiguous()
    trial_tree = DraftTreeBatch(
        tokens=torch.tensor([5, 0, 1], dtype=torch.int64, device=device)[None, :]
        .expand(n_trials, 3)
        .contiguous(),
        parents=torch.tensor([-1, 0, 0], dtype=torch.int32, device=device)[None, :]
        .expand(n_trials, 3)
        .contiguous(),
        depths=torch.tensor([0, 1, 1], dtype=torch.int32, device=device)[None, :]
        .expand(n_trials, 3)
        .contiguous(),
        positions=torch.tensor([10, 11, 11], dtype=torch.int64, device=device)[None, :]
        .expand(n_trials, 3)
        .contiguous(),
        lengths=torch.full((n_trials,), 3, dtype=torch.int32, device=device),
    )
    trial_seeds = torch.arange(1, n_trials + 1, dtype=torch.int64, device=device) * 7919
    trial_starts = torch.full((n_trials,), 10, dtype=torch.int64, device=device)
    res = sample_and_match_tree_verify(
        trial_tree,
        seeds=trial_seeds,
        root_positions=trial_starts,
        active=torch.ones((n_trials,), dtype=torch.bool, device=device),
        target_logits=trial_logits,
        temperature=torch.ones((n_trials,), dtype=torch.float32, device=device),
        carry_topk=8,
    )
    # First emitted token MUST match exact target softmax distribution (Gumbel-max property)!
    first_emitted = res.emitted_tokens[:, 0].cpu()
    emp_probs = torch.bincount(first_emitted, minlength=vocab).float() / float(n_trials)
    tv_dist = 0.5 * float((emp_probs - target_probs).abs().sum().item())
    assert tv_dist < 0.03, f"Unbiased T=1.0 sampling violated: TV={tv_dist:.4f}"
    # Whenever first_emitted is 0 or 1, draft child MUST be accepted (path_len == 2)!
    matched = (first_emitted == 0) | (first_emitted == 1)
    assert torch.equal(res.path_len.cpu() == 2, matched)

    # 4. EOS termination + Helios PreparedSpeculativeCommit -> CompletionOutputs integration!
    eos_id = 3
    eos_logits = torch.full((1, 4, vocab), -20.0, dtype=torch.float32, device=device)
    eos_logits[0, 0, 1] = 20.0  # root -> accepts child 1 (tok=1)
    eos_logits[0, 1, eos_id] = 20.0  # child 1 emits EOS (tok=3) -> stops immediately!
    eos_tree = DraftTreeBatch(
        tokens=torch.tensor([[5, 1, eos_id, 2]], dtype=torch.int64, device=device),
        parents=torch.tensor([[-1, 0, 1, 2]], dtype=torch.int32, device=device),
        depths=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device),
        positions=torch.tensor([[10, 11, 12, 13]], dtype=torch.int64, device=device),
        lengths=torch.tensor([4], dtype=torch.int32, device=device),
    )
    req_state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    req_state.generation[0] = 7
    req_state.consumed_tokens[0] = 10
    req_state.generated_tokens[0] = 0
    req_state.pending_token[0] = 5
    req_state.status[0] = 1
    req_state.max_new_tokens[0] = 32
    req_state.eos_token_ids[0, 0] = eos_id
    req_state.eos_count[0] = 1
    req_state.parameters[0, 0] = 1.0
    req_state.parameters[0, 1] = 1.0

    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([7], dtype=torch.int64, device=device)
    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    eos_res = sample_and_match_tree_verify(
        eos_tree,
        seeds=torch.tensor([99], dtype=torch.int64, device=device),
        root_positions=torch.tensor([10], dtype=torch.int64, device=device),
        active=torch.tensor([True], dtype=torch.bool, device=device),
        target_logits=eos_logits,
        row_slot_ids=slots,
        eos_ids=req_state.eos_token_ids,
        eos_counts=req_state.eos_count,
    )
    assert int(eos_res.path_len[0].item()) == 2
    assert eos_res.emitted_tokens[0, :2].tolist() == [1, eos_id]

    # Verify Helios PreparedSpeculativeCommit updates DeviceRequestState + CompletionOutputs cleanly!
    from tests.components.completion_support import completion_outputs
    from ignition.components.completion import VECTOR_TOKENS_FIELD

    records = torch.zeros(
        (2, 4, VECTOR_TOKENS_FIELD + 16), dtype=torch.int64, device=device
    )
    completion = completion_outputs(records)
    frame = torch.tensor([1], dtype=torch.int32, device=device)
    seq = torch.tensor([1], dtype=torch.int64, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=4)

    commit_op = PreparedSpeculativeCommit(
        req_state,
        eos_res.acceptance,
        eos_res.path_input_tokens,
        slots,
        gens,
        live_rows,
        completion,
        frame,
        seq,
        logits=eos_logits.reshape(-1, vocab).contiguous(),
        rng=rng,
        compact_logits=True,
    ).functional()
    commit_op(
        eos_logits.reshape(-1, vocab).contiguous(),
        acceptance=eos_res.acceptance,
        inputs=eos_res.path_input_tokens,
        slots=slots,
        generations=gens,
        sample_indices=eos_res.path_nodes.reshape(-1).to(torch.int64),
    )
    assert int(req_state.consumed_tokens[0].item()) == 12
    assert int(req_state.generated_tokens[0].item()) == 2


# ---------------------------------------------------------------------------
# 4. Exact SoloDSpark Export Roundtrip + Carry + CUDA-Graph Round
# ---------------------------------------------------------------------------


def test_solodspark_merged_export_roundtrip_carry_and_cuda_graph_round(tmp_path):
    """Consume external training reference merge_stage1_mtp + export_hyperflare_litetree outputs & run CUDA graph."""
    _require_cuda()
    _add_train_ref_to_path()
    from fp4_fp8_frozen_autograd import quantize_fp8_e8m0
    from merge_stage1_mtp import merge_stage1_mtp
    from safetensors.torch import save_file
    from train_litetree_hybrid import TreeHead, export_hyperflare_litetree

    device = torch.device("cuda:0")
    torch.manual_seed(314)
    vocab, d_emb, d_hid, depth, k = 128, 64, 64, 6, 8
    embed_w = torch.randn((vocab, d_emb), dtype=torch.bfloat16)

    # 1. Create synthetic MTP adapter & base FP8 weights and run merge_stage1_mtp (fp8 + bf16)
    base_w_f32 = torch.randn((64, 64), dtype=torch.float32) * 0.2
    q_w, s_w = quantize_fp8_e8m0(base_w_f32, block_size=32)
    base_tensors = {
        "mtp.0.main_proj.weight": q_w,
        "mtp.0.main_proj.scale": s_w,
        "mtp.0.ffn.experts.0.w1.weight": torch.randint(
            -128, 127, (32, 32), dtype=torch.int8
        ),
    }
    ad_dir = tmp_path / "stage1_adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "lora_alpha": 16, "use_rslora": False}), encoding="utf-8"
    )
    save_file(
        {
            "base_model.model.mtp.0.main_proj.lora_A.weight": torch.randn(
                (8, 64), dtype=torch.float32
            )
            * 0.05,
            "base_model.model.mtp.0.main_proj.lora_B.weight": torch.randn(
                (64, 8), dtype=torch.float32
            )
            * 0.05,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    save_file(
        {
            "mtp.2.markov_head.embed.weight": torch.randn(
                (vocab, 16), dtype=torch.float32
            )
            * 0.1,
            "mtp.2.markov_head.head.weight": torch.randn(
                (vocab, 16), dtype=torch.float32
            )
            * 0.1,
        },
        str(ad_dir / "stage1_heads.safetensors"),
    )

    for out_dt in ("fp8", "bf16"):
        out_dir = tmp_path / f"solodspark_{out_dt}"
        manifest = merge_stage1_mtp(base_tensors, ad_dir, out_dir, output_dtype=out_dt)
        assert manifest["output_dtype"] == out_dt
        # Export LiteTree (17 tensors + optional Markov fusion sidecar!) using REAL exporter
        tree_head = TreeHead(
            embed_dim=d_emb,
            hidden_dim=d_hid,
            depth=depth,
            num_candidates=k,
            rank=16,
            mlp_dim=32,
            mlp_layers=1,
            hidden_features=8,
            fuse_dspark_markov=(out_dt == "fp8"),
            vocab_size=vocab,
            markov_rank=16,
        )
        # Non-zero weights to test exact numerical parity
        with torch.no_grad():
            for p in tree_head.parameters():
                p.normal_(0.0, 0.05)
        export_hyperflare_litetree(tree_head, out_dir, target_embedding=embed_w)

        info = inspect_solodspark_checkpoint(out_dir, verify_sha256=True)
        assert info["has_mtp_merged"] is True
        assert info["has_markov_fusion"] is (out_dt == "fp8")

        from safetensors.torch import load_file as _load_st

        loaded_mtp = _load_st(str(out_dir / "mtp_merged.safetensors"), device="cpu")
        loaded_manifest = info["merge_manifest"]
        assert loaded_manifest["output_dtype"] == out_dt
        assert loaded_mtp["mtp.0.ffn.experts.0.w1.weight"].dtype == torch.int8
        if out_dt == "fp8":
            assert loaded_mtp["mtp.0.main_proj.weight"].dtype == torch.float8_e4m3fn
            assert loaded_mtp["mtp.0.main_proj.scale"].dtype == torch.float8_e8m0fnu
        else:
            assert loaded_mtp["mtp.0.main_proj.weight"].dtype == torch.bfloat16

        artifacts = SoloDSparkArtifacts.load(
            out_dir, device, expected_embedding=embed_w.to(device)
        )
        assert artifacts.has_mtp_merged is True
        assert artifacts.mtp_output_dtype == out_dt
        # Zero-offset check on EVERY loaded LiteTree tensor!
        for t in artifacts.litetree.head.values():
            assert t.storage_offset() == 0 and t.is_contiguous()
        if artifacts.litetree.markov_fusion is not None:
            for t in (
                artifacts.litetree.markov_fusion.markov_embed,
                artifacts.litetree.markov_fusion.markov_head,
                artifacts.litetree.markov_fusion.gate_logits,
            ):
                assert t.storage_offset() == 0 and t.is_contiguous()

        # Exact numerical parity of PreparedLiteTreeScorer vs PyTorch TreeHead.forward!
        scorer = PreparedLiteTreeScorer(artifacts.litetree, embed_w.to(device))
        ids = torch.randint(0, vocab, (2, depth, k), dtype=torch.int64, device=device)
        lp = F.log_softmax(
            torch.randn((2, depth, k), dtype=torch.float32, device=device), dim=-1
        )
        hid = torch.randn((2, depth, d_hid), dtype=torch.bfloat16, device=device)
        roots = torch.tensor([3, 9], dtype=torch.int64, device=device)

        got_scores, got_none = scorer.score(roots, hid, lp, ids)
        tree_head_ref = tree_head.cpu().eval()
        with torch.no_grad():
            ref_scores, ref_none = tree_head_ref(
                ids.cpu(), lp.cpu(), roots.cpu(), embed_w.cpu(), hid.cpu()
            )
        max_err = max(
            float((got_scores.cpu() - ref_scores).abs().max().item()),
            float((got_none.cpu() - ref_none).abs().max().item()),
        )
        assert max_err < (2e-3 if out_dt == "fp8" else 1e-4), f"LiteTree err={max_err}"

    # Verify SHA-256 tamper detection!
    tamper_dir = tmp_path / "solodspark_fp8"
    (tamper_dir / "mtp_merged.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_solodspark_checkpoint(tamper_dir, verify_sha256=True)

    # 2. PredictionCarryState update / mask-strip / stale-gen invalidation / CUDA-graph blend!
    carry = PredictionCarryState.allocate(
        slots=4, max_block=8, device=device, topk=4, mask_id=0
    )
    slots = torch.tensor([1, 2], dtype=torch.int32, device=device)
    gens = torch.tensor([5, 6], dtype=torch.int64, device=device)
    active = torch.tensor([True, True], dtype=torch.bool, device=device)
    v_logits = torch.randn((2, 8, vocab), dtype=torch.float32, device=device)
    v_logits[:, :, 0] = 5.0  # make mask_id=0 huge so stripping must remove it!
    top_ids, top_probs = extract_topk_carry_from_logits(v_logits, topk=4, mask_id=0)
    assert float(top_probs[top_ids == 0].max().item()) == 0.0, (
        "mask_id retained non-zero carry probability!"
    )
    assert torch.allclose(
        top_probs.sum(dim=-1), torch.ones((2, 8), device=device), atol=1e-5
    )
    carry_src = (
        torch.arange(8, dtype=torch.int32, device=device)[None, :]
        .expand(2, 8)
        .contiguous()
    )
    pending = torch.tensor([11, 22], dtype=torch.int64, device=device)
    carry_starts = torch.tensor([10, 20], dtype=torch.int64, device=device)
    carry_acc = torch.tensor([2, 1], dtype=torch.int32, device=device)
    carry.update(
        top_ids,
        top_probs,
        pending,
        slots,
        gens,
        active,
        starts=carry_starts,
        accepted_counts=carry_acc,
        carry_src_rows=carry_src,
    )
    emb_gpu = embed_w.to(device)
    next_carry_starts = carry_starts + carry_acc.to(torch.int64)
    blended = carry.blend_embeddings(
        emb_gpu, slots, gens, pending, active, starts=next_carry_starts, block_size=8
    )
    # Row 0 of each slot MUST be exact pending token embedding!
    assert torch.equal(blended[0], emb_gpu[11])
    assert torch.equal(blended[8], emb_gpu[22])
    # Stale generation MUST fall back to mask_id=0 embedding!
    stale_blended = carry.blend_embeddings(
        emb_gpu,
        slots,
        gens + 1,
        pending,
        active,
        starts=next_carry_starts,
        block_size=8,
    )
    assert torch.equal(stale_blended[1], emb_gpu[0])
    # Stale start (intervening non-tree step) MUST fall back to mask_id=0 embedding!
    stale_start_blended = carry.blend_embeddings(
        emb_gpu,
        slots,
        gens,
        pending,
        active,
        starts=next_carry_starts + 1,
        block_size=8,
    )
    assert torch.equal(stale_start_blended[1], emb_gpu[0])

    # 3. End-to-end SoloDSparkTreeRound.run_step inside a REAL CUDA graph!
    artifacts_bf16 = SoloDSparkArtifacts.load(
        tmp_path / "solodspark_bf16", device, expected_embedding=embed_w.to(device)
    )
    scorer_bf16 = PreparedLiteTreeScorer(artifacts_bf16.litetree, emb_gpu)
    proj_h = torch.randn((d_emb, vocab), dtype=torch.bfloat16, device=device) * 0.1

    class _MockDraft:
        def __call__(self, meta, *, precomputed_embedding=None):
            h = precomputed_embedding
            logits = (h @ proj_h).contiguous()
            return logits, None, {"head_hidden": h.view(2, -1, d_emb)}

    class _MockDecoder:
        def __call__(self, meta, *, tree_parents=None, scratch_page_id=-1):
            h = emb_gpu[meta.token_ids.clamp(0, vocab - 1)]
            logits = (h @ proj_h).float().contiguous()
            return h, logits, None, None

        def commit(self, counts, records, meta, *, accepted_path=None):
            return None

    round_op = SoloDSparkTreeRound(
        decoder=_MockDecoder(),
        draft=_MockDraft(),
        context=None,
        litetree=scorer_bf16,
        carry=carry,
        embed_weight=emb_gpu,
        batch=2,
        max_tree_budget=8,
        min_tree_budget=4,
        carry_topk=4,
        noise_token_id=0,
    )
    starts = torch.tensor([16, 32], dtype=torch.int64, device=device)
    srows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    pt = torch.zeros((2, 4), dtype=torch.int32, device=device)
    seeds = torch.tensor([101, 202], dtype=torch.int64, device=device)
    draft_meta = _build_metadata(
        token_ids=torch.zeros((16,), dtype=torch.int64, device=device),
        positions=torch.arange(16, dtype=torch.int64, device=device),
        starts=starts,
        lengths=torch.full((2,), 8, dtype=torch.int32, device=device),
        state_rows=srows,
        page_table=pt,
        max_query_tokens=8,
    )
    # Warmup + capture + replay in REAL CUDA graph!
    round_op.run_step(
        slots=slots,
        generations=gens,
        pending_tokens=pending,
        starts=starts,
        state_rows=srows,
        page_table=pt,
        active=active,
        seeds=seeds,
        draft_metadata=draft_meta,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tree_out, ver_out = round_op.run_step(
            slots=slots,
            generations=gens,
            pending_tokens=pending,
            starts=starts,
            state_rows=srows,
            page_table=pt,
            active=active,
            seeds=seeds,
            draft_metadata=draft_meta,
        )
    g.replay()
    torch.cuda.synchronize()
    assert bool((tree_out.lengths >= 4).all()) and bool((tree_out.lengths <= 8).all())
    assert bool((ver_out.path_len >= 1).all()) and bool((ver_out.path_len <= 8).all())


# ---------------------------------------------------------------------------
# 5. CLI Parameters, PreparationConfig, and Catalog Routing (B=1..2 vs B>=4)
# ---------------------------------------------------------------------------


def test_cli_parameters_config_and_catalog_routing(tmp_path, monkeypatch):
    """Verify CLI flags, SHA-256 manifest pins, and B=1..2 tree vs B>=4 packed DSpark routing."""
    from safetensors.torch import save_file

    assert "solodspark" in RECIPE.speculative_methods
    assert use_tree_speculation_for_batch("solodspark", 1) is True
    assert use_tree_speculation_for_batch("solodspark", 2) is True
    assert use_tree_speculation_for_batch("solodspark", 4) is False
    assert use_tree_speculation_for_batch("dspark", 1) is False

    # Minimal valid SoloDSpark checkpoint directory
    sd_dir = tmp_path / "sd_ckpt"
    (sd_dir / "litetree").mkdir(parents=True)
    (sd_dir / "litetree" / "config.json").write_text(
        json.dumps(
            {"K": 8, "d_embed": 16, "d_h": 16, "depth": 4, "hid": 8, "m_h": 8, "r": 4}
        )
    )
    save_file({"dummy": torch.zeros(1)}, str(sd_dir / "litetree" / "head.safetensors"))

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters

    ctx = ParameterContext(recipe=RECIPE, checkpoint=None, gpus=(), world_size=1)

    params_sd = type(RECIPE.parameters)(
        speculation=SpeculationParameters(
            method="solodspark",
            draft_tokens=3,
            packed_verification=True,
            draft_prefix_selection="gpu",
        ),
        solodspark_checkpoint=str(sd_dir),
    )
    params_sd.validate(ctx)
    manifest_sd = {
        k: (scope, val) for k, scope, val in params_sd.manifest_parameters(ctx)
    }
    assert "deepseek41.solodspark_checkpoint_sha256" in manifest_sd

    with pytest.raises(UsageError, match="--solodspark-checkpoint"):
        type(RECIPE.parameters)(
            speculation=SpeculationParameters(method="solodspark", draft_tokens=3),
        ).validate(ctx)

    # Verify PreparationConfig & _prepare_speculation_catalog routing (B=1..2 tree, B>=4 packed DSpark!)
    for method, params_obj, expected_cls in (
        ("solodspark", params_sd, PreparedSoloDSparkHeliosRound),
    ):
        cfg = PreparationConfig(parameters=params_obj)
        assert cfg.is_solodspark is True
        assert cfg.completion_token_capacity >= 8
        assert cfg.decode_tokens >= 16

        added = []
        mock_config = SimpleNamespace(
            speculative_method=method,
            is_solodspark=True,
            is_dfly2=False,
            draft_tokens=3,
            request_capacity=8,
            max_active=4,
            speculative_shapes=((1, 1), (2, 1), (4, 1)),
            speculative_widths=(4,),
            packed_speculative_shapes=((1, 4), (2, 8), (4, 16)),
        )
        # Stub round preparation cleanly (matching test_deepseek41_catalog.py) to verify routing on CPU.
        from hyperflare_recipes.components import packed_speculation, parallel_draft

        class _FakeDraftRound:
            def __init__(self, owner, batch, width, name, **options):
                self.owner, self.batch, self.width, self.name = (
                    owner,
                    batch,
                    width,
                    name,
                )
                self.options, self.prepared = options, False
                self.draft = (
                    SimpleNamespace(tag=(batch, width, name))
                    if options.get("proposal_only")
                    else None
                )

            def prepare(self):
                self.prepared = True

        class _FakePacked:
            def __init__(
                self, source, target, prefix_limits, confidence_output, **options
            ):
                self.source, self.target = source, target

        with monkeypatch.context() as mp:
            mp.setattr(parallel_draft, "PreparedParallelDraftRound", _FakeDraftRound)
            mp.setattr(
                packed_speculation, "PreparedPackedSpeculativeRound", _FakePacked
            )
            mp.setattr(expected_cls, "prepare", lambda self: None)

            def fake_host_alloc(name, shape, dtype):
                t = torch.zeros(shape, dtype=dtype)
                return SimpleNamespace(device_view=t, host_view=t)

            _prepare_speculation_catalog(
                mock_config,
                speculation=object(),
                add=lambda name, fwd, kind, batch, width, inputs, **kw: added.append(
                    (name, type(fwd), batch, width, kw)
                ),
                buffers={},
                forward_inputs=("token_ids", "query_lengths"),
                host_allocate=fake_host_alloc,
                device=torch.device("cpu"),
            )

        by_batch: dict[int, list[tuple[str, type, int, dict]]] = {}
        for name, cls, batch, width, kw in added:
            if width > 1:
                by_batch.setdefault(batch, []).append((name, cls, width, kw))
        for low_b in (1, 2):
            classes = [cls for _, cls, _, _ in by_batch[low_b]]
            assert expected_cls in classes
            if method == "solodspark":
                assert _FakePacked in classes
                narrow_entries = [
                    (name, kw)
                    for name, cls, _, kw in by_batch[low_b]
                    if cls is _FakePacked
                ]
                assert sorted(
                    (kw["draft_tokens"], kw["packed_tokens"])
                    for _, kw in narrow_entries
                ) == [
                    (1, low_b * 2),
                    (2, low_b * 3),
                ]
        assert [cls for _, cls, _, _ in by_batch[4]] == [_FakePacked]


# ---------------------------------------------------------------------------
# 6. Zero-VRAM mtp.2 GlobalKVTap Parity, Backwards Compat & SM120 Latency
# ---------------------------------------------------------------------------


def test_global_kv_tap_parity_zero_vram_latency_and_backward_compat(
    real_two_layer_weights, tmp_path
):
    """Verify GlobalKVTap NVFP4 decode, external training reference parity, 0 extra KV bytes, and <= 0.10 ms/rd SM120 latency."""
    _require_cuda()
    _add_train_ref_to_path()
    import dsv41_core
    from hyperflare_recipes.components.compressed_mla import (
        PreparedCompressedCacheWriter,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import page_bytes

    rw = real_two_layer_weights
    cfg, device = rw["config"], rw["device"]
    rotary = Rotary(cfg, device)

    # 1. Confirm 0 extra KV cache bytes per page: layer20.latent_page is already part of stock ContinuationPool.
    pool = ContinuationPool.allocate(cfg, slots=4, pages=8, device=device, dspark=True)
    assert "layer20.latent_page" in pool.pages
    assert page_bytes(cfg) == sum(p.shape[1] for p in pool.pages.values())

    # 2. Write real NVFP4 288-byte records into layer20.latent_page using b12x's PreparedCompressedCacheWriter.
    torch.manual_seed(2026)
    n_tokens = 256  # spans 2 logical pages (128 tokens/page)
    raw_kv = torch.randn((n_tokens, 512), dtype=torch.bfloat16, device=device) * 0.6
    # Map logical pages [0, 1] -> physical pages [3, 1] (non-identity page table test!).
    page_table = torch.tensor([[3, 1, -1, 0]], dtype=torch.int32, device=device)
    slot_map = torch.empty((n_tokens,), dtype=torch.int64, device=device)
    slot_map[:128] = 3 * 128 + torch.arange(128, dtype=torch.int64, device=device)
    slot_map[128:] = 1 * 128 + torch.arange(128, dtype=torch.int64, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-global-kv-tap-writer",
        workload_schema="global-kv-tap",
        numerical_policy="checkpoint",
        compile_workers=2,
        autotune_effort="off",
    ) as session:
        writer = PreparedCompressedCacheWriter(
            raw_kv,
            pool.pages["layer20.latent_page"],
            slot_map,
            page_size=128,
            kind="indexed",
            cache_format="deepseek_v41",
            session=session,
            name="test.l20.write",
        ).functional(session=session)
        session.tune(show_progress=False)

    pool.backing.zero_()
    writer(raw_kv, slot_map)

    # Include valid slots across both pages plus sentinel -1, out-of-committed-range, and unmapped page slots.
    sel_idx = torch.full((1, 512), -1, dtype=torch.int32, device=device)
    sel_idx[0, :200] = torch.arange(0, 200, dtype=torch.int32, device=device)
    sel_idx[0, 200] = 255  # >= committed (220) -> must mask cleanly!
    sel_idx[0, 201] = 300  # logical page 2 maps to phys_page -1 -> must mask cleanly!
    sel_idx[0, 202] = 9999  # >= max_blocks * 128 -> must mask cleanly!
    starts = torch.tensor([220], dtype=torch.int64, device=device)

    # Build external training reference GlobalKVTap + matching Hyperflare GlobalKVTapWeights (full prod dims).
    prod_cfg = dsv41_core.DSV41Config(
        vocab_size=129280,
        dim=5120,
        n_layers=40,
        n_mtp_layers=3,
        head_dim=512,
        rope_head_dim=64,
        max_seq_len=4096,
        original_seq_len=int(
            cfg.text["rope_scaling"]["original_max_position_embeddings"]
        ),
        compress_rope_theta=float(cfg.text["compress_rope_theta"]),
        rope_factor=float(cfg.text["rope_scaling"]["factor"]),
        beta_fast=float(cfg.text["rope_scaling"]["beta_fast"]),
        beta_slow=float(cfg.text["rope_scaling"]["beta_slow"]),
        norm_eps=float(cfg.text["rms_norm_eps"]),
        global_kv_tap_heads=16,
        global_kv_tap_rank=256,
    )
    ref_tap = dsv41_core.GlobalKVTap(prod_cfg, device=device, trainable=False)
    # 2a. Zero-init step-0 exact 0.0 parity (and empty starts=0 / all -1 zero-NaN check).
    zero_weights = GlobalKVTapWeights.from_tensors(
        ref_tap.export_state_dict(),
        device=device,
        head_dim=64,
        kv_source_layer=20,
        index_source_layer=36,
    )
    assert zero_weights.parameter_count == 6_821_136  # ~6.82M params
    for t in (
        zero_weights.in_norm,
        zero_weights.q_down,
        zero_weights.q_norm,
        zero_weights.q_up,
        zero_weights.attn_sink,
        zero_weights.o_down,
        zero_weights.o_up,
    ):
        assert t.storage_offset() == 0 and t.is_contiguous()
    tap_zero = PreparedGlobalKVTap(
        zero_weights,
        pool.pages["layer20.latent_page"],
        rotary,
        eps=prod_cfg.norm_eps,
        page_size=128,
    )
    hidden = torch.randn((7, 5120), dtype=torch.bfloat16, device=device)
    block_pos = torch.arange(220, 227, dtype=torch.int64, device=device)
    delta_zero = tap_zero(
        hidden,
        positions=block_pos,
        starts=starts,
        page_table=page_table,
        selected_indices=sel_idx,
    )
    assert float(delta_zero.abs().max().item()) == 0.0
    assert bool(torch.isfinite(delta_zero).all())

    # 2b. Non-zero weights: exact parity between Triton NVFP4 dequant + PreparedGlobalKVTap vs external training reference GlobalKVTap.
    with torch.no_grad():
        ref_tap.o_up.weight.normal_(0.0, 0.02)
        ref_tap.attn_sink.normal_(0.0, 0.25)
    nz_weights = GlobalKVTapWeights.from_tensors(
        ref_tap.export_state_dict(),
        device=device,
        head_dim=64,
        kv_source_layer=20,
        index_source_layer=36,
    )
    tap_nz = PreparedGlobalKVTap(
        nz_weights,
        pool.pages["layer20.latent_page"],
        rotary,
        eps=prod_cfg.norm_eps,
        page_size=128,
    )

    # Check empty starts=0 & all-masked indices produce exact 0.0 with zero NaNs even with non-zero weights!
    delta_empty = tap_nz(
        hidden,
        positions=block_pos,
        starts=torch.tensor([0], dtype=torch.int64, device=device),
        page_table=page_table,
        selected_indices=sel_idx,
    )
    assert float(delta_empty.abs().max().item()) == 0.0 and bool(
        torch.isfinite(delta_empty).all()
    )

    # Compare CPU reference dequantization + external training reference GlobalKVTap against GPU Triton PreparedGlobalKVTap.
    deq_kv_cpu, deq_valid_cpu = dequantize_dsv41_global_kv_cpu(
        pool.pages["layer20.latent_page"].cpu(),
        page_table.cpu(),
        sel_idx.cpu(),
        starts.cpu(),
        page_size=128,
    )
    assert int(deq_valid_cpu.sum().item()) == 200
    deq_kv = deq_kv_cpu.to(device)
    deq_valid = deq_valid_cpu.to(device)
    with torch.no_grad():
        ref_out = ref_tap(
            hidden.unsqueeze(0), block_pos.unsqueeze(0), deq_kv, deq_valid
        ).squeeze(0)
        got_out = tap_nz(
            hidden,
            positions=block_pos,
            starts=starts,
            page_table=page_table,
            selected_indices=sel_idx,
        )
        got_deq = tap_nz.forward_with_dequantized_kv(
            hidden, positions=block_pos, kv=deq_kv, kv_valid=deq_valid
        )
    # GPU Triton NVFP4 gather-dequant must match CPU reference dequant bit-for-bit!
    assert float((got_out - got_deq).abs().max().item()) == 0.0, (
        "Triton NVFP4 dequant diverged from CPU ref!"
    )
    rel_err = float(
        (
            (got_out - ref_out).float().norm() / ref_out.float().norm().clamp_min(1e-6)
        ).item()
    )
    assert rel_err < 1e-2, (
        f"PreparedGlobalKVTap vs external training reference GlobalKVTap rel_err={rel_err:.5f}"
    )

    # 3. Backwards compatibility: loader without global_kv_tap tensors returns None cleanly.
    empty_loader = SimpleNamespace(_sources={"mtp.2.norm.weight": torch.ones(5120)})
    assert GlobalKVTapWeights.load_from_loader(empty_loader) is None

    # 4. GlobalKVIndexState commit (including tree accepted_path) + load inside a CUDA graph!
    idx_state = GlobalKVIndexState.allocate(slots=4, device=device, topk=512)
    sel_tree = torch.full((8, 512), -1, dtype=torch.int32, device=device)
    sel_tree[4, :8] = torch.tensor(
        [10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.int32, device=device
    )
    meta_idx = _build_metadata(
        token_ids=torch.zeros((8,), dtype=torch.int64, device=device),
        positions=torch.arange(8, dtype=torch.int64, device=device),
        starts=torch.tensor([220], dtype=torch.int64, device=device),
        lengths=torch.tensor([8], dtype=torch.int32, device=device),
        state_rows=torch.tensor([2], dtype=torch.int64, device=device),
        page_table=page_table,
        max_query_tokens=8,
    )
    acc_counts = torch.tensor([3], dtype=torch.int32, device=device)
    acc_path = torch.tensor(
        [[0, 2, 4, 0, 0, 0, 0, 0]], dtype=torch.int32, device=device
    )
    idx_state.commit(sel_tree, acc_counts, meta_idx, accepted_path=acc_path)
    loaded_idx = idx_state.load(torch.tensor([2], dtype=torch.int64, device=device))
    assert loaded_idx[0, :8].tolist() == [10, 20, 30, 40, 50, 60, 70, 80]

    # 5. Measure exact SM120 CUDA-graph latency of full production GlobalKVTap (dim=5120, H=16, r=256, K=512, M=7)!
    sel_full = (
        torch.arange(512, dtype=torch.int32, device=device)
        .remainder(256)
        .view(1, 512)
        .contiguous()
    )
    starts_full = torch.tensor([256], dtype=torch.int64, device=device)
    for _ in range(10):
        tap_nz(
            hidden,
            positions=block_pos,
            starts=starts_full,
            page_table=page_table,
            selected_indices=sel_full,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = tap_nz(
            hidden,
            positions=block_pos,
            starts=starts_full,
            page_table=page_table,
            selected_indices=sel_full,
        )
    skip_latency_budget = os.environ.get("SOLODSPARK_SKIP_LATENCY_BUDGET", "0") == "1"
    warmup_iters = 2 if skip_latency_budget else 50
    bench_iters = 4 if skip_latency_budget else 500
    for _ in range(warmup_iters):
        g.replay()
    torch.cuda.synchronize()
    ev0, ev1 = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    ev0.record()
    for _ in range(bench_iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    latency_ms = ev0.elapsed_time(ev1) / float(bench_iters)
    print(
        f"[BENCH] GlobalKVTap SM120 (B=1, M=7, H=16, r=256, K=512): {latency_ms:.4f} ms/rd",
        flush=True,
    )
    assert bool(torch.isfinite(g_out).all())
    if not skip_latency_budget:
        assert latency_ms <= 0.10, (
            f"GlobalKVTap SM120 latency {latency_ms:.4f} ms/rd exceeded 0.10 ms/rd budget!"
        )


# ---------------------------------------------------------------------------
# 7. Exact SM120 Cost-Optimal Dynamic Tree Sizing (V in {4, 8, 16})
# ---------------------------------------------------------------------------


def test_cost_optimal_dynamic_tree_sizing_cuda_graph():
    """Verify V* in {4, 8, 16} selection across high/medium/low entropy inside a CUDA graph + prefix parity."""
    _require_cuda()
    device = torch.device("cuda:0")
    depth, k = 15, 8
    nslot = k + 1
    ids = (
        torch.arange(1, k + 1, dtype=torch.int64, device=device)
        .view(1, 1, k)
        .expand(3, depth, k)
        .contiguous()
    )
    roots = torch.tensor([100, 101, 102], dtype=torch.int64, device=device)
    starts = torch.tensor([10, 20, 30], dtype=torch.int64, device=device)

    def make_chain_scores(step_probs: list[float]) -> torch.Tensor:
        # Build clean log-probability slabs where slot 0 at each depth follows step_probs[d],
        # and other candidates share tiny tail mass so best-first pops the chain first.
        slab = torch.full((depth, nslot, k), -12.0, dtype=torch.float32)
        for d in range(depth):
            p = step_probs[d]
            slab[d, :, 0] = float(torch.tensor(p).log())
            rem = max(1e-6, (1.0 - p) / (k - 1))
            slab[d, :, 1:] = float(torch.tensor(rem).log())
        return slab

    # Request 0: High entropy (rapid decay -> E[4]/5.66 > E[8]/7.56 > E[16]/10.95 -> MUST pick V=4!)
    s_high = make_chain_scores([0.25, 0.20, 0.15] + [0.05] * (depth - 3))
    # Request 1: Medium entropy (strong depths 1..7, weak tail 8..15 -> MUST pick V=8!)
    s_med = make_chain_scores(
        [0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.75] + [0.08] * (depth - 7)
    )
    # Request 2: Low entropy / confident streak (0.97 per step -> MUST pick V=16!)
    s_low = make_chain_scores([0.97] * depth)
    scores = torch.stack((s_high, s_med, s_low), dim=0).to(device)

    # Warmup + capture + replay inside a REAL CUDA graph (zero host syncs!).
    build_best_first_trees_batched(
        scores,
        ids,
        roots,
        starts,
        max_budget=16,
        candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
        cost_ms=DEFAULT_SM120_TP4_COST_MS,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tree_g = build_best_first_trees_batched(
            scores,
            ids,
            roots,
            starts,
            max_budget=16,
            candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
            cost_ms=DEFAULT_SM120_TP4_COST_MS,
        )
    g.replay()
    torch.cuda.synchronize()

    assert tree_g.selected_budget is not None
    assert tree_g.selected_budget.cpu().tolist() == [4, 8, 16], (
        f"Unexpected V*: {tree_g.selected_budget.tolist()}"
    )
    assert tree_g.lengths.cpu().tolist() == [4, 8, 16]
    # Unused suffix positions MUST be masked to -1 and reach_probs to 0.0!
    assert (tree_g.positions[0, 4:] == -1).all() and (
        tree_g.reach_probs[0, 4:] == 0.0
    ).all()
    assert (tree_g.positions[1, 8:] == -1).all() and (
        tree_g.reach_probs[1, 8:] == 0.0
    ).all()
    assert (tree_g.positions[2, :16] >= 0).all()

    # Verify exact mathematical equivalence of select_cost_optimal_tree_budget against closed-form tok/ms!
    full_tree = build_best_first_trees_batched(
        scores, ids, roots, starts, max_budget=16
    )
    opt_v, exp_tok, tok_per_ms = select_cost_optimal_tree_budget(
        full_tree.reach_probs,
        candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
        cost_ms=DEFAULT_SM120_TP4_COST_MS,
    )
    assert opt_v.cpu().tolist() == [4, 8, 16]
    for b in range(3):
        rp = full_tree.reach_probs[b].cpu()
        for ci, (v, c) in enumerate(
            zip(DEFAULT_COST_OPTIMAL_WIDTHS, DEFAULT_SM120_TP4_COST_MS)
        ):
            expected = 1.0 + float(rp[1:v].sum().item())
            assert abs(float(exp_tok[b, ci].item()) - expected) < 1e-5
            assert abs(float(tok_per_ms[b, ci].item()) - expected / c) < 1e-5

    # Verify tie-break picks smallest V deterministically.
    tie_rp = torch.zeros((1, 16), dtype=torch.float32, device=device)
    tie_rp[0, 0] = 1.0
    tie_v, _, _ = select_cost_optimal_tree_budget(
        tie_rp, candidate_widths=(4, 8, 16), cost_ms=(5.0, 5.0, 5.0)
    )
    assert int(tie_v[0].item()) == 4

    # Verify exact prefix equivalence & un-bonused reach_probs under bonuses, ties, and max_odd_nodes (GPU + CPU)!
    torch.manual_seed(42)
    rand_scores = F.log_softmax(
        torch.randn((2, depth, nslot, k), device=device), dim=-1
    )
    rand_ids = ids[:2].contiguous()
    rand_odd = torch.tensor([5, 6], dtype=torch.int32, device=device)
    for use_dev in (device, torch.device("cpu")):
        sc_d = rand_scores.to(use_dev)
        id_d = rand_ids.to(use_dev)
        rt_d = roots[:2].to(use_dev)
        st_d = starts[:2].to(use_dev)
        odd_d = rand_odd.to(use_dev)
        tree16 = build_best_first_trees_batched(
            sc_d,
            id_d,
            rt_d,
            st_d,
            max_budget=16,
            max_odd_nodes=odd_d,
            top1_log_bonus=0.35,
            edge_log_bonus=0.15,
        )
        # Un-bonused reach_probs MUST remain valid probabilities in [0, 1]!
        assert bool((tree16.reach_probs >= 0.0).all()) and bool(
            (tree16.reach_probs <= 1.0).all()
        )
        assert torch.allclose(tree16.reach_probs[:, 0], torch.ones(2, device=use_dev))
        for v_cand in (4, 8, 16):
            bud_t = torch.full((2,), v_cand, dtype=torch.int32, device=use_dev)
            direct = build_best_first_trees_batched(
                sc_d,
                id_d,
                rt_d,
                st_d,
                max_budget=16,
                budgets=bud_t,
                max_odd_nodes=odd_d,
                top1_log_bonus=0.35,
                edge_log_bonus=0.15,
            )
            trunc = truncate_draft_trees_batched(tree16, bud_t)
            assert torch.equal(direct.tokens, trunc.tokens)
            assert torch.equal(direct.parents, trunc.parents)
            assert torch.equal(direct.depths, trunc.depths)
            assert torch.equal(direct.positions, trunc.positions)
            assert torch.equal(direct.lengths, trunc.lengths)
            assert torch.allclose(direct.reach_probs, trunc.reach_probs, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. Native BF16 Shared head.weight Default (0 Extra Weight VRAM)
# ---------------------------------------------------------------------------


def test_native_bf16_shared_draft_head_zero_vram_and_cli_default(tmp_path):
    """Verify SoloDSpark defaults to shared BF16 head.weight with identical data_ptr() and 0 extra VRAM."""
    _require_cuda()
    from dataclasses import replace
    from hyperflare_recipes.components.vocabulary import (
        PreparedVocabularyProjection,
        nvfp4_draft_head,
    )
    from ignition.parameters import ParameterContext, SpeculationParameters
    from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy

    device = torch.device("cuda:0")

    # 1. Verify recipe parameter resolution defaults solodspark to shared BF16 (None).
    for method in ("solodspark",):
        params_with_implicit_nvfp4 = replace(
            RECIPE.parameters,
            speculation=SpeculationParameters(
                method=method,
                draft_tokens=7,
                packed_verification=True,
                draft_prefix_selection="gpu",
            ),
            draft_quantization=replace(
                RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"
            ),
        )
        # Not explicitly forced -> adjust_resolved resets to shared native BF16 (None)!
        ctx_default = ParameterContext(
            recipe=RECIPE,
            checkpoint=None,
            gpus=(),
            world_size=4,
            explicit_flags=frozenset(),
        )
        resolved_default = params_with_implicit_nvfp4.adjust_resolved(
            params_with_implicit_nvfp4, ctx_default
        )
        assert resolved_default.draft_quantization.draft_head_quantization is None

        # Explicitly forced --draft-head-quantization nvfp4 -> preserved!
        ctx_forced = ParameterContext(
            recipe=RECIPE,
            checkpoint=None,
            gpus=(),
            world_size=4,
            explicit_flags=frozenset({"--draft-head-quantization"}),
        )
        resolved_forced = params_with_implicit_nvfp4.adjust_resolved(
            params_with_implicit_nvfp4, ctx_forced
        )
        assert resolved_forced.draft_quantization.draft_head_quantization == "nvfp4"

        # Explicit --draft-head-quantization bf16 preserves 'bf16' on resolved parameters
        # (for manifest distinction) and resolves to shared native BF16 (None) on PreparationConfig.
        params_bf16 = replace(
            params_with_implicit_nvfp4,
            draft_quantization=replace(
                RECIPE.parameters.draft_quantization, draft_head_quantization="bf16"
            ),
        )
        resolved_bf16 = params_bf16.adjust_resolved(params_bf16, ctx_forced)
        assert resolved_bf16.draft_quantization.draft_head_quantization == "bf16"
        cfg_bf16 = PreparationConfig(
            parameters=replace(
                params_bf16,
                solodspark_checkpoint=str(tmp_path),
            )
        )
        assert cfg_bf16.draft_head_quantization is None

    # 2. Verify data_ptr() sharing and exact 0-byte weight VRAM delta on CUDA.
    vocab, hidden = 1024, 5120
    target_head = persistent_copy(
        torch.randn((vocab, hidden), dtype=torch.bfloat16, device=device)
    )
    draft_w = DSparkWeights(
        layers=(),
        main_projection=None,
        context_kv=None,
        main_norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        markov_embedding=torch.zeros((1, 1), dtype=torch.bfloat16, device=device),
        markov_head=torch.zeros((1, 1), dtype=torch.bfloat16, device=device),
        draft_head=None,  # native BF16 sharing target head.weight!
    )
    model_w = ModelWeights(
        config=None,
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((1, 1), dtype=torch.bfloat16, device=device),
        norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        head=target_head,
        layers=(),
        draft=draft_w,
        allocated_bytes=0,
    )
    assert model_w.effective_draft_head is target_head
    assert model_w.effective_draft_head.data_ptr() == target_head.data_ptr()
    assert model_w.effective_draft_head.storage_offset() == target_head.storage_offset()

    # Bind through PreparedVocabularyProjection exactly as PreparedDraft does: 0 bytes of new head weight!
    src = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    local_out = torch.empty((4, vocab), dtype=torch.bfloat16, device=device)
    full_out = torch.empty((4, vocab), dtype=torch.bfloat16, device=device)
    # Reclaim cyclic garbage from earlier tests so process-wide allocated_tensor_bytes
    # measures only persistent allocations introduced by PreparedVocabularyProjection.
    gc.collect()
    torch.cuda.synchronize(device)
    before_proj_weights = allocated_tensor_bytes(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-shared-bf16-head",
        workload_schema="shared-head",
        numerical_policy="checkpoint",
        compile_workers=1,
        autotune_effort="off",
    ) as session:
        proj = PreparedVocabularyProjection(
            src,
            model_w.effective_draft_head,
            local_out,
            full_out,
            runtime=None,
            coordinator=None,
            session=session,
            name="test.draft.head",
            gather=False,
        ).functional(session=session)
        session.tune(show_progress=False)
    del session
    gc.collect()
    torch.cuda.synchronize(device)
    after_proj_weights = allocated_tensor_bytes(device)
    assert proj.projection.weight is target_head
    assert proj.projection.weight.data_ptr() == target_head.data_ptr()
    assert after_proj_weights == before_proj_weights, (
        f"Shared BF16 draft_head unexpectedly allocated {after_proj_weights - before_proj_weights} persistent bytes!"
    )
    # Contrast with explicit NVFP4 override (allocates separate quantized storage).
    gc.collect()
    torch.cuda.synchronize(device)
    before_nvfp4 = allocated_tensor_bytes(device)
    q_head = nvfp4_draft_head(target_head)
    after_nvfp4 = allocated_tensor_bytes(device)
    assert after_nvfp4 > before_nvfp4 and q_head is not target_head


# ---------------------------------------------------------------------------
# 9. 2-Layer AOT Compile / Serialize / Reload Roundtrip with GlobalKVTap
# ---------------------------------------------------------------------------


class _AOTTwoLayerAndTapForward:
    """Module-level callable for AOT compile/serialize/reload of 2-layer verify + GlobalKVTap + cost-optimal tree."""

    def __init__(
        self,
        layers,
        wmeta,
        embed_w,
        g_meta,
        g_par,
        tap_op,
        g_pos,
        g_starts,
        g_pt,
        g_sel,
        g_out,
        fixed_h,
        tap_out,
        scores,
        ids,
        roots,
        tree_starts,
        out_budgets,
    ):
        self.layers = layers
        self.wmeta = wmeta
        self.embed_w = embed_w
        self.g_meta = g_meta
        self.g_par = g_par
        self.tap_op = tap_op
        self.g_pos = g_pos
        self.g_starts = g_starts
        self.g_pt = g_pt
        self.g_sel = g_sel
        self.g_out = g_out
        self.fixed_h = fixed_h
        self.tap_out = tap_out
        self.scores = scores
        self.ids = ids
        self.roots = roots
        self.tree_starts = tree_starts
        self.out_budgets = out_budgets

    def __call__(self):
        h, _ = _run_two_layer_stack(
            self.layers,
            self.wmeta,
            self.embed_w,
            self.g_meta,
            tree_parents=self.g_par,
            scratch_page_id=-1,
        )
        delta = self.tap_op(
            h,
            positions=self.g_pos,
            starts=self.g_starts,
            page_table=self.g_pt,
            selected_indices=self.g_sel,
        )
        self.g_out.copy_(h + delta)
        # Deterministic tap evaluation on fixed hidden states to verify exact bit parity across AOT reload.
        det_delta = self.tap_op(
            self.fixed_h,
            positions=self.g_pos,
            starts=self.g_starts,
            page_table=self.g_pt,
            selected_indices=self.g_sel,
        )
        self.tap_out.copy_(det_delta)
        tree = build_best_first_trees_batched(
            self.scores,
            self.ids,
            self.roots,
            self.tree_starts,
            max_budget=16,
            candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
            cost_ms=DEFAULT_SM120_TP4_COST_MS,
        )
        self.out_budgets.copy_(tree.selected_budget)


def test_two_layer_aot_compile_serialize_and_reload(real_two_layer_weights, tmp_path):
    """Verify real 2-layer tree-verify + GlobalKVTap + cost-optimal tree AOT compile/serialize/reload."""
    _require_cuda()
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.device_binding import bind_device
    from ignition.preparation.forward_metadata import dumps, loads

    rw = real_two_layer_weights
    cfg, shard, device = rw["config"], rw["shard"], rw["device"]
    embed_w, l0_w, l2_w = rw["embed"], rw["l0"], rw["l2"]
    rotary = Rotary(cfg, device)

    max_w = 8
    pool = ContinuationPool.allocate(cfg, slots=4, pages=8, device=device, dspark=True)
    arena = ScratchArena(device, overlap=False)

    torch.manual_seed(2025)
    dim, num_heads, head_dim, q_rank, o_rank = 5120, 16, 512, 256, 256
    prefix = "mtp.2.global_kv_tap"
    tap_tensors = {
        f"{prefix}.in_norm.weight": torch.ones(
            dim, dtype=torch.bfloat16, device=device
        ),
        f"{prefix}.q_down.weight": (torch.randn(q_rank, dim, device=device) * 0.02).to(
            torch.bfloat16
        ),
        f"{prefix}.q_norm.weight": torch.ones(
            q_rank, dtype=torch.bfloat16, device=device
        ),
        f"{prefix}.q_up.weight": (
            torch.randn(num_heads * head_dim, q_rank, device=device) * 0.02
        ).to(torch.bfloat16),
        f"{prefix}.attn_sink": torch.zeros(
            num_heads, dtype=torch.float32, device=device
        ),
        f"{prefix}.o_down.weight": (
            torch.randn(o_rank, num_heads * head_dim, device=device) * 0.02
        ).to(torch.bfloat16),
        f"{prefix}.o_up.weight": (torch.randn(dim, o_rank, device=device) * 0.01).to(
            torch.bfloat16
        ),
    }
    tap_w = GlobalKVTapWeights.from_tensors(
        tap_tensors,
        device=device,
        head_dim=head_dim,
        kv_source_layer=20,
        index_source_layer=36,
    )

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-solodspark-2layer-aot",
        workload_schema="aot-roundtrip",
        numerical_policy="checkpoint",
        compile_workers=4,
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        sc = Scratch.allocate(max_w, max_w, shard.world_size, device)
        pt_ex = torch.arange(8, dtype=torch.int32, device=device)[None, :].contiguous()
        meta_ex = _build_metadata(
            token_ids=torch.zeros((max_w,), dtype=torch.int64, device=device),
            positions=torch.arange(max_w, dtype=torch.int64, device=device),
            starts=torch.zeros((1,), dtype=torch.int64, device=device),
            lengths=torch.tensor([max_w], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            page_table=pt_ex,
            max_query_tokens=max_w,
        )
        wmeta = AttentionIndices(
            meta_ex,
            mode="verify",
            tokens=max_w,
            page_size=128 + max_w,
            width=128,
            ratios=(2,),
        )
        layers = (
            PreparedLayer(
                0,
                l0_w,
                None,
                sc,
                meta_ex,
                pool,
                rotary,
                shard=shard,
                mode="verify",
                runtime=None,
                coordinator=None,
                session=session,
                name="aot.l0",
                workspace=arena,
                carry=False,
                defer_post=True,
                mla_compute_mode="bf16",
                window_metadata=wmeta,
                tree_verify=True,
            ),
            PreparedLayer(
                2,
                l2_w,
                None,
                sc,
                meta_ex,
                pool,
                rotary,
                shard=shard,
                mode="verify",
                runtime=None,
                coordinator=None,
                session=session,
                name="aot.l2",
                workspace=arena,
                carry=True,
                defer_post=False,
                mla_compute_mode="bf16",
                window_metadata=wmeta,
                tree_verify=True,
            ),
        )
        tap_op = PreparedGlobalKVTap(
            tap_w,
            pool.pages["layer20.latent_page"],
            rotary,
            eps=float(cfg.text["rms_norm_eps"]),
            session=session,
            name="aot.global_kv_tap",
            workspace=arena,
            max_rows=max_w,
        )
        wmeta.functional()
        session.tune(show_progress=False)

        g_toks = torch.tensor(
            [101, 102, 103, 104, 105, 0, 0, 0], dtype=torch.int64, device=device
        )
        g_pos = torch.tensor(
            [16, 17, 17, 18, 18, -1, -1, -1], dtype=torch.int64, device=device
        )
        g_par = torch.tensor(
            [-1, 0, 0, 1, 2, -1, -1, -1], dtype=torch.int32, device=device
        )
        g_starts = torch.tensor([16], dtype=torch.int64, device=device)
        g_lengths = torch.tensor([max_w], dtype=torch.int32, device=device)
        g_srows = torch.tensor([1], dtype=torch.int64, device=device)
        g_pt = torch.tensor(
            [[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device
        )
        g_sel = torch.full((1, 512), -1, dtype=torch.int32, device=device)
        g_sel[0, :16] = torch.arange(16, dtype=torch.int32, device=device)
        g_meta = _build_metadata(
            token_ids=g_toks,
            positions=g_pos,
            starts=g_starts,
            lengths=g_lengths,
            state_rows=g_srows,
            page_table=g_pt,
            max_query_tokens=max_w,
        )
        g_out = torch.empty((max_w, 5120), dtype=torch.bfloat16, device=device)
        torch.manual_seed(2026)
        fixed_h = torch.randn((max_w, 5120), dtype=torch.bfloat16, device=device) * 0.25
        tap_out = torch.empty((max_w, 5120), dtype=torch.bfloat16, device=device)
        # Seed deterministic valid unit-scale NVFP4 records in layer20.latent_page (data nibbles + 0x38=1.0 E4M3FN scales).
        l20_seed = torch.randint(
            0,
            256,
            pool.pages["layer20.latent_page"].shape,
            dtype=torch.uint8,
            device=device,
        )
        l20_seed[..., 256:] = 0x38

        # Also exercise cost-optimal V* in {4, 8, 16} inside the AOT compiled graph!
        depth, k = 15, 8
        tree_scores = torch.full(
            (2, depth, k + 1, k), -12.0, dtype=torch.float32, device=device
        )
        tree_scores[0, :, :, 0] = float(
            torch.tensor(0.20).log()
        )  # high entropy -> V*=4
        tree_scores[1, :, :, 0] = float(
            torch.tensor(0.97).log()
        )  # low entropy -> V*=16
        tree_ids = (
            torch.arange(1, k + 1, dtype=torch.int64, device=device)
            .view(1, 1, k)
            .expand(2, depth, k)
            .contiguous()
        )
        tree_roots = torch.tensor([10, 20], dtype=torch.int64, device=device)
        tree_starts = torch.tensor([16, 32], dtype=torch.int64, device=device)
        out_budgets = torch.zeros((2,), dtype=torch.int32, device=device)

        fwd = _AOTTwoLayerAndTapForward(
            layers,
            wmeta,
            embed_w,
            g_meta,
            g_par,
            tap_op,
            g_pos,
            g_starts,
            g_pt,
            g_sel,
            g_out,
            fixed_h,
            tap_out,
            tree_scores,
            tree_ids,
            tree_roots,
            tree_starts,
            out_budgets,
        )

        def _reset_pool():
            pool.backing.zero_()
            pool.region("layer2.pending_position").fill_(-1)
            pool.pages["layer20.latent_page"].copy_(l20_seed)

        _reset_pool()
        fwd()
        eager_ref = g_out.clone()
        eager_tap_ref = tap_out.clone()
        assert out_budgets.cpu().tolist() == [4, 16]
        assert eager_tap_ref[:5].abs().max().item() > 0.0

        artifact = tmp_path / "two_layer_tap_aot.bin"
        payload = dumps(fwd)
        with bind_device(device):
            loaded_fwd = loads(payload)
        aot_forward(loaded_fwd).save_compiled_function(str(artifact))
        assert artifact.is_file() and artifact.stat().st_size > 0

        with artifact.open("rb") as handle:
            reloaded = torch.compiler.load_compiled_function(handle)
        _reset_pool()
        g_out.zero_()
        tap_out.zero_()
        out_budgets.zero_()
        reloaded(fwd)
        torch.cuda.synchronize()
        reloaded_eager = g_out.clone()
        reloaded_tap = tap_out.clone()
        # Deterministic GlobalKVTap + cost-optimal tree selection must be exact across AOT serialize/reload.
        assert (reloaded_tap[:5] - eager_tap_ref[:5]).abs().max().item() <= 1e-3, (
            f"AOT reloaded GlobalKVTap diverged: maxabs={(reloaded_tap[:5] - eager_tap_ref[:5]).abs().max().item()}"
        )
        # Full 2-layer MoE path has ~0.018 rel_err intrinsic atomicAdd variance across identical eager runs.
        maxabs = float((reloaded_eager[:5] - eager_ref[:5]).abs().max().item())
        rel_err = float(
            (
                (reloaded_eager[:5] - eager_ref[:5]).float().norm()
                / eager_ref[:5].float().norm().clamp_min(1e-6)
            ).item()
        )
        assert maxabs < 0.05 and rel_err < 0.03, (
            f"AOT reloaded 2-layer + GlobalKVTap diverged from eager (maxabs={maxabs:.5f}, rel_err={rel_err:.5f})"
        )
        assert out_budgets.cpu().tolist() == [4, 16]

        # Also replay reloaded AOT function inside a CUDA graph!
        _reset_pool()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            reloaded(fwd)
        _reset_pool()
        g_out.zero_()
        tap_out.zero_()
        out_budgets.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(tap_out[:5], reloaded_tap[:5]), (
            "AOT CUDA graph replay GlobalKVTap not bit-exact!"
        )
        graph_maxabs = float((g_out[:5] - reloaded_eager[:5]).abs().max().item())
        graph_rel_err = float(
            (
                (g_out[:5] - reloaded_eager[:5]).float().norm()
                / reloaded_eager[:5].float().norm().clamp_min(1e-6)
            ).item()
        )
        assert graph_maxabs < 0.05 and graph_rel_err < 0.03, (
            f"AOT CUDA graph replay diverged (maxabs={graph_maxabs:.5f}, rel_err={graph_rel_err:.5f})"
        )
        assert out_budgets.cpu().tolist() == [4, 16]
        graph.reset()


# ---------------------------------------------------------------------------
# 10. Markov-Coupled Candidate Selection & Direct mtp.2.markov_head Tree Scoring
# ---------------------------------------------------------------------------


def test_markov_coupled_shortlists_and_direct_markov_tree_scoring_cuda(tmp_path):
    """Verify depth-0/depth>=1 Markov-coupled shortlists, direct mtp.2.markov_head scoring (BF16/FP8), and normed_hidden."""
    _require_cuda()
    _add_train_ref_to_path()
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from train_litetree_hybrid import TreeHead, export_hyperflare_litetree

    device = torch.device("cuda:0")
    torch.manual_seed(20261215)
    vocab, rank, d_emb, d_hid, depth, k = 128, 64, 64, 64, 6, 8
    noise_id = vocab - 1
    batch = 2

    # Construct orthogonal Markov embeddings/heads mimicking real DeepSeek-V4.1-Flash-1214 mtp.2:
    # raw base_logits peak on decoy tokens [10..17] (and noise_id), while markov_head(prev) adds a large
    # realistic bias shifting true continuations to [40..47] (root 0) and [60..67] (root 1), and
    # depth-1 continuations from primary/alternate parents to [80..87].
    mk_embed = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)
    mk_head = torch.zeros((vocab, rank), dtype=torch.bfloat16, device=device)
    roots = torch.tensor([5, 6], dtype=torch.int64, device=device)
    mk_embed[5, 0] = 5.0
    mk_head[40:48, 0] = 6.0  # +30.0 bias for root=5 -> tokens 40..47
    mk_head[10:18, 0] = -4.0  # -20.0 bias against decoys
    mk_embed[6, 1] = 5.0
    mk_head[60:68, 1] = 6.0  # +30.0 bias for root=6 -> tokens 60..67
    mk_head[10:18, 1] = -4.0
    # Depth 1 transitions from depth-0 parents (primary 40 -> 80..83, alternate 41 -> 84..87)
    mk_embed[40, 2] = 5.0
    mk_head[80:84, 2] = 6.0
    mk_embed[41, 3] = 5.0
    mk_head[84:88, 3] = 6.0
    mk_embed[60, 4] = 5.0
    mk_head[90:94, 4] = 6.0
    mk_embed[61, 5] = 5.0
    mk_head[94:98, 5] = 6.0

    base_logits = torch.full(
        (batch, depth, vocab), -2.0, dtype=torch.float32, device=device
    )
    # Tiny deterministic per-token slope breaks ties identically across GPU and CPU topk.
    base_logits = (
        base_logits + torch.arange(vocab, dtype=torch.float32, device=device) * 1e-3
    ).to(torch.bfloat16)
    base_logits[:, :, 10:18] = 6.0  # decoys dominate raw q_draft
    base_logits[:, :, 10:18] += (
        torch.arange(8, dtype=torch.float32, device=device) * 0.05
    ).to(torch.bfloat16)
    base_logits[:, :, noise_id] = 50.0  # noise token huge -> must always be masked out!
    # Give root-0 candidates 40..47 and 60..67 distinct logits so topk ordering is deterministic.
    base_logits[0, 0, 40:48] = torch.tensor(
        [0.50, 0.30, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01],
        dtype=torch.bfloat16,
        device=device,
    )
    base_logits[1, 0, 60:68] = torch.tensor(
        [0.50, 0.30, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01],
        dtype=torch.bfloat16,
        device=device,
    )
    base_logits[:, 1, 80:88] = torch.tensor(
        [0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05],
        dtype=torch.bfloat16,
        device=device,
    )
    base_logits[:, 1, 90:98] = torch.tensor(
        [0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05],
        dtype=torch.bfloat16,
        device=device,
    )

    raw_top_ids = torch.topk(base_logits[:, 0, :].float(), k=k, dim=-1).indices
    assert len(set(raw_top_ids[0].tolist()) & set(range(40, 48))) == 0, (
        "Raw q_draft should have 0 overlap with Markov targets"
    )

    mk_fn_gpu = make_markov_logits_fn(mk_embed, mk_head)
    coupled_lp_gpu, coupled_ids_gpu = build_markov_coupled_shortlists(
        base_logits,
        roots,
        top_k=k,
        markov_root_fn=mk_fn_gpu,
        noise_token_id=noise_id,
        parent_mix_k=4,
    )
    mk_fn_cpu = make_markov_logits_fn(mk_embed.cpu(), mk_head.cpu())
    coupled_lp_cpu, coupled_ids_cpu = build_markov_coupled_shortlists(
        base_logits.cpu(),
        roots.cpu(),
        top_k=k,
        markov_root_fn=mk_fn_cpu,
        noise_token_id=noise_id,
        parent_mix_k=4,
    )
    assert torch.equal(coupled_ids_gpu.cpu(), coupled_ids_cpu)
    assert torch.allclose(coupled_lp_gpu.cpu(), coupled_lp_cpu, atol=1e-4)
    assert not bool((coupled_ids_gpu == noise_id).any()), (
        "noise_token_id leaked into Markov shortlists!"
    )
    assert set(coupled_ids_gpu[0, 0].tolist()) == set(range(40, 48))
    assert set(coupled_ids_gpu[1, 0].tolist()) == set(range(60, 68))
    # Depth-1 probability-weighted mixture over top-4 parents preserves BOTH primary and alternate continuations!
    assert {80, 81, 84, 85}.issubset(set(coupled_ids_gpu[0, 1].tolist()))
    assert {90, 91, 94, 95}.issubset(set(coupled_ids_gpu[1, 1].tolist()))

    # Verify build_markov_coupled_shortlists captures cleanly in a CUDA graph!
    g_mk = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mk):
        g_lp, g_ids = build_markov_coupled_shortlists(
            base_logits,
            roots,
            top_k=k,
            markov_root_fn=mk_fn_gpu,
            noise_token_id=noise_id,
            parent_mix_k=4,
        )
    g_mk.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_ids, coupled_ids_gpu) and torch.allclose(
        g_lp, coupled_lp_gpu, atol=1e-6
    )

    # Part B: Direct mtp.2.markov_head (WITHOUT markov_fusion.safetensors) in PreparedLiteTreeScorer (BF16 + FP8)!
    embed_w = torch.randn((vocab, d_emb), dtype=torch.bfloat16, device=device)
    tree_head = TreeHead(
        embed_dim=d_emb,
        hidden_dim=d_hid,
        depth=depth,
        num_candidates=k,
        rank=16,
        mlp_dim=32,
        mlp_layers=1,
        hidden_features=8,
        fuse_dspark_markov=False,
    )
    with torch.no_grad():
        for p in tree_head.parameters():
            p.normal_(0.0, 0.02)
    lt_dir = tmp_path / "lt_no_sidecar"
    export_hyperflare_litetree(
        tree_head, lt_dir, target_embedding=embed_w.cpu(), update_manifest=False
    )
    lt_w = LiteTreeWeights.load(
        lt_dir, device, embedding=embed_w, verify_manifest=False
    )
    assert lt_w.markov_fusion is None

    # Sharded markov_head MUST fail closed instead of indexing out-of-bounds!
    with pytest.raises(ValueError, match="full-vocab markov_head"):
        PreparedLiteTreeScorer(
            lt_w, embed_w, markov_embed=mk_embed, markov_head=mk_head[: vocab // 4]
        )

    scorer_no_mk = PreparedLiteTreeScorer(lt_w, embed_w)
    scorer_bf16_mk = PreparedLiteTreeScorer(
        lt_w, embed_w, markov_embed=mk_embed, markov_head=mk_head
    )
    mk_head_fp8 = fp8_markov_head(mk_head)
    scorer_fp8_mk = PreparedLiteTreeScorer(
        lt_w, embed_w, markov_embed=mk_embed, markov_head=mk_head_fp8
    )
    assert scorer_no_mk._has_markov is False
    assert scorer_bf16_mk._has_markov is True
    assert scorer_fp8_mk._has_markov is True

    hid = torch.randn((batch, depth, d_hid), dtype=torch.bfloat16, device=device)
    s_no, _ = scorer_no_mk.score(roots, hid, coupled_lp_gpu, coupled_ids_gpu)
    s_bf16, _ = scorer_bf16_mk.score(roots, hid, coupled_lp_gpu, coupled_ids_gpu)
    s_fp8, _ = scorer_fp8_mk.score(roots, hid, coupled_lp_gpu, coupled_ids_gpu)
    # GPU vs CPU parity for direct mtp.2.markov_head!
    lt_w_cpu = LiteTreeWeights.load(
        lt_dir, "cpu", embedding=embed_w.cpu(), verify_manifest=False
    )
    scorer_cpu_mk = PreparedLiteTreeScorer(
        lt_w_cpu, embed_w.cpu(), markov_embed=mk_embed.cpu(), markov_head=mk_head.cpu()
    )
    s_cpu, _ = scorer_cpu_mk.score(
        roots.cpu(), hid.cpu(), coupled_lp_gpu.cpu(), coupled_ids_gpu.cpu()
    )
    assert torch.allclose(s_bf16.cpu(), s_cpu, atol=2e-4, rtol=1e-4)
    assert torch.allclose(s_fp8.cpu(), s_bf16.cpu(), atol=5e-2, rtol=2e-2)
    # Depth 1 edge (parent=40 -> child 80) MUST gain higher score than (parent=41 -> child 80) under Markov fusion!
    slot_p40 = int((coupled_ids_gpu[0, 0] == 40).nonzero(as_tuple=False)[0].item())
    slot_p41 = int((coupled_ids_gpu[0, 0] == 41).nonzero(as_tuple=False)[0].item())
    cand_80 = int((coupled_ids_gpu[0, 1] == 80).nonzero(as_tuple=False)[0].item())
    cand_84 = int((coupled_ids_gpu[0, 1] == 84).nonzero(as_tuple=False)[0].item())
    assert (
        float(
            (s_bf16[0, 1, slot_p40, cand_80] - s_bf16[0, 1, slot_p41, cand_80]).item()
        )
        > 5.0
    )
    assert (
        float(
            (s_bf16[0, 1, slot_p41, cand_84] - s_bf16[0, 1, slot_p40, cand_84]).item()
        )
        > 5.0
    )
    assert float((s_bf16 - s_no).abs().max().item()) > 1.0

    # Part C: SoloDSparkTreeRound uses Markov-coupled shortlists + normed_hidden (not pre-norm head_hidden).
    seen_draft_normed = {"called": False}

    class _MockDraftMarkov:
        def __call__(self, meta, *, precomputed_embedding=None):
            seen_draft_normed["called"] = True
            seen_draft_normed["precomputed_is_none"] = precomputed_embedding is None
            return (
                base_logits.reshape(batch * depth, vocab).contiguous(),
                None,
                {
                    "head_hidden": torch.full(
                        (batch, depth, d_hid), 1e3, dtype=torch.bfloat16, device=device
                    ),
                    "normed_hidden": hid,
                },
            )

    class _MockDec:
        def __call__(self, meta, *, tree_parents=None, scratch_page_id=-1):
            n = meta.token_ids.numel()
            logits = torch.zeros((n, vocab), dtype=torch.float32, device=device)
            logits[:, 40] = 10.0
            return (
                torch.zeros((n, d_hid), dtype=torch.bfloat16, device=device),
                logits,
                None,
                None,
            )

        def commit(self, counts, records, meta, *, accepted_path=None):
            return None

    round_mk = SoloDSparkTreeRound(
        decoder=_MockDec(),
        draft=_MockDraftMarkov(),
        context=None,
        litetree=scorer_bf16_mk,
        carry=None,
        carry_enabled=False,
        embed_weight=embed_w,
        batch=batch,
        max_tree_budget=8,
        min_tree_budget=4,
        hedge_weight=0.0,
        noise_token_id=noise_id,
        markov_embed=mk_embed,
        markov_head=mk_head,
    )
    starts = torch.tensor([16, 32], dtype=torch.int64, device=device)
    srows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    pt = torch.zeros((batch, 4), dtype=torch.int32, device=device)
    dm = _build_metadata(
        token_ids=torch.zeros((batch * depth,), dtype=torch.int64, device=device),
        positions=torch.arange(batch * depth, dtype=torch.int64, device=device),
        starts=starts,
        lengths=torch.full((batch,), depth, dtype=torch.int32, device=device),
        state_rows=srows,
        page_table=pt,
        max_query_tokens=depth,
    )
    tree_out, ver_out = round_mk.run_step(
        slots=torch.tensor([0, 1], dtype=torch.int32, device=device),
        generations=torch.tensor([1, 1], dtype=torch.int64, device=device),
        pending_tokens=roots,
        starts=starts,
        state_rows=srows,
        page_table=pt,
        active=torch.tensor([True, True], dtype=torch.bool, device=device),
        seeds=torch.tensor([7, 8], dtype=torch.int64, device=device),
        draft_metadata=dm,
    )
    assert seen_draft_normed["called"] and seen_draft_normed["precomputed_is_none"]
    assert ver_out.carry_top8_ids is None and ver_out.carry_top8_probs is None
    # Every drafted child of root 0 MUST come from the Markov-coupled [40..47] set, never decoy [10..17]!
    r0_children = [
        int(tree_out.tokens[0, u].item())
        for u in range(1, int(tree_out.lengths[0].item()))
        if int(tree_out.parents[0, u].item()) == 0
    ]
    assert len(r0_children) >= 1 and set(r0_children).issubset(set(range(40, 48)))


# ---------------------------------------------------------------------------
# 11. Rejected-Branch Carry Guard & carry_enabled=False block_len=8 Parity
# ---------------------------------------------------------------------------


def test_rejected_branch_carry_fix_and_carry_disabled_block8_parity_cuda(tmp_path):
    """Verify rejected children and EOS never splice into carry_src_rows, and carry_enabled=False runs cleanly."""
    _require_cuda()
    _add_train_ref_to_path()
    from train_litetree_hybrid import TreeHead, export_hyperflare_litetree

    device = torch.device("cuda:0")
    vocab = 64
    eos_id = 3
    mask_id = vocab - 1

    # Tree: root(0, tok=5) -> child1(1, tok=10) -> grandchild(3, tok=20), root(0) -> child2(2, tok=11).
    tree_cpu = DraftTreeBatch(
        tokens=torch.tensor([[5, 10, 11, 20]], dtype=torch.int64),
        parents=torch.tensor([[-1, 0, 0, 1]], dtype=torch.int32),
        depths=torch.tensor([[0, 1, 1, 2]], dtype=torch.int32),
        positions=torch.tensor([[10, 11, 11, 12]], dtype=torch.int64),
        lengths=torch.tensor([4], dtype=torch.int32),
    )

    def _run_verify(logits_cpu: torch.Tensor, *, limits=None, use_eos: bool = False):
        out = {}
        for dev in (device, torch.device("cpu")):
            t_d = DraftTreeBatch(
                tokens=tree_cpu.tokens.to(dev),
                parents=tree_cpu.parents.to(dev),
                depths=tree_cpu.depths.to(dev),
                positions=tree_cpu.positions.to(dev),
                lengths=tree_cpu.lengths.to(dev),
            )
            kw = {}
            if limits is not None:
                kw["token_limits"] = torch.tensor(
                    [limits], dtype=torch.int32, device=dev
                )
            if use_eos:
                kw["row_slot_ids"] = torch.tensor([0], dtype=torch.int32, device=dev)
                kw["eos_ids"] = torch.tensor([[eos_id]], dtype=torch.int64, device=dev)
                kw["eos_counts"] = torch.tensor([1], dtype=torch.int32, device=dev)
            res = sample_and_match_tree_verify(
                t_d,
                seeds=torch.tensor([123], dtype=torch.int64, device=dev),
                root_positions=torch.tensor([10], dtype=torch.int64, device=dev),
                active=torch.tensor([True], dtype=torch.bool, device=dev),
                target_logits=logits_cpu.to(dev),
                temperature=0.0,
                carry_block=8,
                mask_token_id=mask_id,
                **kw,
            )
            out[dev.type] = res
        assert torch.equal(out["cuda"].carry_src_rows.cpu(), out["cpu"].carry_src_rows)
        assert torch.equal(out["cuda"].path_len.cpu(), out["cpu"].path_len)
        return out["cuda"]

    # Case 1: Rejection at root (bonus=42 != child tokens 10, 11) -> carry_src_rows[0, 1:] MUST be ALL -1!
    l_rej0 = torch.full((1, 4, vocab), -20.0)
    l_rej0[0, 0, 42] = 20.0
    r_rej0 = _run_verify(l_rej0)
    assert int(r_rej0.path_len[0].item()) == 1
    assert r_rej0.carry_src_rows[0].cpu().tolist() == [-1] * 8

    # Case 2: Accept child 1 (tok=10), reject grandchild (bonus=43 != 20) -> carry_src_rows[0, 1:] MUST be ALL -1!
    l_rej1 = torch.full((1, 4, vocab), -20.0)
    l_rej1[0, 0, 10] = 20.0
    l_rej1[0, 1, 43] = 20.0
    r_rej1 = _run_verify(l_rej1)
    assert int(r_rej1.path_len[0].item()) == 2
    assert r_rej1.carry_src_rows[0].cpu().tolist() == [-1] * 8

    # Case 3: EOS emitted at node 1 -> even if a child has tok==eos_id, carry_src_rows[0, 1:] MUST be ALL -1!
    tree_eos = DraftTreeBatch(
        tokens=torch.tensor([[5, 10, 11, eos_id]], dtype=torch.int64, device=device),
        parents=tree_cpu.parents.to(device),
        depths=tree_cpu.depths.to(device),
        positions=tree_cpu.positions.to(device),
        lengths=tree_cpu.lengths.to(device),
    )
    l_eos = torch.full((1, 4, vocab), -20.0, device=device)
    l_eos[0, 0, 10] = 20.0
    l_eos[0, 1, eos_id] = 20.0
    r_eos = sample_and_match_tree_verify(
        tree_eos,
        seeds=torch.tensor([123], dtype=torch.int64, device=device),
        root_positions=torch.tensor([10], dtype=torch.int64, device=device),
        active=torch.tensor([True], dtype=torch.bool, device=device),
        target_logits=l_eos,
        temperature=0.0,
        row_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        eos_ids=torch.tensor([[eos_id]], dtype=torch.int64, device=device),
        eos_counts=torch.tensor([1], dtype=torch.int32, device=device),
        carry_block=8,
        mask_token_id=mask_id,
    )
    assert int(r_eos.path_len[0].item()) == 2
    assert r_eos.carry_src_rows[0].cpu().tolist() == [-1] * 8

    # Case 4: token_limits=1 truncation where child 1 MATCHES bonus=10 and child 3 MATCHES sampled[1]=20!
    l_lim = torch.full((1, 4, vocab), -20.0)
    l_lim[0, 0, 10] = 20.0
    l_lim[0, 1, 20] = 20.0
    l_lim[0, 3, 25] = 20.0
    r_lim = _run_verify(l_lim, limits=1)
    assert int(r_lim.path_len[0].item()) == 1
    assert r_lim.carry_src_rows[0].cpu().tolist() == [-1, 1, 3, -1, -1, -1, -1, -1]

    # Part B: PredictionCarryState.update defense-in-depth rejects mismatched verify_tokens and unverified linear shift!
    for dev in (device, torch.device("cpu")):
        carry_st = PredictionCarryState.allocate(
            slots=2, max_block=8, device=dev, topk=4, mask_id=mask_id
        )
        top_ids = torch.tensor(
            [[[1, 2, 3, 4], [11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34]]],
            dtype=torch.int32,
            device=dev,
        )
        top_probs = torch.full((1, 4, 4), 0.25, dtype=torch.float16, device=dev)
        slots = torch.tensor([0], dtype=torch.int32, device=dev)
        gens = torch.tensor([1], dtype=torch.int64, device=dev)
        act = torch.tensor([True], dtype=torch.bool, device=dev)
        bonus = torch.tensor([42], dtype=torch.int64, device=dev)
        bad_src = torch.tensor(
            [[-1, 1, 3, -1, -1, -1, -1, -1]], dtype=torch.int32, device=dev
        )
        # Mismatched verify_tokens (row 1 has tok=10 != bonus=42) -> pos 1..7 MUST all be mask_id!
        carry_st.update(
            top_ids,
            top_probs,
            bonus,
            slots,
            gens,
            act,
            starts=torch.tensor([10], dtype=torch.int64, device=dev),
            accepted_counts=torch.tensor([1], dtype=torch.int32, device=dev),
            carry_src_rows=bad_src,
            verify_tokens=torch.tensor(
                [[5, 10, 11, 20]], dtype=torch.int64, device=dev
            ),
        )
        assert int(carry_st.ids[0, 0, 0].item()) == 42
        assert bool((carry_st.ids[0, 1:] == mask_id).all())

        # Linear committed_count without verify_tokens refuses rejected row nc by default!
        carry_st.reset()
        carry_st.update(
            top_ids,
            top_probs,
            bonus,
            slots,
            gens,
            act,
            starts=torch.tensor([10], dtype=torch.int64, device=dev),
            committed_count=torch.tensor([1], dtype=torch.int32, device=dev),
        )
        assert int(carry_st.ids[0, 0, 0].item()) == 42
        assert bool((carry_st.ids[0, 1:] == mask_id).all())

    # Part C: carry_enabled=False + block_len=8 metadata defaults + CUDA-graph zero-diff parity.
    ckpt_v2 = tmp_path / "solodspark_meta"
    tree_head = TreeHead(
        embed_dim=64,
        hidden_dim=64,
        depth=8,
        num_candidates=8,
        rank=16,
        mlp_dim=32,
        mlp_layers=1,
        hidden_features=8,
    )
    embed_w = torch.randn((vocab, 64), dtype=torch.bfloat16, device=device)
    export_hyperflare_litetree(
        tree_head, ckpt_v2, target_embedding=embed_w.cpu(), update_manifest=False
    )
    (ckpt_v2 / "manifest.json").write_text(
        json.dumps({"carry_enabled": False, "block_len": 8, "passes": 1}),
        encoding="utf-8",
    )
    info_v2 = inspect_solodspark_checkpoint(ckpt_v2, verify_sha256=True)
    assert info_v2["carry_enabled"] is False
    assert info_v2["block_len"] == 8
    assert info_v2["passes"] == 1
    art_v2 = SoloDSparkArtifacts.load(ckpt_v2, device, expected_embedding=embed_w)
    assert (
        art_v2.carry_enabled is False and art_v2.block_len == 8 and art_v2.passes == 1
    )

    scorer_v2 = PreparedLiteTreeScorer(art_v2.litetree, embed_w)
    proj = torch.randn((64, vocab), dtype=torch.bfloat16, device=device) * 0.1

    class _Block8Draft:
        def __call__(self, meta, *, precomputed_embedding=None):
            assert precomputed_embedding is None, (
                "carry_enabled=False must skip blend_embeddings!"
            )
            # Verify clean [pending, noise, ..., noise] rows 1..7
            h = embed_w[meta.token_ids.clamp(0, vocab - 1)]
            return (h @ proj).contiguous(), None, {"normed_hidden": h.view(1, 8, 64)}

    class _Block8Dec:
        def __call__(self, meta, *, tree_parents=None, scratch_page_id=-1):
            h = embed_w[meta.token_ids.clamp(0, vocab - 1)]
            return h, (h @ proj).float().contiguous(), None, None

        def commit(self, counts, records, meta, *, accepted_path=None):
            return None

    round_c0 = SoloDSparkTreeRound(
        decoder=_Block8Dec(),
        draft=_Block8Draft(),
        context=None,
        litetree=scorer_v2,
        carry=None,
        carry_enabled=False,
        embed_weight=embed_w,
        batch=1,
        max_tree_budget=16,
        min_tree_budget=4,
        noise_token_id=mask_id,
    )
    dm_toks = torch.full((8,), mask_id, dtype=torch.int64, device=device)
    dm_toks[0] = 7
    dm8 = _build_metadata(
        token_ids=dm_toks,
        positions=torch.arange(16, 24, dtype=torch.int64, device=device),
        starts=torch.tensor([16], dtype=torch.int64, device=device),
        lengths=torch.tensor([8], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=device),
        max_query_tokens=8,
    )
    step_kw = dict(
        slots=torch.tensor([0], dtype=torch.int32, device=device),
        generations=torch.tensor([1], dtype=torch.int64, device=device),
        pending_tokens=torch.tensor([7], dtype=torch.int64, device=device),
        starts=torch.tensor([16], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        page_table=torch.zeros((1, 4), dtype=torch.int32, device=device),
        active=torch.tensor([True], dtype=torch.bool, device=device),
        seeds=torch.tensor([555], dtype=torch.int64, device=device),
        draft_metadata=dm8,
    )
    t_eager, v_eager = round_c0.run_step(**step_kw)
    assert v_eager.carry_top8_ids is None and v_eager.carry_top8_probs is None
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        t_g, v_g = round_c0.run_step(**step_kw)
    g0.replay()
    torch.cuda.synchronize()
    assert torch.equal(t_g.tokens, t_eager.tokens)
    assert torch.equal(v_g.emitted_tokens, v_eager.emitted_tokens)


# ---------------------------------------------------------------------------
# 12. Dynamic V* in {4, 6, 8, 16} + Unhedged Sizing + Pipelined mla_wo GlobalKV
# ---------------------------------------------------------------------------


def test_dynamic_v_star_4_6_8_16_and_pipelined_mla_wo_global_kv_indices():
    """Verify V* selects every width in {4, 6, 8, 16}, uses unhedged sizing_scores, and mla_wo populates GlobalKVIndexState."""
    assert DEFAULT_COST_OPTIMAL_WIDTHS == (4, 6, 8, 16)
    assert DEFAULT_SM120_TP4_COST_MS == (5.66, 6.55, 7.56, 10.95)

    depth, k = 15, 8
    nslot = k + 1
    ids = (
        torch.arange(1, k + 1, dtype=torch.int64)
        .view(1, 1, k)
        .expand(4, depth, k)
        .contiguous()
    )
    roots = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
    starts = torch.tensor([10, 20, 30, 40], dtype=torch.int64)

    def make_chain_scores(step_probs: list[float]) -> torch.Tensor:
        slab = torch.full((depth, nslot, k), -12.0, dtype=torch.float32)
        for d in range(depth):
            p = step_probs[d]
            slab[d, :, 0] = float(torch.tensor(p).log())
            rem = max(1e-6, (1.0 - p) / (k - 1))
            slab[d, :, 1:] = float(torch.tensor(rem).log())
        return slab

    s4 = make_chain_scores([0.25, 0.20, 0.15] + [0.05] * (depth - 3))
    s6 = make_chain_scores([0.92, 0.90, 0.88, 0.85, 0.82] + [0.05] * (depth - 5))
    s8 = make_chain_scores(
        [0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.75] + [0.08] * (depth - 7)
    )
    s16 = make_chain_scores([0.97] * depth)
    scores_cpu = torch.stack((s4, s6, s8, s16), dim=0)

    devs = [torch.device("cpu")]
    if os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    for dev in devs:
        tree = build_best_first_trees_batched(
            scores_cpu.to(dev),
            ids.to(dev),
            roots.to(dev),
            starts.to(dev),
            max_budget=16,
            candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
            cost_ms=DEFAULT_SM120_TP4_COST_MS,
        )
        assert tree.selected_budget.cpu().tolist() == [4, 6, 8, 16]
        assert tree.lengths.cpu().tolist() == [4, 6, 8, 16]

        # Even if build scores are shifted by large positive Gumbel noise (+5.0), sizing_scores preserves V*!
        tree_hedged = build_best_first_trees_batched(
            (scores_cpu + 5.0).to(dev),
            ids.to(dev),
            roots.to(dev),
            starts.to(dev),
            max_budget=16,
            sizing_scores=scores_cpu.to(dev),
            candidate_widths=DEFAULT_COST_OPTIMAL_WIDTHS,
            cost_ms=DEFAULT_SM120_TP4_COST_MS,
        )
        assert tree_hedged.selected_budget.cpu().tolist() == [4, 6, 8, 16]

    # Verify PreparedLayer.__call__ pipelined_attn == "mla_wo" copies layer-36 selection into committed_selected_out!
    expected_sel = torch.arange(4 * 512, dtype=torch.int32).view(4, 512)
    committed_out = torch.full((4, 512), -1, dtype=torch.int32)
    layer_stub = PreparedLayer.__new__(PreparedLayer)
    layer_stub.row_shard_dma = False
    layer_stub.row_shard_roce = False
    layer_stub.engram = None
    layer_stub.half_tokens = 2
    layer_stub.pipelined_attn = "mla_wo"
    layer_stub.pipelined_attn_hc = False
    layer_stub.pipelined_ffn = True
    layer_stub.defer_mlp_b = False
    layer_stub.has_image_mask = False
    layer_stub.steering = None
    layer_stub.post = None
    layer_stub.split_mhc = False
    layer_stub.has_valid_tokens = False
    layer_stub.attention_hc = lambda x, pre_mix=None, pre_out=None: (
        x,
        torch.zeros(4, 4),
        torch.zeros(4, 4, 4),
        x[:, 0, :],
    )
    layer_stub.attention = SimpleNamespace(
        mode="prefill",
        run_prefix=lambda norm, meta, sel, indices=None, window_cache=None: (
            norm,
            None,
            None,
            (expected_sel, None, None),
            None,
            None,
        ),
        run_mla_wo_half=lambda ps, meta, indices=None, half_idx=0, pad_rows=None: ps[0][
            half_idx * 2 : (half_idx + 1) * 2
        ],
        commit=lambda lengths, records, meta: None,
    )
    _noop_cr = SimpleNamespace(
        start=lambda out_a, dependencies=(), anchors=(): out_a,
        finish=lambda p, out_b: p,
    )
    layer_stub.cr_att_0 = _noop_cr
    layer_stub.cr_att_1 = _noop_cr
    layer_stub.cr_mlp_0 = _noop_cr
    layer_stub.cr_mlp_1 = _noop_cr
    layer_stub.ffn_hc = lambda att, res, post, comb, pre_mix=None, pre_out=None: (
        res,
        post,
        comb,
        att,
    )
    layer_stub.router_projection = lambda x: torch.zeros((x.shape[0], 8))
    layer_stub.router = lambda logits, image_mask=None: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int64),
        weights=torch.ones((logits.shape[0], 2)),
        selected_logits=None,
    )
    layer_stub.experts = (
        lambda x, ids, w, router_logits=None, selected_logits=None, image_mask=None: x
    )
    layer_stub.shared = lambda x: torch.zeros_like(x)
    meta_stub = SimpleNamespace(lengths=torch.tensor([4], dtype=torch.int32))
    layer_stub(
        (torch.zeros((4, 4, 8)),),
        torch.zeros((4, 4)),
        meta_stub,
        None,
        (torch.full((4, 512), -1, dtype=torch.int32), None, None),
        committed_selected_out=committed_out,
    )
    assert torch.equal(committed_out, expected_sel)


# ---------------------------------------------------------------------------
# 13. Merged MTP Checkpoint Schema Load & Chain Mode Validation
# ---------------------------------------------------------------------------


def test_real_mtp_merged_schema_and_chain_mode_cuda(tmp_path):
    """Load real mtp_merged.safetensors through DeepSeekWeightLoader + DSparkWeights with 0 skipped keys."""
    base_dir = _require_real_ckpt()
    ckpt_parent = _require_solodspark_ckpt()
    from hyperflare_recipes.recipes.deepseek41.solodspark_weights import (
        resolve_mtp_merged_dir,
    )

    ckpt_merged = resolve_mtp_merged_dir(ckpt_parent)
    if ckpt_merged is None or not (ckpt_merged / "mtp_merged.safetensors").is_file():
        pytest.skip(f"mtp_merged.safetensors not found under {ckpt_parent}")

    from ignition.parameters import ParameterContext, SpeculationParameters
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DeepSeekWeightLoader,
        DSparkWeights,
    )

    # 1. Inspect both flat and nested merged MTP checkpoint layouts with SHA-256 verification.
    for ckpt_dir in (ckpt_merged, ckpt_parent):
        info = inspect_solodspark_checkpoint(
            ckpt_dir, verify_sha256=True, require_litetree=False
        )
        assert info["has_mtp_merged"] is True
        assert info["has_global_kv_tap"] is True
        assert info["carry_enabled"] is False
        assert len((info["merge_manifest"] or {}).get("merged_modules", ())) == 13

    # 2. Validate CLI dspark d5/d7 chain mode with --solodspark-checkpoint + block_len=8 propagation.
    chain_meta_dir = tmp_path / "solodspark_chain_meta"
    chain_meta_dir.mkdir()
    os.symlink(
        ckpt_merged / "mtp_merged.safetensors",
        chain_meta_dir / "mtp_merged.safetensors",
    )
    os.symlink(
        ckpt_merged / "merge_manifest.json", chain_meta_dir / "merge_manifest.json"
    )
    (chain_meta_dir / "manifest.json").write_text(
        json.dumps({"carry_enabled": False, "block_len": 8, "passes": 1}),
        encoding="utf-8",
    )
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=None,
        gpus=(),
        world_size=4,
        explicit_flags=frozenset(),
    )
    for d_tok in (5, 7):
        params_chain = type(RECIPE.parameters)(
            speculation=SpeculationParameters(
                method="dspark",
                draft_tokens=d_tok,
                packed_verification=True,
                draft_prefix_selection="gpu",
            ),
            solodspark_checkpoint=str(chain_meta_dir),
        )
        params_chain.validate(ctx)
        resolved = params_chain.adjust_resolved(params_chain, ctx)
        assert (
            resolved.draft_quantization.draft_head_quantization is None
        )  # shared native BF16 head.weight!
        cfg_chain = PreparationConfig(parameters=resolved)
        assert cfg_chain.draft_tokens == d_tok
        assert cfg_chain.solodspark_block_len == 8
        assert cfg_chain.draft_block_size == d_tok
        assert use_tree_speculation_for_batch(cfg_chain.speculative_method, 1) is False

    # 3. Load REAL mtp_merged.safetensors through DeepSeekWeightLoader + DSparkWeights.load on CUDA (TP4 shard 0).
    device = torch.device("cuda:0")
    manifest = inspect_indexed_checkpoint(base_dir)
    shard = TensorParallelShard(rank=0, world_size=4)
    for vp in (True, False):
        with DeepSeekWeightLoader(
            manifest,
            device,
            shard=shard,
            dspark=True,
            solodspark_checkpoint=ckpt_parent,
        ) as loader:
            # All 7 GlobalKVTap tensors and all 13 merged modules must be present in loader._sources!
            for s in (
                "in_norm.weight",
                "q_down.weight",
                "q_norm.weight",
                "q_up.weight",
                "attn_sink",
                "o_down.weight",
                "o_up.weight",
            ):
                assert f"mtp.2.global_kv_tap.{s}" in loader._sources
            draft_w = DSparkWeights.load(
                loader, confidence=True, vocabulary_parallel_sampling=vp
            )
            assert len(draft_w.layers) == 3
            assert draft_w.global_kv_tap is not None
            assert draft_w.global_kv_tap.parameter_count == 6_821_136
            assert draft_w.global_kv_tap.kv_source_layer == 20
            assert draft_w.global_kv_tap.index_source_layer == 36
            assert draft_w.markov_embedding.dtype == torch.bfloat16
            assert tuple(draft_w.markov_embedding.shape) == (129280, 256)
            assert draft_w.markov_head.dtype == torch.bfloat16
            assert tuple(draft_w.markov_head.shape) == (
                (32320, 256) if vp else (129280, 256)
            )
            assert (
                draft_w.confidence_head is not None
                and draft_w.confidence_head.dtype == torch.bfloat16
            )
            del draft_w
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 14. Vocabulary-Parallel Exact Tree Verification & Sharded Markov Shortlists
# ---------------------------------------------------------------------------


def _make_barrier_gather_fns(world: int):
    """Create exact multi-thread barrier all-gather callbacks simulating TP ranks on one GPU."""
    import threading

    barrier = threading.Barrier(world)
    slots: list[torch.Tensor | None] = [None] * world

    def make_rank_fns(rank: int):
        def gather_fn(
            src: torch.Tensor,
            output: torch.Tensor | None = None,
            gate: torch.Tensor | None = None,
        ):
            if gate is not None:
                torch.cuda.current_stream().synchronize()
                if int(gate[0].item()) == 0:
                    return (
                        src.new_zeros((src.shape[0], src.shape[1] * world))
                        if output is None
                        else output
                    )
            torch.cuda.current_stream().synchronize()
            slots[rank] = src.contiguous()
            barrier.wait()
            cat = torch.cat(slots, dim=1)
            if output is not None:
                output.copy_(cat)
                res = output
            else:
                res = cat.clone()
            torch.cuda.current_stream().synchronize()
            barrier.wait()
            return res

        return gather_fn

    return [make_rank_fns(r) for r in range(world)]


def _full_vocab_filtered_reference(
    tree: DraftTreeBatch,
    full_logits: torch.Tensor,
    *,
    seeds: torch.Tensor,
    root_positions: torch.Tensor,
    active: torch.Tensor,
    requests: DeviceRequestState,
    slots: torch.Tensor,
    apply_filters: bool,
    token_limits: torch.Tensor | None = None,
) -> TreeVerificationResult:
    """Exact full-vocabulary reference applying penalties, grammar, top_k/top_p/min_p, and Gumbel-Max."""

    batch, nodes, vocab = full_logits.shape
    device = full_logits.device
    sampled = torch.zeros((batch, nodes), dtype=torch.int64, device=device)
    dist_ok = torch.ones((batch,), dtype=torch.bool, device=device)
    tok_grid = torch.arange(vocab, dtype=torch.int64)

    for b in range(batch):
        if not bool(active[b].item()):
            continue
        slot = int(slots[b].item())
        temp = float(requests.parameters[slot, 0].item())
        top_p = float(requests.parameters[slot, 1].item())
        min_p = float(requests.parameters[slot, 2].item())
        rep = float(requests.parameters[slot, 3].item())
        pres = float(requests.parameters[slot, 4].item())
        freq = float(requests.parameters[slot, 5].item())
        top_k = int(requests.top_k[slot].item())
        gram_en = int(requests.grammar_enabled[slot].item()) != 0
        seed_b = int(seeds[b].item())
        rpos_b = int(root_positions[b].item())

        for n in range(nodes):
            depth = int(tree.depths[b, n].item())
            if depth < 0:
                continue
            z = full_logits[b, n].detach().cpu().float().clone()
            if rep != 1.0 or pres != 0.0 or freq != 0.0:
                cnt = requests.histogram[slot].detach().cpu().to(torch.int32).clone()
                cur = n
                while cur > 0:
                    anc = int(tree.tokens[b, cur].item())
                    if 0 <= anc < vocab:
                        cnt[anc] += 1
                    cur = int(tree.parents[b, cur].item())
                z = torch.where(cnt > 0, torch.where(z > 0.0, z / rep, z * rep), z)
                z = z - (cnt > 0).float() * pres - cnt.float() * freq
            if temp > 0.0:
                z = z / temp
            if gram_en:
                gm = requests.grammar_mask[slot].detach().cpu()
                words = gm[tok_grid // 32]
                allowed = ((words >> (tok_grid % 32)) & 1) != 0
                z = torch.where(allowed, z, torch.full_like(z, -float("inf")))

            if apply_filters and temp > 0.0:
                if 0 < top_k < vocab:
                    kth = torch.topk(z, top_k).values[-1]
                    z = torch.where(z >= kth, z, torch.full_like(z, -float("inf")))
                if top_p == 0.0:
                    mx = z.max()
                    z = torch.where(z == mx, z, torch.full_like(z, -float("inf")))
                elif 0.0 < top_p < 1.0:
                    z64 = z.double()
                    mx64 = z64.max()
                    w64 = torch.exp(z64 - mx64)
                    sorted_z, order = torch.sort(z, descending=True)
                    sorted_w = w64[order]
                    total_w = sorted_w.sum()
                    cum_w = torch.cumsum(sorted_w, dim=0)
                    # Keep prefix up to first token crossing top_p * total_w, plus all ties at that cutoff.
                    hit = torch.nonzero(cum_w >= top_p * total_w, as_tuple=False)
                    cut_idx = int(hit[0].item()) if hit.numel() > 0 else vocab - 1
                    cutoff = sorted_z[cut_idx]
                    z = torch.where(z >= cutoff, z, torch.full_like(z, -float("inf")))
                if min_p > 0.0:
                    z64 = z.double()
                    mx64 = z64.max()
                    z = torch.where(
                        torch.exp(z64 - mx64) >= min_p,
                        z,
                        torch.full_like(z, -float("inf")),
                    )

            if temp > 0.0 and seed_b >= 0:
                pos = rpos_b + depth + 1
                g = gumbel32_cpu(
                    torch.tensor(seed_b, dtype=torch.int64),
                    torch.tensor(pos, dtype=torch.int64),
                    tok_grid,
                )
                sc = torch.where(
                    torch.isfinite(z), z + g, torch.full_like(z, -float("inf"))
                )
            else:
                sc = z
            sampled[b, n] = int(sc.argmax().item())

    return _run_tree_walk_accept(
        tree,
        sampled_tokens=sampled,
        active=active,
        token_limits=token_limits,
        row_slot_ids=slots,
        eos_ids=requests.eos_token_ids,
        eos_counts=requests.eos_count,
        carry_block=1,
        dist_valid=dist_ok,
    )


def test_vp_tree_verifier_bit_exact_parity_tp4_and_filters():
    """Verify BIT-EXACT parity of 4-rank VP tree verification vs full-vocab across T, top_p, top_k, min_p, penalties."""
    _require_cuda()
    import concurrent.futures
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    world = 4
    vocab = 129280
    local_v = vocab // world
    batch, nodes = 2, 8

    # Tree with branching + depth up to 4 on batch 0 and depth 3 on batch 1.
    tokens = torch.tensor(
        [
            [100, 32325, 64650, 96970, 500, 32400, 64700, 97000],
            [200, 1000, 40000, 70000, 100000, 0, 0, 0],
        ],
        dtype=torch.int64,
        device=device,
    )
    parents = torch.tensor(
        [[-1, 0, 0, 1, 1, 2, 3, 4], [-1, 0, 0, 1, 2, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    depths = torch.tensor(
        [[0, 1, 1, 2, 2, 2, 3, 3], [0, 1, 1, 2, 2, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    starts = torch.tensor([42, 128], dtype=torch.int64, device=device)
    positions = torch.where(
        depths >= 0,
        starts[:, None] + depths.to(torch.int64),
        torch.full_like(tokens, -1),
    )
    lengths = torch.tensor([8, 5], dtype=torch.int32, device=device)
    tree = DraftTreeBatch(
        tokens=tokens,
        parents=parents,
        depths=depths,
        positions=positions,
        lengths=lengths,
    )

    torch.manual_seed(20261215)
    full_logits = (
        torch.randn((batch, nodes, vocab), dtype=torch.float32, device=device) * 2.0
    )
    # Plant high logits on cross-rank tree children so paths branch across all 4 TP shards!
    for b_i in range(batch):
        for u in range(1, int(lengths[b_i].item())):
            p = int(parents[b_i, u].item())
            t_id = int(tokens[b_i, u].item())
            full_logits[b_i, p, t_id] = 14.0 if u % 2 == 1 else 13.5

    seeds = torch.tensor([987654321, 123456789], dtype=torch.int64, device=device)
    token_limits = torch.tensor([8, 4], dtype=torch.int32, device=device)

    scenarios = [
        # (name, temp, top_p, min_p, top_k, rep, apply_filters, active_mask)
        ("T1.0_topP1.0_fast", 1.0, 1.0, 0.0, -1, 1.0, False, [True, True]),
        ("T1.0_topP1.0_filt", 1.0, 1.0, 0.0, -1, 1.0, True, [True, True]),
        ("T1.0_topP0.95", 1.0, 0.95, 0.0, -1, 1.0, True, [True, True]),
        ("T0.6_topP0.90", 0.6, 0.90, 0.0, -1, 1.0, True, [True, True]),
        ("T0.0_greedy_fast", 0.0, 1.0, 0.0, -1, 1.0, False, [True, True]),
        ("T0.0_greedy_filt", 0.0, 1.0, 0.0, -1, 1.0, True, [True, True]),
        ("T1.0_rep1.1_padded", 1.0, 1.0, 0.0, -1, 1.1, False, [True, False]),
        ("T0.8_topK50_minP0.05", 0.8, 0.95, 0.05, 50, 1.05, True, [True, True]),
    ]

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    requests.histogram[0, 32325] = 3
    requests.histogram[0, 96970] = 2
    requests.eos_token_ids[0, 0] = 97000
    requests.eos_count[0] = 1

    for sc_name, temp, top_p, min_p, top_k, rep, apply_filters, act_list in scenarios:
        requests.parameters.zero_()
        requests.parameters[:, 0] = temp
        requests.parameters[:, 1] = top_p
        requests.parameters[:, 2] = min_p
        requests.parameters[:, 3] = rep
        requests.top_k.fill_(top_k)
        active = torch.tensor(act_list, dtype=torch.bool, device=device)

        ref = _full_vocab_filtered_reference(
            tree,
            full_logits,
            seeds=seeds,
            root_positions=starts,
            active=active,
            requests=requests,
            slots=slots,
            apply_filters=apply_filters,
            token_limits=token_limits,
        )
        # Also verify against full-vocab Triton sample_and_match_tree_verify when unfiltered & neutral!
        if not apply_filters and rep == 1.0:
            triton_ref = sample_and_match_tree_verify(
                tree,
                seeds=seeds,
                root_positions=starts,
                active=active,
                target_logits=full_logits,
                temperature=temp,
                token_limits=token_limits,
                row_slot_ids=slots,
                eos_ids=requests.eos_token_ids,
                eos_counts=requests.eos_count,
                carry_block=1,
                compute_carry_top8=False,
            )
            assert torch.equal(triton_ref.emitted_tokens, ref.emitted_tokens), (
                f"{sc_name}: triton ref mismatch"
            )
            assert torch.equal(triton_ref.path_nodes, ref.path_nodes), (
                f"{sc_name}: triton path mismatch"
            )

        gather_fns = _make_barrier_gather_fns(world)
        verifiers = [
            PreparedVPTreeVerifier(
                batch=batch,
                nodes=nodes,
                local_vocab=local_v,
                vocab_size=vocab,
                start=r * local_v,
                world_size=world,
                device=device,
                requests=requests,
                apply_filters=apply_filters,
                gather_fn=gather_fns[r],
                filter_gather_fn=gather_fns[r],
            )
            for r in range(world)
        ]

        def _run_rank(r: int):
            shard_logits = full_logits[
                :, :, r * local_v : (r + 1) * local_v
            ].contiguous()
            return verifiers[r](
                tree,
                shard_logits,
                seeds=seeds,
                root_positions=starts,
                active=active,
                slots=slots,
                temperature=temp,
                token_limits=token_limits,
                eos_ids=requests.eos_token_ids,
                eos_counts=requests.eos_count,
                carry_block=1,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
            results = list(ex.map(_run_rank, range(world)))

        for r, res in enumerate(results):
            assert torch.equal(res.path_len, ref.path_len), (
                f"{sc_name} rank {r}: path_len mismatch"
            )
            assert torch.equal(res.path_nodes, ref.path_nodes), (
                f"{sc_name} rank {r}: path_nodes mismatch"
            )
            assert torch.equal(res.emitted_tokens, ref.emitted_tokens), (
                f"{sc_name} rank {r}: emitted mismatch"
            )
            assert torch.equal(res.bonus_tokens, ref.bonus_tokens), (
                f"{sc_name} rank {r}: bonus mismatch"
            )
            assert torch.equal(
                res.acceptance.offered_drafts, ref.acceptance.offered_drafts
            ), f"{sc_name} rank {r}: offered"
            assert torch.equal(
                res.acceptance.accepted_drafts, ref.acceptance.accepted_drafts
            ), f"{sc_name} rank {r}: accepted"
            assert torch.equal(res.acceptance.survival, ref.acceptance.survival), (
                f"{sc_name} rank {r}: survival mismatch"
            )
            assert torch.equal(res.acceptance.valid, ref.acceptance.valid), (
                f"{sc_name} rank {r}: valid mismatch"
            )

    # Verify compile_forward + CUDA graph capture/replay (0 allocations on replay).
    requests.parameters[:, 0] = 1.0
    requests.parameters[:, 1] = 1.0
    requests.parameters[:, 2] = 0.0
    requests.parameters[:, 3] = 1.0
    requests.top_k.fill_(-1)
    active_all = torch.tensor([True, True], dtype=torch.bool, device=device)
    v_single = PreparedVPTreeVerifier(
        batch=batch,
        nodes=nodes,
        local_vocab=vocab,
        vocab_size=vocab,
        start=0,
        world_size=1,
        device=device,
        requests=requests,
        apply_filters=False,
    )
    compiled_v = compile_forward(
        lambda: (
            v_single(
                tree,
                full_logits,
                seeds=seeds,
                root_positions=starts,
                active=active_all,
                slots=slots,
                temperature=1.0,
                token_limits=token_limits,
                eos_ids=requests.eos_token_ids,
                eos_counts=requests.eos_count,
                carry_block=1,
            ).emitted_tokens
        )
    )
    out_eager = compiled_v().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = compiled_v()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    assert torch.equal(out_g, out_eager)
    graph.reset()


def test_vp_markov_shortlists_bit_exact_parity_tp4_fp8_and_bf16():
    """Verify exact top-20 IDs & log-probs of 4-rank VP fused sharded Markov shortlists vs full-vocab reference."""
    _require_cuda()
    import concurrent.futures
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    world = 4
    vocab = 129280
    local_v = vocab // world
    rank_dim = 256
    depth = 7
    top_k = 20

    torch.manual_seed(4102026)
    mk_embed = (
        (torch.randn((vocab, rank_dim), device=device) * 0.15)
        .to(torch.bfloat16)
        .contiguous()
    )
    mk_head_bf16 = (
        (torch.randn((vocab, rank_dim), device=device) * 0.15)
        .to(torch.bfloat16)
        .contiguous()
    )
    mk_head_fp8 = fp8_markov_head(mk_head_bf16)

    for batch in (1, 2):
        base_logits = (
            (torch.randn((batch, depth, vocab), device=device) * 2.0)
            .to(torch.bfloat16)
            .contiguous()
        )
        # Plant sharp peaks spanning all 4 ranks AND plant huge logit on noise_token_id to verify masking!
        for b_i in range(batch):
            for d_i in range(depth):
                base_logits[b_i, d_i, DSPARK_NOISE_TOKEN_ID] = 50.0
                for p_idx, tok_id in enumerate(
                    (10 + d_i, 32330 + d_i, 64660 + d_i, 96990 + d_i, 120000 - d_i)
                ):
                    base_logits[b_i, d_i, tok_id] = 16.0 - p_idx * 0.7
        roots = torch.tensor([1234, 5678][:batch], dtype=torch.int64, device=device)

        for head_kind, full_head, temp in (
            ("fp8_T1.0", mk_head_fp8, 1.0),
            (
                "fp8_T0.6",
                mk_head_fp8,
                torch.tensor([0.6, 0.8][:batch], dtype=torch.float32, device=device),
            ),
            ("bf16_T1.0", mk_head_bf16, 1.0),
            ("none_T1.0", None, 1.0),
        ):
            if full_head is not None:
                if isinstance(full_head, torch.Tensor):

                    def mk_ref_fn(toks, e=mk_embed, h=full_head):
                        return F.linear(
                            F.embedding(toks.to(torch.int64), e).float(), h.float()
                        )
                else:
                    mk_ref_fn = make_markov_logits_fn(mk_embed, full_head)
                ref_lp, ref_ids = build_markov_coupled_shortlists(
                    base_logits,
                    roots,
                    top_k=top_k,
                    markov_root_fn=mk_ref_fn,
                    noise_token_id=DSPARK_NOISE_TOKEN_ID,
                    parent_mix_k=1,
                    temperatures=temp,
                )
            else:
                z = base_logits.float().clone()
                z[:, :, DSPARK_NOISE_TOKEN_ID] = -float("inf")
                lp_full = F.log_softmax(z, dim=-1)
                # Deterministic lowest-token-ID tie-breaking (torch.topk tie order on CUDA is unspecified).
                bits = z.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                s32 = torch.where(bits >= 0x80000000, bits - 0x100000000, bits)
                ord_u = (
                    torch.where(s32 >= 0, s32 ^ 0x80000000, s32 ^ 0xFFFFFFFF)
                    & 0xFFFFFFFF
                )
                gids = torch.arange(vocab, device=device, dtype=torch.int64)[
                    None, None, :
                ]
                keys = (ord_u << 31) | (0x7FFFFFFF - gids)
                top_k_keys = torch.topk(keys, k=top_k, dim=-1).values
                ref_ids = (0x7FFFFFFF - (top_k_keys & 0x7FFFFFFF)).to(torch.int64)
                ref_lp = lp_full.gather(-1, ref_ids)

            gather_fns = _make_barrier_gather_fns(world)
            builders = []
            for r in range(world):
                if full_head is None:
                    h_shard = None
                elif isinstance(full_head, torch.Tensor):
                    h_shard = full_head[r * local_v : (r + 1) * local_v].contiguous()
                else:
                    from hyperflare_recipes.components.markov_sampling import (
                        RowScaledFP8MarkovWeight,
                    )

                    h_shard = RowScaledFP8MarkovWeight(
                        full_head.values[r * local_v : (r + 1) * local_v].contiguous(),
                        full_head.scale[r * local_v : (r + 1) * local_v].contiguous(),
                    )
                builders.append(
                    PreparedVPMarkovShortlists(
                        batch=batch,
                        depth=depth,
                        local_vocab=local_v,
                        vocab_size=vocab,
                        top_k=top_k,
                        start=r * local_v,
                        world_size=world,
                        device=device,
                        markov_embed=mk_embed if h_shard is not None else None,
                        markov_head=h_shard,
                        noise_token_id=DSPARK_NOISE_TOKEN_ID,
                        parent_mix_k=1,
                        gather_fn=gather_fns[r],
                    )
                )

            def _run_rank(r: int):
                shard_b = base_logits[
                    :, :, r * local_v : (r + 1) * local_v
                ].contiguous()
                return builders[r](shard_b, roots, temperatures=temp)

            with concurrent.futures.ThreadPoolExecutor(max_workers=world) as ex:
                outs = list(ex.map(_run_rank, range(world)))

            for r, (got_lp, got_ids) in enumerate(outs):
                assert not bool((got_ids == DSPARK_NOISE_TOKEN_ID).any().item()), (
                    f"{head_kind}: noise token leaked"
                )
                assert torch.equal(got_ids, ref_ids), (
                    f"B={batch} {head_kind} rank {r}: top-20 IDs mismatch!"
                )
                max_lp_err = (got_lp - ref_lp).abs().max().item()
                assert max_lp_err < 1e-4, (
                    f"B={batch} {head_kind} rank {r}: logp err {max_lp_err}"
                )

    # Verify compile_forward + CUDA graph capture/replay (0 allocations on replay).
    b1_logits = (
        (torch.randn((1, depth, vocab), device=device) * 2.0)
        .to(torch.bfloat16)
        .contiguous()
    )
    b1_roots = torch.tensor([42], dtype=torch.int64, device=device)
    s_single = PreparedVPMarkovShortlists(
        batch=1,
        depth=depth,
        local_vocab=vocab,
        vocab_size=vocab,
        top_k=top_k,
        start=0,
        world_size=1,
        device=device,
        markov_embed=mk_embed,
        markov_head=mk_head_fp8,
        noise_token_id=DSPARK_NOISE_TOKEN_ID,
    )
    compiled_s = compile_forward(lambda: s_single(b1_logits, b1_roots))
    lp_e, id_e = compiled_s()
    lp_e, id_e = lp_e.clone(), id_e.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lp_g, id_g = compiled_s()
    allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
    assert torch.equal(id_g, id_e)
    torch.testing.assert_close(lp_g, lp_e, atol=0.0, rtol=0.0)
    graph.reset()


def test_solodspark_adaptive_widths_catalog_and_confidence_monotonicity(monkeypatch):
    """Verify hybrid narrow-chain + wide-tree catalog registration, draft tap gating, and depth-survival confidence."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        _prepare_draft,
        _speculative_packed_graph_count,
    )
    from hyperflare_recipes.recipes.deepseek41.solodspark import (
        SOLODSPARK_B1_BRIDGE_CHAIN_WIDTHS,
        SOLODSPARK_NARROW_CHAIN_WIDTHS,
        SOLODSPARK_TREE_WIDTHS,
        _expand_token_page_table,
    )

    assert SOLODSPARK_NARROW_CHAIN_WIDTHS == (2, 3)
    assert SOLODSPARK_B1_BRIDGE_CHAIN_WIDTHS == (4, 5)
    assert SOLODSPARK_TREE_WIDTHS == (6, 8)

    # Zero-copy B=1 page table view vs contiguous B>1 expansion.
    pt1 = torch.arange(8, dtype=torch.int32).view(1, 8)
    tpt1 = _expand_token_page_table(pt1, 1, 8)
    assert (
        tpt1.shape == (8, 8)
        and tpt1.stride() == (0, 1)
        and tpt1.data_ptr() == pt1.data_ptr()
    )
    pt2 = torch.arange(16, dtype=torch.int32).view(2, 8)
    tpt2 = _expand_token_page_table(pt2, 2, 8)
    assert tpt2.shape == (16, 8) and tpt2.is_contiguous() and tpt2.stride() == (8, 1)

    # Verify _prepare_draft disables GlobalKVTap for B >= 16 and keeps it enabled for B <= 8.
    captured_tap_flags: dict[int, bool] = {}

    def _fake_prepared_draft(*args, use_global_kv_tap=True, **kwargs):
        b_cnt = int(args[2].starts.numel())
        captured_tap_flags[b_cnt] = bool(use_global_kv_tap)
        return SimpleNamespace(batch=b_cnt, use_global_kv_tap=bool(use_global_kv_tap))

    with monkeypatch.context() as mp:
        mp.setattr(
            "hyperflare_recipes.recipes.deepseek41.bootstrap.PreparedDraft",
            _fake_prepared_draft,
        )
        for b_cnt in (1, 2, 4, 8, 16, 32, 64):
            md = SimpleNamespace(starts=torch.zeros((b_cnt,), dtype=torch.int64))
            _prepare_draft(
                object(), object(), md, object(), draft_vocabulary_runtime=None
            )
    for b_cnt in (1, 2, 4, 8):
        assert captured_tap_flags[b_cnt] is True
    for b_cnt in (16, 32, 64):
        assert captured_tap_flags[b_cnt] is False

    registered_trees: list[tuple[int, int, int | None, object, object]] = []
    registered_proposals: list[tuple[int, int, object]] = []

    class _FakePacked:
        def __init__(self, source, target, *a, **kw):
            self.source = source
            self.target = target

    class _FakeProposal:
        def __init__(self, owner, batch, width, name, **kw):
            self.batch = batch
            self.width = width
            self.name = name
            self.kw = kw
            self.draft = object() if kw.get("proposal_only") else None

        def prepare(self):
            if self.kw.get("proposal_only"):
                registered_proposals.append(
                    (self.batch, self.width, self.kw.get("draft_backbone"))
                )

    monkeypatch.setattr(
        "hyperflare_recipes.components.parallel_draft.PreparedParallelDraftRound",
        _FakeProposal,
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.packed_speculation.PreparedPackedSpeculativeRound",
        _FakePacked,
    )

    def _fake_prepare(self):
        self.draft_op = (
            object()
            if self.shared_draft_backbone is None
            else ("sliced", self.shared_draft_backbone, self.max_tree_budget)
        )
        self.litetree_scorer = (
            object() if self.shared_litetree is None else self.shared_litetree
        )
        self.vp_shortlist_gather = (
            object()
            if self.shared_vp_shortlist_gather is None
            else self.shared_vp_shortlist_gather
        )
        registered_trees.append(
            (
                self.batch,
                self.max_tree_budget,
                self.draft_block_size,
                self.shared_draft_backbone,
                self.shared_vp_shortlist_gather,
            )
        )

    monkeypatch.setattr(PreparedSoloDSparkHeliosRound, "prepare", _fake_prepare)
    mock_cfg = SimpleNamespace(
        speculative_shapes=((4, 1), (2, 1), (1, 1)),
        packed_speculative_shapes=((4, 16), (2, 16), (1, 8)),
        speculative_widths=(1, 8),
        draft_tokens=7,
        solodspark_block_len=8,
        max_active=4,
        request_capacity=4,
        completion_token_capacity=16,
        speculative_method="solodspark",
        is_solodspark=True,
        is_dfly2=False,
    )
    added = []
    _prepare_speculation_catalog(
        mock_cfg,
        speculation=object(),
        add=lambda name, fwd, kind, batch, width, inputs, **kw: added.append(
            (name, fwd, batch, width, kw)
        ),
        buffers={},
        forward_inputs=("token_ids", "query_lengths"),
        host_allocate=lambda name, shape, dtype: SimpleNamespace(
            device_view=torch.zeros(shape, dtype=dtype),
            host_view=torch.zeros(shape, dtype=dtype),
        ),
        device=torch.device("cpu"),
    )
    packed_added = [entry for entry in added if entry[3] > 1]
    assert len(packed_added) == _speculative_packed_graph_count(
        mock_cfg, has_litetree=True
    )
    for batch_chk in (1, 2):
        tree_entries = [
            (w, kw["draft_tokens"], kw["packed_tokens"])
            for _, fwd, b, w, kw in packed_added
            if b == batch_chk and isinstance(fwd, PreparedSoloDSparkHeliosRound)
        ]
        assert sorted(tree_entries) == [(w, w - 1, batch_chk * w) for w in (6, 8)]
        narrow_entries = [
            (w, kw["draft_tokens"], kw["packed_tokens"])
            for _, fwd, b, w, kw in packed_added
            if b == batch_chk and isinstance(fwd, _FakePacked)
        ]
        expected_narrow_widths = (2, 3, 4, 5) if batch_chk == 1 else (2, 3)
        assert sorted(narrow_entries) == [
            (8, nw - 1, batch_chk * nw) for nw in expected_narrow_widths
        ]
        # Wide trees share backbone & VP gather and preserve draft_block_size=8.
        t_rows = [
            (w, blk, bb, vg) for b, w, blk, bb, vg in registered_trees if b == batch_chk
        ]
        assert t_rows[0][0] == 8 and t_rows[0][1] == 8 and t_rows[0][2] is None
        for w, blk, bb, vg in t_rows[1:]:
            assert blk == 8 and bb is not None and vg is not None, (
                f"batch={batch_chk} width={w} failed to share backbone/gather or draft_block_size=8"
            )
        # Narrow chains prepare proposal{b}xW sharing draft_backbone from the widest narrow rung.
        p_rows = [(w, bb) for b, w, bb in registered_proposals if b == batch_chk]
        expected_p_widths = list(reversed(expected_narrow_widths))
        assert [w for w, _ in p_rows] == expected_p_widths
        assert p_rows[0][1] is None
        assert all(bb is not None for _, bb in p_rows[1:])

    # Verify exact packed graph counts for the standard 64-concurrency SoloDSpark hybrid catalog.
    from ignition.components.capacity import packed_speculative_shapes as _packed_shapes

    full_cfg = SimpleNamespace(
        packed_speculative_shapes=_packed_shapes(64, 8, 256, 80),
        speculative_widths=(1, 8),
        draft_tokens=7,
        speculative_method="solodspark",
        is_solodspark=True,
    )
    assert len(full_cfg.packed_speculative_shapes) == 80
    assert _speculative_packed_graph_count(full_cfg, has_litetree=True) == 73
    assert (
        _speculative_packed_graph_count(full_cfg, has_litetree=True, bridge_rungs=False)
        == 71
    )

    # Verify _publish_confidence uses depth-summed survival ratios over full confidence_reach_probs
    # so cumulative product reproduces exact per-depth survival S_d even on a W=4 tree.
    conf_buf = torch.zeros((2, 4, 7), dtype=torch.float32)
    dummy_owner = SimpleNamespace(frame=torch.tensor([0], dtype=torch.int32))
    rnd = PreparedSoloDSparkHeliosRound(
        dummy_owner, 1, 4, "test", confidence_output=conf_buf
    )
    # 8-node branching tree: depth 0 (1.0), depth 1 (0.50 + 0.30 = 0.80), depth 2 (0.40 + 0.20 = 0.60),
    # depth 3 (0.35), depth 4 (0.20), depth 5 (0.10); depths 6..7 have 0 survival.
    conf_rp = torch.tensor(
        [[1.0, 0.50, 0.30, 0.40, 0.20, 0.35, 0.20, 0.10]], dtype=torch.float32
    )
    conf_dep = torch.tensor([[0, 1, 1, 2, 2, 3, 4, 5]], dtype=torch.int32)
    tree = DraftTreeBatch(
        tokens=torch.zeros((1, 4), dtype=torch.int64),
        parents=torch.tensor([[-1, 0, 0, 1]], dtype=torch.int32),
        depths=conf_dep[:, :4].contiguous(),
        positions=torch.arange(4, dtype=torch.int64)[None, :],
        lengths=torch.tensor([4], dtype=torch.int32),
        reach_probs=conf_rp[:, :4].contiguous(),
        confidence_reach_probs=conf_rp,
        confidence_depths=conf_dep,
    )
    rnd._publish_confidence(tree, torch.tensor([True]))
    step_c = conf_buf[0, 0, :7]
    assert (step_c >= 0.0).all() and (step_c <= 1.0).all()
    prefix = torch.cumprod(step_c, dim=0)
    expected_survival = torch.tensor(
        [0.80, 0.60, 0.35, 0.20, 0.10, 0.0, 0.0], dtype=torch.float32
    )
    torch.testing.assert_close(prefix, expected_survival, atol=1e-5, rtol=1e-5)
