# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, kernel, and 4-GPU parity tests for GLM-5.4 TP=4 Pure DCP=4."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.declaration import RankCosts

from hyperflare_recipes.recipes.glm54.batch import (
    BatchInputs,
    PreparedBatch,
    compute_token_slots,
)
from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
    mla_history_regions,
)
from hyperflare_recipes.recipes.glm54.dcp import (
    DCP_DEGREE,
    DCP_PAGE_TOKENS,
    DCP_SWA_EXTRA_WIDTH,
    Glm54DcpHeadExchange,
    PreparedGlm54DcpReconstruct,
    _dcp_lse_rs_op,
    _dcp_q_ag_op,
    _dcp_reconstruct_slab_op,
    _repack_dcp_index_pages_op,
    build_dcp_chunk_swa_slots_op,
    build_dcp_swa_indices,
    compute_dcp_local_visible,
    compute_dcp_token_slots,
    dcp_filter_global_topk_op,
    dcp_page_tokens,
    validate_dcp_topology,
)
from hyperflare_recipes.recipes.glm54.indexer import (
    INDEX_NUM_HEADS,
    INDEX_TOPK,
    IndexMetadata,
    PreparedGlm54Indexer,
)
from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.glm54.recipe import RECIPE, Glm54Parameters
from hyperflare_recipes.recipes.glm54.stack import DecoderMetadata, PreparedGlm54Stack
from hyperflare_recipes.recipes.glm54.state import (
    IndexState,
    MLAState,
    continuation_layout,
    resolve_page_geometry,
)


def _gpu_stub(capability=(12, 0), index=0):
    return SimpleNamespace(capability=capability, index=index)


# ---------------------------------------------------------------------------
# CPU contract, CLI, geometry, wiring, and FakeTensor tests
# ---------------------------------------------------------------------------


def test_glm54_dcp4_cli_and_topology_validation():
    params = Glm54Parameters(dcp=True)
    ctx_tp4 = ParameterContext(
        recipe=RECIPE,
        world_size=4,
        gpus=tuple(_gpu_stub((12, 0), i) for i in range(4)),
    )
    params.validate(ctx_tp4)
    assert params.adjust_page_tokens(PAGE_RECORDS, ctx_tp4) == DCP_PAGE_TOKENS == 256
    assert params.adjust_context(1_048_576, ctx_tp4) == 1_048_576
    assert 1_048_576 % DCP_PAGE_TOKENS == 0
    assert params.adjust_context(1000, ctx_tp4) == 768
    assert dcp_page_tokens(1) == 64
    assert dcp_page_tokens(4) == 256

    # adjust_rank_costs budgets DCP prefill slabs + IPC runtime VRAM.
    base_costs = RankCosts(
        state_row_bytes=6 << 20,
        page_bytes=3_500_000,
        graph_bytes=6 << 30,
    )
    dcp_costs = params.adjust_rank_costs(base_costs, ctx_tp4)
    assert dcp_costs.graph_bytes > base_costs.graph_bytes + (900 << 20)
    non_dcp_costs = Glm54Parameters().adjust_rank_costs(base_costs, ctx_tp4)
    assert non_dcp_costs.graph_bytes == base_costs.graph_bytes

    with pytest.raises(UsageError, match="TP=4"):
        params.validate(
            ParameterContext(
                recipe=RECIPE,
                world_size=8,
                gpus=tuple(_gpu_stub((12, 0), i) for i in range(8)),
            )
        )
    with pytest.raises(UsageError, match="SM121"):
        params.validate(
            ParameterContext(
                recipe=RECIPE,
                world_size=4,
                gpus=tuple(_gpu_stub((12, 1), i) for i in range(4)),
            )
        )
    with pytest.raises(UsageError, match="single-host"):
        Glm54Parameters(dcp=True, multi_host=True).validate(ctx_tp4)
    with pytest.raises(UsageError, match="--paged-swa"):
        Glm54Parameters(dcp=True, paged_swa=True).validate(ctx_tp4)

    # Non-DCP default remains unchanged.
    default_params = Glm54Parameters()
    assert default_params.dcp is False
    assert default_params.adjust_page_tokens(PAGE_RECORDS, ctx_tp4) == 64
    assert RECIPE.page_tokens == 64


def test_glm54_dcp4_page_bytes_layout_and_preparation_config():
    for mtp in (False, True):
        pb_dcp1 = page_bytes(page_tokens=64, mtp=mtp, paged_swa=False, dcp_size=1)
        pb_dcp4 = page_bytes(page_tokens=256, mtp=mtp, paged_swa=False, dcp_size=4)
        # Same per-rank bytes per superpage, covering 4x as many logical tokens.
        assert pb_dcp4 == pb_dcp1
        layout_dcp1 = continuation_layout(page_tokens=64, mtp=mtp, paged_swa=False, dcp_size=1)
        layout_dcp4 = continuation_layout(page_tokens=256, mtp=mtp, paged_swa=False, dcp_size=4)
        assert layout_dcp4.row_bytes == layout_dcp1.row_bytes

    blocks_per_page, swa_pages, _ = resolve_page_geometry(256, dcp_size=4)
    assert blocks_per_page == 1
    assert swa_pages == 1
    with pytest.raises(ValueError, match="1 or 4"):
        resolve_page_geometry(128, dcp_size=2)

    cfg = PreparationConfig(
        parameters=Glm54Parameters(dcp=True).without_speculation(),
        devices=(0, 1, 2, 3),
    )
    assert cfg.dcp is True
    assert cfg.dcp_size == 4
    assert cfg.page_tokens == 256
    assert cfg.context % cfg.page_tokens == 0

    with pytest.raises(ValueError, match="TP=4"):
        PreparationConfig(parameters=Glm54Parameters(dcp=True).without_speculation(), devices=(0, 1))
    with pytest.raises(ValueError, match="paged-swa"):
        validate_dcp_topology(world_size=4, paged_swa=True)


def test_glm54_dcp4_history_regions_and_pool_contract():
    pool = ContinuationPool.allocate(
        None,
        slots=4,
        pages=2,
        device="cpu",
        page_tokens=256,
        mtp=True,
        paged_swa=False,
        dcp_size=4,
    )
    assert pool.dcp_size == 4
    assert pool.page_tokens == 256
    assert pool.blocks_per_page == 1
    assert pool.decoder.layers[0].cache.shape == (2, 64, LATENT_RECORD_BYTES)

    buffers: dict[str, torch.Tensor] = {}
    regions = pool.history_regions(buffers, replicated=False)
    assert len(regions) > 0
    for region in regions:
        assert region["replicated"] is False
        assert region["tokens_per_record"] == 4

    layer = MLAState(
        cache=torch.zeros((2, 64, LATENT_RECORD_BYTES), dtype=torch.uint8),
        index=IndexState(cache=torch.zeros((2, 64, INDEX_RECORD_BYTES), dtype=torch.uint8)),
        loop=None,
    )
    with pytest.raises(ValueError, match="replicated=False"):
        mla_history_regions({}, (layer,), page_tokens=256, replicated=True, dcp_size=4)
    with pytest.raises(ValueError, match="paged_swa"):
        mla_history_regions(
            {}, (layer,), page_tokens=256, replicated=False, paged_swa=True, dcp_size=4
        )


def test_glm54_dcp4_token_slots_local_visible_and_batch_guards():
    positions = torch.tensor([-1, 0, 1, 2, 3, 4, 255, 256, 257, 511, 512], dtype=torch.int64)
    requests = torch.zeros_like(positions, dtype=torch.int32)
    block_table = torch.tensor([[10, 20, -1]], dtype=torch.int32)

    all_owned: dict[int, int] = {}
    for rank in range(DCP_DEGREE):
        rank_t = torch.tensor([rank], dtype=torch.int64)
        slots = compute_token_slots(
            positions,
            block_table,
            requests,
            page_tokens=256,
            dcp_rank=rank_t,
            dcp_size=4,
        )
        assert slots.dtype == torch.int64
        assert slots[0].item() == -1
        # Position 512 falls in superpage 2 which has phys_page=-1 -> -1.
        assert slots[-1].item() == -1
        for idx, pos in enumerate(positions.tolist()):
            if pos < 0 or pos >= 512:
                assert slots[idx].item() == -1
                continue
            if pos % 4 == rank:
                expected_sp = pos // 256
                expected_phys = int(block_table[0, expected_sp].item())
                expected_off = (pos % 256) // 4
                assert slots[idx].item() == expected_phys * 64 + expected_off
                assert pos not in all_owned
                all_owned[pos] = rank
            else:
                assert slots[idx].item() == -1

    assert set(all_owned.keys()) == {0, 1, 2, 3, 4, 255, 256, 257, 511}

    # Out-of-bounds request indices produce -1 safely.
    bad_req = torch.tensor([-1, 1, 99], dtype=torch.int32)
    bad_pos = torch.tensor([0, 4, 8], dtype=torch.int64)
    bad_slots = compute_dcp_token_slots(bad_pos, block_table, bad_req, dcp_rank=0, dcp_size=4)
    assert bad_slots.dtype == torch.int64
    assert bad_slots.tolist() == [-1, -1, -1]

    # Check compute_dcp_local_visible sums to pos + 1 across all 4 ranks.
    vis_sum = torch.zeros_like(positions, dtype=torch.int32)
    for rank in range(DCP_DEGREE):
        vis = compute_dcp_local_visible(positions, dcp_rank=rank, dcp_size=4)
        assert vis[0].item() == 0
        vis_sum += vis
    expected_total = (positions + 1).clamp_min(0).to(torch.int32)
    assert torch.equal(vis_sum, expected_total)

    # Non-DCP regression check.
    bt_dcp1 = torch.tensor([[5, 7, 9]], dtype=torch.int32)
    pos_dcp1 = torch.tensor([-1, 0, 63, 64, 128], dtype=torch.int64)
    req_dcp1 = torch.zeros_like(pos_dcp1, dtype=torch.int32)
    slots_dcp1 = compute_token_slots(pos_dcp1, bt_dcp1, req_dcp1, page_tokens=64, dcp_size=1)
    assert slots_dcp1.tolist() == [-1, 5 * 64 + 0, 5 * 64 + 63, 7 * 64 + 0, 9 * 64 + 0]

    # PreparedBatch fails closed when dcp_size > 1 without dcp_rank.
    meta = DecoderMetadata.allocate(4, 4, 2, "cpu", samples=4)
    inputs = BatchInputs.allocate(4, 2, "cpu", capacity=4)
    req_state = SimpleNamespace(
        capacity=4,
        active=torch.zeros((4,), dtype=torch.int32),
        state_slot=torch.full((4,), -1, dtype=torch.int64),
        consumed_tokens=torch.zeros((4,), dtype=torch.int64),
        pending_token=torch.zeros((4,), dtype=torch.int32),
        vocab_size=154880,
    )
    shard = SimpleNamespace(rank=0, world_size=4)
    with pytest.raises(ValueError, match="dcp_rank"):
        PreparedBatch(
            inputs,
            req_state,
            meta,
            mode="decode",
            shard=shard,
            pages=torch.tensor([8], dtype=torch.int64),
            mrope_delta=torch.zeros((4, 1), dtype=torch.int64),
            state_capacity=torch.tensor([4], dtype=torch.int64),
            page_tokens=256,
            dcp_size=4,
            dcp_rank=None,
        )


def test_glm54_dcp4_draft_metadata_pack_multi_request():
    """Verify DraftMetadata.pack uses row indexing into m.block_table for batch=2, capacity=3."""
    batch, capacity, blocks = 2, 3, 4
    dm = DraftMetadata(batch * capacity, batch, blocks, "cpu", page_tokens=256)
    slots = torch.tensor([0, 1], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)  # req 1 has 1 inactive tail slot
    starts = torch.tensor([0, 256], dtype=torch.int64)
    tokens = torch.arange(batch * capacity, dtype=torch.int32).view(batch, capacity)
    hidden = torch.zeros((batch, capacity, 6144), dtype=torch.bfloat16)
    tables = torch.tensor(
        [
            [11, 12, 13, 14],  # slot 0
            [21, 22, 23, 24],  # slot 1
        ],
        dtype=torch.int32,
    )
    state_rows = torch.tensor([1, 2], dtype=torch.int64)

    for rank in range(DCP_DEGREE):
        dm.set(
            slots,
            lengths,
            starts,
            tokens,
            hidden,
            tables,
            capacity=capacity,
            state_rows=state_rows,
            dcp_rank=torch.tensor([rank], dtype=torch.int64),
            dcp_size=4,
        )
        # Active rows: (req0: pos 0,1,2 -> table row 0 -> sp0=11), (req1: pos 256,257 -> table row 1 -> sp1=22),
        # plus 1 inactive row (index 5 -> pos=-1, token_slot=-1).
        assert dm.indexed.token_slots.dtype == torch.int64
        expected_positions = [0, 1, 2, 256, 257, -1]
        assert dm.indexed.positions.tolist() == expected_positions
        for idx, pos in enumerate(expected_positions):
            if pos < 0 or pos % 4 != rank:
                assert dm.indexed.token_slots[idx].item() == -1
            else:
                req_idx = 0 if idx < 3 else 1
                sp = pos // 256
                phys = int(tables[req_idx, sp].item())
                off = (pos % 256) // 4
                assert dm.indexed.token_slots[idx].item() == phys * 64 + off


def test_glm54_dcp4_stack_forward_non_dcp_and_dcp_wiring():
    """Exercise PreparedGlm54Stack.forward for non-DCP prefill/speculative AND DCP=4 prefill/decode."""

    def _make_stub_stack(*, mode: str, dcp_ctx=None, use_ring_swa_staging: bool = False):
        stack = object.__new__(PreparedGlm54Stack)
        stack.weights = SimpleNamespace(steering=None)
        stack._tiered_moe = None
        stack.vision = None
        stack.mode = mode
        stack.dcp = dcp_ctx
        stack.dcp_size = 1 if dcp_ctx is None else int(dcp_ctx.dcp_size)
        stack.page_tokens = 64 * stack.dcp_size
        stack.loop_start = 1
        stack.loop_end = 2
        stack.loop_swa_window = LOOP_SWA_WINDOW
        stack._use_ring_swa_staging = use_ring_swa_staging
        stack.need_final_norm = False
        stack.full_feedback = False
        stack.scoring = None
        stack.sample = False
        stack.lm_head = None

        seen_calls: list[dict] = []

        def _make_layer(tag: str):
            def _call(hidden, indexed, **kwargs):
                seen_calls.append({"tag": tag, "kwargs": dict(kwargs)})
                rows = hidden.shape[0]
                return (
                    hidden,
                    torch.zeros((rows, 4), dtype=torch.int32),
                    torch.ones((rows,), dtype=torch.int32),
                )

            return _call

        layer0 = _make_layer("prelude")
        layer0.attention = SimpleNamespace(indexer=object())
        layer1 = _make_layer("cycle0")
        layer1.attention = SimpleNamespace(indexer=None)
        layer2 = _make_layer("coda")
        layer2.attention = SimpleNamespace(indexer=None)
        stack.layers = [layer0, layer1, layer2]
        stack.cycle1_layers = [_make_layer("cycle1")]

        gate = SimpleNamespace(
            compute_beta=lambda h: torch.ones((h.shape[0], 1)),
            apply_residual=lambda c_in, h, b: h,
        )
        stack.loop_gates = [gate, gate]
        stack._embed = lambda metadata: torch.zeros((metadata.token_ids.shape[0], 8))
        stack.swa_slot_builder = lambda pos, req, bt: (
            torch.zeros((pos.shape[0], 4), dtype=torch.int32),
            torch.ones((pos.shape[0],), dtype=torch.int32),
        )

        ring_cap = 160  # distinct from loop_swa_window=128 to verify state ring_capacity read!
        stack.state = SimpleNamespace(
            layers=[
                SimpleNamespace(cache=torch.zeros((2, 64, LATENT_RECORD_BYTES), dtype=torch.uint8), index=SimpleNamespace(cache=torch.zeros((2, 64, INDEX_RECORD_BYTES), dtype=torch.uint8)), loop=None),
                SimpleNamespace(cache=torch.zeros((2, 64, LATENT_RECORD_BYTES), dtype=torch.uint8), index=None, loop=SimpleNamespace(ring_capacity=ring_cap)),
                SimpleNamespace(cache=torch.zeros((2, 64, LATENT_RECORD_BYTES), dtype=torch.uint8), index=None, loop=None),
            ]
        )

        def _ring_staged(hidden, indexed, first_cycle_topk, **kwargs):
            seen_calls.append({"tag": "ring_staged", "kwargs": dict(kwargs)})
            return hidden, torch.zeros((1,))

        stack._run_cycle1_ring_staged = _ring_staged
        return stack, seen_calls

    # 1. Non-DCP prefill with _use_ring_swa_staging=True must NOT raise UnboundLocalError: full_end_sp.
    meta_pre = DecoderMetadata.allocate(4, 1, 2, "cpu", samples=1)
    meta_pre.indexed.positions.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int64))
    meta_pre.indexed.num_tokens.fill_(4)
    stack_nodcp, calls_nodcp = _make_stub_stack(mode="prefill", dcp_ctx=None, use_ring_swa_staging=True)
    stack_nodcp.forward(meta_pre)
    rs_calls = [c for c in calls_nodcp if c["tag"] == "ring_staged"]
    assert len(rs_calls) == 1
    assert rs_calls[0]["kwargs"]["recon_end_sp"] is None

    # 2. Non-DCP speculative decode with _use_ring_swa_staging=True must also pass cleanly.
    stack_spec, calls_spec = _make_stub_stack(mode="decode", dcp_ctx=None, use_ring_swa_staging=True)
    stack_spec.forward(meta_pre)
    assert any(c["tag"] == "ring_staged" and c["kwargs"]["recon_end_sp"] is None for c in calls_spec)

    # 3. DCP=4 prefill clamps recon_end_sp and full_end_sp to [0, max_superpages].
    seen_end_sps: list[int] = []

    class _FakeRecon:
        def reconstruct_latent(self, cache, bt, end_sp, dst, *, dependencies=()):
            seen_end_sps.append(int(end_sp.item()))
            return dst

        def reconstruct_index(self, cache, bt, end_sp, raw, dst, *, dependencies=()):
            seen_end_sps.append(int(end_sp.item()))
            return dst

    dcp_stub = SimpleNamespace(
        dcp_size=4,
        max_superpages=2,
        rank_tensor=torch.tensor([0], dtype=torch.int64),
        kv_reconstruct=_FakeRecon(),
    )
    meta_dcp_pre = DecoderMetadata.allocate(4, 1, 2, "cpu", samples=1)
    # Intentionally exceed max_superpages=2 (start=1000 -> sp 4 > 2) to verify clamping!
    meta_dcp_pre.indexed.positions.copy_(torch.tensor([1000, 1001, 1002, 1003], dtype=torch.int64))
    meta_dcp_pre.indexed.num_tokens.fill_(4)
    stack_dcp_pre, calls_dcp_pre = _make_stub_stack(
        mode="prefill", dcp_ctx=dcp_stub, use_ring_swa_staging=True
    )
    stack_dcp_pre.forward(meta_dcp_pre)
    assert all(0 <= sp <= 2 for sp in seen_end_sps) and len(seen_end_sps) > 0
    rs_dcp = [c for c in calls_dcp_pre if c["tag"] == "ring_staged"][0]
    assert int(rs_dcp["kwargs"]["recon_end_sp"].item()) == 2


def test_glm54_dcp4_indexer_merge_and_prefill_guards(monkeypatch):
    """Verify PreparedGlm54Indexer.merge_dcp 3-arg call, forward() fail-closed, and contiguous prefill PT."""
    idx = object.__new__(PreparedGlm54Indexer)
    idx.dcp_size = 4
    idx.mode = "decode"
    idx.dcp = SimpleNamespace(rank_tensor=torch.tensor([1], dtype=torch.int64))
    idx.index_blocks = 8
    idx._functional = True
    idx.apply_mrope = False
    idx.inv_freq = None
    idx.index_topk = INDEX_TOPK
    idx._sm103 = False

    meta = IndexMetadata.allocate(2, 2, 4, "cpu")
    meta.positions.copy_(torch.tensor([10, 20], dtype=torch.int64))
    src = torch.zeros((2, 16), dtype=torch.bfloat16)

    # 1. forward() fails closed under DCP decode.
    with pytest.raises(RuntimeError, match="score_local_dcp"):
        idx.forward(src, src, meta)

    # 2. merge_dcp passes exact 3 positional args (local_ids, local_scores, active) to dcp_owner_topk.
    captured_args = {}

    def _fake_owner_topk(*args, **kwargs):
        captured_args["args"] = args
        captured_args["kwargs"] = kwargs
        return torch.full((2, INDEX_TOPK), -1, dtype=torch.int32)

    idx.dcp_owner_topk = _fake_owner_topk
    import hyperflare_recipes.recipes.glm54.dcp as dcp_mod

    monkeypatch.setattr(dcp_mod, "dcp_filter_global_topk_op", lambda *a, **kw: None)
    local_ids = torch.zeros((2, INDEX_TOPK), dtype=torch.int32)
    local_scores = torch.zeros((2, INDEX_TOPK), dtype=torch.float32)
    out_p, out_l = idx.merge_dcp(local_ids, local_scores, meta)
    assert len(captured_args["args"]) == 3
    assert captured_args["args"][0] is local_ids
    assert captured_args["args"][1] is local_scores
    assert captured_args["args"][2].dtype == torch.bool
    assert out_p.shape == (2, INDEX_TOPK) and out_l.shape == (2,)

    # 3. Prefill linear_index_cache path slices linear_page_table contiguously and expands to (rows, index_blocks).
    idx.mode = "prefill"
    idx.k_norm_weight = torch.ones((128,))
    idx.k_norm_bias = torch.zeros((128,))
    idx.k_norm_eps = 1e-5
    idx.cache = torch.zeros((4, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8)
    idx.key_projection = lambda x: torch.zeros((x.shape[0], 128), dtype=torch.bfloat16)
    idx.query_projection = lambda x: torch.zeros((x.shape[0], INDEX_NUM_HEADS * 128), dtype=torch.bfloat16)
    idx.weight_projection = lambda x: torch.zeros((x.shape[0], INDEX_NUM_HEADS), dtype=torch.float32)
    idx.key_plan = None
    idx.query_plan = None
    idx._slices = ((0, 2),)
    seen_pt = {}

    def _fake_selector(q_fp8, w, pt, cl, aw, *, cache):
        seen_pt["shape"] = tuple(pt.shape)
        seen_pt["stride"] = tuple(pt.stride())
        seen_pt["cache_shape"] = tuple(cache.shape)
        return torch.zeros((q_fp8.shape[0], INDEX_TOPK), dtype=torch.int32)

    idx.selectors = (_fake_selector,)
    import hyperflare_recipes.recipes.glm54.indexer as idx_mod

    monkeypatch.setattr(idx_mod.glm_unpooled, "write_unpooled_keys", lambda *a, **kw: None)
    monkeypatch.setattr(idx_mod.glm_unpooled, "prepare_unpooled_queries", lambda *a, **kw: None)
    lin_cache = torch.zeros((16, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8)
    lin_pt = torch.arange(16, dtype=torch.int32).unsqueeze(0)
    (topk, lens), scratch = idx.forward(
        src, src, meta, linear_index_cache=lin_cache, linear_page_table=lin_pt
    )
    assert scratch is None
    assert topk.shape == (2, INDEX_TOPK) and lens.shape == (2,)
    assert seen_pt["shape"] == (2, 8)
    assert seen_pt["stride"] == (0, 1)
    assert seen_pt["cache_shape"] == (16, PAGE_RECORDS * INDEX_RECORD_BYTES)


def test_glm54_dcp4_fake_tensor_meta_ops():
    with FakeTensorMode(allow_non_fake_inputs=True):
        pos = torch.empty((8,), dtype=torch.int64, device="meta")
        req = torch.empty((8,), dtype=torch.int32, device="meta")
        state_slots = torch.empty((4,), dtype=torch.int64, device="meta")
        qsl = torch.empty((5,), dtype=torch.int32, device="meta")
        rank_t = torch.empty((1,), dtype=torch.int64, device="meta")
        swa_idx, swa_len = build_dcp_swa_indices(
            pos, req, state_slots, dcp_rank=rank_t, dcp_size=4
        )
        assert swa_idx.shape == (8, DCP_SWA_EXTRA_WIDTH)
        assert swa_len.shape == (8,)

        c_slots = torch.empty((8,), dtype=torch.int64, device="meta")
        build_dcp_chunk_swa_slots_op(
            pos, req, qsl, rank_t, c_slots, swa_idx, swa_len, 4, LOOP_SWA_WINDOW
        )

        g_topk = torch.empty((8, INDEX_TOPK), dtype=torch.int32, device="meta")
        bt = torch.empty((4, 16), dtype=torch.int32, device="meta")
        out_p = torch.empty((8, INDEX_TOPK), dtype=torch.int32, device="meta")
        out_l = torch.empty((8,), dtype=torch.int32, device="meta")
        dcp_filter_global_topk_op(g_topk, pos, req, bt, rank_t, out_p, out_l, 4)

        raw = torch.empty((4 * PAGE_RECORDS * INDEX_RECORD_BYTES,), dtype=torch.uint8, device="meta")
        dst = torch.empty_like(raw)
        end_sp = torch.empty((1,), dtype=torch.int32, device="meta")
        _repack_dcp_index_pages_op(raw, dst, end_sp, 1, 4)

        q_local = torch.empty((8, 16, 576), dtype=torch.bfloat16, device="meta")
        q_all = torch.empty((8, 64, 576), dtype=torch.bfloat16, device="meta")
        _dcp_q_ag_op(q_local, q_all, [q_local], 1)

        p_out = torch.empty((8, 64, 512), dtype=torch.bfloat16, device="meta")
        p_lse = torch.empty((8, 64), dtype=torch.float32, device="meta")
        out_att = torch.empty((8, 16, 512), dtype=torch.bfloat16, device="meta")
        _dcp_lse_rs_op(p_out, p_lse, out_att, 1, False)

        cache_lat = torch.empty((4, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device="meta")
        dst_lat = torch.empty((4, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device="meta")
        start_sp = torch.empty((1,), dtype=torch.int32, device="meta")
        _dcp_reconstruct_slab_op(
            cache_lat, bt[:1], dst_lat, start_sp, end_sp, [cache_lat], 1, PAGE_RECORDS * LATENT_RECORD_BYTES, LATENT_RECORD_BYTES
        )


# ---------------------------------------------------------------------------
# 1-GPU CUDA kernel & CUDA-graph tests (gated by FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FLARE_RUN_CUDA_TESTS", "0") != "1",
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_glm54_dcp4_swa_filter_kernels_cuda():
    device = torch.device("cuda:0")
    positions = torch.tensor([-1, 0, 1, 2, 3, 127, 128, 300], dtype=torch.int64, device=device)
    requests = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.int32, device=device)
    state_slots = torch.tensor([2, 5], dtype=torch.int64, device=device)

    per_rank_idx = []
    per_rank_len = []
    for rank in range(DCP_DEGREE):
        idx, length = build_dcp_swa_indices(
            positions,
            requests,
            state_slots,
            dcp_rank=torch.tensor([rank], dtype=torch.int64, device=device),
            dcp_size=4,
            window_size=LOOP_SWA_WINDOW,
            ring_capacity=LOOP_SWA_WINDOW,
        )
        per_rank_idx.append(idx.cpu())
        per_rank_len.append(length.cpu())

    for row, pos in enumerate(positions.tolist()):
        req = int(requests[row].item())
        slot_id = int(state_slots[req].item())
        if pos < 0:
            for r in range(DCP_DEGREE):
                assert per_rank_len[r][row].item() == 0
                assert (per_rank_idx[r][row] == -1).all()
            continue
        win_start = max(0, pos - LOOP_SWA_WINDOW + 1)
        expected = [slot_id * LOOP_SWA_WINDOW + (p % LOOP_SWA_WINDOW) for p in range(win_start, pos + 1)]
        collected: list[int] = []
        for r in range(DCP_DEGREE):
            n = int(per_rank_len[r][row].item())
            assert n <= DCP_SWA_EXTRA_WIDTH
            vals = per_rank_idx[r][row, :n].tolist()
            assert (per_rank_idx[r][row, n:] == -1).all()
            collected.extend(vals)
        # Disjoint union across the 4 ranks matches the exact SWA window (no 4x over-counting).
        assert len(collected) == len(expected)
        assert set(collected) == set(expected)

    # Out-of-bounds req >= num_reqs returns empty safely.
    oob_pos = torch.tensor([10], dtype=torch.int64, device=device)
    oob_req = torch.tensor([5], dtype=torch.int32, device=device)
    oob_idx, oob_len = build_dcp_swa_indices(
        oob_pos, oob_req, state_slots, dcp_rank=torch.tensor([0], dtype=torch.int64, device=device), dcp_size=4
    )
    assert oob_len[0].item() == 0 and (oob_idx[0] == -1).all()

    # M=0 edge case.
    empty_pos = torch.empty((0,), dtype=torch.int64, device=device)
    empty_req = torch.empty((0,), dtype=torch.int32, device=device)
    e_idx, e_len = build_dcp_swa_indices(
        empty_pos,
        empty_req,
        state_slots,
        dcp_rank=torch.tensor([0], dtype=torch.int64, device=device),
        dcp_size=4,
    )
    assert e_idx.shape == (0, DCP_SWA_EXTRA_WIDTH)
    assert e_len.shape == (0,)

    # Chunk-SWA speculative verify filter (width=6 across prior + chunk tokens).
    start_pos = 130
    w = 6
    c_pos = torch.arange(start_pos, start_pos + w, dtype=torch.int64, device=device)
    c_req = torch.zeros((w,), dtype=torch.int32, device=device)
    qsl = torch.tensor([0, w], dtype=torch.int32, device=device)
    prior_start = max(0, start_pos - LOOP_SWA_WINDOW)
    chunk_base = 1 * LOOP_SWA_WINDOW
    for t in range(w):
        pos = start_pos + t
        win_start = max(0, pos - LOOP_SWA_WINDOW + 1)
        expected_slots = set()
        for p in range(win_start, pos + 1):
            if p < start_pos:
                expected_slots.add(0 * LOOP_SWA_WINDOW + (p - prior_start))
            else:
                expected_slots.add(chunk_base + (p - start_pos))
        seen_slots: list[int] = []
        for rank in range(DCP_DEGREE):
            out_s = torch.empty((w,), dtype=torch.int64, device=device)
            out_i = torch.empty((w, DCP_SWA_EXTRA_WIDTH), dtype=torch.int32, device=device)
            out_l = torch.empty((w,), dtype=torch.int32, device=device)
            build_dcp_chunk_swa_slots_op(
                c_pos,
                c_req,
                qsl,
                torch.tensor([rank], dtype=torch.int64, device=device),
                out_s,
                out_i,
                out_l,
                4,
                LOOP_SWA_WINDOW,
            )
            assert out_s[t].item() == chunk_base + t
            n = int(out_l[t].item())
            seen_slots.extend(out_i[t, :n].cpu().tolist())
            assert (out_i[t, n:] == -1).all()
        assert len(seen_slots) == len(set(seen_slots))
        assert set(seen_slots) == expected_slots


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FLARE_RUN_CUDA_TESTS", "0") != "1",
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_glm54_dcp4_filter_topk_and_index_repack_cuda_graph():
    device = torch.device("cuda:0")
    rows = 4
    bt = torch.tensor(
        [
            [3, 1, 5, 2, -1, -1, -1, -1],
            [7, 4, 6, 0, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    pos = torch.tensor([600, 300, -1, 10], dtype=torch.int64, device=device)
    req = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    g_topk = torch.full((rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
    g_topk[0, :601] = torch.arange(601, dtype=torch.int32, device=device)
    g_topk[1, :301] = torch.arange(301, dtype=torch.int32, device=device)
    g_topk[3, :11] = torch.arange(11, dtype=torch.int32, device=device)

    out_p = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=device)
    out_l = torch.empty((rows,), dtype=torch.int32, device=device)
    rank_t = torch.tensor([2], dtype=torch.int64, device=device)

    # Warmup + capture in CUDA graph + replay with mutated positions.
    dcp_filter_global_topk_op(g_topk, pos, req, bt, rank_t, out_p, out_l, 4)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dcp_filter_global_topk_op(g_topk, pos, req, bt, rank_t, out_p, out_l, 4)
    pos[3] = 5
    g.replay()
    torch.cuda.synchronize()

    # Row 0: pos=600, rank=2 -> 2, 6, ..., 598 (150 owned entries).
    assert out_l[0].item() == 150
    assert out_l[2].item() == 0
    # Row 3 mutated to pos=5, rank=2 -> only {2} (1 entry), phys_page=7 -> slot 7*64 + 0 = 448.
    assert out_l[3].item() == 1
    assert out_p[3, 0].item() == 7 * 64 + 0
    assert (out_p[3, 1:] == -1).all()

    # Out-of-bounds req >= num_reqs produces 0 length & all -1.
    req[3] = 99
    g.replay()
    torch.cuda.synchronize()
    assert out_l[3].item() == 0
    assert (out_p[3] == -1).all()

    # Test 132B planar FP8 index repack bit-exactness across end_sp in {0, 1, 2}.
    max_sp = 2
    page_bytes_idx = PAGE_RECORDS * INDEX_RECORD_BYTES
    raw = torch.randint(
        0, 256, (max_sp * DCP_DEGREE * page_bytes_idx,), dtype=torch.uint8, device=device
    )
    dst = torch.full_like(raw, 0xAB)
    end_sp = torch.tensor([0], dtype=torch.int32, device=device)
    _repack_dcp_index_pages_op(raw, dst, end_sp, max_sp, 4)
    torch.cuda.synchronize()
    # end_sp == 0 executes 0 writes.
    assert (dst == 0xAB).all()

    end_sp.fill_(2)
    _repack_dcp_index_pages_op(raw, dst, end_sp, max_sp, 4)
    torch.cuda.synchronize()
    raw_cpu = raw.cpu().view(max_sp, DCP_DEGREE, page_bytes_idx)
    dst_cpu = dst.cpu().view(max_sp * DCP_DEGREE, page_bytes_idx)
    for sp in range(max_sp):
        for r in range(DCP_DEGREE):
            for k in range(PAGE_RECORDS):
                g_tok = k * DCP_DEGREE + r
                g_page = sp * DCP_DEGREE + (g_tok // PAGE_RECORDS)
                g_off = g_tok % PAGE_RECORDS
                assert torch.equal(
                    dst_cpu[g_page, g_off * 128 : (g_off + 1) * 128],
                    raw_cpu[sp, r, k * 128 : (k + 1) * 128],
                )
                assert torch.equal(
                    dst_cpu[g_page, 8192 + g_off * 4 : 8192 + (g_off + 1) * 4],
                    raw_cpu[sp, r, 8192 + k * 4 : 8192 + (k + 1) * 4],
                )


# ---------------------------------------------------------------------------
# 4-GPU TP=4 Pure DCP=4 CUDA parity tests (gated by FLARE_RUN_CUDA_TESTS=1 & FLARE_RUN_TP_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


def _dcp4_4gpu_worker() -> None:
    """4-rank distributed worker verifying reconstruct + head-exchange + MLA parity & CUDA graphs."""
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import sparse_mla
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
    from hyperflare_recipes.components.collectives import enter_runtime_capture
    from hyperflare_recipes.components.sparse_mla import (
        PreparedGlmNsaLatentCacheWriter,
        PreparedSparseMLA,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == DCP_DEGREE
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="gloo")
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    head_ex = None
    recon_rt = None
    try:
        # 1. PreparedGlm54DcpReconstruct (session-declared) + CUDA graph + SM-40 parity.
        max_sp = 4
        recon_rt = PCIeDCPKVReconstruct.from_exchange_group(
            exchange_group=group,
            device=device,
            max_shard_bytes=8 << 20,
            stream_affine=False,
        )
        head_ex = Glm54DcpHeadExchange(group=group, device=device, max_rows=8)

        total_tokens = 256
        torch.manual_seed(12345)
        lat_all = torch.randn((total_tokens, 512), dtype=torch.bfloat16, device=device) * 0.5
        kpe_all = torch.randn((total_tokens, 64), dtype=torch.bfloat16, device=device) * 0.5
        swa_lat = torch.randn((LOOP_SWA_WINDOW, 512), dtype=torch.bfloat16, device=device) * 0.5
        swa_kpe = torch.randn((LOOP_SWA_WINDOW, 64), dtype=torch.bfloat16, device=device) * 0.5

        global_kv = torch.zeros((4, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
        local_kv = torch.zeros((2, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
        swa_ring = torch.zeros((2, LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
        g_slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
        l_slots = torch.tensor(
            [p // 4 if p % 4 == rank else -1 for p in range(total_tokens)],
            dtype=torch.int64,
            device=device,
        )
        swa_slots = torch.arange(LOOP_SWA_WINDOW, dtype=torch.int64, device=device)

        # Include edge-case q_pos in {0, 1, 2, -1} (ranks with local_visible==0 and inactive -1 row!)
        # alongside normal deep positions {150, 255}.
        rows = 6
        q_pos = torch.tensor([0, 1, 2, -1, 150, 255], dtype=torch.int64, device=device)
        q_req = torch.zeros((rows,), dtype=torch.int32, device=device)
        state_slots = torch.tensor([0], dtype=torch.int64, device=device)

        torch.manual_seed(9999)
        q_full = torch.randn((rows, 64, 576), dtype=torch.bfloat16, device=device) * 0.3
        q_local = q_full[:, rank * 16 : (rank + 1) * 16, :].contiguous()

        g_vis = (q_pos + 1).clamp_min(0).to(torch.int32)
        g_sel = torch.full((rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
        g_sel_len = torch.zeros((rows,), dtype=torch.int32, device=device)
        l_vis = compute_dcp_local_visible(q_pos, dcp_rank=rank, dcp_size=4)
        l_sel = torch.full((rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
        l_sel_len = torch.zeros((rows,), dtype=torch.int32, device=device)
        for i, p in enumerate(q_pos.tolist()):
            if p < 0:
                continue
            g_sel[i, : p + 1] = torch.arange(p + 1, dtype=torch.int32, device=device)
            g_sel_len[i] = p + 1
            owned = [t // 4 for t in range(p + 1) if t % 4 == rank]
            if owned:
                l_sel[i, : len(owned)] = torch.tensor(owned, dtype=torch.int32, device=device)
                l_sel_len[i] = len(owned)

        g_swa_idx = torch.full((rows, LOOP_SWA_WINDOW), -1, dtype=torch.int32, device=device)
        g_swa_len = torch.zeros((rows,), dtype=torch.int32, device=device)
        for i, p in enumerate(q_pos.tolist()):
            if p < 0:
                continue
            ws = max(0, p - LOOP_SWA_WINDOW + 1)
            slots_row = [t % LOOP_SWA_WINDOW for t in range(ws, p + 1)]
            g_swa_idx[i, : len(slots_row)] = torch.tensor(slots_row, dtype=torch.int32, device=device)
            g_swa_len[i] = len(slots_row)
        l_swa_idx, l_swa_len = build_dcp_swa_indices(
            q_pos,
            q_req,
            state_slots,
            dcp_rank=torch.tensor([rank], dtype=torch.int64, device=device),
            dcp_size=4,
            window_size=LOOP_SWA_WINDOW,
            ring_capacity=LOOP_SWA_WINDOW,
        )

        scale = float(1.0 / (192.0 ** 0.5))
        with RecordedPreparationSession(
            device=device,
            checkpoint="test-dcp4-parity",
            forward_namespace={"test": "glm54_dcp4"},
            workload_schema="test-dcp4-v2",
            numerical_policy="default",
            coordinator=coordinator,
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)

            # Declare both reconstruct and head_exchange plans to session!
            recon = PreparedGlm54DcpReconstruct(
                runtime=recon_rt,
                max_superpages=max_sp,
                device=device,
                session=session,
                coordinator=coordinator,
            )
            head_ex.declare_rows(rows, session=session, coordinator=coordinator, natural_log=False)

            writer = PreparedGlmNsaLatentCacheWriter(
                lat_all, kpe_all, global_kv, g_slots, session=session, name="test_w_global"
            )
            writer.functional(session=session)
            writer_swa = PreparedGlmNsaLatentCacheWriter(
                swa_lat, swa_kpe, swa_ring, swa_slots, session=session, name="test_w_swa"
            )
            writer_swa.functional(session=session)

            ref_out = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)
            dcp_out_ex = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=device)
            dcp_lse_ex = torch.empty((rows, 64), dtype=torch.float32, device=device)
            declared_pairs = []
            for dual in (False, True):
                ref_caps = sparse_mla.Caps(
                    device=device,
                    num_q_heads=16,
                    max_q_rows=rows,
                    max_width=INDEX_TOPK,
                    softmax_scale=scale,
                    max_batch=rows,
                    max_kv_rows=4 * PAGE_RECORDS,
                    kv_dtype=torch.uint8,
                    head_dim=576,
                    v_head_dim=512,
                    page_size=PAGE_RECORDS,
                    model_type=sparse_mla.ModelType.GLM_NSA,
                    cache_record_bytes=LATENT_RECORD_BYTES,
                    has_extra_cache=dual,
                    max_extra_width=LOOP_SWA_WINDOW if dual else 0,
                    extra_page_size=LOOP_SWA_WINDOW if dual else PAGE_RECORDS,
                    mode="decode",
                )
                dcp_caps = sparse_mla.Caps(
                    device=device,
                    num_q_heads=64,
                    max_q_rows=rows,
                    max_width=INDEX_TOPK,
                    softmax_scale=scale,
                    max_batch=rows,
                    max_kv_rows=4 * PAGE_RECORDS,
                    kv_dtype=torch.uint8,
                    head_dim=576,
                    v_head_dim=512,
                    page_size=PAGE_RECORDS,
                    model_type=sparse_mla.ModelType.GLM_NSA,
                    cache_record_bytes=LATENT_RECORD_BYTES,
                    has_extra_cache=dual,
                    max_extra_width=DCP_SWA_EXTRA_WIDTH if dual else 0,
                    extra_page_size=LOOP_SWA_WINDOW if dual else PAGE_RECORDS,
                    return_lse=True,
                    mode="decode",
                )
                ref_attn = PreparedSparseMLA(
                    q_local, global_kv, g_sel, g_vis, g_sel_len, ref_out,
                    caps=ref_caps, session=session, name=f"ref_d{int(dual)}", workspace=arena,
                    extra_cache=swa_ring if dual else None,
                    extra_selected=g_swa_idx if dual else None,
                    extra_selected_lengths=g_swa_len if dual else None,
                )
                dcp_attn = PreparedSparseMLA(
                    q_full, local_kv, l_sel, l_vis, l_sel_len, dcp_out_ex,
                    caps=dcp_caps, session=session, name=f"dcp_d{int(dual)}", workspace=arena,
                    lse=dcp_lse_ex,
                    extra_cache=swa_ring if dual else None,
                    extra_selected=l_swa_idx if dual else None,
                    extra_selected_lengths=l_swa_len if dual else None,
                )
                ref_attn.functional(session=session)
                dcp_attn.functional(session=session)
                declared_pairs.append((dual, ref_attn, dcp_attn))

            session.tune()

            # A. Reconstruct bit-exactness across end_sp in {0, 3}, CUDA graph, AND SM-40.
            lat_local = torch.empty((max_sp, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
            idx_local = torch.empty((max_sp, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
            idx_local_flat = idx_local.view(max_sp, PAGE_RECORDS * INDEX_RECORD_BYTES)
            for sp in range(max_sp):
                for k in range(PAGE_RECORDS):
                    g_tok = sp * DCP_PAGE_TOKENS + k * DCP_DEGREE + rank
                    lat_local[sp, k].fill_((g_tok * 3 + 7) & 0xFF)
                    idx_local_flat[sp, k * 128 : (k + 1) * 128].fill_((g_tok * 5 + 11) & 0xFF)
                    idx_local_flat[sp, 8192 + k * 4 : 8192 + (k + 1) * 4].fill_((g_tok * 7 + 13) & 0xFF)
            pt = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device=device)
            end_sp = torch.tensor([0], dtype=torch.int32, device=device)
            dst_lat = torch.full(
                (max_sp * DCP_DEGREE, PAGE_RECORDS, LATENT_RECORD_BYTES),
                0x5A,
                dtype=torch.uint8,
                device=device,
            )
            raw_idx = torch.zeros(
                (max_sp * DCP_DEGREE, PAGE_RECORDS, INDEX_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            )
            dst_idx = torch.full_like(raw_idx, 0x3C)

            recon.reconstruct_latent(lat_local, pt, end_sp, dst_lat)
            recon.reconstruct_index(idx_local, pt, end_sp, raw_idx, dst_idx)
            torch.cuda.synchronize()
            assert (dst_lat == 0x5A).all()
            assert (dst_idx == 0x3C).all()

            cap_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(cap_stream):
                recon_graph = torch.cuda.CUDAGraph()
                with enter_runtime_capture(recon_rt, stream=cap_stream):
                    with torch.cuda.graph(recon_graph, stream=cap_stream):
                        recon.reconstruct_latent(lat_local, pt, end_sp, dst_lat)
                        recon.reconstruct_index(idx_local, pt, end_sp, raw_idx, dst_idx)
            cap_stream.synchronize()

            for sm_cap in (None, 40):
                ctx_mgr = limit_active_sm_count(sm_cap) if sm_cap is not None else torch.no_grad()
                with ctx_mgr:
                    dst_lat.fill_(0x5A)
                    dst_idx.fill_(0x3C)
                    end_sp.fill_(3)
                    recon_graph.replay()
                    torch.cuda.synchronize()
                pt_list = pt[0].cpu().tolist()
                dst_lat_cpu = dst_lat.cpu()
                dst_idx_cpu = dst_idx.cpu().view(max_sp * DCP_DEGREE, PAGE_RECORDS * INDEX_RECORD_BYTES)
                for logical_sp in range(3):
                    phys_sp = pt_list[logical_sp]
                    for g_off in range(DCP_PAGE_TOKENS):
                        r_owner = g_off % DCP_DEGREE
                        k_local = g_off // DCP_DEGREE
                        g_tok = phys_sp * DCP_PAGE_TOKENS + k_local * DCP_DEGREE + r_owner
                        g_page = logical_sp * DCP_DEGREE + (g_off // PAGE_RECORDS)
                        p_off = g_off % PAGE_RECORDS
                        assert int(dst_lat_cpu[g_page, p_off, 0].item()) == ((g_tok * 3 + 7) & 0xFF)
                        assert int(dst_idx_cpu[g_page, p_off * 128].item()) == ((g_tok * 5 + 11) & 0xFF)
                        assert int(dst_idx_cpu[g_page, 8192 + p_off * 4].item()) == ((g_tok * 7 + 13) & 0xFF)

            # B. Populate KV caches and test single-bank & dual-bank attention parity
            #    across full SM, SM-40, edge-case q_pos in {0, 1, 2, -1}, AND captured CUDA graph!
            writer(lat_all, kpe_all, g_slots, cache=global_kv)
            writer(lat_all, kpe_all, l_slots, cache=local_kv)
            writer_swa(swa_lat, swa_kpe, swa_slots, cache=swa_ring)
            torch.cuda.synchronize()

            for dual, ref_attn, dcp_attn in declared_pairs:
                for sm_cap in (None, 40):
                    ctx_mgr = limit_active_sm_count(sm_cap) if sm_cap is not None else torch.no_grad()
                    with ctx_mgr:
                        if dual:
                            ref_res = ref_attn(
                                q_local, g_sel, g_vis, g_sel_len,
                                cache=global_kv, extra_cache=swa_ring,
                                extra_selected=g_swa_idx, extra_selected_lengths=g_swa_len,
                            )
                        else:
                            ref_res = ref_attn(q_local, g_sel, g_vis, g_sel_len, cache=global_kv)
                        q_all = head_ex.q_ag(q_local)
                        p_out, p_lse = dcp_attn(
                            q_all, l_sel, l_vis, l_sel_len,
                            cache=local_kv,
                            extra_cache=swa_ring if dual else None,
                            extra_selected=l_swa_idx if dual else None,
                            extra_selected_lengths=l_swa_len if dual else None,
                        )
                        dcp_res = head_ex.lse_reduce_scatter(p_out, p_lse, natural_log=False)
                    torch.cuda.synchronize()
                    assert not torch.isnan(dcp_res).any(), f"NaN in dcp_res dual={dual}"
                    # Check active rows {0, 1, 2, 4, 5} (including q_pos={0,1,2} where some ranks have 0 visible!)
                    for active_row in (0, 1, 2, 4, 5):
                        a = ref_res[active_row].float().reshape(-1)
                        b = dcp_res[active_row].float().reshape(-1)
                        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
                        max_diff = float((a - b).abs().max().item())
                        assert cos >= 0.99999, f"rank={rank} dual={dual} sm={sm_cap} row={active_row} cos={cos}"
                        assert max_diff < 1e-2, f"rank={rank} dual={dual} sm={sm_cap} row={active_row} max_diff={max_diff}"
                    # Inactive padded row (q_pos == -1 at index 3) must be finite zero.
                    assert torch.all(dcp_res[3] == 0.0), f"inactive row not zero: {dcp_res[3].abs().max()}"

                # Capture & replay head_exchange + SparseMLA inside a CUDA graph!
                out_graph = torch.empty((rows, 16, 512), dtype=torch.bfloat16, device=device)
                with torch.cuda.stream(cap_stream):
                    mla_graph = torch.cuda.CUDAGraph()
                    with enter_runtime_capture(head_ex.runtime, stream=cap_stream):
                        with torch.cuda.graph(mla_graph, stream=cap_stream):
                            q_all_g = head_ex.q_ag(q_local)
                            po_g, pl_g = dcp_attn(
                                q_all_g, l_sel, l_vis, l_sel_len,
                                cache=local_kv,
                                extra_cache=swa_ring if dual else None,
                                extra_selected=l_swa_idx if dual else None,
                                extra_selected_lengths=l_swa_len if dual else None,
                            )
                            out_graph.copy_(head_ex.lse_reduce_scatter(po_g, pl_g, natural_log=False))
                cap_stream.synchronize()
                out_graph.zero_()
                mla_graph.replay()
                torch.cuda.synchronize()
                for active_row in (0, 1, 2, 4, 5):
                    a = ref_res[active_row].float().reshape(-1)
                    b = out_graph[active_row].float().reshape(-1)
                    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
                    assert cos >= 0.99999, f"graph rank={rank} dual={dual} row={active_row} cos={cos}"
                assert torch.all(out_graph[3] == 0.0)
    finally:
        if head_ex is not None:
            head_ex.close()
        if recon_rt is not None:
            recon_rt.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or os.environ.get("FLARE_RUN_CUDA_TESTS", "0") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS", "0") != "1",
    reason="requires 4 CUDA GPUs with FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1",
)
def test_glm54_dcp4_4gpu_reconstruct_and_attention_parity():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(Path(__file__).resolve()),
        ],
        check=True,
    )


if __name__ == "__main__":
    _dcp4_4gpu_worker()
