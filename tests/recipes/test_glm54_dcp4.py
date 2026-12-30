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
    _dcp_q_ag_op,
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
    with pytest.raises(UsageError, match="SM103"):
        params.validate(
            ParameterContext(
                recipe=RECIPE,
                world_size=4,
                gpus=tuple(_gpu_stub((10, 3), i) for i in range(4)),
            )
        )
    with pytest.raises(ValueError, match="SM103"):
        validate_dcp_topology(
            world_size=4,
            gpus=tuple(_gpu_stub((10, 3), i) for i in range(4)),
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
        stack._use_index_active_width = False
        stack._index_active_width = None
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
    idx._use_active_width = True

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
        seen_pt["active_width"] = None if aw is None else int(aw.item())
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
    assert seen_pt["active_width"] == 21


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
        from hyperflare_recipes.components.head_exchange import _lse_reduce_scatter
        _lse_reduce_scatter(p_out, p_lse, out_att, 1)

        cache_lat = torch.empty((4, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device="meta")
        dst_lat = torch.empty((4, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device="meta")
        start_sp = torch.empty((1,), dtype=torch.int32, device="meta")
        from hyperflare_recipes.components.collectives import _dcp_kv_reconstruct_dynamic_op

        _dcp_kv_reconstruct_dynamic_op(
            cache_lat.view(4, PAGE_RECORDS * LATENT_RECORD_BYTES),
            bt[:1],
            dst_lat.view(4, PAGE_RECORDS * LATENT_RECORD_BYTES),
            start_sp,
            end_sp,
            [cache_lat],
            1,
            False,
        )


def test_glm54_dcp4_real_decode_stack_and_cycle1_construction(monkeypatch):
    """B1 regression: ordinary and speculative DCP decode stacks construct without PreparedSwaSlotBuilder."""
    import hyperflare_recipes.recipes.glm54.mla as mla_mod
    import hyperflare_recipes.recipes.glm54.stack as stack_mod
    from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
    from hyperflare_recipes.recipes.glm54.batch import DecoderMetadata
    from hyperflare_recipes.recipes.glm54.model import Glm54Config, Glm54TextConfig
    from hyperflare_recipes.recipes.glm54.stack import DecoderScratch, PreparedGlm54Stack
    TensorParallelShard = stack_mod.TensorParallelShard

    # Ensure PreparedSwaSlotBuilder is NEVER invoked on DCP decode (would reject width 32 < 128).
    def _forbid_swa_builder(*args, **kwargs):
        raise AssertionError("PreparedSwaSlotBuilder must not be constructed on DCP decode")

    monkeypatch.setattr(stack_mod, "PreparedSwaSlotBuilder", _forbid_swa_builder)
    monkeypatch.setattr(mla_mod, "PreparedSwaSlotBuilder", _forbid_swa_builder)

    # Tiny 2-layer looped config: layer 0 dense, layer 1 in loop [1, 2) with cycle-1 SWA!
    tc = Glm54TextConfig(
        num_hidden_layers=2,
        first_k_dense_replace=2,
        loop_prelude_layers=1,
        loop_layers=1,
        loop_coda_layers=0,
        loop_cycles=2,
        loop_swa_window=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        indexer_types=("full", "full"),
        layer_types=("indexed_attention", "indexed_attention"),
        mlp_layer_types=("dense", "dense"),
    )
    cfg = Glm54Config(text_config=tc)

    class _DummyOp:
        def functional(self, *args, **kwargs):
            return self

    class _DummyLayer:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("swa_slot_builder") is None
            self.attention = SimpleNamespace(swa_slot_builder=None, indexer=None)

        def prepare_cycle1(self, *args, **kwargs):
            assert kwargs.get("swa_slot_builder") is None
            return _DummyLayer()

        def functional(self, *args, **kwargs):
            return self

    class _DummyGate:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(stack_mod, "PreparedGlm54DecoderLayer", _DummyLayer)
    monkeypatch.setattr(stack_mod, "PreparedLoopDampGate", _DummyGate)
    monkeypatch.setattr(stack_mod, "PreparedEmbedding", lambda *a, **kw: _DummyOp())
    monkeypatch.setattr(stack_mod, "PreparedVocabularyProjection", lambda *a, **kw: _DummyOp())
    monkeypatch.setattr(stack_mod, "_warmup_ring_swa_staging", lambda *a, **kw: None)

    head_ex = SimpleNamespace(declare_rows=lambda *a, **kw: None)
    dcp = SimpleNamespace(
        dcp_size=4,
        rank=1,
        rank_tensor=torch.tensor([1], dtype=torch.int64),
        max_superpages=4,
        head_exchange=head_ex,
        kv_reconstruct=SimpleNamespace(declare=lambda *a, **kw: None),
        coordinator=None,
        examples={},
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=SimpleNamespace(world_size=4, rank=1),
        embedding=torch.zeros((16, 6144), dtype=torch.bfloat16),
        host_embedding=None,
        norm=torch.ones((6144,), dtype=torch.bfloat16),
        head=torch.zeros((16, 6144), dtype=torch.bfloat16),
        layers=[SimpleNamespace(mlp=SimpleNamespace()) for _ in range(2)],
        loop_gates=[SimpleNamespace(weight=torch.zeros((6144,), dtype=torch.bfloat16), bias=torch.zeros((6144,), dtype=torch.bfloat16)) for _ in range(2)],
        tiered_moe=None,
        tree=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    norm=SimpleNamespace(weight=None),
                    layers=[SimpleNamespace(), SimpleNamespace()],
                )
            )
        ),
    )
    loop_state = SimpleNamespace(ring_capacity=128, window_tokens=128, cache=torch.zeros((1, 128, 656), dtype=torch.uint8))
    state = SimpleNamespace(
        layers=[
            SimpleNamespace(loop=None),
            SimpleNamespace(loop=loop_state),
        ],
        paged_swa=False,
        loop_start=1,
        loop_end=2,
    )

    for record_swa, verif_w in ((False, 1), (True, 6)):
        rows = 2 * verif_w
        scratch = DecoderScratch.allocate(
            rows,
            4,
            "decode",
            torch.device("cpu"),
            shard=TensorParallelShard(1, 4),
            sample_rows=rows,
            page_tokens=256,
            loop_swa_window=128,
            dcp_size=4,
        )
        assert scratch.mla.swa_selected_indices is not None
        assert scratch.mla.swa_selected_indices.shape == (rows, 32)
        metadata = DecoderMetadata.allocate(
            rows,
            2,
            4,
            torch.device("cpu"),
            samples=rows,
        )
        stack = PreparedGlm54Stack(
            weights,
            scratch,
            state,
            metadata,
            mode="decode",
            session=None,
            name=f"test_dcp_decode_w{verif_w}",
            workspace=None,
            page_tokens=256,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            record_swa=record_swa,
            verification_width=verif_w,
            dcp=dcp,
        )
        assert stack.swa_slot_builder is None
        stack.functional(session=None)
        assert stack._functional is True

    # Also verify PreparedGlm54MLA._init_attention(dual_bank=True) skips PreparedSwaSlotBuilder on DCP decode.
    monkeypatch.setattr(mla_mod, "PreparedSparseMLA", lambda *a, **kw: _DummyOp())
    mla_obj = object.__new__(mla_mod.PreparedGlm54MLA)
    mla_obj.dcp = dcp
    mla_obj.mode = "decode"
    mla_obj.device = torch.device("cpu")
    mla_obj.page_tokens = 256
    mla_obj.blocks_per_page = 1
    mla_obj.rows = 4
    mla_obj.heads = 16
    mla_obj.module = SimpleNamespace(scaling=0.1)
    mla_obj.max_cache_pages = 4
    mla_obj.dcp_size = 4
    mla_obj._extra_page_size = 128
    scratch_dec = DecoderScratch.allocate(
        4, 4, "decode", torch.device("cpu"),
        shard=TensorParallelShard(1, 4), sample_rows=4, page_tokens=256, loop_swa_window=128, dcp_size=4,
    )
    meta_dec = DecoderMetadata.allocate(4, 2, 4, torch.device("cpu"), samples=4)
    layer_state = SimpleNamespace(
        cache=torch.zeros((4, 64, 656), dtype=torch.uint8),
        loop=loop_state,
    )
    attn_op, swa_builder = mla_obj._init_attention(
        scratch=scratch_dec.mla,
        state=layer_state,
        metadata=meta_dec.indexed,
        session=None,
        name="cycle1_test",
        workspace=None,
        dual_bank=True,
        swa_slot_builder=None,
        max_cache_pages=4,
    )
    assert attn_op is not None
    assert swa_builder is None
    assert PreparedSwaSlotBuilder is not None  # sanity import kept


def test_glm54_dcp4_mtp_index_share_2048_saturation_boundary(monkeypatch):
    """R3 Blocker 1 regression: merge_dcp(return_global=True) preserves replicated eviction order."""
    from hyperflare_recipes.recipes.glm54 import dcp as dcp_mod
    from hyperflare_recipes.recipes.glm54.batch import IndexMetadata
    from hyperflare_recipes.recipes.glm54.indexer import PreparedGlm54Indexer
    from hyperflare_recipes.recipes.glm54.speculative import _append_draft_slot

    # Separately construct the rank-major output that owner_topk emits for pos=2046 (0..2046):
    # rank 0 owns [0, 4, ..., 2044] (512), rank 1 owns [1, 5, ..., 2045] (512),
    # rank 2 owns [2, 6, ..., 2046] (512), rank 3 owns [3, 7, ..., 2043] (511).
    # Notice column 2046 in raw rank-major order holds key 2043 (NOT 2046)!
    rank_major = []
    for r in range(DCP_DEGREE):
        rank_major.extend(range(r, 2047, DCP_DEGREE))
    assert len(rank_major) == 2047 and rank_major[-1] == 2043
    owner_out = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32)
    owner_out[0, :2047] = torch.tensor(rank_major, dtype=torch.int32)

    monkeypatch.setattr(dcp_mod, "dcp_filter_global_topk_op", lambda *a, **kw: None)
    idx_stub = object.__new__(PreparedGlm54Indexer)
    idx_stub.dcp = SimpleNamespace(rank_tensor=torch.tensor([0], dtype=torch.int64))
    idx_stub.dcp_size = DCP_DEGREE
    idx_stub.dcp_owner_topk = lambda ids, scores, active, dependencies=(): owner_out.clone()

    meta0 = IndexMetadata.allocate(1, 1, 16, torch.device("cpu"))
    meta0.positions.fill_(2046)
    _, _, merged_global, merged_len = idx_stub.merge_dcp(
        torch.zeros((1, INDEX_TOPK), dtype=torch.int32),
        torch.zeros((1, INDEX_TOPK), dtype=torch.float32),
        meta0,
        return_global=True,
    )
    # Column 2046 must be canonicalized to 2046 (not rank 3's 2043).
    assert int(merged_global[0, 2046].item()) == 2046
    assert int(merged_global[0, 2047].item()) == -1

    # Separately construct the replicated DCP=1 ascending selection for pos=2046.
    replicated_global = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32)
    replicated_global[0, :2047] = torch.arange(2047, dtype=torch.int32)
    dcp1_topk = (replicated_global, torch.tensor([2047], dtype=torch.int32))
    dcp4_global = (merged_global, merged_len)
    active = torch.tensor([True])

    for step_i in range(1, 6):
        new_pos = 2046 + step_i  # 2047, 2048, 2049, 2050, 2051
        new_t = torch.tensor([new_pos], dtype=torch.int64)
        dcp1_topk = _append_draft_slot(dcp1_topk, new_t, active, step_index=step_i)
        dcp4_global = _append_draft_slot(dcp4_global, new_t, active, step_index=step_i)

        g_idx, g_len = dcp4_global
        assert int(g_len[0].item()) == INDEX_TOPK
        assert torch.equal(g_idx, dcp1_topk[0]), (
            f"step={step_i} pos={new_pos}: DCP=4 evicted different column/key than replicated"
        )
        union_across_ranks: set[int] = set()
        total_rank_count = 0
        for r in range(DCP_DEGREE):
            row = g_idx[0]
            owned = row[(row >= 0) & (row <= new_pos) & ((row % DCP_DEGREE) == r)].tolist()
            total_rank_count += len(owned)
            union_across_ranks.update(owned)

        dcp1_set = set(dcp1_topk[0][0, : int(dcp1_topk[1][0].item())].tolist())
        assert total_rank_count == INDEX_TOPK
        assert union_across_ranks == dcp1_set


def test_glm54_dcp4_prefill_attention_max_kv_rows_covers_virtual_pool(monkeypatch):
    """R3 SF1 regression: DCP prefill PreparedSparseMLA max_kv_rows >= device-wide state.cache rows."""
    from hyperflare_recipes.recipes.glm54 import mla as mla_mod
    from hyperflare_recipes.recipes.glm54.batch import IndexMetadata
    from hyperflare_recipes.recipes.glm54.mla import MLAScratch, PreparedGlm54MLA
    from hyperflare_recipes.recipes.glm54.state import LoopMLAState, MLAState

    seen_caps = []

    def _fake_sparse_mla(q, cache, sel, vis, sel_len, out, *, caps, **kw):
        seen_caps.append((caps.max_kv_rows, int(cache.shape[0]) * PAGE_RECORDS, caps.has_extra_cache))
        assert caps.max_kv_rows >= int(cache.shape[0]) * PAGE_RECORDS
        return SimpleNamespace(plan=None, output=out, return_lse=caps.return_lse)

    monkeypatch.setattr(mla_mod, "PreparedSparseMLA", _fake_sparse_mla)
    monkeypatch.setattr(mla_mod, "PreparedSwaSlotBuilder", lambda *a, **kw: SimpleNamespace())

    dev = torch.device("cpu")
    # Single-request context = 4,096 tokens (16 superpages * 256), while device-wide virtual pool
    # holds 80 local pages (5,120 rows > 4,096)!
    dcp_stub = SimpleNamespace(dcp_size=4, max_superpages=16, coordinator=None, examples={})
    for dual in (False, True):
        obj = object.__new__(PreparedGlm54MLA)
        obj.dcp = dcp_stub
        obj.dcp_size = 4
        obj.mode = "prefill"
        obj.rows = 16
        obj.heads = 16
        obj.device = dev
        obj.blocks_per_page = 1
        obj.module = SimpleNamespace(scaling=1.0)
        obj._extra_page_size = LOOP_SWA_WINDOW
        obj._paged_swa = False

        loop_st = LoopMLAState.allocate(80, dev, page_tokens=256, ring_capacity=LOOP_SWA_WINDOW, dcp_size=4) if dual else None
        state = MLAState(
            cache=torch.zeros((80, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=dev),
            index=None,
            loop=loop_st,
        )
        scratch = MLAScratch.allocate(
            16, 16, 16, "prefill", dev, page_tokens=256, has_indexer=False, has_swa=dual, dcp_size=4
        )
        meta = IndexMetadata.allocate(16, 1, 16, dev)
        obj._init_attention(
            scratch=scratch, state=state, metadata=meta, session=None, name=f"test_sf1_d{int(dual)}",
            workspace=None, dual_bank=dual, swa_slot_builder=None, max_cache_pages=16,
        )
    assert len(seen_caps) == 2
    assert all(cap >= cache_rows for cap, cache_rows, _ in seen_caps)
    assert all(cap == 80 * PAGE_RECORDS for cap, _, _ in seen_caps)


def test_glm54_dcp4_standalone_prefill_rejects_missing_linear_slabs():
    """R3 SF2 regression: DCP prefill MLA (and standalone MTP prefill) fails closed before KV write."""
    from hyperflare_recipes.recipes.glm54.batch import IndexMetadata
    from hyperflare_recipes.recipes.glm54.mla import PreparedGlm54MLA
    from hyperflare_recipes.recipes.glm54.mtp import PreparedGlm54MTP

    writer_called = False

    def _boom_writer(*a, **kw):
        nonlocal writer_called
        writer_called = True

    mla = object.__new__(PreparedGlm54MLA)
    mla.cache_only = False
    mla.dual_bank = False
    mla._functional = True
    mla.dcp = SimpleNamespace(dcp_size=4)
    mla.mode = "prefill"
    mla.indexer = object()
    mla.writer = _boom_writer
    mla.state = SimpleNamespace(cache=torch.full((2, 64, 656), 0x44, dtype=torch.uint8))
    before = mla.state.cache.clone()
    meta = IndexMetadata.allocate(1, 1, 2, torch.device("cpu"))
    dummy = torch.zeros((4, 64, 656), dtype=torch.uint8)

    with pytest.raises(ValueError, match=r"linear_latent_cache"):
        mla.forward(torch.zeros((1, 6144), dtype=torch.bfloat16), meta)
    with pytest.raises(ValueError, match=r"linear_index_cache"):
        mla.forward(torch.zeros((1, 6144), dtype=torch.bfloat16), meta, linear_latent_cache=dummy)
    assert not writer_called
    assert torch.equal(mla.state.cache, before)

    # Standalone PreparedGlm54MTP(mode="prefill", cache_only=False, dcp=ctx) calling attention without slabs
    # must fail closed before mutating cache!
    mtp = object.__new__(PreparedGlm54MTP)
    mtp.cache_only = False
    mtp.dcp = mla.dcp
    mtp.attention = mla
    mtp.attention_reduce = object()
    mtp.moe = object()
    mtp.mlp_reduce = object()
    mtp.head = object()
    mtp.post_attention_layernorm_weight = torch.ones((6144,), dtype=torch.bfloat16)
    mtp.shared_head_norm_weight = torch.ones((6144,), dtype=torch.bfloat16)
    mtp._embed_and_project = lambda m: (
        torch.zeros((1, 6144), dtype=torch.bfloat16),
        torch.zeros((1, 6144), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match=r"linear_latent_cache"):
        mtp.forward(SimpleNamespace(indexed=meta))
    assert not writer_called


def test_glm54_dcp4_sm120_exact_admission_rejects_sm110_and_mixed():
    """R3 SF3 regression: DCP topology admission requires every known GPU capability == (12, 0)."""
    from hyperflare_recipes.recipes.glm54.dcp import dcp_topology_error, validate_dcp_topology
    from hyperflare_recipes.recipes.glm54.recipe import RECIPE

    sm110_4 = tuple(_gpu_stub((11, 0), i) for i in range(4))
    mixed_4 = (_gpu_stub((12, 0), 0), _gpu_stub((12, 0), 1), _gpu_stub((12, 0), 2), _gpu_stub((11, 0), 3))
    unknown_4 = tuple(_gpu_stub(None, i) for i in range(4))
    sm120_4 = tuple(_gpu_stub((12, 0), i) for i in range(4))

    assert dcp_topology_error(world_size=4, gpus=sm120_4) is None
    assert dcp_topology_error(world_size=4, gpus=unknown_4) is None

    for bad_gpus in (sm110_4, mixed_4):
        err = dcp_topology_error(world_size=4, gpus=bad_gpus)
        assert err is not None and "SM120" in err
        with pytest.raises(ValueError, match=r"SM120"):
            validate_dcp_topology(world_size=4, gpus=bad_gpus)
        from dataclasses import replace as _replace
        params = _replace(RECIPE.parameters, dcp=True)
        with pytest.raises(UsageError, match=r"SM120"):
            params.validate(ParameterContext(recipe=RECIPE, world_size=4, gpus=bad_gpus))


def test_glm54_dcp4_release_declaration_examples(monkeypatch):
    """Blocker 2 regression: release_declaration_examples + session owner release expire dst storages."""
    import gc
    from b12x.comm import pcie
    from b12x.preparation import DetectedDevice, PreparationSession
    from ignition.preparation.tuning import RecordedPreparationSession
    from torch.multiprocessing.reductions import StorageWeakRef

    from hyperflare_recipes.components.collectives import release_preparation_session_owners as _release_preparation_session_owners
    from hyperflare_recipes.recipes.glm54.dcp import Glm54DcpContext, PreparedGlm54DcpReconstruct

    session = object.__new__(RecordedPreparationSession)
    PreparationSession.__init__(session, device=DetectedDevice(None, None), compile_workers=0, prime=False)
    session._tune_status = "collecting"
    session._recorded_requests = {}
    session._benchmark_resources = {}
    session._finalizers = []

    class _FakePlan:
        def request(self, *, name, prepare_call, collective):
            return SimpleNamespace(
                name=name,
                prepare_call=prepare_call,
                collective=collective,
                retain_benchmark_call=False,
                plan=self,
            )

    monkeypatch.setattr(pcie, "owner_query_from_runtime", lambda runtime, *, surface, call: (surface, call["local_page_bytes"]))
    monkeypatch.setattr(pcie, "owner_plan", lambda query, *, runtime: _FakePlan())
    monkeypatch.setattr(pcie, "owner_collective", lambda runtime, *, key: SimpleNamespace(key=key, ranks=(0, 1, 2, 3)))

    fake_rt = SimpleNamespace(world_size=4, rank=0, prepare_kernel=lambda **kw: None)
    recon = PreparedGlm54DcpReconstruct(runtime=fake_rt, max_superpages=4, device=torch.device("cpu"))
    ctx = Glm54DcpContext(
        dcp_size=4,
        rank=0,
        rank_tensor=torch.tensor([0], dtype=torch.int64),
        max_superpages=4,
        head_exchange=None,  # type: ignore[arg-type]
        topk_owner=None,
        topk_allgather=None,
        kv_reconstruct_runtime=fake_rt,
        kv_reconstruct=recon,
        identity_page_table=torch.arange(16, dtype=torch.int32).view(1, 16),
        coordinator=None,
        examples={},
    )
    recon.declare(session=session, coordinator=None, examples=ctx.examples, name="test.dcp_kv_recon")
    latent_dst = next(v for k, v in ctx.examples.items() if k[0] == "dcp_kv_recon.dst.latent")
    index_dst = next(v for k, v in ctx.examples.items() if k[0] == "dcp_kv_recon.dst.index")
    assert len(session._recorded_requests) == 2

    latent_ref = StorageWeakRef(latent_dst.untyped_storage())
    index_ref = StorageWeakRef(index_dst.untyped_storage())
    del latent_dst, index_dst
    assert not latent_ref.expired() and not index_ref.expired()

    # Clearing ctx.examples alone leaves session._recorded_requests pinning the closures.
    ctx.release_declaration_examples()
    gc.collect()
    assert len(ctx.examples) == 0
    assert not latent_ref.expired() and not index_ref.expired()

    # Releasing session owners frees both 656B latent and 132B index dst storages immediately.
    _release_preparation_session_owners(session)
    gc.collect()
    assert len(session._recorded_requests) == 0
    assert latent_ref.expired() and index_ref.expired()


def test_glm54_dcp4_standalone_allocate_helpers():
    """SF2 regression: standalone state/scratch .allocate() helpers honor dcp_size=4."""
    from hyperflare_recipes.recipes.glm54.decoder import LayerScratch
    from hyperflare_recipes.recipes.glm54.indexer import IndexState
    from hyperflare_recipes.recipes.glm54.model import Glm54TextConfig
    from hyperflare_recipes.recipes.glm54.state import DecoderState, LoopMLAState, MLAState

    dev = torch.device("cpu")
    idx_state = IndexState.allocate(4, dev, page_tokens=256, dcp_size=4)
    assert idx_state.cache.shape[0] == 4

    mla_state = MLAState.allocate(4, dev, page_tokens=256, dcp_size=4)
    assert mla_state.cache.shape[0] == 4

    loop_state = LoopMLAState.allocate(4, dev, page_tokens=256, dcp_size=4)
    assert loop_state.cache.shape[0] == 4

    tc = Glm54TextConfig(
        num_hidden_layers=4,
        first_k_dense_replace=3,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_coda_layers=1,
        loop_cycles=2,
        indexer_types=("full", "shared", "full", "shared"),
        layer_types=("indexed_attention",) * 4,
        mlp_layer_types=("dense", "dense", "dense", "sparse"),
    )
    dec_state = DecoderState.allocate(tc, 4, dev, page_tokens=256, dcp_size=4)
    assert dec_state.layers[0].cache.shape[0] == 4
    assert dec_state.layers[0].index is not None
    assert dec_state.layers[0].index.cache.shape[0] == 4

    layer_scratch = LayerScratch.allocate(
        4, 4, dev, sparse=True, blocks=4, mode="decode", page_tokens=256, dcp_size=4
    )
    assert layer_scratch.attention.dcp_q_all is not None
    assert layer_scratch.attention.dcp_attended_all is not None
    assert layer_scratch.attention.dcp_lse_all is not None
    assert layer_scratch.attention.swa_selected_indices is not None
    assert layer_scratch.attention.swa_selected_indices.shape == (4, 32)
    assert layer_scratch.attention.index is not None
    assert layer_scratch.attention.index.page_table.shape == (4, 4)


def test_prepared_lse_reduce_scatter_base2_roce_guard_and_pcie_forwarding(monkeypatch):
    """SF3 regression: PreparedLseReduceScatter fails closed on RoCE and forwards base-2 flag on PCIe."""
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives as coll_mod
    from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter

    p_out = torch.zeros((2, 64, 512), dtype=torch.bfloat16)
    p_lse = torch.zeros((2, 64), dtype=torch.float32)
    out = torch.zeros((2, 16, 512), dtype=torch.bfloat16)

    # 1. RoCE runtime must fail closed when is_lse_base_on_e=False.
    monkeypatch.setattr(coll_mod, "_roce", lambda rt: True)
    with pytest.raises(ValueError, match=r"is_lse_base_on_e=True"):
        PreparedLseReduceScatter(
            p_out,
            p_lse,
            out,
            runtime=SimpleNamespace(world_size=4),
            session=None,
            coordinator=None,
            name="test.lse_rs.roce",
            is_lse_base_on_e=False,
        )

    # 2. PCIe runtime must forward call["is_lse_base_on_e"] == False into query_from_runtime.
    seen_calls: list[dict] = []
    monkeypatch.setattr(coll_mod, "_roce", lambda rt: False)
    monkeypatch.setattr(
        pcie,
        "query_from_runtime",
        lambda rt, *, surface, call: (seen_calls.append(dict(call)) or (surface, call)),
    )
    monkeypatch.setattr(pcie, "plan", lambda query, *, runtime: SimpleNamespace(query=query))
    fake_pcie_rt = SimpleNamespace(
        total_heads=64,
        heads_per_rank=16,
        head_dim=512,
        max_batch_size=8,
    )
    ex = PreparedLseReduceScatter(
        p_out,
        p_lse,
        out,
        runtime=fake_pcie_rt,
        session=None,
        coordinator=None,
        name="test.lse_rs.pcie",
        is_lse_base_on_e=False,
    )
    assert ex.is_lse_base_on_e is False
    assert len(seen_calls) == 1
    assert seen_calls[0]["is_lse_base_on_e"] is False


def test_glm54_dcp4_mtp_scratch_none_forwards_dcp_size(monkeypatch):
    """SF2 regression: PreparedGlm54MTP(..., dcp=ctx, scratch=None) passes dcp_size=4 to MTPScratch.allocate."""
    import hyperflare_recipes.recipes.glm54.mtp as mtp_mod
    from hyperflare_recipes.recipes.glm54.model import Glm54Config, Glm54TextConfig
    from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata, MTPScratch, PreparedGlm54MTP

    seen_dcp_sizes: list[int] = []
    real_alloc = MTPScratch.allocate

    def _spy_alloc(*args, **kwargs):
        seen_dcp_sizes.append(int(kwargs.get("dcp_size", 1)))
        return real_alloc(*args, **kwargs)

    monkeypatch.setattr(MTPScratch, "allocate", classmethod(lambda cls, *a, **kw: _spy_alloc(*a, **kw)))
    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(mtp_mod, "prepare_projection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(mtp_mod, "PreparedGlm54MLA", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))

    tc = Glm54TextConfig(num_hidden_layers=4, first_k_dense_replace=3, loop_prelude_layers=1, loop_layers=2, loop_coda_layers=1, loop_cycles=2, indexer_types=("full", "shared", "full", "shared"), layer_types=("indexed_attention",) * 4, mlp_layer_types=("dense", "dense", "dense", "sparse"))
    cfg = Glm54Config(text_config=tc)
    dev = torch.device("cpu")
    meta = DraftMetadata(2, 2, 4, dev, page_tokens=256)
    dcp = SimpleNamespace(dcp_size=4, rank=0, rank_tensor=torch.tensor([0], dtype=torch.int64))
    weights = SimpleNamespace(
        config=cfg,
        shard=SimpleNamespace(world_size=4, rank=0),
        embedding=torch.zeros((16, 6144), dtype=torch.bfloat16),
        host_embedding=None,
        head=torch.zeros((16, 6144), dtype=torch.bfloat16),
        mtp=SimpleNamespace(
            tensors={
                "enorm": torch.ones((6144,), dtype=torch.bfloat16),
                "hnorm": torch.ones((6144,), dtype=torch.bfloat16),
                "input_layernorm": torch.ones((6144,), dtype=torch.bfloat16),
                "eh_proj": torch.zeros((6144, 12288), dtype=torch.bfloat16),
            },
            attention=SimpleNamespace(),
            mlp=SimpleNamespace(),
            draft_head=None,
        ),
    )
    mtp_obj = PreparedGlm54MTP(
        weights,
        SimpleNamespace(),
        meta,
        mode="decode",
        session=None,
        name="mtp_dcp4_test",
        workspace=None,
        page_tokens=256,
        scratch=None,
        cache_only=True,
        dcp=dcp,
    )
    assert seen_dcp_sizes == [4]
    assert mtp_obj.scratch is not None
    assert mtp_obj.scratch.attention.dcp_q_all is not None
    assert mtp_obj.scratch.attention.dcp_attended_all is not None
    assert mtp_obj.scratch.attention.dcp_lse_all is not None
    assert mtp_obj.scratch.attention.index is not None
    assert mtp_obj.scratch.attention.index.page_table.shape[1] == 4  # 1 block/superpage, NOT 4*4=16


def test_glm54_dcp4_bound_mla_fails_before_cache_write():
    """SF5/Nit 1 regression: bound DCP MLA (decode & prefill) and linear_*_cache overrides fail closed."""
    from hyperflare_recipes.recipes.glm54.batch import IndexMetadata
    from hyperflare_recipes.recipes.glm54.mla import PreparedGlm54MLA

    writer_called = False

    def _boom_writer(*args, **kwargs):
        nonlocal writer_called
        writer_called = True

    for mode in ("decode", "prefill"):
        mla = object.__new__(PreparedGlm54MLA)
        mla.cache_only = False
        mla.dual_bank = False
        mla._functional = False
        mla.dcp = SimpleNamespace(dcp_size=4)
        mla.mode = mode
        mla.writer = _boom_writer
        mla.state = SimpleNamespace(cache=torch.full((2, 64, 656), 0x33, dtype=torch.uint8))
        before = mla.state.cache.clone()

        meta = IndexMetadata.allocate(1, 1, 2, torch.device("cpu"))
        with pytest.raises(RuntimeError, match=r"functional\(\)"):
            mla.forward(torch.zeros((1, 6144), dtype=torch.bfloat16), meta)
        assert not writer_called
        assert torch.equal(mla.state.cache, before)

    # Bound non-DCP MLA must also reject linear_latent_cache / linear_index_cache overrides.
    non_dcp_mla = object.__new__(PreparedGlm54MLA)
    non_dcp_mla.cache_only = False
    non_dcp_mla.dual_bank = False
    non_dcp_mla._functional = False
    non_dcp_mla.dcp = None
    non_dcp_mla.mode = "prefill"
    non_dcp_mla.writer = _boom_writer
    non_dcp_mla.state = SimpleNamespace(cache=torch.full((2, 64, 656), 0x33, dtype=torch.uint8))
    meta = IndexMetadata.allocate(1, 1, 2, torch.device("cpu"))
    dummy = torch.zeros((1, 64, 656), dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"linear_latent_cache"):
        non_dcp_mla.forward(torch.zeros((1, 6144), dtype=torch.bfloat16), meta, linear_latent_cache=dummy)
    with pytest.raises(ValueError, match=r"linear_index_cache"):
        non_dcp_mla.forward(torch.zeros((1, 6144), dtype=torch.bfloat16), meta, linear_index_cache=dummy)
    assert not writer_called


def test_glm54_dcp4_identity_payload_preserves_default_off():
    """Nit 2 regression: tuning/server identity payload omits 'dcp' when dcp=False."""
    import inspect
    from hyperflare_recipes.recipes.glm54 import bootstrap as glm54_boot

    src = inspect.getsource(glm54_boot)
    assert '**({"dcp": True} if config.dcp else {})' in src
    assert '"dcp": config.dcp' not in src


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

    # Test 132B planar FP8 index repack bit-exactness across end_sp in {0, 16, 300} (> _REPACK_MAX_CTAS=256).
    max_sp = 300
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

    for active_sp in (16, 300):
        dst.fill_(0xAB)
        end_sp.fill_(active_sp)
        _repack_dcp_index_pages_op(raw, dst, end_sp, max_sp, 4)
        torch.cuda.synchronize()
        raw_cpu = raw.cpu().view(max_sp, DCP_DEGREE, page_bytes_idx)
        dst_cpu = dst.cpu().view(max_sp * DCP_DEGREE, page_bytes_idx)
        # Verify complete active prefix on boundary and strided superpages (including > 256!)
        check_sps = (0, 1, active_sp - 1) if active_sp <= 16 else (0, 1, 255, 256, active_sp - 1)
        for sp in check_sps:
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
        # Untouched suffix [active_sp * 4 :] remains 0xAB.
        if active_sp < max_sp:
            assert (dst_cpu[active_sp * DCP_DEGREE :] == 0xAB).all()


# ---------------------------------------------------------------------------
# 4-GPU TP=4 Pure DCP=4 CUDA parity tests (gated by FLARE_RUN_CUDA_TESTS=1 & FLARE_RUN_TP_CUDA_TESTS=1)
# ---------------------------------------------------------------------------




def test_glm54_dcp4_standalone_indexer_prefill_rejects_incomplete_before_write():
    """R4 Should Fix 1: standalone DCP prefill indexer must fail closed before writing keys."""
    from hyperflare_recipes.recipes.glm54.indexer import PreparedGlm54Indexer
    from hyperflare_recipes.recipes.glm54.state import IndexMetadata

    for functional_mode, pass_cache, pass_table in (
        (False, True, True),
        (True, False, True),
        (True, True, False),
        (True, False, False),
    ):
        idx = object.__new__(PreparedGlm54Indexer)
        idx.dcp = object()
        idx.dcp_size = DCP_DEGREE
        idx.mode = "prefill"
        idx._functional = functional_mode
        sentinel = torch.full((4, PAGE_RECORDS, INDEX_RECORD_BYTES), 0x5A, dtype=torch.uint8)
        idx.cache = sentinel.clone()
        write_called = {"called": False}

        def _fail_proj(_x):
            write_called["called"] = True
            raise AssertionError("key_projection must not run before DCP prefill validation")

        idx.key_projection = _fail_proj
        meta = IndexMetadata.allocate(4, 1, 4, torch.device("cpu"))
        meta.positions.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int64))
        src = torch.zeros((4, 6144), dtype=torch.bfloat16)
        q_res = torch.zeros((4, 6144), dtype=torch.bfloat16)
        lin_cache = torch.zeros((4, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8) if pass_cache else None
        lin_pt = torch.zeros((1, 4), dtype=torch.int32) if pass_table else None

        with pytest.raises(ValueError, match="DCP prefill PreparedGlm54Indexer"):
            idx.forward(
                src,
                q_res,
                meta,
                linear_index_cache=lin_cache,
                linear_page_table=lin_pt,
            )
        assert not write_called["called"]
        assert torch.equal(idx.cache, sentinel)


def test_glm54_dcp4_owner_topk_cutoff_last_cpu():
    """R4 Should Fix 2: owner_topk_fused(cutoff_last=True) places exact minimum surviving key at col K-1."""
    from hyperflare_recipes.components.owner_topk import owner_topk_fused

    rows, owner_rows, world, local_topk, topk = 4, 1, 4, 16, 16
    width = world * local_topk
    # Make scores share identical upper 24 bits near the cutoff to verify full 32-bit refinement!
    ids = torch.arange(width, dtype=torch.int32).reshape(1, width)
    # 64 distinct scores: 100.0 + i * 1e-4, scrambled across ranks
    perm = torch.tensor([(i * 19 + 7) % width for i in range(width)], dtype=torch.int64)
    scores_flat = torch.empty((width,), dtype=torch.float32)
    for rank_pos, orig_idx in enumerate(perm.tolist()):
        scores_flat[orig_idx] = 100.0 + float(rank_pos) * 1e-4
    scores = scores_flat.reshape(1, width)
    active = torch.tensor([True, False, False, False], dtype=torch.bool)
    rank = torch.tensor([0], dtype=torch.int64)

    out_default = torch.full((owner_rows, topk), -1, dtype=torch.int32)
    out_cutoff = torch.full((owner_rows, topk), -1, dtype=torch.int32)
    owner_topk_fused(
        ids, scores, None, active, rank, out_default,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=local_topk, topk=topk,
        encode_bf16=False, group_records=0, cutoff_last=False,
    )
    owner_topk_fused(
        ids, scores, None, active, rank, out_cutoff,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=local_topk, topk=topk,
        encode_bf16=False, group_records=0, cutoff_last=True,
    )
    # Exact same K-element set
    assert set(out_cutoff[0].tolist()) == set(out_default[0].tolist())
    # Exact 16th-highest-scoring (minimum surviving) entry MUST sit at column K-1
    expected_min_id = int(perm[width - topk].item())
    assert int(out_cutoff[0, topk - 1].item()) == expected_min_id




def test_glm54_dcp4_planning_4gpu_and_8gpu_hosts():
    """R5 Should Fix 2: filter_world_sizes keeps only TP=4 under --dcp across 4x and 8x SM120 hosts."""
    from dataclasses import replace

    from ignition import planning
    from ignition.errors import CapacityError
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes import resolve

    gib = 1024**3
    sm120_96g = int(95.59 * gib)
    model = resolve("glm-5.4-nvfp4")
    dcp_resident = replace(model.recipe.parameters, dcp=True)
    dcp_offload = replace(
        model.recipe.parameters,
        dcp=True,
        tiered_moe_offload=replace(
            model.recipe.parameters.tiered_moe_offload, enabled=True
        ),
    )

    def _sm120(i: int, free_b: int, total_b: int):
        return planning.Gpu(i, "RTX PRO 6000 Blackwell", f"GPU-{i:04d}", total_b, free_b, (12, 0))

    ctx_any = ParameterContext(world_size=None, gpus=(), explicit_flags=frozenset({"--dcp"}))
    assert dcp_resident.filter_world_sizes((4, 8), ctx_any) == (4,)
    assert model.recipe.parameters.filter_world_sizes((4, 8), ctx_any) == (4, 8)

    # 1. 4x 96 GiB SM120: resident fails with CapacityError (--enable-offload relief); offload fits TP=4!
    gpus_4x96 = tuple(_sm120(i, sm120_96g, 96 * gib) for i in range(4))
    fit_4_res = planning.fit(model.recipe, model.checkpoint, gpus_4x96, parameters=dcp_resident, reserve_bytes=0)
    assert not fit_4_res.fits
    with pytest.raises(CapacityError) as exc_4:
        planning.plan(model.recipe, model.checkpoint, gpus_4x96, parameters=dcp_resident, reserve_bytes=0)
    assert "--enable-offload --offload-only" in str(exc_4.value)

    plan_4_off = planning.plan(model.recipe, model.checkpoint, gpus_4x96, parameters=dcp_offload, reserve_bytes=0)
    assert plan_4_off.fits
    assert plan_4_off.world_size == 4
    assert plan_4_off.page_tokens == 256

    # 2. 4x 180 GiB SM120: resident DCP fits cleanly at TP=4 with 256-token pages!
    gpus_4x180 = tuple(_sm120(i, 176 * gib, 180 * gib) for i in range(4))
    plan_4_180 = planning.plan(model.recipe, model.checkpoint, gpus_4x180, parameters=dcp_resident, reserve_bytes=0)
    assert plan_4_180.fits
    assert plan_4_180.world_size == 4
    assert plan_4_180.page_tokens == 256

    # 3. 8x 96 GiB SM120: auto-plan stays on TP=4 (never probes TP=8 into UsageError!),
    #    surfacing CapacityError with offload guidance when resident, and fitting TP=4 with offload!
    gpus_8x96 = tuple(_sm120(i, sm120_96g, 96 * gib) for i in range(8))
    with pytest.raises(CapacityError) as exc_8:
        planning.plan(model.recipe, model.checkpoint, gpus_8x96, parameters=dcp_resident, reserve_bytes=0)
    assert "--enable-offload --offload-only" in str(exc_8.value)

    plan_8_off = planning.plan(model.recipe, model.checkpoint, gpus_8x96, parameters=dcp_offload, reserve_bytes=0)
    assert plan_8_off.fits
    assert plan_8_off.world_size == 4
    assert plan_8_off.page_tokens == 256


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
    clean_exit = False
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
        q_full = torch.randn((rows, 64, 576), dtype=torch.bfloat16, device=device) * 0.25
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

            # Declare Section C (multi-step MTP IndexShare saturation boundary at rows=1) in the same session.
            mtp_kv_tokens = 2056
            mtp_sp = (mtp_kv_tokens + DCP_PAGE_TOKENS - 1) // DCP_PAGE_TOKENS
            mtp_global_kv = torch.zeros(
                (mtp_sp * DCP_DEGREE, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
            )
            mtp_local_kv = torch.zeros(
                (mtp_sp, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
            )
            torch.manual_seed(99)
            mtp_lat_all = torch.randn((mtp_kv_tokens, 512), dtype=torch.bfloat16, device=device) * 0.25
            mtp_kpe_all = torch.randn((mtp_kv_tokens, 64), dtype=torch.bfloat16, device=device) * 0.25
            mtp_pos_all = torch.arange(mtp_kv_tokens, dtype=torch.int64, device=device)
            mtp_bt_l = torch.arange(mtp_sp, dtype=torch.int32, device=device).view(1, -1)
            mtp_req_all = torch.zeros((mtp_kv_tokens,), dtype=torch.int32, device=device)
            mtp_l_slots = compute_dcp_token_slots(
                mtp_pos_all, mtp_bt_l, mtp_req_all, dcp_rank=rank, dcp_size=DCP_DEGREE, page_tokens=DCP_PAGE_TOKENS
            )
            mtp_q_full = torch.randn((1, 64, 576), dtype=torch.bfloat16, device=device) * 0.25
            mtp_q_local = mtp_q_full[:, rank * 16 : (rank + 1) * 16, :].contiguous()
            mtp_g_sel = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            mtp_g_sel[0, :2047] = torch.arange(2047, dtype=torch.int32, device=device)
            mtp_g_len = torch.tensor([2047], dtype=torch.int32, device=device)
            mtp_g_vis = torch.tensor([2047], dtype=torch.int32, device=device)
            mtp_l_sel = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            mtp_l_len = torch.zeros((1,), dtype=torch.int32, device=device)
            mtp_l_vis = torch.tensor([512], dtype=torch.int32, device=device)
            mtp_ref_out = torch.empty((1, 16, 512), dtype=torch.bfloat16, device=device)
            mtp_dcp_out = torch.empty((1, 64, 512), dtype=torch.bfloat16, device=device)
            mtp_dcp_lse = torch.empty((1, 64), dtype=torch.float32, device=device)

            mtp_writer_g = PreparedGlmNsaLatentCacheWriter(
                mtp_lat_all, mtp_kpe_all, mtp_global_kv, mtp_pos_all, session=session, name="mtp_w_g"
            )
            mtp_writer_g.functional(session=session)
            mtp_writer_l = PreparedGlmNsaLatentCacheWriter(
                mtp_lat_all, mtp_kpe_all, mtp_local_kv, mtp_l_slots, session=session, name="mtp_w_l"
            )
            mtp_writer_l.functional(session=session)
            head_ex.declare_rows(1, session=session, coordinator=coordinator, natural_log=False)
            mtp_ref_attn = PreparedSparseMLA(
                mtp_q_local,
                mtp_global_kv,
                mtp_g_sel,
                mtp_g_vis,
                mtp_g_len,
                mtp_ref_out,
                caps=sparse_mla.Caps(
                    device=device,
                    num_q_heads=16,
                    max_q_rows=1,
                    max_width=INDEX_TOPK,
                    softmax_scale=scale,
                    max_batch=1,
                    max_kv_rows=mtp_sp * DCP_DEGREE * PAGE_RECORDS,
                    kv_dtype=torch.uint8,
                    head_dim=576,
                    v_head_dim=512,
                    page_size=PAGE_RECORDS,
                    model_type=sparse_mla.ModelType.GLM_NSA,
                    cache_record_bytes=LATENT_RECORD_BYTES,
                    has_extra_cache=False,
                    return_lse=False,
                    mode="decode",
                ),
                session=session,
                name="mtp_ref_attn",
                workspace=arena,
            )
            mtp_ref_attn.functional(session=session)
            mtp_dcp_attn = PreparedSparseMLA(
                mtp_q_full,
                mtp_local_kv,
                mtp_l_sel,
                mtp_l_vis,
                mtp_l_len,
                mtp_dcp_out,
                caps=sparse_mla.Caps(
                    device=device,
                    num_q_heads=64,
                    max_q_rows=1,
                    max_width=INDEX_TOPK,
                    softmax_scale=scale,
                    max_batch=1,
                    max_kv_rows=mtp_sp * PAGE_RECORDS,
                    kv_dtype=torch.uint8,
                    head_dim=576,
                    v_head_dim=512,
                    page_size=PAGE_RECORDS,
                    model_type=sparse_mla.ModelType.GLM_NSA,
                    cache_record_bytes=LATENT_RECORD_BYTES,
                    has_extra_cache=False,
                    return_lse=True,
                    mode="decode",
                ),
                session=session,
                name="mtp_dcp_attn",
                workspace=arena,
                lse=mtp_dcp_lse,
            )
            mtp_dcp_attn.functional(session=session)

            session.tune()

            # A. Reconstruct bit-exactness across end_sp in {0, 3}, CUDA graph, AND SM-40.
            # SF3: Generate deterministic data varying by physical page, record, rank, AND byte offset
            # (non-periodic mod 256) and compare the COMPLETE reconstructed prefix + untouched suffix.
            lat_byte_offs = torch.arange(LATENT_RECORD_BYTES, dtype=torch.int32)
            idx_data_offs = torch.arange(128, dtype=torch.int32)
            idx_scale_offs = torch.arange(4, dtype=torch.int32)

            def _make_rank_pages(r_id: int) -> tuple[torch.Tensor, torch.Tensor]:
                lat_r = torch.empty((max_sp, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8)
                idx_r = torch.empty((max_sp, PAGE_RECORDS * INDEX_RECORD_BYTES), dtype=torch.uint8)
                for sp in range(max_sp):
                    for k in range(PAGE_RECORDS):
                        base = sp * 997 + k * 37 + r_id * 131
                        lat_r[sp, k] = ((base + lat_byte_offs * 13) % 251).to(torch.uint8)
                        idx_r[sp, k * 128 : (k + 1) * 128] = (
                            (base * 3 + idx_data_offs * 17 + 7) % 241
                        ).to(torch.uint8)
                        idx_r[sp, 8192 + k * 4 : 8192 + (k + 1) * 4] = (
                            (base * 5 + idx_scale_offs * 29 + 19) % 239
                        ).to(torch.uint8)
                return lat_r, idx_r

            lat_local_cpu, idx_local_cpu = _make_rank_pages(rank)
            lat_local = lat_local_cpu.to(device)
            idx_local = idx_local_cpu.view(max_sp, PAGE_RECORDS, INDEX_RECORD_BYTES).to(device)

            pt = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device=device)
            pt_list = pt[0].cpu().tolist()
            # Build complete expected prefix for logical_sp in 0..2 from all 4 ranks.
            all_lat_ref = [_make_rank_pages(r_id)[0] for r_id in range(DCP_DEGREE)]
            all_idx_ref = [_make_rank_pages(r_id)[1] for r_id in range(DCP_DEGREE)]
            expected_lat = torch.empty((3 * DCP_DEGREE, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8)
            expected_idx = torch.empty((3 * DCP_DEGREE, PAGE_RECORDS * INDEX_RECORD_BYTES), dtype=torch.uint8)
            for logical_sp in range(3):
                phys_sp = pt_list[logical_sp]
                for g_off in range(DCP_PAGE_TOKENS):
                    r_owner = g_off % DCP_DEGREE
                    k_local = g_off // DCP_DEGREE
                    g_page = logical_sp * DCP_DEGREE + (g_off // PAGE_RECORDS)
                    p_off = g_off % PAGE_RECORDS
                    expected_lat[g_page, p_off] = all_lat_ref[r_owner][phys_sp, k_local]
                    expected_idx[g_page, p_off * 128 : (p_off + 1) * 128] = all_idx_ref[r_owner][
                        phys_sp, k_local * 128 : (k_local + 1) * 128
                    ]
                    expected_idx[g_page, 8192 + p_off * 4 : 8192 + (p_off + 1) * 4] = all_idx_ref[r_owner][
                        phys_sp, 8192 + k_local * 4 : 8192 + (k_local + 1) * 4
                    ]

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
                dst_lat_cpu = dst_lat.cpu()
                dst_idx_cpu = dst_idx.cpu().view(max_sp * DCP_DEGREE, PAGE_RECORDS * INDEX_RECORD_BYTES)
                # Compare COMPLETE prefix across every page, record, and byte offset.
                assert torch.equal(dst_lat_cpu[: 3 * DCP_DEGREE], expected_lat)
                assert torch.equal(dst_idx_cpu[: 3 * DCP_DEGREE], expected_idx)
                # Verify untouched suffix [3 * DCP_DEGREE :] remains poisoned.
                assert (dst_lat_cpu[3 * DCP_DEGREE :] == 0x5A).all()
                assert (dst_idx_cpu[3 * DCP_DEGREE :] == 0x3C).all()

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
                    max_diff = float((a - b).abs().max().item())
                    assert cos >= 0.99999, f"graph rank={rank} dual={dual} row={active_row} cos={cos}"
                    assert max_diff < 1e-2, f"graph rank={rank} dual={dual} row={active_row} max_diff={max_diff}"
                assert torch.all(out_graph[3] == 0.0)

            # C. Multi-step MTP IndexShare 4-GPU parity at the 2,048 saturation boundary
            #    (pos = 2046 -> 2047 -> 2048 -> 2049): verify exact 2,048 global key union
            #    AND matching 4-GPU SparseMLA + Glm54DcpHeadExchange draft attention outputs.
            from hyperflare_recipes.recipes.glm54.speculative import _append_draft_slot

            mtp_writer_g(mtp_lat_all, mtp_kpe_all, mtp_pos_all, cache=mtp_global_kv)
            mtp_writer_l(mtp_lat_all, mtp_kpe_all, mtp_l_slots, cache=mtp_local_kv)
            dcp1_state = (mtp_g_sel.clone(), mtp_g_len.clone())
            dcp4_state = (mtp_g_sel.clone(), mtp_g_len.clone())
            mtp_active = torch.tensor([True], device=device)
            mtp_req0 = torch.tensor([0], dtype=torch.int32, device=device)
            mtp_rank_t = torch.tensor([rank], dtype=torch.int64, device=device)

            for step_i in range(1, 4):
                new_pos = 2046 + step_i
                new_pos_t = torch.tensor([new_pos], dtype=torch.int64, device=device)
                dcp1_state = _append_draft_slot(dcp1_state, new_pos_t, mtp_active, step_index=step_i)
                dcp4_state = _append_draft_slot(dcp4_state, new_pos_t, mtp_active, step_index=step_i)

                dcp_filter_global_topk_op(
                    dcp4_state[0], new_pos_t, mtp_req0, mtp_bt_l, mtp_rank_t, mtp_l_sel, mtp_l_len, DCP_DEGREE
                )
                torch.cuda.synchronize()
                tot_len = mtp_l_len.cpu()
                dist.all_reduce(tot_len, op=dist.ReduceOp.SUM, group=group)
                assert int(tot_len[0].item()) == INDEX_TOPK, (
                    f"MTP step {step_i}: total attended keys={int(tot_len[0].item())}, expected {INDEX_TOPK}"
                )

                mtp_g_vis.fill_(new_pos + 1)
                mtp_l_vis.copy_(compute_dcp_local_visible(new_pos_t, dcp_rank=rank, dcp_size=DCP_DEGREE))
                ref_o = mtp_ref_attn(mtp_q_local, dcp1_state[0], mtp_g_vis, dcp1_state[1], cache=mtp_global_kv)
                q_all_m = head_ex.q_ag(mtp_q_local)
                po_m, pl_m = mtp_dcp_attn(q_all_m, mtp_l_sel, mtp_l_vis, mtp_l_len, cache=mtp_local_kv)
                dcp_o = head_ex.lse_reduce_scatter(po_m, pl_m, natural_log=False)
                torch.cuda.synchronize()
                a = ref_o.float().reshape(-1)
                b = dcp_o.float().reshape(-1)
                cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
                md = float((a - b).abs().max().item())
                assert cos >= 0.99999, f"MTP 4-GPU step={step_i} rank={rank} cos={cos}"
                assert md < 1e-2, f"MTP 4-GPU step={step_i} rank={rank} max_diff={md}"

        # D. CaptureCollectives + PreparedGlm54Indexer.merge_dcp 4-GPU CUDA graph capture test (SF1).
        from hyperflare_recipes.components.collectives import capture_collective_target
        from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK
        from hyperflare_recipes.recipes.glm54.batch import IndexMetadata
        from hyperflare_recipes.recipes.glm54.dcp import Glm54DcpContext
        from hyperflare_recipes.recipes.glm54.indexer import PreparedGlm54Indexer

        dcp_ctx = None
        dcp_clean = False
        try:
            dcp_ctx = Glm54DcpContext.create(
                group=group,
                device=device,
                max_decode_rows=8,
                max_superpages=max_sp,
                coordinator=coordinator,
            )
            # Verify PCIeDCPTopKOwnerExchange is excluded from outer CaptureCollectives (SF1).
            cap_colls = dcp_ctx.capture_collectives()
            assert dcp_ctx.topk_owner not in cap_colls
            assert dcp_ctx.head_exchange.runtime in cap_colls
            assert dcp_ctx.topk_allgather in cap_colls
            assert dcp_ctx.kv_reconstruct_runtime in cap_colls

            merge_rows = 4
            m_local_ids = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            m_local_scores = torch.full((merge_rows, INDEX_TOPK), float("-inf"), dtype=torch.float32, device=device)
            for r_i in range(merge_rows):
                for k_i in range(16):
                    g_pos = k_i * 4 + rank
                    # PreparedOwnerTopK maps rank-local logical slot k_i -> global pos (k_i * 4 + rank).
                    m_local_ids[r_i, k_i] = k_i
                    m_local_scores[r_i, k_i] = float((r_i + 1) * 1000 + g_pos)
            m_active = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)
            m_out_global = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            m_meta = IndexMetadata.allocate(merge_rows, merge_rows, max_sp, device)
            m_meta.positions.copy_(torch.tensor([63, 63, 63, -1], dtype=torch.int64, device=device))
            m_meta.requests.copy_(torch.arange(merge_rows, dtype=torch.int32, device=device))
            m_meta.block_table.copy_(
                torch.arange(max_sp, dtype=torch.int32, device=device).unsqueeze(0).expand(merge_rows, -1)
            )

            class _Buf:
                def __init__(self, dev):
                    self._dev = dev

                def zeros(self, shape, dtype):
                    return torch.zeros(shape, dtype=dtype, device=self._dev)

            with RecordedPreparationSession(
            device=device,
            checkpoint="test-dcp4-parity",
            forward_namespace={"test": "glm54_dcp4"},
            workload_schema="test-dcp4-v2",
            numerical_policy="default",
            coordinator=coordinator,
        ) as merge_session:
                owner_topk = PreparedOwnerTopK(
                    m_local_ids.clone(),
                    m_local_scores.clone(),
                    m_active.clone(),
                    dcp_ctx.rank_tensor,
                    m_out_global.clone(),
                    owner_runtime=dcp_ctx.topk_owner,
                    allgather_runtime=dcp_ctx.topk_allgather,
                    fused=True,
                    group_records=1,
                    cutoff_last=True,
                    session=merge_session,
                    coordinator=coordinator,
                    name="dcp4_test.merge_dcp.topk",
                    buffers=_Buf(device),
                )
                merge_session.tune()
                merge_session.freeze()

                idx_stub = object.__new__(PreparedGlm54Indexer)
                idx_stub.dcp = dcp_ctx
                idx_stub.dcp_size = DCP_DEGREE
                idx_stub.dcp_owner_topk = owner_topk

                e_phys, e_len, e_glob, _ = idx_stub.merge_dcp(
                    m_local_ids, m_local_scores, m_meta, return_global=True
                )
                torch.cuda.synchronize()

                g_phys_out = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
                g_len_out = torch.zeros((merge_rows,), dtype=torch.int32, device=device)
                g_glob_out = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
                cap_target = capture_collective_target(*dcp_ctx.capture_collectives())
                with torch.cuda.stream(cap_stream):
                    merge_graph = torch.cuda.CUDAGraph()
                    with cap_target.capture(stream=cap_stream):
                        with torch.cuda.graph(merge_graph, stream=cap_stream):
                            gp, gl, gg, _ = idx_stub.merge_dcp(
                                m_local_ids, m_local_scores, m_meta, return_global=True
                            )
                            g_phys_out.copy_(gp)
                            g_len_out.copy_(gl)
                            g_glob_out.copy_(gg)
                cap_stream.synchronize()
                g_phys_out.fill_(-1)
                g_len_out.zero_()
                g_glob_out.fill_(-1)
                merge_graph.replay()
                torch.cuda.synchronize()

                assert torch.equal(g_len_out, torch.tensor([16, 16, 16, 0], dtype=torch.int32, device=device))
                for r_i in range(3):
                    got_global = sorted(int(x) for x in g_glob_out[r_i, :64].tolist())
                    assert got_global == list(range(64)), f"rank={rank} row={r_i} global mismatch"
                    got_local = sorted(int(x) for x in g_phys_out[r_i, :16].tolist())
                    assert got_local == list(range(16)), f"rank={rank} row={r_i} local mismatch"
                assert torch.equal(g_phys_out, e_phys)
                assert torch.equal(g_len_out, e_len)

                # R3 Blocker 1 4-GPU check: feed actual rank-major 4-GPU merge_dcp(return_global=True)
                # at pos=2046 (2047 total keys across 4 ranks: 512/512/512/511) vs separately built
                # replicated selection across 3 draft steps crossing 2047 -> 2048 -> 2049!
                sat_ids = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
                sat_scores = torch.full((merge_rows, INDEX_TOPK), float("-inf"), dtype=torch.float32, device=device)
                owned_2047 = [p // 4 for p in range(2047) if p % 4 == rank]
                sat_ids[0, : len(owned_2047)] = torch.tensor(owned_2047, dtype=torch.int32, device=device)
                sat_scores[0, : len(owned_2047)] = torch.arange(len(owned_2047), dtype=torch.float32, device=device)
                sat_meta = IndexMetadata.allocate(merge_rows, merge_rows, 16, device)
                sat_meta.positions.copy_(torch.tensor([2046, -1, -1, -1], dtype=torch.int64, device=device))
                sat_meta.requests.copy_(torch.arange(merge_rows, dtype=torch.int32, device=device))
                sat_meta.block_table.copy_(
                    torch.arange(16, dtype=torch.int32, device=device).unsqueeze(0).expand(merge_rows, -1)
                )
                _, _, merged_g0, merged_l0 = idx_stub.merge_dcp(
                    sat_ids, sat_scores, sat_meta, return_global=True
                )
                torch.cuda.synchronize()
                assert int(merged_g0[0, 2046].item()) == 2046, f"rank={rank} col 2046 was {int(merged_g0[0, 2046].item())}"
                assert int(merged_g0[0, 2047].item()) == -1

                rep_g = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
                rep_g[0, :2047] = torch.arange(2047, dtype=torch.int32, device=device)
                rep_state = (rep_g, torch.tensor([2047], dtype=torch.int32, device=device))
                dcp_state = (merged_g0[:1].clone(), merged_l0[:1].clone())
                act1 = torch.tensor([True], device=device)
                for step_i in range(1, 4):
                    np_t = torch.tensor([2046 + step_i], dtype=torch.int64, device=device)
                    rep_state = _append_draft_slot(rep_state, np_t, act1, step_index=step_i)
                    dcp_state = _append_draft_slot(dcp_state, np_t, act1, step_index=step_i)
                    assert torch.equal(dcp_state[0], rep_state[0]), (
                        f"4-GPU MTP step={step_i} rank={rank}: evicted different key than replicated!"
                    )
                    assert torch.equal(dcp_state[1], rep_state[1])

            # R4 Should Fix 2: overfull (> 2,048 visible keys, permuted physical page table,
            # distinct scores at cutoff) end-to-end real PreparedSparseIndexer (replicated
            # physical vs 4-GPU DCP logical + merge_dcp(return_global=True)) across 3 draft appends.
            from b12x.attention import dsa_indexer
            from hyperflare_recipes.components.indexer import PreparedSparseIndexer
            from hyperflare_recipes.recipes.glm54.indexer import (
                INDEX_HEAD_DIM,
                INDEX_NUM_HEADS,
            )

            vis_over = 2304  # 9 superpages (36 replicated 64-record pages) > 2,048
            rep_pages = 48
            dcp_sp_pages = 16
            vis_rep_pages = vis_over // PAGE_RECORDS  # 36
            vis_dcp_pages = vis_over // (PAGE_RECORDS * DCP_DEGREE)  # 9

            # Deterministic permuted physical page tables (identical across all 4 ranks)
            g_cpu = torch.Generator(device="cpu").manual_seed(202604)
            rep_perm = torch.randperm(rep_pages, generator=g_cpu, dtype=torch.int32).to(device)
            dcp_perm = torch.randperm(dcp_sp_pages, generator=g_cpu, dtype=torch.int32).to(device)

            rep_pt = torch.full((1, rep_pages), -1, dtype=torch.int32, device=device)
            rep_pt[0, :vis_rep_pages] = rep_perm[:vis_rep_pages]
            dcp_pt = torch.full((1, dcp_sp_pages), -1, dtype=torch.int32, device=device)
            dcp_pt[0, :vis_dcp_pages] = dcp_perm[:vis_dcp_pages]

            # Populate identical 132B index keys with distinct scores separated across radix bins.
            one_u8 = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
            rep_k_cache = torch.zeros(
                (rep_pages, PAGE_RECORDS * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device
            )
            dcp_k_cache = torch.zeros(
                (dcp_sp_pages, PAGE_RECORDS * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device
            )
            score_by_logical: dict[int, float] = {}
            phys_to_logical: dict[int, int] = {}
            for pos in range(vis_over):
                sc = float(((pos * 173) % vis_over) + 10) * 100.0
                score_by_logical[pos] = sc
                sc_bytes = torch.tensor([sc], dtype=torch.float32, device=device).view(torch.uint8)
                rpg = int(rep_perm[pos // PAGE_RECORDS].item())
                roff = pos % PAGE_RECORDS
                phys_to_logical[rpg * PAGE_RECORDS + roff] = pos
                rep_k_cache[rpg, roff * 128] = one_u8
                rep_k_cache[rpg, PAGE_RECORDS * 128 + roff * 4 : PAGE_RECORDS * 128 + roff * 4 + 4].copy_(sc_bytes)
                if pos % DCP_DEGREE == rank:
                    sp_i = pos // (PAGE_RECORDS * DCP_DEGREE)
                    l_off = (pos // DCP_DEGREE) % PAGE_RECORDS
                    dpg = int(dcp_perm[sp_i].item())
                    dcp_k_cache[dpg, l_off * 128] = one_u8
                    dcp_k_cache[dpg, PAGE_RECORDS * 128 + l_off * 4 : PAGE_RECORDS * 128 + l_off * 4 + 4].copy_(sc_bytes)

            expected_sorted = sorted(score_by_logical.items(), key=lambda kv: kv[1], reverse=True)
            expected_top2048_set = {k for k, _ in expected_sorted[:INDEX_TOPK]}
            expected_cutoff_key = expected_sorted[INDEX_TOPK - 1][0]

            q_fp8_over = torch.zeros((1, INDEX_NUM_HEADS, INDEX_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
            q_fp8_over[:, :, 0] = 1.0
            w_over = torch.ones((1, INDEX_NUM_HEADS), dtype=torch.float32, device=device)
            rep_clen = torch.tensor([vis_over], dtype=torch.int32, device=device)
            dcp_clen = torch.tensor([vis_over // DCP_DEGREE], dtype=torch.int32, device=device)
            rep_out_idx = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            dcp_local_idx = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            dcp_local_sc = torch.full((1, INDEX_TOPK), float("-inf"), dtype=torch.float32, device=device)

            with RecordedPreparationSession(
                device=device,
                checkpoint="test-dcp4-overfull-sel",
                forward_namespace={"test": "glm54_dcp4_overfull"},
                workload_schema="test-dcp4-overfull-v1",
                numerical_policy="default",
                coordinator=coordinator,
            ) as sel_session:
                rep_sel = PreparedSparseIndexer(
                    q_fp8_over,
                    w_over,
                    rep_k_cache,
                    rep_pt,
                    rep_clen,
                    None,
                    rep_out_idx,
                    caps=dsa_indexer.Caps(
                        device=device,
                        num_q_heads=INDEX_NUM_HEADS,
                        max_q_rows=1,
                        max_page_table_width=rep_pages,
                        topk=INDEX_TOPK,
                        page_size=PAGE_RECORDS,
                        output_index_space="physical",
                        mode="decode",
                    ),
                    session=sel_session,
                    name="dcp4_test.rep_sel_overfull",
                    workspace=None,
                )
                dcp_sel = PreparedSparseIndexer(
                    q_fp8_over,
                    w_over,
                    dcp_k_cache,
                    dcp_pt,
                    dcp_clen,
                    None,
                    dcp_local_idx,
                    caps=dsa_indexer.Caps(
                        device=device,
                        num_q_heads=INDEX_NUM_HEADS,
                        max_q_rows=1,
                        max_page_table_width=dcp_sp_pages,
                        topk=INDEX_TOPK,
                        page_size=PAGE_RECORDS,
                        output_index_space="logical",
                        mode="decode",
                    ),
                    session=sel_session,
                    name="dcp4_test.dcp_sel_overfull",
                    workspace=None,
                    scores=dcp_local_sc,
                )
                sel_session.tune()
                sel_session.freeze()

                rep_sel()
                dcp_sel()
                torch.cuda.synchronize()

            # Feed real 4-GPU DCP selector outputs into real 4-GPU merge_dcp(return_global=True)
            over_ids = torch.full((merge_rows, INDEX_TOPK), -1, dtype=torch.int32, device=device)
            over_scores = torch.full((merge_rows, INDEX_TOPK), float("-inf"), dtype=torch.float32, device=device)
            over_ids[0].copy_(dcp_local_idx[0])
            over_scores[0].copy_(dcp_local_sc[0])
            over_meta = IndexMetadata.allocate(merge_rows, merge_rows, dcp_sp_pages, device)
            over_meta.positions.copy_(torch.tensor([vis_over - 1, -1, -1, -1], dtype=torch.int64, device=device))
            over_meta.requests.copy_(torch.arange(merge_rows, dtype=torch.int32, device=device))
            over_meta.block_table.copy_(dcp_pt.expand(merge_rows, -1))

            _, _, over_dcp_g0, over_dcp_l0 = idx_stub.merge_dcp(
                over_ids, over_scores, over_meta, return_global=True
            )
            torch.cuda.synchronize()

            # Map replicated physical slots back to logical positions using the permuted page table
            rep_log_list = [phys_to_logical[int(x)] for x in rep_out_idx[0].tolist()]
            dcp_log_list = [int(x) for x in over_dcp_g0[0].tolist()]
            assert set(rep_log_list) == expected_top2048_set
            assert set(dcp_log_list) == expected_top2048_set
            assert rep_log_list[-1] == expected_cutoff_key, (
                f"replicated col 2047={rep_log_list[-1]} != expected cutoff {expected_cutoff_key}"
            )
            assert dcp_log_list[-1] == expected_cutoff_key, (
                f"rank={rank} DCP col 2047={dcp_log_list[-1]} != expected cutoff {expected_cutoff_key}"
            )

            # Run 3 successive draft appends (+1, +2, +3) on both actual outputs!
            rep_over_state = (
                torch.tensor([rep_log_list], dtype=torch.int32, device=device),
                torch.tensor([INDEX_TOPK], dtype=torch.int32, device=device),
            )
            dcp_over_state = (over_dcp_g0[:1].clone(), over_dcp_l0[:1].clone())
            # Allocate extra superpage 9 for appended draft positions 2304..2306
            over_pt_ext = dcp_pt.clone()
            over_pt_ext[0, vis_dcp_pages] = dcp_perm[vis_dcp_pages]
            for step_i in range(1, 4):
                new_pos = vis_over - 1 + step_i
                prev_rep = set(rep_over_state[0][0].tolist())
                prev_dcp = set(dcp_over_state[0][0].tolist())
                np_t = torch.tensor([new_pos], dtype=torch.int64, device=device)
                rep_over_state = _append_draft_slot(rep_over_state, np_t, act1, step_index=step_i)
                dcp_over_state = _append_draft_slot(dcp_over_state, np_t, act1, step_index=step_i)
                cur_rep = set(rep_over_state[0][0].tolist())
                cur_dcp = set(dcp_over_state[0][0].tolist())
                evicted_rep = prev_rep - cur_rep
                evicted_dcp = prev_dcp - cur_dcp
                assert len(cur_rep) == INDEX_TOPK and len(cur_dcp) == INDEX_TOPK
                assert new_pos in cur_rep and new_pos in cur_dcp
                assert len(evicted_rep) == 1 and len(evicted_dcp) == 1
                if step_i == 1:
                    # Step 1 evicts column 2047 -> MUST be the exact same unique cutoff key!
                    assert evicted_dcp == evicted_rep == {expected_cutoff_key}, (
                        f"step=1 rank={rank} evicted_dcp={evicted_dcp} vs evicted_rep={evicted_rep}"
                    )
                    assert cur_dcp == cur_rep
                # Verify 4-rank disjoint physical filtering across all 4 ranks sums to exact 2,048!
                f_phys = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
                f_len = torch.zeros((1,), dtype=torch.int32, device=device)
                dcp_filter_global_topk_op(
                    dcp_over_state[0],
                    torch.tensor([new_pos], dtype=torch.int64, device=device),
                    torch.tensor([0], dtype=torch.int32, device=device),
                    over_pt_ext,
                    dcp_ctx.rank_tensor,
                    f_phys,
                    f_len,
                    DCP_DEGREE,
                )
                torch.cuda.synchronize()
                local_cnt = int(f_len[0].item())
                # Map rank-local physical slots back to global logical positions and gather across ranks
                inv_dcp_page = {int(dcp_perm[s].item()): s for s in range(vis_dcp_pages + 1)}
                local_globals = [
                    ((inv_dcp_page[slot // PAGE_RECORDS] * PAGE_RECORDS + (slot % PAGE_RECORDS)) * DCP_DEGREE + rank)
                    for slot in f_phys[0, :local_cnt].tolist()
                ]
                gathered_lists = [None for _ in range(DCP_DEGREE)]
                dist.all_gather_object(gathered_lists, local_globals)
                flat_union = [g for part in gathered_lists for g in part]
                assert len(flat_union) == INDEX_TOPK
                assert set(flat_union) == cur_dcp
            dcp_clean = True
        finally:
            if dcp_clean and dcp_ctx is not None:
                dcp_ctx.close()

        clean_exit = True
    finally:
        if clean_exit:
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
