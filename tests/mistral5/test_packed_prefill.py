# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and CUDA execution tests for Mistral 5 packed multi-request terminal prefill."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from hyperflare_recipes import recipes
from hyperflare_recipes.components.collectives import DMA_PREFILL_TOKENS
from hyperflare_recipes.components.packed_prefill import (
    DEFAULT_PACKED_PREFILL_CANDIDATES,
    SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
    packed_prefill_graph_name,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import PackedPrefillParameters
from hyperflare_recipes.recipes.mistral5 import bootstrap as bmod
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.attention import SparseMQAMetadata
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    MISTRAL5_PACKED_PREFILL_CANDIDATES,
    MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
    PreparationConfig,
    _Mistral5Batch,
    _PreparedMTPPrefill,
    _PreparedTextGeneration,
    _absorb_capacities,
    _one_shot_all_reduce_tokens,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.dcp import ContextShards
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
    _expand_embedding_kernel,
    _gather_rows_bf16_kernel,
    _num_warps_for_block,
)
from hyperflare_recipes.recipes.mistral5.frontend import VOCABULARY
from hyperflare_recipes.recipes.mistral5.localspark import DONOR_TOPK
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.mtp import MTP_PAGE_SIZE, PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, LocalSparkParameters, Mistral5Parameters
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    Mistral5Weights,
    SparseMQAWeights,
    WideResidualWeights,
)
from ignition.components.capacity import serving_modes, speculative_token_capacity
from ignition.components.completion import (
    CompletionOutputs,
    EMITTED_COUNT_FIELD,
    TOKEN_FIELD,
    VECTOR_TOKENS_FIELD,
)
from ignition.components.sampling import (
    ERROR,
    RUNNING,
    DeviceRequestState,
    RequestAdmission,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.tuning import RecordedPreparationSession


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _with_packed(params: Mistral5Parameters, enabled: bool, **overrides) -> Mistral5Parameters:
    return replace(params, packed_prefill=PackedPrefillParameters(enabled=enabled), **overrides)


def test_packed_prefill_parameters_and_shape_catalog_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed prefill defaults off, round-trips CLI parameters, and filters Contract 3 shapes."""
    default_cfg = PreparationConfig()
    assert default_cfg.packed_prefill is False
    assert default_cfg.packed_prefill_shapes == ()
    assert default_cfg.packed_prefill_max_tokens == 0
    assert default_cfg.packed_prefill_max_batch == 1

    with pytest.raises(TypeError):
        PackedPrefillParameters(enabled=1)  # type: ignore[arg-type]

    ckpt = recipes.resolve("nemochonk-nano").checkpoint
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1)
    assert "--packed-prefill" not in RECIPE.parameters.reproduction_args(ctx)
    enabled_params = _with_packed(RECIPE.parameters, True)
    assert "--packed-prefill" in enabled_params.reproduction_args(ctx)
    assert enabled_params.to_dict(ctx)["packed_prefill"] is True
    assert RECIPE.parameters.to_dict(ctx)["packed_prefill"] is False

    # Shared packed prefill candidate defaults stay composed cleanly inside Mistral 5 catalogs.
    assert MISTRAL5_PACKED_PREFILL_CANDIDATES[: len(DEFAULT_PACKED_PREFILL_CANDIDATES)] == (
        DEFAULT_PACKED_PREFILL_CANDIDATES
    )
    assert MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES[: len(SMALL_BATCH_PACKED_PREFILL_CANDIDATES)] == (
        SMALL_BATCH_PACKED_PREFILL_CANDIDATES
    )

    # Small-batch and standard-batch shape selection across concurrency and chunk limits.
    cases = [
        (1, 4096, ()),
        (2, 4096, MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES),
        (2, 512, ((2, 128, 256), (2, 256, 512))),
        (4, 4096, ((4, 128, 512), (4, 256, 1024), (4, 512, 2048))),
        (
            8,
            4096,
            (
                (4, 128, 512),
                (8, 128, 1024),
                (4, 256, 1024),
                (8, 256, 2048),
                (4, 512, 2048),
                (8, 512, 4096),
            ),
        ),
        (16, 4096, MISTRAL5_PACKED_PREFILL_CANDIDATES),
        (
            16,
            2048,
            (
                (4, 128, 512),
                (8, 128, 1024),
                (16, 128, 1024),
                (16, 128, 2048),
                (4, 256, 1024),
                (8, 256, 2048),
                (4, 512, 2048),
            ),
        ),
    ]
    for max_active, chunk, expected in cases:
        cfg = PreparationConfig(
            parameters=_with_packed(
                default_cfg.parameters,
                True,
                max_concurrency=max_active,
                prefill_chunk=chunk,
            )
        )
        assert cfg.packed_prefill is True
        assert cfg.packed_prefill_shapes == expected
        for batch, width, packed in cfg.packed_prefill_shapes:
            assert 2 <= batch <= cfg.request_capacity
            assert 1 <= width <= packed
            assert max(64, batch) <= packed <= batch * width
            assert packed % 64 == 0
            assert packed <= cfg.prefill_chunk_size
        if expected:
            assert cfg.packed_prefill_max_tokens == max(p_tok for _, _, p_tok in expected)
            assert cfg.packed_prefill_max_batch == max(b for b, _, _ in expected)
        else:
            assert cfg.packed_prefill_max_tokens == 0
            assert cfg.packed_prefill_max_batch == 1

    # Missing TERMINAL_PREFILL support rejects --packed-prefill but allows default off.
    monkeypatch.setattr("hyperflare_recipes.components.packed_prefill.has_terminal_prefill_op", lambda: False)
    PreparationConfig(parameters=_with_packed(default_cfg.parameters, False, max_concurrency=4))
    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        PreparationConfig(parameters=_with_packed(default_cfg.parameters, True, max_concurrency=4))


def test_packed_prefill_identities_and_sizing_helpers_cpu() -> None:
    """Packed prefill preserves tuning_identity for --reuse-weights and updates absorb/all-reduce bounds."""
    base = PreparationConfig().parameters
    cfg_off = PreparationConfig(parameters=_with_packed(base, False, max_concurrency=8, prefill_chunk=4096))
    cfg_on = PreparationConfig(parameters=_with_packed(base, True, max_concurrency=8, prefill_chunk=4096))

    params_json = {"dim": 4096, "n_layers": 32}
    shards = ["aa" * 32]
    tune_off, ns_off, id_off = _preparation_identities(params_json, shards, cfg_off, world_size=1)
    tune_on, ns_on, id_on = _preparation_identities(params_json, shards, cfg_on, world_size=1)

    assert tune_off == tune_on
    assert "packed_prefill" not in ns_off
    assert ns_on["packed_prefill"] is True
    assert id_off != id_on

    # MTP absorb capacities include every packed token capacity (including 256 for C=2).
    cfg_c2 = PreparationConfig(parameters=_with_packed(base, True, max_concurrency=2, prefill_chunk=1024))
    absorb_c2 = _absorb_capacities(cfg_c2, cfg_c2.request_capacity)
    assert {256, 512, 1024} <= set(absorb_c2)

    absorb_c8 = _absorb_capacities(cfg_on, cfg_on.request_capacity)
    assert {512, 1024, 2048, 4096} <= set(absorb_c8)

    # One-shot all-reduce bound covers packed shapes below DMA_PREFILL_TOKENS (1024) when DMA is active,
    # and the full prefill chunk when DMA is disabled.
    cfg_small_chunk = PreparationConfig(
        parameters=_with_packed(base, True, max_concurrency=4, prefill_chunk=1024)
    )
    assert _one_shot_all_reduce_tokens(
        cfg_small_chunk, cfg_small_chunk.request_capacity, uses_prefill_dma=False
    ) >= 1024
    one_shot_dma = _one_shot_all_reduce_tokens(
        cfg_on, cfg_on.request_capacity, uses_prefill_dma=True
    )
    assert 512 <= one_shot_dma < DMA_PREFILL_TOKENS


def test_shared_token_page_table_allocation_cpu() -> None:
    """Packed shapes share one caller-owned token_page_table slice and validate shape/dtype/contiguity."""
    blocks = 16
    shared_backing = torch.zeros((2048, blocks), dtype=torch.int32)
    meta_a = Mistral5Metadata.allocate(
        512,
        4,
        blocks,
        "cpu",
        shared_page_table=False,
        token_page_table=shared_backing[:512],
        logit_rows=4,
    )
    meta_b = Mistral5Metadata.allocate(
        2048,
        8,
        blocks,
        "cpu",
        shared_page_table=False,
        token_page_table=shared_backing[:2048],
        logit_rows=8,
    )
    assert meta_a.sparse_mqa.shared_page_table is False
    assert meta_b.sparse_mqa.shared_page_table is False
    assert meta_a.sparse_mqa.token_page_table.data_ptr() == shared_backing.data_ptr()
    assert meta_b.sparse_mqa.token_page_table.data_ptr() == shared_backing.data_ptr()
    assert tuple(meta_a.logit_row_indices.shape) == (4,)
    assert tuple(meta_b.logit_row_indices.shape) == (8,)

    with pytest.raises(ValueError, match="cannot be combined"):
        SparseMQAMetadata.allocate(
            512, 1, blocks, "cpu", shared_page_table=True, token_page_table=shared_backing[:512]
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=shared_backing[:256]
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=torch.zeros((512, blocks), dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=shared_backing[:1024:2]
        )


@pytest.mark.parametrize("rank", [0, 1])
def test_packed_prefill_dcp_batch_metadata_cpu(rank: int) -> None:
    """_Mistral5Batch packed DCP (world=2) computes local_pos, token_slots, local_tokens, and compaction."""
    device = torch.device("cpu")
    world = 2
    vocab, cap, rows, max_query, packed_tokens, blocks = 4096, 8, 4, 16, 32, 4
    shards = ContextShards.on(rank, world, device)
    assert shards.page_tokens == PAGE_TOKENS * world == 128

    requests = SimpleNamespace(
        capacity=cap,
        vocab_size=vocab,
        generation=torch.zeros(cap, dtype=torch.int64),
        status=torch.zeros(cap, dtype=torch.int32),
        error_code=torch.zeros(cap, dtype=torch.int32),
        consumed_tokens=torch.zeros(cap, dtype=torch.int64),
        pending_token=torch.full((cap,), -1, dtype=torch.int64),
    )
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap)
    meta = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        use_local_positions=True,
        logit_rows=rows,
    )

    class _CPUTokenState:
        def __init__(self) -> None:
            self.pending_tokens = torch.full((rows,), -1, dtype=torch.int64)
            self.positions = torch.zeros(rows, dtype=torch.int64)
            self.active = torch.zeros(rows, dtype=torch.int32)

        def gather(self) -> None:
            row_ids = torch.arange(rows, dtype=torch.int64)
            slots = inputs.row_slot_ids[:rows].long()
            safe = slots.clamp(0, cap - 1)
            valid = (row_ids < inputs.live_rows) & (slots >= 0) & (slots < cap)
            valid &= inputs.row_generations[:rows] == requests.generation[safe]
            valid &= requests.status[safe] == RUNNING
            self.pending_tokens.copy_(torch.where(valid, requests.pending_token[safe], -1))
            self.positions.copy_(torch.where(valid, requests.consumed_tokens[safe], 0))
            self.active.copy_(valid.to(torch.int32))

    batch = _Mistral5Batch.__new__(_Mistral5Batch)
    batch.inputs = inputs
    batch.requests = requests
    batch.metadata = meta
    batch.mode = "prefill"
    batch.shard = TensorParallelShard(rank, world)
    batch.pages = torch.tensor([32], dtype=torch.int64)
    batch.state_capacity = torch.tensor([16], dtype=torch.int64)
    batch.rows = rows
    batch.tokens = packed_tokens
    batch.max_query_tokens = max_query
    batch.capacity = cap
    batch.blocks = blocks
    batch.validate_prefill = None
    batch.shards = shards
    batch.page_tokens = shards.page_tokens
    batch.token_ids_i64 = torch.zeros((packed_tokens,), dtype=torch.int64)
    batch.token_state = _CPUTokenState()

    # Lane 0 (slot 0, state 2): rejected via out-of-range token id (len 4) -> must NOT shift lane 1 or 2.
    # Lane 1 (slot 1, state 3): continuing at global pos 126 (len 6 -> 126..131, crosses DCP page_tokens=128 boundary!).
    # Lane 2 (slot 2, state 4): fresh at global pos 0 (len 5 -> 0..4).
    # Lane 3: inactive tail (live_rows=3, padded rows [11:32]).
    for slot, epoch, consumed in ((0, 1, 0), (1, 2, 126), (2, 3, 0)):
        requests.generation[slot] = epoch
        requests.status[slot] = RUNNING
        requests.consumed_tokens[slot] = consumed
        requests.pending_token[slot] = -1

    inputs.request_state_rows[0, 0] = 2
    inputs.request_state_rows[1, 0] = 3
    inputs.request_state_rows[2, 0] = 4
    inputs.page_tables[0, 0] = 1
    inputs.page_tables[1, 0] = 4  # covers global 0..127 (local 0..63)
    inputs.page_tables[1, 1] = 9  # covers global 128..255 (local 64..127)
    inputs.page_tables[2, 0] = 6  # covers global 0..127 (local 0..63)
    inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1, 2, -1], dtype=torch.int32))
    inputs.row_generations[:rows].copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64))
    inputs.live_rows[0] = 3
    inputs.query_lengths[:rows].copy_(torch.tensor([4, 6, 5, 0], dtype=torch.int32))
    tok0_bad = [10, vocab + 9, 12, 13]
    tok1 = [201, 202, 203, 204, 205, 206]
    tok2 = [301, 302, 303, 304, 305]
    inputs.token_ids[:15].copy_(torch.tensor(tok0_bad + tok1 + tok2, dtype=torch.int64))

    val_in, present = batch.validate(draft_tables=None)
    # Simulate TP2 all-reduce sum across 2 identical ranks.
    totals = val_in * float(world)
    active, starts_pos, _ = batch.begin(totals, present)

    assert int(requests.status[0].item()) == ERROR
    assert int(requests.status[1].item()) == RUNNING
    assert int(requests.status[2].item()) == RUNNING
    assert active.tolist() == [False, True, True, False]
    assert starts_pos[:3].tolist() == [0, 126, 0]
    assert meta.gdp.query_start_loc.tolist() == [0, 0, 6, 11, 11]
    assert meta.gdp.state_slot_ids.tolist() == [-1, 3, 4, -1]
    assert int(meta.gdp.num_seqs.item()) == 3
    assert int(meta.gdp.num_tokens.item()) == 11
    assert batch.token_ids_i64[:11].tolist() == tok1 + tok2
    assert batch.token_ids_i64[11:].tolist() == [0] * (packed_tokens - 11)
    assert meta.sparse_mqa.request_ids[:6].tolist() == [1] * 6
    assert meta.sparse_mqa.request_ids[6:11].tolist() == [2] * 5
    assert meta.sparse_mqa.request_ids[11:].tolist() == [-1] * (packed_tokens - 11)

    expected_global = [126, 127, 128, 129, 130, 131, 0, 1, 2, 3, 4] + [-1] * (packed_tokens - 11)
    assert meta.sparse_mqa.positions.tolist() == expected_global

    expected_slots: list[int] = []
    expected_cache_lens: list[int] = []
    expected_local_pos: list[int] = []
    group_tokens = 16
    for idx, gpos in enumerate(expected_global):
        if gpos < 0:
            expected_slots.append(-1)
            expected_cache_lens.append(0)
            expected_local_pos.append(-1)
            continue
        local_len = sum(1 for p in range(gpos + 1) if (p // group_tokens) % world == rank)
        expected_cache_lens.append(local_len)
        expected_local_pos.append(local_len - 1)
        grp = gpos // group_tokens
        if grp % world != rank:
            expected_slots.append(-1)
        else:
            local_p = (grp // world) * group_tokens + (gpos % group_tokens)
            page_col = local_p // PAGE_TOKENS
            phys_page = 4 if (idx < 6 and page_col == 0) else (9 if idx < 6 else 6)
            expected_slots.append(phys_page * PAGE_TOKENS + (local_p % PAGE_TOKENS))

    assert meta.sparse_mqa.slots.tolist() == expected_slots
    assert meta.sparse_mqa.cache_lengths.tolist() == expected_cache_lens
    assert meta.sparse_mqa.local_positions is not None
    assert meta.sparse_mqa.local_positions.tolist() == expected_local_pos
    # Per-token page table populated for live lanes (page 0=4, page 1=9 for lane 1; page 0=6 for lane 2).
    assert meta.sparse_mqa.token_page_table[0, :2].tolist() == [4, 9]
    assert meta.sparse_mqa.token_page_table[6, 0].item() == 6


def test_packed_batch_init_guards_and_mtp_vmm_dispatch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """_Mistral5Batch guards packed prefill args and _PreparedMTPPrefill clamps against VMM capacity."""
    meta_packed = Mistral5Metadata.allocate(32, 4, 4, "cpu", logit_rows=4)
    fake_inputs = SimpleNamespace(
        page_tables=torch.full((4, 4), -1, dtype=torch.int32),
        row_slot_ids=torch.full((4,), -1, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int64),
        live_rows=torch.zeros(1, dtype=torch.int32),
    )
    fake_requests = SimpleNamespace(capacity=4, generation=torch.zeros(4, dtype=torch.int64))
    pages = torch.tensor([16], dtype=torch.int64)

    with pytest.raises(ValueError, match="forbid vision validators"):
        _Mistral5Batch(
            fake_inputs,
            fake_requests,
            meta_packed,
            mode="prefill",
            shard=TensorParallelShard(0, 1),
            pages=pages,
            validate_prefill=lambda t, l: torch.ones(1, dtype=torch.bool),
            max_query_tokens=16,
        )
    for bad_max_q in (None, 0, -4, 33):
        with pytest.raises(ValueError, match="max_query_tokens"):
            _Mistral5Batch(
                fake_inputs,
                fake_requests,
                meta_packed,
                mode="prefill",
                shard=TensorParallelShard(0, 1),
                pages=pages,
                max_query_tokens=bad_max_q,
            )

    # _PreparedMTPPrefill with b.rows > 1 clamps state rows against pool.memory_capacity[0] - 1
    # (preserving dynamic VMM growth past export-time last_hidden.shape[0]) and dispatches absorb_packed.
    dim, batch_rows, packed_tokens = 8, 4, 16
    gathered_indices: list[list[int]] = []

    def _capture_gather(src, row_indices, dst):
        gathered_indices.append(row_indices.tolist())
        # Fill deterministic rows indexed by row_indices without indexing past export-time src.shape[0].
        for i, r_idx in enumerate(row_indices.tolist()):
            dst[i].fill_(float(r_idx + 1))

    monkeypatch.setattr(bmod, "gather_rows", _capture_gather)

    batch = SimpleNamespace(
        rows=batch_rows,
        tokens=packed_tokens,
        capacity=8,
        requests=SimpleNamespace(generation=torch.zeros(8, dtype=torch.int64)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            # Row 1 uses a dynamically grown VMM state row (25 > export-time shape[0]=10, < mem_cap=64).
            # Row 2 exceeds mem_cap (99 -> clamped to 63); Row 3 is negative (-5 -> clamped to 0).
            request_state_rows=torch.tensor(
                [[2], [25], [99], [-5], [0], [0], [0], [0]], dtype=torch.int64
            ),
        ),
        metadata=SimpleNamespace(
            gdp=SimpleNamespace(query_start_loc=torch.tensor([0, 4, 9, 9, 9], dtype=torch.int32)),
            sparse_mqa=SimpleNamespace(
                request_ids=torch.tensor(
                    [0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1], dtype=torch.int32
                )
            ),
        ),
        token_ids_i64=torch.arange(packed_tokens, dtype=torch.int64),
    )
    pool = SimpleNamespace(
        last_hidden=torch.zeros((10, dim), dtype=torch.bfloat16),
        memory_capacity=torch.tensor([64, 128], dtype=torch.int64),
    )
    final_hidden = torch.arange(packed_tokens * dim, dtype=torch.bfloat16).reshape(packed_tokens, dim)
    active = torch.tensor([True, True, False, False])
    starts = torch.tensor([0, 10, 0, 0], dtype=torch.int64)
    safe_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    draft_tables = torch.arange(32, dtype=torch.int32).reshape(8, 4)

    packed_calls: list[dict[str, object]] = []

    class _FakeMTP:
        is_local = False

        def absorb_packed(
            self,
            token_ids,
            hidden_states,
            previous_hidden,
            *,
            row_ids,
            row_starts,
            start_positions,
            active,
            page_tables,
        ):
            packed_calls.append(
                dict(
                    token_ids=token_ids,
                    hidden_states=hidden_states,
                    previous_hidden=previous_hidden,
                    row_ids=row_ids,
                    row_starts=row_starts,
                    start_positions=start_positions,
                    active=active,
                    page_tables=page_tables,
                )
            )

        def absorb_batch(self, *args, **kwargs):
            raise AssertionError("packed prefill must dispatch to absorb_packed, not absorb_batch")

    gen = SimpleNamespace(
        batch=batch,
        pool=pool,
        decoder=SimpleNamespace(config=SimpleNamespace(dim=dim)),
        forward=lambda *, draft_tables=None: (final_hidden, active, starts, safe_slots),
    )
    op = _PreparedMTPPrefill(gen, _FakeMTP(), draft_tables)
    op()

    assert gathered_indices == [[2, 25, 63, 0]]
    assert len(packed_calls) == 1
    call = packed_calls[0]
    assert call["token_ids"] is batch.token_ids_i64
    assert call["hidden_states"] is final_hidden
    assert call["previous_hidden"].shape == (batch_rows, dim)
    assert float(call["previous_hidden"][1, 0].item()) == 26.0
    assert call["row_ids"] is batch.metadata.sparse_mqa.request_ids
    assert call["row_starts"].tolist() == [0, 4, 9, 9]
    assert call["start_positions"] is starts
    assert call["active"] is active
    assert torch.equal(call["page_tables"], draft_tables[safe_slots])


@pytest.mark.parametrize("include_vision", [True, False])
@pytest.mark.parametrize("include_mtp", [True, False])
@pytest.mark.parametrize("steering", [False, True])
def test_packed_prefill_contract_text_only_bindings_cpu(
    include_vision: bool,
    include_mtp: bool,
    steering: bool,
) -> None:
    """Packed terminal_prefill graphs bind Contract 3 metadata and omit all vision bindings."""
    cfg = PreparationConfig(
        parameters=_with_packed(
            PreparationConfig().parameters,
            True,
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=RECIPE.parameters.speculation if include_mtp else None,
        )
    )
    slots = cfg.request_capacity
    blocks = 4
    pages = 8
    steer_field = ("steering_scales",) if steering else ()
    base_prefill = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "sampling_grammar_mask": torch.full((slots, (VOCABULARY + 31) // 32), -1, dtype=torch.int32),
        "state_pool": torch.zeros((slots + 2, 1024), dtype=torch.uint8),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
    }
    if steering:
        buffers["steering_scales"] = torch.zeros(slots, dtype=torch.float32)
    if include_mtp:
        buffers["draft_page_tables"] = torch.full((slots, blocks), -1, dtype=torch.int32)
    if include_vision:
        buffers["vision_token_indices"] = torch.full((cfg.prefill_chunk_size,), -1, dtype=torch.int32)
        buffers["vision_feature_slot"] = torch.full((1,), -1, dtype=torch.int32)

    signatures: dict[str, GraphSignature] = {}
    for enabled in serving_modes(include_mtp, False):
        suffix = "-no-mtp" if include_mtp and not enabled else ""
        for b_rows, req_tokens, packed_tokens in cfg.packed_prefill_shapes:
            fields = list(base_prefill)
            if enabled:
                fields.append("draft_page_tables")
            signatures[packed_prefill_graph_name(b_rows, req_tokens, packed_tokens, suffix=suffix)] = GraphSignature(
                "terminal_prefill",
                b_rows,
                req_tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
            )

    fake_layout = SimpleNamespace(
        row_bytes=1024,
        region=lambda name: SimpleNamespace(offset=0, nbytes=8, dtype=torch.int64, shape=(1,)),
        regions=(),
    )
    fake_pool = SimpleNamespace(
        layout=fake_layout,
        backing=buffers["state_pool"],
        pages={"block0.key": torch.zeros((pages, 64), dtype=torch.uint8)},
        config=None,
    )
    model_contract = contract.prepare(
        signatures,
        buffers,
        fake_pool,
        include_vision=include_vision,
        draft_lag=1 if include_mtp else None,
        page_tokens=PAGE_TOKENS,
        steering=steering,
    )

    expected_count = len(cfg.packed_prefill_shapes) * (2 if include_mtp else 1)
    assert len(model_contract["graphs"]) == expected_count
    for entry in model_contract["graphs"]:
        assert entry["graph"].startswith("packed-terminal-prefill-")
        assert entry["kind"] == p.TERMINAL_PREFILL
        bound = {inp["buffer"] for inp in entry["inputs"]}
        assert {"token_ids", "query_lengths", "page_tables", "sample_enabled"} <= bound
        assert ("steering_scales" in bound) == steering
        # Contract 3 forbids vision bindings on B >= 2 packed prefill graphs even for multimodal builds.
        assert "vision_token_indices" not in bound
        assert "vision_feature_slot" not in bound
        is_no_mtp = entry["graph"].endswith("-no-mtp")
        assert ("draft_page_tables" in bound) == (include_mtp and not is_no_mtp)


@pytest.mark.parametrize("max_concurrency", [2, 4, 8])
@pytest.mark.parametrize(
    ("include_vision", "include_mtp"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_packed_prefill_native_helios_catalog_validation_cpu(
    tmp_path: Path,
    max_concurrency: int,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    """Rust Helios validate_prepared_contract and validate_prepared_catalog accept packed prefill catalogs."""
    import flare_heliopause

    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    validate_catalog = getattr(flare_heliopause, "validate_prepared_catalog", None)
    if validate_contract is None or validate_catalog is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    from tests.mistral5.test_bootstrap import _require_snapshot, _synthetic_catalog

    snap = _require_snapshot()
    cfg, model_contract, manifest = _synthetic_catalog(
        snap,
        include_vision=include_vision,
        include_mtp=include_mtp,
        packed_prefill=True,
        max_concurrency=max_concurrency,
        prefill_chunk=4096,
    )
    assert cfg.packed_prefill is True
    assert len(cfg.packed_prefill_shapes) >= 3
    validate_contract(manifest, json.dumps(model_contract))

    fe_settings = frontend.prepare(snap, language_model_only=not include_vision)
    assets = frontend.runtime_assets(snap)
    file_assets: dict[str, dict[str, str]] = {}
    for asset_name, payload in assets.items():
        dest = tmp_path / f"{asset_name}.asset"
        dest.write_text(payload["text"], encoding="utf-8")
        file_assets[asset_name] = {"path": str(dest), "sha256": payload["sha256"]}
    server_config: dict[str, object] = {
        "identity": "00" * 32,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": cfg.context,
        "prefill_chunk_size": cfg.prefill_chunk_size,
        "pages": 4096,
        "state_rows": cfg.request_capacity + 8,
        "snapshots": 8,
        "page_tokens": PAGE_TOKENS,
        "frontend": fe_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": file_assets,
        "model_contract": model_contract,
    }
    if include_mtp:
        server_config.update(
            speculative_widths=list(cfg.speculative_widths),
            speculative_token_capacity=speculative_token_capacity(
                cfg.max_active,
                max(cfg.speculative_widths),
                cfg.speculative_token_capacity,
            ),
            speculative_fixed_width=cfg.speculative_fixed_width,
        )
    validate_catalog(manifest, json.dumps(server_config))


def test_packed_prefill_localspark_compatibility_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--packed-prefill fails closed with --mtp-local-window and composes cleanly with --mtp-overlay."""
    ckpt = recipes.resolve("nemochonk-nano").checkpoint
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1)

    # 1. --packed-prefill + --mtp-local-window fails closed at CLI validation and PreparationConfig.
    bad_params = _with_packed(
        RECIPE.parameters,
        True,
        localspark=LocalSparkParameters(mtp_local_window=256),
    )
    with pytest.raises(UsageError, match="--packed-prefill is not supported with --mtp-local-window"):
        bad_params.validate(ctx)
    with pytest.raises(ValueError, match="--packed-prefill is not supported with --mtp-local-window"):
        PreparationConfig(parameters=bad_params)

    # 2. --packed-prefill + --mtp-overlay (both plain and GlobalKVTap) is accepted without --mtp-local-window.
    plain_overlay = tmp_path / "plain_overlay.safetensors"
    save_file({"mtp_layers.0.attention_norm.weight": torch.ones(4, dtype=torch.float32)}, str(plain_overlay))
    gkv_overlay = tmp_path / "gkv_overlay.safetensors"
    save_file(
        {
            "mtp_layers.0.attention_norm.weight": torch.ones(4, dtype=torch.float32),
            "mtp_layers.0.global_kv_tap.in_norm.weight": torch.ones(4, dtype=torch.float32),
        },
        str(gkv_overlay),
    )
    for overlay_path, expect_gkv in ((plain_overlay, False), (gkv_overlay, True)):
        ok_params = _with_packed(
            RECIPE.parameters,
            True,
            localspark=LocalSparkParameters(mtp_overlay=str(overlay_path)),
        )
        ok_params.validate(ctx)
        cfg = PreparationConfig(parameters=ok_params)
        assert cfg.packed_prefill is True
        assert cfg.mtp_overlay == str(overlay_path)
        assert cfg.mtp_local_window is None
        _, fwd_ns, _ = _preparation_identities({"dim": 3072}, ["h0"], cfg, world_size=1)
        assert fwd_ns["packed_prefill"] is True
        assert "mtp_overlay_sha256" in fwd_ns
        assert bool(fwd_ns.get("has_global_kv_tap", False)) is expect_gkv

    # 3. _PreparedMTPPrefill and PreparedMistral5MTP.absorb_packed fail closed on local-window / missing draft_tables.
    packed_gen = SimpleNamespace(
        batch=SimpleNamespace(rows=4, tokens=32),
        decoder=SimpleNamespace(config=SimpleNamespace(dim=8)),
    )
    with pytest.raises(ValueError, match="packed MTP prefill requires paged draft_tables"):
        _PreparedMTPPrefill(packed_gen, SimpleNamespace(is_local=True), torch.zeros((4, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match="packed MTP prefill requires paged draft_tables"):
        _PreparedMTPPrefill(packed_gen, SimpleNamespace(is_local=False), None)

    local_mtp = object.__new__(PreparedMistral5MTP)
    local_mtp.is_local = True
    with pytest.raises(RuntimeError, match="absorb_packed requires a paged MTPPool"):
        local_mtp.absorb_packed(
            torch.zeros(4, dtype=torch.int64),
            torch.zeros((4, 8), dtype=torch.bfloat16),
            torch.zeros((2, 8), dtype=torch.bfloat16),
            row_ids=torch.zeros(4, dtype=torch.int32),
            row_starts=torch.zeros(2, dtype=torch.int32),
            start_positions=torch.zeros(2, dtype=torch.int64),
            active=torch.ones(2, dtype=torch.bool),
            page_tables=torch.zeros((2, 2), dtype=torch.int32),
        )

    # 4. Packed _PreparedTextGeneration saves per-row donor_selected_positions via logit_row_indices[B].
    prepared_donor: list[tuple[tuple[int, int, int], torch.Tensor]] = []
    launched_donor: list[tuple[tuple[int, int, int], torch.Tensor, torch.Tensor]] = []

    class _FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            pass

        def __call__(self, x):
            return x

    class _FakeSampling:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

        def functional(self, **kwargs):
            pass

        def run(self, logits):
            del logits

    monkeypatch.setattr(bmod, "PreparedAllReduce", _FakeAllReduce)
    monkeypatch.setattr(bmod, "PreparedSampling", _FakeSampling)
    monkeypatch.setattr(bmod, "prepare_sampling_broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(bmod, "save_hidden", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        bmod,
        "prepare_triton",
        lambda fn, args, grid, **opts: (
            prepared_donor.append((grid, args[1])),
            SimpleNamespace(compiled="donor_prog"),
        )[1],
    )
    monkeypatch.setattr(
        bmod,
        "launch_triton",
        lambda fn, prog, args, grid, **opts: launched_donor.append((grid, args[1], args[4])),
    )

    rows, packed_tokens, dim = 4, 32, 8
    logit_row_indices = torch.tensor([3, 8, 12, 12], dtype=torch.int64)
    final_state_indices = torch.tensor([2, 3, 4, 0], dtype=torch.int64)
    selected_positions = torch.zeros((packed_tokens, DONOR_TOPK), dtype=torch.int32)
    donor_pool = SimpleNamespace(
        include_donor_indices=True,
        last_hidden=torch.zeros((8, dim), dtype=torch.bfloat16),
        donor_selected_positions=torch.zeros((8, DONOR_TOPK), dtype=torch.int32),
    )
    fake_batch = SimpleNamespace(
        rows=rows,
        tokens=packed_tokens,
        capacity=8,
        requests=SimpleNamespace(generation=torch.zeros(8, dtype=torch.int64)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(8, dtype=torch.int32),
            row_generations=torch.zeros(8, dtype=torch.int64),
            live_rows=torch.tensor([3], dtype=torch.int32),
            sample_enabled=torch.ones(8, dtype=torch.int32),
        ),
        metadata=SimpleNamespace(
            logit_row_indices=logit_row_indices,
            gdp=SimpleNamespace(final_state_indices=final_state_indices),
        ),
        validate=lambda *, draft_tables=None: (torch.zeros((1, 16), dtype=torch.bfloat16), torch.zeros(8, dtype=torch.bool)),
        begin=lambda totals, present: (
            torch.tensor([True, True, True, False]),
            torch.zeros(rows, dtype=torch.int64),
            torch.tensor([0, 1, 2, 0], dtype=torch.int64),
        ),
        finish=lambda: None,
    )
    fake_decoder = SimpleNamespace(
        scratch=SimpleNamespace(
            logits=torch.zeros((rows, 16), dtype=torch.float32),
            selected_hidden=torch.zeros((rows, dim), dtype=torch.bfloat16),
            sparse_mqa=SimpleNamespace(indexer=SimpleNamespace(selected_positions=selected_positions)),
        ),
        embedding=lambda: torch.zeros((packed_tokens, dim), dtype=torch.bfloat16),
        forward_embeddings=lambda emb, compute_logits=True: (
            torch.zeros((rows, 16), dtype=torch.float32),
            torch.zeros((packed_tokens, dim), dtype=torch.bfloat16),
        ),
    )
    gen = _PreparedTextGeneration(
        fake_decoder,
        fake_batch,
        donor_pool,
        SimpleNamespace(),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="packed-donor.gen",
        sample=True,
    )
    gen.forward()
    assert len(prepared_donor) == 1
    assert prepared_donor[0][0] == (rows, DONOR_TOPK // 256, 1)
    assert prepared_donor[0][1] is logit_row_indices
    assert len(launched_donor) == 1
    assert launched_donor[0][0] == (rows, DONOR_TOPK // 256, 1)
    assert launched_donor[0][1] is logit_row_indices
    assert launched_donor[0][2].tolist() == [1, 1, 1, 0]


def test_packed_prefill_batch_validation_compaction_and_request_ids_cuda() -> None:
    """Real CUDA _Mistral5Batch packed validation, source_starts compaction, and request_ids=-1 tail."""
    device = _require_cuda()
    vocab, cap, rows, max_query, packed_tokens, blocks = 4096, 8, 4, 16, 32, 4
    pages_cap = torch.tensor([32], dtype=torch.int64, device=device)
    state_cap = torch.tensor([16], dtype=torch.int64, device=device)

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap, steering=True)
    draft_tables = torch.full((cap, blocks), -1, dtype=torch.int32, device=device)
    shared_tpt = torch.zeros((packed_tokens, blocks), dtype=torch.int32, device=device)
    meta = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        token_page_table=shared_tpt,
        logit_rows=rows,
        steering=True,
    )
    batch = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
        state_capacity=state_cap,
        max_query_tokens=max_query,
    )

    def _run_step(*, use_draft: bool = True):
        val_in, present = batch.validate(draft_tables=draft_tables if use_draft else None)
        return batch.begin(val_in, present)

    # 1) Mixed fresh (slot 0, pos=0, len=5) + continuing (slot 2, pos=10, len=7) + inactive tail (live_rows=2).
    tok_lane0 = [101, 102, 103, 104, 105]
    tok_lane1 = [201, 202, 203, 204, 205, 206, 207]
    requests.admit(
        0,
        RequestAdmission(generation=1, seed=1, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        tok_lane0,
        consumed_tokens=0,
    )
    requests.admit(
        2,
        RequestAdmission(generation=3, seed=2, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(10)) + tok_lane1,
        consumed_tokens=10,
    )
    inputs.request_state_rows[0, 0] = 3
    inputs.request_state_rows[2, 0] = 5
    inputs.page_tables[0, 0] = 4
    inputs.page_tables[2, 0] = 7
    draft_tables[0, 0] = 10
    draft_tables[2, 0] = 12
    inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 2, -1, -1], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([1, 3, 0, 0], dtype=torch.int64, device=device))
    inputs.live_rows[0] = 2
    inputs.query_lengths[:rows].copy_(torch.tensor([5, 7, 0, 0], dtype=torch.int32, device=device))
    inputs.token_ids[:12].copy_(torch.tensor(tok_lane0 + tok_lane1, dtype=torch.int64, device=device))
    assert inputs.steering_scales is not None
    inputs.steering_scales[:rows].copy_(torch.tensor([0.25, -0.5, 0.0, 0.0], dtype=torch.float32, device=device))

    active, starts_pos, safe_slots = _run_step(use_draft=True)
    torch.cuda.synchronize()

    assert active.tolist() == [True, True, False, False]
    assert starts_pos[:2].tolist() == [0, 10]
    assert safe_slots[:2].tolist() == [0, 2]
    assert meta.gdp.query_start_loc.tolist() == [0, 5, 12, 12, 12]
    assert meta.gdp.state_slot_ids.tolist() == [3, 5, -1, -1]
    assert meta.gdp.state_is_fresh[:2].tolist() == [True, False]
    assert meta.gdp.initial_state_indices.tolist() == [0, 5, 0, 0]
    assert meta.gdp.final_state_indices.tolist() == [3, 5, 0, 0]
    assert int(meta.gdp.num_seqs.item()) == 2
    assert int(meta.gdp.num_tokens.item()) == 12
    assert meta.sparse_mqa.request_ids[:5].tolist() == [0] * 5
    assert meta.sparse_mqa.request_ids[5:12].tolist() == [1] * 7
    assert meta.sparse_mqa.request_ids[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.positions[:12].tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16]
    assert meta.sparse_mqa.positions[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.slots[:5].tolist() == [4 * PAGE_TOKENS + i for i in range(5)]
    assert meta.sparse_mqa.slots[5:12].tolist() == [7 * PAGE_TOKENS + 10 + i for i in range(7)]
    assert meta.sparse_mqa.slots[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.cache_lengths[:12].tolist() == [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17]
    assert meta.sparse_mqa.cache_lengths[12:].tolist() == [0] * (packed_tokens - 12)
    assert meta.sparse_mqa.token_page_table[0, 0].item() == 4
    assert meta.sparse_mqa.token_page_table[5, 0].item() == 7
    assert meta.sparse_mqa.page_table[2].tolist() == [-1] * blocks
    assert batch.token_ids_i64[:12].tolist() == tok_lane0 + tok_lane1
    assert batch.token_ids_i64[12:].tolist() == [0] * (packed_tokens - 12)
    assert meta.logit_row_indices is not None and meta.logit_row_indices[:2].tolist() == [4, 11]
    assert meta.steering_scale is not None
    assert meta.steering_scale[:5, 0].tolist() == pytest.approx([0.25] * 5)
    assert meta.steering_scale[5:12, 0].tolist() == pytest.approx([-0.5] * 7)
    assert meta.steering_scale[12:, 0].tolist() == pytest.approx([0.0] * (packed_tokens - 12))

    # 2) Lane 0 rejected (out-of-range token) while lane 1 is valid: lane 1's tokens must NOT shift onto lane 0.
    bad_tok_lane0 = [101, vocab + 5, 103, 104, 105]
    inputs.token_ids[:12].copy_(torch.tensor(bad_tok_lane0 + tok_lane1, dtype=torch.int64, device=device))
    active2, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()

    assert int(requests.status[0].item()) == ERROR
    assert int(requests.error_code[0].item()) == 32
    assert int(requests.status[2].item()) == RUNNING
    assert active2.tolist() == [False, True, False, False]
    assert meta.gdp.query_start_loc.tolist() == [0, 0, 7, 7, 7]
    assert meta.gdp.state_slot_ids.tolist() == [-1, 5, -1, -1]
    assert meta.gdp.initial_state_indices.tolist() == [0, 5, 0, 0]
    assert meta.gdp.final_state_indices.tolist() == [0, 5, 0, 0]
    assert int(meta.gdp.num_tokens.item()) == 7
    assert batch.token_ids_i64[:7].tolist() == tok_lane1
    assert batch.token_ids_i64[7:].tolist() == [0] * (packed_tokens - 7)
    assert meta.sparse_mqa.request_ids[:7].tolist() == [1] * 7
    assert meta.sparse_mqa.request_ids[7:].tolist() == [-1] * (packed_tokens - 7)
    assert meta.logit_row_indices[1].item() == 6

    # 3) Lane 0 rejected for exceeding max_query_tokens, state_row == 0, or missing draft page.
    for failure_kind in ("over_max_query", "zero_state_row", "over_state_cap", "missing_draft_page"):
        requests.admit(
            1,
            RequestAdmission(generation=10, seed=3, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
            list(range(20)),
            consumed_tokens=0,
        )
        inputs.request_state_rows[1, 0] = (
            0 if failure_kind == "zero_state_row" else (16 if failure_kind == "over_state_cap" else 4)
        )
        inputs.page_tables[1, 0] = 5
        draft_tables[1, 0] = -1 if failure_kind == "missing_draft_page" else 11
        inputs.row_slot_ids[:rows].copy_(torch.tensor([1, 2, -1, -1], dtype=torch.int32, device=device))
        inputs.row_generations[:rows].copy_(torch.tensor([10, 3, 0, 0], dtype=torch.int64, device=device))
        inputs.live_rows[0] = 2
        len0 = max_query + 1 if failure_kind == "over_max_query" else 4
        inputs.query_lengths[:rows].copy_(torch.tensor([len0, 7, 0, 0], dtype=torch.int32, device=device))
        inputs.token_ids[: len0 + 7].copy_(
            torch.tensor([50] * len0 + tok_lane1, dtype=torch.int64, device=device)
        )
        act_f, _, _ = _run_step(use_draft=True)
        torch.cuda.synchronize()
        assert int(requests.status[1].item()) == ERROR, failure_kind
        assert int(requests.status[2].item()) == RUNNING, failure_kind
        assert act_f.tolist() == [False, True, False, False], failure_kind
        assert batch.token_ids_i64[:7].tolist() == tok_lane1, failure_kind

    # 4) Framing overflow (sum(query_lengths) > packed_tokens) rejects all resident lanes cleanly.
    requests.admit(
        3,
        RequestAdmission(generation=20, seed=4, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    requests.admit(
        4,
        RequestAdmission(generation=21, seed=5, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    requests.admit(
        5,
        RequestAdmission(generation=22, seed=6, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    for idx, slot in enumerate((3, 4, 5)):
        inputs.request_state_rows[slot, 0] = 6 + idx
        inputs.page_tables[slot, 0] = 8 + idx
        draft_tables[slot, 0] = 14 + idx
    inputs.row_slot_ids[:rows].copy_(torch.tensor([3, 4, 5, -1], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([20, 21, 22, 0], dtype=torch.int64, device=device))
    inputs.live_rows[0] = 3
    inputs.query_lengths[:rows].copy_(torch.tensor([12, 12, 12, 0], dtype=torch.int32, device=device))  # 36 > 32
    inputs.token_ids[:packed_tokens].fill_(9)
    act_ovf, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()
    assert act_ovf.tolist() == [False, False, False, False]
    assert int(meta.gdp.num_tokens.item()) == 0
    assert meta.sparse_mqa.request_ids.tolist() == [-1] * packed_tokens
    assert all(int(requests.status[s].item()) == ERROR for s in (3, 4, 5))

    # 5) Empty submission (live_rows == 0) produces zero tokens and request_ids == -1 everywhere.
    inputs.live_rows[0] = 0
    act_empty, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()
    assert act_empty.tolist() == [False, False, False, False]
    assert int(meta.gdp.num_seqs.item()) == 0
    assert int(meta.gdp.num_tokens.item()) == 0
    assert meta.sparse_mqa.request_ids.tolist() == [-1] * packed_tokens
    assert meta.sparse_mqa.slots.tolist() == [-1] * packed_tokens


def _synthetic_mistral5_config() -> Mistral5Config:
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 4,
            "head_dim": 256,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 512,
            "tied_embeddings": False,
            "max_position_embeddings": 1024,
            "nope": "nope",
            "hybrid_layer_pattern": "M-*-",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 2,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 512,
                "num_shared_experts": 1,
                "expert_latent_dim": 256,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 100,
                "first_k_dense_replace": 100,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )


def _synthetic_mistral5_weights(cfg: Mistral5Config, device: torch.device, *, seed: int = 19) -> Mistral5Weights:
    torch.manual_seed(seed)
    dim = cfg.dim
    hidden_dim = cfg.hidden_dim
    num_res = cfg.wide_residual.num_residuals
    g = cfg.gdp
    n_heads = g.n_v_heads
    q_dim = n_heads * g.qk_head_dim
    k_dim = n_heads * g.num_householder * g.qk_head_dim
    v_dim = n_heads * g.num_householder * g.v_head_dim
    out_dim = n_heads * g.v_head_dim
    beta_dim = n_heads * g.num_householder

    def _wide() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            write_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            retention_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        )

    def _mlp(s: int) -> UngatedMLPWeights:
        torch.manual_seed(s)
        return UngatedMLPWeights(
            w1=torch.randn((hidden_dim, dim), device=device, dtype=torch.bfloat16) * 0.04,
            w2=torch.randn((dim, hidden_dim), device=device, dtype=torch.bfloat16) * 0.04,
        )

    blocks: list[BlockWeights] = []
    for spec in cfg.blocks:
        if spec.is_gdp:
            torch.manual_seed(seed + spec.block_idx)
            mixer: GDPWeights | SparseMQAWeights = GDPWeights(
                wqkv_gate=torch.randn((q_dim + k_dim + v_dim + out_dim, dim), device=device, dtype=torch.bfloat16)
                * 0.04,
                w_decay_beta=torch.randn((n_heads + beta_dim, dim), device=device, dtype=torch.bfloat16) * 0.04,
                wo=torch.randn((dim, out_dim), device=device, dtype=torch.bfloat16) * 0.04,
                conv1d=torch.randn((q_dim + k_dim + v_dim, g.conv_kernel_size), device=device, dtype=torch.bfloat16)
                * 0.08,
                A_log=torch.full((n_heads,), -1.0, device=device, dtype=torch.float32),
                dt_bias=torch.zeros((n_heads,), device=device, dtype=torch.float32),
                o_norm=torch.ones((out_dim,), device=device, dtype=torch.bfloat16),
                q_dim=q_dim,
                k_dim=k_dim,
                v_dim=v_dim,
                output_dim=out_dim,
                local_heads=n_heads,
            )
        else:
            torch.manual_seed(seed + 100 + spec.block_idx)
            q_size = cfg.n_heads * cfg.head_dim
            kv_size = cfg.n_kv_heads * cfg.head_dim
            indexer = DSAIndexerWeights(
                q_input_norm_weight=torch.ones((dim,), device=device, dtype=torch.bfloat16),
                q_input_norm_bias=torch.zeros((dim,), device=device, dtype=torch.bfloat16),
                wq_b=torch.randn((cfg.dsa.n_heads * cfg.dsa.head_dim, dim), device=device, dtype=torch.bfloat16) * 0.04,
                wk_weights_proj=torch.randn(
                    (cfg.dsa.head_dim + cfg.dsa.n_heads, dim), device=device, dtype=torch.bfloat16
                )
                * 0.04,
                k_norm_weight=torch.ones((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
                k_norm_bias=torch.zeros((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
                head_dim=cfg.dsa.head_dim,
                n_heads=cfg.dsa.n_heads,
            )
            mixer = SparseMQAWeights(
                qkv_proj=torch.randn((q_size + 2 * kv_size, dim), device=device, dtype=torch.bfloat16) * 0.04,
                wo=torch.randn((dim, q_size), device=device, dtype=torch.bfloat16) * 0.04,
                indexer=indexer,
                q_size=q_size,
                kv_size=kv_size,
                local_q_heads=cfg.n_heads,
            )
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
                attention_connection=_wide(),
                mixer=mixer,
                ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
                ffn_connection=_wide(),
                ffn=_mlp(seed + 200 + spec.block_idx),
            )
        )

    torch.manual_seed(seed + 300)
    return Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.randn((cfg.vocab_size, dim), device=device, dtype=torch.bfloat16) * 0.05,
        readout_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        lm_head=torch.randn((cfg.vocab_size, dim), device=device, dtype=torch.bfloat16) * 0.04,
        blocks=tuple(blocks),
        mtp=None,
        allocated_bytes=0,
    )


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def test_packed_prefill_real_blocks_numerical_parity_cuda() -> None:
    """Layer-2 CUDA parity: real PreparedGDP + PreparedSparseMQA packed B=4 prefill matches B=1 singletons."""
    device = _require_cuda()
    cfg = _synthetic_mistral5_config()
    weights = _synthetic_mistral5_weights(cfg, device, seed=23)
    gdp_idx = next(spec.block_idx for spec in cfg.blocks if spec.is_gdp)
    mqa_idx = next(spec.block_idx for spec in cfg.blocks if spec.is_sparse_mqa)

    rows, max_query, packed_tokens, cap, blocks = 4, 16, 64, 8, 4
    state_slots, num_pages = 8, 16
    pool_packed = Mistral5StatePool.for_model(cfg, slots=state_slots, pages=num_pages, device=device, include_mtp=False)
    pool_solo = Mistral5StatePool.for_model(cfg, slots=state_slots, pages=num_pages, device=device, include_mtp=False)
    pool_packed.clear_for_preparation()
    pool_solo.clear_for_preparation()

    shared_tpt = torch.zeros((packed_tokens, blocks), dtype=torch.int32, device=device)
    meta_packed = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        token_page_table=shared_tpt,
        logit_rows=rows,
    )
    meta_solo = Mistral5Metadata.allocate(
        packed_tokens,
        1,
        blocks,
        device,
        shared_page_table=True,
        logit_rows=1,
    )

    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=cap)
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap)
    batch_packed = _Mistral5Batch(
        inputs,
        requests,
        meta_packed,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pool_packed.memory_capacity[1:],
        state_capacity=pool_packed.memory_capacity[:1],
        max_query_tokens=max_query,
    )

    dec_packed: PreparedMistral5Decoder | None = None
    dec_solo: PreparedMistral5Decoder | None = None
    try:
        with RecordedPreparationSession(
            compile_workers=1,
            autotune_effort="off",
            device=device,
            checkpoint="test-packed-prefill-parity",
            workload_schema="mistral5-hybrid-tp-v1",
            numerical_policy="default",
        ) as session:
            ws = DecoderWorkspaces.create(device, stream_overlap=False)
            session.register_scratch(ws.main)
            shared_scratch = DecoderScratch.allocate(
                packed_tokens,
                cfg,
                device,
                logit_rows=rows,
                allocate_mxfp8=False,
            )
            dec_packed = PreparedMistral5Decoder(
                weights,
                pool_packed,
                meta_packed,
                mode="prefill",
                session=session,
                workspace=ws.main,
                moe_workspace=ws.main,
                scratch=shared_scratch.rows(packed_tokens, logit_rows=rows),
                name="t.packed.b4",
                stream_overlap=False,
                indexer_supertile_k=0,
            )
            dec_solo = PreparedMistral5Decoder(
                weights,
                pool_solo,
                meta_solo,
                mode="prefill",
                session=session,
                workspace=ws.main,
                moe_workspace=ws.main,
                scratch=shared_scratch.rows(packed_tokens, logit_rows=1),
                name="t.solo.b1",
                stream_overlap=False,
            )
            session.tune(show_progress=False)
            session.freeze()

            # Step 0: Pre-populate continuing lane 1 (state_row=3, page=2) identically in both pools via B=1 prefix.
            lane1_prefix = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
            lane1_cont = [121, 132, 143, 154, 165, 176, 187, 198, 209, 220, 231]
            lane2_fresh = [17, 29, 41, 53, 65, 79, 91, 103, 115, 127, 139, 151, 163]
            lane0_valid = [5, 7, 9, 13, 15, 19]
            lane0_bad = [5, cfg.vocab_size + 7, 9, 13, 15, 19]

            meta_solo.populate_single_sequence(lane1_prefix, start_pos=0, state_slot=3, page_ids=[2])
            dec_solo()
            torch.cuda.synchronize(device)

            pool_packed.backing.copy_(pool_solo.backing)
            for plane_name, solo_plane in pool_solo.pages.items():
                pool_packed.pages[plane_name].copy_(solo_plane)

            # Seed sentinel non-zero values into rejected lane 0 (state 2, page 1) and inactive lane 3 (state 5, page 5).
            gdp_packed = pool_packed.gdp(gdp_idx)
            mqa_packed = pool_packed.sparse_mqa(mqa_idx)
            gdp_solo = pool_solo.gdp(gdp_idx)
            mqa_solo = pool_solo.sparse_mqa(mqa_idx)

            for s_row, p_id, val_c, val_r, byte_v in ((2, 1, 1.25, 0.75, 42), (5, 5, -0.75, 1.5, 67)):
                gdp_packed.conv_state[s_row].fill_(val_c)
                gdp_packed.recurrent_state[s_row].fill_(val_r)
                mqa_packed.key_cache[p_id].view(torch.uint8).fill_(byte_v)
                mqa_packed.value_cache[p_id].view(torch.uint8).fill_(byte_v + 1)
                assert mqa_packed.key_scales is not None and mqa_packed.value_scales is not None
                mqa_packed.key_scales[p_id].fill_(0.5)
                mqa_packed.value_scales[p_id].fill_(0.25)
                assert mqa_packed.index_k_cache is not None
                mqa_packed.index_k_cache[p_id].fill_(byte_v + 2)

            guard_snapshots = {
                s_row: (
                    gdp_packed.conv_state[s_row].clone(),
                    gdp_packed.recurrent_state[s_row].clone(),
                    mqa_packed.key_cache[p_id].view(torch.uint8).clone(),
                    mqa_packed.value_cache[p_id].view(torch.uint8).clone(),
                    mqa_packed.key_scales[p_id].clone(),
                    mqa_packed.value_scales[p_id].clone(),
                    mqa_packed.index_k_cache[p_id].clone(),
                )
                for s_row, p_id in ((2, 1), (5, 5))
            }
            null_conv_before = gdp_packed.conv_state[0].clone()
            null_rec_before = gdp_packed.recurrent_state[0].clone()

            # Step 1: Run packed B=4 prefill through real _Mistral5Batch + real 2-block PreparedMistral5Decoder.
            requests.admit(
                0,
                RequestAdmission(generation=1, seed=1, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
                lane0_valid,
                consumed_tokens=0,
            )
            requests.admit(
                1,
                RequestAdmission(generation=2, seed=2, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
                lane1_prefix + lane1_cont,
                consumed_tokens=len(lane1_prefix),
            )
            requests.admit(
                2,
                RequestAdmission(generation=3, seed=3, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
                lane2_fresh,
                consumed_tokens=0,
            )
            inputs.request_state_rows[0, 0] = 2
            inputs.request_state_rows[1, 0] = 3
            inputs.request_state_rows[2, 0] = 4
            inputs.page_tables[0, 0] = 1
            inputs.page_tables[1, 0] = 2
            inputs.page_tables[2, 0] = 3
            inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1, 2, -1], dtype=torch.int32, device=device))
            inputs.row_generations[:rows].copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
            inputs.live_rows[0] = 3
            inputs.query_lengths[:rows].copy_(
                torch.tensor([len(lane0_bad), len(lane1_cont), len(lane2_fresh), 0], dtype=torch.int32, device=device)
            )
            inputs.token_ids[: len(lane0_bad) + len(lane1_cont) + len(lane2_fresh)].copy_(
                torch.tensor(lane0_bad + lane1_cont + lane2_fresh, dtype=torch.int64, device=device)
            )

            val_in, present = batch_packed.validate(draft_tables=None)
            active, _, _ = batch_packed.begin(val_in, present)
            packed_logits, packed_hidden = dec_packed()
            assert packed_logits is not None
            packed_logits = packed_logits.clone()
            packed_hidden = packed_hidden.clone()
            torch.cuda.synchronize(device)

            assert active.tolist() == [False, True, True, False]
            assert int(requests.status[0].item()) == ERROR
            assert int(meta_packed.gdp.num_seqs.item()) == 3
            assert meta_packed.gdp.state_slot_ids.tolist() == [-1, 3, 4, -1]
            assert meta_packed.gdp.query_start_loc.tolist() == [0, 0, 11, 24, 24]
            assert meta_packed.sparse_mqa.request_ids[:11].tolist() == [1] * 11
            assert meta_packed.sparse_mqa.request_ids[11:24].tolist() == [2] * 13
            assert meta_packed.sparse_mqa.request_ids[24:].tolist() == [-1] * (packed_tokens - 24)

            # Step 2: Run independent B=1 singleton prefills on pool_solo for lane 1 (continuing) and lane 2 (fresh).
            meta_solo.populate_single_sequence(lane1_cont, start_pos=len(lane1_prefix), state_slot=3, page_ids=[2])
            solo1_logits, solo1_hidden = dec_solo()
            assert solo1_logits is not None
            solo1_logits = solo1_logits.clone()
            solo1_hidden = solo1_hidden[: len(lane1_cont)].clone()

            meta_solo.populate_single_sequence(lane2_fresh, start_pos=0, state_slot=4, page_ids=[3])
            solo2_logits, solo2_hidden = dec_solo()
            assert solo2_logits is not None
            solo2_logits = solo2_logits.clone()
            solo2_hidden = solo2_hidden[: len(lane2_fresh)].clone()
            torch.cuda.synchronize(device)

            # Step 3: Strict numerical parity across hidden states, logits, GDP states, and Sparse MQA FP8 KV/index caches.
            for lane_label, p_hid, s_hid, p_log, s_log, s_row, p_id, live_kv in (
                (
                    "continuing_lane1",
                    packed_hidden[:11],
                    solo1_hidden,
                    packed_logits[1],
                    solo1_logits[0],
                    3,
                    2,
                    len(lane1_prefix) + len(lane1_cont),
                ),
                (
                    "fresh_lane2",
                    packed_hidden[11:24],
                    solo2_hidden,
                    packed_logits[2],
                    solo2_logits[0],
                    4,
                    3,
                    len(lane2_fresh),
                ),
            ):
                assert torch.isfinite(p_hid).all() and float(p_hid.abs().max().item()) > 0.0, lane_label
                assert torch.isfinite(p_log).all() and float(p_log.abs().max().item()) > 0.0, lane_label
                assert _cosine(p_hid, s_hid) > 0.999, lane_label
                torch.testing.assert_close(p_hid, s_hid, atol=3e-2, rtol=3e-2)
                assert _cosine(p_log, s_log) > 0.999, lane_label
                torch.testing.assert_close(p_log, s_log, atol=5e-2, rtol=5e-2)

                assert _cosine(gdp_packed.recurrent_state[s_row], gdp_solo.recurrent_state[s_row]) > 0.9995, lane_label
                torch.testing.assert_close(
                    gdp_packed.recurrent_state[s_row], gdp_solo.recurrent_state[s_row], atol=2e-2, rtol=2e-2
                )
                assert _cosine(gdp_packed.conv_state[s_row], gdp_solo.conv_state[s_row]) > 0.9995, lane_label
                torch.testing.assert_close(
                    gdp_packed.conv_state[s_row], gdp_solo.conv_state[s_row], atol=2e-2, rtol=2e-2
                )

                assert mqa_packed.key_scales is not None and mqa_solo.key_scales is not None
                assert mqa_packed.value_scales is not None and mqa_solo.value_scales is not None
                assert mqa_packed.index_k_cache is not None and mqa_solo.index_k_cache is not None
                pk_deq = (
                    mqa_packed.key_cache[p_id, :live_kv].float().view(live_kv, cfg.n_kv_heads, 2, 128)
                    * mqa_packed.key_scales[p_id, :live_kv].unsqueeze(-1)
                ).reshape(live_kv, -1)
                sk_deq = (
                    mqa_solo.key_cache[p_id, :live_kv].float().view(live_kv, cfg.n_kv_heads, 2, 128)
                    * mqa_solo.key_scales[p_id, :live_kv].unsqueeze(-1)
                ).reshape(live_kv, -1)
                pv_deq = (
                    mqa_packed.value_cache[p_id, :live_kv].float().view(live_kv, cfg.n_kv_heads, 2, 128)
                    * mqa_packed.value_scales[p_id, :live_kv].unsqueeze(-1)
                ).reshape(live_kv, -1)
                sv_deq = (
                    mqa_solo.value_cache[p_id, :live_kv].float().view(live_kv, cfg.n_kv_heads, 2, 128)
                    * mqa_solo.value_scales[p_id, :live_kv].unsqueeze(-1)
                ).reshape(live_kv, -1)
                assert _cosine(pk_deq, sk_deq) > 0.999, lane_label
                torch.testing.assert_close(pk_deq, sk_deq, atol=5e-2, rtol=5e-2)
                assert _cosine(pv_deq, sv_deq) > 0.999, lane_label
                torch.testing.assert_close(pv_deq, sv_deq, atol=5e-2, rtol=5e-2)
                # Planar FP8 DSA index_k cache: [64 * 128] FP8 bytes + [64] FP32 scales.
                idx_bytes = PAGE_TOKENS * cfg.dsa.head_dim
                pk_fp8 = mqa_packed.index_k_cache[p_id, :idx_bytes].view(torch.float8_e4m3fn).view(PAGE_TOKENS, -1)
                sk_fp8 = mqa_solo.index_k_cache[p_id, :idx_bytes].view(torch.float8_e4m3fn).view(PAGE_TOKENS, -1)
                pk_sc = mqa_packed.index_k_cache[p_id, idx_bytes:].view(torch.float32)
                sk_sc = mqa_solo.index_k_cache[p_id, idx_bytes:].view(torch.float32)
                pidx_deq = pk_fp8[:live_kv].float() * pk_sc[:live_kv, None]
                sidx_deq = sk_fp8[:live_kv].float() * sk_sc[:live_kv, None]
                assert _cosine(pidx_deq, sidx_deq) > 0.999, lane_label
                torch.testing.assert_close(pidx_deq, sidx_deq, atol=5e-2, rtol=5e-2)

            # Step 4: Bit-exact zero mutation on rejected lane 0, inactive lane 3, and reserved null slot 0.
            for s_row, p_id in ((2, 1), (5, 5)):
                exp_c, exp_r, exp_k, exp_v, exp_ks, exp_vs, exp_idx = guard_snapshots[s_row]
                assert torch.equal(gdp_packed.conv_state[s_row], exp_c)
                assert torch.equal(gdp_packed.recurrent_state[s_row], exp_r)
                assert torch.equal(mqa_packed.key_cache[p_id].view(torch.uint8), exp_k)
                assert torch.equal(mqa_packed.value_cache[p_id].view(torch.uint8), exp_v)
                assert torch.equal(mqa_packed.key_scales[p_id], exp_ks)
                assert torch.equal(mqa_packed.value_scales[p_id], exp_vs)
                assert torch.equal(mqa_packed.index_k_cache[p_id], exp_idx)
            assert torch.equal(gdp_packed.conv_state[0], null_conv_before)
            assert torch.equal(gdp_packed.recurrent_state[0], null_rec_before)
    finally:
        if dec_packed is not None:
            dec_packed.close()
        if dec_solo is not None:
            dec_solo.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def test_packed_prefill_generation_and_absorb_packed_cudagraph_cuda() -> None:
    """Real CUDA packed _PreparedTextGeneration + _PreparedMTPPrefill + absorb_packed in a 0-alloc CUDAGraph."""
    import triton
    from b12x.preparation import PreparationSession
    from ignition.preparation.triton import prepare_triton

    device = _require_cuda()
    vocab, dim, rows, max_query, packed_tokens, cap, blocks = 4096, 256, 4, 16, 32, 8, 4
    state_rows = 16

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap)
    draft_tables = torch.full((cap, blocks), -1, dtype=torch.int32, device=device)
    completion = CompletionOutputs.allocate((2, cap, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.tensor([11], dtype=torch.int64, device=device)
    pages_cap = torch.tensor([32], dtype=torch.int64, device=device)
    state_cap = torch.tensor([state_rows], dtype=torch.int64, device=device)

    meta = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        logit_rows=rows,
    )
    pool = SimpleNamespace(
        last_hidden=torch.zeros((state_rows, dim), dtype=torch.bfloat16, device=device),
        memory_capacity=torch.tensor([state_rows, 32], dtype=torch.int64, device=device),
    )

    streams = torch.zeros((packed_tokens, 3, dim), dtype=torch.bfloat16, device=device)
    final_hidden = torch.zeros((packed_tokens, dim), dtype=torch.bfloat16, device=device)
    selected_hidden = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
    logits_buf = torch.zeros((rows, vocab), dtype=torch.float32, device=device)

    # Distinct one-hot-ish weight signatures so each lane's selected hidden row samples a distinct token.
    target_tokens = (311, 722, 1533)
    lm_head_weight = torch.zeros((vocab, dim), dtype=torch.bfloat16, device=device)
    for lane_idx, tok in enumerate(target_tokens):
        lm_head_weight[tok, lane_idx] = 8.0

    expand_block = triton.next_power_of_2(dim)
    expand_grid = (packed_tokens, 1, 1)
    expand_options = dict(
        HIDDEN_SIZE=dim,
        NUM_STREAMS=3,
        BLOCK_SIZE=expand_block,
        num_warps=_num_warps_for_block(expand_block, packed_tokens),
    )
    expand_compiled = prepare_triton(
        _expand_embedding_kernel,
        (final_hidden, streams, int(final_hidden.stride(0)), int(streams.stride(0)), int(streams.stride(1))),
        expand_grid,
        **expand_options,
    ).compiled

    gather_block = triton.next_power_of_2(dim)
    gather_grid = (rows, 1, 1)
    gather_options = dict(
        src_row_stride=int(final_hidden.stride(0)),
        dst_row_stride=int(selected_hidden.stride(0)),
        SRC_ROWS=packed_tokens,
        HIDDEN=dim,
        BLOCK=gather_block,
        num_warps=_num_warps_for_block(gather_block),
    )
    gather_compiled = prepare_triton(
        _gather_rows_bf16_kernel,
        (final_hidden, meta.logit_row_indices, selected_hidden),
        gather_grid,
        **gather_options,
    ).compiled

    def _run_lm_head(inp: torch.Tensor) -> torch.Tensor:
        torch.matmul(inp.float(), lm_head_weight.float().T, out=logits_buf)
        return logits_buf

    decoder = object.__new__(PreparedMistral5Decoder)
    decoder.config = SimpleNamespace(dim=dim)
    decoder.metadata = meta
    decoder.gdp_records = None
    decoder.scratch = SimpleNamespace(
        streams=streams,
        mixer_in=final_hidden,
        mixer_mx=None,
        shortcut_in=torch.zeros((packed_tokens, dim), dtype=torch.bfloat16, device=device),
        final_hidden=final_hidden,
        selected_hidden=selected_hidden,
        logits=logits_buf,
    )
    decoder._expand_compiled = expand_compiled
    decoder._expand_grid = expand_grid
    decoder._expand_options = expand_options
    decoder._gather_compiled = gather_compiled
    decoder._gather_grid = gather_grid
    decoder._gather_options = gather_options
    decoder._first_emit_mixer_mxfp8 = False
    decoder._first_has_shortcut = False
    decoder.entry_read = lambda s, **kw: (s, (final_hidden, None), None)
    decoder.blocks = ()
    decoder.lm_head = _run_lm_head
    decoder.embedding = lambda: final_hidden

    batch = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
        state_capacity=state_cap,
        max_query_tokens=max_query,
    )

    # Real PreparedMistral5MTP.absorb_packed + _pack_absorb_packed_kernel capturing output buffers.
    lane_rows = packed_tokens
    absorb_lane = SimpleNamespace(
        rows=lane_rows,
        token_ids=torch.full((lane_rows,), -9, dtype=torch.int64, device=device),
        input_hidden=torch.full((lane_rows, dim), -9.0, dtype=torch.bfloat16, device=device),
        slot_mapping=torch.full((lane_rows,), -9, dtype=torch.int64, device=device),
        run_cache_write=lambda: None,
    )
    mtp = object.__new__(PreparedMistral5MTP)
    mtp.is_local = False
    mtp.config = SimpleNamespace(dim=dim)
    mtp.max_prefill_tokens = packed_tokens
    mtp.max_pages_per_seq = blocks
    mtp._dcp_world = 1
    mtp._dcp_rank_index = torch.zeros((1,), dtype=torch.int32, device=device)
    mtp._pack_absorb_packed_cache = {}
    mtp.absorb_lane = lambda n: absorb_lane

    with PreparationSession(device=device, autotune=False) as session:
        gen = _PreparedTextGeneration(
            decoder,
            batch,
            pool,
            completion,
            frame,
            sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="packed-terminal-prefill-b4-w16-p32.gen",
            sample=True,
        )
        mtp_prefill = _PreparedMTPPrefill(gen, mtp, draft_tables)
        session.freeze()

        # Warmup on empty submission (compiles _pack_absorb_packed_kernel before CUDAGraph capture).
        inputs.live_rows[0] = 0
        mtp_prefill()
        torch.cuda.synchronize()

        # Capture full packed generation + MTP absorb_packed inside one CUDAGraph.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            mtp_prefill()

        # Populate 3 active lanes + 1 inactive lane:
        # - lane 0 (slot 0, state 2): fresh pos=0, len=6 -> emits t=1..5 at draft_pos 0..4 (skips t=0)
        # - lane 1 (slot 1, state 3): continuing pos=12, len=5 -> t=6 pairs with prev_hidden at draft_pos 11; t=7..10 at 12..15
        # - lane 2 (slot 4, state 5): fresh pos=0, len=1 -> emits 0 MTP tokens (t=11 skipped), still samples token!
        # - lane 3: inactive
        tok0 = [10, 11, 12, 13, 14, 15]
        tok1 = [20, 21, 22, 23, 24]
        tok2 = [30]
        requests.admit(
            0,
            RequestAdmission(generation=1, seed=10, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            tok0,
            consumed_tokens=0,
        )
        requests.admit(
            1,
            RequestAdmission(generation=2, seed=20, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            list(range(12)) + tok1,
            consumed_tokens=12,
        )
        requests.admit(
            4,
            RequestAdmission(generation=3, seed=30, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            tok2,
            consumed_tokens=0,
        )
        prev_lane1_hidden = torch.full((dim,), 7.5, dtype=torch.bfloat16, device=device)
        pool.last_hidden[3].copy_(prev_lane1_hidden)
        untouched_hidden = torch.full((dim,), -3.25, dtype=torch.bfloat16, device=device)
        pool.last_hidden[9].copy_(untouched_hidden)

        inputs.request_state_rows[0, 0] = 2
        inputs.request_state_rows[1, 0] = 3
        inputs.request_state_rows[4, 0] = 5
        inputs.page_tables[0, 0] = 1
        inputs.page_tables[1, 0] = 2
        inputs.page_tables[4, 0] = 3
        draft_tables[0, 0] = 6
        draft_tables[1, 0] = 7
        draft_tables[4, 0] = 8
        inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1, 4, -1], dtype=torch.int32, device=device))
        inputs.row_generations[:rows].copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
        inputs.live_rows[0] = 3
        inputs.query_lengths[:rows].copy_(torch.tensor([6, 5, 1, 0], dtype=torch.int32, device=device))
        inputs.sample_enabled[:rows].copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=device))
        inputs.token_ids[:12].copy_(torch.tensor(tok0 + tok1 + tok2, dtype=torch.int64, device=device))

        # Populate distinct hidden rows for t=0..11; set last token of each lane to activate its target_token.
        final_hidden.zero_()
        for t in range(12):
            final_hidden[t].fill_(float(t + 1) * 0.25)
        final_hidden[5].zero_()
        final_hidden[5, 0] = 2.0
        final_hidden[10].zero_()
        final_hidden[10, 1] = 2.0
        final_hidden[11].zero_()
        final_hidden[11, 2] = 2.0

        frame[0] = 0
        sequence[0] = 202
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]

        assert alloc_after == alloc_before
        # Text generation: per-lane saved hidden, consumed_tokens, and deterministic sampled tokens.
        assert torch.equal(pool.last_hidden[2], final_hidden[5])
        assert torch.equal(pool.last_hidden[3], final_hidden[10])
        assert torch.equal(pool.last_hidden[5], final_hidden[11])
        assert torch.equal(pool.last_hidden[9], untouched_hidden)
        assert int(requests.consumed_tokens[0].item()) == 6
        assert int(requests.consumed_tokens[1].item()) == 17
        assert int(requests.consumed_tokens[4].item()) == 1
        for slot, expected_tok in zip((0, 1, 4), target_tokens, strict=True):
            assert int(completion.records[0, slot, EMITTED_COUNT_FIELD].item()) == 1
            assert int(completion.records[0, slot, TOKEN_FIELD].item()) == expected_tok

        # MTP absorb_packed exact lag-1 pairing & slot mapping across fresh, continuing, 1-token, and padded rows.
        expected_slots = (
            [-1]
            + [6 * MTP_PAGE_SIZE + p for p in range(5)]
            + [7 * MTP_PAGE_SIZE + p for p in range(11, 16)]
            + [-1]
            + [-1] * (packed_tokens - 12)
        )
        expected_tokens = [0] + tok0[1:] + tok1 + [0] + [0] * (packed_tokens - 12)
        assert absorb_lane.slot_mapping.tolist() == expected_slots
        assert absorb_lane.token_ids.tolist() == expected_tokens
        assert torch.equal(absorb_lane.input_hidden[0], torch.zeros(dim, dtype=torch.bfloat16, device=device))
        for t in range(1, 6):
            assert torch.equal(absorb_lane.input_hidden[t], final_hidden[t - 1])
        assert torch.equal(absorb_lane.input_hidden[6], prev_lane1_hidden)
        for t in range(7, 11):
            assert torch.equal(absorb_lane.input_hidden[t], final_hidden[t - 1])
        assert torch.equal(absorb_lane.input_hidden[11], torch.zeros(dim, dtype=torch.bfloat16, device=device))
        assert torch.equal(
            absorb_lane.input_hidden[12:],
            torch.zeros((packed_tokens - 12, dim), dtype=torch.bfloat16, device=device),
        )

    # Verify DCP WORLD=2 ownership sharding in absorb_packed (rank 0 owns even draft_pos, rank 1 owns odd).
    for rank in (0, 1):
        mtp._dcp_world = 2
        mtp._dcp_rank_index = torch.tensor([rank], dtype=torch.int64, device=device)
        mtp._pack_absorb_packed_cache.clear()
        prev_buf = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
        prev_buf[1].copy_(prev_lane1_hidden)
        mtp.absorb_packed(
            batch.token_ids_i64,
            final_hidden,
            prev_buf,
            row_ids=meta.sparse_mqa.request_ids,
            row_starts=meta.gdp.query_start_loc[:-1],
            start_positions=torch.tensor([0, 12, 0, 0], dtype=torch.int64, device=device),
            active=torch.tensor([True, True, True, False], device=device),
            page_tables=draft_tables[torch.tensor([0, 1, 4, 0], dtype=torch.int64, device=device)],
        )
        torch.cuda.synchronize()
        expected_dcp_slots = [-1] * packed_tokens
        group_tokens = 16
        for local_i in range(1, 6):
            draft_pos = local_i - 1
            grp = draft_pos // group_tokens
            if grp % 2 == rank:
                local_p = (grp // 2) * group_tokens + (draft_pos % group_tokens)
                expected_dcp_slots[local_i] = 6 * MTP_PAGE_SIZE + local_p
        for local_i in range(5):
            draft_pos = 12 + local_i - 1
            grp = draft_pos // group_tokens
            if grp % 2 == rank:
                local_p = (grp // 2) * group_tokens + (draft_pos % group_tokens)
                expected_dcp_slots[6 + local_i] = 7 * MTP_PAGE_SIZE + local_p
        assert absorb_lane.slot_mapping.tolist() == expected_dcp_slots

    # Contiguity guard rejects strided 1D inputs cleanly.
    with pytest.raises(ValueError, match="contiguous"):
        mtp.absorb_packed(
            torch.zeros((packed_tokens * 2,), dtype=torch.int64, device=device)[::2],
            final_hidden,
            torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
            row_ids=meta.sparse_mqa.request_ids,
            row_starts=meta.gdp.query_start_loc[:-1],
            start_positions=torch.zeros((rows,), dtype=torch.int64, device=device),
            active=torch.zeros((rows,), dtype=torch.bool, device=device),
            page_tables=torch.zeros((rows, blocks), dtype=torch.int32, device=device),
        )
