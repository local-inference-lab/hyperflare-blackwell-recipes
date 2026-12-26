# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 context placement, IndexShare, and attention over unpooled records."""

import os
from dataclasses import replace

import pytest
import torch
from google.protobuf import json_format
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.execution import GraphSignature
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.glm54 import contract
from hyperflare_recipes.recipes.glm54.batch import (
    BatchInputs,
    pack_speculative_metadata,
)
from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm54.dcp import (
    Glm54ContextShards,
    merge_candidates,
    pack_candidates,
    pack_records,
    scatter_records,
)
from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
from hyperflare_recipes.recipes.glm54.model import Glm54TextConfig, indexer_owner_layer
from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.glm54.recipe import RECIPE
from hyperflare_recipes.recipes.glm54.speculative import _append_draft_slot

_ALIAS = "glm-5.4-nvfp4"
_CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned SM120 GPU",
)


def _params(*options):
    args = parse_args(["export", _ALIAS, *options], recipes=recipes())
    return preparation.resolve_parameters(resolve(_ALIAS), args, None)


def _plan(world, params, capability=(12, 0)):
    gpus = tuple(
        planning.Gpu(i, "Blackwell", f"GPU-{i}", 180 << 30, 180 << 30, capability)
        for i in range(world)
    )
    return planning.fit(
        RECIPE, RECIPE.checkpoints[0], gpus, parameters=params, reserve_bytes=0
    )


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("mtp", [True, False])
def test_context_plan_and_manifest(world, mtp):
    options = () if mtp else ("--no-mtp",)
    replicated = _plan(world, _params(*options))
    plan = _plan(world, _params("--context-parallel", *options))
    prep = PreparationConfig(parameters=plan.parameters, devices=tuple(range(world)))
    assert not replicated.parameters.context_parallel.enabled
    assert replicated.page_tokens == replicated.costs.page_tokens == 64
    assert plan.page_tokens == prep.page_tokens == plan.costs.page_tokens == world * 64
    assert plan.declared_context == replicated.declared_context == 1_048_576
    assert plan.minimum_pages * world == replicated.minimum_pages
    assert (
        plan.costs.page_bytes
        == replicated.costs.page_bytes
        == (3_502_592 if mtp else 3_452_160)
    )
    assert plan.costs.state_row_bytes == replicated.costs.state_row_bytes
    assert plan.weights_bytes == replicated.weights_bytes
    staging = 4 * 65536 if world == 4 else 9 * 8192
    assert (
        plan.graph_bytes - replicated.graph_bytes
        == (1_048_576 + staging) * 656 + world * 8
    )
    for deployment, enabled in ((replicated, False), (plan, True)):
        params, ctx = deployment.parameters, deployment.parameter_context
        args = params.reproduction_args(ctx)
        assert ("--context-parallel" in args) is enabled
        assert "--no-context-parallel" not in args
        assert ("--no-mtp" in args) is not mtp
        manifest = {key: value for key, _, value in params.manifest_parameters(ctx)}
        assert manifest["context_parallel"] is enabled
        assert manifest["context_parallel_size"] == (world if enabled else 0)
        assert (
            deployment.to_dict()["context_parallel_size"]
            == manifest["context_parallel_size"]
        )
        restored = RECIPE.parameters.from_manifest(manifest)
        restored.validate(replace(ctx, root=restored))
        assert restored.context_parallel.enabled is enabled
        assert _plan(world, restored).page_tokens == deployment.page_tokens


@pytest.mark.parametrize("world", [1, 2, 3, 16])
def test_context_rejects_unsupported_tp(world):
    with pytest.raises(UsageError, match="TP4 or TP8"):
        _plan(world, _params("--context-parallel"))


def test_context_rejects_incompatible_layouts_and_transports():
    params = _params("--context-parallel")
    with pytest.raises(UsageError, match="--paged-swa"):
        _plan(4, _params("--context-parallel", "--paged-swa"))
    with pytest.raises(UsageError, match="single host"):
        _plan(4, replace(params, multi_host=True))
    with pytest.raises(UsageError, match="SM120"):
        _plan(4, params, capability=(10, 3))
    with pytest.raises(UsageError, match="full tensor-parallel group"):
        _plan(
            8,
            replace(params, context_parallel=replace(params.context_parallel, size=4)),
        )
    with pytest.raises(ValueError, match="TP4 or TP8"):
        PreparationConfig(parameters=params, devices=(0,))
    with pytest.raises(ValueError, match="aligned"):
        PreparationConfig(parameters=params, context=320)
    assert _plan(4, _params("--paged-swa")).costs.page_bytes == 3_502_592 + 1_175_552


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("mtp", [True, False])
def test_sharded_contract_and_partial_page_storage(world, mtp):
    page = 64 * world
    geometry = {"page_tokens": page, "context_ranks": world, "mtp": mtp}
    pool = ContinuationPool.allocate(None, slots=5, pages=3, device="meta", **geometry)
    assert page_bytes(None, **geometry) == page_bytes(None, mtp=mtp)
    assert pool.layout.row_bytes == (5_917_184 if mtp else 5_816_064)
    ring = pool.loop_layer(26).cache
    pool.replace_pages(7)
    assert pool.loop_layer(26).cache is ring
    assert ring.shape == (5, 128, 656) and ring.stride(0) == pool.layout.row_bytes
    for name, tensor in pool.partial_pages():
        assert tensor.shape == (7, pool.layout.region(name).nbytes)
    for name, tensor in pool.draft_pages():
        assert tensor.shape == (7, pool.layout.region(name).nbytes // 2)
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty(5, dtype=torch.int64, device="meta"),
        "page_tables": torch.empty(
            (4, 1_048_576 // page), dtype=torch.int32, device="meta"
        ),
    }
    if mtp:
        buffers["draft_page_tables"] = torch.empty_like(buffers["page_tables"])
    regions = pool.history_regions(buffers, replicated=False)
    assert buffers["cache.0.latent"].shape == (7, 64, 656)
    assert buffers["cache.0.index"].shape == (7, 64, 132)
    assert ("cache.78.index" in buffers) is mtp
    signature = GraphSignature(
        "decode",
        1,
        1,
        ("request_state_rows", "row_slot_ids", "row_generations", "live_rows"),
    )
    model = contract.prepare(
        {"decode1": signature},
        buffers,
        pool,
        page_tokens=page,
        draft_lag=1 if mtp else None,
        regions=regions,
    )
    cache = json_format.ParseDict(model, proto.ModelContract()).cache
    assert cache.page_tokens == page
    assert len(cache.regions) == (102 if mtp else 100)
    assert [t.page_offset for t in cache.page_tables] == ([0, 1] if mtp else [0])
    assert all(not r.replicated and r.tokens_per_record == 1 for r in cache.regions[1:])
    with pytest.raises(ValueError, match="replicated"):
        pool.history_regions({}, replicated=True)
    with pytest.raises(ValueError, match="page_tokens"):
        page_bytes(None, page_tokens=64, context_ranks=world)


@pytest.mark.parametrize("world", [1, 4, 8])
def test_token_stripes_and_visible_tails(world):
    page = 64 * world
    positions = torch.arange(-1, 3 * page + 2)
    table = torch.tensor([[5, 2, -1]], dtype=torch.int32)
    endpoints = torch.arange(-1, page + world + 1, dtype=torch.int32)
    for rank in range(world):
        shards = Glm54ContextShards.on(rank, world, "cpu")
        assert shards.page_tokens == page
        expected = [
            [5, 2][t // page] * 64 + (t % page) // world
            if 0 <= t < 2 * page and t % world == rank
            else -1
            for t in positions.tolist()
        ]
        assert shards.token_slots(positions, table).tolist() == expected
        counts = shards.local_tokens(endpoints)
        assert counts.dtype == torch.int32
        assert counts.tolist() == [
            len(range(rank, end, world)) for end in endpoints.tolist()
        ]


@pytest.mark.parametrize("world", [4, 8])
def test_speculative_and_draft_pages_preserve_mrope_and_replicate_ring(world):
    inputs = BatchInputs.allocate(6, 2, "cpu", capacity=2)
    inputs.live_rows.fill_(2)
    inputs.request_state_rows[:, 0] = torch.tensor([1, 2])
    inputs.page_tables.copy_(torch.tensor([[1, 9], [4, 7]]))
    slots = torch.tensor([1, 0])
    lengths = torch.tensor([3, 1])
    page = world * 64
    starts = torch.tensor([page - 1, 0])
    tokens = torch.arange(6).reshape(2, 3)
    mrope = torch.arange(18).reshape(3, 6)
    for rank in range(world):
        shards = Glm54ContextShards.on(rank, world, "cpu")
        target = pack_speculative_metadata(
            slots,
            lengths,
            lengths > 0,
            starts,
            tokens,
            inputs,
            page_tokens=page,
            shards=shards,
            mrope_delta=torch.tensor([0, 7, -5]),
        ).indexed
        assert target.positions.tolist() == [page - 1, page, page + 1, 0, -1, -1]
        assert target.swa_token_slots.tolist() == [383, 256, 257, 128, -1, -1]
        assert (
            target.mrope_positions.tolist()
            == [[page - 6, page - 5, page - 4, 7, -1, -1]] * 3
        )
        draft = DraftMetadata.pack(
            slots,
            lengths,
            starts,
            tokens,
            torch.zeros(6, 6144, dtype=torch.bfloat16),
            inputs.page_tables,
            capacity=3,
            state_rows=inputs.request_state_rows,
            page_tokens=page,
            shards=shards,
            mrope_positions=mrope,
        ).indexed
        assert torch.equal(draft.mrope_positions[:, :4], mrope[:, :4])
        assert (draft.mrope_positions[:, 4:] == -1).all()
        expected = [
            319 if rank == world - 1 else -1,
            448 if rank == 0 else -1,
            448 if rank == 1 else -1,
            64 if rank == 0 else -1,
            -1,
            -1,
        ]
        assert target.token_slots.tolist() == draft.token_slots.tolist() == expected


@pytest.mark.parametrize("world", [4, 8])
def test_replicated_swa_contributes_once_to_natural_log_reduction(world):
    # One token, a page tail, a full window and an inactive row have distinct owners and normalizers.
    positions = torch.tensor([0, 63, 128, 255, -1])
    lengths = (positions + 1).clamp_max(128)
    tokens = torch.arange(256)
    main = tokens <= positions[:, None]
    ring = torch.arange(128) < lengths[:, None]
    scores = torch.linspace(-3, 2, 384)
    values = torch.linspace(1, 4, 384).square()
    union = scores.masked_fill(~torch.cat((main, ring), dim=1), -torch.inf)
    expected = union.softmax(-1).nan_to_num() @ values
    partials, lses = [], []
    for rank in range(world):
        shards = Glm54ContextShards.on(rank, world, "cpu")
        slots = shards.token_slots(tokens, torch.tensor([[0]]))
        local = main & (slots >= 0)
        extra = torch.arange(128) < shards.swa_lengths(positions, lengths)[:, None]
        logits = scores.masked_fill(~torch.cat((local, extra), dim=1), -torch.inf)
        lses.append(logits.logsumexp(-1))
        partials.append(logits.softmax(-1).nan_to_num() @ values)
    weights = torch.stack(lses).softmax(0).nan_to_num()
    torch.testing.assert_close((torch.stack(partials) * weights).sum(0), expected)
    torch.testing.assert_close(torch.stack(lses).logsumexp(0), union.logsumexp(-1))


def test_draft_selection_evicts_in_global_order():
    selected = torch.arange(2048, dtype=torch.int32).repeat(2, 1)
    counts = torch.tensor([2048, 6], dtype=torch.int32)
    for step in (1, 2):
        selected, counts = _append_draft_slot(
            (selected, counts),
            torch.tensor([9800 + step, 5 + step]),
            torch.ones(2, dtype=torch.bool),
            step_index=step,
        )
    assert counts.tolist() == [2048, 8]
    assert selected[0, -3:].tolist() == [2045, 9802, 9801]
    assert selected[1, :8].tolist() == list(range(8))


def test_indexshare_carries_one_physical_pair_per_anchor_across_both_cycles():
    cfg = Glm54TextConfig()
    with FakeTensorMode():
        shards = Glm54ContextShards.on(1, 4, "cpu")
        metadata = IndexMetadata.allocate(4, 2, 8, "cpu")
        logical = (
            torch.empty((4, 2048), dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
        )
        saved = []
        for layer in range(cfg.num_hidden_layers):
            anchor = layer in cfg.full_indexer_layers
            physical, carry = shards.decode_selection(
                logical if anchor else saved[-1], metadata, anchor=anchor, draft=False
            )
            saved.append(carry)
            assert physical is saved[indexer_owner_layer(cfg, layer)]
            assert physical[0] is not logical[0]
        virtual = list(saved)
        for pair in saved[cfg.loop_start_layer : cfg.loop_end_layer]:
            physical, carry = shards.decode_selection(
                pair, metadata, anchor=False, draft=False
            )
            assert physical is carry is pair
            virtual.append(physical)
        assert len(virtual) == 106
        for field in (0, 1):
            assert len({id(pair[field]) for pair in virtual}) == 21
        physical, carry = shards.decode_selection(
            logical, metadata, anchor=True, draft=True
        )
        assert physical is not logical and carry is logical


@pytest.mark.parametrize("world", [4, 8])
def test_export_candidate_filter_and_window_mutations(world):
    class SelectAndGather(torch.nn.Module):
        def forward(
            self,
            rank,
            local,
            scores,
            lengths,
            tables,
            requests,
            cache,
            end,
            records,
            counts,
            slab,
        ):
            shards = Glm54ContextShards(0, world, rank)
            packed = pack_candidates(local, scores, lengths, rank, world)
            indices, sizes = merge_candidates(packed.repeat(1, world, 1))
            physical, owned = shards.filter_local_selected_indices(
                indices, sizes, tables, requests
            )
            pack_records(cache, tables[0], end, rank, 0, records, counts)
            scatter_records(records, counts, 0, slab)
            return physical, owned, slab

    args = (
        torch.tensor([0]),
        torch.zeros((3, 2048), dtype=torch.int32),
        torch.ones(3, 2048),
        torch.ones(3, dtype=torch.int32),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros((2, 64, 656), dtype=torch.uint8),
        torch.tensor([1]),
        torch.empty((world, 64 * 656), dtype=torch.uint8),
        torch.empty(world, dtype=torch.int64),
        torch.empty((world, 64, 656), dtype=torch.uint8),
    )
    program = torch.export.export(SelectAndGather(), args, strict=True)
    with FakeTensorMode() as mode:
        physical, owned, slab = program.module()(*(mode.from_tensor(t) for t in args))
        assert physical.shape == (3, 2048) and physical.dtype == torch.int32
        assert owned.shape == (3,) and owned.dtype == torch.int32
        assert slab.shape == (world, 64, 656) and slab.dtype == torch.uint8


@_CUDA
@pytest.mark.parametrize("world", [4, 8])
def test_filter_on_permuted_pages_and_compiled_rank_rebinding(world):
    device = torch.device("cuda:0")
    tables = torch.tensor([[7, -1, 2], [3, 1, 4]], dtype=torch.int32, device=device)
    requests = torch.tensor([1, 0, 1], dtype=torch.int32, device=device)
    selected = torch.arange(2048, dtype=torch.int32, device=device).flip(0).repeat(3, 1)
    selected[0, ::11] = -1
    selected[1, :8] = torch.tensor(
        [0, 1, 2, 3, world * 64, world * 128, -1, 2048], device=device
    )
    sizes = torch.tensor([2048, 8, 0], dtype=torch.int32, device=device)

    def translate(rank):
        return Glm54ContextShards(0, world, rank).filter_local_selected_indices(
            selected, sizes, tables, requests
        )

    compiled = torch.compile(translate, fullgraph=True)
    for rank in range(world):
        indices, counts = compiled(torch.tensor([rank], device=device))
        for row, request in enumerate(requests.tolist()):
            pages = tables[request].tolist()
            expected = []
            for token in selected[row, : sizes[row].item()].tolist():
                block, offset = divmod(token, world * 64)
                if (
                    0 <= block < len(pages)
                    and pages[block] >= 0
                    and offset % world == rank
                ):
                    expected.append(pages[block] * 64 + offset // world)
            assert counts[row].item() == len(expected)
            assert indices[row].tolist() == expected + [-1] * (2048 - len(expected))


@_CUDA
@pytest.mark.parametrize("world", [4, 8])
def test_exact_candidate_merge_across_ranks(world):
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(5454)
    packed, references = [], []
    for rank in range(world):
        local = torch.randperm(
            2048, generator=generator, device=device, dtype=torch.int32
        ).repeat(3, 1)
        local[0] += 1_048_576 // world - 2048
        local[1, :5] = torch.tensor([-1, 1, 2, 3, 4], dtype=torch.int32, device=device)
        local[1, 5:] = -1
        scores = torch.randint(
            -31, 32, local.shape, generator=generator, device=device
        ).float()
        scores[1, :5] = torch.tensor(
            [1e6, -0.0, 0.0, float("nan"), float("inf")], device=device
        )
        lengths = torch.tensor(
            [1_048_576 // world, 5, 0], dtype=torch.int32, device=device
        )
        valid = (local >= 0) & (local < lengths[:, None]) & scores.isfinite()
        ref = torch.stack(
            (
                scores.masked_fill(~valid, -torch.inf),
                (local * world + rank).masked_fill(~valid, -1).float(),
            ),
            dim=-1,
        )
        pairs = pack_candidates(
            local, scores, lengths, torch.tensor([rank], device=device), world
        )
        assert torch.equal(pairs, ref)
        packed.append(pairs)
        references.append(ref)
    reference = torch.cat(references, dim=1)
    ids = reference[:, :, 1].int()
    by_id = ids.argsort(dim=1)
    by_score = (
        reference[:, :, 0].gather(1, by_id).argsort(dim=1, descending=True, stable=True)
    )
    expected = ids.gather(1, by_id.gather(1, by_score[:, :2048]))
    indices, counts = merge_candidates(torch.cat(packed, dim=1))
    assert torch.equal(indices, expected)
    assert counts.tolist() == [2048, 2 * world, 0]


@_CUDA
@pytest.mark.parametrize("world", [4, 8])
def test_window_record_bytes_and_poisoned_suffix(world):
    device = torch.device("cuda:0")
    table = torch.tensor([3, 0, 2], device=device, dtype=torch.int32)
    generator = torch.Generator(device=device).manual_seed(5401)
    caches = torch.randint(
        256, (world, 4, 64, 656), generator=generator, device=device, dtype=torch.uint8
    )
    reference = (
        caches[:, table.long()].reshape(world, -1, 656).transpose(0, 1).reshape(-1, 656)
    )
    counts = torch.empty(world, device=device, dtype=torch.int64)
    records = torch.empty((world, 64 * 656), device=device, dtype=torch.uint8)
    slab = torch.empty_like(reference)
    for endpoint in (
        0,
        1,
        64 * world,
        129 * world + 3,
        len(reference),
        len(reference) + 7,
    ):
        end = torch.tensor([endpoint], dtype=torch.int32, device=device)
        live = min(endpoint, len(reference))
        slab.fill_(227)
        for first in (0, 64, 128):
            records.fill_(183)
            for rank in range(world):
                # TP4 packs the rank's in-place row. TP8 sends a disjoint fixed-width row.
                output = records if world == 4 else records[rank : rank + 1]
                counts.fill_(-1)
                pack_records(
                    caches[rank],
                    table,
                    end,
                    torch.tensor([rank], device=device),
                    first,
                    output,
                    counts,
                )
                assert counts.tolist() == [
                    min(64, max(0, len(range(r, live, world)) - first)) * 656
                    for r in range(world)
                ]
            scatter_records(records, counts, first, slab)
        assert torch.equal(slab[:live], reference[:live])
        assert (slab[live:] == 227).all()


@_CUDA
@pytest.mark.parametrize("world,dual", [(1, False), (4, False), (4, True), (8, True)])
def test_glm_nsa_attention_against_one_global_softmax(world, dual):
    """Run the prepared decode and extend kernels on one GPU with disjoint, simulated TP ranks."""
    from b12x.attention import sparse_mla
    from b12x.attention._shared.mla.reference import (
        pack_mla_kv_cache_reference,
        unpack_mla_kv_cache_reference,
    )
    from b12x.comm.pcie import lse_reduce_scatter_reference
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA

    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(5402)
    rows, heads, tokens = 4, 64, 128 * world
    positions = torch.tensor([0, 16, tokens - 3, -1], device=device)
    lengths = (positions + 1).int()
    window = lengths.clamp_max(128) if dual else torch.zeros_like(lengths)
    query = (
        torch.randn(
            (rows, heads, 576), generator=generator, device=device, dtype=torch.bfloat16
        )
        * 0.4
    )
    latent = (
        torch.randn(
            (tokens + 128, 512),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.25
    )
    latent[tokens:] += 0.3
    rope = (
        torch.randn(
            (tokens + 128, 64), generator=generator, device=device, dtype=torch.bfloat16
        )
        * 0.3
    )
    packed = pack_mla_kv_cache_reference(latent, rope)
    keys = unpack_mla_kv_cache_reference(packed).squeeze(1).float()
    logits = query.float() @ keys.T / 16
    mask = torch.cat(
        (
            torch.arange(tokens, device=device) < lengths[:, None],
            torch.arange(128, device=device) < window[:, None],
        ),
        dim=1,
    )
    logits.masked_fill_(~mask[:, None, :], -torch.inf)
    expected = logits.softmax(dim=-1).nan_to_num() @ keys[:, :512]
    expected_lse = torch.logsumexp(logits, dim=-1)

    main = packed[:tokens].view(-1, 64, 656)
    extra = packed[tokens:].view(1, 128, 656)
    ring = torch.arange(128, device=device, dtype=torch.int32).repeat(rows, 1)
    selected = torch.arange(2048, device=device, dtype=torch.int32).repeat(rows, 1)
    selected.masked_fill_(selected >= lengths[:, None], -1)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    local_cache = (
        main.view(-1, world, 656).transpose(0, 1).contiguous().view(world, 2, 64, 656)
    )
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-dcp",
        workload_schema="glm54-dcp-attention",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)

        def prepare(mode, q, cache):
            decode = mode == "decode"
            caps = sparse_mla.Caps(
                device=device,
                num_q_heads=q.shape[1],
                max_q_rows=rows,
                max_width=2048,
                softmax_scale=1 / 16,
                max_batch=rows,
                max_kv_rows=cache.shape[0] * 64,
                kv_dtype=torch.uint8,
                head_dim=576,
                v_head_dim=512,
                page_size=64,
                model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=656,
                has_extra_cache=dual,
                max_extra_width=128 if dual else 0,
                extra_page_size=128,
                mode=mode,
                return_lse=decode,
                lse_scale="natural" if decode else "base2",
            )
            example_lengths = lengths.clamp_max(128) if decode else lengths
            example_indices = (
                selected.masked_fill(selected >= 128, -1) if decode else selected
            )
            return PreparedSparseMLA(
                q,
                cache,
                example_indices,
                example_lengths,
                example_lengths,
                torch.empty((*q.shape[:2], 512), dtype=q.dtype, device=device),
                caps=caps,
                session=session,
                name=mode,
                workspace=arena,
                lse=torch.empty(q.shape[:2], device=device) if decode else None,
                extra_cache=extra if dual else None,
                extra_selected=ring if dual else None,
                extra_selected_lengths=window if dual else None,
            ).functional(session=session)

        local_q = query[:, : heads // world].contiguous()
        decode = prepare("decode", query, local_cache[0])
        extend = prepare("extend", local_q, main)
        session.tune()
        arena.release_preparation()
        extra_args = (
            {"extra_selected": ring, "extra_selected_lengths": window} if dual else {}
        )
        prefill = extend(local_q, selected, lengths, lengths, **extra_args)
        torch.testing.assert_close(
            prefill.float(), expected[:, : heads // world], atol=0.02, rtol=0.02
        )
        partials, lses = [], []
        for rank in range(world):
            shards = Glm54ContextShards.on(rank, world, device)
            physical, count = shards.filter_local_selected_indices(
                selected, lengths, table, requests
            )
            if dual:
                extra_args["extra_selected_lengths"] = shards.swa_lengths(
                    positions, window
                )
            out, lse = decode(
                query,
                physical,
                shards.local_tokens(lengths),
                count,
                cache=local_cache[rank],
                **extra_args,
            )
            partials.append(out)
            lses.append(lse)
        values, logs = torch.stack(partials), torch.stack(lses)
        combined = torch.cat(
            [
                lse_reduce_scatter_reference(values, logs, r, is_lse_base_on_e=True)
                for r in range(world)
            ],
            dim=1,
        )
        torch.testing.assert_close(
            logs.logsumexp(dim=0), expected_lse, atol=0.03, rtol=0.002
        )
        torch.testing.assert_close(combined.float(), expected, atol=0.02, rtol=0.02)
        assert not combined[-1].count_nonzero()
