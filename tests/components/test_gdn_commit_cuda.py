# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA correctness, compilation, and graph-capture tests for PreparedGDNCommit."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.components import gdn_recovery
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)

KEY_HEADS = 8
VALUE_HEADS = 24


def _reference_commit(
    states: dict[int, torch.Tensor],
    records: GDNLayerRecords,
    slots: torch.Tensor,
    counts: torch.Tensor,
    num_seqs: int,
    window: int,
) -> dict[int, torch.Tensor]:
    """Sequential FP32 delta-rule recurrence reference over accepted verification positions."""
    expected = {layer: tensor.clone() for layer, tensor in states.items()}
    group = VALUE_HEADS // KEY_HEADS
    for layer_index, layer in enumerate(records.layers):
        state = expected[layer]
        delta_layer, keys_layer, decay_layer = records.delta[layer_index], records.keys[layer_index], records.decay[layer_index]
        for req in range(min(num_seqs, counts.numel())):
            slot, limit = int(slots[req].item()), min(int(counts[req].item()), window)
            if slot == 0 or limit <= 0:
                continue
            cur = state[slot]
            for pos in range(limit):
                cur = cur * decay_layer[req, :, pos][:, None, None]
                key = keys_layer[req, :, pos, :].repeat_interleave(group, dim=0)
                cur = torch.addcmul(cur, delta_layer[req, :, pos, :, None], key[:, None, :])
            state[slot] = cur
    return expected


def _allocate_backing(num_slots: int, layers: tuple[int, ...], device: torch.device, *, seed: int = 123):
    layer_bytes = VALUE_HEADS * 128 * 128 * 4
    layer_stride = layer_bytes + 102400
    backing = torch.zeros((num_slots, len(layers) * layer_stride + 65536), dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    states = {}
    for idx, layer in enumerate(layers):
        off = idx * layer_stride
        view = backing[:, off : off + layer_bytes].view(torch.float32).view(num_slots, VALUE_HEADS, 128, 128)
        view[1:].normal_(std=0.05, generator=gen)
        states[layer] = view
    return backing, states


def _make_records(layers: tuple[int, ...], rows: int, width: int, device: torch.device, *, seed: int = 456):
    records = GDNLayerRecords.allocate(layers, rows, device, key_heads=KEY_HEADS, value_heads=VALUE_HEADS, width=width)
    gen = torch.Generator(device=device).manual_seed(seed)
    records.delta.normal_(std=0.05, generator=gen)
    records.keys.normal_(std=0.1, generator=gen)
    records.decay.uniform_(0.85, 0.999, generator=gen)
    return records


def _make_metadata(batch: int, width: int, slots: list[int], live: int, device: torch.device):
    state_indices = torch.zeros((batch, width), dtype=torch.int32, device=device)
    state_indices[:, 0] = torch.tensor(slots, dtype=torch.int32, device=device)
    return SimpleNamespace(
        query_start_loc=torch.arange(0, (batch + 1) * width, width, dtype=torch.int32, device=device),
        state_indices=state_indices,
        num_seqs=torch.tensor([live], dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize("batch,num_layers", [(1, 2), (4, 2), (4, 24), (32, 36)])
def test_commit_matches_fp32_reference_across_counts_null_slots_and_inactive_rows(batch, num_layers):
    """Both single-launch and wave-chunked commit match sequential FP32 recurrence with zero spills."""
    device, layers, width, num_slots = torch.device("cuda"), tuple(range(num_layers)), 8, batch + 2
    backing, states = _allocate_backing(num_slots, layers, device, seed=100 + batch + num_layers)
    records = _make_records(layers, batch, width, device, seed=200 + batch + num_layers)

    pattern = (0, 1, 2, 3, 7, 8, 9, 4, 5, 6)
    counts_list = [pattern[i % len(pattern)] for i in range(batch)]
    slots_list = [1] if batch == 1 else [0 if i == batch // 2 else i + 1 for i in range(batch)]
    live = 1 if batch == 1 else max(1, batch - max(1, batch // 4))
    # Poison inactive rows and null slots with NaN to verify uninitialized/stale records are never read.
    for req in range(batch):
        if req >= live or slots_list[req] == 0:
            records.delta[:, req].fill_(float("nan"))
            records.keys[:, req].fill_(float("nan"))
            records.decay[:, req].fill_(float("nan"))

    metadata = _make_metadata(batch, width, slots_list, live, device)
    counts = torch.tensor(counts_list, dtype=torch.int32, device=device)
    expected = _reference_commit(states, records, metadata.state_indices[:, 0], counts, live, width)
    initial_states = {layer: tensor.clone() for layer, tensor in states.items()}

    commit = PreparedGDNCommit(backing, states, records, metadata, counts, key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    commit.compiled._init_handles()
    assert commit.compiled.n_spills == 0

    state_bytes = batch * num_layers * VALUE_HEADS * 128 * 128 * 4
    l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
    expect_waves = state_bytes > l2_bytes and torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1))
    assert (commit.launches is not None and len(commit.launches) > 1) if expect_waves else (commit.launches is None)

    commit()
    torch.cuda.synchronize()
    for layer in layers:
        torch.testing.assert_close(states[layer], expected[layer], rtol=0, atol=0)
        assert torch.equal(states[layer][0], torch.zeros_like(states[layer][0]))
        assert torch.equal(states[layer][num_slots - 1], initial_states[layer][num_slots - 1])
        for req in range(live, batch):
            if slots_list[req] != 0:
                assert torch.equal(states[layer][slots_list[req]], initial_states[layer][slots_list[req]])


@pytest.mark.parametrize("count", list(range(10)))
def test_commit_exact_counts_single_request_with_poisoned_tail(count):
    """Peel-0 and 2-step unrolled loop respect exact count bounds and never read past limit."""
    device, layers, width = torch.device("cuda"), (0, 1, 2), 8
    backing, states = _allocate_backing(3, layers, device, seed=300 + count)
    records = _make_records(layers, 1, width, device, seed=400 + count)
    limit = min(count, width)
    if limit < width:
        records.delta[..., limit:, :].fill_(float("nan"))
        records.keys[..., limit:, :].fill_(float("nan"))
        records.decay[..., limit:].fill_(float("nan"))
    metadata = _make_metadata(1, width, [1], 1, device)
    counts = torch.tensor([count], dtype=torch.int32, device=device)
    expected = _reference_commit(states, records, metadata.state_indices[:, 0], counts, 1, width)
    PreparedGDNCommit(backing, states, records, metadata, counts, key_heads=KEY_HEADS, value_heads=VALUE_HEADS)()
    torch.cuda.synchronize()
    for layer in layers:
        torch.testing.assert_close(states[layer], expected[layer], rtol=0, atol=0)
        assert not torch.isnan(states[layer]).any()


@pytest.mark.parametrize("batch,num_layers", [(1, 2), (4, 24)])
def test_functional_dynamic_metadata_compiled_and_graph_captured(batch, num_layers):
    """PreparedGDNCommit.functional(dynamic_metadata=True) works under compile_forward, fullgraph, and CUDA graphs."""
    import ignition.runtime_patches
    from ignition.preparation.compilation import compile_forward

    ignition.runtime_patches.apply()
    device, layers, width = torch.device("cuda"), tuple(range(num_layers)), 8
    backing, states = _allocate_backing(batch + 2, layers, device, seed=500 + batch + num_layers)
    init_backing = backing.clone()

    decl_records = _make_records(layers, batch, width, device, seed=501)
    decl_metadata = _make_metadata(batch, width, list(range(1, batch + 1)), batch, device)
    decl_counts = torch.ones(batch, dtype=torch.int32, device=device)
    commit = PreparedGDNCommit(
        backing, states, decl_records, decl_metadata, decl_counts, key_heads=KEY_HEADS, value_heads=VALUE_HEADS,
    )
    refs = [
        weakref.ref(t)
        for t in (decl_records.delta, decl_records.keys, decl_records.decay,
                  decl_metadata.state_indices, decl_metadata.num_seqs, decl_counts)
    ]
    assert commit.functional(dynamic_metadata=True) is commit
    del decl_records, decl_metadata, decl_counts
    gc.collect()
    assert all(ref() is None for ref in refs)

    runtime_records = _make_records(layers, batch, width, device, seed=600)
    runtime_metadata = _make_metadata(batch, width, list(range(1, batch + 1)), batch, device)
    runtime_counts = torch.tensor([(i % 8) + 1 for i in range(batch)], dtype=torch.int32, device=device)

    for compiler in (
        lambda: compile_forward(lambda: commit(runtime_counts, records=runtime_records, metadata=runtime_metadata)),
        lambda: torch.compile(
            lambda: commit(
                runtime_counts,
                records=GDNLayerRecords(layers, runtime_records.delta, runtime_records.keys, runtime_records.decay),
                metadata=runtime_metadata,
            ),
            fullgraph=True,
        ),
    ):
        compiled = compiler()
        compiled()
        torch.cuda.synchronize()
        backing.copy_(init_backing)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        alloc_before = torch.cuda.memory_allocated()
        with torch.cuda.graph(graph):
            compiled()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc_before

        scenarios = (
            ([0] * batch, list(range(1, batch + 1)), batch),
            ([(i * 3) % 9 for i in range(batch)], [0 if i == 0 else i + 1 for i in range(batch)], max(1, batch - 1)),
            ([8] * batch, list(range(1, batch + 1)), batch),
        )
        for cnt_vals, slot_vals, live_n in scenarios:
            backing.copy_(init_backing)
            runtime_counts.copy_(torch.tensor(cnt_vals, dtype=torch.int32, device=device))
            runtime_metadata.state_indices[:, 0].copy_(torch.tensor(slot_vals, dtype=torch.int32, device=device))
            runtime_metadata.num_seqs.fill_(live_n)
            expected = _reference_commit(states, runtime_records, runtime_metadata.state_indices[:, 0], runtime_counts, live_n, width)
            alloc_before = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc_before
            for layer in layers:
                torch.testing.assert_close(states[layer], expected[layer], rtol=0, atol=0)
        graph.reset()


def test_commit_mutation_analysis_reports_state_only():
    """Inductor mutation analysis sees State as the sole mutated operand for single-launch and wave modes."""
    from tests.components._triton_test_support import triton_mutated_tensors

    device = torch.device("cuda")
    dtypes = {
        "State": torch.float32, "LayerOffsets": torch.int64, "Delta": torch.float32,
        "KeyRecords": torch.float32, "Decay": torch.float32, "Slots": torch.int32,
        "Counts": torch.int32, "NumSeqs": torch.int32,
    }
    kwargs = {name: torch.empty(1, dtype=dtype, device=device) for name, dtype in dtypes.items()}
    base = {
        "ROWS_CAPACITY": 4, "KEY_HEADS": KEY_HEADS, "VALUE_HEADS": VALUE_HEADS, "WINDOW": 8,
        "RECORD_WIDTH": 8, "ROWS": gdn_recovery._COMMIT_ROWS, "STATE_ALIGNMENT": 4,
        "state_stride": 1, "slot_stride": 1, "lh_start": 0,
    }
    for num_layers in (0, 36):
        mutated = triton_mutated_tensors(
            gdn_recovery._commit, constants={**base, "NUM_LAYERS": num_layers}, tensors=kwargs,
        )
        assert mutated == {"State"}


def test_gdn_layer_records_allocate_emits_no_zero_fill_kernels():
    """GDNLayerRecords.allocate uses uninitialized storage so speculative rounds emit no memset kernels."""
    device = torch.device("cuda")
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        rec = GDNLayerRecords.allocate((0, 1, 2), 4, device, key_heads=KEY_HEADS, value_heads=VALUE_HEADS, width=8)
        torch.cuda.synchronize()
    assert rec.delta.shape == (3, 4, VALUE_HEADS, 8, 128)
    assert rec.keys.shape == (3, 4, KEY_HEADS, 8, 128)
    assert rec.decay.shape == (3, 4, VALUE_HEADS, 8)
    assert not [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def test_commit_wave_mode_matches_fp32_reference_when_forced(monkeypatch):
    """Wave-chunked commit (NUM_LAYERS > 0) stays bit-exact with zero spills even on SM12x hosts."""
    device = torch.device("cuda")
    batch, num_layers, width = 4, 24, 8
    layers = tuple(range(num_layers))
    backing, states = _allocate_backing(batch + 2, layers, device, seed=71)
    records = _make_records(layers, batch, width, device, seed=171)
    metadata = _make_metadata(batch, width, [1, 0, 3, 4], 3, device)
    counts = torch.tensor([0, 3, 8, 5], dtype=torch.int32, device=device)
    expected = _reference_commit(states, records, metadata.state_indices[:, 0], counts, 3, width)

    real_props = torch.cuda.get_device_properties(device)

    class _SmallL2Props:
        L2_cache_size = 1

        def __getattr__(self, name):
            return getattr(real_props, name)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _SmallL2Props())
    commit = PreparedGDNCommit(backing, states, records, metadata, counts, key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    assert commit.launches is not None and len(commit.launches) > 1
    assert commit.options["NUM_LAYERS"] == num_layers

    commit()
    torch.cuda.synchronize()
    commit.compiled._init_handles()
    assert commit.compiled.n_spills == 0
    for layer in layers:
        torch.testing.assert_close(states[layer], expected[layer], rtol=0, atol=0)
