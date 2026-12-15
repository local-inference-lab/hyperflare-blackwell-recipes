# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recorded Qwen GDN verification and commit against b12x's per-token checkpointing decode."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")

KEY_HEADS, VALUE_HEADS = 16, 48


def _reference(tensors, columns):
    """b12x decode: per-token checkpoints in columns, gated output norm applied in place."""
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import gdn_decode

    device = tensors["mixed_qkv"].device
    caps = gdn_decode.Caps(device=device, max_tokens=tensors["mixed_qkv"].shape[0],
                           max_seqs=tensors["query_start_loc"].numel() - 1,
                           max_state_slots=tensors["recurrent_state"].shape[0], key_heads=KEY_HEADS,
                           value_heads=VALUE_HEADS, state_index_columns=columns, state_dtype=torch.float32,
                           gate_activation="sigmoid", null_state_index=0)
    plan = gdn_decode.plan(caps, invocation=gdn_decode.invocation_from_tensors(caps, **tensors))

    original_state, original_output = tensors["recurrent_state"].clone(), tensors["output"].clone()

    def restore():
        # Preparation primes the call; the comparison starts from the original state.
        tensors["recurrent_state"].copy_(original_state)
        tensors["output"].copy_(original_output)

    def prepare(state):
        if "scratch" not in tensors:
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        bound = state.bind(**tensors)
        return PreparedCall(run=lambda: state.run(bound), restore=restore)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        session.prepare((plan.request(name="gdn", prepare_call=prepare),))
    restore()
    gdn_decode.run(gdn_decode.bind(plan, **tensors), eps=1e-6)


def _backing(initial, prefix=4096, padding=8192):
    # Recurrent state as a pool would hold it: one region of a wider byte row per slot.
    slots = initial.shape[0]
    region = initial[0].numel() * 4
    backing = torch.zeros((slots, region + padding), dtype=torch.uint8, device=initial.device)
    state = backing[:, prefix:prefix + region].view(torch.float32).view_as(initial)
    state.copy_(initial)
    return backing, state


def _case(lengths, packed_inputs=False):
    """Random packed verification inputs and b12x's checkpointed decode of them."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    generator = torch.Generator(device="cuda").manual_seed(sum(lengths))
    rows, tokens, columns = len(lengths), sum(lengths), 8
    slots = 1 + rows * columns
    mixed = (torch.randn((tokens, 2 * KEY_HEADS * 128 + VALUE_HEADS * 128), generator=generator,
                         device="cuda") * 0.5).bfloat16()
    if packed_inputs:
        projected = torch.randn((tokens, 16480), generator=generator, device="cuda").bfloat16()
        ba = projected[:, 16384:]
        z = projected[:, 10240:16384].view(tokens, VALUE_HEADS, 128)
    else:
        ba = torch.randn((tokens, 2 * VALUE_HEADS), generator=generator, device="cuda").bfloat16()
        z = torch.randn((tokens, VALUE_HEADS, 128), generator=generator, device="cuda").bfloat16()
    a, b = ba[:, VALUE_HEADS:], ba[:, :VALUE_HEADS]
    a_log = torch.rand(VALUE_HEADS, generator=generator, device="cuda") * 0.5
    dt_bias = torch.randn(VALUE_HEADS, generator=generator, device="cuda") * 0.1
    weight = (1 + 0.2 * torch.randn(128, generator=generator, device="cuda")).bfloat16()
    initial = torch.randn((slots, VALUE_HEADS, 128, 128), generator=generator, device="cuda") * 0.05
    initial[0].zero_()
    metadata = DeltaMetadata.allocate(rows, torch.device("cuda"), verification_columns=columns)
    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    metadata.query_start_loc.copy_(starts)
    model_slots = torch.tensor([1 + row * columns if lengths[row] else 0 for row in range(rows)], device="cuda")
    metadata.state_indices.copy_(torch.where(model_slots[:, None] > 0,
        model_slots[:, None] + torch.arange(columns, device="cuda")[None, :], 0))
    metadata.num_seqs.fill_(rows)
    metadata.num_tokens.fill_(tokens)

    expected = torch.full((tokens, VALUE_HEADS, 128), float("nan"), device="cuda").bfloat16()
    reference_state = initial.clone()
    _reference(dict(mixed_qkv=mixed, a=a, b=b, A_log=a_log, dt_bias=dt_bias, recurrent_state=reference_state,
                    z=z, norm_weight=weight, query_start_loc=metadata.query_start_loc,
                    num_accepted_tokens=metadata.accepted_tokens, state_indices=metadata.state_indices,
                    num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens, output=expected), columns)
    return dict(mixed=mixed, a=a, b=b, z=z, a_log=a_log, dt_bias=dt_bias, weight=weight, initial=initial,
                metadata=metadata, model_slots=model_slots, expected=expected, reference_state=reference_state,
                tokens=tokens, slots=slots)


def _recurrence(case, state, records):
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_recovery import PreparedRecoveredRecurrence

    tokens = case["tokens"]
    recurrence = torch.full((tokens, VALUE_HEADS * 128), float("nan"), device="cuda").bfloat16()
    gated = torch.full_like(recurrence, float("nan"))
    PreparedRecoveredRecurrence(mixed_qkv=case["mixed"], a=case["a"], b=case["b"], A_log=case["a_log"],
                                dt_bias=case["dt_bias"], state=state, metadata=case["metadata"], output=recurrence,
                                records=records, key_heads=KEY_HEADS, value_heads=VALUE_HEADS)()
    PreparedGatedRMSNorm(recurrence.view(tokens, VALUE_HEADS, 128), case["z"], case["weight"],
                         gated.view(tokens, VALUE_HEADS, 128), case["metadata"].num_tokens, eps=1e-6,
                         round_normalized=True)()
    return gated.view_as(case["expected"])


@pytest.mark.parametrize(("lengths", "accepted"), [
    ((4,), (3,)), ((6, 6, 0, 6), (1, 6, 0, 2)), ((5, 2), (5, 1)),
    *[((8,), (accepted,)) for accepted in range(1, 9)],
])
@pytest.mark.parametrize(("prefix", "padding", "alignment"), [(4096, 8192, 4), (4100, 8192, 1), (4096, 8196, 1)])
@pytest.mark.parametrize("packed_inputs", [False, True])
def test_recorded_verification_and_commit_match_checkpointing_decode(lengths, accepted, prefix, padding, alignment, packed_inputs):
    from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit

    case = _case(lengths, packed_inputs)
    initial, metadata, model_slots = case["initial"], case["metadata"], case["model_slots"]
    expected, reference_state, slots = case["expected"], case["reference_state"], case["slots"]
    backing, state = _backing(initial, prefix, padding)
    stacked = GDNLayerRecords.allocate((3,), slots, torch.device("cuda"), key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    gated = _recurrence(case, state, stacked[3])
    # Verification leaves committed state untouched.
    assert torch.equal(state, initial)
    counts = torch.tensor(accepted, dtype=torch.int32, device="cuda")
    commit = PreparedGDNCommit(backing, {3: state}, stacked, metadata, counts, key_heads=KEY_HEADS,
                               value_heads=VALUE_HEADS)
    assert commit.options["STATE_ALIGNMENT"] == alignment
    commit()

    torch.testing.assert_close(gated, expected, rtol=2**-6, atol=2e-2)
    assert (gated == expected).float().mean() > 0.99
    for row, (length, count) in enumerate(zip(lengths, accepted)):
        slot = int(model_slots[row])
        if not length:
            continue
        committed = reference_state[slot + count - 1]
        torch.testing.assert_close(state[slot], committed, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("lengths", [(1,), (1, 0, 1, 1)])
def test_single_token_rounds_advance_committed_state_in_place(lengths):
    """Without drafts the token is accepted when emitted, so verification commits it directly."""
    case = _case(lengths)
    initial, model_slots, reference_state = case["initial"], case["model_slots"], case["reference_state"]
    _, state = _backing(initial)
    gated = _recurrence(case, state, None)

    torch.testing.assert_close(gated, case["expected"], rtol=2**-6, atol=2e-2)
    assert (gated == case["expected"]).float().mean() > 0.99
    live = {int(slot) for slot in model_slots if slot}
    for slot in range(state.shape[0]):
        if slot in live:
            torch.testing.assert_close(state[slot], reference_state[slot], rtol=1e-5, atol=1e-6)
        else:
            assert torch.equal(state[slot], initial[slot])


def test_recorded_token_commits_the_exact_in_place_state():
    """Isolate state replay from differences in multi-token input preparation."""
    from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    case = _case((1,), packed_inputs=True)
    device = case["initial"].device
    metadata = DeltaMetadata.allocate(1, device, verification_columns=1)
    metadata.query_start_loc[1] = 1
    metadata.state_indices[0, 0] = 1
    metadata.num_seqs.fill_(1)
    metadata.num_tokens.fill_(1)
    case["metadata"] = metadata
    initial = case["initial"][:2]
    _, direct = _backing(initial)
    backing, replayed = _backing(initial)
    records = GDNLayerRecords.allocate((3,), 1, device, key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    counts = torch.ones(1, dtype=torch.int32, device=device)
    commit = PreparedGDNCommit(backing, {3: replayed}, records, metadata, counts,
                               key_heads=KEY_HEADS, value_heads=VALUE_HEADS)

    expected = _recurrence(case, direct, None)
    actual = _recurrence(case, replayed, records[3])
    assert torch.equal(replayed, initial)
    assert not torch.equal(direct, initial)
    assert torch.equal(actual, expected)
    commit()
    torch.testing.assert_close(replayed, direct, rtol=0, atol=0)


def test_compilation_sees_every_recovery_store():
    """Forward compilation keeps a user kernel only for the operands its stores reach."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    from hyperflare_recipes.components import gdn_recovery

    def mutated(kernel, names, options, dtypes=None):
        constants = {name: value for name, value in options.items()}
        dtypes = dtypes or {}
        kwargs = {name: torch.empty(1, dtype=dtypes.get(name, torch.float32), device="cuda") for name in names}
        return set(get_mutated_tensors(kernel_side_table.add_kernel(kernel),
                                       kernel_side_table.add_constant_args(constants), kwargs, {}))

    geometry = {"KEY_HEADS": KEY_HEADS, "VALUE_HEADS": VALUE_HEADS, "WINDOW": 8, "RECORD_WIDTH": 8, "ROWS": 16}
    for evict_state in (False, True):
        for in_place, precomputed, stores in ((False, False, {"Output", "Delta", "Keys", "Decay"}),
                                             (False, True, {"Output", "Delta"}),
                                             (True, False, {"Output", "State"})):
            verify = mutated(gdn_recovery._verify, ("Mixed", "A", "B", "ALog", "DtBias", "State", "Starts", "Slots",
                "NumSeqs", "Output", "Delta", "Keys", "Decay", "Queries", "Beta"), {**geometry, "SCALE": 0.1, "mixed_stride": 1,
                "a_stride": 1, "b_stride": 1, "state_stride": 1, "slot_stride": 1, "IN_PLACE": in_place,
                "PRECOMPUTED": precomputed, "EVICT_STATE": evict_state and not in_place})
            assert verify == stores
    prepare = mutated(gdn_recovery._prepare_inputs,
        ("Mixed", "A", "B", "ALog", "DtBias", "Starts", "Slots", "NumSeqs", "Queries", "Keys", "Decay", "Beta"),
        {"KEY_HEADS": KEY_HEADS, "VALUE_HEADS": VALUE_HEADS, "WINDOW": 8, "RECORD_WIDTH": 8,
         "GROUP": 4, "SCALE": 0.1, "mixed_stride": 1, "a_stride": 1, "b_stride": 1, "slot_stride": 1})
    assert prepare == {"Queries", "Keys", "Decay", "Beta"}
    commit_dtypes = {"LayerOffsets": torch.int64, "Slots": torch.int64, "Counts": torch.int32, "NumSeqs": torch.int32}
    for num_layers in (0, 2):
        commit = mutated(gdn_recovery._commit, ("State", "LayerOffsets", "Delta", "KeyRecords", "Decay", "Slots",
            "Counts", "NumSeqs"), {**geometry, "ROWS_CAPACITY": 3, "state_stride": 1, "slot_stride": 1,
            "lh_start": 0, "STATE_ALIGNMENT": 1, "NUM_LAYERS": num_layers}, dtypes=commit_dtypes)
        assert commit == {"State"}


@pytest.mark.parametrize("width", [13, 16])
def test_wide_recovery_all_prefixes_with_poisoned_record_tail(width):
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit, PreparedRecoveredRecurrence
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    base = _case((8,))
    mixed, a, b, z = (torch.cat((base[name], base[name]), dim=0)[:width].contiguous()
                       for name in ("mixed", "a", "b", "z"))
    second_state = base["reference_state"].clone()
    second_state[1].copy_(base["reference_state"][8])
    tail = width - 8
    tail_metadata = DeltaMetadata.allocate(1, torch.device("cuda"), verification_columns=8)
    tail_metadata.query_start_loc.copy_(torch.tensor([0, tail], dtype=torch.int32, device="cuda"))
    tail_metadata.state_indices[0].copy_(torch.arange(1, 9, device="cuda"))
    tail_metadata.num_seqs.fill_(1)
    tail_metadata.num_tokens.fill_(tail)
    tail_output = torch.empty((tail, VALUE_HEADS, 128), dtype=torch.bfloat16, device="cuda")
    _reference(dict(mixed_qkv=mixed[8:], a=a[8:], b=b[8:], A_log=base["a_log"],
        dt_bias=base["dt_bias"], recurrent_state=second_state, z=z[8:], norm_weight=base["weight"],
        query_start_loc=tail_metadata.query_start_loc, num_accepted_tokens=tail_metadata.accepted_tokens,
        state_indices=tail_metadata.state_indices, num_seqs=tail_metadata.num_seqs,
        num_tokens=tail_metadata.num_tokens, output=tail_output), 8)
    expected = torch.cat((base["expected"], tail_output))
    expected_states = torch.cat((base["reference_state"][1:9], second_state[1:tail + 1]))
    metadata = DeltaMetadata.allocate(1, torch.device("cuda"), verification_columns=width)
    metadata.query_start_loc.copy_(torch.tensor([0, width], dtype=torch.int32, device="cuda"))
    metadata.state_indices[:, 0].fill_(1)
    metadata.num_seqs.fill_(1)
    metadata.num_tokens.fill_(width)
    backing, state = _backing(base["initial"])
    records = GDNLayerRecords.allocate((3,), 1, torch.device("cuda"),
                                       key_heads=KEY_HEADS, value_heads=VALUE_HEADS, width=16)
    recurrence = torch.empty((width, VALUE_HEADS * 128), dtype=torch.bfloat16, device="cuda")
    gated = torch.empty_like(recurrence)
    verify = PreparedRecoveredRecurrence(mixed_qkv=mixed, a=a, b=b, A_log=base["a_log"],
        dt_bias=base["dt_bias"], state=state, metadata=metadata, output=recurrence,
        records=records[3], key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    norm = PreparedGatedRMSNorm(recurrence.view(width, VALUE_HEADS, 128), z, base["weight"],
        gated.view(width, VALUE_HEADS, 128), metadata.num_tokens, eps=1e-6, round_normalized=True)
    counts = torch.ones(1, dtype=torch.int32, device="cuda")
    commit = PreparedGDNCommit(backing, {3: state}, records, metadata, counts,
                               key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
    verify(); norm(); commit()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verify(); norm(); commit()
    for accepted in range(width + 1):
        state.copy_(base["initial"])
        counts.fill_(accepted)
        for tensor in (records.delta, records.keys, records.decay, gated):
            tensor.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        torch.testing.assert_close(gated.view_as(expected), expected, rtol=2**-6, atol=2e-2)
        reference = base["initial"][1] if accepted == 0 else expected_states[accepted - 1]
        torch.testing.assert_close(state[1], reference, rtol=1e-5, atol=1e-6)
        if width < 16:
            assert torch.isnan(records.delta[..., width:, :]).all()
            assert torch.isnan(records.keys[..., width:, :]).all()
            assert torch.isnan(records.decay[..., width:]).all()
    graph.reset()


def test_reused_graph_width_transitions_preserve_recurrent_history():
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit, PreparedRecoveredRecurrence
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    base = _case((8,), packed_inputs=True)
    device = torch.device("cuda")
    backing, state = _backing(base["initial"])
    mixed = torch.empty((16, 10240), device=device, dtype=torch.bfloat16)
    projected = torch.empty((16, 16480), device=device, dtype=torch.bfloat16)
    a, b = projected[:, 16432:], projected[:, 16384:16432]
    z = projected[:, 10240:16384].view(16, VALUE_HEADS, 128)
    output = torch.empty((16, VALUE_HEADS, 128), device=device, dtype=torch.bfloat16)
    records = GDNLayerRecords.allocate((3,), 1, device, key_heads=KEY_HEADS, value_heads=VALUE_HEADS, width=16)
    counts = torch.ones(1, device=device, dtype=torch.int32)
    variants = {}
    mixed.normal_(std=0.5)
    projected.normal_()
    for width in (1, 8, 16):
        metadata = DeltaMetadata.allocate(1, device, verification_columns=width)
        metadata.query_start_loc[1].fill_(width)
        metadata.state_indices[:, 0].fill_(1)
        metadata.num_seqs.fill_(1)
        metadata.num_tokens.fill_(width)
        recurrence = torch.empty((16, VALUE_HEADS * 128), device=device, dtype=torch.bfloat16)
        verify = PreparedRecoveredRecurrence(mixed_qkv=mixed, a=a, b=b, A_log=base["a_log"],
            dt_bias=base["dt_bias"], state=state, metadata=metadata, output=recurrence,
            records=None if width == 1 else records[3], key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
        norm = PreparedGatedRMSNorm(recurrence.view_as(output), z, base["weight"], output,
                                   metadata.num_tokens, eps=1e-6, round_normalized=True)
        commit = None if width == 1 else PreparedGDNCommit(backing, {3: state}, records, metadata, counts,
                                                          key_heads=KEY_HEADS, value_heads=VALUE_HEADS)
        verify(); norm()
        if commit is not None:
            commit()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            verify(); norm()
            if commit is not None:
                commit()
        variants[width] = (metadata, graph, verify, norm, commit)
    state.copy_(base["initial"])
    reference_state = base["initial"].clone()
    reference_metadata = DeltaMetadata.allocate(1, device, verification_columns=8)
    reference_metadata.state_indices[0].copy_(torch.arange(1, 9, device=device))
    reference_metadata.num_seqs.fill_(1)
    for width, length, accepted in ((1, 1, 1), (16, 16, 7), (8, 3, 2), (1, 0, 0),
                                     (8, 8, 8), (16, 5, 0), (1, 1, 1), (16, 16, 16)):
        mixed.normal_(std=0.5)
        projected.normal_()
        before = state.clone()
        reference_state[1].copy_(state[1])
        expected_chunks, checkpoints = [], []
        for start in range(0, length, 8):
            count = min(8, length - start)
            reference_metadata.query_start_loc[1].fill_(count)
            reference_metadata.num_tokens.fill_(count)
            expected = torch.empty((count, VALUE_HEADS, 128), device=device, dtype=torch.bfloat16)
            _reference(dict(mixed_qkv=mixed[start:start + count], a=a[start:start + count],
                b=b[start:start + count], A_log=base["a_log"], dt_bias=base["dt_bias"],
                recurrent_state=reference_state, z=z[start:start + count], norm_weight=base["weight"],
                query_start_loc=reference_metadata.query_start_loc,
                num_accepted_tokens=reference_metadata.accepted_tokens,
                state_indices=reference_metadata.state_indices, num_seqs=reference_metadata.num_seqs,
                num_tokens=reference_metadata.num_tokens, output=expected), 8)
            expected_chunks.append(expected)
            checkpoints.extend(reference_state[1:count + 1].clone().unbind())
            reference_state[1].copy_(reference_state[count])
        metadata, graph, _, norm, _ = variants[width]
        recurrence = norm.args[0]
        metadata.query_start_loc[1].fill_(length)
        metadata.num_seqs.fill_(int(length > 0))
        metadata.num_tokens.fill_(length)
        counts.fill_(accepted)
        for tensor in (recurrence, output, records.delta, records.keys, records.decay):
            tensor.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(state[0], before[0])
        assert torch.equal(state[2:], before[2:])
        expected_state = checkpoints[accepted - 1] if accepted else before[1]
        torch.testing.assert_close(state[1], expected_state, rtol=1e-5, atol=1e-6)
        if length:
            expected = torch.cat(expected_chunks)
            torch.testing.assert_close(output[:length], expected, rtol=2**-6, atol=2e-2)
            assert (output[:length] == expected).float().mean() > 0.99
        assert torch.isnan(recurrence[length:]).all()
        assert torch.equal(output[length:], torch.zeros_like(output[length:]))
        if width > 1:
            assert torch.isnan(records.delta[..., length:, :]).all()
            assert torch.isnan(records.keys[..., length:, :]).all()
            assert torch.isnan(records.decay[..., length:]).all()
    for _, graph, *_ in variants.values():
        graph.reset()


@pytest.mark.parametrize(
    ("vh", "width", "batch"),
    [
        (32, 12, 1),
        (32, 12, 4),
        (48, 13, 1),
        (48, 13, 2),
        (48, 13, 4),
        (48, 16, 4),
    ],
)
def test_multi_sequence_compiled_verify_l2_streaming_matches_default_cache_reference(vh, width, batch):
    """L2-driven EVICT_STATE and evict_last precomputed loads keep 0 spills and match EVICT_STATE=False bit-for-bit."""
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.triton import launch_triton, warmup_triton
    from hyperflare_recipes.components.gated_delta import GDNState
    from hyperflare_recipes.components.gdn_recovery import (
        GDNLayerRecords,
        PreparedRecoveredRecurrence,
        _CONFIG,
        _verify,
    )
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    dev = torch.device("cuda")
    kh = 16
    tokens = batch * width
    conv_dim = (2 * kh + vh) * 128
    spec_tokens = width - 1
    st = GDNState(
        convolution=torch.zeros((batch + 2, conv_dim, 3 + spec_tokens), dtype=torch.bfloat16, device=dev),
        recurrent=torch.zeros((batch + 2, vh, 128, 128), dtype=torch.float32, device=dev),
    )
    gen = torch.Generator(device=dev).manual_seed(900 + vh * 17 + width * 5 + batch)
    st.recurrent.copy_(torch.randn(st.recurrent.shape, generator=gen, device=dev) * 0.05)
    init_conv = (torch.randn(st.convolution.shape, generator=gen, device=dev, dtype=torch.bfloat16) * 0.05).clone()
    st.convolution.copy_(init_conv)
    initial_recurrent = st.recurrent.clone()

    recs = GDNLayerRecords.allocate({0: st}, batch, dev, key_heads=kh, value_heads=vh, width=width)
    meta = DeltaMetadata.allocate(batch, dev, verification_columns=width)
    meta.query_start_loc.copy_(torch.arange(0, (batch + 1) * width, width, dtype=torch.int32, device=dev))
    meta.state_indices[:, 0].copy_(torch.arange(1, batch + 1, dtype=torch.int64, device=dev))
    meta.convolution_slots.copy_(torch.arange(1, batch + 1, dtype=torch.int64, device=dev))
    meta.accepted_tokens.fill_(3)
    meta.num_seqs.fill_(batch)
    meta.num_tokens.fill_(tokens)

    p_qkv = (torch.randn((tokens, conv_dim), generator=gen, device=dev) * 0.1).bfloat16()
    c_qkv = torch.empty_like(p_qkv)
    a = (torch.randn((tokens, vh), generator=gen, device=dev) * 0.1).bfloat16()
    b = (torch.randn((tokens, vh), generator=gen, device=dev) * 0.1).bfloat16()
    a_log = (torch.randn((vh,), generator=gen, device=dev) * 0.25).bfloat16()
    dt_bias = (torch.randn((vh,), generator=gen, device=dev) * 0.25).bfloat16()
    conv_w = (torch.randn((conv_dim, 4), generator=gen, device=dev) * 0.02).bfloat16().contiguous()
    out_eager = torch.empty((tokens, vh * 128), dtype=torch.bfloat16, device=dev)

    op = PreparedRecoveredRecurrence(
        mixed_qkv=c_qkv, a=a, b=b, A_log=a_log, dt_bias=dt_bias,
        state=st.recurrent, metadata=meta, output=out_eager, records=recs[0],
        key_heads=kh, value_heads=vh,
        convolution={
            "x": p_qkv, "conv_weight": conv_w, "conv_state": st.convolution, "out": c_qkv,
            "query_start_loc": meta.query_start_loc, "num_seqs": meta.num_seqs,
            "state_slot_ids": meta.convolution_slots, "state_is_fresh": meta.fresh,
            "num_accepted_tokens": meta.accepted_tokens, "num_tokens": meta.num_tokens,
        },
    )
    l2_bytes = torch.cuda.get_device_properties(dev).L2_cache_size
    want_evict = (batch * vh * 128 * 128 * 4) * 8 >= l2_bytes
    assert op.options["ROWS"] == 8
    assert op.options["EVICT_STATE"] is want_evict
    op.compiled._init_handles()
    assert op.compiled.n_spills == 0
    assert op.compiled.metadata.num_warps == 1
    assert op.compiled.metadata.num_stages == 2

    # Compute baseline ROWS=8, num_warps=1, EVICT_STATE=False reference on identical prepared inputs.
    ref_out = torch.full_like(out_eager, float("nan"))
    recs_ref = GDNLayerRecords.allocate({0: st}, batch, dev, key_heads=kh, value_heads=vh, width=width)
    recs_ref.delta.fill_(float("nan"))
    # Run op() once first so prepare_convolved_inputs populates c_qkv, queries, keys, decay, beta.
    op()
    eager_out = out_eager.clone()
    eager_delta = recs.delta.clone()
    assert torch.equal(st.recurrent, initial_recurrent)

    ref_args = (
        *op.args[:9],
        ref_out,
        recs_ref[0].delta,
        recs[0].keys,
        recs[0].decay,
        op.args[13],
        op.args[14],
        *op.args[15:],
    )
    ref_opts = {**op.options, "ROWS": 8, "EVICT_STATE": False}
    ref_grid = (128 // 8, batch * vh, 1)
    ref_compiled = warmup_triton(
        _verify.fn, ref_args, ref_grid, num_warps=_CONFIG.num_warps, num_stages=_CONFIG.num_stages, **ref_opts
    )
    launch_triton(_verify, ref_compiled, ref_args, ref_grid, **ref_opts)
    torch.cuda.synchronize(dev)
    assert torch.equal(eager_out, ref_out)
    assert torch.equal(eager_delta, recs_ref.delta)

    # Functional + compile_forward + CUDAGraph replay matches baseline ROWS=8 bit-for-bit with poisoned buffers.
    st.convolution.copy_(init_conv)
    op_fn = op.functional()
    graph_out = torch.empty_like(out_eager)
    recs_g = GDNLayerRecords.allocate({0: st}, batch, dev, key_heads=kh, value_heads=vh, width=width)
    c_qkv_g = torch.empty_like(p_qkv)

    def step():
        graph_out.copy_(op_fn(c_qkv_g, a, b, projected=p_qkv, records=recs_g[0]))

    compiled = compile_forward(step)
    compiled()
    st.convolution.copy_(init_conv)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    st.convolution.copy_(init_conv)
    graph_out.fill_(float("nan"))
    recs_g.delta.fill_(float("nan"))
    alloc_before = torch.cuda.memory_allocated(dev)
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.cuda.memory_allocated(dev) == alloc_before
    assert torch.equal(graph_out, ref_out)
    assert torch.equal(recs_g.delta, recs_ref.delta)
    graph.reset()
