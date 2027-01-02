# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 registers packed rounds while retaining target-only DSpark continuations."""

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _packed_proposal_depth,
    _prepare_speculation_catalog,
)


@pytest.fixture
def register_catalog(monkeypatch):
    from hyperflare_recipes.components import packed_speculation, parallel_draft

    constructed = []

    class DraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width, name)) if options.get("proposal_only") else None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class Packed:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits = prefix_limits
            self.options = options
            assert source.prepared and target.prepared
            assert source.batch == target.batch
            assert confidence_output.shape[0] == 2

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", DraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", Packed)

    def register(config):
        constructed.clear()
        records, buffers, host_allocations = [], {}, []

        def host_allocate(name, shape, dtype):
            host_allocations.append((name, shape, dtype))
            value = torch.zeros(shape, dtype=dtype)
            return SimpleNamespace(device_view=value, host_view=value)

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            records.append((name, forward, GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)))

        confidence = _prepare_speculation_catalog(config, SimpleNamespace() if config.dspark else None,
            add=add, buffers=buffers,
            forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
            host_allocate=host_allocate, device="cpu")
        if confidence is not None:
            assert confidence.device_view is buffers["proposal_confidence"]
            assert confidence.host_view.shape == (2, config.request_capacity, config.draft_tokens)
        return records, buffers, None, list(constructed), host_allocations

    return register


def test_default_catalog_contains_only_packed_rounds_and_width_one_continuations(register_catalog):
    config = PreparationConfig()
    assert (config.max_active, config.prefill_chunk_size, config.draft_tokens,
            config.speculative_token_capacity) == (32, 4096, 5, 128)
    records, buffers, storage, constructed, hosts = register_catalog(config)
    capacities = defaultdict(list)
    for name, forward, signature in records:
        assert signature.speculation_enabled
        if "speculative_prefix_limits" in signature.inputs:
            capacities[signature.batch_capacity].append(signature.packed_token_capacity)
            expected_drafts = _packed_proposal_depth(
                signature.batch_capacity, signature.packed_token_capacity, 5
            )
            assert signature.token_capacity == 6 and signature.draft_tokens == expected_drafts
            assert signature.confidence_width == expected_drafts
            assert forward.source.batch == signature.batch_capacity
            assert forward.source.width == expected_drafts + 1
            assert forward.target.width == expected_drafts + 1
            assert "query_lengths" not in signature.inputs
            assert "speculative_prefix_limits" in signature.inputs
            assert forward.prefix_limits is buffers["speculative_prefix_limits"]
        else:
            assert signature.kind == "speculative" and signature.token_capacity == 1
            assert "query_lengths" in signature.inputs
            assert signature.packed_token_capacity == signature.batch_capacity
    assert {(batch, tokens) for batch, values in capacities.items() for tokens in values} == set(config.packed_speculative_shapes)
    assert sum(map(len, capacities.values())) == 64
    assert sorted(capacities[1]) == [2, 3, 4, 5, 6]
    expected_min = {1: 2, 2: 4, 4: 6, 6: 12, 8: 12, 16: 24, 32: 48}
    for batch, physical in capacities.items():
        assert min(physical) == expected_min[batch]
        assert max(physical) == min(128, batch * 6)
    assert len(records) == 71
    assert len({name for name, _, _ in records}) == len(records)
    targets = [round for round in constructed if not round.options.get("generate_proposals", True)]
    assert {(round.batch, round.options["target_token_capacity"]) for round in targets} == set(config.packed_speculative_shapes)
    assert {s.batch_capacity for _, _, s in records if s.kind == "speculative"} == {1, 2, 4, 6, 8, 16, 32}
    assert all(not name.startswith(("proposal", "verification")) for name, _, _ in records)
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    expected_proposal_pairs = {
        (batch, _packed_proposal_depth(batch, packed_tokens, 5))
        for batch, packed_tokens in config.packed_speculative_shapes
    }
    assert {(round.batch, round.width - 1) for round in proposals} == expected_proposal_pairs
    assert len(proposals) == len(expected_proposal_pairs) and all(round.prepared for round in proposals)
    full_drafts = {round.batch: round.draft for round in proposals if round.width == 6}
    for round in proposals:
        if round.width < 6:
            assert round.options.get("draft_backbone") is full_drafts[round.batch]
        else:
            assert "draft_backbone" not in round.options
    assert hosts == [("proposal_confidence", (2, 32, 5), torch.float32)]
    assert storage is None


@pytest.mark.parametrize("minimum", [.45, 1.])
def test_single_request_minimum_survival_prepares_one_row_capacity_for_one_request(register_catalog, minimum):
    default = PreparationConfig()
    config = replace(default, parameters=replace(default.parameters, single_request_min_survival=minimum))
    rounds = [forward for _, forward, signature in register_catalog(config)[0]
              if "speculative_prefix_limits" in signature.inputs]
    shapes = {(forward.source.batch, forward.target.options["target_token_capacity"]) for forward in rounds}
    assert shapes == set(config.packed_speculative_shapes) and len(rounds) == len(shapes)
    assert {shape for shape in shapes if shape[0] == 1} == {(1, 6)}
    assert {shape for shape in shapes if shape[0] > 1} == {
        shape for shape in default.packed_speculative_shapes if shape[0] > 1}
    assert {(forward.source.batch == 1, forward.options["minimum_survival"]) for forward in rounds} == {
        (True, minimum), (False, 0.)}
    assert all(forward.source.width == 6 for forward in rounds if forward.source.batch == 1)


def test_single_request_minimum_survival_is_off_by_default_and_recorded_only_when_set():
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    def entries(parameters):
        context = ParameterContext(recipe=RECIPE, root=parameters, defaults=RECIPE.parameters, world_size=4)
        return {key: value for key, _, value in parameters.manifest_parameters(context)}

    key = "speculation.single_request_min_survival"
    assert RECIPE.parameters.single_request_min_survival is None
    assert key not in entries(RECIPE.parameters)
    enabled = entries(replace(RECIPE.parameters, single_request_min_survival=.45))
    assert enabled.pop(key) == .45
    assert enabled == entries(RECIPE.parameters)


@pytest.mark.parametrize("minimum", [0., -.1, 1.01, float("nan")])
def test_single_request_minimum_survival_rejects_values_outside_the_unit_interval(minimum):
    with pytest.raises(ValueError, match="minimum draft survival"):
        replace(PreparationConfig().parameters, single_request_min_survival=minimum)


def test_single_request_minimum_survival_requires_learned_drafts():
    parameters = PreparationConfig().parameters
    with pytest.raises(ValueError, match="positive learned draft depth"):
        replace(parameters, speculation=None, single_request_min_survival=.45)


def test_small_physical_budget_keeps_every_width_one_batch(register_catalog):
    from dataclasses import replace

    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, speculation=replace(base.parameters.speculation, token_capacity=6)))
    records, _, _, constructed, _ = register_catalog(config)
    packed = [(forward, s) for _, forward, s in records if "speculative_prefix_limits" in s.inputs]
    assert {(s.batch_capacity, s.packed_token_capacity) for _, s in packed} == {
        (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 4), (2, 5), (2, 6), (4, 6),
    }
    assert {s.batch_capacity for _, _, s in records if s.kind == "speculative"} == {1, 2, 4, 6, 8, 16, 32}
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    assert {round.batch for round in proposals} == {1, 2, 4}
    batch4_packed = [(forward, s) for forward, s in packed if s.batch_capacity == 4]
    assert {(s.packed_token_capacity, s.draft_tokens) for _, s in batch4_packed} == {(6, 5)}
    for forward, signature in packed:
        assert forward.source.width == forward.target.width == signature.draft_tokens + 1
        assert forward.target.options["reported_verification_width"] == signature.token_capacity
    batch4_proposals = {round.width - 1: round for round in proposals if round.batch == 4}
    assert set(batch4_proposals) == {5}
    assert "draft_backbone" not in batch4_proposals[5].options


def test_packed_catalog_skips_unused_full_depth_proposal_when_widest_below_draft_tokens(register_catalog):
    # A tight packed shape subset with max packed_tokens=6 and draft_tokens=7 (logical width 8)
    # caps effective depth at 5 and must not prepare an unused (4, 7) full-depth proposal.
    config = SimpleNamespace(
        dspark=True,
        is_dfly2=False,
        max_active=4,
        request_capacity=4,
        draft_tokens=7,
        speculative_widths=(1, 2, 3, 4, 5, 6, 7, 8),
        speculative_shapes=((4, 1),),
        packed_speculative_shapes=((4, 5), (4, 6)),
    )
    records, _, _, constructed, _ = register_catalog(config)
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    assert {(round.batch, round.width - 1) for round in proposals} == {(4, 4), (4, 5)}
    by_depth = {round.width - 1: round for round in proposals}
    assert "draft_backbone" not in by_depth[5].options
    assert by_depth[4].options.get("draft_backbone") is by_depth[5].draft
    packed = [(forward, s) for _, forward, s in records if "speculative_prefix_limits" in s.inputs]
    assert {(s.packed_token_capacity, s.draft_tokens) for _, s in packed} == {(5, 4), (6, 5)}
    for forward, signature in packed:
        assert signature.token_capacity == 8
        assert forward.source.width == forward.target.width == signature.draft_tokens + 1
        assert forward.target.options["reported_verification_width"] == 8


@pytest.mark.parametrize("adaptive", [True, False])
def test_zero_drafts_retains_dspark_context_without_proposal_storage(register_catalog, adaptive):
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters

    base = PreparationConfig()
    spec = SpeculationParameters(draft_tokens=0, max_draft_tokens=7, adaptive=adaptive, token_capacity=128)
    config = replace(base, parameters=replace(base.parameters, speculation=spec))
    assert not config.packed_verification
    assert config.draft_prefix_selection == "cpu"
    records, buffers, storage, constructed, hosts = register_catalog(config)
    assert len(records) == 7 and len(constructed) == 7
    assert all(s.kind == "speculative" and s.token_capacity == 1 for _, _, s in records)
    assert buffers == {} and storage is None and hosts == []


def test_no_mtp_omits_the_dspark_catalog(register_catalog):
    from dataclasses import replace

    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, speculation=None))
    assert config.speculative_shapes == () and config.draft_tokens == 0
    assert not config.packed_verification
    assert register_catalog(config) == ([], {}, None, [], [])


@pytest.mark.parametrize("mutator", [
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, draft_prefix_selection="cpu"))),
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, packed_verification=False, draft_prefix_selection="cpu"))),
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, adaptive=False, draft_prefix_selection="cpu"))),
    lambda c: replace(c, speculation_reference_graphs=True),
])
def test_positive_dspark_rejects_other_catalogs(mutator):
    from dataclasses import replace

    base = PreparationConfig()
    with pytest.raises(ValueError, match="requires (packed GPU|adaptive packed GPU)"):
        mutator(base)


def test_invalid_prefix_selection_is_rejected():
    from dataclasses import replace

    base = PreparationConfig()
    with pytest.raises(ValueError, match="draft prefix selection must be cpu or gpu"):
        replace(base.parameters.speculation, draft_prefix_selection="automatic")


def test_gpu_prefix_selection_requires_positive_draft_depth():
    from ignition.parameters import SpeculationParameters

    with pytest.raises(ValueError, match="GPU draft prefix selection requires"):
        SpeculationParameters(draft_tokens=0, packed_verification=True, draft_prefix_selection="gpu")
