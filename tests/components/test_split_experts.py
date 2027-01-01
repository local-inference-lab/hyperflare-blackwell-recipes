# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Selection, ordering and execution contracts for experts split between GPU and host memory."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import moe
from hyperflare_recipes.components.split_experts import (
    PreparedSplitRoutedExperts,
    SplitExperts,
    bank_order,
    load_expert_counts,
    select_resident_experts,
)


def test_selection_ranks_all_layers_together_and_breaks_ties_by_position():
    counts = torch.tensor([[9, 1, 8, 1, 7, 1], [2, 2, 2, 2, 2, 2]])
    assert select_resident_experts(counts, 5, top_k=2) == ((0, 2, 4), (0, 1))


def test_selection_allows_a_fully_resident_layer():
    counts = torch.tensor([[9, 9, 9, 9], [5, 1, 5, 1]])
    assert select_resident_experts(counts, 6, top_k=2) == ((0, 1, 2, 3), (0, 2))


@pytest.mark.parametrize("counts, resident, reason", [
    (torch.ones(2, 4), 4, "int32 or int64"),
    (torch.ones(4, dtype=torch.int64), 2, "shaped"),
    (torch.tensor([[1, -1], [1, 1]]), 2, "nonnegative"),
    (torch.ones(2, 4, dtype=torch.int64), 0, "between 1 and 7"),
    (torch.ones(2, 4, dtype=torch.int64), 8, "between 1 and 7"),
    (torch.ones(2, 4, dtype=torch.int64), True, "between 1 and 7"),
    (torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]]), 6, "every layer"),
    (torch.tensor([[9, 9, 9, 9], [1, 1, 1, 1]]), 5, "layer 1 would keep 1 of 4"),
    (torch.tensor([[9, 9, 9, 9], [1, 1, 1, 1]]), 7, "layer 1 would keep 3 of 4"),
])
def test_selection_rejects_unusable_requests(counts, resident, reason):
    with pytest.raises(ValueError, match=reason):
        select_resident_experts(counts, resident, top_k=2)


def test_counts_file_round_trip(tmp_path):
    from safetensors.torch import save_file

    counts = torch.arange(6).view(2, 3)
    save_file({"expert_counts": counts}, tmp_path / "counts.safetensors")
    assert torch.equal(load_expert_counts(tmp_path / "counts.safetensors"), counts)
    save_file({"other": counts}, tmp_path / "other.safetensors")
    with pytest.raises(ValueError, match="expert_counts"):
        load_expert_counts(tmp_path / "other.safetensors")


def test_bank_order_puts_resident_experts_first():
    assert bank_order((1, 3), 5) == (1, 3, 0, 2, 4)
    for resident in ((), (1, 1), (5,)):
        with pytest.raises(ValueError, match="unique IDs"):
            bank_order(resident, 5)


def test_equal_size_banks_have_distinct_tuning_invocations_without_active_storage(monkeypatch):
    from ignition.preparation.persistent import active_core_storage

    api = moe.fused_moe
    plan = api.plan_weights(
        source=api.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=api.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=api.MoEGeometry(num_experts=4, hidden_size=256, intermediate_size=256),
    )

    def prepare_bank():
        packed = api.PackedWeights(
            w13=torch.zeros((4, 512, 128), dtype=torch.uint8),
            w2=torch.zeros((4, 256, 128), dtype=torch.uint8),
            w13_block_scales=torch.full((4, 512, 8), 127, dtype=torch.uint8),
            w2_block_scales=torch.full((4, 256, 8), 127, dtype=torch.uint8),
            w13_global_scales=torch.ones(4), w2_global_scales=torch.ones(4),
        )
        return api.prepare_weights(plan=plan, weights=packed)

    split = SplitExperts(resident=prepare_bank(), host=prepare_bank())
    source = torch.empty((7, 256), dtype=torch.bfloat16)
    ids = torch.empty((7, 3), dtype=torch.int32)
    scores = torch.empty((7, 3), dtype=torch.float32)
    requests = []
    session = SimpleNamespace(prepare=requests.extend)
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)

    assert active_core_storage() is None
    op = moe.PreparedRoutedExperts(
        source, split, ids, scores, torch.empty_like(source), session=session, name="draft",
        routing=api.RoutingSpec(deterministic_output=False),
    )
    resident, mapped = (bank.plan for bank in op.banks)
    assert [request.plan for request in requests] == [resident, mapped]
    assert mapped.query == resident.query
    assert "host_mapped_weights" not in resident.invocation
    assert mapped.invocation.get("host_mapped_weights") is True
    assert dict(mapped.invocation) == {**resident.invocation, "host_mapped_weights": True}


class _Bank:
    """Weighted sum of per-expert matrices that skips IDs outside the bank, as the kernel does."""

    def __init__(self, source, experts, ids, weights, output, *, name, session=None, workspace=None, **options):
        self.name, self.experts, self.output, self.options = name, experts, output, options
        self.plan, self.scale_plan = SimpleNamespace(owner=name), None
        self.output_layout, self.accepts_prequant_mxfp8 = "layout", True

    def functional(self, *, session):
        self.output = None
        return self

    def __call__(self, source, ids, weights, *, prequant_a_values=None, prequant_a_scales=None):
        output = torch.zeros_like(source)
        for row, (row_ids, row_weights) in enumerate(zip(ids.tolist(), weights, strict=True)):
            for expert, weight in zip(row_ids, row_weights, strict=True):
                if 0 <= expert < self.experts.num_experts:
                    output[row] += weight * (source[row] @ self.experts.matrices[expert])
        return output


def _bank(matrices):
    return SimpleNamespace(num_experts=len(matrices), matrices=matrices)


def test_split_layer_matches_the_unsplit_layer(monkeypatch):
    generator = torch.Generator().manual_seed(7)
    matrices = torch.randn((8, 4, 4), dtype=torch.float64, generator=generator)
    source = torch.randn((16, 4), dtype=torch.float64, generator=generator)
    logits = torch.randn((16, 8), generator=generator)
    order = torch.tensor(bank_order((1, 4, 6), 8))
    weights, ids = logits.topk(3)
    # Permuted router rows emit bank positions for the same checkpoint experts.
    split_weights, split_ids = logits[:, order].topk(3)
    assert torch.equal(order[split_ids], ids)
    ids[0, 2] = split_ids[0, 2] = -1

    expected = _Bank(source, _bank(matrices), None, None, None, name="all")(source, ids, weights)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", _Bank)
    split = SplitExperts(_bank(matrices[order[:3]]), _bank(matrices[order[3:]]))
    operator = PreparedSplitRoutedExperts(
        source, split, split_ids, split_weights, torch.empty_like(source), name="layer", reserve_sms=2,
    )
    assert [bank.name for bank in operator.banks] == ["layer", "layer.host"]
    assert operator.banks[0].options == {"reserve_sms": 2}
    assert operator.banks[1].options == {"reserve_sms": 2, "host_mapped_weights": True}
    assert operator.bank_plans == tuple(bank.plan for bank in operator.banks)
    assert operator.num_experts == split.num_experts == 8
    with pytest.raises(RuntimeError, match="functional"):
        operator(source, split_ids, split_weights)
    assert operator.functional(session=None) is operator
    torch.testing.assert_close(operator(source, split_ids, split_weights), expected)


def test_prepared_routed_experts_dispatches_split_layers(monkeypatch):
    from hyperflare_recipes.components import split_experts

    monkeypatch.setattr(split_experts, "PreparedSplitRoutedExperts", lambda source, experts, *a, **k: experts)
    split = SplitExperts(_bank(torch.empty(3, 1)), _bank(torch.empty(5, 1)))
    assert moe.PreparedRoutedExperts(None, split, name="layer") is split
