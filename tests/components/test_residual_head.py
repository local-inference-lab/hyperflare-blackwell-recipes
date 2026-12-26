# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check storage identity, fallback and the DSpark export contract without a GPU."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import NVFP4LinearWeight
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import UsageError

from hyperflare_recipes.components import residual_head as h
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def context(params, world=1):
    return ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=world, root=params, defaults=RECIPE.parameters,
    )


def test_vocabulary_head_export():
    base = RECIPE.parameters
    assert not base.pack_vocabulary_head
    assert "--pack-vocabulary-head" not in base.reproduction_args(context(base))
    assert not any("vocabulary_head" in key or "vocabulary_predictor" in key
                   for key, _, _ in base.manifest_parameters(context(base)))
    with pytest.raises(TypeError, match="boolean"):
        replace(base, pack_vocabulary_head=1)
    params = replace(
        base, pack_vocabulary_head=True,
        tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True, offload_only=True),
        draft_quantization=replace(base.draft_quantization, draft_head_quantization="nvfp4"),
    )
    ctx = context(params)
    params.validate(ctx)
    assert params.reproduction_args(ctx).count("--pack-vocabulary-head") == 1
    entries = params.manifest_parameters(ctx)
    assert ("pack_vocabulary_head", ParameterScope.TARGET_WEIGHT, True) in entries
    target = params.without_speculation()
    target.validate(context(target))
    assert not target.pack_vocabulary_head
    assert not any("vocabulary_predictor" in key for key, _, _ in target.manifest_parameters(context(target)))
    fingerprint = params.resolve_policy(ctx).draft_weight_layout_fingerprint()
    assert ("deepseek41.vocabulary_predictor", ParameterScope.TARGET_WEIGHT,
            "nvfp4-residual-v1:" + fingerprint) in entries
    with pytest.raises(UsageError, match="pack-vocabulary-head"):
        params.validate(context(params, world=2))
    for invalid in (replace(params, draft_quantization=base.draft_quantization),
                    replace(params, tiered_moe_offload=base.tiered_moe_offload)):
        with pytest.raises(UsageError, match="pack-vocabulary-head"):
            invalid.validate(context(invalid))


@pytest.fixture(params=(1, 2))
def head(request):
    vocab = h.VOCAB // request.param
    codes = torch.empty((vocab, h.WIDTH // 2), dtype=torch.uint8, device="meta")
    scales = torch.empty((1, vocab // 128, h.WIDTH // 64, 32, 4, 4),
                         dtype=torch.float8_e4m3fn, device="meta")
    draft = NVFP4LinearWeight(
        values=codes, scale_mma=scales.permute(3, 4, 1, 5, 2, 0),
        global_scale=torch.ones(1, device="meta"), global_scale_kind="multiplier",
        in_features=h.WIDTH, out_features=vocab,
    )
    return h.ResidualHead(torch.empty((vocab, h.STRIDE), dtype=torch.uint8, device="meta"), draft)


def test_vocabulary_forward_and_rebuild_identity(head):
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace

    weights = SimpleNamespace(head=head)
    assert build_forward_namespace(weights, None)["residual_vocabulary"]
    weights.head = torch.empty((head.out_features, h.WIDTH), device="meta", dtype=torch.bfloat16)
    assert "residual_vocabulary" not in build_forward_namespace(weights, None)
    assert h.pack_head(weights.head, head.draft) is None
    world = h.VOCAB // head.draft.out_features
    assert head.residual.nbytes * world == 744_652_800
    assert (weights.head.nbytes - head.residual.nbytes) * world == 579_174_400
    roots = {"head": head, "draft": head.draft}
    declaration = declare_weights(roots, components=("head", "draft"))
    views = [(name, id(tensor)) for name, _, tensor, _, _ in declared_views(declaration)]
    assert sorted(views) == [
        ("draft.global_scale", id(head.draft.global_scale)),
        ("draft.scale_mma", id(head.draft.scale_mma)),
        ("draft.values", id(head.draft.values)),
        ("head.residual", id(head.residual)),
    ]


def test_malformed_storage(head):
    r = head.residual
    bad = r.new_empty((r.numel() + 1,))[1:].view_as(r)
    for invalid in (r[:, :-1], bad, r.view(torch.int8)):
        with pytest.raises(ValueError, match="storage"):
            h.ResidualHead(invalid, head.draft)
    for invalid in (replace(head.draft, scale_mma=head.draft.scale_mma.contiguous()),
                    replace(head.draft, global_scale_kind="divisor"),
                    replace(head.draft, values=head.draft.values[1:])):
        with pytest.raises(ValueError, match="storage"):
            h.ResidualHead(r, invalid)


def test_residual_projection_per_call_ticket_isolation(head, monkeypatch):
    """Only full-vocabulary projections use a private work ticket per invocation."""
    source = torch.empty((4, h.WIDTH), dtype=torch.bfloat16, device="meta")
    output = torch.empty((4, head.out_features), dtype=torch.float32, device="meta")
    projection = h.ResidualProjection(source, head, output, session=None, name="ticket").functional(session=None)

    seen_tickets = []

    def stub_residual_logits(src, stored, codes, scales, gain, out, ticket=None):
        if head.out_features == h.VOCAB:
            assert ticket is not None
            assert ticket.shape == (1,) and ticket.dtype == torch.int32 and ticket.device == src.device
        else:
            assert ticket is None
        seen_tickets.append(ticket)
        if len(seen_tickets) == 1:
            # Reentrant call on the same projection instance receives an independent ticket buffer.
            projection(src)

    monkeypatch.setattr(torch.ops.flare, "residual_logits", stub_residual_logits, raising=False)
    projection(source)
    assert len(seen_tickets) == 2
    if head.out_features != h.VOCAB:
        assert seen_tickets == [None, None]
        return
    assert seen_tickets[0] is not seen_tickets[1]
    assert seen_tickets[0].untyped_storage()._cdata != seen_tickets[1].untyped_storage()._cdata
