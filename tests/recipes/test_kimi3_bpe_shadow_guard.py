# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU recipe-wiring tests for BpeShadowGuard on Kimi K3 and K3.1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

from ignition.parameters import ParameterContext
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
import pytest
import torch

from hyperflare_recipes.components.bpe_shadow_guard import BpeShadowGuardWeights
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.parameters import BpeShadowGuardParameters
from hyperflare_recipes.recipes.kimi3.bootstrap import (
    PreparationConfig,
    _default_parameters,
    target_tuning_identity,
)
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as KIMI3_RECIPE
from hyperflare_recipes.recipes.kimi31.recipe import Kimi31Parameters, RECIPE as KIMI31_RECIPE


def test_kimi3_and_kimi31_preparation_config_bpe_shadow_guard() -> None:
    base_params = _default_parameters()
    base_params.validate(ParameterContext(recipe=KIMI3_RECIPE, root=base_params))
    cfg_off = PreparationConfig(parameters=base_params)
    assert cfg_off.bpe_shadow_guard.enabled is False

    enabled_guard = BpeShadowGuardParameters(enabled=True, penalty=-6.0, gap_min=1.5, max_tail_r=0.2)
    on_params = replace(base_params, bpe_shadow_guard=enabled_guard)
    on_params.validate(ParameterContext(recipe=KIMI3_RECIPE, root=on_params))
    cfg_on = PreparationConfig(parameters=on_params)
    assert cfg_on.bpe_shadow_guard.enabled is True
    assert cfg_on.bpe_shadow_guard.penalty == -6.0

    k31_params = replace(Kimi31Parameters(), bpe_shadow_guard=enabled_guard)
    k31_params.validate(ParameterContext(recipe=KIMI31_RECIPE, root=k31_params))
    cfg_k31 = PreparationConfig(parameters=k31_params)
    assert cfg_k31.bpe_shadow_guard is enabled_guard


def test_kimi3_forward_namespace_salts_identity_without_altering_tuning_identity() -> None:
    cfg = SimpleNamespace(text={"hidden_size": 7168, "vocab_size": 163840}, vision=None)
    headers = ["abc123"]
    w_a = BpeShadowGuardWeights.from_pairs([(100, 50)], "cpu", vocab_size=256, penalty=-8.0, persistent=False)
    w_b = BpeShadowGuardWeights.from_pairs([(100, 50)], "cpu", vocab_size=256, penalty=-6.0, persistent=False)

    tuning_id = target_tuning_identity(cfg, headers, 16)
    id_off = target_tuning_identity(cfg, headers, 16, extra_fields={})
    id_a = target_tuning_identity(cfg, headers, 16, extra_fields={"bpe_shadow_guard": w_a.identity_descriptor()})
    id_b = target_tuning_identity(cfg, headers, 16, extra_fields={"bpe_shadow_guard": w_b.identity_descriptor()})

    # Operator tuning cache key stays identical; forward/server identity shifts when guard or thresholds change.
    assert tuning_id == id_off
    assert id_a != id_off
    assert id_b != id_a


def test_kimi3_declare_weights_includes_bpe_shadow_guard_only_when_present() -> None:
    w = BpeShadowGuardWeights.from_pairs([(100, 50)], "cpu", vocab_size=256, persistent=False)

    @dataclass(frozen=True)
    class _StubWeights:
        embedding: torch.Tensor
        bpe_shadow_guard: object = None

    emb = torch.zeros((4, 4), dtype=torch.bfloat16)
    decl_off = declare_weights(_StubWeights(embedding=emb, bpe_shadow_guard=None), components=("embedding",))
    assert [v[0] for v in declared_views(decl_off)] == ["weights.embedding"]

    decl_on = declare_weights(
        _StubWeights(embedding=emb, bpe_shadow_guard=w),
        components=("embedding", "bpe_shadow_guard"),
    )
    assert [v[0] for v in declared_views(decl_on)] == [
        "weights.embedding",
        "weights.bpe_shadow_guard.m_tids",
        "weights.bpe_shadow_guard.p_tids",
    ]


def test_components_do_not_hold_persistent_bpe_shadow_scratch() -> None:
    assert not hasattr(PreparedGeneration, "_bpe_shadow_scratch")
    assert not hasattr(PreparedResume, "_bpe_shadow_scratch")
    assert not hasattr(PreparedParallelDraftRound, "_bpe_shadow_scratch")


@pytest.mark.parametrize("mode_flag", ["vocabulary_parallel_sampling", "vocabulary_top_k"])
def test_parallel_draft_round_rejects_bpe_shadow_guard_on_unsupported_verify_modes(mode_flag: str) -> None:
    guard = BpeShadowGuardWeights.from_pairs([(100, 50)], "cpu", vocab_size=256, persistent=False)
    owner = SimpleNamespace(
        vocabulary_parallel_sampling=(mode_flag == "vocabulary_parallel_sampling"),
        vocabulary_top_k=(16 if mode_flag == "vocabulary_top_k" else None),
    )

    with pytest.raises(ValueError, match="full-vocabulary target logits"):
        PreparedParallelDraftRound(
            owner,
            batch=1,
            width=2,
            name="test_round",
            target_token_capacity=2,
            bpe_shadow_guard=guard,
        )


def test_kimi3_weights_from_checkpoint_unpacks_bpe_shadow_guard_parameters(tmp_path) -> None:
    """Guard against signature drift between BpeShadowGuardParameters and BpeShadowGuardWeights.from_checkpoint."""
    import base64

    b_bytes = b"\x80\xea"  # incomplete-tail Hangul bridge (tail 0x80 + 0xEA lead)
    p_bytes = "가".encode("utf-8")[:2]  # incomplete 2-byte UTF-8 prefix of Hangul lead
    m_bytes = "가".encode("utf-8")
    (tmp_path / "tiktoken.model").write_text(
        f"{base64.b64encode(b_bytes).decode()} 3\n"
        f"{base64.b64encode(p_bytes).decode()} 5\n"
        f"{base64.b64encode(m_bytes).decode()} 12\n",
        encoding="utf-8",
    )
    cfg = BpeShadowGuardParameters(enabled=True, penalty=-6.0, gap_min=1.5, max_tail_r=0.2)
    weights = BpeShadowGuardWeights.from_checkpoint(
        tmp_path,
        "cpu",
        vocab_size=32,
        penalty=cfg.penalty,
        gap_min=cfg.gap_min,
        max_tail_r=cfg.max_tail_r,
        persistent=False,
    )
    assert weights.enabled is True
    assert weights.pair_count == 1
    assert weights.m_tids[0].item() == 12
    assert weights.p_tids[0].item() == 5
    assert weights.penalty == -6.0
    assert weights.gap_min == 1.5
    assert weights.max_tail_r == 0.2


def test_bpe_shadow_guard_grammar_wait_order_on_prepared_components(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedGeneration and PreparedResume execute hoisted grammar wait before the guard and avoid duplicate waits."""
    import hyperflare_recipes.components.paged_generation as pg
    import hyperflare_recipes.components.paged_resume as pr

    events: list[str] = []
    gd = SimpleNamespace(row_mask_index=torch.tensor([-1], dtype=torch.int32), max_packed_rows=1)

    def fake_apply(*args, **kwargs):
        assert kwargs.get("grammar_delivery") is gd
        events.append("guard")
        return args[0]

    monkeypatch.setattr(pg, "apply_bpe_shadow_guard_slots", fake_apply)
    monkeypatch.setattr(pg, "publish_single_token_grammar_proposals", lambda *a, **k: events.append("publish"))
    monkeypatch.setattr(pg, "save_hidden", lambda *a, **k: None)
    monkeypatch.setattr(pr, "apply_bpe_shadow_guard_slots", fake_apply)
    monkeypatch.setattr(pr, "publish_single_token_grammar_proposals", lambda *a, **k: events.append("publish"))

    logits = torch.zeros((1, 8), dtype=torch.bfloat16)
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros((1,), dtype=torch.int32),
        row_generations=torch.ones((1,), dtype=torch.int64),
        live_rows=torch.ones((1,), dtype=torch.int32),
        sample_enabled=torch.ones((1,), dtype=torch.int32),
    )

    gen = object.__new__(PreparedGeneration)
    gen.sample = True
    gen._rows = 1
    gen.sequence = torch.ones((1,), dtype=torch.int64)
    gen.context = None
    gen.bpe_shadow_guard = SimpleNamespace(enabled=True)
    gen._bpe_shadow_grammar_wait = lambda _logits: events.append("wait")
    gen.batch = SimpleNamespace(
        validate=lambda: (None, None),
        begin=lambda *a, **k: SimpleNamespace(state_rows=None, lengths=torch.ones((1,), dtype=torch.int32)),
        finish=lambda _m: None,
        inputs=inputs,
        requests=object(),
    )
    gen.validation = lambda v: v
    class _FakeDecoder:
        pool = SimpleNamespace(last_hidden=None)

        def __call__(self, _m):
            return (None, logits, None, None)

    gen.decoder = _FakeDecoder()
    gen.completion = SimpleNamespace(
        grammar_delivery=gd,
        _grammar_wait=None,
        run=lambda _l: events.append("sample"),
    )
    gen._run()
    assert events == ["publish", "wait", "guard", "sample"]

    events.clear()
    res = object.__new__(PreparedResume)
    res._rows = 1
    res.sequence = torch.ones((1,), dtype=torch.int64)
    res.requests = object()
    res.inputs = inputs
    res.grammar_delivery = gd
    res.bpe_shadow_guard = SimpleNamespace(enabled=True)
    res._bpe_shadow_grammar_wait = lambda _logits: events.append("wait")
    res.state = SimpleNamespace(validate=lambda: (None, None), gather=lambda *a, **k: None)
    res.validation = lambda v: v
    res.projection = lambda _h: logits
    res.completion = SimpleNamespace(_grammar_wait=None, run=lambda _l: events.append("sample"))
    res.forward()
    assert events == ["publish", "wait", "guard", "sample"]
