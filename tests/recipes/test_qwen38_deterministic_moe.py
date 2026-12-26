# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.recipes.qwen38 import mtp as qwen_mtp
from hyperflare_recipes.recipes.qwen38 import speculative_model
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, QwenMoeWeights
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, RECIPE
from hyperflare_recipes.recipes.qwen38.tuning import preparation_session


def _gpu(capability: tuple[int, int]) -> planning.Gpu:
    return planning.Gpu(0, "GPU", "GPU-0", 96 << 30, 92 << 30, capability)


def _ctx(*, recipe=RECIPE, capability: tuple[int, int] = (12, 0), world_size: int = 1) -> ParameterContext:
    return ParameterContext(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        gpus=(_gpu(capability),) * world_size,
        world_size=world_size,
        command="export",
    )


def test_deterministic_moe_defaults_false():
    assert RECIPE.parameters.deterministic_moe is False
    assert QWEN4_35B_RECIPE.parameters.deterministic_moe is False
    assert PreparationConfig().deterministic_moe is False


@pytest.mark.parametrize("recipe", [RECIPE, QWEN4_35B_RECIPE])
@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_deterministic_moe_validates_on_sm120_and_sm121(recipe, capability):
    params = replace(recipe.parameters, deterministic_moe=True)
    params.validate(_ctx(recipe=recipe, capability=capability))


def test_deterministic_moe_rejects_sm103_and_tiered_offload():
    params = replace(RECIPE.parameters, deterministic_moe=True)
    with pytest.raises(UsageError, match="SM120/121"):
        params.validate(_ctx(capability=(10, 3)))

    offload_conflict = replace(
        params,
        tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True),
    )
    with pytest.raises(UsageError, match="cannot accompany --enable-offload"):
        offload_conflict.validate(_ctx(capability=(12, 0)))
    with pytest.raises(ValueError, match="cannot accompany --enable-offload"):
        PreparationConfig(parameters=offload_conflict)


def test_tuning_policy_and_identity_isolate_deterministic_moe():
    manifest = SimpleNamespace(
        geometry=QWEN38_GEOMETRY,
        headers_sha256="headers",
        metadata_sha256={"config.json": "cfg"},
    )
    default_sess = preparation_session(
        device=torch.device("cpu"),
        checkpoint="test",
        autotune_effort="off",
        deterministic_moe=False,
    )
    det_sess = preparation_session(
        device=torch.device("cpu"),
        checkpoint="test",
        autotune_effort="off",
        deterministic_moe=True,
    )
    assert default_sess.namespace["numerical_policy"] != det_sess.namespace["numerical_policy"]
    assert det_sess.namespace["numerical_policy"].endswith("-moe-a4-det-route-fp32")
    assert default_sess.namespace["numerical_policy"].endswith("-moe-a4-route-fp32")

    default_cfg = PreparationConfig()
    det_cfg = PreparationConfig(
        parameters=replace(default_cfg.parameters, deterministic_moe=True)
    )
    default_id = _identity(manifest, world_size=1, config=default_cfg)
    det_id = _identity(manifest, world_size=1, config=det_cfg)
    assert default_id != det_id


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("prefill", [False, True])
def test_prepared_qwen_moe_threads_deterministic_routing_spec(monkeypatch, deterministic, prefill):
    recorded_experts = []

    class FakeUnquantized:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    class FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    class FakeShared:
        def __init__(self, *args, **kwargs):
            self.gate_projection = None

    class FakeRoutedExperts:
        def __init__(self, *args, **kwargs):
            recorded_experts.append(kwargs)
            self.plan = SimpleNamespace()
            self.supports_a4_prequant = False

    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.UnquantizedProjection", FakeUnquantized)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedRouter", FakeRouter)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedSharedExpert", FakeShared)
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.moe.PreparedRoutedExperts", FakeRoutedExperts)

    weights = QwenMoeWeights(
        router=torch.zeros((256, 2048), dtype=torch.bfloat16),
        experts=SimpleNamespace(num_experts=256, hidden_size=2048, intermediate_size=512),
        shared=SimpleNamespace(),
    )
    op = PreparedQwenMoe(
        torch.zeros((4, 2048), dtype=torch.bfloat16),
        weights,
        session=SimpleNamespace(),
        name="moe",
        prefill=prefill,
        deterministic_output=deterministic,
    )
    assert op.deterministic_output is deterministic
    assert len(recorded_experts) == 1
    if deterministic:
        routing = recorded_experts[0]["routing"]
        assert routing is not None
        assert routing.deterministic_output is True
    else:
        assert "routing" not in recorded_experts[0]


def test_prepared_mtp_and_speculative_preparation_forward_deterministic_moe(monkeypatch):
    moe_calls = []

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

        def prepare_combine_norm(self, *args, **kwargs):
            pass

    class _Moe:
        def __init__(self, *args, **kwargs):
            moe_calls.append(kwargs)
            self.output = torch.zeros((4, 2560), dtype=torch.bfloat16)
            self.experts = SimpleNamespace(reduces_into_shared=False)

    for attr, cls in (
        ("PreparedEmbedding", _Stub),
        ("PreparedMTPFeedback", _Stub),
        ("PreparedHyperconnection", _Stub),
        ("PreparedAttention", _Stub),
        ("PreparedQwenMoe", _Moe),
        ("UnquantizedProjection", _Stub),
    ):
        monkeypatch.setattr(qwen_mtp, attr, cls)

    scratch = qwen_mtp.MTPScratch.allocate(4, 1, "cpu")
    ids = torch.zeros(4, dtype=torch.int64)
    target = torch.zeros((4, 10240), dtype=torch.bfloat16)
    selected = torch.zeros(1, dtype=torch.int64)
    metadata = SimpleNamespace(request_ids=torch.zeros(4, dtype=torch.int64))
    layer = SimpleNamespace(attn_hyper_connection=object(), mlp_hyper_connection=object(), self_attn=object())
    weights = SimpleNamespace(
        module=SimpleNamespace(layers=[layer], hyper_connection_mixer=object()),
        attention={},
        moe=object(),
        embedding=SimpleNamespace(device=torch.device("cpu")),
        lm_head=torch.zeros((16, 2560), dtype=torch.bfloat16),
        draft_head=None,
    )

    qwen_mtp.PreparedMTP(
        weights,
        scratch,
        ids,
        target,
        object(),
        metadata,
        object(),
        ScratchArena("cpu"),
        output_indices=selected,
        session=SimpleNamespace(),
        name="mtp_det",
        deterministic_moe=True,
    )
    assert moe_calls[-1]["deterministic_output"] is True

    mtp_kwargs = []
    monkeypatch.setattr(
        speculative_model,
        "PreparedMTP",
        lambda *args, **kwargs: mtp_kwargs.append(kwargs) or object(),
    )
    owner = object.__new__(speculative_model.SpeculativePreparation)
    owner.mtp_weights = weights
    owner.mtp_scratch = scratch
    owner.cache = {48: object()}
    owner.mtp_layer_idx = 48
    owner.rotary = object()
    owner.workspaces = ScratchArena("cpu")
    owner.session = None
    owner.max_cache_pages = 1
    owner.collectives = {}
    owner.mtp_modules = []
    owner.weights = SimpleNamespace(shard=SimpleNamespace(world_size=1), deterministic_moe=True)
    draft_meta = SimpleNamespace(
        tokens=4,
        rows=1,
        token_ids=ids,
        hidden=target,
        qsa=metadata,
        output_indices=selected,
    )
    owner.mtp(draft_meta, "mtp_round")
    assert mtp_kwargs[-1]["deterministic_moe"] is True
