# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for sharing resident expert slots across layers.

``expert_pool.cuh`` compiles as host C++, so the score, candidate order, and slot packing checked here are the
functions the CUDA kernels call. Eviction, copies, and slot ownership run only on a GPU and are not covered.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import random
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tiered_moe.packer import ExpertSlabLayout, TieredMoeConfig
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment, TieredMoeRuntime
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, _DeepSeek41OffloadParameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

CSRC = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"

HARNESS = r"""
#include <cstdio>
#include <iostream>
#include <string>
#include "expert_pool.cuh"
namespace pool = tiered_moe::expert_pool;
int main() {
    std::string op;
    while (std::cin >> op) {
        long long a, b, c;
        std::cin >> a >> b >> c;
        if (op == "touch") {
            const int32_t key = a == 0 ? pool::unseen : a == 1 ? pool::seed : int32_t(b);
            printf("%d\n", pool::touch(key, uint32_t(c)));
        } else if (op == "relative") printf("%d\n", pool::relative(int32_t(a), uint32_t(b)));
        else if (op == "shift") printf("%d\n", pool::shift_key(int32_t(a)));
        else if (op == "clock") {
            int64_t meta[1] = {b};
            printf("%d %u\n", pool::epoch_start(a, b), pool::round_at(a, meta));
        }
        else if (op == "index") printf("%d\n", pool::index(int(a), uint32_t(b), int(c)));
        else if (op == "pack") {
            const int v = pool::pack(int(a), int(b), int(c));
            printf("%d\n", v % int(c) == a && pool::reserved(v, int(c)) == b && pool::reserved(int(a), int(c)) == -1);
        } else {
            int64_t meta[13] = {};
            meta[5] = a; meta[6] = b;
            const uint64_t directory = c ? pool::pooled : 7;
            printf("%d\n", pool::active(meta, &directory));
        }
    }
}
"""


@pytest.fixture(scope="module")
def rule(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    folder = tmp_path_factory.mktemp("expert_pool")
    (folder / "harness.cpp").write_text(HARNESS)
    subprocess.run(
        [compiler, "-std=c++17", "-O1", f"-I{CSRC}", "-o", folder / "harness", folder / "harness.cpp"], check=True,
    )

    def run(*calls):
        text = "\n".join(" ".join(map(str, call)) for call in calls)
        out = subprocess.run([folder / "harness"], input=text, capture_output=True, text=True, check=True).stdout
        return [int(line) for line in out.split()]

    return run


def test_scores_rank_like_requests_that_halve_every_32_rounds(rule):
    rng = random.Random(0)
    for start in (0, 5_000_000):
        rounds = [sorted(rng.sample(range(300), rng.randint(1, 60))) for _ in range(40)]
        keys = [0] * len(rounds)
        for step in range(60):
            live = [i for i, r in enumerate(rounds) if step < len(r)]
            calls = [("touch", 0 if step == 0 else 2, keys[i], start + rounds[i][step]) for i in live]
            for i, value in zip(live, rule(*calls)) if calls else ():
                keys[i] = value
        now = start + 300
        exact = [32 * math.log2(sum(2 ** ((r - 300) / 32) for r in requests)) for requests in rounds]
        for score, value in zip(rule(*(("relative", key, now, 0) for key in keys)), exact):
            assert score / 256 == pytest.approx(value, abs=0.3)


def test_scores_keep_their_order_past_signed_wrap(rule):
    epoch = 1 << 20
    for layers in (1, 40, 63):
        for n in (1, 8, 16, 4097, 2**24):
            end = layers * epoch * n
            assert rule(("clock", end, layers, 0), ("clock", end + 1, layers, 0)) == [0, epoch - 1, 1, 0]
            assert rule(("clock", end + 2, layers, 0)) == [0, 1 // layers]
    cold = -32 * 256
    unseen = -(2**31)
    hot = rule(("touch", 0, 0, epoch - 20))[0]
    for _ in range(18):
        hot = rule(("touch", 2, hot, epoch - 1))[0]
        before = rule(("relative", hot, epoch - 1, 0))[0]
        hot, cold, empty = rule(*(("shift", v, 0, 0) for v in (hot, cold, unseen)))
        assert empty == unseen
        assert rule(("relative", hot, 0, 0))[0] == before - 256
        assert unseen < cold < -512 * 256 < hot
        assert rule(("touch", 2, cold, 0), ("touch", 0, 0, 0)) == [0, 0]


def test_unrequested_experts_rank_below_every_requested_one(rule):
    first, preloaded = rule(("touch", 0, 0, 10), ("touch", 1, 0, 10))
    assert first == 10 * 256
    assert preloaded > first
    assert rule(("relative", -32 * 256, 0, 0)) < rule(("relative", rule(("touch", 0, 0, 0))[0], 0, 0))


@pytest.mark.parametrize("slots", [1, 7, 63, 64, 65, 744, 1667])
def test_candidates_are_distinct_slots_inside_the_size_class(rule, slots):
    lanes = min(slots, 64)
    seen = set()
    for step in (1, 40, 2**31, 2**32 - 1):
        candidates = rule(*(("index", slots, step, lane) for lane in range(lanes)))
        assert len(set(candidates)) == lanes
        assert all(0 <= slot < slots for slot in candidates)
        seen.update(candidates)
    assert slots <= 64 or len(seen) > 64


def test_reserved_slots_survive_packing_with_the_expert_id(rule):
    assert rule(*(("pack", e, s, 1024) for e in (0, 383, 1023) for s in (0, 1, 7022, 100_000))) == [1] * 12


def test_only_a_tagged_directory_with_resident_and_bypass_slots_is_shared(rule):
    assert rule(("active", 10, 4, 1), ("active", 10, 4, 0), ("active", 0, 4, 1), ("active", 10, 0, 1)) == [1, 0, 0, 0]


def _attachment(tmp_path, lcm_shards=None, **kwargs):
    return TieredMoeAttachment.configure(
        _DeepSeek41OffloadParameters(enabled=True, predictor_mode="none", **kwargs),
        model_tag="qwen38", num_layers=4, num_experts=8, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path, s_active_decode=16, s_active_prefill=32, lcm_shards=lcm_shards,
    )


def test_sharing_is_off_by_default_and_changes_the_export_identity(tmp_path):
    default, shared = _attachment(tmp_path), _attachment(tmp_path, share_expert_slots=True)
    assert default.config.share_expert_slots is False
    assert "tiered_moe_share_expert_slots" not in default.identity_fields()
    assert shared.config.share_expert_slots is True
    assert shared.identity_fields() == {**default.identity_fields(), "tiered_moe_share_expert_slots": "1"}


def test_sharing_requires_offload():
    with pytest.raises(UsageError, match="--offload-share-expert-slots requires --enable-offload"):
        _DeepSeek41OffloadParameters(share_expert_slots=True).validate(ParameterContext())


def test_sharing_is_refused_before_weights_are_packed(tmp_path):
    options = dict(enabled=True, share_expert_slots=True)
    assert not hasattr(TieredMoeOffloadParameters, "share_expert_slots")
    plain, trellis = (SimpleNamespace(alias=None, trellismx_sidecar_bytes=size) for size in (None, 1))
    with pytest.raises(UsageError, match="requires a TrellisMX checkpoint"):
        _DeepSeek41OffloadParameters(**options).validate(ParameterContext(world_size=1, checkpoint=plain))
    _DeepSeek41OffloadParameters(**options).validate(ParameterContext(world_size=1, checkpoint=trellis))
    _DeepSeek41OffloadParameters(**options).validate(ParameterContext(world_size=1))
    for context in (ParameterContext(world_size=2), ParameterContext(tp_sizes=(1, 2))):
        with pytest.raises(UsageError, match="supports one GPU"):
            _DeepSeek41OffloadParameters(**options).validate(context)
    with pytest.raises(ValueError, match="requires one GPU and single-extent"):
        _attachment(tmp_path, lcm_shards=6, share_expert_slots=True)


def test_sharing_plans_one_gpu_and_refuses_an_explicit_second():
    options = _DeepSeek41OffloadParameters(enabled=True, share_expert_slots=True)
    shared = replace(RECIPE.parameters, tiered_moe_offload=options)
    default = replace(RECIPE.parameters, tiered_moe_offload=replace(options, share_expert_slots=False))
    context = ParameterContext(
        recipe=RECIPE, checkpoint=SimpleNamespace(alias=None, trellismx_sidecar_bytes=1), world_size=1
    )
    assert default.filter_world_sizes((1, 2), context) == (1, 2)
    assert shared.filter_world_sizes((1, 2), context) == (1,)
    with pytest.raises(UsageError, match="supports one GPU"):
        options.validate(ParameterContext(root=replace(shared, tensor_parallel=2)))
    options.validate(ParameterContext(root=replace(shared, tensor_parallel=1)))


def test_unified_export_shares_slots_only_in_the_offload_variant(tmp_path):
    group = _DeepSeek41OffloadParameters(enabled=True, share_expert_slots=True)
    context = ParameterContext(command="export", world_size=1)
    resident, offload = group.unified_export_variants(context, kernel_cache=tmp_path / "k")
    assert (resident.group.share_expert_slots, offload.group.share_expert_slots) == (False, True)
    assert "--offload-share-expert-slots" in resident.strip_flags
    assert "--offload-share-expert-slots" not in offload.strip_flags
    for variant in (resident, offload):
        variant.group.validate(context)
    plain = _DeepSeek41OffloadParameters(enabled=True).unified_export_variants(context, kernel_cache=tmp_path / "k")
    assert all("--offload-share-expert-slots" not in variant.strip_flags for variant in plain)


def test_sharing_is_reproduced_reported_and_runs_without_a_predictor():
    context = ParameterContext(world_size=1)
    default = _DeepSeek41OffloadParameters(enabled=True, default_predictor_model="deepseek41")
    shared = _DeepSeek41OffloadParameters(
        enabled=True, default_predictor_model="deepseek41", share_expert_slots=True)
    assert shared.reproduction_args(context) == [*default.reproduction_args(context), "--offload-share-expert-slots"]
    assert shared.status_parts(context) == ["tiered MoE offload (none)", "shared expert slots"]
    assert default.status_parts(context) == ["tiered MoE offload (learned)"]
    assert shared.uses_default_knapsack(world_size=1) and not default.uses_default_knapsack(world_size=1)
    explicit = _DeepSeek41OffloadParameters(enabled=True, predictor_mode="learned", share_expert_slots=True)
    assert explicit.resolved_predictor_mode(world_size=1) == "learned"


def test_runtime_rejects_sharing_for_fixed_size_slabs(tmp_path):
    layout = object.__new__(ExpertSlabLayout)
    packer = type("Packer", (), {"finalize": lambda self: (tmp_path, (), layout), "segment_names": ()})()
    config = TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, share_expert_slots=True)
    with pytest.raises(ValueError, match="single-extent TrellisMX"):
        TieredMoeRuntime(
            config, packer, router_weights=(), device=torch.device("cpu"), kernel_cache=tmp_path, core_storage=None,
        )
