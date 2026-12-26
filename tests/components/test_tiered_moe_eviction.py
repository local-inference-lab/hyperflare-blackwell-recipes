# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Demand history and export controls for tiered expert eviction."""

import argparse
from collections import deque
from dataclasses import replace
import random
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from hyperflare_recipes.parameters import TieredMoeOffloadParameters


def test_decayed_eviction_export():
    ctx = ParameterContext(command="export", world_size=1)
    defaults = TieredMoeOffloadParameters()
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, ctx)
    flag = "--offload-decayed-eviction"
    with pytest.raises(UsageError, match="requires --enable-offload"):
        defaults.resolve(parser.parse_args([flag]), None, "", ctx).validate(ctx)

    args = ["--enable-offload", flag]
    policy = defaults.resolve(parser.parse_args(args), None, "", ctx)
    policy.validate(ctx)
    assert policy.reproduction_args(ctx) == args
    key = "offload_decayed_eviction"
    entries = policy.manifest_parameters(ctx)
    assert (key, ParameterScope.DEPLOYMENT, True) in entries
    assert defaults.from_manifest({k: v for k, _, v in entries}).decayed_eviction
    assert not defaults.from_manifest({"tiered_moe_offload": True}).decayed_eviction
    resident, offload = policy.unified_export_variants(ctx, kernel_cache="cache")
    assert flag in resident.strip_flags and not resident.group.decayed_eviction
    assert flag not in offload.strip_flags and offload.group.decayed_eviction


def test_decayed_admission_export():
    ctx = ParameterContext(command="export", world_size=1)
    defaults = TieredMoeOffloadParameters()
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, ctx)
    flag = "--offload-decayed-admission"
    with pytest.raises(UsageError, match="requires --offload-decayed-eviction"):
        defaults.resolve(parser.parse_args(["--enable-offload", flag]), None, "", ctx).validate(ctx)

    args = ["--enable-offload", "--offload-decayed-eviction", flag]
    policy = defaults.resolve(parser.parse_args(args), None, "", ctx)
    policy.validate(ctx)
    assert policy.reproduction_args(ctx) == args
    entries = policy.manifest_parameters(ctx)
    assert ("offload_decayed_admission", ParameterScope.DEPLOYMENT, True) in entries
    restored = defaults.from_manifest({k: v for k, _, v in entries})
    assert restored.decayed_admission and restored.decayed_eviction
    assert not defaults.from_manifest({"offload_decayed_eviction": True}).decayed_admission
    resident, offload = policy.unified_export_variants(ctx, kernel_cache="cache")
    assert flag in resident.strip_flags and not resident.group.decayed_admission
    assert flag not in offload.strip_flags and offload.group.decayed_admission


def test_vram_eviction():
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++17 compiler")
    src = Path(__file__).with_suffix(".cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "eviction"
        subprocess.run([compiler, "-std=c++17", "-pipe", "-I", include, src, "-o", exe], check=True)
        subprocess.run([exe], check=True)


def simulate(binary, stream, initial, *, rows=8, experts=384, layers=40, enabled=True, pinned=-1, busy=-1):
    lines = [f"{experts} {layers} {len(initial)} {int(enabled)}", " ".join(map(str, initial))]
    for active in stream:
        ids = active or list(range(experts))
        lines.append(f"{rows if active else 0} {pinned} {busy} {len(ids)} " + " ".join(map(str, ids)))
    result = subprocess.run(
        [binary], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True,
    )
    return [tuple(tuple(map(int, part.split())) for part in line.split("|")) for line in result.stdout.splitlines()]


def window_events(stream, initial):
    owners = set(initial)
    history = deque(maxlen=32)
    last = {e: -float(i + 1) for i, e in enumerate(initial)}
    visit = 0
    for active in stream:
        if not active:
            continue
        misses = tuple(e for e in active if e not in owners)
        history.append(set(active))
        last.update(dict.fromkeys(active, float(visit)))
        visit += 1

        def score(e):
            return last[e] + 4.0 * sum(e in ids for ids in history)

        victims = sorted(owners.difference(active), key=lambda e: (score(e), e))
        evicted = []
        for e, victim in zip(sorted(misses, key=score, reverse=True), victims):
            if score(e) > score(victim):
                owners.remove(victim)
                owners.add(e)
                evicted.append(victim)
        yield misses, tuple(evicted)


@pytest.fixture(scope="module")
def eviction_binary(tmp_path_factory):
    binary = tmp_path_factory.mktemp("eviction") / "replay"
    src = Path(__file__).with_name("tiered_moe_eviction.cpp")
    include = src.parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    subprocess.run(["c++", "-std=c++20", "-O2", f"-I{include}", src, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
def test_demand_window(eviction_binary, rows):
    rng = random.Random(2423)
    initial = rng.sample(range(96), 40)
    stream = [rng.sample(range(96), rows * 3) for _ in range(84)]
    stream.insert(32, [])
    events = simulate(eviction_binary, stream, initial, rows=rows, experts=96)
    if rows >= 8:
        assert events == list(window_events(stream, initial))
    else:
        assert events == simulate(eviction_binary, stream, initial, rows=rows, experts=96, enabled=False)


def test_protection_and_strict_replacement(eviction_binary):
    # Slot 0 is pinned, slot 1 has DMA in flight and slot 2 is an active hit.
    assert simulate(eviction_binary, [[2, 4, 5]], [0, 1, 2, 3], pinned=0, busy=1) == [((4, 5), (3,))]
    # Expert 1 has two references, last at visit 1. At visit 5 a first touch ties it.
    stream = [[1], [1], [0], [], [0], [0], [0, 2]]
    assert simulate(eviction_binary, stream, [0, 1])[-1] == ((2,), ())
    # Tied victims use expert ID, tied arrivals use first occurrence.
    assert simulate(eviction_binary, [[3, 2], [5]], [3, 2])[-1] == ((5,), (2,))
    assert simulate(eviction_binary, [[5, 4], [5]], [3]) == [((5, 4), (3,)), ((), ())]
