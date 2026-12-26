# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""DSpark proposal depth and expert selection."""

from dataclasses import replace
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from hyperflare_recipes.components.packed_speculation import cap_proposal_lengths
from ignition.errors import UsageError
from ignition.parameters import ParameterScope
from tests.recipes.deepseek41_export_helper import _export


def test_draft_policy():
    flags = ["--offload-draft-rcut", "3"]
    params, ctx = _export(*flags)
    params.validate(ctx)
    for flag, value in zip(flags[::2], flags[1::2], strict=True):
        args = params.reproduction_args(ctx)
        assert args[args.index(flag) + 1] == value
        key = flag[2:].replace("-", "_")
        assert (key, ParameterScope.DEPLOYMENT, getattr(params, key)) in params.manifest_parameters(ctx)
        assert not getattr(params.without_speculation(), key)
    with pytest.raises(UsageError):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError):
        replace(params, speculation=replace(params.speculation, method="dfly2")).validate(ctx)


def test_sampled_prefix():
    q = torch.tensor([[0.75, 0.25], [0.625, 0.375], [0.5, 0.5], [0.25, 0.75]])
    draws = torch.cartesian_prod(*[torch.arange(2) for _ in q])
    limits = torch.arange(len(draws), dtype=torch.int32) % 7
    probabilities = q.expand(len(draws), -1, -1)
    valid = torch.arange(4)[None, :] < limits[:, None] - 1
    for cutoff in (0.0, 0.25, 0.75, 0.8, 1.0):
        actual = cap_proposal_lengths(probabilities, draws, valid, limits, cutoff)
        expected = []
        for choices, limit in zip(draws.tolist(), limits.tolist(), strict=True):
            length = limit
            if 1 <= limit <= len(q) + 1:
                for n in range(1, limit):
                    if math.prod(float(q[i, choices[i]]) for i in range(n)) < cutoff:
                        length = n + 1
                        break
            expected.append(length)
        assert actual.tolist() == expected
        delta = actual.numpy().astype(np.float64) - expected
        print("cutoff", cutoff, actual.tolist(), "max_abs_err", abs(delta).max(),
              "rel_err", np.linalg.norm(delta) / np.linalg.norm(expected),
              "cosine", np.dot(actual.numpy(), expected) / (np.linalg.norm(expected) ** 2))


def test_crossing_token_and_modified_proposal():
    q = torch.tensor([[0.75, 0.25], [0.5, 0.5]], dtype=torch.float64)
    draws = torch.cartesian_prod(torch.arange(2), torch.arange(2))
    lengths = cap_proposal_lengths(
        q.expand(4, -1, -1), draws, torch.ones_like(draws, dtype=torch.bool),
        torch.full((4,), 3, dtype=torch.int32), 0.5,
    )
    assert lengths.tolist() == [3, 3, 2, 2]
    p = torch.tensor([0.25, 0.75], dtype=torch.float64)
    conditional = torch.tensor([[0.125, 0.875], [0.75, 0.25]], dtype=torch.float64)
    reference = p[:, None] * conditional

    def verify(target, proposal, draw):
        residual = (target - proposal).clamp_min(0)
        accept = min(1.0, float(target[draw] / proposal[draw]))
        out = (1 - accept) * residual / residual.sum()
        out[draw] += accept
        return out, accept

    for mode in ("actual", "drop_crossing", "stale_q"):
        law = torch.zeros_like(reference)
        for (a, b), length in zip(draws.tolist(), lengths.tolist(), strict=True):
            prob = q[0, a] * q[1, b]
            if mode == "drop_crossing" and length == 2:
                law += prob * reference
                continue
            first, accepted = verify(p, q[1] if mode == "stale_q" else q[0], a)
            law += prob * first[:, None] * conditional
            if length == 3:
                second, _ = verify(conditional[a], q[1], b)
                law[a] += prob * accepted * (second - conditional[a])
        error = law - reference
        print(mode, law.tolist(), "max_abs_err", error.abs().max().item(),
              "rel_err", (error.norm() / reference.norm()).item(),
              "cosine", ((law * reference).sum() / (law.norm() * reference.norm())).item())
        assert torch.equal(law, reference) == (mode == "actual")


def draft_case(lengths, depth, sparse):
    offsets = np.cumsum([0, *lengths], dtype=np.int32)
    rows = int(offsets[-1]) + 3
    rng = np.random.default_rng(729)
    logits = rng.normal(size=(rows, 128)).astype(np.float32)
    bias = rng.normal(scale=0.2, size=128).astype(np.float32)
    if lengths[0] > depth:
        bias[:2] = 1.0
        logits[0, :2] = 4
        logits[depth] = 0.5
    early = [i for start, n in zip(offsets[:-1], lengths, strict=True) for i in range(start, start + min(n, depth))]
    ids = np.full((rows, 3), -1, np.int32)
    scores = np.sqrt(np.logaddexp(0, logits.astype(np.float64)))
    ids[:offsets[-1]] = np.argsort(scores + bias, axis=-1)[:offsets[-1], -3:][:, ::-1]
    if sparse:
        ids[early] = [6, 1, -1]
    logits[offsets[-1]:] = np.nan
    return offsets, logits, ids, bias


def reference(offsets, logits, ids, bias, depth):
    prefix = {i for a, b in zip(offsets[:-1], offsets[1:], strict=True) for i in range(a, min(a + depth, b))}
    allowed = set(ids[sorted(prefix)].ravel()) - {-1}
    routes = np.full_like(ids, -1)
    selected = np.zeros(ids.shape, dtype=np.float64)
    weights = selected.copy()
    for row in range(offsets[-1]):
        scores = [math.sqrt(math.log1p(math.exp(float(v)))) for v in logits[row]]
        if row in prefix:
            choices = ids[row]
        else:
            choices = sorted(allowed, key=lambda e: (scores[e] + float(bias[e]), e), reverse=True)[:3]
        for j, e in enumerate(choices):
            if e >= 0:
                routes[row, j] = e
                weights[row, j] = scores[e]
                selected[row, j] = logits[row, e]
        weights[row] *= 1.5 / (sum(weights[row]) + 1e-20)
    return routes, selected, weights


@pytest.fixture(scope="module")
def executable(tmp_path_factory):
    exe = tmp_path_factory.mktemp("draft") / "routes"
    root = Path(__file__).parents[2]
    subprocess.run([
        "c++", "-std=c++20", "-O2", "-I", root / "hyperflare_recipes/components/tiered_moe_kernel/csrc",
        Path(__file__).with_suffix(".cpp"), "-o", exe,
    ], check=True)
    return exe


@pytest.mark.parametrize("lengths,depth,sparse", [
    ([7], 3, False), ([4, 0, 2, 7], 2, False), ([4, 0, 2, 7], 2, True),
    ([0, 0], 1, False), ([1, 1], 3, False),
])
def test_masked_routes(executable, lengths, depth, sparse):
    offsets, logits, ids, bias = draft_case(lengths, depth, sparse)
    expected, selected, weights = reference(offsets, logits, ids, bias, depth)
    for dtype in (np.float32, np.float64):
        data = [offsets, bias.astype(dtype), logits.astype(dtype), ids]
        result = subprocess.run(
            [executable, str(len(ids)), str(len(lengths)), str(depth), str(np.dtype(dtype).itemsize)],
            input=b"".join(a.tobytes() for a in data), stdout=subprocess.PIPE, check=True,
        )
        picks = np.frombuffer(result.stdout, dtype=np.int32, count=ids.size).reshape(ids.shape)
        values = np.frombuffer(result.stdout, dtype=dtype, offset=ids.nbytes).reshape(2, *ids.shape)
        np.testing.assert_array_equal(picks, expected)
        np.testing.assert_array_equal(values[0], selected)
        np.testing.assert_allclose(values[1], weights, atol=2e-7 if dtype == np.float32 else 4e-16, rtol=0)
        if np.any(weights):
            actual = values[1].astype(np.float64)
            print(lengths, sparse, np.dtype(dtype), "max_abs_err", np.max(np.abs(actual - weights)),
                  "rel_err", np.linalg.norm(actual - weights) / np.linalg.norm(weights),
                  "cosine", np.sum(actual * weights) / (np.linalg.norm(actual) * np.linalg.norm(weights)))
