# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Ling-3.3 DCP candidate filtering, LSE merges, and MLA/decoder guards."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.ling33.dcp import (
    ContextShards,
    combine_dcp_attention,
    expand_selected_pools_to_local_slots,
    merge_dcp_candidates,
    merge_two_attention_lse,
    split_selected_blocks_and_tail,
)
from hyperflare_recipes.recipes.ling33.decoder import PreparedLingDecoder
from hyperflare_recipes.recipes.ling33.mla import PreparedLingMLA


def test_merge_dcp_candidates_ignores_nonfinite_scores_before_topk() -> None:
    """+inf, -inf, and NaN scores must not consume top-k slots and evict valid pools."""
    pools = torch.tensor(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, -1, 33],
        ],
        dtype=torch.int32,
    )
    scores = torch.tensor(
        [
            [float("inf"), 9.0, 8.0, 1.0],
            [float("nan"), 4.0, float("-inf"), 7.0],
            [float("nan"), float("inf"), 100.0, float("-inf")],
        ],
        dtype=torch.float32,
    )
    merged = merge_dcp_candidates(pools, scores, topk=2)
    assert merged.dtype == torch.int32
    assert merged[0].tolist() == [11, 12]
    assert merged[1].tolist() == [23, 21]
    assert merged[2].tolist() == [-1, -1]


@pytest.mark.parametrize("lse_base2", [False, True])
def test_merge_two_attention_lse_handles_finite_pos_inf_nan_and_mixed_heads(
    lse_base2: bool,
) -> None:
    """Pairwise LSE merge handles unequal finite weights, +inf winners, NaN isolation, and mixed heads."""
    # Shape: [rows=5, heads=2, dim=2]
    out_a = torch.tensor(
        [
            [[0.0, 0.0], [2.0, 4.0]],  # h0: unequal finite (0 vs 2); h1: finite vs +inf
            [
                [6.0, 8.0],
                [float("nan"), float("inf")],
            ],  # h0: +inf/+inf; h1: contaminated finite vs +inf
            [
                [float("nan"), float("nan")],
                [1.0, 3.0],
            ],  # h0: NaN vs 500; h1: -1000 vs 0 (underflow)
            [[1.0, 3.0], [float("nan"), 9.0]],  # h0: -inf/-inf; h1: all-NaN
            [[4.0, 6.0], [2.0, 2.0]],  # h0: +inf vs finite; h1: equal finite
        ],
        dtype=torch.float32,
    )
    out_b = torch.tensor(
        [
            [[10.0, 20.0], [8.0, 10.0]],
            [[10.0, 12.0], [3.0, 5.0]],
            [[5.0, 7.0], [9.0, 11.0]],
            [[9.0, 11.0], [float("inf"), 0.0]],
            [[float("nan"), 1.0], [6.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    lse_a = torch.tensor(
        [
            [0.0, 0.0],
            [float("inf"), 10.0],
            [float("nan"), -1000.0],
            [float("-inf"), float("nan")],
            [float("inf"), 1.0],
        ],
        dtype=torch.float32,
    )
    lse_b = torch.tensor(
        [
            [2.0, float("inf")],
            [float("inf"), float("inf")],
            [500.0, 0.0],
            [float("-inf"), float("nan")],
            [5.0, 1.0],
        ],
        dtype=torch.float32,
    )

    merged_out, merged_lse = merge_two_attention_lse(
        out_a, lse_a, out_b, lse_b, lse_base2=lse_base2
    )
    assert torch.isfinite(merged_out).all()

    # Row 0, Head 0: unequal finite LSEs 0 and 2.
    if lse_base2:
        expected_w = 4.0 / 5.0
        expected_lse = math.log2(5.0)
    else:
        e2 = math.exp(2.0)
        expected_w = e2 / (1.0 + e2)
        expected_lse = math.log(1.0 + e2)
    assert torch.allclose(
        merged_out[0, 0],
        torch.tensor([10.0 * expected_w, 20.0 * expected_w]),
        atol=1e-5,
    )
    assert math.isclose(float(merged_lse[0, 0].item()), expected_lse, rel_tol=1e-5)

    # Row 0, Head 1: finite vs +inf -> +inf wins.
    assert torch.allclose(merged_out[0, 1], out_b[0, 1])
    assert torch.isposinf(merged_lse[0, 1])

    # Row 1: +inf vs +inf average; contaminated finite output masked out by +inf winner.
    assert torch.allclose(merged_out[1, 0], 0.5 * (out_a[1, 0] + out_b[1, 0]))
    assert torch.isposinf(merged_lse[1, 0])
    assert torch.allclose(merged_out[1, 1], out_b[1, 1])
    assert torch.isposinf(merged_lse[1, 1])

    # Row 2: NaN isolated against large finite LSE 500; -1000 underflow vs 0 selects out_b.
    assert torch.allclose(merged_out[2, 0], out_b[2, 0])
    assert torch.allclose(merged_lse[2, 0], lse_b[2, 0])
    assert torch.allclose(merged_out[2, 1], out_b[2, 1])
    assert torch.allclose(merged_lse[2, 1], lse_b[2, 1])

    # Row 3: all -inf and all NaN -> zero output, -inf LSE.
    assert (merged_out[3] == 0.0).all()
    assert torch.isneginf(merged_lse[3]).all()

    # Row 4: +inf wins over finite with NaN output; equal finite averages cleanly.
    assert torch.allclose(merged_out[4, 0], out_a[4, 0])
    assert torch.isposinf(merged_lse[4, 0])
    assert torch.allclose(merged_out[4, 1], 0.5 * (out_a[4, 1] + out_b[4, 1]))


@pytest.mark.parametrize("lse_base2", [False, True])
def test_combine_dcp_attention_handles_finite_pos_inf_nan_and_mixed_heads(
    lse_base2: bool,
) -> None:
    """DCP combine handles unequal finite weights, +inf winners, NaN isolation, and mixed heads."""
    # Shape: [W=3, rows=4, heads=2, dim=2]
    partials = torch.tensor(
        [
            [
                [[0.0, 0.0], [2.0, 4.0]],
                [[6.0, 8.0], [float("nan"), float("inf")]],
                [[float("nan"), float("nan")], [1.0, 2.0]],
                [[1.0, 2.0], [float("nan"), 0.0]],
            ],
            [
                [[10.0, 20.0], [8.0, 10.0]],
                [[10.0, 12.0], [5.0, 7.0]],
                [[5.0, 7.0], [9.0, 11.0]],
                [[3.0, 4.0], [float("inf"), 1.0]],
            ],
            [
                [[0.0, 0.0], [100.0, 200.0]],
                [[1.0, 1.0], [2.0, 3.0]],
                [[float("nan"), 9.0], [4.0, 5.0]],
                [[5.0, 6.0], [0.0, 0.0]],
            ],
        ],
        dtype=torch.float32,
    )
    lses = torch.tensor(
        [
            [
                [0.0, 0.0],
                [float("inf"), 10.0],
                [float("nan"), -1000.0],
                [float("-inf"), float("nan")],
            ],
            [
                [2.0, float("inf")],
                [float("inf"), float("inf")],
                [500.0, 0.0],
                [float("-inf"), float("nan")],
            ],
            [
                [float("-inf"), 10.0],
                [0.0, 1.0],
                [float("-inf"), -1000.0],
                [float("-inf"), float("-inf")],
            ],
        ],
        dtype=torch.float32,
    )
    combined = combine_dcp_attention(partials, lses, lse_base2=lse_base2)
    assert torch.isfinite(combined).all()

    expected_w = 4.0 / 5.0 if lse_base2 else math.exp(2.0) / (1.0 + math.exp(2.0))
    assert torch.allclose(
        combined[0, 0], torch.tensor([10.0 * expected_w, 20.0 * expected_w]), atol=1e-5
    )
    assert torch.allclose(combined[0, 1], partials[1, 0, 1])
    assert torch.allclose(combined[1, 0], 0.5 * (partials[0, 1, 0] + partials[1, 1, 0]))
    assert torch.allclose(combined[1, 1], partials[1, 1, 1])
    assert torch.allclose(combined[2, 0], partials[1, 2, 0])
    assert torch.allclose(combined[2, 1], partials[1, 2, 1])
    assert (combined[3] == 0.0).all()


@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1)])
def test_expand_and_split_selected_pools_reject_negative_and_oob_pools(
    world: int, rank: int
) -> None:
    """Invalid eff_pools (-1 or out-of-range pools owned by the rank) map strictly to -1 slots."""
    shards = (
        ContextShards(rank=0, world=1)
        if world == 1
        else ContextShards(
            rank=rank, world=world, index=torch.tensor([rank], dtype=torch.int64)
        )
    )
    tables = torch.arange(8, dtype=torch.int32).view(2, 4)
    # pos=42 -> complete_blocks=10 (pools 0..9), tail tokens 40..42 (pool 10).
    # Include an out-of-range pool owned by the tested rank (98 for rank 0, 99 for rank 1).
    oob_owned_pool = 98 + rank
    positions = torch.tensor([42, -1], dtype=torch.int64)
    requests = torch.tensor([0, 1], dtype=torch.int32)
    selected_pools = torch.tensor(
        [[0, -1, 1, oob_owned_pool], [0, 1, -1, 2]], dtype=torch.int32
    )

    slots, counts = expand_selected_pools_to_local_slots(
        selected_pools, positions, tables, shards, pool_topk=4, requests=requests
    )
    blk_slots, blk_counts, tail_slots, tail_valid = split_selected_blocks_and_tail(
        selected_pools, positions, tables, shards, pool_topk=4, requests=requests
    )

    expected_blk = [
        tok
        for pool in (0, 1)
        for tok in range(pool * 4, pool * 4 + 4)
        if (tok // 4) % world == rank
    ]
    expected_tail = [tok for tok in (40, 41, 42) if (tok // 4) % world == rank]
    expected_all_slots = [
        int(
            shards.token_slots(
                torch.tensor([tok], dtype=torch.int64),
                tables,
                requests=torch.tensor([0], dtype=torch.int32),
            ).item()
        )
        for tok in expected_blk + expected_tail
    ]
    expected_blk_slots = [
        int(
            shards.token_slots(
                torch.tensor([tok], dtype=torch.int64),
                tables,
                requests=torch.tensor([0], dtype=torch.int32),
            ).item()
        )
        for tok in expected_blk
    ]

    assert int(counts[0].item()) == len(expected_all_slots)
    assert slots[0, : len(expected_all_slots)].tolist() == expected_all_slots
    assert (slots[0, len(expected_all_slots) :] == -1).all()
    assert int(counts[1].item()) == 0 and (slots[1] == -1).all()

    assert int(blk_counts[0].item()) == len(expected_blk_slots)
    assert blk_slots[0, : len(expected_blk_slots)].tolist() == expected_blk_slots
    assert (blk_slots[0, len(expected_blk_slots) :] == -1).all()
    assert int(blk_counts[1].item()) == 0 and (blk_slots[1] == -1).all()
    assert int(tail_valid[0].sum().item()) == len(expected_tail)
    assert int(tail_valid[1].sum().item()) == 0 and (tail_slots[1] == -1).all()


def test_prepared_ling_mla_rejects_explicit_return_lse_false_when_required() -> None:
    """PreparedLingMLA fails fast when falsy return_lse conflicts with prefill or DCP."""
    stub_weights = SimpleNamespace(
        w_kc=torch.empty((4, 1, 1)),
        q_a_layernorm=torch.empty((8,)),
    )
    for mode, dcp, shards, flag in (
        ("prefill", None, ContextShards(rank=0, world=1), False),
        ("prefill", None, ContextShards(rank=0, world=1), 0),
        (
            "decode",
            SimpleNamespace(heads=object(), candidates=None, shards=None),
            ContextShards(rank=0, world=2, index=torch.tensor([0], dtype=torch.int64)),
            False,
        ),
    ):
        with pytest.raises(ValueError, match="requires return_lse=True"):
            PreparedLingMLA(
                weights=stub_weights,  # type: ignore[arg-type]
                source=torch.empty((2, 16)),
                state=SimpleNamespace(),  # type: ignore[arg-type]
                metadata=SimpleNamespace(),  # type: ignore[arg-type]
                rotary=SimpleNamespace(),  # type: ignore[arg-type]
                mode=mode,
                shards=shards,
                dcp=dcp,
                return_lse=flag,  # type: ignore[arg-type]
                session=None,
                name="test.mla",
            )


def test_prepared_ling_decoder_call_fails_before_running_layers_when_non_sampling() -> (
    None
):
    """PreparedLingDecoder.__call__ on sample=False raises before invoking forward_hidden."""
    called = False

    def _boom(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("forward_hidden must not execute when head is None")

    dec = object.__new__(PreparedLingDecoder)
    dec.head = None
    dec.forward_hidden = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="non-sampling decoder"):
        dec(
            torch.tensor([1], dtype=torch.int64),
            SimpleNamespace(),  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
        )
    assert called is False
