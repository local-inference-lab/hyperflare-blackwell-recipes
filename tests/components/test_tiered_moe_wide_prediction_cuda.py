# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay the recurrent predictor across decode widths."""

import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.prefetch import calibration_mode
from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed
from tests.components import test_tiered_moe_prefetch_cuda as prefetch

kernel_cache_dir = prefetch.kernel_cache_dir
kernel_mod = prefetch.kernel_mod


@pytest.mark.parametrize("width,valid,mask,expected", [
    (9, 9, "both", [9]), (10, 10, "last", [9]), (12, 11, "both", [7]),
    (14, 14, "empty", []), (16, 16, "union", [7]), (16, 15, "union", []),
    (16, 16, "absent", [9]), (16, 0, "both", []),
])
def test_strict_command_across_tiles(kernel_mod, width, valid, mask, expected):
    """One near transfer wins across both tiles, even with both horizons enabled."""
    experts, hidden = 16, 32
    with prefetch._directory(kernel_mod, layer_count=1, ram_per_layer=experts) as (device, state, commands):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        emb, router = zeros(width, hidden), zeros(experts, hidden)
        router[7, 0] = router[9, 1] = 1
        # With top-1 margin, the peak's logit after calibration is peak/2 - 5.
        # sigmoid(0.625) < 0.85, but two such rows give a union above 0.85.
        if mask == "union":
            emb[0, 0] = emb[-1, 0] = 11.25
        else:
            emb[0, 0], emb[-1, 1] = (22 if mask == "last" else 14), 18
        live = zeros(width, dtype=torch.float32)
        if mask != "empty":
            live[-1] = 0.12
            if mask != "last":
                live[0] = 1
        nv = torch.tensor([valid], dtype=torch.int32, device=device)
        survival = zeros(16, dtype=torch.float32).fill_(1)
        kernel_mod.tiered_moe_set_tok_surv(state[2], survival, None if mask == "absent" else live, nv)
        kernel_mod.tiered_moe_embed_prefetch(
            *state, emb, nv, zeros(2, 16, hidden), zeros(16 * experts, dtype=torch.float32),
            zeros(hidden, hidden), zeros(hidden), zeros(experts, hidden), zeros(experts), router, None,
            0, 4, 4, 2, 0, 48, 1.0, 1.0, -5.0, calibration_mode(1.0, "single-strict"), 1,
            tok_surv=survival,
        )
        kernel_mod.tiered_moe_set_tok_surv(state[2], survival, live[:8], None)
        assert torch.equal(survival[:8], live[:8]) and not survival[8:].any()
    assert commands == [(prefetch.harness.OPCODE_HOST_TO_DEV, idx) for idx in expected]


@pytest.mark.parametrize("int8", [False, True])
def test_embedding_scores_across_tiles(kernel_mod, int8):
    experts, hidden, rank = 16, 64, 32
    with prefetch._directory(kernel_mod, layer_count=1, ram_per_layer=experts) as (device, state, commands):
        rng = torch.Generator(device=device).manual_seed(385)

        def values(*shape):
            return (torch.randn(shape, generator=rng, device=device) * 0.1).bfloat16()

        emb, ctx = values(16, hidden), values(16, hidden)
        fc = values(rank, hidden), values(rank), values(experts, rank), values(experts)
        ctx_weight = values(rank, hidden)
        router = values(experts, hidden)
        if int8:
            router = quantize_rowwise_int8_packed(router)

        def scores(first, rows, live):
            features = torch.empty((2, rows, rank), device=device, dtype=torch.bfloat16)
            out = torch.full((rows, experts), float("nan"), device=device, dtype=torch.float32)
            span = slice(first, first + rows)
            count = torch.tensor([live], device=device, dtype=torch.int32)
            kernel_mod.tiered_moe_embed_prefetch(
                *state, emb[span], count, features, out, *fc, router, None,
                0, 0, 0, 2, 0, 48, 0.8, 1.0, 0.0, 0, 0,
                ctx_in=ctx[span], fc1_ctx_w=ctx_weight, gamma_ctx=0.4,
            )
            assert torch.isfinite(out[:live]).all() and torch.isnan(out[live:]).all()
            return out[:live]

        expected = torch.cat([scores(first, 8, 8) for first in (0, 8)])
        assert not torch.equal(expected[:8], expected[8:])
        for valid in (16, 12, 9, 8, 7, 0):
            torch.testing.assert_close(scores(0, 16, valid), expected[:valid], rtol=0, atol=0)
    assert not commands


@pytest.mark.parametrize("width,int8", [(9, False), (9, True), (10, True), (12, False), (14, True), (16, True)])
def test_prediction_history_across_tiles(kernel_mod, width, int8):
    """Compare both heads, recurrent state and all depth slots to independent eight-row calls."""
    steps = [(width, live) for live in (width, 8, width - 1, 0)]
    _check_prediction_history(kernel_mod, int8, steps, reset=True)


def test_prediction_history_across_replays(kernel_mod):
    """Keep both histories across 16 → 7 → 9 live rows, with and without graph padding."""
    steps = [(16, 16), (16, 7), (16, 9), (16, 16), (7, 7), (9, 9)]
    _check_prediction_history(kernel_mod, True, steps, reset=False)


def _check_prediction_history(kernel_mod, int8, steps, *, reset):
    width = max(size for size, _ in steps)
    layers, experts, hidden, dim, attn = 5, 16, 64, 32, 256
    with prefetch._directory(kernel_mod, layer_count=layers, ram_per_layer=experts) as (device, state, commands):
        rng = torch.Generator(device=device).manual_seed(632)

        def values(*shape):
            return (torch.randn(shape, generator=rng, device=device) * 0.1).bfloat16()

        def matrix(*shape):
            weight = values(*shape)
            return quantize_rowwise_int8_packed(weight) if int8 else weight

        shared = [
            matrix(dim, hidden), matrix(dim, dim), values(dim), values(dim),
            matrix(dim, 2 * dim), values(dim), matrix(dim, 2 * dim), values(dim),
            matrix(dim, 2 * dim), values(dim), values(dim),
            matrix(attn, dim), matrix(2 * attn, dim), matrix(dim, attn),
        ]
        for _ in range(5):
            shared.extend([
                values(dim), matrix(dim, dim), values(dim), matrix(dim, dim), values(dim), matrix(dim, dim),
            ])
        ctx = values(width, hidden)
        ctx_params = [
            values(hidden), values(dim, hidden), values(dim), values(dim, dim), values(dim), values(dim), None,
        ]
        projection = [
            matrix(dim, hidden), matrix(dim, dim), values(dim), matrix(experts, dim),
            values(4, dim), values(4, dim),
        ]
        near = [matrix(experts, hidden), None, matrix(experts, dim), values(experts)]
        far = [values(dim), values(dim), matrix(experts, hidden), None, matrix(experts, dim), values(experts)]
        inputs = [values(width, hidden) for _ in range(2)]
        ids = torch.randint(experts, (width, 6), device=device, dtype=torch.int32, generator=rng)
        weights = torch.rand(width, 6, device=device, generator=rng).softmax(dim=1)

        def buffers(cap):
            return (
                torch.zeros((2, cap, dim), dtype=torch.bfloat16, device=device),
                torch.zeros(2 * cap * experts + 4 * 8 * dim + 2 * 8 * 512 + int(cap > 8), device=device),
                torch.zeros((cap, dim), device=device),
                torch.zeros((cap // 8 * (layers + 1), 2, 8, attn), device=device),
            )

        confidence = torch.linspace(0.1, 1.0, width, device=device)

        def predict(out, rows, nv, survival=None):
            if survival is not None:
                kernel_mod.tiered_moe_set_tok_surv(state[2], survival, confidence[rows], nv)
            kernel_mod.tiered_moe_shadow_init_ctx(
                state[0], state[2], ctx[rows], nv, *out[1:], *ctx_params, shared[10], shared[12],
                1, ctx[rows].shape[0],
            )
            for layer, source in enumerate(inputs):
                # Score both horizons. Negative calibration offsets suppress all transfers.
                kernel_mod.tiered_moe_predict_shadow_recur_and_issue(
                    *state, source[rows], ids[rows], weights[rows], nv, *out, shared, *projection,
                    *near, layer, layer + 1, 4, *far, layer + 3, 4,
                    2, 0, 48, 1.0, 1.0, 1.0, 1.0, -100.0, 1.0, -100.0,
                    calibration_mode(1.0, "single-strict"), 0,
                    kv_slot_offset=1, start_slot=0, run_l0_gru=int(layer == 0), tok_surv=survival,
                )

        wide = buffers(16)
        survival = None if reset else torch.zeros(16, device=device)
        nv = torch.tensor([width], device=device, dtype=torch.int32)
        graphs = {}
        for size in dict.fromkeys(size for size, _ in steps):
            nv.fill_(size)
            predict(wide, slice(size), nv, survival)
            graphs[size] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[size], stream=torch.cuda.current_stream()):
                predict(wide, slice(size), nv, survival)

        for size, live in steps:
            if reset:
                for tensor in wide:
                    tensor.zero_()
            else:
                # Reusing the same inputs would hide stale results when a row becomes live again.
                for tensor in (ctx, *inputs):
                    tensor.copy_(values(*tensor.shape))
            expected_state, expected_kv = wide[2].clone(), wide[3].clone()
            nv.fill_(live)
            graphs[size].replay()
            if survival is not None:
                assert torch.equal(survival[:live], confidence[:live]) and not survival[live:].any()
            for bank, first in enumerate(range(0, size, 8)):
                count = max(0, min(live - first, 8))
                ref = buffers(8)
                predict(ref, slice(first, min(first + 8, size)), torch.full_like(nv, count))
                # Only live rows may overwrite their history, even if a whole bank is inactive.
                expected_state[first:first + count].copy_(ref[2][:count])
                slots = slice(bank * (layers + 1), (bank + 1) * (layers + 1))
                expected_kv[slots, :, :count].copy_(ref[3][:, :, :count])
                scores = wide[1][:2 * 16 * experts].view(2, 16, experts)[:, first:first + count]
                expected = ref[1][:2 * 8 * experts].view(2, 8, experts)[:, :count]
                if count:
                    assert expected.abs().sum(dim=(1, 2)).min() > 0
                torch.testing.assert_close(scores, expected, rtol=0, atol=0)
            torch.testing.assert_close(wide[2], expected_state, rtol=0, atol=0)
            torch.testing.assert_close(wide[3], expected_kv, rtol=0, atol=0)
    assert not commands
