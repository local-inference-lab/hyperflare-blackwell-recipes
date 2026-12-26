# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Transfer commands selected by learned prediction."""

from contextlib import contextmanager
import os

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from hyperflare_recipes.components.tiered_moe.prefetch import calibration_mode
from tests.components import test_tiered_moe_offload_cuda as harness

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


@contextmanager
def _directory(kernel_mod, *, layer_count, ram_per_layer):
    """Record transfers after initialization on a stream with four persistent slots per layer."""
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    experts, slab = 16, 4096
    total = layer_count * experts
    with torch.cuda.stream(stream):
        control, pool, status, layers, priority, state, _ = harness._alloc_harness(
            device=device, L=layer_count, E=experts, slab_bytes=slab, vram_slots=4 + layer_count * 4,
            s_active=4, ring_capacity=128, completion_slots=512,
        )
    worker = harness._HostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1],
        disk_slabs=torch.zeros((total, slab), dtype=torch.uint8),
        host_pool_bytes=layer_count * ram_per_layer * slab,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(stream):
            kernel_mod.tiered_moe_init(
                *state[:3], layers, priority, *state[3:], status, layer_count, experts, slab, total, total, 4, 4,
            )
        stream.synchronize()
        assert status.item() == 0
        worker.wait_idle()
        start = len(worker.commands_seen)
        commands = []
        with torch.cuda.stream(stream):
            yield device, state, commands
        stream.synchronize()
        worker.wait_idle()
        commands.extend((op, idx) for op, idx, _, _ in worker.commands_seen[start:])
    finally:
        worker.stop()
        control.close()


@pytest.mark.parametrize("policy,near,far,peak,expected", [
    ("adaptive", 4, 0, 5, [7, 8]),
    ("adaptive", 0, 4, 5, [7, 8]),
    ("single-strict", 4, 4, 5, [7]),
    ("single-strict", 0, 4, 5, []),
    ("single-strict", 4, 4, 2, [7]),
    ("single-strict", 4, 4, 1, []),
])
def test_inclusive_ram_prefetch(kernel_mod, policy, near, far, peak, expected):
    """Check the actual commands when either horizon can copy from RAM to VRAM."""
    experts, hidden = 16, 32
    with _directory(kernel_mod, layer_count=1, ram_per_layer=experts) as (device, state, commands):
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        # One token with zero router and feature contributions. The two scores
        # are sigmoid(peak) and sigmoid(peak - 1); sigmoid(1) < 0.85 < sigmoid(2).
        bias = torch.full((experts,), -10.0, dtype=torch.bfloat16, device=device)
        bias[7], bias[8] = peak, peak - 1
        kernel_mod.tiered_moe_embed_prefetch(
            *state, zeros(1, hidden), None, zeros(2, 8, hidden),
            torch.zeros(8 * experts, dtype=torch.float32, device=device),
            zeros(hidden, hidden), zeros(hidden), zeros(experts, hidden), bias,
            zeros(experts, hidden), None,
            0, near, far, 1, 0, 48, 1.0, 1.0, 0.0, calibration_mode(1.0, policy), 0,
        )
    assert commands == [(harness.OPCODE_HOST_TO_DEV, idx) for idx in expected]


@pytest.mark.parametrize("valid,live,expected", [
    (2, None, [7]), (1, None, []), (2, [1.0, 0.12], [7]), (2, [1.0, 0.0], []),
    (None, [0.0, 0.0], []), (None, None, [7]),
])
def test_strict_row_union(kernel_mod, valid, live, expected):
    """Two logits of 0.6 yield about 0.875 together but only 0.81 with a 0.72 draft discount."""
    experts, hidden = 16, 32
    with _directory(kernel_mod, layer_count=1, ram_per_layer=experts) as (device, state, commands):
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        bias = zeros(experts).fill_(-10)
        bias[7] = 0.6
        count = None if valid is None else torch.tensor([valid], dtype=torch.int32, device=device)
        survival = torch.empty(8, device=device)
        kernel_mod.tiered_moe_set_tok_surv(
            state[2], survival, None if live is None else torch.tensor(live, device=device), count,
        )
        kernel_mod.tiered_moe_embed_prefetch(
            *state, zeros(2, hidden), count, zeros(2, 8, hidden),
            torch.zeros(8 * experts, dtype=torch.float32, device=device),
            zeros(hidden, hidden), zeros(hidden), zeros(experts, hidden), bias, zeros(experts, hidden), None,
            0, 4, 0, 2, 0, 48, 1.0, 1.0, 0.0, calibration_mode(1.0, "single-strict"), 0, tok_surv=survival,
        )
    assert commands == [(harness.OPCODE_HOST_TO_DEV, idx) for idx in expected]


@pytest.mark.parametrize("policy,ram_per_layer,peak,near,far", [
    ("adaptive", 16, 5, [7, 8], [14, 15]),
    ("single-strict", 16, 5, [7], []),
    ("single-strict", 16, 2, [7], []),
    ("single-strict", 16, 1, [], []),
    ("adaptive", 8, 5, [7, 8], [14, 15]),
    ("single-strict", 8, 5, [7, 8], [14, 15]),
])
def test_layer_prefetch(kernel_mod, policy, ram_per_layer, peak, near, far):
    """Both layer heads compete for VRAM only when the entire target layer fits in RAM."""
    experts, hidden, rank, attention = 16, 32, 16, 256
    layers, near_layer, far_layer = 5, 2, 4
    with _directory(kernel_mod, layer_count=layers, ram_per_layer=ram_per_layer) as (device, state, commands):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        # Zero projections leave the output biases as logits for one valid token.
        # Recurrent state, depth attention and five residual blocks share weights across layers.
        shared = [
            zeros(hidden, hidden), zeros(hidden, rank), zeros(hidden), zeros(hidden),
            zeros(hidden, 2 * hidden), zeros(hidden), zeros(hidden, 2 * hidden), zeros(hidden),
            zeros(hidden, 2 * hidden), zeros(hidden), zeros(hidden),
            zeros(attention, hidden), zeros(2 * attention, hidden), zeros(hidden, attention),
        ]
        for _ in range(5):
            shared.extend([
                zeros(hidden), zeros(hidden, hidden), zeros(hidden),
                zeros(hidden, hidden), zeros(hidden), zeros(hidden, hidden),
            ])
        near_bias, far_bias = zeros(experts).fill_(-10), zeros(experts).fill_(-10)
        near_bias[7], near_bias[8] = peak, peak - 1
        far_bias[14], far_bias[15] = 5, 4
        logits = zeros(2 * 8 * experts + 4 * 8 * hidden + 2 * 8 * 512, dtype=torch.float32)
        kernel_mod.tiered_moe_predict_shadow_recur_and_issue(
            *state, zeros(1, hidden), torch.tensor([[0, 1]], device=device, dtype=torch.int32),
            torch.full((1, 2), 0.5, device=device, dtype=torch.float32), None,
            zeros(2, 8, hidden), logits, zeros(8, hidden, dtype=torch.float32),
            zeros(layers, 2, 8, attention, dtype=torch.float32),
            shared, zeros(rank, hidden), zeros(hidden, rank), zeros(hidden), zeros(experts, rank),
            zeros(4, hidden), zeros(4, hidden), zeros(experts, hidden), None, zeros(experts, hidden), near_bias,
            0, near_layer, 4,
            zeros(hidden), zeros(hidden), zeros(experts, hidden), None, zeros(experts, hidden), far_bias,
            far_layer, 4, 1, 0, 48, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, calibration_mode(1.0, policy), 0,
        )
        # A missing or misaddressed head must not pass a negative command check.
        assert torch.equal(logits[:experts], near_bias.float())
        assert torch.equal(logits[8 * experts:9 * experts], far_bias.float())
    far_op = harness.OPCODE_HOST_TO_DEV if ram_per_layer == experts else harness.OPCODE_DISK_TO_HOST
    expected = [(harness.OPCODE_HOST_TO_DEV, near_layer * experts + e) for e in near]
    expected.extend((far_op, far_layer * experts + e) for e in far)
    assert commands == expected
