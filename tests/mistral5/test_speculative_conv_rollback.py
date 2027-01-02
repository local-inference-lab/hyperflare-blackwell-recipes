# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, offline SM120 Triton compile, and CUDA parity tests for Mistral 5 short-conv speculative rollback."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5 import speculative_state as m5_spec
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import Mistral5Metadata
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.speculative_state import (
    GDP_CONV_STATE_LEN,
    ConvSpeculativeState,
    _commit_conv_history_32l_kernel,
    _rollback_conv_tail_32l_kernel,
    _snapshot_conv_history_32l_kernel,
)
from ignition.components.capacity import request_capacity, speculative_shapes
from ignition.components.sampling import RUNNING, DeviceRequestState


def _tiny_mistral5_config() -> Mistral5Config:
    """Build a minimal 3-layer (1 GDP + 1 Sparse MQA + 1 MoE) Mistral5Config with MTP."""
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 3,
            "head_dim": 128,
            "hidden_dim": 512,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 1024,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": 64,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )


def _reference_conv_tail_round(
    conv_state: torch.Tensor,
    raw_inputs: torch.Tensor,
    *,
    state_slot_ids: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    state_is_fresh: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: int,
    max_width: int,
    null_slot: int,
    tail_only: bool,
    initial_snapshot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate snapshot -> b12x.sequence.short_conv -> rollback_speculative_tail on CPU.

    Matches the exact read/write contract of ``_snapshot_conv_history_32l_kernel``,
    ``b12x.sequence.short_conv`` (``num_accepted_tokens=1``), and
    ``_rollback_conv_tail_32l_kernel``.
    """
    num_layers, _slots, conv_dim, state_cols = conv_state.shape
    state = conv_state.clone()
    snap = initial_snapshot.clone()
    snap_len = 1 if tail_only else GDP_CONV_STATE_LEN
    assert snap.shape == (num_layers, state_slot_ids.numel(), snap_len, conv_dim)

    # 1. Pre-verify snapshot_history(initial_state_indices, num_seqs).
    for layer in range(num_layers):
        for row in range(num_seqs):
            slot = int(initial_state_indices[row].item())
            if slot < 0 or slot == null_slot:
                snap[layer, row].zero_()
            else:
                snap[layer, row, :snap_len].copy_(state[layer, slot, :, :snap_len].transpose(0, 1))

    # 2. b12x.sequence.short_conv speculative verify (num_accepted_tokens=1 => rollback=0).
    for layer in range(num_layers):
        for row in range(num_seqs):
            slot = int(state_slot_ids[row].item())
            if slot < 0:
                continue
            fresh = bool(state_is_fresh[row].item())
            if fresh:
                h1 = torch.zeros((conv_dim,), dtype=torch.bfloat16)
                h2 = torch.zeros((conv_dim,), dtype=torch.bfloat16)
            else:
                h1 = state[layer, slot, :, 1].clone()
                h2 = state[layer, slot, :, 2].clone()
            state[layer, slot, :, 0].copy_(h1)
            state[layer, slot, :, 1].copy_(h2)
            for step in range(max_width):
                state[layer, slot, :, 2 + step].copy_(raw_inputs[layer, row, step])

    # 3. Post-verify rollback_speculative_tail(state_slot_ids, accepted_lens, num_seqs, final_state_indices).
    for layer in range(num_layers):
        for row in range(num_seqs):
            src_slot = int(state_slot_ids[row].item())
            dst_slot = int(final_state_indices[row].item())
            if src_slot < 0 or dst_slot < 0 or src_slot == null_slot or dst_slot == null_slot:
                continue
            k = max(0, min(int(accepted_lens[row].item()), max_width))
            if k == 1 and src_slot == dst_slot:
                continue
            if k == 0:
                if tail_only:
                    v0 = snap[layer, row, 0].clone()
                    v1 = state[layer, src_slot, :, 0].clone()
                    v2 = state[layer, src_slot, :, 1].clone()
                else:
                    v0 = snap[layer, row, 0].clone()
                    v1 = snap[layer, row, 1].clone()
                    v2 = snap[layer, row, 2].clone()
            else:
                shift = k - 1
                v0 = state[layer, src_slot, :, shift].clone()
                v1 = state[layer, src_slot, :, shift + 1].clone()
                v2 = state[layer, src_slot, :, shift + 2].clone()
            state[layer, dst_slot, :, 0].copy_(v0)
            state[layer, dst_slot, :, 1].copy_(v1)
            state[layer, dst_slot, :, 2].copy_(v2)
    return state, snap


# ---------------------------------------------------------------------------
# 1. CPU tests: tail_only=True contract, exact semantics, and batch_limit grid
# ---------------------------------------------------------------------------


def test_conv_speculative_state_tail_only_shape_validation_and_grid_cpu(monkeypatch) -> None:
    """tail_only=True allocates a 3x smaller h0-only snapshot and launches 3D batch_limit grids."""
    prepared: list[tuple[str, tuple[int, int, int], dict[str, object]]] = []
    launched: list[tuple[str, tuple[int, int, int], dict[str, object]]] = []

    def _fake_prepare_triton(kernel, args, grid, **opts):
        name = getattr(kernel, "__name__", str(kernel))
        prepared.append((name, tuple(grid), dict(opts)))
        return SimpleNamespace(compiled=f"compiled:{name}")

    def _fake_launch_triton(kernel, compiled, args, grid, **opts):
        launched.append((str(compiled), tuple(grid), dict(opts)))

    monkeypatch.setattr(m5_spec, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(m5_spec, "launch_triton", _fake_launch_triton)

    # tail_only=True forbids allocate_verify_inputs=True.
    with pytest.raises(ValueError, match="allocate_verify_inputs=False"):
        ConvSpeculativeState(
            num_layers=4,
            max_seqs=8,
            conv_dim=512,
            device="cpu",
            allocate_verify_inputs=True,
            tail_only=True,
        )

    full = ConvSpeculativeState(
        num_layers=4,
        max_seqs=8,
        conv_dim=512,
        device="cpu",
        max_width=4,
        null_state_index=0,
        allocate_verify_inputs=False,
        tail_only=False,
    )
    tail = ConvSpeculativeState(
        num_layers=4,
        max_seqs=8,
        conv_dim=512,
        device="cpu",
        max_width=4,
        null_state_index=0,
        allocate_verify_inputs=False,
        tail_only=True,
    )
    assert full.snapshot.shape == (4, 8, 3, 512)
    assert tail.snapshot.shape == (4, 8, 1, 512)
    assert full.snapshot.nbytes == 3 * tail.snapshot.nbytes

    # External shared snapshot views work with tail_only=True and reject mismatched shapes.
    shared_h0 = torch.zeros((4, 8, 1, 512), dtype=torch.bfloat16)
    tail_view = ConvSpeculativeState(
        num_layers=4,
        max_seqs=4,
        conv_dim=512,
        device="cpu",
        max_width=4,
        null_state_index=0,
        allocate_verify_inputs=False,
        snapshot=shared_h0[:, :4],
        tail_only=True,
    )
    assert tail_view.snapshot.data_ptr() == shared_h0.data_ptr()
    assert tail_view.snapshot.shape == (4, 4, 1, 512)
    with pytest.raises(ValueError, match="snapshot must be BF16"):
        ConvSpeculativeState(
            num_layers=4,
            max_seqs=4,
            conv_dim=512,
            device="cpu",
            max_width=4,
            null_state_index=0,
            allocate_verify_inputs=False,
            snapshot=torch.zeros((4, 4, 3, 512), dtype=torch.bfloat16),
            tail_only=True,
        )

    # tail_only=True rejects non-speculative 3-column conv_state caches.
    narrow_conv = [torch.zeros((4, 512, 3), dtype=torch.bfloat16) for _ in range(4)]
    with pytest.raises(ValueError, match="tail_only=True requires conv_state cols"):
        tail.bind_conv_states(narrow_conv, index_dtype=torch.int64)

    # Binding contiguous [slots, conv_dim, 6] selects coalesced snapshot and 2D rollback opts.
    tail_conv = [torch.zeros((4, 512, 6), dtype=torch.bfloat16) for _ in range(4)]
    tail.bind_conv_states(tail_conv, index_dtype=torch.int64)
    assert len(prepared) == 2
    snap_name, snap_grid, snap_opts = prepared[0]
    rb_name, rb_grid, rb_opts = prepared[1]
    assert snap_name == "_snapshot_conv_history_32l_kernel"
    assert snap_grid == (triton.cdiv(512 * 6, 1024), 8, 4)
    assert snap_opts["SNAP_LEN"] == 1
    assert snap_opts["STATE_COLS"] == 6
    assert snap_opts["POS_STRIDE"] == 1
    assert snap_opts["CHAN_STRIDE"] == 6
    assert rb_name == "_rollback_conv_tail_32l_kernel"
    assert rb_grid == (triton.cdiv(512, 128), 8, 4)
    assert rb_opts["TAIL_ONLY"] is True
    assert rb_opts["BLOCK_C"] == 128

    slots = torch.tensor([1, 2], dtype=torch.int64)
    accepted = torch.tensor([2, 0], dtype=torch.int32)
    num_seqs = torch.tensor([2], dtype=torch.int32)
    tail.snapshot_history(slots, num_seqs, batch_limit=2)
    tail.rollback_speculative_tail(slots, accepted, num_seqs, batch_limit=2)
    assert launched == [
        ("compiled:_snapshot_conv_history_32l_kernel", (triton.cdiv(512 * 6, 1024), 2, 4), snap_opts),
        ("compiled:_rollback_conv_tail_32l_kernel", (triton.cdiv(512, 128), 2, 4), rb_opts),
    ]

    # Out-of-range batch_limit fails closed.
    for bad in (0, -1, 9):
        with pytest.raises(ValueError, match="batch_limit"):
            tail.snapshot_history(slots, num_seqs, batch_limit=bad)
        with pytest.raises(ValueError, match="batch_limit"):
            tail.rollback_speculative_tail(slots, accepted, num_seqs, batch_limit=bad)


@pytest.mark.parametrize("max_width", [4, 8])
def test_tail_only_matches_full_snapshot_across_is_fresh_and_all_k_cpu(max_width: int) -> None:
    """h0-only tail_only rollback matches full 3-col rollback and serial reference for k in 0..max_width and is_fresh=True."""
    gen = torch.Generator().manual_seed(202604 + max_width)
    num_layers = 2
    conv_dim = 19
    state_cols = GDP_CONV_STATE_LEN + (max_width - 1)
    # Rows cover: fresh + k in 0..max_width, continuing + k in 0..max_width, inactive row, and out-of-place dst != src.
    rows = 2 * (max_width + 1) + 2
    num_slots = rows + 4

    base_state = torch.randn((num_layers, num_slots, conv_dim, state_cols), generator=gen).to(torch.bfloat16)
    raw_inputs = torch.randn((num_layers, rows, max_width, conv_dim), generator=gen).to(torch.bfloat16)

    state_slot_ids = torch.full((rows,), -1, dtype=torch.int64)
    initial_state_indices = torch.zeros((rows,), dtype=torch.int64)
    final_state_indices = torch.zeros((rows,), dtype=torch.int64)
    state_is_fresh = torch.zeros((rows,), dtype=torch.bool)
    accepted_lens = torch.zeros((rows,), dtype=torch.int32)

    # First (max_width + 1) rows: fresh requests whose physical slots start with non-zero stale garbage.
    for k in range(max_width + 1):
        slot = 1 + k
        state_slot_ids[k] = slot
        initial_state_indices[k] = 0  # NULL_SLOT because is_fresh=True
        final_state_indices[k] = slot
        state_is_fresh[k] = True
        accepted_lens[k] = k

    # Next (max_width + 1) rows: continuing requests with real history [h0, h1, h2].
    off = max_width + 1
    for k in range(max_width + 1):
        slot = 1 + off + k
        state_slot_ids[off + k] = slot
        initial_state_indices[off + k] = slot
        final_state_indices[off + k] = slot
        state_is_fresh[off + k] = False
        accepted_lens[off + k] = k

    # Out-of-place rollback row (k=0, continuing, src != dst).
    oop_row = 2 * (max_width + 1)
    state_slot_ids[oop_row] = 1 + oop_row
    initial_state_indices[oop_row] = 1 + oop_row
    final_state_indices[oop_row] = 2 + oop_row
    state_is_fresh[oop_row] = False
    accepted_lens[oop_row] = 0

    # Inactive trailing row (state_slot_ids=-1, final=0).
    inactive_row = oop_row + 1
    state_slot_ids[inactive_row] = -1
    initial_state_indices[inactive_row] = 0
    final_state_indices[inactive_row] = 0
    state_is_fresh[inactive_row] = True
    accepted_lens[inactive_row] = max_width

    # Pre-poison snapshots with non-zero values to verify fresh rows clear stale snapshot entries.
    stale_full_snap = torch.full((num_layers, rows, GDP_CONV_STATE_LEN, conv_dim), 7.5, dtype=torch.bfloat16)
    stale_tail_snap = torch.full((num_layers, rows, 1, conv_dim), 7.5, dtype=torch.bfloat16)

    out_full, snap_full = _reference_conv_tail_round(
        base_state,
        raw_inputs,
        state_slot_ids=state_slot_ids,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        state_is_fresh=state_is_fresh,
        accepted_lens=accepted_lens,
        num_seqs=rows,
        max_width=max_width,
        null_slot=0,
        tail_only=False,
        initial_snapshot=stale_full_snap,
    )
    out_tail, snap_tail = _reference_conv_tail_round(
        base_state,
        raw_inputs,
        state_slot_ids=state_slot_ids,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        state_is_fresh=state_is_fresh,
        accepted_lens=accepted_lens,
        num_seqs=rows,
        max_width=max_width,
        null_slot=0,
        tail_only=True,
        initial_snapshot=stale_tail_snap,
    )

    assert torch.equal(out_tail[:, :, :, :GDP_CONV_STATE_LEN], out_full[:, :, :, :GDP_CONV_STATE_LEN])
    assert torch.equal(snap_tail[:, :, 0, :], snap_full[:, :, 0, :])

    # Verify exact serial history for every active row (fresh and continuing).
    for row in range(rows):
        dst = int(final_state_indices[row].item())
        src = int(state_slot_ids[row].item())
        if src < 0 or dst <= 0:
            continue
        k = int(accepted_lens[row].item())
        for layer in range(num_layers):
            init_hist = (
                torch.zeros((conv_dim, GDP_CONV_STATE_LEN), dtype=torch.bfloat16)
                if bool(state_is_fresh[row].item())
                else base_state[layer, src, :, :GDP_CONV_STATE_LEN]
            )
            stream = torch.cat((init_hist, raw_inputs[layer, row, :max_width].transpose(0, 1)), dim=1)
            expected = stream[:, k : k + GDP_CONV_STATE_LEN]
            assert torch.equal(out_tail[layer, dst, :, :GDP_CONV_STATE_LEN], expected)

    # Null slot 0 and unscheduled sentinel slot stay bitwise untouched.
    assert torch.equal(out_tail[:, 0], base_state[:, 0])
    assert torch.equal(out_tail[:, -1], base_state[:, -1])


# ---------------------------------------------------------------------------
# 2. CPU test: shared ConvSpeculativeState across decode batch capacities
# ---------------------------------------------------------------------------


def test_speculative_context_shares_single_conv_state_across_batch_capacities_cpu(monkeypatch) -> None:
    """_SpeculativeContext.conv_state_for_batch allocates one max_conv_batch tail_only state shared by all capacities."""
    _SpeculativeContext = m5_bootstrap._SpeculativeContext
    cfg = _tiny_mistral5_config()
    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=4, device="cpu", speculative_tokens=3, include_mtp=True)

    compile_calls: list[str] = []

    def _fake_prepare_triton(kernel, args, grid, **opts):
        compile_calls.append(getattr(kernel, "__name__", str(kernel)))
        return SimpleNamespace(compiled=f"compiled:{compile_calls[-1]}")

    monkeypatch.setattr(m5_spec, "prepare_triton", _fake_prepare_triton)

    ctx = _SpeculativeContext.__new__(_SpeculativeContext)
    ctx.weights = SimpleNamespace(config=cfg, shard=TensorParallelShard(0, 1))
    ctx.pool = pool
    ctx.max_width = 4
    ctx.max_conv_batch = 64
    ctx.shared_conv_state = None
    ctx._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())

    capacities = (1, 2, 4, 8, 16, 32, 64)
    states = [ctx.conv_state_for_batch(batch=b, max_width=4) for b in capacities]
    shared = states[0]
    assert all(st is shared for st in states)
    assert ctx.shared_conv_state is shared
    assert shared.max_seqs == 64
    assert shared.tail_only is True
    assert shared.snapshot.shape == (cfg.num_gdp_blocks, 64, 1, cfg.gdp.conv_dim)
    assert shared.verify_inputs is None
    assert compile_calls == ["_snapshot_conv_history_32l_kernel", "_rollback_conv_tail_32l_kernel"]

    with pytest.raises(ValueError, match="exceeds shared ConvSpeculativeState capacity"):
        ctx.conv_state_for_batch(batch=128, max_width=4)
    with pytest.raises(ValueError, match="exceeds shared ConvSpeculativeState max_width"):
        ctx.conv_state_for_batch(batch=4, max_width=8)


@pytest.mark.parametrize(
    ("max_concurrency", "widths", "token_capacity"),
    [
        (16, (1, 2, 4), 24),
        (16, (1, 4), 32),
        (16, (1, 2, 4, 8), 16),
        (64, (1, 2, 4), 64),
        (8, (1, 2, 4), 8),
    ],
)
@pytest.mark.parametrize("pass_explicit_max_spec_batch", [False, True])
def test_speculative_context_conv_state_covers_width_one_batches_above_max_decode_batch_cpu(
    monkeypatch,
    max_concurrency: int,
    widths: tuple[int, ...],
    token_capacity: int,
    pass_explicit_max_spec_batch: bool,
) -> None:
    """_SpeculativeContext sizes shared conv snapshot to cover width-1 rounds above max_decode_batch."""
    _SpeculativeContext = m5_bootstrap._SpeculativeContext
    BatchInputs = m5_bootstrap.BatchInputs
    cfg = _tiny_mistral5_config()
    slots = request_capacity(max_concurrency)
    shapes = speculative_shapes(max_concurrency, widths, token_capacity)
    max_width = max(widths)
    decode_caps = tuple(sorted({b for b, w in shapes if w > 1}))
    absorb_caps = tuple(sorted({b * w for b, w in shapes}))
    assert decode_caps and decode_caps[-1] < slots

    device = torch.device("cpu")
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=4,
        device=device,
        speculative_tokens=max_width - 1,
        include_mtp=True,
    )
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=slots)
    inputs = BatchInputs.allocate(16, 4, device, capacity=slots)
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        blocks=tuple(SimpleNamespace(spec=spec, mixer=None) for spec in cfg.blocks),
        mtp=SimpleNamespace(draft_head=None, global_kv_tap=None),
        embedding=None,
        lm_head=None,
    )

    def _fake_prepare_triton(kernel, args, grid, **opts):
        name = getattr(kernel, "__name__", str(kernel))
        return SimpleNamespace(compiled=f"compiled:{name}")

    monkeypatch.setattr(m5_spec, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(m5_bootstrap, "PreparedMistral5MTP", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_support_fused_w2_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_gdp_gated_scratch_flags", lambda *a, **kw: (False, False))
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_have_tiered_moe", lambda *a, **kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_have_mxfp8_inputs", lambda *a, **kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_needs_tiered_prefill_acc", lambda *a, **kw: False)
    monkeypatch.setattr(m5_bootstrap.DecoderScratch, "allocate", classmethod(lambda cls, *a, **kw: SimpleNamespace()))

    ctx_kwargs = dict(
        workspaces=SimpleNamespace(main=None, moe=None),
        completion=None,
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
        sequence=torch.zeros((1,), dtype=torch.int64, device=device),
        session=None,
        runtime=None,
        prefill_runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        max_prefill_tokens=16,
        decode_batch_capacities=decode_caps,
        absorb_capacities=absorb_caps,
        max_verify_tokens=max(b * w for b, w in shapes),
        min_verify_tokens=min(b * w for b, w in shapes),
        max_draft_tokens=max_width - 1,
        stream_overlap=False,
    )
    if pass_explicit_max_spec_batch:
        ctx_kwargs["max_conv_batch"] = max((b for b, _ in shapes), default=slots)

    ctx = _SpeculativeContext(weights, pool, requests, inputs, **ctx_kwargs)
    assert ctx.max_conv_batch == slots

    ordered = sorted(shapes, key=lambda shape: shape[0] * shape[1], reverse=True)
    # Confirm a w > 1 shape visits conv_state_for_batch before the largest (slots, 1) shape.
    assert ordered[0][1] > 1
    assert (slots, 1) in ordered

    states = [ctx.conv_state_for_batch(batch=b_cap, max_width=width) for b_cap, width in ordered]
    shared = states[0]
    assert all(st is shared for st in states)
    assert shared.max_seqs == slots


# ---------------------------------------------------------------------------
# 3. CPU regression test: bootstrap passes state_slot_ids for is_fresh=True
#    and overlaps snapshot_history behind MTP drafting
# ---------------------------------------------------------------------------


def test_speculative_round_uses_state_slot_ids_for_is_fresh_rollback_and_overlaps_snapshot_cpu(
    monkeypatch,
) -> None:
    """_PreparedSpeculativeRound passes state_slot_ids (not initial_state_indices) to rollback and overlaps snapshot."""
    BatchInputs = m5_bootstrap.BatchInputs
    _Mistral5Batch = m5_bootstrap._Mistral5Batch
    _PreparedSpeculativeRound = m5_bootstrap._PreparedSpeculativeRound
    device = torch.device("cpu")
    b, w, dim, vocab, slots, blocks = 3, 2, 16, 32, 4, 4
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=slots)
    inputs = BatchInputs.allocate(16, blocks, device, capacity=slots)
    draft_tables = torch.full_like(inputs.page_tables, -1)

    # Row 0: fresh request (before=0, state_row=2).
    # Row 1: continuing request (before=5, state_row=3).
    # Row 2: inactive row.
    for slot_id, consumed, state_row in ((0, 0, 2), (1, 5, 3)):
        requests.status[slot_id] = RUNNING
        requests.generation[slot_id] = 1
        requests.consumed_tokens[slot_id] = consumed
        requests.pending_token[slot_id] = 7 + slot_id
        inputs.request_state_rows[slot_id, 0] = state_row
        inputs.page_tables[slot_id, 0] = slot_id
        draft_tables[slot_id, 0] = slot_id

    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:3] = torch.tensor([0, 1, -1], dtype=torch.int32)
    inputs.row_generations[:3] = torch.tensor([1, 1, 0], dtype=torch.int64)
    inputs.query_lengths[:3] = torch.tensor([2, 2, 0], dtype=torch.int32)

    meta = Mistral5Metadata.allocate(b * w, b, blocks, device, logit_rows=b * w)
    val_meta = Mistral5Metadata.allocate(b, b, blocks, device)
    validator = _Mistral5Batch.__new__(_Mistral5Batch)
    validator.inputs = inputs
    validator.requests = requests
    validator.metadata = val_meta
    validator.mode = "decode"
    validator.shard = TensorParallelShard(0, 1)
    validator.pages = torch.tensor([8], dtype=torch.int64)
    validator.rows = b
    validator.tokens = b
    validator.capacity = slots
    validator.blocks = blocks
    validator.validate_prefill = None
    validator.shards = None
    validator.page_tokens = PAGE_TOKENS
    validator.token_ids_i64 = torch.zeros((b,), dtype=torch.int64)
    validator.token_state = SimpleNamespace(
        gather=lambda: None,
        pending_tokens=torch.tensor([7, 8, -1], dtype=torch.int64),
        positions=torch.tensor([0, 5, 0], dtype=torch.int64),
        active=torch.tensor([1, 1, 0], dtype=torch.int32),
    )

    events: list[tuple[str, dict[str, object]]] = []

    class _FakeConvState:
        def __init__(self) -> None:
            self.snapshot = torch.zeros((1, 8, 1, 16), dtype=torch.bfloat16)

        def snapshot_history(self, source_state_indices, num_seqs, *, batch_limit=None):
            events.append(
                (
                    "snapshot",
                    {
                        "source": source_state_indices.tolist(),
                        "num_seqs": num_seqs.tolist(),
                        "batch_limit": batch_limit,
                    },
                )
            )

        def rollback_speculative_tail(
            self,
            source_state_indices,
            accepted_lens,
            num_seqs,
            *,
            final_state_indices=None,
            batch_limit=None,
        ):
            events.append(
                (
                    "rollback",
                    {
                        "source": source_state_indices.tolist(),
                        "final": None if final_state_indices is None else final_state_indices.tolist(),
                        "accepted": accepted_lens.tolist(),
                        "num_seqs": num_seqs.tolist(),
                        "batch_limit": batch_limit,
                    },
                )
            )

    class _FakeVerifyDecoder:
        def __init__(self) -> None:
            self.scratch = SimpleNamespace(
                selected_hidden=torch.zeros((b * w, dim), dtype=torch.bfloat16),
                logits=torch.zeros((b * w, vocab), dtype=torch.float32),
            )

        def __call__(self):
            events.append(("verify_decoder", {}))
            return self.scratch.logits, None

        def commit_gdp_speculation(self, **kwargs):
            events.append(
                (
                    "commit_gdp",
                    {
                        "source": kwargs["source_state_indices"].tolist(),
                        "final": kwargs["final_state_indices"].tolist(),
                    },
                )
            )

    class _FakeProposal:
        def run(self, scratch, draft_logits, *, candidates, seed, offset, sampled):
            events.append(("mtp_proposal", {}))
            scratch["probabilities"].zero_()
            scratch["valid"].fill_(True)
            sampled.fill_(11)

    class _FakeTargetDist:
        grammar_delivery = None

        def run(self, scratch, logits_bw, *, candidates, **kwargs):
            scratch["probabilities"].zero_()
            scratch["valid"].fill_(True)

    class _FakeVerifyOp:
        def run(self, scratch, probabilities, target_probs, target_valid, *, drafts, draft_valid):
            return SimpleNamespace()

    class _FakeCommitOp:
        def __call__(self, logits_bw, *, acceptance, inputs):
            return SimpleNamespace(emitted_count=torch.tensor([2, 1, 0], dtype=torch.int64))

    class _FakeMTP:
        is_local = False

        def __init__(self) -> None:
            self.pool = SimpleNamespace(key_cache=torch.zeros((2, 4), dtype=torch.bfloat16))

        def decode_lane(self, batch_size: int):
            return SimpleNamespace(
                rows=batch_size,
                global_kv_tap=None,
                metadata=SimpleNamespace(page_table=torch.zeros((batch_size, blocks))),
            )

        def absorb_batch(self, *args, **kwargs):
            events.append(("mtp_absorb", {}))

    fake_conv = _FakeConvState()
    fake_pool = SimpleNamespace(
        last_hidden=torch.zeros((8, dim), dtype=torch.bfloat16),
        gdp_states=lambda: (SimpleNamespace(recurrent_state=torch.zeros((8, 4), dtype=torch.float32)),),
        include_donor_indices=False,
    )

    def _make_round(*, with_side_tasks: bool) -> _PreparedSpeculativeRound:
        round_op = _PreparedSpeculativeRound.__new__(_PreparedSpeculativeRound)
        round_op.ctx = SimpleNamespace(
            weights=SimpleNamespace(config=SimpleNamespace(dim=dim)),
            requests=requests,
            inputs=inputs,
            pool=fake_pool,
            draft_tables=draft_tables,
            draft_generation=torch.zeros_like(requests.generation),
            draft_offset=torch.zeros_like(requests.generation),
            page_tokens=PAGE_TOKENS,
            shards=None,
            mtp=_FakeMTP(),
            sequence=torch.zeros((1,), dtype=torch.int64),
        )
        round_op.batch = b
        round_op.width = w
        round_op.vocabulary_parallel = False
        round_op.local_vocab = vocab
        round_op.verify_metadata = meta
        round_op.verify_decoder = _FakeVerifyDecoder()
        round_op.conv_state = fake_conv
        round_op.validator = validator
        round_op.validation = lambda v: v
        round_op.sampling_layouts = {
            "proposal": {"probabilities": ((b, 1, vocab), torch.float32), "valid": ((b, 1), torch.bool)},
            "target": {"probabilities": ((b, w, vocab), torch.float32), "valid": ((b, w), torch.bool)},
            "verify": {},
        }
        round_op.proposals = (_FakeProposal(),)
        round_op.target_dist = _FakeTargetDist()
        round_op.verify_op = _FakeVerifyOp()
        round_op.commit_op = _FakeCommitOp()
        round_op._run_mtp_draft_step = lambda *args, **kwargs: (
            events.append(("mtp_draft", {})) or (torch.zeros((b, dim), dtype=torch.bfloat16), torch.zeros((b, vocab)))
        )
        round_op.snapshot_task = None
        round_op.commit_task = None
        round_op.donor_sel_buf = None
        round_op.donor_pt_buf = None
        round_op.donor_clens_buf = None
        round_op._gather_donor_prog = None
        round_op._save_donor_prog = None

        if with_side_tasks:
            class _RecordingTask:
                def __init__(self, name: str, fn) -> None:
                    self.name = name
                    self.fn = fn
                    self.closed = False
                    self.launch_calls: list[tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = []
                    self.join_calls: list[tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = []

                def launch(self, anchor, in_tensors, out_tensors):
                    side_streams._check_disjoint(anchor, in_tensors, out_tensors, check_storage=True)
                    self.launch_calls.append((anchor, list(in_tensors), list(out_tensors)))
                    events.append((f"{self.name}_launch", {}))
                    self.fn(in_tensors, out_tensors)
                    return out_tensors

                def join(self, dep, in_tensors, out_tensors):
                    side_streams._check_disjoint(dep, in_tensors, out_tensors, check_storage=True)
                    self.join_calls.append((dep, list(in_tensors), list(out_tensors)))
                    events.append((f"{self.name}_join", {}))
                    return out_tensors

                def close(self) -> None:
                    self.closed = True

            round_op.snapshot_task = _RecordingTask(
                "snapshot_task",
                lambda ins, _outs: round_op._run_conv_snapshot(ins[0], ins[1]),
            )
            round_op.commit_task = _RecordingTask(
                "commit_task",
                lambda ins, _outs: round_op._run_commit_and_rollback(ins[0]),
            )
        return round_op

    # Case 1: Inline path (no side-stream overlap).
    events.clear()
    inline_round = _make_round(with_side_tasks=False)
    inline_round()

    assert meta.gdp.state_is_fresh.tolist() == [True, False, True]
    assert meta.gdp.initial_state_indices.tolist() == [0, 3, 0]
    assert meta.gdp.state_slot_ids.tolist() == [2, 3, -1]
    assert meta.gdp.final_state_indices.tolist() == [2, 3, 0]

    snap_ev = next(payload for name, payload in events if name == "snapshot")
    rb_ev = next(payload for name, payload in events if name == "rollback")
    gdp_ev = next(payload for name, payload in events if name == "commit_gdp")
    assert snap_ev == {"source": [0, 3, 0], "num_seqs": [2], "batch_limit": b}
    # Fresh row 0 has source_state_indices=2 (state_slot_ids), NOT 0 (initial_state_indices).
    assert rb_ev == {"source": [2, 3, -1], "final": [2, 3, 0], "accepted": [2, 1, 0], "num_seqs": [2], "batch_limit": b}
    assert gdp_ev == {"source": [0, 3, 0], "final": [2, 3, 0]}

    # Case 2: Overlapped path (snapshot_task launches before MTP drafting and joins before verify_decoder).
    events.clear()
    overlap_round = _make_round(with_side_tasks=True)
    overlap_round()

    names = [name for name, _ in events]
    assert names.index("snapshot_task_launch") < names.index("mtp_draft")
    assert names.index("mtp_draft") < names.index("snapshot_task_join")
    assert names.index("snapshot_task_join") < names.index("verify_decoder")
    assert names.index("verify_decoder") < names.index("commit_task_launch")
    assert names.index("mtp_absorb") < names.index("commit_task_join")

    # snapshot_task join anchors verify_metadata.token_ids, and commit_task inputs include state_slot_ids & snapshot.
    _, snap_join_ins, snap_join_outs = overlap_round.snapshot_task.join_calls[0]
    assert any(t is meta.token_ids for t in snap_join_outs)
    assert any(t is fake_conv.snapshot for t in snap_join_outs)
    assert all(t is not meta.gdp.initial_state_indices for t in snap_join_ins)

    _, commit_ins, _ = overlap_round.commit_task.launch_calls[0]
    assert any(t is meta.gdp.state_slot_ids for t in commit_ins)
    assert any(t is fake_conv.snapshot for t in commit_ins)

    rb_ev2 = next(payload for name, payload in events if name == "rollback")
    assert rb_ev2["source"] == [2, 3, -1]
    assert rb_ev2["batch_limit"] == b

    snap_task = overlap_round.snapshot_task
    commit_task = overlap_round.commit_task
    overlap_round.close()
    assert snap_task.closed and commit_task.closed
    assert overlap_round.snapshot_task is None and overlap_round.commit_task is None


def test_mixed_speculative_round_uses_state_slot_ids_and_batch_limit_cpu(monkeypatch) -> None:
    """PreparedMixedSpeculativeRound passes decode_gdp.state_slot_ids and batch_limit=batch to conv rollback."""
    from hyperflare_recipes.recipes.mistral5 import mixed as m5_mixed
    from hyperflare_recipes.recipes.mistral5.gdp import GDPMetadata, MixedGDPPacking

    BatchInputs = m5_bootstrap.BatchInputs
    device = torch.device("cpu")
    b, w, prefill, dim, vocab, slots, blocks = 3, 2, 4, 16, 32, 4, 4
    tokens = prefill + (b - 1) * w

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=slots)
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots, mixed=True)
    draft_tables = torch.full_like(inputs.page_tables, -1)

    # Row 0: prompt lane (slot 0, before=0, state_row=1).
    # Row 1: fresh decode lane (slot 1, before=0, state_row=2).
    # Row 2: continuing decode lane (slot 2, before=5, state_row=3).
    for slot_id, consumed, state_row in ((0, 0, 1), (1, 0, 2), (2, 5, 3)):
        requests.status[slot_id] = RUNNING
        requests.generation[slot_id] = 1
        requests.consumed_tokens[slot_id] = consumed
        requests.pending_token[slot_id] = 10 + slot_id
        inputs.request_state_rows[slot_id, 0] = state_row
        inputs.page_tables[slot_id, 0] = slot_id
        draft_tables[slot_id, 0] = slot_id

    inputs.live_rows.fill_(3)
    assert inputs.prefill_row is not None
    inputs.prefill_row.fill_(0)
    inputs.row_slot_ids[:3] = torch.tensor([0, 1, 2], dtype=torch.int32)
    inputs.row_generations[:3] = torch.tensor([1, 1, 1], dtype=torch.int64)
    inputs.query_lengths[:3] = torch.tensor([prefill, w, w], dtype=torch.int32)

    prompt_inputs = BatchInputs.allocate(prefill, blocks, device, capacity=1)
    decode_inputs = BatchInputs.allocate(b * w, blocks, device, capacity=b)
    prompt_gdp = GDPMetadata.allocate(1, device)
    decode_gdp = GDPMetadata.allocate(b, device)
    packing = MixedGDPPacking.allocate(prefill, b * w, tokens, device)
    mixed_meta = Mistral5Metadata.allocate(tokens, b, blocks, device, logit_rows=b * w + 1)

    events: list[tuple[str, dict[str, object]]] = []

    class _FakeConvState:
        def __init__(self) -> None:
            self.snapshot = torch.zeros((2, 8, 1, 8), dtype=torch.bfloat16, device=device)

        def snapshot_history(self, source_state_indices, num_seqs, *, batch_limit=None) -> None:
            events.append(
                (
                    "snapshot",
                    {
                        "source": source_state_indices.tolist(),
                        "num_seqs": num_seqs.tolist(),
                        "batch_limit": batch_limit,
                    },
                )
            )

        def rollback_speculative_tail(
            self,
            source_state_indices,
            accepted_lens,
            num_seqs,
            *,
            final_state_indices=None,
            batch_limit=None,
        ) -> None:
            events.append(
                (
                    "rollback",
                    {
                        "source": source_state_indices.tolist(),
                        "final": None if final_state_indices is None else final_state_indices.tolist(),
                        "accepted": accepted_lens.tolist(),
                        "num_seqs": num_seqs.tolist(),
                        "batch_limit": batch_limit,
                    },
                )
            )

    monkeypatch.setattr(m5_mixed, "gather_rows", lambda src, idx, dst: dst.zero_())
    monkeypatch.setattr(m5_mixed, "save_hidden", lambda *a, **kw: None)
    monkeypatch.setattr(m5_mixed, "launch_triton", lambda *a, **kw: None)

    round_op = m5_mixed.PreparedMixedSpeculativeRound.__new__(m5_mixed.PreparedMixedSpeculativeRound)
    round_op.ctx = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        pool=SimpleNamespace(
            memory_capacity=torch.tensor([8, 8], dtype=torch.int64),
            last_hidden=torch.zeros((8, dim), dtype=torch.bfloat16, device=device),
        ),
        weights=SimpleNamespace(config=SimpleNamespace(dim=dim), shard=TensorParallelShard(0, 1)),
        page_tokens=PAGE_TOKENS,
        draft_tables=draft_tables,
        draft_generation=torch.zeros((slots,), dtype=torch.int64, device=device),
        draft_offset=torch.zeros((slots,), dtype=torch.int64, device=device),
        shards=None,
        mtp=SimpleNamespace(absorb_batch=lambda *a, **kw: None),
        completion=SimpleNamespace(merge=lambda *a, **kw: None),
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
    )
    round_op.batch = b
    round_op.width = w
    round_op.prefill = prefill
    round_op.tokens = tokens
    round_op.vocabulary_parallel = False
    round_op.local_vocab = vocab
    round_op.prompt_inputs = prompt_inputs
    round_op.decode_inputs = decode_inputs
    round_op.prompt_gdp = prompt_gdp
    round_op.decode_gdp = decode_gdp
    round_op.packing = packing
    round_op.mixed_metadata = mixed_meta
    round_op.conv_state = _FakeConvState()
    round_op.prompt_mtp_scratch = m5_mixed.MixedPromptMTPScratch.allocate(prefill, b, dim, device)
    round_op.validation = lambda x: x
    round_op.prompt_token_state = SimpleNamespace(
        gather=lambda: None,
        consume=lambda: None,
        active=torch.tensor([1], dtype=torch.int32),
        positions=torch.tensor([0], dtype=torch.int64),
    )
    round_op.decode_token_state = SimpleNamespace(
        gather=lambda: None,
        active=torch.tensor([0, 1, 1], dtype=torch.int32),
        positions=torch.tensor([0, 0, 5], dtype=torch.int64),
        pending_tokens=torch.tensor([0, 11, 12], dtype=torch.int64),
    )
    round_op._sampling_scratch = lambda _dev: {
        "proposal": {
            "probabilities": torch.full((b, 1, vocab), 1.0 / vocab, dtype=torch.float32),
            "valid": torch.ones((b, 1), dtype=torch.bool),
        },
        "target": {
            "probabilities": torch.full((b, w, vocab), 1.0 / vocab, dtype=torch.float32),
            "valid": torch.ones((b, w), dtype=torch.bool),
        },
        "verify": {},
    }
    round_op._run_mtp_draft_step = lambda tok, hid, pos, tables, mask: (
        torch.zeros((b, dim), dtype=torch.bfloat16),
        torch.zeros((b, vocab), dtype=torch.float32),
    )
    round_op.proposals = (SimpleNamespace(run=lambda scratch, logits, **kw: kw["sampled"].fill_(5)),)
    class _FakeMixedDecoder:
        def __init__(self) -> None:
            self.scratch = SimpleNamespace(selected_hidden=torch.zeros((b * w + 1, dim), dtype=torch.bfloat16))

        def __call__(self):
            return (
                torch.zeros((b * w + 1, vocab), dtype=torch.float32),
                torch.zeros((tokens, dim), dtype=torch.bfloat16),
            )

        def commit_gdp_speculation(self, **kw) -> None:
            events.append(
                ("commit_gdp", {"source": kw["source_state_indices"].tolist(), "final": kw["final_state_indices"].tolist()})
            )

    round_op.mixed_decoder = _FakeMixedDecoder()
    round_op.prompt_sampler = SimpleNamespace(run=lambda logits: None)
    round_op.target_dist = SimpleNamespace(run=lambda *a, **kw: None)
    round_op.verify_op = SimpleNamespace(run=lambda *a, **kw: SimpleNamespace())
    round_op.commit_op = lambda logits_bw, **kw: SimpleNamespace(
        emitted_count=torch.tensor([0, 2, 1], dtype=torch.int32)
    )
    round_op._pack_prog = None
    round_op._pack_opts = {}
    round_op.prompt_completion = None
    round_op.decode_completion = None

    round_op()

    assert decode_gdp.state_is_fresh.tolist() == [True, True, False]
    assert decode_gdp.initial_state_indices.tolist() == [0, 0, 3]
    assert decode_gdp.state_slot_ids.tolist() == [-1, 2, 3]
    assert decode_gdp.final_state_indices.tolist() == [0, 2, 3]

    snap_ev = next(payload for name, payload in events if name == "snapshot")
    rb_ev = next(payload for name, payload in events if name == "rollback")
    assert snap_ev == {"source": [0, 0, 3], "num_seqs": [3], "batch_limit": b}
    # Row 0 (prompt) is skipped via -1; fresh decode row 1 uses state_slot_ids=2 (not initial_state_indices=0).
    assert rb_ev == {
        "source": [-1, 2, 3],
        "final": [0, 2, 3],
        "accepted": [0, 2, 1],
        "num_seqs": [3],
        "batch_limit": b,
    }


# ---------------------------------------------------------------------------
# 4. CPU offline SM120 Triton compilation check (zero GPU usage)
# ---------------------------------------------------------------------------


def test_triton_conv_rollback_kernels_compile_offline_sm120_cpu() -> None:
    """All snapshot, rollback, and commit kernel specializations compile cleanly for SM120 without a GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    target = GPUTarget("cuda", 120, 64)
    snap_sig = {
        "conv_base_addrs_ptr": "*i64",
        "conv_slot_strides_ptr": "*i64",
        "source_slots_ptr": "*i64",
        "num_seqs_ptr": "*i32",
        "snapshot_ptr": "*bf16",
        "snap_layer_stride": "i64",
        "snap_row_stride": "i64",
        "snap_pos_stride": "i64",
    }
    for snap_len, cols, pos_s, chan_s in ((1, 6, 1, 6), (1, 10, 1, 10), (3, 6, 1, 6), (3, 3, 4096, 1)):
        compiled = triton_compile(
            ASTSource(
                fn=_snapshot_conv_history_32l_kernel,
                signature=snap_sig,
                constexprs=dict(
                    NUM_LAYERS=32,
                    MAX_SEQS=64,
                    CONV_DIM=4096,
                    STATE_LEN=3,
                    SNAP_LEN=snap_len,
                    STATE_COLS=cols,
                    POS_STRIDE=pos_s,
                    CHAN_STRIDE=chan_s,
                    HAS_NULL_SLOT=True,
                    NULL_SLOT=0,
                    BLOCK_C=256,
                    BLOCK_ELEMS=1024,
                ),
            ),
            target=target,
            options={"num_warps": 4},
        )
        assert ".local" not in compiled.asm["ptx"]

    rb_sig = {
        "conv_base_addrs_ptr": "*i64",
        "conv_slot_strides_ptr": "*i64",
        "snapshot_ptr": "*bf16",
        "source_slots_ptr": "*i64",
        "final_slots_ptr": "*i64",
        "accepted_lens_ptr": "*i32",
        "num_seqs_ptr": "*i32",
        "snap_layer_stride": "i64",
        "snap_row_stride": "i64",
        "snap_pos_stride": "i64",
    }
    for tail_only, max_w, pos_s, chan_s, block_c in (
        (True, 4, 1, 6, 128),
        (True, 8, 1, 10, 128),
        (False, 4, 1, 6, 128),
        (True, 4, 4096, 1, 256),
        (False, 4, 4096, 1, 256),
    ):
        compiled = triton_compile(
            ASTSource(
                fn=_rollback_conv_tail_32l_kernel,
                signature=rb_sig,
                constexprs=dict(
                    NUM_LAYERS=32,
                    MAX_SEQS=64,
                    MAX_WIDTH=max_w,
                    CONV_DIM=4096,
                    STATE_LEN=3,
                    TAIL_ONLY=tail_only,
                    POS_STRIDE=pos_s,
                    CHAN_STRIDE=chan_s,
                    HAS_NULL_SLOT=True,
                    NULL_SLOT=0,
                    BLOCK_C=block_c,
                ),
            ),
            target=target,
            options={"num_warps": 4},
        )
        ptx = compiled.asm["ptx"]
        assert ".local" not in ptx
        if pos_s == 1:
            ptx_lines = ptx.splitlines()
            bar_idxs = [i for i, line in enumerate(ptx_lines) if "bar.sync" in line]
            ld_idxs = [i for i, line in enumerate(ptx_lines) if "ld.global" in line]
            st_idxs = [i for i, line in enumerate(ptx_lines) if "st.global" in line]
            assert bar_idxs and ld_idxs and st_idxs
            assert max(ld_idxs) < max(bar_idxs) < min(st_idxs)

    cm_sig = {
        "conv_base_addrs_ptr": "*i64",
        "conv_slot_strides_ptr": "*i64",
        "snapshot_ptr": "*bf16",
        "verify_inputs_ptr": "*bf16",
        "final_slots_ptr": "*i64",
        "accepted_lens_ptr": "*i32",
        "num_seqs_ptr": "*i32",
        "snap_layer_stride": "i64",
        "snap_row_stride": "i64",
        "snap_pos_stride": "i64",
        "ver_layer_stride": "i64",
        "ver_row_stride": "i64",
        "ver_step_stride": "i64",
    }
    compiled_cm = triton_compile(
        ASTSource(
            fn=_commit_conv_history_32l_kernel,
            signature=cm_sig,
            constexprs=dict(
                NUM_LAYERS=32,
                MAX_SEQS=64,
                MAX_WIDTH=4,
                CONV_DIM=4096,
                STATE_LEN=3,
                POS_STRIDE=4096,
                CHAN_STRIDE=1,
                HAS_NULL_SLOT=True,
                NULL_SLOT=0,
                BLOCK_C=256,
            ),
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert ".local" not in compiled_cm.asm["ptx"]


# ---------------------------------------------------------------------------
# 5. CUDA-gated parity tests (real b12x.sequence.short_conv + Triton kernels)
# ---------------------------------------------------------------------------


_REQUIRE_CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


@_REQUIRE_CUDA
@pytest.mark.parametrize("max_width", [4, 8])
@pytest.mark.parametrize("conv_dim", [300, 1024])
@torch.no_grad()
def test_conv_rollback_tail_only_is_fresh_and_batch_limit_cuda(max_width: int, conv_dim: int) -> None:
    """Verify real CUDA b12x.sequence.short_conv + tail_only=True rollback matches full snapshot and serial reference."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import short_conv

    device = torch.device("cuda", 0)
    num_layers = 4
    max_spec = max_width - 1
    state_cols = GDP_CONV_STATE_LEN + max_spec
    active_rows = 2 * (max_width + 1) + 1
    max_seqs = active_rows + 4  # Exercise batch_limit < max_seqs.
    num_slots = active_rows + 5

    gen = torch.Generator(device=device).manual_seed(202607 + max_width + conv_dim)
    init_conv = [
        torch.randn((num_slots, conv_dim, state_cols), generator=gen, device=device).to(torch.bfloat16)
        for _ in range(num_layers)
    ]
    conv_tail = [t.clone() for t in init_conv]
    conv_full = [t.clone() for t in init_conv]
    conv_w = [
        torch.randn((conv_dim, 4), generator=gen, device=device).to(torch.bfloat16) for _ in range(num_layers)
    ]
    raw_x = [
        torch.randn((active_rows * max_width, conv_dim), generator=gen, device=device).to(torch.bfloat16)
        for _ in range(num_layers)
    ]

    state_slot_ids = torch.full((active_rows,), -1, dtype=torch.int64, device=device)
    initial_state_indices = torch.zeros((active_rows,), dtype=torch.int64, device=device)
    final_state_indices = torch.zeros((active_rows,), dtype=torch.int64, device=device)
    state_is_fresh = torch.zeros((active_rows,), dtype=torch.bool, device=device)
    accepted_lens = torch.zeros((active_rows,), dtype=torch.int32, device=device)

    for k in range(max_width + 1):
        slot = 1 + k
        state_slot_ids[k] = slot
        initial_state_indices[k] = 0  # NULL_SLOT for fresh row
        final_state_indices[k] = slot
        state_is_fresh[k] = True
        accepted_lens[k] = k

    off = max_width + 1
    for k in range(max_width + 1):
        slot = 1 + off + k
        state_slot_ids[off + k] = slot
        initial_state_indices[off + k] = slot
        final_state_indices[off + k] = slot
        state_is_fresh[off + k] = False
        accepted_lens[off + k] = k

    # Inactive row at active_rows - 1.
    state_slot_ids[-1] = -1
    initial_state_indices[-1] = 0
    final_state_indices[-1] = 0
    state_is_fresh[-1] = True
    accepted_lens[-1] = max_width

    num_seqs = torch.tensor([active_rows], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([active_rows * max_width], dtype=torch.int32, device=device)
    qsl = torch.arange(0, (active_rows + 1) * max_width, max_width, dtype=torch.int32, device=device)
    prev_acc = torch.ones((active_rows,), dtype=torch.int32, device=device)
    out_buf = torch.empty((active_rows * max_width, conv_dim), dtype=torch.bfloat16, device=device)

    st_tail = ConvSpeculativeState(
        num_layers=num_layers,
        max_seqs=max_seqs,
        conv_dim=conv_dim,
        device=device,
        max_width=max_width,
        null_state_index=0,
        allocate_verify_inputs=False,
        tail_only=True,
    )
    st_full = ConvSpeculativeState(
        num_layers=num_layers,
        max_seqs=max_seqs,
        conv_dim=conv_dim,
        device=device,
        max_width=max_width,
        null_state_index=0,
        allocate_verify_inputs=False,
        tail_only=False,
    )
    st_tail.bind_conv_states(conv_tail, index_dtype=torch.int64)
    st_full.bind_conv_states(conv_full, index_dtype=torch.int64)

    # Poison snapshots with non-zero values to verify fresh rows zero snapshot[layer, row] and
    # rows >= batch_limit stay untouched.
    st_tail.snapshot.fill_(9.0)
    st_full.snapshot.fill_(9.0)

    st_tail.snapshot_history(initial_state_indices, num_seqs, batch_limit=active_rows)
    st_full.snapshot_history(initial_state_indices, num_seqs, batch_limit=active_rows)

    caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=conv_dim,
        kernel_size=4,
        max_tokens=active_rows * max_width,
        max_seqs=active_rows,
        max_state_slots=num_slots,
        max_speculative_tokens=max_spec,
        round_before_silu=False,
    )

    plan = short_conv.plan(
        caps,
        invocation=short_conv.invocation_from_tensors(
            x=raw_x[0],
            conv_weight=conv_w[0],
            query_start_loc=qsl,
            state_slot_ids=state_slot_ids,
            state_is_fresh=state_is_fresh,
            num_accepted_tokens=prev_acc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_tail[0],
            out=out_buf,
        ),
    )

    def _prime_sc(st):
        (sp,) = plan.scratch_specs()
        sc_buf = torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
        orig = conv_tail[0].clone()
        bd = st.bind(
            plan=plan,
            scratch=sc_buf,
            x=raw_x[0],
            conv_weight=conv_w[0],
            query_start_loc=qsl,
            state_slot_ids=state_slot_ids,
            state_is_fresh=state_is_fresh,
            num_accepted_tokens=prev_acc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_tail[0],
            out=out_buf,
        )
        return PreparedCall(
            run=lambda: st.run(bd),
            restore=lambda: conv_tail[0].copy_(orig),
            owners=(sc_buf, bd),
        )

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sc_session:
        sc_session.prepare((plan.request(name="short_conv_verify", prepare_call=_prime_sc),))
        (sp,) = plan.scratch_specs()
        scratch = torch.empty(sp.shape, dtype=sp.dtype, device=device)
        for layer in range(num_layers):
            for conv_target in (conv_tail[layer], conv_full[layer]):
                binding = short_conv.bind(
                    plan,
                    scratch=scratch,
                    x=raw_x[layer],
                    conv_weight=conv_w[layer],
                    query_start_loc=qsl,
                    state_slot_ids=state_slot_ids,
                    state_is_fresh=state_is_fresh,
                    num_accepted_tokens=prev_acc,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    conv_state=conv_target,
                    out=out_buf,
                )
                short_conv.run(binding)

    st_tail.rollback_speculative_tail(
        state_slot_ids,
        accepted_lens,
        num_seqs,
        final_state_indices=final_state_indices,
        batch_limit=active_rows,
    )
    st_full.rollback_speculative_tail(
        state_slot_ids,
        accepted_lens,
        num_seqs,
        final_state_indices=final_state_indices,
        batch_limit=active_rows,
    )
    torch.cuda.synchronize(device)

    # Rows >= batch_limit in snapshot must remain untouched (poison sentinel 9.0).
    assert torch.equal(st_tail.snapshot[:, active_rows:], torch.full_like(st_tail.snapshot[:, active_rows:], 9.0))
    assert torch.equal(st_full.snapshot[:, active_rows:], torch.full_like(st_full.snapshot[:, active_rows:], 9.0))

    for layer in range(num_layers):
        assert torch.equal(conv_tail[layer][:, :, :GDP_CONV_STATE_LEN], conv_full[layer][:, :, :GDP_CONV_STATE_LEN])
        assert torch.equal(conv_tail[layer][0], init_conv[layer][0])
        assert torch.equal(conv_tail[layer][-1], init_conv[layer][-1])
        for row in range(active_rows - 1):
            slot = int(state_slot_ids[row].item())
            k = int(accepted_lens[row].item())
            init_hist = (
                torch.zeros((conv_dim, GDP_CONV_STATE_LEN), dtype=torch.bfloat16, device=device)
                if bool(state_is_fresh[row].item())
                else init_conv[layer][slot, :, :GDP_CONV_STATE_LEN]
            )
            x_seq = raw_x[layer][row * max_width : (row + 1) * max_width].transpose(0, 1)
            expected = torch.cat((init_hist, x_seq), dim=1)[:, k : k + GDP_CONV_STATE_LEN]
            assert torch.equal(conv_tail[layer][slot, :, :GDP_CONV_STATE_LEN], expected)
