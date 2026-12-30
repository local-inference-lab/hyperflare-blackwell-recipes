# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-only contract, FakeTensor, SymInt, and aliasing tests for swa_slot_builder and gated_compression."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from hyperflare_recipes.components import gated_compression as gc_mod
from hyperflare_recipes.components import swa_slot_builder as swa_mod


@pytest.mark.parametrize("device_name", ["cuda", "cuda:7"])
def test_swa_slot_builder_faketensor_and_symint_never_touch_cuda_or_data_ptr(monkeypatch, device_name):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def forbid_cuda_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be called in FakeTensorMode")

    monkeypatch.setattr(torch.cuda, "device", forbid_cuda_device)

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        tokens = env.create_unbacked_symint()
        dev = torch.device(device_name)
        positions = torch.empty((tokens,), dtype=torch.int64, device=dev)
        requests = torch.empty((tokens,), dtype=torch.int32, device=dev)
        page_tables = torch.empty((4, 8), dtype=torch.int32, device=dev)

        idx, lens = swa_mod.build_swa_slots(
            positions, requests, page_tables, page_size=64, window_size=128
        )
        assert idx.shape == (tokens, 128) and idx.dtype == torch.int32 and idx.device == positions.device
        assert lens.shape == (tokens,) and lens.dtype == torch.int32 and lens.device == positions.device

        # PreparedSwaSlotBuilder with warmup=True must skip CUDA warmup under FakeTensorMode.
        builder = swa_mod.PreparedSwaSlotBuilder(
            page_size=64, window_size=128, device=dev, warmup=True
        )
        idx2, lens2 = builder(positions, requests, page_tables)
        assert idx2.shape == (tokens, 128) and lens2.shape == (tokens,)


def test_swa_slot_builder_fake_op_validates_contracts_and_rejects_broadcast_output():
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        pos = torch.empty((4,), dtype=torch.int64, device=dev)
        req = torch.empty((4,), dtype=torch.int32, device=dev)
        pt = torch.empty((2, 4), dtype=torch.int32, device=dev)
        bad_idx = torch.empty((4, 64), dtype=torch.int32, device=dev)
        lens = torch.empty((4,), dtype=torch.int32, device=dev)

        # Direct custom_op call must validate inside _build_swa_slots_fake.
        with pytest.raises(ValueError, match="extra_selected_indices"):
            torch.ops.flare.build_swa_slots(pos, req, pt, bad_idx, lens, 64, 128, 0)

        # Broadcast output rows (stride(0) == 0) must be rejected.
        broadcast_idx = torch.empty((1, 128), dtype=torch.int32, device=dev).expand(4, 128)
        with pytest.raises(ValueError, match="row stride"):
            swa_mod.build_swa_slots(
                pos,
                req,
                pt,
                page_size=64,
                window_size=128,
                extra_selected_indices=broadcast_idx,
                extra_selected_lengths=lens,
            )


def test_swa_and_gated_compression_eager_device_scoping(monkeypatch):
    entered: list[torch.device] = []

    @contextlib.contextmanager
    def record_device(dev):
        entered.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "device", record_device)

    target = torch.device("cuda", 2)
    with swa_mod._launch_device_context(target):
        pass
    with gc_mod._launch_device_context(target):
        pass
    assert entered == [target, target]

    entered.clear()
    with FakeTensorMode():
        with swa_mod._launch_device_context(target):
            pass
        with gc_mod._launch_device_context(target):
            pass
    assert entered == []


@pytest.mark.parametrize("device_name", ["cuda", "cuda:7"])
@pytest.mark.parametrize("ratio", [4, 128])
def test_gated_compression_pool_and_commit_faketensor_and_symint(monkeypatch, device_name, ratio):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def forbid_cuda_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be called in FakeTensorMode")

    monkeypatch.setattr(torch.cuda, "device", forbid_cuda_device)

    overlap = ratio == 4
    head = 128
    extent = ratio * (2 if overlap else 1)
    width = head * (2 if overlap else 1)

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        tokens = env.create_unbacked_symint()
        dev = torch.device(device_name)
        values = torch.empty((tokens, width), dtype=torch.float32, device=dev)
        scores = torch.empty((tokens, width), dtype=torch.float32, device=dev)
        ape = torch.empty((ratio, width), dtype=torch.float32, device=dev)
        sv = torch.empty((4, extent, width), dtype=torch.float32, device=dev)
        ss = torch.empty((4, extent, width), dtype=torch.float32, device=dev)
        out = torch.empty((tokens, head), dtype=torch.bfloat16, device=dev)
        meta = SimpleNamespace(
            requests=torch.empty((tokens,), dtype=torch.int32, device=dev),
            positions=torch.empty((tokens,), dtype=torch.int64, device=dev),
            starts=torch.empty((2,), dtype=torch.int64, device=dev),
            query_start_loc=torch.empty((3,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((2,), dtype=torch.int64, device=dev),
        )
        counts = torch.empty((2,), dtype=torch.int32, device=dev)

        gc_mod.pool_gated(values, scores, ape, sv, ss, meta, out, ratio=ratio)
        gc_mod.commit_gated(values, scores, sv, ss, meta, counts)

        # 4D KV-style state buffers (as used by step5 / window attention) must also pass validation.
        sv4 = torch.empty((4, extent, 2, width // 2), dtype=torch.bfloat16, device=dev)
        ss4 = torch.empty((4, extent, 2, width // 2), dtype=torch.bfloat16, device=dev)
        gc_mod.commit_gated(values.to(torch.bfloat16), scores.to(torch.bfloat16), sv4, ss4, meta, counts)


def test_gated_compression_zero_work_skips_triton_launch(monkeypatch):
    def forbid_wrap(_kernel):
        raise AssertionError("wrap_triton must not be called for zero-work launches")

    monkeypatch.setattr(torch.library, "wrap_triton", forbid_wrap)

    with FakeTensorMode():
        dev = torch.device("cuda:0")
        meta = SimpleNamespace(
            requests=torch.empty((0,), dtype=torch.int32, device=dev),
            positions=torch.empty((0,), dtype=torch.int64, device=dev),
            starts=torch.empty((1,), dtype=torch.int64, device=dev),
            query_start_loc=torch.empty((2,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((1,), dtype=torch.int64, device=dev),
        )
        gc_mod.pool_gated(
            torch.empty((0, 256), dtype=torch.float32, device=dev),
            torch.empty((0, 256), dtype=torch.float32, device=dev),
            torch.empty((4, 256), dtype=torch.float32, device=dev),
            torch.empty((2, 8, 256), dtype=torch.float32, device=dev),
            torch.empty((2, 8, 256), dtype=torch.float32, device=dev),
            meta,
            torch.empty((0, 128), dtype=torch.bfloat16, device=dev),
            ratio=4,
        )
        gc_mod.commit_gated(
            torch.empty((0, 256), dtype=torch.float32, device=dev),
            torch.empty((0, 256), dtype=torch.float32, device=dev),
            torch.empty((2, 8, 256), dtype=torch.float32, device=dev),
            torch.empty((2, 8, 256), dtype=torch.float32, device=dev),
            meta,
            torch.empty((1,), dtype=torch.int32, device=dev),
        )


def test_gated_compression_host_validation_rejects_invalid_layouts_and_overlaps():
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        meta = SimpleNamespace(
            requests=torch.empty((4,), dtype=torch.int32, device=dev),
            positions=torch.empty((4,), dtype=torch.int64, device=dev),
            starts=torch.empty((2,), dtype=torch.int64, device=dev),
            query_start_loc=torch.empty((3,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((2,), dtype=torch.int64, device=dev),
        )
        vals = torch.empty((4, 256), dtype=torch.float32, device=dev)
        scores = torch.empty((4, 256), dtype=torch.float32, device=dev)
        ape = torch.empty((4, 256), dtype=torch.float32, device=dev)
        sv = torch.empty((3, 8, 256), dtype=torch.float32, device=dev)
        ss = torch.empty((3, 8, 256), dtype=torch.float32, device=dev)
        out = torch.empty((4, 128), dtype=torch.bfloat16, device=dev)
        counts = torch.empty((2,), dtype=torch.int32, device=dev)

        with pytest.raises(ValueError, match="ratio"):
            gc_mod.pool_gated(vals, scores, ape, sv, ss, meta, out, ratio=8)

        # Mismatched row stride between values and scores.
        padded_scores = torch.empty((4, 512), dtype=torch.float32, device=dev)[:, :256]
        with pytest.raises(ValueError, match="share row stride"):
            gc_mod.pool_gated(vals, padded_scores, ape, sv, ss, meta, out, ratio=4)
        with pytest.raises(ValueError, match="share row stride"):
            gc_mod.commit_gated(vals, padded_scores, sv, ss, meta, counts)

        # Mismatched slot stride between state_values and state_scores.
        padded_ss = torch.empty((3, 8 * 256 + 64), dtype=torch.float32, device=dev)[:, : 8 * 256].view(3, 8, 256)
        with pytest.raises(ValueError, match="slot stride"):
            gc_mod.commit_gated(vals, scores, sv, padded_ss, meta, counts)

        # Broadcast state slots (stride(0) == 0).
        broadcast_sv = torch.empty((1, 8, 256), dtype=torch.float32, device=dev).expand(3, 8, 256)
        broadcast_ss = torch.empty((1, 8, 256), dtype=torch.float32, device=dev).expand(3, 8, 256)
        with pytest.raises(ValueError, match="outer stride"):
            gc_mod.commit_gated(vals, scores, broadcast_sv, broadcast_ss, meta, counts)

        # CPU operands rejected.
        with pytest.raises(ValueError, match="same CUDA device"):
            gc_mod.commit_gated(
                torch.empty((4, 256), dtype=torch.float32),
                torch.empty((4, 256), dtype=torch.float32),
                torch.empty((3, 8, 256), dtype=torch.float32),
                torch.empty((3, 8, 256), dtype=torch.float32),
                SimpleNamespace(
                    starts=torch.empty((2,), dtype=torch.int64),
                    query_start_loc=torch.empty((3,), dtype=torch.int32),
                    state_rows=torch.empty((2,), dtype=torch.int64),
                ),
                torch.empty((2,), dtype=torch.int32),
            )

    # Sound shared-pitch disjointness check on real CPU backing storage:
    extent, width = 8, 16
    state = torch.empty((4, extent * width * 2 + 32), dtype=torch.float32)
    sv_shared = state[:, : extent * width].view(4, extent, width)
    ss_shared = state[:, extent * width : 2 * extent * width].view(4, extent, width)
    assert gc_mod._tensors_overlap(sv_shared, ss_shared) is False
    assert gc_mod._tensors_overlap(ss_shared, sv_shared) is False
    # Self-alias, overlapping columns, and row-shifted slices must all report overlap.
    assert gc_mod._tensors_overlap(sv_shared, sv_shared) is True
    ss_overlap = state[:, extent * width - 4 : 2 * extent * width - 4].view(4, extent, width)
    assert gc_mod._tensors_overlap(sv_shared, ss_overlap) is True
    assert gc_mod._tensors_overlap(sv_shared[:-1], sv_shared[1:]) is True


def test_symbolic_symint_broadcast_row_and_slot_strides_fail_closed():
    """Broadcast/overlapping outer strides must fail closed for symbolic SymInt dimensions while concrete <= 1 passes."""
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        dev = torch.device("cuda:0")
        sym_tokens = env.create_unbacked_symint()
        pos = torch.empty((sym_tokens,), dtype=torch.int64, device=dev)
        req = torch.empty((sym_tokens,), dtype=torch.int32, device=dev)
        pt = torch.empty((2, 4), dtype=torch.int32, device=dev)
        lens = torch.empty((sym_tokens,), dtype=torch.int32, device=dev)
        broadcast_idx = torch.empty((1, 128), dtype=torch.int32, device=dev).expand(sym_tokens, 128)
        with pytest.raises(ValueError, match="row stride"):
            swa_mod.build_swa_slots(
                pos,
                req,
                pt,
                page_size=64,
                window_size=128,
                extra_selected_indices=broadcast_idx,
                extra_selected_lengths=lens,
            )

        # Concrete tokens == 0 and tokens == 1 with stride(0) == 0 still pass cleanly.
        for concrete_t in (0, 1):
            c_idx = torch.empty((1, 128), dtype=torch.int32, device=dev).expand(concrete_t, 128)
            c_lens = torch.empty((concrete_t,), dtype=torch.int32, device=dev)
            out_i, out_l = swa_mod.build_swa_slots(
                torch.empty((concrete_t,), dtype=torch.int64, device=dev),
                torch.empty((concrete_t,), dtype=torch.int32, device=dev),
                pt,
                page_size=64,
                window_size=128,
                extra_selected_indices=c_idx,
                extra_selected_lengths=c_lens,
            )
            assert out_i.shape == (concrete_t, 128) and out_l.shape == (concrete_t,)

        # Symbolic slot count in gated_compression must fail closed on broadcast state_values/state_scores.
        sym_slots = env.create_unbacked_symint()
        torch._check(sym_slots > 0)
        broadcast_sv = torch.empty((1, 8, 256), dtype=torch.float32, device=dev).expand(sym_slots, 8, 256)
        broadcast_ss = torch.empty((1, 8, 256), dtype=torch.float32, device=dev).expand(sym_slots, 8, 256)
        meta = SimpleNamespace(
            requests=torch.empty((4,), dtype=torch.int32, device=dev),
            positions=torch.empty((4,), dtype=torch.int64, device=dev),
            starts=torch.empty((2,), dtype=torch.int64, device=dev),
            query_start_loc=torch.empty((3,), dtype=torch.int32, device=dev),
            state_rows=torch.empty((2,), dtype=torch.int64, device=dev),
        )
        vals = torch.empty((4, 256), dtype=torch.float32, device=dev)
        scores = torch.empty((4, 256), dtype=torch.float32, device=dev)
        ape = torch.empty((4, 256), dtype=torch.float32, device=dev)
        out = torch.empty((4, 128), dtype=torch.bfloat16, device=dev)
        counts = torch.empty((2,), dtype=torch.int32, device=dev)
        with pytest.raises(ValueError, match="outer stride"):
            gc_mod.pool_gated(vals, scores, ape, broadcast_sv, broadcast_ss, meta, out, ratio=4)
        with pytest.raises(ValueError, match="outer stride"):
            gc_mod.commit_gated(vals, scores, broadcast_sv, broadcast_ss, meta, counts)
