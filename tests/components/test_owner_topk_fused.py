# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact CPU oracle, compile, and CUDA tests for fused ``owner_topk_fused`` and ``PreparedOwnedRowAllGather``."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import owner_topk
from hyperflare_recipes.components.owner_topk import (
    PreparedOwnerTopK,
    _ordered_key_cpu,
    owner_topk_fused,
)
from hyperflare_recipes.recipes.kimi31.indexer import SharedBuffers


def _original_6kernel_oracle(
    indices: torch.Tensor,
    scores: torch.Tensor,
    counts: torch.Tensor | None,
    active: torch.Tensor,
    rank: int,
    *,
    rows: int,
    owner_rows: int,
    world: int,
    local_topk: int,
    topk: int,
    group_records: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step-by-step reference of the original 6-kernel pipeline:
    [independent local->global + negative-ID score mask ->]
    _owner_candidates(_counted) -> _count -> _unpack -> _radix_cutoff_counts -> _emit -> _encode_owned_rows.
    """
    width = world * local_topk
    score_bits_src = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    # Step 1: _owner_candidates / _owner_candidates_counted (+ independent L2G pre-mask when group_records > 0)
    packed_bits = torch.full((owner_rows, width), 0xFF800000, dtype=torch.int64)
    packed_ids = torch.full((owner_rows, width), -1, dtype=torch.int32)
    owner_active = torch.zeros((owner_rows,), dtype=torch.bool)
    for r in range(owner_rows):
        g_row = rank * owner_rows + r
        is_act = g_row < rows and bool(active[g_row].item())
        owner_active[r] = is_act
        if not is_act:
            continue
        for c in range(width):
            peer = c // local_topk
            if counts is not None:
                off = c % local_topk
                cnt = max(0, min(int(counts[r, peer].item()), local_topk))
                live = off < cnt
            else:
                live = True
            if live:
                raw_id = int(indices[r, c].item())
                if group_records > 0:
                    if raw_id >= 0:
                        grp = raw_id // group_records
                        rem = raw_id - grp * group_records
                        packed_ids[r, c] = (grp * world + peer) * group_records + rem
                        packed_bits[r, c] = score_bits_src[r, c]
                else:
                    packed_ids[r, c] = raw_id
                    packed_bits[r, c] = score_bits_src[r, c]

    # Step 2 & 3: PreparedCandidateRows (_count + _unpack)
    unpacked_bits = torch.full((owner_rows, width), 0xFF800000, dtype=torch.int64)
    unpacked_ids = torch.full((owner_rows, width), -1, dtype=torch.int32)
    lengths = torch.zeros((owner_rows,), dtype=torch.int32)
    for r in range(owner_rows):
        if not bool(owner_active[r].item()):
            lengths[r] = 0
            continue
        row_ids = packed_ids[r]
        row_bits = packed_bits[r]
        valid = row_ids >= 0
        nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
        malformed = (row_ids < 0) & ((row_ids != -1) | (row_bits != 0xFF800000))
        total = int(valid.sum().item())
        exc = int(((valid & nonfinite) | malformed).sum().item())
        if total <= topk and exc == 0:
            unpacked_ids[r, :total] = row_ids[valid]
            unpacked_bits[r, :total] = row_bits[valid]
            lengths[r] = total
        else:
            unpacked_ids[r] = row_ids
            unpacked_bits[r] = row_bits
            lengths[r] = width

    # Step 4 & 5: PreparedOrderedRowTopK (_radix_cutoff_counts + _emit)
    selected_ids = torch.full((owner_rows, topk), -1, dtype=torch.int32)
    for r in range(owner_rows):
        length = int(lengths[r].item())
        if length <= topk:
            if length > 0:
                selected_ids[r, :length] = torch.clamp(unpacked_ids[r, :length], min=-1)
        else:
            keys = _ordered_key_cpu(unpacked_bits[r, :length])
            sorted_keys, _ = torch.sort(keys, descending=True)
            cutoff = int(sorted_keys[topk - 1].item())
            gt = keys > cutoff
            eq = keys == cutoff
            needed = topk - int(gt.sum().item())
            tie_prefix = torch.cumsum(eq.to(torch.int32), dim=0)
            accepted = gt | (eq & (tie_prefix <= needed))
            chosen = unpacked_ids[r, :length][accepted]
            selected_ids[r, : int(chosen.numel())] = torch.where(chosen >= 0, chosen, -1)

    # Step 6: _encode_owned_rows
    send_bf16 = torch.zeros((rows, topk * 4), dtype=torch.bfloat16)
    for g_row in range(rows):
        local_row = g_row - rank * owner_rows
        if 0 <= local_row < owner_rows:
            row_u8 = selected_ids[local_row].view(torch.uint8).reshape(topk * 4)
            send_bf16[g_row].copy_(row_u8.to(torch.float32).to(torch.bfloat16))

    return selected_ids, send_bf16


def _build_adversarial_inputs(
    *, owner_rows: int, world: int, local_topk: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct adversarial candidate rows exercising every bit-exact edge case."""
    torch.manual_seed(seed)
    width = world * local_topk
    indices = torch.randint(0, 1_000_000, (owner_rows, width), dtype=torch.int32)
    scores = torch.randn((owner_rows, width), dtype=torch.float32)

    # Row 0: 0 valid entries (all canonical (-1, -inf))
    if owner_rows >= 1:
        indices[0].fill_(-1)
        scores[0].fill_(-float("inf"))

    # Row 1: ordinary underfull row (< K valid, canonical padding scattered throughout)
    if owner_rows >= 2:
        indices[1].fill_(-1)
        scores[1].fill_(-float("inf"))
        n_valid = min(local_topk // 2 + 3, width)
        pos = torch.linspace(0, width - 1, n_valid).long()
        indices[1, pos] = torch.arange(100, 100 + n_valid, dtype=torch.int32)
        scores[1, pos] = torch.randn(n_valid)

    # Row 2: heavy cutoff ties + duplicate scores across all peers
    if owner_rows >= 3:
        scores[2].fill_(0.25)
        scores[2, ::7] = 1.5
        scores[2, 1::11] = -0.5

    # Row 3: exceptional float bit patterns (+qNaN, -qNaN, +inf, -inf, +0.0, -0.0, subnormals)
    if owner_rows >= 4:
        bits = scores[3].view(torch.int32)
        bits[0] = 0x7FC00001  # +qNaN payload 1
        bits[1] = -0x003FFFFF  # -qNaN
        bits[2] = 0x7F800000  # +inf
        bits[3] = -0x00800000  # -inf
        bits[4] = 0x00000000  # +0.0
        bits[5] = -0x80000000  # -0.0
        bits[6] = 0x00000001  # +min_subnormal
        bits[7] = -0x7FFFFFFF  # -min_subnormal
        # Underfull count with NaN score must trigger non-compact path
        indices[3, 8:] = -1
        scores[3, 8:] = -float("inf")

    # Row 4: malformed negative ID padding (id=-2 with -inf, and id=-1 with finite score 0.0)
    if owner_rows >= 5:
        indices[4].fill_(-1)
        scores[4].fill_(-float("inf"))
        indices[4, 0:5] = torch.tensor([10, 20, -2, -1, 30], dtype=torch.int32)
        scores[4, 0:5] = torch.tensor([1.0, 2.0, -float("inf"), 0.0, 3.0], dtype=torch.float32)

    # Row 5: all identical cutoff bits (0x3F800000 == 1.0)
    if owner_rows >= 6:
        scores[5].fill_(1.0)

    # Row 6: clean upper-byte separation -> triggers Pass-0 early exit (bin_count0 == remaining)
    if owner_rows >= 7:
        bits6 = scores[6].view(torch.int32)
        # Exactly local_topk elements in byte-3 bin 0xC2 (float ~16..64), rest in 0xBF (float ~1..2).
        bits6.fill_(0x3F800000)
        bits6[:local_topk] = 0x42000000 + torch.arange(local_topk, dtype=torch.int32) * 17

    # Row 7: same top byte (0x40), clean separation in byte 2 -> triggers Pass-1 early exit
    if owner_rows >= 8:
        bits7 = scores[7].view(torch.int32)
        bits7.fill_(0x40100000)
        bits7[1 : 1 + local_topk] = 0x40800000 + torch.arange(local_topk, dtype=torch.int32) * 3

    # Row 8: same top 2 bytes (0x4000), clean separation in byte 1 -> triggers Pass-2 early exit
    if owner_rows >= 9:
        bits8 = scores[8].view(torch.int32)
        bits8.fill_(0x40001000)
        bits8[2 : 2 + local_topk] = 0x40008000 + (torch.arange(local_topk, dtype=torch.int32) % 256)

    return indices.contiguous(), scores.contiguous()


@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("topk", (512, 2048))
@pytest.mark.parametrize("use_counts", (False, True))
@pytest.mark.parametrize("group_records", (0, 8))
def test_owner_topk_fused_bit_exact_vs_original_oracle(
    world: int, topk: int, use_counts: bool, group_records: int
):
    """Verify owner_topk_fused matches the independent [L2G +] 6-kernel pipeline bit-for-bit."""
    # Choose rows not divisible by world to exercise partial tail ownership on last rank.
    owner_rows = 9
    rows = world * owner_rows - 1
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False  # Inactive row on last rank
    if rows > 6:
        active[6] = False  # Inactive row on rank 0

    indices, scores = _build_adversarial_inputs(
        owner_rows=owner_rows, world=world, local_topk=topk, seed=4740 + world * 100 + topk
    )
    if group_records > 0:
        # Keep non-negative local IDs in range so L2G global IDs stay well below int32 max.
        indices = torch.where(indices >= 0, indices % 200_000, indices).contiguous()
    counts = (
        torch.randint(-2, topk + 5, (owner_rows, world), dtype=torch.int32).contiguous()
        if use_counts
        else None
    )

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        exp_ids, exp_send = _original_6kernel_oracle(
            indices,
            scores,
            counts,
            active,
            r,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            group_records=group_records,
        )

        # 1. Raw int32 mode (encode_bf16=False)
        out_raw = torch.empty((owner_rows, topk), dtype=torch.int32)
        owner_topk_fused(
            indices,
            scores,
            counts,
            active,
            rank_t,
            out_raw,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=False,
            group_records=group_records,
        )
        assert torch.equal(out_raw, exp_ids)

        # 2. Fused BF16-encoded broadcast tx_buf mode (encode_bf16=True)
        out_send = torch.full((rows, topk * 4), 123.0, dtype=torch.bfloat16)
        owner_topk_fused(
            indices,
            scores,
            counts,
            active,
            rank_t,
            out_send,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
            encode_bf16=True,
            group_records=group_records,
        )
        assert torch.equal(out_send.view(torch.uint16), exp_send.view(torch.uint16))


@pytest.mark.parametrize("world", (2, 3, 4))
def test_prepared_owner_topk_fused_multi_rank_end_to_end(monkeypatch, world: int):
    """End-to-end multi-rank PreparedOwnerTopK with fused op + BF16 AllReduce sum matches oracle."""
    topk = 512
    rows = 10
    owner_rows = -(-rows // world)
    torch.manual_seed(9000 + world)
    per_rank_ids = [torch.randint(-1, 50_000, (rows, topk), dtype=torch.int32) for _ in range(world)]
    per_rank_scores = [torch.randn((rows, topk), dtype=torch.float32) for _ in range(world)]
    for r in range(world):
        per_rank_scores[r] = torch.where(per_rank_ids[r] >= 0, per_rank_scores[r], -float("inf"))
    active = torch.tensor([True] * (rows - 1) + [False], dtype=torch.bool)

    # Assemble rank-major staged candidates per owner rank.
    staged_ids_by_rank = []
    staged_scores_by_rank = []
    for owner in range(world):
        start = owner * owner_rows
        end = min(rows, start + owner_rows)
        s_ids = torch.full((owner_rows, world * topk), -1, dtype=torch.int32)
        s_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32)
        for p in range(world):
            if end > start:
                s_ids[: end - start, p * topk : (p + 1) * topk] = per_rank_ids[p][start:end]
                s_sc[: end - start, p * topk : (p + 1) * topk] = per_rank_scores[p][start:end]
        staged_ids_by_rank.append(s_ids.contiguous())
        staged_scores_by_rank.append(s_sc.contiguous())

    # Capture each rank's BF16 send buffer from fused PreparedOwnerTopK, sum them, and decode.
    rank_sends: list[torch.Tensor] = []

    class _FakeStage:
        def __init__(self, local_indices, local_scores, *, runtime, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.counts = None
            self._rank = runtime.rank

        def functional(self, *, session):
            return self

        def __call__(self, *_a, **_kw):
            return staged_ids_by_rank[self._rank], staged_scores_by_rank[self._rank]

    class _FakeAllReduce:
        def __init__(self, send, received, **_kw):
            self.received = received

        def functional(self, *, session):
            return self

        def __call__(self, send):
            rank_sends.append(send.clone())
            return send

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr("hyperflare_recipes.components.row_ownership.PreparedAllReduce", _FakeAllReduce)

    owners = []
    for r in range(world):
        rt = SimpleNamespace(world_size=world, rank=r)
        op = PreparedOwnerTopK(
            per_rank_ids[r],
            per_rank_scores[r],
            active,
            torch.tensor([r], dtype=torch.int64),
            torch.empty((rows, topk), dtype=torch.int32),
            owner_runtime=rt,
            reduction_runtime=rt,
            session=None,
            coordinator=None,
            name=f"fused_test_r{r}",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )
        assert op.use_fused is True
        assert op.converts_l2g is False
        assert op.candidates is None
        assert op.fold is None
        owners.append(op.functional(session=None))

    for r in range(world):
        owners[r](per_rank_ids[r], per_rank_scores[r], active)

    assert len(rank_sends) == world
    # Exact BF16 sum across all ranks reconstructs every byte of every row bit-identically.
    summed = torch.zeros_like(rank_sends[0], dtype=torch.float32)
    for s in rank_sends:
        summed += s.float()
    decoded = summed.to(torch.uint8).contiguous().view(torch.int32).reshape(rows, topk)

    # Compare against oracle per-row output across all owner ranks.
    expected = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(world):
        exp_ids, _ = _original_6kernel_oracle(
            staged_ids_by_rank[r],
            staged_scores_by_rank[r],
            None,
            active,
            r,
            rows=rows,
            owner_rows=owner_rows,
            world=world,
            local_topk=topk,
            topk=topk,
        )
        start = r * owner_rows
        end = min(rows, start + owner_rows)
        if end > start:
            expected[start:end] = exp_ids[: end - start]

    assert torch.equal(decoded, expected)


def test_owner_topk_fused_meta_fake_tracing():
    """Verify owner_topk_fused (wrap_triton, no flare:: custom op) and PreparedOwnedRowAllGather trace cleanly
    under FakeTensorMode (CPU + CUDA fake) and torch.compile(fullgraph=True)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.row_ownership import (
        PreparedOwnedRowAllGather,
        _owned_row_allgather_op,
    )

    # Subtract #3: owner_topk_fused must NOT register a net-new flare:: custom op.
    assert not hasattr(torch.ops.flare, "owner_topk_fused")
    assert hasattr(torch.ops.flare, "owned_row_allgather")

    # CPU FakeTensorMode + CUDA FakeTensorMode (exercises real torch.library.wrap_triton without a GPU).
    for fake_dev in ("cpu", "cuda"):
        with FakeTensorMode():
            indices = torch.empty((4, 1536), dtype=torch.int32, device=fake_dev)
            scores = torch.empty((4, 1536), dtype=torch.float32, device=fake_dev)
            active = torch.empty((12,), dtype=torch.bool, device=fake_dev)
            rank = torch.empty((1,), dtype=torch.int64, device=fake_dev)
            out_bf16 = torch.empty((12, 2048), dtype=torch.bfloat16, device=fake_dev)
            owner_topk_fused(
                indices,
                scores,
                None,
                active,
                rank,
                out_bf16,
                rows=12,
                owner_rows=4,
                world=3,
                local_topk=512,
                topk=512,
                encode_bf16=True,
                group_records=0,
            )
            assert tuple(out_bf16.shape) == (12, 2048)
            assert out_bf16.dtype == torch.bfloat16

            out_i32 = torch.empty((4, 512), dtype=torch.int32, device=fake_dev)
            owner_topk_fused(
                indices,
                scores,
                None,
                active,
                rank,
                out_i32,
                rows=12,
                owner_rows=4,
                world=3,
                local_topk=512,
                topk=512,
                encode_bf16=False,
                group_records=8,
            )
            assert tuple(out_i32.shape) == (4, 512)
            assert out_i32.dtype == torch.int32

            gathered = torch.empty((3, 4, 512), dtype=torch.int32, device=fake_dev)
            _owned_row_allgather_op(out_i32, gathered, [out_i32], 0)
            assert tuple(gathered.shape) == (3, 4, 512)
            assert gathered.dtype == torch.int32

    # PreparedOwnedRowAllGather.__call__ traces cleanly under BOTH FakeTensorMode and torch.compile(fullgraph=True).
    class _FakeRT:
        world_size = 3
        rank = 0
        shard_capacity = 4 * 512 * 4

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, plan=None, out=None):
            del plan
            for r in range(self.world_size):
                out[r].copy_(src + r)
            return out

    fake_session = SimpleNamespace(prepare=lambda reqs, **kw: None)
    ag_even = PreparedOwnedRowAllGather(
        torch.zeros((4, 512), dtype=torch.int32),
        torch.zeros((12, 512), dtype=torch.int32),
        runtime=_FakeRT(),
        session=fake_session,
        coordinator=None,
        name="fake.ag.even",
        buffers=SharedBuffers({}, "cpu"),
    )
    ag_odd = PreparedOwnedRowAllGather(
        torch.zeros((4, 512), dtype=torch.int32),
        torch.zeros((10, 512), dtype=torch.int32),
        runtime=_FakeRT(),
        session=fake_session,
        coordinator=None,
        name="fake.ag.odd",
        buffers=SharedBuffers({}, "cpu"),
    )

    @torch.compile(fullgraph=True, backend="eager")
    def _compiled_ag_even(s, d):
        return ag_even(s, output=d)

    @torch.compile(fullgraph=True, backend="eager")
    def _compiled_ag_odd(s):
        return ag_odd(s)

    c_src = torch.full((4, 512), 7, dtype=torch.int32)
    c_dst = torch.empty((12, 512), dtype=torch.int32)
    c_out_even = _compiled_ag_even(c_src, c_dst)
    assert c_out_even is c_dst
    assert torch.equal(c_out_even[:4], torch.full((4, 512), 7, dtype=torch.int32))
    assert torch.equal(c_out_even[4:8], torch.full((4, 512), 8, dtype=torch.int32))
    assert torch.equal(c_out_even[8:12], torch.full((4, 512), 9, dtype=torch.int32))

    c_out_odd = _compiled_ag_odd(c_src)
    assert tuple(c_out_odd.shape) == (10, 512)
    assert torch.equal(c_out_odd[8:10], torch.full((2, 512), 9, dtype=torch.int32))

    ag_even.functional(session=fake_session)
    with FakeTensorMode():
        f_src = torch.empty((4, 512), dtype=torch.int32)
        f_dst = torch.empty((12, 512), dtype=torch.int32)
        f_out = ag_even(f_src, output=f_dst)
        assert f_out is f_dst
        assert tuple(f_out.shape) == (12, 512) and f_out.dtype == torch.int32


def test_prepared_owner_topk_registers_warmup_and_prepare_kernel_finalizers(monkeypatch):
    """CUDA PreparedOwnerTopK registers warmup_triton + _init_handles() and PreparedOwnedRowAllGather registers prepare_kernel."""
    from hyperflare_recipes.components import row_ownership as ro_mod
    from ignition.preparation import triton as triton_prep

    finalizers: list[object] = []
    declared_requests: list[tuple[object, tuple, object]] = []
    warmup_calls: list[tuple[object, tuple, dict]] = []
    init_handles_calls: list[bool] = []
    prepare_kernel_calls: list[bool] = []

    class _FakeCompiled:
        def _init_handles(self):
            init_handles_calls.append(True)

    def _spy_register_finalizer(session, cb, **_kw):
        finalizers.append((session, cb))

    def _spy_declare(session, requests, *, coordinator=None):
        declared_requests.append((session, tuple(requests), coordinator))

    def _spy_warmup_triton(kernel, args, grid, **opts):
        warmup_calls.append((kernel, grid, opts))
        return _FakeCompiled()

    class _FakeStage:
        def __init__(self, local_indices, local_scores, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.counts = None
            self.plan = SimpleNamespace(tag="stage_plan")

    class _FakeTensorMeta:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type="cuda")

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return torch.empty((), dtype=self.dtype).element_size()

        def data_ptr(self):
            return 4096

        def view(self, *shape):
            return _FakeTensorMeta(tuple(shape), self.dtype)

    buffer_allocs: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _FakeBuffers:
        def zeros(self, shape, dtype):
            buffer_allocs.append((tuple(shape), dtype))
            return _FakeTensorMeta(tuple(shape), dtype)

    # Intercept torch.device("cuda") checks + torch.empty inside _warmup_fused_triton without touching any GPU.
    real_torch_device = torch.device
    real_torch_empty = torch.empty

    def _fake_device(arg):
        if getattr(arg, "type", None) == "cuda":
            return SimpleNamespace(type="cuda")
        return real_torch_device(arg)

    def _fake_empty(shape, *, dtype=None, device=None):
        if getattr(device, "type", None) == "cuda":
            return _FakeTensorMeta(tuple(shape), dtype)
        return real_torch_empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr(owner_topk, "register_finalizer", _spy_register_finalizer)
    monkeypatch.setattr(ro_mod, "register_finalizer", _spy_register_finalizer)
    monkeypatch.setattr(ro_mod, "declare", _spy_declare)
    monkeypatch.setattr(triton_prep, "warmup_triton", _spy_warmup_triton)
    monkeypatch.setattr(torch, "device", _fake_device)
    monkeypatch.setattr(torch, "empty", _fake_empty)

    rows, topk, world = 64, 512, 3
    owner_rt = SimpleNamespace(world_size=world, rank=0)
    ag_rt = SimpleNamespace(
        world_size=world,
        rank=0,
        group=object(),
        shard_capacity=22 * 512 * 4,
        all_gather_to_dst=lambda src, *, plan=None, out=None: out,
        prepare_kernel=lambda: prepare_kernel_calls.append(True),
    )
    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda grp: [0, 1, 2])
    fake_session = object()
    op = PreparedOwnerTopK(
        _FakeTensorMeta((rows, topk), torch.int32),
        _FakeTensorMeta((rows, topk), torch.float32),
        _FakeTensorMeta((rows,), torch.bool),
        _FakeTensorMeta((1,), torch.int64),
        _FakeTensorMeta((rows, topk), torch.int32),
        owner_runtime=owner_rt,
        allgather_runtime=ag_rt,
        fused=True,
        group_records=8,
        session=fake_session,
        coordinator=None,
        name="warm_test",
        buffers=_FakeBuffers(),
    )
    # PreparedOwnedRowAllGather declared its plan + collective and routed staging through buffers.
    assert len(declared_requests) == 1
    decl_session, decl_reqs, decl_coord = declared_requests[0]
    assert decl_session is fake_session and decl_coord is None and len(decl_reqs) == 1
    assert decl_reqs[0].name == "warm_test.selected"
    assert decl_reqs[0].collective.key == "warm_test.selected"
    assert decl_reqs[0].collective.ranks == (0, 1, 2)
    assert ((3 * 22, 512), torch.int32) in buffer_allocs
    assert tuple(op.allgather._gather_staging.shape) == (3, 22, 512)
    assert op.plans() == (("transport", op.transport.plan), ("replication", op.allgather.plan))
    assert op.converts_l2g is True
    # Both prepare_kernel (for SmP2PAllGather) and _warmup_fused_triton (for _fused_owner_topk_kernel) registered!
    assert len(finalizers) == 2
    assert all(s is fake_session for s, _ in finalizers)
    for _, cb in finalizers:
        cb()
    assert prepare_kernel_calls == [True]
    assert len(warmup_calls) == 1
    kernel, grid, opts = warmup_calls[0]
    assert kernel is owner_topk._fused_owner_topk_kernel
    assert grid == (op.owner_rows,)
    assert opts["ROWS"] == 64
    assert opts["OWNER_ROWS"] == 22
    assert opts["WORLD"] == 3
    assert opts["LOCAL_TOPK"] == 512
    assert opts["WIDTH"] == 1536
    assert opts["K"] == 512
    assert opts["HAS_COUNTS"] is False
    assert opts["ENCODE_BF16"] is False
    assert opts["CONVERT_L2G"] is True
    assert opts["GROUP_RECS"] == 8
    assert opts["BLOCK_SIZE"] == 512
    assert opts["num_warps"] == 4
    # Must NOT pass num_ctas/num_stages so warmup_triton matches wrap_triton's Config.all_kwargs() key!
    assert "num_ctas" not in opts
    assert "num_stages" not in opts
    assert owner_topk._fused_launch_config(2048) == (512, 4)
    assert owner_topk._fused_launch_config(4096) == (1024, 8)
    assert owner_topk._fused_launch_config(8192) == (1024, 8)
    assert init_handles_calls == [True]
    assert op._compiled_fused is not None


def test_owner_topk_fused_and_allgather_input_validation(monkeypatch):
    """owner_topk_fused and PreparedOwnedRowAllGather reject invalid dimensions, runtimes, capacities, and operands."""
    from b12x.comm import pcie
    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import PreparedOwnedRowAllGather

    rows, owner_rows, world, topk = 6, 3, 2, 16
    width = world * topk
    idx = torch.zeros((owner_rows, width), dtype=torch.int32)
    sc = torch.zeros((owner_rows, width), dtype=torch.float32)
    act = torch.ones((rows,), dtype=torch.bool)
    rk = torch.tensor([0], dtype=torch.int64)
    out = torch.zeros((owner_rows, topk), dtype=torch.int32)

    # Reject non-positive dimensions and width >= 1 << 20 (20-bit counter bound).
    with pytest.raises(ValueError, match="dimensions must be positive"):
        owner_topk.owner_topk_fused(idx, sc, None, act, rk, out, rows, owner_rows, world, topk, 0, False)
    with pytest.raises(ValueError, match="20-bit packed histogram"):
        owner_topk.owner_topk_fused(idx, sc, None, act, rk, out, rows, owner_rows, 2, 1 << 19, topk, False)
    # Reject non-contiguous indices or mismatched dtypes/shapes.
    with pytest.raises(ValueError, match="indices must be contiguous"):
        owner_topk.owner_topk_fused(
            torch.zeros((owner_rows, width * 2), dtype=torch.int32)[:, ::2],
            sc, None, act, rk, out, rows, owner_rows, world, topk, topk, False,
        )
    with pytest.raises(ValueError, match="scores must be contiguous"):
        owner_topk.owner_topk_fused(idx, sc.to(torch.float16), None, act, rk, out, rows, owner_rows, world, topk, topk, False)
    with pytest.raises(ValueError, match="out must be contiguous"):
        owner_topk.owner_topk_fused(idx, sc, None, act, rk, out.to(torch.int64), rows, owner_rows, world, topk, topk, False)
    with pytest.raises(ValueError, match="rank must be 1-element int64"):
        owner_topk.owner_topk_fused(idx, sc, None, act, rk.to(torch.int32), out, rows, owner_rows, world, topk, topk, False)

    declared: list[tuple[tuple, object]] = []
    fake_session = SimpleNamespace(prepare=lambda reqs, **kw: declared.append((tuple(reqs), kw.get("coordinator"))))

    # PreparedOwnedRowAllGather rejects DmaAllReduce, runtimes requiring plan=, runtimes lacking prepare_kernel,
    # and runtimes lacking positive shard_capacity (no self-satisfying default=shard_bytes fallback).
    ag_src = torch.zeros((owner_rows, topk), dtype=torch.int32)
    ag_dst = torch.zeros((rows, topk), dtype=torch.int32)
    def cpu_bufs():
        return SharedBuffers({}, "cpu")

    dma_stub = object.__new__(pcie.DmaAllReduce)
    dma_stub.world_size = 2
    dma_stub.rank = 0
    assert PreparedOwnedRowAllGather.fits(ag_src, dma_stub, output=ag_dst) is False
    with pytest.raises(ValueError, match="SmP2PAllGather-compatible"):
        PreparedOwnedRowAllGather(
            ag_src, ag_dst, runtime=dma_stub, session=fake_session, coordinator=None, name="bad.dma", buffers=cpu_bufs()
        )

    class _RequiresPlanAG:
        world_size = 2
        rank = 0
        shard_capacity = 4096

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, plan, out=None):
            return out

    assert PreparedOwnedRowAllGather.fits(ag_src, _RequiresPlanAG(), output=ag_dst) is False
    with pytest.raises(ValueError, match="SmP2PAllGather-compatible"):
        PreparedOwnedRowAllGather(
            ag_src, ag_dst, runtime=_RequiresPlanAG(), session=fake_session, coordinator=None, name="bad.plan", buffers=cpu_bufs()
        )

    class _NoCapAG:
        world_size = 2
        rank = 0

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, out=None):
            return out

    assert PreparedOwnedRowAllGather.fits(ag_src, _NoCapAG(), output=ag_dst) is False
    with pytest.raises(ValueError, match="shard_capacity"):
        PreparedOwnedRowAllGather(
            ag_src, ag_dst, runtime=_NoCapAG(), session=fake_session, coordinator=None, name="bad.nocap", buffers=cpu_bufs()
        )

    # Valid SM-P2P stub: fits(), declares plan + collective, routes staging through buffers, validates source/output.
    class _StubAG:
        world_size = 2
        rank = 0
        shard_capacity = 4096
        slab_bytes = 8192

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, plan=None, out):
            del plan
            out[0].copy_(src)
            out[1].copy_(src)

    assert PreparedOwnedRowAllGather.fits(ag_src, _StubAG()) is True
    assert PreparedOwnedRowAllGather.fits(ag_src, _StubAG(), output=ag_dst) is True
    # Undersized shard_capacity is rejected by fits().
    tiny_stub = _StubAG()
    tiny_stub.shard_capacity = 16
    assert PreparedOwnedRowAllGather.fits(ag_src, tiny_stub, output=ag_dst) is False

    # Passing buffers=None fails closed (no silent raw torch.empty fallback).
    with pytest.raises(ValueError, match="SharedBuffers-compatible"):
        PreparedOwnedRowAllGather(
            ag_src, ag_dst, runtime=_StubAG(), session=fake_session, coordinator=None, name="bad.nobufs", buffers=None
        )

    ag = PreparedOwnedRowAllGather(
        ag_src, ag_dst, runtime=_StubAG(), session=fake_session, coordinator=None, name="ok.even", buffers=cpu_bufs()
    )
    assert ag._gather_staging is None
    assert ag.plan is not None
    assert declared[-1][0][0].name == "ok.even"
    assert declared[-1][0][0].collective.ranks == (0, 1)

    # Coordinator requires an established process group on the runtime.
    with pytest.raises(ValueError, match="established process group"):
        PreparedOwnedRowAllGather(
            ag_src, ag_dst, runtime=_StubAG(), session=fake_session, coordinator=object(), name="need.group", buffers=cpu_bufs()
        )

    # Mismatched process group size (len(ranks) != runtime.world_size) must be rejected!
    mismatched_stub = _StubAG()
    mismatched_stub.group = object()
    with monkeypatch.context() as mp:
        mp.setattr(ro_mod.dist, "get_process_group_ranks", lambda grp: [0])
        with pytest.raises(ValueError, match=r"process group size \(1\) must match runtime world_size \(2\)"):
            PreparedOwnedRowAllGather(
                ag_src, ag_dst, runtime=mismatched_stub, session=fake_session, coordinator=None, name="bad.pgsize", buffers=cpu_bufs()
            )

    # CUDA device requires an established process group even when coordinator=None.
    with monkeypatch.context() as mp:
        real_dev_fn = torch.device
        mp.setattr(
            torch,
            "device",
            lambda d: SimpleNamespace(type="cuda") if getattr(d, "type", None) == "cuda" else real_dev_fn(d),
        )
        with pytest.raises(ValueError, match="established process group"):
            ro_mod._owned_row_allgather_collective(
                _StubAG(), key="cuda.need.group", device=SimpleNamespace(type="cuda"), require_group=False
            )

    # When runtime has a valid group, collective ranks come from dist.get_process_group_ranks(group).
    grouped_stub = _StubAG()
    grouped_stub.group = object()
    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda grp: [2, 3])
    fake_coord = object()
    PreparedOwnedRowAllGather(
        ag_src, ag_dst, runtime=grouped_stub, session=fake_session, coordinator=fake_coord, name="ok.grouped", buffers=cpu_bufs()
    )
    assert declared[-1][0][0].collective.ranks == (2, 3)
    assert declared[-1][1] is fake_coord

    # Odd rows pre-allocate _gather_staging via a distinct named 2D SharedBuffers key (invariant shape[1:] == (cols,)
    # across capacities AND zero ordinal collision with PreparedOwnedRowBroadcast sharing the same backing dict).
    shared_backing: dict = {}
    ag_odd_small = PreparedOwnedRowAllGather(
        torch.ones((owner_rows, topk), dtype=torch.int32),
        torch.zeros((rows - 1, topk), dtype=torch.int32),
        runtime=_StubAG(),
        session=fake_session,
        coordinator=None,
        name="ok.odd.small",
        buffers=SharedBuffers(shared_backing, "cpu"),
    )
    assert ag_odd_small._gather_staging is not None
    assert "owned_row_allgather.staging" in shared_backing
    assert tuple(ag_odd_small._gather_staging.shape) == (world, owner_rows, topk)
    assert torch.equal(ag_odd_small(), torch.ones((rows - 1, topk), dtype=torch.int32))
    # Reusing the same SharedBuffers backing dict at a larger odd capacity must NOT fail shape[1:] check.
    ag_odd_large = PreparedOwnedRowAllGather(
        torch.ones((owner_rows + 2, topk), dtype=torch.int32),
        torch.zeros((world * (owner_rows + 2) - 1, topk), dtype=torch.int32),
        runtime=_StubAG(),
        session=fake_session,
        coordinator=None,
        name="ok.odd.large",
        buffers=SharedBuffers(shared_backing, "cpu"),
    )
    assert tuple(ag_odd_large._gather_staging.shape) == (world, owner_rows + 2, topk)

    # Deferred functional() finalization (matching RecordedPreparationSession): calling .functional(session=...)
    # before prepare_call(state) runs must keep _gather_staging alive for rows % world != 0, then release it
    # when session finalizers execute. Capturing staging by value ensures prepare(state) still works even after release.
    deferred_finalizers: list = []
    deferred_reqs: list = []
    monkeypatch.setattr(
        ro_mod,
        "register_finalizer",
        lambda sess, cb, **_kw: deferred_finalizers.append(cb),
    )
    deferred_session = SimpleNamespace(prepare=lambda reqs, **kw: deferred_reqs.extend(reqs))
    ag_deferred = PreparedOwnedRowAllGather(
        torch.ones((owner_rows, topk), dtype=torch.int32),
        torch.zeros((rows - 1, topk), dtype=torch.int32),
        runtime=_StubAG(),
        session=deferred_session,
        coordinator=None,
        name="ok.deferred",
        buffers=SharedBuffers({}, "cpu"),
    ).functional(session=deferred_session)
    assert ag_deferred._gather_staging is not None
    assert len(deferred_finalizers) == 1
    # Running prepare_call(state) before finalizers (exact RecordedPreparationSession.tune() order) must succeed!
    prep_call = deferred_reqs[-1].prepare_call(ro_mod._OwnedRowAllGatherState(runtime=_StubAG()))
    prep_call.run()
    assert ag_deferred._gather_staging is not None
    # Executing session finalizers clears source, output, and _gather_staging.
    for cb in deferred_finalizers:
        cb()
    assert ag_deferred.source is None
    assert ag_deferred.output is None
    assert ag_deferred._gather_staging is None
    # Staging was captured by value in prepare(state), so invoking prepare_call after release still succeeds.
    prep_call_post = deferred_reqs[-1].prepare_call(ro_mod._OwnedRowAllGatherState(runtime=_StubAG()))
    prep_call_post.run()
    monkeypatch.undo()

    # Verify pcie.SmP2PAllGather export recognition (still requiring callable prepare_kernel + all_gather_to_dst),
    # CUDA CompileJob (gated on threads > 0), and public b12x.preparation.load_programs materialization.
    from b12x.preparation import CompileJob

    sentinel_launcher = SimpleNamespace(tag="sm_p2p_launcher", __b12x_programs__=())

    class _FakeSmP2P:
        def __init__(self, *, rank=0, world_size=2, threads=256, shard_capacity=4096):
            self.rank = rank
            self.world_size = world_size
            self.threads = threads
            self.shard_capacity = shard_capacity
            self.slab_bytes = 8192
            self._prepared_launcher = None
            self.prepare_calls = 0

        def prepare_kernel(self):
            self.prepare_calls += 1
            self._prepared_launcher = sentinel_launcher

        def all_gather_to_dst(self, src, *, plan=None, out=None):
            return out

    class _BrokenSmP2P(_FakeSmP2P):
        prepare_kernel = None  # Even an SmP2PAllGather subclass without callable prepare_kernel must be rejected!

    with monkeypatch.context() as mp:
        mp.setattr(pcie, "SmP2PAllGather", _FakeSmP2P, raising=False)
        mp.setattr(pcie, "PCIeSmP2PAllGather", None, raising=False)
        assert ro_mod._is_sm_p2p_allgather_runtime(_BrokenSmP2P()) is False
        sm_rt = _FakeSmP2P(rank=1, world_size=3, threads=128)
        assert ro_mod._is_sm_p2p_allgather_runtime(sm_rt) is True

        # Non-CUDA SmP2PAllGather plan declares compile_jobs=().
        cpu_plan = ro_mod._owned_row_allgather_plan(
            sm_rt, rows=5, owner_rows=2, cols=16, dtype=torch.int32, shard_capacity=4096, device=torch.device("cpu")
        )
        assert cpu_plan._compile_jobs(None, SimpleNamespace(ordinal=0)) == ()

        # CUDA SmP2PAllGather plan declares exact _get_compiled_sm_p2p_all_gather CompileJob and calls
        # runtime.prepare_kernel() + public b12x.preparation.load_programs(launcher).
        real_dev = torch.device
        mp.setattr(
            torch,
            "device",
            lambda d: SimpleNamespace(type="cuda") if getattr(d, "type", None) == "cuda" else real_dev(d),
        )
        # threads=0 on CUDA SmP2PAllGather must fail closed instead of silently skipping CompileJob.
        zero_thread_rt = _FakeSmP2P(rank=1, world_size=3, threads=0)
        with pytest.raises(RuntimeError, match="invalid threads=0"):
            ro_mod._owned_row_allgather_plan(
                zero_thread_rt,
                rows=5,
                owner_rows=2,
                cols=16,
                dtype=torch.int32,
                shard_capacity=4096,
                device=SimpleNamespace(type="cuda"),
            )

        cuda_plan = ro_mod._owned_row_allgather_plan(
            sm_rt,
            rows=5,
            owner_rows=2,
            cols=16,
            dtype=torch.int32,
            shard_capacity=4096,
            device=SimpleNamespace(type="cuda"),
        )
        jobs = cuda_plan._compile_jobs(None, SimpleNamespace(ordinal=2))
        assert len(jobs) == 1
        assert jobs[0] == CompileJob.create(
            "b12x.comm.pcie._sm_allgather_cute:_get_compiled_sm_p2p_all_gather",
            world_size=3,
            rank=1,
            threads=128,
            device_index=CompileJob.DEVICE_ORDINAL,
        )
        loaded: list[object] = []
        mp.setattr(ro_mod, "load_programs", lambda prog: loaded.append(prog) or prog)
        mat_state = cuda_plan._materialize(None, SimpleNamespace(ordinal=2))
        assert sm_rt.prepare_calls == 1
        assert loaded == [sentinel_launcher]
        assert sm_rt._prepared_launcher is sentinel_launcher
        assert mat_state.runtime is sm_rt
        assert mat_state.__b12x_dependencies__ == (sentinel_launcher,)

    ag_odd_small.functional(session=None)
    assert ag_odd_small._gather_staging is None

    ag.functional(session=None)
    with pytest.raises(ValueError, match="explicit source tensor"):
        ag()
    with pytest.raises(ValueError, match="owned-row allgather source must have shape"):
        ag(torch.zeros((owner_rows, topk), dtype=torch.int64))
    with pytest.raises(ValueError, match="owned-row allgather source must have shape"):
        ag(torch.zeros((owner_rows + 1, topk), dtype=torch.int32))
    with pytest.raises(ValueError, match="owned-row allgather output must have shape"):
        ag(ag_src, output=torch.zeros((rows, topk), dtype=torch.int64))


def test_prepared_owner_topk_default_non_fused_plans_and_validation(monkeypatch):
    """Default PreparedOwnerTopK stays non-fused (preserving Kimi-3.1 plans('owner')), validates fused/L2G/out/active upfront."""
    from hyperflare_recipes.components import candidate_selection as cs_mod
    from hyperflare_recipes.components import row_ownership as ro_mod

    transport_calls: list[tuple] = []
    broadcast_outputs: list[torch.Tensor | None] = []

    class _FakeStage:
        def __init__(self, local_indices, local_scores, *, runtime, local_counts=None, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.local_counts = local_counts
            self.counts = None if local_counts is None else torch.zeros((1, runtime.world_size), dtype=torch.int32)
            self.dependencies = []
            self.plan = SimpleNamespace(tag="stage_plan")
            self._world = runtime.world_size

        def functional(self, *, session):
            self.local_indices = self.local_scores = self.local_counts = None
            return self

        def __call__(self, *args, **kwargs):
            transport_calls.append((args, kwargs))
            rows = args[0].shape[0]
            owner_rows = -(-rows // self._world)
            width = args[0].shape[1] * self._world
            ids = torch.zeros((owner_rows, width), dtype=torch.int32)
            sc = torch.zeros((owner_rows, width), dtype=torch.float32)
            if self.counts is not None:
                return ids, sc, torch.full((owner_rows, self._world), args[0].shape[1], dtype=torch.int32)
            return ids, sc

    class _FakeCandidateRows:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, *args):
            if not args:
                return None
            packed = args[0]
            return packed[..., 0], packed[..., 1].to(torch.int32), torch.full((packed.shape[0],), packed.shape[1], dtype=torch.int32)

    class _FakeFold:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace(tag="fold_plan")

        def functional(self, *, session):
            return self

        def __call__(self, *args):
            if not args:
                return None
            return torch.full((args[0].shape[0], 16), 7, dtype=torch.int32)

    class _FakeAllReduce:
        def __init__(self, send, received, **_kw):
            self.plan = SimpleNamespace(tag="allreduce_plan")
            self.received = received

        def functional(self, *, session):
            return self

        def __call__(self, send):
            return send

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr(owner_topk, "PreparedCandidateRows", _FakeCandidateRows)
    monkeypatch.setattr(owner_topk, "PreparedOrderedRowTopK", _FakeFold)
    monkeypatch.setattr(ro_mod, "PreparedAllReduce", _FakeAllReduce)

    # 1. Default fused=False preserves Kimi-3.1 shape (world=16, topk=2048, width=32768) and plans("owner").
    kimi_world, kimi_rows, kimi_topk = 16, 16, 2048
    kimi_rt = SimpleNamespace(world_size=kimi_world, rank=0)
    sel = cs_mod.PreparedCandidateSelection(
        torch.zeros((kimi_rows, kimi_topk), dtype=torch.int32),
        torch.zeros((kimi_rows, kimi_topk), dtype=torch.float32),
        torch.arange(kimi_rows, dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.zeros((kimi_rows, kimi_topk), dtype=torch.int32),
        world=kimi_world,
        gather_runtime=None,
        owner_runtime=kimi_rt,
        reduction_runtime=kimi_rt,
        session=None,
        coordinator=None,
        name="kimi31",
        buffers=SharedBuffers({}, "cpu"),
        alternatives=("owner",),
    )
    assert sel.owner.use_fused is False
    assert sel.owner.fold is not None
    assert sel.owner.broadcast is not None
    assert sel.plans("owner") == (
        ("transport", sel.owner.transport.plan),
        ("selection", sel.owner.fold.plan),
        ("replication", sel.owner.broadcast.reduction.plan),
    )

    # 2. Explicit fused=True validates CUDA 16-byte row-stride alignment (width % 4 == 0, topk % 4 == 0),
    #    width < (1 << 20), and rejects group_records > 0 when fused=False.
    rt2 = SimpleNamespace(world_size=2, rank=0)
    with pytest.raises(ValueError, match="group_records > 0 requires fused=True"):
        PreparedOwnerTopK(
            torch.zeros((4, 16), dtype=torch.int32),
            torch.zeros((4, 16), dtype=torch.float32),
            torch.ones((4,), dtype=torch.bool),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((4, 16), dtype=torch.int32),
            owner_runtime=rt2,
            reduction_runtime=rt2,
            session=None,
            coordinator=None,
            name="bad_l2g",
            buffers=SharedBuffers({}, "cpu"),
            group_records=8,
        )

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, *, ptr: int = 4096):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type="cuda")
            self._ptr = ptr

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self._ptr

    real_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda d: SimpleNamespace(type="cuda") if getattr(d, "type", None) == "cuda" else real_device(d),
    )
    # world=2, local_topk=257 -> width=514 (width % 4 != 0) must fail at __init__ on CUDA when fused=True.
    with pytest.raises(ValueError, match="16-byte-aligned row strides"):
        PreparedOwnerTopK(
            _FakeCudaTensor((4, 257), torch.int32),
            _FakeCudaTensor((4, 257), torch.float32),
            _FakeCudaTensor((4,), torch.bool),
            _FakeCudaTensor((1,), torch.int64),
            _FakeCudaTensor((4, 512), torch.int32),
            owner_runtime=rt2,
            reduction_runtime=rt2,
            session=None,
            coordinator=None,
            name="bad_cuda_width",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )
    # topk=18 (topk % 4 != 0) must also fail at __init__ on CUDA when fused=True.
    with pytest.raises(ValueError, match="16-byte-aligned row strides"):
        PreparedOwnerTopK(
            _FakeCudaTensor((4, 16), torch.int32),
            _FakeCudaTensor((4, 16), torch.float32),
            _FakeCudaTensor((4,), torch.bool),
            _FakeCudaTensor((1,), torch.int64),
            _FakeCudaTensor((4, 18), torch.int32),
            owner_runtime=rt2,
            reduction_runtime=rt2,
            session=None,
            coordinator=None,
            name="bad_cuda_topk",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )
    # Unaligned concrete CUDA bulk output pointer must fail at __init__ when fused=True, while
    # _fused_owner_topk_kernel explicitly disables alignment specialization on Active and Rank so
    # tiled slices (e.g. active[start:end] at non-16B offsets) remain capture-safe.
    assert set(owner_topk._fused_owner_topk_kernel.do_not_specialize_on_alignment) >= {"Active", "Rank"}
    with pytest.raises(ValueError, match="16-byte-aligned output pointer"):
        PreparedOwnerTopK(
            _FakeCudaTensor((4, 16), torch.int32),
            _FakeCudaTensor((4, 16), torch.float32),
            _FakeCudaTensor((4,), torch.bool, ptr=4097),
            _FakeCudaTensor((1,), torch.int64, ptr=4104),
            _FakeCudaTensor((4, 16), torch.int32, ptr=4097),
            owner_runtime=rt2,
            reduction_runtime=rt2,
            session=None,
            coordinator=None,
            name="bad_cuda_ptr",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )
    monkeypatch.setattr(torch, "device", real_device)

    # 3. Explicit allgather_runtime MUST fail closed with the specific capacity/alignment/rank error
    #    (never silently downgrade to PreparedOwnedRowBroadcast); callers use PreparedOwnedRowAllGather.fits(...)
    #    to select transport per capacity, and mixed-transport SharedBuffers catalogs never collide on ordinals!
    class _NoCapAG:
        world_size = 2
        rank = 0

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, out=None):
            return out

    with pytest.raises(ValueError, match="shard_capacity"):
        PreparedOwnerTopK(
            torch.zeros((4, 16), dtype=torch.int32),
            torch.zeros((4, 16), dtype=torch.float32),
            torch.ones((4,), dtype=torch.bool),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((4, 16), dtype=torch.int32),
            owner_runtime=rt2,
            reduction_runtime=rt2,
            allgather_runtime=_NoCapAG(),
            session=None,
            coordinator=None,
            name="ag_nocap_fail_closed",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )

    class _CappedAG:
        world_size = 4
        rank = 0
        shard_capacity = 32768

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, plan=None, out=None):
            del plan
            return out

    rt4 = SimpleNamespace(world_size=4, rank=0)
    capped_ag = _CappedAG()
    # rows=128, world=4, topk=512 -> owner_rows=32 -> shard_bytes=65536 > 32768 -> fails closed!
    with pytest.raises(ValueError, match=r"shard bytes \(65536\) exceeds runtime shard_capacity \(32768\)"):
        PreparedOwnerTopK(
            torch.zeros((128, 512), dtype=torch.int32),
            torch.zeros((128, 512), dtype=torch.float32),
            torch.ones((128,), dtype=torch.bool),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((128, 512), dtype=torch.int32),
            owner_runtime=rt4,
            reduction_runtime=rt4,
            allgather_runtime=capped_ag,
            session=None,
            coordinator=None,
            name="ag_oversized_fail_closed",
            buffers=SharedBuffers({}, "cpu"),
            fused=True,
        )

    # Mixed-transport descending catalog sharing ONE SharedBuffers backing dict (rows=128 broadcast + rows=3 allgather)
    # chosen explicitly via PreparedOwnedRowAllGather.fits(...) must NOT collide on SharedBuffers ordinals!
    mixed_backing: dict = {}
    for catalog_rows in (128, 3):
        cand_src = torch.zeros((-(-catalog_rows // 4), 512), dtype=torch.int32)
        use_ag = ro_mod.PreparedOwnedRowAllGather.fits(cand_src, capped_ag)
        assert use_ag is (catalog_rows == 3)
        op_mixed = PreparedOwnerTopK(
            torch.zeros((catalog_rows, 512), dtype=torch.int32),
            torch.zeros((catalog_rows, 512), dtype=torch.float32),
            torch.ones((catalog_rows,), dtype=torch.bool),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((catalog_rows, 512), dtype=torch.int32),
            owner_runtime=rt4,
            reduction_runtime=rt4,
            allgather_runtime=capped_ag if use_ag else None,
            session=SimpleNamespace(prepare=lambda reqs, **kw: None),
            coordinator=None,
            name=f"mixed_{catalog_rows}",
            buffers=SharedBuffers(mixed_backing, "cpu"),
            fused=True,
        )
        assert (op_mixed.allgather is not None) is use_ag
        assert (op_mixed.broadcast is not None) is (not use_ag)

    # 4. __call__ validates out and active BEFORE mutating local_counts or calling self.transport(...).
    sentinel_counts = torch.full((4,), 77, dtype=torch.int32)
    guarded_op = PreparedOwnerTopK(
        torch.zeros((4, 16), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.float32),
        torch.ones((4,), dtype=torch.bool),
        torch.tensor([0], dtype=torch.int64),
        torch.zeros((4, 16), dtype=torch.int32),
        owner_runtime=rt2,
        reduction_runtime=rt2,
        local_counts=sentinel_counts,
        session=None,
        coordinator=None,
        name="guard_order",
        buffers=SharedBuffers({}, "cpu"),
        fused=True,
    )
    transport_calls.clear()
    with pytest.raises(ValueError, match="out must be contiguous int32"):
        guarded_op(out=torch.zeros((4, 16), dtype=torch.int64))
    assert transport_calls == []
    assert torch.equal(sentinel_counts, torch.full((4,), 77, dtype=torch.int32))
    with pytest.raises(ValueError, match="active must be contiguous bool"):
        guarded_op(active=torch.ones((4,), dtype=torch.int32))
    assert transport_calls == []
    assert torch.equal(sentinel_counts, torch.full((4,), 77, dtype=torch.int32))

    # 5. fused=False forwards out= through PreparedOwnedRowBroadcast in both eager and functional modes.
    nonfused_op = PreparedOwnerTopK(
        torch.zeros((4, 16), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.float32),
        torch.ones((4,), dtype=torch.bool),
        torch.tensor([0], dtype=torch.int64),
        torch.zeros((4, 16), dtype=torch.int32),
        owner_runtime=rt2,
        reduction_runtime=rt2,
        session=None,
        coordinator=None,
        name="nonfused_out",
        buffers=SharedBuffers({}, "cpu"),
        fused=False,
    )
    class _NoopTritonKernel:
        def __getitem__(self, grid):
            del grid
            return lambda *a, **kw: None

    monkeypatch.setattr(owner_topk.torch.library, "wrap_triton", lambda fn: _NoopTritonKernel())
    monkeypatch.setattr(ro_mod.torch.library, "wrap_triton", lambda fn: _NoopTritonKernel())

    # Spy on reduce_and_decode while exercising the real PreparedOwnedRowBroadcast.__call__(..., output=out).
    real_reduce_and_decode = nonfused_op.broadcast.reduce_and_decode

    def _spy_reduce_and_decode(send, output=None):
        broadcast_outputs.append(output)
        return real_reduce_and_decode(send, output=output)

    monkeypatch.setattr(nonfused_op.broadcast, "reduce_and_decode", _spy_reduce_and_decode)
    explicit_out_eager = torch.empty((4, 16), dtype=torch.int32)
    ret_eager = nonfused_op(out=explicit_out_eager)
    assert ret_eager is explicit_out_eager
    assert broadcast_outputs[-1] is explicit_out_eager

    nonfused_op.functional(session=None)
    explicit_out_func = torch.empty((4, 16), dtype=torch.int32)
    ret_func = nonfused_op(
        torch.zeros((4, 16), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.float32),
        torch.ones((4,), dtype=torch.bool),
        out=explicit_out_func,
    )
    assert ret_func is explicit_out_func
    assert broadcast_outputs[-1] is explicit_out_func


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("topk", (512, 2048))
def test_owner_topk_fused_cuda_parity_and_graph_capture(monkeypatch, world: int, topk: int):
    """CUDA parity (vs independent oracle and real PreparedCandidateRows + PreparedOrderedRowTopK)
    plus CUDA graph capture & _warmup_fused_triton retention across reclaim_programs() without eager pre-launch."""
    import triton
    from hyperflare_recipes.components.candidate_rows import PreparedCandidateRows
    from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK
    from ignition.preparation.tuning import PreparationSession

    device = torch.device("cuda")
    owner_rows = 9
    rows = world * owner_rows - 1
    active_cpu = torch.ones((rows,), dtype=torch.bool)
    active_cpu[rows - 1] = False
    if rows > 6:
        active_cpu[6] = False
    indices_cpu, scores_cpu = _build_adversarial_inputs(
        owner_rows=owner_rows, world=world, local_topk=topk, seed=8100 + world * 100 + topk
    )
    indices_l2g_cpu = torch.where(indices_cpu >= 0, indices_cpu % 200_000, indices_cpu).contiguous()
    counts_cpu = torch.randint(0, topk + 1, (owner_rows, world), dtype=torch.int32)
    counts_cpu[0, :] = 0
    indices = indices_cpu.to(device)
    indices_l2g = indices_l2g_cpu.to(device)
    scores = scores_cpu.to(device)
    counts = counts_cpu.to(device)
    active = active_cpu.to(device)
    rank_t = torch.tensor([world - 1], dtype=torch.int64, device=device)

    # 1. Raw int32 parity (encode_bf16=False, HAS_COUNTS=False, CONVERT_L2G=False) vs oracle AND real Triton pipeline.
    out_cuda = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    owner_topk.owner_topk_fused(
        indices, scores, None, active, rank_t, out_cuda,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk, encode_bf16=False,
    )
    exp_raw, exp_bf16 = _original_6kernel_oracle(
        indices_cpu, scores_cpu, None, active_cpu, rank=world - 1,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_cuda.cpu(), exp_raw)

    # Parity against the real PreparedCandidateRows + PreparedOrderedRowTopK Triton ops on CUDA.
    width = world * topk
    ref_buffers = SharedBuffers({}, device)
    packed = torch.empty((owner_rows, width, 2), dtype=torch.float32, device=device)
    owner_active = torch.empty((owner_rows,), dtype=torch.bool, device=device)
    global_scores = torch.empty((owner_rows, width), dtype=torch.float32, device=device)
    global_ids = torch.empty((owner_rows, width), dtype=torch.int32, device=device)
    lengths = torch.empty((owner_rows,), dtype=torch.int32, device=device)
    sel_scores = torch.empty((owner_rows, topk), dtype=torch.float32, device=device)
    sel_ids = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    ref_session = PreparationSession(device=device, autotune=False)
    ref_cand = PreparedCandidateRows(packed, owner_active, global_scores, global_ids, lengths, topk=topk, buffers=ref_buffers)
    ref_fold = PreparedOrderedRowTopK(global_scores, lengths, global_ids, sel_scores, sel_ids, session=ref_session, name="ref.fold", buffers=ref_buffers)
    owner_topk._owner_candidates[(owner_rows, triton.cdiv(width, 1024))](
        indices, scores.view(torch.int32), active, rank_t, packed.view(torch.int32), owner_active,
        ROWS=rows, OWNER_ROWS=owner_rows, WIDTH=width, BLOCK=1024, num_warps=4,
    )
    ref_cand()
    ref_fold()
    torch.cuda.synchronize()
    assert torch.equal(out_cuda, sel_ids)
    ref_session.close()

    # 2. BF16-encoded broadcast buffer parity (encode_bf16=True).
    out_bf16_cuda = torch.empty((rows, topk * 4), dtype=torch.bfloat16, device=device)
    owner_topk.owner_topk_fused(
        indices, scores, None, active, rank_t, out_bf16_cuda,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk, encode_bf16=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_bf16_cuda.cpu(), exp_bf16)

    # 3. Counted candidates parity (HAS_COUNTS=True).
    out_cnt_cuda = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    owner_topk.owner_topk_fused(
        indices, scores, counts, active, rank_t, out_cnt_cuda,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk, encode_bf16=False,
    )
    exp_cnt_raw, _ = _original_6kernel_oracle(
        indices_cpu, scores_cpu, counts_cpu, active_cpu, rank=world - 1,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_cnt_cuda.cpu(), exp_cnt_raw)

    # 4. In-kernel local->global DCP conversion parity (CONVERT_L2G=True, group_records=8) vs independent oracle
    #    for both HAS_COUNTS=False and HAS_COUNTS=True.
    group_recs = 8
    out_l2g_cuda = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    owner_topk.owner_topk_fused(
        indices_l2g, scores, None, active, rank_t, out_l2g_cuda,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
        encode_bf16=False, group_records=group_recs,
    )
    exp_l2g_raw, _ = _original_6kernel_oracle(
        indices_l2g_cpu, scores_cpu, None, active_cpu, rank=world - 1,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
        group_records=group_recs,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_l2g_cuda.cpu(), exp_l2g_raw)

    out_l2g_cnt_cuda = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    owner_topk.owner_topk_fused(
        indices_l2g, scores, counts, active, rank_t, out_l2g_cnt_cuda,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
        encode_bf16=False, group_records=group_recs,
    )
    exp_l2g_cnt_raw, exp_l2g_cnt_bf16 = _original_6kernel_oracle(
        indices_l2g_cpu, scores_cpu, counts_cpu, active_cpu, rank=world - 1,
        rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
        group_records=group_recs,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_l2g_cnt_cuda.cpu(), exp_l2g_cnt_raw)

    # 5. PreparedOwnerTopK._warmup_fused_triton retention across reclaim_programs() on the OWNING session
    #    + CUDA graph capture on a fresh specialization (HAS_COUNTS=True, ENCODE_BF16=True, CONVERT_L2G=True)
    #    NEVER eagerly launched before capture, forbidding Triton compilation for BOTH compiled= and wrap_triton!
    from ignition.preparation.tuning import register_finalizer

    warm_op = object.__new__(PreparedOwnerTopK)
    warm_op.rows = rows
    warm_op.owner_rows = owner_rows
    warm_op.world = world
    warm_op.local_topk = topk
    warm_op.width = width
    warm_op.topk = topk
    warm_op.group_records = group_recs
    warm_op.use_fused = True
    warm_op._device = device
    warm_op._has_counts = True
    warm_op._encode_bf16 = True
    warm_op._compiled_fused = None
    owning_session = PreparationSession(device=device, autotune=False)
    register_finalizer(owning_session, warm_op._warmup_fused_triton)
    owning_session.close()
    (owning_session.reclaim_programs if hasattr(owning_session, "reclaim_programs") else owning_session._reclaim_programs)()
    assert warm_op._compiled_fused is not None

    g_out = torch.empty((rows, topk * 4), dtype=torch.bfloat16, device=device)
    g_out_wrapped = torch.empty((rows, topk * 4), dtype=torch.bfloat16, device=device)
    g_out_unaligned_ar = torch.empty((rows, topk * 4), dtype=torch.bfloat16, device=device)
    # Non-16B-aligned active[1:] (1-byte offset) and rank[1:2] (8-byte offset) must hit the warmed
    # specialization with ZERO Triton recompilation thanks to do_not_specialize_on_alignment=["Active", "Rank"]!
    active_padded = torch.empty((rows + 1,), dtype=torch.bool, device=device)
    active_padded[1:].copy_(active)
    active_unaligned = active_padded[1:]
    assert active_unaligned.data_ptr() % 16 != 0
    rank_padded = torch.empty((2,), dtype=torch.int64, device=device)
    rank_padded[1:].copy_(rank_t)
    rank_unaligned = rank_padded[1:2]
    assert rank_unaligned.data_ptr() % 16 != 0
    stream = torch.cuda.Stream(device=device)

    def _forbid_compile(*_a, **_kw):
        raise AssertionError("Triton compilation triggered during CUDA graph capture after _warmup_fused_triton")

    with monkeypatch.context() as mp:
        mp.setattr(triton, "compile", _forbid_compile)
        if hasattr(triton, "compiler") and hasattr(triton.compiler, "compile"):
            mp.setattr(triton.compiler, "compile", _forbid_compile)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            owner_topk.owner_topk_fused(
                indices_l2g, scores, counts, active, rank_t, g_out,
                rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
                encode_bf16=True, group_records=group_recs, compiled=warm_op._compiled_fused,
            )
            owner_topk.owner_topk_fused(
                indices_l2g, scores, counts, active, rank_t, g_out_wrapped,
                rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
                encode_bf16=True, group_records=group_recs, compiled=None,
            )
            owner_topk.owner_topk_fused(
                indices_l2g, scores, counts, active_unaligned, rank_unaligned, g_out_unaligned_ar,
                rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
                encode_bf16=True, group_records=group_recs, compiled=None,
            )
    g_out.fill_(123.0)
    g_out_wrapped.fill_(123.0)
    g_out_unaligned_ar.fill_(123.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out.cpu().view(torch.uint16), exp_l2g_cnt_bf16.view(torch.uint16))
    assert torch.equal(g_out_wrapped.cpu().view(torch.uint16), exp_l2g_cnt_bf16.view(torch.uint16))
    assert torch.equal(g_out_unaligned_ar.cpu().view(torch.uint16), exp_l2g_cnt_bf16.view(torch.uint16))

    # 6. torch.compile(fullgraph=True) on real CUDA tensors + unaligned bulk CUDA pointer rejection.
    @torch.compile(fullgraph=True, backend="eager")
    def _compiled_owner_topk(i, s, c, a, r, o):
        owner_topk.owner_topk_fused(
            i, s, c, a, r, o,
            rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
            encode_bf16=False, group_records=group_recs,
        )
        return o

    c_out = torch.empty((owner_rows, topk), dtype=torch.int32, device=device)
    _compiled_owner_topk(indices_l2g, scores, counts, active_unaligned, rank_unaligned, c_out)
    torch.cuda.synchronize()
    assert torch.equal(c_out.cpu(), exp_l2g_cnt_raw)

    unaligned_out = torch.empty((owner_rows * topk + 1,), dtype=torch.int32, device=device)[1:].view(owner_rows, topk)
    assert unaligned_out.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned out pointer"):
        owner_topk.owner_topk_fused(
            indices_l2g, scores, counts, active, rank_t, unaligned_out,
            rows=rows, owner_rows=owner_rows, world=world, local_topk=topk, topk=topk,
            encode_bf16=False, group_records=group_recs,
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_prepared_owned_row_allgather_compile_and_alignment_cuda(monkeypatch):
    """PreparedOwnedRowAllGather supports torch.compile(fullgraph=True) (eager + aot_eager) on real CUDA
    tensors without graph breaks and rejects unaligned CUDA pointers at init and runtime."""
    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import PreparedOwnedRowAllGather

    device = torch.device("cuda", 0)
    world, cols = 2, 16

    class _CudaLoopbackAG:
        world_size = world
        rank = 0
        shard_capacity = 8 * cols * 4
        group = object()

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src, *, plan=None, out=None):
            del plan
            out[0].copy_(src)
            out[1].copy_(src + 100)
            return out

    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda grp: [0, 1])
    fake_session = SimpleNamespace(prepare=lambda reqs, **kw: None)

    # 1. Constructor rejects unaligned concrete CUDA source or output.
    unaligned_src_backing = torch.zeros((4 * cols + 1,), dtype=torch.int32, device=device)
    unaligned_src = unaligned_src_backing[1:].view(4, cols)
    assert unaligned_src.data_ptr() % 16 != 0
    aligned_dst = torch.zeros((8, cols), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="16-byte aligned CUDA source pointer"):
        PreparedOwnedRowAllGather(
            unaligned_src, aligned_dst, runtime=_CudaLoopbackAG(), session=fake_session,
            coordinator=None, name="cuda.ag.bad_src", buffers=SharedBuffers({}, device),
        )
    aligned_src = torch.zeros((4, cols), dtype=torch.int32, device=device)
    unaligned_dst_backing = torch.zeros((8 * cols + 1,), dtype=torch.int32, device=device)
    unaligned_dst = unaligned_dst_backing[1:].view(8, cols)
    assert unaligned_dst.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned CUDA output pointer"):
        PreparedOwnedRowAllGather(
            aligned_src, unaligned_dst, runtime=_CudaLoopbackAG(), session=fake_session,
            coordinator=None, name="cuda.ag.bad_dst", buffers=SharedBuffers({}, device),
        )

    # 2. torch.compile(fullgraph=True) with both backend="eager" and backend="aot_eager" on real CUDA tensors:
    #    - rows % world == 0 with explicit output= (zero-copy direct target) AND retained self.output
    #    - rows % world != 0 with pre-allocated staging AND .functional() mode
    ag_even = PreparedOwnedRowAllGather(
        torch.zeros((4, cols), dtype=torch.int32, device=device),
        torch.zeros((8, cols), dtype=torch.int32, device=device),
        runtime=_CudaLoopbackAG(),
        session=fake_session,
        coordinator=None,
        name="cuda.ag.even",
        buffers=SharedBuffers({}, device),
    )
    ag_odd = PreparedOwnedRowAllGather(
        torch.zeros((3, cols), dtype=torch.int32, device=device),
        torch.zeros((5, cols), dtype=torch.int32, device=device),
        runtime=_CudaLoopbackAG(),
        session=fake_session,
        coordinator=None,
        name="cuda.ag.odd",
        buffers=SharedBuffers({}, device),
    )

    for backend in ("eager", "aot_eager"):
        @torch.compile(fullgraph=True, backend=backend)
        def _compiled_even_explicit(s, d):
            return ag_even(s, output=d)

        @torch.compile(fullgraph=True, backend=backend)
        def _compiled_even_retained(s):
            return ag_even(s)

        @torch.compile(fullgraph=True, backend=backend)
        def _compiled_odd(s):
            return ag_odd(s)

        src4 = torch.arange(4 * cols, dtype=torch.int32, device=device).view(4, cols)
        dst8 = torch.empty((8, cols), dtype=torch.int32, device=device)
        out_exp = _compiled_even_explicit(src4, dst8)
        assert torch.equal(out_exp[:4], src4) and torch.equal(out_exp[4:], src4 + 100)

        out_ret = _compiled_even_retained(src4)
        assert torch.equal(out_ret[:4], src4) and torch.equal(out_ret[4:], src4 + 100)

        src3 = torch.arange(3 * cols, dtype=torch.int32, device=device).view(3, cols)
        out_odd = _compiled_odd(src3)
        assert tuple(out_odd.shape) == (5, cols)
        assert torch.equal(out_odd[:3], src3) and torch.equal(out_odd[3:], src3[:2] + 100)

    # 3. Runtime 16-byte alignment check inside _owned_row_allgather_op catches unaligned CUDA pointers even when
    #    invoking a compiled graph previously traced with aligned tensors!
    @torch.compile(fullgraph=True, backend="eager")
    def _compiled_even_direct(s, d):
        return ag_even(s, output=d)

    src4_ok = torch.ones((4, cols), dtype=torch.int32, device=device)
    dst8_ok = torch.empty((8, cols), dtype=torch.int32, device=device)
    _compiled_even_direct(src4_ok, dst8_ok)
    with pytest.raises(ValueError, match="16-byte aligned CUDA output pointer"):
        _compiled_even_direct(src4_ok, unaligned_dst)
    with pytest.raises(ValueError, match="16-byte aligned CUDA source pointer"):
        _compiled_even_direct(unaligned_src, dst8_ok)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_prepared_owned_row_allgather_single_process_preparation_smoke_cuda(tmp_path, monkeypatch):
    """Single-process 1-GPU preparation smoke test: rejects 1-rank Gloo group on a world=2 SmP2PAllGather,
    and verifies CompileJob + load_programs + RecordedPreparationSession deferred .functional() finalization."""
    from datetime import timedelta

    import torch.distributed as dist
    from b12x.preparation import CollectiveRequirement, PreparationSession
    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import PreparedOwnedRowAllGather, _sm_p2p_allgather_cls
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.tuning import RecordedPreparationSession

    sm_cls = _sm_p2p_allgather_cls()
    if sm_cls is None:
        pytest.skip("requires b12x.comm.pcie.SmP2PAllGather (flashinfer#578)")

    created_pg = not dist.is_initialized()
    if created_pg:
        store = tmp_path / "gloo_owned_row_allgather_store"
        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
    ch = None
    try:
        group = dist.group.WORLD
        coordinator = CollectivePreparation(group)
        device = torch.device("cuda", 0)
        world, rows, cols = 2, 5, 16
        owner_rows = -(-rows // world)  # 3 (rows % world != 0)
        sig_buf = torch.zeros((4096,), dtype=torch.uint8, device=device)
        stg_buf = torch.zeros((8192,), dtype=torch.uint8, device=device)
        ch = sm_cls(
            rank=0,
            world_size=world,
            device=device,
            max_bytes=4096,
            signal_ptrs=(sig_buf.data_ptr(), sig_buf.data_ptr()),
            staging_ptrs=(stg_buf.data_ptr(), stg_buf.data_ptr()),
            exchange_group=group,
            blocks=1,
        )
        src = torch.zeros((owner_rows, cols), dtype=torch.int32, device=device)
        dst = torch.zeros((rows, cols), dtype=torch.int32, device=device)

        # 0. Real 1-rank Gloo group attached to a world_size=2 runtime MUST fail closed!
        with pytest.raises(ValueError, match=r"process group size \(1\) must match runtime world_size \(2\)"):
            PreparedOwnedRowAllGather(
                src, dst, runtime=ch, session=None, coordinator=coordinator,
                name="cuda.ag.bad_pg", buffers=SharedBuffers({}, device),
            )

        # Single-process compile/prepare smoke: bind the 1-rank Gloo coordinator to CollectiveRequirement(ranks=(0,))
        # solely to exercise CompileJob + load_programs + deferred .functional() on a single GPU (real 2-GPU
        # collective execution with unpatched CollectiveRequirement(ranks=(0, 1)) is covered by
        # test_owner_topk_fused_and_owned_row_allgather_tp2_cuda).
        monkeypatch.setattr(
            ro_mod,
            "_owned_row_allgather_collective",
            lambda _rt, *, key, device, require_group: CollectiveRequirement(key=key, ranks=(0,)),
        )

        # 1. Standalone PreparationSession(device="cuda", autotune=True) compiles via CompileJob and loads launcher.
        with PreparationSession(device=device, autotune=True, prime=False, compile_workers=0) as session:
            ag_direct = PreparedOwnedRowAllGather(
                src,
                dst,
                runtime=ch,
                session=session,
                coordinator=coordinator,
                name="cuda.ag.direct",
                buffers=SharedBuffers({}, device),
            )
            assert ag_direct.plan.prepared is not None
            assert ag_direct.plan.prepared.state.launcher() is not None
            assert ag_direct._gather_staging is not None
            assert tuple(ag_direct._gather_staging.shape) == (world, owner_rows, cols)

        # 2. RecordedPreparationSession + .functional(session=rec) BEFORE rec.tune() keeps staging alive
        #    through prepare(state) and releases it on finalization.
        ch._prepared_launcher = None
        with RecordedPreparationSession(
            device=device,
            checkpoint="test-owned-row-allgather",
            workload_schema="test",
            numerical_policy="exact",
            coordinator=coordinator,
            autotune_effort="default",
            compile_workers=1,
        ) as rec:
            ag_rec = PreparedOwnedRowAllGather(
                src,
                dst,
                runtime=ch,
                session=rec,
                coordinator=coordinator,
                name="cuda.ag.recorded",
                buffers=SharedBuffers({}, device),
            ).functional(session=rec)
            assert ag_rec._gather_staging is not None
            rec.tune()
            assert ag_rec.plan.prepared is not None
            assert ag_rec.plan.prepared.state.launcher() is not None
            assert ag_rec._gather_staging is None
            assert ag_rec.source is None and ag_rec.output is None
    finally:
        if ch is not None:
            ch.close()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _tp2_owner_topk_and_allgather_worker(rank: int, rendezvous: str) -> None:
    """Real 2-GPU worker exercising SmP2PAllGather, PreparedOwnedRowAllGather, and fused PreparedOwnerTopK."""
    from datetime import timedelta

    import torch.distributed as dist
    from b12x.comm.pcie.pcie_dcp_topk import PCIeDCPTopKOwnerExchange
    from hyperflare_recipes.components.collectives import create_all_reduce_runtime
    from hyperflare_recipes.components.row_ownership import PreparedOwnedRowAllGather, _sm_p2p_allgather_cls
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    world = 2
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=5),
    )
    runtimes = []
    try:
        sm_cls = _sm_p2p_allgather_cls()
        assert sm_cls is not None, "SmP2PAllGather (flashinfer#578) must be available"
        with CoreStorage(rank=rank, world=world, device=rank) as storage:
            owner_rt = PCIeDCPTopKOwnerExchange.from_process_group(
                process_group=dist.group.WORLD,
                device=device,
                max_rows=32,
                topk=512,
                stream_affine=False,
                ipc=storage.peer_storage,
            )
            runtimes.append(owner_rt)
            sm_ag = sm_cls.from_exchange_group(
                exchange_group=dist.group.WORLD,
                device=device,
                max_bytes=world * 16 * 512 * 4,
                ipc=storage.peer_storage,
                block_limit=16,
                stream_affine=False,
            )
            runtimes.append(sm_ag)
            reduction_rt = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=32,
                hidden_size=2048,
                ipc=storage.peer_storage,
            )
            runtimes.append(reduction_rt)
            coordinator = CollectivePreparation(dist.group.WORLD)
            topk = 512
            rows_even, rows_odd = 8, 7
            owner_even = -(-rows_even // world)  # 4
            owner_odd = -(-rows_odd // world)  # 4

            with RecordedPreparationSession(
                device=device,
                checkpoint="test-owner-topk-tp2",
                workload_schema="tp2-owner-topk-and-allgather",
                numerical_policy="exact",
                coordinator=coordinator,
                compile_workers=4,
            ) as session:
                ag_even_src = torch.zeros((owner_even, topk), dtype=torch.int32, device=device)
                ag_even_dst = torch.zeros((rows_even, topk), dtype=torch.int32, device=device)
                ag_even = PreparedOwnedRowAllGather(
                    ag_even_src,
                    ag_even_dst,
                    runtime=sm_ag,
                    session=session,
                    coordinator=coordinator,
                    name="tp2.ag.even",
                    buffers=SharedBuffers({}, device),
                )

                ag_odd_src = torch.zeros((owner_odd, topk), dtype=torch.int32, device=device)
                ag_odd_dst = torch.zeros((rows_odd, topk), dtype=torch.int32, device=device)
                ag_odd = PreparedOwnedRowAllGather(
                    ag_odd_src,
                    ag_odd_dst,
                    runtime=sm_ag,
                    session=session,
                    coordinator=coordinator,
                    name="tp2.ag.odd",
                    buffers=SharedBuffers({}, device),
                )

                rank_t = torch.tensor([rank], dtype=torch.int64, device=device)
                active_odd = torch.tensor([True, True, True, False, True, True, False], dtype=torch.bool, device=device)
                in_ids_ag = torch.zeros((rows_odd, topk), dtype=torch.int32, device=device)
                in_sc_ag = torch.zeros((rows_odd, topk), dtype=torch.float32, device=device)
                out_ag = torch.zeros((rows_odd, topk), dtype=torch.int32, device=device)
                owner_ag = PreparedOwnerTopK(
                    in_ids_ag,
                    in_sc_ag,
                    active_odd,
                    rank_t,
                    out_ag,
                    owner_runtime=owner_rt,
                    allgather_runtime=sm_ag,
                    fused=True,
                    group_records=8,
                    session=session,
                    coordinator=coordinator,
                    name="tp2.owner.ag",
                    buffers=SharedBuffers({}, device),
                )

                in_ids_bc = torch.zeros((rows_odd, topk), dtype=torch.int32, device=device)
                in_sc_bc = torch.zeros((rows_odd, topk), dtype=torch.float32, device=device)
                out_bc = torch.zeros((rows_odd, topk), dtype=torch.int32, device=device)
                owner_bc = PreparedOwnerTopK(
                    in_ids_bc,
                    in_sc_bc,
                    active_odd,
                    rank_t,
                    out_bc,
                    owner_runtime=owner_rt,
                    reduction_runtime=reduction_rt,
                    fused=True,
                    group_records=0,
                    session=session,
                    coordinator=coordinator,
                    name="tp2.owner.bc",
                    buffers=SharedBuffers({}, device),
                )

                session.tune(show_progress=False)

                dist.barrier()

                # 1. Real 2-GPU PreparedOwnedRowAllGather: rows % world == 0 (direct write) AND rows % world != 0 (staging)
                #    across eager execution, CUDAGraph capture/replay under session.capture(), and torch.compile(fullgraph=True).
                base_even = torch.arange(owner_even * topk, dtype=torch.int32).view(owner_even, topk) + rank * 100_000
                exp_even = torch.cat(
                    [torch.arange(owner_even * topk, dtype=torch.int32).view(owner_even, topk) + r * 100_000 for r in range(world)],
                    dim=0,
                )
                ag_even_src.copy_(base_even.to(device))
                ag_even_dst.fill_(-9)
                dist.barrier()
                ret_even = ag_even()
                torch.cuda.synchronize()
                assert ret_even is ag_even_dst
                assert torch.equal(ag_even_dst.cpu(), exp_even)

                base_odd = torch.arange(owner_odd * topk, dtype=torch.int32).view(owner_odd, topk) + rank * 200_000
                exp_odd = torch.cat(
                    [torch.arange(owner_odd * topk, dtype=torch.int32).view(owner_odd, topk) + r * 200_000 for r in range(world)],
                    dim=0,
                )[:rows_odd]
                ag_odd_src.copy_(base_odd.to(device))
                ag_odd_dst.fill_(-9)
                dist.barrier()
                ret_odd = ag_odd()
                torch.cuda.synchronize()
                assert ret_odd is ag_odd_dst
                assert torch.equal(ag_odd_dst.cpu(), exp_odd)

                # CUDAGraph capture & replay under session.capture() (forbids kernel resolution during capture).
                stream = torch.cuda.Stream(device=device)
                dist.barrier()
                g_ag = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g_ag, stream=stream):
                    ag_even()
                    ag_odd()
                ag_even_dst.fill_(-7)
                ag_odd_dst.fill_(-7)
                dist.barrier()
                g_ag.replay()
                torch.cuda.synchronize()
                assert torch.equal(ag_even_dst.cpu(), exp_even)
                assert torch.equal(ag_odd_dst.cpu(), exp_odd)

                # torch.compile(fullgraph=True) on real 2-GPU SmP2PAllGather (direct zero-copy AND staging).
                @torch.compile(fullgraph=True, backend="eager")
                def _compiled_tp2_ag(s_even, d_even, s_odd):
                    return ag_even(s_even, output=d_even), ag_odd(s_odd)

                comp_dst_even = torch.full((rows_even, topk), -5, dtype=torch.int32, device=device)
                dist.barrier()
                c_even, c_odd = _compiled_tp2_ag(ag_even_src, comp_dst_even, ag_odd_src)
                torch.cuda.synchronize()
                assert torch.equal(c_even.cpu(), exp_even)
                assert torch.equal(c_odd.cpu(), exp_odd)

                # 2. Real 2-GPU fused PreparedOwnerTopK: allgather_runtime (group_records=8) AND reduction_runtime
                #    (PreparedOwnedRowBroadcast.reduce_and_decode, group_records=0), both eager and CUDAGraph captured!
                gen = torch.Generator().manual_seed(20260502)
                all_ids = [torch.randint(-1, 50_000, (rows_odd, topk), dtype=torch.int32, generator=gen) for _ in range(world)]
                all_sc = [torch.randn((rows_odd, topk), dtype=torch.float32, generator=gen) for _ in range(world)]
                for r in range(world):
                    all_sc[r] = torch.where(all_ids[r] >= 0, all_sc[r], -float("inf"))
                active_cpu = active_odd.cpu()

                def _expected_global(group_recs: int) -> torch.Tensor:
                    exp = torch.full((rows_odd, topk), -1, dtype=torch.int32)
                    for owner_r in range(world):
                        start = owner_r * owner_odd
                        end = min(rows_odd, start + owner_odd)
                        s_ids = torch.full((owner_odd, world * topk), -1, dtype=torch.int32)
                        s_sc = torch.full((owner_odd, world * topk), -float("inf"), dtype=torch.float32)
                        for p in range(world):
                            if end > start:
                                s_ids[: end - start, p * topk : (p + 1) * topk] = all_ids[p][start:end]
                                s_sc[: end - start, p * topk : (p + 1) * topk] = all_sc[p][start:end]
                        sel_ids, _ = _original_6kernel_oracle(
                            s_ids, s_sc, None, active_cpu, owner_r,
                            rows=rows_odd, owner_rows=owner_odd, world=world, local_topk=topk, topk=topk,
                            group_records=group_recs,
                        )
                        if end > start:
                            exp[start:end] = sel_ids[: end - start]
                    return exp

                exp_ag_topk = _expected_global(group_recs=8)
                exp_bc_topk = _expected_global(group_recs=0)

                in_ids_ag.copy_(all_ids[rank].to(device))
                in_sc_ag.copy_(all_sc[rank].to(device))
                in_ids_bc.copy_(all_ids[rank].to(device))
                in_sc_bc.copy_(all_sc[rank].to(device))

                out_ag.fill_(-3)
                out_bc.fill_(-3)
                dist.barrier()
                owner_ag()
                owner_bc()
                torch.cuda.synchronize()
                assert torch.equal(out_ag.cpu(), exp_ag_topk)
                assert torch.equal(out_bc.cpu(), exp_bc_topk)

                dist.barrier()
                g_topk = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g_topk, stream=stream):
                    owner_ag()
                    owner_bc()
                out_ag.fill_(-4)
                out_bc.fill_(-4)
                dist.barrier()
                g_topk.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_ag.cpu(), exp_ag_topk)
                assert torch.equal(out_bc.cpu(), exp_bc_topk)
    finally:
        for rt in reversed(runtimes):
            close_fn = getattr(rt, "close", None)
            if callable(close_fn):
                close_fn()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not (
        os.environ.get("FLARE_RUN_TP_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ),
    reason="requires >= 2 CUDA GPUs and FLARE_RUN_TP_CUDA_TESTS=1",
)
def test_owner_topk_fused_and_owned_row_allgather_tp2_cuda(tmp_path):
    """Real 2-GPU collective test covering SmP2PAllGather, PreparedOwnedRowAllGather (even/odd, capture, compile),
    and fused PreparedOwnerTopK over both allgather_runtime and reduction_runtime (reduce_and_decode)."""
    from hyperflare_recipes.components.row_ownership import _sm_p2p_allgather_cls

    if _sm_p2p_allgather_cls() is None:
        pytest.skip("requires b12x.comm.pcie.SmP2PAllGather (flashinfer#578)")
    rendezvous = f"file://{tmp_path / 'tp2_owner_topk_store'}"
    torch.multiprocessing.spawn(
        _tp2_owner_topk_and_allgather_worker,
        args=(rendezvous,),
        nprocs=2,
        join=True,
    )


class _UnpicklableSentinel:
    def __reduce__(self):
        raise TypeError("unpicklable CompiledKernel sentinel")


def test_prepared_owner_topk_getstate_and_row_allgather_fail_closed_guards(monkeypatch):
    """Verify PreparedOwnerTopK.__getstate__ strips _compiled_fused and PreparedOwnedRowAllGather
    fails closed on missing SmP2PAllGather attributes, deduplicates finalizers, and uses attach_programs."""
    import pickle

    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import (
        PreparedOwnedRowAllGather,
        _owned_row_allgather_plan,
        _runtime_in_capture_context,
    )

    # 1. PreparedOwnerTopK.__getstate__ strips _compiled_fused (supports CompilePool pickling).
    op = PreparedOwnerTopK.__new__(PreparedOwnerTopK)
    op.use_fused = True
    op.rows = 8
    op._compiled_fused = _UnpicklableSentinel()
    restored = pickle.loads(pickle.dumps(op))
    assert restored.use_fused is True
    assert restored.rows == 8
    assert restored._compiled_fused is None

    # 2. Fake SmP2PAllGather class for fail-closed attribute & attach_programs checks.
    class _FakeSmP2P:
        def __init__(self, *, threads=128, populate_launcher=True, with_capture_depth=True):
            self.rank = 0
            self.world_size = 2
            self.shard_capacity = 4096 * 4
            self.threads = threads
            self.group = object()
            self._populate_launcher = populate_launcher
            self._prepared_launcher = None
            self.prepare_calls = 0
            if with_capture_depth:
                self._capture_context_depth = 0

        def all_gather_to_dst(self, source, *, out=None):
            return out

        def prepare_kernel(self):
            self.prepare_calls += 1
            if self._populate_launcher:
                self._prepared_launcher = SimpleNamespace(name="fake_launcher", __b12x_programs__=())

    monkeypatch.setattr(ro_mod, "_sm_p2p_allgather_cls", lambda: _FakeSmP2P)
    loaded: list[object] = []
    monkeypatch.setattr(ro_mod, "load_programs", lambda obj: loaded.append(obj))

    # 2a. threads <= 0 fails closed on CUDA SmP2PAllGather.
    bad_threads = _FakeSmP2P(threads=0)
    with pytest.raises(RuntimeError, match="invalid threads=0"):
        _owned_row_allgather_plan(
            bad_threads,
            rows=8,
            owner_rows=4,
            cols=512,
            dtype=torch.int32,
            shard_capacity=4096 * 4,
            device="cuda",
        )

    # 2b. materialize() fails closed when prepare_kernel() leaves _prepared_launcher=None.
    missing_launcher = _FakeSmP2P(threads=128, populate_launcher=False)
    plan_missing = _owned_row_allgather_plan(
        missing_launcher,
        rows=8,
        owner_rows=4,
        cols=512,
        dtype=torch.int32,
        shard_capacity=4096 * 4,
        device="cuda",
    )
    with pytest.raises(RuntimeError, match="did not populate a prepared launcher"):
        plan_missing._materialize(None, None)

    # 2c. materialize() loads launcher and attaches via public b12x.preparation.attach_programs.
    good_rt = _FakeSmP2P(threads=128, populate_launcher=True)
    plan_good = _owned_row_allgather_plan(
        good_rt,
        rows=8,
        owner_rows=4,
        cols=512,
        dtype=torch.int32,
        shard_capacity=4096 * 4,
        device="cuda",
    )
    state = plan_good._materialize(None, None)
    assert loaded == [good_rt._prepared_launcher]
    assert state.__b12x_dependencies__ == (good_rt._prepared_launcher,)
    assert hasattr(state, "__b12x_programs__")

    # 2d. Missing _capture_context_depth fails closed on SmP2PAllGather.
    missing_cap = _FakeSmP2P(with_capture_depth=False)
    with pytest.raises(RuntimeError, match="_capture_context_depth"):
        _runtime_in_capture_context(missing_cap)
    assert _runtime_in_capture_context(good_rt) is False
    good_rt._capture_context_depth = 1
    assert _runtime_in_capture_context(good_rt) is True

    # 3. _register_prepare_kernel_once deduplicates per (session, runtime).
    registered: list[tuple[object, object]] = []
    monkeypatch.setattr(ro_mod, "register_finalizer", lambda sess, cb, **_kw: registered.append((sess, cb)))
    monkeypatch.setattr(ro_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda _g: [0, 1])
    class _FakeSession:
        pass

    fake_session = _FakeSession()
    fake_buffers = SimpleNamespace(zeros=lambda shape, dtype: _FakeCudaTensor(shape))

    class _FakeCudaTensor:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = torch.int32
            self.device = SimpleNamespace(type="cuda")

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return 4

        def data_ptr(self):
            return 4096

    real_torch_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda arg: SimpleNamespace(type="cuda") if getattr(arg, "type", None) == "cuda" else real_torch_device(arg),
    )
    PreparedOwnedRowAllGather(
        _FakeCudaTensor((4, 512)),
        output=_FakeCudaTensor((8, 512)),
        runtime=good_rt,
        session=fake_session,
        coordinator=None,
        name="ag_dup_0",
        buffers=fake_buffers,
    )
    PreparedOwnedRowAllGather(
        _FakeCudaTensor((4, 512)),
        output=_FakeCudaTensor((8, 512)),
        runtime=good_rt,
        session=fake_session,
        coordinator=None,
        name="ag_dup_1",
        buffers=fake_buffers,
    )
    assert len(registered) == 1
    assert registered[0][0] is fake_session


class _AotLoopbackStage:
    def __init__(self, local_indices, local_scores, *, world=2, **_kw):
        self.local_indices = local_indices
        self.local_scores = local_scores
        self.counts = None
        self.plan = None
        rows, topk = int(local_indices.shape[0]), int(local_indices.shape[1])
        owner_rows = (rows + world - 1) // world
        device = local_indices.device
        self.owner_rows = owner_rows
        self.topk = topk
        self.staged_ids = torch.zeros((owner_rows, world * topk), dtype=torch.int32, device=device)
        self.staged_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32, device=device)

    def __call__(self, local_indices, local_scores, *, counts=None, dependencies=()):
        del counts, dependencies
        self.staged_ids[:, : self.topk].copy_(local_indices[: self.owner_rows])
        self.staged_sc[:, : self.topk].copy_(local_scores[: self.owner_rows])
        self.staged_ids[:, self.topk :].fill_(-1)
        self.staged_sc[:, self.topk :].fill_(-float("inf"))
        return self.staged_ids, self.staged_sc

    def functional(self, *, session):
        del session
        return self


class _AotLoopbackBroadcast:
    def __init__(self, selected_ids, output, rank, **_kw):
        del selected_ids, rank
        rows_i, cols_i = int(output.shape[0]), int(output.shape[1])
        device = output.device
        self.send = torch.zeros((rows_i, cols_i * 4), dtype=torch.bfloat16, device=device)
        self.output = torch.zeros((rows_i, cols_i), dtype=torch.int32, device=device)
        self.plan = None

    def reduce_and_decode(self, send, *, output=None, dependencies=()):
        del dependencies
        dst = self.output if output is None else output
        raw = send.to(torch.int32).view(send.shape[0], -1, 4)
        decoded = (
            (raw[..., 0] & 0xFF)
            | ((raw[..., 1] & 0xFF) << 8)
            | ((raw[..., 2] & 0xFF) << 16)
            | ((raw[..., 3] & 0xFF) << 24)
        ).to(torch.int32)
        dst.copy_(decoded)
        return dst

    def functional(self, *, session):
        del session
        return self


class _AotOwnerTopKForward:
    def __init__(self, op, indices, scores, active, output):
        self.op = op
        self.indices = indices
        self.scores = scores
        self.active = active
        self.output = output

    def __call__(self):
        return self.op(self.indices, self.scores, active=self.active, out=self.output)


@pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_prepared_owner_topk_fused_pickles_and_aot_forward_guards_cuda(tmp_path):
    """Verify warmed PreparedOwnerTopK(fused=True) strips _compiled_fused on pickle,
    serializes AOT guards with save_compiled_function, and passes cross-rank guard checks."""
    import pickle

    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components import owner_topk as ot_mod
    from ignition.preparation.aot import aot_forward

    device = torch.device("cuda:0")
    world, rows, topk = 2, 8, 512

    orig_stage = ot_mod.PreparedCandidateOwnerStage
    orig_bc = ot_mod.PreparedOwnedRowBroadcast
    ot_mod.PreparedCandidateOwnerStage = _AotLoopbackStage
    ot_mod.PreparedOwnedRowBroadcast = _AotLoopbackBroadcast
    try:
        local_ids = torch.arange(rows * topk, dtype=torch.int32, device=device).view(rows, topk)
        local_sc = torch.linspace(1.0, 2.0, rows * topk, dtype=torch.float32, device=device).view(rows, topk)
        active = torch.ones((rows,), dtype=torch.bool, device=device)
        rank_t = torch.zeros((1,), dtype=torch.int64, device=device)
        out = torch.full((rows, topk), -9, dtype=torch.int32, device=device)
        rt = SimpleNamespace(world_size=world, rank=0)

        with PreparationSession(device=device, autotune=False) as session:
            op = PreparedOwnerTopK(
                local_ids,
                local_sc,
                active,
                rank_t,
                out,
                owner_runtime=rt,
                reduction_runtime=rt,
                fused=True,
                session=session,
                coordinator=None,
                name="aot_guard_test",
                buffers=SharedBuffers({}, device),
            )
            op._warmup_fused_triton()
            assert op._compiled_fused is not None

            direct = op(local_ids, local_sc, active=active, out=out.clone()).clone()

            # Direct pickle round-trip of full warmed op strips _compiled_fused while keeping exact eager parity.
            restored = pickle.loads(pickle.dumps(op))
            assert restored._compiled_fused is None
            assert torch.equal(restored(local_ids, local_sc, active=active, out=out.clone()), direct)

            # AOT compilation + save_compiled_function must succeed without CompiledKernel in guards.
            aot_out = torch.full((rows, topk), -7, dtype=torch.int32, device=device)
            fwd_serving = _AotOwnerTopKForward(op, local_ids, local_sc, active, aot_out)
            artifact = aot_forward(fwd_serving, options={"compile_threads": 1})
            cache_path = tmp_path / "owner_topk_fused_aot.bin"
            artifact.save_compiled_function(str(cache_path))
            assert cache_path.stat().st_size > 0
            aot_res = artifact(fwd_serving)
            torch.cuda.synchronize()
            assert torch.equal(aot_res, direct)

            # Cross-rank check: compile with _compiled_fused=None (worker state), save, then execute
            # against BOTH the worker forward (after restoring live _compiled_fused) and serving forward!
            aot_out2 = torch.full((rows, topk), -8, dtype=torch.int32, device=device)
            fwd_worker = _AotOwnerTopKForward(restored, local_ids, local_sc, active, aot_out2)
            artifact_worker = aot_forward(fwd_worker, options={"compile_threads": 1})
            cache_path2 = tmp_path / "owner_topk_fused_worker_aot.bin"
            artifact_worker.save_compiled_function(str(cache_path2))
            assert cache_path2.stat().st_size > 0
            restored._compiled_fused = op._compiled_fused
            aot_res2 = artifact_worker(fwd_worker)
            torch.cuda.synchronize()
            assert torch.equal(aot_res2, direct)
            aot_out.fill_(-6)
            aot_res_cross = artifact_worker(fwd_serving)
            torch.cuda.synchronize()
            assert torch.equal(aot_res_cross, direct)
    finally:
        ot_mod.PreparedCandidateOwnerStage = orig_stage
        ot_mod.PreparedOwnedRowBroadcast = orig_bc




