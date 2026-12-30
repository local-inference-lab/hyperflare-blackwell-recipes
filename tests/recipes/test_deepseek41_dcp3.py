# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit & end-to-end simulation tests for DeepSeek V4.1 grouped-superpage DCP."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.dcp import (
    DCP_BLOCK_SIZE,
    DCP_BLOCK_TOPK,
    DCP_GATHER_INDEXED_PAGE_SIZE,
    DCP_GROUP_BLOCKS,
    DCP_TOPK,
    GROUP_TOKENS,
    LOCAL_PAGE_TOKENS,
    NVFP4_LATENT_RECORD_BYTES,
    align_dcp_context,
    dcp_force_newest_rows,
    dcp_local_record_counts,
    dcp_local_slots,
    dcp_tile_rows,
    dcp_topk_merge_reference,
    filter_expand_dcp_blocks,
    filter_expand_dcp_blocks_tensor,
    global_to_local_dcp_index,
    group_records_for_ratio,
    local_page_records_for_ratio,
    local_to_global_dcp_index,
    local_to_global_dcp_index_tensor,
    page_tokens_for_dcp,
    tokens_per_record_for_dcp,
)


def _filter_expand_dcp_blocks_prefix_sum_ref(
    global_block_indices: torch.Tensor,
    rank: int | torch.Tensor,
    world_size: int,
    group_blocks: int = DCP_GROUP_BLOCKS,
    *,
    block_size: int = DCP_BLOCK_SIZE,
    local_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact scalar prefix-sum reference oracle for block filtering and compaction."""
    w = int(world_size)
    gb = int(group_blocks)
    bs = int(block_size)
    rows, num_blocks = int(global_block_indices.shape[0]), int(global_block_indices.shape[1])
    width = num_blocks * bs
    device = global_block_indices.device
    out = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    counts = torch.zeros((rows,), dtype=torch.int32, device=device)
    if rows == 0 or num_blocks == 0:
        return out, counts
    r_val = int(rank.item()) if isinstance(rank, torch.Tensor) else int(rank)
    gbi = global_block_indices.to(torch.int64)
    for row in range(rows):
        local_len = int(local_lengths[row].item()) if local_lengths is not None else None
        row_count = 0
        for b_idx in range(num_blocks):
            b_val = int(gbi[row, b_idx].item())
            if b_val < 0:
                continue
            global_group = b_val // gb
            if (global_group % w) != r_val:
                continue
            local_block = (global_group // w) * gb + (b_val - global_group * gb)
            base_rec = local_block * bs
            if local_len is not None:
                n_valid = max(0, min(bs, local_len - base_rec))
            else:
                n_valid = bs
            for j in range(n_valid):
                out[row, row_count + j] = base_rec + j
            row_count += n_valid
        counts[row] = row_count
    return out, counts


# ---------------------------------------------------------------------------
# 1. Constants, Geometry & Sizing
# ---------------------------------------------------------------------------


def test_dcp_geometry_constants_and_sizing():
    assert LOCAL_PAGE_TOKENS == 128
    assert GROUP_TOKENS == 16
    assert DCP_TOPK == 512
    assert DCP_BLOCK_TOPK == 2048
    assert DCP_BLOCK_SIZE == 8
    assert DCP_GROUP_BLOCKS == 2
    assert DCP_GATHER_INDEXED_PAGE_SIZE == 64

    assert page_tokens_for_dcp(1) == 128
    assert page_tokens_for_dcp(2) == 256
    assert page_tokens_for_dcp(3) == 384
    assert page_tokens_for_dcp(4) == 512
    assert align_dcp_context(1000, 384) == 768
    assert dcp_tile_rows(48, 32) == 24
    assert group_records_for_ratio(1) == 16
    assert group_records_for_ratio(2) == 8
    assert local_page_records_for_ratio(1) == 128
    assert local_page_records_for_ratio(2) == 64

    assert tokens_per_record_for_dcp(1, 1) == 1
    assert tokens_per_record_for_dcp(2, 1) == 2
    assert tokens_per_record_for_dcp(1, 3) == 3
    assert tokens_per_record_for_dcp(2, 3) == 6

    with pytest.raises(ValueError):
        page_tokens_for_dcp(0)
    with pytest.raises(ValueError):
        group_records_for_ratio(4)


def test_local_global_and_filter_expand_tensor_helpers_match_reference():
    torch.manual_seed(42)
    for group_rec in (8, 16):
        local_idx = torch.randint(-2, 400, (5, 32), dtype=torch.int32)
        for r in range(3):
            got = local_to_global_dcp_index_tensor(
                local_idx, torch.tensor([r], dtype=torch.int64), 3, group_rec
            )
            ref = local_to_global_dcp_index(local_idx, rank=r, world_size=3, group_records=group_rec)
            assert torch.equal(got, ref)
            # Round-trip valid entries back via global_to_local_dcp_index.
            valid = local_idx >= 0
            rt = global_to_local_dcp_index(got, rank=r, world_size=3, group_records=group_rec)
            assert torch.equal(rt[valid], local_idx[valid])

    global_blocks = torch.randint(-1, 150, (4, 64), dtype=torch.int32)
    local_lengths = torch.tensor([90, 120, 40, 200], dtype=torch.int32)
    for r in range(3):
        got_cands, got_counts = filter_expand_dcp_blocks_tensor(
            global_blocks,
            torch.tensor([r], dtype=torch.int64),
            3,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=local_lengths,
        )
        ref_cands, ref_counts = filter_expand_dcp_blocks(
            global_blocks,
            rank=r,
            world_size=3,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=local_lengths,
        )
        assert torch.equal(got_cands, ref_cands)
        assert torch.equal(got_counts, ref_counts)


def test_dcp_recon_geometry_helpers():
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        dcp_global_record_counts,
        dcp_recon_index_pages,
        dcp_recon_latent_pages,
        dcp_recon_r1_max_superpages,
    )

    assert dcp_recon_latent_pages(2730, ratio=2, world_size=3) == 8190
    assert dcp_recon_latent_pages(683, ratio=1, world_size=3) == 4098
    assert dcp_recon_index_pages(2730, world_size=3) == 8190
    assert dcp_recon_r1_max_superpages(2) == 1024
    assert dcp_recon_r1_max_superpages(3) == 683
    assert dcp_recon_r1_max_superpages(4) == 512

    # world_size must be passed explicitly (no implicit DCP=3 default).
    with pytest.raises(TypeError):
        dcp_recon_latent_pages(2730, ratio=2)
    with pytest.raises(TypeError):
        dcp_recon_index_pages(2730)
    with pytest.raises(ValueError, match="DCP degree"):
        dcp_recon_latent_pages(10, ratio=2, world_size=5)
    with pytest.raises(ValueError, match="non-negative"):
        dcp_recon_index_pages(-1, world_size=3)

    pos = torch.tensor([-1, 0, 1, 2, 3, 383, 384], dtype=torch.int32)
    assert torch.equal(dcp_global_record_counts(pos, 2), torch.tensor([0, 0, 1, 1, 2, 192, 192], dtype=torch.int32))
    assert torch.equal(dcp_global_record_counts(pos, 1), torch.tensor([0, 1, 2, 3, 4, 384, 385], dtype=torch.int32))


def test_filter_expand_dcp_blocks_tensor_cpu_matches_reference_and_prefix_sum():
    """Verify CPU pure-PyTorch filter_expand_dcp_blocks_tensor matches local reference and scalar oracle."""
    torch.manual_seed(777)
    rows, num_blocks, world = 7, 300, 3
    gbi = torch.randint(-6, 150, (rows, num_blocks), dtype=torch.int32)
    gbi[0, :] = -1  # all invalid
    gbi[1, :40] = torch.arange(40, dtype=torch.int32)  # dense ascending
    gbi[2, :20] = torch.tensor(
        [0, 0, 1, 2, 2, -1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, 13, 14, 15], dtype=torch.int32
    )  # ties/dups
    local_lens = torch.tensor([0, 37, 13, 1, 10000, 8 * 15 + 5, 8 * 2], dtype=torch.int32)

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64)
        rank_3d = torch.tensor([[[r]]], dtype=torch.int64)
        for ll in (None, local_lens):
            out_ref, cnt_ref = filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll, compact=True
            )
            out_t, cnt_t = filter_expand_dcp_blocks_tensor(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            out_3d, cnt_3d = filter_expand_dcp_blocks_tensor(
                gbi, rank_3d, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            out_ps, cnt_ps = _filter_expand_dcp_blocks_prefix_sum_ref(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll
            )
            assert torch.equal(out_t, out_ref)
            assert torch.equal(cnt_t, cnt_ref)
            assert torch.equal(out_3d, out_ref)
            assert torch.equal(cnt_3d, cnt_ref)
            assert torch.equal(out_ps, out_ref)
            assert torch.equal(cnt_ps, cnt_ref)


def test_b12x_dcp_index_helpers_parity():
    """Verify recipe-local helpers match b12x.attention.dsa_indexer directly when exported."""
    try:
        from b12x.attention.dsa_indexer import (
            filter_expand_dcp_blocks as b12x_filter_expand_dcp_blocks,
            global_to_local_dcp_index as b12x_global_to_local_dcp_index,
            local_to_global_dcp_index as b12x_local_to_global_dcp_index,
        )
    except ImportError:
        pytest.skip("b12x.attention.dsa_indexer does not export DCP index helpers")

    torch.manual_seed(123)
    local_idx = torch.randint(-2, 300, (4, 32), dtype=torch.int32)
    gbi = torch.randint(-4, 120, (4, 64), dtype=torch.int32)
    local_lens = torch.tensor([0, 37, 85, 500], dtype=torch.int32)
    for world in (2, 3, 4):
        for r in range(world):
            g_local = local_to_global_dcp_index(local_idx, r, world, 8)
            g_b12x = b12x_local_to_global_dcp_index(local_idx, r, world, 8)
            assert torch.equal(g_local, g_b12x)
            assert torch.equal(
                global_to_local_dcp_index(g_local, r, world, 8),
                b12x_global_to_local_dcp_index(g_local, r, world, 8),
            )
            out_l, cnt_l = filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens, compact=True
            )
            out_b, cnt_b = b12x_filter_expand_dcp_blocks(
                gbi, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens, compact=True
            )
            assert torch.equal(out_l, out_b)
            assert torch.equal(cnt_l, cnt_b)


def test_dcp_shards_subgroup_requires_explicit_global_rank():
    """Verify sub-group DCP (1 < world < tp_world) requires explicit global_rank."""
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(0, 2, "cpu", tp_world=4)
    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(1, 2, "cpu", tp_world=4)
    with pytest.raises(ValueError, match="requires explicit global_rank"):
        DCPShards.on(0, 2, "cuda", tp_world=4)

    sh = DCPShards.on(0, 2, "cpu", global_rank=2, tp_world=4)
    assert sh.rank == 0
    assert sh.world == 2
    assert sh.group_ranks is not None
    assert sh.group_ranks.tolist() == [2, 3]

    # Full-world DCP (world == tp_world) and DCP=1 do not require explicit global_rank.
    sh_full = DCPShards.on(1, 2, "cpu", tp_world=2)
    assert sh_full.group_ranks is None
    sh_single = DCPShards.on(0, 1, "cpu", tp_world=4)
    assert sh_single.group_ranks is None


def test_dcp_shards_subgroup_and_geometry_validation(monkeypatch):
    """Verify DCPShards.on subgroup slicing, validation before CUDA allocation, and input guards."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        dcp_local_record_counts,
        dcp_recon_r1_max_superpages,
    )

    for g_rank in range(4):
        sh = DCPShards.on(g_rank % 2, 2, torch.device("cpu"), global_rank=g_rank, tp_world=4)
        assert sh.rank == g_rank % 2
        assert sh.world == 2
        assert sh.page_tokens == 256
        expected_grp = [0, 1] if g_rank < 2 else [2, 3]
        assert sh.group_ranks.tolist() == expected_grp

    # Invalid subgroup/rank/world combinations must fail loudly before any device allocation.
    with pytest.raises(ValueError, match="rank == global_rank % world"):
        DCPShards.on(0, 2, "cpu", global_rank=3, tp_world=4)
    with pytest.raises(ValueError, match="0 <= global_rank < 4"):
        DCPShards.on(1, 2, "cpu", global_rank=7, tp_world=4)
    with pytest.raises(ValueError, match="0 <= global_rank < 4"):
        DCPShards.on(1, 2, "cpu", global_rank=-1, tp_world=4)
    with pytest.raises(ValueError, match="tp_world >= world and tp_world % world == 0"):
        DCPShards.on(0, 2, "cpu", global_rank=2, tp_world=3)
    with pytest.raises(ValueError, match="tp_world >= world and tp_world % world == 0"):
        DCPShards.on(0, 2, "cpu", global_rank=0, tp_world=1)
    with pytest.raises(ValueError, match="0 <= global_rank < 2"):
        DCPShards.on(0, 2, "cpu", global_rank=2)
    # Invalid (rank, world) on CUDA must raise ValueError before touching torch.tensor / persistent_copy.
    with pytest.raises(ValueError, match="0 <= rank < world"):
        DCPShards.on(2, 2, "cuda")
    with pytest.raises(ValueError, match="world in"):
        DCPShards.on(0, 5, "cuda")

    # Negative global_lengths clamp cleanly to 0 local records.
    neg = torch.tensor([-5, -1, 0, 8, 16], dtype=torch.int32)
    got_neg = dcp_local_record_counts(neg, 0, 3, 8)
    assert got_neg.tolist() == [0, 0, 0, 8, 8]
    assert dcp_local_record_counts(neg, 0, 1, 8).tolist() == [0, 0, 0, 8, 16]

    # Unsupported degree raises ValueError instead of silently falling back.
    with pytest.raises(ValueError, match="unsupported DCP degree"):
        dcp_recon_r1_max_superpages(5)

    # Validation guards in filter_expand_dcp_blocks_tensor.
    with pytest.raises(ValueError, match="2D int32/int64"):
        filter_expand_dcp_blocks_tensor(torch.zeros((4,), dtype=torch.int32), 0, 3)
    with pytest.raises(ValueError, match="local_lengths"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            0,
            3,
            local_lengths=torch.zeros((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int64),
            3,
        )
    with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
        filter_expand_dcp_blocks_tensor(
            torch.zeros((4, 8), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.float32),
            3,
        )

    # Reject Python int rank and CPU rank tensor during CUDA graph capture on both Triton and non-Triton paths.
    class _FakeCudaGbi:
        ndim = 2
        dtype = torch.int32
        shape = (4, 8)
        device = SimpleNamespace(type="cuda")

        def contiguous(self):
            return self

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for kernel_stub, gb, bs in ((object(), 2, 8), (None, 2, 8), (object(), 1, 16)):
        monkeypatch.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_stub)
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(_FakeCudaGbi(), 0, 3, group_blocks=gb, block_size=bs)
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                _FakeCudaGbi(), torch.tensor([0], dtype=torch.int64), 3, group_blocks=gb, block_size=bs
            )


def test_filter_expand_dcp_blocks_tensor_compiling_skips_stream_capture_check(monkeypatch):
    """Verify AOT/Dynamo compilation short-circuits is_current_stream_capturing() while still requiring a device rank tensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    def _forbid_stream_capture_check():
        raise AssertionError("torch.cuda.is_current_stream_capturing() must not be called while compiling")

    # 1. Compiling path: torch.compiler.is_compiling() == True must short-circuit
    #    torch.cuda.is_current_stream_capturing(), reject Python int / CPU rank tensors,
    #    and accept a matching CUDA device rank tensor across both Triton and PyTorch paths.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel
    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

        for kernel_impl, gb, bs in ((real_kernel, 2, 8), (None, 2, 8)):
            with monkeypatch.context() as m:
                m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                with pytest.raises(RuntimeError, match=expected_err):
                    filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, group_blocks=gb, block_size=bs)
                with pytest.raises(RuntimeError, match=expected_err):
                    filter_expand_dcp_blocks_tensor(gbi_cuda, rank_cpu, 3, group_blocks=gb, block_size=bs)

                out, counts = filter_expand_dcp_blocks_tensor(
                    gbi_cuda, rank_cuda, 3, group_blocks=gb, block_size=bs
                )
                assert tuple(out.shape) == (4, 8 * bs)
                assert tuple(counts.shape) == (4,)
                assert out.dtype == torch.int32
                assert counts.dtype == torch.int32
                assert out.device == gbi_cuda.device
                assert counts.device == gbi_cuda.device

    # 2. Non-compiling path: torch.compiler.is_compiling() == False must still query
    #    torch.cuda.is_current_stream_capturing().
    capture_checks = 0
    capturing = True

    def _spy_stream_capturing():
        nonlocal capture_checks
        capture_checks += 1
        return capturing

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _spy_stream_capturing)

    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")

        with pytest.raises(RuntimeError, match=expected_err):
            filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, block_size=8)
        assert capture_checks == 1

        out, counts = filter_expand_dcp_blocks_tensor(gbi_cuda, rank_cuda, 3, block_size=8)
        assert capture_checks == 2
        assert tuple(out.shape) == (4, 64)
        assert tuple(counts.shape) == (4,)

        capturing = False
        out_eager, counts_eager = filter_expand_dcp_blocks_tensor(gbi_cuda, 0, 3, block_size=8)
        assert capture_checks == 3
        assert tuple(out_eager.shape) == (4, 64)
        assert tuple(counts_eager.shape) == (4,)


def test_filter_expand_dcp_blocks_tensor_make_fx_fake_tracing(monkeypatch):
    """Verify real make_fx(..., tracing_mode='fake') traces fake CUDA tensors on CPU CI without
    monkeypatching is_compiling, and rejects Python-int or CPU rank (including num_blocks == 0)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    def _forbid_stream_capture_check():
        raise AssertionError(
            "torch.cuda.is_current_stream_capturing() must not be called under make_fx proxy mode"
        )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel
    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        gbi_zero_blocks = torch.zeros((4, 0), dtype=torch.int32, device="cuda:0")
        gbi_zero_rows = torch.zeros((0, 8), dtype=torch.int32, device="cuda:0")
        rank_cuda = torch.zeros((1,), dtype=torch.int64, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

    # Valid fake CUDA (gbi, rank) traces cleanly on CPU CI for both Triton and PyTorch fallback
    # paths, and for empty shapes (num_blocks == 0, rows == 0).
    for kernel_impl in (real_kernel, None):
        with monkeypatch.context() as m:
            m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
            gm = make_fx(lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8), tracing_mode="fake")(
                gbi_cuda, rank_cuda
            )
            assert len(gm.graph.nodes) > 0

    for empty_gbi in (gbi_zero_blocks, gbi_zero_rows):
        gm_empty = make_fx(
            lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8),
            tracing_mode="fake",
        )(empty_gbi, rank_cuda)
        assert len(gm_empty.graph.nodes) > 0

    # Python-int and CPU rank tensors must fail closed during make_fx fake tracing,
    # including when num_blocks == 0 or rows == 0.
    for gbi_case in (gbi_cuda, gbi_zero_blocks, gbi_zero_rows):
        for kernel_impl in (real_kernel, None):
            with monkeypatch.context() as m:
                m.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 0, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_case)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_case, rank_cpu)


def test_filter_expand_dcp_blocks_tensor_world1_descriptor_capture_and_make_fx(monkeypatch):
    """Verify DCPShards.on(0, 1, 'cuda') works under make_fx and CUDA capture while invalid ranks fail closed."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    shards_w1 = DCPShards.on(0, 1, "cuda")
    assert shards_w1.world == 1
    assert shards_w1.index is None
    assert shards_w1.owner == 0

    expected_err = (
        r"filter_expand_dcp_blocks_tensor requires a device rank tensor "
        r"during CUDA graph capture or AOT compilation"
    )
    real_kernel = dcp_mod._dcp_filter_expand_compact_kernel

    # CPU eager parity for world=1 and out-of-range rank rejection.
    gbi_cpu = torch.tensor([[-1, 0, 1, 2], [3, -1, 4, 5]], dtype=torch.int32)
    ll_cpu = torch.tensor([20, 40], dtype=torch.int32)
    out_w1, cnt_w1 = filter_expand_dcp_blocks_tensor(
        gbi_cpu, shards_w1.owner, shards_w1.world, local_lengths=ll_cpu
    )
    ref_w1, ref_cnt_w1 = filter_expand_dcp_blocks(gbi_cpu, 0, 1, local_lengths=ll_cpu, compact=True)
    assert torch.equal(out_w1, ref_w1)
    assert torch.equal(cnt_w1, ref_cnt_w1)
    with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
        filter_expand_dcp_blocks_tensor(gbi_cpu, 1, 1)
    with pytest.raises(ValueError, match="rank -1 out of range for world_size=1"):
        filter_expand_dcp_blocks_tensor(gbi_cpu, -1, 1)

    with FakeTensorMode():
        gbi_cuda = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
        gbi_zero_blocks = torch.zeros((4, 0), dtype=torch.int32, device="cuda:0")
        rank_cpu = torch.zeros((1,), dtype=torch.int64, device="cpu")

    # 1. make_fx(..., tracing_mode="fake"): world=1 owner=0 traces cleanly on both Triton
    #    and PyTorch fallback paths without calling is_current_stream_capturing().
    def _forbid_stream_capture_check():
        raise AssertionError(
            "torch.cuda.is_current_stream_capturing() must not be called under make_fx proxy mode"
        )

    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_current_stream_capturing", _forbid_stream_capture_check)
        for kernel_impl in (real_kernel, None):
            with monkeypatch.context() as mk:
                mk.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                for gbi_case in (gbi_cuda, gbi_zero_blocks):
                    gm = make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(
                            g, shards_w1.owner, shards_w1.world, block_size=8
                        ),
                        tracing_mode="fake",
                    )(gbi_case)
                    assert len(gm.graph.nodes) > 0
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g, r: filter_expand_dcp_blocks_tensor(g, r, 1, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda, rank_cpu)
                with pytest.raises(RuntimeError, match=expected_err):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 0, 3, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda)
                with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
                    make_fx(
                        lambda g: filter_expand_dcp_blocks_tensor(g, 1, 1, block_size=8),
                        tracing_mode="fake",
                    )(gbi_cuda)

    # 2. Mocked CUDA graph capture: world=1 owner=0 succeeds across both Triton (with zero
    #    host-to-device torch.tensor allocation) and PyTorch fallback paths, while world > 1
    #    with int rank, world=1 with CPU tensor rank, and rank=1 with world=1 fail closed.
    def _forbid_h2d_tensor(*_args, **_kwargs):
        raise AssertionError("world=1 Triton path must allocate rank_t on device without torch.tensor H2D")

    with monkeypatch.context() as m:
        m.setattr(torch.compiler, "is_compiling", lambda: False)
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with FakeTensorMode():
            gbi_cap = torch.zeros((4, 8), dtype=torch.int32, device="cuda:0")
            rank_cpu_cap = torch.zeros((1,), dtype=torch.int64, device="cpu")
            for kernel_impl in (real_kernel, None):
                with monkeypatch.context() as mk:
                    mk.setattr(dcp_mod, "_dcp_filter_expand_compact_kernel", kernel_impl)
                    if kernel_impl is not None:
                        mk.setattr(dcp_mod.torch, "tensor", _forbid_h2d_tensor)
                    out, counts = filter_expand_dcp_blocks_tensor(
                        gbi_cap, shards_w1.owner, shards_w1.world, block_size=8
                    )
                    assert tuple(out.shape) == (4, 64)
                    assert tuple(counts.shape) == (4,)
                    assert out.dtype == torch.int32
                    assert counts.dtype == torch.int32
                    assert out.device == gbi_cap.device
                    assert counts.device == gbi_cap.device
                    with pytest.raises(RuntimeError, match=expected_err):
                        filter_expand_dcp_blocks_tensor(gbi_cap, rank_cpu_cap, 1, block_size=8)
                    with pytest.raises(RuntimeError, match=expected_err):
                        filter_expand_dcp_blocks_tensor(gbi_cap, 0, 3, block_size=8)
                    with pytest.raises(ValueError, match="rank 1 out of range for world_size=1"):
                        filter_expand_dcp_blocks_tensor(gbi_cap, 1, 1, block_size=8)


def test_dcp_local_helpers_validation_and_rank_shape():
    """Verify argument validation and rank-tensor scalar normalization in local DCP helpers."""
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        dcp_force_newest_rows,
        dcp_local_record_counts,
        dcp_local_slots,
    )

    positions = torch.tensor([-1, 0, 15, 16, 31, 32, 47, 48], dtype=torch.int32)
    pages = torch.tensor([-1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    lengths = torch.tensor([-1, 0, 8, 16, 24, 32], dtype=torch.int32)

    bad_rank_tensors = (
        torch.zeros((2,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.float32),
        torch.zeros((1,), dtype=torch.bool),
    )

    # dcp_local_slots validation: ratio, world_size, int rank, tensor rank.
    for bad_ratio in (0, -1, 3, 4):
        with pytest.raises(ValueError, match="compression ratio must be 1 or 2"):
            dcp_local_slots(positions, pages, 0, 3, bad_ratio)
    for bad_world in (0, -1, 5):
        with pytest.raises(ValueError, match="DCP degree must be 1, 2, 3, or 4"):
            dcp_local_slots(positions, pages, 0, bad_world, 2)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_local_slots(positions, pages, bad_rank, world, 2)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_local_slots(positions, pages, bad_rank_t, world, 2)

    # dcp_local_record_counts validation: world_size, group_records, int rank, tensor rank.
    for bad_world, bad_group in ((0, 8), (-1, 8), (3, 0), (3, -8)):
        with pytest.raises(ValueError, match="must be positive"):
            dcp_local_record_counts(lengths, 0, bad_world, bad_group)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_local_record_counts(lengths, bad_rank, world, 8)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_local_record_counts(lengths, bad_rank_t, world, 8)

    # dcp_force_newest_rows validation: world_size, group_tokens, int rank, tensor rank.
    for bad_world, bad_group in ((0, 16), (-1, 16), (3, 0), (3, -16)):
        with pytest.raises(ValueError, match="must be positive"):
            dcp_force_newest_rows(positions, 0, bad_world, group_tokens=bad_group)
    for bad_rank, world in ((-1, 1), (1, 1), (-1, 3), (3, 3)):
        with pytest.raises(ValueError, match="out of range"):
            dcp_force_newest_rows(positions, bad_rank, world)
    for bad_rank_t in bad_rank_tensors:
        for world in (1, 3):
            with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
                dcp_force_newest_rows(positions, bad_rank_t, world)

    # Scalar normalization: 0D, 1D (1,), and 3D (1, 1, 1) rank tensors preserve input shapes.
    pos_0d = torch.tensor(20, dtype=torch.int32)
    page_0d = torch.tensor(0, dtype=torch.int32)
    len_0d = torch.tensor(20, dtype=torch.int32)
    for dtype in (torch.int32, torch.int64):
        for shape in ((), (1,), (1, 1, 1)):
            rank_t = torch.full(shape, 1, dtype=dtype)
            got_slots = dcp_local_slots(positions, pages, rank_t, 3, 2)
            ref_slots = dcp_local_slots(positions, pages, 1, 3, 2)
            assert got_slots.shape == positions.shape
            assert torch.equal(got_slots, ref_slots)

            got_slots_0d = dcp_local_slots(pos_0d, page_0d, rank_t, 3, 2)
            assert got_slots_0d.shape == ()
            assert torch.equal(got_slots_0d, dcp_local_slots(pos_0d, page_0d, 1, 3, 2))

            got_counts = dcp_local_record_counts(lengths, rank_t, 3, 8)
            assert got_counts.shape == lengths.shape
            assert torch.equal(got_counts, dcp_local_record_counts(lengths, 1, 3, 8))

            got_counts_0d = dcp_local_record_counts(len_0d, rank_t, 3, 8)
            assert got_counts_0d.shape == ()
            assert torch.equal(got_counts_0d, dcp_local_record_counts(len_0d, 1, 3, 8))

            got_fnr = dcp_force_newest_rows(positions, rank_t, 3)
            assert got_fnr.shape == positions.shape
            assert torch.equal(got_fnr, dcp_force_newest_rows(positions, 1, 3))

            got_fnr_0d = dcp_force_newest_rows(pos_0d, rank_t, 3)
            assert got_fnr_0d.shape == ()
            assert torch.equal(got_fnr_0d, dcp_force_newest_rows(pos_0d, 1, 3))


def test_local_to_global_dcp_index_tensor_validation():
    """Verify tensor-rank branch of local_to_global_dcp_index_tensor matches scalar validation."""
    local_idx = torch.tensor([-1, 0, 7, 8, 15], dtype=torch.int32)
    rank_t = torch.tensor([1], dtype=torch.int64)

    for bad_world in (0, -2):
        with pytest.raises(ValueError, match="world_size must be positive"):
            local_to_global_dcp_index_tensor(local_idx, rank_t, bad_world, 8)
    for bad_group in (0, -8):
        with pytest.raises(ValueError, match="group_records must be positive"):
            local_to_global_dcp_index_tensor(local_idx, rank_t, 3, bad_group)
    for bad_idx in (
        torch.zeros((4,), dtype=torch.float32),
        torch.zeros((4,), dtype=torch.int16),
    ):
        with pytest.raises(TypeError, match="local_indices must be int32 or int64"):
            local_to_global_dcp_index_tensor(bad_idx, rank_t, 3, 8)
    for bad_rank_t in (
        torch.zeros((2,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="rank tensor must be 1-element int32/int64"):
            local_to_global_dcp_index_tensor(local_idx, bad_rank_t, 3, 8)

    # Valid int32 and multi-dim 1-element rank tensors preserve shape and match scalar reference.
    ref = local_to_global_dcp_index(local_idx, 1, 3, 8)
    for rank_valid in (
        torch.tensor(1, dtype=torch.int32),
        torch.tensor([[[1]]], dtype=torch.int32),
        torch.tensor([[[1]]], dtype=torch.int64),
    ):
        got = local_to_global_dcp_index_tensor(local_idx, rank_valid, 3, 8)
        assert got.shape == local_idx.shape
        assert got.dtype == local_idx.dtype
        assert torch.equal(got, ref)


def test_filter_expand_triton_specialization_and_warmup_validation(monkeypatch):
    """Verify Triton do_not_specialize metadata and warmup_filter_expand_dcp_blocks_triton contract."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        _dcp_filter_expand_compact_kernel,
        warmup_filter_expand_dcp_blocks_triton,
    )

    assert _dcp_filter_expand_compact_kernel is not None
    assert set(_dcp_filter_expand_compact_kernel.do_not_specialize) >= {
        "num_blocks",
        "gbi_stride",
        "out_stride",
    }
    assert set(_dcp_filter_expand_compact_kernel.do_not_specialize_on_alignment) >= {
        "gbi_ptr",
        "rank_ptr",
        "local_lengths_ptr",
        "out_ptr",
        "counts_ptr",
    }

    # CPU warmup is a validated no-op.
    assert warmup_filter_expand_dcp_blocks_triton("cpu", 3) is None

    # Input validation fires before device dispatch.
    with pytest.raises(ValueError, match="power of two <= 32"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, block_size=6)
    with pytest.raises(ValueError, match="power of two <= 32"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, block_size=64)
    gbi_sample = torch.zeros((2, 4), dtype=torch.int32)
    rank_sample = torch.zeros((1,), dtype=torch.int64)
    group_tokens_err = r"group_blocks \* block_size \(8\) must equal GROUP_TOKENS \(16\)"
    with pytest.raises(ValueError, match=group_tokens_err):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match=group_tokens_err):
        filter_expand_dcp_blocks(gbi_sample, 0, 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match=group_tokens_err):
        filter_expand_dcp_blocks_tensor(gbi_sample, rank_sample, 3, group_blocks=2, block_size=4)
    with pytest.raises(ValueError, match="must be positive"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 0)
    with pytest.raises(ValueError, match="rows"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, rows=0)
    with pytest.raises(ValueError, match="gbi_dtype"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, gbi_dtype=torch.float32)
    with pytest.raises(ValueError, match="local_lengths_dtype"):
        warmup_filter_expand_dcp_blocks_triton("cpu", 3, local_lengths_dtype=torch.float32)

    # Verify gbi_dtype, local_lengths_dtype, and _init_handles wiring via CPU-simulated CUDA warmup.
    import ignition.preparation.triton as triton_prep

    recorded = []
    init_calls = []

    class _FakeCompiled:
        def _init_handles(self):
            init_calls.append(True)

    def _fake_warmup(kernel, args, grid, **options):
        recorded.append((kernel, args, grid, options))
        return _FakeCompiled()

    real_empty = torch.empty
    real_zeros = torch.zeros
    monkeypatch.setattr(triton_prep, "warmup_triton", _fake_warmup)
    monkeypatch.setattr(dcp_mod.torch, "device", lambda _d: SimpleNamespace(type="cuda"))
    monkeypatch.setattr(dcp_mod.torch, "empty", lambda shape, dtype, device: real_empty(shape, dtype=dtype))
    monkeypatch.setattr(dcp_mod.torch, "zeros", lambda shape, dtype, device: real_zeros(shape, dtype=dtype))

    res = warmup_filter_expand_dcp_blocks_triton(
        "cuda",
        3,
        has_local_len=True,
        rows=2,
        num_blocks=16,
        gbi_dtype=torch.int64,
        local_lengths_dtype=torch.int64,
    )
    assert isinstance(res, _FakeCompiled)
    assert init_calls == [True]
    kernel, args, grid, options = recorded[-1]
    assert kernel is _dcp_filter_expand_compact_kernel
    assert grid == (2,)
    assert args[0].dtype == torch.int64 and args[0].shape == (2, 16)
    assert args[1].dtype == torch.int64 and args[1].shape == (1,)
    assert args[2].dtype == torch.int64 and args[2].shape == (2,)
    assert options["WORLD"] == 3 and options["HAS_LOCAL_LEN"] is True and options["num_warps"] == 8


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("world", (2, 3, 4))
def test_filter_expand_dcp_blocks_cuda_triton_parity_and_graph_capture(world: int, monkeypatch):
    """CUDA parity and capture-time zero-recompilation safety of _dcp_filter_expand_compact_kernel."""
    import triton.compiler as triton_compiler

    from hyperflare_recipes.recipes.deepseek41.dcp import (
        _dcp_filter_expand_compact_kernel,
        warmup_filter_expand_dcp_blocks_triton,
    )

    device = torch.device("cuda")
    torch.manual_seed(777 + world)
    rows, num_blocks = 7, 300
    gbi_cpu = torch.randint(-6, 150, (rows, num_blocks), dtype=torch.int32)
    gbi_cpu[0, :] = -1
    local_lens_cpu = torch.tensor([0, 37, 13, 1, 10000, 125, 16], dtype=torch.int32)
    gbi = gbi_cpu.to(device)
    local_lens = local_lens_cpu.to(device)

    # Warm with default num_blocks=DCP_BLOCK_TOPK (2048) across int32 and int64 input dtypes.
    for has_ll in (True, False):
        warmup_filter_expand_dcp_blocks_triton(device, world, has_local_len=has_ll)
    warmup_filter_expand_dcp_blocks_triton(
        device,
        world,
        has_local_len=True,
        gbi_dtype=torch.int64,
        local_lengths_dtype=torch.int64,
    )

    # Forbid both Triton compilation and lazy CUDA module loading immediately after default warmup
    # so both non-div16 eager calls and CUDA graph capture must hit the warmed specializations.
    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("_dcp_filter_expand_compact_kernel compiled after default warmup")

    def _forbid_init_handles(self):
        if self.module is None:
            raise AssertionError(
                f"uninitialized Triton kernel {self.name!r} loaded module after default warmup"
            )

    monkeypatch.setattr(_dcp_filter_expand_compact_kernel, "_do_compile", _forbid_compile)
    monkeypatch.setattr(triton_compiler.CompiledKernel, "_init_handles", _forbid_init_handles)

    for r in range(world):
        rank_t = torch.tensor([r], dtype=torch.int64, device=device)
        for ll_cpu, ll_gpu in ((None, None), (local_lens_cpu, local_lens)):
            ref_out, ref_cnt = filter_expand_dcp_blocks(
                gbi_cpu, r, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll_cpu, compact=True
            )
            got_out, got_cnt = filter_expand_dcp_blocks_tensor(
                gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=ll_gpu
            )
            torch.cuda.synchronize()
            assert torch.equal(got_out.cpu(), ref_out)
            assert torch.equal(got_cnt.cpu(), ref_cnt)

    # Empty / zero-block edge cases on CUDA.
    empty_out, empty_cnt = filter_expand_dcp_blocks_tensor(
        torch.empty((0, 8), dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int64, device=device),
        world,
    )
    assert empty_out.shape == (0, 64) and empty_cnt.shape == (0,)

    # Capture non-div16 num_blocks=300, non-16B-aligned local_lens[1:], num_blocks=1, and int64 inputs.
    rank_t = torch.tensor([0], dtype=torch.int64, device=device)
    gbi_i64 = gbi.to(torch.int64)
    local_lens_i64 = local_lens.to(torch.int64)
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        cap_out, cap_cnt = filter_expand_dcp_blocks_tensor(
            gbi, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens
        )
        cap_unaligned_out, cap_unaligned_cnt = filter_expand_dcp_blocks_tensor(
            gbi[1:], rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens[1:]
        )
        cap_one_out, cap_one_cnt = filter_expand_dcp_blocks_tensor(
            gbi[:, :1], rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=None
        )
        cap_i64_out, cap_i64_cnt = filter_expand_dcp_blocks_tensor(
            gbi_i64, rank_t, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens_i64
        )
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                gbi, 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens
            )
        with pytest.raises(RuntimeError, match="device rank tensor"):
            filter_expand_dcp_blocks_tensor(
                gbi,
                torch.tensor([0], dtype=torch.int64),
                world,
                DCP_GROUP_BLOCKS,
                block_size=DCP_BLOCK_SIZE,
                local_lengths=local_lens,
            )
    graph.replay()
    torch.cuda.synchronize()
    ref_out, ref_cnt = filter_expand_dcp_blocks(
        gbi_cpu, 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=local_lens_cpu, compact=True
    )
    ref_unaligned_out, ref_unaligned_cnt = filter_expand_dcp_blocks(
        gbi_cpu[1:],
        0,
        world,
        DCP_GROUP_BLOCKS,
        block_size=DCP_BLOCK_SIZE,
        local_lengths=local_lens_cpu[1:],
        compact=True,
    )
    ref_one_out, ref_one_cnt = filter_expand_dcp_blocks(
        gbi_cpu[:, :1], 0, world, DCP_GROUP_BLOCKS, block_size=DCP_BLOCK_SIZE, local_lengths=None, compact=True
    )
    assert torch.equal(cap_out.cpu(), ref_out)
    assert torch.equal(cap_cnt.cpu(), ref_cnt)
    assert torch.equal(cap_unaligned_out.cpu(), ref_unaligned_out)
    assert torch.equal(cap_unaligned_cnt.cpu(), ref_unaligned_cnt)
    assert torch.equal(cap_one_out.cpu(), ref_one_out)
    assert torch.equal(cap_one_cnt.cpu(), ref_one_cnt)
    assert torch.equal(cap_i64_out.cpu(), ref_out)
    assert torch.equal(cap_i64_cnt.cpu(), ref_cnt)


# ---------------------------------------------------------------------------
# 2. Multi-Rank Pure-CPU End-to-End Grouped-Superpage DCP Pipeline Parity
# ---------------------------------------------------------------------------


def test_end_to_end_cpu_dcp3_l20_to_l24_to_kv_gather_parity():
    """Full 3-rank pure-CPU simulation of L20 -> filter_expand -> L24 -> kv_gather -> MLA view parity."""
    b12x_gather = pytest.importorskip("b12x.comm.pcie.pcie_dcp_kv_gather")
    as_compressed_mla_kv_view = b12x_gather.as_compressed_mla_kv_view
    kv_gather_reference = b12x_gather.kv_gather_reference

    torch.manual_seed(2026)
    world = 3
    seq_len = 900  # Spans 2 full 384-token superpages + 132-token tail (multiple 16-token chunks!)
    page_ids = [5, 2, 9]  # Non-contiguous physical page table!
    num_phys_pages = 12
    page_table = torch.tensor([page_ids], dtype=torch.int32)

    # ---- Step A: Populate single-rank reference & 3-rank DCP latent caches (ratio=1 for L20..39) ----
    ref_latents_r1 = torch.zeros((seq_len, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
    for g in range(seq_len):
        ref_latents_r1[g, 0] = g & 0xFF
        ref_latents_r1[g, 1] = (g >> 8) & 0xFF
        ref_latents_r1[g, 2:] = ((g * 37 + torch.arange(NVFP4_LATENT_RECORD_BYTES - 2)) & 0xFF).to(torch.uint8)

    rank_caches_r1 = [
        torch.zeros((num_phys_pages, 128, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]
    all_positions = torch.arange(seq_len, dtype=torch.int64)
    all_pages = page_table[0, all_positions // 384].to(torch.int64)
    for r in range(world):
        slots = dcp_local_slots(all_positions, all_pages, r, world, ratio=1)
        for g in range(seq_len):
            sl = int(slots[g].item())
            if sl >= 0:
                pg = sl // 128
                off = sl % 128
                rank_caches_r1[r][pg, off] = ref_latents_r1[g]

    written_count = sum(
        int((dcp_local_slots(all_positions, all_pages, r, world, ratio=1) >= 0).sum().item())
        for r in range(world)
    )
    assert written_count == seq_len

    # ---- Step B: Query rows (verify boundary crossing pos=15->16, plus long-context rows up to 899) ----
    query_positions = torch.tensor([14, 15, 16, 17, 450, 899], dtype=torch.int64)
    num_rows = query_positions.numel()
    l20_scores = torch.randn((num_rows, seq_len), dtype=torch.float32)
    l24_scores = torch.randn((num_rows, seq_len), dtype=torch.float32)

    k_blocks = 32  # Top-32 blocks (256 records) to exercise real top-k pruning on 113 blocks.

    ref_top_blocks = torch.full((num_rows, k_blocks), -1, dtype=torch.int32)
    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        vis_blocks = (vis + DCP_BLOCK_SIZE - 1) // DCP_BLOCK_SIZE
        newest_blk = (vis - 1) // DCP_BLOCK_SIZE
        blk_sc = torch.full((vis_blocks,), float("-inf"), dtype=torch.float32)
        for b in range(vis_blocks):
            lo = b * DCP_BLOCK_SIZE
            hi = min(vis, lo + DCP_BLOCK_SIZE)
            blk_sc[b] = l20_scores[i, lo:hi].max()
        blk_sc[newest_blk] = float("inf")
        k_eff = min(k_blocks, vis_blocks)
        _, top_b = torch.topk(blk_sc, k=k_eff, largest=True, sorted=True)
        ref_top_blocks[i, :k_eff] = top_b.to(torch.int32)

    rank_blk_indices = []
    rank_blk_scores = []
    rank_local_lengths = []
    for r in range(world):
        fnr = dcp_force_newest_rows(query_positions, r, world)
        local_lens = dcp_local_record_counts(query_positions + 1, r, world, group_records=16)
        rank_local_lengths.append(local_lens)
        loc_blk_idx = torch.full((num_rows, k_blocks), -1, dtype=torch.int32)
        loc_blk_sc = torch.full((num_rows, k_blocks), float("-inf"), dtype=torch.float32)
        for i in range(num_rows):
            ll = int(local_lens[i].item())
            if ll <= 0:
                continue
            n_loc_blk = (ll + DCP_BLOCK_SIZE - 1) // DCP_BLOCK_SIZE
            sc_vec = torch.full((n_loc_blk,), float("-inf"), dtype=torch.float32)
            for lb in range(n_loc_blk):
                gb = int(
                    local_to_global_dcp_index(
                        torch.tensor([lb], dtype=torch.int32), r, world, DCP_GROUP_BLOCKS
                    ).item()
                )
                lo = gb * DCP_BLOCK_SIZE
                hi = min(int(query_positions[i].item()) + 1, lo + DCP_BLOCK_SIZE)
                sc_vec[lb] = l20_scores[i, lo:hi].max()
            if int(fnr[i].item()) == 1:
                sc_vec[n_loc_blk - 1] = float("inf")
            k_eff = min(k_blocks, n_loc_blk)
            vals, idxs = torch.topk(sc_vec, k=k_eff, largest=True, sorted=True)
            loc_blk_idx[i, :k_eff] = idxs.to(torch.int32)
            loc_blk_sc[i, :k_eff] = vals
        rank_blk_indices.append(loc_blk_idx)
        rank_blk_scores.append(loc_blk_sc)

    merged_global_blocks = dcp_topk_merge_reference(
        rank_blk_indices,
        rank_blk_scores,
        world_size=world,
        group_records=DCP_GROUP_BLOCKS,
        topk=k_blocks,
    )

    for i in range(num_rows):
        ref_set = {int(x) for x in ref_top_blocks[i].tolist() if x >= 0}
        got_set = {int(x) for x in merged_global_blocks[i].tolist() if x >= 0}
        assert got_set == ref_set, f"L20 block mismatch on row {i}: got={got_set}, ref={ref_set}"

    # ---- Step C: filter_expand_dcp_blocks on each rank -> L24 local re-indexing -> global top-K ----
    k_l24 = 64
    ref_l24_selected = torch.full((num_rows, k_l24), -1, dtype=torch.int32)
    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        cand_recs = []
        for gb in merged_global_blocks[i].tolist():
            if gb < 0:
                continue
            lo = gb * DCP_BLOCK_SIZE
            for g in range(lo, min(vis, lo + DCP_BLOCK_SIZE)):
                cand_recs.append(g)
        cand_t = torch.tensor(cand_recs, dtype=torch.int32)
        cand_sc = l24_scores[i, cand_t.long()]
        k_eff = min(k_l24, cand_t.numel())
        _, pos = torch.topk(cand_sc, k=k_eff, largest=True, sorted=True)
        ref_l24_selected[i, :k_eff] = cand_t[pos]

    rank_l24_glob_idx = []
    rank_l24_scores = []
    total_expanded_per_row = torch.zeros(num_rows, dtype=torch.int32)
    for r in range(world):
        cands, counts = filter_expand_dcp_blocks_tensor(
            merged_global_blocks,
            torch.tensor([r], dtype=torch.int64),
            world,
            group_blocks=DCP_GROUP_BLOCKS,
            block_size=DCP_BLOCK_SIZE,
            local_lengths=rank_local_lengths[r],
        )
        total_expanded_per_row += counts
        loc_sel = torch.full((num_rows, k_l24), -1, dtype=torch.int32)
        loc_sc = torch.full((num_rows, k_l24), float("-inf"), dtype=torch.float32)
        for i in range(num_rows):
            cnt = int(counts[i].item())
            if cnt == 0:
                continue
            local_cands = cands[i, :cnt]
            global_cands = local_to_global_dcp_index(local_cands, rank=r, world_size=world, group_records=16)
            sc = l24_scores[i, global_cands.long()]
            k_eff = min(k_l24, cnt)
            vals, pos = torch.topk(sc, k=k_eff, largest=True, sorted=True)
            loc_sel[i, :k_eff] = local_cands[pos]
            loc_sc[i, :k_eff] = vals
        rank_l24_glob_idx.append(loc_sel)
        rank_l24_scores.append(loc_sc)

    for i in range(num_rows):
        vis = int(query_positions[i].item()) + 1
        expected_cands = sum(
            max(0, min(vis, (gb + 1) * DCP_BLOCK_SIZE) - gb * DCP_BLOCK_SIZE)
            for gb in merged_global_blocks[i].tolist()
            if gb >= 0
        )
        assert int(total_expanded_per_row[i].item()) == expected_cands

    merged_l24_global = dcp_topk_merge_reference(
        rank_l24_glob_idx,
        rank_l24_scores,
        world_size=world,
        group_records=16,
        topk=k_l24,
    )
    for i in range(num_rows):
        assert torch.equal(merged_l24_global[i], ref_l24_selected[i])

    # ---- Step D: kv_gather_reference -> as_compressed_mla_kv_view -> bit-for-bit parity ----
    global_selected_512 = torch.full((num_rows, DCP_TOPK), -1, dtype=torch.int32)
    global_selected_512[:, :k_l24] = merged_l24_global

    gathered_kv, scratch_indices = kv_gather_reference(
        global_selected_512,
        rank_caches_r1,
        [page_table] * world,
        group_records=16,
        local_page_records=128,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
    )
    mla_kv_view = as_compressed_mla_kv_view(gathered_kv, indexed_page_size=DCP_GATHER_INDEXED_PAGE_SIZE)
    assert mla_kv_view.shape == (num_rows * (DCP_TOPK // 64), 64 * NVFP4_LATENT_RECORD_BYTES)
    mla_kv_pages = mla_kv_view.view(-1, 64, NVFP4_LATENT_RECORD_BYTES)

    for i in range(num_rows):
        for k in range(DCP_TOPK):
            g_id = int(global_selected_512[i, k].item())
            s_id = int(scratch_indices[i, k].item())
            if g_id < 0:
                assert s_id == -1
            else:
                pg = s_id // 64
                off = s_id % 64
                assert torch.equal(mla_kv_pages[pg, off], ref_latents_r1[g_id])

    # ---- Step E: Also verify ratio=2 (L2/8/14: group_records=8, local_page_records=64) gather parity! ----
    n_rec_r2 = seq_len // 2
    ref_latents_r2 = torch.zeros((n_rec_r2, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
    for g in range(n_rec_r2):
        ref_latents_r2[g, 0] = (g ^ 0xA5) & 0xFF
        ref_latents_r2[g, 1] = (g >> 8) & 0xFF
        ref_latents_r2[g, 2:] = ((g * 19 + torch.arange(NVFP4_LATENT_RECORD_BYTES - 2)) & 0xFF).to(torch.uint8)

    rank_caches_r2 = [
        torch.zeros((num_phys_pages, 64, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
        for _ in range(world)
    ]
    odd_positions = torch.arange(1, seq_len, 2, dtype=torch.int64)
    odd_pages = page_table[0, odd_positions // 384].to(torch.int64)
    for r in range(world):
        slots_r2 = dcp_local_slots(odd_positions, odd_pages, r, world, ratio=2)
        for g in range(n_rec_r2):
            sl = int(slots_r2[g].item())
            if sl >= 0:
                rank_caches_r2[r][sl // 64, sl % 64] = ref_latents_r2[g]

    gidx_r2 = torch.full((2, DCP_TOPK), -1, dtype=torch.int32)
    gidx_r2[0, :n_rec_r2] = torch.arange(n_rec_r2, dtype=torch.int32)
    gidx_r2[1, :100] = torch.arange(0, 400, 4, dtype=torch.int32)
    gathered_r2, scratch_r2 = kv_gather_reference(
        gidx_r2,
        rank_caches_r2,
        [page_table] * world,
        group_records=8,
        local_page_records=64,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
    )
    mla_r2_pages = as_compressed_mla_kv_view(gathered_r2, indexed_page_size=64).view(-1, 64, NVFP4_LATENT_RECORD_BYTES)
    for i in range(2):
        for k in range(DCP_TOPK):
            g_id = int(gidx_r2[i, k].item())
            s_id = int(scratch_r2[i, k].item())
            if g_id < 0:
                assert s_id == -1
            else:
                assert torch.equal(mla_r2_pages[s_id // 64, s_id % 64], ref_latents_r2[g_id])


def test_ping_pong_slot_assignment_across_ds41_layers():
    """DeepSeek V4.1 40-layer index-source ping-pong slot alternation schedule."""
    index_sources = {2, 8, 14, 20, 24, 28, 32, 36}
    ratios = [0, 0] + [2] * 18 + [1] * 20

    active_slot = 0
    next_slot = 0
    assigned = {}
    for layer in range(40):
        if ratios[layer] == 0:
            assigned[layer] = 0
        elif layer in index_sources:
            assigned[layer] = next_slot
            active_slot = next_slot
            next_slot ^= 1
        else:
            assigned[layer] = active_slot

    expected_source_slots = {2: 0, 8: 1, 14: 0, 20: 1, 24: 0, 28: 1, 32: 0, 36: 1}
    for src, slot in expected_source_slots.items():
        assert assigned[src] == slot

    for lo, hi, slot in (
        (2, 7, 0),
        (8, 13, 1),
        (14, 19, 0),
        (20, 23, 1),
        (24, 27, 0),
        (28, 31, 1),
        (32, 35, 0),
        (36, 39, 1),
    ):
        for layer in range(lo, hi + 1):
            assert assigned[layer] == slot, f"layer {layer}: expected slot {slot}, got {assigned[layer]}"


# ---------------------------------------------------------------------------
# 3. PreparedDCPKVReconstruct, PreparedDCPKVGather, PreparedDCPTopK & DCPContext
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("record_bytes", [68, 288])
def test_prepared_dcp_kv_reconstruct_dynamic_p2p_forwards_planar_index(world, ratio, record_bytes):
    """Verify PreparedDCPKVReconstruct forwards planar_index=True for 68B MXFP4 index pages and
    planar_index=False for 288B NVFP4 latent pages into PCIeDCPKVReconstruct (eager, Half B, make_fx)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_RECON_MAX_CHUNK_BYTES,
        INDEX_DATA_BYTES,
        INDEX_RECORD_BYTES,
        INDEX_SCALE_BYTES,
        PreparedDCPKVReconstruct,
        dcp_reconstruct_reference,
    )

    assert INDEX_RECORD_BYTES == INDEX_DATA_BYTES + INDEX_SCALE_BYTES == 68
    expected_planar = record_bytes == INDEX_RECORD_BYTES
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * record_bytes
    max_superpages = 6
    num_phys = max_superpages + 3
    torch.manual_seed(4740 + world * 100 + ratio * 10 + record_bytes)
    page_table = torch.randperm(num_phys, dtype=torch.int32)[:max_superpages].view(1, max_superpages).contiguous()
    total_tokens = max_superpages * page_tokens
    global_records = torch.randint(0, 256, (total_tokens // ratio, record_bytes), dtype=torch.uint8)
    rank_caches = [torch.zeros((num_phys, local_page_bytes), dtype=torch.uint8) for _ in range(world)]

    pos_all = torch.arange(0, total_tokens, dtype=torch.int32)
    pages_all = page_table[0, pos_all // page_tokens]
    for r in range(world):
        slots = dcp_local_slots(pos_all, pages_all, r, world, ratio)
        for i in range(pos_all.numel()):
            s = int(slots[i].item())
            if s >= 0:
                grec = int(pos_all[i].item()) // ratio
                phys, off = s // local_recs, s % local_recs
                if expected_planar:
                    rank_caches[r][phys, off * 64 : (off + 1) * 64].copy_(global_records[grec, :64])
                    rank_caches[r][phys, local_recs * 64 + off * 4 : local_recs * 64 + (off + 1) * 4].copy_(
                        global_records[grec, 64:68]
                    )
                else:
                    rank_caches[r][phys, off * record_bytes : (off + 1) * record_bytes].copy_(global_records[grec])

    calls: list[dict] = []

    class _FakeDynamicReconRuntime:
        DYNAMIC_DCP_KV_RECONSTRUCT = True
        USES_DMA_COPY = False
        shard_capacity = DCP_RECON_MAX_CHUNK_BYTES

        def reconstruct(
            self,
            cache,
            pt,
            dst,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            del cache
            calls.append(
                {
                    "start_sp": int(start_sp.item()),
                    "end_sp": int(end_sp.item()),
                    "max_superpages": max_superpages,
                    "local_page_bytes": local_page_bytes,
                    "group_bytes": group_bytes,
                    "planar_index": planar_index,
                }
            )
            s0 = max(0, min(max_superpages, int(start_sp.item())))
            e0 = max(0, min(max_superpages, int(end_sp.item())))
            if e0 > s0:
                ref = dcp_reconstruct_reference(
                    rank_caches,
                    pt,
                    ratio=ratio,
                    record_bytes=record_bytes,
                    max_superpages=max_superpages,
                    active_superpages=e0,
                )
                if planar_index:
                    dst[s0 * world : e0 * world].copy_(ref[s0 * world : e0 * world])
                else:
                    dst_sp = dst.view(max_superpages, -1)
                    ref_sp = ref.view(max_superpages, -1)
                    dst_sp[s0:e0].copy_(ref_sp[s0:e0])
            return dst

    rt = _FakeDynamicReconRuntime()
    recon = PreparedDCPKVReconstruct(
        max_superpages=max_superpages,
        ratio=ratio,
        record_bytes=record_bytes,
        world_size=world,
        runtime=rt,
        session=None,
        coordinator=None,
        name=f"dyn_planar_w{world}_r{ratio}_b{record_bytes}",
        device=torch.device("cpu"),
        half_tokens=2 * page_tokens,
    )
    assert recon.is_dynamic_p2p is True
    assert recon.planar_index is expected_planar
    assert recon._dynamic_op is not None
    assert recon._dynamic_op.planar_index is expected_planar
    assert not hasattr(recon._dynamic_op, "_prepare_kernel")

    dst = torch.zeros(recon.dst_shape, dtype=torch.uint8)
    pos_a = torch.arange(0, 3 * page_tokens - 5, dtype=torch.int32)
    recon.reconstruct_full(rank_caches[0], page_table, pos_a, dst)
    assert calls[-1]["planar_index"] is expected_planar
    assert (calls[-1]["start_sp"], calls[-1]["end_sp"]) == (0, 3)
    ref_a = dcp_reconstruct_reference(
        rank_caches,
        page_table,
        ratio=ratio,
        record_bytes=record_bytes,
        max_superpages=max_superpages,
        active_superpages=3,
    )
    assert torch.equal(dst, ref_a)

    pos_b = torch.arange(3 * page_tokens - 5, 5 * page_tokens + 7, dtype=torch.int32)
    recon.reconstruct_half_b(rank_caches[0], page_table, pos_b, dst)
    assert calls[-1]["planar_index"] is expected_planar
    assert (calls[-1]["start_sp"], calls[-1]["end_sp"]) == (2, 6)
    ref_b = dcp_reconstruct_reference(
        rank_caches,
        page_table,
        ratio=ratio,
        record_bytes=record_bytes,
        max_superpages=max_superpages,
        active_superpages=6,
    )
    assert torch.equal(dst, ref_b)

    fx_dst = torch.zeros(recon.dst_shape, dtype=torch.uint8)
    gm = make_fx(lambda c, pt, pos, out: recon.reconstruct_full(c, pt, pos, out))(
        rank_caches[0], page_table, pos_a, fx_dst.clone()
    )
    dyn_nodes = [n for n in gm.graph.nodes if "dcp_kv_reconstruct_dynamic" in str(n.target)]
    assert len(dyn_nodes) == 1
    traced_planar = dyn_nodes[0].args[7] if len(dyn_nodes[0].args) > 7 else False
    assert traced_planar is expected_planar
    calls_before_fx = len(calls)
    out_fx = gm(rank_caches[0], page_table, pos_a, fx_dst)
    assert len(calls) == calls_before_fx + 1
    assert calls[-1]["planar_index"] is expected_planar
    assert torch.equal(out_fx, ref_a)
    assert record_bytes in (INDEX_RECORD_BYTES, NVFP4_LATENT_RECORD_BYTES)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1 for Triton planar index recon + MXFP4 indexer",
)
@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("ratio", [1, 2])
def test_dcp_index_reconstruct_cuda_mxfp4_indexer_parity(world, ratio):
    """End-to-end CUDA regression: planar SoA index recon matches non-DCP PreparedMXFP4Indexer bit-for-bit."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer, _write as _write_mxfp4_keys
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        INDEX_RECORD_BYTES,
        PreparedDCPKVReconstruct,
        dcp_reconstruct_reference,
    )

    dev = torch.device("cuda")
    session = RecordedPreparationSession(
        device=dev,
        checkpoint="test_dcp_idx_recon",
        workload_schema="test_dcp_idx_recon",
        numerical_policy="default",
        autotune_effort="off",
    )
    workspace = ScratchArena(dev)
    session.register_scratch(workspace)
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * INDEX_RECORD_BYTES
    max_superpages = 9
    num_phys_pages = max_superpages + 4  # 13: non-1, non-div-16!
    total_tokens = (max_superpages - 1) * page_tokens
    active_tokens_a = 4 * page_tokens - 17
    active_tokens_b = 7 * page_tokens + 29
    assert active_tokens_b <= total_tokens

    torch.manual_seed(4200 + world * 10 + ratio)
    dcp_pt = torch.randperm(num_phys_pages, dtype=torch.int32, device=dev)[:max_superpages].view(1, max_superpages)
    dcp_pt[0, max_superpages - 1] = -1
    ref_num_pages = max_superpages * world
    ref_pt = torch.randperm(ref_num_pages + 5, dtype=torch.int32, device=dev)[:ref_num_pages].view(1, ref_num_pages)

    total_recs = total_tokens // ratio
    all_keys = (
        torch.randn(total_recs, 128, dtype=torch.float32, device=dev)
        * (2.0 ** torch.randint(-4, 5, (total_recs, 1), device=dev))
    ).to(torch.bfloat16)

    ref_cache = torch.zeros((ref_num_pages + 5, local_page_bytes), dtype=torch.uint8, device=dev)
    rank_caches = [torch.zeros((num_phys_pages, local_page_bytes), dtype=torch.uint8, device=dev) for _ in range(world)]

    q_rows = 16
    iq = torch.randn(q_rows, 32, 128, dtype=torch.bfloat16, device=dev)
    iw = torch.randn(q_rows, 32, dtype=torch.bfloat16, device=dev)
    q_lens = torch.linspace(active_tokens_a // ratio, active_tokens_b // ratio, q_rows, device=dev).to(torch.int32)
    active_w = q_lens.amax().view(1)
    id_pt = torch.arange(ref_num_pages, dtype=torch.int32, device=dev).view(1, ref_num_pages)

    sel_ref_out = torch.empty((q_rows, 512), dtype=torch.int32, device=dev)
    sel_ref_sc = torch.empty((q_rows, 512), dtype=torch.float32, device=dev)
    sel_dcp_out = torch.empty((q_rows, 512), dtype=torch.int32, device=dev)
    sel_dcp_sc = torch.empty((q_rows, 512), dtype=torch.float32, device=dev)

    idx_ref = PreparedMXFP4Indexer(
        iq,
        iw,
        ref_cache,
        ref_pt.expand(q_rows, -1),
        q_lens,
        active_w,
        sel_ref_out,
        page_size=local_recs,
        session=session,
        name=f"ref_w{world}_r{ratio}",
        workspace=workspace,
        mode="prefill",
        output_scores=sel_ref_sc,
    ).functional(session=session)
    recon_dst = torch.zeros((ref_num_pages, local_page_bytes), dtype=torch.uint8, device=dev)
    idx_dcp = PreparedMXFP4Indexer(
        iq,
        iw,
        rank_caches[0],
        id_pt.expand(q_rows, -1),
        q_lens,
        active_w,
        sel_dcp_out,
        page_size=local_recs,
        session=session,
        name=f"dcp_w{world}_r{ratio}",
        workspace=workspace,
        mode="prefill",
        output_scores=sel_dcp_sc,
        select_cache=recon_dst,
    ).functional(session=session)
    session.tune()
    assert idx_dcp._requires_explicit_cache is True
    assert idx_dcp.select_cache is None

    def _write_keys_range(tok_start: int, tok_end: int) -> None:
        pos = torch.arange(tok_start, tok_end, dtype=torch.int32, device=dev)
        write_mask = (pos % ratio) == (ratio - 1)
        pos_w = pos[write_mask]
        grecs = (pos_w // ratio).to(torch.long)
        keys_w = all_keys[grecs]
        ref_pages = ref_pt[0, grecs // local_recs]
        ref_slots = (ref_pages.to(torch.int64) * local_recs + (grecs % local_recs)).to(torch.int64)
        _write_mxfp4_keys(keys_w, ref_cache, ref_slots, idx_ref.plan.handle)
        dcp_pages = dcp_pt[0, pos_w // page_tokens]
        for r in range(world):
            slots_r = dcp_local_slots(pos_w, dcp_pages, r, world, ratio).to(torch.int64)
            _write_mxfp4_keys(keys_w, rank_caches[r], slots_r, idx_ref.plan.handle)

    class _CudaDynamicMockRt:
        DYNAMIC_DCP_KV_RECONSTRUCT = True

        def reconstruct(
            self,
            cache,
            pt,
            dst,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            del cache, local_page_bytes, group_bytes
            assert planar_index is True
            s0 = max(0, min(max_superpages, int(start_sp.item())))
            e0 = max(0, min(max_superpages, int(end_sp.item())))
            if e0 > s0:
                ref = dcp_reconstruct_reference(
                    [c.cpu() for c in rank_caches],
                    pt.cpu(),
                    ratio=ratio,
                    record_bytes=INDEX_RECORD_BYTES,
                    max_superpages=max_superpages,
                    active_superpages=e0,
                )
                dst[s0 * world : e0 * world].copy_(ref[s0 * world : e0 * world].to(dst.device))
            return dst

    recon = PreparedDCPKVReconstruct(
        max_superpages=max_superpages,
        ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES,
        world_size=world,
        runtime=_CudaDynamicMockRt(),
        session=None,
        coordinator=None,
        name=f"cuda_idx_recon_w{world}_r{ratio}",
        device=dev,
        half_tokens=3 * page_tokens,
    )

    # Half A full reconstruct
    _write_keys_range(0, active_tokens_a)
    pos_a = torch.arange(0, active_tokens_a, dtype=torch.int32, device=dev)
    end_sp_a = (active_tokens_a - 1) // page_tokens + 1
    recon.reconstruct_full(rank_caches[0], dcp_pt, pos_a, recon_dst)

    ref_cpu_a = dcp_reconstruct_reference(
        [c.cpu() for c in rank_caches],
        dcp_pt.cpu(),
        ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES,
        max_superpages=max_superpages,
        active_superpages=end_sp_a,
    )
    assert torch.equal(recon_dst.cpu(), ref_cpu_a)

    # Half B incremental reconstruct
    _write_keys_range(active_tokens_a, active_tokens_b)
    pos_b = torch.arange(active_tokens_a, active_tokens_b, dtype=torch.int32, device=dev)
    end_sp_b = (active_tokens_b - 1) // page_tokens + 1
    recon.reconstruct_half_b(rank_caches[0], dcp_pt, pos_b, recon_dst)

    ref_cpu_b = dcp_reconstruct_reference(
        [c.cpu() for c in rank_caches],
        dcp_pt.cpu(),
        ratio=ratio,
        record_bytes=INDEX_RECORD_BYTES,
        max_superpages=max_superpages,
        active_superpages=end_sp_b,
    )
    assert torch.equal(recon_dst.cpu(), ref_cpu_b)

    active_recs_b = active_tokens_b // ratio
    active_full_pages = active_recs_b // local_recs
    tail_recs = active_recs_b % local_recs
    for p in range(active_full_pages):
        phys_ref = int(ref_pt[0, p].item())
        assert torch.equal(recon_dst[p], ref_cache[phys_ref]), f"Mismatch on linear page {p}"
    if tail_recs > 0:
        phys_tail = int(ref_pt[0, active_full_pages].item())
        assert torch.equal(recon_dst[active_full_pages, : tail_recs * 64], ref_cache[phys_tail, : tail_recs * 64])
        assert torch.equal(
            recon_dst[active_full_pages, local_recs * 64 : local_recs * 64 + tail_recs * 4],
            ref_cache[phys_tail, local_recs * 64 : local_recs * 64 + tail_recs * 4],
        )

    idx_ref(
        iq, iw, ref_pt.expand(q_rows, -1), q_lens, active_w, output=sel_ref_out, output_scores=sel_ref_sc, cache=ref_cache
    )
    idx_dcp(
        iq, iw, id_pt.expand(q_rows, -1), q_lens, active_w, output=sel_dcp_out, output_scores=sel_dcp_sc, cache=recon_dst
    )
    torch.cuda.synchronize()
    assert torch.equal(sel_dcp_sc.sort(dim=-1).values, sel_ref_sc.sort(dim=-1).values), (
        f"Indexer top-512 scores mismatch (world={world}, ratio={ratio})"
    )
    for row in range(q_rows):
        m_ref = dict(zip(sel_ref_out[row].tolist(), sel_ref_sc[row].tolist()))
        m_dcp = dict(zip(sel_dcp_out[row].tolist(), sel_dcp_sc[row].tolist()))
        cutoff = min(m_ref.values())
        for k in set(m_ref) & set(m_dcp):
            assert m_ref[k] == m_dcp[k], f"Score mismatch at row={row} key={k}: {m_ref[k]} vs {m_dcp[k]}"
        for k in set(m_ref) - set(m_dcp):
            assert m_ref[k] == cutoff, f"Non-tie index missing from DCP at row={row} key={k}: {m_ref[k]} != {cutoff}"
        for k in set(m_dcp) - set(m_ref):
            assert m_dcp[k] == cutoff, f"Non-tie extra index in DCP at row={row} key={k}: {m_dcp[k]} != {cutoff}"

    # Verify phys=-1 hole zeros reconstructed output pages cleanly.
    recon_dst_hole = torch.full_like(recon_dst, 0x5A)
    pos_all = torch.arange(0, max_superpages * page_tokens, dtype=torch.int32, device=dev)
    recon.reconstruct_full(rank_caches[0], dcp_pt, pos_all, recon_dst_hole)
    hole_start_page = (max_superpages - 1) * world
    assert torch.all(recon_dst_hole[hole_start_page : hole_start_page + world] == 0)


def test_dcp_reconstruct_sparse_phys_holes_empty_positions_and_guards():
    """Sparse phys=-1 holes zero reference pages cleanly, empty positions are a no-op,
    and PreparedDCPKVReconstruct enforces dynamic SM-P2P and tensor contracts."""
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        PreparedDCPKVReconstruct,
        dcp_reconstruct_reference,
    )

    world, ratio, max_sp = 3, 2, 6
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    page_bytes = local_recs * NVFP4_LATENT_RECORD_BYTES
    torch.manual_seed(2026)
    rank_caches = [torch.randint(1, 250, (8, page_bytes), dtype=torch.uint8) for _ in range(world)]
    pt = torch.tensor([[3, -1, 5, 1, -1, 0]], dtype=torch.int32)

    seen_calls: list[tuple[int, int]] = []

    class _DynHoleRt:
        DYNAMIC_DCP_KV_RECONSTRUCT = True

        def reconstruct(
            self,
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            del cache, local_page_bytes, group_bytes, planar_index
            s0 = max(0, min(max_superpages, int(start_sp.item())))
            e0 = max(0, min(max_superpages, int(end_sp.item())))
            seen_calls.append((s0, e0))
            if e0 > s0:
                ref = dcp_reconstruct_reference(
                    rank_caches,
                    page_table,
                    ratio=ratio,
                    record_bytes=NVFP4_LATENT_RECORD_BYTES,
                    max_superpages=max_superpages,
                    active_superpages=e0,
                )
                dst.view(max_superpages, -1)[s0:e0].copy_(ref.view(max_superpages, -1)[s0:e0])
            return dst

    recon = PreparedDCPKVReconstruct(
        max_superpages=max_sp,
        ratio=ratio,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=world,
        runtime=_DynHoleRt(),
        session=None,
        coordinator=None,
        name="hole_dyn",
        device=torch.device("cpu"),
        half_tokens=2 * page_tokens,
    )
    dst = torch.full(recon.dst_shape, 0xAB, dtype=torch.uint8)
    pos_a = torch.arange(0, 3 * page_tokens + 10, dtype=torch.int32)
    recon.reconstruct_full(rank_caches[0], pt, pos_a, dst)
    assert seen_calls[-1] == (0, 4)
    # Superpage 1 has phys=-1 and must be all zeros in reconstructed dst.
    assert torch.all(dst.view(max_sp, -1)[1] == 0)

    snap = dst.clone()
    calls_before_empty = len(seen_calls)
    recon.reconstruct_full(rank_caches[0], pt, torch.empty((0,), dtype=torch.int32), dst)
    recon.reconstruct_half_b(rank_caches[0], pt, torch.empty((0,), dtype=torch.int32), dst)
    assert len(seen_calls) == calls_before_empty
    assert torch.equal(dst, snap)

    pos_b = torch.arange(3 * page_tokens + 10, 5 * page_tokens + 40, dtype=torch.int32)
    recon.reconstruct_half_b(rank_caches[0], pt, pos_b, dst)
    assert seen_calls[-1] == (3, 6)
    assert torch.all(dst.view(max_sp, -1)[4] == 0)

    with pytest.raises(ValueError, match="cache must be contiguous"):
        recon.reconstruct_full(
            torch.zeros((8, page_bytes + 4), dtype=torch.uint8),
            pt,
            torch.tensor([0], dtype=torch.int32),
            torch.zeros(recon.dst_shape, dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="dst must be contiguous"):
        recon.reconstruct_full(
            rank_caches[0],
            pt,
            torch.tensor([0], dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="record_bytes must be positive"):
        PreparedDCPKVReconstruct(
            max_superpages=2,
            ratio=2,
            record_bytes=0,
            world_size=2,
            runtime=SimpleNamespace(DYNAMIC_DCP_KV_RECONSTRUCT=True, reconstruct=lambda *a, **kw: None),
            session=None,
            coordinator=None,
            name="zero_rec_bytes",
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="16B-aligned"):
        PreparedDCPKVReconstruct(
            max_superpages=2,
            ratio=2,
            record_bytes=5,
            world_size=2,
            runtime=SimpleNamespace(DYNAMIC_DCP_KV_RECONSTRUCT=True, reconstruct=lambda *a, **kw: None),
            session=None,
            coordinator=None,
            name="bad_dyn",
            device=torch.device("cpu"),
        )


def test_dcp_reconstruct_runtime_guards_and_retired_prepare_kernel_fallback(monkeypatch):
    """Verify PreparedDCPKVReconstruct fails fast on non-dynamic/invalid runtimes and
    requires PreparationSession + process group for real CUDA PCIeDCPKVReconstruct without
    legacy prepare_kernel() finalizers."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        INDEX_RECORD_BYTES,
        PreparedDCPKVReconstruct,
    )

    assert not hasattr(dcp_mod, "_register_runtime_finalizer_once")
    assert not hasattr(dcp_mod, "_SESSION_PREPARED_VARIANTS")

    with pytest.raises(ValueError, match="non-None transport runtime"):
        PreparedDCPKVReconstruct(
            max_superpages=2, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
            runtime=None, session=None, coordinator=None, name="bad.none", device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="DYNAMIC_DCP_KV_RECONSTRUCT=True"):
        PreparedDCPKVReconstruct(
            max_superpages=2, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
            runtime=SimpleNamespace(DYNAMIC_DCP_KV_RECONSTRUCT=False, all_gather_to_dst=lambda *a, **kw: None),
            session=None, coordinator=None, name="bad.non_dyn", device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match=r"callable reconstruct\(\)"):
        PreparedDCPKVReconstruct(
            max_superpages=2, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
            runtime=SimpleNamespace(DYNAMIC_DCP_KV_RECONSTRUCT=True),
            session=None, coordinator=None, name="bad.dyn", device=torch.device("cpu"),
        )

    class _CudaReconStub:
        DYNAMIC_DCP_KV_RECONSTRUCT = True

        def __init__(self, *, with_group: bool = True):
            if with_group:
                self.group = object()

        def reconstruct(self, *args, **kwargs):
            del args, kwargs

    monkeypatch.setattr(dcp_mod, "_dcp_kv_reconstruct", lambda rt: isinstance(rt, _CudaReconStub))
    with pytest.raises(ValueError, match="requires a PreparationSession"):
        PreparedDCPKVReconstruct(
            max_superpages=4, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
            runtime=_CudaReconStub(with_group=True), session=None, coordinator=None,
            name="cuda_no_session", device="cuda",
        )
    with pytest.raises(ValueError, match="established process group"):
        PreparedDCPKVReconstruct(
            max_superpages=4, ratio=1, record_bytes=INDEX_RECORD_BYTES, world_size=3,
            runtime=_CudaReconStub(with_group=False), session=object(), coordinator=None,
            name="cuda_no_group", device="cuda",
        )


def test_dcp_topk_context_and_recon_fake_tracing(monkeypatch):
    """FlashInfer-independent checks: flare::dcp_kv_reconstruct_dynamic FakeTensor tracing
    (including with _Unavailable compile-worker placeholder), DCPContext.close_resources
    deduplication, shared refcounted enter_runtime_capture nesting & fail-closed capture-depth
    checks, and PreparedDCPTopK validation."""
    from contextlib import contextmanager

    from ignition.preparation.forward_metadata import _Unavailable
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    dyn_rt = SimpleNamespace(DYNAMIC_DCP_KV_RECONSTRUCT=True, reconstruct=lambda *a, **kw: None)
    recon = dcp_mod.PreparedDCPKVReconstruct(
        max_superpages=2,
        ratio=2,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=3,
        runtime=dyn_rt,
        session=None,
        coordinator=None,
        name="fake_dyn_trace",
        device=torch.device("cpu"),
        half_tokens=LOCAL_PAGE_TOKENS * 3,
    )
    # Simulate compile-worker pickling replacing unpicklable IPC runtime with _Unavailable.
    recon._dynamic_op.runtime = _Unavailable("b12x.comm.pcie.pcie_dcp_kv_reconstruct.PCIeDCPKVReconstruct")
    with FakeTensorMode():
        fl = torch.empty((2, 64 * 288), dtype=torch.uint8)
        fpt = torch.empty((1, 2), dtype=torch.int32)
        fpos = torch.empty((8,), dtype=torch.int32)
        fdst = torch.empty(recon.dst_shape, dtype=torch.uint8)
        out_full = recon.reconstruct_full(fl, fpt, fpos, fdst)
        out_hb = recon.reconstruct_half_b(fl, fpt, fpos, fdst)
        assert tuple(out_full.shape) == recon.dst_shape
        assert tuple(out_hb.shape) == recon.dst_shape

    o_kv, o_512, o_2048, o_red, o_iq, o_ag, o_rec = (object() for _ in range(7))
    ctx = dcp_mod.DCPContext(
        shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=o_kv,
        topk_512=o_512,
        topk_2048=o_2048,
        reduction_runtime=o_red,
        coordinator=None,
        iq_gather_runtime=o_iq,
        topk_allgather=o_ag,
        owned_extra_runtimes=(o_ag, o_rec, o_iq),
        recon_runtime=o_rec,
    )
    assert not hasattr(ctx, "local_flat_slots")
    closed = ctx.close_resources()
    # Borrowed reduction_runtime must NOT be closed by DCPContext.close_resources()!
    assert len(closed) == 6
    assert set(closed) == {o_kv, o_512, o_2048, o_iq, o_ag, o_rec}
    assert o_red not in closed

    # DCPContext.reset_slots() uses public reset_slots() when exposed, else guarded attribute reset.
    public_resets: list[bool] = []
    ctx_pub = dcp_mod.DCPContext(
        shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=SimpleNamespace(reset_slots=lambda: public_resets.append(True)),
        topk_512=o_512, topk_2048=o_2048, reduction_runtime=o_red, coordinator=None,
    )
    ctx_pub.reset_slots()
    assert public_resets == [True]
    rt_priv = SimpleNamespace(_next_slot=1, _last_slot=1)
    ctx_priv = dcp_mod.DCPContext(
        shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=rt_priv, topk_512=o_512, topk_2048=o_2048, reduction_runtime=o_red, coordinator=None,
    )
    ctx_priv.reset_slots()
    assert rt_priv._next_slot == 0 and rt_priv._last_slot is None

    # Shared refcounted capture-context tracking across row_ownership.py and dcp.py:
    # skips runtimes lacking .capture, forwards stream= only when accepted, preserves outer
    # capture membership across nested enter_runtime_capture exits, and fails closed when a real
    # PCIeDCPKVReconstruct / SmP2PAllGather lacks _capture_context_depth.
    assert dcp_mod.enter_runtime_capture is ro_mod.enter_runtime_capture
    assert dcp_mod._runtime_in_capture_context is ro_mod._runtime_in_capture_context
    cap_events: list[tuple[str, object]] = []

    class _NoStreamCap:
        @contextmanager
        def capture(self):
            cap_events.append(("nostream", None))
            yield self

    class _StreamCap:
        @contextmanager
        def capture(self, stream=None):
            cap_events.append(("stream", stream))
            yield self

    s_cap = _StreamCap()
    assert dcp_mod._runtime_in_capture_context(s_cap) is False
    with dcp_mod.enter_runtime_capture(object(), stream="s0"):
        pass
    with dcp_mod.enter_runtime_capture(_NoStreamCap(), stream="s1"):
        pass
    with dcp_mod.enter_runtime_capture(s_cap, stream="outer"):
        assert dcp_mod._runtime_in_capture_context(s_cap) is True
        with dcp_mod.enter_runtime_capture(s_cap, stream="inner"):
            assert dcp_mod._runtime_in_capture_context(s_cap) is True
            assert ro_mod._ACTIVE_CAPTURE_DEPTH[id(s_cap)] == 2
        # Exiting inner capture MUST NOT clear outer capture membership.
        assert dcp_mod._runtime_in_capture_context(s_cap) is True
        assert ro_mod._ACTIVE_CAPTURE_DEPTH[id(s_cap)] == 1
    assert dcp_mod._runtime_in_capture_context(s_cap) is False
    assert id(s_cap) not in ro_mod._ACTIVE_CAPTURE_DEPTH
    assert cap_events == [("nostream", None), ("stream", "outer"), ("stream", "inner")]

    class _FakeReconMissingDepth:
        @contextmanager
        def capture(self, stream=None):
            del stream
            yield self

    monkeypatch.setattr(ro_mod, "_dcp_kv_reconstruct_cls", lambda: _FakeReconMissingDepth)
    bad_recon = _FakeReconMissingDepth()
    with pytest.raises(RuntimeError, match="_capture_context_depth"):
        dcp_mod._runtime_in_capture_context(bad_recon)
    with dcp_mod.enter_runtime_capture(bad_recon, stream="s3"):
        assert dcp_mod._runtime_in_capture_context(bad_recon) is True

    # PreparedDCPTopK rejects non-positive group_records, disabled shards, mismatched owner_runtime
    # world_size/rank, and mismatched explicit out tensor.
    with pytest.raises(ValueError, match="positive group_records"):
        dcp_mod.PreparedDCPTopK(
            rows=4,
            topk=16,
            group_records=0,
            shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
            owner_runtime=SimpleNamespace(world_size=3, rank=0, max_rows=4),
            reduction_runtime=object(),
            session=None,
            coordinator=None,
            name="bad_group_rec",
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="enabled DCPShards"):
        dcp_mod.PreparedDCPTopK(
            rows=4,
            topk=16,
            group_records=8,
            shards=dcp_mod.DCPShards.on(0, 1, torch.device("cpu")),
            owner_runtime=SimpleNamespace(world_size=1, rank=0, max_rows=4),
            reduction_runtime=object(),
            session=None,
            coordinator=None,
            name="bad_shards_world1",
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match=r"owner_runtime\.world_size"):
        dcp_mod.PreparedDCPTopK(
            rows=4,
            topk=16,
            group_records=8,
            shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
            owner_runtime=SimpleNamespace(world_size=2, rank=0, max_rows=4),
            reduction_runtime=object(),
            session=None,
            coordinator=None,
            name="bad_owner_world",
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match=r"owner_runtime\.rank"):
        dcp_mod.PreparedDCPTopK(
            rows=4,
            topk=16,
            group_records=8,
            shards=dcp_mod.DCPShards.on(0, 3, torch.device("cpu")),
            owner_runtime=SimpleNamespace(world_size=3, rank=1, max_rows=4),
            reduction_runtime=object(),
            session=None,
            coordinator=None,
            name="bad_owner_rank",
            device=torch.device("cpu"),
        )

    seen_tile_deps: list[tuple] = []

    def _spy_owner(ids, sc, act, *, out=None, dependencies=()):
        del sc, act
        seen_tile_deps.append(tuple(dependencies))
        res = torch.zeros_like(ids) if out is None else out
        return res

    topk_op = object.__new__(dcp_mod.PreparedDCPTopK)
    topk_op.owner = _spy_owner
    topk_op.rows = 4
    topk_op.topk = 16
    topk_op.tile_rows = 2
    with pytest.raises(ValueError, match="PreparedDCPTopK out must be contiguous int32"):
        topk_op(
            torch.zeros((4, 16), dtype=torch.int32),
            torch.zeros((4, 16), dtype=torch.float32),
            torch.ones((4,), dtype=torch.bool),
            out=torch.zeros((2, 16), dtype=torch.int32),
        )
    # rows == 0 returns an empty tensor cleanly without indexing parts[0].
    empty_out = topk_op(
        torch.zeros((0, 16), dtype=torch.int32),
        torch.zeros((0, 16), dtype=torch.float32),
        torch.ones((0,), dtype=torch.bool),
    )
    assert tuple(empty_out.shape) == (0, 16) and empty_out.dtype == torch.int32
    # Multi-tile calls preserve caller dependencies explicitly across tile >= 1 alongside prev_dep.
    caller_dep = torch.zeros((1,), dtype=torch.int32)
    tiled_res = topk_op(
        torch.zeros((4, 16), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.float32),
        torch.ones((4,), dtype=torch.bool),
        dependencies=(caller_dep,),
    )
    assert tuple(tiled_res.shape) == (4, 16)
    assert len(seen_tile_deps) == 2
    assert seen_tile_deps[0] == (caller_dep,)
    assert len(seen_tile_deps[1]) == 2 and seen_tile_deps[1][0] is caller_dep


def test_prepared_dcp_topk_input_validation():
    """PreparedDCPTopK.__call__ validates local_indices, local_scores, active, and out
    before rows == 0 early-return and before multi-tile slicing."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    owner_calls = 0

    def _spy_owner(ids, sc, act, *, out=None, dependencies=()):
        nonlocal owner_calls
        del sc, act, dependencies
        owner_calls += 1
        return torch.zeros_like(ids) if out is None else out

    topk_op = object.__new__(dcp_mod.PreparedDCPTopK)
    topk_op.owner = _spy_owner
    topk_op.rows = 4
    topk_op.topk = 16
    topk_op.tile_rows = 2

    good_ids = torch.zeros((4, 16), dtype=torch.int32)
    good_scores = torch.zeros((4, 16), dtype=torch.float32)
    good_active = torch.ones((4,), dtype=torch.bool)

    # 1. local_indices: wrong type / ndim / shape[1] / dtype
    for bad_ids in (
        None,
        torch.tensor(0, dtype=torch.int32),
        torch.zeros((16,), dtype=torch.int32),
        torch.zeros((2, 2, 16), dtype=torch.int32),
        torch.zeros((4, 8), dtype=torch.int32),
        torch.zeros((4, 17), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.int64),
        torch.zeros((4, 16), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK local_indices"):
            topk_op(bad_ids, good_scores, good_active)

    # 2. local_scores: wrong type / shape (ndim, underlong, overlong, width) / dtype / device
    for bad_scores in (
        None,
        torch.zeros((4,), dtype=torch.float32),
        torch.zeros((4, 16, 1), dtype=torch.float32),
        torch.zeros((2, 16), dtype=torch.float32),
        torch.zeros((6, 16), dtype=torch.float32),
        torch.zeros((4, 8), dtype=torch.float32),
        torch.zeros((4, 16), dtype=torch.bfloat16),
        torch.zeros((4, 16), dtype=torch.float64),
        torch.zeros((4, 16), dtype=torch.int32),
        torch.empty((4, 16), dtype=torch.float32, device="meta"),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK local_scores"):
            topk_op(good_ids, bad_scores, good_active)

    # 3. active: wrong type / shape (0D, 2D, underlong, overlong active.shape[0] > rows) / dtype / device
    for bad_active in (
        None,
        torch.tensor(True, dtype=torch.bool),
        torch.ones((4, 1), dtype=torch.bool),
        torch.ones((2,), dtype=torch.bool),
        torch.ones((6,), dtype=torch.bool),
        torch.ones((4,), dtype=torch.int32),
        torch.ones((4,), dtype=torch.uint8),
        torch.empty((4,), dtype=torch.bool, device="meta"),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK active"):
            topk_op(good_ids, good_scores, bad_active)

    # 4. out (rows > 0): wrong type / shape / dtype / device / non-contiguous
    nc_bad_out = torch.zeros((16, 4), dtype=torch.int32).t()
    assert not nc_bad_out.is_contiguous()
    for bad_out in (
        [],
        torch.zeros((2, 16), dtype=torch.int32),
        torch.zeros((4, 8), dtype=torch.int32),
        torch.zeros((4, 16), dtype=torch.int64),
        torch.zeros((4, 16), dtype=torch.float32),
        torch.empty((4, 16), dtype=torch.int32, device="meta"),
        nc_bad_out,
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK out"):
            topk_op(good_ids, good_scores, good_active, out=bad_out)

    # 5. rows == 0 MUST still validate malformed inputs before returning early.
    empty_ids = torch.zeros((0, 16), dtype=torch.int32)
    empty_scores = torch.zeros((0, 16), dtype=torch.float32)
    empty_active = torch.zeros((0,), dtype=torch.bool)

    for bad_empty_ids in (
        torch.zeros((0,), dtype=torch.int32),
        torch.zeros((0, 8), dtype=torch.int32),
        torch.zeros((0, 16), dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK local_indices"):
            topk_op(bad_empty_ids, empty_scores, empty_active)

    for bad_empty_scores in (
        torch.zeros((1, 16), dtype=torch.float32),
        torch.zeros((0, 8), dtype=torch.float32),
        torch.zeros((0, 16), dtype=torch.float16),
        torch.empty((0, 16), dtype=torch.float32, device="meta"),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK local_scores"):
            topk_op(empty_ids, bad_empty_scores, empty_active)

    for bad_empty_active in (
        torch.ones((1,), dtype=torch.bool),
        torch.zeros((0, 1), dtype=torch.bool),
        torch.zeros((0,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.bool, device="meta"),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK active"):
            topk_op(empty_ids, empty_scores, bad_empty_active)

    for bad_empty_out in (
        [],
        torch.zeros((1, 16), dtype=torch.int32),
        torch.zeros((0, 16), dtype=torch.int64),
        torch.empty((0, 16), dtype=torch.int32, device="meta"),
    ):
        with pytest.raises(ValueError, match="PreparedDCPTopK out"):
            topk_op(empty_ids, empty_scores, empty_active, out=bad_empty_out)

    # None of the invalid calls should have invoked self.owner.
    assert owner_calls == 0

    # Valid rows == 0 returns cleanly without invoking self.owner.
    explicit_empty_out = torch.empty((0, 16), dtype=torch.int32)
    assert topk_op(empty_ids, empty_scores, empty_active, out=explicit_empty_out) is explicit_empty_out
    assert owner_calls == 0

    # Valid non-contiguous inputs are normalized and accepted.
    nc_ids = torch.zeros((16, 4), dtype=torch.int32).t()
    nc_scores = torch.zeros((16, 4), dtype=torch.float32).t()
    nc_active = torch.ones((8,), dtype=torch.bool)[::2]
    assert not nc_ids.is_contiguous() and not nc_scores.is_contiguous() and not nc_active.is_contiguous()
    res = topk_op(nc_ids, nc_scores, nc_active)
    assert tuple(res.shape) == (4, 16) and res.dtype == torch.int32
    assert owner_calls == 2


def test_prepared_dcp_kv_gather_finalizer_device_and_fake_tracing(monkeypatch):
    """Verify PreparedDCPKVGather fail-closed import error, CUDA PreparationSession/group
    requirement (with no legacy prepare_kernel finalizer), _KVGatherCaptureAdapter stream
    forwarding, caller tensor validation, and FakeTensor tracing with _Unavailable runtime."""
    from contextlib import contextmanager

    from ignition.preparation.forward_metadata import _Unavailable
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    seen_streams = []
    prep_calls = []

    class _FakeGatherRT:
        max_rows = 16
        topk = 64
        record_bytes = 288
        device = torch.device("cpu")

        def __init__(self, *, fake_cuda_device=False):
            self._next_slot = 1
            self._last_slot = 1
            self.seen_latent: list[tuple[tuple[int, ...], int]] = []
            if fake_cuda_device:
                self.device = torch.device("cuda")

        @contextmanager
        def capture(self, *, stream=None):
            seen_streams.append(stream)
            yield self

        def prepare_kernel(self, *, has_request_ids=False, write_scratch_indices=True):
            prep_calls.append((has_request_ids, write_scratch_indices))

        def scratch_view(self, rows, *, slot):
            del slot
            return torch.empty((rows, self.topk, self.record_bytes), dtype=torch.uint8)

        def gather(self, global_indices, latent_cache, page_table, **kwargs):
            del global_indices, page_table
            self.seen_latent.append((tuple(latent_cache.shape), latent_cache.data_ptr()))
            return self._last_view, kwargs["scratch_indices"]

    # 0. Missing b12x.comm.pcie.pcie_dcp_kv_gather fails closed with RuntimeError (never TypeError).
    def _missing_b12x():
        raise RuntimeError("DeepSeek V4.1 DCP KV gather requires b12x.comm.pcie.pcie_dcp_kv_gather")

    monkeypatch.setattr(dcp_mod, "_require_b12x_kv_gather", _missing_b12x)
    with pytest.raises(RuntimeError, match="pcie_dcp_kv_gather"):
        dcp_mod.PreparedDCPKVGather(runtime=_FakeGatherRT(), rows=4, ratio=2, slot=0, session=None)

    # Stub as_compressed_mla_kv_view so the rest of this test always runs on stock flashinfer@main CI.
    fake_b12x = SimpleNamespace(
        as_compressed_mla_kv_view=lambda sv, *, indexed_page_size=64: sv.reshape(
            -1, indexed_page_size * int(sv.shape[-1])
        )
    )
    monkeypatch.setattr(dcp_mod, "_require_b12x_kv_gather", lambda: fake_b12x)

    # 1. _KVGatherCaptureAdapter forwards stream= and resets slot state.
    rt = _FakeGatherRT()
    adapter = dcp_mod._KVGatherCaptureAdapter(rt)
    with adapter.capture(stream="s_cap"):
        assert rt._next_slot == 0 and rt._last_slot is None
    assert seen_streams == ["s_cap"]

    # 2. CUDA PreparedDCPKVGather fails closed without PreparationSession/group and has no _prepare_kernels fallback.
    assert not hasattr(dcp_mod.PreparedDCPKVGather, "_prepare_kernels")
    cuda_rt = _FakeGatherRT(fake_cuda_device=True)
    with monkeypatch.context() as mp:
        mp.setattr(dcp_mod, "_dcp_kv_gather", lambda rt_obj: rt_obj is cuda_rt)
        with pytest.raises(ValueError, match="requires a PreparationSession"):
            dcp_mod.PreparedDCPKVGather(runtime=cuda_rt, rows=4, ratio=2, slot=0, session=None)
        with pytest.raises(ValueError, match="established process group"):
            dcp_mod.PreparedDCPKVGather(runtime=cuda_rt, rows=4, ratio=2, slot=0, session=object())
    assert prep_calls == []

    # 3. Full caller tensor validation (global_indices, latent_cache, page_table, request_ids, scratch_indices).
    op = dcp_mod.PreparedDCPKVGather(runtime=rt, rows=4, ratio=2, slot=0, session=None)
    assert op.record_bytes == 288
    g_idx = torch.zeros((4, 64), dtype=torch.int32)
    lat = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    pt = torch.zeros((4, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="global_indices must be int32"):
        op(torch.zeros((2, 64), dtype=torch.int32), lat, pt)
    with pytest.raises(ValueError, match="global_indices must be int32"):
        op(torch.zeros((4, 64), dtype=torch.int64), lat, pt)
    with pytest.raises(ValueError, match="latent_cache must be contiguous uint8"):
        op(g_idx, torch.zeros((2, 64 * 288 + 4), dtype=torch.uint8), pt)
    with pytest.raises(ValueError, match="page_table must be contiguous int32"):
        op(g_idx, lat, torch.zeros((4,), dtype=torch.int32))
    with pytest.raises(ValueError, match="request_ids must be int32/int64"):
        op(g_idx, lat, pt, request_ids=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="scratch_indices must be contiguous int32"):
        op(g_idx, lat, pt, scratch_indices=torch.zeros((2, 64), dtype=torch.int32))
    with pytest.raises(ValueError, match="scratch_indices must be contiguous int32"):
        op(g_idx, lat, pt, scratch_indices=torch.empty((4, 64), dtype=torch.int32, device="meta"))

    # 3b. 3-D latent_cache [num_pages, local_page_records, rec_bytes] is normalized to a zero-copy
    #     2-D [num_pages, exp_page_bytes] view before forwarding to flare::dcp_kv_gather / gather().
    rt._last_view = op.scratch_view
    lat_3d = torch.zeros((2, 64, 288), dtype=torch.uint8)
    kv_3d_eager, scr_3d_eager = op(g_idx, lat_3d, pt)
    assert kv_3d_eager is op.mla_kv_view
    assert tuple(scr_3d_eager.shape) == (4, 64)
    assert rt.seen_latent == [((2, 64 * 288), lat_3d.data_ptr())]

    # 4. FakeTensorMode tracing of op(...) with compile-worker _Unavailable runtime placeholder
    #    (both 2D and 3D latent_cache views) never dereferences self.runtime.record_bytes.
    op.runtime = _Unavailable("b12x.comm.pcie.pcie_dcp_kv_gather.PCIeDCPKVGather")
    with FakeTensorMode(allow_non_fake_inputs=True):
        fg = torch.empty((4, 64), dtype=torch.int32)
        fl2d = torch.empty((2, 64 * 288), dtype=torch.uint8)
        fl3d = torch.empty((2, 64, 288), dtype=torch.uint8)
        fpt = torch.empty((4, 2), dtype=torch.int32)
        fscr = torch.empty((4, 64), dtype=torch.int32)
        kv_2d, scr_2d = op(fg, fl2d, fpt, scratch_indices=fscr)
        kv_3d, scr_3d = op(fg, fl3d, fpt, scratch_indices=fscr)
        assert kv_2d.shape == op.mla_kv_view.shape
        assert kv_3d.shape == op.mla_kv_view.shape
        assert scr_2d is fscr and scr_3d is fscr


def test_owned_row_allgather_runtime_contract_guards_without_prepare_kernel(monkeypatch):
    """Verify PreparedOwnedRowAllGather fails closed at declaration time on missing
    _capture_context_depth and routes real SmP2PAllGather through b12x owner preparation
    without invoking prepare_kernel()."""
    from b12x.comm import pcie
    from b12x.preparation import CollectiveRequirement
    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import (
        PreparedOwnedRowAllGather,
        _owned_row_allgather_runtime_error,
    )

    class _FakeSmP2P:
        def __init__(self, *, device=None, with_capture_depth=True):
            self.rank = 0
            self.world_size = 2
            self.shard_capacity = 4096 * 4
            self.group = object()
            if device is not None:
                self.device = device
            if with_capture_depth:
                self._capture_context_depth = 0
            self.prepare_calls = 0

        def all_gather_to_dst(self, source, *, plan=None, out=None):
            del source, plan
            return out

        def prepare_kernel(self):
            self.prepare_calls += 1

    class _FakeRecon:
        def __init__(self, *, with_capture_depth=False):
            self.rank = 0
            self.world_size = 2
            self.shard_capacity = 4096 * 4
            if with_capture_depth:
                self._capture_context_depth = 0

        def all_gather_to_dst(self, source, *, plan=None, out=None):
            del source, plan
            return out

    monkeypatch.setattr(ro_mod, "_sm_p2p_allgather_cls", lambda: _FakeSmP2P)
    monkeypatch.setattr(ro_mod, "_dcp_kv_reconstruct_cls", lambda: _FakeRecon)

    # 1. Missing _capture_context_depth fails closed at declaration time for SmP2PAllGather and PCIeDCPKVReconstruct.
    cpu_src = torch.zeros((4, 64), dtype=torch.int32)
    cpu_dst = torch.zeros((8, 64), dtype=torch.int32)
    missing_sm = _FakeSmP2P(device=torch.device("cpu"), with_capture_depth=False)
    err_sm, _ = _owned_row_allgather_runtime_error(missing_sm, shard_bytes=4 * 64 * 4)
    assert err_sm is not None and "_capture_context_depth" in err_sm
    assert PreparedOwnedRowAllGather.fits(cpu_src, missing_sm, output=cpu_dst) is False
    with pytest.raises(ValueError, match="_capture_context_depth"):
        PreparedOwnedRowAllGather(
            cpu_src,
            cpu_dst,
            runtime=missing_sm,
            session=None,
            coordinator=None,
            name="missing_depth_sm",
            buffers=SimpleNamespace(zeros=lambda s, d: torch.zeros(s, dtype=d)),
        )

    missing_rec = _FakeRecon(with_capture_depth=False)
    err_rec, _ = _owned_row_allgather_runtime_error(missing_rec, shard_bytes=4 * 64 * 4)
    assert err_rec is not None and "_capture_context_depth" in err_rec

    # 2. Real SmP2PAllGather declares through pcie.owner_plan without registering finalizers or calling prepare_kernel().
    monkeypatch.setattr(ro_mod, "_sm_p2p_all_gather", lambda rt: isinstance(rt, _FakeSmP2P))
    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda _g: [0, 1])
    owner_plan_calls: list[tuple[object, str]] = []
    declared: list[object] = []
    registered: list[object] = []

    class _StubPlan:
        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        pcie,
        "owner_query_from_runtime",
        lambda rt, *, surface=None, call=(): owner_plan_calls.append((rt, surface)) or SimpleNamespace(surface=surface),
    )
    monkeypatch.setattr(pcie, "owner_plan", lambda _q, *, runtime: _StubPlan())
    monkeypatch.setattr(ro_mod, "declare", lambda _sess, reqs, **_kw: declared.extend(reqs))
    monkeypatch.setattr(ro_mod, "register_finalizer", lambda sess, cb, **_kw: registered.append((sess, cb)))

    sm_rt = _FakeSmP2P(device=torch.device("cpu"), with_capture_depth=True)
    ag = PreparedOwnedRowAllGather(
        cpu_src,
        cpu_dst,
        runtime=sm_rt,
        session=object(),
        coordinator=None,
        name="native_owner_ag",
        buffers=SimpleNamespace(zeros=lambda s, d: torch.zeros(s, dtype=d)),
    )
    assert ag._uses_owner_plan is True
    assert owner_plan_calls == [(sm_rt, "SmP2PAllGather.all_gather_to_dst")]
    assert len(declared) == 1
    assert declared[0].collective == CollectiveRequirement(key="native_owner_ag", ranks=(0, 1))
    assert registered == []
    assert sm_rt.prepare_calls == 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1 for dynamic recon capture test",
)
@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("ratio", [1, 2])
def test_dcp_dynamic_reconstruct_cuda_graph_capture_and_stream_forward(world: int, ratio: int):
    """CUDA regression: dynamic SM-P2P reconstruct graph-capture enters capture(stream=...) once
    outside an outer capture context, skips re-entry inside enter_runtime_capture, and replays cleanly."""
    from contextlib import contextmanager

    from hyperflare_recipes.recipes.deepseek41.dcp import (
        PreparedDCPKVReconstruct,
        enter_runtime_capture,
    )

    dev = torch.device("cuda")
    page_tokens = LOCAL_PAGE_TOKENS * world
    local_recs = local_page_records_for_ratio(ratio)
    local_page_bytes = local_recs * NVFP4_LATENT_RECORD_BYTES
    max_superpages = 4
    cache = torch.randint(0, 256, (6, local_page_bytes), dtype=torch.uint8, device=dev)
    dcp_pt = torch.tensor([[2, 0, 4, 1]], dtype=torch.int32, device=dev)
    pos_full = torch.arange(0, 3 * page_tokens, dtype=torch.int32, device=dev)

    capture_streams: list[object] = []

    class _CudaDynCapRt:
        DYNAMIC_DCP_KV_RECONSTRUCT = True

        @contextmanager
        def capture(self, *, stream=None):
            capture_streams.append(stream)
            yield self

        def reconstruct(
            self,
            cache_in,
            page_table_in,
            dst_out,
            start_sp,
            end_sp,
            *,
            max_superpages,
            local_page_bytes,
            group_bytes,
            planar_index=False,
        ):
            del cache_in, page_table_in, start_sp, end_sp, max_superpages, local_page_bytes, group_bytes, planar_index
            dst_out.fill_(0x3C)
            return dst_out

    rt = _CudaDynCapRt()
    recon = PreparedDCPKVReconstruct(
        max_superpages=max_superpages,
        ratio=ratio,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=world,
        runtime=rt,
        session=None,
        coordinator=None,
        name=f"cuda_dyn_cap_w{world}_r{ratio}",
        device=dev,
    )
    dst_auto = torch.zeros(recon.dst_shape, dtype=torch.uint8, device=dev)
    stream = torch.cuda.Stream(device=dev)
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=stream):
        recon.reconstruct_full(cache, dcp_pt, pos_full, dst_auto)
    assert len(capture_streams) == 1 and capture_streams[0] == stream
    g1.replay()
    torch.cuda.synchronize()
    assert torch.all(dst_auto == 0x3C)

    # When already inside enter_runtime_capture(rt, stream=stream), do NOT re-enter capture().
    capture_streams.clear()
    dst_outer = torch.zeros(recon.dst_shape, dtype=torch.uint8, device=dev)
    g2 = torch.cuda.CUDAGraph()
    with enter_runtime_capture(rt, stream=stream), torch.cuda.graph(g2, stream=stream):
        recon.reconstruct_full(cache, dcp_pt, pos_full, dst_outer)
    assert len(capture_streams) == 1 and capture_streams[0] == stream
    g2.replay()
    torch.cuda.synchronize()
    assert torch.all(dst_outer == 0x3C)


@pytest.mark.parametrize("world", (2, 3, 4))
@pytest.mark.parametrize("divisible", (True, False))
def test_prepared_dcp_topk_raw_int32_allgather_end_to_end(
    monkeypatch, world: int, divisible: bool
):
    """PreparedDCPTopK + PreparedOwnerTopK(fused=True) with raw-int32 SmP2PAllGather
    skips external local_to_global, writes directly into out when rows % world == 0,
    and matches dcp_topk_merge_reference bit-for-bit across all ranks."""
    from hyperflare_recipes.components import owner_topk
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        PreparedDCPTopK,
        dcp_topk_merge_reference,
    )

    topk = 512
    group_records = 8
    rows = world * 4 if divisible else world * 4 - 1
    owner_rows = -(-rows // world)
    torch.manual_seed(9500 + world * 10 + int(divisible))

    per_rank_local_ids = []
    per_rank_local_scores = []
    for r in range(world):
        ids_r = torch.randint(-1, 2000 + r * 256, (rows, topk), dtype=torch.int32)
        sc_r = torch.randn((rows, topk), dtype=torch.float32)
        sc_r = torch.where(ids_r >= 0, sc_r, torch.full_like(sc_r, 99.0))
        per_rank_local_ids.append(ids_r)
        per_rank_local_scores.append(sc_r)
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False

    staged_ids_by_rank = []
    staged_scores_by_rank = []
    for owner in range(world):
        start = owner * owner_rows
        end = min(rows, start + owner_rows)
        s_ids = torch.full((owner_rows, world * topk), -1, dtype=torch.int32)
        s_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32)
        for p in range(world):
            if end > start:
                s_ids[: end - start, p * topk : (p + 1) * topk] = per_rank_local_ids[p][start:end]
                s_sc[: end - start, p * topk : (p + 1) * topk] = per_rank_local_scores[p][start:end]
        staged_ids_by_rank.append(s_ids.contiguous())
        staged_scores_by_rank.append(s_sc.contiguous())

    collected_shards: list[torch.Tensor | None] = [None] * world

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

    class _FakeSmP2PAllGather:
        SM_P2P_ALL_GATHER = True
        USES_DMA_COPY = False

        def __init__(self, rank: int):
            self.rank = rank
            self.world_size = world
            self.shard_capacity = owner_rows * topk * 4
            self.direct_dst_ptrs: list[int] = []

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src: torch.Tensor, *, plan=None, out: torch.Tensor):
            del plan
            assert src.dtype == torch.int32
            assert out.dtype == torch.int32
            assert tuple(src.shape) == (owner_rows, topk)
            assert tuple(out.shape) == (world, owner_rows, topk)
            collected_shards[self.rank] = src.clone()
            self.direct_dst_ptrs.append(out.data_ptr())
            if all(s is not None for s in collected_shards):
                for p, shard in enumerate(collected_shards):
                    out[p].copy_(shard)
            return out

    def _forbid_external_l2g(*_a, **_kw):
        raise AssertionError("PreparedDCPTopK must fuse L2G inside owner_topk_fused instead of calling external L2G")

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _FakeStage)
    monkeypatch.setattr(dcp_mod, "local_to_global_dcp_index_tensor", _forbid_external_l2g)

    fake_session = SimpleNamespace(prepare=lambda reqs, **kw: None)
    ag_runtimes = [_FakeSmP2PAllGather(r) for r in range(world)]
    dcp_ops = []
    for r in range(world):
        owner_rt = SimpleNamespace(world_size=world, rank=r, max_rows=rows)
        shards = DCPShards.on(r, world, torch.device("cpu"))
        op = PreparedDCPTopK(
            rows,
            topk,
            group_records=group_records,
            shards=shards,
            owner_runtime=owner_rt,
            reduction_runtime=None,
            allgather_runtime=ag_runtimes[r],
            session=fake_session,
            coordinator=None,
            name=f"dcp_ag_r{r}",
            device=torch.device("cpu"),
        )
        assert op.owner.use_fused is True
        assert op.owner.allgather is not None
        assert op.owner.broadcast is None
        assert op.owner._encode_bf16 is False
        assert op.owner.converts_l2g is True
        dcp_ops.append(op)

    for r in range(world):
        dcp_ops[r](per_rank_local_ids[r], per_rank_local_scores[r], active)
    outputs = []
    for r in range(world):
        dst = torch.full((rows, topk), -77, dtype=torch.int32)
        res = dcp_ops[r](per_rank_local_ids[r], per_rank_local_scores[r], active, out=dst)
        assert res is dst
        if divisible:
            assert ag_runtimes[r].direct_dst_ptrs[-1] == dst.data_ptr()
        outputs.append(res)

    expected_ref = dcp_topk_merge_reference(
        per_rank_local_ids,
        per_rank_local_scores,
        world_size=world,
        group_records=group_records,
        topk=topk,
    )
    expected_ref[rows - 1].fill_(-1)
    for r in range(world):
        assert torch.equal(outputs[r].sort(dim=1).values, expected_ref.sort(dim=1).values)


def test_prepared_dcp_topk_multi_tile_real_owner_topk_end_to_end(monkeypatch):
    """Exercise multi-tile PreparedDCPTopK (max_rows < rows) against real PreparedOwnerTopK(fused=True)."""
    from hyperflare_recipes.components import owner_topk
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        PreparedDCPTopK,
        dcp_topk_merge_reference,
    )

    world, topk, group_records = 3, 64, 8
    rows, tile_rows = 10, 4  # 4 + 4 + 2 (partial tail tile)
    owner_rows = -(-tile_rows // world)
    torch.manual_seed(9601)
    per_rank_ids = [torch.randint(-1, 500 + r * 64, (rows, topk), dtype=torch.int32) for r in range(world)]
    per_rank_scores = [
        torch.where(per_rank_ids[r] >= 0, torch.randn((rows, topk), dtype=torch.float32), torch.full((rows, topk), 99.0))
        for r in range(world)
    ]
    active = torch.ones((rows,), dtype=torch.bool)
    active[rows - 1] = False

    tile_inputs_by_call: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
    for start in range(0, rows, tile_rows):
        end = min(rows, start + tile_rows)
        n = end - start
        ids_tile = []
        sc_tile = []
        for r in range(world):
            if n < tile_rows:
                pad_i = torch.full((tile_rows, topk), -1, dtype=torch.int32)
                pad_s = torch.full((tile_rows, topk), -float("inf"), dtype=torch.float32)
                pad_i[:n].copy_(per_rank_ids[r][start:end])
                pad_s[:n].copy_(per_rank_scores[r][start:end])
                ids_tile.append(pad_i)
                sc_tile.append(pad_s)
            else:
                ids_tile.append(per_rank_ids[r][start:end])
                sc_tile.append(per_rank_scores[r][start:end])
        tile_inputs_by_call.append((ids_tile, sc_tile))

    stage_call_idx = [0] * world
    collected_by_tile: list[list[torch.Tensor | None]] = [[None] * world for _ in tile_inputs_by_call]
    ag_call_idx = [0] * world

    class _MultiTileFakeStage:
        def __init__(self, local_indices, local_scores, *, runtime, **_kw):
            self.local_indices = local_indices
            self.local_scores = local_scores
            self.counts = None
            self._rank = runtime.rank

        def functional(self, *, session):
            return self

        def __call__(self, *_a, **_kw):
            t_idx = stage_call_idx[self._rank] % len(tile_inputs_by_call)
            stage_call_idx[self._rank] += 1
            ids_t, sc_t = tile_inputs_by_call[t_idx]
            start = self._rank * owner_rows
            end = min(tile_rows, start + owner_rows)
            s_ids = torch.full((owner_rows, world * topk), -1, dtype=torch.int32)
            s_sc = torch.full((owner_rows, world * topk), -float("inf"), dtype=torch.float32)
            for p in range(world):
                if end > start:
                    s_ids[: end - start, p * topk : (p + 1) * topk] = ids_t[p][start:end]
                    s_sc[: end - start, p * topk : (p + 1) * topk] = sc_t[p][start:end]
            return s_ids.contiguous(), s_sc.contiguous()

    class _MultiTileFakeAG:
        SM_P2P_ALL_GATHER = True
        USES_DMA_COPY = False

        def __init__(self, rank: int):
            self.rank = rank
            self.world_size = world
            self.shard_capacity = owner_rows * topk * 4

        def prepare_kernel(self):
            pass

        def all_gather_to_dst(self, src: torch.Tensor, *, plan=None, out: torch.Tensor):
            del plan
            t_idx = ag_call_idx[self.rank] % len(tile_inputs_by_call)
            ag_call_idx[self.rank] += 1
            collected_by_tile[t_idx][self.rank] = src.clone()
            if all(s is not None for s in collected_by_tile[t_idx]):
                for p, shard in enumerate(collected_by_tile[t_idx]):
                    out[p].copy_(shard)
            return out

    monkeypatch.setattr(owner_topk, "PreparedCandidateOwnerStage", _MultiTileFakeStage)
    fake_session = SimpleNamespace(prepare=lambda reqs, **kw: None)
    dcp_ops = []
    for r in range(world):
        op = PreparedDCPTopK(
            rows,
            topk,
            group_records=group_records,
            shards=DCPShards.on(r, world, torch.device("cpu")),
            owner_runtime=SimpleNamespace(world_size=world, rank=r, max_rows=tile_rows),
            reduction_runtime=None,
            allgather_runtime=_MultiTileFakeAG(r),
            session=fake_session,
            coordinator=None,
            name=f"dcp_mt_r{r}",
            device=torch.device("cpu"),
        )
        assert op.tile_rows == tile_rows
        dcp_ops.append(op)

    # Pass 1 populates collected_by_tile across ranks; Pass 2 reads complete cross-rank results.
    for r in range(world):
        dcp_ops[r](per_rank_ids[r], per_rank_scores[r], active)
    outputs = [dcp_ops[r](per_rank_ids[r], per_rank_scores[r], active) for r in range(world)]
    expected_ref = dcp_topk_merge_reference(
        per_rank_ids,
        per_rank_scores,
        world_size=world,
        group_records=group_records,
        topk=topk,
    )
    expected_ref[rows - 1].fill_(-1)
    for r in range(world):
        assert tuple(outputs[r].shape) == (rows, topk)
        assert torch.equal(outputs[r].sort(dim=1).values, expected_ref.sort(dim=1).values)


# ---------------------------------------------------------------------------
# 4. Contract, CLI Parameters, Policy & Bootstrap Wiring
# ---------------------------------------------------------------------------


def test_contract_prepare_dcp3_vs_non_dcp():
    from ignition.preparation.execution import GraphSignature

    from hyperflare_recipes.recipes.deepseek41 import contract as ds41_contract
    from hyperflare_recipes.recipes.deepseek41 import pool as ds41_pool

    ratios = [0] * 40
    for layer in (2, 8, 14):
        ratios[layer] = 2
    ratios[20] = 1

    pages = {}
    buffers = {
        "state_pool": torch.zeros((4, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
    }
    for layer in (2, 8, 14):
        t_lat = torch.zeros((4, 64, 288), dtype=torch.uint8)
        t_idx = torch.zeros((4, 64, 68), dtype=torch.uint8)
        pages[f"layer{layer}.latent_page"] = t_lat
        pages[f"layer{layer}.index_page"] = t_idx
        buffers[f"cache.layer{layer}.latent_page"] = t_lat
        buffers[f"cache.layer{layer}.index_page"] = t_idx
    t_lat20 = torch.zeros((4, 128, 288), dtype=torch.uint8)
    t_idx20 = torch.zeros((4, 128, 68), dtype=torch.uint8)
    pages["layer20.latent_page"] = t_lat20
    pages["layer20.index_page"] = t_idx20
    buffers["cache.layer20.latent_page"] = t_lat20
    buffers["cache.layer20.index_page"] = t_idx20

    class _MockLayout:
        row_bytes = 64

        def region(self, name):
            assert name == "consumed_tokens"
            return SimpleNamespace(offset=0, nbytes=8)

        def iter_regions(self):
            return ()

    pool = SimpleNamespace(
        pages=pages,
        config=SimpleNamespace(text={"compress_ratios": ratios}),
        layout=_MockLayout(),
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("request_state_rows",)),
    }

    c_dcp = ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=384, draft_lag=0, dcp_degree=3)
    assert c_dcp["cache"]["page_tokens"] == 384
    by_buf = {r["storage"]["buffer"]: r["tokens_per_record"] for r in c_dcp["cache"]["regions"]}
    for layer in (2, 8, 14):
        assert by_buf[f"cache.layer{layer}.latent_page"] == 6
        assert by_buf[f"cache.layer{layer}.index_page"] == 6
    assert by_buf["cache.layer20.latent_page"] == 3
    assert by_buf["cache.layer20.index_page"] == 3

    c_std = ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0)
    assert c_std["cache"]["page_tokens"] == 128
    by_buf_std = {r["storage"]["buffer"]: r["tokens_per_record"] for r in c_std["cache"]["regions"]}
    for layer in (2, 8, 14):
        assert by_buf_std[f"cache.layer{layer}.latent_page"] == 2
    assert by_buf_std["cache.layer20.latent_page"] == 1

    with pytest.raises(ValueError, match="PAGE_TOKENS"):
        ds41_contract.prepare(sigs, buffers, pool, image_slots=0, page_tokens=128, draft_lag=0, dcp_degree=3)

    from hyperflare_recipes.recipes.deepseek41 import tp3_policy as ds41_policy

    assert ds41_pool.PAGE_TOKENS is ds41_policy.LOCAL_PAGE_TOKENS
    assert ds41_pool.PAGE_TOKENS == 128
    mock_cfg = SimpleNamespace(
        text={"compress_ratios": ratios},
        sources=tuple(
            SimpleNamespace(layer=layer, ratio=ratios[layer], records=(lambda n, r=ratios[layer]: n // r))
            for layer in (2, 8, 14, 20)
        ),
    )
    assert ds41_pool.page_bytes(mock_cfg) == 113920


def test_parameters_dcp_alignment_and_fail_closed():
    from ignition.parameters import ParameterContext, SpeculationParameters
    from ignition.planning import UsageError

    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    sm120_3 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(3))
    sm120_4 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(4))
    sm120_6 = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(6))
    ctx3 = ParameterContext(world_size=3, gpus=sm120_3)
    ctx4 = ParameterContext(world_size=4, gpus=sm120_4)
    ctx6 = ParameterContext(world_size=6, gpus=sm120_6)
    params = DeepSeek41Parameters(dcp=True)
    assert params.effective_dcp_degree(3) == 3
    assert params.effective_dcp_degree(4) == 4
    assert params.adjust_page_tokens(128, ctx3) == 384
    assert params.adjust_page_tokens(128, ctx4) == 512
    assert params.adjust_context(1048576, ctx3) == 1048320
    assert params.adjust_context(1048576, ctx4) == 1048576
    assert params.adjust_context(262144, ctx3) == 261888
    assert params.adjust_context(131072, ctx3) == 130944
    assert params.filter_world_sizes((1, 2, 3, 4, 6), ctx3) == (3, 4)

    # Context smaller than one DCP superpage fails closed instead of rounding down to 0.
    with pytest.raises(UsageError, match="at least one DCP superpage"):
        params.adjust_context(256, ctx3)

    # resolve_policy() with world_size=None aligns default world with dcp_degree;
    # effective_dcp_degree(None) fails closed for direct callers, while adjust_page_tokens /
    # adjust_context tolerate unresolved world_size=None during topology planning.
    with pytest.raises(UsageError, match="requires a known TP world size"):
        params.effective_dcp_degree(None)
    ctx_none = ParameterContext(world_size=None, gpus=sm120_3)
    assert params.adjust_page_tokens(128, ctx_none) == 128
    assert params.adjust_context(262144, ctx_none) == 262144
    # Explicit dcp_degree still resolves even when world_size=None.
    assert DeepSeek41Parameters(dcp_degree=3).adjust_page_tokens(128, ctx_none) == 384
    assert DeepSeek41Parameters(dcp_degree=3).adjust_context(262144, ctx_none) == 261888

    # End-to-end Ignition planning.plan / planning.fit with bare dcp=True (unresolved world_size probe).
    from dataclasses import replace as _replace_dc
    from ignition import planning
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    gpus_sm120_3 = tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0))
        for i in range(3)
    )
    dcp_plan_params = _replace_dc(
        RECIPE.parameters,
        dcp=True,
        max_concurrency=1,
        prefill_chunk=384,
        speculation=None,
    )
    planned = planning.plan(
        RECIPE,
        RECIPE.checkpoints[0],
        gpus_sm120_3,
        parameters=dcp_plan_params,
        reserve_bytes=0,
    )
    assert len(planned.gpus) == 3
    assert planned.page_tokens == 384
    assert planned.context % 384 == 0 and planned.context > 0
    fitted = planning.fit(
        RECIPE,
        RECIPE.checkpoints[0],
        gpus_sm120_3,
        parameters=dcp_plan_params,
        reserve_bytes=0,
    )
    assert len(fitted.gpus) == 3
    assert fitted.page_tokens == 384
    assert fitted.context % 384 == 0 and fitted.context > 0

    pol_d3 = DeepSeek41Parameters(dcp_degree=3).resolve_policy()
    assert pol_d3.world_size == 3 and pol_d3.dcp_degree == 3
    pol_dcp_true = DeepSeek41Parameters(dcp=True).resolve_policy()
    assert pol_dcp_true.world_size == 4 and pol_dcp_true.dcp_degree == 4
    pol_d2 = DeepSeek41Parameters(dcp_degree=2).resolve_policy()
    assert pol_d2.world_size == 2 and pol_d2.dcp_degree == 2

    # Non-uniform row_shard_weights under RSA + DCP fail closed in DeepSeek41TP3Policy.
    from dataclasses import replace

    pol_rsa_dcp = DeepSeek41TP3Policy.resolve(world_size=3, dcp=True, row_shard_attention=True)
    with pytest.raises(ValueError, match="uniform row_shard_weights"):
        replace(
            pol_rsa_dcp,
            prefill=replace(pol_rsa_dcp.prefill, row_shard_weights=(2, 1, 1)),
        )

    # dcp_degree=1 consistently disables DCP in both recipe.py and tp3_policy.py.
    pol_off = DeepSeek41TP3Policy.resolve(world_size=3, dcp=True, dcp_degree=1)
    assert pol_off.dcp_degree == 1

    # Contradictory explicit CLI combinations fail closed (both synthetic explicit_flags and real argparse CLI).
    import argparse

    from ignition.parameters import explicit_flags_from_args

    def _parse_and_validate_cli(argv: list[str], *, world_size: int, gpus: tuple) -> None:
        parser = argparse.ArgumentParser()
        base_params = DeepSeek41Parameters()
        parse_ctx = ParameterContext(world_size=world_size, gpus=gpus)
        base_params.add_arguments(parser, parse_ctx)
        ns = parser.parse_args(argv)
        parsed = base_params.resolve(ns, None, "deepseek41", parse_ctx)
        explicit = explicit_flags_from_args(ns)
        parsed.validate(ParameterContext(world_size=world_size, gpus=gpus, explicit_flags=explicit))

    with pytest.raises(UsageError, match="--no-dcp"):
        _parse_and_validate_cli(["--no-dcp", "--dcp-degree", "2"], world_size=4, gpus=sm120_4)
    with pytest.raises(UsageError, match="--dcp-degree 1"):
        _parse_and_validate_cli(["--dcp", "--dcp-degree", "1"], world_size=3, gpus=sm120_3)
    with pytest.raises(UsageError, match="--no-dcp"):
        DeepSeek41Parameters(dcp=False, dcp_degree=2).validate(
            ParameterContext(world_size=4, gpus=sm120_4, explicit_flags=frozenset({"--no-dcp"}))
        )
    with pytest.raises(UsageError, match="--dcp-degree 1"):
        DeepSeek41Parameters(dcp=True, dcp_degree=1).validate(
            ParameterContext(world_size=3, gpus=sm120_3, explicit_flags=frozenset({"--dcp"}))
        )

    params.validate(ctx3)
    params.validate(ctx4)

    with pytest.raises((UsageError, ValueError), match="TP in \\(2, 3, 4\\)"):
        params.validate(ctx6)

    dfly_params = DeepSeek41Parameters(
        dcp=True,
        speculation=SpeculationParameters(method="dfly2", draft_tokens=5, max_draft_tokens=7),
    )
    with pytest.raises((UsageError, ValueError), match="DFly2"):
        dfly_params.validate(ctx3)

    explicit_ctx = ParameterContext(world_size=3, gpus=(0, 1, 2), explicit_flags=frozenset({"context"}))
    assert params.adjust_context(261888, explicit_ctx) == 261888

    assert "DCP=3" in params.status_parts(ctx3)
    assert "DCP=2" in DeepSeek41Parameters(dcp_degree=2).status_parts(ctx4)
    assert not any("DCP" in part for part in DeepSeek41Parameters(dcp=True, dcp_degree=1).status_parts(ctx3))

    base = DeepSeek41Parameters()
    assert base.dcp is False
    assert base.effective_dcp_degree(3) == 1
    assert base.adjust_page_tokens(128, ctx3) == 128
    assert base.adjust_context(1048576, ctx3) == 1048576

    # Deferred validate_dcp_topology returns None, and DeepSeek41TP3Policy rejects invalid dcp_degree.
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import validate_dcp_topology

    assert validate_dcp_topology(dcp=True, dcp_degree=None, world_size=None) is None
    with pytest.raises(ValueError, match="DCP degree must be 1, 2, 3, or 4"):
        replace(pol_d3, dcp_degree=0)
    with pytest.raises(ValueError, match="DCP degree must be 1, 2, 3, or 4"):
        replace(pol_d3, dcp_degree=5)
    with pytest.raises(TypeError, match="dcp_degree must be an integer"):
        replace(pol_d3, dcp_degree=True)

    # manifest_parameters and to_dict normalize effective DCP representation across equivalent CLI forms.
    def _dcp_manifest(p: DeepSeek41Parameters, ctx: ParameterContext) -> dict[str, object]:
        return {k: (s, v) for k, s, v in p.manifest_parameters(ctx) if k in ("dcp", "dcp_degree")}

    m_dcp_flag = _dcp_manifest(DeepSeek41Parameters(dcp=True), ctx3)
    m_dcp_deg = _dcp_manifest(DeepSeek41Parameters(dcp_degree=3), ctx3)
    m_dcp_both = _dcp_manifest(DeepSeek41Parameters(dcp=True, dcp_degree=3), ctx3)
    assert m_dcp_flag == m_dcp_deg == m_dcp_both
    assert m_dcp_flag["dcp"][1] is True
    assert m_dcp_flag["dcp_degree"][1] == 3
    assert DeepSeek41Parameters(dcp=True).to_dict(ctx3) == DeepSeek41Parameters(dcp_degree=3).to_dict(ctx3)
    assert DeepSeek41Parameters(dcp_degree=2).manifest_parameters(ctx4) == (
        DeepSeek41Parameters(dcp=True, dcp_degree=2).manifest_parameters(ctx4)
    )
    m_default = _dcp_manifest(DeepSeek41Parameters(), ctx3)
    m_deg1 = _dcp_manifest(DeepSeek41Parameters(dcp_degree=1), ctx3)
    assert m_default == m_deg1
    assert set(m_default) == {"dcp"} and m_default["dcp"][1] is False
    assert DeepSeek41Parameters().to_dict(ctx3) == DeepSeek41Parameters(dcp_degree=1).to_dict(ctx3)

    # Unvalidated world_size=6 in to_dict and unresolved world_size=None in manifest_parameters
    # both guard dcp_world in SUPPORTED_DCP_DEGREES consistently.
    assert DeepSeek41Parameters(dcp=True).to_dict(ctx6)["dcp"] is True
    assert DeepSeek41Parameters(dcp=True).to_dict(ctx6)["dcp_degree"] is None
    m_unresolved = _dcp_manifest(DeepSeek41Parameters(dcp=True), ctx_none)
    assert set(m_unresolved) == {"dcp"} and m_unresolved["dcp"][1] is True

    # Shared RoCE and SM121 topology helpers stay distinct: RoCE covers multi-host / explicit
    # RoCE links only, while SM121 capability detection covers all-SM121 and mixed-SM121 topologies.
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        is_dcp_roce_topology,
        is_sm121_topology,
    )

    assert is_dcp_roce_topology(spans_hosts=True) is True
    assert is_dcp_roce_topology(roce_ring="0-1") is True
    assert is_dcp_roce_topology(roce_chain="0-1") is True
    assert is_dcp_roce_topology() is False
    assert is_sm121_topology(((12, 1), (12, 1))) is True
    assert is_sm121_topology(((12, 0), (12, 1))) is True
    assert is_sm121_topology(((12, 0), (12, 0), (12, 0))) is False
    assert is_sm121_topology(()) is False


def test_dcp_sm121_and_roce_rejection_across_policy_recipe_and_bootstrap(monkeypatch):
    """Single-host SM121 (all or mixed) raises the dedicated SM121 error across policy, recipe, and
    bootstrap, while cross-host/RoCE SM120 raises the single-host PCIe RoCE error."""
    from ignition.parameters import ParameterContext
    from ignition.planning import UsageError

    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
        DeepSeek41TP3Policy,
        validate_dcp_topology,
    )

    sm121_msg = "DeepSeek V4.1 DCP is not supported on SM121; select SM120 GPUs"
    roce_msg = "DeepSeek V4.1 DCP requires single-host PCIe TP=2/3/4"

    # 1. Direct validate_dcp_topology and DeepSeek41TP3Policy.resolve separation.
    with pytest.raises(ValueError, match=sm121_msg):
        validate_dcp_topology(dcp=True, world_size=3, is_sm121=True, is_roce=False)
    with pytest.raises(ValueError, match=sm121_msg):
        validate_dcp_topology(dcp=True, world_size=3, is_sm121=True, is_roce=True)
    with pytest.raises(ValueError, match=roce_msg):
        validate_dcp_topology(dcp=True, world_size=3, is_sm121=False, is_roce=True)
    with pytest.raises(ValueError, match=sm121_msg):
        DeepSeek41TP3Policy.resolve(world_size=3, dcp=True, is_sm121=True, is_roce=False)
    with pytest.raises(ValueError, match=roce_msg):
        DeepSeek41TP3Policy.resolve(world_size=3, dcp=True, is_sm121=False, is_roce=True)

    # 2. Recipe validate() and resolve_policy() reject both homogeneous and mixed SM121 with the SM121 error,
    #    and reject cross-host SM120 with the RoCE error.
    sm121_all = tuple(SimpleNamespace(capability=(12, 1), total_bytes=128 << 30) for _ in range(3))
    sm121_mixed = (
        SimpleNamespace(capability=(12, 0), total_bytes=96 << 30),
        SimpleNamespace(capability=(12, 1), total_bytes=128 << 30),
        SimpleNamespace(capability=(12, 0), total_bytes=96 << 30),
    )
    sm120_cross_host = tuple(
        SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, host=f"node{i}") for i in range(3)
    )
    sm120_single_host = tuple(
        SimpleNamespace(capability=(12, 0), total_bytes=96 << 30, host="node0") for i in range(3)
    )
    params_dcp = DeepSeek41Parameters(dcp=True)
    for gpus in (sm121_all, sm121_mixed):
        ctx = ParameterContext(world_size=3, gpus=gpus)
        with pytest.raises(UsageError, match=sm121_msg):
            params_dcp.validate(ctx)
        with pytest.raises(ValueError, match=sm121_msg):
            params_dcp.resolve_policy(ctx)
    with pytest.raises(UsageError, match=roce_msg):
        params_dcp.validate(ParameterContext(world_size=3, gpus=sm120_cross_host))
    with pytest.raises(ValueError, match=roce_msg):
        params_dcp.resolve_policy(ParameterContext(world_size=3, gpus=sm120_cross_host))
    for extra_kwargs in (
        {"multi_host": True},
        {"roce_ring": True},
        {"roce_chain": True},
    ):
        single_host_ctx = ParameterContext(world_size=3, gpus=sm120_single_host)
        with pytest.raises(UsageError, match=roce_msg):
            DeepSeek41Parameters(dcp=True, **extra_kwargs).validate(single_host_ctx)
        with pytest.raises(ValueError, match=roce_msg):
            DeepSeek41Parameters(dcp=True, **extra_kwargs).resolve_policy(single_host_ctx)

    # 3. Bootstrap PreparationConfig rejects explicit is_sm121=True, probed all-SM121, and probed mixed-SM121
    #    with the SM121 error, while rejecting multi-host SM120 and explicit RoCE links with the RoCE error.
    with pytest.raises(ValueError, match=sm121_msg):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
            devices=(0, 1, 2),
            context=1048320,
            is_sm121=True,
        )
    for probed_caps in (
        ((12, 1), (12, 1), (12, 1)),
        ((12, 0), (12, 1), (12, 0)),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "device_count", lambda: len(probed_caps))
            mp.setattr(torch.cuda, "get_device_capability", lambda dev, _c=probed_caps: _c[int(dev)])
            with pytest.raises(ValueError, match=sm121_msg):
                PreparationConfig(
                    parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
                    devices=(0, 1, 2),
                    context=1048320,
                )
    with pytest.raises(ValueError, match=roce_msg):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
            devices=(0, 1, 2),
            hosts=("h0", "h1", "h2"),
            context=1048320,
            is_sm121=False,
        )
    with pytest.raises(ValueError, match=roce_msg):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096, roce_ring=True),
            devices=(0, 1, 2),
            context=1048320,
            is_sm121=False,
        )
    with pytest.raises(ValueError, match=roce_msg):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096, roce_chain=True),
            devices=(0, 1, 2),
            context=1048320,
            is_sm121=False,
        )


def test_validate_dcp_admission_probes_b12x_availability(monkeypatch):
    """DeepSeek41Parameters.validate() fails closed with UsageError when required b12x DCP modules are absent."""
    import dataclasses
    import sys
    import types

    from ignition.parameters import ParameterContext
    from ignition.planning import UsageError

    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    sm120_3 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(3))
    ctx3 = ParameterContext(world_size=3, gpus=sm120_3)
    params_dcp = DeepSeek41Parameters(dcp=True)
    params_off = DeepSeek41Parameters(dcp=False)

    # Stock flashinfer@main has all 4 PCIe DCP modules and dsa_indexer DCP extensions.
    params_dcp.validate(ctx3)

    for mod_name in (
        "b12x.comm.pcie.pcie_dcp_kv_gather",
        "b12x.comm.pcie.pcie_dcp_topk",
        "b12x.comm.pcie.pcie_sm_allgather",
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct",
    ):
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, mod_name, None)
            with pytest.raises(UsageError, match=mod_name):
                params_dcp.validate(ctx3)
            # Non-DCP validation does not require DCP b12x modules.
            params_off.validate(ctx3)

    # Missing DYNAMIC_DCP_KV_RECONSTRUCT capability on PCIeDCPKVReconstruct fails closed.
    with monkeypatch.context() as mp:
        stub_recon = types.ModuleType("b12x.comm.pcie.pcie_dcp_kv_reconstruct")
        stub_recon.PCIeDCPKVReconstruct = type("PCIeDCPKVReconstruct", (), {"DYNAMIC_DCP_KV_RECONSTRUCT": False})
        mp.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_kv_reconstruct", stub_recon)
        with pytest.raises(UsageError, match="DYNAMIC_DCP_KV_RECONSTRUCT"):
            params_dcp.validate(ctx3)

    # Missing b12x.attention.dsa_indexer DCP Caps fields, bind kwargs, or DCP helpers fails closed.
    with monkeypatch.context() as mp:
        stub_dsa = types.ModuleType("b12x.attention.dsa_indexer")

        @dataclasses.dataclass
        class _OldCaps:
            output_scores: bool = False

        def _old_bind(query, weights, cache):
            return None

        stub_dsa.Caps = _OldCaps
        stub_dsa.bind = _old_bind
        mp.setitem(sys.modules, "b12x.attention.dsa_indexer", stub_dsa)
        with pytest.raises(UsageError, match="dsa_indexer"):
            params_dcp.validate(ctx3)

    for missing_helper in (
        "local_to_global_dcp_index",
        "global_to_local_dcp_index",
        "filter_expand_dcp_blocks",
    ):
        with monkeypatch.context() as mp:
            stub_dsa = types.ModuleType("b12x.attention.dsa_indexer")

            @dataclasses.dataclass
            class _CompleteCaps:
                emit_block_outputs: bool = False
                dynamic_force_newest: bool = False

            def _complete_bind(
                query,
                output_block_indices=None,
                output_block_scores=None,
                force_newest_rows=None,
            ):
                return None

            stub_dsa.Caps = _CompleteCaps
            stub_dsa.bind = _complete_bind
            for helper_name in (
                "local_to_global_dcp_index",
                "global_to_local_dcp_index",
                "filter_expand_dcp_blocks",
            ):
                if helper_name != missing_helper:
                    setattr(stub_dsa, helper_name, lambda *a, **kw: None)
            mp.setitem(sys.modules, "b12x.attention.dsa_indexer", stub_dsa)
            with pytest.raises(UsageError, match=missing_helper):
                params_dcp.validate(ctx3)

    # Single-sourced load_dcp_b12x_module fails closed on missing module or missing attributes.
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import load_dcp_b12x_module

    with monkeypatch.context() as mp:
        stub_partial = types.ModuleType("b12x.comm.pcie.pcie_dcp_topk")
        mp.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_topk", stub_partial)
        with pytest.raises(RuntimeError, match="_SIGNAL_BYTES"):
            load_dcp_b12x_module("b12x.comm.pcie.pcie_dcp_topk", "_candidate_staging_layout", "_SIGNAL_BYTES")


def test_preparation_config_dcp_alignment_and_guards():
    from ignition.parameters import SpeculationParameters

    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    cfg = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
        devices=(0, 1, 2),
        context=1048320,
    )
    assert cfg.dcp is True
    assert cfg.dcp_degree == 3
    assert cfg.page_tokens == 384
    assert cfg.policy is not None
    assert cfg.policy.dcp_degree == 3

    for bad_ctx in (1048576, 262144, 131072, 256):
        with pytest.raises(ValueError, match="384-aligned"):
            PreparationConfig(
                parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
                devices=(0, 1, 2),
                context=bad_ctx,
            )

    with pytest.raises(ValueError, match="DFly2"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(
                dcp=True,
                prefill_chunk=4096,
                speculation=SpeculationParameters(method="dfly2", draft_tokens=5, max_draft_tokens=7),
            ),
            devices=(0, 1, 2),
            context=261888,
        )

    cfg4 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4.dcp is True
    assert cfg4.dcp_degree == 4
    assert cfg4.page_tokens == 512
    assert cfg4.policy is not None
    assert cfg4.policy.dcp_degree == 4
    assert cfg4.policy.prefill.staged_row_shard_max_tokens == 0

    with pytest.raises(ValueError, match="TP in \\(2, 3, 4\\)"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
            devices=(0, 1, 2, 3, 4, 5),
            context=1048576,
        )

    with pytest.raises(ValueError, match="DFly2"):
        DeepSeek41TP3Policy.resolve(world_size=3, is_dfly2=True, dcp=True)
    with pytest.raises(ValueError, match="\\(2, 3, 4\\)"):
        DeepSeek41TP3Policy.resolve(world_size=6, dcp=True)
    tp4_dcp = DeepSeek41TP3Policy.resolve(world_size=4, dcp=True, row_shard_prefill=True, row_shard_attention=True)
    assert tp4_dcp.dcp_degree == 4
    assert tp4_dcp.prefill.staged_row_shard_max_tokens == 0

    cfg_std = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=False, prefill_chunk=4096),
        devices=(0, 1, 2),
        context=1048576,
    )
    assert cfg_std.dcp is False
    assert cfg_std.dcp_degree == 1
    assert cfg_std.page_tokens == 128
    assert cfg_std.policy.dcp_degree == 1


def test_tp2_dcp2_all_modes_policy_and_geometry():
    """Verify TP=2 DCP=2 across MXFP4 tiered_offload, TrellisMX (resident/offload), and EXL3."""
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards, dcp_recon_r1_max_superpages
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    assert page_tokens_for_dcp(2) == 256
    assert dcp_recon_r1_max_superpages(2) == 1024

    for mode_kw in (
        dict(),
        dict(tiered_offload=True),
        dict(trellismx=True),
        dict(trellismx=True, tiered_offload=True),
    ):
        pol = DeepSeek41TP3Policy.resolve(
            world_size=2,
            prefill_chunk_size=16384,
            row_shard_prefill=True,
            row_shard_attention=True,
            packed_prefill=True,
            vocabulary_parallel_sampling=True,
            dcp=True,
            dcp_degree=2,
            **mode_kw,
        )
        assert pol.dcp_degree == 2, f"Expected dcp_degree=2 for {mode_kw}"
        assert pol.prefill.staged_row_shard_max_tokens == 0

    dev = torch.device("cpu")
    num_sp = 4
    total_toks = num_sp * 256
    pos = torch.arange(total_toks, dtype=torch.int32)
    pages = pos // 256
    for ratio in (1, 2):
        g_rec = group_records_for_ratio(ratio)
        seen = {}
        for r in range(2):
            shards = DCPShards.on(r, 2, dev, global_rank=r, tp_world=2)
            assert int(shards.index.item()) == r
            assert shards.group_ranks is None
            slots = dcp_local_slots(pos, pages, r, 2, ratio)
            valid = slots >= 0
            assert int(valid.sum().item()) == total_toks // 2
            for p_i in pos[valid].tolist():
                seen[p_i // ratio] = r
        assert len(seen) == total_toks // ratio
        g_len = torch.tensor([total_toks // ratio], dtype=torch.int32)
        assert sum(int(dcp_local_record_counts(g_len, r, 2, g_rec).item()) for r in range(2)) == total_toks // ratio


def test_bootstrap_forward_factories_composite_capture_cleanup_and_fail_closed(monkeypatch, caplog):
    """Behavioral verification of bootstrap DCP factories, fail-closed guards, capture composition,
    resource teardown ordering, and lazy recipe/contract imports (no source-text assertions)."""
    import contextlib
    import inspect
    import logging
    import subprocess
    import sys
    import types

    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_boot
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPContext, DCPShards
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    # 1. _forward_factories(dcp_context=...) produces keywords accepted by PreparedDecoder.__init__.
    target_factory, _ = ds41_boot._forward_factories("bf16", vision=None, dcp_context=None)
    assert "dcp_context" not in target_factory.keywords
    decoder_sig = inspect.signature(PreparedDecoder.__init__)
    decoder_sig.bind_partial(None, **target_factory.keywords)
    assert "dcp_context" in decoder_sig.parameters
    dcp_sentinel = object()
    dcp_factory, _ = ds41_boot._forward_factories("bf16", vision=None, dcp_context=dcp_sentinel)
    assert dcp_factory.keywords["dcp_context"] is dcp_sentinel
    decoder_sig.bind_partial(None, **dcp_factory.keywords)

    # 3. _allocate_dcp_recon_runtime returns the runtime directly and fails closed when unavailable.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_kv_reconstruct", None)
        with pytest.raises(RuntimeError, match="pcie_dcp_kv_reconstruct"):
            ds41_boot._allocate_dcp_recon_runtime(dcp_group=None, device="cpu", dcp_ipc=None)

    sentinel_recon = object()
    with monkeypatch.context() as mp:
        stub_recon = types.ModuleType("b12x.comm.pcie.pcie_dcp_kv_reconstruct")

        class _FakeReconCls:
            @classmethod
            def from_exchange_group(cls, **kwargs):
                return sentinel_recon

        stub_recon.PCIeDCPKVReconstruct = _FakeReconCls
        mp.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_kv_reconstruct", stub_recon)
        assert ds41_boot._allocate_dcp_recon_runtime(dcp_group=None, device="cpu", dcp_ipc=None) is sentinel_recon

    # 4. Unified _capture_collective_target / _CaptureCollectives deduplicates, saves/restores
    # heterogeneous spin_limit values, and nests enter_runtime_capture(stream=...).
    events: list[tuple[str, object]] = []

    class _FakeCap:
        def __init__(self, tag, spin=None):
            self.tag = tag
            self.spin_limit = spin

        @contextlib.contextmanager
        def capture(self, *, stream=None):
            events.append((f"enter:{self.tag}", stream))
            try:
                yield self
            finally:
                events.append((f"exit:{self.tag}", stream))

    c1 = _FakeCap("c1", spin=100)
    c2 = _FakeCap("c2", spin=200)
    assert ds41_boot._capture_collective_target(None, None) is None
    assert ds41_boot._capture_collective_target(c1, None, c1) is c1
    comp = ds41_boot._capture_collective_target(c1, c2, c1)
    assert isinstance(comp, ds41_boot._CaptureCollectives)
    assert comp._items == (c1, c2)
    assert comp.spin_limit == 100
    comp.spin_limit = 500
    assert c1.spin_limit == 500 and c2.spin_limit == 500
    # Restoring the prior min spin_limit restores each heterogeneous member's original limit.
    comp.spin_limit = 100
    assert c1.spin_limit == 100 and c2.spin_limit == 200

    # spin_limit.setter updates members starting at None, restores mixed (None, int) cleanly,
    # and preserves explicit None -> int -> None -> int cycles without mutating non-spin_limit items.
    c_none = _FakeCap("c_none", spin=None)
    c_init = _FakeCap("c_init", spin=300)
    no_spin = SimpleNamespace(tag="no_spin")
    comp_spin = ds41_boot._capture_collective_target(c_none, c_init, no_spin)
    assert comp_spin.spin_limit == 300
    comp_spin.spin_limit = 600
    assert c_none.spin_limit == 600 and c_init.spin_limit == 600
    assert not hasattr(no_spin, "spin_limit")
    comp_spin.spin_limit = 300
    assert c_none.spin_limit is None and c_init.spin_limit == 300
    comp_spin.spin_limit = 600
    assert c_none.spin_limit == 600 and c_init.spin_limit == 600
    comp_spin.spin_limit = None
    assert c_none.spin_limit is None and c_init.spin_limit is None
    assert comp_spin.spin_limit is None
    comp_spin.spin_limit = 900
    assert c_none.spin_limit == 900 and c_init.spin_limit == 900
    assert comp_spin.spin_limit == 900
    assert not hasattr(no_spin, "spin_limit")

    c_a = _FakeCap("c_a", spin=None)
    c_b = _FakeCap("c_b", spin=None)
    comp_all_none = ds41_boot._capture_collective_target(c_a, c_b)
    assert comp_all_none.spin_limit is None
    comp_all_none.spin_limit = 128
    assert c_a.spin_limit == 128 and c_b.spin_limit == 128 and comp_all_none.spin_limit == 128
    comp_all_none.spin_limit = None
    assert c_a.spin_limit is None and c_b.spin_limit is None and comp_all_none.spin_limit is None
    comp_all_none.spin_limit = 256
    assert c_a.spin_limit == 256 and c_b.spin_limit == 256 and comp_all_none.spin_limit == 256
    with comp.capture("s0"):
        events.append(("body", "s0"))
    assert events == [
        ("enter:c1", "s0"),
        ("enter:c2", "s0"),
        ("body", "s0"),
        ("exit:c2", "s0"),
        ("exit:c1", "s0"),
    ]
    events.clear()
    with comp.capture(stream="s1"):
        events.append(("body", "s1"))
    assert events == [
        ("enter:c1", "s1"),
        ("enter:c2", "s1"),
        ("body", "s1"),
        ("exit:c2", "s1"),
        ("exit:c1", "s1"),
    ]

    # _CaptureCollectives handles runtimes without .capture and without stream=.
    mixed_events: list[str] = []

    class _NoStreamCap:
        @contextlib.contextmanager
        def capture(self):
            mixed_events.append("enter:nostream")
            try:
                yield self
            finally:
                mixed_events.append("exit:nostream")

    class _NoCap:
        pass

    comp_mixed = ds41_boot._capture_collective_target(_NoStreamCap(), _NoCap())
    with comp_mixed.capture(stream="s0"):
        mixed_events.append("body")
    assert mixed_events == ["enter:nostream", "body", "exit:nostream"]

    # 5. _close_dcp_cleanup closes runtimes before destroying ProcessGroups and logs close errors.
    order: list[str] = []

    class _MockRes:
        def __init__(self, tag):
            self.tag = tag
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            order.append(self.tag)

    class _FailingRes:
        def close(self):
            raise RuntimeError("ipc handle close failed")

    destroyed_pgs: list[object] = []
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda pg: (destroyed_pgs.append(pg), order.append(f"pg:{pg}")))
    pg_closer = ds41_boot._ProcessGroupCloser()
    pg_closer.add("sub0")
    pg_closer.add("sub1")
    r1 = _MockRes("kv_gather")
    r2 = _MockRes("topk_512")
    with caplog.at_level(logging.WARNING, logger=ds41_boot.__name__):
        ds41_boot._close_dcp_cleanup([pg_closer, r1, _FailingRes(), r2, r1])
    assert order == ["kv_gather", "topk_512", "pg:sub0", "pg:sub1"]
    assert destroyed_pgs == ["sub0", "sub1"]
    assert any("ipc handle close failed" in rec.message for rec in caplog.records)

    # 5b. prepare_rank failure-path teardown closes each owned DCP runtime exactly once and never
    # closes a borrowed shared collective.
    owned_kv = _MockRes("owned_kv")
    owned_topk_512 = _MockRes("owned_topk_512")
    owned_topk_2048 = _MockRes("owned_topk_2048")
    borrowed_collective = _MockRes("borrowed_collective")
    sub_pg_closer = ds41_boot._ProcessGroupCloser()
    sub_pg_closer.add("dcp_sub")
    order.clear()
    destroyed_pgs.clear()

    def _failing_impl(snapshot, config, *, rank, group, progress=None, core_storage=None, _dcp_cleanup, _tables_cleanup=None):
        ctx = DCPContext(
            shards=DCPShards.on(0, 3, torch.device("cpu")),
            kv_gather=owned_kv,
            topk_512=owned_topk_512,
            topk_2048=owned_topk_2048,
            reduction_runtime=borrowed_collective,
            coordinator=None,
        )
        _dcp_cleanup.append(sub_pg_closer)
        _dcp_cleanup.extend(ctx.close_resources())
        raise RuntimeError("boom during capture")

    monkeypatch.setattr(ds41_boot, "_prepare_rank_impl", _failing_impl)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: order.append(f"sync:{device}"))
    dcp_fail_cfg = ds41_boot.PreparationConfig(
        parameters=DeepSeek41Parameters(dcp=True, prefill_chunk=4096),
        devices=(0, 1, 2),
        context=1048320,
    )
    with pytest.raises(RuntimeError, match="boom during capture"):
        ds41_boot.prepare_rank(
            "/nonexistent",
            dcp_fail_cfg,
            rank=0,
            group=None,
            core_storage=None,
        )
    assert owned_kv.close_calls == 1
    assert owned_topk_512.close_calls == 1
    assert owned_topk_2048.close_calls == 1
    assert borrowed_collective.close_calls == 0
    assert order == ["sync:cuda:0", "owned_kv", "owned_topk_512", "owned_topk_2048", "pg:dcp_sub"]

    # 5c. Subgroup DCP fails closed when PeerStorage.for_group or coordinator.register_group is absent.
    with pytest.raises(RuntimeError, match="PeerStorage\\.for_group"):
        ds41_boot._validate_dcp_subgroup_support(
            SimpleNamespace(peer_storage=SimpleNamespace()),
            SimpleNamespace(register_group=lambda *a, **kw: None),
        )
    with pytest.raises(RuntimeError, match="register_group"):
        ds41_boot._validate_dcp_subgroup_support(
            SimpleNamespace(peer_storage=SimpleNamespace(for_group=lambda g: g)),
            SimpleNamespace(),
        )
    ds41_boot._validate_dcp_subgroup_support(
        SimpleNamespace(peer_storage=SimpleNamespace(for_group=lambda g: g)),
        SimpleNamespace(register_group=lambda *a, **kw: None),
    )

    # 5d. Reference SM103 preparation fails closed when dcp_degree != 1.
    with pytest.raises(ValueError, match="reference SM103 model does not support DCP"):
        ds41_boot._prepare_reference_rank(
            "/nonexistent",
            SimpleNamespace(dcp_degree=3),
            rank=0,
            group=None,
        )

    # 5e. _small_peer_slab_bytes fails closed when pcie_dcp_topk or pcie_sm_allgather is unavailable.
    dcp_slab_cfg = SimpleNamespace(
        policy=SimpleNamespace(
            memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True),
            prefill=SimpleNamespace(defer_cr_mlp1_mode="off", row_shard_weights=None),
            decode=SimpleNamespace(),
        ),
        vocabulary_parallel_sampling=False,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4),
        request_capacity=4,
        draft_block_size=8,
        decode_tokens=8,
        packed_prefill_max_tokens=128,
        row_shard_attention=False,
        prefill_chunk_size=512,
        dcp=True,
        dcp_degree=3,
    )
    import b12x.comm.pcie as _b12x_pcie

    monkeypatch.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_topk", None)
    monkeypatch.delattr(_b12x_pcie, "pcie_dcp_topk", raising=False)
    with pytest.raises(RuntimeError, match="pcie_dcp_topk"):
        ds41_boot._small_peer_slab_bytes(dcp_slab_cfg, verification_samples=64, world=3)

    stub_topk = types.ModuleType("b12x.comm.pcie.pcie_dcp_topk")
    stub_topk._SIGNAL_BYTES = 532_480
    stub_topk._candidate_staging_layout = lambda **kw: SimpleNamespace(slab_bytes=1 << 20)
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie.pcie_dcp_topk", stub_topk)
    monkeypatch.setattr(_b12x_pcie, "pcie_dcp_topk", stub_topk, raising=False)

    monkeypatch.setitem(sys.modules, "b12x.comm.pcie.pcie_sm_allgather", None)
    monkeypatch.delattr(_b12x_pcie, "pcie_sm_allgather", raising=False)
    with pytest.raises(RuntimeError, match="pcie_sm_allgather"):
        ds41_boot._small_peer_slab_bytes(dcp_slab_cfg, verification_samples=64, world=3)

    stub_ag = types.ModuleType("b12x.comm.pcie.pcie_sm_allgather")
    stub_ag._sm_allgather_layout = lambda **kw: SimpleNamespace(slab_bytes=1 << 20)
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie.pcie_sm_allgather", stub_ag)
    monkeypatch.setattr(_b12x_pcie, "pcie_sm_allgather", stub_ag, raising=False)
    slab_bytes = ds41_boot._small_peer_slab_bytes(dcp_slab_cfg, verification_samples=64, world=3)
    assert slab_bytes >= (3 << 20) and slab_bytes % (2 << 20) == 0

    # 6. Importing recipe.py and contract.py does not eagerly import deepseek41.dcp.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import hyperflare_recipes.recipes.deepseek41.recipe; "
                "import hyperflare_recipes.recipes.deepseek41.contract; "
                "assert 'hyperflare_recipes.recipes.deepseek41.dcp' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 5. AttentionIndices, TP4 Subgroups, Tiled MLA & Recon Guards
# ---------------------------------------------------------------------------


def _make_cpu_metadata(positions: list[int], page_table: list[int]):
    from hyperflare_recipes.components.paged_batch import Metadata

    tokens = len(positions)
    blocks = len(page_table)
    pos_t = torch.tensor(positions, dtype=torch.int64)
    pt_t = torch.tensor([page_table], dtype=torch.int32)
    req_t = torch.zeros((tokens,), dtype=torch.int64)
    starts_t = torch.tensor([min((p for p in positions if p >= 0), default=0)], dtype=torch.int64)
    lengths_t = torch.tensor([sum(1 for p in positions if p >= 0)], dtype=torch.int64)
    qsl_t = torch.tensor([0, tokens], dtype=torch.int32)
    state_rows_t = torch.zeros((1,), dtype=torch.int64)
    live_t = torch.tensor([tokens], dtype=torch.int64)
    return Metadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        positions=pos_t,
        requests=req_t,
        starts=starts_t,
        lengths=lengths_t,
        query_start_loc=qsl_t,
        page_table=pt_t,
        token_page_table=pt_t.expand(tokens, blocks).contiguous(),
        state_rows=state_rows_t,
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        max_query_tokens=tokens,
        live_counts=live_t,
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_attention_indices_dcp3_verify_boundary_and_superpage_wrap(ratio: int):
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices

    positions = [14, 15, 16, 17, 18, 19, 47, 48, 382, 383, 384, 385, -1]
    page_table = [7, 13, 21]
    meta = _make_cpu_metadata(positions, page_table)

    outs = []
    geoms = []
    for r in range(3):
        idx = AttentionIndices(
            meta,
            mode="verify",
            tokens=len(positions),
            page_size=128 + len(positions),
            width=128,
            ratios=(ratio,),
            fuse_decode_prologue=False,
            dcp_degree=3,
            dcp_rank=torch.tensor([r], dtype=torch.int64),
        )
        if ratio == 1:
            assert idx.force_newest_rows is not None
        else:
            assert idx.force_newest_rows is None
        out = idx(meta)
        outs.append(out)
        geoms.append(out.compressed(ratio))
        # functional() clears non-persistent force_newest_rows declaration tensor too.
        idx.functional()
        assert idx.force_newest_rows is None

    group_rec = group_records_for_ratio(ratio)
    local_page_rec = local_page_records_for_ratio(ratio)
    pos_t = torch.tensor(positions, dtype=torch.int64)

    for row, p in enumerate(positions):
        slots = [int(geoms[r].slots[row].item()) for r in range(3)]
        lens = [int(geoms[r].lengths[row].item()) for r in range(3)]
        idx_lens = [int(geoms[r].index_lengths[row].item()) for r in range(3)]
        fnrs = [int(outs[r].force_newest_rows[row].item()) for r in range(3)] if ratio == 1 else None

        if p < 0:
            assert slots == [-1, -1, -1]
            assert lens == [0, 0, 0]
            if fnrs is not None:
                assert fnrs == [0, 0, 0]
            assert idx_lens == [0, 0, 0]
            continue

        expected_owner = (p // GROUP_TOKENS) % 3
        expected_global_len = (p + 1) // ratio

        owned_ranks = [r for r in range(3) if slots[r] >= 0]
        assert owned_ranks == [expected_owner], f"pos={p}: slots={slots}, expected owner {expected_owner}"

        superpage = p // 384
        within_sp = p % 384
        cycle_in_sp = within_sp // (3 * GROUP_TOKENS)
        in_group = within_sp % GROUP_TOKENS
        expected_local_off = (cycle_in_sp * GROUP_TOKENS + in_group) // ratio
        expected_slot = page_table[superpage] * local_page_rec + expected_local_off
        assert slots[expected_owner] == expected_slot

        assert sum(lens) == expected_global_len, f"pos={p}, ratio={ratio}: lens={lens}, global={expected_global_len}"
        assert idx_lens == [min(expected_global_len, 512)] * 3
        if fnrs is not None:
            assert sum(fnrs) == 1
            assert fnrs[expected_owner] == 1
            for r in range(3):
                if r != expected_owner:
                    assert fnrs[r] == 0

    if ratio == 1:
        assert [int(outs[r].force_newest_rows[1].item()) for r in range(3)] == [1, 0, 0]
        assert [int(outs[r].force_newest_rows[2].item()) for r in range(3)] == [0, 1, 0]
    else:
        assert all(out.force_newest_rows is None for out in outs)

    safe_block = (pos_t.clamp(min=0) // 384).clamp(max=len(page_table) - 1)
    resolved_pages = torch.where(
        pos_t >= 0,
        meta.token_page_table[torch.arange(len(positions)), safe_block].to(torch.int64),
        -1,
    )
    for r in range(3):
        if ratio == 1:
            expected_fnr = dcp_force_newest_rows(pos_t, r, 3)
            assert torch.equal(outs[r].force_newest_rows, expected_fnr)
        global_len = torch.where(pos_t >= 0, (pos_t + 1) // ratio, 0)
        expected_ll = dcp_local_record_counts(global_len, r, 3, group_records=group_rec)
        assert torch.equal(geoms[r].lengths, expected_ll)
        expected_sl = dcp_local_slots(pos_t, resolved_pages, r, 3, ratio=ratio)
        assert torch.equal(geoms[r].slots, expected_sl)


def test_tp4_dcp2_and_dcp4_subgroup_contracts():
    from ignition.parameters import ParameterContext
    from ignition.planning import UsageError

    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCPShards,
        dcp_recon_latent_pages,
        dcp_recon_r1_max_superpages,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    sm120_3 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(3))
    sm120_4 = tuple(SimpleNamespace(capability=(12, 0), total_bytes=96 << 30) for _ in range(4))
    ctx3 = ParameterContext(world_size=3, gpus=sm120_3)
    ctx4 = ParameterContext(world_size=4, gpus=sm120_4)

    p_dcp2 = DeepSeek41Parameters(dcp_degree=2)
    assert p_dcp2.dcp_enabled is True
    assert p_dcp2.effective_dcp_degree(4) == 2
    assert p_dcp2.adjust_page_tokens(128, ctx4) == 256
    assert p_dcp2.adjust_context(1048576, ctx4) == 1048576
    assert p_dcp2.filter_world_sizes((1, 2, 3, 4, 6), ctx4) == (4,)
    p_dcp2.validate(ctx4)

    with pytest.raises((UsageError, ValueError), match="divide TP world size"):
        p_dcp2.validate(ctx3)

    cfg4_d2 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp_degree=2, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4_d2.dcp is True
    assert cfg4_d2.dcp_degree == 2
    assert cfg4_d2.page_tokens == 256
    assert cfg4_d2.policy.dcp_degree == 2
    assert cfg4_d2.policy.prefill.staged_row_shard_max_tokens == 0

    cfg4_d4 = PreparationConfig(
        parameters=DeepSeek41Parameters(dcp_degree=4, prefill_chunk=4096),
        devices=(0, 1, 2, 3),
        context=1048576,
    )
    assert cfg4_d4.dcp_degree == 4
    assert cfg4_d4.page_tokens == 512
    assert cfg4_d4.policy.dcp_degree == 4

    dev = torch.device("cpu")
    for gr in range(4):
        s = DCPShards.on(gr % 2, 2, dev, global_rank=gr, tp_world=4)
        assert s.rank == gr % 2
        assert s.world == 2
        assert s.index.tolist() == [gr % 2]
        assert s.group_ranks.tolist() == ([0, 1] if gr < 2 else [2, 3])

    assert dcp_recon_r1_max_superpages(2) == 1024
    assert dcp_recon_r1_max_superpages(3) == 683
    assert dcp_recon_r1_max_superpages(4) == 512
    assert dcp_recon_latent_pages(1024, 1, 2) == 4096
    assert dcp_recon_latent_pages(512, 1, 4) == 4096
    assert dcp_recon_latent_pages(2048, 2, 4) == 8192

    dummy_meta = SimpleNamespace(
        positions=torch.zeros(4, dtype=torch.int32),
        page_table=torch.zeros((1, 4), dtype=torch.int32),
        lengths=torch.zeros(1, dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        requests=torch.zeros(4, dtype=torch.int32),
        window_slots=torch.zeros(4, dtype=torch.int32),
        max_query_tokens=4,
    )
    for deg in (2, 3, 4):
        idx = AttentionIndices(
            dummy_meta,
            mode="decode",
            tokens=4,
            page_size=128,
            width=128,
            ratios=(1, 2),
            dcp_degree=deg,
            dcp_rank=torch.tensor([0], dtype=torch.int64),
        )
        assert idx.dcp_degree == deg

    pol_only_deg2 = DeepSeek41Parameters(dcp_degree=2).resolve_policy(ctx4)
    assert pol_only_deg2.dcp_degree == 2
    assert pol_only_deg2.prefill.staged_row_shard_max_tokens == 0
    pol_both_deg2 = DeepSeek41Parameters(dcp=True, dcp_degree=2).resolve_policy(ctx4)
    assert pol_both_deg2.dcp_degree == 2
    pol_dcp4 = DeepSeek41Parameters(dcp=True).resolve_policy(ctx4)
    assert pol_dcp4.dcp_degree == 4
    assert pol_dcp4.prefill.staged_row_shard_max_tokens == 0

    for deg in (2, 4):
        pt_toks = 128 * deg
        num_sp = 3
        total_toks = num_sp * pt_toks
        for ratio in (1, 2):
            pos = torch.arange(total_toks, dtype=torch.int32)
            pages = pos // pt_toks
            g_rec = group_records_for_ratio(ratio)
            for subgroup_base in range(0, 4, deg):
                seen_global = {}
                for local_r in range(deg):
                    slots = dcp_local_slots(pos, pages, local_r, deg, ratio)
                    valid_mask = slots >= 0
                    valid_pos = pos[valid_mask]
                    valid_slots = slots[valid_mask]
                    assert valid_slots.numel() == total_toks // deg
                    assert torch.unique(valid_slots).numel() == total_toks // (deg * ratio)
                    assert int(valid_slots.max()) == num_sp * (128 // ratio) - 1
                    for p_i in valid_pos.tolist():
                        rec_id = p_i // ratio
                        owner = subgroup_base + local_r
                        if rec_id in seen_global:
                            assert seen_global[rec_id] == owner
                        else:
                            seen_global[rec_id] = owner
                assert len(seen_global) == total_toks // ratio
            g_len = torch.tensor([total_toks // ratio], dtype=torch.int32)
            tot_local = sum(
                int(dcp_local_record_counts(g_len, r, deg, g_rec).item()) for r in range(deg)
            )
            assert tot_local == total_toks // ratio

    tp_world, deg, shard_rows, tile = 4, 2, 32, 16
    global_sel = torch.arange(tp_world * shard_rows * 512, dtype=torch.int32).view(tp_world * shard_rows, 512)
    for gr in range(tp_world):
        shards = DCPShards.on(gr % deg, deg, dev, global_rank=gr, tp_world=tp_world)
        tile_gidx = (
            global_sel.view(tp_world, shard_rows, 512)[:, 0:tile]
            .index_select(0, shards.group_ranks)
            .reshape(deg * tile, 512)
        )
        my_gidx = torch.index_select(tile_gidx.view(deg, tile, 512), 0, shards.index).squeeze(0)
        expected = global_sel[gr * shard_rows : gr * shard_rows + tile]
        assert torch.equal(my_gidx, expected), f"TP=4 DCP=2 RSA slice mismatch on global rank {gr}"


def test_rsa_tiled_mla_slices_remapped_scratch_indices_and_non_tiled_writes_sel_dst_inplace():
    """Verify RSA tiled MLA slices non-identity scratch_indices directly from gather_op
    and non-tiled _dcp_merge_and_gather writes scratch_indices directly into selected_out."""
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPShards

    world, tile = 3, 4
    rank = 1
    shards = DCPShards.on(rank, world, torch.device("cpu"))
    remapped_full = torch.arange(world * tile * 512, dtype=torch.int32).flip(0).view(world * tile, 512)
    seen_mla_idx: list[torch.Tensor] = []

    def _gather_rsa(tile_gidx, cache, pt, *, request_ids=None, dependencies=()):
        del cache, pt, request_ids, dependencies
        assert tuple(tile_gidx.shape) == (world * tile, 512)
        return torch.zeros((1,), dtype=torch.uint8), remapped_full

    fake_rsa_attn = SimpleNamespace(
        row_shard_attention=True,
        half_tokens=world * tile,
        dcp_mla_tile_rows=tile,
        dcp_gather_slot=0,
        dcp_degree=world,
        dcp_shards=shards,
        _dcp_rank_offsets=tuple(r * tile for r in range(world)),
        dcp_kv_gather_tiles=(_gather_rsa, _gather_rsa),
        dcp_latent_cache=None,
        mla_fused_q_rope=False,
        attention=lambda q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window: (
            seen_mla_idx.append(indexed_indices.clone()) or torch.zeros_like(q)
        ),
    )
    PreparedAttention._dcp_run_tiled_mla(
        fake_rsa_attn,
        torch.zeros((tile, 4, 8), dtype=torch.bfloat16),
        torch.zeros((tile, 1), dtype=torch.int32),
        torch.ones((tile,), dtype=torch.int32),
        global_selected=torch.zeros((world * tile, 512), dtype=torch.int32),
        idx_len=torch.full((tile,), 512, dtype=torch.int32),
        metadata=SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32)),
        window_cache=None,
        layer_angles=None,
        half_idx=0,
    )
    assert len(seen_mla_idx) == 1
    assert torch.equal(seen_mla_idx[0], remapped_full[rank * tile : (rank + 1) * tile])

    rows = 4
    sel_dst = torch.full((rows, 512), -99, dtype=torch.int32)
    expected_remapped = torch.arange(rows * 512, dtype=torch.int32).flip(0).view(rows, 512)

    def _gather_direct(gidx, cache, pt, *, request_ids=None, scratch_indices=None, dependencies=()):
        del gidx, cache, pt, request_ids, dependencies
        assert scratch_indices is sel_dst
        scratch_indices.copy_(expected_remapped)
        return torch.zeros((1,), dtype=torch.uint8), scratch_indices

    fake_decode_attn = SimpleNamespace(
        dcp_tiled_mla=False,
        dcp_topk_512=lambda li, ls, act, *, dependencies=(): li.clone(),
        dcp_kv_gather=_gather_direct,
        dcp_latent_cache=None,
    )
    sel_out, _, _, _ = PreparedAttention._dcp_merge_and_gather(
        fake_decode_attn,
        torch.zeros((rows, 512), dtype=torch.int32),
        torch.zeros((rows, 512), dtype=torch.float32),
        metadata=SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32)),
        local_lengths=torch.full((rows,), 100, dtype=torch.int32),
        active_rows=torch.ones((rows,), dtype=torch.bool),
        is_producer=False,
        selected_out=sel_dst,
    )
    assert sel_out is sel_dst
    assert torch.equal(sel_dst, expected_remapped)


def test_dcp_gather_slot_validation_and_slot1_follower_reuse():
    """Verify PreparedAttention rejects invalid dcp_gather_slot values and persistent 2-tile
    follower reuse honors dcp_gather_slot=1."""
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention

    assert not hasattr(PreparedAttention, "dcp_recon_uses_dma")
    dummy_pool = SimpleNamespace(
        config=SimpleNamespace(
            text={"compress_ratios": [0, 0, 2, 2], "rms_norm_eps": 1e-6},
            source=lambda _layer: SimpleNamespace(layer=2),
        ),
        pages={"layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8)},
        window=lambda _layer, draft=False: torch.zeros((1, 132 * 528), dtype=torch.uint8),
    )
    meta_slot = _make_cpu_metadata([0, 1, 2, 3], [0, 1])
    for bad_slot in (2, -1, True):
        with pytest.raises(ValueError, match="dcp_gather_slot must be 0 or 1"):
            PreparedAttention(
                2,
                {},
                torch.zeros((4, 5120), dtype=torch.bfloat16),
                SimpleNamespace(),
                meta_slot,
                dummy_pool,
                None,
                mode="verify",
                world=3,
                session=None,
                name="bad_slot_test",
                workspace=None,
                dcp_gather_slot=bad_slot,
            )

    tile = 4
    rows = 2 * tile
    tile_scratch = torch.full((2, tile, 512), -7, dtype=torch.int32)
    slot_kv = [torch.full((1,), 10, dtype=torch.uint8), torch.full((1,), 20, dtype=torch.uint8)]
    written_by_tile: list[int] = []

    def _make_gather(slot_id: int):
        def _g(tile_gidx, cache, pt, *, request_ids=None, scratch_indices=None, dependencies=()):
            del tile_gidx, cache, pt, request_ids, dependencies
            written_by_tile.append(slot_id)
            assert scratch_indices.data_ptr() == tile_scratch[slot_id].data_ptr()
            scratch_indices.fill_(100 + slot_id)
            return slot_kv[slot_id], scratch_indices

        return _g

    src_seen: list[tuple[int, int]] = []
    fake_src = SimpleNamespace(
        row_shard_attention=False,
        dcp_mla_tile_rows=tile,
        dcp_gather_slot=1,
        dcp_tiled_persist_indices=True,
        dcp_tiled_follower_reuse=False,
        dcp_tile_scratch_indices=tile_scratch,
        dcp_kv_gather_tiles=(_make_gather(0), _make_gather(1)),
        dcp_latent_cache=None,
        mla_fused_q_rope=False,
        attention=lambda q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window: (
            src_seen.append((int(indexed[0].item()), int(indexed_indices[0, 0].item()))) or torch.zeros_like(q)
        ),
    )
    meta = SimpleNamespace(page_table=torch.zeros((1, 4), dtype=torch.int32))
    PreparedAttention._dcp_run_tiled_mla(
        fake_src,
        torch.zeros((rows, 4, 8), dtype=torch.bfloat16),
        torch.zeros((rows, 1), dtype=torch.int32),
        torch.ones((rows,), dtype=torch.int32),
        global_selected=torch.zeros((rows, 512), dtype=torch.int32),
        idx_len=torch.full((rows,), 512, dtype=torch.int32),
        metadata=meta,
        window_cache=None,
        layer_angles=None,
    )
    assert written_by_tile == [1, 0]
    assert src_seen == [(20, 101), (10, 100)]

    follower_seen: list[tuple[int, int]] = []
    fake_follower = SimpleNamespace(
        row_shard_attention=False,
        dcp_mla_tile_rows=tile,
        dcp_gather_slot=1,
        dcp_tiled_persist_indices=False,
        dcp_tiled_follower_reuse=True,
        dcp_tile_scratch_indices=tile_scratch,
        dcp_consumer_kv_views=(slot_kv[0], slot_kv[1]),
        dcp_latent_cache=None,
        mla_fused_q_rope=False,
        attention=lambda q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window: (
            follower_seen.append((int(indexed[0].item()), int(indexed_indices[0, 0].item()))) or torch.zeros_like(q)
        ),
    )
    PreparedAttention._dcp_run_tiled_mla(
        fake_follower,
        torch.zeros((rows, 4, 8), dtype=torch.bfloat16),
        torch.zeros((rows, 1), dtype=torch.int32),
        torch.ones((rows,), dtype=torch.int32),
        global_selected=torch.zeros((rows, 512), dtype=torch.int32),
        idx_len=torch.full((rows,), 512, dtype=torch.int32),
        metadata=meta,
        window_cache=None,
        layer_angles=None,
    )
    assert follower_seen == [(20, 101), (10, 100)]


def test_attention_dcp_window_metadata_and_recon_kv_validation():
    """Verify PreparedAttention handles L0/L1 (ratio=0) shared DCP window_metadata, rejects
    mismatched DCP window_metadata on both L0 and compressed layers, and guards dcp_recon_kv=None."""
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices, PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPContext, DCPShards

    meta = _make_cpu_metadata([0, 1, 2, 3], [0, 1])
    non_dcp_wm = AttentionIndices(
        meta,
        mode="verify",
        tokens=4,
        page_size=128 + 4,
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=1,
    )
    wrong_rank_wm = AttentionIndices(
        meta,
        mode="verify",
        tokens=4,
        page_size=128 + 4,
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=torch.tensor([2], dtype=torch.int64),
    )
    dcp_ctx = DCPContext(
        shards=DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=SimpleNamespace(max_rows=64, topk=512, record_bytes=288, device=torch.device("cpu")),
        topk_512=object(),
        topk_2048=object(),
        reduction_runtime=object(),
        coordinator=None,
    )
    good_dcp_wm = AttentionIndices(
        meta,
        mode="verify",
        tokens=4,
        page_size=128 + 4,
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=dcp_ctx.shards.index,
    )
    dummy_pool = SimpleNamespace(
        config=SimpleNamespace(
            text={"compress_ratios": [0, 0, 2, 2], "rms_norm_eps": 1e-6},
            source=lambda _layer: SimpleNamespace(layer=2),
        ),
        pages={"layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8)},
        window=lambda _layer, draft=False: torch.zeros((1, (128 + 4) * 528), dtype=torch.uint8),
    )
    dummy_scratch = SimpleNamespace(
        query=torch.zeros((4, 32, 192), dtype=torch.bfloat16),
        attended=torch.zeros((4, 32, 512), dtype=torch.bfloat16),
    )
    dummy_source = torch.zeros((4, 5120), dtype=torch.bfloat16)

    # 1. Layer 0 (ratio=0) accepts decoder's shared DCP window_metadata when dcp_context matches!
    class _StopAfterWindowMetadata(RuntimeError):
        pass

    class _SentinelWeights(dict):
        def __getitem__(self, key):
            if key == "q_b":
                raise _StopAfterWindowMetadata("passed window_metadata check")
            return super().__getitem__(key)

    with pytest.raises(_StopAfterWindowMetadata, match="passed window_metadata check"):
        PreparedAttention(
            0,
            _SentinelWeights(),
            dummy_source,
            dummy_scratch,
            meta,
            dummy_pool,
            None,
            mode="verify",
            world=3,
            session=None,
            name="l0_good_wm_test",
            workspace=None,
            window_metadata=good_dcp_wm,
            dcp_context=dcp_ctx,
        )

    # 2. Both L0 (ratio=0) and L2 (ratio=2) reject non-DCP / wrong-rank window_metadata under DCP,
    #    and non-DCP attention (dcp_context=None) rejects DCP window_metadata.
    for layer_idx in (0, 2):
        for bad_wm in (non_dcp_wm, wrong_rank_wm):
            with pytest.raises(ValueError, match="shared window indices must match"):
                PreparedAttention(
                    layer_idx,
                    {},
                    dummy_source,
                    dummy_scratch,
                    meta,
                    dummy_pool,
                    None,
                    mode="verify",
                    world=3,
                    session=None,
                    name=f"bad_wm_l{layer_idx}",
                    workspace=None,
                    window_metadata=bad_wm,
                    dcp_context=dcp_ctx,
                )
        with pytest.raises(ValueError, match="shared window indices must match"):
            PreparedAttention(
                layer_idx,
                {},
                dummy_source,
                dummy_scratch,
                meta,
                dummy_pool,
                None,
                mode="verify",
                world=3,
                session=None,
                name=f"non_dcp_rejects_dcp_wm_l{layer_idx}",
                workspace=None,
                window_metadata=good_dcp_wm,
                dcp_context=None,
            )

    # 3. Missing dcp_recon_kv raises explicit ValueError across all source & consumer recon helpers.
    fake_recon_attn = SimpleNamespace(
        dcp_prefill_recon=True,
        dcp_enabled=True,
        dcp_tiled_mla=False,
        dcp_latent_recon=SimpleNamespace(reconstruct_full=lambda *a, **k: None),
        dcp_index_recon=None,
        selectors=(),
        global_kv=None,
        ratio=2,
        half_tokens=2,
        dcp_latent_cache=None,
        row_shard_attention=True,
        _write_window_values=lambda *a, **k: None,
        _resolve_shard_mla_inputs=lambda *a, **k: (None, None, None, None, None, None),
    )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention.run_shard_mla_wo_source(
            fake_recon_attn,
            None,
            None,
            None,
            None,
            meta,
            None,
            indices=None,
            window_cache=None,
            half_idx=0,
            shard_rows=None,
            layer_angles=None,
            dcp_recon_kv=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention.run_shard_mla_only(
            fake_recon_attn,
            None,
            None,
            meta,
            None,
            indices=SimpleNamespace(window_slots=torch.zeros((4,), dtype=torch.int32)),
            window_cache=None,
            half_idx=0,
            shard_rows=None,
            layer_angles=None,
            dcp_recon_kv=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention.run_half(
            fake_recon_attn,
            None,
            meta,
            None,
            indices=None,
            window_cache=None,
            half_idx=0,
            dcp_recon_kv=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention.run_mla_wo_half(
            fake_recon_attn,
            (None, None, None, (None, None, None), None, None),
            meta,
            indices=None,
            half_idx=0,
            dcp_recon_kv=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention._run(
            fake_recon_attn,
            None,
            meta,
            (None, None, None),
            dcp_recon_kv=None,
        )
    fake_prefix_attn = SimpleNamespace(
        dcp_prefill_recon=True,
        dcp_latent_recon=SimpleNamespace(reconstruct_full=lambda *a, **k: None),
        dcp_index_recon=None,
        dcp_latent_cache=None,
        ratio=2,
        selectors=(),
        global_kv=None,
        index_side=None,
        mla_fused_q_rope=False,
        window_writer=lambda *a, **k: None,
        projections={
            "qkv_a": lambda x: torch.zeros((4, 2048), dtype=torch.bfloat16),
            "q_b": lambda x: torch.zeros((4, 32 * 512), dtype=torch.bfloat16),
        },
        query_norm=lambda x: x,
        kv_norm=lambda x: x,
        rotary=lambda q, a: q,
        init_window_cache=lambda m, d: torch.zeros((1,), dtype=torch.uint8),
        window_metadata=lambda m, replay_start=None: None,
        split_qkv_a=lambda x: (x[:, :1536], x[:, 1536:]),
        _project_q_and_window=lambda *a, **k: (
            torch.zeros((4, 32, 192), dtype=torch.bfloat16),
            torch.zeros((4, 512), dtype=torch.bfloat16),
            torch.zeros((4, 1536), dtype=torch.bfloat16),
        ),
    )
    with pytest.raises(ValueError, match="dcp_recon_kv must be provided"):
        PreparedAttention.run_prefix(
            fake_prefix_attn,
            torch.zeros((4, 5120), dtype=torch.bfloat16),
            meta,
            (None, None, None),
            indices=SimpleNamespace(
                angles={(False, 0): None, (True, 0): None, (True, 2): None},
                window_slots=torch.zeros((4,), dtype=torch.int32),
                compressed=lambda r: SimpleNamespace(slots=torch.zeros((4,), dtype=torch.int32)),
            ),
            window_cache=torch.zeros((1,), dtype=torch.uint8),
            dcp_recon_kv=None,
        )

    # 3b. Missing dcp_recon_index fails closed symmetrically across run_shard_mla_wo_source, run_prefix, and _run.
    dummy_recon_kv = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    fake_recon_attn.dcp_index_recon = SimpleNamespace(dst_shape=(2, 64 * 68))
    fake_prefix_attn.dcp_index_recon = SimpleNamespace(dst_shape=(2, 64 * 68))
    with pytest.raises(ValueError, match="dcp_recon_index must be provided"):
        PreparedAttention.run_shard_mla_wo_source(
            fake_recon_attn,
            None,
            None,
            None,
            None,
            meta,
            None,
            indices=None,
            window_cache=None,
            half_idx=0,
            shard_rows=None,
            layer_angles=None,
            dcp_recon_kv=dummy_recon_kv,
            dcp_recon_index=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_index must be provided"):
        PreparedAttention.run_prefix(
            fake_prefix_attn,
            torch.zeros((4, 5120), dtype=torch.bfloat16),
            meta,
            (None, None, None),
            indices=SimpleNamespace(
                angles={(False, 0): None, (True, 0): None, (True, 2): None},
                window_slots=torch.zeros((4,), dtype=torch.int32),
                compressed=lambda r: SimpleNamespace(slots=torch.zeros((4,), dtype=torch.int32)),
            ),
            window_cache=torch.zeros((1,), dtype=torch.uint8),
            dcp_recon_kv=dummy_recon_kv,
            dcp_recon_index=None,
        )
    with pytest.raises(ValueError, match="dcp_recon_index must be provided"):
        PreparedAttention._run(
            fake_recon_attn,
            None,
            meta,
            (None, None, None),
            dcp_recon_kv=dummy_recon_kv,
            dcp_recon_index=None,
        )

    # 4. Asymmetric rank_row_splits under RSA + DCP fail closed in PreparedAttention.__init__.
    with pytest.raises(ValueError, match="uniform rank_row_splits"):
        PreparedAttention(
            2,
            {},
            torch.zeros((16, 5120), dtype=torch.bfloat16),
            dummy_scratch,
            _make_cpu_metadata(list(range(16)), [0, 1]),
            dummy_pool,
            None,
            mode="prefill",
            world=3,
            session=None,
            name="rsa_asym_dcp_reject",
            workspace=None,
            pipelined_mode="full",
            shard_tokens=4,
            rank_row_splits=(4, 2, 2),
            replicated_weights={
                "q_b_full": object(),
                "output_full": object(),
                "sink_full": torch.zeros((64,), dtype=torch.float32),
            },
            dcp_context=dcp_ctx,
        )


def test_dcp_follower_mla_kv_view_uses_scratch_view_contract(monkeypatch):
    """Follower MLA KV views route through kv_gather.scratch_view -> as_compressed_mla_kv_view."""
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        DCP_GATHER_INDEXED_PAGE_SIZE,
        DCP_TOPK,
        NVFP4_LATENT_RECORD_BYTES,
    )

    calls: list[tuple[str, object]] = []
    sentinel_scratch = torch.empty((4, DCP_TOPK, NVFP4_LATENT_RECORD_BYTES), dtype=torch.uint8)
    sentinel_view = sentinel_scratch.view(4 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES)

    class _CudaLikeKVGather:
        device = SimpleNamespace(type="cuda")

        def scratch_view(self, rows: int, *, slot: int):
            calls.append(("scratch_view", (rows, slot)))
            return sentinel_scratch

    def _fake_as_view(scratch_view, *, indexed_page_size):
        calls.append(("as_compressed_mla_kv_view", (scratch_view is sentinel_scratch, indexed_page_size)))
        return sentinel_view

    monkeypatch.setattr(ds41_attn, "as_compressed_mla_kv_view", _fake_as_view)
    out = ds41_attn._dcp_follower_mla_kv_view(_CudaLikeKVGather(), 4, slot=1, device=torch.device("cpu"))
    assert out is sentinel_view
    assert calls == [
        ("scratch_view", (4, 1)),
        ("as_compressed_mla_kv_view", (True, DCP_GATHER_INDEXED_PAGE_SIZE)),
    ]

    cpu_out = ds41_attn._dcp_follower_mla_kv_view(
        SimpleNamespace(device=torch.device("cpu")),
        4,
        slot=0,
        device=torch.device("cpu"),
    )
    assert cpu_out.shape == (4 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES)
    assert cpu_out.dtype == torch.uint8


def test_dcp_candidate_producer_force_newest_rows_fail_closed():
    """DCP candidate-producer layers fail closed with ValueError on ratio != 1 or missing force_newest_rows."""
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices, PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPContext, DCPShards

    meta = _make_cpu_metadata([0, 1, 2, 3], [0, 1])
    dcp_ctx = DCPContext(
        shards=DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=SimpleNamespace(max_rows=64),
        topk_512=None,
        topk_2048=None,
        reduction_runtime=None,
        coordinator=None,
    )
    dummy_scratch = SimpleNamespace(
        query=torch.zeros((4, 32, 192), dtype=torch.bfloat16),
        attended=torch.zeros((4, 32, 512), dtype=torch.bfloat16),
    )
    dummy_source = torch.zeros((4, 5120), dtype=torch.bfloat16)

    # 1. PreparedAttention.__init__ rejects ratio != 1 on a DCP candidate-producer layer.
    wm_r2 = AttentionIndices(
        meta,
        mode="verify",
        tokens=4,
        page_size=128 + 4,
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=dcp_ctx.shards.index,
    )
    assert wm_r2.force_newest_rows is None
    pool_r2_prod = SimpleNamespace(
        config=SimpleNamespace(
            text={"compress_ratios": [0, 0, 2], "candidate_source_layer_id": 2, "rms_norm_eps": 1e-6},
            source=lambda _layer: SimpleNamespace(layer=2),
        ),
        pages={"layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8)},
        window=lambda _layer, draft=False: torch.zeros((1, (128 + 4) * 528), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="requires ratio == 1"):
        PreparedAttention(
            2,
            {"index_q": object()},
            dummy_source,
            dummy_scratch,
            meta,
            pool_r2_prod,
            None,
            mode="verify",
            world=3,
            session=None,
            name="dcp_prod_bad_ratio",
            workspace=None,
            window_metadata=wm_r2,
            dcp_context=dcp_ctx,
        )

    # 2. PreparedAttention.__init__ rejects missing window_metadata.force_newest_rows on a ratio=1 producer.
    wm_r1 = AttentionIndices(
        meta,
        mode="verify",
        tokens=4,
        page_size=128 + 4,
        width=128,
        ratios=(1,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=dcp_ctx.shards.index,
    )
    wm_r1.force_newest_rows = None
    pool_r1_prod = SimpleNamespace(
        config=SimpleNamespace(
            text={"compress_ratios": [0, 0, 1], "candidate_source_layer_id": 2, "rms_norm_eps": 1e-6},
            source=lambda _layer: SimpleNamespace(layer=2),
        ),
        pages={"layer2.latent_page": torch.zeros((2, 128 * 288), dtype=torch.uint8)},
        window=lambda _layer, draft=False: torch.zeros((1, (128 + 4) * 528), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="requires window_metadata\\.force_newest_rows"):
        PreparedAttention(
            2,
            {"index_q": object()},
            dummy_source,
            dummy_scratch,
            meta,
            pool_r1_prod,
            None,
            mode="verify",
            world=3,
            session=None,
            name="dcp_prod_missing_wm_fnr",
            workspace=None,
            window_metadata=wm_r1,
            dcp_context=dcp_ctx,
        )

    # 3. run_prefix and _run fail closed with ValueError when indices.force_newest_rows is None.
    fake_geom = SimpleNamespace(
        slots=torch.zeros((4,), dtype=torch.int32),
        lengths=torch.full((4,), 4, dtype=torch.int32),
        index_lengths=torch.full((4,), 4, dtype=torch.int32),
        active_width=torch.tensor([4], dtype=torch.int32),
    )
    fake_indices = SimpleNamespace(
        angles={(False, 0): None, (True, 0): None, (True, 1): None},
        window_slots=torch.zeros((4,), dtype=torch.int32),
        window_indices=torch.zeros((4, 128), dtype=torch.int32),
        window_lengths=torch.ones((4,), dtype=torch.int32),
        compressed=lambda r: fake_geom,
        force_newest_rows=None,
    )
    common_attn_attrs = dict(
        layer=20,
        candidate_source=20,
        is_candidate_producer=True,
        uses_candidates=False,
        dcp_enabled=True,
        dcp_prefill_recon=False,
        dcp_tiled_mla=False,
        dcp_consumer_kv_view=None,
        dcp_latent_recon=None,
        dcp_index_recon=None,
        dcp_latent_cache=None,
        ratio=1,
        selectors=(object(),),
        indexer_query_rows=4,
        index_query_uses_norm_quant=False,
        global_kv=None,
        index_side=None,
        concurrent_query=None,
        fused_qkv_norm_rope=False,
        split_k_norm=False,
        norm_quant=None,
        use_compressed_rope=True,
        dfly_indexed=False,
        mode="verify",
        mla_fused_q_rope=False,
        row_shard_attention=False,
        owns_window_metadata=False,
        shard_rows=None,
        tokens=4,
        angles=SimpleNamespace(apply=lambda v, a: None),
        window_norm=lambda x: x,
        window_writer=lambda *a, **k: None,
        projections={"qkv_a": lambda x: torch.zeros((4, 2048), dtype=torch.bfloat16)},
        query_norm=lambda x: x,
        kv_norm=lambda x: x,
        rotary=lambda q, a: q,
        init_window_cache=lambda m, d: torch.zeros((1,), dtype=torch.uint8),
        window_metadata=lambda m, replay_start=None: fake_indices,
        _project_q_b_with_rope=lambda *a, **k: torch.zeros((4, 32, 192), dtype=torch.bfloat16),
        _project_index_q_with_rope=lambda *a, **k: torch.zeros((4, 32, 128), dtype=torch.bfloat16),
        index_weight=lambda x: torch.zeros((4, 32), dtype=torch.bfloat16),
    )
    fake_prefix = SimpleNamespace(**common_attn_attrs)
    with pytest.raises(ValueError, match="requires indices\\.force_newest_rows"):
        PreparedAttention.run_prefix(
            fake_prefix,
            dummy_source,
            meta,
            (None, None, None),
            indices=fake_indices,
            window_cache=torch.zeros((1,), dtype=torch.uint8),
        )

    fake_run = SimpleNamespace(**common_attn_attrs)
    with pytest.raises(ValueError, match="requires indices\\.force_newest_rows"):
        PreparedAttention._run(
            fake_run,
            dummy_source,
            meta,
            (None, None, None),
            indices=fake_indices,
            window_cache=torch.zeros((1,), dtype=torch.uint8),
        )


@pytest.mark.parametrize("ratios", [(2,), (1, 2), ()])
@pytest.mark.parametrize("dcp_degree", [2, 3])
def test_attention_indices_dcp_fused_decode_prologue_cuda_parity(ratios: tuple[int, ...], dcp_degree: int):
    """CUDA parity: fuse_decode_prologue=True matches False (force_newest_rows gated on 1 in ratios)."""
    if not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"):
        pytest.skip("requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices

    dev = torch.device("cuda:0")
    positions = [14, 15, 16, 17, 47, 48, 382, 383, 384, 385, -1]
    page_table = [7, 13, 21]
    tokens = len(positions)
    blocks = len(page_table)
    pos_t = torch.tensor(positions, dtype=torch.int64, device=dev)
    pt_t = torch.tensor([page_table], dtype=torch.int32, device=dev)
    meta = Metadata(
        token_ids=torch.zeros((tokens,), dtype=torch.int64, device=dev),
        positions=pos_t,
        requests=torch.zeros((tokens,), dtype=torch.int64, device=dev),
        starts=torch.tensor([14], dtype=torch.int64, device=dev),
        lengths=torch.tensor([tokens - 1], dtype=torch.int64, device=dev),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=dev),
        page_table=pt_t,
        token_page_table=pt_t.expand(tokens, blocks).contiguous(),
        state_rows=torch.zeros((1,), dtype=torch.int64, device=dev),
        sample_indices=torch.arange(tokens, dtype=torch.int64, device=dev),
        max_query_tokens=tokens,
        live_counts=torch.tensor([tokens], dtype=torch.int64, device=dev),
    )

    for rank in range(dcp_degree):
        rank_t = torch.tensor([rank], dtype=torch.int64, device=dev)
        fused = AttentionIndices(
            meta,
            mode="verify",
            tokens=tokens,
            page_size=128 + tokens,
            width=128,
            ratios=ratios,
            fuse_decode_prologue=True,
            dcp_degree=dcp_degree,
            dcp_rank=rank_t,
        )
        unfused = AttentionIndices(
            meta,
            mode="verify",
            tokens=tokens,
            page_size=128 + tokens,
            width=128,
            ratios=ratios,
            fuse_decode_prologue=False,
            dcp_degree=dcp_degree,
            dcp_rank=rank_t,
        )
        out_f = fused(meta)
        out_u = unfused(meta)
        if 1 in ratios:
            assert out_f.force_newest_rows is not None
            assert torch.equal(out_f.force_newest_rows, out_u.force_newest_rows)
        else:
            assert out_f.force_newest_rows is None
            assert out_u.force_newest_rows is None
        assert torch.equal(out_f.window_slots, out_u.window_slots)
        assert torch.equal(out_f.window_lengths, out_u.window_lengths)
        assert torch.equal(out_f.window_indices, out_u.window_indices)
        assert torch.equal(out_f.position, out_u.position)
        for r in ratios:
            gf = out_f.compressed(r)
            gu = out_u.compressed(r)
            assert torch.equal(gf.slots, gu.slots)
            assert torch.equal(gf.lengths, gu.lengths)
            assert torch.equal(gf.index_lengths, gu.index_lengths)
            assert torch.equal(gf.active_width, gu.active_width)
            assert torch.equal(gf.position, gu.position)


# ---------------------------------------------------------------------------
# 6. Staged-Compile & Decoder PreparedLayer DCP Behavioral Tests
# ---------------------------------------------------------------------------


def test_staged_geometry_layout_packs_and_unpacks_force_newest_rows():
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _GeometryLayout,
        _pack_geometry,
        _unpack_geometry,
    )

    positions = [14, 15, 16, 17, 18, 19]
    page_table = [3, 7]
    meta = _make_cpu_metadata(positions, page_table)
    dev = torch.device("cpu")

    # 1) DCP=3 with ratios=(1, 2): has_force_newest_rows=True and exact tensor round-trip.
    wm_dcp = AttentionIndices(
        meta,
        mode="verify",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(1, 2),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=torch.tensor([1], dtype=torch.int64),
    )
    geom_in = wm_dcp(meta)
    layout_dcp = _GeometryLayout.from_window_metadata(
        wm_dcp, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_dcp.has_force_newest_rows is True
    specs = layout_dcp.specs()
    assert len(specs) == layout_dcp.tensor_count
    assert specs[-1].shape == (len(positions),)
    assert specs[-1].dtype == torch.int32

    packed = _pack_geometry(geom_in, None, layout_dcp)
    assert len(packed) == layout_dcp.tensor_count
    geom_out, img_out, next_pos = _unpack_geometry(packed, 0, layout_dcp)
    assert img_out is None
    assert next_pos == len(packed)
    assert geom_out.force_newest_rows is not None
    assert torch.equal(geom_out.force_newest_rows, geom_in.force_newest_rows)
    assert geom_out.force_newest_rows.tolist() == [0, 0, 1, 1, 1, 1]

    # 2) DCP=3 encoder-only (ratios=(2,), no ratio=1): has_force_newest_rows=False and force_newest_rows=None.
    wm_enc = AttentionIndices(
        meta,
        mode="prefill",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(2,),
        fuse_decode_prologue=False,
        dcp_degree=3,
        dcp_rank=torch.tensor([1], dtype=torch.int64),
    )
    assert wm_enc.force_newest_rows is None
    assert wm_enc(meta).force_newest_rows is None
    layout_enc = _GeometryLayout.from_window_metadata(
        wm_enc, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_enc.has_force_newest_rows is False

    # 3) Non-DCP (dcp_degree=1) with ratios=(1, 2): has_force_newest_rows=False and unpacked is None.
    wm_std = AttentionIndices(
        meta,
        mode="verify",
        tokens=len(positions),
        page_size=128 + len(positions),
        width=128,
        ratios=(1, 2),
        fuse_decode_prologue=False,
        dcp_degree=1,
    )
    geom_std = wm_std(meta)
    layout_std = _GeometryLayout.from_window_metadata(
        wm_std, tokens=len(positions), has_image_mask=False, device=dev,
    )
    assert layout_std.has_force_newest_rows is False
    packed_std = _pack_geometry(geom_std, None, layout_std)
    geom_std_out, _, _ = _unpack_geometry(packed_std, 0, layout_std)
    assert geom_std_out.force_newest_rows is None


def test_staged_attention_sig_and_row_shard_sel_rows():
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _RowShardCarryLayout,
        _attention_sig,
        _rs_sel_rows,
    )

    def _mk_attn(*, dcp_enabled: bool, slot: int):
        return SimpleNamespace(
            mode="decode",
            ratio=1,
            window_page_size=128,
            global_kv=None,
            selectors=(),
            is_candidate_producer=False,
            uses_candidates=True,
            indexer_query_rows=512,
            dedup_map_indexed=False,
            mla_uses_request_page_table=False,
            mla_fuses_mxfp8_wo=False,
            mla_fused_q_rope=False,
            external_tail=True,
            split_swa_h24=False,
            concurrent_query=None,
            use_attn_micro_tiling=False,
            output_projection=None,
            dcp_enabled=dcp_enabled,
            dcp_gather_slot=slot,
        )

    a_off_0 = _mk_attn(dcp_enabled=False, slot=0)
    a_off_1 = _mk_attn(dcp_enabled=False, slot=1)
    a_on_0 = _mk_attn(dcp_enabled=True, slot=0)
    a_on_1 = _mk_attn(dcp_enabled=True, slot=1)

    assert _attention_sig(a_off_0) == _attention_sig(a_off_1)
    assert _attention_sig(a_off_0) != _attention_sig(a_on_0)
    assert _attention_sig(a_on_0) != _attention_sig(a_on_1)
    assert _attention_sig(a_on_0)[-2:] == (True, 0)
    assert _attention_sig(a_on_1)[-2:] == (True, 1)

    carry = _RowShardCarryLayout(
        shard_tokens=3072,
        half_tokens=9216,
        world_size=3,
        hidden=5120,
        uses_non_zero_copy_paced=False,
        device=torch.device("cpu"),
    )
    dec_std = SimpleNamespace(dcp_context=None, layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=False)),))
    dec_dcp_ctx = SimpleNamespace(dcp_context=object(), layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=False)),))
    dec_dcp_layer = SimpleNamespace(dcp_context=None, layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=True)),))
    dec_recon = SimpleNamespace(
        dcp_context=object(),
        layers=(SimpleNamespace(attention=SimpleNamespace(dcp_enabled=True, dcp_prefill_recon=True)),),
    )

    assert _rs_sel_rows(dec_std, carry) == 3072
    assert _rs_sel_rows(dec_dcp_ctx, carry) == 9216
    assert _rs_sel_rows(dec_dcp_layer, carry) == 9216
    assert _rs_sel_rows(dec_recon, carry) == 3072


def test_staged_dcp_recon_kv_and_idx_plumbing():
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _CarryLayout,
        _GeometryLayout,
        _MetadataLayout,
        _RowShardCarryLayout,
        _RowShardLayerStage,
        _StandardLayerStage,
    )

    dev = torch.device("cpu")
    tokens = 4
    cl = _CarryLayout(
        tokens=tokens,
        hidden=8,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=None,
        device=dev,
    )
    ml = _MetadataLayout(
        tokens=tokens,
        rows=1,
        blocks=4,
        samples=1,
        max_query_tokens=4,
        has_rotary_positions=False,
        has_steering_scale=False,
        device=dev,
    )
    gl = _GeometryLayout(
        tokens=tokens,
        width=4,
        window_page_size=128,
        ratio_ids=(),
        packed_angle_keys=(),
        alias_r1_to_r0=False,
        angles_realized=False,
        has_image_mask=False,
        device=dev,
        has_force_newest_rows=False,
    )

    captured = {}

    class _SpyLayer:
        def __init__(self, ratio: int, latent_pages: int):
            self.attention = SimpleNamespace(
                dcp_prefill_recon=True,
                dcp_recon_latent_pages=latent_pages,
                ratio=ratio,
            )

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            del metadata, indices
            captured["kw"] = kw
            return incoming, pre_mix, None, selection

    kv_buf = torch.zeros((12, 64 * 288), dtype=torch.uint8)
    idx_buf = torch.zeros((6, 128 * 68), dtype=torch.uint8)

    for ratio, latent_pages, expect_idx in ((1, 8, True), (2, 12, False)):
        captured.clear()
        stage = _StandardLayerStage(
            _SpyLayer(ratio, latent_pages),
            carry_layout=cl,
            meta_layout=ml,
            geom_layout=gl,
            in_mode="single",
            out_mode="single",
            has_selection=False,
            has_candidates=False,
            has_staging=False,
            has_mma_pads_slot=False,
            mma_pads_const=None,
            mma_pads_count=0,
            has_dcp_recon_kv_slot=True,
            has_dcp_recon_idx_slot=True,
            is_aux=False,
            is_deferred_aux=False,
            fused_feedback=False,
            has_suffix_live=False,
            is_verify_r2_comp=False,
            has_engram_proj_in=False,
            has_engram_s1_in=False,
            has_engram_s1_out=False,
            has_engram_proj_out=False,
        )
        args = [
            *cl.allocate(dev),
            *cl.allocate(dev),
            *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in ml.specs()],
            *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in gl.specs()],
            kv_buf,
            idx_buf,
        ]
        stage(*args)
        assert captured["kw"]["dcp_recon_kv"].shape == (latent_pages, 64 * 288)
        if expect_idx:
            assert captured["kw"]["dcp_recon_index"] is idx_buf
        else:
            assert "dcp_recon_index" not in captured["kw"]

    rs_cl = _RowShardCarryLayout(
        shard_tokens=2, half_tokens=6, world_size=3, hidden=8, uses_non_zero_copy_paced=False, device=dev
    )
    captured.clear()
    rs_stage = _RowShardLayerStage(
        _SpyLayer(1, 8),
        bound_wg=None,
        prev_cr_mlp_1a=None,
        prev_cr_mlp_1b=None,
        rs_carry_layout=rs_cl,
        meta_layout=ml,
        geom_layout=gl,
        shard_layout=None,
        in_mode="rs_two",
        out_mode="rs_two",
        prev_defer_mlp_b=False,
        prev_pace_mlp_b=False,
        prev_pace_mlp_b_zero_copy=False,
        has_wg=False,
        wg_has_woa_slots=False,
        has_next_wg=False,
        has_early_woa_in=False,
        cur_woa_waited=False,
        early_woa_out=False,
        eng_l1_layout=None,
        has_dcp_recon_kv=True,
        has_dcp_recon_idx=True,
    )
    rs_args = [
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in rs_cl.specs()],
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in ml.specs()],
        *[torch.zeros(s.shape, dtype=s.dtype, device=dev) for s in gl.specs()],
        torch.zeros((2, 512), dtype=torch.int32),
        torch.zeros((2, 512), dtype=torch.int32),
        kv_buf,
        idx_buf,
    ]
    rs_stage(*rs_args)
    assert captured["kw"]["dcp_recon_kv"].shape == (8, 64 * 288)
    assert captured["kw"]["dcp_recon_index"] is idx_buf


def test_suffix128_tiled_follower_gather_reuse_and_fallback():
    """Verify suffix128 persists non-identity contiguous-packed scratch_indices in DCPContext
    slots (0, 1) on source layers (L20/24/28/32/36) and reads them directly on followers."""
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCP_PREFILL_TILE_ROWS
    from hyperflare_recipes.recipes.deepseek41.staged import _attention_sig

    slot_views = (
        torch.full((64 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES), 0x11, dtype=torch.uint8),
        torch.full((64 * 8, DCP_GATHER_INDEXED_PAGE_SIZE * NVFP4_LATENT_RECORD_BYTES), 0x22, dtype=torch.uint8),
    )

    def _run_l20_l39(tokens: int) -> tuple[int, list[tuple[int, int, torch.Tensor, torch.Tensor]]]:
        tile = dcp_tile_rows(tokens, DCP_PREFILL_TILE_ROWS)
        gather_count = 0
        mla_calls: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        source_layers = {20, 24, 28, 32, 36}
        persistent_tile_idx = torch.full((2, tile, 512), -99, dtype=torch.int32)
        global_selected = torch.randint(-1, 500, (tokens, 512), dtype=torch.int32)
        query_block = torch.zeros((tokens, 4, 8), dtype=torch.bfloat16)
        win_idx = torch.zeros((tokens, 1), dtype=torch.int32)
        win_len = torch.ones((tokens,), dtype=torch.int32)
        idx_len = torch.full((tokens,), 512, dtype=torch.int32)
        metadata = SimpleNamespace(
            page_table=torch.zeros((1, 4), dtype=torch.int32),
            requests=torch.zeros((tokens,), dtype=torch.int32),
        )
        can_persist = tokens <= 2 * tile
        persist_views = (persistent_tile_idx[0], persistent_tile_idx[1]) if can_persist else None

        for layer_idx in range(20, 40):
            is_source = layer_idx in source_layers
            reuse = (not is_source) and can_persist
            layer_seed = layer_idx * 1000

            def _make_gather(slot: int, _seed: int = layer_seed):
                def _gather(gidx, cache, pt, *, request_ids=None, scratch_indices=None, dependencies=()):
                    del cache, pt, request_ids, dependencies
                    nonlocal gather_count
                    gather_count += 1
                    remapped = torch.where(
                        gidx >= 0,
                        (torch.arange(tile * 512, dtype=torch.int32).flip(0).view(tile, 512) + _seed) % (tile * 512),
                        -1,
                    )
                    if scratch_indices is not None:
                        scratch_indices.copy_(remapped)
                        return slot_views[slot], scratch_indices
                    return slot_views[slot], remapped

                return _gather

            def _make_attn(l_idx: int):
                def _attn(q, wi, wl, *, indexed, indexed_indices, indexed_lengths, page_table, window):
                    del wi, wl, indexed_lengths, page_table, window
                    mla_calls.append((l_idx, int(q.shape[0]), indexed, indexed_indices.clone()))
                    return torch.zeros_like(q)

                return _attn

            fake_attn = SimpleNamespace(
                dcp_mla_tile_rows=tile,
                dcp_gather_slot=0,
                dcp_tiled_persist_indices=is_source and can_persist,
                dcp_tiled_follower_reuse=reuse,
                dcp_tile_scratch_indices=persist_views,
                dcp_consumer_kv_views=slot_views,
                dcp_kv_gather_tiles=() if reuse else (_make_gather(0), _make_gather(1)),
                dcp_latent_cache=None,
                row_shard_attention=False,
                mla_fused_q_rope=False,
                attention=_make_attn(layer_idx),
            )
            out = PreparedAttention._dcp_run_tiled_mla(
                fake_attn,
                query_block,
                win_idx,
                win_len,
                global_selected=global_selected,
                idx_len=idx_len,
                metadata=metadata,
                window_cache=None,
                layer_angles=None,
            )
            assert out.shape == query_block.shape
        return gather_count, mla_calls

    gathers_128, calls_128 = _run_l20_l39(128)
    assert gathers_128 == 10
    assert len(calls_128) == 20 * 2
    for group_idx in range(5):
        base = group_idx * 4 * 2
        src_t0_kv, src_t0_idx = calls_128[base][2], calls_128[base][3]
        src_t1_kv, src_t1_idx = calls_128[base + 1][2], calls_128[base + 1][3]
        for follower_off in (1, 2, 3):
            assert calls_128[base + follower_off * 2][2] is src_t0_kv
            assert torch.equal(calls_128[base + follower_off * 2][3], src_t0_idx)
            assert calls_128[base + follower_off * 2 + 1][2] is src_t1_kv
            assert torch.equal(calls_128[base + follower_off * 2 + 1][3], src_t1_idx)
    assert not torch.equal(calls_128[0][3], calls_128[8][3])

    sig_src = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=True, dcp_tiled_follower_reuse=False))
    sig_fol = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=False, dcp_tiled_follower_reuse=True))
    sig_std = _attention_sig(SimpleNamespace(dcp_tiled_persist_indices=False, dcp_tiled_follower_reuse=False))
    assert len({sig_src, sig_fol, sig_std}) == 3

    gathers_192, calls_192 = _run_l20_l39(192)
    assert gathers_192 == 20 * 3
    assert len(calls_192) == 20 * 3


def test_disjoint_sm_p2p_recon_unlocks_prefill_dma_overlap():
    """Behavioral verification of PreparedLayer row-sharded prefill DMA overlap:
    executes PreparedLayer.__call__ with spy collectives across dynamic SM-P2P DCP recon
    and non-DCP, verifying actual scheduling order and dependency tuples (no source-text
    assertions), plus _attention_sig and _forward_factories binding."""
    import inspect

    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_boot
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder, PreparedLayer, RouterScratch
    from hyperflare_recipes.recipes.deepseek41.staged import _attention_sig

    # Optional flashinfer#580 check when installed (stays green on stock flashinfer@main CPU CI).
    try:
        from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
    except ImportError:
        PCIeDCPKVReconstruct = None
    if PCIeDCPKVReconstruct is not None:
        assert PCIeDCPKVReconstruct.USES_DMA_COPY is False

    # Confirm _forward_factories forwards dcp_context into PreparedDecoder.__init__ cleanly.
    sentinel_ctx = object()
    target_factory, _ = ds41_boot._forward_factories("bf16", vision=None, dcp_context=sentinel_ctx)
    assert target_factory.keywords["dcp_context"] is sentinel_ctx
    inspect.signature(PreparedDecoder.__init__).bind_partial(None, **target_factory.keywords)

    def _run_layer(*, dcp_prefill_recon: bool):
        world, st, hidden, top_k = 3, 4, 16, 2
        half = world * st
        tokens = 2 * half
        events: list[str] = []
        kv_gather_deps: dict[str, tuple] = {}
        mla_source_kwargs: dict[int, dict] = {}
        att_outputs: dict[int, torch.Tensor] = {}

        class _SpyCollective:
            def __init__(self, tag, fn):
                self.tag = tag
                self.fn = fn

            def start(self, source, *, dependencies=(), anchors=()):
                del dependencies, anchors
                events.append(f"{self.tag}.start")
                return SimpleNamespace(source=source, output=self.fn(source))

            def finish(self, pending, dependency):
                del dependency
                events.append(f"{self.tag}.finish")
                return pending.output

        class _SpySyncGather:
            single = False

            def __init__(self, tag):
                self.tag = tag

            def __call__(self, source, *, dependencies=()):
                events.append(self.tag)
                kv_gather_deps[self.tag] = tuple(dependencies)
                return source.repeat(1, world)

        layer = PreparedLayer.__new__(PreparedLayer)
        layer.row_shard_dma = True
        layer.row_shard_attention = True
        layer.pipelined_attn_hc = False
        layer.pipelined_attn = "mla_wo"
        layer.p2p_kv_gather = True
        layer.kv_split_gather = False
        layer.defer_ffna_behind_kvb = False
        layer.world_size = world
        layer.defer_mlp_b = False
        layer.half_tokens = half
        layer.shard_tokens = st
        layer.shard_rows_a = torch.arange(0, st, dtype=torch.int64)
        layer.shard_rows_b = torch.arange(half, half + st, dtype=torch.int64)
        layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
        layer.shard_offset_b = torch.tensor([half], dtype=torch.int32)
        layer.engram = None
        layer.has_image_mask = False
        layer.attn_quantizer_plan = None
        layer.ffn_quantizer_plan = None
        layer.ffn_local_shapes = None
        layer.ffn_meta_scale_cols = 0
        layer.attn_gather_0 = layer.attn_gather_1 = None
        layer.cr_attn_gather_0 = layer.cr_attn_gather_1 = None
        layer.att_reduce_0 = layer.att_reduce_1 = None
        layer.cr_att_0 = layer.cr_att_1 = None
        layer.cr_kv_gather_0 = layer.cr_kv_gather_1 = None
        layer.kv_gather_0 = _SpySyncGather("kv_gather_0")
        layer.kv_gather_1 = _SpySyncGather("kv_gather_1")
        layer.kv_uses_separate_dma = False
        layer.wg_decouple_wob = False
        layer.dsa_r2_hoist_kva = False
        layer.defer_cr_mlp1_include_compressors = False

        hc_call = [0]

        def _attn_hc(*args, **kwargs):
            del args, kwargs
            tag = "A" if hc_call[0] == 0 else "B"
            hc_call[0] += 1
            events.append(f"attn_hc_{tag}")
            return (
                torch.zeros((st, 4, hidden), dtype=torch.bfloat16),
                torch.zeros((st, 4), dtype=torch.float32),
                torch.zeros((st, 4, 4), dtype=torch.float32),
                torch.full((st, hidden), 1.0 if tag == "A" else 2.0, dtype=torch.bfloat16),
            )

        def _mla_wo_local(norm_sh, *, indices, shard_rows, **kw):
            del norm_sh, indices, kw
            tag = "A" if int(shard_rows[0].item()) == 0 else "B"
            events.append(f"mla_wo_local_{tag}")
            return (
                torch.zeros((st, 4, 8), dtype=torch.bfloat16),
                torch.zeros((st, 512), dtype=torch.bfloat16),
                torch.zeros((st, 4, 8), dtype=torch.bfloat16),
                torch.zeros((st, 4), dtype=torch.bfloat16),
                None,
            )

        def _mla_wo_source(q_sh, kv_full, iq, iw, meta, sel, *, half_idx, **kw):
            del q_sh, kv_full, iq, iw, meta, sel
            events.append(f"mla_wo_source_{half_idx}")
            mla_source_kwargs[half_idx] = dict(kw)
            after_fn = kw.get("after_recon_fn")
            if after_fn is not None:
                after_fn(torch.zeros((1,), dtype=torch.uint8))
            att_out = torch.full((st, hidden), 3.0 if half_idx == 0 else 4.0, dtype=torch.bfloat16)
            att_outputs[half_idx] = att_out
            return att_out, None

        layer.attention_hc = _attn_hc
        layer.attention = SimpleNamespace(
            mode="prefill",
            dcp_prefill_recon=dcp_prefill_recon,
            dcp_index_recon=None,
            global_kv=SimpleNamespace(compressor=SimpleNamespace(init_pending=lambda m, d: None)),
            index_side=None,
            init_window_cache=lambda metadata, dev: "wc",
            run_shard_mla_wo_local=_mla_wo_local,
            run_shard_mla_wo_source=_mla_wo_source,
            commit=lambda lengths, records, metadata: events.append("attn_commit"),
        )
        layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
        layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 8), dtype=torch.float32)
        layer.router = lambda logits, **kw: RouterScratch(
            torch.zeros((logits.shape[0], top_k), dtype=torch.float32),
            torch.zeros((logits.shape[0], top_k), dtype=torch.int32),
            torch.ones((logits.shape[0], top_k), dtype=torch.float32),
        )
        layer.cr_ffn_vals_0 = _SpyCollective("ffn_vals_0", lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_0 = _SpyCollective("ffn_meta_0", lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_vals_1 = _SpyCollective("ffn_vals_1", lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_1 = _SpyCollective("ffn_meta_1", lambda sh: sh.repeat(world, 1))
        layer.experts = lambda vals, ids, weights, **kw: vals
        layer.shared = lambda vals, **kw: vals
        layer.cr_mlp_0 = _SpyCollective("mlp_rs_0", lambda full: full[:st].clone())
        layer.cr_mlp_1 = _SpyCollective("mlp_rs_1", lambda full: full[:st].clone())
        layer.post = lambda mlp_sh, res, post, comb: res

        metadata = Metadata.allocate(tokens, 1, 10, "cpu")
        metadata.live_counts[0] = tokens
        metadata.lengths[0] = tokens
        src_a = torch.zeros((st, 4, hidden), dtype=torch.bfloat16)
        src_b = torch.zeros((st, 4, hidden), dtype=torch.bfloat16)
        pm_a = torch.zeros((st, 4), dtype=torch.float32)
        pm_b = torch.zeros((st, 4), dtype=torch.float32)
        dcp_kv = torch.zeros((4, 64 * 288), dtype=torch.uint8) if dcp_prefill_recon else None
        layer(
            (src_a, src_b),
            (pm_a, pm_b),
            metadata,
            SimpleNamespace(),
            (None, None, None),
            dcp_recon_kv=dcp_kv,
        )
        return events, kv_gather_deps, mla_source_kwargs, att_outputs

    # 1. Dynamic SM-P2P recon: ffn_a overlaps freely BEFORE kv_gather_1, kv_gather_1 depends only
    #    on kv_a_dep (len=1), while Half-B keeps recon_deps=(att_a, kv_b_dep).
    ev_sm, deps_sm, kw_sm, att_sm = _run_layer(dcp_prefill_recon=True)
    assert ev_sm.index("ffn_vals_0.start") < ev_sm.index("kv_gather_1")
    assert len(deps_sm["kv_gather_1"]) == 1
    assert "recon_deps" in kw_sm[1] and kw_sm[1]["recon_deps"][0] is att_sm[0]
    assert "after_recon_fn" not in kw_sm[1]

    # 2. Non-DCP: no recon_deps or after_recon_fn, ffn_a runs before kv_gather_1, kv_gather_1 len=1.
    ev_std, deps_std, kw_std, _ = _run_layer(dcp_prefill_recon=False)
    assert ev_std.index("ffn_vals_0.start") < ev_std.index("kv_gather_1")
    assert len(deps_std["kv_gather_1"]) == 1
    assert "recon_deps" not in kw_std[1] and "after_recon_fn" not in kw_std[1]

    # 3. _attention_sig separates dynamic SM-P2P recon source vs follower vs non-DCP while keeping non-DCP slot-invariant.
    sig_dyn = _attention_sig(
        SimpleNamespace(
            global_kv=SimpleNamespace(compressor=None),
            dcp_prefill_recon=True,
            dcp_recon_latent_pages=24,
        )
    )
    sig_fol = _attention_sig(
        SimpleNamespace(
            global_kv=None,
            dcp_prefill_recon=True,
            dcp_recon_latent_pages=24,
        )
    )
    sig_non_dcp_0 = _attention_sig(SimpleNamespace(dcp_enabled=False, dcp_gather_slot=0))
    sig_non_dcp_1 = _attention_sig(SimpleNamespace(dcp_enabled=False, dcp_gather_slot=1))
    assert len({sig_dyn, sig_fol, sig_non_dcp_0}) == 3
    assert sig_non_dcp_0 == sig_non_dcp_1
    assert ds41_decoder.PreparedLayer is PreparedLayer


def test_decoder_dcp_slot_parity_clamped_max_gather_rows_and_l0_l2_shared_wm(monkeypatch):
    """Verify PreparedDecoder shares DCP window_metadata across L0 (ratio=0) and L2 (ratio=2)
    and clamps DCP_PREFILL_TILE_ROWS with dcp_context.max_gather_rows for slot parity."""
    from dataclasses import dataclass

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
    from hyperflare_recipes.recipes.deepseek41.dcp import DCPContext, DCPShards

    seen_layers: list[tuple[int, object, int]] = []
    accepted_attn_layers: list[int] = []

    class _StopAtQB(RuntimeError):
        pass

    class _StopWeights(dict):
        def __getitem__(self, key):
            if key == "q_b":
                raise _StopAtQB("accepted shared window_metadata")
            return super().__getitem__(key)

    class _SpyPreparedLayer:
        def __init__(
            self,
            index,
            layer_w,
            tables,
            layer_scratch,
            layer_meta,
            layer_pool,
            rotary,
            *args,
            window_metadata=None,
            dcp_context=None,
            dcp_gather_slot=0,
            **kwargs,
        ):
            del layer_w, tables, rotary, args, kwargs
            seen_layers.append((index, window_metadata, dcp_gather_slot))
            # Verify real PreparedAttention accepts PreparedDecoder's live shared DCP
            # window_metadata during __init__ (before window_metadata.functional()) on BOTH
            # L0 (ratio=0) and L2 (ratio=2).
            if index in (0, 2):
                with pytest.raises(_StopAtQB, match="accepted shared window_metadata"):
                    PreparedAttention(
                        index,
                        _StopWeights(),
                        layer_scratch.embedding,
                        layer_scratch,
                        layer_meta,
                        layer_pool,
                        None,
                        mode="prefill",
                        world=3,
                        session=None,
                        name=f"shared_wm_l{index}",
                        workspace=None,
                        window_metadata=window_metadata,
                        dcp_context=dcp_context,
                    )
                accepted_attn_layers.append(index)
            self.index = index
            self.window_metadata = window_metadata
            self.dcp_context = dcp_context
            self.dcp_gather_slot = dcp_gather_slot
            self.attention = SimpleNamespace(
                dcp_enabled=dcp_context is not None and index >= 2,
                dcp_prefill_recon=False,
                dcp_gather_slot=dcp_gather_slot,
            )

        def functional(self, **kw):
            del kw
            return self

    class _FakeBoundary:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def functional(self, **kw):
            del kw
            return self

    monkeypatch.setattr(ds41_decoder, "PreparedLayer", _SpyPreparedLayer)
    monkeypatch.setattr(ds41_decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(
        ds41_decoder,
        "PreparedTableRequests",
        lambda *a, **kw: SimpleNamespace(supports_split_publish=False, layer_ids=(), operations=()),
    )
    monkeypatch.setattr(ds41_decoder, "_link_fused_mhc_layers", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "configure_engram_side", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder.PreparedDecoder, "_prepare_head", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(ds41_decoder, "Rotary", lambda *a, **kw: SimpleNamespace(frequencies={False: None, True: None}))

    @dataclass(frozen=True)
    class _FakeLayerW:
        engram: object
        attention: dict

    tokens = 96
    # max_gather_rows=32 (< DCP_PREFILL_TILE_ROWS=64): dcp_tile_rows(96, 32) = 32 -> 3 tiles (odd flip!).
    # Without clamping to max_gather_rows, dcp_tile_rows(96, 64) = 48 -> 2 tiles (even -> wrong slot parity!).
    dcp_ctx = DCPContext(
        shards=DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=SimpleNamespace(max_rows=32, topk=512, record_bytes=288, device=torch.device("cpu")),
        topk_512=object(),
        topk_2048=object(),
        reduction_runtime=object(),
        coordinator=None,
    )
    meta = _make_cpu_metadata(list(range(tokens)), [0, 1])
    ratios = [0, 0, 2, 2, 2]
    layers = tuple(
        _FakeLayerW(engram=None, attention={"compressor": object(), "index_q": object()} if i == 2 else {})
        for i in range(len(ratios))
    )
    cfg = SimpleNamespace(
        decoder_start=4,
        sources=(SimpleNamespace(layer=2, ratio=2),),
        text={
            "compress_ratios": ratios,
            "rms_norm_eps": 1e-6,
            "kv_source_layer_ids": [2],
            "index_source_layer_ids": [2],
            "candidate_source_layer_id": 20,
            "vocab_size": 129280,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "qk_rope_head_dim": 64,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000.0,
        },
        source=lambda _l: SimpleNamespace(layer=2),
        draft=SimpleNamespace(target_layers=()),
    )
    weights = SimpleNamespace(
        config=cfg,
        draft=None,
        layers=layers,
        replicated_attention=None,
        shard=TensorParallelShard(0, 3),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        query=torch.zeros((tokens, 32, 192), dtype=torch.bfloat16),
        attended=torch.zeros((tokens, 32, 512), dtype=torch.bfloat16),
        local_logits=torch.zeros((tokens, 16), dtype=torch.float32),
        logits=torch.zeros((tokens, 16), dtype=torch.float32),
    )
    pool = SimpleNamespace(
        config=cfg,
        pages={"layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8)},
        window=lambda _layer, draft=False: torch.zeros((1, (128 + tokens) * 528), dtype=torch.uint8),
    )
    tables = SimpleNamespace(sources=(), prefetch_mailboxes=None)
    dec = ds41_decoder.PreparedDecoder(
        weights,
        tables,
        scratch,
        meta,
        pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="dcp_slot_parity_test",
        workspace=None,
        dcp_context=dcp_ctx,
    )
    assert len(seen_layers) == 5
    # L0/L1 get slot 0 (ratio==0), then tiled L2/L3/L4 with 3 tiles/layer alternate 0 -> 1 -> 0!
    assert [slot for _, _, slot in seen_layers] == [0, 0, 0, 1, 0]
    # L0 (ratio=0) and L2 (ratio=2) receive the exact same shared DCP window_metadata object.
    shared_wm = dec.window_metadata
    assert seen_layers[0][1] is shared_wm and seen_layers[2][1] is shared_wm
    assert shared_wm.dcp_degree == 3
    assert accepted_attn_layers == [0, 2]

    # _resolve_dcp_recon_index allocates layer-local index scratch only for non-shared
    # ratio!=1 layers (L2/L8/L14) and keeps shared ratio==1 (L20) fail-closed when omitted.
    attn_r2 = SimpleNamespace(
        dcp_prefill_recon=True,
        dcp_index_recon=SimpleNamespace(dst_shape=(4, 64 * 68)),
        ratio=2,
    )
    local_r2 = ds41_decoder._resolve_dcp_recon_index(attn_r2, None, torch.device("cpu"))
    assert local_r2 is not None and tuple(local_r2.shape) == (4, 64 * 68) and local_r2.dtype == torch.uint8

    attn_r1 = SimpleNamespace(
        dcp_prefill_recon=True,
        dcp_index_recon=SimpleNamespace(dst_shape=(4, 128 * 68)),
        ratio=1,
    )
    assert ds41_decoder._resolve_dcp_recon_index(attn_r1, None, torch.device("cpu")) is None
    shared_r1 = torch.zeros((4, 128 * 68), dtype=torch.uint8)
    assert ds41_decoder._resolve_dcp_recon_index(attn_r1, shared_r1, torch.device("cpu")) is shared_r1


def test_contract_prepare_replicated_history_regions_non_dcp_vs_dcp():
    """Verify HistoryRegion.replicated stays True for non-DCP MLA and False under DCP."""
    from google.protobuf.json_format import ParseDict
    from ignition.components.state import StateLayout
    from ignition.preparation import runtime_core_pb2 as wire
    from ignition.preparation.execution import GraphSignature

    from hyperflare_recipes.recipes.deepseek41 import contract as ds41_contract

    ratios = [0] * 21
    ratios[2] = 2
    ratios[20] = 1
    layout = StateLayout.from_specs([
        ("layer2.latent_page", (64 * 288,), torch.uint8),
        ("layer2.index_page", (64 * 68,), torch.uint8),
        ("layer20.latent_page", (128 * 288,), torch.uint8),
        ("layer20.index_page", (128 * 68,), torch.uint8),
        ("last_hidden", (5120,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {
        "layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8),
        "layer2.index_page": torch.zeros((2, 64 * 68), dtype=torch.uint8),
        "layer20.latent_page": torch.zeros((2, 128 * 288), dtype=torch.uint8),
        "layer20.index_page": torch.zeros((2, 128 * 68), dtype=torch.uint8),
    }
    pool = SimpleNamespace(
        layout=layout,
        pages=pages,
        config=SimpleNamespace(text={"compress_ratios": ratios}),
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("request_state_rows",)),
    }

    def _roundtrip(contract_dict):
        parsed = ParseDict(contract_dict, wire.ModelContract())
        reloaded = wire.ModelContract()
        reloaded.ParseFromString(parsed.SerializeToString())
        return {region.storage.buffer: region for region in reloaded.cache.regions}

    # 1. Non-DCP (dcp_degree=None or explicit dcp_degree=1) preserves replicated=True on all paged planes.
    non_dcp_implicit = ds41_contract.prepare(sigs, {}, pool, image_slots=0, page_tokens=128, draft_lag=0)
    non_dcp_explicit = ds41_contract.prepare(
        sigs, {}, pool, image_slots=0, page_tokens=128, draft_lag=0, dcp_degree=1
    )
    assert non_dcp_implicit == non_dcp_explicit
    non_dcp_regions = _roundtrip(non_dcp_implicit)
    assert non_dcp_regions["state_pool"].replicated is False
    for name, expected_ratio in (
        ("cache.layer2.latent_page", 2),
        ("cache.layer2.index_page", 2),
        ("cache.layer20.latent_page", 1),
        ("cache.layer20.index_page", 1),
    ):
        assert non_dcp_regions[name].replicated is True
        assert non_dcp_regions[name].tokens_per_record == expected_ratio

    # 2. DCP (D in {2, 3, 4}) requires explicit dcp_degree and marks every paged latent & index
    #    plane replicated=False (per-rank sharded); mismatched page_tokens with default dcp_degree=1
    #    fails closed instead of inferring dcp_degree.
    for degree in (2, 3, 4):
        pt = 128 * degree
        c_explicit = ds41_contract.prepare(
            sigs, {}, pool, image_slots=0, page_tokens=pt, draft_lag=0, dcp_degree=degree
        )
        with pytest.raises(ValueError, match="PAGE_TOKENS"):
            ds41_contract.prepare(sigs, {}, pool, image_slots=0, page_tokens=pt, draft_lag=0)
        dcp_regions = _roundtrip(c_explicit)
        assert dcp_regions["state_pool"].replicated is False
        for name, base_ratio in (
            ("cache.layer2.latent_page", 2),
            ("cache.layer2.index_page", 2),
            ("cache.layer20.latent_page", 1),
            ("cache.layer20.index_page", 1),
        ):
            assert dcp_regions[name].replicated is False
            assert dcp_regions[name].tokens_per_record == base_ratio * degree

    # 3. Booleans fail closed on dcp_degree and page_tokens.
    with pytest.raises(TypeError, match="dcp_degree must be an integer"):
        ds41_contract.prepare(sigs, {}, pool, image_slots=0, page_tokens=128, draft_lag=0, dcp_degree=True)
    with pytest.raises(ValueError, match="PAGE_TOKENS"):
        ds41_contract.prepare(sigs, {}, pool, image_slots=0, page_tokens=True, draft_lag=0)


def test_dcp_unified_sm_p2p_preparation_and_b12x_compatibility(monkeypatch):
    """Verify stock b12x SM-P2P probing, unified capture tracking, and PreparedDCPKVGather declaration wiring."""
    import contextlib

    from b12x.comm import pcie
    from b12x.comm.pcie.pcie_dcp_kv_gather import PCIeDCPKVGather
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
    from b12x.comm.pcie.pcie_dcp_topk import PCIeDCPTopKOwnerExchange
    from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components import collectives as comp_collectives
    from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attn
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import dcp as ds41_dcp
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import require_dcp_b12x_support

    # 1. Stock flashinfer@main b12x DCP support and unified SM-P2P owner preparation exports.
    require_dcp_b12x_support()
    assert pcie.SmP2PAllGather is PCIeSmP2PAllGather
    assert pcie.DcpKvGather is PCIeDCPKVGather
    assert pcie.DcpKvReconstruct is PCIeDCPKVReconstruct
    assert pcie.DcpTopKOwnerExchange is PCIeDCPTopKOwnerExchange
    for attr in ("owner_query_from_runtime", "owner_plan", "owner_prepared_call", "owner_collective"):
        assert callable(getattr(pcie, attr))

    # 2. isinstance-based runtime predicates and shared enter_runtime_capture tracking work on real b12x subclasses.
    class _FakeSmAG(PCIeSmP2PAllGather):
        def __init__(self):
            self._capture_context_depth = 0
            self.spin_limit = 64

        @contextlib.contextmanager
        def capture(self, stream=None, *, plan=None):
            del stream, plan
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

    class _FakeKvGather(PCIeDCPKVGather):
        def __init__(self):
            self.device = torch.device("cpu")
            self.max_rows = 64
            self.topk = 512
            self.record_bytes = 288
            self.exchange_group = object()
            self._capture_context_depth = 0

        @contextlib.contextmanager
        def capture(self, stream=None, *, plan=None):
            del stream, plan
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

    class _FakeRecon(PCIeDCPKVReconstruct):
        def __init__(self):
            self._capture_context_depth = 0

    fake_ag = _FakeSmAG()
    fake_kv = _FakeKvGather()
    fake_recon = _FakeRecon()
    assert comp_collectives._sm_p2p_all_gather(fake_ag) is True
    assert comp_collectives._dcp_kv_gather(fake_kv) is True
    assert comp_collectives._dcp_kv_reconstruct(fake_recon) is True
    assert ds41_dcp.enter_runtime_capture is comp_collectives.enter_runtime_capture

    combined = ds41_bootstrap._capture_collective_target(fake_ag, fake_kv)
    assert comp_collectives._runtime_in_capture_context(fake_ag) is False
    assert comp_collectives._runtime_in_capture_context(fake_kv) is False
    with combined.capture():
        assert comp_collectives._runtime_in_capture_context(fake_ag) is True
        assert comp_collectives._runtime_in_capture_context(fake_kv) is True
    assert comp_collectives._runtime_in_capture_context(fake_ag) is False
    assert comp_collectives._runtime_in_capture_context(fake_kv) is False

    # 3. PreparedDCPKVGather declares unique per-layer & per-slot requests into RecordedPreparationSession
    #    using the caller's coordinator, name, and examples (preventing cross-layer name collisions).
    sentinel_coord = object()
    rec_session = RecordedPreparationSession.__new__(RecordedPreparationSession)
    rec_session._coordinator = sentinel_coord
    rec_session._recorded_requests = {}
    rec_session._collecting = True
    rec_session._require_collecting = lambda: None

    class _FakePlan:
        def __init__(self, surface):
            self.surface = surface

        def request(self, *, name, prepare_call, collective):
            return SimpleNamespace(
                name=name,
                prepare_call=prepare_call,
                collective=collective,
                retain_benchmark_call=False,
            )

    monkeypatch.setattr(pcie, "owner_query_from_runtime", lambda rt, *, surface, call: (surface, tuple(sorted(call))))
    monkeypatch.setattr(pcie, "owner_plan", lambda query, *, runtime: _FakePlan(query[0]))
    monkeypatch.setattr(pcie, "owner_collective", lambda runtime, *, key: SimpleNamespace(key=key))

    shared_examples: dict[tuple[str, tuple[int, ...], torch.dtype], torch.Tensor] = {}
    for layer_name in ("decode1.layer2.attention.dcp_kv_gather", "decode1.layer8.attention.dcp_kv_gather"):
        op = ds41_dcp.PreparedDCPKVGather(
            runtime=fake_kv,
            rows=4,
            ratio=2,
            slot=0,
            session=rec_session,
            coordinator=sentinel_coord,
            name=layer_name,
            examples=shared_examples,
        )
        assert op.plan_no_req is not None and op.plan_req is not None
    assert set(rec_session._recorded_requests) == {
        "decode1.layer2.attention.dcp_kv_gather.no_req",
        "decode1.layer2.attention.dcp_kv_gather.req",
        "decode1.layer8.attention.dcp_kv_gather.no_req",
        "decode1.layer8.attention.dcp_kv_gather.req",
    }
    assert any(role.startswith("dcp_kv_gather.") for role, _, _ in shared_examples)

    # 4. PreparedAttention forwards coordinator, unique per-layer/slot names, and examples to PreparedDCPKVGather
    #    on both single-gather (decode/verify) and 2-slot tiled prefill paths.
    captured_gather_calls: list[dict[str, object]] = []

    class _StopAfterGather(RuntimeError):
        pass

    class _SpyKVGather:
        def __init__(self, **kwargs):
            captured_gather_calls.append(kwargs)
            self.mla_kv_view = torch.zeros((1, 64 * 288), dtype=torch.uint8)

    class _StubOp:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.encoded = None
            self.scratch = None

        def functional(self, **kwargs):
            del kwargs
            return self

    monkeypatch.setattr(ds41_attn, "PreparedDCPKVGather", _SpyKVGather)
    monkeypatch.setattr(ds41_attn, "PreparedCompressedMLA", lambda *a, **k: (_ for _ in ()).throw(_StopAfterGather()))
    monkeypatch.setattr(ds41_attn, "QuantizedProjection", _StubOp)
    monkeypatch.setattr(ds41_attn, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedRMSNorm", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedBF16GroupedOutputProjection", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedGroupedOutputProjection", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedCompressedCacheWriter", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedGlobalKV", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedMXFP4Indexer", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedDCPTopK", _StubOp)
    monkeypatch.setattr(ds41_attn, "PreparedMLANormQuant", SimpleNamespace(supports_fuse_kv_rope=lambda: False, supports_kv_rope=lambda: False))

    sentinel_examples: dict[object, object] = {}
    dcp_ctx = ds41_dcp.DCPContext(
        shards=ds41_dcp.DCPShards.on(0, 3, torch.device("cpu")),
        kv_gather=fake_kv,
        topk_512=SimpleNamespace(world_size=3, rank=0, max_rows=64),
        topk_2048=SimpleNamespace(world_size=3, rank=0, max_rows=64),
        reduction_runtime=object(),
        coordinator=sentinel_coord,
        recon_runtime=None,
    )
    pool = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "compress_ratios": [0, 0, 2],
                "candidate_source_layer_id": 20,
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 64,
                "head_dim": 512,
                "o_groups": 8,
            },
            source=lambda _layer: SimpleNamespace(layer=2),
        ),
        pages={
            "layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8),
            "layer2.index_page": torch.zeros((2, 64 * 68), dtype=torch.uint8),
        },
        window=lambda _layer, draft=False: torch.zeros((1, 256 * 528), dtype=torch.uint8),
    )
    stub_weights = {
        "qkv_a": SimpleNamespace(out_features=1792),
        "q_b": SimpleNamespace(out_features=24 * 512),
        "output": SimpleNamespace(groups=3, dtype=torch.bfloat16),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "sink": torch.zeros(24, dtype=torch.float32),
        "index_q": SimpleNamespace(out_features=32 * 128),
        "index_weights": SimpleNamespace(out_features=32),
        "compressor": {},
    }

    for mode, tokens, expected_names in (
        ("verify", 4, ["verify4.layer2.attention.dcp_kv_gather"]),
        ("prefill", 128, ["prefill128.layer2.attention.dcp_kv_gather.s0", "prefill128.layer2.attention.dcp_kv_gather.s1"]),
    ):
        captured_gather_calls.clear()
        meta = _make_cpu_metadata(list(range(tokens)), [0, 1])
        wm = ds41_attn.AttentionIndices(
            meta,
            mode=mode,
            tokens=tokens,
            page_size=128 + tokens,
            width=128,
            ratios=(2,),
            fuse_decode_prologue=False,
            dcp_degree=3,
            dcp_rank=dcp_ctx.shards.index,
        )
        scratch = ds41_attn.AttentionScratch.allocate(tokens, 3, torch.device("cpu"))
        with pytest.raises(_StopAfterGather):
            ds41_attn.PreparedAttention(
                2,
                stub_weights,
                torch.zeros((tokens, 5120), dtype=torch.bfloat16),
                scratch,
                meta,
                pool,
                SimpleNamespace(frequencies={False: None, True: None}),
                mode=mode,
                world=3,
                session=rec_session,
                name=f"{mode}{tokens}.layer2.attention",
                workspace=None,
                window_metadata=wm,
                examples=sentinel_examples,
                dcp_context=dcp_ctx,
                dcp_gather_slot=1,
            )
        assert [c["name"] for c in captured_gather_calls] == expected_names
        assert all(c["coordinator"] is sentinel_coord for c in captured_gather_calls)
        assert all(c["examples"] is sentinel_examples for c in captured_gather_calls)
        assert all(c["session"] is rec_session for c in captured_gather_calls)

