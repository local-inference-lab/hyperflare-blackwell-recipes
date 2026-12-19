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
    planar_index=False for 288B NVFP4 latent pages into PCIeDCPKVReconstruct (eager, Half B, make_fx,
    and prepare_kernel finalizer)."""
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
    prepared_planar_args: list[bool | None] = []

    class _FakeDynamicReconRuntime:
        DYNAMIC_DCP_KV_RECONSTRUCT = True
        USES_DMA_COPY = False
        shard_capacity = DCP_RECON_MAX_CHUNK_BYTES

        def prepare_kernel(self, *, bounds_i64: bool = False, planar_index: bool = False):
            del bounds_i64
            prepared_planar_args.append(bool(planar_index))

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

    recon._dynamic_op._prepare_kernel()
    assert prepared_planar_args == [expected_planar]

    legacy_called = []

    class _LegacyPrepareRt:
        def prepare_kernel(self):
            legacy_called.append(True)

    orig_rt = recon._dynamic_op.runtime
    try:
        recon._dynamic_op.runtime = _LegacyPrepareRt()
        recon._dynamic_op._prepare_kernel()
        assert legacy_called == [True]
    finally:
        recon._dynamic_op.runtime = orig_rt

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


def test_dcp_prepare_kernel_finalizer_deduplication_and_runtime_guards(monkeypatch):
    """Verify PreparedDCPKVReconstruct fails fast on non-dynamic/invalid runtimes and
    deduplicates prepare_kernel session finalizers per (session, runtime, variant_key)."""
    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod
    from hyperflare_recipes.recipes.deepseek41.dcp import (
        INDEX_RECORD_BYTES,
        PreparedDCPKVReconstruct,
    )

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

    registered: list[tuple[object, object]] = []
    monkeypatch.setattr(
        dcp_mod,
        "register_finalizer",
        lambda session, cb, **_kw: registered.append((session, cb)),
    )

    class _FakeSession:
        pass

    class _CudaDynRt:
        DYNAMIC_DCP_KV_RECONSTRUCT = True

        def __init__(self):
            self.prepared: list[bool] = []

        def prepare_kernel(self, *, planar_index: bool = False):
            self.prepared.append(bool(planar_index))

        def reconstruct(self, *args, **kwargs):
            del args, kwargs

    sess_a = _FakeSession()
    sess_b = _FakeSession()
    rt = _CudaDynRt()
    # Two latent reconstructors + two index reconstructors sharing (sess_a, rt) register at most
    # once per planar_index variant (2 total, not 4); a distinct session registers independently.
    for tag in ("l2", "l8"):
        PreparedDCPKVReconstruct(
            max_superpages=4, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
            runtime=rt, session=sess_a, coordinator=None, name=f"lat_{tag}", device="cuda",
        )
        PreparedDCPKVReconstruct(
            max_superpages=4, ratio=1, record_bytes=INDEX_RECORD_BYTES, world_size=3,
            runtime=rt, session=sess_a, coordinator=None, name=f"idx_{tag}", device="cuda",
        )
    assert len(registered) == 2
    for _, cb in registered:
        cb()
    assert rt.prepared == [False, True]

    PreparedDCPKVReconstruct(
        max_superpages=4, ratio=2, record_bytes=NVFP4_LATENT_RECORD_BYTES, world_size=3,
        runtime=rt, session=sess_b, coordinator=None, name="lat_sess_b", device="cuda",
    )
    assert len(registered) == 3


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
    """Verify PreparedDCPKVGather fail-closed import error, deduplicated CUDA register_finalizer
    wiring, _KVGatherCaptureAdapter stream forwarding, caller tensor validation, and FakeTensor
    tracing of op(...) when op.runtime is replaced by compile-worker _Unavailable."""
    from contextlib import contextmanager

    from ignition.preparation.forward_metadata import _Unavailable
    from torch._subclasses.fake_tensor import FakeTensorMode

    from hyperflare_recipes.recipes.deepseek41 import dcp as dcp_mod

    seen_streams = []
    prep_calls = []
    registered_finalizers = []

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

    # 2. CUDA PreparedDCPKVGather deduplicates register_finalizer per (session, runtime).
    monkeypatch.setattr(
        dcp_mod,
        "register_finalizer",
        lambda session, cb, **_kw: registered_finalizers.append((session, cb)),
    )

    class _FakeSession:
        pass

    fake_session = _FakeSession()
    cuda_rt = _FakeGatherRT(fake_cuda_device=True)
    cuda_op0 = dcp_mod.PreparedDCPKVGather(runtime=cuda_rt, rows=4, ratio=2, slot=0, session=fake_session)
    cuda_op1 = dcp_mod.PreparedDCPKVGather(runtime=cuda_rt, rows=4, ratio=2, slot=1, session=fake_session)
    assert len(registered_finalizers) == 1
    assert registered_finalizers[0][0] is fake_session
    registered_finalizers[0][1]()
    assert prep_calls == [(False, True), (True, True)]
    assert cuda_op0.runtime is cuda_rt and cuda_op1.runtime is cuda_rt
    assert cuda_op0.record_bytes == 288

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


def test_owned_row_allgather_single_prepare_kernel_and_runtime_contract_guards(monkeypatch):
    """Verify PreparedOwnedRowAllGather avoids double prepare_kernel() across materialize() and
    session finalizers, and fails closed at declaration time on missing _capture_context_depth or
    missing/incompatible CUDA compile entrypoint."""
    import sys
    import types

    from hyperflare_recipes.components import row_ownership as ro_mod
    from hyperflare_recipes.components.row_ownership import (
        PreparedOwnedRowAllGather,
        _owned_row_allgather_runtime_error,
    )

    class _FakeSmP2P:
        def __init__(self, *, device=None, with_capture_depth=True, threads=128):
            self.rank = 0
            self.world_size = 2
            self.shard_capacity = 4096 * 4
            self.threads = threads
            self.group = object()
            if device is not None:
                self.device = device
            if with_capture_depth:
                self._capture_context_depth = 0
            self._prepared_launcher = None
            self.prepare_calls = 0

        def all_gather_to_dst(self, source, *, plan=None, out=None):
            del source, plan
            return out

        def prepare_kernel(self):
            # Non-idempotent stub: creates a brand-new launcher object on every call so any
            # double-invocation would diverge runtime._prepared_launcher from materialized state.
            self.prepare_calls += 1
            self._prepared_launcher = SimpleNamespace(call_id=self.prepare_calls, __b12x_programs__=())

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

        def prepare_kernel(self):
            pass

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

    # 2. CUDA SmP2PAllGather validates b12x.comm.pcie._sm_allgather_cute:_get_compiled_sm_p2p_all_gather
    #    at declaration time, while CPU SmP2PAllGather / fake CPU runtimes remain unaffected.
    cuda_rt = _FakeSmP2P(device=torch.device("cuda:0"), with_capture_depth=True)
    cpu_rt = _FakeSmP2P(device=torch.device("cpu"), with_capture_depth=True)
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie._sm_allgather_cute", None)

    err_missing_mod, _ = _owned_row_allgather_runtime_error(cuda_rt, shard_bytes=4 * 64 * 4)
    assert err_missing_mod is not None and "_get_compiled_sm_p2p_all_gather" in err_missing_mod
    err_cpu_ok, cap_cpu = _owned_row_allgather_runtime_error(cpu_rt, shard_bytes=4 * 64 * 4)
    assert err_cpu_ok is None and cap_cpu == cpu_rt.shard_capacity

    bad_sig_mod = types.ModuleType("b12x.comm.pcie._sm_allgather_cute")
    bad_sig_mod._get_compiled_sm_p2p_all_gather = lambda only_one_arg: only_one_arg
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie._sm_allgather_cute", bad_sig_mod)
    err_bad_sig, _ = _owned_row_allgather_runtime_error(cuda_rt, shard_bytes=4 * 64 * 4)
    assert err_bad_sig is not None and "_get_compiled_sm_p2p_all_gather" in err_bad_sig

    good_mod = types.ModuleType("b12x.comm.pcie._sm_allgather_cute")
    good_mod._get_compiled_sm_p2p_all_gather = (
        lambda world_size, rank, threads=256, device_index=0: None
    )
    monkeypatch.setitem(sys.modules, "b12x.comm.pcie._sm_allgather_cute", good_mod)
    err_good, cap_good = _owned_row_allgather_runtime_error(cuda_rt, shard_bytes=4 * 64 * 4)
    assert err_good is None and cap_good == cuda_rt.shard_capacity

    # 3. Single prepare_kernel() across plan.materialize() and registered session finalizer (both
    #    orderings and multiple PreparedOwnedRowAllGather instances sharing a session/runtime).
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

    class _FakeSession:
        pass

    real_torch_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda arg: SimpleNamespace(type="cuda") if getattr(arg, "type", None) == "cuda" else real_torch_device(arg),
    )
    monkeypatch.setattr(ro_mod.dist, "get_process_group_ranks", lambda _g: [0, 1])
    monkeypatch.setattr(ro_mod, "load_programs", lambda _obj: None)
    declared: list[object] = []
    registered: list[tuple[object, object]] = []
    monkeypatch.setattr(ro_mod, "declare", lambda _sess, reqs, **_kw: declared.extend(reqs))
    monkeypatch.setattr(ro_mod, "register_finalizer", lambda sess, cb, **_kw: registered.append((sess, cb)))
    fake_buffers = SimpleNamespace(zeros=lambda shape, _dtype: _FakeCudaTensor(shape))

    # 3a. Materialize first, then session finalizer, then second plan materialize on same (session, rt).
    sess_a = _FakeSession()
    rt_a = _FakeSmP2P(device=torch.device("cuda:0"), with_capture_depth=True)
    ag_a0 = PreparedOwnedRowAllGather(
        _FakeCudaTensor((4, 512)),
        _FakeCudaTensor((8, 512)),
        runtime=rt_a,
        session=sess_a,
        coordinator=None,
        name="single_prep_a0",
        buffers=fake_buffers,
    )
    ag_a1 = PreparedOwnedRowAllGather(
        _FakeCudaTensor((4, 512)),
        _FakeCudaTensor((8, 512)),
        runtime=rt_a,
        session=sess_a,
        coordinator=None,
        name="single_prep_a1",
        buffers=fake_buffers,
    )
    assert len(registered) == 1
    state_a0 = ag_a0.plan._materialize(None, None)
    assert rt_a.prepare_calls == 1
    assert state_a0.launcher is rt_a._prepared_launcher
    registered[0][1]()
    assert rt_a.prepare_calls == 1
    assert state_a0.launcher is rt_a._prepared_launcher
    state_a1 = ag_a1.plan._materialize(None, None)
    assert rt_a.prepare_calls == 1
    assert state_a1.launcher is state_a0.launcher is rt_a._prepared_launcher

    # 3b. Reverse order: finalizer runs before materialize() -> still 1 prepare_kernel() & same launcher.
    registered.clear()
    sess_b = _FakeSession()
    rt_b = _FakeSmP2P(device=torch.device("cuda:0"), with_capture_depth=True)
    ag_b = PreparedOwnedRowAllGather(
        _FakeCudaTensor((4, 512)),
        _FakeCudaTensor((8, 512)),
        runtime=rt_b,
        session=sess_b,
        coordinator=None,
        name="single_prep_b",
        buffers=fake_buffers,
    )
    assert len(registered) == 1
    registered[0][1]()
    assert rt_b.prepare_calls == 1
    first_launcher = rt_b._prepared_launcher
    state_b = ag_b.plan._materialize(None, None)
    assert rt_b.prepare_calls == 1
    assert state_b.launcher is first_launcher is rt_b._prepared_launcher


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

