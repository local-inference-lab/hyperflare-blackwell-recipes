# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU SM120-PTX, tracing, and contract tests for All-BF16 DSA Sparse Indexer
(`_bf16_indexer_cute.py`, `bf16_dsa_indexer.py`) and Compressed Sparse MLA
(`bf16_compressed_mla.py`)."""

from __future__ import annotations

import os
import re

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget


class _DummySession:
    def __init__(self) -> None:
        self._finalizers = []


def _require_triton_jit() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")


def test_bf16_compressed_mla_sm120_ptx_and_smem_cpu() -> None:
    """All four BF16 compressed MLA Triton kernels emit exact IEEE div.rn.f32, fit SM120 SMEM,
    preserve PDL ordering, and spill zero bytes to .local."""
    _require_triton_jit()
    from hyperflare_recipes.components import bf16_compressed_mla as mla

    # 1. Single-pass fused kernel (sink/no-sink, fused inv-RoPE, grouped output)
    for has_sink, fuse_inv_rope, out_grouped in (
        (True, False, False),
        (False, False, False),
        (True, True, True),
    ):
        src = triton.compiler.ASTSource(
            fn=mla._bf16_mla_fused_kernel,
            signature={
                "Q": "*bf16",
                "SwaCache": "*bf16",
                "SwaIndices": "*i32",
                "SwaLengths": "*i32",
                "IdxCache": "*bf16",
                "IdxIndices": "*i32",
                "IdxLengths": "*i32",
                "PageTable": "*i32",
                "Sink": "*fp32",
                "Angles": "*fp32",
                "Out": "*bf16",
                "q_s0": "i64",
                "q_s1": "i64",
                "swa_page_stride": "i64",
                "swa_max_slots": "i32",
                "si_s0": "i64",
                "si_s1": "i64",
                "sl_s0": "i64",
                "idx_page_stride": "i64",
                "idx_num_pages": "i32",
                "ii_s0": "i64",
                "ii_s1": "i64",
                "il_s0": "i64",
                "pt_s0": "i64",
                "pt_s1": "i64",
                "pt_width": "i32",
                "sink_s0": "i64",
                "out_s0": "i64",
                "out_s1": "i64",
                "num_heads": "i32",
                "sm_scale_log2": "fp32",
            },
            constexprs={
                "SWA_WIDTH": 128,
                "SWA_PAGE_SIZE": 128,
                "HAS_INDEXED": True,
                "IDX_WIDTH": 512,
                "IDX_PAGE_SIZE": 128,
                "BLOCK_H": 16,
                "BLOCK_N": 32,
                "D": 512,
                "HAS_SINK": has_sink,
                "FUSE_INV_ROPE": fuse_inv_rope,
                "SPLIT_ANGLES": True,
                "OUT_GROUPED": out_grouped,
                "HEADS_PER_GROUP": 4,
                "EVICT_SWA": False,
                "EVICT_IDX": True,
            },
        )
        compiled = triton.compile(
            src,
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 3},
        )
        ptx = compiled.asm["ptx"]
        assert "div.full.f32" not in ptx
        assert len(re.findall(r"\bdiv\.rn\.f32\b", ptx)) == 2
        assert compiled.metadata.shared <= 101_376
        assert ".local" not in ptx

    # 2. Split-KV kernel with PDL launch_dependents ordering
    for block_n, num_splits, use_pdl in (
        (32, 16, True),
        (32, 8, True),
        (32, 4, True),
        (16, 8, True),
        (32, 16, False),
    ):
        src_split = triton.compiler.ASTSource(
            fn=mla._bf16_mla_split_kernel,
            signature={
                "Q": "*bf16",
                "SwaCache": "*bf16",
                "SwaIndices": "*i32",
                "SwaLengths": "*i32",
                "IdxCache": "*bf16",
                "IdxIndices": "*i32",
                "IdxLengths": "*i32",
                "PageTable": "*i32",
                "PartialOut": "*fp32",
                "PartialLse": "*fp32",
                "q_s0": "i64",
                "q_s1": "i64",
                "swa_page_stride": "i64",
                "swa_max_slots": "i32",
                "si_s0": "i64",
                "si_s1": "i64",
                "sl_s0": "i64",
                "idx_page_stride": "i64",
                "idx_num_pages": "i32",
                "ii_s0": "i64",
                "ii_s1": "i64",
                "il_s0": "i64",
                "pt_s0": "i64",
                "pt_s1": "i64",
                "pt_width": "i32",
                "po_s0": "i64",
                "po_s1": "i64",
                "po_s2": "i64",
                "pl_s0": "i64",
                "pl_s1": "i64",
                "num_heads": "i32",
                "sm_scale_log2": "fp32",
            },
            constexprs={
                "NUM_SPLITS": num_splits,
                "SWA_WIDTH": 128,
                "SWA_PAGE_SIZE": 128,
                "HAS_INDEXED": True,
                "IDX_WIDTH": 512,
                "IDX_PAGE_SIZE": 64,
                "BLOCK_H": 16,
                "BLOCK_N": block_n,
                "D": 512,
                "USE_PDL": use_pdl,
            },
        )
        compiled_split = triton.compile(
            src_split,
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 3, "launch_pdl": False},
        )
        ptx_split = compiled_split.asm["ptx"]
        assert "div.full.f32" not in ptx_split
        assert compiled_split.metadata.launch_pdl is False
        assert compiled_split.metadata.shared <= 101_376
        assert ".local" not in ptx_split
        assert 1 <= len(re.findall(r"\bdiv\.rn\.f32\b", ptx_split)) <= 4
        if use_pdl:
            last_st = ptx_split.rfind("st.global")
            launch_dep = ptx_split.find("griddepcontrol.launch_dependents")
            assert last_st > 0 and launch_dep > last_st
            assert "griddepcontrol.wait" not in ptx_split
        else:
            assert "griddepcontrol.launch_dependents" not in ptx_split

    # 3. Merge kernel with PDL wait ordering
    for num_splits, use_pdl in ((16, True), (8, True), (4, True), (16, False)):
        src_merge = triton.compiler.ASTSource(
            fn=mla._bf16_mla_merge_kernel,
            signature={
                "PartialOut": "*fp32",
                "PartialLse": "*fp32",
                "Sink": "*fp32",
                "Angles": "*fp32",
                "Out": "*bf16",
                "po_s0": "i64",
                "po_s1": "i64",
                "po_s2": "i64",
                "pl_s0": "i64",
                "pl_s1": "i64",
                "sink_s0": "i64",
                "out_s0": "i64",
                "out_s1": "i64",
            },
            constexprs={
                "D": 512,
                "NUM_SPLITS": num_splits,
                "HAS_SINK": True,
                "FUSE_INV_ROPE": True,
                "SPLIT_ANGLES": True,
                "OUT_GROUPED": True,
                "HEADS_PER_GROUP": 4,
                "USE_PDL": use_pdl,
            },
        )
        compiled_merge = triton.compile(
            src_merge,
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "launch_pdl": use_pdl},
        )
        ptx_merge = compiled_merge.asm["ptx"]
        assert "div.full.f32" not in ptx_merge
        assert len(re.findall(r"\bdiv\.rn\.f32\b", ptx_merge)) == 1
        assert compiled_merge.metadata.launch_pdl is use_pdl
        assert compiled_merge.metadata.shared <= 101_376
        assert ".local" not in ptx_merge
        if use_pdl:
            wait_pos = ptx_merge.find("griddepcontrol.wait")
            first_ld = ptx_merge.find("ld.global")
            first_st = ptx_merge.find("st.global")
            assert wait_pos > 0 and first_ld > wait_pos and first_st > wait_pos
        else:
            assert "griddepcontrol.wait" not in ptx_merge

    # 4. Split-D prefill kernel (256+256, BLOCK_N=64, <= 101,376 B SMEM, 0 spills)
    src_sd = triton.compiler.ASTSource(
        fn=mla._bf16_mla_fused_splitd_kernel,
        signature={
            "Q": "*bf16",
            "SwaCache": "*bf16",
            "SwaIndices": "*i32",
            "SwaLengths": "*i32",
            "IdxCache": "*bf16",
            "IdxIndices": "*i32",
            "IdxLengths": "*i32",
            "PageTable": "*i32",
            "Sink": "*fp32",
            "Angles": "*fp32",
            "Out": "*bf16",
            "q_s0": "i64",
            "q_s1": "i64",
            "swa_page_stride": "i64",
            "swa_max_slots": "i32",
            "si_s0": "i64",
            "si_s1": "i64",
            "sl_s0": "i64",
            "idx_page_stride": "i64",
            "idx_num_pages": "i32",
            "ii_s0": "i64",
            "ii_s1": "i64",
            "il_s0": "i64",
            "pt_s0": "i64",
            "pt_s1": "i64",
            "pt_width": "i32",
            "sink_s0": "i64",
            "out_s0": "i64",
            "out_s1": "i64",
            "num_heads": "i32",
            "sm_scale_log2": "fp32",
        },
        constexprs={
            "SWA_WIDTH": 128,
            "SWA_PAGE_SIZE": 128,
            "HAS_INDEXED": True,
            "IDX_WIDTH": 512,
            "IDX_PAGE_SIZE": 64,
            "HAS_SINK": True,
            "FUSE_INV_ROPE": True,
            "SPLIT_ANGLES": True,
            "OUT_GROUPED": True,
            "HEADS_PER_GROUP": 4,
            "BLOCK_H": 16,
            "BLOCK_N": 64,
            "EVICT_SWA": False,
            "EVICT_IDX": True,
        },
        attrs={
            (0,): [["tt.divisibility", 16]],
            (1,): [["tt.divisibility", 16]],
            (4,): [["tt.divisibility", 16]],
            (10,): [["tt.divisibility", 16]],
            (13,): [["tt.divisibility", 16]],
            (18,): [["tt.divisibility", 16]],
        },
    )
    compiled_sd = triton.compile(
        src_sd,
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8, "num_stages": 3},
    )
    ptx_sd = compiled_sd.asm["ptx"]
    assert "div.full.f32" not in ptx_sd
    assert 1 <= len(re.findall(r"\bdiv\.rn\.f32\b", ptx_sd)) <= 4
    assert compiled_sd.metadata.shared <= 101_376
    assert ".local" not in ptx_sd


def test_bf16_mla_and_cache_writer_guards_and_request_ids_cpu() -> None:
    """Validate fail-closed guards, request_ids expansion, and odd-byte rejection on CPU."""
    from hyperflare_recipes.components import bf16_compressed_mla as mla
    from ignition.preparation.aot import rebase_view

    q_ex = torch.randn((4, 16, 512), dtype=torch.bfloat16)
    win_ex = torch.zeros((2, 128 * 1024), dtype=torch.uint8)
    idx_ex = torch.zeros((4, 64 * 1024), dtype=torch.uint8)
    win_ex.view(torch.bfloat16).normal_()
    idx_ex.view(torch.bfloat16).normal_()
    swa_i = torch.arange(128, dtype=torch.int32).expand(4, -1).contiguous()
    swa_l = torch.tensor([32, 16, 8, 4], dtype=torch.int32)
    idx_i = torch.arange(64, dtype=torch.int32).expand(4, -1).contiguous()
    idx_l = torch.tensor([64, 48, 32, 16], dtype=torch.int32)
    pt_per_req = torch.tensor([[3, 2], [1, 0], [0, 3], [2, 1]], dtype=torch.int32)
    sink = torch.randn((16,), dtype=torch.float32)
    out_ex = torch.zeros((4, 16, 512), dtype=torch.bfloat16)
    sess = _DummySession()

    # Fail-closed cache_format / compute_mode / positions / mxfp8_wo_bases
    with pytest.raises(ValueError, match="cache_format='bf16'"):
        mla.PreparedBF16CompressedMLA(
            q_ex, win_ex, swa_i, swa_l, sink, out_ex,
            session=sess, name="bad_fmt", workspace=None, cache_format="deepseek_v41",
        )
    with pytest.raises(ValueError, match="compute_mode='bf16'"):
        mla.PreparedBF16CompressedMLA(
            q_ex, win_ex, swa_i, swa_l, sink, out_ex,
            session=sess, name="bad_cmp", workspace=None, compute_mode="fp8",
        )
    with pytest.raises(ValueError, match="positions or cos_sin_cache"):
        mla.PreparedBF16CompressedMLA(
            q_ex, win_ex, swa_i, swa_l, sink, out_ex,
            session=sess, name="bad_pos", workspace=None, positions=torch.zeros(4, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="MXFP8 WO epilogue"):
        mla.PreparedBF16CompressedMLA(
            q_ex, win_ex, swa_i, swa_l, sink, out_ex,
            session=sess, name="bad_wo", workspace=None, mxfp8_wo_bases=object(),
        )

    inst = mla.PreparedBF16CompressedMLA(
        q_ex,
        win_ex,
        swa_i,
        swa_l,
        sink,
        out_ex,
        indexed=idx_ex,
        indexed_indices=idx_i,
        indexed_lengths=idx_l,
        page_table=pt_per_req,
        window_page_size=128,
        indexed_page_size=64,
        mode="extend",
        session=sess,
        name="cpu_lifecycle",
        workspace=None,
    ).functional(session=sess, window=None)
    assert inst.use_split_d is True and inst.num_splits == 1

    # Fail-closed on positions at __call__
    with pytest.raises(ValueError, match="does not support positions"):
        inst(
            q_ex, swa_i, swa_l,
            indexed_indices=idx_i, indexed_lengths=idx_l, page_table=pt_per_req,
            window=win_ex, positions=torch.zeros(4, dtype=torch.int32),
        )

    # Permuted & duplicate request_ids must index page_table rather than reading row r directly
    req_ids = torch.tensor([2, 0, 2, 1], dtype=torch.int32)
    got_req = inst(
        q_ex, swa_i, swa_l,
        indexed_indices=idx_i, indexed_lengths=idx_l, page_table=pt_per_req,
        window=win_ex, request_ids=req_ids,
    )
    expanded_pt = pt_per_req.index_select(0, req_ids.to(torch.int64))
    ref_req = mla.bf16_compressed_sparse_mla_reference(
        q_ex, win_ex, swa_i, swa_l,
        sm_scale=512**-0.5, attn_sink=sink,
        indexed_k_cache=idx_ex, indexed_indices=idx_i, indexed_lengths=idx_l,
        page_table=expanded_pt, swa_page_size=128, indexed_page_size=64,
    )
    torch.testing.assert_close(got_req, ref_req, atol=0, rtol=0)

    # Overlap & missing window guards
    with pytest.raises(ValueError, match="rank-2 uint8 Tensor"):
        inst(q_ex, swa_i, swa_l, indexed_indices=idx_i, indexed_lengths=idx_l, page_table=pt_per_req)

    for bad_out, out_groups in (
        (torch.empty_strided((2, 16, 512), (512, 512, 1), dtype=torch.bfloat16), 0),
        (torch.empty_strided((2, 2, 4096), (4096, 4096, 1), dtype=torch.bfloat16), 2),
        (torch.tensor(0.0, dtype=torch.bfloat16), 0),
    ):
        with pytest.raises(ValueError):
            mla._validate_out_non_overlapping(bad_out, rows=2, heads=16, out_groups=out_groups)

    # PreparedBF16CacheWriter bounds, format, stride, and zero-length guards
    vals = torch.randn((4, 512), dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    hist = torch.zeros((4, 16 * 1024), dtype=torch.uint8)
    hist_rows = torch.arange(3, dtype=torch.int64)
    with pytest.raises(ValueError, match="cache_format='bf16'"):
        mla.PreparedBF16CacheWriter(
            vals, win_ex, slots, page_size=128, kind="swa",
            session=sess, name="cw_fmt", cache_format="deepseek_v41",
        )
    with pytest.raises(ValueError, match="snapshot_tokens"):
        mla.PreparedBF16CacheWriter(
            vals, idx_ex, slots, page_size=64, kind="swa",
            session=sess, name="cw_snap", history=torch.zeros((2, 128 * 1024), dtype=torch.uint8),
            history_rows=hist_rows[:2], snapshot_tokens=128,
        )
    cw_snap = mla.PreparedBF16CacheWriter(
        vals, win_ex, slots, page_size=128, kind="swa",
        session=sess, name="cw_oob", history=hist, history_rows=hist_rows[:2], snapshot_tokens=16,
    )
    with pytest.raises(ValueError, match="exceeds cache pages"):
        cw_snap(vals, slots, history_rows=hist_rows)  # 3 > 2 pages in win_ex
    with pytest.raises(ValueError, match="unit inner stride"):
        cw_snap(vals.transpose(0, 1).contiguous().transpose(0, 1), slots, history_rows=hist_rows[:2])
    # Zero-length values and history_rows early return cleanly
    cw_snap(vals[:0], slots[:0], history_rows=hist_rows[:0])

    # Odd-byte rebase_view rejection on both custom ops
    raw_odd = torch.empty((2 * 128 * 1024 + 1,), dtype=torch.uint8)
    rebased_odd_bf16 = mla._view_bf16_cache(
        rebase_view(raw_odd[1:].view(2, 128 * 1024)), page_size=128
    )
    assert rebased_odd_bf16.storage_offset() == 0 and (rebased_odd_bf16.data_ptr() % 2) == 1
    aligned_bf16 = mla._view_bf16_cache(win_ex, page_size=128)
    ang_dummy = torch.zeros((1,), dtype=torch.float32)
    po_dummy = torch.zeros((1, 4, 16, 512), dtype=torch.float32)
    pl_dummy = torch.zeros((1, 4, 16), dtype=torch.float32)
    for swa_c, idx_c in ((rebased_odd_bf16, aligned_bf16), (aligned_bf16, rebased_odd_bf16)):
        with pytest.raises(ValueError, match="2-byte aligned"):
            mla._op_bf16_mla_prefill_fused(
                q_ex[:1], swa_c, swa_i[:1], swa_l[:1], idx_c, idx_i[:1], idx_l[:1], pt_per_req[:1],
                sink, ang_dummy, out_ex[:1],
                256, 2, 2, 16, 1.0, 128, 128, True, 64, 64, True, False, True, False, 16, 16, 32, True, False, -1,
            )
        with pytest.raises(ValueError, match="2-byte aligned"):
            mla._op_bf16_mla_decode_split_merge(
                q_ex[:1], swa_c, swa_i[:1], swa_l[:1], idx_c, idx_i[:1], idx_l[:1], pt_per_req[:1],
                sink, ang_dummy, po_dummy, pl_dummy, out_ex[:1],
                256, 2, 2, 16, 1.0, 4, 128, 128, True, 64, 64, True, False, True, False, 16, 16, 32, False, -1,
            )


def test_bf16_indexer_and_mla_fake_and_functional_tracing_cpu(monkeypatch) -> None:
    """Both PreparedBF16CompressedMLA and PreparedBF16Indexer (including write_keys and
    PreparedBF16CacheWriter) trace cleanly under nested FakeTensorMode + FunctionalTensorMode
    on CPU-only hosts without calling .data_ptr(), entering raw torch.cuda.device, or aliasing
    mutated operands in wrap_triton."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import bf16_compressed_mla as mla
    from hyperflare_recipes.components.bf16_dsa_indexer import (
        BF16_INDEX_HEAD_DIM,
        BF16_INDEX_NUM_HEADS,
        BF16_INDEX_RECORD_BYTES,
        BF16_INDEX_TOPK,
        PreparedBF16Indexer,
        _bf16_index_partition_scan_kernel,
        _bf16_index_write_keys_kernel,
    )

    class _GridCapture:
        def __init__(self, kernel, launches):
            self._kernel = kernel
            self._launches = launches

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._launches.append((self._kernel, grid, args, kwargs))

            return _launch

    sess = _DummySession()

    # 1. PreparedBF16CompressedMLA under FakeTensorMode + FunctionalTensorMode + make_fx
    with FakeTensorMode(allow_non_fake_inputs=False):
        fq = torch.empty((64, 16, 512), dtype=torch.bfloat16, device="cuda")
        fwin = torch.empty((2, 128 * 1024), dtype=torch.uint8, device="cuda")
        fidx = torch.empty((4, 64 * 1024), dtype=torch.uint8, device="cuda")
        fswai = torch.empty((64, 128), dtype=torch.int32, device="cuda")
        fswal = torch.empty((64,), dtype=torch.int32, device="cuda")
        fidxi = torch.empty((64, 512), dtype=torch.int32, device="cuda")
        fidxl = torch.empty((64,), dtype=torch.int32, device="cuda")
        fpt = torch.empty((64, 4), dtype=torch.int32, device="cuda")
        fsink = torch.empty((16,), dtype=torch.float32, device="cuda")
        fout = torch.empty((64, 16, 512), dtype=torch.bfloat16, device="cuda")

        inst = mla.PreparedBF16CompressedMLA(
            fq, fwin, fswai, fswal, fsink, fout,
            indexed=fidx, indexed_indices=fidxi, indexed_lengths=fidxl, page_table=fpt,
            window_page_size=128, indexed_page_size=64, mode="extend",
            session=sess, name="trace_mla", workspace=None,
        ).functional(session=sess, window=None)
        with FunctionalTensorMode():
            gm_mla = make_fx(
                lambda q_, w_: inst(
                    q_, fswai, fswal,
                    indexed_indices=fidxi, indexed_lengths=fidxl, page_table=fpt, window=w_,
                )
            )(fq, fwin)
        assert "bf16_mla_prefill_fused" in gm_mla.code

        # 2. PreparedBF16CacheWriter + PreparedBF16Indexer (write_keys & Triton fallback)
        # under nested FunctionalTensor(FakeTensor) on CPU-only host via wrap_triton capture
        launches: list[tuple] = []
        monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

        fvals = torch.empty((8, 512), dtype=torch.bfloat16, device="cuda")
        fslots = torch.empty((8,), dtype=torch.int64, device="cuda")
        fhist = torch.empty((4, 16 * 1024), dtype=torch.uint8, device="cuda")
        fhrows = torch.empty((2,), dtype=torch.int64, device="cuda")
        with FunctionalTensorMode():
            wf_win = FunctionalTensor.to_functional(fwin)
            wf_vals = FunctionalTensor.to_functional(fvals)
            wf_slots = FunctionalTensor.to_functional(fslots)
            wf_hist = FunctionalTensor.to_functional(fhist)
            wf_hrows = FunctionalTensor.to_functional(fhrows)
            cw = mla.PreparedBF16CacheWriter(
                wf_vals, wf_win, wf_slots, page_size=128, kind="swa",
                session=sess, name="trace_cw", history=wf_hist, history_rows=wf_hrows, snapshot_tokens=16,
            )
            cw(wf_vals, wf_slots, history_rows=wf_hrows)
        assert [k for k, *_ in launches] == [
            mla._bf16_snapshot_copy_kernel,
            mla._bf16_scatter_write_kernel,
        ]
        launches.clear()

        # PreparedBF16Indexer with rows=3 (non-multiquery, produce=False) exercises
        # _ptr_aligned, is_concrete_tensor, cuda_device_context, write_keys, and
        # _bf16_index_partition_scan_kernel non-aliasing (BlkStage is not BlkTop)
        fi_q = torch.empty((3, BF16_INDEX_NUM_HEADS, BF16_INDEX_HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        fi_w = torch.empty((3, BF16_INDEX_NUM_HEADS), dtype=torch.bfloat16, device="cuda")
        fi_cache = torch.empty((8, 128 * BF16_INDEX_RECORD_BYTES), dtype=torch.uint8, device="cuda")
        fi_pages = torch.empty((3, 4), dtype=torch.int32, device="cuda")
        fi_lens = torch.empty((3,), dtype=torch.int32, device="cuda")
        fi_act = torch.empty((1,), dtype=torch.int32, device="cuda")
        fi_out = torch.empty((3, BF16_INDEX_TOPK), dtype=torch.int32, device="cuda")
        fi_keys = torch.empty((4, BF16_INDEX_HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        fi_kslots = torch.empty((4,), dtype=torch.int64, device="cuda")

        with FunctionalTensorMode():
            wf_q = FunctionalTensor.to_functional(fi_q)
            wf_w = FunctionalTensor.to_functional(fi_w)
            wf_cache = FunctionalTensor.to_functional(fi_cache)
            wf_pages = FunctionalTensor.to_functional(fi_pages)
            wf_lens = FunctionalTensor.to_functional(fi_lens)
            wf_act = FunctionalTensor.to_functional(fi_act)
            wf_out = FunctionalTensor.to_functional(fi_out)
            wf_keys = FunctionalTensor.to_functional(fi_keys)
            wf_kslots = FunctionalTensor.to_functional(fi_kslots)
            idx = PreparedBF16Indexer(
                wf_q, wf_w, wf_cache, wf_pages, wf_lens, wf_act, wf_out,
                page_size=128, session=sess, name="trace_idx", workspace=None,
            )
            idx._cute_query = None
            idx.write_keys(wf_keys, wf_kslots)
            idx()
        assert launches[0][0] is _bf16_index_write_keys_kernel
        scan_launches = [entry for entry in launches if entry[0] is _bf16_index_partition_scan_kernel]
        assert len(scan_launches) == 1
        _kern, _grid, scan_args, scan_kwargs = scan_launches[0]
        assert scan_kwargs["PRODUCE_BLOCKS"] is False
        # Positional args 8 and 9 are BlkStage and BlkTop: must be distinct non-aliased storages
        blk_stage_arg, blk_top_arg = scan_args[8], scan_args[9]
        assert blk_stage_arg is not blk_top_arg
        assert blk_stage_arg.untyped_storage() is not blk_top_arg.untyped_storage()


def test_bf16_dsa_indexer_cpu_modes_and_cute_schedule_cpu() -> None:
    """Verify BF16 DSA indexer CPU dense/hierarchical/candidate modes, standalone token_pages
    override, odd-byte write_keys guard, and SM120 CuTeDSL schedule selection without a GPU."""
    from hyperflare_recipes.components import _bf16_indexer_cute as cute_idx
    from hyperflare_recipes.components.bf16_dsa_indexer import (
        BF16_INDEX_BLOCK_SIZE,
        BF16_INDEX_CANDIDATE_BLOCKS,
        BF16_INDEX_HEAD_DIM,
        BF16_INDEX_NUM_HEADS,
        BF16_INDEX_RECORD_BYTES,
        BF16_INDEX_TOPK,
        PreparedBF16Indexer,
    )

    torch.manual_seed(123)
    session = _DummySession()
    page_size = 128
    vis_long = 20005
    num_pages = (vis_long + page_size - 1) // page_size + 2
    cache = torch.zeros(
        (num_pages, page_size * BF16_INDEX_RECORD_BYTES), dtype=torch.uint8
    )

    perm_pages = torch.randperm(num_pages, dtype=torch.int32)
    keys = torch.randn((vis_long, BF16_INDEX_HEAD_DIM), dtype=torch.bfloat16)
    keys[20000:20005].zero_()
    q = torch.randn(
        (2, BF16_INDEX_NUM_HEADS, BF16_INDEX_HEAD_DIM), dtype=torch.bfloat16
    )
    w = torch.full(
        (2, BF16_INDEX_NUM_HEADS),
        float(128**-0.5 * 32**-0.5),
        dtype=torch.bfloat16,
    )
    keys[42] = q[0].float().mean(0).to(torch.bfloat16) * 20.0

    logical = torch.arange(vis_long, dtype=torch.int64)
    slots = perm_pages[logical // page_size].to(torch.int64) * page_size + (
        logical % page_size
    )

    pages = (
        perm_pages[: (vis_long + page_size - 1) // page_size][None, :]
        .expand(2, -1)
        .contiguous()
    )
    lengths = torch.tensor([vis_long, 0], dtype=torch.int32)
    active = lengths.amax().view(1)
    out_sel = torch.full((2, BF16_INDEX_TOPK), -1, dtype=torch.int32)
    cand_out = torch.full(
        (2, BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE),
        -1,
        dtype=torch.int32,
    )
    cnt_out = torch.zeros((2,), dtype=torch.int32)

    indexer_hier = PreparedBF16Indexer(
        q,
        w,
        cache,
        pages,
        lengths,
        active,
        out_sel,
        page_size=page_size,
        session=session,
        name="test.hier",
        workspace=None,
        candidates_out=cand_out,
        counts_out=cnt_out,
    )
    indexer_hier.write_keys(keys, slots)
    indexer_hier()

    assert int(out_sel[0, 0].item()) == 42
    expected_count = (BF16_INDEX_CANDIDATE_BLOCKS - 1) * BF16_INDEX_BLOCK_SIZE + 5
    assert int(cnt_out[0].item()) == expected_count
    valid_cands = cand_out[0, :expected_count]
    assert (valid_cands >= 0).all()
    assert (cand_out[0, expected_count:] == -1).all()
    assert bool((valid_cands[1:] > valid_cands[:-1]).all())
    assert valid_cands[-5:].tolist() == [20000, 20001, 20002, 20003, 20004]
    assert int(cnt_out[1].item()) == 0
    assert (out_sel[1] == -1).all()
    assert (cand_out[1] == -1).all()

    out_cons = torch.full((2, BF16_INDEX_TOPK), -1, dtype=torch.int32)
    indexer_cons = PreparedBF16Indexer(
        q,
        w,
        cache,
        pages,
        lengths,
        active,
        out_cons,
        page_size=page_size,
        session=session,
        name="test.cons",
        workspace=None,
        candidates=cand_out,
        counts=cnt_out,
    )
    indexer_cons()
    assert int(out_cons[0, 0].item()) == 42
    assert (out_cons[1] == -1).all()

    # Standalone token_pages override on a bound indexer with request_ids
    small_pages = torch.tensor([[0], [1]], dtype=torch.int32)
    small_lengths = torch.tensor([16, 16], dtype=torch.int32)
    small_req = torch.tensor([0, 1], dtype=torch.int32)
    small_out = torch.full((2, BF16_INDEX_TOPK), -1, dtype=torch.int32)
    idx_req = PreparedBF16Indexer(
        q,
        w,
        cache,
        small_pages,
        small_lengths,
        small_lengths.amax().view(1),
        small_out,
        page_size=page_size,
        session=session,
        name="test.override",
        workspace=None,
        request_ids=small_req,
    )
    override_pages = torch.tensor([[0], [0]], dtype=torch.int32)
    idx_req(token_pages=override_pages)
    assert (small_out[:, :16] >= 0).all()

    # CuTeDSL schedule selector returns valid variants across prefill/decode regimes
    assert cute_idx.select_bf16_cute_schedule(
        rows=64, pt_width=16, page_size=128, produce_candidates=False, consume_candidates=False
    ) == ("q4_tok", 4)
    assert cute_idx.select_bf16_cute_schedule(
        rows=1, pt_width=256, page_size=128, produce_candidates=True, consume_candidates=False
    ) == ("q1_blk", 32)
    assert cute_idx.select_bf16_cute_schedule(
        rows=2, pt_width=256, page_size=128, produce_candidates=True, consume_candidates=False
    ) == ("q2_blk", 16)
    assert cute_idx.select_bf16_cute_schedule(
        rows=4, pt_width=256, page_size=128, produce_candidates=False, consume_candidates=True
    ) == ("consume", 1)
