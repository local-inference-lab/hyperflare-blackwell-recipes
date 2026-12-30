# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU storage-disjointness contracts for optional disabled wrap_triton operands across components and recipes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import ergo_residual_norm as ergo_rn
from hyperflare_recipes.components import hyperconnection_combine as hc_comb
from hyperflare_recipes.components import tether as tether_mod
from hyperflare_recipes.recipes.kimi3 import residual as kimi_res


class _GridCapture:
    def __init__(self, kernel, launches):
        self._kernel = kernel
        self._launches = launches

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self._launches.append((self._kernel, grid, args, kwargs))

        return _launch


def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    start = storage.data_ptr() + tensor.storage_offset() * tensor.element_size()
    if tensor.numel() == 0:
        return start, start
    span = sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride(), strict=True))
    end = start + (span + 1) * tensor.element_size()
    return start, end


def _assert_mutated_args_disjoint(kernel, args, mutated_names: frozenset[str]):
    raw = kernel if hasattr(kernel, "arg_names") else kernel.fn
    arg_names = list(raw.arg_names)
    assert mutated_names.issubset(arg_names), f"missing mutated names in {raw.__name__}: {mutated_names - set(arg_names)}"
    tensor_args = [
        (arg_names[idx], val)
        for idx, val in enumerate(args)
        if idx < len(arg_names) and isinstance(val, torch.Tensor)
    ]
    spans = [(name, _storage_span(t)) for name, t in tensor_args]
    for i, (name_i, (s_i, e_i)) in enumerate(spans):
        if name_i not in mutated_names:
            continue
        for j, (name_j, (s_j, e_j)) in enumerate(spans):
            if i == j:
                continue
            overlaps = s_i < e_j and s_j < e_i
            assert not overlaps, (
                f"{raw.__name__}: mutated operand {name_i!r} [{s_i:#x}, {e_i:#x}) "
                f"overlaps operand {name_j!r} [{s_j:#x}, {e_j:#x})"
            )


def test_kimi3_residual_mix_wrap_triton_has_no_aliased_mutated_operands(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

    rows, hidden = 4, 256
    prefix = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    blocks = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    output = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    score = torch.zeros((hidden,), dtype=torch.float32)
    norm = torch.ones((hidden,), dtype=torch.bfloat16)
    stream = kimi_res.ResidualStream(prefix, blocks, output)

    stream.mix(None, kimi_res.KEEP, sources=1, write=-1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)
    assert len(launches) == 1
    kernel, _grid, args, _kwargs = launches[0]
    assert kernel is kimi_res._mix
    # Prefix, Blocks, Output, Mixture all contain tl.store in _mix.
    _assert_mutated_args_disjoint(kernel, args, frozenset({"Prefix", "Blocks", "Output", "Mixture"}))
    # delta_stride and mixture_stride are 0 for dummy placeholders, and all kernel args (incl. DELTA_CG) are bound.
    assert len(args) == len(kimi_res._mix.arg_names)
    assert args[8] == 0
    assert args[12] == 0

    with pytest.raises(ValueError, match="requires a delta tensor"):
        stream.mix(None, kimi_res.ADD, sources=1, write=-1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)


def test_ergo_residual_norm_mxfp8_wrap_triton_has_no_aliased_mutated_operands(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

    rows, hidden = 4, 256
    branch = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    residual = torch.zeros((rows, hidden), dtype=torch.float32)
    post_w = torch.ones((hidden,), dtype=torch.float32)
    next_w = torch.ones((hidden,), dtype=torch.float32)
    branch_coef = torch.ones((hidden,), dtype=torch.float32)
    residual_coef = torch.ones((hidden,), dtype=torch.float32)
    x_fp8 = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn)
    x_sf = torch.zeros((rows, hidden // 128), dtype=torch.int32)

    ergo_rn.ergo_residual_norm(
        branch,
        residual,
        post_weight=post_w,
        branch_coef=branch_coef,
        residual_coef=residual_coef,
        next_weight=next_w,
        x_fp8=x_fp8,
        x_sf=x_sf,
        shared_sf=None,
    )
    assert len(launches) == 1
    kernel, _grid, args, kwargs = launches[0]
    assert kernel is ergo_rn._ergo_residual_norm_mxfp8_kernel
    assert kwargs["WRITE_SHARED_SF"] is False
    _assert_mutated_args_disjoint(
        kernel,
        args,
        frozenset({"residual_out_ptr", "next_input_ptr", "x_fp8_ptr", "x_sf_ptr", "shared_sf_ptr"}),
    )
    assert args[-2:] == (0, 0)


@pytest.mark.parametrize("with_norm", [False, True])
def test_hyperconnection_tiled_combine_down_wrap_triton_has_no_aliased_mutated_operands(monkeypatch, with_norm):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))

    tokens, hidden, lowrank = 64, 512, 64
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block_out = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    down_w = torch.zeros((lowrank, 4 * hidden), dtype=torch.bfloat16)
    cn_options = {
        "EPS": 1e-6,
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": lowrank,
        "OUT_ROWS": lowrank,
        "FUSE_MLP": False,
        "BM": 32,
        "BK": 128,
        "CHECK_M": False,
        "enable_fp_fusion": False,
    }
    red_options = {
        "OUT_ROWS": lowrank,
        "R": lowrank,
        "S": 4,
        "HAS_NEXT_INJ": False,
        "BM": 32,
        "enable_fp_fusion": False,
    }
    spec = ((2, 4, 1), cn_options, (2, 1, 1), red_options, lowrank, tokens)

    if with_norm:
        hc_comb.launch_tiled_combine_down(state, block_out, inj, gain, down_w, spec=spec)
    else:
        hc_comb.launch_tiled_combine_down_no_norm(state, block_out, inj, gain, down_w, spec=spec)

    reduce_launches = [
        entry
        for entry in launches
        if entry[0] in (hc_comb._reduce_down_partial_silu, hc_comb._reduce_down_partial_silu_row1)
    ]
    assert len(reduce_launches) == 1
    kernel, _grid, args, kwargs = reduce_launches[0]
    assert kwargs["HAS_NEXT_INJ"] is False
    _assert_mutated_args_disjoint(kernel, args, frozenset({"BOTTLENECK", "INJ_OUT"}))


def test_tether_dyn_conv_k2_prepare_wrap_triton_has_no_aliased_mutated_operands(monkeypatch):
    launches = []
    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _GridCapture(fn, launches))
    monkeypatch.setattr(tether_mod, "gather_rows", lambda src, idx, dst: dst.zero_())

    b, k_blk, d, h = 2, 4, 64, 64
    rows = b * k_blk
    cfg = SimpleNamespace(
        d_draft=d,
        rms_norm_eps=1e-6,
        hc_count=4,
        hidden_size=h,
        use_dynamic_conv=True,
        conv_group_size=16,
        self_num_heads=4,
        self_head_dim=d // 4,
    )
    lw = SimpleNamespace(
        ctx_pre_norm=torch.ones(d, dtype=torch.bfloat16),
        ctx_tanh_gate=torch.ones(d, dtype=torch.bfloat16),
        gdn_pre_norm=None,
        gdn_tanh_gate=None,
        blk_pre_norm=torch.ones(d, dtype=torch.bfloat16),
        blk_tanh_adj_gate=torch.ones(d, dtype=torch.bfloat16),
        mlp_pre_norm=torch.ones(d, dtype=torch.bfloat16),
        attention_conv={"base": torch.ones((2, 2, d), dtype=torch.bfloat16)},
        mlp_conv={"base": torch.ones((2, 2, d), dtype=torch.bfloat16)},
    )
    tw = SimpleNamespace(
        hc_norm=torch.ones((4, h), dtype=torch.bfloat16),
        enorm=torch.ones(h, dtype=torch.bfloat16),
        slot_hc_gate=torch.ones(d, dtype=torch.bfloat16),
        slot_ctx_bias=torch.zeros(d, dtype=torch.bfloat16),
        slot_ctx_scale=torch.ones(d, dtype=torch.bfloat16),
        slot_bonus_gate=torch.ones(d, dtype=torch.bfloat16),
        slot_embeddings=torch.zeros((k_blk, d), dtype=torch.bfloat16),
        slot_ple_gate=torch.ones(d, dtype=torch.bfloat16),
        final_norm=torch.ones(d, dtype=torch.bfloat16),
        pre_head_norm=torch.ones(d, dtype=torch.bfloat16),
        layers=(lw,),
    )
    layer = SimpleNamespace(
        weights=lw,
        cross=lambda normed, **kw: torch.zeros_like(normed),
        gdn=None,
        blk_adj=None,
        conv_a_proj=lambda normed: torch.zeros((rows, 4 * (d // cfg.conv_group_size)), dtype=torch.bfloat16),
        conv_m_proj=lambda normed: torch.zeros((rows, 4 * (d // cfg.conv_group_size)), dtype=torch.bfloat16),
        blk_qkv=lambda x: torch.zeros((rows, 3 * d), dtype=torch.bfloat16),
        blk_o=lambda x: torch.zeros((rows, d), dtype=torch.bfloat16),
        mlp=lambda x: torch.zeros((rows, d), dtype=torch.bfloat16),
    )

    model = object.__new__(tether_mod.PreparedTetherDraft)
    model.config = cfg
    model.tw = tw
    model.batch = b
    model.k_blk = k_blk
    model.rows = rows
    model.hidden_size = d
    model.ple_in_proj = None
    model.ple_lookup = None
    model.target_residual = torch.zeros((4, 4 * h), dtype=torch.bfloat16)
    model.hc_proj = lambda x: torch.zeros((b, 2 * d), dtype=torch.bfloat16)
    model.embedding = lambda *, token_ids, num_rows: torch.zeros((b, h), dtype=torch.bfloat16)
    model.tok_in_proj = lambda x: torch.zeros((b, d), dtype=torch.bfloat16)
    model.layers = (layer,)
    model.out_proj = lambda x: torch.zeros((rows, d), dtype=torch.bfloat16)
    model.shortlist_output = False
    model.vocabulary_size = 16
    model.head = lambda x: torch.zeros((rows, 16), dtype=torch.bfloat16)
    model.selector = SimpleNamespace(prepare_features=lambda x: x)

    metadata = SimpleNamespace(
        token_ids=torch.zeros((rows,), dtype=torch.int64),
        lengths=torch.ones((b,), dtype=torch.int32),
        starts=torch.zeros((b,), dtype=torch.int64),
        state_rows=torch.zeros((b,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, k_blk, 2 * k_blk], dtype=torch.int32),
        page_table=torch.zeros((b, 2), dtype=torch.int32),
        positions=torch.arange(rows, dtype=torch.int64),
    )

    model(metadata)

    prep_launches = [entry for entry in launches if entry[0] is tether_mod._tether_dyn_conv_k2_prepare_kernel]
    assert len(prep_launches) == 2
    for kernel, _grid, args, _kwargs in prep_launches:
        assert args[9] is False  # EMIT_PREV == False for both attention (has_adj=False) and MLP conv.
        _assert_mutated_args_disjoint(kernel, args, frozenset({"y_ptr", "prev_slot_ptr"}))
