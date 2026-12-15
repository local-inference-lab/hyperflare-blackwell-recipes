# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 row-sharded page-table slicing and hoisted DMA image mask invariants."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention, decoder
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionGeometry,
    CompressionGeometry,
    ShardAttentionInputs,
    _slice_shard_page_table,
)


class _StubTableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, *args):
        pass


def _make_page_table(layout: str, tokens: int, pages: int) -> torch.Tensor:
    if layout == "stride_0_1":
        pt = torch.arange(pages, dtype=torch.int32).view(1, pages).expand(tokens, pages)
        assert pt.stride() == (0, 1)
        return pt
    if layout == "stride_0_2":
        pt = torch.arange(pages * 2, dtype=torch.int32).view(1, pages * 2)[:, ::2].expand(tokens, pages)
        assert pt.stride() == (0, 2)
        return pt
    if layout == "contiguous_multi":
        pt = torch.arange(tokens * pages, dtype=torch.int32).view(tokens, pages)
        assert pt.stride() == (pages, 1)
        return pt
    raise ValueError(f"unexpected layout {layout!r}")


@pytest.mark.parametrize("layout", ["stride_0_1", "stride_0_2", "contiguous_multi"])
def test_token_page_table_slicing_guards_both_strides_across_attention_and_decoder(layout):
    tokens, world, pages = 16, 4, 8
    half = tokens // 2
    st = half // world
    ra = torch.tensor([2, 3], dtype=torch.int64)
    rb = torch.tensor([10, 11], dtype=torch.int64)
    pt = _make_page_table(layout, tokens, pages)
    expect_zero_copy = layout == "stride_0_1"

    # 1. PreparedAttention.run_shard_mla_wo and run_shard_mla_wo_source fallback sites.
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.row_shard_attention = True
    attn.ratio = 2
    attn.half_tokens = half
    attn.shard_tokens = st
    attn.global_kv = None
    attn.token_offsets = torch.arange(tokens, dtype=torch.int64)
    attn.window_writer = lambda wv, slots, *, cache: None
    seen_pts = []

    def fake_attend(query, win_idx, win_len, *, indexed_indices, indexed_lengths, page_table, **kw):
        seen_pts.append(("mla", page_table))
        return None, torch.zeros((st, 16), dtype=torch.bfloat16)

    attn._attend_and_project = fake_attend
    attn.selectors = (
        lambda iq, iw, page_table, length, active: (
            seen_pts.append(("idx", page_table)) or torch.zeros((st, 4), dtype=torch.int32)
        ),
    )
    attn.indexer_query_rows = st

    geom = CompressionGeometry(
        slots=torch.arange(tokens, dtype=torch.int32),
        lengths=torch.ones((tokens,), dtype=torch.int32),
        index_lengths=torch.ones((tokens,), dtype=torch.int32),
        active_width=torch.tensor([1], dtype=torch.int32),
        position=torch.arange(tokens, dtype=torch.int64),
    )
    indices = SimpleNamespace(
        window_slots=torch.arange(tokens, dtype=torch.int32),
        window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
        window_lengths=torch.ones((tokens,), dtype=torch.int32),
        compressed=lambda ratio: geom,
    )
    meta = SimpleNamespace(token_page_table=pt)
    attn.run_shard_mla_wo_source(
        torch.zeros((st, 64, 512), dtype=torch.bfloat16),
        torch.zeros((half, 512), dtype=torch.bfloat16),
        torch.zeros((st, 32, 128), dtype=torch.bfloat16),
        torch.zeros((st, 32), dtype=torch.bfloat16),
        meta,
        (torch.zeros((tokens, 4), dtype=torch.int32), None, None),
        indices=indices,
        window_cache="wc",
        half_idx=0,
        shard_rows=ra,
        layer_angles=torch.zeros((st, 64), dtype=torch.float32),
    )
    assert [tag for tag, _ in seen_pts] == ["idx", "mla"]
    expected_ra = torch.index_select(pt, 0, ra)
    for _, got_pt in seen_pts:
        assert got_pt.shape == (st, pages)
        assert got_pt.stride(1) == 1
        assert torch.equal(got_pt, expected_ra)
        if expect_zero_copy:
            assert got_pt.stride(0) == 0
            assert got_pt.data_ptr() == pt.data_ptr()
        else:
            assert got_pt.is_contiguous()
            assert got_pt.data_ptr() != pt.data_ptr()

    # 2. PreparedDecoder.__call__ shard_inputs page_table setup for DMA and RoCE paths.
    expected_rb = torch.index_select(pt, 0, rb)
    for mode in ("dma", "roce"):
        dec = object.__new__(decoder.PreparedDecoder)
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-6}),
            norm=torch.ones((16,), dtype=torch.bfloat16),
        )
        dec.vision = None
        dec.table_requests = _StubTableRequests()
        dec.embedding = lambda *, token_ids, num_rows: torch.zeros((tokens, 16), dtype=torch.bfloat16)
        dec.encoder_only = True
        dec.row_shard_dma = mode == "dma"
        dec.row_shard_attention = mode == "dma"
        dec.row_shard_roce = mode == "roce"
        dec.row_shard_roce_attn = mode == "roce"
        dec.shard_tokens = st
        dec.half_tokens = half
        dec.shard_rows_a = ra
        dec.shard_rows_b = rb
        dec.shard_rows = ra
        dec.staging_shape = None
        dec.aux_layers = ()
        dec.dfly2_indices = False
        dec.index_capture_layers = ()
        dec.engram_consumers = {}
        dec.engram_overlaps = {}
        dec.ffn_engram_overlaps = {}
        dec.engram_projects = {}
        dec.window_metadata = lambda m: AttentionGeometry(
            window_slots=torch.arange(tokens, dtype=torch.int32),
            window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
            window_lengths=torch.ones((tokens,), dtype=torch.int32),
            window_page_size=128,
            position=torch.arange(tokens, dtype=torch.int64),
            ratios={2: geom},
            angles={},
        )
        observed_shard_inputs = []

        class ProbeLayer:
            boundary = None
            has_image_mask = False
            row_shard_dma = mode == "dma"
            row_shard_roce = mode == "roce"
            attention = SimpleNamespace(use_request_page_table=False)

            def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
                observed_shard_inputs.append(kw["shard_inputs"])
                return incoming, pre_mix, None, selection

        dec.layers = [ProbeLayer()]
        dec.encoder_boundary = lambda *a: None
        full_meta = SimpleNamespace(
            token_ids=torch.zeros(tokens, dtype=torch.int64),
            positions=torch.arange(tokens, dtype=torch.int64),
            lengths=torch.tensor([tokens], dtype=torch.int32),
            live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
            requests=torch.zeros(tokens, dtype=torch.int64),
            token_page_table=pt,
        )
        dec(full_meta)
        assert len(observed_shard_inputs) == 1
        si = observed_shard_inputs[0]
        if mode == "dma":
            pt_a, pt_b = si.page_table
            assert pt_a.stride(1) == 1 and pt_b.stride(1) == 1
            assert torch.equal(pt_a, expected_ra)
            assert torch.equal(pt_b, expected_rb)
            if expect_zero_copy:
                assert pt_a is pt_b
                assert pt_a.stride(0) == 0 and pt_a.data_ptr() == pt.data_ptr()
            else:
                assert pt_a.is_contiguous() and pt_b.is_contiguous()
                assert pt_a.data_ptr() != pt.data_ptr()
        else:
            assert si.page_table.stride(1) == 1
            assert torch.equal(si.page_table, expected_ra)
            if expect_zero_copy:
                assert si.page_table.stride(0) == 0 and si.page_table.data_ptr() == pt.data_ptr()
            else:
                assert si.page_table.is_contiguous()
                assert si.page_table.data_ptr() != pt.data_ptr()


def test_hoisted_image_mask_dma_shares_encoder_tuple_and_resets_after_boundary():
    tokens, world, hidden = 16, 4, 8
    half = tokens // 2
    st = half // world
    ra = torch.tensor([0, 1], dtype=torch.int64)
    rb = torch.tensor([8, 9], dtype=torch.int64)
    enc_tokens = torch.tensor(
        [129280, 5, 6, 7, 8, 9, 10, 11, 12, 129285, 13, 14, 15, 16, 17, 18],
        dtype=torch.int64,
    )
    suffix_tokens = torch.tensor([1, 129300, 2, 129301], dtype=torch.int64)
    suffix_meta = SimpleNamespace(
        token_ids=suffix_tokens,
        positions=torch.arange(4, dtype=torch.int64),
        sample_indices=torch.arange(4, dtype=torch.int64),
        lengths=torch.tensor([4], dtype=torch.int32),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
        requests=torch.zeros(4, dtype=torch.int64),
    )

    dec = object.__new__(decoder.PreparedDecoder)
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=2, text={"rms_norm_eps": 1e-6}),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    dec.vision = None
    dec.table_requests = _StubTableRequests()
    dec.embedding = lambda *, token_ids, num_rows: torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    dec.encoder_only = False
    dec.packing = object()
    dec.mode = "verify"
    dec.compact_head = True
    dec.compact_logits = True
    dec.scoring = None
    dec.head = lambda x, **kw: x
    dec.row_shard_dma = True
    dec.row_shard_attention = False
    dec.row_shard_roce = False
    dec.row_shard_roce_attn = False
    dec.shard_tokens = st
    dec.half_tokens = half
    dec.shard_rows_a = ra
    dec.shard_rows_b = rb
    dec.staging_shape = None
    dec.aux_layers = ()
    dec.auxiliary_shape = (4, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.dfly2_indices = False
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.window_metadata = lambda m: None
    dec.suffix_window_metadata = lambda m, replay_start=None: None

    seen_masks = []

    class EncLayer:
        boundary = None
        has_image_mask = True
        row_shard_dma = True
        row_shard_roce = False

        def __call__(self, incoming, pre_mix, metadata, indices, selection, *, image_mask=None, **kw):
            seen_masks.append(("enc", image_mask))
            return incoming, pre_mix, None, selection

    class DecBoundaryLayer:
        has_image_mask = True
        row_shard_dma = False
        row_shard_roce = False
        attention = SimpleNamespace(selectors=(None,))

        def boundary(self, incoming, pre_mix, metadata, indices, selector):
            suffix = SimpleNamespace(metadata=suffix_meta, replay_start=0)
            res = torch.zeros((4, 4, hidden), dtype=torch.bfloat16)
            mix = torch.zeros((4, 4), dtype=torch.float32)
            return suffix, (res, mix, None, None), mix

        def __call__(self, incoming, pre_mix, metadata, indices, selection, *, image_mask=None, **kw):
            seen_masks.append(("dec", image_mask))
            res = torch.zeros((4, 4, hidden), dtype=torch.bfloat16)
            mix = torch.zeros((4, 4), dtype=torch.float32)
            return (res,), mix, None, selection

    dec.layers = [EncLayer(), EncLayer(), DecBoundaryLayer()]
    enc_meta = SimpleNamespace(
        token_ids=enc_tokens,
        positions=torch.arange(tokens, dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        requests=torch.zeros(tokens, dtype=torch.int64),
    )
    dec(enc_meta)

    assert len(seen_masks) == 3
    assert seen_masks[0][0] == "enc" and seen_masks[1][0] == "enc"
    assert isinstance(seen_masks[0][1], tuple) and len(seen_masks[0][1]) == 2
    assert seen_masks[0][1] is seen_masks[1][1]
    assert seen_masks[0][1][0].tolist() == [True, False]
    assert seen_masks[0][1][1].tolist() == [False, True]
    assert seen_masks[2][0] == "dec"
    assert isinstance(seen_masks[2][1], torch.Tensor)
    assert seen_masks[2][1].tolist() == [False, True, False, True]


@pytest.mark.parametrize("mask_kind", ["tuple", "tuple_with_none", "tensor", "none"])
def test_run_row_shard_dma_accepts_pre_sharded_tuple_and_preserves_direct_fallback(monkeypatch, mask_kind):
    tokens, world, hidden, top_k = 16, 4, 8, 2
    half = tokens // 2
    st = half // world
    ra = torch.tensor([0, 1], dtype=torch.int64)
    rb = torch.tensor([8, 9], dtype=torch.int64)
    token_ids = torch.tensor(
        [129280, 5, 6, 7, 8, 9, 10, 11, 12, 129285, 13, 14, 15, 16, 17, 18],
        dtype=torch.int64,
    )
    full_mask = token_ids >= 129280
    expected_a = torch.index_select(full_mask, 0, ra)
    expected_b = torch.index_select(full_mask, 0, rb)

    class _StubCollective:
        def __init__(self, fn):
            self.fn = fn

        def start(self, source, *, dependencies=(), copy_input=True, anchors=()):
            return SimpleNamespace(source=source, output=self.fn(source))

        def finish(self, pending, dependency):
            return pending.output

    layer = object.__new__(decoder.PreparedLayer)
    layer.row_shard_dma = True
    layer.row_shard_attention = False
    layer.pipelined_attn_hc = False
    layer.pipelined_attn = "full"
    layer.defer_mlp_b = False
    layer.world_size = world
    layer.half_tokens = half
    layer.shard_tokens = st
    layer.shard_rows_a = ra
    layer.shard_rows_b = rb
    layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
    layer.shard_offset_b = torch.tensor([half], dtype=torch.int32)
    layer.engram = None
    layer.has_image_mask = True
    layer.attn_quantizer_plan = None
    layer.ffn_quantizer_plan = None
    layer.ffn_local_shapes = None
    layer.ffn_meta_scale_cols = 0

    layer.attention_hc = lambda src, *, pre_mix, pre_out: (
        src,
        torch.zeros((st, 4), dtype=torch.float32),
        torch.zeros((st, 4, 4), dtype=torch.float32),
        torch.zeros((st, hidden), dtype=torch.bfloat16),
    )
    layer.cr_attn_gather_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_attn_gather_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.attention = SimpleNamespace(
        mode="prefill",
        init_window_cache=lambda m, dev: "wc",
        run_half=lambda norm, m, sel, **kw: norm,
        commit=lambda *a: None,
    )
    layer.cr_att_0 = _StubCollective(lambda full: full[:st].clone())
    layer.cr_att_1 = _StubCollective(lambda full: full[:st].clone())
    layer.ffn_hc = lambda att, r, p, c, *, pre_mix, pre_out: (r, p, c, att)
    layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 4), dtype=torch.float32)

    observed_masks = []

    def fake_router(logits, *, image_mask=None, num_valid_tokens=None):
        observed_masks.append(None if image_mask is None else image_mask.clone())
        return RouterScratch(
            torch.zeros((logits.shape[0], top_k), dtype=torch.float32),
            torch.zeros((logits.shape[0], top_k), dtype=torch.int32),
            torch.ones((logits.shape[0], top_k), dtype=torch.float32),
        )

    layer.router = fake_router
    layer.cr_ffn_vals_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_meta_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_vals_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_meta_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
    layer.experts = lambda vals, ids, weights, **kw: vals
    layer.shared = lambda vals, **kw: vals
    layer.cr_mlp_0 = _StubCollective(lambda full: full[:st].clone())
    layer.cr_mlp_1 = _StubCollective(lambda full: full[:st].clone())
    layer.post = lambda mlp_sh, res, post, comb: res

    index_select_calls = []
    orig_index_select = torch.index_select

    def counting_index_select(tensor, dim, index):
        index_select_calls.append(tensor.dtype)
        return orig_index_select(tensor, dim, index)

    monkeypatch.setattr(torch, "index_select", counting_index_select)

    if mask_kind == "tuple":
        mask_arg = (expected_a, expected_b)
    elif mask_kind == "tuple_with_none":
        mask_arg = (expected_a, None)
    elif mask_kind == "tensor":
        mask_arg = full_mask
    else:
        mask_arg = None

    meta = SimpleNamespace(
        token_ids=token_ids,
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )
    incoming = (
        torch.zeros((st, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((st, 4, hidden), dtype=torch.bfloat16),
    )
    pm = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    layer._run_row_shard_dma(incoming, pm, meta, "indices", (None, None, None), image_mask=mask_arg)

    assert len(observed_masks) == 2
    assert torch.equal(observed_masks[0], expected_a)
    if mask_kind == "tuple_with_none":
        assert observed_masks[1] is None
        assert index_select_calls == []
    else:
        assert torch.equal(observed_masks[1], expected_b)
        if mask_kind == "tuple":
            assert index_select_calls == []
        else:
            assert index_select_calls == [torch.bool, torch.bool]


@pytest.mark.parametrize("layout", ["stride_0_1", "stride_0_2", "contiguous_multi"])
def test_prepared_attention_roce_fallback_uses_shared_page_table_slicer(monkeypatch, layout):
    tokens, world, pages = 16, 4, 8
    st = tokens // world
    shard_rows = torch.arange(st, 2 * st, dtype=torch.int64)
    pt = _make_page_table(layout, tokens, pages)
    expected_pt = torch.index_select(pt, 0, shard_rows)
    expect_zero_copy = layout == "stride_0_1"

    attn = object.__new__(ds_attention.PreparedAttention)
    attn.layer = 2
    attn.mode = "prefill"
    attn.ratio = 2
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.eps = 1e-6
    attn.owns_window_metadata = False
    attn.shard_rows = shard_rows
    attn.window_page_size = 128 + tokens
    attn.window = torch.zeros((1, attn.window_page_size * 528), dtype=torch.uint8)
    attn.projections = {
        "qkv_a": lambda src: torch.zeros((src.shape[0], 1792), dtype=torch.bfloat16),
    }
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda vals, ang: vals)
    attn.concurrent_query = None
    attn._project_q_b_with_rope = lambda ql, ang, encoded_bases=None: torch.zeros((st, 1, 64), dtype=torch.bfloat16)
    attn.window_gather = lambda wv: wv.repeat(world, 1)
    attn.window_writer = lambda *a, **kw: None
    attn.global_kv = None
    attn.use_request_page_table = False
    attn.indexer_query_rows = st
    attn.candidate_source = 10
    attn._project_index_q_with_rope = lambda ql, ang, rows: torch.zeros((rows, 1, 128), dtype=torch.bfloat16)
    attn.index_weight = lambda src: torch.ones((src.shape[0], 32), dtype=torch.float32)
    attn.token_offsets = torch.arange(st, dtype=torch.int64)
    attn.output_projection = lambda attended, *, positions, cos_sin_cache: attended.squeeze(1)
    attn.commit = lambda *a, **kw: None
    monkeypatch.setattr(ds_attention, "gather_rows", lambda *a, **kw: None)

    seen_pts = []

    class _ProbeSelector:
        cache = "cache"
        uses_multiquery = False

        def __call__(self, iq, iw, page_table, lengths, active_width, **kw):
            seen_pts.append(("idx", page_table))
            return torch.zeros((iq.shape[0], 4), dtype=torch.int32)

    attn.selectors = [_ProbeSelector()]

    def fake_attention(q, win_idx, win_len, *, indexed_indices, indexed_lengths, page_table, window):
        seen_pts.append(("mla", page_table))
        return q

    attn.attention = fake_attention

    geom = CompressionGeometry(
        slots=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.ones((tokens,), dtype=torch.int32),
        index_lengths=torch.ones((tokens,), dtype=torch.int32),
        active_width=torch.tensor([1], dtype=torch.int32),
        position=torch.arange(tokens, dtype=torch.int64),
    )
    indices = AttentionGeometry(
        window_slots=torch.arange(tokens, dtype=torch.int64),
        window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
        window_lengths=torch.ones((tokens,), dtype=torch.int32),
        window_page_size=attn.window_page_size,
        position=torch.arange(tokens, dtype=torch.int64),
        ratios={2: geom},
        angles={(True, 0): torch.zeros((tokens, 64), dtype=torch.float32)},
    )
    meta = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        state_rows=torch.zeros((1,), dtype=torch.int64),
        requests=torch.zeros((tokens,), dtype=torch.int64),
        token_page_table=pt,
    )
    src = torch.zeros((st, 16), dtype=torch.bfloat16)
    sel_in = (torch.zeros((st, 4), dtype=torch.int32), None, None)
    wc = torch.zeros((1, attn.window_page_size * 528), dtype=torch.uint8)

    # Check both shard_inputs=None and shard_inputs with page_table=None.
    sh_without_pt = ShardAttentionInputs(
        window_indices=indices.window_indices.index_select(0, shard_rows),
        window_lengths=indices.window_lengths.index_select(0, shard_rows),
        angles={(True, 0): indices.angles[(True, 0)].index_select(0, shard_rows)},
        index_lengths={2: geom.index_lengths.index_select(0, shard_rows)},
        compressed_lengths={2: geom.lengths.index_select(0, shard_rows)},
        page_table=None,
    )
    for sh_arg in (None, sh_without_pt):
        seen_pts.clear()
        attn(src, meta, sel_in, indices=indices, window_cache=wc, shard_inputs=sh_arg)
        assert [tag for tag, _ in seen_pts] == ["idx", "mla"]
        for _, got_pt in seen_pts:
            assert got_pt.shape == (st, pages)
            assert got_pt.stride(1) == 1
            assert torch.equal(got_pt, expected_pt)
            if expect_zero_copy:
                assert got_pt.stride(0) == 0
                assert got_pt.data_ptr() == pt.data_ptr()
            else:
                assert got_pt.is_contiguous()
                assert got_pt.data_ptr() != pt.data_ptr()


def test_short_broadcast_page_table_falls_back_to_index_select_without_truncation():
    pages = 8
    short_rows, shard_tokens = 2, 4
    short_pt = torch.arange(pages, dtype=torch.int32).view(1, pages).expand(short_rows, pages)
    assert short_pt.stride() == (0, 1)
    assert short_pt.shape == (short_rows, pages)

    valid_rows = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    got = _slice_shard_page_table(short_pt, shard_tokens, valid_rows)
    expected = torch.index_select(short_pt, 0, valid_rows)
    assert got.shape == (shard_tokens, pages)
    assert got.is_contiguous()
    assert got.data_ptr() != short_pt.data_ptr()
    assert torch.equal(got, expected)

    # Out-of-bounds indices must raise via index_select rather than returning a truncated view.
    oob_rows = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    with pytest.raises(IndexError):
        _slice_shard_page_table(short_pt, shard_tokens, oob_rows)

    # Verify decoder DMA and RoCE ShardAttentionInputs setup inherit the same self-validating fallback.
    tokens = 16
    half = tokens // 2
    geom = CompressionGeometry(
        slots=torch.arange(tokens, dtype=torch.int32),
        lengths=torch.ones((tokens,), dtype=torch.int32),
        index_lengths=torch.ones((tokens,), dtype=torch.int32),
        active_width=torch.tensor([1], dtype=torch.int32),
        position=torch.arange(tokens, dtype=torch.int64),
    )
    for mode in ("dma", "roce"):
        dec = object.__new__(decoder.PreparedDecoder)
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-6}),
            norm=torch.ones((16,), dtype=torch.bfloat16),
        )
        dec.vision = None
        dec.table_requests = _StubTableRequests()
        dec.embedding = lambda *, token_ids, num_rows: torch.zeros((tokens, 16), dtype=torch.bfloat16)
        dec.encoder_only = True
        dec.row_shard_dma = mode == "dma"
        dec.row_shard_attention = mode == "dma"
        dec.row_shard_roce = mode == "roce"
        dec.row_shard_roce_attn = mode == "roce"
        dec.shard_tokens = shard_tokens
        dec.half_tokens = half
        dec.shard_rows_a = valid_rows
        dec.shard_rows_b = valid_rows
        dec.shard_rows = valid_rows
        dec.staging_shape = None
        dec.aux_layers = ()
        dec.dfly2_indices = False
        dec.index_capture_layers = ()
        dec.engram_consumers = {}
        dec.engram_overlaps = {}
        dec.ffn_engram_overlaps = {}
        dec.engram_projects = {}
        dec.window_metadata = lambda m: AttentionGeometry(
            window_slots=torch.arange(tokens, dtype=torch.int32),
            window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
            window_lengths=torch.ones((tokens,), dtype=torch.int32),
            window_page_size=128,
            position=torch.arange(tokens, dtype=torch.int64),
            ratios={2: geom},
            angles={},
        )
        observed = []

        class _ProbeLayer:
            boundary = None
            has_image_mask = False
            row_shard_dma = mode == "dma"
            row_shard_roce = mode == "roce"
            attention = SimpleNamespace(use_request_page_table=False)

            def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
                observed.append(kw["shard_inputs"])
                return incoming, pre_mix, None, selection

        dec.layers = [_ProbeLayer()]
        dec.encoder_boundary = lambda *a: None
        meta = SimpleNamespace(
            token_ids=torch.zeros(tokens, dtype=torch.int64),
            positions=torch.arange(tokens, dtype=torch.int64),
            lengths=torch.tensor([tokens], dtype=torch.int32),
            live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
            requests=torch.zeros(tokens, dtype=torch.int64),
            token_page_table=short_pt,
        )
        dec(meta)
        si = observed[0]
        if mode == "dma":
            pt_a, pt_b = si.page_table
            assert pt_a.shape == (shard_tokens, pages) and pt_b.shape == (shard_tokens, pages)
            assert pt_a.is_contiguous() and pt_b.is_contiguous()
            assert torch.equal(pt_a, expected) and torch.equal(pt_b, expected)
        else:
            assert si.page_table.shape == (shard_tokens, pages)
            assert si.page_table.is_contiguous()
            assert torch.equal(si.page_table, expected)


@pytest.mark.parametrize(
    "bad_mask",
    [
        (),
        (torch.zeros((2,), dtype=torch.bool),),
        (torch.zeros((2,), dtype=torch.bool),) * 3,
        (torch.zeros((4,), dtype=torch.bool), torch.zeros((2,), dtype=torch.bool)),
        (torch.zeros((2,), dtype=torch.bool), torch.zeros((3,), dtype=torch.bool)),
        (torch.zeros((2, 1), dtype=torch.bool), torch.zeros((2,), dtype=torch.bool)),
        (torch.tensor(True), torch.zeros((2,), dtype=torch.bool)),
    ],
)
def test_run_row_shard_dma_rejects_malformed_image_mask_tuple(bad_mask):
    tokens, world, hidden = 16, 4, 8
    half = tokens // 2
    st = half // world
    layer = object.__new__(decoder.PreparedLayer)
    layer.row_shard_dma = True
    layer.row_shard_attention = False
    layer.pipelined_attn_hc = False
    layer.pipelined_attn = "full"
    layer.defer_mlp_b = False
    layer.world_size = world
    layer.half_tokens = half
    layer.shard_tokens = st
    layer.shard_rows_a = torch.tensor([0, 1], dtype=torch.int64)
    layer.shard_rows_b = torch.tensor([8, 9], dtype=torch.int64)
    layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
    layer.shard_offset_b = torch.tensor([half], dtype=torch.int32)
    layer.engram = None
    layer.has_image_mask = True

    router_called = []
    layer.router = lambda *a, **kw: router_called.append(True)

    meta = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )
    incoming = (
        torch.zeros((st, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((st, 4, hidden), dtype=torch.bfloat16),
    )
    pm = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match="pre-sharded row_shard_dma image_mask"):
        layer._run_row_shard_dma(incoming, pm, meta, "indices", (None, None, None), image_mask=bad_mask)
    assert router_called == []
