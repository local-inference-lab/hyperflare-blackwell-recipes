# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA make_fx, compile_forward, and CUDAGraph verification for DeepSeek V4.1 row-sharded metadata."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention, decoder
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionGeometry,
    CompressionGeometry,
)
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


class _StubTableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, *args):
        pass


class _StubCollective:
    def __init__(self, fn):
        self.fn = fn

    def start(self, source, *, dependencies=(), copy_input=True, anchors=()):
        return SimpleNamespace(source=source, output=self.fn(source))

    def finish(self, pending, dependency):
        return pending.output


def _make_encoder_layer(
    mode: str,
    layer_idx: int,
    *,
    tokens: int,
    world: int,
    half: int,
    st: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    ra: torch.Tensor,
    rb: torch.Tensor,
    rs: torch.Tensor,
) -> decoder.PreparedLayer:
    layer = object.__new__(decoder.PreparedLayer)
    layer.boundary = None
    layer.engram = None
    layer.has_image_mask = True
    layer.world_size = world
    layer.half_tokens = half
    layer.shard_tokens = st
    layer.attn_quantizer_plan = None
    layer.ffn_quantizer_plan = None
    layer.ffn_local_shapes = None
    layer.ffn_meta_scale_cols = 0

    if mode == "dma":
        is_source = layer_idx == 0
        layer.row_shard_dma = True
        layer.row_shard_roce = False
        layer.row_shard_attention = True
        layer.pipelined_attn_hc = False
        layer.pipelined_attn = "mla_wo" if is_source else "full"
        layer.p2p_kv_gather = False
        layer.defer_mlp_b = False
        layer.shard_rows_a = ra
        layer.shard_rows_b = rb
        layer.shard_offset_a = torch.tensor([0], dtype=torch.int32, device=device)
        layer.shard_offset_b = torch.tensor([half], dtype=torch.int32, device=device)

        attn = object.__new__(ds_attention.PreparedAttention)
        attn.mode = "prefill"
        attn.row_shard_attention = True
        attn.ratio = 2
        attn.half_tokens = half
        attn.shard_tokens = st
        attn.global_kv = None
        attn.token_offsets = torch.arange(tokens, dtype=torch.int64, device=device)
        attn.window_writer = lambda wv, slots, *, cache: None
        attn.init_window_cache = lambda m, dev: torch.zeros((1, 8), dtype=torch.uint8, device=dev)
        attn.commit = lambda *a, **kw: None
        attn.indexer_query_rows = st

        def run_shard_local(norm_sh, *, indices, shard_rows, half_idx=None, shard_inputs=None):
            angles = (
                shard_inputs.angles[(True, 0)][half_idx]
                if shard_inputs is not None and (True, 0) in shard_inputs.angles
                else torch.index_select(indices.angles[(True, 0)], 0, shard_rows)
            )
            q_sh = norm_sh.unsqueeze(1)
            kv_sh = norm_sh
            if is_source:
                iq_sh = norm_sh.unsqueeze(1)
                iw_sh = norm_sh[:, :4].float()
                return q_sh, kv_sh, iq_sh, iw_sh, angles
            return q_sh, kv_sh, angles

        if is_source:
            attn.run_shard_mla_wo_local = run_shard_local

            def _dma_selector(iq, iw, page_table, length, active, *, quantized=None, output=None, **kw):
                selected = page_table[:, :4].to(torch.int32) + length[:, None]
                if output is not None:
                    output.zero_()
                    output[:, :4].copy_(selected)
                    return output
                return selected

            attn.selectors = (_dma_selector,)
        else:
            attn.run_shard_qkv_q = run_shard_local
            attn.selectors = ()

        def dma_attention(
            query,
            win_idx,
            win_len,
            *,
            indexed_indices,
            indexed_lengths,
            page_table,
            window,
        ):
            # Fold page_table and selected indices directly into the BF16 attention output so
            # any page-table or selection discrepancy alters final decoder outputs.
            pt_signal = page_table[:, :hidden].to(torch.float32) * 0.03125
            sel_signal = indexed_indices.to(torch.float32).sum(dim=-1, keepdim=True) * 0.015625
            return (query.squeeze(1).float() + pt_signal + sel_signal).to(torch.bfloat16).unsqueeze(1)

        attn.attention = dma_attention
        attn.output_projection = lambda attended, *, positions, cos_sin_cache: attended.squeeze(1)
        layer.attention = attn

        def fake_attn_hc(src, *, pre_mix, pre_out):
            pre_out.copy_(pre_mix)
            return (
                src,
                torch.ones((st, 4), dtype=torch.float32, device=src.device),
                torch.eye(4, dtype=torch.float32, device=src.device).unsqueeze(0).expand(st, 4, 4).contiguous(),
                src[:, 0, :],
            )

        def fake_ffn_hc(att, r, p, c, *, pre_mix, pre_out):
            pre_out.copy_(pre_mix)
            return r, p, c, att

        layer.attention_hc = fake_attn_hc
        layer.cr_kv_gather_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_kv_gather_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.ffn_hc = fake_ffn_hc
        layer.router_projection = lambda norm: norm[:, :4].float()

        def fake_router(logits, *, image_mask=None, num_valid_tokens=None):
            mask_f = (
                image_mask.to(torch.float32).unsqueeze(-1)
                if image_mask is not None
                else torch.zeros((logits.shape[0], 1), dtype=torch.float32, device=logits.device)
            )
            weights = (mask_f + 0.5).expand(logits.shape[0], top_k).contiguous()
            ids = torch.arange(top_k, dtype=torch.int32, device=logits.device).unsqueeze(0).expand(logits.shape[0], top_k).contiguous()
            return RouterScratch(logits[:, :top_k].contiguous(), ids, weights)

        layer.router = fake_router
        layer.cr_ffn_vals_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_0 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_vals_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_1 = _StubCollective(lambda sh: sh.repeat(world, 1))
        layer.experts = lambda vals, ids, weights, **kw: (
            vals.float() + weights.sum(dim=-1, keepdim=True) * 0.25
        ).to(torch.bfloat16)
        layer.shared = lambda vals, **kw: (vals.float() * 0.5).to(torch.bfloat16)
        layer.cr_mlp_0 = _StubCollective(lambda full: full[:st].clone())
        layer.cr_mlp_1 = _StubCollective(lambda full: full[:st].clone())
        layer.post = lambda mlp_sh, res, post, comb: res + mlp_sh[:, None, :]
        return layer

    # RoCE row-sharded encoder layer exercising PreparedLayer._run_row_shard_roce -> PreparedAttention._run.
    layer.row_shard_dma = False
    layer.row_shard_roce = True
    layer.row_shard_attn = True
    layer.shard_rows = rs
    layer.shard_offset = torch.tensor([0], dtype=torch.int32, device=device)

    attn = object.__new__(ds_attention.PreparedAttention)
    attn.layer = layer_idx
    attn.mode = "prefill"
    attn.ratio = 2
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.eps = 1e-6
    attn.owns_window_metadata = False
    attn.shard_rows = rs
    attn.window_page_size = 128 + tokens
    attn.window = torch.zeros((2, attn.window_page_size * 528), dtype=torch.uint8, device=device)
    attn.projections = {
        "qkv_a": lambda src: torch.cat(
            (
                src.repeat(1, (1280 + hidden - 1) // hidden)[:, :1280],
                src.repeat(1, (512 + hidden - 1) // hidden)[:, :512],
            ),
            dim=1,
        ),
    }
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda vals, ang: vals)
    attn.concurrent_query = None
    attn._project_q_b_with_rope = lambda ql, ang, encoded_bases=None: ql[:, :hidden].unsqueeze(1)
    attn.window_gather = lambda wv: wv.repeat(world, 1)
    attn.window_writer = lambda *a, **kw: None
    attn.global_kv = None
    attn.use_request_page_table = False
    attn.indexer_query_rows = st
    attn.candidate_source = 10
    attn._project_index_q_with_rope = lambda ql, ang, rows: ql[:, :hidden].unsqueeze(1)
    attn.index_weight = lambda src: torch.ones((src.shape[0], 4), dtype=torch.float32, device=src.device)
    attn.token_offsets = torch.arange(st, dtype=torch.int64, device=device)
    attn.output_projection = lambda attended, *, positions, cos_sin_cache: attended.squeeze(1)
    attn.commit = lambda *a, **kw: None

    class _RoceSelector:
        cache = "cache"
        uses_multiquery = False

        def __call__(self, iq, iw, page_table, lengths, active_width, **kw):
            return page_table[:, :4].to(torch.int32) + lengths[:, None]

    attn.selectors = [_RoceSelector()] if layer_idx == 0 else []

    def roce_attention(q, win_idx, win_len, *, indexed_indices, indexed_lengths, page_table, window):
        pt_signal = page_table[:, :hidden].to(torch.float32) * 0.03125
        sel_signal = indexed_indices.to(torch.float32).sum(dim=-1, keepdim=True) * 0.015625
        return (q.squeeze(1).float() + pt_signal + sel_signal).to(torch.bfloat16).unsqueeze(1)

    attn.attention = roce_attention
    layer.attention = attn

    def fake_roce_attn_hc(src, *, pre_mix, pre_out):
        pre_out.copy_(pre_mix)
        return (
            src,
            torch.ones((st, 4), dtype=torch.float32, device=src.device),
            torch.eye(4, dtype=torch.float32, device=src.device).unsqueeze(0).expand(st, 4, 4).contiguous(),
            src[:, 0, :],
        )

    def fake_roce_ffn_hc(att, r, p, c, *, pre_mix, pre_out):
        pre_out.copy_(pre_mix)
        return r, p, c, att

    layer.attention_hc = fake_roce_attn_hc
    layer.ffn_hc = fake_roce_ffn_hc
    layer.router_projection = lambda norm: norm[:, :4].float()

    def fake_router(logits, *, image_mask=None, num_valid_tokens=None):
        mask_f = (
            image_mask.to(torch.float32).unsqueeze(-1)
            if image_mask is not None
            else torch.zeros((logits.shape[0], 1), dtype=torch.float32, device=logits.device)
        )
        weights = (mask_f + 0.5).expand(logits.shape[0], top_k).contiguous()
        ids = torch.arange(top_k, dtype=torch.int32, device=logits.device).unsqueeze(0).expand(logits.shape[0], top_k).contiguous()
        return RouterScratch(logits[:, :top_k].contiguous(), ids, weights)

    layer.router = fake_router
    layer.cr_ffn_vals = None
    layer.ffn_vals_gather = lambda sh: sh.repeat(world, 1)
    layer.ffn_meta_gather = lambda sh: sh.repeat(world, 1)
    layer.experts = lambda vals, ids, weights, **kw: (
        vals.float() + weights.sum(dim=-1, keepdim=True) * 0.25
    ).to(torch.bfloat16)
    layer.shared = lambda vals, **kw: (vals.float() * 0.5).to(torch.bfloat16)
    layer.mlp_reduce = lambda full, **kw: full[:st].clone()
    layer.post = lambda mlp_sh, res, post, comb: res + mlp_sh[:, None, :]
    return layer


def _build_prepared_decoder(
    mode: str,
    rows: int,
    device: torch.device,
    *,
    tokens: int = 32,
    world: int = 4,
    pages: int = 16,
    hidden: int = 16,
    num_encoder_layers: int = 3,
    suffix_tokens: int = 4,
):
    half = tokens // 2
    st = (half // world) if mode == "dma" else (tokens // world)
    top_k = 2
    ra = torch.arange(st, 2 * st, dtype=torch.int64, device=device)
    rb = torch.arange(half + st, half + 2 * st, dtype=torch.int64, device=device)
    rs = torch.arange(st, 2 * st, dtype=torch.int64, device=device)

    meta = Metadata.allocate(tokens, rows, pages, device, max_query_tokens=tokens)
    meta.starts.zero_()
    meta.lengths.fill_(tokens // rows)
    meta.live_counts.copy_(torch.tensor([tokens, rows], dtype=torch.int32, device=device))
    meta.state_rows.copy_(torch.arange(rows, dtype=torch.int64, device=device))
    meta.requests.copy_(torch.arange(tokens, dtype=torch.int64, device=device) % rows)
    meta.positions.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
    if rows == 1:
        assert meta.token_page_table.stride() == (0, 1)
    else:
        assert meta.token_page_table.stride() == (pages, 1)

    suffix_meta = SimpleNamespace(
        token_ids=torch.tensor([1, 129300, 2, 129301], dtype=torch.int64, device=device),
        positions=torch.arange(suffix_tokens, dtype=torch.int64, device=device),
        sample_indices=torch.arange(suffix_tokens, dtype=torch.int64, device=device),
        lengths=torch.tensor([suffix_tokens], dtype=torch.int32, device=device),
        live_counts=torch.tensor([suffix_tokens, 1], dtype=torch.int32, device=device),
        requests=torch.zeros(suffix_tokens, dtype=torch.int64, device=device),
    )

    embedding_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    win_slots = torch.arange(tokens, dtype=torch.int32, device=device)
    win_indices = torch.zeros((tokens, 4), dtype=torch.int32, device=device)
    win_lengths = torch.ones((tokens,), dtype=torch.int32, device=device)
    comp_lengths = torch.full((tokens,), 2, dtype=torch.int32, device=device)
    comp_idx_lengths = torch.full((tokens,), 2, dtype=torch.int32, device=device)
    active_width = torch.tensor([2], dtype=torch.int32, device=device)
    angles_t = torch.zeros((tokens, 64), dtype=torch.float32, device=device)

    dec = object.__new__(decoder.PreparedDecoder)
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=num_encoder_layers, text={"rms_norm_eps": 1e-6}),
        norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
    )
    dec.vision = None
    dec.table_requests = _StubTableRequests()
    dec.embedding = lambda *, token_ids, num_rows: (
        embedding_buf + (token_ids % 7).to(torch.bfloat16).unsqueeze(-1) * 0.0625
    )
    dec.encoder_only = False
    dec.packing = object()
    dec.mode = "verify"
    dec.compact_head = True
    dec.compact_logits = True
    dec.scoring = None
    dec.head = lambda x, **kw: x.float() * 1.5
    dec.row_shard_dma = mode == "dma"
    dec.row_shard_attention = mode == "dma"
    dec.row_shard_roce = mode == "roce"
    dec.row_shard_roce_attn = mode == "roce"
    dec.shard_tokens = st
    dec.half_tokens = half
    dec.shard_rows_a = ra
    dec.shard_rows_b = rb
    dec.shard_rows = rs
    dec.staging_shape = None
    dec.aux_layers = ()
    dec.auxiliary_shape = (suffix_tokens, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.dfly2_indices = False
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}

    def window_metadata(m):
        geom = CompressionGeometry(
            slots=win_slots,
            lengths=comp_lengths,
            index_lengths=comp_idx_lengths,
            active_width=active_width,
            position=m.positions,
        )
        return AttentionGeometry(
            window_slots=win_slots,
            window_indices=win_indices,
            window_lengths=win_lengths,
            window_page_size=128 + tokens,
            position=m.positions,
            ratios={2: geom},
            angles={(True, 0): angles_t},
        )

    dec.window_metadata = window_metadata
    dec.suffix_window_metadata = lambda m, replay_start=None: None

    enc_layers = [
        _make_encoder_layer(
            mode,
            layer_idx,
            tokens=tokens,
            world=world,
            half=half,
            st=st,
            hidden=hidden,
            top_k=top_k,
            device=device,
            ra=ra,
            rb=rb,
            rs=rs,
        )
        for layer_idx in range(num_encoder_layers)
    ]

    class _PostBoundaryDecoderLayer:
        has_image_mask = True
        row_shard_dma = False
        row_shard_roce = False
        attention = SimpleNamespace(selectors=(None,))

        def boundary(self, incoming, pre_mix, metadata, indices, selector):
            if mode == "dma":
                res_a, res_b = incoming
                combined = torch.cat((res_a, res_b), dim=0)[:suffix_tokens]
                mix_a, mix_b = pre_mix
                mix = torch.cat((mix_a, mix_b), dim=0)[:suffix_tokens]
            else:
                (res_sh,) = incoming
                combined = res_sh[:suffix_tokens]
                mix = pre_mix[:suffix_tokens]
            suffix = SimpleNamespace(metadata=suffix_meta, replay_start=0)
            return suffix, (combined, mix, None, None), mix

        def __call__(self, incoming, pre_mix, metadata, indices, selection, *, boundary=None, image_mask=None, **kw):
            (res, _, _, _), attn_mix = boundary
            assert isinstance(image_mask, torch.Tensor) and image_mask.shape == (suffix_tokens,)
            mask_bonus = image_mask.to(torch.bfloat16)[:, None, None] * 0.5
            return (res + mask_bonus,), attn_mix, None, selection

    dec.layers = [*enc_layers, _PostBoundaryDecoderLayer()]
    return dec, meta, suffix_meta, embedding_buf


def _count_index_select_ops(gm: torch.fx.GraphModule, page_table_node: torch.fx.Node):
    page_table_index_selects = 0
    bool_index_selects = 0
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if "index_select" not in str(node.target):
            continue
        src = node.args[0]
        if src is page_table_node:
            page_table_index_selects += 1
        src_val = src.meta.get("val") if isinstance(src, torch.fx.Node) else None
        if isinstance(src_val, torch.Tensor) and src_val.dtype == torch.bool:
            bool_index_selects += 1
    return page_table_index_selects, bool_index_selects


@torch.no_grad()
@pytest.mark.parametrize("mode", ["dma", "roce"])
@pytest.mark.parametrize("rows", [1, 2])
def test_prepared_decoder_make_fx_page_table_and_hoisted_image_mask_cuda(monkeypatch, mode, rows):
    device = torch.device("cuda:0")
    monkeypatch.setattr(ds_attention, "gather_rows", lambda *a, **kw: None)

    num_encoder_layers = 3
    tokens, pages = 32, 16
    dec, meta, suffix_meta, _ = _build_prepared_decoder(
        mode,
        rows,
        device,
        tokens=tokens,
        pages=pages,
        num_encoder_layers=num_encoder_layers,
    )
    meta.token_ids.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
    meta.token_ids[5] = 129280
    meta.token_ids[21] = 129285
    meta.page_table.copy_(torch.arange(rows * pages, dtype=torch.int32, device=device).view(rows, pages))
    if rows > 1:
        meta.token_page_table.copy_(meta.page_table[meta.requests])

    def trace_fn(token_ids, page_table_arg, suffix_token_ids):
        token_page_table = page_table_arg.expand(tokens, pages) if rows == 1 else page_table_arg
        traced_meta = SimpleNamespace(
            token_ids=token_ids,
            positions=meta.positions,
            sample_indices=meta.sample_indices,
            starts=meta.starts,
            lengths=meta.lengths,
            live_counts=meta.live_counts,
            state_rows=meta.state_rows,
            requests=meta.requests,
            token_page_table=token_page_table,
        )
        suffix_meta.token_ids = suffix_token_ids
        hidden, logits, _, _ = dec(traced_meta)
        return hidden, logits

    pt_input = meta.page_table if rows == 1 else meta.token_page_table
    gm = make_fx(trace_fn, tracing_mode="fake", _allow_non_fake_inputs=True)(
        meta.token_ids,
        pt_input,
        suffix_meta.token_ids,
    )

    if rows == 1:
        # Locate the expanded (0, 1)-stride token_page_table node produced from page_table_arg.
        expand_nodes = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and "expand" in str(node.target)
            and isinstance(node.meta.get("val"), torch.Tensor)
            and node.meta["val"].dtype == torch.int32
            and tuple(node.meta["val"].shape) == (tokens, pages)
        ]
        assert len(expand_nodes) == 1
        pt_node = expand_nodes[0]
        assert pt_node.meta["val"].stride() == (0, 1)
        slice_consumers = [
            user
            for user in pt_node.users
            if user.op == "call_function" and "slice" in str(user.target)
        ]
        assert len(slice_consumers) == 1
    else:
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        pt_node = placeholders[1]

    pt_index_selects, bool_index_selects = _count_index_select_ops(gm, pt_node)

    if rows == 1:
        assert pt_index_selects == 0
    else:
        assert pt_index_selects == (2 if mode == "dma" else 1)

    # Hoisted once before the 3-layer encoder loop: 2 halves for DMA, 1 shard for RoCE.
    expected_bool_selects = 2 if mode == "dma" else 1
    assert bool_index_selects == expected_bool_selects
    assert bool_index_selects < num_encoder_layers * expected_bool_selects


@torch.no_grad()
@pytest.mark.parametrize("mode", ["dma", "roce"])
@pytest.mark.parametrize("rows", [1, 2])
def test_prepared_decoder_compiled_cudagraph_parity_cuda(monkeypatch, mode, rows):
    device = torch.device("cuda:0")
    monkeypatch.setattr(ds_attention, "gather_rows", lambda *a, **kw: None)

    tokens, pages, hidden = 32, 16, 16
    suffix_tokens = 4
    dec, meta, suffix_meta, embedding_buf = _build_prepared_decoder(
        mode,
        rows,
        device,
        tokens=tokens,
        pages=pages,
        hidden=hidden,
        num_encoder_layers=3,
        suffix_tokens=suffix_tokens,
    )

    out_hidden = torch.empty((suffix_tokens, hidden), dtype=torch.bfloat16, device=device)
    out_logits = torch.empty((suffix_tokens, hidden), dtype=torch.float32, device=device)

    def forward():
        h, logits, _, _ = dec(meta)
        out_hidden.copy_(h)
        out_logits.copy_(logits)

    def populate_state(seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        embedding_buf.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25)
        toks = torch.randint(0, 64, (tokens,), dtype=torch.int64, device=device, generator=gen)
        if seed % 2 == 0:
            toks[4] = 129280
            toks[6] = 129281
            toks[20] = 129285
            suffix_meta.token_ids.copy_(torch.tensor([1, 129300, 2, 129301], dtype=torch.int64, device=device))
        else:
            toks[5] = 129290
            toks[21] = 129291
            toks[23] = 129292
            suffix_meta.token_ids.copy_(torch.tensor([129302, 3, 129303, 4], dtype=torch.int64, device=device))
        meta.token_ids.copy_(toks)
        pt_vals = torch.randint(0, 128, (rows, pages), dtype=torch.int32, device=device, generator=gen)
        meta.page_table.copy_(pt_vals)
        if rows > 1:
            meta.token_page_table.copy_(meta.page_table[meta.requests])

    def run_eager_index_select_reference():
        # Reference forces explicit torch.index_select on token_page_table and passes
        # image_mask=None into every encoder layer so each layer runs its per-layer
        # torch.index_select fallback on metadata.token_ids >= 129280.
        orig_slicer = decoder._slice_shard_page_table
        orig_attn_slicer = ds_attention._slice_shard_page_table
        orig_dma = decoder.PreparedLayer._run_row_shard_dma
        orig_roce = decoder.PreparedLayer._run_row_shard_roce
        orig_index_select = torch.index_select
        pt_select_count = [0]
        bool_select_count = [0]

        def force_gather(table, shard_tokens, shard_rows):
            pt_select_count[0] += 1
            return orig_index_select(table, 0, shard_rows)

        def unhoisted_dma(self, incoming, pre_mix, m, indices, selection, *, image_mask=None, **kw):
            return orig_dma(self, incoming, pre_mix, m, indices, selection, image_mask=None, **kw)

        def unhoisted_roce(self, incoming, pre_mix, m, indices, selection, *, image_mask=None, **kw):
            return orig_roce(self, incoming, pre_mix, m, indices, selection, image_mask=None, **kw)

        def counting_index_select(tensor, dim, index):
            if tensor.dtype == torch.bool:
                bool_select_count[0] += 1
            return orig_index_select(tensor, dim, index)

        decoder._slice_shard_page_table = force_gather
        ds_attention._slice_shard_page_table = force_gather
        decoder.PreparedLayer._run_row_shard_dma = unhoisted_dma
        decoder.PreparedLayer._run_row_shard_roce = unhoisted_roce
        torch.index_select = counting_index_select
        try:
            ref_h, ref_logits, _, _ = dec(meta)
            assert pt_select_count[0] == (2 if mode == "dma" else 1)
            # Hoisted calls in PreparedDecoder.__call__ plus 3 unhoisted per-layer fallbacks.
            assert bool_select_count[0] == (2 + 3 * 2 if mode == "dma" else 1 + 3 * 1)
            return ref_h.clone(), ref_logits.clone()
        finally:
            torch.index_select = orig_index_select
            decoder._slice_shard_page_table = orig_slicer
            ds_attention._slice_shard_page_table = orig_attn_slicer
            decoder.PreparedLayer._run_row_shard_dma = orig_dma
            decoder.PreparedLayer._run_row_shard_roce = orig_roce

    populate_state(100)
    compiled = compile_forward(forward)
    compiled()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    torch.cuda.synchronize()

    replay_outputs = []
    for seed in (100, 101):
        populate_state(seed)
        ref_hidden, ref_logits = run_eager_index_select_reference()
        torch.cuda.synchronize()

        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()

        for key in (
            "allocation.all.allocated",
            "allocation.all.freed",
            "segment.all.allocated",
            "segment.all.freed",
        ):
            assert before[key] == after[key], f"CUDA graph replay altered allocator stat {key}"

        assert torch.equal(out_hidden, ref_hidden), f"mode={mode} rows={rows} seed={seed}: hidden mismatch"
        assert torch.equal(out_logits, ref_logits), f"mode={mode} rows={rows} seed={seed}: logits mismatch"
        replay_outputs.append((out_hidden.clone(), out_logits.clone()))

    # Confirm mutated broadcast page table and image-token masks propagate through captured replay.
    assert not torch.equal(replay_outputs[0][0], replay_outputs[1][0])
    assert not torch.equal(replay_outputs[0][1], replay_outputs[1][1])
