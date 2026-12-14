# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity for DeepSeek V4.1 DSpark auxiliary tap post-mHC deferral."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import PreparationSession
from b12x.testing.mhc import make_inputs

from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC, PreparedMHCPost
from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import DecoderSuffix
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from tests.tensor_examples import TensorExamples

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


class _StubTableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, *args):
        pass


def _make_cuda_layer(
    idx: int,
    *,
    tokens: int,
    hidden: int,
    device: torch.device,
    w_attn: MHCWeights,
    w_ffn: MHCWeights,
    delta: torch.Tensor,
    carry: bool,
    defer_post: bool,
    use_split: bool,
    session: PreparationSession,
    arena: ScratchArena,
    buffers: TensorExamples,
    attn_sc: MHCScratch,
    ffn_sc: MHCScratch,
    boundary=None,
    name_prefix: str = "",
):
    res_ex = buffers.zeros((tokens, 4, hidden), torch.bfloat16)
    branch_ex = buffers.zeros((tokens, hidden), torch.bfloat16)
    post_ex = buffers.zeros((tokens, 4), torch.float32)
    comb_ex = buffers.zeros((tokens, 4, 4), torch.float32)
    mix_ex = buffers.zeros((tokens, 4), torch.float32)
    mix_out_ex = buffers.zeros((tokens, 4), torch.float32)
    post_out_ex = buffers.zeros((tokens, 4, hidden), torch.bfloat16)

    attn_in = (branch_ex, res_ex, post_ex, comb_ex) if carry else (res_ex,)
    ffn_in = (branch_ex, res_ex, post_ex, comb_ex)
    layer = object.__new__(decoder.PreparedLayer)
    layer.carry = carry
    layer.engram = None
    layer.boundary = boundary
    layer.concurrent_shared = None
    layer.has_image_mask = False
    layer.has_valid_tokens = False
    layer.row_shard_dma = False
    layer.row_shard_roce = False
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = use_split
    if use_split:
        layer.attention_hc = SplitLaggedMHC(
            attn_in, w_attn, session=session, workspace=arena,
            rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-20,
        ).functional()
        layer.ffn_hc = SplitLaggedMHC(
            ffn_in, w_ffn, session=session, workspace=arena,
            rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-20,
        ).functional()
    else:
        layer.attention_hc = PreparedMHC(
            attn_in, w_attn, attn_sc, session=session, name=f"{name_prefix}l{idx}.attn",
            workspace=arena, rms_eps=1e-20, norm_eps=1e-20, hc_eps=1e-6,
            sinkhorn_iters=20, pre_mix=mix_ex, pre_out=mix_out_ex,
        ).functional()
        layer.ffn_hc = PreparedMHC(
            ffn_in, w_ffn, ffn_sc, session=session, name=f"{name_prefix}l{idx}.ffn",
            workspace=arena, rms_eps=1e-20, norm_eps=1e-20, hc_eps=1e-6,
            sinkhorn_iters=20, pre_mix=mix_ex, pre_out=mix_out_ex,
        ).functional()

    def _attention(source, m, sel, _d=delta, **kw):
        return source + _d, None, sel

    _attention.selectors = (None,)
    layer.attention = _attention
    layer.attention_reduce = lambda source, **kw: source
    layer.router_projection = lambda source: source
    layer.router = lambda logits, _t=tokens, _dev=device, **kw: SimpleNamespace(
        ids=torch.zeros((_t, 1), device=_dev, dtype=torch.int32),
        weights=torch.ones((_t, 1), device=_dev, dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    layer.experts = lambda source, ids, weights, **kw: source * 0.5
    layer.shared = lambda source: source * 0.25
    layer.mlp_reduce = lambda source, **kw: source
    layer.post = (
        None
        if defer_post
        else PreparedMHCPost(
            branch_ex, res_ex, post_ex, comb_ex, post_out_ex,
            session=session, name=f"{name_prefix}l{idx}.post",
        ).functional()
    )
    return layer


@pytest.mark.parametrize("tokens", [1, 16, 64])
@pytest.mark.parametrize("mhc_mode", ["prepared_mhc", "split_lagged_mhc"])
@torch.no_grad()
def test_dspark_aux_capture_matches_eager_post_mhc_on_cuda(tokens, mhc_mode):
    device = torch.device("cuda:0")
    hidden = 5120
    vocab = 64
    num_layers = 4
    aux_layers = (1, 2, 3)

    if mhc_mode == "split_lagged_mhc":
        from b12x.norm.mhc import supports_split_lagged

        if not supports_split_lagged(device, tokens, hidden, torch.bfloat16):
            pytest.skip("SplitLaggedMHC is not supported on this device/geometry")

    torch.manual_seed(4109 + tokens)
    init_emb = (torch.randn((tokens, hidden), device=device, dtype=torch.float32) * 0.25).bfloat16()
    norm_weight = torch.linspace(0.5, 1.5, hidden, device=device, dtype=torch.bfloat16)
    attn_deltas = [
        (torch.randn((tokens, hidden), device=device, dtype=torch.float32) * 0.1).bfloat16()
        for _ in range(num_layers)
    ]
    head_weight = (torch.randn((vocab, hidden), device=device, dtype=torch.float32) * 0.05).bfloat16()
    layer_weights = []
    for idx in range(num_layers):
        _, _, fn_a, sc_a, b_a = make_inputs(tokens=tokens, hidden_size=hidden, seed=5100 + idx, device=device)
        _, _, fn_f, sc_f, b_f = make_inputs(tokens=tokens, hidden_size=hidden, seed=5200 + idx, device=device)
        n_a = torch.linspace(0.6, 1.4, hidden, device=device, dtype=torch.bfloat16)
        n_f = torch.linspace(0.7, 1.3, hidden, device=device, dtype=torch.bfloat16)
        layer_weights.append((MHCWeights(fn_a, sc_a, b_a, n_a), MHCWeights(fn_f, sc_f, b_f, n_f)))

    def run_variant(*, deferred: bool, use_split: bool):
        arena = ScratchArena(device, overlap=True)
        buffers = TensorExamples(device)
        attn_sc = MHCScratch.allocate(tokens, hidden, device)
        ffn_sc = MHCScratch.allocate(tokens, hidden, device)

        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            layers = [
                _make_cuda_layer(
                    idx,
                    tokens=tokens,
                    hidden=hidden,
                    device=device,
                    w_attn=layer_weights[idx][0],
                    w_ffn=layer_weights[idx][1],
                    delta=attn_deltas[idx],
                    carry=deferred and idx > 0,
                    defer_post=deferred and idx < num_layers - 1,
                    use_split=use_split,
                    session=session,
                    arena=arena,
                    buffers=buffers,
                    attn_sc=attn_sc,
                    ffn_sc=ffn_sc,
                )
                for idx in range(num_layers)
            ]

            dec = object.__new__(decoder.PreparedDecoder)
            dec.weights = SimpleNamespace(
                config=SimpleNamespace(decoder_start=0, text={"rms_norm_eps": 1e-20}),
                norm=norm_weight,
            )
            dec.vision = None
            dec.table_requests = _StubTableRequests()
            dec.embedding = lambda *, token_ids, num_rows: init_emb
            dec.encoder_only = False
            dec.packing = None
            dec.row_shard_dma = False
            dec.row_shard_attention = False
            dec.row_shard_roce = False
            dec.row_shard_roce_attn = False
            dec.staging_shape = None
            dec.aux_layers = aux_layers
            dec.dfly2_indices = False
            dec.index_capture_layers = ()
            dec.engram_consumers = {}
            dec.engram_overlaps = {}
            dec.ffn_engram_overlaps = {}
            dec.engram_projects = {}
            dec.window_metadata = lambda m: None
            dec.compact_head = True
            dec.compact_logits = True
            dec.mode = "verify"
            dec.scoring = None
            # Non-identity projection to distinct vocab width catches swapped hidden/logits unpacking.
            dec.head = lambda x, _w=head_weight, **kw: torch.nn.functional.linear(x, _w)
            dec.layers = layers

            meta = SimpleNamespace(
                token_ids=torch.zeros(tokens, device=device, dtype=torch.int64),
                positions=torch.arange(tokens, device=device, dtype=torch.int64),
                sample_indices=torch.arange(tokens, device=device, dtype=torch.int64),
                lengths=torch.tensor([tokens], device=device, dtype=torch.int32),
                live_counts=torch.tensor([tokens, 1], device=device, dtype=torch.int32),
                requests=torch.zeros(tokens, device=device, dtype=torch.int64),
            )

            out_hidden = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
            out_logits = torch.empty((tokens, vocab), device=device, dtype=torch.bfloat16)
            out_aux = torch.empty((tokens, len(aux_layers) * hidden), device=device, dtype=torch.bfloat16)

            def run():
                hidden_out, logits, auxiliary, _ = dec(meta)
                out_hidden.copy_(hidden_out)
                out_logits.copy_(logits)
                out_aux.copy_(auxiliary)

            compiled = compile_forward(run)
            compiled()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            out_hidden.fill_(float("nan"))
            out_logits.fill_(float("nan"))
            out_aux.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            res_hidden, res_logits, res_aux = out_hidden.clone(), out_logits.clone(), out_aux.clone()
            graph.reset()
            return res_hidden, res_logits, res_aux

    use_split = mhc_mode == "split_lagged_mhc"
    eager_hidden, eager_logits, eager_aux = run_variant(deferred=False, use_split=use_split)
    fused_hidden, fused_logits, fused_aux = run_variant(deferred=True, use_split=use_split)

    assert torch.isfinite(fused_hidden).all()
    assert torch.isfinite(fused_logits).all()
    assert torch.isfinite(fused_aux).all()
    assert fused_logits.abs().max().item() > 0
    assert fused_aux.abs().max().item() > 0
    if not use_split:
        # PreparedMHC post_pre matches PreparedMHCPost + PreparedMHC pre bitwise.
        assert torch.equal(fused_hidden.view(torch.uint16), eager_hidden.view(torch.uint16))
        assert torch.equal(fused_logits.view(torch.uint16), eager_logits.view(torch.uint16))
        assert torch.equal(fused_aux.view(torch.uint16), eager_aux.view(torch.uint16))
    else:
        # SplitLaggedMHC post_y_norm evaluates p*x + c@r whereas standalone PreparedMHCPost
        # evaluates c@r + p*x, producing rare 1-ULP BF16 boundary ties across chained layers.
        assert (fused_aux.view(torch.uint16) != eager_aux.view(torch.uint16)).float().mean().item() < 5e-3
        torch.testing.assert_close(fused_hidden, eager_hidden, rtol=2e-2, atol=7e-2)
        torch.testing.assert_close(fused_logits, eager_logits, rtol=2e-2, atol=7e-2)
        torch.testing.assert_close(fused_aux, eager_aux, rtol=2e-2, atol=7e-2)


@pytest.mark.parametrize("mhc_mode", ["prepared_mhc", "split_lagged_mhc"])
@torch.no_grad()
def test_dspark_aux_capture_bounded_prefill_inactive_suffix_rows_on_cuda(mhc_mode):
    """Bounded prefill (packing is not None) matches eager post-mHC and zeros inactive suffix rows on CUDA."""
    device = torch.device("cuda:0")
    hidden = 5120
    vocab = 64
    enc_tokens = 32
    suf_tokens = 16
    num_layers = 5
    aux_layers = (2, 3, 4)

    if mhc_mode == "split_lagged_mhc":
        from b12x.norm.mhc import supports_split_lagged

        if not supports_split_lagged(device, suf_tokens, hidden, torch.bfloat16):
            pytest.skip("SplitLaggedMHC is not supported on this device/geometry")

    torch.manual_seed(4319)
    init_emb = (torch.randn((enc_tokens, hidden), device=device, dtype=torch.float32) * 0.25).bfloat16()
    norm_weight = torch.linspace(0.5, 1.5, hidden, device=device, dtype=torch.bfloat16)
    head_weight = (torch.randn((vocab, hidden), device=device, dtype=torch.float32) * 0.05).bfloat16()
    enc_delta = (torch.randn((enc_tokens, hidden), device=device, dtype=torch.float32) * 0.1).bfloat16()
    suf_deltas = [
        (torch.randn((suf_tokens, hidden), device=device, dtype=torch.float32) * 0.1).bfloat16()
        for _ in range(num_layers - 1)
    ]
    layer_weights = []
    for idx in range(num_layers):
        t_w = enc_tokens if idx == 0 else suf_tokens
        _, _, fn_a, sc_a, b_a = make_inputs(tokens=t_w, hidden_size=hidden, seed=6100 + idx, device=device)
        _, _, fn_f, sc_f, b_f = make_inputs(tokens=t_w, hidden_size=hidden, seed=6200 + idx, device=device)
        n_a = torch.linspace(0.6, 1.4, hidden, device=device, dtype=torch.bfloat16)
        n_f = torch.linspace(0.7, 1.3, hidden, device=device, dtype=torch.bfloat16)
        layer_weights.append((MHCWeights(fn_a, sc_a, b_a, n_a), MHCWeights(fn_f, sc_f, b_f, n_f)))

    suffix_live = torch.tensor([i < 10 for i in range(suf_tokens)], device=device, dtype=torch.bool)
    suffix_indices = torch.arange(enc_tokens - suf_tokens, enc_tokens, device=device, dtype=torch.int64)
    suffix_meta = SimpleNamespace(
        token_ids=torch.where(suffix_live, torch.arange(suf_tokens, device=device, dtype=torch.int64), 0),
        positions=torch.where(suffix_live, torch.arange(suf_tokens, device=device, dtype=torch.int64), -1),
        sample_indices=torch.arange(suf_tokens, device=device, dtype=torch.int64),
        lengths=torch.tensor([10], device=device, dtype=torch.int32),
        live_counts=torch.tensor([10, 1], device=device, dtype=torch.int32),
        requests=torch.zeros(suf_tokens, device=device, dtype=torch.int64),
    )
    suffix = DecoderSuffix(
        metadata=suffix_meta,
        indices=suffix_indices,
        live=suffix_live,
        replay_start=torch.zeros(1, device=device, dtype=torch.int32),
    )

    def run_variant(*, deferred: bool, use_split: bool):
        arena = ScratchArena(device, overlap=True)
        buffers = TensorExamples(device)
        enc_attn_sc = MHCScratch.allocate(enc_tokens, hidden, device)
        enc_ffn_sc = MHCScratch.allocate(enc_tokens, hidden, device)
        suf_attn_sc = MHCScratch.allocate(suf_tokens, hidden, device)
        suf_ffn_sc = MHCScratch.allocate(suf_tokens, hidden, device)

        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            # Layer 0 runs on encoder rows (32) with eager post; layer 1 boundary compacts to 16 suffix rows.
            layer0 = _make_cuda_layer(
                0,
                tokens=enc_tokens,
                hidden=hidden,
                device=device,
                w_attn=layer_weights[0][0],
                w_ffn=layer_weights[0][1],
                delta=enc_delta,
                carry=False,
                defer_post=False,
                use_split=False,
                session=session,
                arena=arena,
                buffers=buffers,
                attn_sc=enc_attn_sc,
                ffn_sc=enc_ffn_sc,
                name_prefix="bp_",
            )

            enc_res_ex = buffers.zeros((enc_tokens, 4, hidden), torch.bfloat16)
            enc_mix_ex = buffers.zeros((enc_tokens, 4), torch.float32)
            enc_mix_out_ex = buffers.zeros((enc_tokens, 4), torch.float32)
            boundary_mhc = PreparedMHC(
                (enc_res_ex,), layer_weights[1][0], enc_attn_sc, session=session, name="bp_l1.boundary",
                workspace=arena, rms_eps=1e-20, norm_eps=1e-20, hc_eps=1e-6,
                sinkhorn_iters=20, pre_mix=enc_mix_ex, pre_out=enc_mix_out_ex,
            ).functional()

            def _boundary(incoming, pre_mix, metadata, indices, selector):
                attn_mix = torch.empty_like(pre_mix)
                res, post, comb, norm = boundary_mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
                return suffix, tuple(suffix.gather(v) for v in (res, post, comb, norm)), suffix.gather(attn_mix)

            layers = [layer0]
            for idx in range(1, num_layers):
                layers.append(
                    _make_cuda_layer(
                        idx,
                        tokens=suf_tokens,
                        hidden=hidden,
                        device=device,
                        w_attn=layer_weights[idx][0],
                        w_ffn=layer_weights[idx][1],
                        delta=suf_deltas[idx - 1],
                        carry=deferred and idx > 1,
                        defer_post=deferred and idx < num_layers - 1,
                        use_split=use_split,
                        session=session,
                        arena=arena,
                        buffers=buffers,
                        attn_sc=suf_attn_sc,
                        ffn_sc=suf_ffn_sc,
                        boundary=_boundary if idx == 1 else None,
                        name_prefix="bp_",
                    )
                )

            dec = object.__new__(decoder.PreparedDecoder)
            dec.weights = SimpleNamespace(
                config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-20}),
                norm=norm_weight,
            )
            dec.vision = None
            dec.table_requests = _StubTableRequests()
            dec.embedding = lambda *, token_ids, num_rows: init_emb
            dec.encoder_only = False
            dec.packing = object()
            dec.row_shard_dma = False
            dec.row_shard_attention = False
            dec.row_shard_roce = False
            dec.row_shard_roce_attn = False
            dec.staging_shape = None
            dec.aux_layers = aux_layers
            dec.dfly2_indices = False
            dec.index_capture_layers = ()
            dec.engram_consumers = {}
            dec.engram_overlaps = {}
            dec.ffn_engram_overlaps = {}
            dec.engram_projects = {}
            dec.window_metadata = lambda m: None
            dec.suffix_window_metadata = lambda m, replay_start=None: None
            dec.compact_head = True
            dec.compact_logits = True
            dec.mode = "prefill"
            dec.scoring = None
            dec.head = lambda x, _w=head_weight, **kw: torch.nn.functional.linear(x, _w)
            dec.layers = layers

            enc_meta = SimpleNamespace(
                token_ids=torch.arange(enc_tokens, device=device, dtype=torch.int64),
                positions=torch.arange(enc_tokens, device=device, dtype=torch.int64),
                sample_indices=torch.arange(enc_tokens, device=device, dtype=torch.int64),
                lengths=torch.tensor([enc_tokens], device=device, dtype=torch.int32),
                live_counts=torch.tensor([enc_tokens, 1], device=device, dtype=torch.int32),
                requests=torch.zeros(enc_tokens, device=device, dtype=torch.int64),
            )

            out_hidden = torch.empty((suf_tokens, hidden), device=device, dtype=torch.bfloat16)
            out_logits = torch.empty((suf_tokens, vocab), device=device, dtype=torch.bfloat16)
            out_aux = torch.empty((suf_tokens, len(aux_layers) * hidden), device=device, dtype=torch.bfloat16)

            def run():
                hidden_out, logits, auxiliary, _ = dec(enc_meta)
                out_hidden.copy_(hidden_out)
                out_logits.copy_(logits)
                out_aux.copy_(auxiliary)

            compiled = compile_forward(run)
            compiled()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            out_hidden.fill_(float("nan"))
            out_logits.fill_(float("nan"))
            out_aux.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            res_hidden, res_logits, res_aux = out_hidden.clone(), out_logits.clone(), out_aux.clone()
            graph.reset()
            return res_hidden, res_logits, res_aux

    use_split = mhc_mode == "split_lagged_mhc"
    eager_hidden, eager_logits, eager_aux = run_variant(deferred=False, use_split=use_split)
    fused_hidden, fused_logits, fused_aux = run_variant(deferred=True, use_split=use_split)

    assert torch.isfinite(fused_hidden).all()
    assert torch.isfinite(fused_logits).all()
    assert torch.isfinite(fused_aux).all()
    assert (fused_aux[~suffix_live] == 0).all()
    assert (eager_aux[~suffix_live] == 0).all()
    assert fused_aux[suffix_live].abs().max().item() > 0
    assert fused_logits.abs().max().item() > 0
    if not use_split:
        assert torch.equal(fused_hidden.view(torch.uint16), eager_hidden.view(torch.uint16))
        assert torch.equal(fused_logits.view(torch.uint16), eager_logits.view(torch.uint16))
        assert torch.equal(fused_aux.view(torch.uint16), eager_aux.view(torch.uint16))
    else:
        assert (fused_aux.view(torch.uint16) != eager_aux.view(torch.uint16)).float().mean().item() < 5e-3
        torch.testing.assert_close(fused_hidden, eager_hidden, rtol=2e-2, atol=7e-2)
        torch.testing.assert_close(fused_logits, eager_logits, rtol=2e-2, atol=7e-2)
        torch.testing.assert_close(fused_aux, eager_aux, rtol=2e-2, atol=7e-2)
