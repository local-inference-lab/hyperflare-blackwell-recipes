# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 DSpark auxiliary tap post-mHC deferral, fused linking, and parity invariants."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import (
    PendingMHCSinkhorn,
    PreparedFusedMhcAllReducePostYNorm,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import DecoderSuffix
from tests.components.test_fused_mhc_allreduce_wiring import (
    _MockPCIeAllReduceRuntime,
    _canonical_allreduce_cpu,
    _install_mock_b12x_fused,
    _make_mhc_weights,
    _post_y_norm_cpu,
)


class _StubTableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, *args):
        pass


def _make_base_text(num_layers: int = 5) -> dict:
    return {
        "rms_norm_eps": 1e-6,
        "sliding_window": 128,
        "compress_ratios": [0] * num_layers,
        "kv_source_layer_ids": [],
        "index_source_layer_ids": [],
        "candidate_source_layer_id": None,
        "engram_layer_ids": [],
        "num_hidden_layers": num_layers,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
        },
    }


def _make_stub_layer(
    idx: int,
    *,
    tokens: int,
    hidden: int,
    carry: bool,
    defer_post: bool,
    mode: str,
    init_mix: torch.Tensor,
    step_delta: torch.Tensor,
    counters: dict[str, int] | None = None,
    boundary=None,
):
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
    layer.split_mhc = mode in ("split_mhc", "attn_fused_mhc")
    layer.defer_mlp_reduce = mode == "attn_fused_mhc" and defer_post

    def apply_post(branch_out, prev_res, prev_post, prev_comb):
        return (prev_res.float() + branch_out.float()[:, None, :] * prev_post[:, :, None]).bfloat16()

    def attn_hc(*args, pre_mix, pre_out=None):
        res = args[0] if len(args) == 1 else apply_post(*args)
        rows = res.shape[0]
        if pre_out is not None:
            pre_out.copy_(init_mix[:rows])
        norm = res.float().mean(1).bfloat16()
        post = torch.full((rows, 4), 0.25, dtype=torch.float32)
        comb = torch.eye(4, dtype=torch.float32).expand(rows, 4, 4).contiguous()
        return res, post, comb, norm

    if layer.split_mhc:
        pending = SimpleNamespace(pre_out=init_mix[:tokens])
        layer.attention_hc = SimpleNamespace(
            post_y_norm=lambda *args, pre_mix: (
                attn_hc(*args, pre_mix=pre_mix)[0],
                attn_hc(*args, pre_mix=pre_mix)[3],
                None,
                None,
            ),
            start_sinkhorn=lambda *a, anchors=(): pending,
            finish_sinkhorn=lambda p, dep: (
                torch.full((tokens, 4), 0.25, dtype=torch.float32),
                torch.eye(4, dtype=torch.float32).expand(tokens, 4, 4).contiguous(),
                p.pre_out,
            ),
        )
        if mode == "attn_fused_mhc":
            def fused_ffn_mhc(attended, prev_res, prev_post, prev_comb, *, pre_mix, dependencies=()):
                if counters is not None:
                    counters["ffn_fused_mhc"] = counters.get("ffn_fused_mhc", 0) + 1
                res = apply_post(attended, prev_res, prev_post, prev_comb)
                norm = res.float().mean(1).bfloat16()
                return res, norm, None, None

            layer.ffn_fused_mhc = fused_ffn_mhc

            if carry:
                def fused_attn_mhc(prev_routed, prev_res, prev_post, prev_comb, *, pre_mix, input_addend):
                    if counters is not None:
                        counters["attn_fused_mhc"] = counters.get("attn_fused_mhc", 0) + 1
                    # ClusterMhcAllReducePostYNorm rounds local + addend via add.rn.bf16x2 and
                    # applies the canonical single BF16 rounding seam before post-mix.
                    sum_bf16 = (prev_routed.float() + input_addend.float()).bfloat16()
                    res = apply_post(sum_bf16, prev_res, prev_post, prev_comb)
                    norm = res.float().mean(1).bfloat16()
                    return res, norm, None, None

                layer.attn_fused_mhc = fused_attn_mhc
            else:
                layer.attn_fused_mhc = None
        else:
            layer.ffn_fused_mhc = None
            layer.attn_fused_mhc = None

        layer.ffn_hc = SimpleNamespace(
            post_y_norm=lambda *args, pre_mix: (
                attn_hc(*args, pre_mix=pre_mix)[0],
                attn_hc(*args, pre_mix=pre_mix)[3],
                None,
                None,
            ),
            start_sinkhorn=lambda *a, anchors=(): pending,
            finish_sinkhorn=lambda p, dep: (
                torch.full((tokens, 4), 0.25, dtype=torch.float32),
                torch.eye(4, dtype=torch.float32).expand(tokens, 4, 4).contiguous(),
                p.pre_out,
            ),
        )
    else:
        layer.attention_hc = attn_hc
        layer.ffn_hc = attn_hc
        layer.ffn_fused_mhc = None
        layer.attn_fused_mhc = None

    def _attention(source, m, sel, **kw):
        return source + step_delta[:source.shape[0]], None, sel

    _attention.selectors = (None,)
    layer.attention = _attention
    layer.attention_reduce = lambda source, **kw: source
    layer.router_projection = lambda source: source
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 1), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 1), dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    layer.experts = lambda source, ids, weights, **kw: source * 0.5
    layer.shared = lambda source: source * 0.25
    layer.mlp_reduce = lambda source, addend=None, **kw: (
        source if addend is None else (source.float() + addend.float()).bfloat16()
    )
    layer.post = None if defer_post else apply_post
    return layer


def test_prepared_decoder_defer_into_aux_policy_gates_and_fused_mhc_link(monkeypatch):
    captured = []
    shared_runtime = object()

    class FakeLayer:
        def __init__(self, index, layer_w, *args, carry, defer_post, pipelined_ffn=False, **kwargs):
            self.index = index
            self.carry = carry
            self.defer_post = defer_post
            self.engram = layer_w.engram
            self.boundary = kwargs.get("boundary")
            self.split_mhc = (
                not pipelined_ffn
                and not kwargs.get("row_shard_dma", False)
                and not kwargs.get("row_shard_roce", False)
            )
            self.post = None if defer_post else object()
            self.defer_mlp_reduce = False
            self.fused_mhc_runtime = shared_runtime if self.split_mhc else None
            self.attn_fused_mhc = SimpleNamespace(runtime=shared_runtime) if (self.split_mhc and carry) else None
            self.attention = SimpleNamespace(plans=lambda: ())
            self.attention_hc = SimpleNamespace(plan=None)
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=None, runtime=None))
            captured.append(self)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None))
    monkeypatch.setattr(
        decoder, "PreparedVocabularyProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **k: None)
    )
    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", lambda *a, **kw: object())

    @dataclass
    class FakeLayerW:
        attention: dict
        engram: object = None

    tokens = 8
    scratch = decoder.Scratch.allocate(tokens, 1, 1, "cpu")
    meta = Metadata.allocate(tokens, 1, 4, "cpu")
    config = SimpleNamespace(
        text=_make_base_text(5),
        decoder_start=1,
        sources=(),
        draft=SimpleNamespace(target_layers=(2, 3, 4)),
    )
    weights = SimpleNamespace(
        config=config,
        shard=SimpleNamespace(rank=0, world_size=1),
        layers=[FakeLayerW(attention={}) for _ in range(5)],
        draft=object(),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones((5120,), dtype=torch.bfloat16),
    )
    pool = SimpleNamespace(config=config, geometry=SimpleNamespace(page_tokens=128))
    workspace = SimpleNamespace(overlap=False, register_parallel=lambda *a, **kw: None)

    # 1. Decode mode: layers 1->2->3->4 defer post-mHC and link defer_mlp_reduce across aux layers.
    decoder.PreparedDecoder(
        weights, None, scratch, meta, pool, mode="decode", runtime=None,
        vocabulary_runtime=None, coordinator=None, session=object(), name="dec",
        workspace=workspace,
    )
    assert [(l.index, l.carry, l.defer_post, l.defer_mlp_reduce) for l in captured] == [
        (0, False, True, True),
        (1, True, True, True),
        (2, True, True, True),
        (3, True, True, True),
        (4, True, False, False),
    ]

    # 2. Engram on an aux layer blocks defer_post on its predecessor.
    captured.clear()
    weights.layers[3] = FakeLayerW(attention={}, engram=object())
    decoder.PreparedDecoder(
        weights, None, scratch, meta, pool, mode="decode", runtime=None,
        vocabulary_runtime=None, coordinator=None, session=object(), name="dec_engram",
        workspace=workspace,
    )
    assert [(l.index, l.carry, l.defer_post, l.defer_mlp_reduce) for l in captured] == [
        (0, False, True, True),
        (1, True, True, True),
        (2, True, False, False),
        (3, False, True, True),
        (4, True, False, False),
    ]

    # 3. Pipelined prefill layers feeding or at an aux layer do not defer into aux_layers.
    captured.clear()
    weights.layers[3] = FakeLayerW(attention={})
    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: True)
    monkeypatch.setattr(decoder, "_runtime_accepts", lambda rt, t: True)
    monkeypatch.setattr(decoder.collectives, "_collective_reserve_sms", lambda rt: 0)
    monkeypatch.setattr(decoder, "Rotary", lambda cfg, dev: SimpleNamespace())

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

        def register_parallel(self, *args, **kwargs):
            pass

    pipe_scratch = decoder.Scratch.allocate(1024, 1, 2, "meta")
    pipe_meta = Metadata.allocate(1024, 1, 4, "meta")
    pipe_weights = SimpleNamespace(
        config=SimpleNamespace(
            text=_make_base_text(5),
            decoder_start=None,
            sources=(),
            draft=SimpleNamespace(target_layers=(2, 3, 4)),
        ),
        shard=SimpleNamespace(rank=0, world_size=2),
        layers=[FakeLayerW(attention={}) for _ in range(5)],
        draft=object(),
        embedding=torch.empty((16, 5120), dtype=torch.bfloat16, device="meta"),
        head=torch.empty((16, 5120), dtype=torch.bfloat16, device="meta"),
        norm=torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
    )
    pipe_pool = SimpleNamespace(config=pipe_weights.config, geometry=SimpleNamespace(page_tokens=128))
    decoder.PreparedDecoder(
        pipe_weights, None, pipe_scratch, pipe_meta, pipe_pool, mode="prefill", runtime=object(),
        vocabulary_runtime=None, coordinator=None, session=object(), name="prefill_pipe",
        workspace=FakeArena(),
    )
    assert [(l.index, l.carry, l.defer_post) for l in captured] == [
        (0, False, True),
        (1, True, False),
        (2, False, False),
        (3, False, False),
        (4, False, False),
    ]

    # 4. Bounded prefill (packing is not None): encoder layer 0 is pipelined (1024 rows),
    # boundary at decoder_start=1 compacts to 128 non-pipelined suffix rows, and suffix
    # layers 1->2->3->4 defer post-mHC and link defer_mlp_reduce across aux_layers=(2, 3, 4).
    captured.clear()
    bounded_weights = SimpleNamespace(
        config=SimpleNamespace(
            text=_make_base_text(5),
            decoder_start=1,
            sources=(),
            draft=SimpleNamespace(target_layers=(2, 3, 4)),
        ),
        shard=SimpleNamespace(rank=0, world_size=2),
        layers=[FakeLayerW(attention={}) for _ in range(5)],
        draft=object(),
        embedding=torch.empty((16, 5120), dtype=torch.bfloat16, device="meta"),
        head=torch.empty((16, 5120), dtype=torch.bfloat16, device="meta"),
        norm=torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
    )
    bounded_pool = SimpleNamespace(config=bounded_weights.config, geometry=SimpleNamespace(page_tokens=128))
    bounded_dec = decoder.PreparedDecoder(
        bounded_weights, None, pipe_scratch, pipe_meta, bounded_pool, mode="prefill", runtime=object(),
        vocabulary_runtime=None, coordinator=None, session=object(), name="prefill_bounded",
        workspace=FakeArena(),
    )
    assert bounded_dec.packing is not None
    assert captured[1].boundary is not None
    assert [(l.index, l.carry, l.defer_post, l.defer_mlp_reduce) for l in captured] == [
        (0, False, True, False),
        (1, True, True, True),
        (2, True, True, True),
        (3, True, True, True),
        (4, True, False, False),
    ]


def test_dspark_aux_tap_fusion_matches_baseline_and_exercises_fused_attn_mhc():
    tokens, hidden, vocab = 4, 8, 12
    torch.manual_seed(0)
    init_res = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16)
    init_mix = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * tokens, dtype=torch.float32)
    step_deltas = [torch.randn((tokens, hidden), dtype=torch.bfloat16) for _ in range(4)]
    head_weight = (torch.randn((vocab, hidden), dtype=torch.float32) * 0.25).bfloat16()

    def run_decoder(*, deferred: bool, mode: str):
        counters: dict[str, int] = {"attn_fused_mhc": 0, "ffn_fused_mhc": 0}
        dec = object.__new__(decoder.PreparedDecoder)
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=0, text={"rms_norm_eps": 1e-6}),
            norm=torch.ones((hidden,), dtype=torch.bfloat16),
        )
        dec.vision = None
        dec.table_requests = _StubTableRequests()
        dec.embedding = lambda *, token_ids, num_rows: init_res[:, 0, :]
        dec.encoder_only = False
        dec.packing = None
        dec.row_shard_dma = False
        dec.row_shard_attention = False
        dec.row_shard_roce = False
        dec.row_shard_roce_attn = False
        dec.staging_shape = None
        dec.aux_layers = (1, 2, 3)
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
        dec.head = lambda x, **kw: torch.nn.functional.linear(x, head_weight)
        dec.layers = [
            _make_stub_layer(
                idx,
                tokens=tokens,
                hidden=hidden,
                carry=deferred and idx > 0,
                defer_post=deferred and idx < 3,
                mode=mode,
                init_mix=init_mix,
                step_delta=step_deltas[idx],
                counters=counters,
            )
            for idx in range(4)
        ]
        meta = SimpleNamespace(
            token_ids=torch.zeros(tokens, dtype=torch.int64),
            positions=torch.arange(tokens, dtype=torch.int64),
            sample_indices=torch.arange(tokens, dtype=torch.int64),
            lengths=torch.tensor([tokens], dtype=torch.int32),
            live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
            requests=torch.zeros(tokens, dtype=torch.int64),
        )
        hidden_out, logits, auxiliary, _ = dec(meta)
        return hidden_out, logits, auxiliary, counters

    base_hidden, base_logits, base_aux, _ = run_decoder(deferred=False, mode="standard")
    assert base_hidden.shape == (tokens, hidden)
    assert base_logits.shape == (tokens, vocab)
    assert base_aux.shape == (tokens, 3 * hidden)

    for mode in ("standard", "split_mhc", "attn_fused_mhc"):
        fused_hidden, fused_logits, fused_aux, counters = run_decoder(deferred=True, mode=mode)
        assert fused_hidden.shape == (tokens, hidden)
        assert fused_logits.shape == (tokens, vocab)
        assert torch.equal(fused_hidden.view(torch.uint16), base_hidden.view(torch.uint16))
        assert torch.equal(fused_logits.view(torch.uint16), base_logits.view(torch.uint16))
        assert torch.equal(fused_aux.view(torch.uint16), base_aux.view(torch.uint16))
        if mode == "attn_fused_mhc":
            assert counters["attn_fused_mhc"] == 3
            assert counters["ffn_fused_mhc"] == 4

    # Negative controls: aux_capture rejected on row-sharded, pipelined, or unmaterialized-residual paths.
    for attr, val in (
        ("row_shard_dma", True),
        ("row_shard_roce", True),
        ("pipelined_attn", "full"),
        ("pipelined_attn", "mla_wo"),
    ):
        bad_layer = _make_stub_layer(
            1,
            tokens=tokens,
            hidden=hidden,
            carry=True,
            defer_post=False,
            mode="standard",
            init_mix=init_mix,
            step_delta=step_deltas[1],
        )
        setattr(bad_layer, attr, val)
        with pytest.raises(ValueError, match="deferred aux capture"):
            bad_layer(
                (init_res,), init_mix,
                SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
                None, (None, None, None), aux_capture=[],
            )

    pipelined_hc_layer = _make_stub_layer(
        1,
        tokens=tokens,
        hidden=hidden,
        carry=True,
        defer_post=False,
        mode="standard",
        init_mix=init_mix,
        step_delta=step_deltas[1],
    )
    pipelined_hc_layer.pipelined_attn_hc = True
    pipelined_hc_layer.cr_att_1 = SimpleNamespace(finish=lambda p, d: p)
    half_in = (
        torch.zeros((2, hidden), dtype=torch.bfloat16),
        torch.zeros((2, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((2, 4), dtype=torch.float32),
        torch.zeros((2, 4, 4), dtype=torch.float32),
        torch.zeros((2, hidden), dtype=torch.bfloat16),
        torch.zeros((2, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((2, 4), dtype=torch.float32),
        torch.zeros((2, 4, 4), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="materialized attention mHC residual"):
        pipelined_hc_layer(
            half_in, (init_mix[:2], init_mix[2:]),
            SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
            None, (None, None, None), aux_capture=[],
        )


def test_dspark_aux_capture_real_fused_mhc_allreduce_zero_ulp_parity_and_fx(monkeypatch):
    """Real PreparedFusedMhcAllReducePostYNorm + _link_fused_mhc_layers + make_fx across aux_layers=(1, 2, 3).

    ClusterMhcAllReducePostYNorm rounds local + addend via add.rn.bf16x2, accumulates peer
    ranks 0..W-1 in FP32 with a single BF16 rounding seam before post-mix, and applies the
    exact ClusterMhcPostYNorm residual update, matching unfused canonical AllReduce +
    post-y-norm at 0 ULP across hidden, logits, and every DSpark auxiliary tap.
    """
    tokens, hidden, vocab, world, rank = 4, 5120, 16, 4, 0
    num_layers = 4
    aux_layers = (1, 2, 3)

    g = torch.Generator().manual_seed(4310)
    peer_state: dict = {"xs": [], "addends": [], "calls": []}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )

    layer_weights = [
        (_make_mhc_weights(hidden, torch.bfloat16, seed=400 + i), _make_mhc_weights(hidden, torch.bfloat16, seed=500 + i))
        for i in range(num_layers)
    ]
    attn_deltas = [
        [(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.05).contiguous() for _ in range(world)]
        for _ in range(num_layers)
    ]
    routed_deltas = [
        [(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.05).contiguous() for _ in range(world)]
        for _ in range(num_layers)
    ]
    shared_deltas = [
        [(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.03).contiguous() for _ in range(world)]
        for _ in range(num_layers)
    ]
    norm_weight = (torch.randn((hidden,), dtype=torch.bfloat16, generator=g) * 0.15 + 1.0).contiguous()
    head_weight = (torch.randn((vocab, hidden), dtype=torch.bfloat16, generator=g) * 0.04).contiguous()
    init_emb = (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()

    def _mock_sinkhorn(residual_out: torch.Tensor, scale: float):
        base = residual_out.float().mean(dim=-1)
        pre_out = torch.softmax(base * scale, dim=-1).contiguous()
        post_out = (2.0 * torch.sigmoid(base * (scale + 0.1))).contiguous()
        comb_logits = (base[:, :, None] + base[:, None, :]) * 0.25
        comb_out = torch.softmax(comb_logits, dim=-1).contiguous()
        return pre_out, post_out, comb_out

    class _MockSplitHC:
        def __init__(self, weights: MHCWeights, pre_only: bool, sink_scale: float, *, emit_mxfp8: bool):
            self.weights = weights
            self.pre_only = pre_only
            self.sink_scale = sink_scale
            self.emit_mxfp8 = emit_mxfp8

        def post_y_norm(self, *inputs, pre_mix):
            if self.pre_only:
                (res,) = inputs
                of = res.float()
                contracted = (
                    pre_mix[:, 0:1] * of[:, 0, :]
                    + pre_mix[:, 1:2] * of[:, 1, :]
                    + pre_mix[:, 2:3] * of[:, 2, :]
                    + pre_mix[:, 3:4] * of[:, 3, :]
                ).to(torch.bfloat16)
                yf = contracted.float()
                inv = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-6)
                y = (yf * inv * self.weights.norm.float()).to(torch.bfloat16)
                return res.clone(), y, None, None
            x, res, pp, pc = inputs
            return _post_y_norm_cpu(
                x, res, pp, pc, pre_mix, self.weights.norm, norm_eps=1e-6, emit_mxfp8=self.emit_mxfp8
            )

        def start_sinkhorn(self, residual_out, trigger, trigger2=None, *, anchors=()):
            pre_out, post_out, comb_out = _mock_sinkhorn(residual_out, self.sink_scale)
            return PendingMHCSinkhorn(
                residual_out,
                torch.empty(1, dtype=torch.float32),
                pre_out,
                post_out,
                comb_out,
            )

        def finish_sinkhorn(self, pending, dependency):
            return pending.post_out, pending.comb_out, pending.pre_out

    def _build_decoder(*, fused: bool):
        runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=rank)
        layers = []
        for idx in range(num_layers):
            attn_w, ffn_w = layer_weights[idx]
            carry = fused and idx > 0
            defer_post = fused and idx < num_layers - 1
            layer = object.__new__(decoder.PreparedLayer)
            layer.engram = None
            layer.boundary = None
            layer.concurrent_shared = None
            layer.has_image_mask = False
            layer.has_valid_tokens = False
            layer.row_shard_dma = False
            layer.row_shard_roce = False
            layer.pipelined_attn = None
            layer.pipelined_attn_hc = False
            layer.pipelined_ffn = False
            layer.split_mhc = True
            layer.carry = carry
            layer.defer_mlp_reduce = False
            layer.fused_mhc_runtime = runtime if fused else None
            layer.attention_hc = _MockSplitHC(
                attn_w, pre_only=not carry, sink_scale=0.3 + 0.1 * idx, emit_mxfp8=False
            )
            layer.ffn_hc = _MockSplitHC(
                ffn_w, pre_only=False, sink_scale=0.5 + 0.1 * idx, emit_mxfp8=True
            )

            dummy_x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
            dummy_res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
            dummy_pp = torch.ones((tokens, 4), dtype=torch.float32)
            dummy_pc = torch.eye(4, dtype=torch.float32).expand(tokens, 4, 4).contiguous()

            if fused and carry:
                layer.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    (dummy_x, dummy_res, dummy_pp, dummy_pc),
                    attn_w,
                    runtime=runtime,
                    session=object(),
                    norm_eps=1e-6,
                    has_addend=True,
                    emit_mxfp8=False,
                    release_dependents=True,
                ).functional()
                layer.attn_fused_mhc._finalize()
            else:
                layer.attn_fused_mhc = None

            if fused:
                layer.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    (dummy_x, dummy_res, dummy_pp, dummy_pc),
                    ffn_w,
                    runtime=runtime,
                    session=object(),
                    norm_eps=1e-6,
                    has_addend=False,
                    emit_mxfp8=True,
                    release_dependents=True,
                ).functional()
                layer.ffn_fused_mhc._finalize()
                layer.attention_reduce = layer.ffn_fused_mhc
            else:
                layer.ffn_fused_mhc = None

                def _unfused_attn_ar(src, *, dependencies=(), _idx=idx):
                    peer_xs = list(attn_deltas[_idx])
                    peer_xs[rank] = src
                    return _canonical_allreduce_cpu(peer_xs)

                layer.attention_reduce = _unfused_attn_ar

            def _attn_call(norm, metadata, selection, *, _idx=idx, **kwargs):
                out = (norm * 0.5 + attn_deltas[_idx][rank]).to(torch.bfloat16)
                return out, None, selection

            layer.attention = _attn_call
            layer.router_projection = lambda norm: norm[:, :8].float()

            def _router_call(logits, image_mask=None):
                ids = logits.topk(2, dim=-1).indices.to(torch.int32)
                return SimpleNamespace(
                    ids=ids,
                    weights=torch.softmax(logits.topk(2, dim=-1).values, dim=-1),
                    selected_logits=logits[:, :2],
                )

            layer.router = _router_call

            def _experts(
                norm,
                ids,
                weights_t,
                *,
                prequant_a_values=None,
                prequant_a_scales=None,
                _idx=idx,
                **kwargs,
            ):
                assert prequant_a_values is not None and prequant_a_scales is not None
                q_bias = prequant_a_values.to(torch.float32).mean(dim=-1, keepdim=True) * 1e-4
                return (norm * 0.25 + q_bias + routed_deltas[_idx][rank]).to(torch.bfloat16)

            layer.experts = _experts

            def _shared(norm, *, _idx=idx):
                return (norm * 0.125 + shared_deltas[_idx][rank]).to(torch.bfloat16)

            layer.shared = _shared

            class _UnfusedMlpAR:
                fused_addend = True

                def __init__(self, _idx):
                    self._idx = _idx

                def __call__(self, src, *, addend=None, dependencies=()):
                    peer_xs = list(routed_deltas[self._idx])
                    peer_xs[rank] = src
                    peer_adds = list(shared_deltas[self._idx])
                    peer_adds[rank] = addend
                    return _canonical_allreduce_cpu(peer_xs, peer_adds)

            layer.mlp_reduce = _UnfusedMlpAR(idx)
            if defer_post:
                layer.post = None
            else:
                def _post(x, res, pp, pc):
                    o, _, _, _ = _post_y_norm_cpu(
                        x, res, pp, pc,
                        torch.ones((tokens, 4), dtype=torch.float32),
                        torch.ones((hidden,), dtype=torch.bfloat16),
                        norm_eps=1e-6,
                        emit_mxfp8=False,
                    )
                    return o

                layer.post = _post
            layers.append(layer)

        if fused:
            decoder._link_fused_mhc_layers(layers)

        dec = object.__new__(decoder.PreparedDecoder)
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=0, text={"rms_norm_eps": 1e-6}),
            norm=norm_weight,
        )
        dec.vision = None
        dec.table_requests = _StubTableRequests()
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
        dec.head = lambda x, **kw: torch.nn.functional.linear(x, head_weight)
        dec.layers = layers
        return dec

    unfused_dec = _build_decoder(fused=False)
    fused_dec = _build_decoder(fused=True)
    assert [layer.defer_mlp_reduce for layer in fused_dec.layers] == [True, True, True, False]

    # Deterministic schedule for the 7 fused calls across layers 0..3:
    # L0.attn, L0.mlp->L1.attn, L1.attn, L1.mlp->L2.attn, L2.attn, L2.mlp->L3.attn, L3.attn.
    peer_state["schedule"] = [
        (attn_deltas[0], []),
        (routed_deltas[0], shared_deltas[0]),
        (attn_deltas[1], []),
        (routed_deltas[1], shared_deltas[1]),
        (attn_deltas[2], []),
        (routed_deltas[2], shared_deltas[2]),
        (attn_deltas[3], []),
    ]

    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        requests=torch.zeros(tokens, dtype=torch.int64),
    )

    def _run(dec, emb):
        dec.embedding = lambda *, token_ids, num_rows: emb
        hidden_out, logits, auxiliary, _ = dec(meta)
        return hidden_out, logits, auxiliary

    unfused_hidden, unfused_logits, unfused_aux = _run(unfused_dec, init_emb)

    peer_state["calls"].clear()
    peer_state["cursor"] = 0
    fused_hidden, fused_logits, fused_aux = _run(fused_dec, init_emb)

    assert len(peer_state["calls"]) == 7
    assert [c["has_addend"] for c in peer_state["calls"]] == [False, True, False, True, False, True, False]
    assert unfused_hidden.shape == (tokens, hidden)
    assert unfused_logits.shape == (tokens, vocab)
    assert unfused_aux.shape == (tokens, len(aux_layers) * hidden)
    assert unfused_logits.abs().max().item() > 0
    assert unfused_aux.abs().max().item() > 0

    # Exact 0-ULP bit-for-bit parity on hidden, logits, and every DSpark auxiliary tap.
    assert torch.equal(fused_hidden.view(torch.uint16), unfused_hidden.view(torch.uint16))
    assert torch.equal(fused_logits.view(torch.uint16), unfused_logits.view(torch.uint16))
    assert torch.equal(fused_aux.view(torch.uint16), unfused_aux.view(torch.uint16))
    for k in range(len(aux_layers)):
        s0, s1 = k * hidden, (k + 1) * hidden
        assert torch.equal(fused_aux[:, s0:s1].view(torch.uint16), unfused_aux[:, s0:s1].view(torch.uint16))

    # Clean make_fx tracing of PreparedDecoder.__call__ with aux_capture:
    # 4 attn->ffn + 3 deferred ffn->next-attn across aux_layers = 7 fused custom_op nodes.
    peer_state["cursor"] = 0
    gm = make_fx(lambda emb: _run(fused_dec, emb))(init_emb)
    fused_nodes = [
        n for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default
    ]
    assert len(fused_nodes) == 7

    peer_state["cursor"] = 0
    fx_hidden, fx_logits, fx_aux = gm(init_emb)
    assert torch.equal(fx_hidden.view(torch.uint16), unfused_hidden.view(torch.uint16))
    assert torch.equal(fx_logits.view(torch.uint16), unfused_logits.view(torch.uint16))
    assert torch.equal(fx_aux.view(torch.uint16), unfused_aux.view(torch.uint16))


def test_dspark_aux_capture_bounded_prefill_inactive_suffix_rows_cpu():
    """Bounded prefill (packing is not None) zeros inactive suffix.live rows in deferred auxiliary taps."""
    enc_tokens, suf_tokens, hidden, vocab = 8, 6, 8, 12
    torch.manual_seed(4311)
    init_emb = torch.randn((enc_tokens, hidden), dtype=torch.bfloat16)
    init_mix = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * enc_tokens, dtype=torch.float32)
    step_deltas = [torch.randn((enc_tokens, hidden), dtype=torch.bfloat16) for _ in range(5)]
    head_weight = (torch.randn((vocab, hidden), dtype=torch.float32) * 0.25).bfloat16()
    suffix_live = torch.tensor([True, True, False, True, False, False], dtype=torch.bool)
    suffix_indices = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.int64)

    suffix_meta = SimpleNamespace(
        token_ids=torch.where(suffix_live, torch.arange(suf_tokens, dtype=torch.int64), 0),
        positions=torch.where(suffix_live, torch.arange(suf_tokens, dtype=torch.int64), -1),
        sample_indices=torch.arange(suf_tokens, dtype=torch.int64),
        lengths=torch.tensor([int(suffix_live.sum().item())], dtype=torch.int32),
        live_counts=torch.tensor([int(suffix_live.sum().item()), 1], dtype=torch.int32),
        requests=torch.zeros(suf_tokens, dtype=torch.int64),
    )
    suffix = DecoderSuffix(
        metadata=suffix_meta,
        indices=suffix_indices,
        live=suffix_live,
        replay_start=torch.zeros(1, dtype=torch.int32),
    )

    def _boundary(incoming, pre_mix, metadata, indices, selector):
        res_full = (
            incoming[0]
            if len(incoming) == 1
            else (incoming[1].float() + incoming[0].float()[:, None, :] * incoming[2][:, :, None]).bfloat16()
        )
        res_suf = suffix.gather(res_full)
        post_suf = torch.full((suf_tokens, 4), 0.25, dtype=torch.float32)
        comb_suf = torch.eye(4, dtype=torch.float32).expand(suf_tokens, 4, 4).contiguous()
        norm_suf = res_suf.float().mean(1).bfloat16()
        mix_suf = suffix.gather(pre_mix)
        return suffix, (res_suf, post_suf, comb_suf, norm_suf), mix_suf

    def run_bounded(*, deferred: bool, mode: str):
        counters: dict[str, int] = {"attn_fused_mhc": 0, "ffn_fused_mhc": 0}
        dec = object.__new__(decoder.PreparedDecoder)
        dec.weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-6}),
            norm=torch.ones((hidden,), dtype=torch.bfloat16),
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
        dec.aux_layers = (2, 3, 4)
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
        dec.head = lambda x, **kw: torch.nn.functional.linear(x, head_weight)

        layers = [
            _make_stub_layer(
                0,
                tokens=enc_tokens,
                hidden=hidden,
                carry=False,
                defer_post=False,
                mode="standard",
                init_mix=init_mix,
                step_delta=step_deltas[0],
            )
        ]
        for idx in range(1, 5):
            layers.append(
                _make_stub_layer(
                    idx,
                    tokens=suf_tokens,
                    hidden=hidden,
                    carry=deferred and idx > 1,
                    defer_post=deferred and idx < 4,
                    mode=mode,
                    init_mix=init_mix,
                    step_delta=step_deltas[idx],
                    counters=counters,
                    boundary=_boundary if idx == 1 else None,
                )
            )
        dec.layers = layers
        enc_meta = SimpleNamespace(
            token_ids=torch.arange(enc_tokens, dtype=torch.int64),
            positions=torch.arange(enc_tokens, dtype=torch.int64),
            sample_indices=torch.arange(enc_tokens, dtype=torch.int64),
            lengths=torch.tensor([enc_tokens], dtype=torch.int32),
            live_counts=torch.tensor([enc_tokens, 1], dtype=torch.int32),
            requests=torch.zeros(enc_tokens, dtype=torch.int64),
        )
        hidden_out, logits, auxiliary, _ = dec(enc_meta)
        return hidden_out, logits, auxiliary, counters

    base_hidden, base_logits, base_aux, _ = run_bounded(deferred=False, mode="standard")
    assert base_hidden.shape == (suf_tokens, hidden)
    assert base_logits.shape == (suf_tokens, vocab)
    assert base_aux.shape == (suf_tokens, 3 * hidden)
    assert (base_aux[~suffix_live] == 0).all()
    assert base_aux[suffix_live].abs().max().item() > 0

    for mode in ("standard", "split_mhc", "attn_fused_mhc"):
        fused_hidden, fused_logits, fused_aux, counters = run_bounded(deferred=True, mode=mode)
        assert (fused_aux[~suffix_live] == 0).all()
        assert torch.equal(fused_hidden.view(torch.uint16), base_hidden.view(torch.uint16))
        assert torch.equal(fused_logits.view(torch.uint16), base_logits.view(torch.uint16))
        assert torch.equal(fused_aux.view(torch.uint16), base_aux.view(torch.uint16))
        if mode == "attn_fused_mhc":
            assert counters["attn_fused_mhc"] == 3
            assert counters["ffn_fused_mhc"] == 4
