# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for Step-5 compiler-owned invocation-local temporaries."""

import gc
import weakref
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.step5 import (
    attention as step5_attention,
    decoder as step5_decoder,
    mtp as step5_mtp,
    speculative as step5_speculative,
    vision as step5_vision,
    vision_state as step5_vision_state,
)


class _FakeSession:
    def __init__(self):
        self.finalizers = []

    def add_finalizer(self, callback):
        self.finalizers.append(callback)

    def run_finalizers(self):
        for callback in list(self.finalizers):
            callback()


class _FakeGeometry:
    def __init__(self, *, window, heads=4, groups=2, dimension=192, rotary=64, theta=10000.0):
        self.window = window
        self.heads = heads
        self.groups = groups
        self.dimension = dimension
        self.rotary = rotary
        self.theta = theta

    def local(self, shard):
        return self.heads // shard.world_size, self.groups // shard.world_size


class _FakeConfig:
    def __init__(self, *, hidden=64, vocabulary=128, layers=2, window_by_layer=None, draft_layers=3):
        self.hidden = hidden
        self.vocabulary = vocabulary
        self.layers = layers
        self._window_by_layer = window_by_layer or {}
        self.text = {
            "hidden_size": hidden,
            "vocab_size": vocabulary,
            "rms_norm_eps": 1e-5,
            "intermediate_size": hidden * 2,
            "share_expert_dim": hidden * 2,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_router_scaling_factor": 1.0,
            "swiglu_limits": [7.0] * (layers + draft_layers),
            "swiglu_limits_shared": [7.0] * (layers + draft_layers),
            "num_nextn_predict_layers": draft_layers,
        }
        self.sparse = {
            "sparse_indexer_num_heads": 4,
            "num_provider_groups": 2,
            "sparse_indexer_rope_dim": 64,
            "region_block_size": 8,
            "proxy_dim": 256,
            "topk": 4,
        }

    def attention(self, layer):
        window = self._window_by_layer.get(layer, 512)
        return _FakeGeometry(window=window)

    def vocabulary_partition(self, shard):
        width = self.vocabulary // shard.world_size
        return shard.rank * width, (shard.rank + 1) * width, width


class _FakePool:
    def __init__(self, config, *, slots=4, pages=4):
        self.config = config
        self.backing = torch.zeros((slots, 1), dtype=torch.uint8)
        self.regions = {}
        self.last_hidden = torch.zeros((slots, config.hidden), dtype=torch.bfloat16)
        self.regions["draft.target_hidden"] = torch.zeros((slots, config.hidden), dtype=torch.bfloat16)
        width = config.text["num_nextn_predict_layers"] + 1
        self.regions["draft.pending_count"] = torch.zeros((slots, 1), dtype=torch.int32)
        self.regions["draft.pending_tokens"] = torch.zeros((slots, width), dtype=torch.int64)
        self.regions["draft.pending_hidden"] = torch.zeros((slots, width, config.hidden), dtype=torch.bfloat16)
        self.regions["draft.pending_embedding"] = torch.zeros((slots, width, config.hidden), dtype=torch.bfloat16)
        for i in range(config.text["num_nextn_predict_layers"] - 1):
            self.regions[f"draft{i}.hidden"] = torch.zeros((slots, config.hidden), dtype=torch.bfloat16)
        self._caches = {}
        for layer in range(config.layers + config.text["num_nextn_predict_layers"]):
            a = config.attention(layer)
            if a.window > 0:
                self._caches[layer, "key"] = torch.zeros((slots, a.window, a.groups, a.dimension), dtype=torch.float8_e4m3fn)
                self._caches[layer, "value"] = torch.zeros((slots, a.window, a.groups, a.dimension), dtype=torch.float8_e4m3fn)
            else:
                self._caches[layer, "key"] = torch.zeros((pages, 128, a.groups, a.dimension), dtype=torch.float8_e4m3fn)
                self._caches[layer, "value"] = torch.zeros((pages, 128, a.groups, a.dimension), dtype=torch.float8_e4m3fn)
                self._caches[layer, "index"] = torch.zeros((pages, 16, 256), dtype=torch.float8_e4m3fn)
                self._caches[layer, "pending_key"] = torch.zeros((slots, 8, 1, 256), dtype=torch.bfloat16)
                self._caches[layer, "pending_gate"] = torch.zeros((slots, 8, 1, 256), dtype=torch.bfloat16)

    def cache(self, layer, kind):
        return self._caches[layer, kind]

    def reserved_region(self, name):
        return self.regions[name]


def _make_metadata(tokens, rows, *, blocks=2, samples=None):
    m = Metadata.allocate(tokens, rows, blocks, "cpu", samples=rows if samples is None else samples)
    m.positions.copy_(torch.arange(tokens, dtype=torch.int64))
    m.state_rows.copy_(torch.arange(1, rows + 1, dtype=torch.int64))
    m.starts.zero_()
    m.lengths.fill_(tokens // rows)
    m.requests.copy_(torch.arange(tokens, dtype=torch.int32) // max(tokens // rows, 1))
    m.query_start_loc.copy_(torch.arange(rows + 1, dtype=torch.int32) * (tokens // rows))
    m.live_counts.fill_(tokens)
    m.sample_indices.copy_(torch.arange(m.sample_indices.numel(), dtype=torch.int64))
    return m


def test_step5_declaration_storage_is_released_behaviorally():
    from hyperflare_recipes.components.qk_norm_rope import PreparedQKNormRoPE
    from hyperflare_recipes.components.region_selection import PreparedRegionSelection

    # PreparedQKNormRoPE._finalize_functional drops declaration projected/output/metadata tensors.
    qk = object.__new__(PreparedQKNormRoPE)
    projected = torch.zeros((4, 32), dtype=torch.bfloat16)
    qw = torch.ones(8, dtype=torch.bfloat16)
    kw = torch.ones(8, dtype=torch.bfloat16)
    bias = torch.zeros(8, dtype=torch.bfloat16)
    inverse = torch.ones(4, dtype=torch.float32)
    req = torch.zeros(4, dtype=torch.int64)
    pos = torch.zeros(4, dtype=torch.int64)
    q_out = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
    k_out = torch.zeros((4, 1, 8), dtype=torch.bfloat16)
    v_out = torch.zeros((4, 1, 8), dtype=torch.bfloat16)
    kc = torch.zeros((1, 4, 1, 8), dtype=torch.bfloat16)
    vc = torch.zeros((1, 4, 1, 8), dtype=torch.bfloat16)
    pages = torch.zeros((1, 1), dtype=torch.int32)
    qk.arguments = (projected, qw, kw, bias, inverse, req, pos, q_out, k_out, v_out, kc, vc, pages)
    qk.output = (q_out, k_out, v_out)
    qk.empty = torch.empty(0)
    qk_refs = [weakref.ref(t) for t in (projected, req, pos, q_out, k_out, v_out, pages)]
    qk._finalize_functional()
    del projected, req, pos, q_out, k_out, v_out, pages
    gc.collect()
    assert qk.arguments is None and qk.output is None
    assert all(ref() is None for ref in qk_refs)

    # PreparedRegionSelection._finalize_functional drops declaration metadata/scratch/output tensors.
    sel = object.__new__(PreparedRegionSelection)
    query = torch.zeros((4, 1, 2, 16), dtype=torch.bfloat16)
    weights = torch.zeros((4, 1, 2), dtype=torch.float32)
    cache = torch.zeros((2, 4, 16), dtype=torch.bfloat16)
    meta = _make_metadata(4, 1, samples=1)
    requests = torch.zeros(4, dtype=torch.int32)
    positions = torch.zeros(4, dtype=torch.int64)
    lengths = torch.zeros(1, dtype=torch.int32)
    selected = torch.zeros((4, 1, 8), dtype=torch.int32)
    scratch = torch.zeros((16,), dtype=torch.uint8)
    sel.metadata = meta
    sel.requests = requests
    sel.positions = positions
    sel.lengths = lengths
    sel.scratch = scratch
    sel.arguments = (query, weights, cache, meta.page_table, requests, positions, lengths, selected)
    sel_refs = [weakref.ref(t) for t in (query, weights, meta.page_table, requests, positions, lengths, selected, scratch)]
    sel._finalize_functional()
    del query, weights, meta, requests, positions, lengths, selected, scratch
    gc.collect()
    assert sel.arguments is None and sel.metadata is None and sel.scratch is None
    assert all(ref() is None for ref in sel_refs)

    # PreparedDecoder.release_outputs and PreparedProposals.release_outputs drop declaration scratch/outputs.
    dec = object.__new__(step5_decoder.PreparedDecoder)
    dec_tensor = torch.zeros((4, 16), dtype=torch.bfloat16)
    dec_aux = torch.zeros((4, 16), dtype=torch.bfloat16)
    dec.scratch = SimpleNamespace(embedding=dec_tensor)
    dec.auxiliary = dec_aux
    dec_refs = [weakref.ref(dec_tensor), weakref.ref(dec_aux)]
    dec.release_outputs()
    del dec_tensor, dec_aux
    gc.collect()
    assert dec.scratch is None and dec.auxiliary is None
    assert all(ref() is None for ref in dec_refs)


def test_step5_attention_window_and_sparse_functional_modes(monkeypatch):
    committed = []
    compressed = []
    persistent_calls = []

    class FakeProjection:
        def __init__(self, source, weight, output, *, session, name):
            self.weight = weight
            self.out_shape = tuple(output.shape)
            self.out_dtype = output.dtype
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, x):
            return torch.nn.functional.linear(x, self.weight).to(self.out_dtype)

    class FakeAllReduce:
        def __init__(self, source, output, *, runtime, coordinator, session, name):
            self.expected_dtype = source.dtype
            self.out_dtype = output.dtype
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, x):
            assert x.dtype == self.expected_dtype
            return x.to(self.out_dtype)

    class FakeQKNormRoPE:
        def __init__(self, projected, qw, kw, inverse, metadata, query, key, *, value=None, **kwargs):
            self.q_shape, self.q_dtype = tuple(query.shape), query.dtype
            self.k_shape, self.k_dtype = tuple(key.shape), key.dtype
            self.v_shape, self.v_dtype = (None, None) if value is None else (tuple(value.shape), value.dtype)
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, projected, metadata):
            q = torch.ones(self.q_shape, dtype=self.q_dtype)
            k = torch.full(self.k_shape, 2.0, dtype=self.k_dtype)
            v = None if self.v_shape is None else torch.full(self.v_shape, 3.0, dtype=self.v_dtype)
            return q, k, v

    class FakeRegionSelection:
        def __init__(self, query, weights, cache, metadata, selected, **kwargs):
            self.selected_shape = tuple(selected.shape)
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, query, weights, metadata):
            assert weights.dtype == torch.float32
            assert query.ndim == 4
            return torch.zeros(self.selected_shape, dtype=torch.int32)

    class FakeSelectedAttention:
        def __init__(self, query, key, value, pages, requests, positions, selected_tokens, output, **kwargs):
            self.out_shape, self.out_dtype = tuple(output.shape), output.dtype
            self.seen_selected_dtype = None
            self.seen_gate_shape = None
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, query, pages, requests, positions, selected_tokens, *, output_gate=None):
            self.seen_selected_dtype = selected_tokens.dtype
            self.seen_gate_shape = tuple(output_gate.shape)
            return torch.ones(self.out_shape, dtype=self.out_dtype)

    class FakeWindowAttention:
        def __init__(self, query, key, value, hkey, hvalue, metadata, output, **kwargs):
            self.out_shape, self.out_dtype = tuple(output.shape), output.dtype
            self.seen_proposal = None
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, query, key, value, metadata, *, output_gate=None, proposal=None):
            self.seen_proposal = proposal
            return torch.ones(self.out_shape, dtype=self.out_dtype)

    monkeypatch.setattr(step5_attention, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(step5_attention, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(step5_attention, "PreparedQKNormRoPE", FakeQKNormRoPE)
    monkeypatch.setattr(step5_attention, "PreparedRegionSelection", FakeRegionSelection)
    monkeypatch.setattr(step5_attention, "PreparedSelectedAttention", FakeSelectedAttention)
    monkeypatch.setattr(step5_attention, "PreparedWindowAttention", FakeWindowAttention)
    monkeypatch.setattr(
        step5_attention,
        "commit_gated",
        lambda k, v, hk, hv, m, counts: committed.append((k.stride(0), v.stride(0), k.is_contiguous(), v.is_contiguous(), tuple(counts.tolist()))),
    )
    monkeypatch.setattr(
        step5_attention,
        "compress",
        lambda k, g, pk, pg, m, s: compressed.append((tuple(k.shape), tuple(g.shape), g.is_contiguous())),
    )
    monkeypatch.setattr(
        step5_attention,
        "persistent_copy",
        lambda tensor: (persistent_calls.append(tuple(tensor.shape)), tensor)[1],
    )

    config = _FakeConfig(layers=2, window_by_layer={0: 512, 1: -1})
    shard = TensorParallelShard(0, 1)
    pool = _FakePool(config)
    scratch = step5_attention.AttentionScratch.allocate(config, shard, 4, 128, "cpu", requests=2)
    meta = _make_metadata(4, 2)
    source = torch.randn((4, config.hidden), dtype=torch.bfloat16)
    session = _FakeSession()

    # Window layer (verify mode defers commit, returns record; cache_only commits or stages proposal)
    a0 = config.attention(0)
    heads, groups = a0.local(shard)
    main_w = (heads + 2 * groups) * a0.dimension + heads
    w0 = SimpleNamespace(
        qkvg=torch.randn((main_w, config.hidden), dtype=torch.bfloat16) * 0.01,
        output=torch.randn((config.hidden, heads * a0.dimension), dtype=torch.bfloat16) * 0.01,
        q_norm=torch.ones(a0.dimension, dtype=torch.bfloat16),
        k_norm=torch.ones(a0.dimension, dtype=torch.bfloat16),
    )
    attn_win = step5_attention.PreparedAttention(
        0, w0, config, shard, source, scratch, meta, pool,
        mode="verify", runtime=None, coordinator=None, session=session, name="win", workspace=None,
    )
    assert not hasattr(attn_win, "scratch_tensors")
    assert attn_win.projection.functional_session is session
    assert attn_win.reduction.functional_session is session
    out_win, rec_win = attn_win(source, meta)
    assert out_win.dtype == torch.bfloat16
    assert rec_win is not None and len(rec_win) == 2
    assert len(committed) == 0
    attn_win.commit(torch.tensor([1, 2], dtype=torch.int32), rec_win, meta)
    assert len(committed) == 1 and committed[-1][-1] == (1, 2)

    # cache_only with proposal
    prop_k = torch.zeros((4, 3, groups, a0.dimension), dtype=torch.bfloat16)
    prop_v = torch.zeros_like(prop_k)
    res_none, rec_none = attn_win(source, meta, cache_only=True, proposal=(prop_k, prop_v, 1))
    assert res_none is None and rec_none is None
    assert torch.all(prop_k[:, 1] == 2.0) and torch.all(prop_v[:, 1] == 3.0)

    # Sparse layer (verify mode returns contiguous (index_key, index_gate) with matching stride(0))
    index_width = (groups * 2 + 2) * 256 + groups * 2
    w1 = SimpleNamespace(
        qkvg=torch.randn((main_w + index_width, config.hidden), dtype=torch.bfloat16) * 0.01,
        output=torch.randn((config.hidden, heads * a0.dimension), dtype=torch.bfloat16) * 0.01,
        q_norm=torch.ones(a0.dimension, dtype=torch.bfloat16),
        k_norm=torch.ones(a0.dimension, dtype=torch.bfloat16),
        indexer={
            "q_norm": torch.ones(256, dtype=torch.bfloat16),
            "k_norm": torch.ones(256, dtype=torch.bfloat16),
            "k_bias": torch.zeros(256, dtype=torch.bfloat16),
        },
    )
    attn_sparse = step5_attention.PreparedAttention(
        1, w1, config, shard, source, scratch, meta, pool,
        mode="verify", runtime=None, coordinator=None, session=session, name="sparse", workspace=None,
    )
    out_sp, rec_sp = attn_sparse(source, meta)
    assert out_sp.dtype == torch.bfloat16
    assert attn_sparse.attention.seen_selected_dtype == torch.int32
    assert attn_sparse.attention.seen_gate_shape == (4, heads)
    assert len(compressed) == 1 and compressed[0][2] is True
    assert rec_sp is not None and rec_sp[0].stride(0) == rec_sp[1].stride(0) == 256
    assert rec_sp[0].is_contiguous() and rec_sp[1].is_contiguous()
    attn_sparse.commit(torch.tensor([2, 1], dtype=torch.int32), rec_sp, meta)
    assert committed[-1][:4] == (256, 256, True, True)
    assert len(persistent_calls) == 3  # win inverse + sparse inverse + sparse index_inverse


def test_step5_feed_forward_dense_and_moe_overlap_finalizer_order(monkeypatch):
    events = []
    session = _FakeSession()

    class FakeMLP:
        def __init__(self, source, weight, gate_up, intermediate, output, **kwargs):
            self.up_projection = SimpleNamespace(output=gate_up)
            self.intermediate = intermediate
            self.down_projection = SimpleNamespace(output=output)
            self.is_functional = False

        def functional(self, *, session):
            events.append("mlp.functional")
            self.up_projection.output = self.intermediate = self.down_projection.output = None
            self.is_functional = True
            return self

        def __call__(self, x):
            return x * 2.0

    class FakeProjection:
        def __init__(self, source, weight, output, **kwargs):
            self.plan = "router_proj_plan"

        def functional(self, *, session):
            events.append("router_projection.functional")
            return self

        def __call__(self, x):
            return torch.ones((x.shape[0], 4), dtype=torch.float32)

    class FakeRouter:
        def __init__(self, logits, scratch, *, num_valid_tokens=None, **kwargs):
            self.plan = "router_plan"
            self.has_valid = num_valid_tokens is not None
            self.seen_valid = None

        def functional(self, *, session):
            events.append("router.functional")
            return self

        def __call__(self, logits, *, num_valid_tokens=None):
            if self.has_valid:
                assert num_valid_tokens is not None
            else:
                assert num_valid_tokens is None
            self.seen_valid = num_valid_tokens
            return SimpleNamespace(
                ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
                weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
            )

    class FakeExperts:
        def __init__(self, source, experts, ids, weights, output, *, session, workspace, **kwargs):
            self.plan = "experts_plan"
            self.binding = None
            session.add_finalizer(self._bind)

        def _bind(self):
            events.append("experts._bind")
            self.binding = SimpleNamespace(implementation="micro")

        def functional(self, *, session):
            events.append("experts.functional")
            session.add_finalizer(self._finalize_functional)
            return self

        def _finalize_functional(self):
            events.append("experts._finalize_functional")
            self.binding = None

        def __call__(self, source, ids, weights):
            return source * 3.0

    class FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace):
            # Must see non-None declaration outputs before mlp.functional() runs!
            assert mlp.up_projection.output is not None
            assert mlp.intermediate is not None
            assert mlp.down_projection.output is not None
            self.mlp = mlp
            self.defer_launch = False
            events.append("concurrent.__init__")

        def set_schedule(self, schedule):
            self.schedule = schedule
            self.defer_launch = schedule == step5_decoder.default_shared_expert_schedule(
                overlap=True, defer_launch=True
            )

        def functional(self, *, session):
            events.append("concurrent.functional")
            self.mlp.functional(session=session)
            return self

        def start(self, hidden, *, launch_order=None):
            return ("pending", hidden)

        def finish(self, pending, routed, *, launch_order=None):
            tag, hidden = pending
            assert tag == "pending"
            return self.mlp(hidden)

    class FakeAllReduce:
        def __init__(self, source, output, **kwargs):
            self.source_dtype = source.dtype

        def functional(self, *, session):
            return self

        def __call__(self, x):
            assert x.dtype == self.source_dtype
            return x

    monkeypatch.setattr(step5_decoder, "PreparedMLP", FakeMLP)
    monkeypatch.setattr(step5_decoder, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(step5_decoder, "PreparedRouter", FakeRouter)
    monkeypatch.setattr(step5_decoder, "PreparedRoutedExperts", FakeExperts)
    monkeypatch.setattr(step5_decoder, "ConcurrentSharedExpert", FakeConcurrent)
    monkeypatch.setattr(step5_decoder, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(step5_decoder, "register_finalizer", lambda sess, cb, workspace=None: sess.add_finalizer(cb))

    config = _FakeConfig(layers=2)
    shard = TensorParallelShard(0, 1)
    scratch2 = step5_decoder.Scratch.allocate(config, shard, 2, 2, 128, "cpu")
    weights_moe = SimpleNamespace(mlp="mlp_w", router="r_w", correction="c_w", experts="exp_w")
    valid_count = torch.tensor([2], dtype=torch.int32)

    moe = step5_decoder.PreparedFeedForward(
        1, weights_moe, config, scratch2, runtime=None, coordinator=None,
        session=session, name="moe2", workspace="arena", overlap=True,
        reduce_output=True, num_valid_tokens=valid_count,
    )
    session.run_finalizers()
    assert moe.concurrent.defer_launch is True
    assert moe.experts.binding is None
    assert events.index("concurrent.__init__") < events.index("mlp.functional")
    assert events.index("experts._bind") < events.index("experts._finalize_functional")

    x = torch.ones((2, config.hidden), dtype=torch.bfloat16)
    y = moe(x, num_valid_tokens=valid_count)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, torch.full_like(y, 5.0))
    assert moe.router.seen_valid is valid_count

    # Dense FFN (reduce_output=True widens to FP32, reduces, narrows back to BF16)
    weights_dense = SimpleNamespace(mlp="mlp_w", experts=None)
    dense = step5_decoder.PreparedFeedForward(
        0, weights_dense, config, scratch2, runtime=None, coordinator=None,
        session=_FakeSession(), name="dense2", workspace="arena", overlap=True, reduce_output=True,
    )
    yd = dense(x)
    assert yd.dtype == torch.bfloat16
    torch.testing.assert_close(yd, torch.full_like(yd, 2.0))


def test_step5_decoder_unscored_scored_and_speculative_return_embedded(monkeypatch):
    norm_shapes = []
    scored_inputs = []
    committed_layers = []

    class FakeEmbedding:
        def __init__(self, weight, ids, local_out, out, **kwargs):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs=False):
            assert dynamic_inputs is True
            return self

        def lookup(self, ids, *, num_rows=None):
            return self.weight[ids].clone()

        def gather(self, local):
            return local.clone()

    class FakeRMSNorm:
        def __init__(self, source, weight, output, *, residual=None, **kwargs):
            self.add_residual = residual is not None

        def functional(self):
            return self

        def __call__(self, source, residual=None):
            norm_shapes.append(tuple(source.shape))
            if self.add_residual and residual is not None:
                source.add_(residual)
            return source.bfloat16()

    class FakeAttn:
        def __init__(self, layer, *args, mode="prefill", reduce_output=True, **kwargs):
            self.layer = layer
            self.reduction = None if not reduce_output else "reduce"
            self.retain = mode == "verify"

        def __call__(self, hidden, metadata):
            return torch.ones_like(hidden), (f"k{self.layer}", f"v{self.layer}") if self.retain else None

        def commit(self, counts, record, metadata):
            committed_layers.append((self.layer, record, tuple(counts.tolist())))

    class FakeFFN:
        def __init__(self, layer, *args, **kwargs):
            self.dynamic_valid_tokens = False

        def __call__(self, hidden, *, num_valid_tokens=None):
            return torch.full_like(hidden, 2.0)

    class FakeHead:
        def __init__(self, source, weight, local_logits, logits, **kwargs):
            self.vocab = logits.shape[-1]

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.ones((x.shape[0], self.vocab), dtype=torch.bfloat16)

    class FakeScoring:
        def prepare(self, source, weight, *, vocabulary, session, coordinator, name, logits_dtype=torch.bfloat16):
            return lambda src: scored_inputs.append((tuple(src.shape), src.dtype))

    monkeypatch.setattr(step5_decoder, "PreparedShardedEmbedding", FakeEmbedding)
    monkeypatch.setattr(step5_decoder, "PreparedRMSNorm", FakeRMSNorm)
    monkeypatch.setattr(step5_decoder, "PreparedAttention", FakeAttn)
    monkeypatch.setattr(step5_decoder, "PreparedFeedForward", FakeFFN)
    monkeypatch.setattr(step5_decoder, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(step5_decoder.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda runtime, source: False))

    config = _FakeConfig(hidden=16, vocabulary=32, layers=2)
    shard = TensorParallelShard(0, 1)
    pool = _FakePool(config)
    scratch = step5_decoder.Scratch.allocate(config, shard, 6, 2, 128, "cpu")
    meta = _make_metadata(6, 2, samples=2)
    layer_w = SimpleNamespace(
        input_norm=torch.ones(16, dtype=torch.bfloat16),
        post_attention_norm=torch.ones(16, dtype=torch.bfloat16),
        experts=None,
    )
    weights_no_draft = SimpleNamespace(
        config=config, shard=shard,
        embedding=torch.arange(32 * 16, dtype=torch.bfloat16).view(32, 16) * 0.01,
        layers=(layer_w, layer_w),
        norm=torch.ones(16, dtype=torch.bfloat16),
        head=torch.ones((32, 16), dtype=torch.bfloat16),
        draft=None,
    )

    # 1. Unscored prefill without draft: final norm runs ONLY on sampled rows (2, 16), not (6, 16)
    dec_unscored = step5_decoder.PreparedDecoder(
        weights_no_draft, scratch, meta, pool, mode="prefill", runtime=None,
        embedding_runtime=None, vocabulary_runtime=None, coordinator=None,
        session=_FakeSession(), name="unscored", workspace=None,
    )
    dec_unscored.release_outputs()
    assert dec_unscored.scratch is None and dec_unscored.auxiliary is None
    assert not hasattr(dec_unscored, "scratch_tensors")
    norm_shapes.clear()
    sampled, logits, aux, records = dec_unscored(meta)
    assert sampled.shape == (2, 16) and logits.shape == (2, 32)
    assert aux is None and records == ()
    assert norm_shapes[-1] == (2, 16)

    # 2. Scored prefill: narrows full residual, runs score_norm + scoring
    dec_scored = step5_decoder.PreparedDecoder(
        weights_no_draft, scratch, meta, pool, mode="prefill", runtime=None,
        embedding_runtime=None, vocabulary_runtime=None, coordinator=None,
        session=_FakeSession(), name="scored", workspace=None, scoring=FakeScoring(),
    )
    dec_scored.release_outputs()
    scored_inputs.clear()
    dec_scored(meta)
    assert scored_inputs == [((6, 16), torch.bfloat16)]

    # 3. Verify mode with return_embedded=True (PreparedRound path)
    weights_draft = SimpleNamespace(**vars(weights_no_draft))
    weights_draft.draft = (object(),)
    dec_verify = step5_decoder.PreparedDecoder(
        weights_draft, scratch, meta, pool, mode="verify", runtime=None,
        embedding_runtime=None, vocabulary_runtime=None, coordinator=None,
        session=_FakeSession(), name="verify", workspace=None, return_embedded=True,
    )
    assert dec_verify.auxiliary is not None
    dec_verify.release_outputs()
    assert dec_verify.scratch is None and dec_verify.auxiliary is None
    meta.token_ids.copy_(torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64))
    sampled, logits, aux, records = dec_verify(meta)
    narrowed, embedded = aux
    assert narrowed.shape == embedded.shape == (6, 16)
    assert narrowed.dtype == embedded.dtype == torch.bfloat16
    # In-place FP32 residual additions must NOT have mutated embedded!
    torch.testing.assert_close(embedded, weights_draft.embedding[meta.token_ids])
    assert not torch.equal(narrowed, embedded)
    assert len(records) == 2
    dec_verify.commit(torch.tensor([2, 1], dtype=torch.int32), records, meta)
    assert committed_layers == [(0, ("k0", "v0"), (2, 1)), (1, ("k1", "v1"), (2, 1))]


def test_step5_mtp_feedback_proposals_accepted_context_and_round_wiring(monkeypatch):
    committed = []

    class FakeEmbedding:
        def __init__(self, weight, ids, local_out, out, **kwargs):
            self.weight = weight

        def functional(self, *, session, dynamic_inputs=False):
            return self

        def lookup(self, ids, *, num_rows=None):
            return self.weight[ids].clone()

        def gather(self, local):
            return local.clone()

        def __call__(self, ids):
            return self.gather(self.lookup(ids))

    class FakePairedNorm:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, left, right):
            return torch.cat((left, right), -1)

    class FakeProjection:
        def __init__(self, source, weight, output, **kwargs):
            self.weight = weight

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.nn.functional.linear(x, self.weight).bfloat16()

    class FakeRMSNorm:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, x, residual=None):
            return x.bfloat16()

    class FakeHead:
        def __init__(self, source, weight, local_logits, logits, **kwargs):
            self.vocab = logits.shape[-1]

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.ones((x.shape[0], self.vocab), dtype=torch.bfloat16)

    class FakeAttn:
        def __init__(self, layer, *args, mode="prefill", reduce_output=True, **kwargs):
            self.layer = layer
            self.reduction = "r" if reduce_output else None
            self.mode = mode

        def __call__(self, hidden, metadata, *, cache_only=False):
            assert metadata.requests.is_contiguous() and metadata.requests.stride() == (1,)
            if cache_only:
                committed.append(("cache_only", self.layer, tuple(metadata.lengths.tolist())))
                return None, None
            return torch.zeros_like(hidden), ("k", "v") if self.mode == "verify" else None

        def commit(self, counts, record, metadata):
            committed.append(("commit", self.layer, record, tuple(counts.tolist())))

    class FakeFFN:
        def __init__(self, *args, **kwargs):
            self.dynamic_valid_tokens = False

        def __call__(self, hidden, *, num_valid_tokens=None):
            return torch.zeros_like(hidden)

    class FakeLayer:
        def __init__(self, w, attention, mlp, scratch, eps, **kwargs):
            self.attention = attention
            self.input_norm = lambda x: x.bfloat16()

        def __call__(self, residual, metadata):
            out, rec = self.attention(residual.bfloat16(), metadata)
            return out, rec

    def fake_gather_rows(src, rows, dst):
        dst.copy_(src[rows])

    def fake_save_hidden(src, dst, rows, mask):
        for i in range(rows.numel()):
            if bool(mask[i]):
                dst[rows[i]].copy_(src[i])

    monkeypatch.setattr(step5_mtp, "PreparedShardedEmbedding", FakeEmbedding)
    monkeypatch.setattr(step5_mtp, "PreparedPairedRMSNorm", FakePairedNorm)
    monkeypatch.setattr(step5_mtp, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(step5_mtp, "PreparedRMSNorm", FakeRMSNorm)
    monkeypatch.setattr(step5_mtp, "PreparedVocabularyProjection", FakeHead)
    monkeypatch.setattr(step5_mtp, "PreparedAttention", FakeAttn)
    monkeypatch.setattr(step5_mtp, "PreparedFeedForward", FakeFFN)
    monkeypatch.setattr(step5_mtp, "PreparedDecoderLayer", FakeLayer)
    monkeypatch.setattr(step5_mtp, "gather_rows", fake_gather_rows)
    monkeypatch.setattr(step5_mtp, "save_hidden", fake_save_hidden)
    monkeypatch.setattr(step5_mtp.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda runtime, source: False))

    config = _FakeConfig(hidden=16, vocabulary=32, layers=2, draft_layers=3)
    shard = TensorParallelShard(0, 1)
    pool = _FakePool(config)
    draft_layer_w = SimpleNamespace(input_norm=torch.ones(16), post_attention_norm=torch.ones(16), experts=None)
    draft_entry = {
        "layer": draft_layer_w,
        "enorm": torch.ones(16, dtype=torch.bfloat16),
        "hnorm": torch.ones(16, dtype=torch.bfloat16),
        "projection": torch.ones((16, 32), dtype=torch.bfloat16) * 0.05,
        "norm": torch.ones(16, dtype=torch.bfloat16),
        "head": torch.ones((32, 16), dtype=torch.bfloat16),
    }
    weights = SimpleNamespace(
        config=config, shard=shard,
        embedding=torch.ones((32, 16), dtype=torch.bfloat16),
        draft=(draft_entry, draft_entry, draft_entry),
    )
    scratch = step5_decoder.Scratch.allocate(config, shard, 16, 16, 128, "cpu")
    common = dict(runtime=None, embedding_runtime=None, vocabulary_runtime=None,
                  coordinator=None, session=_FakeSession(), workspace=None)

    # 1. PreparedAcceptedContext functional contract
    m_acc = _make_metadata(8, 2, samples=8)
    m_acc.token_ids.copy_(torch.arange(1, 9, dtype=torch.int64))
    ctx = step5_mtp.PreparedAcceptedContext(weights, m_acc, pool).functional()
    assert ctx.metadata is None and not hasattr(ctx, "scratch_tensors")
    hidden_acc = torch.full((8, 16), 3.0, dtype=torch.bfloat16)
    emb_acc = torch.full((8, 16), 5.0, dtype=torch.bfloat16)
    ctx((hidden_acc, emb_acc), torch.tensor([2, 0], dtype=torch.int32), m_acc)
    assert int(pool.reserved_region("draft.pending_count")[1, 0]) == 2
    assert int(pool.reserved_region("draft.pending_count")[2, 0]) == 0
    assert pool.reserved_region("draft.pending_tokens")[1, :2].tolist() == [1, 2]

    # 2. PreparedProposals (depth=2 -> pitch = len(draft) + 1 + depth = 6, batch=2 -> 12 rows)
    prop_scratch = step5_decoder.Scratch.allocate(config, shard, 12, 2, 128, "cpu")
    prop_scratch_refs = [
        weakref.ref(t)
        for t in (prop_scratch.embedding, prop_scratch.normalized, prop_scratch.partial, prop_scratch.reduced)
    ]
    draft = step5_mtp.PreparedProposals(weights, pool, prop_scratch, batch=2, depth=2, name="prop", **common)
    assert draft.logit_shape == (2, 32) and draft.logit_dtype == torch.bfloat16
    assert not hasattr(draft, "scratch_tensors")
    assert not hasattr(draft, "logits") and not hasattr(draft, "output")
    assert draft.release_outputs() is None
    del prop_scratch
    gc.collect()
    assert all(ref() is None for ref in prop_scratch_refs)
    states = torch.tensor([1, 2], dtype=torch.int64)
    before = torch.tensor([5, 5], dtype=torch.int64)
    active = torch.tensor([True, False])
    st = draft.begin(torch.where(active, states, 0))
    assert int(st.pending_count[0, 0]) == 2 and int(st.pending_count[1, 0]) == 0
    committed.clear()
    logits0, st = draft.step(st, 0, torch.tensor([7, 0]), before, states, active)
    logits1, st = draft.step(st, 1, torch.tensor([8, 0]), before, states, active)
    assert logits0.shape == logits1.shape == (2, 32)
    draft.finish(st, before, states, active)
    # Pending count cleared for active row 1; predictors 0 & 1 committed count=(2,0), predictor 2 ran cache_only
    assert int(pool.reserved_region("draft.pending_count")[1, 0]) == 0
    assert committed[0] == ("commit", 2, ("k", "v"), (2, 0))
    assert committed[1] == ("commit", 3, ("k", "v"), (2, 0))
    assert committed[2][0] == "cache_only" and committed[2][1] == 4

    # 3. PreparedFeedback functional contract (no retained metadata/buffers)
    m_fb = _make_metadata(4, 1, samples=4)
    aux = torch.ones((4, 16), dtype=torch.bfloat16)
    fb = step5_mtp.PreparedFeedback(weights, aux, m_fb, pool, scratch=scratch, name="fb", **common).functional()
    assert not hasattr(fb, "scratch_tensors")
    assert fb.flush.embedding is None
    fb(aux, torch.tensor([4], dtype=torch.int32), m_fb)
    assert torch.all(pool.reserved_region("draft.target_hidden")[1] == 1.0)

    # 4. PreparedRound passes no buffers= kwarg and configures return_embedded=True + PreparedAcceptedContext
    captured = {}
    monkeypatch.setattr(
        step5_speculative.PreparedCausalDraftRound,
        "__init__",
        lambda self, owner, batch, width, name, **kwargs: captured.update(kwargs),
    )
    step5_speculative.PreparedRound(SimpleNamespace(), 2, 4, "spec2x4")
    assert "buffers" not in captured
    assert captured["decoder_factory"].keywords == {"return_embedded": True, "tune_overlap": True}
    assert captured["proposal_factory"] is step5_mtp.PreparedProposals
    built_ctx = captured["context_factory"](weights, m_acc, pool)
    assert isinstance(built_ctx, step5_mtp.PreparedAcceptedContext)


def test_step5_vision_and_vision_generation_functional(monkeypatch):
    persistent_calls = []
    published = []

    class FakeProjection:
        def __init__(self, source, weight, output, *, bias=None, session, name):
            self.out_shape, self.out_dtype = tuple(output.shape), output.dtype
            self.bias = bias
            self.functional_session = None

        def functional(self, *, session):
            self.functional_session = session
            return self

        def __call__(self, x):
            assert x.dtype == torch.bfloat16
            return torch.ones(self.out_shape, dtype=self.out_dtype)

    class FakeVarlen:
        def __init__(self, q, k, v, cu, out, **kwargs):
            self.out_shape, self.out_dtype = tuple(out.shape), out.dtype
            self.seen_cu = None
            self.seen_v_contig = None

        def functional(self, *, session):
            return self

        def __call__(self, q, k, v, cu):
            self.seen_cu = cu
            self.seen_v_contig = v.is_contiguous()
            return torch.ones(self.out_shape, dtype=self.out_dtype)

    class FakeAllReduce:
        def __init__(self, source, output, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return x

    def fake_neighborhood(source, indices, output):
        output.fill_(1.0)

    class FakePublish:
        def __init__(self, state, inputs, completion, frame, sequence):
            pass

        def __call__(self, output, num_features, errors):
            published.append((tuple(output.shape), int(num_features.item()), int(errors.item())))

    monkeypatch.setattr(step5_vision, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(step5_vision, "PreparedVarlenAttention", FakeVarlen)
    monkeypatch.setattr(step5_vision, "PreparedAllReduce", FakeAllReduce)
    monkeypatch.setattr(step5_vision, "neighborhood", fake_neighborhood)
    monkeypatch.setattr(
        step5_vision,
        "persistent_copy",
        lambda tensor: (persistent_calls.append(tuple(tensor.shape)), tensor)[1],
    )
    monkeypatch.setattr(step5_vision_state, "PreparedFeaturePublication", FakePublish)

    shard = TensorParallelShard(0, 4)
    capacity = 64
    scratch = step5_vision.VisionScratch.allocate(capacity, shard, "cpu")
    inputs = step5_vision.VisionInputs(
        vision_pixel_values=torch.ones((capacity, 588), dtype=torch.float32),
        vision_position_ids=torch.zeros((capacity, 2), dtype=torch.int64),
        vision_interpolation_indices=torch.zeros((capacity, 4), dtype=torch.int64),
        vision_interpolation_weights=torch.full((capacity, 4), 0.25, dtype=torch.float32),
        vision_downsample1_indices=torch.zeros((capacity // 4, 9), dtype=torch.int32),
        vision_downsample2_indices=torch.zeros((capacity // 16, 9), dtype=torch.int32),
        vision_cu_seqlens=torch.zeros((step5_vision.MAX_VIEWS + 1,), dtype=torch.int32),
        vision_num_patches=torch.tensor([capacity], dtype=torch.int32),
        vision_num_features=torch.tensor([capacity // 16], dtype=torch.int32),
        vision_slot=torch.tensor([0], dtype=torch.int32),
        vision_generation=torch.tensor([1], dtype=torch.int64),
        vision_feature_offset=torch.tensor([0], dtype=torch.int32),
    )
    layer_w = {
        "norm1": (torch.ones(1536, dtype=torch.bfloat16), torch.zeros(1536, dtype=torch.bfloat16)),
        "norm2": (torch.ones(1536, dtype=torch.bfloat16), torch.zeros(1536, dtype=torch.bfloat16)),
        "scale1": torch.ones(1536, dtype=torch.bfloat16),
        "scale2": torch.ones(1536, dtype=torch.bfloat16),
        "qkv": (torch.ones((3 * 4 * 96, 1536), dtype=torch.bfloat16), torch.zeros(3 * 4 * 96, dtype=torch.bfloat16)),
        "output": (torch.ones((1536, 4 * 96), dtype=torch.bfloat16), torch.zeros(1536, dtype=torch.bfloat16)),
        "up": (torch.ones((8960 // 4, 1536), dtype=torch.bfloat16), torch.zeros(8960 // 4, dtype=torch.bfloat16)),
        "down": (torch.ones((1536, 8960 // 4), dtype=torch.bfloat16), torch.zeros(1536, dtype=torch.bfloat16)),
    }
    weights = SimpleNamespace(
        patch=torch.ones((1536, 588), dtype=torch.bfloat16),
        position=torch.zeros((2704, 1536), dtype=torch.bfloat16),
        norm=(torch.ones(1536, dtype=torch.bfloat16), torch.zeros(1536, dtype=torch.bfloat16)),
        layers=(layer_w,),
        first=(torch.ones((3072 // 4, 1536 * 9), dtype=torch.bfloat16), torch.zeros(3072 // 4, dtype=torch.bfloat16)),
        second=(torch.ones((6144, 3072 // 4 * 9), dtype=torch.bfloat16), torch.zeros(6144, dtype=torch.bfloat16)),
        projector=torch.ones((4096 // 4, 6144), dtype=torch.bfloat16),
    )

    session = _FakeSession()
    encoder = step5_vision.PreparedVision(
        weights, scratch, inputs, runtime=None, coordinator=None, session=session, workspace=None, name="vis",
    )
    assert encoder.capacity == capacity
    assert not hasattr(encoder, "scratch")
    assert not hasattr(encoder, "scratch_tensors")
    assert persistent_calls == [(24,)]

    state = SimpleNamespace(
        requests=SimpleNamespace(capacity=2, generation=torch.tensor([1, 0]), status=torch.tensor([1, 0])),
        generation=torch.tensor([1, 0]),
        count=torch.tensor([0, 0]),
        feature_slot=torch.tensor([0], dtype=torch.int32),
        arena=torch.zeros((2, 16, 1024), dtype=torch.bfloat16),
    )
    gen = step5_vision_state.PreparedVisionGeneration(encoder, state, None, None, None)
    assert not hasattr(gen, "errors")
    gen()
    assert encoder.blocks[0].self_attn.attention.seen_v_contig is True
    assert encoder.blocks[0].self_attn.attention.seen_cu is not None
    # capacity=64 fails overview length==2704 check -> errors bit 0 set (1), num_features masked to 0
    assert published == [((capacity // 16, 4096 // 4), 0, 1)]
