# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler-owned temporaries contracts for MiMo V2 vision/attention and Muse Spark."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import WeightedGroupSource
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard


class _RecordingProjection:
    def __init__(self, source, weight, output=None, *, bias=None, session=None, name=None):
        self.weight = weight
        self.bias = bias
        self.output = output
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        self.output = None
        return self

    def __call__(self, source):
        self.calls.append(source)
        out = F.linear(source.float(), self.weight.float(), None if self.bias is None else self.bias.float())
        return out.to(source.dtype)


class _RecordingAllReduce:
    def __init__(self, source, output, *, runtime=None, coordinator=None, session=None, name=None):
        self.runtime = runtime
        self.output = output
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        self.output = None
        return self

    def __call__(self, value):
        self.calls.append(value)
        return value.clone()


class _RecordingChunkedCollective:
    def __init__(self, source, output, *, runtime=None, coordinator=None, session=None, name=None):
        self.runtime = runtime
        self.output = output
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        self.output = None
        return self

    def __call__(self, value):
        self.calls.append(value)
        return value.clone()


class _RecordingRMSNorm:
    def __init__(self, source, weight, output, *, eps, session=None, name=None):
        self.weight = weight
        self.eps = eps
        self.output = output
        self.functional_calls = 0

    def functional(self):
        self.functional_calls += 1
        self.output = None
        return self

    def __call__(self, source):
        x = source.float()
        rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x * rms * self.weight.float()).to(source.dtype)


class _RecordingMLP:
    def __init__(self, source, weight, gate_up, intermediate, output, *, gate_up_bias=None, session=None, workspace=None, name=None):
        self.weight = weight
        self.functional_sessions = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        return self

    def __call__(self, source):
        return source * 0.25


class _RecordingVarlenAttention:
    def __init__(self, q, k, v, cu, out, *, window=None, sink=None, session=None, workspace=None, name=None):
        self.window = window
        self.sink = sink
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        return self

    def __call__(self, q, k, v, cu):
        self.calls.append((q, k, v, cu))
        repeat = q.shape[1] // v.shape[1]
        return v.repeat_interleave(repeat, dim=1).clone()


class _RecordingPagedAttention:
    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs
        self.unbound = None
        self.calls = []

    def functional(self, *, session, **kwargs):
        self.functional_session = session
        self.unbound = kwargs
        return self

    def __call__(self, q, **kwargs):
        self.calls.append((q, kwargs))
        v_dim = self.init_args[6].shape[2]
        return q[..., :v_dim].clone()


class _RecordingKVWriter:
    def __init__(self, key, value, key_cache, value_cache, slots, *, session, name):
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.functional_calls = 0
        self.calls = []

    def functional(self):
        self.functional_calls += 1
        return self

    def __call__(self, key, value, slots):
        self.calls.append((key, value, slots))


class _RecordingBF16Experts:
    def __init__(self, source, gate_up, down, ids, weights, output, valid_tokens, *, scratch=None):
        self.output_shape = tuple(output.shape)
        self.functional_sessions = []
        self.runs = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        return self

    def run(self, source, ids, weights, num_valid_tokens):
        self.runs.append((source, ids, weights, num_valid_tokens))
        return source[:, None, :].expand(self.output_shape).contiguous()


class _RecordingRoutedExperts:
    def __init__(self, source, experts, ids, weights, output, *, session=None, name=None, workspace=None):
        self.output_shape = tuple(output.shape)
        self.wrap_grouped = getattr(experts, "wrap_grouped", False)
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session=None):
        self.functional_sessions.append(session)
        return self

    def __call__(self, source, ids, weights):
        self.calls.append((source, ids, weights))
        out = source[:, None, :].expand(self.output_shape).contiguous()
        if self.wrap_grouped:
            return WeightedGroupSource(out, weights, ids, 4)
        return out


class _RecordingRouteFinalizer:
    def __init__(self, routes, gain, weights, ids, valid_tokens, output, *, eps, num_experts):
        self.functional_calls = 0
        self.runs = []

    def functional(self):
        self.functional_calls += 1
        return self

    def run(self, routes, weights, ids, num_valid_tokens):
        self.runs.append((routes, weights, ids, num_valid_tokens))
        return (routes.float() * weights[:, :, None]).sum(dim=1).to(routes.dtype)


class _RecordingShardedEmbedding:
    def __init__(self, weight, ids, local_output, output, *, runtime, coordinator, session, name, num_rows=None):
        self.weight = weight
        self.functional_calls = []
        self.calls = []

    def functional(self, *, session, dynamic_inputs=False):
        self.functional_calls.append((session, dynamic_inputs))
        return self

    def __call__(self, ids=None, *, token_ids=None, num_rows=None):
        tokens = token_ids if token_ids is not None else ids
        self.calls.append((tokens, num_rows))
        return self.weight[tokens.clamp(0, self.weight.shape[0] - 1)]


class _RecordingVocabHead:
    def __init__(self, source, weight, local_logits, logits, *, runtime, coordinator, session, name):
        self.weight = weight
        self.gather = SimpleNamespace(runtime=runtime)
        self.functional_sessions = []
        self.calls = []

    def functional(self, *, session):
        self.functional_sessions.append(session)
        return self

    def __call__(self, source):
        self.calls.append(source)
        return F.linear(source.float(), self.weight.float())


def test_mimo_v2_prepared_vision_is_functional_and_invocation_local(monkeypatch):
    """PreparedVision functionalizes all sub-ops in __init__ and keeps declaration scratch untouched."""
    from hyperflare_recipes.recipes.mimo_v2 import vision as mimo_vision

    monkeypatch.setattr(mimo_vision, "UnquantizedProjection", _RecordingProjection)
    monkeypatch.setattr(mimo_vision, "PreparedRMSNorm", _RecordingRMSNorm)
    monkeypatch.setattr(mimo_vision, "PreparedMLP", _RecordingMLP)
    monkeypatch.setattr(mimo_vision, "PreparedVarlenAttention", _RecordingVarlenAttention)
    monkeypatch.setattr(mimo_vision, "PreparedAllReduce", _RecordingAllReduce)

    shard = TensorParallelShard(0, 1)
    hidden = 64
    capacity = 8
    scratch = mimo_vision.VisionScratch.allocate(capacity, shard, "cpu", hidden=hidden)
    sentinel_session = object()
    layer_weights = []
    for _ in range(2):
        layer_weights.append(SimpleNamespace(
            norm1=torch.ones(1280, dtype=torch.bfloat16),
            qkv=torch.eye(3072, 1280, dtype=torch.bfloat16),
            qkv_bias=torch.zeros(3072, dtype=torch.bfloat16),
            output=torch.eye(1280, 2048, dtype=torch.bfloat16),
            output_bias=torch.full((1280,), 0.5, dtype=torch.bfloat16),
            norm2=torch.ones(1280, dtype=torch.bfloat16),
            mlp=object(),
            gate_up_bias=None,
            down_bias=torch.full((1280,), 0.25, dtype=torch.bfloat16),
            sink=None,
        ))
    weights = SimpleNamespace(
        config={"fullatt_block_indexes": [0], "visual_token_window_size": 4, "vit_window_attn_types": [0, 1]},
        patch=torch.eye(1280, 1536, dtype=torch.bfloat16),
        layers=layer_weights,
        norm=torch.ones(1280, dtype=torch.bfloat16),
        merge_up=torch.eye(5120, 5120, dtype=torch.bfloat16),
        merge_down=torch.eye(hidden, 5120, dtype=torch.bfloat16),
    )
    inputs = SimpleNamespace()
    encoder = mimo_vision.PreparedVision(
        weights, scratch, inputs, runtime=None, coordinator=None,
        session=sentinel_session, workspace=None, name="vision8",
    )
    for stale in ("scratch", "positions", "columns", "rows", "cu", "num_patches", "num_features"):
        assert not hasattr(encoder, stale), f"PreparedVision retained {stale}"
    assert encoder.capacity == capacity
    assert encoder.patch.functional_sessions == [sentinel_session]
    assert encoder.reduce.functional_sessions == [sentinel_session]
    assert encoder.merge_up.functional_sessions == [sentinel_session]
    assert encoder.merge_down.functional_sessions == [sentinel_session]
    assert encoder.merge_reduce.functional_sessions == [sentinel_session]
    assert encoder.norm.functional_calls == 1
    for norm1, qkv, attn, out_proj, _, norm2, mlp, _ in encoder.blocks:
        assert norm1.functional_calls == 1 and norm2.functional_calls == 1
        assert qkv.functional_sessions == [sentinel_session]
        assert attn.functional_sessions == [sentinel_session]
        assert out_proj.functional_sessions == [sentinel_session]
        assert mlp.functional_sessions == [sentinel_session]

    patches_a = torch.randn((capacity, 1536), dtype=torch.bfloat16)
    patches_b = torch.randn((capacity, 1536), dtype=torch.bfloat16)
    positions = torch.arange(capacity, dtype=torch.int64)[:, None].repeat(1, 2)
    columns = torch.tensor([1, 0], dtype=torch.int32)
    rows = torch.tensor([1, 0], dtype=torch.int32)
    cu = torch.tensor([0, capacity], dtype=torch.int32)

    out_a = encoder(patches_a, positions, columns, rows, cu)
    out_b = encoder(patches_b, positions, columns, rows, cu)
    assert out_a.shape == (capacity // 4, hidden) and out_a.dtype == torch.bfloat16
    assert out_b.shape == (capacity // 4, hidden) and not torch.equal(out_a, out_b)
    assert not scratch.patches.any() and not scratch.residual.any() and not scratch.output.any()


def test_mimo_v2_decoder_release_outputs_forwards_bound_session():
    """PreparedDecoder.release_outputs() passes the construction session into functional()."""
    from hyperflare_recipes.recipes.mimo_v2.decoder import PreparedDecoder

    seen = []
    sentinel = object()
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder._session = sentinel
    decoder.functional = lambda *, session: seen.append(session) or decoder
    decoder.release_outputs()
    assert seen == [sentinel]


def _muse_config(window=-1):
    geom = SimpleNamespace(
        heads=4, kv_heads=2,
        window=window, key_dim=16, value_dim=16, rotary_dim=16 if window > 0 else 0, theta=10000.0,
        local=lambda shard: (4 // shard.world_size, 2 // shard.world_size),
    )
    return SimpleNamespace(
        layers=2, hidden=32, vocabulary=64,
        text={
            "hidden_size": 32, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-5,
            "qk_scale_factor": 1.0, "output_multiplier": 0.5, "final_logit_softcapping": 20.0,
            "routed_scaling_factor": 1.0, "num_local_experts": 4, "num_experts_per_tok": 2,
            "moe_hidden_size": 16, "moe_intermediate_size": 32,
        },
        attention=lambda layer: geom,
        vocabulary_partition=lambda shard: (0, 64, 64 // shard.world_size),
        draft=SimpleNamespace(target_layers=(0, 1)),
    )


@pytest.mark.parametrize("window,mode", [(-1, "prefill"), (-1, "decode"), (128, "prefill"), (128, "decode"), (128, "verify")])
def test_muse_spark_prepared_attention_is_functional_across_modes(monkeypatch, window, mode):
    """Muse Spark PreparedAttention unbinds per-call metadata and sliding-window staging across all modes."""
    from hyperflare_recipes.recipes.muse_spark import attention as muse_attn

    monkeypatch.setattr(muse_attn, "UnquantizedProjection", _RecordingProjection)
    monkeypatch.setattr(muse_attn, "PreparedAllReduce", _RecordingAllReduce)
    monkeypatch.setattr(muse_attn, "PreparedPagedAttention", _RecordingPagedAttention)
    monkeypatch.setattr(muse_attn, "PreparedPagedKVWriter", _RecordingKVWriter)

    shard = TensorParallelShard(0, 1)
    cfg = _muse_config(window=window)
    rows = 1 if mode == "prefill" else 2
    width = 4 if mode != "decode" else 1
    tokens = rows * width
    scratch = muse_attn.AttentionScratch.allocate(cfg, shard, tokens, "cpu", requests=rows)
    m_init = Metadata.allocate(tokens, rows, 4, "cpu", max_query_tokens=width)
    pool = SimpleNamespace(
        cache=lambda layer, kind: torch.zeros((4, 128, 2, 16), dtype=torch.float8_e4m3fn),
        window_pages=lambda layer, kind: torch.zeros((10, 128, 2, 16), dtype=torch.float8_e4m3fn),
        window_page_stride=lambda layer: 3,
        memory_capacity=torch.tensor((4, 8), dtype=torch.int64),
    )
    qkv_rows = (4 + 2 + 2 + 4) * 16
    weights = SimpleNamespace(
        qkv=torch.randn((qkv_rows, 32), dtype=torch.bfloat16) * 0.1,
        output=torch.randn((32, 4 * 16), dtype=torch.bfloat16) * 0.1,
    )
    sentinel = object()
    attn = muse_attn.PreparedAttention(
        0, weights, cfg, shard, torch.zeros((tokens, 32), dtype=torch.bfloat16), scratch, m_init, pool,
        mode=mode, runtime=None, coordinator=None, session=sentinel, name="attn", workspace=None,
    )
    for stale in ("scratch", "metadata", "slots", "lengths", "pages", "retained_key", "retained_value", "staged_key", "staged_value"):
        assert not hasattr(attn, stale), f"PreparedAttention retained {stale}"
    assert attn.scratch_tensors() == ()
    assert attn.attention.functional_session is sentinel
    expected_unbound = {"cache_seqlens": None, "page_table": None, "cu_seqlens_q": None}
    if window > 0 and mode in ("prefill", "verify"):
        expected_unbound.update(k_cache=None, v_cache=None)
    assert attn.attention.unbound == expected_unbound

    m_run = Metadata.allocate(tokens, rows, 4, "cpu", max_query_tokens=width)
    m_run.starts.copy_(torch.arange(rows) * 4)
    m_run.lengths.copy_(torch.full((rows,), width, dtype=torch.int32))
    m_run.state_rows.copy_(torch.arange(1, rows + 1))
    m_run.requests.copy_(torch.repeat_interleave(torch.arange(rows), width))
    m_run.positions.copy_(torch.arange(tokens))
    m_run.query_start_loc.copy_(torch.arange(rows + 1, dtype=torch.int32) * width)
    m_run.page_table.copy_(torch.arange(rows * 4, dtype=torch.int32).view(rows, 4))
    if rows > 1:
        m_run.token_page_table.copy_(torch.arange(tokens * 4, dtype=torch.int32).view(tokens, 4))

    out, record = attn(torch.randn((tokens, 32), dtype=torch.bfloat16), m_run)
    assert out.shape == (tokens, 32)
    assert not scratch.projected.any() and not scratch.window_key.any() and not scratch.output.any()
    _, call_kwargs = attn.attention.calls[-1]
    if window > 0 and mode == "decode":
        assert attn.writer is not None
        assert attn.writer.key_cache is attn.key_cache
        assert attn.writer.value_cache is attn.value_cache
        _, _, write_slots = attn.writer.calls[-1]
        expected_slots = m_run.state_rows[m_run.requests] * window + m_run.positions.remainder(window)
        assert torch.equal(write_slots, expected_slots)
    if window > 0 and mode in ("prefill", "verify"):
        assert call_kwargs["k_cache"] is not None and call_kwargs["v_cache"] is not None
        assert call_kwargs["k_cache"].data_ptr() != scratch.window_key.data_ptr()
    if window > 0 and mode == "verify":
        assert record is not None and len(record) == 2
        counts = torch.tensor([2, 1], dtype=torch.int64)
        attn.commit(counts, record, m_run)
        assert len(attn.commit_writer.calls) == 1
        _, _, commit_slots = attn.commit_writer.calls[-1]
        assert (commit_slots >= 0).tolist() == [True, True, False, False, True, False, False, False]
    else:
        assert record is None


@pytest.mark.parametrize("expert_kind", ["bf16", "quantized", "grouped_quantized"])
def test_muse_spark_feedforward_is_functional_for_bf16_and_routed_experts(monkeypatch, expert_kind):
    """PreparedFeedForward runs with invocation-local routes and masks invalid rows per call."""
    from hyperflare_recipes.recipes.muse_spark import decoder as muse_dec
    from hyperflare_recipes.recipes.muse_spark.weights import BF16Experts

    monkeypatch.setattr(muse_dec, "UnquantizedProjection", _RecordingProjection)
    monkeypatch.setattr(muse_dec, "PreparedChunkedAllGather", _RecordingChunkedCollective)
    monkeypatch.setattr(muse_dec, "PreparedChunkedAllReduce", _RecordingChunkedCollective)
    monkeypatch.setattr(muse_dec, "PreparedBF16Experts", _RecordingBF16Experts)
    monkeypatch.setattr(muse_dec, "PreparedRoutedExperts", _RecordingRoutedExperts)
    monkeypatch.setattr(muse_dec, "PreparedRouteFinalizer", _RecordingRouteFinalizer)
    monkeypatch.setattr(muse_dec, "norm", lambda kind, weight=None, **kw: (lambda x: x))

    shard = TensorParallelShard(0, 1)
    cfg = _muse_config()
    scratch = muse_dec.Scratch.allocate(cfg, shard, 4, 2, "cpu")
    m_init = Metadata.allocate(4, 2, 4, "cpu")
    if expert_kind == "bf16":
        experts = BF16Experts(gate_up=torch.zeros((4, 64, 16)), down=torch.zeros((4, 16, 32)))
    else:
        experts = SimpleNamespace(wrap_grouped=(expert_kind == "grouped_quantized"))
    weights = SimpleNamespace(
        router=torch.randn((4, 32), dtype=torch.float32) * 0.1,
        correction=torch.zeros(4, dtype=torch.float32),
        pre_expert=torch.randn((16, 32), dtype=torch.bfloat16) * 0.1,
        pre_expert_norm=torch.ones(16, dtype=torch.bfloat16),
        experts=experts,
        post_expert_norm=torch.ones(16, dtype=torch.bfloat16),
        post_expert=torch.randn((32, 16), dtype=torch.bfloat16) * 0.1,
    )
    sentinel = object()
    ffn = muse_dec.PreparedFeedForward(
        weights, cfg, scratch, m_init, runtime=None, preexpert_runtime=None,
        embedding_runtime=None, coordinator=None, session=sentinel, name="ffn", workspace=None,
    )
    assert not hasattr(ffn, "scratch") and not hasattr(ffn, "metadata")
    assert ffn.routed.functional_sessions == [sentinel]
    assert ffn.finalize.functional_calls == 1

    m_run = Metadata.allocate(4, 2, 4, "cpu")
    m_run.live_counts[0] = 2
    out = ffn(torch.randn((4, 32), dtype=torch.bfloat16), m_run)
    assert out.shape == (4, 32)
    assert not scratch.routes.any() and not scratch.experts.any() and not scratch.output.any()
    if expert_kind == "bf16":
        _, ids, route_weights, valid_tokens = ffn.routed.runs[-1]
        assert valid_tokens.item() == 2
    else:
        _, ids, route_weights = ffn.routed.calls[-1]
    assert (ids[:2] >= 0).all() and (ids[2:] == -1).all()
    assert (route_weights[2:] == 0).all()


def test_muse_spark_decoder_scoring_release_and_commit_contract(monkeypatch):
    """PreparedDecoder returns (sampled, logits, auxiliary, verification), wraps functional scoring, and releases examples."""
    from hyperflare_recipes.recipes.muse_spark import decoder as muse_dec

    monkeypatch.setattr(muse_dec, "PreparedShardedEmbedding", _RecordingShardedEmbedding)
    monkeypatch.setattr(muse_dec, "PreparedVocabularyProjection", _RecordingVocabHead)
    monkeypatch.setattr(muse_dec, "norm", lambda kind, weight=None, **kw: (lambda x: x))

    class FakeAttn:
        def __init__(self, *args, **kwargs):
            self.commits = []

        def __call__(self, hidden, metadata):
            return hidden * 0.5, (hidden, hidden)

        def commit(self, counts, record, metadata):
            self.commits.append((counts, record, metadata))

    class FakeFFN:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, hidden, metadata):
            return hidden * 0.25

    class FakeLayer:
        def __init__(self, config, weights, attention, mlp):
            self.self_attn, self.mlp = attention, mlp
            self.input_layernorm = lambda x: x
            self.post_attention_layernorm = lambda x: x
            self.post_attention_residual_gate = lambda r, h: r + h
            self.pre_feedforward_layernorm = lambda x: x
            self.post_feedforward_layernorm = lambda x: x
            self.post_feedforward_residual_gate = lambda r, h: r + h

    monkeypatch.setattr(muse_dec, "PreparedAttention", FakeAttn)
    monkeypatch.setattr(muse_dec, "PreparedFeedForward", FakeFFN)
    monkeypatch.setattr(muse_dec, "decoder_layer", FakeLayer)

    shard = TensorParallelShard(0, 1)
    cfg = _muse_config()
    scratch = muse_dec.Scratch.allocate(cfg, shard, 4, 2, "cpu")
    m_init = Metadata.allocate(4, 2, 4, "cpu")
    weights = SimpleNamespace(
        config=cfg, shard=shard,
        embedding=torch.randn((64, 32), dtype=torch.bfloat16) * 0.1,
        layers=[SimpleNamespace(), SimpleNamespace()],
        norm=torch.ones(32, dtype=torch.bfloat16),
        head=torch.randn((64, 32), dtype=torch.bfloat16) * 0.1,
        draft=object(),
    )
    scored_outputs = []

    class _FunctionalScoringStub:
        def __init__(self, parts):
            self.parts = parts

        def __call__(self, source):
            for start, count, proj, red in self.parts:
                red(proj(source[start:start + count]))

    class FakeScoringWrapper:
        def prepare(self, source, weight, *, vocabulary, session, coordinator, name):
            assert vocabulary == 64
            def proj(s):
                return F.linear(s.float(), weight.float())

            def red(logits):
                scored_outputs.append(logits)
            return _FunctionalScoringStub(((0, source.shape[0], proj, red),))

    pool = SimpleNamespace(last_hidden=torch.zeros((4, 32), dtype=torch.bfloat16))
    decoder = muse_dec.PreparedDecoder(
        weights, scratch, m_init, pool, mode="verify",
        runtime=None, embedding_runtime=None, preexpert_runtime=None,
        vocabulary_runtime=None, coordinator=None, session=None,
        name="verify", workspace=None, scoring=FakeScoringWrapper(),
    )
    assert decoder.scratch is scratch and decoder.auxiliary is not None
    decoder.release_outputs()
    assert decoder.scratch is None and decoder.metadata is None and decoder.auxiliary is None
    assert decoder.scratch_tensors() == ()

    m_run = Metadata.allocate(4, 2, 4, "cpu")
    m_run.token_ids.copy_(torch.tensor([1, 2, 3, 4]))
    m_run.live_counts[0] = 4
    m_run.sample_indices.copy_(torch.tensor([1, 3]))
    sampled, logits, auxiliary, verification = decoder(m_run)
    assert sampled.shape == (2, 32)
    assert logits.shape == (2, 64)
    assert auxiliary.shape == (4, 64)
    assert len(verification) == 2
    assert len(scored_outputs) == 1 and scored_outputs[0].shape == (4, 64)
    raw_head = F.linear(sampled.float(), weights.head.float())
    expected_logits = torch.tanh(raw_head * 0.5 / 20.0) * 20.0
    torch.testing.assert_close(logits, expected_logits, rtol=1e-6, atol=1e-6)
    decoder.commit(torch.tensor([2, 2]), verification, m_run)
    assert all(len(layer.self_attn.commits) == 1 for layer in decoder.layers)


def test_muse_spark_dflash_uses_functional_components():
    """Muse Spark DFlash2 binds non-pooled dflash2 classes and persistent speculative cursors."""
    from hyperflare_recipes.components import dflash2
    from hyperflare_recipes.recipes.muse_spark import dflash as muse_dflash

    assert muse_dflash.DraftScratch is dflash2.DraftScratch
    assert muse_dflash.PreparedContext is dflash2.PreparedContext
    assert issubclass(muse_dflash.PreparedDraft, dflash2.PreparedDraft)

    shard = TensorParallelShard(0, 1)
    draft_cfg = SimpleNamespace(
        block_size=8,
        text={"hidden_size": 32, "vocab_size": 64, "dflash_config": {"output_multiplier": 1.0, "final_logit_softcapping": 20.0}},
        attention=SimpleNamespace(window=16),
    )
    weights = SimpleNamespace(config=SimpleNamespace(draft=draft_cfg), shard=shard)
    pool = SimpleNamespace(backing=torch.zeros((16,), dtype=torch.uint8))
    requests = SimpleNamespace(capacity=4, generation=torch.zeros((4,), dtype=torch.int64))
    spec = muse_dflash.SpeculativePreparation(
        weights, pool, requests, None, None, completion=None, frame=None, sequence=None,
        session=None, workspace=None, runtime=None, vocabulary_runtime=None,
        context_runtime=None, embedding_runtime=None, preexpert_runtime=None, coordinator=None,
    )
    assert spec.examples == {}
    assert isinstance(spec.draft_scratch, dflash2.DraftScratch)
    assert spec.draft_scratch.scratch_tensors() == ()
    assert spec.generation.shape == (4,) and spec.offset.shape == (4,)


def test_mimo_v2_vision_preserves_bf16_residual_plus_biased_sum_associativity(monkeypatch):
    """PreparedVision computes residual + (reduced + bias) matching pre-migration BF16 rounding."""
    from hyperflare_recipes.recipes.mimo_v2 import vision as mimo_vision

    class _ConstProj:
        def __init__(self, source, weight, output=None, *, bias=None, session=None, name=None):
            self.name = name
            self.out_shape = tuple(output.shape)

        def functional(self, *, session=None):
            return self

        def __call__(self, source):
            if self.name.endswith(".patch"):
                return torch.full(self.out_shape, 256.0, dtype=torch.bfloat16)
            if self.name.endswith(".output"):
                return torch.full(self.out_shape, -256.0, dtype=torch.bfloat16)
            if self.name.endswith(".qkv"):
                return torch.zeros(self.out_shape, dtype=torch.bfloat16)
            return source[..., :self.out_shape[-1]].to(torch.bfloat16)

    class _ZeroMLP:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, source):
            return torch.zeros_like(source)

    class _IdentityNorm:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, source):
            return source

    monkeypatch.setattr(mimo_vision, "UnquantizedProjection", _ConstProj)
    monkeypatch.setattr(mimo_vision, "PreparedRMSNorm", _IdentityNorm)
    monkeypatch.setattr(mimo_vision, "PreparedMLP", _ZeroMLP)
    monkeypatch.setattr(mimo_vision, "PreparedVarlenAttention", _RecordingVarlenAttention)
    monkeypatch.setattr(mimo_vision, "PreparedAllReduce", _RecordingAllReduce)

    shard = TensorParallelShard(0, 1)
    capacity, hidden = 4, 32
    scratch = mimo_vision.VisionScratch.allocate(capacity, shard, "cpu", hidden=hidden)
    layer = SimpleNamespace(
        norm1=torch.ones(1280, dtype=torch.bfloat16),
        qkv=torch.zeros((3072, 1280), dtype=torch.bfloat16),
        qkv_bias=None,
        output=torch.zeros((1280, 2048), dtype=torch.bfloat16),
        output_bias=torch.full((1280,), 0.25, dtype=torch.bfloat16),
        norm2=torch.ones(1280, dtype=torch.bfloat16),
        mlp=object(),
        gate_up_bias=None,
        down_bias=torch.zeros(1280, dtype=torch.bfloat16),
        sink=None,
    )
    weights = SimpleNamespace(
        config={"fullatt_block_indexes": [0], "visual_token_window_size": 4, "vit_window_attn_types": [0]},
        patch=torch.zeros((1280, 1536), dtype=torch.bfloat16),
        layers=[layer],
        norm=torch.ones(1280, dtype=torch.bfloat16),
        merge_up=torch.zeros((5120, 5120), dtype=torch.bfloat16),
        merge_down=torch.zeros((hidden, 5120), dtype=torch.bfloat16),
    )
    encoder = mimo_vision.PreparedVision(
        weights, scratch, SimpleNamespace(), runtime=None, coordinator=None,
        session=None, workspace=None, name="vision4",
    )
    # In BF16: 256 + (-256 + 0.25) == 256 + (-256) == 0, whereas (256 + -256) + 0.25 == 0.25.
    out = encoder(
        torch.zeros((capacity, 1536), dtype=torch.bfloat16),
        torch.zeros((capacity, 2), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.tensor([0, capacity], dtype=torch.int32),
    )
    assert torch.all(out == 0)


def test_mimo_v2_dflash_attention_unbinds_staging_and_lengths(monkeypatch):
    """MiMo V2 DraftAttention unbinds k_cache, v_cache, cache_seqlens, and cu_seqlens_q."""
    from hyperflare_recipes.recipes.mimo_v2 import dflash as mimo_dflash

    monkeypatch.setattr(mimo_dflash, "UnquantizedProjection", _RecordingProjection)
    monkeypatch.setattr(mimo_dflash, "PreparedAllReduce", _RecordingAllReduce)
    monkeypatch.setattr(mimo_dflash, "PreparedPagedAttention", _RecordingPagedAttention)
    monkeypatch.setattr(mimo_dflash, "canonical_norm", lambda cls, w, eps: (lambda x: x))

    draft_cfg = SimpleNamespace(
        attention=SimpleNamespace(window=128, rotary_dim=16, theta=10000.0),
        text={"dflash_config": {"attention_value_scale": 1.0}, "hidden_size": 32, "rms_norm_eps": 1e-6},
        block_size=4,
    )
    rows, tokens = 2, 8
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 32), dtype=torch.bfloat16),
        qkv=torch.zeros((tokens, (2 + 1 + 1) * 16), dtype=torch.bfloat16),
        query=torch.zeros((tokens, 2, 16), dtype=torch.bfloat16),
        key=torch.zeros((tokens, 1, 16), dtype=torch.bfloat16),
        value=torch.zeros((tokens, 1, 16), dtype=torch.bfloat16),
        partial=torch.zeros((tokens, 32), dtype=torch.bfloat16),
        window_key=torch.zeros((16, 128, 1, 16), dtype=torch.float8_e4m3fn),
        window_value=torch.zeros((16, 128, 1, 16), dtype=torch.float8_e4m3fn),
    )
    weights = SimpleNamespace(
        qkv=torch.randn((64, 32), dtype=torch.bfloat16) * 0.1,
        output=torch.randn((32, 32), dtype=torch.bfloat16) * 0.1,
        query_norm=torch.ones(16, dtype=torch.bfloat16),
        key_norm=torch.ones(16, dtype=torch.bfloat16),
        sink=None,
    )
    pool = SimpleNamespace(reserved_region=lambda name: torch.zeros((4, 128, 1, 16), dtype=torch.float8_e4m3fn))
    m_init = Metadata.allocate(tokens, rows, 4, "cpu", max_query_tokens=4)
    attn = mimo_dflash.DraftAttention(
        0, weights, draft_cfg, scratch, m_init, pool,
        runtime=None, coordinator=None, session=None, name="draft0", workspace=None,
    ).functional(session=None)
    assert not hasattr(attn, "staged_key") and not hasattr(attn, "staged_value") and not hasattr(attn, "lengths")
    assert attn.attention.unbound == {"k_cache": None, "v_cache": None, "cache_seqlens": None, "cu_seqlens_q": None}

    m_run = Metadata.allocate(tokens, rows, 4, "cpu", max_query_tokens=4)
    m_run.starts.copy_(torch.tensor([10, 20]))
    m_run.lengths.copy_(torch.tensor([4, 4], dtype=torch.int32))
    m_run.state_rows.copy_(torch.tensor([1, 2]))
    m_run.requests.copy_(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]))
    m_run.positions.copy_(torch.arange(tokens))
    m_run.query_start_loc.copy_(torch.tensor([0, 4, 8], dtype=torch.int32))
    out, rec = attn(torch.randn((tokens, 32), dtype=torch.bfloat16), m_run)
    assert out.shape == (tokens, 32) and rec is None
    _, call_kwargs = attn.attention.calls[-1]
    assert call_kwargs["k_cache"].shape[0] == rows * 2
    assert call_kwargs["k_cache"].data_ptr() != scratch.window_key.data_ptr()
    assert torch.equal(call_kwargs["cache_seqlens"], torch.tensor([14, 24], dtype=torch.int32))
    assert not scratch.window_key.any() and not scratch.window_value.any()


def test_small_prefill_slices_sliding_window_staging_to_query_capacity(monkeypatch):
    """Both Muse Spark and MiMo V2 small prefill graphs slice staging pages to ceil((window + tokens) / 128)."""
    from hyperflare_recipes.recipes.muse_spark import attention as muse_attn

    monkeypatch.setattr(muse_attn, "UnquantizedProjection", _RecordingProjection)
    monkeypatch.setattr(muse_attn, "PreparedAllReduce", _RecordingAllReduce)
    monkeypatch.setattr(muse_attn, "PreparedPagedAttention", _RecordingPagedAttention)
    monkeypatch.setattr(muse_attn, "PreparedPagedKVWriter", _RecordingKVWriter)

    shard = TensorParallelShard(0, 1)
    cfg = _muse_config(window=128)
    # Allocate catalog-max prefill scratch (1024 tokens -> 9 pages) and slice rows for a 64-token prefill (2 pages).
    max_scratch = muse_attn.AttentionScratch.allocate(cfg, shard, 1024, "cpu", requests=1)
    assert max_scratch.window_key.shape[0] == 9
    small_scratch = max_scratch.rows(64)
    m_init = Metadata.allocate(64, 1, 8, "cpu", max_query_tokens=64)
    pool = SimpleNamespace(
        cache=lambda layer, kind: torch.zeros((4, 128, 2, 16), dtype=torch.float8_e4m3fn),
        memory_capacity=torch.tensor((4, 8), dtype=torch.int64),
    )
    weights = SimpleNamespace(
        qkv=torch.randn((192, 32), dtype=torch.bfloat16) * 0.1,
        output=torch.randn((32, 64), dtype=torch.bfloat16) * 0.1,
    )
    attn = muse_attn.PreparedAttention(
        0, weights, cfg, shard, torch.zeros((64, 32), dtype=torch.bfloat16), small_scratch, m_init, pool,
        mode="prefill", runtime=None, coordinator=None, session=None, name="prefill64", workspace=None,
    )
    assert attn.staged_key_shape[0] == 2
    assert attn.staged_value_shape[0] == 2


def test_muse_spark_unscored_prefill_gathers_before_final_norm(monkeypatch):
    """Unscored prefill normalizes only the gathered sample rows rather than every prefill token."""
    from hyperflare_recipes.recipes.muse_spark import decoder as muse_dec

    norm_row_counts = []

    def tracking_norm(kind, weight=None, **kw):
        def _apply(x):
            if weight is not None:
                norm_row_counts.append(x.shape[0])
            return x
        return _apply

    monkeypatch.setattr(muse_dec, "PreparedShardedEmbedding", _RecordingShardedEmbedding)
    monkeypatch.setattr(muse_dec, "PreparedVocabularyProjection", _RecordingVocabHead)
    monkeypatch.setattr(muse_dec, "norm", tracking_norm)
    monkeypatch.setattr(muse_dec, "PreparedAttention", lambda *a, **k: (lambda h, m: (h, None)))
    monkeypatch.setattr(muse_dec, "PreparedFeedForward", lambda *a, **k: (lambda h, m: h))

    class FakeLayer:
        def __init__(self, config, weights, attention, mlp):
            self.self_attn, self.mlp = attention, mlp
            self.input_layernorm = self.post_attention_layernorm = lambda x: x
            self.pre_feedforward_layernorm = self.post_feedforward_layernorm = lambda x: x
            self.post_attention_residual_gate = self.post_feedforward_residual_gate = lambda r, h: r

    monkeypatch.setattr(muse_dec, "decoder_layer", FakeLayer)

    shard = TensorParallelShard(0, 1)
    cfg = _muse_config()
    scratch = muse_dec.Scratch.allocate(cfg, shard, 8, 1, "cpu")
    m_init = Metadata.allocate(8, 1, 4, "cpu")
    weights = SimpleNamespace(
        config=cfg, shard=shard,
        embedding=torch.zeros((64, 32), dtype=torch.bfloat16),
        layers=[SimpleNamespace()],
        norm=torch.ones(32, dtype=torch.bfloat16),
        head=torch.zeros((64, 32), dtype=torch.bfloat16),
        draft=None,
    )
    decoder = muse_dec.PreparedDecoder(
        weights, scratch, m_init, SimpleNamespace(), mode="prefill",
        runtime=None, embedding_runtime=None, preexpert_runtime=None,
        vocabulary_runtime=None, coordinator=None, session=None,
        name="prefill8", workspace=None, scoring=None,
    )
    decoder.release_outputs()
    m_run = Metadata.allocate(8, 1, 4, "cpu")
    m_run.sample_indices.copy_(torch.tensor([7]))
    decoder(m_run)
    assert norm_row_counts == [1]


def test_mimo_v2_draft_scratch_uses_ephemeral_declaration_storage(monkeypatch):
    """DraftScratch.allocate uses ephemeral torch.zeros rather than core persistent storage."""
    from hyperflare_recipes.recipes.mimo_v2 import dflash as mimo_dflash

    def _forbid_persistent(*args, **kwargs):
        raise AssertionError("DraftScratch.allocate must not allocate from persistent storage")

    monkeypatch.setattr(mimo_dflash, "persistent_zeros", _forbid_persistent)
    draft_cfg = SimpleNamespace(
        attention=SimpleNamespace(window=128, key_dim=16, value_dim=16, local=lambda s: (2, 1)),
        text={"hidden_size": 32, "intermediate_size": 64, "vocab_size": 128},
        block_size=4,
    )
    scratch = mimo_dflash.DraftScratch.allocate(draft_cfg, TensorParallelShard(0, 1), 8, "cpu")
    assert scratch.logits.shape == (8, 128)
    assert scratch.window_key.shape == (4, 128, 1, 16)


def test_muse_spark_attention_and_dflash_cuda_test_configs_match_functional_contracts():
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash2 import DraftScratch, _draft_templates
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_spark.attention import AttentionScratch
    from tests.recipes.test_muse_spark_attention import configuration

    shard = TensorParallelShard(0, 1)
    for window in (-1, 2048):
        scratch = AttentionScratch.allocate(configuration(window), shard, 32, "cpu", requests=4)
        assert scratch.partial.shape == (32, 128)
        assert scratch.output.shape == (32, 128)

    class Geometry:
        window, theta, rotary_dim, key_dim, value_dim = 16, 500000.0, 64, 64, 64

        def local(self, shard):
            return 4, 2

    text = dict(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=128,
        rms_norm_eps=1e-6,
        dflash_config=dict(
            selector_top_k=16,
            conv_kernel_size=2,
            conv_group_size=16,
            output_multiplier=0.17677669529663687,
            final_logit_softcapping=20.0,
        ),
    )
    draft_config = SimpleNamespace(text=text, attention=Geometry(), block_size=8, layers=5)
    draft_scratch = DraftScratch.allocate(draft_config, shard, 32, "cpu")
    templates = _draft_templates(draft_config, shard, draft_scratch.rows(32, 32), "cpu")
    assert templates.convolution["coefficients"].shape == (32, 64)


def test_muse_spark_attention_scratch_rejects_mismatched_layer_geometry():
    from types import SimpleNamespace
    import pytest
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_spark.attention import AttentionScratch

    g0 = SimpleNamespace(heads=16, kv_heads=2, key_dim=64, value_dim=64, window=-1, local=lambda s: (16, 2))
    g1 = SimpleNamespace(heads=8, kv_heads=2, key_dim=64, value_dim=64, window=2048, local=lambda s: (8, 2))
    cfg = SimpleNamespace(layers=2, attention=lambda i: g0 if i == 0 else g1, text={"hidden_size": 128})
    with pytest.raises(ValueError, match="matching global and sliding head geometry"):
        AttentionScratch.allocate(cfg, TensorParallelShard(0, 1), 16, "cpu")


def test_paged_kv_writer_omits_dummy_scale_for_fp8_caller_owned_placeholders(monkeypatch):
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.components import paged_attention

    calls = []
    planned_caps = []

    class _FakePlan:
        def request(self, *, name, prepare_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call)

    def _plan(caps):
        planned_caps.append(caps)
        return _FakePlan()

    monkeypatch.setattr(paged_attention.paged_kv_write, "plan", _plan)
    monkeypatch.setattr(paged_attention, "declare", lambda session, reqs: None)
    monkeypatch.setattr(paged_attention.paged_kv_write, "run", lambda plan, **kw: calls.append(kw))

    key = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    value = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    slots = torch.zeros((4,), dtype=torch.int64)
    fp8_cache = torch.zeros((2, 16, 2, 64), dtype=torch.float8_e4m3fn)
    bf16_cache = torch.zeros((2, 16, 2, 64), dtype=torch.bfloat16)

    fp8_writer = paged_attention.PreparedPagedKVWriter(
        key, value, fp8_cache, fp8_cache, slots, session=None, name="fp8", caller_owned_placeholders=True
    )
    assert planned_caps[-1].caller_owned_placeholders is True
    assert fp8_writer.caller_owned_placeholders is True
    assert "dummy_scale" not in fp8_writer.arguments
    assert fp8_writer.arguments["k_scale"] is not None and fp8_writer.arguments["v_scale"] is not None
    fp8_fn = fp8_writer.functional()
    assert fp8_fn.caller_owned_placeholders is True
    assert fp8_fn._needs_dummy_scale is False
    fp8_fn(key, value, slots)
    assert calls[-1]["dummy_scale"] is None

    bf16_writer = paged_attention.PreparedPagedKVWriter(
        key, value, bf16_cache, bf16_cache, slots, session=None, name="bf16", caller_owned_placeholders=True
    )
    assert planned_caps[-1].caller_owned_placeholders is True
    assert bf16_writer.caller_owned_placeholders is True
    assert "dummy_scale" in bf16_writer.arguments
    bf16_fn = bf16_writer.functional()
    assert bf16_fn.caller_owned_placeholders is True
    assert bf16_fn._needs_dummy_scale is True
    bf16_fn(key, value, slots)
    assert calls[-1]["dummy_scale"] is not None
