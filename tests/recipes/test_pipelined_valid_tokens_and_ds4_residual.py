# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for pipelined/row-sharded prefill num_valid_tokens wiring and DeepSeek V4 residual fusion."""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.moe import slice_valid_tokens, strided_slice_valid_tokens
from hyperflare_recipes.recipes.deepseek4.decoder import PreparedLayer as DeepSeek4PreparedLayer
from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer
from hyperflare_recipes.recipes.glm53.moe import PreparedGlmMoe
from hyperflare_recipes.recipes.kimi3.decoder import PreparedLatentMoE
from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder as Qwen38PreparedDecoder
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe


@pytest.mark.parametrize("use_tensor_offset", [False, True])
def test_slice_valid_tokens_exact_across_boundaries(use_tensor_offset: bool):
    offset_int = 512
    length = 256
    offset = torch.tensor([offset_int], dtype=torch.int64) if use_tensor_offset else offset_int
    for live in (-5, 0, 1, 511, 512, 513, 640, 767, 768, 769, 4096):
        t = torch.tensor([live], dtype=torch.int32)
        got = slice_valid_tokens(t, offset, length)
        assert got.dtype == torch.int32
        assert got.shape == (1,)
        expected = max(0, min(length, live - offset_int))
        assert int(got.item()) == expected


def test_slice_valid_tokens_validation():
    t = torch.tensor([10], dtype=torch.int32)
    with pytest.raises(ValueError, match="positive int"):
        slice_valid_tokens(t, 0, 0)
    with pytest.raises(ValueError, match="positive int"):
        slice_valid_tokens(t, 0, True)
    with pytest.raises(ValueError, match="nonnegative int"):
        slice_valid_tokens(t, -1, 16)
    with pytest.raises(ValueError, match="nonnegative int"):
        slice_valid_tokens(t, False, 16)


@pytest.mark.parametrize("world_size,num_slices,slice_tokens", [
    (2, 2, 16),
    (4, 2, 16),
    (4, 4, 8),
    (8, 2, 8),
    (8, 4, 4),
])
def test_strided_slice_valid_tokens_matches_bruteforce_contiguous_prefix(
    world_size: int, num_slices: int, slice_tokens: int
):
    block_tokens = num_slices * slice_tokens
    total_tokens = world_size * block_tokens
    max_tokens = world_size * slice_tokens

    # Test every single live count in [0, total_tokens] plus out-of-range bounds.
    counts = [-3, *range(0, total_tokens + 1), total_tokens + 17]
    for live in counts:
        global_live = torch.arange(total_tokens) < max(0, live)
        # Partition into [world_size, num_slices, slice_tokens]
        partitioned = global_live.view(world_size, num_slices, slice_tokens)
        live_tensor = torch.tensor([live], dtype=torch.int32)
        total_slice_live = 0
        for s_idx in range(num_slices):
            # All-gather concatenates sub-slice s_idx across ranks 0..world_size-1.
            gathered_mask = partitioned[:, s_idx, :].reshape(max_tokens)
            expected_count = int(gathered_mask.sum().item())
            # Prove the gathered live rows ALWAYS form a single contiguous prefix!
            expected_prefix = torch.arange(max_tokens) < expected_count
            assert torch.equal(gathered_mask, expected_prefix)

            got = strided_slice_valid_tokens(
                live_tensor,
                block_tokens=block_tokens,
                slice_index=s_idx,
                slice_tokens=slice_tokens,
                max_tokens=max_tokens,
            )
            assert got.dtype == torch.int32
            assert got.shape == (1,)
            assert int(got.item()) == expected_count
            total_slice_live += expected_count
        assert total_slice_live == max(0, min(total_tokens, live))


def test_strided_slice_valid_tokens_validation():
    t = torch.tensor([10], dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple"):
        strided_slice_valid_tokens(t, block_tokens=10, slice_index=0, slice_tokens=4, max_tokens=16)
    with pytest.raises(ValueError, match="slice_index"):
        strided_slice_valid_tokens(t, block_tokens=16, slice_index=2, slice_tokens=8, max_tokens=32)
    with pytest.raises(ValueError, match="positive int"):
        strided_slice_valid_tokens(t, block_tokens=0, slice_index=0, slice_tokens=8, max_tokens=32)


def test_kimi3_pipelined_moe_forwards_the_supplied_live_count():
    moe = object.__new__(PreparedLatentMoE)
    moe.pipelined = True
    moe.dual_down_router = None
    moe.concurrent_down = None
    moe.route_gather = None
    seen = {}

    class _FakeShared:
        concurrent = False

        def __call__(self, x):
            return x

    moe.router_projection = lambda x: torch.zeros((x.shape[0], 4), dtype=torch.float32)
    moe.down = lambda x: x
    moe.prefill_route_gather = lambda d, logits: (d, logits)
    moe.shared = _FakeShared()

    def _fake_router(logits, *, num_valid_tokens=None):
        seen["num_valid_tokens"] = num_valid_tokens
        return SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
            weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
        )

    moe.router = _fake_router
    moe.experts = lambda latent, ids, w: latent
    moe.row_norm = SimpleNamespace(norm=lambda partial, *a: partial)
    moe.latent_norm = None
    moe.latent_begin = 0
    moe.eps = 1e-6
    moe.up = lambda x: x

    nvt = torch.tensor([3], dtype=torch.int32)
    out = moe(torch.zeros((8, 16), dtype=torch.bfloat16), num_valid_tokens=nvt)
    assert out.shape == (8, 16)
    assert seen["num_valid_tokens"] is nvt


def test_glm53_refuses_noncontiguous_quarters_before_preparing_layers():
    with pytest.raises(ValueError, match="quarter FFNs require contiguous rank shards"):
        PreparedGlmLayer(
            SimpleNamespace(block_type="linear_attention"), attention_weights=None, mlp_weights=None,
            residual_weights=None, source=None, output=None, scratch=None, state=None, metadata=None,
            mode="prefill", runtime=None, coordinator=None, session=None, name="ffn", workspace=None,
            pipelined=True, contiguous_shards=False, mlp_quarters=True,
        )


@pytest.mark.parametrize("contiguous_shards,slices", [(False, 2), (True, 2), (True, 4)])
def test_glm53_pipelined_ffn_routes_gathered_prefix(monkeypatch, contiguous_shards, slices):
    from hyperflare_recipes.components import moe
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.glm53 import decoder, stack

    ranks, rank, total = 4, 1, 64
    rows = torch.arange(total, dtype=torch.float32)
    # Each rank contributes its slice in rank order, or owns part of a global half.
    groups = rows.view(ranks, slices, -1).transpose(0, 1) if contiguous_shards else rows.view(slices, ranks, -1)
    ffns = tuple(group.reshape(-1, 1).contiguous() for group in groups)
    local = groups[:, rank].long()

    def gather(i, shard):
        return torch.cat((groups[i, :rank].reshape(-1, 1), shard, groups[i, rank + 1:].reshape(-1, 1)))

    def scatter(x):
        return x.chunk(ranks)[rank]

    def pending_gather(assemble):
        return SimpleNamespace(start=lambda x, *a, **kw: assemble(x), finish=lambda pending, dep: pending)

    live = torch.tensor([total], dtype=torch.int32)
    layer = object.__new__(PreparedGlmLayer)
    layer.row_shard_kda, layer.row_shard_mla = False, True
    layer.module = SimpleNamespace(block_type="indexed_attention")
    layer.mlp_quarters = slices == 4
    layer.contiguous_shards = contiguous_shards
    layer.half_tokens, layer.shard_tokens = total // 2, total // (2 * ranks)
    layer.q_shard_tokens = local.shape[1]
    layer.has_carry, layer.post = False, None
    layer.attention_hc = lambda x, *carry: (x, x, x, x if carry else x[:, 0, :])
    layer.mlp_hc = lambda x, *carry: (x, x, x, x)
    layer.steering = None
    # Identity query/attention kernels preserve row IDs through the production
    # MLA schedule. Cache contents are immaterial to these identity kernels.
    layer.attention = SimpleNamespace(
        context_ranks=ranks, project_shard=lambda x: (x, x, x, x.expand(-1, 768)),
        prepare_query_shard=lambda q, **kw: q, start_query_shard=lambda *a, **kw: None,
        write_and_gather_pools=lambda cache, meta: (cache, cache.new_zeros(1)),
        finish_query_shard=lambda pending, q, *a, **kw: q,
        start_select_shards=lambda *a, **kw: None, gather_slab=lambda meta, end: end,
        finish_select_shards=lambda *a, **kw: ((None, None), (None, None)),
        attend_prepared_shard=lambda q, *a, **kw: q)
    layer.cr_cache_gather_a = layer.cr_cache_gather_b = pending_gather(lambda x: x.repeat(ranks, 1))
    layer.cache_gather_b = lambda x: x.repeat(ranks, 1)
    layer._sync_gather = lambda op, source, token, dependencies: op(source)
    layer.mlp = object.__new__(PreparedGlmMoe)
    layer.mlp.router_projection = lambda x: x
    layer.mlp.concurrent_shared = None
    layer.mlp.shared = torch.zeros_like

    def experts(x, ids, weights, *, num_valid_tokens):
        torch.testing.assert_close(weights[:, 0], (x[:, 0] < live).float())
        return x

    layer.mlp.experts = experts
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(moe.fused_moe, "plan_route_topk", lambda query: plan)
    scratch = moe.RouterScratch.allocate(len(ffns[0]), "cpu", experts=1, top_k=1)
    layer.mlp.routing = moe.PreparedRouter(ffns[0], scratch, session=SimpleNamespace(prepare=lambda req: None),
                                          name="ffn", num_valid_tokens=live).functional(session=None)

    seen = []

    def route(plan, logits, selected, ids, weights, *, num_valid_tokens):
        seen.append((logits, num_valid_tokens))
        weights.copy_((torch.arange(len(logits)) < num_valid_tokens)[:, None])

    monkeypatch.setattr(moe.fused_moe, "route_topk", route)
    if slices == 2:
        layer.cr_mlp_gather_a = pending_gather(lambda x: gather(0, x))
        layer.cr_mlp_gather_b = pending_gather(lambda x: gather(1, x))
        reduce = SimpleNamespace(start=lambda x, *a, **kw: scatter(x), finish=lambda pending, dep: pending)
        layer.cr_mlp_reduce_a = layer.cr_mlp_reduce_b = reduce
    else:
        op = SimpleNamespace(handle=0, output=ffns[0][:local.shape[1]])
        layer.mlp_gather_q = tuple(SimpleNamespace(handle=i, output=ffn) for i, ffn in enumerate(ffns))
        monkeypatch.setattr(decoder, "dma_gather_enqueue", lambda x, out, token, deps, begin, end, handle, *a:
                            out.copy_(gather(handle, x)))
        layer.mlp_reduce_q = layer._ev_reduce_q = layer._ev_gather_q = (op,) * 4
        layer._ev_handoff, layer.stream_handle = op, 0
        monkeypatch.setattr(decoder, "stream_event_wait", lambda *args: None)
        monkeypatch.setattr(decoder, "dma_reduce_enqueue", lambda x, out, *args: out.copy_(scatter(x)))

    pipeline = object.__new__(stack.PreparedDecoder)
    last = copy(layer)
    last.has_carry, last.post = True, lambda x, *carry: x[:, None, :].expand(-1, 4, -1)
    pipeline.layers = (layer, last)
    pipeline.mlp_quarters, pipeline.contiguous_shards = layer.mlp_quarters, contiguous_shards
    pipeline.shard_rows_a, pipeline.shard_rows_b = local.flatten().chunk(2)
    pipeline.half_tokens, pipeline.device = total // 2, rows.device
    pipeline.weight_gather, pipeline.need_final_norm = None, False
    metadata = SimpleNamespace(recurrent=DeltaMetadata.allocate(1, rows.device),
                               indexed=SimpleNamespace(positions=torch.arange(total)))
    metadata.recurrent.num_seqs.fill_(1)
    for count in (0, 19, 23, total // 2, 41, 47, total):
        live.fill_(count)
        metadata.recurrent.num_tokens.fill_(count)
        seen.clear()
        pipeline._call_pipelined(None, rows[:, None], metadata)
        for (logits, first), (_, second), group in zip(seen[:slices], seen[slices:], groups, strict=True):
            torch.testing.assert_close(logits[:, 0], group.flatten())
            torch.testing.assert_close(first, (group < count).sum(dtype=torch.int32).reshape(1))
            assert first is second


@pytest.mark.parametrize("contiguous,slices", [(False, 2), (True, 2), (True, 4)])
def test_glm53_pipelined_counts_fullgraph(contiguous, slices):
    from hyperflare_recipes.recipes.glm53.decoder import _pipelined_mlp_valid_tokens

    @torch.compile(fullgraph=True, backend="eager")
    def counts(live):
        return _pipelined_mlp_valid_tokens(live, half_tokens=32, shard_tokens=8,
                                          contiguous_shards=contiguous, slices=slices)

    ids = torch.arange(64)
    groups = ids.view(4, slices, -1).transpose(0, 1) if contiguous else ids.view(slices, 4, -1)
    live = torch.zeros(1, dtype=torch.int32)
    for n in (0, 23, 32, 64):
        live.fill_(n)
        for count, group in zip(counts(live), groups, strict=True):
            torch.testing.assert_close(count, (group < n).sum(dtype=torch.int32).reshape(1))


@pytest.mark.parametrize("packed_gate", [False, True])
def test_qwen38_pipelined_and_row_shard_moe_valid_tokens(packed_gate):
    # 1. PreparedQwenMoe.route_shard_runtime forwards num_valid_tokens to self.routing.
    qmoe = object.__new__(PreparedQwenMoe)
    seen_route = {}
    qmoe._packed_router_gate = packed_gate
    qmoe.num_experts = 4
    projected = torch.arange(8 * 16, dtype=torch.bfloat16).reshape(8, 16)
    qmoe.router_projection = lambda x: projected if packed_gate else projected[:, :4]

    def _fake_routing(logits, *, num_valid_tokens=None):
        seen_route["nvt"] = num_valid_tokens
        return SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
            weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
        )

    qmoe.routing = _fake_routing
    qmoe.shared = SimpleNamespace(gate_projection=lambda x: torch.zeros((x.shape[0], 1), dtype=torch.bfloat16))
    nvt = torch.tensor([3], dtype=torch.int32)
    _, _, gate = qmoe.route_shard_runtime(torch.zeros((8, 16), dtype=torch.bfloat16), num_valid_tokens=nvt)
    torch.testing.assert_close(gate, projected[:, 4:5] if packed_gate else torch.zeros_like(gate))
    assert seen_route["nvt"] is nvt

    # 2. _prepare_layer_ffn_shard forwards num_valid_tokens for BOTH bf16_routes and a4_routes.
    dec = object.__new__(Qwen38PreparedDecoder)
    dec.row_shard_ffn_pack = ["bf16_routes", "a4_routes"]
    calls = []

    class _StubMoe:
        def route_shard_runtime(self, x, *, include_shared_gate=True, num_valid_tokens=None):
            calls.append((include_shared_gate, num_valid_tokens))
            n = x.shape[0]
            return (
                torch.zeros((n, 8), dtype=torch.int32),
                torch.ones((n, 8), dtype=torch.float32),
                x[:, :1] if include_shared_gate else None,
            )

        def a4_quant_shard_runtime(self, x):
            n = x.shape[0]
            return (
                torch.zeros((n, x.shape[1] // 8), dtype=torch.int32),
                torch.zeros((n, x.shape[1] // 64), dtype=torch.int32),
            )

    stub = _StubMoe()
    stub._packed_router_gate = packed_gate
    x_sh = torch.zeros((4, 64), dtype=torch.bfloat16)
    dec._prepare_layer_ffn_shard(0, stub, x_sh, num_valid_tokens=nvt)
    _, (shared_source, shared_gate) = dec._prepare_layer_ffn_shard(1, stub, x_sh, num_valid_tokens=nvt)
    assert calls == [(True, nvt), (packed_gate, nvt)]
    assert shared_source is x_sh
    if packed_gate:
        assert shared_gate.data_ptr() == x_sh.data_ptr() and shared_gate.stride() == x_sh.stride()
    else:
        assert shared_gate is None


@pytest.mark.parametrize("row_sharded", [False, True])
@pytest.mark.parametrize("live", [0, 3, 4, 7, 8])
def test_qwen38_decoder_routes_only_live_global_rows(row_sharded, live):
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    # Each input row carries its global index. Count-derived masks must match those
    # indices both before sharding and after rank 1 selects its rows in each half.
    rows = torch.arange(8, dtype=torch.bfloat16)[:, None].expand(-1, 4).contiguous()
    seen = []

    class Experts:
        hidden_size, top_k = 4, 2

        def mask(self, x, count):
            active = torch.arange(x.size(0)) < count
            torch.testing.assert_close(active, x[:, 0] < live)
            seen.append(x[:, 0].tolist())
            return active[:, None].expand(-1, self.top_k)

        def __call__(self, x, *, num_valid_tokens):
            self.mask(x, num_valid_tokens)
            return x

        def route_shard_runtime(self, x, *, num_valid_tokens):
            active = self.mask(x, num_valid_tokens)
            return active.int(), active.float(), x[:, :1]

        def run_gathered_runtime(self, x, ids, weights, gate):
            active = (x[:, :1] < live).expand_as(ids)
            torch.testing.assert_close(ids, active.int())
            torch.testing.assert_close(weights, active.float())
            torch.testing.assert_close(gate, x[:, :1])
            return x

    class Attention:
        def __call__(self, x, *, metadata):
            return x

        def project_input_runtime(self, x, **kwargs):
            return x, None, None, None, None, None

        def finish_sequence_runtime(self, x, *args, **kwargs):
            return x

    mixer = SimpleNamespace(mix_runtime=lambda x, norm: (x, None),
                            combine_norm_runtime=lambda x, block, inj: (x, None),
                            combine_runtime=lambda x, block, inj: x)
    transfer = SimpleNamespace(start=lambda x, **kwargs: x, finish=lambda x, dep, **kwargs: x)
    dec = object.__new__(Qwen38PreparedDecoder)
    dec.half_tokens = 4
    dec.weights = SimpleNamespace(steering=None)
    dec.last_layer_single_row_tail = dec.capture_mixed_input = dec.sample = False
    dec.context_layers = ()
    dec.layer_outputs = None
    dec.layers = [(mixer, Attention(), mixer, Experts())] * (2 if row_sharded else 1)
    dec.pipelined_reductions = [(transfer,) * 4, (transfer,) * 8]
    gdn = DeltaMetadata.allocate(1, torch.device("cpu"))
    gdn.num_tokens.fill_(live)
    gdn.num_seqs.fill_(int(live > 0))
    qsa = QSAMetadata.allocate(tokens=8, batch=1, context=128, device=torch.device("cpu"))
    runtime = SimpleNamespace(gdn=gdn, qsa=qsa, ple=None)
    expected = [[0, 1, 2, 3], [4, 5, 6, 7]]
    if row_sharded:
        dec.shard_tokens, dec.shard_offset_a, dec.shard_offset_b = 2, 2, 6
        dec.shard_rows_a, dec.shard_rows_b = torch.tensor([2, 3]), torch.tensor([6, 7])
        dec.row_shard_att_pack = (None, SimpleNamespace(mode="bf16"))
        dec.row_shard_ffn_pack = (None, "bf16_routes")
        dec.ple = SimpleNamespace(add_to_residual=lambda x, *args: (x, None))
        dec.context_capture_reduce = dec.final_res_gather_a = dec.final_row_reduce = None
        dec._run_row_shard_dma(runtime, rows, None)
        expected += [[2, 3], [6, 7]]
    else:
        dec._run_pipelined(runtime, rows, None)
    assert seen == expected


@pytest.mark.parametrize("case", ["tp1_fused_residual", "tp_nonfused_residual", "tp_fused_addend", "concurrent_shared"])
def test_deepseek4_direct_expert_sum_residual_fusion(case: str):
    layer = object.__new__(DeepSeek4PreparedLayer)
    x = torch.randn((8, 16), dtype=torch.bfloat16)
    routed_val = torch.randn((8, 16), dtype=torch.bfloat16)
    shared_val = torch.randn((8, 16), dtype=torch.bfloat16)

    layer.attention_hc = lambda inc: (inc, inc, inc, inc)
    layer.attention = lambda src, meta, idx: (src, None)
    layer.attention_reduce = lambda t: t
    layer.ffn_hc = lambda att, r, p, c: (r, p, c, att)
    layer.router_projection = lambda norm: norm
    layer.router = lambda logits, meta: SimpleNamespace(ids=None, weights=None)
    layer.experts = lambda norm, ids, w: routed_val
    layer.post = None

    events: list[tuple] = []

    class _FakeShared:
        supports_residual = True

        def __call__(self, norm, *, residual=None):
            events.append(("shared", residual is routed_val))
            return shared_val if residual is None else (shared_val + residual)

    class _FakeConcurrentShared:
        def start(self, norm, *, launch_order=None):
            events.append(("concurrent_start",))
            return "pending"

        def finish(self, pending, routed, *, launch_order=None):
            events.append(("concurrent_finish",))
            return shared_val

    class _FakeReduce:
        def __init__(self, *, single: bool, fused_addend: bool):
            self.single = single
            self.fused_addend = fused_addend

        def __call__(self, src, *, addend=None):
            events.append(("reduce", addend is not None))
            return src if addend is None else (src + addend)

    layer.shared = _FakeShared()
    if case == "tp1_fused_residual":
        layer.concurrent_shared = None
        layer.mlp_reduce = _FakeReduce(single=True, fused_addend=False)
    elif case == "tp_nonfused_residual":
        layer.concurrent_shared = None
        layer.mlp_reduce = _FakeReduce(single=False, fused_addend=False)
    elif case == "tp_fused_addend":
        layer.concurrent_shared = None
        layer.mlp_reduce = _FakeReduce(single=False, fused_addend=True)
    else:
        layer.concurrent_shared = _FakeConcurrentShared()
        layer.mlp_reduce = _FakeReduce(single=True, fused_addend=False)

    (out, _, _, _), _ = layer((x,), SimpleNamespace(), None)
    assert torch.equal(out, shared_val + routed_val)

    if case == "tp1_fused_residual":
        # Residual fused into shared expert GEMM AND single-rank copy completely bypassed!
        assert events == [("shared", True)]
    elif case == "tp_nonfused_residual":
        # Residual fused into shared expert GEMM; reduce receives already-summed tensor (addend=None).
        assert events == [("shared", True), ("reduce", False)]
    elif case == "tp_fused_addend":
        # Collective supports fused addend; keep separate shared + reduce(routed, addend=shared).
        assert events == [("shared", False), ("reduce", True)]
    else:
        # Auxiliary-stream shared overlap active; keep concurrent start/finish + reduce(routed, addend=shared).
        assert events == [("concurrent_start",), ("concurrent_finish",), ("reduce", True)]


def test_glm53_pipelined_valid_tokens_contract_guards_and_split_metadata():
    from hyperflare_recipes.recipes.glm53.decoder import _pipelined_mlp_valid_tokens
    from hyperflare_recipes.recipes.glm53.stack import DeltaMetadata, _split_recurrent_metadata

    live = torch.tensor([17], dtype=torch.int32)
    with pytest.raises(ValueError, match="2 pipelined FFN slices"):
        _pipelined_mlp_valid_tokens(live, half_tokens=32, shard_tokens=8, contiguous_shards=False, slices=4)
    with pytest.raises(ValueError, match="divisible by slices"):
        _pipelined_mlp_valid_tokens(live, half_tokens=32, shard_tokens=5, contiguous_shards=True, slices=4)

    for count in (-3, 0, 1, 16, 17, 32, 48):
        meta = DeltaMetadata(
            query_start_loc=torch.tensor([0, max(count, 0)], dtype=torch.int32),
            convolution_slots=torch.tensor([0], dtype=torch.int32),
            fresh=torch.tensor([True], dtype=torch.bool),
            accepted_tokens=torch.tensor([max(count, 0)], dtype=torch.int32),
            state_indices=torch.tensor([0], dtype=torch.int32),
            initial_state_indices=torch.tensor([0], dtype=torch.int32),
            final_state_indices=torch.tensor([0], dtype=torch.int32),
            checkpoint_state_indices=torch.tensor([0], dtype=torch.int32),
            checkpoint_offsets=torch.tensor([0], dtype=torch.int32),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=torch.tensor([count], dtype=torch.int32),
        )
        meta_a, meta_b = _split_recurrent_metadata(meta, 16)
        assert int(meta_a.num_tokens.item()) == int(slice_valid_tokens(meta.num_tokens, 0, 16).item())
        assert int(meta_b.num_tokens.item()) == int(slice_valid_tokens(meta.num_tokens, 16, 16).item())
