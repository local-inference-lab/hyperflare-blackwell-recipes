# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU graph-IR, copy-count, aliasing, liveness, and FP32 precision tests for direct expert-sum writes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    PreparedAllReduce,
    PreparedGatherShards,
    PreparedReduceScatter,
)
from hyperflare_recipes.components.expert_overlap import (
    PendingSharedExpert,
    _join_shared_expert,
    _start_shared_expert,
)
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.recipes.deepseek4 import decoder as deepseek4_decoder
from hyperflare_recipes.recipes.qwen38 import decoder as qwen38_decoder
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata
from ignition.preparation.compilation import ForwardTracer, _INVOCATIONS, _lower_storage
from ignition.preparation.scratch import GraphBufferPool


@torch.library.custom_op("test_direct_expert_sum::scale_write", mutates_args=("out",))
def _scale_write(source: torch.Tensor, scale: float, out: torch.Tensor) -> None:
    out.copy_(source * scale)


@_scale_write.register_fake
def _fake_scale_write(source, scale, out):
    pass


@torch.library.custom_op("test_direct_expert_sum::combine_post", mutates_args=("out",))
def _combine_post(
    mlp_out: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> None:
    out.copy_(residual + mlp_out[:, None, :])


@_combine_post.register_fake
def _fake_combine_post(mlp_out, residual, out):
    pass


@torch.library.custom_op(
    "test_direct_expert_sum::hc_combine_norm", mutates_args=("out_res", "out_norm")
)
def _hc_combine_norm(
    residual: torch.Tensor,
    block: torch.Tensor,
    out_res: torch.Tensor,
    out_norm: torch.Tensor,
) -> None:
    updated = residual + block.repeat(1, 4)
    out_res.copy_(updated)
    out_norm.copy_(updated)


@_hc_combine_norm.register_fake
def _fake_hc_combine_norm(residual, block, out_res, out_norm):
    pass


@torch.library.custom_op(
    "test_direct_expert_sum::hc_combine", mutates_args=("out_res",)
)
def _hc_combine(
    residual: torch.Tensor, block: torch.Tensor, out_res: torch.Tensor
) -> None:
    out_res.copy_(residual + block.repeat(1, 4))


@_hc_combine.register_fake
def _fake_hc_combine(residual, block, out_res):
    pass


@torch.library.custom_op("test_direct_expert_sum::opaque_reduce", mutates_args=("out",))
def _opaque_reduce(source: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(source)


@_opaque_reduce.register_fake
def _fake_opaque_reduce(source, out):
    pass


def _trace_and_lower(fn):
    module = ForwardTracer()(fn)
    calls = _lower_storage(module)
    module.recompile()
    return module, calls


def _execute_lowered(module, calls):
    token = _INVOCATIONS.set(calls)
    try:
        return module()
    finally:
        _INVOCATIONS.reset(token)


def _storage_call_nodes(module, calls):
    return [
        (node, calls[node.args[2]])
        for node in module.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.flare.storage_call.default
    ]


def _make_deepseek4_layer(
    *,
    rows: int,
    hidden: int,
    single: bool,
    fused_addend: bool,
    concurrent_shared: bool,
    defer_post: bool = False,
    routed_scale: float = 1.5,
    shared_scale: float = -0.75,
):
    example = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    layer = object.__new__(deepseek4_decoder.PreparedLayer)

    def attn_hc(*incoming):
        if len(incoming) == 4:
            mlp_out, res, post, comb = incoming
            next_res = res + mlp_out[:, None, :]
            return next_res, post, comb, next_res[:, 0, :].contiguous()
        (res,) = incoming
        post = torch.ones((rows, 4), dtype=torch.float32)
        comb = torch.ones((rows, 4, 4), dtype=torch.float32)
        return res, post, comb, res[:, 0, :].contiguous()

    layer.attention_hc = attn_hc
    layer.attention = lambda source, metadata, indices: (source, None)
    layer.attention_reduce = lambda source: source
    layer.ffn_hc = lambda attended, res, post, comb: (res, post, comb, attended)
    layer.router_projection = lambda x: x
    layer.router = lambda logits, metadata: SimpleNamespace(ids=logits, weights=logits)

    def experts(norm, ids, weights):
        out = torch.empty((rows, hidden), dtype=torch.bfloat16)
        _scale_write(norm, routed_scale, out)
        return out

    def shared(norm):
        out = torch.empty((rows, hidden), dtype=torch.bfloat16)
        _scale_write(norm, shared_scale, out)
        return out

    layer.experts = experts
    layer.shared = shared

    if concurrent_shared:
        dummy_weight = torch.zeros((1,), dtype=torch.bfloat16)

        class _TraceConcurrentShared:
            def start(self, source, *, launch_order=None):
                outputs = [
                    torch.empty((rows, hidden), dtype=torch.bfloat16) for _ in range(3)
                ]
                workspace = torch.empty((16,), dtype=torch.uint8)
                _start_shared_expert(
                    source,
                    [dummy_weight],
                    [None],
                    [None],
                    [None],
                    [0],
                    outputs,
                    workspace,
                    [0],
                    "swiglu",
                    float("inf"),
                    False,
                    1,
                    0,
                    [],
                    [0, 0],
                    [0],
                    [],
                )
                return PendingSharedExpert(source, outputs, workspace, [])

            def finish(self, pending, routed, *, launch_order=None):
                _join_shared_expert(
                    pending.source,
                    routed,
                    [dummy_weight],
                    [None],
                    [None],
                    [None],
                    [0],
                    pending.outputs,
                    pending.workspace,
                    [0],
                    "swiglu",
                    float("inf"),
                    False,
                    1,
                    0,
                    [],
                    [0, 0],
                    [0],
                )
                return pending.outputs[2]

        layer.concurrent_shared = _TraceConcurrentShared()
    else:
        layer.concurrent_shared = None

    class _StubAllReduceRuntime:
        def __init__(self):
            self.calls = []

        def all_reduce(self, src, *, out, addend=None, plan=None):
            assert src.untyped_storage().data_ptr() != out.untyped_storage().data_ptr()
            if addend is not None:
                assert (
                    addend.untyped_storage().data_ptr()
                    != out.untyped_storage().data_ptr()
                )
                torch.add(src, addend, out=out)
            else:
                out.copy_(src)
            self.calls.append((tuple(src.shape), addend is not None, plan))

    reduce = deepseek4_decoder._ExpertReduction(
        example,
        example.clone(),
        runtime=None,
        session=None,
        coordinator=None,
        name="ds4.mlp_reduce",
        has_addend=True,
    ).functional(session=None)
    reduce.single = single
    reduce.fused_addend = fused_addend
    if not single:
        reduce.runtime = _StubAllReduceRuntime()
        reduce.plan = None
    layer.mlp_reduce = reduce

    if defer_post:
        layer.post = None
    else:

        def post(mlp_out, res, post_w, comb_w, dst):
            _combine_post(mlp_out, res, dst)
            return dst

        layer.post = post
    return layer


@pytest.mark.parametrize(
    "single,fused_addend",
    [
        (True, False),
        (False, False),
        (False, True),
    ],
)
@pytest.mark.parametrize("concurrent_shared", [False, True])
def test_deepseek4_direct_expert_sum_graph_ir_aliasing_and_liveness(
    single, fused_addend, concurrent_shared
):
    rows, hidden = 16, 64
    generator = torch.Generator().manual_seed(17)
    residual = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, generator=generator)
    layer = _make_deepseek4_layer(
        rows=rows,
        hidden=hidden,
        single=single,
        fused_addend=fused_addend,
        concurrent_shared=concurrent_shared,
        defer_post=False,
    )

    module, calls = _trace_and_lower(lambda: layer((residual,), SimpleNamespace(), None)[0])
    sc_nodes = _storage_call_nodes(module, calls)
    sc_targets = [call.target for _, call in sc_nodes]

    # No redundant copy_ or snapshot materialization in any regime.
    assert not any(
        node.target is torch.ops.aten.copy_.default for node in module.graph.nodes
    )
    assert not any(
        node.target is torch.ops.flare.snapshot.default for node in module.graph.nodes
    )
    assert torch.ops.aten.copy_.default not in sc_targets
    # Pointwise out-of-place aten.add.Tensor is absent across all three regimes.
    assert not any(
        node.target is torch.ops.aten.add.Tensor for node in module.graph.nodes
    )

    if fused_addend:
        assert torch.ops.aten.add.out not in sc_targets
        reduce_nodes = [
            node
            for node, call in sc_nodes
            if call.target is torch.ops.flare.pcie_all_reduce_addend.default
        ]
        assert len(reduce_nodes) == 1
        # Collective input/addend (reads) and collective output (writes) are strictly disjoint.
        reads, writes = reduce_nodes[0].args[0], reduce_nodes[0].args[1]
        assert set(reads).isdisjoint(set(writes))
        if not concurrent_shared:
            from torch._inductor import standalone_compile

            norm = residual[:, 0, :].contiguous()
            expected = residual + ((norm * 1.5) + (norm * -0.75))[:, None, :]
            lowered_out = _execute_lowered(module, calls)
            assert torch.equal(
                lowered_out.view(torch.int16), expected.view(torch.int16)
            )
            token = _INVOCATIONS.set(calls)
            try:
                compiled = standalone_compile(module, [], aot=True)
                compiled_out = compiled()
            finally:
                _INVOCATIONS.reset(token)
            assert torch.equal(
                compiled_out.view(torch.int16), expected.view(torch.int16)
            )
            assert layer.mlp_reduce.runtime.calls == [
                ((rows, hidden), True, None),
                ((rows, hidden), True, None),
            ]
    elif single:
        add_nodes = [
            node for node, call in sc_nodes if call.target is torch.ops.aten.add.out
        ]
        assert len(add_nodes) == 1
        # Direct write reuses routed as output, so PreparedAllReduce skips empty_strided allocation.
        assert not any(
            node.target is torch.ops.aten.empty_strided.default
            for node in module.graph.nodes
        )
        add_reads, add_writes = add_nodes[0].args[0], add_nodes[0].args[1]
        assert len(add_reads) == 1 and len(add_writes) == 1
        assert add_reads[0] is not add_writes[0]
        if concurrent_shared:
            join_idx = sc_targets.index(torch.ops.flare.join_shared_expert.default)
            add_idx = sc_targets.index(torch.ops.aten.add.out)
            assert join_idx < add_idx
        else:
            # Verify numerical bit-exact execution and Inductor AOT compilation on CPU.
            from torch._inductor import standalone_compile

            norm = residual[:, 0, :].contiguous()
            expected = residual + ((norm * 1.5) + (norm * -0.75))[:, None, :]
            lowered_out = _execute_lowered(module, calls)
            assert torch.equal(
                lowered_out.view(torch.int16), expected.view(torch.int16)
            )
            token = _INVOCATIONS.set(calls)
            try:
                compiled = standalone_compile(module, [], aot=True)
                compiled_out = compiled()
            finally:
                _INVOCATIONS.reset(token)
            assert torch.equal(
                compiled_out.view(torch.int16), expected.view(torch.int16)
            )
    else:
        add_nodes = [
            node for node, call in sc_nodes if call.target is torch.ops.aten.add.out
        ]
        reduce_nodes = [
            node
            for node, call in sc_nodes
            if call.target is torch.ops.flare.pcie_all_reduce.default
        ]
        assert len(add_nodes) == 1 and len(reduce_nodes) == 1
        add_idx = sc_targets.index(torch.ops.aten.add.out)
        reduce_idx = sc_targets.index(torch.ops.flare.pcie_all_reduce.default)
        assert add_idx < reduce_idx
        if concurrent_shared:
            assert (
                sc_targets.index(torch.ops.flare.join_shared_expert.default) < add_idx
            )
        # Direct write produces routed in-place, and collective reads routed into a disjoint output buffer.
        routed_node = add_nodes[0].args[1][0]
        red_reads, red_writes = reduce_nodes[0].args[0], reduce_nodes[0].args[1]
        assert routed_node in red_reads
        assert routed_node not in red_writes
        assert set(red_reads).isdisjoint(set(red_writes))
        if not concurrent_shared:
            from torch._inductor import standalone_compile

            norm = residual[:, 0, :].contiguous()
            expected = residual + ((norm * 1.5) + (norm * -0.75))[:, None, :]
            lowered_out = _execute_lowered(module, calls)
            assert torch.equal(
                lowered_out.view(torch.int16), expected.view(torch.int16)
            )
            token = _INVOCATIONS.set(calls)
            try:
                compiled = standalone_compile(module, [], aot=True)
                compiled_out = compiled()
            finally:
                _INVOCATIONS.reset(token)
            assert torch.equal(
                compiled_out.view(torch.int16), expected.view(torch.int16)
            )
            assert layer.mlp_reduce.runtime.calls == [
                ((rows, hidden), False, None),
                ((rows, hidden), False, None),
            ]


def test_deepseek4_two_layer_deferred_post_carry_preserves_liveness_and_parity():
    rows, hidden = 8, 64
    generator = torch.Generator().manual_seed(29)
    residual = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, generator=generator)
    layer0 = _make_deepseek4_layer(
        rows=rows,
        hidden=hidden,
        single=True,
        fused_addend=False,
        concurrent_shared=False,
        defer_post=True,
        routed_scale=1.25,
        shared_scale=0.5,
    )
    layer1 = _make_deepseek4_layer(
        rows=rows,
        hidden=hidden,
        single=True,
        fused_addend=False,
        concurrent_shared=False,
        defer_post=False,
        routed_scale=-0.5,
        shared_scale=0.25,
    )

    def two_layers():
        carry, _ = layer0((residual,), SimpleNamespace(), None)
        out, _ = layer1(carry, SimpleNamespace(), None)
        return out

    module, calls = _trace_and_lower(two_layers)
    sc_targets = [call.target for _, call in _storage_call_nodes(module, calls)]
    assert sc_targets.count(torch.ops.aten.add.out) == 2
    assert not any(
        node.target is torch.ops.aten.empty_strided.default
        for node in module.graph.nodes
    )
    assert not any(
        node.target is torch.ops.flare.snapshot.default for node in module.graph.nodes
    )

    norm0 = residual[:, 0, :].contiguous()
    mlp0 = (norm0 * 1.25) + (norm0 * 0.5)
    res1 = residual + mlp0[:, None, :]
    norm1 = res1[:, 0, :].contiguous()
    mlp1 = (norm1 * -0.5) + (norm1 * 0.25)
    expected = res1 + mlp1[:, None, :]
    actual = _execute_lowered(module, calls)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_deepseek4_reduce_expert_sum_preserves_bound_output_and_aliased_fallback():
    rows, hidden = 8, 32
    routed = torch.full((rows, hidden), 2.0, dtype=torch.bfloat16)
    shared = torch.full((rows, hidden), 3.0, dtype=torch.bfloat16)
    bound_out = torch.zeros((rows, hidden), dtype=torch.bfloat16)

    # Non-functional PreparedAllReduce retains its bound destination without mutating routed.
    bound_reduce = deepseek4_decoder._ExpertReduction(
        routed,
        bound_out,
        runtime=None,
        session=None,
        coordinator=None,
        name="bound",
        has_addend=True,
    )
    result = bound_reduce(routed, addend=shared)
    assert result is bound_out
    assert torch.all(result == 5.0)
    assert torch.all(routed == 2.0)

    # Identical routed/shared tensor falls back without mutating the shared input in place.
    func_reduce = deepseek4_decoder._ExpertReduction(
        routed,
        bound_out.clone(),
        runtime=None,
        session=None,
        coordinator=None,
        name="func",
        has_addend=True,
    ).functional(session=None)
    aliased_in = torch.full((rows, hidden), 4.0, dtype=torch.bfloat16)
    aliased_out = func_reduce(aliased_in, addend=aliased_in)
    assert aliased_out is not aliased_in
    assert torch.all(aliased_out == 8.0)
    assert torch.all(aliased_in == 4.0)


def _make_qwen38_row_shard_decoder(
    *,
    a4_routes: bool,
    qsa_row_gather: bool = False,
    last_layer_mode: str = "full",
):
    tokens, half, shard_tokens = 8, 4, 2
    hidden_size, residual_width = 16, 64
    last_layer_cache_only = last_layer_mode == "cache_only"
    last_layer_single_row_tail = last_layer_mode == "single_row_tail"

    def _make_gather(rows_in: int, rows_out: int, cols: int, handle: int):
        src = torch.zeros((rows_in, cols), dtype=torch.bfloat16)
        dst = torch.zeros((rows_out, cols), dtype=torch.bfloat16)
        gs = PreparedGatherShards(
            src,
            src.clone(),
            runtime=None,
            session=None,
            coordinator=None,
            name=f"gs{handle}",
        )
        gs.single, gs.dma, gs.pcie, gs.handle, gs.concurrent_input = (
            False,
            True,
            True,
            handle,
            None,
        )
        gs.output = dst
        gs.functional(session=None)
        cgs = object.__new__(ConcurrentGatherShards)
        cgs.gather, cgs.stream_handle = gs, 1
        return cgs

    def _make_rs(rows_in: int, rows_out: int, cols: int, handle: int):
        src = torch.zeros((rows_in, cols), dtype=torch.bfloat16)
        dst = torch.zeros((rows_out, cols), dtype=torch.bfloat16)
        rs = PreparedReduceScatter(
            src,
            src.clone(),
            runtime=None,
            session=None,
            coordinator=None,
            name=f"rs{handle}",
        )
        rs.single, rs.dma, rs.pcie, rs.handle, rs.concurrent_input = (
            False,
            True,
            True,
            handle,
            None,
        )
        rs.output = dst
        rs.functional(session=None)
        crs = object.__new__(ConcurrentReduceScatter)
        crs.reduce, crs.stream_handle = rs, 1
        return crs

    def _make_ar(rows: int, cols: int, handle: int):
        src = torch.zeros((rows, cols), dtype=torch.bfloat16)
        ar = PreparedAllReduce(
            src,
            src.clone(),
            runtime=None,
            session=None,
            coordinator=None,
            name=f"ar{handle}",
        )
        ar.single, ar.handle, ar.concurrent_input = False, handle, None
        ar.functional(session=None)
        car = object.__new__(ConcurrentAllReduce)
        car.reduce, car.stream_handle = ar, 1
        return car

    class _TraceHC:
        def mix_runtime(self, residual, normalized=None):
            out = torch.empty((residual.shape[0], hidden_size), dtype=residual.dtype)
            _scale_write(residual[:, :hidden_size], 1.0, out)
            return out, torch.ones(
                (residual.shape[0], 4), dtype=torch.bfloat16
            )

        def combine_norm_runtime(self, residual, block, injection):
            out_res = torch.empty_like(residual)
            out_norm = torch.empty_like(residual)
            _hc_combine_norm(residual, block, out_res, out_norm)
            return out_res, out_norm

        def combine_runtime(self, residual, block, injection):
            out_res = torch.empty_like(residual)
            _hc_combine(residual, block, out_res)
            return out_res

    class _TraceGDN:
        def __call__(self, mixed, *, metadata):
            out = torch.empty_like(mixed)
            _scale_write(mixed, 1.0, out)
            return out

        def project_input_runtime(
            self, mixed, *, input_encoded_bases=None, precomputed_ba=None
        ):
            out = torch.empty_like(mixed)
            _scale_write(mixed, 1.0, out)
            return (out, out, out, out, out, out)

        def finish_sequence_runtime(self, *args, qkvz, ba, metadata):
            out = torch.empty_like(qkvz)
            _scale_write(qkvz, 1.0, out)
            return out

    class _TraceQSA:
        def __init__(self, row_gather: bool):
            self.sharded = SimpleNamespace(mode="row") if row_gather else None
            self.state = SimpleNamespace(
                compressed_k_cache=torch.zeros((1, 1), dtype=torch.bfloat16)
            )

        def __call__(self, mixed, qsa_meta, *, input_encoded_bases=None):
            out = torch.empty_like(mixed)
            _scale_write(mixed, 1.0, out)
            return out

        def pre_gather_runtime(self, mixed, qsa_meta, *, input_encoded_bases=None):
            send = torch.empty_like(mixed)
            _scale_write(mixed, 1.0, send)
            return SimpleNamespace(send=send)

        def gather_row_runtime(self, stage, *, gather_dependencies=()):
            out = torch.empty_like(stage.send)
            _opaque_reduce(stage.send, out)
            return out

        def attend_project_runtime(self, stage, gathered):
            out = torch.empty_like(gathered)
            _scale_write(gathered, 1.0, out)
            return out

    class _TraceMoE:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, *, num_valid_tokens=None, combine_output=True):
            out = torch.empty_like(mixed)
            _scale_write(mixed, 1.5, out)
            return out

        def local_shared_runtime(self, source, *, gate=None):
            proj = torch.empty_like(source)
            _scale_write(source, 0.5, proj)
            gate_val = (
                torch.zeros((source.shape[0], 1), dtype=torch.bfloat16)
                if gate is None
                else gate
            )
            return proj * torch.sigmoid(gate_val)

    dec = object.__new__(qwen38_decoder.PreparedDecoder)
    dec.geometry = SimpleNamespace(
        hidden_size=hidden_size,
        residual_width=residual_width,
        hc_count=4,
        linear_num_value_heads=2,
        num_experts_per_tok=2,
    )
    dec.weights = SimpleNamespace(steering=None)
    dec.tokens = tokens
    dec.half_tokens = half
    dec.shard_tokens = shard_tokens
    dec.world_size = 2
    dec.shard_rows_a = torch.tensor([0, 1], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([4, 5], dtype=torch.int64)
    dec.shard_offset_a = torch.tensor([0], dtype=torch.int64)
    dec.shard_offset_b = torch.tensor([4], dtype=torch.int64)
    dec.row_shard_dma = True
    dec.pipelined_prefill = True
    dec.last_layer_single_row_tail = last_layer_single_row_tail
    dec.sample = not last_layer_cache_only
    dec._single_row_final_mixer = last_layer_single_row_tail
    tail_cols = hidden_size + residual_width + 4
    dec._tail_pack_cols = tail_cols
    tail_in = torch.zeros((1, tail_cols), dtype=torch.bfloat16)
    tail_ar0 = PreparedAllReduce(
        tail_in,
        tail_in.clone(),
        runtime=None,
        session=None,
        coordinator=None,
        name="tail0",
    ).functional(session=None)
    tail_ar0.single, tail_ar0.handle = False, 290
    moe_tail_in = torch.zeros((1, hidden_size), dtype=torch.bfloat16)
    tail_ar1 = PreparedAllReduce(
        moe_tail_in,
        moe_tail_in.clone(),
        runtime=None,
        session=None,
        coordinator=None,
        name="tail1",
    ).functional(session=None)
    tail_ar1.single, tail_ar1.fused_addend, tail_ar1.handle = False, False, 291
    dec._tail_reductions = (tail_ar0, tail_ar1)
    dec._single_row_residual = False
    dec._needs_full_residual = False
    dec.capture_mixed_input = False
    dec.context_layers = ()
    dec.context_capture = None
    dec.context_capture_reduce = None
    dec.sharded_context_layers = ()
    dec.final_res_gather_a = None
    dec.final_res_gather_b = None
    dec.final_row_reduce = None
    dec.final_hidden_gather_a = lambda x, dependencies=(): x
    dec.final_hidden_gather_b = lambda x, dependencies=(): x
    dec.final_mixer = _TraceHC()
    dec.ple = SimpleNamespace(
        add_to_residual=lambda res, ple_meta, parts=None: (res, None)
    )
    dec.row_shard_att_pack = [
        qwen38_decoder._RowShardAttPack(mode="bf16") for _ in range(4)
    ]
    dec.row_shard_ffn_pack = [
        "a4_routes" if a4_routes else "bf16_routes" for _ in range(4)
    ]

    dec.layers = [
        (_TraceHC(), _TraceGDN(), _TraceHC(), _TraceMoE()),
        (_TraceHC(), _TraceGDN(), _TraceHC(), _TraceMoE()),
        (_TraceHC(), _TraceGDN(), _TraceHC(), _TraceMoE()),
        (
            _TraceHC(),
            _TraceQSA(qsa_row_gather),
            None if last_layer_cache_only else _TraceHC(),
            None if last_layer_cache_only else _TraceMoE(),
        ),
    ]
    def _prepare_ffn_shard(idx, moe, mixed_sh, *, num_valid_tokens=None):
        send = torch.empty(mixed_sh.shape, dtype=mixed_sh.dtype, device=mixed_sh.device)
        _scale_write(mixed_sh, 1.0, send)
        return send, (mixed_sh, None) if a4_routes else None

    dec._prepare_layer_ffn_shard = _prepare_ffn_shard

    def run_ffn_gathered(idx, moe, packed_full):
        out = torch.empty((packed_full.shape[0], hidden_size), dtype=torch.bfloat16)
        _scale_write(packed_full, 2.0, out)
        return out

    dec._run_layer_ffn_gathered = run_ffn_gathered

    handle = 200
    reductions = [
        (
            _make_ar(half, hidden_size, handle),
            _make_ar(half, hidden_size, handle + 1),
            _make_ar(half, hidden_size, handle + 2),
            _make_ar(half, hidden_size, handle + 3),
        )
    ]
    handle += 10
    for layer_idx in range(1, 4):
        if (last_layer_cache_only or last_layer_single_row_tail) and layer_idx == 3:
            reductions.append(
                (
                    _make_gather(shard_tokens, half, hidden_size, handle),
                    _make_gather(shard_tokens, half, hidden_size, handle + 1),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )
        else:
            reductions.append(
                (
                    _make_gather(shard_tokens, half, hidden_size, handle),
                    _make_gather(shard_tokens, half, hidden_size, handle + 1),
                    _make_rs(half, shard_tokens, hidden_size, handle + 2),
                    _make_rs(half, shard_tokens, hidden_size, handle + 3),
                    _make_gather(shard_tokens, half, hidden_size, handle + 4),
                    _make_gather(shard_tokens, half, hidden_size, handle + 5),
                    _make_rs(half, shard_tokens, hidden_size, handle + 6),
                    _make_rs(half, shard_tokens, hidden_size, handle + 7),
                )
            )
        handle += 10
    dec.pipelined_reductions = reductions

    gdn = DeltaMetadata(
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        convolution_slots=torch.tensor([0], dtype=torch.int32),
        fresh=torch.tensor([1], dtype=torch.int32),
        accepted_tokens=torch.tensor([0], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        initial_state_indices=torch.tensor([0], dtype=torch.int32),
        final_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_offsets=torch.tensor([0], dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )
    qsa = QSAMetadata.allocate(
        tokens=tokens, batch=1, context=64, device=torch.device("cpu")
    )
    qsa.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32))
    qsa.sequence_lengths.fill_(tokens)
    qsa.is_prefilling.fill_(True)
    runtime = SimpleNamespace(gdn=gdn, qsa=qsa, ple=SimpleNamespace())
    residual = torch.ones((tokens, residual_width), dtype=torch.bfloat16)
    return dec, runtime, residual


@pytest.mark.parametrize("a4_routes", [False, True])
@pytest.mark.parametrize("qsa_row_gather", [False, True])
@pytest.mark.parametrize("last_layer_mode", ["full", "cache_only", "single_row_tail"])
def test_qwen38_row_shard_dma_direct_moe_rs_and_local_shared_graph_ir(
    a4_routes, qsa_row_gather, last_layer_mode
):
    dec, runtime, residual = _make_qwen38_row_shard_decoder(
        a4_routes=a4_routes,
        qsa_row_gather=qsa_row_gather,
        last_layer_mode=last_layer_mode,
    )
    module, calls = _trace_and_lower(
        lambda: dec._run_row_shard_dma(runtime, residual, None)
    )
    sc_nodes = _storage_call_nodes(module, calls)

    # Zero snapshot copies across the entire row-sharded DMA pipeline.
    assert not any(
        node.target is torch.ops.flare.snapshot.default for node in module.graph.nodes
    )
    assert not any(
        node.target is torch.ops.aten.copy_.default for node in module.graph.nodes
    )

    # Inspect every MoE reduce-scatter start/join pair (handles >= 216 with handle % 10 in (6, 7)):
    # source must NOT be an aten.clone.default node, and the exact same tensor node must be pinned
    # across start_reduce_scatter and join_reduce_scatter.
    active_sharded_moe_layers = 3 if last_layer_mode == "full" else 2
    moe_rs_handles = {
        layer_idx * 10 + 200 + offset
        for layer_idx in range(1, 1 + active_sharded_moe_layers)
        for offset in (6, 7)
    }
    moe_rs_starts = {}
    moe_rs_joins = {}
    for node, call in sc_nodes:
        if call.target is torch.ops.flare.start_reduce_scatter.default:
            handle = next(
                (
                    leaf
                    for leaf in call.leaves
                    if isinstance(leaf, int) and leaf in moe_rs_handles
                ),
                None,
            )
            if handle is None:
                continue
            src_node = node.args[0][0]
            assert src_node.target is not torch.ops.aten.clone.default
            moe_rs_starts[handle] = (src_node, node.args[1][0])
        elif call.target is torch.ops.flare.join_reduce_scatter.default:
            out_node = node.args[1][0]
            for handle, (src_node, start_out) in moe_rs_starts.items():
                if start_out is out_node:
                    assert src_node in node.args[0]
                    moe_rs_joins[handle] = src_node
    assert set(moe_rs_starts) == moe_rs_handles
    assert set(moe_rs_joins) == moe_rs_handles

    # Guard #306 order_barrier anchoring on every anchored cr_mlp_0 / cr_mlp_1 start_reduce_scatter:
    # every layer's cr_mlp_0 (offset 6) and every non-last layer's cr_mlp_1 (offset 7) must feed
    # torch.ops.flare.order_barrier.default so Inductor cannot sink the RS launch to its join.
    anchored_handles = {
        layer_idx * 10 + 200 + offset
        for layer_idx in range(1, 1 + active_sharded_moe_layers)
        for offset in ((6, 7) if layer_idx < 3 else (6,))
    }
    order_barrier_reads = {
        inp
        for node, call in sc_nodes
        if call.target is torch.ops.flare.order_barrier.default
        for inp in node.args[0]
    }
    for handle in anchored_handles:
        _, start_out = moe_rs_starts[handle]
        assert start_out in order_barrier_reads, (
            f"anchored MoE reduce-scatter handle {handle} output did not feed flare.order_barrier"
        )

    add_out_nodes = [
        node for node, call in sc_nodes if call.target is torch.ops.aten.add.out
    ]
    if a4_routes:
        # Every active row-sharded MoE layer performs two direct row-local shared adds (half A + half B):
        # 2 active layers (layers 1, 2) for cache_only/single_row_tail -> 4 direct adds;
        # 3 active layers (layers 1, 2, 3) for full -> 6 direct adds.
        expected_adds = 2 * active_sharded_moe_layers
        assert len(add_out_nodes) == expected_adds
        # Every direct add must write into shared_*_sh (not mutate the RS output mlp_shard in-place).
        rs_outputs = {out for _, out in moe_rs_starts.values()}
        for add_node in add_out_nodes:
            reads, writes = add_node.args[0], add_node.args[1]
            assert len(reads) == 1 and len(writes) == 1
            assert reads[0] in rs_outputs
            assert writes[0] not in rs_outputs
        # No out-of-place aten.add.Tensor for expert sums in row-sharded layers.
        assert not any(
            node.target is torch.ops.aten.add.Tensor
            and isinstance(node.meta.get("val"), torch.Tensor)
            and node.meta["val"].shape == (dec.shard_tokens, dec.geometry.hidden_size)
            for node in module.graph.nodes
        )
    else:
        assert len(add_out_nodes) == 0


def test_qwen38_direct_helpers_parity_inductor_and_fallbacks():
    from torch._inductor import standalone_compile

    generator = torch.Generator().manual_seed(43)
    mlp_shard = torch.randn((8, 32), dtype=torch.bfloat16, generator=generator)
    proj = torch.randn((8, 32), dtype=torch.bfloat16, generator=generator)
    gate = torch.randn((8, 1), dtype=torch.bfloat16, generator=generator)

    # Direct write into freshly produced shared_shard preserves mlp_shard and matches out-of-place bit-for-bit.
    def direct_fn():
        shared = proj * torch.sigmoid(gate)
        return qwen38_decoder._add_local_shared_direct(mlp_shard, shared), mlp_shard

    module, calls = _trace_and_lower(direct_fn)
    sc_targets = [call.target for _, call in _storage_call_nodes(module, calls)]
    assert sc_targets == [torch.ops.aten.add.out]
    assert not any(
        node.target is torch.ops.flare.snapshot.default for node in module.graph.nodes
    )

    expected = mlp_shard + (proj * torch.sigmoid(gate))
    lowered_sum, lowered_mlp = _execute_lowered(module, calls)
    assert torch.equal(lowered_sum.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(lowered_mlp.view(torch.int16), mlp_shard.view(torch.int16))

    token = _INVOCATIONS.set(calls)
    try:
        compiled = standalone_compile(module, [], aot=True)
        compiled_sum, compiled_mlp = compiled()
    finally:
        _INVOCATIONS.reset(token)
    assert torch.equal(compiled_sum.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(compiled_mlp.view(torch.int16), mlp_shard.view(torch.int16))

    # Fallbacks: None, aliased tensor, and non-contiguous shared_shard stay safe.
    assert qwen38_decoder._add_local_shared_direct(mlp_shard, None) is mlp_shard
    same = mlp_shard.clone()
    same_sum = qwen38_decoder._add_local_shared_direct(same, same)
    assert same_sum is not same and torch.equal(same, mlp_shard)
    assert torch.equal(
        same_sum.view(torch.int16), (mlp_shard + mlp_shard).view(torch.int16)
    )
    non_contig = torch.randn((8, 64), dtype=torch.bfloat16, generator=generator)[:, ::2]
    assert not non_contig.is_contiguous()
    nc_sum = qwen38_decoder._add_local_shared_direct(mlp_shard, non_contig)
    assert torch.equal(
        nc_sum.view(torch.int16), (mlp_shard + non_contig).view(torch.int16)
    )


def test_pooled_add_then_copy_vs_direct_out_and_step5_fp32_precision_audit():
    """Verify pooled add-then-copy elimination and Step 5 FP32 accumulation precision constraints."""
    pool = GraphBufferPool("cpu", chunk_bytes=1 << 20).cursor()
    routed = pool.zeros((16, 64), torch.bfloat16)
    shared = pool.zeros((16, 64), torch.bfloat16)
    partial_bf16 = pool.zeros((16, 64), torch.bfloat16)
    output_bf16 = pool.zeros((16, 64), torch.bfloat16)

    def pooled_add_then_copy():
        partial_bf16.copy_(routed + shared)
        _opaque_reduce(partial_bf16, output_bf16)
        return output_bf16

    def pooled_direct_write():
        torch.add(routed, shared, out=partial_bf16)
        _opaque_reduce(partial_bf16, output_bf16)
        return output_bf16

    m_copy, calls_copy = _trace_and_lower(pooled_add_then_copy)
    m_dir, calls_dir = _trace_and_lower(pooled_direct_write)
    assert [c.target for c in calls_copy] == [
        torch.ops.aten.copy_.default,
        torch.ops.test_direct_expert_sum.opaque_reduce.default,
    ]
    assert [c.target for c in calls_dir] == [
        torch.ops.aten.add.out,
        torch.ops.test_direct_expert_sum.opaque_reduce.default,
    ]
    assert (
        sum(1 for n in m_copy.graph.nodes if n.target is torch.ops.aten.add.Tensor) == 1
    )
    assert (
        sum(1 for n in m_dir.graph.nodes if n.target is torch.ops.aten.add.Tensor) == 0
    )

    # Step 5 FP32 audit: torch.add(bf16, bf16, out=fp32) rounds in BF16 before widening,
    # violating Step 5's shared.float() + routed.float() FP32 accumulation contract.
    generator = torch.Generator().manual_seed(12345)
    a_bf16 = (torch.randn((64, 128), generator=generator) * 10.0).to(torch.bfloat16)
    b_bf16 = (torch.randn((64, 128), generator=generator) * 0.01).to(torch.bfloat16)
    ref_fp32 = a_bf16.float() + b_bf16.float()

    wrong_direct = torch.empty_like(ref_fp32)
    torch.add(a_bf16, b_bf16, out=wrong_direct)
    assert not torch.equal(wrong_direct.view(torch.int32), ref_fp32.view(torch.int32))
    assert torch.equal(
        wrong_direct.view(torch.int32), (a_bf16 + b_bf16).float().view(torch.int32)
    )

    # Meanwhile, torch.add(a.float(), b.float(), out=pooled_fp32) preserves FP32 parity but forces
    # two materialized FP32 cast buffers before opaque storage_call(aten.add.out).
    exact_direct = torch.empty_like(ref_fp32)
    torch.add(a_bf16.float(), b_bf16.float(), out=exact_direct)
    assert torch.equal(exact_direct.view(torch.int32), ref_fp32.view(torch.int32))

    partial_fp32 = pool.zeros((16, 64), torch.float32)
    output_fp32 = pool.zeros((16, 64), torch.float32)

    def step5_direct_fp32():
        torch.add(shared.float(), routed.float(), out=partial_fp32)
        _opaque_reduce(partial_fp32, output_fp32)
        return output_fp32

    m_s5, calls_s5 = _trace_and_lower(step5_direct_fp32)
    to_copies = [
        n
        for n in m_s5.graph.nodes
        if n.target is torch.ops.aten._to_copy.default
        and n.kwargs.get("dtype") == torch.float32
    ]
    assert len(to_copies) == 2
    assert calls_s5[0].target is torch.ops.aten.add.out
