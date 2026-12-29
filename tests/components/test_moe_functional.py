# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward-local route, expert, and asynchronous operand ownership."""

from types import SimpleNamespace
import weakref
import gc

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import block_fp8, expert_overlap, mlp, moe, moe_sm103


@pytest.mark.parametrize("shape", [(), (1,)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_slice_valid_tokens_device_offset(shape, dtype):
    live = torch.tensor([13], dtype=torch.int32)
    offset = torch.full(shape, 9, dtype=dtype)
    result = moe.slice_valid_tokens(live, offset, 8)
    torch.testing.assert_close(result, torch.tensor([4], dtype=torch.int32))
    result.zero_()
    torch.testing.assert_close(live, torch.tensor([13], dtype=torch.int32))
    torch.testing.assert_close(offset, torch.full(shape, 9, dtype=dtype))


@pytest.mark.parametrize("offset", [
    1.5, True, torch.tensor(1.5), torch.tensor([True]), torch.tensor([1], dtype=torch.int16),
    torch.empty(0, dtype=torch.int32), torch.tensor([1, 2]), torch.tensor([[1]]),
    torch.tensor([1]).to_sparse(), torch.empty((), device="meta", dtype=torch.int64),
])
def test_slice_valid_tokens_rejects_invalid_offset(offset):
    live = torch.tensor([7], dtype=torch.int32)
    with pytest.raises(ValueError, match="slice offset"):
        moe.slice_valid_tokens(live, offset, 8)
    torch.testing.assert_close(live, torch.tensor([7], dtype=torch.int32))


@pytest.mark.parametrize("live,offset,expected", [
    (2**32 + 5, 2**32, 5), (2**32, 0, 8),
    (-2**63, torch.tensor([2**63 - 1]), 0), (2**63 - 1, 2**63, 0),
    (0, torch.tensor([-5], dtype=torch.int32), 0),
    (3, torch.tensor([-5], dtype=torch.int32), 3),
    (0, torch.tensor([-2**63], dtype=torch.int64), 0),
    (5, torch.tensor(-2**63, dtype=torch.int64), 5),
])
def test_slice_valid_tokens_clamps_before_narrowing(live, offset, expected):
    original_offset = offset.clone() if isinstance(offset, torch.Tensor) else None
    result = moe.slice_valid_tokens(torch.tensor([live], dtype=torch.int64), offset, 8)
    torch.testing.assert_close(result, torch.tensor([expected], dtype=torch.int32))
    if original_offset is not None:
        torch.testing.assert_close(offset, original_offset)


@pytest.mark.parametrize("arena_owned", [False, True])
def test_scale_priming_drops_binding_templates_from_arena_owned_payload(arena_owned):
    from b12x._lib.quant.csf_blocks_tuning import _Binding

    references = {}

    class Decoder:
        def __init__(self, active):
            self.active = active

        def decode(self, ids, out13, out2):
            assert not ids.count_nonzero()
            out13.fill_(3)
            out2.fill_(5)

    class State:
        def bind(self, *, ids, out13, out2, scratch):
            binding = _Binding(Decoder(scratch), ids, out13, out2)
            references.update(ids=weakref.ref(ids), active=weakref.ref(scratch),
                out13=weakref.ref(out13), out2=weakref.ref(out2), binding=weakref.ref(binding))
            return binding

    workspace = moe.ScratchArena("cpu") if arena_owned else None
    w1_bs, w2_bs = torch.empty(8), torch.empty(4)
    experts = SimpleNamespace(
        num_experts=2,
        w1_blockscale=w1_bs,
        w2_blockscale=w2_bs,
        _impl=SimpleNamespace(w1_blockscale=w1_bs, w2_blockscale=w2_bs),
    )
    del w1_bs, w2_bs
    call = moe._prepare_scale_expansion(State(), ids=torch.ones((3, 2), dtype=torch.int32),
        experts=experts, workspace=workspace)
    call.invoke()
    assert experts._impl.w1_blockscale.eq(3).all()
    assert experts._impl.w2_blockscale.eq(5).all()
    retained_owners = tuple(call.owners)
    del call, experts
    gc.collect()
    if arena_owned:
        assert retained_owners == (workspace,)
        assert all(reference() is None for reference in references.values())
    else:
        assert all(reference() is not None for reference in references.values())
    del retained_owners
    gc.collect()
    assert all(reference() is None for reference in references.values())


@pytest.mark.parametrize("counts", [False, True])
@pytest.mark.parametrize("prime", (False, True, None))
def test_router_returns_local_routes_and_requires_declared_metadata(monkeypatch, counts, prime):
    declarations = []
    monkeypatch.setattr(moe.fused_moe, "plan_route_topk", lambda query: SimpleNamespace(
        query=query, request=lambda **kwargs: SimpleNamespace(**kwargs)))
    logits = torch.zeros((3, 8))
    templates = moe.RouterScratch.allocate(3, "cpu", experts=8, top_k=2)
    live = torch.tensor([2], dtype=torch.int32) if counts else None
    session = SimpleNamespace(prepare=declarations.extend)
    if prime is not None:
        session.prime = prime
    owner = moe.PreparedRouter(logits, templates, session=session, name="route", num_valid_tokens=live)
    old_logits, old_ids = weakref.ref(logits), weakref.ref(templates.ids)
    owner.functional(session=None)
    retained_owners = declarations.pop().prepare_call(None).owners
    if prime is False:
        assert not retained_owners
        del logits, templates
        assert old_logits() is None and old_ids() is None
    else:
        assert retained_owners == (logits, templates)
    seen = []
    def route(plan, logits, selected, ids, weights, **options):
        seen.append((selected, ids, weights, options))
        ids.fill_(1)
        weights.fill_(0.5)
        selected.fill_(2)
    monkeypatch.setattr(moe.fused_moe, "route_topk", route)
    runtime = torch.ones((3, 8))
    live = torch.tensor([1], dtype=torch.int32)
    options = {"num_valid_tokens": live} if counts else {}
    first, second = owner(runtime, **options), owner(runtime, **options)
    assert first.ids.tolist() == [[1, 1]] * 3
    assert second.ids.data_ptr() != first.ids.data_ptr()
    assert owner.scratch is owner.logits is None
    if counts:
        assert seen[-1][-1]["num_valid_tokens"] is live
        with pytest.raises(ValueError, match="requires num_valid_tokens"):
            owner(runtime)


def _expert_owner(grouped=False):
    owner = moe.PreparedRoutedExperts.__new__(moe.PreparedRoutedExperts)
    owner.output = owner.source = owner.output_source = None
    owner.output_layout = ((2, 3, 8), (24, 8, 1), torch.bfloat16) if grouped else ((2, 8), (8, 1), torch.bfloat16)
    owner.workspace_nbytes = 256
    owner.scale_inputs, owner.scale_layouts = [], ()
    owner.integrated_routing, owner.grouped_output = False, grouped
    owner.num_experts, owner.precision = 16, {"a4_prefill": False}
    owner.plan = SimpleNamespace(handle=1)
    return owner


@pytest.mark.parametrize("grouped", [False, True])
def test_expert_lowering_exposes_local_output_and_workspace(grouped):
    owner = _expert_owner(grouped)
    source = torch.ones((2, 8), dtype=torch.bfloat16)
    ids = torch.zeros((2, 3), dtype=torch.int32)
    weights = torch.ones((2, 3))
    def forward(source, ids, weights):
        output = owner(source, ids, weights)
        return output.values if grouped else output
    graph = make_fx(forward, tracing_mode="fake")(source, ids, weights)
    calls = [node for node in graph.graph.nodes if node.target == torch.ops.b12x.prepared_moe_out.default]
    assert len(calls) == 1
    assert calls[0].args[3].target == torch.ops.aten.empty_strided.default
    assert calls[0].args[4].target == torch.ops.aten.empty.memory_format
    assert owner.output is owner.source is None


def test_overlap_pending_retains_branch_operands_until_join(monkeypatch):
    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.outputs = None
    owner.output_layouts = tuple(((2, 8), (8, 1), torch.bfloat16) for _ in range(4))
    owner.workspace_nbytes = 256
    owner.encoded_layouts = [((2, 8), torch.float8_e4m3fn), ((2, 1), torch.float32)]
    owner.weights, owner.scales, owner.gains, owner.activation_scales, owner.scale_kinds = [], [], [], [], []
    owner.plans, owner.encoding_offsets, owner.quantizers = [], [], []
    owner.activation, owner.limit, owner.round_silu = "swiglu", float("inf"), True
    owner.stream_handle, owner.launch_order = 1, 0
    def record_operands(op, captured):
        names = [arg.name for arg in op.default._schema.arguments]
        return lambda *args: captured.update(zip(names, args, strict=True))

    start, join = {}, {}
    monkeypatch.setattr(expert_overlap, "_start_shared_expert", record_operands(torch.ops.flare.start_shared_expert, start))
    monkeypatch.setattr(expert_overlap, "_join_shared_expert", record_operands(torch.ops.flare.join_shared_expert, join))
    source = torch.ones((2, 8), dtype=torch.bfloat16)
    pending = owner.start(source)
    result = owner.finish(pending, torch.zeros_like(source))
    assert result is pending.outputs[2] and pending.gate is pending.outputs[3]
    assert start["source"] is join["source"] is source
    assert start["activation_scales"] is join["activation_scales"] is owner.activation_scales
    assert start["outputs"] is join["outputs"] is pending.outputs
    assert start["workspace"] is join["workspace"] is pending.workspace
    assert start["encoded"] is join["encoded"] is pending.encoded
    assert owner.outputs is None


def test_sm103_staging_returns_explicit_rows_for_each_invocation(monkeypatch):
    owner = moe_sm103.Sm103RoutedExperts.__new__(moe_sm103.Sm103RoutedExperts)
    owner.output = None
    owner.plan = SimpleNamespace(handle=1, query=SimpleNamespace(routed_inputs=False, integrated_routing=False), contract=moe_sm103.TRTLLM_CONTRACT)
    owner.workspace_nbytes = 128
    owner.buffer_layouts = (((1,), torch.int32),) * 17
    layouts = list(owner.buffer_layouts)
    layouts[1], layouts[13], layouts[16] = ((6,), torch.int32), ((8, 8), torch.bfloat16), ((2, 0), torch.bfloat16)
    owner.buffer_layouts = tuple(layouts)
    seen = []
    monkeypatch.setattr(moe_sm103, "_experts_out", lambda *args: seen.append(args))
    monkeypatch.setattr(moe_sm103, "_reduce_rows", lambda *args: seen.append(args))
    source = torch.ones((2, 8), dtype=torch.bfloat16)
    ids, weights = torch.zeros((2, 3), dtype=torch.int32), torch.ones((2, 3))
    first, second = owner.stage_rows(source, ids, weights), owner.stage_rows(source, ids, weights)
    assert seen[0][3] is first.buffers[16]
    assert first.rows.data_ptr() != second.rows.data_ptr()
    assert first.permutation.data_ptr() != second.permutation.data_ptr()
    shared = torch.zeros_like(source)
    result = owner.reduce(shared, staged=first)
    assert seen[-1][:4] == (first.rows, first.permutation, weights, shared)
    assert seen[-1][4] is result


def test_integrated_expert_lowering_exposes_mutable_routes_and_scale_planes():
    owner = _expert_owner()
    owner.integrated_routing = True
    owner.scale_layouts = (((32,), (1,), torch.uint8), ((16,), (1,), torch.uint8),
                           ((8,), (1,), torch.int32))
    owner.router = SimpleNamespace(runtime_options=lambda **options: options)
    source = torch.ones((2, 8), dtype=torch.bfloat16)
    ids, weights, selected = torch.zeros((2, 3), dtype=torch.int32), torch.ones((2, 3)), torch.zeros((2, 3))
    logits, count = torch.ones((2, 16)), torch.tensor([1], dtype=torch.int32)
    def forward(source, ids, weights, selected, logits, count):
        return owner(source, ids, weights, selected_logits=selected, router_logits=logits,
                     num_valid_tokens=count)
    graph = make_fx(forward, tracing_mode="fake")(source, ids, weights, selected, logits, count)
    call = next(node for node in graph.graph.nodes
                if node.target == torch.ops.b12x.prepared_routed_moe_out.default)
    inputs = [node for node in graph.graph.nodes if node.op == "placeholder"]
    assert call.args[2:5] == (inputs[3], inputs[2], inputs[1])
    assert len(call.args[8]) == 3
    assert all(node.target == torch.ops.aten.empty_strided.default for node in call.args[8])


def test_block_fp8_lowering_exposes_quantization_output_and_workspace():
    plan = SimpleNamespace(component_id="block_fp8", handle=1)
    source = torch.ones((2, 128), dtype=torch.bfloat16)
    values, scales = torch.ones((128, 128), dtype=torch.float8_e4m3fn), torch.ones((1, 1))
    graph = make_fx(lambda source, values, scales:
        block_fp8._project(source, values, scales, plan, workspace_nbytes=512),
        tracing_mode="fake")(source, values, scales)
    quantize = next(node for node in graph.graph.nodes
                    if node.target == torch.ops.flare.block_fp8_quantize_out.default)
    project = next(node for node in graph.graph.nodes
                   if node.target == torch.ops.flare.block_fp8_projection_out.default)
    assert project.args[:2] == quantize.args[1:]
    assert project.args[4].target == project.args[5].target == torch.ops.aten.empty.memory_format


@pytest.mark.parametrize("activation", ["relu2", "silu"])
def test_ungated_functional_mlp_preserves_bf16_rounding(activation):
    class Projection:
        def __init__(self, weight):
            self.weight = weight
            self.output = torch.empty((2, weight.shape[0]), dtype=torch.bfloat16)

        def functional(self, *, session):
            self.output = None
            return self

        def __call__(self, source):
            result = source @ self.weight.T
            return result if self.output is None else self.output.copy_(result)

    owner = mlp.PreparedUngatedMLP.__new__(mlp.PreparedUngatedMLP)
    owner.activation = activation
    owner.intermediate = torch.empty((2, 16), dtype=torch.bfloat16)
    owner.up_projection = Projection(torch.randn((16, 8), dtype=torch.bfloat16))
    owner.down_projection = Projection(torch.randn((8, 16), dtype=torch.bfloat16))
    source = torch.randn((2, 8), dtype=torch.bfloat16)
    expected = owner(source).clone()
    intermediate = weakref.ref(owner.intermediate)
    owner.functional(session=None)
    assert intermediate() is None
    torch.testing.assert_close(owner(source), expected, atol=0, rtol=0)


def test_overlap_binding_finalizers_can_run_repeatedly(monkeypatch):
    class Arena(expert_overlap.ScratchArena):
        def __init__(self):
            pass

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=1)

        def register_parallel(self, *plans):
            pass

        def views(self, *layouts):
            return tuple(torch.empty(shape, dtype=dtype) for shape, dtype in layouts)

    class Projection:
        def __init__(self):
            self.weight = torch.ones((8, 8), dtype=torch.bfloat16)
            self.bias = None
            self.output = torch.empty((2, 8), dtype=torch.bfloat16)
            self.plan = SimpleNamespace(handle=1,
                memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64))
            self.workspace_nbytes = 64

        def functional(self, *, session):
            self.output = None
            return self

    callbacks = []
    monkeypatch.setattr(expert_overlap, "register_finalizer",
                        lambda session, callback, **kwargs: callbacks.append(callback))
    mlp_owner = SimpleNamespace(up_projection=Projection(), down_projection=Projection(),
        intermediate=torch.empty((2, 8), dtype=torch.bfloat16),
        activation_plan=SimpleNamespace(handle=2), functional=lambda **kwargs: None)
    owner = expert_overlap.ConcurrentSharedExpert(mlp_owner, session=None,
        parallel_plans=(mlp_owner.up_projection.plan,), workspace=Arena()).functional(session=None)
    for _ in range(2):
        for callback in callbacks:
            callback()
        assert owner.workspace is owner.arena is owner.parallel_plans is None


@pytest.mark.parametrize("sm103", [False, True])
def test_standalone_experts_release_refreshed_arena_binding(sm103):
    arena = expert_overlap.ScratchArena("cpu")
    arena.reserve(256)
    owner = (moe_sm103.Sm103RoutedExperts.__new__(moe_sm103.Sm103RoutedExperts)
             if sm103 else _expert_owner())
    owner.output = torch.empty((2, 8), dtype=torch.bfloat16)
    owner.output_source = owner.source = owner.output
    owner.preparation_arena, owner.router, owner.route_inputs = arena, None, {}
    if sm103:
        binding = SimpleNamespace(state=SimpleNamespace(buffer_layouts=(), scratch_bytes=lambda: 64))
    else:
        from b12x.moe.fused_moe import release_weight_views

        impl = SimpleNamespace(w1_fp4=torch.empty(0), w2_fp4=torch.empty(0), nvfp4_csf=None)
        owner.experts = SimpleNamespace(
            _impl=impl,
            has_csf_blocks=False,
            release_weight_views=lambda: release_weight_views(impl),
        )
        owner.plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=64),))
        binding = SimpleNamespace(experts=impl)
    def bind():
        owner.binding, owner.scratch = binding, arena.tensor[:64]
    bind()
    arena.register_finalizer(bind)
    owner.functional(session=None)
    arena.finalize()
    arena.freeze()
    arena.release_preparation()
    assert owner.binding is owner.scratch is owner.preparation_arena is None
    assert arena.nbytes == 0


def test_record_routed_expert_tensors_resolves_trellis_lut_device(monkeypatch):
    import b12x.quantization as b12x_quant
    from b12x.moe.fused_moe import PreparedExperts
    from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights

    recorded = []
    queried_devices = []
    direct_lut = torch.arange(4, dtype=torch.uint8)
    value_lut = torch.arange(4, dtype=torch.float16)

    monkeypatch.setattr(moe, "record_numeric_tensor", recorded.append)
    monkeypatch.setattr(
        b12x_quant,
        "lut_e4m3_direct_table_resident",
        lambda dev: (queried_devices.append(("direct", torch.device(dev))), direct_lut)[1],
    )
    monkeypatch.setattr(
        b12x_quant,
        "lut_e4m3_value_table_resident",
        lambda dev: (queried_devices.append(("value", torch.device(dev))), value_lut)[1],
    )

    def _make_impl(dev):
        impl = object.__new__(B12XFP4ExpertWeights)
        for k, v in (
            ("w1_fp4", torch.empty((1,), dtype=torch.uint8, device=dev)),
            ("w2_fp4", torch.empty((1,), dtype=torch.uint8, device=dev)),
            ("w1_blockscale", None),
            ("w2_blockscale", None),
            ("w1_alphas", None),
            ("w2_alphas", None),
            ("a1_gscale", None),
            ("a2_gscale", None),
            ("nvfp4_csf", None),
            ("representation", SimpleNamespace(value=SimpleNamespace(trellis=object()))),
        ):
            object.__setattr__(impl, k, v)
        return impl

    # 1. PreparedExperts wrapping B12XFP4ExpertWeights (real Trellis/EXL3 export path).
    impl_cpu = _make_impl("cpu")
    assert not hasattr(impl_cpu, "device")
    wrapped = object.__new__(PreparedExperts)
    object.__setattr__(wrapped, "_impl", impl_cpu)
    moe.record_routed_expert_tensors(wrapped)
    assert queried_devices == [("direct", torch.device("cpu")), ("value", torch.device("cpu"))]
    assert any(t is direct_lut for t in recorded) and any(t is value_lut for t in recorded)

    # 2. Raw B12XFP4ExpertWeights passed directly (no wrapper .device attribute).
    recorded.clear()
    queried_devices.clear()
    moe.record_routed_expert_tensors(impl_cpu)
    assert queried_devices == [("direct", torch.device("cpu")), ("value", torch.device("cpu"))]
    assert any(t is direct_lut for t in recorded) and any(t is value_lut for t in recorded)

    # 3. Meta-device experts must not query resident LUT tables.
    recorded.clear()
    queried_devices.clear()
    impl_meta = _make_impl("meta")
    wrapped_meta = object.__new__(PreparedExperts)
    object.__setattr__(wrapped_meta, "_impl", impl_meta)
    moe.record_routed_expert_tensors(wrapped_meta)
    assert queried_devices == []
    assert recorded == []


class _FakeOverlapArena(expert_overlap.ScratchArena):
    def __init__(self, stream_handle: int = 1234):
        self._stream_handle = stream_handle

    @property
    def auxiliary_stream(self):
        return SimpleNamespace(cuda_stream=self._stream_handle)

    def register_parallel(self, *plans):
        pass

    def views(self, *layouts):
        return tuple(torch.empty(shape, dtype=dtype) for shape, dtype in layouts)


class _FakeOverlapProjection:
    def __init__(self, handle: int):
        self.weight = torch.ones((8, 8), dtype=torch.bfloat16)
        self.bias = None
        self.output = torch.empty((2, 8), dtype=torch.bfloat16)
        self.plan = SimpleNamespace(
            handle=handle,
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64),
        )
        self.workspace_nbytes = 64

    def functional(self, *, session):
        self.output = None
        return self


def _make_functional_concurrent_shared(
    monkeypatch,
    *,
    defer_launch: bool = False,
    split_down: bool = False,
    stream_handle: int = 1234,
    plan_handles: tuple[int, int, int] = (11, 12, 13),
):
    callbacks = []
    monkeypatch.setattr(
        expert_overlap,
        "register_finalizer",
        lambda session, callback, **kwargs: callbacks.append(callback),
    )
    up_proj = _FakeOverlapProjection(plan_handles[0])
    down_proj = _FakeOverlapProjection(plan_handles[1])
    mlp_owner = SimpleNamespace(
        up_projection=up_proj,
        down_projection=down_proj,
        intermediate=torch.empty((2, 8), dtype=torch.bfloat16),
        activation_plan=SimpleNamespace(handle=plan_handles[2]),
        functional=lambda **kwargs: None,
    )
    owner = expert_overlap.ConcurrentSharedExpert(
        mlp_owner,
        session=None,
        parallel_plans=(up_proj.plan,),
        workspace=_FakeOverlapArena(stream_handle),
        defer_launch=defer_launch,
        split_down=split_down,
    ).functional(session=None)
    for callback in callbacks:
        callback()
    return owner


class _AOTReleasePreinitModule:
    def __init__(self, shared):
        self.shared = shared

    def __call__(self):
        source = torch.zeros((2, 8), dtype=torch.bfloat16)
        pending = self.shared.start(source)
        return self.shared.release_preinit(pending, pending.outputs[2])


class _AOTStartFinishModule:
    def __init__(self, shared):
        self.shared = shared

    def __call__(self):
        source = torch.zeros((2, 8), dtype=torch.bfloat16)
        pending = self.shared.start(source)
        routed = torch.zeros((2, 8), dtype=torch.bfloat16)
        return self.shared.finish(pending, routed)


class _AOTDeferLaunchReadModule:
    def __init__(self, shared):
        self.shared = shared

    def __call__(self):
        x = torch.zeros((2, 8), dtype=torch.bfloat16)
        if self.shared.defer_launch:
            return x + 1
        return x


def test_overlap_release_preinit_launch_order_and_symint_contracts(monkeypatch):
    """release_preinit and defer_launch preserve fail-closed checks without guarding on SymInt launch_order."""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    released = []
    monkeypatch.setattr(
        expert_overlap,
        "_release_shared_expert_preinit",
        lambda *args: released.append(args),
    )

    def _make_pending():
        buf = torch.zeros((2, 8), dtype=torch.bfloat16)
        return expert_overlap.PendingSharedExpert(
            source=buf,
            outputs=[buf.clone(), buf.clone(), buf],
            workspace=torch.zeros(64, dtype=torch.uint8),
            encoded=[],
            external_encoded=[],
        )

    # 1. __init__ rejects mutually exclusive defer_launch=True and split_down=True.
    with pytest.raises(ValueError, match="mutually exclusive"):
        _make_functional_concurrent_shared(monkeypatch, defer_launch=True, split_down=True)

    # 2. Default mode (defer_launch=False, split_down=False) allows release_preinit.
    normal = _make_functional_concurrent_shared(monkeypatch)
    assert normal._defer_launch is False
    assert normal._split_down is False
    assert normal.defer_launch is False
    assert normal.launch_order == 0
    pending = _make_pending()
    assert normal.release_preinit(pending, pending.outputs[2]) is pending.outputs[2]
    assert len(released) == 1

    # 3. defer_launch=True and split_down=True fail closed both eagerly and while compiling.
    deferred = _make_functional_concurrent_shared(monkeypatch, defer_launch=True)
    assert deferred._defer_launch is True
    assert deferred._split_down is False
    assert deferred.defer_launch is True
    assert deferred.launch_order == 1

    split = _make_functional_concurrent_shared(monkeypatch, split_down=True)
    assert split._defer_launch is False
    assert split._split_down is True
    assert split.defer_launch is False
    assert split.launch_order == 2

    for bad in (deferred, split):
        p = _make_pending()
        with pytest.raises(ValueError, match="release_preinit cannot be used"):
            bad.release_preinit(p, p.outputs[2])
        with monkeypatch.context() as mp:
            mp.setattr(torch.compiler, "is_compiling", lambda: True)
            with pytest.raises(ValueError, match="release_preinit cannot be used"):
                bad.release_preinit(p, p.outputs[2])

    # 4. Mutating defer_launch via the property setter keeps _defer_launch, _split_down, and launch_order consistent.
    split.defer_launch = True
    assert split._defer_launch is True
    assert split._split_down is False
    assert split.launch_order == 1
    p = _make_pending()
    with pytest.raises(ValueError, match="release_preinit cannot be used"):
        split.release_preinit(p, p.outputs[2])

    split.defer_launch = False
    assert split._defer_launch is False
    assert split._split_down is False
    assert split.launch_order == 0
    assert split.release_preinit(p, p.outputs[2]) is p.outputs[2]

    normal.defer_launch = True
    assert normal._defer_launch is True
    assert normal._split_down is False
    assert normal.launch_order == 1
    with pytest.raises(ValueError, match="release_preinit cannot be used"):
        normal.release_preinit(p, p.outputs[2])
    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(ValueError, match="release_preinit cannot be used"):
            normal.release_preinit(p, p.outputs[2])

    # 5. Direct eager mutation of launch_order or a SimpleNamespace stub with only launch_order still fails closed.
    manual = _make_functional_concurrent_shared(monkeypatch)
    for bad_order in (1, 2):
        manual.launch_order = bad_order
        with pytest.raises(ValueError, match="release_preinit cannot be used"):
            manual.release_preinit(p, p.outputs[2])
        stub = SimpleNamespace(outputs=None, launch_order=bad_order)
        with pytest.raises(ValueError, match="release_preinit cannot be used"):
            expert_overlap.ConcurrentSharedExpert.release_preinit(stub, p, p.outputs[2])

    # 6. While compiling or with an unbacked SymInt launch_order, release_preinit and defer_launch do not
    #    inspect launch_order when _defer_launch/_split_down are false, while still failing when either flag is true.
    class _NoLaunchOrderRead(expert_overlap.ConcurrentSharedExpert):
        @property
        def launch_order(self):
            raise AssertionError("must not inspect launch_order while compiling or when _defer_launch is set")

    no_read = _NoLaunchOrderRead.__new__(_NoLaunchOrderRead)
    no_read.outputs = None
    no_read._defer_launch = False
    no_read._split_down = False
    assert no_read.defer_launch is False
    no_read._defer_launch = True
    assert no_read.defer_launch is True
    no_read._defer_launch = False

    with monkeypatch.context() as mp:
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        assert no_read.release_preinit(p, p.outputs[2]) is p.outputs[2]

    # Instance constructed via __new__ without _defer_launch falls back to launch_order == 1.
    legacy = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    legacy.launch_order = 1
    assert legacy.defer_launch is True
    legacy.launch_order = 2
    assert legacy.defer_launch is False

    # Synthetic eager unbacked SymInt launch_order succeeds when flags are false and fails closed when true.
    sym_order = ShapeEnv().create_unbacked_symint()
    assert isinstance(sym_order, torch.SymInt)
    sym_owner = _make_functional_concurrent_shared(monkeypatch)
    sym_owner.launch_order = sym_order
    assert sym_owner.release_preinit(p, p.outputs[2]) is p.outputs[2]

    sym_owner._defer_launch = True
    with pytest.raises(ValueError, match="release_preinit cannot be used"):
        sym_owner.release_preinit(p, p.outputs[2])
    sym_owner._defer_launch = False
    sym_owner._split_down = True
    with pytest.raises(ValueError, match="release_preinit cannot be used"):
        sym_owner.release_preinit(p, p.outputs[2])


def test_overlap_release_preinit_survives_ignition_aot_unbacked_launch_order(monkeypatch):
    """Real ignition aot_forward marks launch_order as an unbacked SymInt while preserving BoundForward rebinding."""
    from ignition.preparation.aot import BoundForward, aot_forward

    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.cuda_stream = handle
            self.device = device

        def wait_stream(self, _other):
            pass

    observed_runs: list[tuple[int, list[int], list[int], int]] = []

    def _record_run(
        source,
        weights,
        scales,
        gains,
        activation_scales,
        scale_kinds,
        outputs,
        workspace,
        plans,
        activation,
        limit,
        round_silu,
        auxiliary,
        encoded,
        encoding_offsets,
        quantizers,
        **kwargs,
    ):
        observed_runs.append((auxiliary.cuda_stream, list(plans), list(quantizers), int(kwargs.get("phase", 0))))

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: _FakeStream(handle, device))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(expert_overlap, "_run_shared_expert", _record_run)

    # 1. release_preinit compiles cleanly under real aot_forward when defer_launch=False, split_down=False.
    compile_owner = _make_functional_concurrent_shared(
        monkeypatch, stream_handle=1234, plan_handles=(11, 12, 13)
    )
    artifact = aot_forward(_AOTReleasePreinitModule(compile_owner))
    assert artifact is not None

    # Rebind to a distinct live owner with different stream_handle and plans; executes without BindingMismatch.
    live_owner = _make_functional_concurrent_shared(
        monkeypatch, stream_handle=5678, plan_handles=(41, 42, 43)
    )
    bound = BoundForward(artifact, _AOTReleasePreinitModule(live_owner), cache_hit=True)
    out = bound()
    assert out.shape == (2, 8)
    assert observed_runs == [(5678, [41, 42, 43], [0, 0], 0)]

    # Rebinding the release_preinit artifact to defer_launch=True or split_down=True fails closed on guards.
    live_deferred = _make_functional_concurrent_shared(
        monkeypatch, defer_launch=True, stream_handle=9012, plan_handles=(51, 52, 53)
    )
    with pytest.raises(RuntimeError, match=r"(?s)GuardManager check failed.*_defer_launch"):
        BoundForward(artifact, _AOTReleasePreinitModule(live_deferred), cache_hit=True)()

    live_split = _make_functional_concurrent_shared(
        monkeypatch, split_down=True, stream_handle=9013, plan_handles=(61, 62, 63)
    )
    with pytest.raises(RuntimeError, match=r"(?s)GuardManager check failed.*_split_down"):
        BoundForward(artifact, _AOTReleasePreinitModule(live_split), cache_hit=True)()

    # 2. Compiling release_preinit directly with defer_launch=True or split_down=True fails closed at trace time.
    for bad_owner in (live_deferred, live_split):
        with pytest.raises(Exception, match="release_preinit cannot be used") as exc_info:
            aot_forward(_AOTReleasePreinitModule(bad_owner))
        assert not isinstance(exc_info.value, torch._dynamo.exc.UserError)

    # 3. start() + finish() keeps a single compiled artifact shared across launch_order in (0, 1, 2).
    observed_runs.clear()
    sf_artifact = aot_forward(_AOTStartFinishModule(compile_owner))
    assert sf_artifact is not None
    for live, expected in (
        (live_owner, [(5678, [41, 42, 43], [0, 0], 0)]),
        (live_deferred, [(9012, [51, 52, 53], [0, 0], 0)]),
        (live_split, [(9013, [61, 62, 63], [0, 0], 1), (9013, [61, 62, 63], [0, 0], 2)]),
    ):
        observed_runs.clear()
        res = BoundForward(sf_artifact, _AOTStartFinishModule(live), cache_hit=True)()
        assert res.shape == (2, 8)
        assert observed_runs == expected

    # 4. Reading defer_launch under aot_forward does not touch unbacked launch_order when _defer_launch is set.
    dl_artifact = aot_forward(_AOTDeferLaunchReadModule(compile_owner))
    assert dl_artifact is not None
    dl_split_out = BoundForward(dl_artifact, _AOTDeferLaunchReadModule(live_split), cache_hit=True)()
    assert torch.equal(dl_split_out, torch.zeros((2, 8), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match=r"(?s)GuardManager check failed.*_defer_launch"):
        BoundForward(dl_artifact, _AOTDeferLaunchReadModule(live_deferred), cache_hit=True)()
