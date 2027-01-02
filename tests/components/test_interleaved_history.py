"""Storage, graph dependencies and byte transfers for interleaved history."""

import os

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import interleaved_history as ih
from hyperflare_recipes.components.interleaved_history import validate_history


def operands(world=16, dtype=torch.uint8, device="cpu"):
    cache = torch.empty((2, 128, 576), dtype=dtype, device=device)
    return [cache, cache.new_zeros(2, dtype=torch.int32), cache.new_zeros(1, dtype=torch.int64),
            cache.new_zeros(1, dtype=torch.int64), cache.new_empty((256, 576), dtype=torch.uint8),
            cache.new_zeros(world, dtype=torch.int64), cache.new_empty((world * 256, 576)),
            tuple(cache.new_zeros((1, 8), dtype=torch.bfloat16) for _ in range(4))]


def _prepare(values):
    return ih.PreparedInterleavedHistory(*values, runtime=None, session=None, coordinator=None, name="history")


def test_history_transfer_accepts_independent_caller_storage():
    values = operands()
    validate_history(*values)
    values[0] = values[0].view(torch.float8_e4m3fn)
    values[6] = values[6].view(torch.float8_e4m3fn)
    validate_history(*values)


def test_history_transfer_validates_worker_metadata_aliases():
    from ignition.preparation.forward_metadata import dumps, loads

    values = loads(dumps(operands()))
    validate_history(*values)
    assert all(value.fake_mode is not None for value in values[:7])
    values[4] = values[0].view(256, 576)
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


def test_history_transfer_rejects_cache_overlapping_output():
    values = operands()
    cache, output = values[0], values[6]
    backing = cache.new_empty(cache.numel() + output.numel() - 4)
    values[0] = backing[:cache.numel()].view_as(cache)
    values[6] = backing[-output.numel():].view_as(output)
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


def test_history_transfer_rejects_misaligned_record_storage():
    values = operands()
    values[0] = torch.empty(values[0].numel() + 1, dtype=torch.uint8)[1:].view_as(values[0])
    with pytest.raises(ValueError, match="word-aligned"):
        validate_history(*values)


@pytest.mark.parametrize("field", [0, 4, 6, 7])
def test_history_transfer_rejects_aliases(field):
    values = operands()
    if field == 0:
        values[4] = values[0].view(256, 576)
    elif field == 4:
        values[4] = values[6][:256]
    elif field == 6:
        values[6] = values[4].expand(16, -1, -1).reshape(4096, 576)
        values[4] = values[6][:256]
    else:
        values[7] = (values[7][0],) * 4
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


@pytest.mark.parametrize("field,value", [(1, torch.zeros(1, dtype=torch.int32)),
    (2, torch.zeros(1, dtype=torch.int32)), (3, torch.zeros(2, dtype=torch.int64)),
    (5, torch.zeros((2, 8), dtype=torch.int64)), (7, (torch.zeros((1, 8)),) * 4)])
def test_history_transfer_rejects_invalid_metadata(field, value):
    values = operands()
    values[field] = value
    with pytest.raises((ValueError, TypeError)):
        validate_history(*values)


@pytest.mark.parametrize("field", range(8),
                         ids=["cache", "table", "end", "rank", "stage", "addresses", "output", "signals"])
def test_rejects_unaligned_foreign_buffer_with_zero_storage_offset(field):
    values = operands()
    target = values[7][0] if field == 7 else values[field]
    unaligned = torch.frombuffer(bytearray(target.nbytes + 1), dtype=target.dtype, count=target.numel(), offset=1)
    required = 4 if target.dtype in (torch.uint8, torch.float8_e4m3fn) else target.element_size()
    assert unaligned.storage_offset() == 0 and unaligned.data_ptr() % required
    replacement = unaligned.view_as(target)
    values[field] = (replacement, *values[7][1:]) if field == 7 else replacement
    expected = "word-aligned" if field in (0, 4, 6) else "naturally aligned"
    with pytest.raises(ValueError, match=expected):
        validate_history(*values)


@pytest.mark.parametrize("field", range(8))
@pytest.mark.parametrize("invalid", [None, torch.empty(0).to_sparse()])
def test_rejects_non_tensor_and_non_strided_operands(field, invalid):
    values = operands()
    values[field] = invalid if field != 7 else (*values[7][:3], invalid)
    with pytest.raises((TypeError, ValueError), match="tensors"):
        validate_history(*values)


@pytest.mark.parametrize("signals", [None, (), [None] * 3, torch.empty(4, 1, 8),
                                     [torch.empty((1, 8), dtype=torch.bfloat16, device="meta")] * 4,
                                     [torch.empty((1, 16), dtype=torch.bfloat16)[:, ::2]] * 4])
def test_rejects_invalid_signal_rows(signals):
    values = operands()
    values[7] = signals
    with pytest.raises(ValueError, match="signal|contiguous"):
        validate_history(*values)


@pytest.mark.parametrize("source", [1, 2, 3, 5], ids=["table", "end", "rank", "addresses"])
@pytest.mark.parametrize("destination", range(6), ids=["stage", "output", "packed", "ready", "copied", "completed"])
def test_rejects_metadata_overlapping_a_destination_across_foreign_storages(source, destination):
    values = operands()
    writes = [values[4], values[6], *values[7]]
    dst, src = writes[destination], values[source]
    backing = bytearray(dst.nbytes + src.nbytes)
    writes[destination] = torch.frombuffer(backing, dtype=dst.dtype, count=dst.numel()).view_as(dst)
    values[source] = torch.frombuffer(backing, dtype=src.dtype, count=src.numel(), offset=dst.nbytes - 8)
    values[4], values[6], values[7] = writes[0], writes[1], writes[2:]
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


@pytest.mark.parametrize("kind", ["cpu", "meta", "functional", "aot"])
def test_disjoint_spans_and_read_only_aliases(kind):
    def check(values):
        values[2] = values[3] = values[5][:1]
        rows = values[7][0].new_empty((4, 8))
        values[7] = [rows[i:i + 1] for i in range(4)]
        validate_history(*values)
        values[1] = values[7][3].view(torch.int32).flatten()[:2]
        with pytest.raises(ValueError, match="overlap"):
            validate_history(*values)

    if kind == "functional":
        torch.func.functionalize(check)(operands())
    elif kind == "aot":
        from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

        values = operands()
        with FunctionalTensorMode():
            check(torch.utils._pytree.tree_map(FunctionalTensor.to_functional, values))
    else:
        check(operands(device=kind))


def test_fixed_and_functional_calls_require_distinct_arguments_and_cuda():
    values = operands()
    table, end = values[1:3]
    history = _prepare(values)
    for args in ((table, None), (None, end), (table, end)):
        with pytest.raises(ValueError, match="fixed"):
            history(*args)
    with pytest.raises(ValueError, match="CUDA"):
        history()
    assert history.functional() is history
    assert history.functional() is history
    for args in ((), (table,), (None, end)):
        with pytest.raises(ValueError, match="both table and end"):
            history(*args)
    with pytest.raises(ValueError, match="CUDA"):
        history(table, end)


@pytest.mark.parametrize("case", ["real_vs_fake", "distinct_fake_modes"])
def test_rejects_mixed_fake_tensor_modes_before_allocating(monkeypatch, case):
    mode_a, mode_b = FakeTensorMode(), FakeTensorMode()
    if case == "real_vs_fake":
        base = operands(4)
        with mode_a:
            other = operands(4)
    else:
        with mode_a:
            base = operands(4, device="cuda:0")
        with mode_b:
            other = operands(4, device="cuda:0")

    mixed = list(base)
    mixed[1] = other[1]
    with pytest.raises(ValueError, match="FakeTensorMode"):
        validate_history(*mixed)

    history = _prepare(base).functional()
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated before FakeTensorMode check"))
    for table, end in ((other[1], base[2]), (base[1], other[2]), (other[1], other[2])):
        with pytest.raises(ValueError, match="FakeTensorMode"):
            history(table, end)


@pytest.mark.parametrize("field,invalid", [
    (1, torch.zeros(2, dtype=torch.int64)), (1, torch.zeros((1, 2), dtype=torch.int32)),
    (1, torch.zeros(1, dtype=torch.int32)), (1, torch.zeros(4, dtype=torch.int32)[::2]),
    (1, torch.empty(2, dtype=torch.int32, device="meta")), (1, torch.zeros(2, dtype=torch.int32).to_sparse()),
    (2, torch.zeros(1, dtype=torch.int32)), (2, torch.zeros((), dtype=torch.int64)),
    (2, torch.zeros(2, dtype=torch.int64)), (2, torch.empty(1, dtype=torch.int64, device="meta")),
])
def test_functional_rejects_invalid_invocation_metadata(field, invalid):
    values = operands()
    history = _prepare(values).functional()
    values[field] = invalid
    with pytest.raises(ValueError, match="table|end|contiguous|strided"):
        history(*values[1:3])


@pytest.mark.parametrize("field", [1, 2], ids=["table", "end"])
@pytest.mark.parametrize("destination", ["stage", "packed", "ready", "copied", "completed"])
def test_functional_rejects_metadata_overlapping_persistent_writes(monkeypatch, field, destination):
    values = operands()
    history = _prepare(values).functional()
    target = getattr(history, destination)
    values[field] = target.view(values[field].dtype).flatten()[:values[field].numel()]
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated before eager overlap check"))
    with pytest.raises(ValueError, match="overlap"):
        history(*values[1:3])


def test_functionalize_and_mixed_wrapped_operands_reject_overlap_and_alignment(monkeypatch):
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    values = operands()
    history = _prepare(values).functional()
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated before wrapped overlap check"))

    # 1. torch.func.functionalize wraps explicit table/end while persistent stage/signals stay plain.
    for destination in ("stage", "packed"):
        target = getattr(history, destination)
        aliased_table = target.view(torch.int32).flatten()[: values[1].numel()]
        with pytest.raises(ValueError, match="overlap"):
            torch.func.functionalize(lambda t, e: history(t, e))(aliased_table, values[2])

    # 2. Mixed wrapped and plain tensors in validate_history (C++ functional, Python FunctionalTensor, nested).
    aliased_table = values[4].view(torch.int32).flatten()[: values[1].numel()]
    mixed_cpp = list(values)
    mixed_cpp[1] = torch._to_functional_tensor(aliased_table)
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*mixed_cpp)

    with FunctionalTensorMode():
        mixed_py = list(values)
        mixed_py[1] = FunctionalTensor.to_functional(aliased_table)
        with pytest.raises(ValueError, match="overlap"):
            validate_history(*mixed_py)

    level = torch._C._functorch._grad_increment_nesting()
    try:
        mixed_grad = list(values)
        mixed_grad[1] = torch._C._functorch._wrap_for_grad(aliased_table, level)
        with pytest.raises(ValueError, match="overlap"):
            validate_history(*mixed_grad)

        mixed_nested = list(values)
        mixed_nested[1] = torch._C._functorch._wrap_for_grad(torch._to_functional_tensor(aliased_table), level)
        with pytest.raises(ValueError, match="overlap"):
            validate_history(*mixed_nested)
    finally:
        torch._C._functorch._grad_decrement_nesting()

    # 3. Wrapped real tensors still use concrete data_ptr() for foreign-buffer alignment and overlap.
    unaligned_stage = torch.frombuffer(
        bytearray(values[4].nbytes + 1), dtype=torch.uint8, count=values[4].numel(), offset=1
    ).view_as(values[4])
    assert unaligned_stage.storage_offset() == 0 and unaligned_stage.data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="word-aligned"):
        torch.func.functionalize(lambda s: validate_history(values[0], values[1], values[2], values[3], s, values[5], values[6], values[7]))(unaligned_stage)

    backing = bytearray(values[4].nbytes + values[1].nbytes)
    foreign_stage = torch.frombuffer(backing, dtype=torch.uint8, count=values[4].numel()).view_as(values[4])
    foreign_table = torch.frombuffer(backing, dtype=torch.int32, count=values[1].numel(), offset=values[4].nbytes - 8)
    with pytest.raises(ValueError, match="overlap"):
        torch.func.functionalize(lambda t: validate_history(values[0], t, values[2], values[3], foreign_stage, values[5], values[6], values[7]))(foreign_table)


@pytest.mark.parametrize("case", ["real_vs_fake", "distinct_fake_modes"])
def test_rejects_wrapped_fake_tensor_mode_mismatches_before_allocating(monkeypatch, case):
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    mode_a, mode_b = FakeTensorMode(), FakeTensorMode()
    if case == "real_vs_fake":
        base = operands(4)
        with mode_a:
            other = operands(4)
    else:
        with mode_a:
            base = operands(4, device="cuda:0")
        with mode_b:
            other = operands(4, device="cuda:0")

    history = _prepare(base).functional()
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda *a, **kw: pytest.fail("allocated before wrapped FakeTensorMode check"))

    cpp_wrapped = torch._to_functional_tensor(other[1])
    mixed = list(base)
    mixed[1] = cpp_wrapped
    with pytest.raises(ValueError, match="FakeTensorMode"):
        validate_history(*mixed)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        history(cpp_wrapped, base[2])

    with FunctionalTensorMode():
        py_wrapped = FunctionalTensor.to_functional(other[1])
        mixed_py = list(base)
        mixed_py[1] = py_wrapped
        with pytest.raises(ValueError, match="FakeTensorMode"):
            validate_history(*mixed_py)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            history(py_wrapped, base[2])

    level = torch._C._functorch._grad_increment_nesting()
    try:
        nested_wrapped = torch._C._functorch._wrap_for_grad(torch._to_functional_tensor(other[1]), level)
        mixed_nested = list(base)
        mixed_nested[1] = nested_wrapped
        with pytest.raises(ValueError, match="FakeTensorMode"):
            validate_history(*mixed_nested)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            history(nested_wrapped, base[2])
    finally:
        torch._C._functorch._grad_decrement_nesting()


def test_ordered_guard_checks_runtime_storage_after_dead_code_elimination():
    values = operands()
    guard = torch.ops.flare.interleaved_history_guard_storage.default
    assert not guard._schema.is_mutable
    traced = make_fx(lambda table, stage: guard([table], [stage]))(values[1], values[4])
    traced.graph.eliminate_dead_code()
    traced.recompile()
    with pytest.raises(ValueError, match="overlap"):
        traced(values[4].view(torch.int32).flatten()[:2], values[4])


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="fake dispatch requires Triton JIT")
@pytest.mark.parametrize("escaped", [False, True])
def test_fake_cuda_launch_does_not_enter_a_real_device(monkeypatch, escaped):
    mode = FakeTensorMode()
    with mode:
        values = operands(4, torch.float8_e4m3fn, "cuda:0")
        history = _prepare(values).functional()
    monkeypatch.setattr(torch.cuda, "device", lambda device: pytest.fail(f"entered real device {device}"))
    if escaped:
        output = history(*values[1:3])
    else:
        with mode:
            output = history(*values[1:3])
    assert output.fake_mode is mode and output.device == values[0].device
    assert output.dtype == values[0].dtype and output.shape == values[6].shape
    with ih._launch_device_context(values[0].device, torch._to_functional_tensor(values[0])):
        pass


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="FX capture requires Triton JIT")
@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_functional_fx_guards_storage_before_launching_raw_buffers(world, dtype):
    with FakeTensorMode():
        values = operands(world, dtype, "cuda:0")
        history = _prepare(values).functional()
        traced = make_fx(lambda table, end: history(table, end))(*values[1:3])
    nodes = list(traced.graph.nodes)
    guard, = [node for node in nodes if node.target == torch.ops.flare.interleaved_history_guard_storage.default]
    launches = [node for node in nodes if node.target == torch.ops.higher_order.triton_kernel_wrapper_mutation]
    assert guard.is_impure() and nodes.index(guard) < nodes.index(launches[0])
    assert len(launches) == (3 if world >= 8 else 2)
    assert not any(n.target == torch.ops.aten.view.dtype and n.args[1] == torch.int32 for n in nodes)
    for launch in launches:
        kwargs = launch.kwargs["kwargs"]
        for name, expected in (("Cache", dtype), ("Stage", torch.uint8), ("Output", dtype)):
            if name in kwargs:
                arg = kwargs[name]
                value = getattr(traced, arg.target) if arg.op == "get_attr" else arg.meta["val"]
                assert value.dtype == expected


def test_dependent_gather_declares_slab_read_and_output_write():
    from hyperflare_recipes.components.peer_record_gather import _dependent_gather

    schema = _dependent_gather._opoverload._schema
    arguments = {argument.name: argument for argument in schema.arguments}
    assert arguments["output"].alias_info.is_write
    assert arguments["dependencies"].alias_info is None
    assert "Tensor" in str(arguments["dependencies"].type)


def test_paired_timing_uses_maximum_rank_and_preserves_pairing():
    from qualify.kimi_staged_prefill import summarize_pairs

    samples = [dict(seed=3, pair=0, path='direct', rank_ms=[1., 3.]),
               dict(seed=3, pair=0, path='staged', rank_ms=[2., 1.]),
               dict(seed=7, pair=0, path='staged', rank_ms=[5., 4.]),
               dict(seed=7, pair=0, path='direct', rank_ms=[6., 2.])]
    result = summarize_pairs(samples)
    assert result['pairs'] == 2
    assert result['direct_mean_ms'] == 4.5
    assert result['staged_mean_ms'] == 3.5
    assert result['paired_difference_mean_ms'] == -1
    with pytest.raises(ValueError, match='complete'):
        summarize_pairs(samples[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        summarize_pairs([*samples, samples[0]])


def _phases(world):
    if world == 2:
        return ((ih._pack, (2,)), (ih._unpack, (2,)))
    if world == 4:
        return ((ih._push_direct_or_pack, (2, 3)), (ih._unpack_direct_or_mrd, (2, 3)))
    return ((ih._twohop_hop1_or_pack, (2, world // 4 + 2)),
            (ih._twohop_hop2_or_unpack, (2, 3)), (ih._twohop_unpack_tail, (2, 3)))


def _geometry(world, maximum, width, page, pages):
    rows = maximum // world
    return dict(COLUMNS=triton.cdiv(rows, page), CACHE_PAGES=pages, PAGE=page, WORLD=world,
                ISLANDS=world // 4, MAXIMUM=maximum, FAST_LIMIT=rows, SLOT_ROWS=rows // world,
                WORDS=width // 4, BLOCK=triton.next_power_of_2(width // 4))


def _check_streaming_loads(kernel, compiled):
    minimum = {ih._unpack: 1, ih._unpack_direct_or_mrd: 2,
               ih._twohop_hop2_or_unpack: 2, ih._twohop_unpack_tail: 1}.get(kernel)
    if minimum is None:
        return
    ptx = compiled.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in ptx), kernel.__name__
    assert not any("evict_first" in line and "st.global" in line for line in ptx), kernel.__name__
    sites = sum("tt.load" in line and "evict_first" in line for line in compiled.asm["ttir"].splitlines())
    assert sites >= minimum, (kernel.__name__, sites, minimum)


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="offline compilation requires Triton JIT")
@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("record", ["*u8", "*fp8e4nv"])
def test_unpack_kernels_sm120_ptx_emit_evict_first(world, record):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    types = dict(Cache=record, Table="*i32", End="*i64", Rank="*i64", Completed="*bf16", Stage="*u8",
                 Addresses="*i64", Ready="*bf16", Output=record, Signal="*bf16")
    geometry = _geometry(world, 65536, 576, 128, 256)
    for kernel, _ in _phases(world):
        signature = {key: types[key] for key in kernel.arg_names if key in types}
        constants = {key: geometry[key] for key in kernel.arg_names if key in geometry}
        # n_spills is populated only at driver load. Have ptxas reject spills offline.
        compiled = triton.compile(ASTSource(kernel, signature, constexprs=constants),
                                  target=GPUTarget("cuda", 120, 32),
                                  options={"num_warps": 4, "ptx_options": "--warn-on-spills --warning-as-error"})
        _check_streaming_loads(kernel, compiled)


def _invoke(kernel, grid, args):
    return kernel[grid](**{name: args[name] for name in kernel.arg_names}, num_warps=4)


def _simulate_transfer(world, dtype, device, count, width):
    # Run a complete grid for every rank before advancing past a publication barrier.
    rows, pages, page = 64, 4, 2
    maximum = world * rows
    geometry = _geometry(world, maximum, width, page, pages)
    mapping = torch.tensor([3, -1, pages, 1, 0, 2, -(2**31), 2**31 - 1], dtype=torch.int32).repeat(4)
    raw = torch.randint(256, (world, pages, page, width), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(669))
    cache = raw.to(device).view(dtype)
    stages = torch.full((world, rows, width), 201, dtype=torch.uint8, device=device)
    outputs = torch.full((world, maximum, width), 173, dtype=torch.uint8, device=device)
    addresses = torch.tensor([stage.data_ptr() for stage in stages], dtype=torch.int64, device=device)
    signals = torch.empty((world, 8), dtype=torch.bfloat16, device=device)
    ranks = torch.arange(world, device=device)
    common = dict(geometry, Addresses=addresses, End=torch.tensor([count], device=device), Table=mapping.to(device),
                  Completed=torch.zeros_like(signals[:1]), Ready=torch.zeros_like(signals[:1]))
    compiled = set()
    for kernel, grid in _phases(world):
        signals.fill_(1)
        for r in range(world):
            args = dict(common, Cache=cache[r], Stage=stages[r], Rank=ranks[r:r + 1],
                        Output=outputs[r].view(dtype), Signal=signals[r:r + 1])
            compiled.add((kernel, _invoke(kernel, grid, args)))
        assert not signals.count_nonzero(), kernel.__name__

    # Construct logical records without relying on another transfer kernel as the oracle.
    live = min(max(count, 0), maximum)
    records = raw[:, mapping.clamp(0, pages - 1).long()]
    records[:, (mapping < 0) | (mapping >= pages)] = 0
    records = records.reshape(world, rows, width)
    expected = records.transpose(0, 1).reshape(maximum, width)
    expected[live:] = 173
    assert torch.equal(outputs.cpu(), expected.expand_as(outputs))
    staged = torch.full(stages.shape, 201, dtype=torch.uint8)
    for owner in range(world):
        length = len(range(owner, live, world))
        if world == 2 or live > rows:
            staged[owner, :length] = records[owner, :length]
        else:
            start = owner * (rows // world)
            staged[:, start:start + length] = records[owner, :length]
            staged[owner, start:start + length] = 201
    assert torch.equal(stages.cpu(), staged)
    return compiled


_interpreted = pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")


@_interpreted
@pytest.mark.parametrize("world,count", [(2, 109), (4, 63), (4, 193), (8, 64), (8, 379), (16, 63),
                                          (2, 0), (4, -(2**32)), (8, 2**32)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_interpreted_interleaves_paged_bytes(world, count, dtype):
    _simulate_transfer(world, dtype, "cpu", count, width=48)


@pytest.mark.parametrize(
    "blocks,expected_sms",
    [
        (None, 2),
        (24, 24),
        (64, 32),
    ],
)
def test_enable_concurrent_reserves_collective_sms_and_rejects_unsupported_runtimes(
    monkeypatch, blocks, expected_sms
):
    """enable_concurrent queries _collective_reserve_sms and guards single/RoCE runtimes."""
    from types import SimpleNamespace
    from hyperflare_recipes.components import collectives

    class _FakeWorkspace:
        def __init__(self, overlap=True):
            self.overlap = overlap
            self.auxiliary_stream = SimpleNamespace(cuda_stream=12345)
            self.registrations = []

        def register_parallel(self, collective_plan, local_plan, *, reserve_sms=None):
            self.registrations.append((collective_plan, local_plan, reserve_sms))

    op = object.__new__(ih.PreparedInterleavedHistory)
    op._aux_stream_handle = 0
    runtime = (
        SimpleNamespace()
        if blocks is None
        else SimpleNamespace(island_rs=SimpleNamespace(blocks=blocks))
    )
    pub_plan = object()
    con_plan = object()
    op.publish = SimpleNamespace(single=False, runtime=runtime, plan=pub_plan)
    op.consume = SimpleNamespace(single=False, runtime=runtime, plan=con_plan)
    local_plans = (object(), object())

    monkeypatch.setattr(collectives, "_island_row_shard", lambda rt: getattr(rt, "island_rs", None) is not None)
    monkeypatch.setattr(ih, "_roce", lambda rt: bool(getattr(rt, "is_roce", False)))

    # No-op when workspace is None or overlap is disabled.
    ws_disabled = _FakeWorkspace(overlap=False)
    assert op.enable_concurrent(workspace=None, parallel_plans=local_plans) is op
    assert op.enable_concurrent(workspace=ws_disabled, parallel_plans=local_plans) is op
    assert ws_disabled.registrations == []
    assert op._aux_stream_handle == 0

    # Registers both publish and consume plans with _collective_reserve_sms(runtime).
    ws = _FakeWorkspace(overlap=True)
    assert op.enable_concurrent(workspace=ws, parallel_plans=local_plans) is op
    assert op._aux_stream_handle == 12345
    assert expected_sms == collectives._collective_reserve_sms(runtime)
    assert ws.registrations == [
        (pub_plan, local_plans[0], expected_sms),
        (con_plan, local_plans[0], expected_sms),
        (pub_plan, local_plans[1], expected_sms),
        (con_plan, local_plans[1], expected_sms),
    ]

    # Empty local plans rejected.
    with pytest.raises(ValueError, match="local parallel plans"):
        op.enable_concurrent(workspace=_FakeWorkspace(overlap=True), parallel_plans=())

    # Single-rank and RoCE runtimes rejected consistently with ConcurrentAllReduce.
    op.publish = SimpleNamespace(single=True, runtime=runtime, plan=pub_plan)
    with pytest.raises(ValueError, match="PCIe channel"):
        op.enable_concurrent(workspace=_FakeWorkspace(overlap=True), parallel_plans=local_plans)

    roce_runtime = SimpleNamespace(is_roce=True)
    op.publish = SimpleNamespace(single=False, runtime=roce_runtime, plan=pub_plan)
    op.consume = SimpleNamespace(single=False, runtime=roce_runtime, plan=con_plan)
    with pytest.raises(ValueError, match="PCIe channel"):
        op.enable_concurrent(workspace=_FakeWorkspace(overlap=True), parallel_plans=local_plans)
