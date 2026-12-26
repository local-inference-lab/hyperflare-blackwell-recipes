# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head exchange geometry, storage contracts and tracing without a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.runtime.interpreter import InterpretedFunction

from hyperflare_recipes.components import collectives, head_exchange as exchange


@pytest.mark.parametrize("world,heads,dim,width", [(2, 8, 72, 296), (3, 12, 136, 1104), (4, 32, 512, 12336)])
def test_pack_width_counts_bf16_values_and_fp32_tails(world, heads, dim, width):
    assert exchange.pack_width(world, heads, dim) == width


@pytest.mark.parametrize("geometry", [
    (True, 8, 8), (2, False, 8), (2, 8, True), (2.0, 8, 8), (2, 8.0, 8), (2, 8, 8.0),
    (-2, 8, 8), (0, 8, 8), (1, 8, 8), (2, -8, 8), (2, 0, 8), (3, 8, 8), (2, 8, 0), (2, 8, -8), (2, 8, 7),
])
def test_pack_width_rejects_invalid_geometry(geometry):
    with pytest.raises(ValueError):
        exchange.pack_width(*geometry)


def _operands(rows=2, heads=8, dim=8, device="cuda:0", world=2):
    def bf16(*shape):
        return torch.empty(shape, device=device, dtype=torch.bfloat16)

    local = heads // world
    width = (world - 1) * local * (dim + 2)
    return SimpleNamespace(
        partial=bf16(rows, heads, dim), lse=torch.empty((rows, heads), device=device, dtype=torch.float32),
        send=bf16(rows, width), received=bf16(rows, world * width), output=bf16(rows, local, dim),
        rank=torch.empty((), device=device, dtype=torch.int64),
    )


def _pack(x, world=2):
    exchange.pack(x.partial, x.lse, x.send, x.rank, world)


def _merge(x, world=2):
    exchange.merge(x.received, x.partial, x.lse, x.output, x.rank, world)


def _prepare(x, runtime, **kwargs):
    return exchange.PreparedLseReduceScatter(x.partial, x.lse, x.output, runtime=runtime,
                                             session=None, coordinator=None, name="heads", **kwargs)


def _roce(x):
    return _prepare(x, SimpleNamespace(world_size=2), staging=(x.send, x.received), rank=x.rank)


@pytest.fixture
def roce(monkeypatch):
    monkeypatch.setattr(collectives, "_roce", lambda runtime: True)
    gather = Mock()
    monkeypatch.setattr(collectives, "PreparedAllGather", gather)
    return gather


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_kernels_require_cuda_even_for_empty_inputs(device):
    x = _operands(rows=0, device=device)
    for call in (_pack, _merge):
        with pytest.raises(ValueError, match="CUDA"):
            call(x)


@pytest.mark.parametrize("world", [True, 2.0, 0, 1, 3])
def test_kernels_reject_invalid_partition(world):
    with FakeTensorMode():
        x = _operands()
        for call in (_pack, _merge):
            with pytest.raises(ValueError):
                call(x, world)


def _padded(tensor, padding, offset=0):
    backing = tensor.new_empty((*tensor.shape[:-1], tensor.shape[-1] + padding))
    return backing.narrow(-1, offset, tensor.shape[-1])


def _wrong_inner_stride(tensor):
    return tensor.new_empty((*tensor.shape, 2)).select(-1, 0)


@pytest.mark.parametrize("field,invalid", [
    ("partial", lambda t: t.flatten(1)), ("partial", lambda t: t.float()),
    ("partial", lambda t: t.narrow(1, 0, 7)), ("partial", lambda t: t.narrow(2, 0, 7)),
    ("partial", _wrong_inner_stride), ("partial", lambda t: t.as_strided(t.shape, (0, 8, 1))),
    ("partial", lambda t: t.as_strided(t.shape, (64, 7, 1))),
    ("lse", lambda t: t.bfloat16()), ("lse", lambda t: t.unsqueeze(0)),
    ("lse", lambda t: t.narrow(1, 0, 7)), ("lse", _wrong_inner_stride),
    ("rank", lambda t: t.bool()), ("rank", lambda t: t.float()), ("rank", lambda t: t.new_empty(0)),
    ("rank", lambda t: t.new_empty((1, 2))), ("rank", lambda t: None),
    ("send", lambda t: t.as_strided(t.shape, (38, 1))), ("send", lambda t: t.as_strided(t.shape, (0, 1))),
    ("output", lambda t: t.float()), ("output", lambda t: t.flatten(1)),
    ("output", lambda t: t.narrow(1, 0, 3)), ("output", _wrong_inner_stride),
    ("output", lambda t: t[:1].expand_as(t)), ("output", lambda t: t[:, :1].expand_as(t)),
    ("output", lambda t: t.as_strided(t.shape, (32, 7, 1))),
    ("output", lambda t: t.as_strided(t.shape, (31, 8, 1))),
    *[(field, invalid) for field in ("send", "received") for invalid in (
        lambda t: t.float(), lambda t: t.flatten(), lambda t: t[:-1], lambda t: t[:, :-1],
        _wrong_inner_stride, lambda t: _padded(t, 1), lambda t: _padded(t, 2, 1),
    )],
    *[(field, lambda t: torch.empty_like(t, device="cuda:1")) for field in ("lse", "rank", "send", "received", "output")],
])
def test_invalid_operand_cannot_launch_or_prepare(roce, field, invalid):
    with FakeTensorMode():
        x = _operands()
        setattr(x, field, invalid(getattr(x, field)))
        if field not in ("received", "output"):
            with pytest.raises(ValueError):
                _pack(x)
        if field != "send":
            with pytest.raises(ValueError):
                _merge(x)
        with pytest.raises(ValueError):
            _roce(x)
        roce.assert_not_called()


@pytest.mark.parametrize("destination,source", [
    ("send", "partial"), ("send", "lse"), ("send", "rank"),
    ("output", "partial"), ("output", "lse"), ("output", "rank"), ("output", "received"),
    ("received", "partial"), ("received", "lse"), ("received", "rank"), ("received", "send"), ("output", "send"),
])
def test_partial_byte_overlap_across_dtypes_is_rejected(roce, destination, source):
    with FakeTensorMode():
        x = _operands()
        dst, src = getattr(x, destination), getattr(x, source)
        raw = torch.empty(dst.nbytes + src.nbytes, dtype=torch.uint8, device=dst.device)
        setattr(x, destination, raw[:dst.nbytes].view(dst.dtype).view_as(dst))
        setattr(x, source, raw[dst.nbytes - 8:-8].view(src.dtype).view_as(src))
        if destination == "send" or (destination == "output" and source != "send"):
            with pytest.raises(ValueError, match="overlap"):
                (_pack if destination == "send" else _merge)(x)
        with pytest.raises(ValueError, match="overlap"):
            _roce(x)
        roce.assert_not_called()


def test_output_strides_only_separate_active_rows_and_heads():
    local, dim = 4, 8
    output = torch.empty((local, 1, dim), dtype=torch.bfloat16).transpose(0, 1)
    exchange._validate_output(output, output.device, 1, local, dim)
    single = output.as_strided((local, 1, dim), (dim, 0, 1))
    exchange._validate_output(single, single.device, local, 1, dim)

    # The last head needs no trailing padding before the next row.
    shape = (2, local, dim)
    head_stride = dim + 2
    row_stride = (local - 1) * head_stride + dim
    padded = torch.empty_strided(shape, (row_stride, head_stride, 1), dtype=output.dtype)
    exchange._validate_output(padded, padded.device, *shape)
    for strides in ((row_stride - 1, head_stride, 1), (row_stride, dim - 1, 1)):
        with pytest.raises(ValueError, match="disjoint"):
            exchange._validate_output(padded.as_strided(shape, strides), padded.device, *shape)


def test_real_storage_guard_checks_addresses_not_just_storage_identity():
    x = _operands(device="cpu")
    raw = bytearray(x.send.nbytes + x.lse.nbytes)
    send = torch.frombuffer(raw, dtype=torch.bfloat16, count=x.send.numel(), offset=2).view_as(x.send)
    with pytest.raises(ValueError, match="alignment"):
        exchange._validate_storage(send, x.partial, x.lse, x.rank, None)
    send = torch.frombuffer(raw, dtype=torch.bfloat16, count=x.send.numel()).view_as(x.send)
    lse = torch.frombuffer(raw, dtype=torch.float32, count=x.lse.numel(), offset=x.send.nbytes - 4).view_as(x.lse)
    with pytest.raises(ValueError, match="overlap"):
        exchange._validate_storage(send, x.partial, lse, x.rank, None)


@pytest.mark.parametrize("field", ["partial", "lse", "rank", "send", "received", "output"])
def test_empty_rows_still_validate_all_operands(field):
    with FakeTensorMode():
        x = _operands(rows=0)
        tensor = getattr(x, field)
        setattr(x, field, tensor.to(torch.float64))
        if field not in ("received", "output"):
            with pytest.raises(ValueError):
                _pack(x)
        if field != "send":
            with pytest.raises(ValueError):
                _merge(x)


@pytest.mark.parametrize("rows,dim,dtype,shape", [
    (0, 72, torch.int64, ()), (1, 136, torch.int8, (1,)), (2, 72, torch.uint8, (1, 1)),
    (2, 136, torch.int16, ()), (2, 576, torch.int32, (1, 1, 1)), (2, 192, torch.int64, (1,)),
])
def test_fake_cuda_traces_only_nonempty_exchanges(monkeypatch, rows, dim, dtype, shape):
    def run(partial, lse, send, received, output, rank):
        exchange.pack(partial, lse, send, rank, 2)
        exchange.merge(received, partial, lse, output, rank, 2)
        return send, output

    def forbid_cuda(*args, **kwargs):
        pytest.fail("fake head exchange must not enter a CUDA device context")

    with FakeTensorMode():
        x = _operands(rows, dim=dim)
        x.rank = torch.empty(shape, dtype=dtype, device=x.partial.device)
        x.partial = _padded(x.partial, 4, 1)
        x.lse = _padded(x.lse, 3, 1)
        x.output = _padded(x.output, 4, 1)
        # An odd physical row stride is safe when no second row is accessed.
        x.send = _padded(x.send, 3 if rows <= 1 else 4, 2)
        x.received = _padded(x.received, 3 if rows <= 1 else 4, 2)
        monkeypatch.setattr(torch.cuda, "device", forbid_cuda)
        monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
        graph = make_fx(run, tracing_mode="fake")(x.partial, x.lse, x.send, x.received, x.output, x.rank)
    nodes = list(graph.graph.nodes)
    guards = [n for n in nodes if n.target is torch.ops.flare.head_exchange_guard_storage.default]
    calls = [n for n in nodes if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation]
    assert len(guards) == 2
    assert len(calls) == (2 if rows else 0)
    if rows:
        assert nodes.index(guards[0]) < nodes.index(calls[0]) < nodes.index(guards[1]) < nodes.index(calls[1])
    for call, tensors in zip(calls, ({"Partial", "Lse", "Rank", "Send"}, {"Received", "Partial", "Lse", "Output", "Rank"})):
        args = call.kwargs["kwargs"]
        assert {name for name, arg in args.items() if isinstance(arg, torch.fx.Node)} == tensors
        assert args["DIM"] == dim
        assert args["BLOCK_DIM"] == triton.next_power_of_2(dim)
        assert args["partial_row_stride"] == x.partial.stride(0)
        assert args["partial_head_stride"] == x.partial.stride(1)
        assert args["lse_row_stride"] == x.lse.stride(0)


def test_inductor_identifies_only_the_destination_as_mutable(monkeypatch):
    from triton.backends.compiler import GPUTarget

    from tests.components._triton_test_support import traced_mutated_tensors

    # Inductor obtains the TTIR compilation target from the active driver.
    target = GPUTarget("cuda", 120, 32)
    monkeypatch.setattr(triton.runtime.driver, "_active", SimpleNamespace(get_current_target=lambda: target))
    with FakeTensorMode():
        x = _operands(dim=136)
        assert traced_mutated_tensors(lambda: (_pack(x), _merge(x))) == [{"Send"}, {"Output"}]


def test_inductor_storage_guard_rechecks_real_addresses_on_graph_reuse():
    x = _operands(device="cpu")
    raw = bytearray(x.send.nbytes + x.lse.nbytes)
    send = torch.frombuffer(raw, dtype=torch.bfloat16, count=x.send.numel()).view_as(x.send)
    lse = torch.frombuffer(raw, dtype=torch.float32, count=x.lse.numel(), offset=x.send.nbytes - 4).view_as(x.lse)

    def check(dst, src):
        exchange._guard_storage(dst, x.partial, src, x.rank, None)
        return dst

    compiled = torch.compile(check, backend="inductor", fullgraph=True, dynamic=False)
    compiled(send, x.lse)
    with pytest.raises(ValueError, match="overlap"):
        compiled(send, lse)


def test_direct_fx_trace_rejects_misaligned_rebound_staging_before_mutation(monkeypatch):
    def run(partial, lse, send, received, output, rank):
        exchange.pack(partial, lse, send, rank, 2)
        exchange.merge(received, partial, lse, output, rank, 2)
        return send, output

    with FakeTensorMode():
        x = _operands(rows=2, heads=8, dim=8)
        graph = make_fx(run, tracing_mode="fake")(x.partial, x.lse, x.send, x.received, x.output, x.rank)

    nodes = list(graph.graph.nodes)
    guards = [n for n in nodes if n.target is torch.ops.flare.head_exchange_guard_storage.default]
    calls = [n for n in nodes if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation]
    assert len(guards) == 2 and len(calls) == 2
    assert nodes.index(guards[0]) < nodes.index(calls[0]) < nodes.index(guards[1]) < nodes.index(calls[1])

    # Replace Triton wrapper nodes with destination-mutating sentinels to test FX graph rebinding on CPU.
    mutated = []

    def fake_triton_call(*args, **kwargs):
        mutated.append(kwargs.get("kernel_idx"))
        return {}

    for node in calls:
        node.target = fake_triton_call
    graph.recompile()

    real = _operands(rows=2, heads=8, dim=8, device="cpu")
    odd_send_buf = torch.full((real.send.numel() + 1,), -13, dtype=torch.bfloat16)
    odd_send = odd_send_buf[1:].view_as(real.send)
    assert odd_send.shape == real.send.shape and odd_send.stride() == real.send.stride()
    assert odd_send.storage_offset() == 1 and odd_send.data_ptr() % 4 == 2
    real.output.fill_(19)
    with pytest.raises(ValueError, match="alignment"):
        graph(real.partial, real.lse, odd_send, real.received, real.output, real.rank)
    assert mutated == []
    assert (odd_send == -13).all() and (real.output == 19).all()

    odd_recv_buf = torch.full((real.received.numel() + 1,), -17, dtype=torch.bfloat16)
    odd_recv = odd_recv_buf[1:].view_as(real.received)
    with pytest.raises(ValueError, match="alignment"):
        graph(real.partial, real.lse, real.send, odd_recv, real.output, real.rank)
    assert len(mutated) == 1
    assert (real.output == 19).all()


def test_roce_call_rejects_aliased_partial_and_short_inputs_before_pack_or_gather(roce, monkeypatch):
    # 1. Bound RoCE rejects a new partial or lse overlapping send, receive, or output before pack or gather.
    with FakeTensorMode():
        x = _operands(rows=2, heads=8, dim=8)
        gather = Mock(return_value=x.received)
        roce.return_value = gather
        prepared = _roce(x)
        pack_calls = []
        monkeypatch.setattr(exchange, "pack", lambda *a, **kw: pack_calls.append(a))

        send_backing = torch.empty(x.partial.numel(), dtype=torch.bfloat16, device=x.partial.device)
        saved_send = prepared.send
        prepared.send = send_backing[: x.send.numel()].view_as(x.send)
        partial_from_send = send_backing.view_as(x.partial)
        with pytest.raises(ValueError, match="overlap"):
            prepared(partial_from_send, x.lse)
        prepared.send = saved_send
        assert pack_calls == [] and gather.call_count == 0

        partial_from_recv = x.received.view(-1)[: x.partial.numel()].view_as(x.partial)
        with pytest.raises(ValueError, match="overlap"):
            prepared(partial_from_recv, x.lse)
        assert pack_calls == [] and gather.call_count == 0

        lse_from_send = x.send.view(torch.float32).flatten()[: x.lse.numel()].view_as(x.lse)
        with pytest.raises(ValueError, match="overlap"):
            prepared(x.partial, lse_from_send)
        assert pack_calls == [] and gather.call_count == 0

        lse_from_recv = x.received.view(torch.float32).flatten()[: x.lse.numel()].view_as(x.lse)
        with pytest.raises(ValueError, match="overlap"):
            prepared(x.partial, lse_from_recv)
        assert pack_calls == [] and gather.call_count == 0

        # Output is smaller than partial; construct an equally shaped partial and lse overlapping output.
        backing = torch.empty(x.partial.numel(), dtype=torch.bfloat16, device=x.partial.device)
        prepared.output = backing[: x.output.numel()].view_as(x.output)
        partial_from_out = backing.view_as(x.partial)
        with pytest.raises(ValueError, match="overlap"):
            prepared(partial_from_out, x.lse)
        lse_from_out = prepared.output.view(torch.float32).flatten()[: x.lse.numel()].view_as(x.lse)
        with pytest.raises(ValueError, match="overlap"):
            prepared(x.partial, lse_from_out)
        assert pack_calls == [] and gather.call_count == 0

    # 2. Both bound and functional RoCE reject short inputs (rows=1 vs prepared rows=2) before allocating, packing, or gathering.
    with FakeTensorMode():
        x2 = _operands(rows=2, heads=8, dim=8)
        short_partial, short_lse = x2.partial[:1], x2.lse[:1]
        gather2 = Mock(return_value=x2.received)
        roce.return_value = gather2
        bound = _roce(x2)
        pack_calls2 = []
        monkeypatch.setattr(exchange, "pack", lambda *a, **kw: pack_calls2.append(a))
        with pytest.raises(ValueError, match="prepared geometry"):
            bound(short_partial, short_lse)
        assert pack_calls2 == [] and gather2.call_count == 0

        func = _roce(x2).functional(session=None)
        monkeypatch.setattr(torch, "empty_strided", lambda *a, **kw: pytest.fail("allocated on short input"))
        with pytest.raises(ValueError, match="prepared geometry"):
            func(short_partial, short_lse)
        assert pack_calls2 == [] and gather2.call_count == 0


def test_merge_accepts_disjoint_head_major_output_and_rejects_overlapping_views():
    # Head-major BF16 output (2, 4, 8) with strides (8, 16, 1) has 64 distinct addresses.
    raw = torch.empty(64, dtype=torch.bfloat16)
    head_major = raw.as_strided((2, 4, 8), (8, 16, 1))
    exchange._validate_output(head_major, raw.device, 2, 4, 8)

    # Overlapping head-major strides (8, 12, 1) and overlapping row-major strides (24, 8, 1) fail.
    with pytest.raises(ValueError, match="disjoint"):
        exchange._validate_output(raw.as_strided((2, 4, 8), (8, 12, 1)), raw.device, 2, 4, 8)
    with pytest.raises(ValueError, match="disjoint"):
        exchange._validate_output(raw.as_strided((2, 4, 8), (24, 8, 1)), raw.device, 2, 4, 8)

    # Numerical merge parity into head-major output via Triton interpreter.
    ranks = [_operands(rows=2, heads=8, dim=8, device="cpu", world=2) for _ in range(2)]
    for rank, x in enumerate(ranks):
        x.rank.fill_(rank)
        x.partial.copy_(torch.arange(x.partial.numel()).view_as(x.partial) % 13 + rank)
        x.lse.zero_()
        _interpret(x, True)
    expected = (ranks[0].partial + ranks[1].partial) / 2
    dst = ranks[0]
    dst.received.copy_(torch.cat([r.send for r in ranks], dim=1))
    dst_raw = torch.full((64,), -7, dtype=torch.bfloat16)
    dst.output = dst_raw.as_strided((2, 4, 8), (8, 16, 1))
    exchange._validate_output(dst.output, dst.output.device, 2, 4, 8)
    _interpret(dst, False)
    assert torch.equal(dst.output, expected[:, :4, :])


def test_device_context_skips_cuda_for_fake_tensor_outside_mode(monkeypatch):
    with FakeTensorMode():
        operand = torch.empty(1, device="cuda:0")

    def forbid_cuda(*args, **kwargs):
        pytest.fail("an escaped FakeTensor must not probe or initialize CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", forbid_cuda)
    monkeypatch.setattr(torch.cuda, "device", forbid_cuda)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
    with exchange._launch_device_context(operand.device, operand):
        pass


def test_device_context_distinguishes_tracing_from_real_launches(monkeypatch):
    device = torch.device("cuda:1")
    select = Mock()
    available = Mock(return_value=False)
    with FakeTensorMode():
        monkeypatch.setattr(torch.cuda, "device", select)
        monkeypatch.setattr(torch.cuda, "is_available", available)
        with exchange._launch_device_context(device):
            pass
        available.assert_not_called()
    available.reset_mock()
    with exchange._launch_device_context(torch.device("cpu")):
        pass
    available.assert_not_called()
    with exchange._launch_device_context(device):
        pass
    select.assert_not_called()
    available.return_value = True
    assert exchange._launch_device_context(device) is select.return_value
    select.assert_called_once_with(device)
    available.reset_mock()
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
    assert exchange._launch_device_context(device) is select.return_value
    available.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("world", 1), ("world", True), ("max_rows", True), ("max_rows", 0), ("max_rows", 1.5),
    ("heads", False), ("heads", 0), ("heads", -8), ("heads", 7), ("head_dim", False),
    ("head_dim", 0), ("head_dim", -8), ("head_dim", 74), ("query_head_dim", False),
    ("query_head_dim", 0), ("query_head_dim", -8), ("query_head_dim", 74), ("query_head_dim", 72.0),
])
def test_create_rejects_invalid_channel_before_allocation(monkeypatch, field, value):
    from b12x.comm.pcie import DcpAllToAll

    args = dict(world=2, max_rows=4, heads=8, head_dim=72, query_head_dim=136)
    args[field] = value
    world = args.pop("world")
    allocate = Mock()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: world)
    monkeypatch.setattr(DcpAllToAll, "from_exchange_group", allocate)
    with pytest.raises(ValueError):
        exchange.create_head_exchange(None, "cpu", **args)
    allocate.assert_not_called()


@pytest.mark.parametrize("query_dim,expected", [(None, 72), (136, 136)])
def test_create_allows_distinct_query_width(monkeypatch, query_dim, expected):
    from b12x.comm.pcie import DcpAllToAll

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    allocate = Mock()
    monkeypatch.setattr(DcpAllToAll, "from_exchange_group", allocate)
    exchange.create_head_exchange(None, "cpu", max_rows=4, heads=8, head_dim=72, query_head_dim=query_dim)
    assert allocate.call_args.kwargs["head_dim"] == 72
    assert allocate.call_args.kwargs["query_head_dim"] == expected


@pytest.mark.parametrize("rows,heads,dim", [(0, 8, 8), (2, 0, 8), (2, 8, 0), (2, 8, 7)])
def test_roce_requires_nonempty_even_geometry(roce, rows, heads, dim):
    with FakeTensorMode():
        with pytest.raises(ValueError):
            _roce(_operands(rows, heads, dim))
        roce.assert_not_called()


def test_roce_receive_is_a_gather_destination(roce):
    with FakeTensorMode():
        x = _operands()
        x.received = x.received[:1].expand_as(x.received)
        with pytest.raises(ValueError, match="received"):
            _roce(x)
        roce.assert_not_called()


def test_roce_functional_preserves_disjoint_staging_layouts(roce):
    with FakeTensorMode():
        x = _operands()
        rows, width = x.send.shape
        split = rows * (width + 4)
        raw = x.send.new_empty(split + x.received.numel())
        x.send = raw[:split].view(rows, width + 4)[:, :width]
        x.received = raw[split:].view_as(x.received)
        x.output = _padded(x.output, 8)
        roce.return_value.return_value = x.received
        prepared = _roce(x).functional(session=None)
        out = prepared(x.partial, x.lse)
        send = roce.return_value.call_args.args[0]
        assert (out.shape, out.stride()) == (x.output.shape, x.output.stride())
        assert (send.shape, send.stride()) == (x.send.shape, x.send.stride())
        assert send.untyped_storage()._cdata != raw.untyped_storage()._cdata


@pytest.mark.parametrize("field", ["partial", "lse", "output"])
def test_pcie_rejects_mixed_devices_before_planning(monkeypatch, field):
    monkeypatch.setattr(collectives, "_roce", lambda runtime: False)
    runtime = SimpleNamespace(total_heads=8, head_dim=8, heads_per_rank=4, max_batch_size=2)
    x = _operands(device="cpu")
    setattr(x, field, torch.empty_like(getattr(x, field), device="meta"))
    with pytest.raises(ValueError, match="same device"):
        _prepare(x, runtime)


def _interpret(x, pack):
    p, lse, rank = x.partial, x.lse, x.rank
    rows, heads, dim = p.shape
    local = x.output.shape[1]
    world = heads // local
    geometry = (world, local, dim, triton.next_power_of_2(dim))
    strides = (p.stride(0), p.stride(1), lse.stride(0))
    if pack:
        InterpretedFunction(exchange._pack.fn)[(rows, world - 1, local)](
            p, lse, x.send, rank, *strides, x.send.stride(0), *geometry)
    else:
        InterpretedFunction(exchange._merge.fn)[(rows, local)](
            x.received, p, lse, x.output, rank, x.received.stride(0), x.send.shape[1],
            *strides, x.output.stride(0), x.output.stride(1), *geometry)


def test_interpreted_merge_propagates_nan_lse_and_zeroes_empty_heads():
    world = 4
    ranks = [_operands(rows=1, heads=16, device="cpu", world=world) for _ in range(world)]
    for rank, x in enumerate(ranks):
        x.rank.fill_(rank)
        x.partial.fill_(1)
        x.lse.zero_()
        x.lse[0, 2] = -float("inf")
        if rank in (0, 1):
            x.lse[0, rank] = float("nan")
        _interpret(x, True)
    dst = ranks[0]
    dst.received.copy_(torch.cat([x.send for x in ranks], dim=1))
    dst.output.fill_(-7)
    _interpret(dst, False)
    assert dst.output[0, :2].isnan().all()  # Local and peer NaNs must not give a sum of three.
    assert (dst.output[0, 2] == 0).all()
    assert (dst.output[0, 3] == 1).all()


@pytest.mark.parametrize("dim", [72, 136, 192, 576])
def test_interpreted_two_rank_exchange_preserves_fp32_tails_and_padding(dim):
    ranks = [_operands(heads=4, dim=dim, device="cpu") for _ in range(2)]
    for rank, x in enumerate(ranks):
        x.rank.fill_(rank)
        x.partial = _padded(x.partial, 3, 1)
        x.partial.copy_(torch.arange(x.partial.numel()).view_as(x.partial) % 17 + rank)
        x.lse = _padded(x.lse, 1)
        x.lse.copy_(torch.arange(8).view_as(x.lse) + 0.125)
        x.lse[0, 0] = -float("inf")
        x.lse[1, rank + 1] = -float("inf")
        x.send = _padded(x.send, 4, 2)
        _interpret(x, True)
        other = 1 - rank
        assert torch.equal(x.send[:, :2 * dim].view(2, 2, dim), x.partial.chunk(2, 1)[other])
        assert torch.equal(x.send[:, 2 * dim:].view(torch.float32), x.lse.chunk(2, 1)[other])
    expected = (ranks[0].partial + ranks[1].partial) / 2
    expected[0, 0] = 0
    expected[1, 1] = ranks[1].partial[1, 1]
    expected[1, 2] = ranks[0].partial[1, 2]
    for rank, x in enumerate(ranks):
        x.received = _padded(x.received, 6, 2)
        x.received.copy_(torch.cat([r.send for r in ranks], dim=1))
        guarded = x.output.new_full((2, 2, dim + 4), -7)
        x.output = guarded[:, :, 2:-2]
        _interpret(x, False)
        assert torch.equal(x.output, expected.chunk(2, 1)[rank])
        assert (guarded[:, :, :2] == -7).all() and (guarded[:, :, -2:] == -7).all()
