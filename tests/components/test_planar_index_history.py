"""Storage contracts and byte-exact peer transfers for FP8 index history."""

import contextlib
import os
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import planar_index_history as pih
from hyperflare_recipes.components.planar_index_history import (
    global_index_pages,
    validate_planar_history,
)


def operands(world=16, stage_pages=4):
    return [torch.empty((6, pih.PAGE_BYTES), dtype=torch.uint8), torch.zeros(stage_pages // 2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64),
            torch.empty((stage_pages, pih.PAGE_BYTES), dtype=torch.uint8), torch.zeros(world, dtype=torch.int64),
            torch.empty((stage_pages * world, pih.PAGE_BYTES), dtype=torch.uint8),
            tuple(torch.zeros((1, 8), dtype=torch.bfloat16) for _ in range(4))]


def _sparse(value):
    return torch.sparse_coo_tensor(torch.empty((value.ndim, 0), dtype=torch.int64),
                                   torch.empty(0, dtype=value.dtype), value.shape, check_invariants=False)


def test_planar_history_geometry_survives_worker_serialization():
    from ignition.preparation.forward_metadata import dumps, loads

    values = operands()
    validate_planar_history(*values)
    validate_planar_history(*loads(dumps(values)))


@pytest.mark.parametrize("field", [0, 1, 2, 4, 5, 6, 7])
def test_planar_history_rejects_incompatible_storage(field):
    values = operands()
    if field in (0, 4, 6):
        values[field] = values[field][:, :-4]
    elif field in (1, 2, 5):
        values[field] = values[field].float()
    else:
        values[field] = values[field][:-1]
    with pytest.raises((ValueError, TypeError)):
        validate_planar_history(*values)


@pytest.mark.parametrize("alias", ["stage", "signals", "metadata", "offset"])
def test_planar_history_rejects_overlapping_or_unaligned_storage(alias):
    values = operands()
    if alias == "stage":
        values[4] = values[6][:4]
    elif alias == "signals":
        values[7] = (values[7][0],) * 4
    elif alias == "metadata":
        values[3] = values[2]
    else:
        values[0] = torch.empty(values[0].numel() + 1, dtype=torch.uint8)[1:].view_as(values[0])
    with pytest.raises(ValueError, match="overlap|word-aligned"):
        validate_planar_history(*values)


@pytest.mark.parametrize("field", range(8))
@pytest.mark.parametrize("sparse", [False, True])
def test_planar_history_rejects_non_tensor_and_non_strided_operands(field, sparse):
    values = operands()
    value = values[field] if field != 7 else values[7][0]
    invalid = _sparse(value) if sparse else object()
    values[field] = invalid if field != 7 else (*values[7][:3], invalid)
    with pytest.raises(ValueError, match="strided"):
        validate_planar_history(*values)


@pytest.mark.parametrize("signals", [None, 4, torch.zeros(4, 1, 8, dtype=torch.bfloat16)])
def test_planar_history_requires_a_sequence_of_signals(signals):
    with pytest.raises(ValueError, match="signals|signal rows"):
        validate_planar_history(*operands()[:7], signals)


@pytest.mark.parametrize("field", [0, 4, 6])
def test_planar_history_checks_page_address_not_only_storage_offset(field):
    values = operands()
    page = values[field]
    values[field] = torch.frombuffer(bytearray(page.nbytes + 1), dtype=torch.uint8, offset=1).view_as(page)
    assert values[field].storage_offset() == 0 and values[field].data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="word-aligned"):
        validate_planar_history(*values)


def test_planar_history_checks_overlapping_ranges_across_storage_wrappers():
    values = operands()
    size = values[4].nbytes
    backing = bytearray(size + values[6].nbytes)
    values[4] = torch.frombuffer(backing, dtype=torch.uint8, count=size).view_as(values[4])
    values[6] = torch.frombuffer(backing, dtype=torch.uint8, offset=size).view_as(values[6])
    validate_planar_history(*values)
    values[6] = torch.frombuffer(backing, dtype=torch.uint8, offset=size - 4,
                                 count=values[6].nbytes).view_as(values[6])
    assert values[4].untyped_storage()._cdata != values[6].untyped_storage()._cdata
    with pytest.raises(ValueError, match="overlap"):
        validate_planar_history(*values)


@pytest.mark.parametrize("fake", [False, True])
def test_symbolic_page_alignment_and_overlap_use_storage_identity(fake):
    with FakeTensorMode() if fake else torch.device("meta"):
        values = operands()
        validate_planar_history(*values)
        values[4] = values[6][1:5]
        with pytest.raises(ValueError, match="overlap"):
            validate_planar_history(*values)
        values[4] = torch.empty(values[4].nbytes + 1, dtype=torch.uint8)[1:].view_as(values[4])
        with pytest.raises(ValueError, match="word-aligned"):
            validate_planar_history(*values)


def test_mixed_symbolic_and_real_operands_still_check_real_aliases():
    values = operands()
    with FakeTensorMode():
        values[0] = torch.empty((6, pih.PAGE_BYTES), dtype=torch.uint8)
    validate_planar_history(*values)
    values[3] = values[2]
    with pytest.raises(ValueError, match="overlap"):
        validate_planar_history(*values)


def test_shared_model_page_validity_covers_all_owner_records():
    model = torch.tensor([5, -1, 0, 7], dtype=torch.int32)
    columns = torch.arange(128, dtype=torch.int32)
    output = torch.empty((1, 128), dtype=torch.int32)
    global_index_pages(model, columns, output, world=16, cache_pages=6)
    assert torch.equal(output[0, :32], columns[:32])
    assert torch.equal(output[0, 64:96], columns[64:96])
    assert (output[0, 32:64] == -1).all() and (output[0, 96:] == -1).all()
    # Remapping valid physical pages cannot alter global token addressing.
    model.copy_(torch.tensor([0, 5, 4, 3]))
    global_index_pages(model, columns, output, world=16, cache_pages=6)
    assert torch.equal(output[0], columns)


@pytest.mark.parametrize("world", [1, 2, 16])
def test_global_page_table_uses_two_subpages_per_owner(world):
    columns = torch.arange(4 * world, dtype=torch.int32)
    output = torch.empty((1, 4 * world), dtype=torch.int32)
    global_index_pages(torch.tensor([-1, 0], dtype=torch.int32), columns, output, world=world, cache_pages=1)
    assert (output[0, :2 * world] == -1).all()
    assert torch.equal(output[0, 2 * world:], columns[2 * world:])


@pytest.mark.parametrize("field", ["world", "cache_pages"])
@pytest.mark.parametrize("value", [False, True, 0, -1, 1.0])
def test_global_index_pages_rejects_invalid_sizes(field, value):
    sizes = {"world": 1, "cache_pages": 1}
    sizes[field] = value
    output = torch.full((1, 2), -7, dtype=torch.int32)
    with pytest.raises(ValueError):
        global_index_pages(torch.zeros(1, dtype=torch.int32), torch.arange(2, dtype=torch.int32), output, **sizes)
    assert output.tolist() == [[-7, -7]]


@pytest.mark.parametrize("field", [0, 1, 2])
@pytest.mark.parametrize("invalid", ["object", "sparse", "device", "stride"])
def test_global_index_pages_rejects_invalid_operands(field, invalid):
    values = [torch.zeros(2, dtype=torch.int32), torch.arange(4, dtype=torch.int32),
              torch.empty((1, 4), dtype=torch.int32)]
    value = values[field]
    if invalid == "sparse":
        values[field] = _sparse(value)
    elif invalid == "device":
        values[field] = value.to("meta")
    elif invalid == "stride":
        values[field] = torch.empty((*value.shape, 2), dtype=value.dtype)[..., 0]
    else:
        values[field] = object()
    with pytest.raises(ValueError):
        global_index_pages(*values, world=1, cache_pages=1)


def test_global_index_pages_masks_out_of_range_columns_without_wrapping():
    model = torch.tensor([1, 0], dtype=torch.int32)
    columns = torch.tensor([-2**31, -1, 0, 3, 4, 7, 8, 2**31 - 1], dtype=torch.int32)
    output = torch.empty((1, columns.numel()), dtype=torch.int32)
    global_index_pages(model, columns, output, world=2, cache_pages=2)
    assert output.tolist() == [[-1, -1, 0, 3, 4, 7, -1, -1]]


def test_global_index_pages_keeps_large_positive_limits_in_range():
    model = torch.tensor([2**31 - 1], dtype=torch.int32)
    columns = torch.tensor([-1, 0, 2**31 - 1], dtype=torch.int32)
    output = torch.empty((1, 3), dtype=torch.int32)
    global_index_pages(model, columns, output, world=2**31, cache_pages=2**31)
    assert output.tolist() == [[-1, 0, 2**31 - 1]]


def _prepare(values):
    return pih.PreparedPlanarIndexHistory(*values, runtime=None, session=None, coordinator=None, name="index")


def test_planar_history_requires_a_complete_binding():
    values = operands()
    history = _prepare(values)
    for table, end in ((None, values[2]), (values[1], None)):
        with pytest.raises(ValueError, match="table.*end"):
            history(table, end)
    history.functional()
    with pytest.raises(ValueError, match="table.*end"):
        history()


@pytest.mark.parametrize("field", [1, 2], ids=["table", "end"])
@pytest.mark.parametrize("invalid", ["type", "sparse", "shape", "dtype", "device", "fake", "stage", "signal"])
def test_planar_history_validates_explicit_inputs_before_allocation(field, invalid):
    from torch.utils._python_dispatch import TorchDispatchMode

    class RejectDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"invalid input reached {func}")

    values = operands()
    history = _prepare(values).functional()
    value = values[field]
    if invalid == "type":
        values[field] = object()
    elif invalid == "sparse":
        values[field] = _sparse(value)
    elif invalid == "shape":
        values[field] = value.unsqueeze(0)
    elif invalid == "dtype":
        values[field] = value.float()
    elif invalid == "device":
        values[field] = value.to("meta")
    elif invalid == "fake":
        values[field] = FakeTensorMode().from_tensor(value)
    else:
        storage = values[4] if invalid == "stage" else values[7][-1]
        values[field] = storage.view(value.dtype).flatten()[:value.numel()]
    with RejectDispatch(), pytest.raises(ValueError):
        history(values[1], values[2])


def test_planar_history_rejects_short_or_strided_explicit_table():
    values = operands()
    history = _prepare(values).functional()
    for table in (values[1][:1], torch.zeros(4, dtype=torch.int32)[::2]):
        with pytest.raises(ValueError):
            history(table, values[2])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_escaped_fake_history_retains_device_and_mode_without_cuda_launch(device):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("FakeTensor wrap_triton execution requires Triton JIT mode")
    with FakeTensorMode() as mode, torch.device(device):
        values = operands()
    initialized = torch.cuda.is_initialized()
    history = _prepare(values).functional()
    table, end = values[1:3]
    assert isinstance(pih._launch_device_context(history.cache, table, end, values[6]), contextlib.nullcontext)
    output = history(table, end)
    assert isinstance(output, FakeTensor) and output.fake_mode is mode
    assert output.shape == values[6].shape and output.dtype == torch.uint8
    assert output.device == history.cache.device and output is not values[6]
    assert torch.cuda.is_initialized() == initialized


@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_traced_planar_history_passes_original_byte_buffers_to_triton(world):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("FakeTensor wrap_triton tracing requires Triton JIT mode")
    values = operands(world, world)
    graph = make_fx(lambda *args: _prepare(args)(), tracing_mode="fake")(*values).graph
    inputs = list(graph.find_nodes(op="placeholder"))
    buffers = {"Cache": inputs[0], "Stage": inputs[4], "Output": inputs[6]}
    calls = graph.find_nodes(op="call_function", target=torch.ops.higher_order.triton_kernel_wrapper_mutation)
    assert len(calls) == (3 if world >= 8 else 2)
    seen = set()
    for call in calls:
        args = call.kwargs["kwargs"]
        for name in buffers.keys() & args.keys():
            assert args[name] is buffers[name]
            assert args[name].meta["val"].dtype == torch.uint8
            seen.add(name)
    assert seen == buffers.keys()


def _history_steps(values):
    """Launch one block per target so every long prefix exercises the grid stride."""
    cache, table, end, rank, stage, addresses, output, signals = values
    ready, signal = signals[:2]
    world = addresses.numel()
    common = {"WORLD": world, "MAXIMUM": output.shape[0] * 64, "num_warps": 4}
    pages = {"COLUMNS": table.numel(), "CACHE_PAGES": cache.shape[0]}
    pack = (cache, table, end, rank, ready, stage)
    if world == 2:
        yield pih._pack, (1,), (*pack, signal), {**common, **pages}
        yield pih._unpack, (1,), (addresses, end, ready, output, signal), common
        return
    common.update(FAST_LIMIT=stage.shape[0] * 64, SLOT_PAGES=stage.shape[0] // world)
    push = (*pack, addresses, output, signal)
    unpack = (stage, addresses, end, rank, ready, output, signal)
    if world == 4:
        yield pih._push_direct_or_pack, (1, 3), push, {**common, **pages}
        yield pih._unpack_direct_or_mrd, (1, 3), unpack, common
    else:
        common["ISLANDS"] = world // 4
        yield pih._twohop_hop1_or_pack, (1, world // 4 + 2), push, {**common, **pages}
        yield pih._twohop_hop2_or_unpack, (1, 3), unpack, common
        yield pih._twohop_unpack_tail, (1, 3), (stage, end, rank, ready, output, signal), common


def _check_peer_bytes(world, count):
    ranks = [operands(world, world) for _ in range(world)]
    addresses = torch.tensor([values[4].data_ptr() for values in ranks], dtype=torch.int64)
    generator = torch.Generator().manual_seed(world)
    for owner, (cache, table, end, rank, stage, peers, output, _) in enumerate(ranks):
        cache.random_(0, 256, generator=generator)
        table.fill_(1)
        if count > world * 64 and world > 2 and owner < 2:
            table[0] = (-1, 2**31 - 1)[owner]
        rank.fill_(owner)
        end.fill_(count)
        peers.copy_(addresses)
        stage.fill_(201)
        output.fill_(173)

    expected = torch.full_like(ranks[0][6], 173)
    for token in range(count):
        row, owner = divmod(token, world)
        cache, table = ranks[owner][:2]
        page = int(table[row // 128])
        dst = expected[token // 64]
        for base, width in ((0, 128), (8192, 4)):
            start = base + (token % 64) * width
            if 0 <= page < cache.shape[0] // 2:
                src = cache[2 * page + row % 128 // 64]
                offset = base + (row % 64) * width
                dst[start:start + width] = src[offset:offset + width]
            else:
                dst[start:start + width] = 0

    # Each hop completes on all owners before any owner starts the next hop.
    for values in ranks[1::2]:
        for i in (0, 4, 6):
            values[i] = values[i].view(torch.int32)
    for step in zip(*map(_history_steps, ranks), strict=True):
        for kernel, grid, args, options in step:
            kernel[grid](*args, **options)
    for owner, values in enumerate(ranks):
        assert torch.equal(values[6].view(torch.uint8), expected), (world, count, owner)


def _check_prepared_copies():
    values = operands(world=1, stage_pages=2)
    cache, table, end, _, stage, addresses, output, _ = values
    addresses.fill_(stage.data_ptr())
    cache.random_(0, 256, generator=torch.Generator().manual_seed(42))
    table.fill_(1)
    end.fill_(128)
    history = _prepare(values)
    assert history() is output
    assert torch.equal(stage, cache[2:4]) and torch.equal(output, cache[2:4])
    history.functional()
    history.functional()
    table.fill_(2)
    result = history(table, end)
    assert torch.equal(stage, cache[4:6]) and torch.equal(result, cache[4:6])
    assert torch.equal(output, cache[2:4])


def test_interpreted_planar_history_peer_bytes():
    subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", __file__], check=True, timeout=120,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                 PYTHONPATH=os.pathsep.join(sys.path)),
    )


@pytest.mark.parametrize("pointer", ["*u8", "*i32"])
def test_planar_unpack_kernels_sm120_ptx_emit_evict_first(pointer):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    types = {torch.uint8: pointer, torch.int32: "*i32", torch.int64: "*i64", torch.bfloat16: "*bf16"}
    unpack = (pih._unpack, pih._unpack_direct_or_mrd, pih._twohop_hop2_or_unpack, pih._twohop_unpack_tail)
    for world in (2, 4, 8, 16):
        with torch.device("meta"):
            values = operands(world, 1024 // world)
        for kernel, _, args, options in _history_steps(values):
            signature = {name: types[arg.dtype] for name, arg in zip(kernel.arg_names, args)}
            constants = {name: options[name] for name in kernel.arg_names[len(args):]}
            compiled = triton_compile(
                ASTSource(fn=kernel, signature=signature, constexprs=constants),
                target=target, options={"num_warps": 4},
            )
            assert compiled.asm["cubin"].startswith(b"\x7fELF"), kernel.__name__
            if kernel in unpack:
                loads = [line for line in compiled.asm["ptx"].splitlines() if "ld.global" in line]
                assert sum("evict_first" in line for line in loads) >= 2, (kernel.__name__, loads)


def test_prepared_init_rejects_mixed_real_and_fake_operands():
    from torch._subclasses.fake_tensor import FakeTensorMode

    real = operands(2, 2)
    with FakeTensorMode():
        fake = operands(2, 2)
    mixed = list(real)
    mixed[4] = fake[4]
    with pytest.raises(ValueError, match="fake tensor mode"):
        _prepare(mixed)


@pytest.mark.parametrize("case", ["stage_is_output", "cache_is_stage", "packed_is_ready", "end_is_rank"])
def test_duplicate_object_identity_rejected_under_tracing_and_compile(case):
    from torch.fx.experimental.proxy_tensor import make_fx

    values = operands(1, 2)
    if case == "stage_is_output":
        def fn(cache, table, end, rank, stage, addresses, s0, s1, s2, s3):
            validate_planar_history(cache, table, end, rank, stage, addresses, stage, (s0, s1, s2, s3))
            return stage
        args = (*values[:6], *values[7])
    elif case == "cache_is_stage":
        def fn(table, end, rank, stage, addresses, output, s0, s1, s2, s3):
            validate_planar_history(stage, table, end, rank, stage, addresses, output, (s0, s1, s2, s3))
            return output
        args = (*values[1:7], *values[7])
    elif case == "packed_is_ready":
        def fn(cache, table, end, rank, stage, addresses, output, s0, s2, s3):
            validate_planar_history(cache, table, end, rank, stage, addresses, output, (s0, s0, s2, s3))
            return output
        args = (*values[:7], values[7][0], values[7][2], values[7][3])
    else:
        def fn(cache, table, end, stage, addresses, output, s0, s1, s2, s3):
            validate_planar_history(cache, table, end, end, stage, addresses, output, (s0, s1, s2, s3))
            return output
        args = (values[0], values[1], values[2], values[4], values[5], values[6], *values[7])

    with pytest.raises(ValueError, match="overlap"):
        make_fx(fn, tracing_mode="fake")(*args)
    compiled = torch.compile(fn, backend="eager")
    with pytest.raises(ValueError, match="overlap"):
        compiled(*args)


def test_validate_planar_history_compiles_single_fullgraph_frame():
    from torch._dynamo.testing import CompileCounter

    values = operands(1, 2)
    counter = CompileCounter()

    def fn(cache, table, end, rank, stage, addresses, output, s0, s1, s2, s3):
        validate_planar_history(cache, table, end, rank, stage, addresses, output, (s0, s1, s2, s3))
        return output + 0

    compiled = torch.compile(fn, backend=counter, fullgraph=True)
    out = compiled(*values[:7], *values[7])
    assert out.shape == values[6].shape
    assert counter.frame_count == 1


@pytest.mark.parametrize("case", ["stage_from_cache", "stage_from_output", "explicit_table_from_stage", "explicit_end_is_rank"])
def test_view_overlap_rejected_under_make_fx_fake_tracing(case):
    from torch.fx.experimental.proxy_tensor import make_fx

    values = operands(2, 2)
    cache, table, end, rank, stage, addresses, output, signals = values
    if case == "stage_from_cache":
        def fn(c, t, e, r, a, o, s0, s1, s2, s3):
            validate_planar_history(c, t, e, r, c[:stage.shape[0]], a, o, (s0, s1, s2, s3))
            return o
        for mode in ("fake", "real"):
            with pytest.raises(ValueError, match="overlap"):
                make_fx(fn, tracing_mode=mode)(cache, table, end, rank, addresses, output, *signals)
    elif case == "stage_from_output":
        def fn(c, t, e, r, a, o, s0, s1, s2, s3):
            validate_planar_history(c, t, e, r, o[:stage.shape[0]], a, o, (s0, s1, s2, s3))
            return o
        for mode in ("fake", "real"):
            with pytest.raises(ValueError, match="overlap"):
                make_fx(fn, tracing_mode=mode)(cache, table, end, rank, addresses, output, *signals)
    elif case == "explicit_table_from_stage":
        def fn(c, t, e, r, s, a, o, s0, s1, s2, s3):
            history = _prepare((c, t, e, r, s, a, o, (s0, s1, s2, s3))).functional()
            bad_table = s.view(torch.int32).flatten()[:t.numel()]
            return history(bad_table, e)
        with pytest.raises(ValueError, match="overlap"):
            make_fx(fn, tracing_mode="fake")(cache, table, end, rank, stage, addresses, output, *signals)
    else:
        eager_history = _prepare(values).functional()
        with pytest.raises(ValueError, match="overlap"):
            eager_history(table, rank)
        with pytest.raises(ValueError, match="overlap"):
            eager_history(cache.view(torch.int32).flatten()[:table.numel()], end)

        def fn(c, t, e, r, s, a, o, s0, s1, s2, s3):
            history = _prepare((c, t, e, r, s, a, o, (s0, s1, s2, s3))).functional()
            return history(t, r)
        with pytest.raises(ValueError, match="overlap"):
            make_fx(fn, tracing_mode="fake")(cache, table, end, rank, stage, addresses, output, *signals)


@pytest.mark.parametrize("target", ["cache", "stage", "output"])
def test_misaligned_pages_rejected_under_tracing_and_compile(target):
    from torch._dynamo.testing import CompileCounter
    from torch.fx.experimental.proxy_tensor import make_fx

    values = operands(1, 2)
    cache, table, end, rank, stage, addresses, output, signals = values
    target_tensor = {"cache": cache, "stage": stage, "output": output}[target]
    n_elems = target_tensor.numel()
    target_shape = tuple(target_tensor.shape)
    target_index = {"cache": 0, "stage": 4, "output": 6}[target]
    buf = torch.zeros(n_elems + 8, dtype=torch.uint8)
    misaligned = buf[1:1 + n_elems].view(target_shape)
    aligned = buf[4:4 + n_elems].view(target_shape)

    raw = bytearray(n_elems + 8)
    base_ptr = torch.frombuffer(raw, dtype=torch.uint8, count=1).data_ptr()
    aligned_off = (-base_ptr) % 4
    unaligned_off = (aligned_off + 1) % 4
    fb_aligned = torch.frombuffer(
        raw, dtype=torch.uint8, count=n_elems, offset=aligned_off
    ).view(target_shape)
    fb_unaligned = torch.frombuffer(
        raw, dtype=torch.uint8, count=n_elems, offset=unaligned_off
    ).view(target_shape)
    realign_slice = (-fb_unaligned.data_ptr()) % 4
    fb_realigned = torch.frombuffer(
        raw, dtype=torch.uint8, count=n_elems + realign_slice, offset=unaligned_off
    )[realign_slice : realign_slice + n_elems].view(target_shape)
    assert fb_aligned.storage_offset() == 0 and fb_aligned.data_ptr() % 4 == 0
    assert fb_unaligned.storage_offset() == 0 and fb_unaligned.data_ptr() % 4 != 0
    assert fb_realigned.storage_offset() == realign_slice != 0 and fb_realigned.data_ptr() % 4 == 0

    def make_fn():
        def fn(c, t, e, r, s, a, o, s0, s1, s2, s3):
            validate_planar_history(c, t, e, r, s, a, o, (s0, s1, s2, s3))
            return o + 0
        return fn

    def build_args(replacement):
        args = [cache, table, end, rank, stage, addresses, output, *signals]
        args[target_index] = replacement
        return args

    # Fake-mode make_fx keeps the runtime alignment guard without rejecting valid
    # non-zero-offset foreign slices whose effective data_ptr() is word-aligned.
    gm = make_fx(make_fn(), tracing_mode="fake")(*build_args(aligned))
    assert any(n.target is torch.ops.flare.planar_index_history_guard_storage.default for n in gm.graph.nodes)
    assert gm(*build_args(fb_realigned)).shape == output.shape
    with pytest.raises(ValueError, match="word-aligned"):
        gm(*build_args(misaligned))
    with pytest.raises(ValueError, match="word-aligned"):
        gm(*build_args(fb_unaligned))

    # Warmed eager-backend compiled graph rejects a subsequent misaligned view.
    compiled_eager = torch.compile(make_fn(), backend="eager")
    assert compiled_eager(*build_args(aligned)).shape == output.shape
    assert compiled_eager(*build_args(fb_realigned)).shape == output.shape
    with pytest.raises(ValueError, match="word-aligned"):
        compiled_eager(*build_args(misaligned))

    # In-graph misaligned slice creation is rejected under torch.compile.
    def internal_slice_fn(backing, c, t, e, r, s, a, o, s0, s1, s2, s3):
        bad = backing[1:1 + n_elems].view(target_shape)
        args = [c, t, e, r, s, a, o]
        args[target_index] = bad
        validate_planar_history(*args, (s0, s1, s2, s3))
        return args[6] + 0

    with pytest.raises(ValueError, match="word-aligned"):
        torch.compile(internal_slice_fn, backend="eager")(buf, *values[:7], *signals)
    with pytest.raises(ValueError, match="word-aligned"):
        torch.compile(internal_slice_fn, backend="inductor", fullgraph=True, dynamic=False)(
            buf, *values[:7], *signals
        )

    # Aligned non-zero offset compiles in a single fullgraph=True frame.
    counter = CompileCounter()
    out = torch.compile(make_fn(), backend=counter, fullgraph=True)(*build_args(aligned))
    assert out.shape == output.shape
    assert counter.frame_count == 1

    # Static Inductor accepts aligned non-zero-offset foreign slices and rejects both
    # zero-offset unaligned foreign buffers and misaligned slices without recompiling.
    compiled_realigned = torch.compile(make_fn(), backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_realigned(*build_args(fb_realigned)).shape == output.shape

    compiled_fb = torch.compile(make_fn(), backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_fb(*build_args(fb_aligned)).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="word-aligned"):
            compiled_fb(*build_args(fb_unaligned))

    compiled_slice = torch.compile(make_fn(), backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_slice(*build_args(aligned)).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        assert compiled_slice(*build_args(fb_realigned)).shape == output.shape
        with pytest.raises(ValueError, match="word-aligned"):
            compiled_slice(*build_args(misaligned))


def test_compiled_and_real_traced_overlap_rejection_preserves_disjoint_shared_backing():
    from torch.fx.experimental.proxy_tensor import make_fx

    values = operands(2, 2)
    cache, table, end, rank, stage, addresses, output, signals = values
    stage_bytes = stage.nbytes
    out_bytes = output.nbytes

    def validate_fn(c, t, e, r, s, a, o, s0, s1, s2, s3):
        validate_planar_history(c, t, e, r, s, a, o, (s0, s1, s2, s3))
        return o + 0

    # 1. Separate torch.frombuffer storage wrappers overlapping by 4 bytes under real make_fx tracing
    #    and on replay of the previously traced graph.
    backing = bytearray(stage_bytes + out_bytes)
    disjoint_stage = torch.frombuffer(backing, dtype=torch.uint8, count=stage_bytes).view_as(stage)
    disjoint_output = torch.frombuffer(
        backing, dtype=torch.uint8, offset=stage_bytes, count=out_bytes
    ).view_as(output)
    overlap_output = torch.frombuffer(
        backing, dtype=torch.uint8, offset=stage_bytes - 4, count=out_bytes
    ).view_as(output)
    assert disjoint_stage.untyped_storage()._cdata != overlap_output.untyped_storage()._cdata

    gm = make_fx(validate_fn, tracing_mode="real")(
        cache, table, end, rank, disjoint_stage, addresses, disjoint_output, *signals
    )
    assert any(n.target is torch.ops.flare.planar_index_history_guard_storage.default for n in gm.graph.nodes)
    with pytest.raises(ValueError, match="overlap"):
        gm(cache, table, end, rank, disjoint_stage, addresses, overlap_output, *signals)
    with pytest.raises(ValueError, match="overlap"):
        make_fx(validate_fn, tracing_mode="real")(
            cache, table, end, rank, disjoint_stage, addresses, overlap_output, *signals
        )

    # 2. Static Inductor allows disjoint shared-backing slices and rejects stage=output[:stage_pages]
    #    and separate-wrapper byte overlaps without recompiling.
    compiled_validate = torch.compile(validate_fn, backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_validate(cache, table, end, rank, stage, addresses, output, *signals).shape == output.shape
    shared_backing = torch.zeros((stage.shape[0] + output.shape[0], pih.PAGE_BYTES), dtype=torch.uint8)
    shared_stage = shared_backing[:stage.shape[0]]
    shared_output = shared_backing[stage.shape[0]:]
    assert compiled_validate(cache, table, end, rank, shared_stage, addresses, shared_output, *signals).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlap"):
            compiled_validate(
                cache, table, end, rank, output[:stage.shape[0]], addresses, output, *signals
            )
        with pytest.raises(ValueError, match="overlap"):
            compiled_validate(
                cache, table, end, rank, disjoint_stage, addresses, overlap_output, *signals
            )

    # 3. Compiled functional call rejects explicit table backed by stage without recompiling or mutating stage.
    history = _prepare(values).functional()
    history._copy = lambda t, e, o: stage.fill_(9)
    history.consume = lambda sig: None

    compiled_func = torch.compile(
        lambda t, e: history(t, e), backend="inductor", fullgraph=True, dynamic=False
    )
    stage.fill_(3)
    assert compiled_func(table, end).shape == output.shape
    assert (stage == 9).all()
    stage.fill_(3)
    snapshot = stage.clone()
    bad_table = stage.view(torch.int32).flatten()[:table.numel()]
    assert bad_table is not stage and bad_table.shape == table.shape and bad_table.stride() == table.stride()
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlap"):
            compiled_func(bad_table, end)
    assert torch.equal(stage, snapshot)

    # 4. Eager torch.func.functionalize unwraps real buffers to enforce exact data_ptr alignment
    #    and separate-wrapper overlap without rejecting aligned non-zero-offset foreign slices.
    func_validate = torch.func.functionalize(validate_fn)
    raw = bytearray(stage_bytes + 8)
    base_ptr = torch.frombuffer(raw, dtype=torch.uint8, count=1).data_ptr()
    unaligned_off = 1 if base_ptr % 4 == 0 else 0
    fb_unaligned_stage = torch.frombuffer(
        raw, dtype=torch.uint8, count=stage_bytes, offset=unaligned_off
    ).view_as(stage)
    realign = (-fb_unaligned_stage.data_ptr()) % 4
    fb_realigned_stage = torch.frombuffer(
        raw, dtype=torch.uint8, count=stage_bytes + realign, offset=unaligned_off
    )[realign : realign + stage_bytes].view_as(stage)
    assert func_validate(cache, table, end, rank, fb_realigned_stage, addresses, output, *signals).shape == output.shape
    with pytest.raises(ValueError, match="word-aligned"):
        func_validate(cache, table, end, rank, fb_unaligned_stage, addresses, output, *signals)
    with pytest.raises(ValueError, match="overlap"):
        func_validate(cache, table, end, rank, disjoint_stage, addresses, overlap_output, *signals)

    # 5. Dynamic-shape fullgraph Inductor derives slice offset from a symbolic input dimension,
    #    admitting aligned offsets and rejecting misaligned offsets without recompiling.
    dyn_backing = torch.zeros(stage_bytes + 32, dtype=torch.uint8)

    def dynamic_offset_fn(backing_buf, offset_carrier, c, t, e, r, a, o, s0, s1, s2, s3):
        off = offset_carrier.shape[0]
        sliced = backing_buf[off : off + stage_bytes].view_as(stage)
        validate_planar_history(c, t, e, r, sliced, a, o, (s0, s1, s2, s3))
        return o + 0

    compiled_dyn = torch.compile(dynamic_offset_fn, backend="inductor", fullgraph=True, dynamic=True)
    assert compiled_dyn(
        dyn_backing, torch.empty(12, dtype=torch.uint8), cache, table, end, rank, addresses, output, *signals
    ).shape == output.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        assert compiled_dyn(
            dyn_backing, torch.empty(16, dtype=torch.uint8), cache, table, end, rank, addresses, output, *signals
        ).shape == output.shape
        with pytest.raises(ValueError, match="word-aligned"):
            compiled_dyn(
                dyn_backing, torch.empty(5, dtype=torch.uint8), cache, table, end, rank, addresses, output, *signals
            )


if __name__ == "__main__":
    _check_prepared_copies()
    for world in (2, 4, 8, 16):
        _check_peer_bytes(world, 255 if world == 2 else 65)
    for world in (4, 8):
        _check_peer_bytes(world, world * 64 + 1)
