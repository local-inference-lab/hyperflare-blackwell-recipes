"""Exact paired-column packing and bounded shared-buffer contracts on the host."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import column_pair_gather


def fields(rows, rank, variation):
    first = (torch.arange(rows * 224, dtype=torch.int32) + 257 * rank + variation).short().view(rows, 224)
    second = (torch.arange(rows * 56, dtype=torch.int32) * 1048583 + 1069547520 + 193 * rank + variation).view(rows, 56)
    first[0, :4] = torch.tensor([0, -32768, 32704, -64], dtype=torch.int16)
    second[0, :4] = torch.tensor([0, -2147483648, 2143289345, -4194303], dtype=torch.int32)
    return first.view(torch.bfloat16), second.view(torch.float32)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("rows", [16, 128, 1025, 4096])
def test_paired_columns_preserve_bits_and_partial_chunks(monkeypatch, rows, functional):
    runtime = SimpleNamespace(world_size=16, heads_per_rank=1, query_head_dim=336, max_batch_size=1024,
                              offset=0, variation=0)

    class Gather:
        def __init__(self, source, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            self.output = None

        def __call__(self, source):
            count = source.shape[0]
            parts = []
            for rank in range(16):
                first, second = fields(rows, rank, runtime.variation)
                parts.append(torch.cat((first, second.view(torch.bfloat16)), dim=1)[runtime.offset:runtime.offset + count])
            assert torch.equal(source.view(torch.int16), parts[0].view(torch.int16))
            result = torch.cat(parts, dim=1)
            if self.output is not None:
                self.output.copy_(result)
                result = self.output
            runtime.offset += count
            return result

    monkeypatch.setattr(column_pair_gather, 'PreparedAllGather', Gather)
    first, second = fields(rows, 0, 0)
    output_first = torch.empty((rows, 3584), dtype=torch.bfloat16)
    output_second = torch.empty((rows, 896), dtype=torch.float32)
    buffers = {}
    operation = column_pair_gather.PreparedColumnPairGather(first, second, output_first, output_second,
        runtime=runtime, session=None, coordinator=None, name='columns', buffers=buffers)
    assert operation.send.shape == (min(rows, 1024), 336)
    assert operation.received.shape == (min(rows, 1024), 5376)
    if functional:
        operation.functional(session=None)
    for variation in range(3):
        runtime.variation, runtime.offset = variation, 0
        left, right = fields(rows, 0, variation)
        first.copy_(left)
        second.copy_(right)
        if not functional:
            operation.send.fill_(torch.nan)
            operation.received.fill_(torch.nan)
        output_first, output_second = operation(first, second) if functional else operation()
        expected_first = torch.cat([fields(rows, rank, variation)[0] for rank in range(16)], dim=1)
        expected_second = torch.cat([fields(rows, rank, variation)[1] for rank in range(16)], dim=1)
        assert torch.equal(output_first.view(torch.int16), expected_first.view(torch.int16))
        assert torch.equal(output_second.view(torch.int32), expected_second.view(torch.int32))
        assert runtime.offset == rows


@pytest.mark.parametrize("columns,max_rows", [(335, 1024), (336, 0), (344, 1024)])
def test_paired_columns_reject_channel_mismatch(columns, max_rows):
    first, second = fields(16, 0, 0)
    with pytest.raises(ValueError):
        column_pair_gather.validate_columns(first, second, torch.empty((16, 3584), dtype=torch.bfloat16),
            torch.empty((16, 896)), world=16, columns=columns, max_rows=max_rows)


def test_paired_columns_reject_strided_transport_inputs():
    first = torch.empty((16, 225), dtype=torch.bfloat16)[:, :224]
    second = torch.empty((16, 56), dtype=torch.float32)
    with pytest.raises(ValueError, match='contiguous'):
        column_pair_gather.validate_columns(first, second, torch.empty((16, 3584), dtype=torch.bfloat16),
            torch.empty((16, 896)), world=16, columns=336, max_rows=1024)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_paired_columns_reject_live_aliases_and_allow_disjoint_storage_views(device):
    first = torch.empty((16, 224), dtype=torch.bfloat16, device=device)
    second = torch.empty((16, 56), dtype=torch.float32, device=device)
    shared = torch.empty(2 * 16 * 3584, dtype=torch.bfloat16, device=device)
    output_first = shared[:16 * 3584].view(16, 3584)
    output_second = torch.empty((16, 896), dtype=torch.float32, device=device)

    def validate(source=first, target=output_second):
        column_pair_gather.validate_columns(source, second, output_first, target,
            world=16, columns=336, max_rows=1024)

    validate()
    validate(shared[16 * 3584:16 * (3584 + 224)].view(16, 224))
    with pytest.raises(ValueError, match='overlaps: first and output_first'):
        validate(shared[:16 * 224].view(16, 224))
    with pytest.raises(ValueError, match='overlaps: output_first and output_second'):
        validate(target=shared[:16 * 896 * 2].view(torch.float32).view(16, 896))


def test_paired_columns_reject_aliased_caller_transport_buffers():
    first, second = fields(16, 0, 0)
    received = torch.empty((16, 5376), dtype=torch.bfloat16)
    send = received.view(-1)[:16 * 336].view(16, 336)
    runtime = SimpleNamespace(world_size=16, heads_per_rank=1, query_head_dim=336, max_batch_size=1024)
    with pytest.raises(ValueError, match='overlaps: send and received'):
        column_pair_gather.PreparedColumnPairGather(first, second,
            torch.empty((16, 3584), dtype=torch.bfloat16), torch.empty((16, 896)),
            runtime=runtime, session=None, coordinator=None, name='columns', buffers=dict(send=send, received=received))


def test_paired_columns_preserve_fake_tensor_storage_identity():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        first = torch.empty((16, 224), dtype=torch.bfloat16)
        second = torch.empty((16, 56), dtype=torch.float32)
        output_first = torch.empty((16, 3584), dtype=torch.bfloat16)
        output_second = torch.empty((16, 896), dtype=torch.float32)
        column_pair_gather.validate_columns(first, second, output_first, output_second,
            world=16, columns=336, max_rows=1024)
        with pytest.raises(ValueError, match='overlaps'):
            column_pair_gather.validate_columns(output_first.view(-1)[:16 * 224].view(16, 224),
                second, output_first, output_second, world=16, columns=336, max_rows=1024)


def test_projection_precision_gate_rejects_accuracy_regression():
    from qualify.kimi_latent_prefill import check_projection_gate

    reference = torch.tensor([[1., 2.], [0., 0.]], dtype=torch.bfloat16)
    control = reference.clone()
    control[0, 0] += 1 / 128
    result = check_projection_gate(control, reference, reference)
    assert result['row']['relative_l2'] == 0
    with pytest.raises(AssertionError, match='regresses'):
        check_projection_gate(reference, control, reference)
    wrong_zero = reference.clone()
    wrong_zero[1, 0] = 1e-4
    with pytest.raises(AssertionError, match='zero-reference'):
        check_projection_gate(control, wrong_zero, reference)


def test_projection_precision_gate_checks_worst_row_independently():
    from qualify.kimi_latent_prefill import check_projection_gate

    reference = torch.tensor([[1., 1.], [100., 100.]], dtype=torch.bfloat16)
    control = torch.tensor([[1.05, 1.05], [100.9, 100.9]], dtype=torch.bfloat16)
    candidate = torch.tensor([[1.08, 1.08], [100., 100.]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match='worst_row_relative_l2'):
        check_projection_gate(control, candidate, reference)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("rows", [16, 128, 2048])
def test_paired_columns_dma_pack_and_unpack_bit_exact(monkeypatch, device, functional, rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    runtime = SimpleNamespace(world_size=16, shard_capacity=2048 * 336 * 2, offset=0, variation=0)
    monkeypatch.setattr(column_pair_gather, "_is_dma_runtime", lambda rt: rt is runtime)

    class DmaGather:
        def __init__(self, source, output, **kwargs):
            assert tuple(output.shape) == (16, source.shape[0], source.shape[1])
            self.output = output
            self.shape = tuple(output.shape)

        def functional(self, *, session):
            self.output = None

        def __call__(self, source):
            count = source.shape[0]
            parts = []
            for rank in range(16):
                first, second = fields(rows, rank, runtime.variation)
                part = torch.cat((first, second.view(torch.bfloat16)), dim=1)[runtime.offset:runtime.offset + count]
                parts.append(part.to(source.device))
            assert torch.equal(source.view(torch.int16), parts[0].view(torch.int16))
            result = torch.stack(parts, dim=0).contiguous()
            if self.output is not None:
                self.output.copy_(result)
                result = self.output
            runtime.offset += count
            return result

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", DmaGather)
    first, second = (t.to(device) for t in fields(rows, 0, 0))
    output_first = torch.empty((rows, 3584), dtype=torch.bfloat16, device=device)
    output_second = torch.empty((rows, 896), dtype=torch.float32, device=device)
    buffers = {}
    op = column_pair_gather.PreparedColumnPairGather(
        first, second, output_first, output_second,
        runtime=runtime, session=None, coordinator=None, name="dma_cols", buffers=buffers,
    )
    assert op.dma is True
    assert op.received.shape == (16, rows, 336)
    if functional:
        op.functional(session=None)
    for variation in range(2):
        runtime.variation, runtime.offset = variation, 0
        left, right = (t.to(device) for t in fields(rows, 0, variation))
        first.copy_(left)
        second.copy_(right)
        out1, out2 = op(first, second) if functional else op()
        expected_first = torch.cat([fields(rows, rank, variation)[0] for rank in range(16)], dim=1).to(device)
        expected_second = torch.cat([fields(rows, rank, variation)[1] for rank in range(16)], dim=1).to(device)
        assert torch.equal(out1.view(torch.int16), expected_first.view(torch.int16))
        assert torch.equal(out2.view(torch.int32), expected_second.view(torch.int32))
        assert runtime.offset == rows

    if device == "cuda" and rows == 128 and functional:
        # Verify Triton pack/unpack trace cleanly through torch.compile with dtype-reinterpreted views.
        def compiled_roundtrip(f, s):
            send = torch.empty((rows, 336), dtype=torch.bfloat16, device=device)
            column_pair_gather._pack_columns(f, s, send, 224)
            rec = send.unsqueeze(0).expand(16, rows, 336).contiguous()
            o1 = torch.empty((rows, 3584), dtype=torch.bfloat16, device=device)
            o2 = torch.empty((rows, 896), dtype=torch.float32, device=device)
            column_pair_gather._unpack_dma_columns(rec, o1, o2, 16, 224, 56)
            return o1, o2

        fn = torch.compile(compiled_roundtrip, fullgraph=True)
        o1, o2 = fn(first, second)
        assert torch.equal(o1.view(torch.int16), first.repeat(1, 16).view(torch.int16))
        assert torch.equal(o2.view(torch.int32), second.repeat(1, 16).view(torch.int32))


def test_validate_columns_rejects_bad_types_strides_neg_and_grid_limits():
    first, second = fields(16, 0, 0)
    out1 = torch.empty((16, 3584), dtype=torch.bfloat16)
    out2 = torch.empty((16, 896), dtype=torch.float32)

    with pytest.raises(ValueError):
        column_pair_gather.validate_columns(first, second, out1, out2, world=16, columns=336.0, max_rows=1024)
    with pytest.raises(ValueError):
        column_pair_gather.validate_columns(first, second, out1, out2, world=True, columns=336, max_rows=1024)
    with pytest.raises(ValueError):
        column_pair_gather.validate_columns(first, second, out1, out2, world=16, columns=336, max_rows=True)
    with pytest.raises(TypeError, match="tensor"):
        column_pair_gather.validate_columns("not-a-tensor", second, out1, out2, world=16, columns=336, max_rows=1024)
    with pytest.raises(ValueError, match="strided"):
        sparse = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.int64),
            torch.empty(0, dtype=torch.bfloat16),
            (16, 224),
            check_invariants=False,
        )
        column_pair_gather.validate_columns(sparse, second, out1, out2, world=16, columns=336, max_rows=1024)
    with pytest.raises(ValueError, match="lazy-negated"):
        column_pair_gather.validate_columns(first, torch._neg_view(second), out1, out2, world=16, columns=336, max_rows=1024)

    # Singleton trailing dimension with non-unit final stride passes is_contiguous() in PyTorch
    # but fails dtype reinterpretation; validate_columns must reject it upfront.
    singleton_f = torch.empty((8, 6), dtype=torch.bfloat16)
    singleton_s_raw = torch.empty((16,), dtype=torch.float32)
    singleton_s = torch.as_strided(singleton_s_raw, (8, 1), (1, 2))
    assert singleton_s.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        column_pair_gather.validate_columns(
            singleton_f,
            singleton_s,
            torch.empty((8, 12), dtype=torch.bfloat16),
            torch.empty((8, 2), dtype=torch.float32),
            world=2,
            columns=8,
            max_rows=8,
        )

    # CUDA gridDim.y world limit and gridDim.x row limit on meta tensors.
    with pytest.raises(ValueError, match="gridDim.y"):
        column_pair_gather.validate_columns(
            torch.empty((1, 6), dtype=torch.bfloat16, device="meta"),
            torch.empty((1, 1), dtype=torch.float32, device="meta"),
            torch.empty((1, 6 * 65536), dtype=torch.bfloat16, device="meta"),
            torch.empty((1, 65536), dtype=torch.float32, device="meta"),
            world=65536,
            columns=8,
            max_rows=1,
        )


def test_frombuffer_alignment_foreign_overlap_and_functional_wrappers():
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    raw = bytearray(64 * 1024)
    # Adjacent non-overlapping slices from one backing buffer are accepted, and input-input overlap is allowed.
    f_buf = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 6, offset=0).view(8, 6)
    s_alias = torch.frombuffer(raw, dtype=torch.float32, count=8 * 1, offset=0).view(8, 1)
    o1_adj = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 12, offset=8 * 6 * 2).view(8, 12)
    o2_adj = torch.frombuffer(raw, dtype=torch.float32, count=8 * 2, offset=8 * 6 * 2 + 8 * 12 * 2).view(8, 2)
    column_pair_gather.validate_columns(f_buf, s_alias, o1_adj, o2_adj, world=2, columns=8, max_rows=8)

    # Separate frombuffer wrappers overlapping on physical bytes must be rejected.
    o1_overlap = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 12, offset=16).view(8, 12)
    with pytest.raises(ValueError, match="overlaps: first and output_first"):
        column_pair_gather.validate_columns(f_buf, s_alias, o1_overlap, o2_adj, world=2, columns=8, max_rows=8)

    # Misaligned odd byte offsets must be rejected.
    f_misaligned = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 6, offset=1).view(8, 6)
    with pytest.raises(ValueError, match="naturally aligned"):
        column_pair_gather.validate_columns(f_misaligned, s_alias, o1_adj, o2_adj, world=2, columns=8, max_rows=8)

    # Mixed FunctionalTensor + concrete tensors.
    with FunctionalTensorMode():
        wf = FunctionalTensor.to_functional(f_buf)
        wf_mis = FunctionalTensor.to_functional(f_misaligned)
    column_pair_gather.validate_columns(wf, s_alias, o1_adj, o2_adj, world=2, columns=8, max_rows=8)
    with pytest.raises(ValueError, match="overlaps: first and output_first"):
        column_pair_gather.validate_columns(wf, s_alias, o1_overlap, o2_adj, world=2, columns=8, max_rows=8)
    with pytest.raises(ValueError, match="naturally aligned"):
        column_pair_gather.validate_columns(wf_mis, s_alias, o1_adj, o2_adj, world=2, columns=8, max_rows=8)


def test_init_validation_allocator_guards_and_no_cache_poisoning(monkeypatch):
    first = torch.zeros((8, 6), dtype=torch.bfloat16)
    second = torch.zeros((8, 1), dtype=torch.float32)
    out1 = torch.empty((8, 12), dtype=torch.bfloat16)
    out2 = torch.empty((8, 2), dtype=torch.float32)

    # Invalid runtime, invalid world, and 1D inputs raise ValueError before shape[1] indexing or division.
    with pytest.raises(ValueError, match="runtime"):
        column_pair_gather.PreparedColumnPairGather(
            first, second, out1, out2, runtime=None, session=None, coordinator=None, name="x", buffers={}
        )
    dma_rt = SimpleNamespace(world_size=2, shard_capacity=8 * 8 * 2)
    monkeypatch.setattr(column_pair_gather, "_is_dma_runtime", lambda rt: rt is dma_rt)
    with pytest.raises(ValueError, match="matrices"):
        column_pair_gather.PreparedColumnPairGather(
            first.view(-1), second, out1, out2, runtime=dma_rt, session=None, coordinator=None, name="x", buffers={}
        )

    # Bad allocator returns (undersized or aliasing output) fail cleanly without poisoning caller buffers dict.
    class _ShortAllocator:
        def zeros(self, shape, dtype):
            if len(shape) == 2:
                return torch.zeros((shape[0] - 1, shape[1]), dtype=dtype)
            return torch.zeros((shape[0], shape[1] - 1, shape[2]), dtype=dtype)

    buffers = {}
    with pytest.raises(ValueError, match="incompatible geometry"):
        column_pair_gather.PreparedColumnPairGather(
            first, second, out1, out2, runtime=dma_rt, session=None, coordinator=None,
            name="x", buffers=buffers, allocator=_ShortAllocator(),
        )
    assert buffers == {}

    raw_shared = torch.zeros(2 * 8 * 8, dtype=torch.bfloat16)
    out1_shared = raw_shared[: 8 * 12].view(8, 12)

    class _AliasOutAllocator:
        def zeros(self, shape, dtype):
            if len(shape) == 2:
                return torch.zeros(shape, dtype=dtype)
            return raw_shared[: shape[0] * shape[1] * shape[2]].view(shape)

    buffers2 = {}
    with pytest.raises(ValueError, match="overlaps"):
        column_pair_gather.PreparedColumnPairGather(
            first, second, out1_shared, out2, runtime=dma_rt, session=None, coordinator=None,
            name="x", buffers=buffers2, allocator=_AliasOutAllocator(),
        )
    assert buffers2 == {}

    # Failure during PreparedAllGather construction also leaves caller buffers untouched.
    class _FailingGather:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("collective init failed")

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", _FailingGather)
    buffers3 = {}
    with pytest.raises(RuntimeError, match="collective init failed"):
        column_pair_gather.PreparedColumnPairGather(
            first, second, out1, out2, runtime=dma_rt, session=None, coordinator=None,
            name="x", buffers=buffers3,
        )
    assert buffers3 == {}


def test_execution_input_validation_lifecycle_and_concurrency_contracts(monkeypatch):
    runtime = SimpleNamespace(world_size=2, heads_per_rank=1, query_head_dim=8, max_batch_size=4)
    gather_calls = []

    class _StubGather:
        def __init__(self, source, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            self.output = None

        def __call__(self, source):
            gather_calls.append(tuple(source.shape))
            res = source.repeat(1, 2)
            if self.output is not None:
                self.output.copy_(res)
                return self.output
            return res

    finish_calls = []
    seen_send_buffers = []

    class _StubConcurrent:
        def __init__(self, part, **kwargs):
            self.part = part
            seen_send_buffers.append(kwargs.get("send_buffer"))

        def functional(self, *, session):
            pass

        def start(self, send, **kwargs):
            return SimpleNamespace(output=send.repeat(1, 2))

        def finish(self, token, dep):
            finish_calls.append(token)
            return token.output

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", _StubGather)
    monkeypatch.setattr(column_pair_gather, "ConcurrentAllGather", _StubConcurrent)

    first = torch.zeros((8, 6), dtype=torch.bfloat16)
    second = torch.zeros((8, 1), dtype=torch.float32)
    out1 = torch.empty((8, 12), dtype=torch.bfloat16)
    out2 = torch.empty((8, 2), dtype=torch.float32)
    op = column_pair_gather.PreparedColumnPairGather(
        first, second, out1, out2, runtime=runtime, session=None, coordinator=None, name="life", buffers={}
    )
    assert (op.rows, op.chunk_rows) == (8, 4)

    # Bound __call__ accepts op() and exact bound operands, rejects partial/replacement operands.
    op()
    op(first, second)
    with pytest.raises(ValueError, match="bound paired gather"):
        op(first)
    with pytest.raises(ValueError, match="bound paired gather"):
        op(first.clone(), second)

    # Multi-chunk enable_concurrent rejects send_buffer; repeated enable_concurrent fails.
    with pytest.raises(ValueError, match="single paired-gather chunk"):
        op.enable_concurrent(
            workspace=None, session=None, parallel_plans=(),
            send_buffer=torch.zeros((4, 8), dtype=torch.bfloat16),
        )
    op.enable_concurrent(workspace=None, session=None, parallel_plans=())
    with pytest.raises(ValueError, match="already enabled"):
        op.enable_concurrent(workspace=None, session=None, parallel_plans=())

    # Bound multi-chunk start() is rejected to prevent chunk 1 from overwriting chunk 0 in shared received.
    with pytest.raises(ValueError, match="requires functional"):
        op.start(first, second)

    # functional() is idempotent, repeated enable_concurrent fails, and calling enable_concurrent
    # after functional() on a fresh instance is rejected with "must be enabled before functional()".
    assert op.functional(session=None) is op
    assert op.functional(session=None) is op
    with pytest.raises(ValueError, match="already enabled"):
        op.enable_concurrent(workspace=None, session=None, parallel_plans=())
    op_post_func = column_pair_gather.PreparedColumnPairGather(
        first, second, out1, out2, runtime=runtime, session=None, coordinator=None, name="post_func", buffers={}
    ).functional(session=None)
    with pytest.raises(ValueError, match="must be enabled before functional"):
        op_post_func.enable_concurrent(workspace=None, session=None, parallel_plans=())

    # Negative heads_per_rank and query_head_dim cannot cancel into a positive channel width.
    neg_rt = SimpleNamespace(world_size=2, heads_per_rank=-2, query_head_dim=-4, max_batch_size=8)
    with pytest.raises(ValueError, match="positive row capacity"):
        column_pair_gather.PreparedColumnPairGather(
            first, second, out1, out2, runtime=neg_rt, session=None, coordinator=None, name="neg_rt", buffers={}
        )

    # After functional(), multi-chunk start() validates inputs and finish() validates pending handles before work.
    with pytest.raises(ValueError, match="prepared geometry"):
        op.start(first, torch.zeros((8, 2), dtype=torch.float32))
    pending = op.start(first, second)
    dep = torch.zeros(1)
    with pytest.raises(TypeError, match="PendingColumnPairGather"):
        op.finish("bad", dep)
    with pytest.raises(ValueError, match="different operation"):
        op.finish(column_pair_gather.PendingColumnPairGather(pending.chunks, owner=None), dep)
    with pytest.raises(ValueError, match="different operation"):
        op.finish(column_pair_gather.PendingColumnPairGather(pending.chunks, owner=object()), dep)
    with pytest.raises(ValueError, match="do not match prepared concurrency"):
        op.finish(column_pair_gather.PendingColumnPairGather(pending.chunks[:1], owner=op), dep)
    with pytest.raises(ValueError, match="chunk bounds"):
        bad_chunks = ((0, 3, pending.chunks[0][2]), pending.chunks[1])
        op.finish(column_pair_gather.PendingColumnPairGather(bad_chunks, owner=op), dep)
    with pytest.raises(ValueError, match="invalid collective token"):
        bad_tok_chunks = (pending.chunks[0], (4, 8, SimpleNamespace(output=None)))
        op.finish(column_pair_gather.PendingColumnPairGather(bad_tok_chunks, owner=op), dep)
    with pytest.raises(ValueError, match="prepared device"):
        op.finish(pending, torch.empty(1, device="meta"))
    assert finish_calls == []
    o1_fin, o2_fin = op.finish(pending, dep)
    assert (o1_fin.shape, o2_fin.shape) == ((8, 12), (8, 2))

    # Single-chunk enable_concurrent narrows an oversized send_buffer to (chunk_rows, columns)
    # and start() rejects replacement inputs aliasing that persistent send_buffer.
    single_rt = SimpleNamespace(world_size=2, heads_per_rank=1, query_head_dim=8, max_batch_size=8)
    op_single = column_pair_gather.PreparedColumnPairGather(
        first, second, out1, out2, runtime=single_rt, session=None, coordinator=None, name="single", buffers={}
    )
    oversized_send = torch.zeros((16, 8), dtype=torch.bfloat16)
    seen_send_buffers.clear()
    op_single.enable_concurrent(workspace=None, session=None, parallel_plans=(), send_buffer=oversized_send)
    assert len(seen_send_buffers) == 1
    assert tuple(seen_send_buffers[0].shape) == (8, 8)
    aliased_first = oversized_send.view(-1)[: 8 * 6].view(8, 6)
    with pytest.raises(ValueError, match="overlaps: first and send_buffer"):
        op_single.start(aliased_first, second)
    aliased_rec_first = op_single.received.view(-1)[: 8 * 6].view(8, 6)
    with pytest.raises(ValueError, match="overlaps: first and received"):
        op_single.start(aliased_rec_first, second)
    single_pending = op_single.start(first, second)
    assert op_single.finish(single_pending, dep)[0].shape == (8, 12)

    # Functional __call__ rejects wrong widths, rows, dtype, stride, neg, and misaligned buffers before gather.
    calls_before = len(gather_calls)
    with pytest.raises(ValueError, match="prepared geometry"):
        op(first, torch.zeros((8, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="prepared geometry"):
        op(torch.zeros((4, 6), dtype=torch.bfloat16), torch.zeros((4, 1), dtype=torch.float32))
    with pytest.raises(TypeError, match="BF16"):
        op(torch.zeros((8, 6), dtype=torch.float32), second)
    with pytest.raises(TypeError, match="FP32"):
        op(first, torch.zeros((8, 1), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        op(torch.zeros((8, 7), dtype=torch.bfloat16)[:, :6], second)
    with pytest.raises(ValueError, match="lazy-negated"):
        op(first, torch._neg_view(second))
    raw_bad = bytearray(1024)
    mis_f = torch.frombuffer(raw_bad, dtype=torch.bfloat16, count=8 * 6, offset=1).view(8, 6)
    with pytest.raises(ValueError, match="naturally aligned"):
        op(mis_f, second)
    assert len(gather_calls) == calls_before


def test_escaped_fake_tensor_skips_cuda_device_context_and_allocates_safely(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

    with FakeTensorMode():
        f = torch.empty((8, 6), dtype=torch.bfloat16, device="cuda:1")
        s = torch.empty((8, 1), dtype=torch.float32, device="cuda:1")
        o1 = torch.empty((8, 12), dtype=torch.bfloat16, device="cuda:1")
        o2 = torch.empty((8, 2), dtype=torch.float32, device="cuda:1")
        send = torch.empty((8, 8), dtype=torch.bfloat16, device="cuda:1")
        rec = torch.empty((2, 8, 8), dtype=torch.bfloat16, device="cuda:1")

    entered = []
    launched = []

    class _SpyDevice(torch.cuda.device):
        def __enter__(self):
            entered.append(self.idx)
            return super().__enter__()

    class _FakeWrapped:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self.kernel, grid, args, kwargs))

            return _launch

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrapped)

    # Escaped FakeTensor allocation in __init__ uses new_zeros without real CUDA initialization.
    class _NoopGather:
        def __init__(self, source, output, **kwargs):
            self.output = output

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", _NoopGather)
    rt = SimpleNamespace(world_size=2, heads_per_rank=1, query_head_dim=8, max_batch_size=8)
    op = column_pair_gather.PreparedColumnPairGather(
        f, s, o1, o2, runtime=rt, session=None, coordinator=None, name="fake", buffers={}
    )
    assert op.send.device == f.device
    assert op.received.device == f.device

    # _pack_columns and _unpack_dma_columns skip torch.cuda.device on escaped cuda:1 FakeTensors.
    column_pair_gather._pack_columns(f, s, send, 6)
    column_pair_gather._unpack_dma_columns(rec, o1, o2, 2, 6, 1)
    assert entered == []
    assert [entry[0] for entry in launched] == [
        column_pair_gather._pack_column_pair_kernel,
        column_pair_gather._unpack_dma_column_pair_kernel,
    ]

    # Python FunctionalTensor around escaped cuda:1 FakeTensors unwraps to FakeTensor and skips
    # torch.cuda.device even when passed in isolation (without bare FakeTensor siblings).
    with FunctionalTensorMode():
        ft_f = FunctionalTensor.to_functional(f)
    assert isinstance(column_pair_gather._unwrap_tensor(ft_f), type(f))
    with column_pair_gather._launch_device_context(ft_f):
        pass
    assert entered == []


def test_shared_buffers_reuse_across_capacities_and_rank_major_layouts(monkeypatch):
    class _StubGather:
        def __init__(self, source, output, **kwargs):
            self.source = source
            self.output = output

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", _StubGather)

    # 1. Ordinary layout: shrinking (8 -> 4) reuses the exact same backing storage, and
    # growing (8 -> 12) reallocates once and is then reused by smaller capacities (12 -> 6).
    rt_ord = SimpleNamespace(world_size=2, heads_per_rank=1, query_head_dim=8, max_batch_size=16)
    buffers_ord = {}

    def _mk_ord(rows):
        return column_pair_gather.PreparedColumnPairGather(
            torch.zeros((rows, 6), dtype=torch.bfloat16),
            torch.zeros((rows, 1), dtype=torch.float32),
            torch.empty((rows, 12), dtype=torch.bfloat16),
            torch.empty((rows, 2), dtype=torch.float32),
            runtime=rt_ord,
            session=None,
            coordinator=None,
            name=f"ord_{rows}",
            buffers=buffers_ord,
        )

    op8 = _mk_ord(8)
    send8_cdata = buffers_ord["send"].untyped_storage()._cdata
    rec8_cdata = buffers_ord["received"].untyped_storage()._cdata
    assert buffers_ord["send"].nbytes == 8 * 8 * 2
    assert buffers_ord["received"].nbytes == 8 * 16 * 2
    assert op8.send.untyped_storage()._cdata == send8_cdata
    assert op8.received.untyped_storage()._cdata == rec8_cdata

    op4 = _mk_ord(4)
    assert buffers_ord["send"].untyped_storage()._cdata == send8_cdata
    assert buffers_ord["received"].untyped_storage()._cdata == rec8_cdata
    assert op4.send.shape == (4, 8) and op4.send.untyped_storage()._cdata == send8_cdata
    assert op4.received.shape == (4, 16) and op4.received.untyped_storage()._cdata == rec8_cdata

    op12 = _mk_ord(12)
    send12_cdata = buffers_ord["send"].untyped_storage()._cdata
    rec12_cdata = buffers_ord["received"].untyped_storage()._cdata
    assert op12.send.untyped_storage()._cdata == send12_cdata
    assert op12.received.untyped_storage()._cdata == rec12_cdata
    assert buffers_ord["send"].shape == (12, 8) and buffers_ord["send"].nbytes == 12 * 8 * 2
    assert buffers_ord["received"].shape == (12, 16) and buffers_ord["received"].nbytes == 12 * 16 * 2
    op6 = _mk_ord(6)
    assert op6.send.untyped_storage()._cdata == send12_cdata
    assert op6.received.untyped_storage()._cdata == rec12_cdata
    assert sum(t.nbytes for t in buffers_ord.values()) == 12 * (8 + 16) * 2

    # 2. Rank-major DMA layout: received_dma is reused across decreasing and growing capacities.
    dma_rt = SimpleNamespace(world_size=2, shard_capacity=2 * 16 * 8 * 2)
    monkeypatch.setattr(column_pair_gather, "_is_dma_runtime", lambda rt: rt is dma_rt)
    buffers_dma = {}

    def _mk_dma(rows):
        return column_pair_gather.PreparedColumnPairGather(
            torch.zeros((rows, 6), dtype=torch.bfloat16),
            torch.zeros((rows, 1), dtype=torch.float32),
            torch.empty((rows, 12), dtype=torch.bfloat16),
            torch.empty((rows, 2), dtype=torch.float32),
            runtime=dma_rt,
            session=None,
            coordinator=None,
            name=f"dma_{rows}",
            buffers=buffers_dma,
        )

    dma8 = _mk_dma(8)
    dma_send8 = buffers_dma["send"].untyped_storage()._cdata
    dma_rec8 = buffers_dma["received_dma"].untyped_storage()._cdata
    assert buffers_dma["received_dma"].shape == (2, 8, 8)
    assert dma8.received.untyped_storage()._cdata == dma_rec8

    dma4 = _mk_dma(4)
    assert buffers_dma["send"].untyped_storage()._cdata == dma_send8
    assert buffers_dma["received_dma"].untyped_storage()._cdata == dma_rec8
    assert dma4.received.shape == (2, 4, 8) and dma4.received.untyped_storage()._cdata == dma_rec8

    dma12 = _mk_dma(12)
    dma_send12 = buffers_dma["send"].untyped_storage()._cdata
    dma_rec12 = buffers_dma["received_dma"].untyped_storage()._cdata
    assert dma12.send.untyped_storage()._cdata == dma_send12
    assert dma12.received.untyped_storage()._cdata == dma_rec12
    assert buffers_dma["received_dma"].shape == (2, 12, 8)
    dma6 = _mk_dma(6)
    assert dma6.send.untyped_storage()._cdata == dma_send12
    assert dma6.received.shape == (2, 6, 8) and dma6.received.untyped_storage()._cdata == dma_rec12
    assert sum(t.nbytes for t in buffers_dma.values()) == (12 * 8 + 2 * 12 * 8) * 2


def test_make_fx_and_inductor_validate_columns_runtime_guards(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    raw = bytearray(64 * 1024)
    f = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 6, offset=0).view(8, 6)
    s = torch.frombuffer(raw, dtype=torch.float32, count=8 * 1, offset=256).view(8, 1)
    o1 = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 12, offset=1024).view(8, 12)
    o2 = torch.frombuffer(raw, dtype=torch.float32, count=8 * 2, offset=2048).view(8, 2)
    o1_bad = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 12, offset=16).view(8, 12)
    f_mis = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 6, offset=1).view(8, 6)

    def fn(a, b, c, d):
        column_pair_gather.validate_columns(a, b, c, d, world=2, columns=8, max_rows=8)
        return c + 0

    for mode in ("fake", "real"):
        traced = make_fx(fn, tracing_mode=mode)(f, s, o1, o2)
        assert traced(f, s, o1, o2).shape == o1.shape
        with pytest.raises(ValueError, match="overlaps: first and output_first"):
            traced(f, s, o1_bad, o2)
        with pytest.raises(ValueError, match="naturally aligned"):
            traced(f_mis, s, o1, o2)

    torch._dynamo.reset()
    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
    assert compiled(f, s, o1, o2).shape == o1.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlaps: first and output_first"):
            compiled(f, s, o1_bad, o2)
        with pytest.raises(ValueError, match="naturally aligned"):
            compiled(f_mis, s, o1, o2)

    # Guard storage labels emitted for enable_concurrent(..., send_buffer=...) report exact
    # operand names ("received" and "send_buffer") under make_fx and torch.compile.
    rec_ok = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 16, offset=4096).view(8, 16)
    sb_ok = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 8, offset=8192).view(8, 8)
    rec_bad = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 16, offset=0).view(8, 16)
    sb_bad = torch.frombuffer(raw, dtype=torch.bfloat16, count=8 * 8, offset=0).view(8, 8)

    def conc_guard_fn(a, b, c, d, rec, sb):
        column_pair_gather._guard_storage(
            c, [d, rec, sb], [a, b], "output_second,received,send_buffer"
        )
        return c + 0

    for mode in ("fake", "real"):
        traced_c = make_fx(conc_guard_fn, tracing_mode=mode)(f, s, o1, o2, rec_ok, sb_ok)
        assert traced_c(f, s, o1, o2, rec_ok, sb_ok).shape == o1.shape
        with pytest.raises(ValueError, match="overlaps: first and received"):
            traced_c(f, s, o1, o2, rec_bad, sb_ok)
        with pytest.raises(ValueError, match="overlaps: first and send_buffer"):
            traced_c(f, s, o1, o2, rec_ok, sb_bad)

    torch._dynamo.reset()
    compiled_c = torch.compile(conc_guard_fn, backend="inductor", fullgraph=True, dynamic=False)
    assert compiled_c(f, s, o1, o2, rec_ok, sb_ok).shape == o1.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlaps: first and received"):
            compiled_c(f, s, o1, o2, rec_bad, sb_ok)
        with pytest.raises(ValueError, match="overlaps: first and send_buffer"):
            compiled_c(f, s, o1, o2, rec_ok, sb_bad)

    # Also verify PreparedColumnPairGather.enable_concurrent itself emits exact write_names
    # through make_fx (catching any call-site argument order drift).
    class _StubGather:
        def __init__(self, source, output, **kwargs):
            self.output = output

    class _StubConcurrent:
        def __init__(self, part, **kwargs):
            self.part = part

    monkeypatch.setattr(column_pair_gather, "PreparedAllGather", _StubGather)
    monkeypatch.setattr(column_pair_gather, "ConcurrentAllGather", _StubConcurrent)
    rt = SimpleNamespace(world_size=2, heads_per_rank=1, query_head_dim=8, max_batch_size=8)

    def enable_conc_fn(a, b, c, d, rec, sb):
        op_traced = column_pair_gather.PreparedColumnPairGather(
            a, b, c, d, runtime=rt, session=None, coordinator=None, name="traced_conc",
            buffers={"send": torch.zeros((8, 8), dtype=torch.bfloat16), "received": rec},
        )
        op_traced.enable_concurrent(workspace=None, session=None, parallel_plans=(), send_buffer=sb)
        return c + 0

    traced_ec = make_fx(enable_conc_fn, tracing_mode="fake")(f, s, o1, o2, rec_ok, sb_ok)
    assert traced_ec(f, s, o1, o2, rec_ok, sb_ok).shape == o1.shape
    sb_rec_alias = rec_ok.view(-1)[: 8 * 8].view(8, 8)
    with pytest.raises(ValueError, match="overlaps: first and received"):
        traced_ec(f, s, o1, o2, rec_bad, sb_ok)
    with pytest.raises(ValueError, match="overlaps: first and send_buffer"):
        traced_ec(f, s, o1, o2, rec_ok, sb_bad)
    with pytest.raises(ValueError, match="overlaps: received and send_buffer"):
        traced_ec(f, s, o1, o2, rec_ok, sb_rec_alias)


@pytest.mark.parametrize("widths", [(224, 56), (6, 1), (1024, 512), (2048, 256)])
@pytest.mark.parametrize("stride_ty", ["i32", "i64"])
def test_sm120_ptx_uses_int64_indexing_and_zero_spills(widths, stride_ty):
    import os
    import pathlib
    import re
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")
    ptxas = pathlib.Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    if not ptxas.is_file():
        pytest.skip("bundled ptxas-blackwell is unavailable")
    first_w, second_w = widths
    sec_bf16 = 2 * second_w
    max_w = max(first_w, sec_bf16)
    pack_blk = min(triton.next_power_of_2(max_w), column_pair_gather._MAX_PACK_BLOCK)
    unpack_blk = min(triton.next_power_of_2(max_w), column_pair_gather._MAX_UNPACK_BLOCK_C)
    target = GPUTarget("cuda", 120, 32)
    addptr_i32_re = re.compile(
        r"tt\.addptr\b[^\n]*:\s*(?:tensor<[^>]*!tt\.ptr<[^>]+>>|!tt\.ptr<[^>]+>),\s*(?:tensor<[^>]*i32>|i32\b)"
    )
    assert addptr_i32_re.search("%1 = tt.addptr %0, %off : tensor<256x!tt.ptr<bf16>>, tensor<256xi32>")
    assert addptr_i32_re.search("%1 = tt.addptr %0, %off : !tt.ptr<bf16>, i32")
    for name, kernel, sig, consts in [
        (
            "pack",
            column_pair_gather._pack_column_pair_kernel,
            {"First": "*bf16", "Second": "*bf16", "Send": "*bf16",
             "first_stride": stride_ty, "second_stride": stride_ty, "send_stride": stride_ty},
            {"FIRST_W": first_w, "SECOND_BF16_W": sec_bf16, "BLOCK": pack_blk},
        ),
        (
            "unpack",
            column_pair_gather._unpack_dma_column_pair_kernel,
            {"Received": "*bf16", "OutFirst": "*bf16", "OutSecond": "*bf16",
             "rec_rank_stride": stride_ty, "rec_row_stride": stride_ty,
             "out1_row_stride": stride_ty, "out2_row_stride": stride_ty, "ROWS": stride_ty},
            {"FIRST_W": first_w, "SECOND_BF16_W": sec_bf16, "BLOCK_R": 4, "BLOCK_C": unpack_blk},
        ),
    ]:
        compiled = triton_compile(ASTSource(fn=kernel, signature=sig, constexprs=consts), target=target, options={"num_warps": 4})
        assert "tt.addptr" in compiled.asm["ttir"], f"{name} TTIR missing tt.addptr"
        assert not addptr_i32_re.findall(compiled.asm["ttir"]), f"{name} emitted i32 tt.addptr"
        with tempfile.TemporaryDirectory() as td:
            ptx_f = pathlib.Path(td) / f"{name}.ptx"
            cubin_f = pathlib.Path(td) / f"{name}.cubin"
            ptx_f.write_text(compiled.asm["ptx"])
            res = subprocess.run(
                [str(ptxas), "-arch=sm_120a", "--warn-on-spills", "--warning-as-error", str(ptx_f), "-o", str(cubin_f)],
                capture_output=True, text=True,
            )
            assert res.returncode == 0, f"{name} ptxas failed: {res.stderr}"


@pytest.mark.parametrize("widths", [(224, 56), (600, 300)])
def test_interpreted_pack_and_unpack_preserve_exact_bits_across_tiles(widths):
    import os
    import triton

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    first_w, second_w = widths
    rows, world = 6, 3
    sec_bf16_w = 2 * second_w
    cols = first_w + sec_bf16_w
    max_w = max(first_w, sec_bf16_w)
    pack_blk = min(triton.next_power_of_2(max_w), column_pair_gather._MAX_PACK_BLOCK)
    unpack_blk = min(triton.next_power_of_2(max_w), column_pair_gather._MAX_UNPACK_BLOCK_C)

    firsts, seconds, sends = [], [], []
    for r in range(world):
        f = (torch.arange(rows * first_w, dtype=torch.int32) + 37 * r).short().view(rows, first_w)
        s = (torch.arange(rows * second_w, dtype=torch.int32) * 1048583 + 193 * r).view(rows, second_w)
        f[0, :4] = torch.tensor([0, -32768, 32704, -64], dtype=torch.int16)
        s[0, :4] = torch.tensor([0, -2147483648, 2143289345, -4194303], dtype=torch.int32)
        fb, sb = f.view(torch.bfloat16), s.view(torch.float32)
        send = torch.empty((rows, cols), dtype=torch.bfloat16)
        s_bf16 = sb.view(torch.bfloat16)
        column_pair_gather._pack_column_pair_kernel[(rows, triton.cdiv(max_w, pack_blk))](
            fb, s_bf16, send,
            fb.stride(0), s_bf16.stride(0), send.stride(0),
            first_w, sec_bf16_w, pack_blk,
        )
        firsts.append(fb)
        seconds.append(sb)
        sends.append(send)

    received = torch.stack(sends, dim=0).contiguous()
    out1 = torch.empty((rows, world * first_w), dtype=torch.bfloat16)
    out2 = torch.empty((rows, world * second_w), dtype=torch.float32)
    out2_bf16 = out2.view(torch.bfloat16)
    column_pair_gather._unpack_dma_column_pair_kernel[
        (triton.cdiv(rows, 4), world, triton.cdiv(max_w, unpack_blk))
    ](
        received, out1, out2_bf16,
        received.stride(0), received.stride(1),
        out1.stride(0), out2_bf16.stride(0),
        rows, first_w, sec_bf16_w, 4, unpack_blk,
    )
    assert torch.equal(out1.view(torch.int16), torch.cat(firsts, dim=1).view(torch.int16))
    assert torch.equal(out2.view(torch.int32), torch.cat(seconds, dim=1).view(torch.int32))


def test_cuda_multitile_device_scoping_inductor_and_cudagraph_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", 0)
    rows, world, first_w, second_w = 19, 4, 600, 300
    cols = first_w + 2 * second_w

    firsts, seconds = [], []
    for r in range(world):
        f = (torch.arange(rows * first_w, dtype=torch.int32, device=device) + 37 * r).short().view(rows, first_w)
        s = (torch.arange(rows * second_w, dtype=torch.int32, device=device) * 1048583 + 193 * r).view(rows, second_w)
        f[0, :4] = torch.tensor([0, -32768, 32704, -64], dtype=torch.int16, device=device)
        s[0, :4] = torch.tensor([0, -2147483648, 2143289345, -4194303], dtype=torch.int32, device=device)
        firsts.append(f.view(torch.bfloat16))
        seconds.append(s.view(torch.float32))

    # Balanced torch.cuda.device scoping on real CUDA pack and unpack.
    depth = 0
    enters = []
    real_device = torch.cuda.device

    class _CountingDevice(real_device):
        def __enter__(self):
            nonlocal depth
            depth += 1
            enters.append(self.idx)
            return super().__enter__()

        def __exit__(self, *exc):
            nonlocal depth
            depth -= 1
            return super().__exit__(*exc)

    monkeypatch.setattr(torch.cuda, "device", _CountingDevice)
    sends = []
    for r in range(world):
        send = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
        column_pair_gather._pack_columns(firsts[r], seconds[r], send, first_w)
        sends.append(send)
    received = torch.stack(sends, dim=0).contiguous()
    out1 = torch.empty((rows, world * first_w), dtype=torch.bfloat16, device=device)
    out2 = torch.empty((rows, world * second_w), dtype=torch.float32, device=device)
    column_pair_gather._unpack_dma_columns(received, out1, out2, world, first_w, second_w)
    assert depth == 0
    assert enters == [0] * (world + 1)
    assert torch.equal(out1.view(torch.int16), torch.cat(firsts, dim=1).view(torch.int16))
    assert torch.equal(out2.view(torch.int32), torch.cat(seconds, dim=1).view(torch.int32))
    monkeypatch.setattr(torch.cuda, "device", real_device)

    # Multi-tile torch.compile(inductor) + zero-allocation CUDAGraph bitwise replay.
    def roundtrip(f, s, send_buf, rec_buf, o1, o2):
        column_pair_gather._pack_columns(f, s, send_buf, first_w)
        rec_buf.copy_(send_buf.unsqueeze(0).expand(world, rows, cols))
        column_pair_gather._unpack_dma_columns(rec_buf, o1, o2, world, first_w, second_w)
        return o1, o2

    send_buf = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
    rec_buf = torch.empty((world, rows, cols), dtype=torch.bfloat16, device=device)
    o1_g = torch.empty((rows, world * first_w), dtype=torch.bfloat16, device=device)
    o2_g = torch.empty((rows, world * second_w), dtype=torch.float32, device=device)
    torch._dynamo.reset()
    compiled_rt = torch.compile(roundtrip, backend="inductor", fullgraph=True, dynamic=False)
    compiled_rt(firsts[0], seconds[0], send_buf, rec_buf, o1_g, o2_g)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled_rt(firsts[0], seconds[0], send_buf, rec_buf, o1_g, o2_g)
    torch.cuda.synchronize(device)
    o1_g.fill_(0)
    o2_g.fill_(0)
    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    assert after == before
    assert torch.equal(o1_g.view(torch.int16), firsts[0].repeat(1, world).view(torch.int16))
    assert torch.equal(o2_g.view(torch.int32), seconds[0].repeat(1, world).view(torch.int32))

    # Warmed Inductor CUDA guard rejects distinct DLPack alias shifted by 16 bytes without recompiling.
    def guarded_cuda(a, b, c, d):
        column_pair_gather.validate_columns(a, b, c, d, world=2, columns=8, max_rows=8)
        return c + 0

    base = torch.zeros(256, dtype=torch.bfloat16, device=device)
    a_ok = base[: 8 * 6].view(8, 6)
    b_ok = torch.zeros((8, 1), dtype=torch.float32, device=device)
    c_ok = base[128 : 128 + 8 * 12].view(8, 12)
    d_ok = torch.zeros((8, 2), dtype=torch.float32, device=device)
    torch._dynamo.reset()
    comp_guard = torch.compile(guarded_cuda, backend="inductor", fullgraph=True, dynamic=False)
    assert comp_guard(a_ok, b_ok, c_ok, d_ok).shape == c_ok.shape
    c_dlpack = torch.from_dlpack(base[8 : 8 + 8 * 12].view(8, 12))
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlaps: first and output_first"):
            comp_guard(a_ok, b_ok, c_dlpack, d_ok)
