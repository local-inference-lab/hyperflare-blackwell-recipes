"""Integer-bit selection oracles and exceptional inputs for ordered row top-k."""

import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch


NEGATIVE_INFINITY_BITS = 0xFF800000
SPECIAL_SCORE_BITS = (
    0xFFFFFFFF, 0xFFC12345, 0xFF800001, 0xFF800000,
    0xFF7FFFFF, 0xBF800000, 0x80000001, 0x80000000,
    0x00000000, 0x00000001, 0x3F800000, 0x7F7FFFFF,
    0x7F800000, 0x7F800001, 0x7FC12345, 0x7FFFFFFF,
)


def signed32(bits):
    """Represent an unsigned word in an int32 tensor without a float conversion."""
    bits &= 0xFFFFFFFF
    return bits if bits < 0x80000000 else bits - 0x100000000


def ordered_key(bits):
    """The selector's total key on an FP32 word, including sign and NaN payload."""
    bits &= 0xFFFFFFFF
    return (~bits & 0xFFFFFFFF) if bits & 0x80000000 else bits | 0x80000000


def ordered_row_reference(score_bits, ids, length, topk):
    """Rank input positions by integer key, resolve ties by position, then emit input order.

    IDs are mapped only after selection. A negative ID still occupies a selected
    position and becomes -1; its original score word remains paired with it.
    """
    if type(length) is not int or not 0 <= length <= len(score_bits) or len(ids) != len(score_bits):
        raise ValueError('reference length must describe a prefix of matching score/ID rows')
    if type(topk) is not int or topk <= 0:
        raise ValueError('reference selection budget must be a positive integer')
    ranked = sorted(range(length), key=lambda index: (-ordered_key(score_bits[index]), index))
    positions = sorted(ranked[:topk])
    padding = topk - len(positions)
    values = [signed32(score_bits[index]) for index in positions] + [signed32(NEGATIVE_INFINITY_BITS)] * padding
    mapped = [max(int(ids[index]), -1) for index in positions] + [-1] * padding
    return values, mapped, positions + [-1] * padding


def ordered_reference(scores, lengths, ids, topk):
    """Return CPU int32 score words, IDs and input positions for a tensor fixture."""
    if any(value.device.type != 'cpu' for value in (scores, lengths, ids)):
        raise ValueError('copy diagnostic inputs to CPU before invoking the integer oracle')
    if scores.dtype != torch.float32 or lengths.dtype != torch.int32 or ids.dtype != torch.int32:
        raise TypeError('oracle inputs require FP32 scores and int32 lengths/IDs')
    if scores.ndim != 2 or ids.shape != scores.shape or lengths.shape != (scores.shape[0],):
        raise ValueError('oracle inputs require matching rows and one length per row')
    rows = [ordered_row_reference(bits, mapped, int(length), topk) for bits, mapped, length in zip(
        scores.contiguous().view(torch.int32).tolist(), ids.tolist(), lengths.tolist(), strict=True)]
    return tuple(torch.tensor([row[field] for row in rows], dtype=torch.int32) for field in range(3))


def adversarial_rows(width=32768, topk=2048, seed=0):
    """Build mixed empty, ordinary, tied and exceptional rows without normalizing score bits."""
    if type(width) is not int or type(topk) is not int or not 0 < topk < width:
        raise ValueError('adversarial fixtures require positive topk below width')
    rng = random.Random(seed)
    permutation = list(range(width))
    rng.shuffle(permutation)
    rows, mapped, lengths, labels = [], [], [], []

    def add(label, bits, length=width, row_ids=None):
        rows.append([signed32(value) for value in bits])
        mapped.append(list(range(width)) if row_ids is None else list(row_ids))
        lengths.append(length)
        labels.append(label)

    add('empty_poisoned', [0x7FC12345] * width, 0)
    add('one_signed_zero', [0x80000000] + [0x7FFFFFFF] * (width - 1), 1)
    exceptional = [SPECIAL_SCORE_BITS[(index + seed) % len(SPECIAL_SCORE_BITS)] for index in range(width)]
    negative_ids = [(-2 if index % 7 == 0 else -1 if index % 11 == 0 else index) for index in range(width)]
    add('underfull_exceptional', exceptional, min(topk - 1, 17), negative_ids)
    add('exactly_k_exceptional', exceptional, topk, negative_ids)
    add('overfull_unique', [0x3F000000 + value for value in permutation])
    add('all_equal', [0x3F000000] * width)

    greater = max(1, topk // 4)
    ties = min(width - greater, topk + 17)
    bits = [0xBF800000] * width
    for position in permutation[:greater]:
        bits[position] = 0x40000000
    for position in permutation[greater:greater + ties]:
        bits[position] = 0x3F800000
    add('cutoff_ties', bits)
    add('signed_zeros', [0x80000000 if (index + seed) % 2 else 0x00000000 for index in range(width)])
    add('infinities', [(0xFF800000, 0x3F800000, 0x7F800000)[(index + seed) % 3] for index in range(width)])
    add('positive_nan_payloads', [(0x7F800001, 0x7F812345, 0x7FC12345, 0x7FFFFFFF,
                                  0x7F800000)[(index + seed) % 5] for index in range(width)])
    add('negative_nan_payloads', [(0xFF800001, 0xFF812345, 0xFFC12345, 0xFFFFFFFF,
                                  0xFF800000)[(index + seed) % 5] for index in range(width)])
    add('mixed_score_words', exceptional)
    add('negative_ids_are_ranked', [0x40000000 - value for value in permutation], row_ids=negative_ids)
    add('duplicate_ids', [0x3F000000 + value for value in permutation], row_ids=[19] * width)
    prefix = min(33, topk - 1)
    add('ignored_poisoned_suffix', [0x3F800000] * prefix + [0x7FFFFFFF] * (width - prefix), prefix)
    return (torch.tensor(rows, dtype=torch.int32).view(torch.float32),
            torch.tensor(lengths, dtype=torch.int32), torch.tensor(mapped, dtype=torch.int32), tuple(labels))


def valid_boundary_rows(width, topk=512):
    """Build rows with valid lengths spanning empty, underfull, exact-K, and full-width boundaries."""
    candidates = [0, 1, min(256, width), min(topk - 1, width), min(topk, width), min(topk + 1, width), width]
    lengths = torch.tensor(candidates, dtype=torch.int32)
    ids = torch.arange(lengths.numel() * width, dtype=torch.int32).view(-1, width)
    words = torch.tensor([signed32(bits) for bits in SPECIAL_SCORE_BITS], dtype=torch.int32)
    scores = words[ids % len(words)].view(torch.float32)
    ids[:, ::11] = -7
    return scores, lengths, ids


def negative_nan_without_coarse_overflow():
    """A negative NaN below 4095 positive zeros, within the selector's coarse-bin capacity."""
    words = torch.zeros((1, 4096), dtype=torch.int32)
    words[0, 0] = signed32(0xFFC12345)
    return (words.view(torch.float32), torch.tensor([4096], dtype=torch.int32),
            torch.arange(4096, dtype=torch.int32).view(1, -1), ('negative_nan_below_zeros',))


def test_negative_nan_does_not_displace_zero_at_the_topk_boundary():
    scores, lengths, ids, _ = negative_nan_without_coarse_overflow()
    values, selected, positions = ordered_reference(scores, lengths, ids, 2048)
    assert not values.count_nonzero()
    expected = torch.arange(1, 2049, dtype=torch.int32).view(1, -1)
    assert torch.equal(selected, expected) and torch.equal(positions, expected)
    bad_cutoff = ordered_key(0xFFC12345)
    keys = [ordered_key(value) for value in scores.view(torch.int32)[0].tolist()]
    assert sum(key > bad_cutoff for key in keys) == 4095 > 2048


def test_uint32_keys_separate_signed_zero_infinities_and_nan_payloads():
    assert sorted(SPECIAL_SCORE_BITS, key=ordered_key) == list(SPECIAL_SCORE_BITS)
    assert ordered_key(0x80000000) + 1 == ordered_key(0x00000000)
    assert ordered_key(0xFF800001) < ordered_key(0xFF800000)
    assert ordered_key(0x7F800000) < ordered_key(0x7F800001) < ordered_key(0x7FC12345)


def test_cutoff_ties_use_input_position_and_keep_score_id_pairs():
    bits = [0x3F800000, 0x40000000, 0x40000000, 0, 0x40400000, 0x40000000, 0x40000000]
    values, ids, positions = ordered_row_reference(bits, [3, 19, -2, 4, 19, 8, 7], 7, 4)
    assert positions == [1, 2, 4, 5]
    assert values == [signed32(bits[index]) for index in positions]
    assert ids == [19, -1, 19, 8]


def test_negative_ids_consume_selected_slots_and_do_not_drop_scores():
    bits = [0x7F800000, 0xFF800000, 0x3F800000, 0x7FC12345]
    values, ids, positions = ordered_row_reference(bits, [-7, 10, 44, -2147483648], 4, 3)
    assert positions == [0, 2, 3]
    assert ids == [-1, 44, -1]
    assert values == [signed32(bits[index]) for index in positions]


def test_underfull_rows_copy_exceptional_bits_in_input_order_and_ignore_suffix():
    bits = [0xFFC12345, 0, 0x80000000, 0x7FFFFFFF]
    values, ids, positions = ordered_row_reference(bits, [-2, 5, 5, 0], 3, 5)
    assert values == [signed32(value) for value in bits[:3]] + [signed32(NEGATIVE_INFINITY_BITS)] * 2
    assert ids == [-1, 5, 5, -1, -1]
    assert positions == [0, 1, 2, -1, -1]
    assert ordered_row_reference(bits, [-2, 5, 5, 0], 0, 3) == (
        [signed32(NEGATIVE_INFINITY_BITS)] * 3, [-1] * 3, [-1] * 3)


@pytest.mark.parametrize('width,topk,seed', [(4096, 512, 0), (32768, 2048, 1)])
def test_adversarial_fixture_has_exact_budget_and_cutoff_membership(width, topk, seed):
    scores, lengths, ids, labels = adversarial_rows(width, topk, seed)
    values, selected_ids, selected_positions = ordered_reference(scores, lengths, ids, topk)
    raw = scores.view(torch.int32)
    for row, length in enumerate(lengths.tolist()):
        count = min(length, topk)
        positions = selected_positions[row, :count].tolist()
        assert len(positions) == len(set(positions)) == count, labels[row]
        assert positions == sorted(positions), labels[row]
        assert all(0 <= position < length for position in positions), labels[row]
        assert torch.equal(values[row, :count], raw[row, positions]), labels[row]
        assert selected_ids[row, :count].tolist() == [max(int(ids[row, position]), -1) for position in positions]
        assert (selected_positions[row, count:] == -1).all()
        assert (selected_ids[row, count:] == -1).all()
        assert (values[row, count:] == signed32(NEGATIVE_INFINITY_BITS)).all()
        if length > topk:
            keys = [ordered_key(value) for value in raw[row, :length].tolist()]
            cutoff = min(keys[position] for position in positions)
            greater = [index for index, key in enumerate(keys) if key > cutoff]
            equal = [index for index, key in enumerate(keys) if key == cutoff]
            assert len(greater) <= topk <= len(greater) + len(equal), labels[row]
            assert positions == sorted(greater + equal[:topk - len(greater)]), labels[row]
    assert selected_positions[labels.index('all_equal')].tolist() == list(range(topk))
    assert (selected_ids[labels.index('duplicate_ids')] == 19).all()


@pytest.mark.parametrize('length,topk', [(-1, 2), (4, 2), (True, 2), (2, 0), (2, 1.5)])
def test_oracle_rejects_unbounded_extents(length, topk):
    with pytest.raises(ValueError):
        ordered_row_reference([0, 0, 0], [0, 1, 2], length, topk)


def metadata_inputs(device='cpu', *, rows=3, width=32768, topk=2048):
    tiles = (width + 511) // 512
    return [torch.empty((rows, width), dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty((rows, width), dtype=torch.int32, device=device),
            torch.empty((rows, topk), dtype=torch.float32, device=device),
            torch.empty((rows, topk), dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty((rows, tiles), dtype=torch.int32, device=device),
            torch.empty((rows, tiles), dtype=torch.int32, device=device)]


@pytest.mark.parametrize('device', ['cpu', 'meta'])
def test_validation_accepts_independent_storage_and_adjacent_output_views(device):
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    operands = metadata_inputs(device)
    validate_ordered_topk(*operands)
    shared = torch.empty(2 * 3 * 2048, dtype=torch.int32, device=device)
    operands[3] = shared[:3 * 2048].view(torch.float32).view(3, 2048)
    operands[4] = shared[3 * 2048:].view(3, 2048)
    validate_ordered_topk(*operands)
    operands[4] = shared[:3 * 2048].view(3, 2048)
    with pytest.raises(ValueError, match='disjoint'):
        validate_ordered_topk(*operands)


def _reject_before_scratch(operands, radix=None):
    from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK

    buffers = SimpleNamespace(zeros=lambda *_: pytest.fail('allocated scratch for invalid operands'))
    with pytest.raises(ValueError):
        PreparedOrderedRowTopK(*operands[:5], session=None, name='ordered', buffers=buffers, radix=radix)


def _invalid_variants(value):
    shape = (*value.shape[:-1], value.shape[-1] * 2)
    sparse = torch.sparse_coo_tensor(torch.empty((value.ndim, 0), dtype=torch.int64),
                                     value.new_empty(0), value.shape, check_invariants=False)
    return (object(), sparse, value.to(torch.float64), value[:-1],
            torch.empty(shape, dtype=value.dtype)[..., ::2], value.to('meta'))


@pytest.mark.parametrize('index', range(8))
def test_validation_rejects_invalid_operands_before_preparation(index):
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    operands = metadata_inputs(width=1024, topk=512)
    for invalid in _invalid_variants(operands[index]):
        operands[index] = invalid
        with pytest.raises(ValueError):
            validate_ordered_topk(*operands)
        if index < 5:
            _reject_before_scratch(operands)


@pytest.mark.parametrize('rows,width,topk,radix', [
    (0, 512, 512, None), (1, 0, 512, None), (1, 1024, 511, False),
    (2**16, 32768, 512, None), (2**22, 1, 512, None),
    (1, 32769, 512, True), (1, 512, 512, 1), (1, 512, 512, 'false'),
])
def test_invalid_geometry_and_radix_do_not_consume_buffers(rows, width, topk, radix):
    _reject_before_scratch(metadata_inputs('meta', rows=rows, width=width, topk=topk), radix)


def test_distinct_storage_wrappers_detect_byte_overlap_before_preparation():
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    operands = metadata_inputs(rows=1, width=512, topk=512)
    backing = bytearray(3 * operands[0].nbytes)
    for index, offset in ((0, 0), (3, 512), (4, 1024)):
        operands[index] = torch.frombuffer(backing, dtype=operands[index].dtype, count=512, offset=4 * offset).view(1, -1)
    validate_ordered_topk(*operands)
    for offset in (511, 513):
        operands[3] = torch.frombuffer(backing, dtype=torch.float32, count=512, offset=4 * offset).view(1, -1)
        with pytest.raises(ValueError, match='disjoint'):
            validate_ordered_topk(*operands)
        _reject_before_scratch(operands)


def test_metadata_tracing_does_not_inspect_storage():
    from torch._dynamo.testing import CompileCounter
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    def checked_ids(*operands):
        # Exercise in-graph computed scores and freshly allocated metadata under fullgraph=True.
        scores = operands[0] + 0.0
        ties = torch.empty_like(operands[7])
        validate_ordered_topk(scores, *operands[1:7], ties)
        return operands[4] + 1

    operands = metadata_inputs(width=1024, topk=512)
    operands[4].zero_()
    traced = make_fx(checked_ids)(*operands)
    assert torch.equal(traced(*operands), torch.ones_like(operands[4]))

    counter = CompileCounter()
    compiled = torch.compile(checked_ids, backend=counter, fullgraph=True)
    for call_operands in (operands, metadata_inputs(width=1024, topk=512)):
        call_operands[4].zero_()
        assert torch.equal(compiled(*call_operands), torch.ones_like(call_operands[4]))
    assert counter.frame_count == 1

    # Identical mutable operand objects must still be rejected during tracing.
    def checked_raw(*ops):
        validate_ordered_topk(*ops)
        return ops[4] + 1

    duplicate = list(operands)
    duplicate[7] = duplicate[6]
    with pytest.raises(ValueError, match='must be disjoint from all live operands'):
        make_fx(checked_raw)(*duplicate)
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match='must be disjoint from all live operands'):
        torch.compile(checked_raw, backend='eager', fullgraph=True)(*duplicate)


@pytest.mark.parametrize('index', range(3, 8))
def test_mutable_outputs_and_metadata_cannot_overlap_input_storage(index):
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    operands = metadata_inputs()
    destination = operands[index]
    operands[index] = operands[0].view(torch.int32).flatten()[:destination.numel()].view(
        destination.dtype).view(destination.shape)
    with pytest.raises(ValueError, match='disjoint'):
        validate_ordered_topk(*operands)


@pytest.mark.parametrize('topk', [512, 1024, 2048])
def test_underfull_widths_do_not_require_a_full_selection_budget(topk):
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    validate_ordered_topk(*metadata_inputs(width=17, topk=topk))


@pytest.fixture
def launches(monkeypatch):
    launches = []

    class Launch:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            return lambda *args, **metadata: launches.append((self.kernel, grid, args, metadata))

    monkeypatch.setattr(torch.library, 'wrap_triton', Launch)
    return launches


@pytest.mark.parametrize('width', [1, 64, 511, 512, 513])
def test_radix_launch_has_complete_count_tiles_for_underfull_widths(launches, width):
    from hyperflare_recipes.components import ordered_row_topk as component

    operands = metadata_inputs(width=width, topk=512)
    operation = object.__new__(component.PreparedOrderedRowTopK)
    operation.rows, operation.width, operation.topk = 3, width, 512
    operation.radix, operation.tiles = True, operands[6].shape[1]
    (operation.scores, operation.lengths, operation.indices, operation.output_scores,
     operation.output, operation.cutoffs, operation.greater, operation.ties) = operands
    operation()
    radix, emit = launches
    assert radix[0] is component._radix_cutoff_counts
    assert emit[0] is component._emit
    metadata = radix[3]
    assert metadata['ROW_BLOCK'] >= max(512, width)
    assert metadata['BLOCK'] == 512
    assert metadata['ROW_BLOCK'] % metadata['BLOCK'] == 0
    assert metadata['ROW_BLOCK'] // metadata['BLOCK'] >= metadata['TILES']
    assert operands[6].shape == operands[7].shape == (3, metadata['TILES'])


def test_fake_tensor_alias_validation_uses_storage_identity():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    with FakeTensorMode():
        operands = metadata_inputs(width=1024, topk=512)
        shared = torch.empty((6, 512), dtype=torch.int32)
        operands[3] = shared[:3].view(torch.float32)
        operands[4] = shared[3:]
        validate_ordered_topk(*operands)
        with pytest.raises(ValueError, match='disjoint'):
            validate_ordered_topk(*operands[:7], operands[6])
    operands[1] = torch.empty(3, dtype=torch.int32)
    validate_ordered_topk(*operands)
    operands[7] = operands[6]
    with pytest.raises(ValueError, match='disjoint'):
        validate_ordered_topk(*operands)
    operands[4] = shared[2:5]
    _reject_before_scratch(operands)


def _prepare(monkeypatch, operands, *, radix=True):
    from hyperflare_recipes.components import ordered_row_topk as component

    monkeypatch.setattr(component, 'PreparedRowTopK', Mock())
    buffers = SimpleNamespace(zeros=lambda shape, dtype: operands[0].new_zeros(shape, dtype=dtype))
    return component.PreparedOrderedRowTopK(*operands[:5], session=None, name='ordered', buffers=buffers, radix=radix)


def test_partial_and_released_calls_cannot_reuse_bound_tensors(monkeypatch, launches):
    operands = metadata_inputs(width=1024, topk=512)
    operation = _prepare(monkeypatch, operands)
    for mask in range(1, 7):
        with pytest.raises(ValueError):
            operation(*(value if mask & (1 << i) else None for i, value in enumerate(operands[:3])))
    operation.functional(session=None)
    with pytest.raises(ValueError):
        operation()
    assert not launches


@pytest.mark.parametrize('functional', [False, True])
def test_invalid_explicit_inputs_fail_before_allocation_or_launch(monkeypatch, launches, functional):
    operands = metadata_inputs(width=1024, topk=512)
    operation = _prepare(monkeypatch, operands)
    if functional:
        operation.functional(session=None)
    invalid = [metadata_inputs('meta', width=1024, topk=512)[:3]]
    for index, value in enumerate(operands[:3]):
        for replacement in _invalid_variants(value):
            args = operands[:3]
            args[index] = replacement
            invalid.append(args)

    def forbidden(*args, **kwargs):
        pytest.fail('allocated storage before validating the explicit inputs')

    monkeypatch.setattr(torch, 'empty', forbidden)
    monkeypatch.setattr(torch, 'empty_like', forbidden)
    monkeypatch.setattr(torch.Tensor, 'new_empty', forbidden)
    for args in invalid:
        with pytest.raises(ValueError):
            operation(*args)
    assert not launches


def test_mixed_fake_modes_in_constructor_fail_before_scratch_allocation(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import ordered_row_topk as component

    monkeypatch.setattr(component, 'PreparedRowTopK', Mock(side_effect=AssertionError('constructed selector')))
    buffers = SimpleNamespace(zeros=Mock(side_effect=AssertionError('reserved scratch for mixed FakeTensor modes')))
    real = metadata_inputs('cpu', width=1024, topk=512)[:5]
    with FakeTensorMode():
        fake_a = metadata_inputs('cuda:0', width=1024, topk=512)[:5]
        fake_cpu_a = metadata_inputs('cpu', width=1024, topk=512)[:5]
    with FakeTensorMode():
        fake_b = metadata_inputs('cuda:0', width=1024, topk=512)[:5]

    for bindings in (
        (fake_a[0], fake_b[1], fake_a[2], fake_a[3], fake_a[4]),
        (fake_a[0], fake_a[1], fake_a[2], fake_b[3], fake_a[4]),
        (fake_cpu_a[0], real[1], fake_cpu_a[2], fake_cpu_a[3], fake_cpu_a[4]),
    ):
        with pytest.raises(ValueError, match='FakeTensor'):
            component.PreparedOrderedRowTopK(*bindings, session=None, name='ordered', buffers=buffers, radix=True)
    buffers.zeros.assert_not_called()


def test_mixed_real_and_fake_explicit_inputs_fail_before_allocation(monkeypatch, launches):
    from torch._subclasses.fake_tensor import FakeTensorMode

    real = metadata_inputs('cpu', width=1024, topk=512)
    with FakeTensorMode():
        fake_a = metadata_inputs('cpu', width=1024, topk=512)[:3]
    with FakeTensorMode():
        fake_b = metadata_inputs('cpu', width=1024, topk=512)[:3]
    operation = _prepare(monkeypatch, real).functional(session=None)

    def forbidden(*args, **kwargs):
        pytest.fail('allocated storage for mixed real/FakeTensor explicit inputs')

    monkeypatch.setattr(torch, 'empty', forbidden)
    monkeypatch.setattr(torch, 'empty_like', forbidden)
    monkeypatch.setattr(torch.Tensor, 'new_empty', forbidden)
    for args in (
        (real[0], fake_a[1], fake_a[2]),
        (fake_a[0], real[1], real[2]),
        (fake_a[0], fake_b[1], fake_a[2]),
    ):
        with pytest.raises(ValueError, match='FakeTensor'):
            operation(*args)
    assert not launches


@pytest.mark.parametrize('radix', [True, False])
def test_escaped_fake_cuda_inputs_keep_outputs_and_scratch_fake(monkeypatch, launches, radix):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    with FakeTensorMode() as mode:
        operands = metadata_inputs('cuda:1', width=1024, topk=512)
        operation = _prepare(monkeypatch, operands, radix=radix).functional(session=None)
    initialized = torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, 'device', Mock(side_effect=AssertionError('entered a physical CUDA context')))
    selected, scores = operation._run(*operands[:3])
    assert selected.dtype == torch.int32 and scores.dtype == torch.float32
    assert selected.shape == scores.shape == (3, 512)
    assert len(launches) == (2 if radix else 3)
    for tensor in (*launches[-1][2], selected, scores):
        assert isinstance(tensor, FakeTensor) and tensor.fake_mode is mode
        assert tensor.device == torch.device('cuda:1')
    assert torch.cuda.is_initialized() == initialized


@pytest.mark.parametrize('radix', [True, False])
def test_escaped_fake_cuda_inputs_through_production_dispatch(monkeypatch, radix):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("production wrap_triton FakeTensor dispatch requires Triton JIT mode")

    from b12x.attention import row_topk
    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import DeviceIdentity, Selection, _Prepared
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from hyperflare_recipes.components import ordered_row_topk as component

    initialized = torch.cuda.is_initialized()
    with FakeTensorMode() as mode:
        operands = metadata_inputs('cuda:1', width=1024, topk=512)
    buffers = SimpleNamespace(zeros=lambda shape, dtype: operands[0].new_zeros(shape, dtype=dtype))
    finalizers = []

    def prepare_requests(requests, *args, **kwargs):
        # Populate metadata-only prepared state so b12x::row_topk fake dispatch validates the plan without CUDA.
        for request in requests:
            plan = request.plan
            ordinal = 0 if plan._device is None or plan._device.index is None else plan._device.index
            detected = DetectedDevice(
                ordinal=ordinal,
                identity=DeviceIdentity(
                    vendor='nvidia',
                    compute_capability=(12, 0),
                    sm_count=170,
                    product_name='fake-sm120',
                ),
            )
            selection = Selection(
                component_id=plan.component_id,
                query=plan.query,
                config=None,
                source='fixed',
            )
            prepared = _Prepared(
                state=SimpleNamespace(query=plan.query, device=torch.device('cuda', ordinal)),
                selection=selection,
                programs=frozenset(),
                retained=None,
                owners=(),
                closers=(),
                device=detected,
            )
            object.__setattr__(plan, '_prepared', prepared)

    session = SimpleNamespace(prepare=prepare_requests, register_finalizer=finalizers.append)

    # Spy pass-throughs record dispatched targets while still invoking real production dispatch.
    dispatched_kernels = []
    real_wrap_triton = torch.library.wrap_triton

    def spy_wrap_triton(kernel):
        dispatched_kernels.append(kernel)
        return real_wrap_triton(kernel)

    selector_calls = []
    real_topk = row_topk.topk

    def spy_topk(plan, *args, **kwargs):
        selector_calls.append(plan)
        return real_topk(plan, *args, **kwargs)

    monkeypatch.setattr(torch.library, 'wrap_triton', spy_wrap_triton)
    monkeypatch.setattr(row_topk, 'topk', spy_topk)
    monkeypatch.setattr(torch.cuda, 'device', Mock(side_effect=AssertionError('entered a physical CUDA context')))

    operation = component.PreparedOrderedRowTopK(
        *operands[:5], session=session, name='ordered_prod', buffers=buffers, radix=radix
    )
    operation.functional(session=session)
    for fn in finalizers:
        fn()
    selected, scores = operation._run(*operands[:3])
    assert selected.dtype == torch.int32 and scores.dtype == torch.float32
    assert selected.shape == scores.shape == (3, 512)
    assert isinstance(selected, FakeTensor) and selected.fake_mode is mode and selected.device == torch.device('cuda:1')
    assert isinstance(scores, FakeTensor) and scores.fake_mode is mode and scores.device == torch.device('cuda:1')
    expected_kernels = (
        [component._radix_cutoff_counts, component._emit]
        if radix
        else [component._cutoff, component._counts, component._emit]
    )
    assert dispatched_kernels == expected_kernels
    assert len(selector_calls) == (0 if radix else 1)
    assert torch.cuda.is_initialized() == initialized


def test_launch_device_context_distinguishes_active_fake_mode(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.ordered_row_topk import _launch_device_context

    device = torch.device('cuda:1')
    cuda_device = MagicMock()
    operands = (SimpleNamespace(device=device),) * 5
    with FakeTensorMode():
        monkeypatch.setattr(torch.cuda, 'device', cuda_device)
        with _launch_device_context(*operands):
            cuda_device.assert_not_called()
    with _launch_device_context(*operands):
        cuda_device.assert_called_once_with(device)
        cuda_device.return_value.__enter__.assert_called_once()
    cuda_device.return_value.__exit__.assert_called_once()


def test_emit_sm120_ptx_emits_evict_first():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import ordered_row_topk as ort

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    width, k = 4096, 2048
    tiles = triton.cdiv(width, ort._TILE)
    signature = {
        "Scores": "*i32",
        "Indices": "*i32",
        "Lengths": "*i32",
        "Cutoffs": "*i32",
        "Greater": "*i32",
        "Ties": "*i32",
        "OutScores": "*i32",
        "OutIndices": "*i32",
    }
    constexprs = {
        "WIDTH": width,
        "K": k,
        "TILES": tiles,
        "BLOCK": ort._TILE,
        "COUNT_BLOCK": triton.next_power_of_2(tiles),
    }
    compiled = triton_compile(
        ASTSource(fn=ort._emit, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert any(
        "evict_first" in line and "ld.global" in line for line in ptx.splitlines()
    )
    assert compiled.asm['cubin'].startswith(b'\x7fELF')
    radix = triton_compile(
        ASTSource(fn=ort._radix_cutoff_counts, signature={**signature, 'Scores': '*fp32', 'OutScores': '*fp32'},
                  constexprs=dict(WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE, ROW_BLOCK=width, BITS=8)),
        target=GPUTarget('cuda', 120, 32), options={'num_warps': 16},
    )
    assert radix.asm['cubin'].startswith(b'\x7fELF')


def test_ordered_kernels_match_oracle_in_triton_interpreter():
    # Triton selects the interpreter at import, including for nested JIT reductions.
    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='',
               PYTHONPATH=os.pathsep.join((root, os.environ.get('PYTHONPATH', ''))))
    result = subprocess.run([sys.executable, '-W', 'error::RuntimeWarning', __file__], env=env, timeout=120,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_grid_y_tile_limit_rejected_before_scratch():
    from hyperflare_recipes.components.ordered_row_topk import validate_ordered_topk

    operands = metadata_inputs('meta', rows=1, width=65535 * 512 + 1, topk=512)
    with pytest.raises(ValueError, match='geometry'):
        validate_ordered_topk(*operands)
    _reject_before_scratch(operands, radix=False)


def _interpret(operands):
    import triton
    from hyperflare_recipes.components import ordered_row_topk as ort

    scores, lengths, ids, values, selected, cutoffs, greater, ties = operands
    rows, width = scores.shape
    k, tiles = selected.shape[1], greater.shape[1]
    bits, expected, _ = ordered_reference(scores, lengths, ids, k)
    underfull = lengths <= k
    args = dict(WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE)
    for radix in (True, False):
        for tensor in (cutoffs, greater, ties, selected, values.view(torch.int32)):
            tensor.fill_(-91)
        if radix:
            ort._radix_cutoff_counts[(rows,)](
                scores, ids, lengths, cutoffs, greater, ties, values, selected,
                **args, ROW_BLOCK=max(ort._TILE, triton.next_power_of_2(width)), BITS=8)
            assert torch.equal(values.view(torch.int32)[underfull], bits[underfull])
            assert torch.equal(selected[underfull], expected[underfull])
            for tensor in (cutoffs, greater, ties):
                assert (tensor[underfull] == -91).all()
        else:
            # The non-radix selector supplies the selected score words, in any order.
            values.view(torch.int32).copy_(bits)
            ort._cutoff[(rows,)](values.view(torch.int32), lengths, cutoffs, K=k, BLOCK=k)
            ort._counts[(rows, tiles)](scores.view(torch.int32), lengths, cutoffs, greater, ties, **args)
            for tensor in (cutoffs, greater, ties):
                assert (tensor[underfull] == 0).all()
        values.view(torch.int32).fill_(-73)
        selected.fill_(-73)
        ort._emit[(rows, tiles)](scores.view(torch.int32), ids, lengths, cutoffs, greater, ties,
                                 values.view(torch.int32), selected, **args, COUNT_BLOCK=triton.next_power_of_2(tiles))
        assert (selected[underfull] == -73).all() and (values.view(torch.int32)[underfull] == -73).all()
        assert torch.equal(values.view(torch.int32)[~underfull], bits[~underfull])
        assert torch.equal(selected[~underfull], expected[~underfull])


if __name__ == '__main__':
    for width in (64, 256, 512, 777, 1024):
        inputs = valid_boundary_rows(width, topk=512)
        tensors = metadata_inputs(rows=len(inputs[1]), width=width, topk=512)
        tensors[:3] = inputs
        _interpret(tensors)
