"""Ordered selection matches an integer-bit oracle under captured storage reuse."""

import os

import pytest
import torch

from .test_ordered_row_topk import (
    SPECIAL_SCORE_BITS, adversarial_rows, ordered_reference, ordered_key, signed32, valid_boundary_rows,
)

pytestmark = pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1',
                               reason='requires an explicitly assigned CUDA device')


class GuardedBuffers:
    def __init__(self, device):
        self.device, self.storage = device, []

    def zeros(self, shape, dtype):
        import math

        backing = torch.empty(math.prod(shape) + 32, dtype=dtype, device=self.device)
        backing.view(torch.int32).fill_(0x35abcdef)
        result = backing[16:-16].view(shape)
        result.zero_()
        self.storage.append(backing)
        return result

    def check(self):
        for backing in self.storage:
            bits = backing.view(torch.int32)
            assert torch.all(bits[:16] == 0x35abcdef)
            assert torch.all(bits[-16:] == 0x35abcdef)


class Selection:
    def __init__(self, rows, width, topk, device, session, radix=None):
        from hyperflare_recipes.components.ordered_row_topk import PreparedOrderedRowTopK
        from hyperflare_recipes.components.row_topk import PreparedRowTopK

        self.scores = torch.empty((rows, width), dtype=torch.float32, device=device)
        self.ids = torch.empty((rows, width), dtype=torch.int32, device=device)
        self.lengths = torch.empty(rows, dtype=torch.int32, device=device)
        self.guards = GuardedBuffers(device)
        self.values = self.guards.zeros((rows, topk), torch.float32)
        self.selected = self.guards.zeros((rows, topk), torch.int32)
        self.control_values = torch.empty_like(self.values)
        self.control_ids = torch.empty_like(self.selected)
        self.ordered = PreparedOrderedRowTopK(self.scores, self.lengths, self.ids, self.values, self.selected,
            session=session, name='ordered', buffers=self.guards, radix=radix)
        self.control = PreparedRowTopK(self.scores, self.lengths, self.ids, self.control_values, self.control_ids,
                                      session=session, name='control')

    def __call__(self):
        self.control()
        self.ordered()
        return self.selected


def check(operation, source, lengths, ids, labels):
    operation.guards.check()
    topk = operation.selected.shape[1]
    expected_values, expected_ids, _ = ordered_reference(source, lengths, ids, topk)
    observed_values, observed_ids = operation.values.view(torch.int32).cpu(), operation.selected.cpu()
    cutoffs = operation.ordered.cutoffs.cpu().long() & 0xffffffff
    greater = operation.ordered.greater.cpu().sum(1)
    ties = operation.ordered.ties.cpu().sum(1)
    for row, label in enumerate(labels):
        if lengths[row] > topk:
            assert greater[row] <= topk <= greater[row] + ties[row], (label, int(cutoffs[row]), int(greater[row]), int(ties[row]))
            expected_cutoff = min(ordered_key(v) for v in expected_values[row].tolist())
            assert int(cutoffs[row]) == expected_cutoff, (label, int(cutoffs[row]), expected_cutoff)
        assert torch.equal(observed_values[row], expected_values[row]), (label, 'score bits')
        assert torch.equal(observed_ids[row], expected_ids[row]), (label, 'IDs')
    assert torch.equal(operation.scores.view(torch.int32).cpu(), source.view(torch.int32))
    assert torch.equal(operation.ids.cpu(), ids)


@pytest.mark.parametrize('compiled', [False, True])
@torch.no_grad()
def test_ordered_topk_exceptional_bits_and_reuse(compiled):
    from ignition import runtime_patches
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()
    torch.set_num_threads(2)
    device = torch.device('cuda', 0)
    source, lengths, ids, labels = adversarial_rows()
    with RecordedPreparationSession(device=device, checkpoint='ordered-candidate-bits',
            workload_schema='ordered-row-topk', numerical_policy='ordered-uint32-input-ties', compile_workers=16) as session:
        operation = Selection(source.shape[0], source.shape[1], 2048, device, session)
        operation.scores.view(torch.int32).copy_(source.view(torch.int32))
        operation.lengths.copy_(lengths)
        operation.ids.copy_(ids)
        session.tune(show_progress=False)
        call = compile_forward(operation) if compiled else operation
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            call()
        try:
            for seed in (0, 1, 2):
                source, lengths, ids, labels = adversarial_rows(seed=seed)
                operation.scores.view(torch.int32).copy_(source.view(torch.int32))
                operation.lengths.copy_(lengths)
                operation.ids.copy_(ids)
                operation.values.view(torch.int32).fill_(0x7fc12345)
                operation.selected.fill_(-91)
                operation.ordered.cutoffs.fill_(-71)
                operation.ordered.greater.fill_(-73)
                operation.ordered.ties.fill_(-79)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()['allocation.all.allocated']
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()['allocation.all.allocated'] == before
                check(operation, source, lengths, ids, labels)
            snapshots = torch.empty((6, *operation.selected.shape), dtype=torch.int32, device=device)
            score_snapshots = torch.empty_like(snapshots)
            fixtures = [adversarial_rows(seed=seed) for seed in (0, 1, 2)]
            for replay in range(6):
                source, lengths, ids, labels = fixtures[replay % 3]
                operation.scores.view(torch.int32).copy_(source.view(torch.int32))
                operation.lengths.copy_(lengths)
                operation.ids.copy_(ids)
                operation.values.view(torch.int32).fill_(0x7fc12345)
                operation.selected.fill_(-91)
                graph.replay()
                snapshots[replay].copy_(operation.selected)
                score_snapshots[replay].copy_(operation.values.view(torch.int32))
            torch.cuda.synchronize()
            operation.guards.check()
            for replay in range(6):
                source, lengths, ids, labels = fixtures[replay % 3]
                expected_values, expected_ids, _ = ordered_reference(source, lengths, ids, 2048)
                assert torch.equal(snapshots[replay].cpu(), expected_ids)
                assert torch.equal(score_snapshots[replay].cpu(), expected_values)
        finally:
            graph.reset()


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('width,topk,seed', [(8192, 2048, 3), (3000, 1024, 4)])
@torch.no_grad()
def test_radix_ordered_topk_matches_integer_oracle(compiled, width, topk, seed):
    from ignition import runtime_patches
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()
    torch.set_num_threads(2)
    device = torch.device('cuda', 0)
    source, lengths, ids, labels = adversarial_rows(width=width, topk=topk, seed=seed)
    with RecordedPreparationSession(device=device, checkpoint='radix-ordered-candidate-bits',
            workload_schema='radix-ordered-row-topk', numerical_policy='ordered-uint32-input-ties') as session:
        operation = Selection(source.shape[0], width, topk, device, session, radix=True)
        operation.scores.view(torch.int32).copy_(source.view(torch.int32))
        operation.lengths.copy_(lengths)
        operation.ids.copy_(ids)
        session.tune(show_progress=False)
        call = compile_forward(operation) if compiled else operation
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            call()
        try:
            for variation in range(3):
                source, lengths, ids, labels = adversarial_rows(width=width, topk=topk, seed=seed + variation)
                operation.scores.view(torch.int32).copy_(source.view(torch.int32))
                operation.lengths.copy_(lengths)
                operation.ids.copy_(ids)
                operation.values.view(torch.int32).fill_(0x7fc12345)
                operation.selected.fill_(-91)
                operation.ordered.cutoffs.fill_(-71)
                operation.ordered.greater.fill_(-73)
                operation.ordered.ties.fill_(-79)
                graph.replay()
                torch.cuda.synchronize()
                check(operation, source, lengths, ids, labels)
        finally:
            graph.reset()


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('width', [1, 64, 511])
@torch.no_grad()
def test_radix_underfull_widths_preserve_bits_padding_and_guarded_replay(compiled, width):
    from ignition import runtime_patches
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()
    device = torch.device('cuda', 0)
    lengths = torch.tensor([0, 1, width // 2, width], dtype=torch.int32)
    labels = ('empty', 'one', 'partial', 'full_width')
    ids = torch.arange(4 * width, dtype=torch.int32).view(4, width)
    ids[:, ::3] = -2
    with RecordedPreparationSession(device=device, checkpoint='underfull-ordered-candidate-bits',
            workload_schema='radix-ordered-row-topk', numerical_policy='ordered-uint32-input-ties') as session:
        operation = Selection(4, width, 512, device, session, radix=True)

        def inputs(variation):
            words = [signed32(SPECIAL_SCORE_BITS[(index + variation) % len(SPECIAL_SCORE_BITS)])
                     for index in range(4 * width)]
            source = torch.tensor(words, dtype=torch.int32).view(4, width).view(torch.float32)
            operation.scores.view(torch.int32).copy_(source.view(torch.int32))
            operation.lengths.copy_(lengths)
            operation.ids.copy_(ids)
            return source

        inputs(0)
        session.tune(show_progress=False)
        call = compile_forward(operation) if compiled else operation
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            call()
        try:
            for variation in range(3):
                source = inputs(variation)
                operation.values.view(torch.int32).fill_(0x7fc12345)
                operation.selected.fill_(-91)
                operation.ordered.cutoffs.fill_(-71)
                operation.ordered.greater.fill_(-73)
                operation.ordered.ties.fill_(-79)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()['allocation.all.allocated']
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()['allocation.all.allocated'] == before
                check(operation, source, lengths, ids, labels)
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("width", "topk", "radix"),
    [
        (64, 512, True),
        (64, 512, False),
        (512, 512, True),
        (512, 512, False),
        (1024, 512, True),
        (1024, 512, False),
        (4096, 2048, False),
    ],
)
@torch.no_grad()
def test_guarded_and_compiled_functional_boundary_rows(width, topk, radix, monkeypatch):
    from ignition import runtime_patches
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components import ordered_row_topk as ort

    runtime_patches.apply()
    device = torch.device('cuda', 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip('requires SM120 or SM121')
    source, lengths, ids = valid_boundary_rows(width, topk=topk)
    with RecordedPreparationSession(device=device, checkpoint='ordered-length-bounds',
            workload_schema='ordered-row-topk', numerical_policy='ordered-uint32-input-ties') as session:
        operation = Selection(len(lengths), width, topk, device, session, radix=radix)
        inputs = operation.scores, operation.lengths, operation.ids
        functional = ort.PreparedOrderedRowTopK(*inputs, operation.control_values, operation.control_ids,
            session=session, name='functional', buffers=operation.guards, radix=radix).functional(session=session)
        operation.scores.view(torch.int32).copy_(source.view(torch.int32))
        operation.lengths.copy_(lengths)
        operation.ids.copy_(ids)
        session.tune(show_progress=False)
        operation.selected.fill_(-91)
        operation.values.view(torch.int32).fill_(-73)

        # Observe the specializations launched by the bound operation, not a separate compilation.
        spills = {}

        def observe(kernel):
            run = kernel.run

            def launch(*args, **kwargs):
                assert torch.cuda.current_device() == device.index
                compiled = run(*args, **kwargs)
                spills[kernel] = compiled.n_spills
                return compiled
            return launch

        kernels = (ort._radix_cutoff_counts, ort._emit) if radix else (ort._cutoff, ort._counts, ort._emit)
        with monkeypatch.context() as patch:
            for kernel in kernels:
                patch.setattr(kernel, 'run', observe(kernel))
            operation.ordered()
        assert spills == dict.fromkeys(kernels, 0)
        check(operation, source, lengths, ids, lengths.tolist())
        assert torch.equal(operation.lengths.cpu(), lengths)

        expected_bits, expected_ids, _ = ordered_reference(source, lengths, ids, topk)
        compiled = torch.compile(functional._run, fullgraph=True, dynamic=False)
        for call in (functional._run, compiled):
            selected, values = call(*inputs)
            assert torch.equal(selected.cpu(), expected_ids)
            assert torch.equal(values.view(torch.int32).cpu(), expected_bits)
        operation.guards.check()
        before = torch.cuda.memory_stats(device)['allocation.all.allocated']
        with pytest.raises(ValueError):
            functional(operation.scores, operation.lengths[:-1], operation.ids)
        with pytest.raises(ValueError):
            functional()
        assert torch.cuda.memory_stats(device)['allocation.all.allocated'] == before


@torch.no_grad()
def test_negative_nan_below_zero_without_coarse_overflow():
    from ignition import runtime_patches
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()
    device = torch.device('cuda', 0)
    source = torch.zeros((1, 4096), dtype=torch.float32)
    source.view(torch.int32)[0, 0] = 0xffc12345 - 2**32
    lengths = torch.tensor([4096], dtype=torch.int32)
    ids = torch.arange(4096, dtype=torch.int32).view(1, -1)
    with RecordedPreparationSession(device=device, checkpoint='negative-nan-coarse-bin',
            workload_schema='ordered-row-topk', numerical_policy='ordered-uint32-input-ties') as session:
        operation = Selection(1, 4096, 2048, device, session)
        operation.scores.view(torch.int32).copy_(source.view(torch.int32))
        operation.lengths.copy_(lengths)
        operation.ids.copy_(ids)
        session.tune(show_progress=False)
        operation()
        torch.cuda.synchronize()
        operation.guards.check()
        print('Non-overflow NaN case: canaries intact; cutoff/G/E=',
              int(operation.ordered.cutoffs.item()) & 0xffffffff,
              int(operation.ordered.greater.sum()), int(operation.ordered.ties.sum()), flush=True)
        print('Base selector retained negative NaN=', bool((operation.control_values.view(torch.int32) == (0xffc12345 - 2**32)).any()), flush=True)
        check(operation, source, lengths, ids, ('negative_nan_nonoverflow',))


def test_emit_evict_first_ptx_parity_and_cudagraph():
    import triton
    from hyperflare_recipes.components import ordered_row_topk as ort

    device = torch.device("cuda", 0)
    torch.manual_seed(666)
    rows, width, k = 8, 4096, 2048
    tiles = triton.cdiv(width, ort._TILE)
    count_block = triton.next_power_of_2(tiles)

    scores = torch.randn((rows, width), dtype=torch.float32, device=device)
    indices = torch.arange(width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    lengths[-1] = k  # boundary row length == K stays untouched by _emit
    cutoffs = torch.zeros((rows,), dtype=torch.int32, device=device)
    greater = torch.zeros((rows, tiles), dtype=torch.int32, device=device)
    ties = torch.zeros((rows, tiles), dtype=torch.int32, device=device)
    out_scores = torch.full((rows, k), float("nan"), dtype=torch.float32, device=device)
    out_indices = torch.full((rows, k), -7, dtype=torch.int32, device=device)

    ort._radix_cutoff_counts[(rows,)](
        scores, indices, lengths, cutoffs, greater, ties, out_scores, out_indices,
        WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE,
        ROW_BLOCK=max(ort._TILE, triton.next_power_of_2(width)), BITS=8, num_warps=16,
    )
    compiled = ort._emit[(rows, tiles)](
        scores.view(torch.int32), indices, lengths, cutoffs, greater, ties,
        out_scores.view(torch.int32), out_indices,
        WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE, COUNT_BLOCK=count_block, num_warps=4,
    )
    torch.cuda.synchronize(device)

    ptx = compiled.asm["ptx"]
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines())

    # Exact bit-level parity against CPU reference on all rows.
    ref_score_bits, ref_ids, _ = ordered_reference(scores.cpu(), lengths.cpu(), indices.cpu(), k)
    assert torch.equal(out_scores.cpu().view(torch.int32), ref_score_bits)
    assert torch.equal(out_indices.cpu(), ref_ids)

    expected_scores = out_scores.clone()
    expected_indices = out_indices.clone()

    # Verify zero-alloc CUDAGraph replay parity.
    out_scores.fill_(float("nan"))
    out_indices.fill_(-7)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            ort._radix_cutoff_counts[(rows,)](
                scores, indices, lengths, cutoffs, greater, ties, out_scores, out_indices,
                WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE,
                ROW_BLOCK=max(ort._TILE, triton.next_power_of_2(width)), BITS=8, num_warps=16,
            )
            ort._emit[(rows, tiles)](
                scores.view(torch.int32), indices, lengths, cutoffs, greater, ties,
                out_scores.view(torch.int32), out_indices,
                WIDTH=width, K=k, TILES=tiles, BLOCK=ort._TILE, COUNT_BLOCK=count_block, num_warps=4,
            )
        out_scores.fill_(float("nan"))
        out_indices.fill_(-7)
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before
        assert torch.equal(out_scores.view(torch.int32), expected_scores.view(torch.int32))
        assert torch.equal(out_indices, expected_indices)
    finally:
        graph.reset()
