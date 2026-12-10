# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The SM120 Q8_0 cute decode GEMV stays within BF16 rounding, in one launch, and in a graph.

Every shipped row count is bounded against a float64 reference computed from the packed
weight and compared with the Q8_0 A16 plan b12x prepares for the same shapes. The
in-kernel split-K launch is covered by the same bounds plus the two properties the split
owns: one launch (no separate reduction kernel), and a product that does not depend on
which splitting CTA arrived last.
"""

import os

import pytest
import torch

from hyperflare_recipes.components.decode_gemv_q8_cute import (DEEP_PROLOGUE, MAX_ROWS, MIN_COLUMNS,
                                                              MULTI_ROW_TACTICS, PROLOGUE_BASES, PROLOGUE_CELL,
                                                              PROLOGUE_CELL2, PROLOGUE_HEAD, PROLOGUE_STAGE,
                                                              PROLOGUE_TAIL, Q8CuteProjection, SCALAR_ROWS,
                                                              SELECTED_ROWS, SIGNAL_END, SIGNAL_ENTRY,
                                                              SIGNAL_EARLY, SPLITS_NONE, STAGED_PROLOGUE,
                                                              column_tile, cute_supported, tactic)

DEVICE = "cuda"
needs_cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")
needs_sm120 = pytest.mark.skipif(not (torch.cuda.is_available()
                                      and torch.cuda.get_device_capability() == (12, 0)),
                                 reason="the cute Q8_0 GEMV requires an SM120 device")
needs_headroom = pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < 3 << 30,
    reason="the target-head reference needs the packed weight and the quantization temporaries")


# BF16 has an eight-bit mantissa, so one output rounding step is 2**-9 relative.
# A tolerance of 2**-8 admits that rounding plus the FP32 accumulation order of the
# launches that serve the same projection.
ROUNDING_TOLERANCE = 2.0 ** -8
BLOCK_WEIGHTS = 32


def _packed_weight(columns, inner, seed=29):
    """A resident Q8_0 weight and a reader for the logical weight it stores.

    The GGML blocks are filled directly and b12x's `pack_weight` owns the retiling,
    exactly as the last step of a checkpoint conversion does, so a shape whose BF16
    source matrix would not fit beside a served engine is still testable. The decoded
    weight of this storage is what `_logical_weight` reads, so a reference computed
    from it stays exact.
    """
    from b12x.gemm.blockscaled import pack_weight

    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    blocks = torch.empty((columns, inner // BLOCK_WEIGHTS, 34), dtype=torch.uint8, device=DEVICE)
    scale = (torch.rand((columns, inner // BLOCK_WEIGHTS), dtype=torch.float32, device=DEVICE,
                        generator=generator) * 0.02 + 1e-4).half()
    blocks[..., :2] = scale.view(torch.uint8).reshape(columns, inner // BLOCK_WEIGHTS, 2)
    values = torch.randint(-127, 128, (columns, inner // BLOCK_WEIGHTS, BLOCK_WEIGHTS), dtype=torch.int8,
                           device=DEVICE, generator=generator)
    blocks[..., 2:] = values.view(torch.uint8)
    return pack_weight(blocks, recipe="q8_0")


def _logical_weight(pack, start, stop):
    """The float32 weight of the column range `[start, stop)` from the packed storage."""
    columns, inner = pack.out_features, pack.in_features
    tile = column_tile(columns)
    assert start % tile == 0 and stop % tile == 0
    tiles, blocks = columns // tile, inner // BLOCK_WEIGHTS
    values = (pack.values.view(tiles, blocks, tile, BLOCK_WEIGHTS)[start // tile:stop // tile]
              .permute(0, 2, 1, 3).reshape(stop - start, blocks, BLOCK_WEIGHTS).view(torch.int8).float())
    bases = pack.metadata.view(torch.float16).reshape(blocks, columns)[:, start:stop].float()
    return (values * bases.t()[:, :, None]).reshape(stop - start, inner)


def _source(rows, inner, seed=23):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.randn((rows, inner), dtype=torch.bfloat16, device=DEVICE, generator=generator) * 0.125


def _assert_within_output_rounding(output, exact):
    tolerance = ROUNDING_TOLERANCE * exact.abs().max().item()
    torch.testing.assert_close(output.double(), exact, rtol=ROUNDING_TOLERANCE, atol=tolerance)


def _workspace(module, rows, columns, per_cta, splits):
    """The split-K workspace of one launch, or the empty pair an unsplit launch takes."""
    if splits == 1:
        return torch.empty(0, dtype=torch.float32, device=DEVICE), torch.empty(0, dtype=torch.int32,
                                                                              device=DEVICE)
    partial_count, tile_count = module.split_workspace_shape(rows, columns, per_cta, splits)
    return (torch.zeros(partial_count, dtype=torch.float32, device=DEVICE),
            torch.zeros(tile_count, dtype=torch.int32, device=DEVICE))


def _launch(module, source, pack, output, geometry):
    per_cta, threads, pdl, prologue, signal, splits = geometry
    partials, arrivals = _workspace(module, source.shape[0], pack.out_features, per_cta, splits)
    module.q8_gemv(source, pack.values.view(torch.int8), pack.metadata.view(torch.float16), output,
                   per_cta, threads, pdl, prologue, signal, 0, 0, splits,
                   partials.data_ptr(), arrivals.data_ptr(), partials.numel(), arrivals.numel())


def _chunked_reference(source, pack, chunk=16384):
    """The float64 product, assembled from column chunks so the reference fits beside the weights."""
    columns = pack.out_features
    rows = []
    for row in range(source.shape[0]):
        chunks = [source[row:row + 1].double() @ _logical_weight(pack, start, min(start + chunk, columns)).double().t()
                  for start in range(0, columns, chunk) if start % column_tile(columns) == 0]
        rows.append(torch.cat(chunks, dim=1))
    return torch.cat(rows, dim=0)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_gemv_result_is_within_bf16_output_rounding():
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for rows, columns, inner in ((1, 2304, 2304), (4, 1056, 2304), (MAX_ROWS, 6552, 2304),
                                 (MAX_ROWS, 8600, 2304)):
        pack = _packed_weight(columns, inner)
        source = _source(rows, inner)
        output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        geometry = tactic(rows, inner, columns)
        _launch(module, source, pack, output, geometry)
        torch.cuda.synchronize()
        _assert_within_output_rounding(output, source.double() @ _logical_weight(pack, 0, columns).double().t())


@needs_cuda
@needs_sm120
@needs_headroom
@torch.no_grad()
def test_cute_gemv_target_head_is_within_bf16_output_rounding():
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    columns, inner, rows = 201024, 2304, 1
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, output, tactic(rows, inner, columns))
    torch.cuda.synchronize()
    _assert_within_output_rounding(output, _chunked_reference(source, pack))


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_gemv_deep_prologue_does_not_change_the_product():
    """The prefetch and register preload are the only difference; the bits must match."""
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    columns, inner, rows = 6552, 2304, 2
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    per_cta, threads, _, _, _, _ = tactic(rows, inner, columns)
    prologue = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    serial = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    deepest = (PROLOGUE_HEAD | PROLOGUE_TAIL | PROLOGUE_BASES | PROLOGUE_CELL | PROLOGUE_CELL2
               | PROLOGUE_STAGE)
    _launch(module, source, pack, prologue, (per_cta, threads, True, deepest, SIGNAL_ENTRY, SPLITS_NONE))
    _launch(module, source, pack, serial, (per_cta, threads, False, 0, 0, SPLITS_NONE))
    torch.cuda.synchronize()
    torch.testing.assert_close(prologue, serial, rtol=0, atol=0)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_three_row_signal_placement_does_not_change_the_product():
    """The prepared three-row tactic fires its dependent at entry; the bits must match.

    The signal placement selects where `griddepcontrol.launch_dependents` runs, so it
    moves the launch of the dependent and never the visibility of this launch's
    stores. The prepared three-row geometry therefore has to reproduce the product of
    the same geometry with the signal after the stores, a graph replay has to
    reproduce the direct launch, and a chain whose second launch consumes the first
    one's row has to produce the same row under both placements.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for columns, inner in ((1024, 2304), (2304, 3072), (6552, 2304)):
        # The resident packing keeps the test inside the free memory of a device that
        # also runs the served engine.
        pack = _packed_weight(columns, inner)
        source = _source(3, inner)
        per_cta, threads, pdl, prologue, signal, splits = tactic(3, inner, columns)
        assert signal == SIGNAL_ENTRY, "the prepared three-row launch signals at entry"
        after_stores = torch.empty((3, columns), dtype=torch.bfloat16, device=DEVICE)
        prepared = torch.empty((3, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, after_stores,
                (per_cta, threads, pdl, prologue, SIGNAL_END, splits))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch(module, source, pack, prepared,
                    (per_cta, threads, pdl, prologue, signal, splits))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(prepared, after_stores, rtol=0, atol=0)
        # A replay reproduces the direct launch of the same geometry.
        prepared.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(prepared, after_stores, rtol=0, atol=0)
        if columns == 1024:
            # The numerical bound of the suite, at the narrowest three-row row.
            _assert_within_output_rounding(prepared, source.double()
                                           @ _logical_weight(pack, 0, columns).double().t())
        del pack, after_stores, prepared, graph
        torch.cuda.empty_cache()

    # A chain of two launches whose second one consumes the first one's output: the
    # dependent waits for the producer before it reads the row, so the placement may
    # not change what the chain writes. The 2304x2304 projection is the shape whose
    # output row can feed the next projection's source.
    columns, inner = 2304, 2304
    pack = _packed_weight(columns, inner)
    source = _source(3, inner)
    per_cta, threads, pdl, prologue, signal, splits = tactic(3, inner, columns)
    middle = torch.empty((3, columns), dtype=torch.bfloat16, device=DEVICE)
    chained = torch.empty((3, columns), dtype=torch.bfloat16, device=DEVICE)
    reference = torch.empty((3, columns), dtype=torch.bfloat16, device=DEVICE)
    for placement, second_out in ((SIGNAL_END, reference), (signal, chained)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch(module, source, pack, middle,
                    (per_cta, threads, pdl, prologue, placement, splits))
            _launch(module, middle, pack, second_out,
                    (per_cta, threads, pdl, prologue, placement, splits))
        graph.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(chained, reference, rtol=0, atol=0)


@pytest.mark.parametrize("rows,inner,columns,bias,expected", [
    (1, 2304, 2304, None, True),
    (2, 2304, 2304, None, True),
    (6, 2304, 2304, None, 6 in SELECTED_ROWS),    # the six-row speculative round
    (MAX_ROWS, 2304, 2304, None, MAX_ROWS in SELECTED_ROWS),  # a wider step keeps b12x's plan
    (MAX_ROWS + 1, 2304, 2304, None, False),      # wider than a decode step keeps b12x's plan
    (1, 2304, MIN_COLUMNS - 8, None, False),      # too few columns to occupy the device
    (1, 2304, 2304, True, False),                 # a bias keeps b12x's plan
])
@needs_cuda
@needs_sm120
def test_cute_gemv_support_boundaries(rows, inner, columns, bias, expected):
    pack = _packed_weight(columns, inner)
    bias_tensor = torch.zeros((columns,), dtype=torch.bfloat16, device=DEVICE) if bias else None
    source = _source(rows, inner)
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    assert cute_supported(source, pack, output, bias_tensor) is expected


@needs_cuda
@needs_sm120
def test_cute_gemv_prepared_tactics_are_legal_for_the_real_widths():
    pack = _packed_weight(2304, 2304)
    for columns, inner in ((2304, 2304), (3072, 2304), (6552, 2304), (8600, 2304), (201024, 2304),
                           (1024, 2304), (1056, 2304)):
        for rows in (1, MAX_ROWS):
            per_cta, threads, pdl, prologue, signal, splits = tactic(rows, inner, columns)
            assert columns % per_cta == 0, f"{columns} is not divisible by {per_cta}"
            assert isinstance(pdl, bool) and 0 <= prologue <= 63
            assert signal in (SIGNAL_END, SIGNAL_EARLY, SIGNAL_ENTRY)
            if rows <= SCALAR_ROWS:
                assert threads in (128, 256, 512) and threads % per_cta == 0
                assert (threads // per_cta) & (threads // per_cta - 1) == 0, "the inner-block groups must be a power of two"
                # A split owns at least one inner block, and the whole-slice stage covers
                # one column tile and does not combine with a split.
                assert splits >= SPLITS_NONE and inner // BLOCK_WEIGHTS >= splits
                assert splits == SPLITS_NONE or (prologue & PROLOGUE_STAGE) == 0
            else:
                # The tensor-core launch is eight columns per sub-tile over the warps
                # that split its inner dimension: it has no cell preload and no split.
                assert (per_cta, threads) in MULTI_ROW_TACTICS
                assert threads == 32 * (threads // 32) and threads <= 512
                assert (prologue & (PROLOGUE_CELL | PROLOGUE_CELL2)) == 0
                assert splits == SPLITS_NONE
    assert cute_supported(_source(1, 2304), pack, torch.empty((1, 2304), dtype=torch.bfloat16, device=DEVICE))
    assert DEEP_PROLOGUE & PROLOGUE_CELL


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_prepared_cute_projection_selects_one_launch_and_replays_in_a_graph():
    from torch.profiler import ProfilerActivity, profile

    from hyperflare_recipes.components.linear import prepare_projection
    from ignition.preparation.tuning import PreparationSession

    columns, inner = 2304, 2304
    pack = _packed_weight(columns, inner)
    source = _source(1, inner)
    output = torch.empty((1, columns), dtype=torch.bfloat16, device=DEVICE)
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        # A step wider than the prepared round counts keeps b12x's plan: the row gate
        # selects this kernel for the row counts its register footprint leaves room for.
        wide = torch.empty((MAX_ROWS, columns), dtype=torch.bfloat16, device=DEVICE)
        if MAX_ROWS not in SELECTED_ROWS:
            from hyperflare_recipes.components.linear import QuantizedProjection

            wide_projection = prepare_projection(_source(MAX_ROWS, inner), pack, wide, session=session,
                                                 name="wide", workspace=None)
            assert isinstance(wide_projection, QuantizedProjection)
        projection = prepare_projection(
            source, pack, output, session=session, name="decode", workspace=None, activation_mode="a16"
        )
        # No b12x plan: the cute launch owns this projection.
        assert isinstance(projection, Q8CuteProjection)
        auto_projection = prepare_projection(
            source, pack, output, session=session, name="auto_decode", workspace=None, activation_mode="auto"
        )
        assert not isinstance(auto_projection, Q8CuteProjection)
        projection = projection.functional(session=session)
        result = projection(source)
        torch.cuda.synchronize()
        _assert_within_output_rounding(result, source.double() @ _logical_weight(pack, 0, columns).double().t())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = projection(source)
        for _ in range(2):
            source.normal_()
            expected = projection(source)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        source.copy_(_source(1, inner))
        kernel_names = []
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            projection(source)
            torch.cuda.synchronize()
        for event in trace.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                kernel_names.append(event.key)
        assert len(kernel_names) == 1 and "q8_gemv_kernel" in kernel_names[0], kernel_names


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_wide_slice_stage_is_bit_identical_to_the_streamed_launch():
    """The whole-slice stage moves the same cells in the same order, so the bits match.

    A CTA wider than one Q8_0 value tile stages several runs; the stage writes them at
    the column offsets the reduction reads, so a faster read may not change the
    product.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for columns, inner, rows in ((201024, 2304, 1), (2304, 2304, 1), (6552, 2304, 1)):
        pack = _packed_weight(columns, inner)
        source = _source(rows, inner)
        streamed = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        staged = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        # Both launches use one geometry, so the shared partial-sum tree is the same
        # and only the prologue differs: the widest value tile the output width admits,
        # over 512 threads (the head takes 32 columns per CTA; a width that is not a
        # multiple of 32 keeps eight).
        wide = next(tile for tile in (32, 16, 8) if columns % tile == 0)
        _launch(module, source, pack, streamed, (wide, 512, False, 0, 0, SPLITS_NONE))
        _launch(module, source, pack, staged, (wide, 512, True, STAGED_PROLOGUE, SIGNAL_EARLY, SPLITS_NONE))
        torch.cuda.synchronize()
        torch.testing.assert_close(staged, streamed, rtol=0, atol=0)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_target_head_wide_stage_replays_in_a_graph_within_output_rounding():
    """The staged head launch captures into a graph and still matches the FP64 product.

    A staged CTA keeps its whole slice in shared memory, which is the launch shape with
    the largest dynamic shared-memory request; the capture proves the attribute is
    raised for that instantiation and that a replay reproduces a direct launch bit for
    bit.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    columns, inner, rows = 201024, 2304, 1
    per_cta, threads, pdl, _, signal, _ = tactic(rows, inner, columns)
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(module, source, pack, output, (32, 512, pdl, STAGED_PROLOGUE, signal, SPLITS_NONE))
    direct = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, direct, (32, 512, pdl, STAGED_PROLOGUE, signal, SPLITS_NONE))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, direct, rtol=0, atol=0)
    _assert_within_output_rounding(direct, _chunked_reference(source, pack))


# The narrow dense rows: an output width whose launch cannot fill the device at one CTA
# per column tile. The prepared table splits those rows, and these tests pin the split's
# two contracts besides the numerical bound: one kernel launch, and a product that does
# not depend on which splitting CTA arrived last.
SPLIT_ROWS = ((1, 1024), (2, 1024), (1, 1056), (2, 2304))
SPLIT_COUNT = 3


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_splitk_gemv_result_is_within_bf16_output_rounding():
    """A split-K launch stays within the bound the unsplit launch has to meet."""
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for rows, columns in SPLIT_ROWS:
        pack = _packed_weight(columns, 2304)
        source = _source(rows, 2304)
        output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        per_cta = next(tile for tile in (8, 16) if columns % tile == 0)
        _launch(module, source, pack, output, (per_cta, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLIT_COUNT))
        torch.cuda.synchronize()
        _assert_within_output_rounding(output, source.double() @ _logical_weight(pack, 0, columns).double().t())


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_splitk_gemv_product_does_not_depend_on_the_arrival_order():
    """The reducing CTA sums the splits in index order, so the bits do not move.

    Every launch gets its own partial plane and its own arrival counters, because two
    launches that share one overlap under a programmatic dependent launch; the products
    of those launches still have to be identical.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for rows, columns in ((1, 1024), (2, 2304)):
        pack = _packed_weight(columns, 2304)
        source = _source(rows, 2304)
        first = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, first, (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLIT_COUNT))
        torch.cuda.synchronize()
        for _ in range(3):
            repeat = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
            _launch(module, source, pack, repeat, (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLIT_COUNT))
            torch.cuda.synchronize()
            torch.testing.assert_close(repeat, first, rtol=0, atol=0)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_splitk_gemv_is_one_kernel_launch_and_replays_in_a_graph():
    """The split reduction runs inside the launch: one kernel, and a graph replays it.

    The replay is compared to a direct launch of the same geometry bit for bit, and to
    the float64 product, so neither the arrival counters nor the partial plane leaks a
    dependence on the previous launch.
    """
    from torch.profiler import ProfilerActivity, profile

    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    rows, columns = 1, 1024
    pack = _packed_weight(columns, 2304)
    source = _source(rows, 2304)
    geometry = (8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, SPLIT_COUNT)
    # One prepared workspace, as a prepared projection holds it: replaying into a plane
    # the allocator may have handed on would test the allocator, not the kernel.
    partials, arrivals = _workspace(module, rows, columns, geometry[0], SPLIT_COUNT)
    captured = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        module.q8_gemv(source, pack.values.view(torch.int8), pack.metadata.view(torch.float16),
                       captured, geometry[0], geometry[1], geometry[2], geometry[3], geometry[4],
                       0, 0, SPLIT_COUNT, partials.data_ptr(), arrivals.data_ptr(),
                       partials.numel(), arrivals.numel())
    direct = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, direct, geometry)
    torch.cuda.synchronize()
    # The replay reads the source the forward has at replay time, and it reproduces a
    # direct launch of the same geometry bit for bit.
    for _ in range(2):
        source.normal_()
        fresh = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, fresh, geometry)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, fresh, rtol=0, atol=0)
    _assert_within_output_rounding(fresh, source.double() @ _logical_weight(pack, 0, columns).double().t())

    kernel_names = []
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        module.q8_gemv(source, pack.values.view(torch.int8), pack.metadata.view(torch.float16),
                       direct, geometry[0], geometry[1], geometry[2], geometry[3], geometry[4],
                       0, 0, SPLIT_COUNT, partials.data_ptr(), arrivals.data_ptr(),
                       partials.numel(), arrivals.numel())
        torch.cuda.synchronize()
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernel_names.append(event.key)
    assert len(kernel_names) == 1 and "q8_gemv_kernel" in kernel_names[0], kernel_names


@needs_cuda
@needs_sm120
def test_splitk_gemv_rejects_a_workspace_that_is_too_small():
    """The partial plane and the arrival counters are validated against the geometry."""
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    rows, columns, inner = 2, 1024, 2304
    pack = _packed_weight(columns, inner)
    source, output = _source(rows, inner), torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    partials = torch.zeros(16, dtype=torch.float32, device=DEVICE)
    arrivals = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="partial plane"):
        module.q8_gemv(source, pack.values.view(torch.int8), pack.metadata.view(torch.float16), output,
                       8, 128, True, PROLOGUE_CELL, SIGNAL_EARLY, 0, 0, SPLIT_COUNT,
                       partials.data_ptr(), arrivals.data_ptr(), partials.numel(), arrivals.numel())


@needs_cuda
@needs_sm120
def test_target_head_and_the_wide_rows_keep_the_unsplit_launch():
    """The head is at the device read roof, so it keeps the streamed eight-column launch."""
    for columns in (201024, 8600, 6552, 3072):
        for rows in SELECTED_ROWS:
            assert tactic(rows, 2304, columns)[5] == SPLITS_NONE, (rows, columns)
    # The narrow widths of the scalar rows split their inner dimension; a multi-row
    # launch reduces complete columns per warp and has no split.
    for columns in (1024, 1056):
        for rows in range(1, SCALAR_ROWS + 1):
            assert tactic(rows, 2304, columns)[5] > SPLITS_NONE, (rows, columns)
        for rows in range(SCALAR_ROWS + 1, len(SELECTED_ROWS) + 1):
            assert tactic(rows, 2304, columns)[5] == SPLITS_NONE, (rows, columns)
    # A shape the table does not name keeps the unsplit launch: its split count would be
    # a measurement, and only the measured widths have one.
    assert tactic(MAX_ROWS, 2304, 1024)[5] == SPLITS_NONE


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_prepared_split_projection_prepares_its_workspace_and_replays_in_a_graph():
    """The prepared split projection owns its partial plane and replays from a graph."""
    from hyperflare_recipes.components.linear import prepare_projection
    from ignition.preparation.tuning import PreparationSession

    columns, inner = 1024, 2304
    pack = _packed_weight(columns, inner)
    source = _source(1, inner)
    output = torch.empty((1, columns), dtype=torch.bfloat16, device=DEVICE)
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        projection = prepare_projection(
            source, pack, output, session=session, name="split", workspace=None, activation_mode="a16"
        )
        assert isinstance(projection, Q8CuteProjection)
        assert projection.splits == tactic(1, inner, columns)[5] > SPLITS_NONE
        expected = projection.library.split_workspace_shape(1, columns, projection.geometry[0],
                                                            projection.splits)
        assert projection.partials.numel() == expected[0] and projection.arrivals.numel() == expected[1]
        projection = projection.functional(session=session)
        result = projection(source)
        torch.cuda.synchronize()
        _assert_within_output_rounding(result, source.double() @ _logical_weight(pack, 0, columns).double().t())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = projection(source)
        for _ in range(2):
            source.normal_()
            expected_output = projection(source)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, expected_output, rtol=0, atol=0)


# The multi-row tensor-core launch: a six-row speculative round reads one Q8_0 tile
# once and accumulates the whole round on the tensor core. The tests below pin the
# three properties that launch owns besides the numerical bound: one kernel launch,
# a product that does not depend on which inner range finished last, and a captured
# replay of the same launch.
MULTI_ROW_ROWS = (3, 6)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_multi_row_gemv_result_is_within_bf16_output_rounding():
    """A three- to six-row launch stays within the bound the one-row launch meets.

    The launch rounds every `int8_value * block_base` to the BF16 fragment value the
    tensor-core dot consumes, which is one output rounding step of the BF16 rows the
    projection writes.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for rows, columns, inner in ((3, 2304, 2304), (4, 1024, 2304), (5, 6552, 2304),
                                 (6, 8600, 2304), (6, 3072, 2304)):
        pack = _packed_weight(columns, inner)
        source = _source(rows, inner)
        output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, output, tactic(rows, inner, columns))
        torch.cuda.synchronize()
        _assert_within_output_rounding(output,
                                       source.double() @ _logical_weight(pack, 0, columns).double().t())


@needs_cuda
@needs_sm120
@needs_headroom
@torch.no_grad()
def test_multi_row_gemv_target_head_is_within_bf16_output_rounding():
    """The six-row target head keeps the numerical bound of the one-row launch."""
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    columns, inner, rows = 201024, 2304, 6
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, output, tactic(rows, inner, columns))
    torch.cuda.synchronize()
    _assert_within_output_rounding(output, _chunked_reference(source, pack))


@needs_cuda
@needs_sm120
@needs_headroom
@torch.no_grad()
def test_widened_q8_0_target_head_delivers_fp32_logits_within_bf16_rounding():
    """The FP32 logits head binds the SM120 launch and keeps b12x's product.

    `WidenedQuantizedProjection` is how the vocabulary-parallel logits bind a packed
    target head: a kernel writes BF16 rows and the projection widens them into the FP32
    output its consumer declares. A Q8_0 shard of one to six rows on an SM120 device
    binds the SM120 Q8_0 GEMV launch instead of b12x's Q8_0 A16 plan, so the widened
    rows must agree with that plan within one BF16 output rounding and select the same
    vocabulary entry for every row. A prepared core binds the projection functionally,
    so the forward-allocating route is checked against the bound-output launch and
    against its compiled forward, and a step wider than the prepared round counts must
    keep b12x's plan.
    """
    from dataclasses import replace

    from b12x.gemm import blockscaled
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import PreparationSession

    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.vocabulary import WidenedQuantizedProjection

    columns, inner = 201024, 2304
    pack = _packed_weight(columns, inner)
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        for rows in (1, 3):
            source = _source(rows, inner)
            reference = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
            query = replace(blockscaled.query_from_call(source, pack, out=reference),
                            workspace_form="provided", workspace_nbytes=None)
            blockscaled.mm(source, pack, out=reference, plan=blockscaled.plan(query))
            output = torch.empty((rows, columns), dtype=torch.float32, device=DEVICE)
            projection = WidenedQuantizedProjection(source, pack, output, session=session, name="logits.head")
            assert isinstance(projection.projection, Q8CuteProjection)
            logits = projection(source)
            torch.cuda.synchronize()
            assert logits.dtype is torch.float32 and logits.shape == (rows, columns)
            assert logits.data_ptr() == output.data_ptr(), "the widened rows must fill the declared FP32 output"
            _assert_within_output_rounding(logits, reference.double())
            assert torch.equal(logits.argmax(dim=1), reference.argmax(dim=1)), "the head selects another vocabulary entry"
            prepared = WidenedQuantizedProjection(source, pack, output, session=session,
                                                  name="logits.head.prepared").functional(session=session)
            allocated = prepared(source)
            torch.cuda.synchronize()
            assert allocated.dtype is torch.float32 and allocated.shape == (rows, columns)
            torch.testing.assert_close(allocated, logits, rtol=0, atol=0)
            if rows == 3:
                # A prepared core compiles the forward that carries this launch.
                torch.testing.assert_close(compile_forward(_CuteForward(prepared, source))(), allocated,
                                           rtol=0, atol=0)
            del source, reference, output, logits, allocated
            torch.cuda.empty_cache()
        # Rows 7 and 8 are wider than the prepared round counts and keep b12x's plan.
        wider_rows = 7
        wider = WidenedQuantizedProjection(_source(wider_rows, inner), pack,
            torch.empty((wider_rows, columns), dtype=torch.float32, device=DEVICE),
            session=session, name="logits.head.wider")
        assert isinstance(wider.projection, QuantizedProjection)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_multi_row_gemv_is_one_kernel_launch_that_replays_in_a_graph():
    """The whole round is one launch, it replays from a graph, and it is repeatable.

    The inner ranges of a column tile are summed in ascending range order, so
    repeated launches are bit-identical; a replay is compared to a direct launch of
    the same geometry bit for bit, and the kernel count of one launch is one.
    """
    from torch.profiler import ProfilerActivity, profile

    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    rows, columns, inner = 6, 2304, 2304
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    geometry = tactic(rows, inner, columns)
    captured = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(module, source, pack, captured, geometry)
    direct = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, direct, geometry)
    torch.cuda.synchronize()
    for _ in range(2):
        source.normal_()
        fresh = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, fresh, geometry)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, fresh, rtol=0, atol=0)
    repeat = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, repeat, geometry)
    torch.cuda.synchronize()
    torch.testing.assert_close(repeat, fresh, rtol=0, atol=0)
    _assert_within_output_rounding(fresh,
                                   source.double() @ _logical_weight(pack, 0, columns).double().t())

    kernel_names = []
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        _launch(module, source, pack, direct, geometry)
        torch.cuda.synchronize()
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernel_names.append(event.key)
    assert len(kernel_names) == 1 and "q8_gemv_mma_kernel" in kernel_names[0], kernel_names


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_multi_row_gemv_reduces_one_weight_tile_for_the_whole_round():
    """Every row of a six-row round is read from one launch of one geometry.

    A launch of `rows` rows costs one read of the packed tile, so the six rows all
    arrive from the same launch; the test pins that the launch is the tensor-core one
    at the measured geometry and that all six rows are written.
    """
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    rows, columns, inner = 6, 2304, 2304
    per_cta, threads, _, prologue, signal, splits = tactic(rows, inner, columns)
    assert (per_cta, threads) in MULTI_ROW_TACTICS and splits == SPLITS_NONE
    assert (prologue & (PROLOGUE_CELL | PROLOGUE_CELL2)) == 0
    pack = _packed_weight(columns, inner)
    source = _source(rows, inner)
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
    _launch(module, source, pack, output, (per_cta, threads, True, prologue, signal, splits))
    torch.cuda.synchronize()
    # Six distinct rows of the round: a launch that only reduced the first row would
    # leave the other five at their initial value.
    exact = source.double() @ _logical_weight(pack, 0, columns).double().t()
    assert torch.all(output[5].float() != 0), "the last row of the round was not written"
    _assert_within_output_rounding(output, exact)
    del exact


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_prepared_six_row_projection_selects_one_launch_and_replays_in_a_graph():
    """A prepared six-row projection is one launch, and a seven-row step is not selected.

    The projection is constructed directly instead of through a preparation session so
    the launch and its replay are measured without the tuning batch of the surrounding
    core; the row gate that selects it is `cute_supported`, and a seven-row step falls
    through to b12x's Q8_0 plan.
    """
    columns, inner = 2304, 2304
    pack = _packed_weight(columns, inner)
    source = _source(6, inner)
    output = torch.empty((6, columns), dtype=torch.bfloat16, device=DEVICE)
    projection = Q8CuteProjection(source, pack, output, name="round")
    assert projection.geometry == tactic(6, inner, columns)
    assert projection.splits == SPLITS_NONE
    result = projection(source)
    torch.cuda.synchronize()
    _assert_within_output_rounding(result,
                                   source.double() @ _logical_weight(pack, 0, columns).double().t())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = projection(source)
    for _ in range(2):
        source.normal_()
        expected = projection(source)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    # A seven-row step is wider than the prepared round counts and keeps b12x's plan.
    assert not cute_supported(_source(7, inner), pack,
                              torch.empty((7, columns), dtype=torch.bfloat16, device=DEVICE))


# The extension is prepared before capture and dropped from a serialized projection,
# so these two tests cover the preparation gate and the replay paths that reach the
# operator without it.
def test_q8cute_kernel_gates_on_sm120():
    """The kernel is offered on SM120 only; every other device keeps b12x's plan."""
    from hyperflare_recipes.components.q8cute_kernel import supported

    if not torch.cuda.is_available():
        assert supported() is False
        return
    assert supported() is (torch.cuda.get_device_capability() == (12, 0))


@needs_cuda
@needs_sm120
def test_q8cute_kernel_preparation_refuses_cuda_graph_capture(monkeypatch):
    """A process that has not built the extension cannot build it inside a capture."""
    from hyperflare_recipes.components import q8cute_kernel

    Q8CuteProjection(_source(1, 2304), _packed_weight(2304, 2304),
                     torch.empty((1, 2304), dtype=torch.bfloat16, device=DEVICE), name="capture")
    monkeypatch.setattr(q8cute_kernel, "_LOADED_MODULE", None)
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            q8cute_kernel.initialize()


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_gemv_rows_one_to_six_are_within_the_float64_bound():
    """Every shipped row count reproduces the float64 product of the packed weight."""
    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    columns, inner = 2304, 2304
    pack = _packed_weight(columns, inner)
    exact = _logical_weight(pack, 0, columns).double()
    for rows in SELECTED_ROWS:
        source = _source(rows, inner)
        output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, output, tactic(rows, inner, columns))
        torch.cuda.synchronize()
        _assert_within_output_rounding(output, source.double() @ exact.t())
        del source, output
    assert SELECTED_ROWS == (1, 2, 3, 4, 5, 6)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_gemv_matches_the_b12x_q8_0_plan_within_one_output_rounding():
    """The cute launch and b12x's Q8_0 A16 plan agree on every row count they serve.

    b12x prepares the same resident Q8_0 storage with its own workspace; its product is
    the reference the cute launch replaces, so the two may differ by one BF16 output
    rounding and no more. The 1024-column row is the split launch and the six-row row is
    the tensor-core launch; both are compared with b12x's plan for the same shape.
    """
    from dataclasses import replace

    from b12x.gemm import blockscaled

    from hyperflare_recipes.components.q8cute_kernel import initialize

    module = initialize(device=DEVICE)
    for rows, columns, inner in (
        (1, 2304, 2304), (1, 1056, 2304), (2, 1024, 2304), (6, 2304, 2304), (6, 6552, 2304),
    ):
        pack = _packed_weight(columns, inner)
        source = _source(rows, inner)
        reference = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        query = replace(blockscaled.query_from_call(source, pack, out=reference),
                        workspace_form="provided", workspace_nbytes=None)
        plan = blockscaled.plan(query)
        nbytes = plan.memory_requirements().scratch_nbytes
        workspace = torch.empty(nbytes, dtype=torch.uint8, device=DEVICE) if nbytes else None
        blockscaled.mm(source, pack, out=reference, plan=plan, workspace=workspace)
        output = torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE)
        _launch(module, source, pack, output, tactic(rows, inner, columns))
        torch.cuda.synchronize()
        _assert_within_output_rounding(output, reference.double())
        del pack, source, reference, output, workspace
        torch.cuda.empty_cache()


@needs_cuda
@needs_sm120
def test_prepared_cute_projection_rejects_a_source_it_cannot_read():
    """The prepared launch validates the source it reads at call time."""
    columns, inner, rows = 2304, 2304, 2
    projection = Q8CuteProjection(_source(rows, inner), _packed_weight(columns, inner),
                                  torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE),
                                  name="validated")
    with pytest.raises(ValueError, match="BF16 CUDA source"):
        projection(_source(rows, inner).float())
    with pytest.raises(ValueError, match="contiguous"):
        projection(_source(rows, 2 * inner)[:, ::2])
    with pytest.raises(ValueError, match="rows of"):
        projection(_source(rows + 1, inner))
    if torch.cuda.device_count() > 1:
        with torch.cuda.device(1):
            with pytest.raises(ValueError, match="prepared device"):
                projection(_source(rows, inner))


@needs_cuda
@needs_sm120
def test_prepared_cute_projection_rejects_a_substituted_weight():
    """A weight swapped into the prepared launch must be the Q8_0 storage it prepared."""
    from dataclasses import replace

    columns, inner, rows = 2304, 2304, 1
    pack = _packed_weight(columns, inner)
    projection = Q8CuteProjection(_source(rows, inner), pack,
                                  torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE),
                                  name="substituted")
    source = _source(rows, inner)
    with pytest.raises(ValueError, match="Q8_0 block storage"):
        projection(source, weight=replace(pack, codec="iq2_xs"))
    with pytest.raises(ValueError, match="uint8 block payload"):
        projection(source, weight=replace(pack, values=pack.values.view(torch.int8)))
    with pytest.raises(ValueError, match="prepared geometry"):
        projection(source, weight=replace(pack, metadata=pack.metadata[:, :columns - 8]))
    with pytest.raises(ValueError, match="contiguous"):
        projection(source, weight=replace(pack, values=torch.cat([pack.values] * 2)[::2]))
    shorter = _packed_weight(columns - 128, inner)
    with pytest.raises(ValueError, match="prepared projection geometry"):
        projection(source, weight=shorter)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_scratch_arena_audit_accepts_a_q8_projection():
    """The prepared-scratch audit classifies the cute launch instead of failing on it."""
    from ignition.preparation.scratch import ScratchArena
    from qualify.graph_execution import _ScratchArenaAudit

    columns, inner, rows = 1024, 2304, 1
    projection = Q8CuteProjection(_source(rows, inner), _packed_weight(columns, inner),
                                  torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE),
                                  name="audited")
    audit = _ScratchArenaAudit(ScratchArena(DEVICE))
    audit.projection("decode.lm_head", projection)
    assert audit.families["q8_projection"] == 1


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_projection_pickles_and_replays_through_the_operator(monkeypatch):
    """A pickled projection replays in a process that has not built the extension."""
    import pickle

    from hyperflare_recipes.components import q8cute_kernel

    columns, inner, rows = 2304, 2304, 2
    projection = Q8CuteProjection(_source(rows, inner), _packed_weight(columns, inner),
                                  torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE),
                                  name="pickled").functional(session=None)
    assert projection.library is not None
    restored = pickle.loads(pickle.dumps(projection))
    assert restored.library is None, "the native extension module cannot travel in a pickle"
    source = _source(rows, inner)
    direct = projection(source)
    torch.cuda.synchronize()
    # A replay after unpickling reaches the operator, which prepares the extension when
    # its process has not built it.
    monkeypatch.setattr(q8cute_kernel, "loaded", lambda: None)
    replay = restored(source)
    torch.cuda.synchronize()
    torch.testing.assert_close(replay, direct, rtol=0, atol=0)


class _CuteForward:
    """A projection wrapped as the callable an AOT-compiled forward compiles."""

    def __init__(self, projection, source):
        self.projection, self.source = projection, source

    def __call__(self):
        return self.projection(self.source)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cute_projection_compiles_with_aot_forward(tmp_path):
    """An AOT-compiled forward of a cute projection keeps its product and replays."""
    from ignition.preparation.aot import aot_forward

    columns, inner, rows = 2304, 2304, 2
    projection = Q8CuteProjection(_source(rows, inner), _packed_weight(columns, inner),
                                  torch.empty((rows, columns), dtype=torch.bfloat16, device=DEVICE),
                                  name="compiled").functional(session=None)
    forward = _CuteForward(projection, _source(rows, inner))
    generated = forward()
    torch.cuda.synchronize()
    compiled = aot_forward(forward)
    # The compiled forward reproduces the launch of the source the wrapper holds.
    forward.source = _source(rows, inner, seed=31)
    reference = forward()
    torch.cuda.synchronize()
    torch.testing.assert_close(compiled(forward), reference, rtol=0, atol=0)
    torch.cuda.synchronize()
    # The artifact carries the launch: a reloaded compiled function still reproduces it.
    saved = tmp_path / "q8-gemv.bin"
    compiled.save_compiled_function(str(saved))
    with saved.open("rb") as stream:
        restored = torch.compiler.load_compiled_function(stream)
    assert restored.guard_check(forward)
    forward.source = _source(rows, inner, seed=37)
    reference = forward()
    torch.cuda.synchronize()
    torch.testing.assert_close(restored(forward), reference, rtol=0, atol=0)
    assert generated.shape == reference.shape


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_round2_guards_release_weight_grouped_and_prologue():
    from hyperflare_recipes.components.linear import PreparedProjectionGroup, prepare_projection
    from hyperflare_recipes.components.q8cute_kernel import initialize
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from ignition.preparation.tuning import PreparationSession

    columns, inner = 1024, 2304
    pack_a = _packed_weight(columns, inner, seed=3)
    pack_b = _packed_weight(columns, inner, seed=9)
    source = _source(1, inner)
    output = torch.empty((1, columns), dtype=torch.bfloat16, device=DEVICE)

    # 1. Non-mutating weight=... and release_weight=True clearing values/bases.
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        proj = prepare_projection(source, pack_a, output, session=session, name="rel",
                                  workspace=None, activation_mode="a16")
        assert isinstance(proj, Q8CuteProjection)
        out_a = proj(source).clone()
        out_b = proj(source, weight=pack_b).clone()
        assert not torch.equal(out_a, out_b)
        assert torch.equal(proj(source), out_a)
        proj.functional(session=session, release_weight=True)
    assert proj.weight is None and proj.values is None and proj.bases is None
    with pytest.raises(ValueError, match="weight was released"):
        proj(source)
    assert torch.equal(proj(source, weight=pack_b), out_b)

    # 2. PreparedProjectionGroup with activation_mode="a16" keeps b12x plans intact.
    grouped = GroupedLinearWeights(parts=(pack_a, pack_b), widths=(columns, columns))
    group_out = torch.empty((1, 2 * columns), dtype=torch.bfloat16, device=DEVICE)
    staging = torch.empty((1, columns), dtype=torch.bfloat16, device=DEVICE)
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        group_proj = prepare_projection(source, grouped, group_out, session=session, name="grp",
                                        workspace=None, activation_mode="a16", staging=staging)
        assert isinstance(group_proj, PreparedProjectionGroup)
        assert all(p is not None for p in group_proj.plans)

    # 3. PROLOGUE_CELL2 (16) without PROLOGUE_CELL (8) is rejected.
    mod = initialize(device=DEVICE)
    with pytest.raises(RuntimeError, match="PROLOGUE_CELL2"):
        mod.q8_gemv(source, pack_a.values.view(torch.int8), pack_a.metadata.view(torch.float16),
                    output, 8, 128, True, 16, 0, 0, 0, 1, 0, 0, 0, 0)


@needs_cuda
@needs_sm120
@torch.no_grad()
def test_cpu_unsupported_and_default_arena_selected():
    from hyperflare_recipes.components.linear import prepare_projection
    from hyperflare_recipes.components.q8cute_kernel import supported
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import PreparationSession

    assert not supported("cpu")
    columns, inner = 1024, 2304
    pack = _packed_weight(columns, inner, seed=11)
    source = _source(1, inner)
    output = torch.empty((1, columns), dtype=torch.bfloat16, device=DEVICE)
    with PreparationSession(device=DEVICE, autotune=False, compile_workers=1) as session:
        arena = ScratchArena(DEVICE)
        proj = prepare_projection(source, pack, output, session=session, name="ovl",
                                  workspace=arena, activation_mode="a16")
        assert isinstance(proj, Q8CuteProjection)
