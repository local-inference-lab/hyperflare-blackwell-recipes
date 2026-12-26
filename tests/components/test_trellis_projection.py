# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare small routed batches with a dense reference independent of the GPU layouts."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.components.trellis_projection_reference import (
    E, H, I, K, WORDS, book, decode, fixture, reference,
)


@pytest.fixture(scope="module")
def data():
    return fixture()


@pytest.mark.parametrize("rate", range(4))
def test_tile_windows(rate):
    """The preceding state wraps from the last word; p25 pairs consume only five bits."""
    words = np.random.default_rng(81).integers(0, 1 << 32, (1, WORDS[rate]), dtype=np.uint32)
    stream = int.from_bytes(words.astype(">u4").tobytes(), "big")
    bits = words.size * 32
    ring = stream | (stream << bits)
    table = book(rate == 3)
    expected = np.empty((16, 16), np.float32)
    for row, column in np.ndindex(expected.shape):
        i = 32 * (row % 8) + 8 * (column % 8 // 2) + 4 * (row // 8) + 2 * (column // 8) + column % 2
        end = (i // 2 + 1) * 5 if rate == 1 else (i + 1) * (2, 0, 3, 4)[rate]
        state = (ring >> (bits - end)) & 65535
        if rate == 1 and i % 2:
            state = (state * 1664525 + 1013904223) % 65536
        expected[row, column] = table[state]
    np.testing.assert_array_equal(decode(words, rate)[0], expected)
    words[0, -1] ^= 0x1FFF
    assert not np.array_equal(decode(words, rate)[0], expected)


def unpack(storage, section, sections, rows, columns):
    """Expand one scale section directly from the serialized columns and per-page lists."""
    payload = storage.view(np.uint8)
    values = int.from_bytes(payload[:8], "little")
    base = 1024
    code = base + sections * rows
    pages = code + sections * rows * columns // 8
    offsets = pages + sections * 23 * 4
    positions = offsets + sections * 743 * 2
    exponents = np.empty((rows, columns), np.uint8)
    for group in range(720):
        row, col = divmod(group, columns // 4)
        row, col = row * 128, col * 4
        lo = base + section * rows + row
        start = code + (section * 720 + group) * 64
        bits = np.unpackbits(payload[start:start + 64], bitorder="little").reshape(128, 4)
        exponents[row:row + 128, col:col + 4] = payload[lo:lo + 128, None] + bits
        page, local = divmod(group, 32)
        origin = int(storage[pages // 4 + section * 23 + page])
        j = offsets // 2 + section * 743 + page * 33 + local
        start, end = payload.view("<u2")[j:j + 2]
        for item in range(origin + int(start), origin + int(end)):
            r, c = divmod(int(payload.view("<u2")[positions // 2 + item]), 4)
            exponents[row + r, col + c] = payload[values + item]
    return np.exp2(exponents.astype(np.float32) - 127)


def test_scale_pages(data):
    for count, storage, plain in ((2 * E, data.up, data.gu), (E, data.down, data.d)):
        for section in (0, 1, count - 1):
            oracle = plain[section % len(plain)]
            restored = unpack(storage, section, count, *oracle.shape)
            np.testing.assert_array_equal(restored, oracle)
    corrupt = data.down.copy()
    values = int.from_bytes(corrupt.view(np.uint8)[:8], "little")
    corrupt.view(np.uint8)[values + 70] ^= 1
    assert not np.array_equal(unpack(corrupt, 0, E, H, I // 32), data.d[0])


def routes(n):
    ids = np.arange(n * K, dtype=np.int32).reshape(n, K)
    if n != 16:
        ids[:] = [383, 1, 2, 0, 383, -1]
        if n > 1:
            ids[-1] = -1
        ids[0, 2] = E
    return ids


def check_rows(actual, expected):
    assert np.isfinite(actual).all()
    norms = np.linalg.norm(expected, axis=1)
    np.testing.assert_array_equal(actual[norms == 0], 0)
    error = np.linalg.norm(actual - expected, axis=1)
    assert np.all(error <= 0.005 * norms), (error, norms)


def remap(data, order):
    """Each projection uses the same number of words at a given rate. Keep its own scales."""
    offsets = np.column_stack((data.w13.reshape(E, 2), data.w2))
    bound = SimpleNamespace(**vars(data))
    bound.w13 = offsets[:, order[:2]].copy().ravel()
    bound.w2 = offsets[:, order[2]].copy()
    bound.decoded = {(rate, p): data.decoded[rate, order[p]] for rate, p in data.decoded}
    return bound


@pytest.mark.parametrize("rows", [8, 9, 12, 16])
def test_route_controls(data, rows):
    ids = routes(rows)
    weights = data.weights[:rows]
    expected = reference(data, ids, weights)
    valid = ((ids >= 0) & (ids < E)).any(axis=1)
    assert np.all(np.linalg.norm(expected[valid], axis=1) > 0)
    np.testing.assert_array_equal(expected[~valid], 0)
    resident = np.where(ids < 3, ids, -1)
    other = np.where(ids >= 3, ids, -1)
    check_rows(reference(data, resident, weights) + reference(data, other, weights), expected)
    dropped = ids.copy()
    dropped[:, 4] = -1
    for bad in (reference(data, dropped, weights),
                reference(remap(data, (1, 0, 2)), ids, weights),
                reference(remap(data, (0, 1, 0)), ids, weights)):
        with pytest.raises(AssertionError):
            check_rows(bad, expected)


def sidecar(data, torch):
    def gpu(x):
        return torch.from_numpy(x).cuda()

    pool = gpu(data.pool)
    return SimpleNamespace(
        world_size=1, full_coupled=True, deterministic_output=True, external_stream_pool=True,
        per_expert_rates=True, csf_inline_scales=True, alphabet="hybrid",
        rate_set=("k2", "p25", "k3", "k4"), swiglu_limit=10, scale_component=True,
        hidden=H, intermediate=I, experts=E, topk=K,
        w13_stream=pool, w2_stream=pool, w13_expert_base_upload=gpu(data.w13),
        w2_expert_base=gpu(data.w2), expert_rate=gpu(data.rates),
        w13_sfb=gpu(data.up), w2_sfb=gpu(data.down), scale_component_packed=gpu(data.rotations),
    )


def test_projection_cuda(data, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts, _project

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p8 = sidecar(data, torch)
        for n in (1, 4, 8, 9, 16, 8):
            op = PreparedTrellisExperts(p8, n, str(tmp_path))
            x = torch.from_numpy(data.source[:n]).to("cuda", torch.bfloat16)
            ids = torch.from_numpy(routes(n)).cuda()
            weights = torch.from_numpy(data.weights[:n]).cuda()
            weights[0, 1] = 0
            oracle = reference(data, ids.cpu().numpy(), weights.cpu().numpy())
            direct = op(x, ids, weights)
            check_rows(direct.float().cpu().numpy(), oracle)
            resident = ids.masked_fill(ids % 3 == 0, -1)
            rest = ids.masked_fill(ids % 3 != 0, -1)

            def separate(project):
                saved = project(x, resident, weights, save=True)
                return project(x, rest, weights, resident_ids=resident, saved=saved)

            assert torch.equal(separate(op), direct)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = separate(op)
            resident.fill_(-1)
            rest.fill_(-1)
            result.fill_(float("nan"))
            graph.replay()
            assert torch.count_nonzero(result).item() == 0
            for early, late in ((resident, rest), (rest, resident)):
                early.copy_(ids)
                late.fill_(-1)
                graph.replay()
                assert torch.equal(result, direct)

        scratch = torch.full((op.nbytes + 32,), 255, device="cuda", dtype=torch.uint8)
        out = torch.full_like(direct, float("nan"))
        args = (x, ids, weights, p8.w13_stream, p8.w13_expert_base_upload, p8.w2_expert_base,
                p8.expert_rate, p8.w13_sfb, p8.w2_sfb, p8.scale_component_packed, None, None)
        _project(*args, scratch[16:-16], out, False, str(tmp_path))
        assert torch.equal(out, direct)
        assert (scratch[:16] == 255).all() and (scratch[-16:] == 255).all()
        for bad in (scratch[1:-31], scratch[:op.nbytes - 1]):
            with pytest.raises(RuntimeError, match="workspace"):
                _project(*args, bad, out, False, str(tmp_path))
        with pytest.raises(RuntimeError, match="ids"):
            op(x, ids.t().contiguous().t(), weights)
        # Replay the same graph and routes after rebinding each offset table in place.
        for order in ((1, 0, 2), (0, 1, 0), (0, 1, 2)):
            bound = remap(data, order)
            p8.w13_expert_base_upload.copy_(torch.from_numpy(bound.w13))
            p8.w2_expert_base.copy_(torch.from_numpy(bound.w2))
            eager = op(x, ids, weights)
            # Both passes read the live offsets. Keep the captured input addresses fixed.
            for early in (ids < 0, ids % 3 != 0, ids >= 0):
                resident.copy_(ids.masked_fill(~early, -1))
                rest.copy_(ids.masked_fill(early, -1))
                result.fill_(float("nan"))
                graph.replay()
                assert torch.equal(result, eager)
            if order == (0, 1, 2):
                assert torch.equal(result, direct)
            else:
                actual = result.float().cpu().numpy()
                check_rows(actual, reference(bound, ids.cpu().numpy(), weights.cpu().numpy()))
                with pytest.raises(AssertionError):
                    check_rows(actual, oracle)

        # Capture with only the first half visible. Startup can map more pages
        # at the same address and bind both projections beyond the captured view.
        small = p8.w13_stream
        storage = torch.cat((small, small))
        p8.w13_stream = p8.w2_stream = storage[:small.numel()]
        live = torch.tensor([small.nbytes], device=small.device, dtype=torch.int64)
        with pytest.raises(RuntimeError, match="pool byte extent"):
            PreparedTrellisExperts(p8, n, str(tmp_path), pool_bytes=live.repeat(2))(x, ids, weights)
        grow = PreparedTrellisExperts(p8, n, str(tmp_path), pool_bytes=live)
        resident.copy_(ids.masked_fill(ids % 3 == 0, -1))
        rest.copy_(ids.masked_fill(ids % 3 != 0, -1))
        assert torch.equal(separate(grow), direct)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = separate(grow)
        graph.replay()
        assert torch.equal(result, direct)
        live.fill_(storage.nbytes)
        p8.w13_expert_base_upload.add_(small.numel())
        p8.w2_expert_base.add_(small.numel())
        p8.w13_stream.zero_()
        result.fill_(float("nan"))
        graph.replay()
        assert torch.equal(result, direct)


@pytest.fixture(scope="module")
def projection_cache(tmp_path_factory):
    return str(tmp_path_factory.mktemp("trellis"))


def staged(p8, cache, x, ids, weights, pool_bytes=None):
    import torch

    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts

    parts = []
    for source, routes_in, scores in zip(x.split(16), ids.split(16), weights.split(16), strict=True):
        op = PreparedTrellisExperts(p8, len(source), cache, pool_bytes=pool_bytes)
        parts.append(op(source, routes_in, scores))
    return torch.cat(parts)


def test_single_pass_cuda(data, projection_cache):
    """Compare both projections and the ordered reduction with a separate, staged execution."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts, _project

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p8 = sidecar(data, torch)
        storage = torch.cat((p8.w13_stream, p8.w13_stream))
        p8.w13_stream = p8.w2_stream = storage[:p8.w13_stream.numel()]
        w13 = p8.w13_expert_base_upload.view(E, 2).clone()
        w2 = p8.w2_expert_base.clone()
        table = torch.zeros((E, 8), device="cuda", dtype=torch.int64)
        table[:, 0] = 1
        snapshots = w13, w2, table
        live = torch.tensor([p8.w13_stream.nbytes], device="cuda", dtype=torch.int64)
        for n in range(1, 65):
            op = PreparedTrellisExperts(p8, n, projection_cache, pool_bytes=live)
            x = torch.from_numpy(data.source[:n]).to("cuda", torch.bfloat16)
            ids = torch.from_numpy(routes(n)).cuda()
            weights = torch.from_numpy(data.weights[:n]).cuda()
            weights[0, 1] = 0
            ref = staged(p8, projection_cache, x, ids, weights, live)
            assert torch.equal(op(x, ids, weights, arrivals=snapshots), ref)
            if n in (9, 12, 16, 17, 33, 64):
                check_rows(ref.float().cpu().numpy(), reference(data, routes(n), weights.cpu().numpy()))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = op(x, ids, weights, arrivals=snapshots)

            # Replay without reallocating any captured buffers. Include more
            # than four occurrences per expert, empty tokens and up to 384 unique IDs.
            original = ids.clone()
            for routes_in in (torch.full_like(ids, -1), torch.full_like(ids, 383),
                              torch.arange(n * K, device="cuda", dtype=ids.dtype).view_as(ids), original):
                ids.copy_(routes_in)
                out.fill_(float("nan"))
                graph.replay()
                assert torch.equal(out, staged(p8, projection_cache, x, ids, weights, live))
            assert torch.equal(out, ref)

        with pytest.raises(ValueError, match="1 to 64"):
            PreparedTrellisExperts(p8, 65, projection_cache)
        with pytest.raises(ValueError, match="require arrivals"):
            op(x, ids, weights)
        with pytest.raises(RuntimeError, match="arrivals"):
            op(x, ids, weights, arrivals=(w13, w2, table[:-1]))
        with pytest.raises(RuntimeError, match="one complete pass"):
            op(x, ids, weights, arrivals=snapshots, save=True)
        workspace = torch.full((op.single_nbytes + 32,), 255, device="cuda", dtype=torch.uint8)
        args = (x, ids, weights, p8.w13_stream, w13.flatten(), w2, p8.expert_rate, p8.w13_sfb,
                p8.w2_sfb, p8.scale_component_packed, None, None)
        eager = torch.empty_like(out)
        with pytest.raises(RuntimeError, match="workspace"):
            _project(*args, workspace[:op.single_nbytes - 1], eager, False, projection_cache, None, live, table)
        _project(*args, workspace[16:-16], eager, False, projection_cache, None, live, table)
        assert torch.equal(eager, ref)
        assert (workspace[:16] == 255).all() and (workspace[-16:] == 255).all()

        # The directory wait may rebind the ordinary tables after the
        # snapshot. Neither table is an input to the captured pass.
        for snapshot, ordinary in ((w13, p8.w13_expert_base_upload.view(E, 2)),
                                   (w2, p8.w2_expert_base)):
            saved = ordinary.clone()
            changed = saved.flip(1) if snapshot is w13 else w13[:, 0]
            ordinary.copy_(changed)
            altered = staged(p8, projection_cache, x, ids, weights, live)
            assert not torch.equal(altered, ref)
            graph.replay()
            assert torch.equal(out, ref)
            snapshot.copy_(changed)
            ordinary.copy_(saved)
            graph.replay()
            assert torch.equal(out, altered)
            snapshot.copy_(saved)

        # Replay with the same pointers after startup expands the mapped pool.
        live.fill_(storage.nbytes)
        w13.add_(p8.w13_stream.numel())
        w2.add_(p8.w13_stream.numel())
        p8.w13_stream.zero_()
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, ref)


@pytest.mark.parametrize("n", [8, 9, 12, 16, 17, 32, 33, 48, 64])
def test_single_pass_completion_cuda(data, projection_cache, n):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p8 = sidecar(data, torch)
        op = PreparedTrellisExperts(p8, n, projection_cache)
        x = torch.from_numpy(data.source[:n]).to("cuda", torch.bfloat16)
        weights = torch.from_numpy(data.weights[:n]).cuda()
        weights[0, 1] = 0
        ids = torch.from_numpy(routes(n)).cuda()
        if n > 8:
            # The last route is the only consumer of the fourth bank.
            indices = torch.arange(n * K, device="cuda", dtype=ids.dtype)
            ids.copy_(((indices + indices // 3) % E).view_as(ids))
            ids[-1, -1] = 383
        ref = staged(p8, projection_cache, x, ids, weights)
        table = torch.zeros((E, 8), device="cuda", dtype=torch.int64)
        table[:, 0] = 1
        snapshots = p8.w13_expert_base_upload.view(E, 2).clone(), p8.w2_expert_base.clone(), table
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = op(x, ids, weights, arrivals=snapshots)

        # Each rate shares one fixture bank. Publish the gate/up/down
        # bytes before the corresponding cookie, in reverse rate order.
        publisher = torch.cuda.Stream()
        payload = torch.from_numpy(data.pool).pin_memory()
        worker = torch.ones(1, device="cuda", dtype=torch.int32)
        completed = torch.empty(4, device="cuda", dtype=torch.int64)
        cookie = torch.tensor([61], dtype=torch.int64, pin_memory=True)
        limits = [int(data.w13[2 * r]) for r in range(4)] + [payload.numel()]
        for delayed in ((3,), (0, 3), (0, 1, 2, 3)):
            completed.fill_(60)
            table[:, 0] = 1
            for rate in delayed:
                p8.w13_stream[limits[rate]:limits[rate + 1]].zero_()
            poisoned = staged(p8, projection_cache, x, ids, weights)
            assert not torch.equal(poisoned, ref)
            for rate in delayed:
                table[rate::4] = torch.tensor(
                    [2, completed.data_ptr(), 61, rate, 1, 0, 4, worker.data_ptr()],
                    dtype=torch.int64, device="cuda",
                )
            if delayed == (3,):
                # Only expert 383 uses the poisoned bank in this route set.
                # Bypass its cookie check without publishing either bytes or
                # completion. Replay must reproduce the poisoned projection.
                table[383, 0] = 1
                out.fill_(float("nan"))
                graph.replay()
                assert completed[3].item() == 60
                assert not torch.equal(out, ref)
                assert torch.equal(out, poisoned)
                if n > 8:
                    assert torch.equal(out[:-1], ref[:-1]) and not torch.equal(out[-1], ref[-1])
                table[383, 0] = 2
            out.fill_(float("nan"))
            stream.synchronize()
            with torch.cuda.stream(publisher):
                torch.cuda._sleep(20_000_000)
                for rate in reversed(delayed):
                    lo, hi = limits[rate:rate + 2]
                    p8.w13_stream[lo:hi].copy_(payload[lo:hi], non_blocking=True)
                    completed[rate:rate + 1].copy_(cookie, non_blocking=True)
            assert not publisher.query()
            graph.replay()
            stream.synchronize()
            assert torch.equal(out, ref)
            publisher.synchronize()
            assert all(completed[r].item() == 61 for r in delayed)


@pytest.fixture(scope="module", params=(1, 2))
def projection_width(request, data):
    """Build synthetic sidecars at the complete and rank-local intermediate widths."""
    world_size = request.param
    return world_size, data if world_size == 1 else fixture(intermediate=I // world_size)


def test_projection_half_offsets_cuda(projection_width, projection_cache):
    """Exercise every half-element alignment of both the rotations and output."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts, _project

    world_size, sample = projection_width
    p8 = sidecar(sample, torch)
    p8.world_size = world_size
    p8.intermediate = I // world_size
    table = torch.zeros((E, 8), device="cuda", dtype=torch.int64)
    table[:, 0] = 1
    rotations = p8.scale_component_packed
    storage = rotations.new_empty(rotations.numel() + 4)
    for n in range(1, 17):
        rot_shift, out_shift = divmod(n - 1, 4)
        op = PreparedTrellisExperts(p8, n, projection_cache)
        x = torch.from_numpy(sample.source[:n]).to("cuda", torch.bfloat16)
        ids = torch.tensor([383, 1, 2, 0, 383, -1], device="cuda", dtype=torch.int32).repeat(n, 1)
        weights = torch.from_numpy(sample.weights[:n]).cuda()
        reference_out = op(x, ids, weights)
        assert reference_out.count_nonzero().item()
        shifted = storage[rot_shift:rot_shift + rotations.numel()]
        shifted.copy_(rotations)
        for arrivals, size in ((None, op.nbytes), (table, op.single_nbytes)):
            scratch = torch.full((size + 32,), 255, dtype=torch.uint8, device="cuda")
            guard = x.new_full((n * H + 16,), -123)
            first = 4 + out_shift
            out = guard[first:first + n * H].view_as(x)
            assert shifted.data_ptr() % 8 == 2 * rot_shift
            assert out.data_ptr() % 8 == 2 * out_shift
            _project(x, ids, weights, p8.w13_stream, p8.w13_expert_base_upload, p8.w2_expert_base,
                     p8.expert_rate, p8.w13_sfb, p8.w2_sfb, shifted, None, None, scratch[16:-16],
                     out, False, projection_cache, None, None, arrivals, None, world_size)
            assert torch.equal(out.view(torch.int16), reference_out.view(torch.int16))
            assert (guard[:first] == -123).all() and (guard[first + n * H:] == -123).all()
            assert (scratch[:16] == 255).all() and (scratch[-16:] == 255).all()


def test_single_pass_split_wrap_cuda(projection_width, projection_cache):
    """Delay just the down weights. The second ticket wraps to the start of its partition."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts

    world_size, sample = projection_width
    stream = torch.cuda.Stream()
    publisher = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p8 = sidecar(sample, torch)
        p8.world_size = world_size
        p8.intermediate = I // world_size
        start = int(sample.w2[3])
        payload = torch.from_numpy(sample.pool[start:]).pin_memory()
        cookie = torch.tensor([61], dtype=torch.int64, pin_memory=True)
        completed = torch.full((4,), 61, dtype=torch.int64, device="cuda")
        worker = torch.ones(1, dtype=torch.int32, device="cuda")
        table = torch.zeros((E, 8), device="cuda", dtype=torch.int64)
        table[:, 0] = 1
        table[3::4] = torch.tensor([4, completed.data_ptr(), 61, 2, 2, 1, 3, worker.data_ptr()],
                                   dtype=torch.int64, device="cuda")
        snapshots = p8.w13_expert_base_upload.view(E, 2), p8.w2_expert_base, table
        for n in (1, 2, 4, 5, 8, 12, 16):
            op = PreparedTrellisExperts(p8, n, projection_cache)
            x = torch.from_numpy(sample.source[:n]).to("cuda", torch.bfloat16)
            ids = torch.tensor([3, 383, 3, 1, -1, 2], dtype=torch.int32, device="cuda").repeat(n, 1)
            weights = torch.from_numpy(sample.weights[:n]).cuda()
            expected = op(x, ids, weights)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = op(x, ids, weights, arrivals=snapshots)
            completed[1] = 60
            p8.w13_stream[start:].zero_()
            assert not torch.equal(op(x, ids, weights), expected)
            stream.synchronize()
            with torch.cuda.stream(publisher):
                torch.cuda._sleep(20_000_000)
                p8.w13_stream[start:].copy_(payload, non_blocking=True)
                completed[1:2].copy_(cookie, non_blocking=True)
            assert not publisher.query()
            graph.replay()
            stream.synchronize()
            publisher.synchronize()
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_single_pass_scratch_reuse_cuda(projection_width, projection_cache):
    """Replay full and partial expert tiles at every supported cache-line offset."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    from hyperflare_recipes.components.tiered_moe.trellis import PreparedTrellisExperts, _project

    world_size, sample = projection_width
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p8 = sidecar(sample, torch)
        p8.world_size = world_size
        p8.intermediate = I // world_size
        table = torch.zeros((E, 8), device="cuda", dtype=torch.int64)
        table[:, 0] = 1
        for n in (9, 12, 13, 16, 17, 64):
            op = PreparedTrellisExperts(p8, n, projection_cache)
            x = torch.from_numpy(sample.source[:n]).to("cuda", torch.bfloat16)
            weights = torch.from_numpy(sample.weights[:n]).cuda()
            ids = torch.tensor([0, 1, 2, 3, -1, 383], device="cuda", dtype=torch.int32).repeat(n, 1)
            original = ids.clone()
            out = torch.empty_like(x)
            size = op.single_nbytes
            guard = torch.empty(size + 384, device="cuda", dtype=torch.uint8)
            # The staged path consumes at most four occurrences per weight tile.
            cases = [(routes_in, staged(p8, projection_cache, x, routes_in, weights))
                     for routes_in in (original, torch.full_like(ids, 383), torch.full_like(ids, -1))]
            assert cases[0][1].count_nonzero().item()
            for shift in (range(0, 128, 16) if n == 16 else (0,)):
                start = 128 + (shift - guard.data_ptr()) % 128
                scratch = guard[start:start + size]
                assert scratch.data_ptr() % 128 == shift
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    _project(x, ids, weights, p8.w13_stream, p8.w13_expert_base_upload, p8.w2_expert_base,
                             p8.expert_rate, p8.w13_sfb, p8.w2_sfb, p8.scale_component_packed, None, None,
                             scratch, out, False, projection_cache, None, None, table, None, world_size)
                guard.fill_(255)
                for routes_in, expected in (*cases, cases[0]):
                    ids.copy_(routes_in)
                    out.fill_(float("nan"))
                    graph.replay()
                    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
                    assert (guard[:start] == 255).all() and (guard[start + size:] == 255).all()
