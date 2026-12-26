# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent hybrid TrellisMX decoder and FP64 matrix products for synthetic sidecars."""

from functools import cache
from types import SimpleNamespace

import numpy as np

H, I, E, K = 5120, 2304, 384, 6
WORDS = (16, 20, 24, 32)


def e4m3(x):
    step = np.exp2(np.maximum(np.frexp(x)[1] - 4, -9).astype(np.float32))
    return np.clip(np.rint(x / step) * step, -448, 448)


def split(x):
    """Round each K32 vector twice with a fresh exponent for the residual."""
    groups = x.reshape(-1, 32)
    total = np.zeros_like(groups)
    for _ in range(2):
        rest = groups - total
        peak = np.abs(rest).max(axis=1, keepdims=True)
        scale = np.exp2(np.ceil(np.log2(np.where(peak > 0, peak / 448, 1))))
        total += e4m3(rest / scale) * scale
    return total.reshape(x.shape)


@cache
def book(high):
    states = np.arange(65536, dtype=np.uint32)
    bits = (states * 0xCBAC1FED & 0x8FFF8FFF) ^ 0x3B603B60
    pairs = bits.view("<f2").reshape(-1, 2)
    x = pairs.sum(axis=1, dtype=np.float16).astype(np.float32)
    if high:
        return e4m3(2 * x)
    # Ties go to the even code. The low-rate compander rounds just below 1.4.
    levels = np.array([0, 1, 2, 4, .5, 1.5, 3, 6], dtype=np.float32)
    nearest = np.abs(np.abs(x[:, None]) * np.nextafter(np.float32(1.4), np.float32(0)) - levels).argmin(1)
    return np.copysign(levels[nearest], x)


def decode(tiles, rate):
    """Visit the bitstream MSB first, wrapping inside each 16 by 16 tile."""
    bits = np.unpackbits(tiles.astype(">u4").view(np.uint8), axis=-1)
    i = np.arange(256)
    ends = (i // 2 + 1) * 5 if rate == 1 else (i + 1) * (2, 0, 3, 4)[rate]
    windows = bits[:, ends[:, None] - np.arange(16, 0, -1)]
    states = windows.astype(np.uint32) @ (1 << np.arange(15, -1, -1, dtype=np.uint32))
    if rate == 1:
        states[:, 1::2] = (states[:, 1::2] * 1664525 + 1013904223) & 65535
    out = np.empty((len(tiles), 16, 16), dtype=np.float32)
    row = i // 32 + (i // 4 % 2) * 8
    col = i % 2 + 2 * (i // 8 % 4) + 8 * (i // 2 % 2)
    out[:, row, col] = book(rate == 3)[states]
    return out


def hadamard(x, width):
    data = x.copy()
    step = 1
    while step < width:
        a, b = data.reshape(-1, 2, step).transpose(1, 0, 2)
        a[:], b[:] = a + b, a - b
        step *= 2
    return data / np.float32(np.sqrt(width))


def scales(rng, rows, columns, sections):
    """Keep the uncompressed scales as the oracle. Repeat one set per rate across experts."""
    groups = (rows // 128) * (columns // 4)
    pages = (groups + 31) // 32
    n = 8 if sections == E * 2 else 4
    base = rng.integers(118, 121, (n, rows), dtype=np.uint8)
    bits = rng.integers(0, 2, (n, rows, columns), dtype=np.uint8)
    plain = base[:, :, None] + bits
    nibbles = np.packbits(bits.reshape(n, rows // 128, 128, -1, 4).transpose(0, 1, 3, 2, 4)
                         .reshape(n, groups, -1), axis=2, bitorder="little")
    # Consecutive groups 30, 31 and 32 form one down task crossing a page.
    which = np.repeat([0, 30, 31, 32, groups - 1], [1, 3, 73, 9, 2])
    positions = np.concatenate([rng.choice(512, count, replace=False)
                                for count in (1, 3, 73, 9, 2)]).astype("<u2")
    values = rng.integers(122, 125, (n, len(which)), dtype=np.uint8)
    r = (which // (columns // 4)) * 128 + positions // 4
    c = (which % (columns // 4)) * 4 + positions % 4
    plain[:, r, c] = values

    prefix = np.searchsorted(which, np.arange(groups + 1))
    starts = prefix[:-1:32]
    offsets = np.concatenate([prefix[j:j + 33] - prefix[j] for j in range(0, groups, 32)])
    assert len(offsets) == groups + pages
    page_array = (starts + len(which) * np.arange(sections)[:, None]).astype("<u4")
    blob = bytearray(1024)
    for part in (base, nibbles, page_array, offsets.astype("<u2")):
        blob.extend(part.tobytes() * (sections // (part.shape[0] if part.ndim > 1 else 1)))
        blob.extend(bytes(-len(blob) % 16))
    blob.extend(positions.tobytes() * sections)
    blob[:8] = len(blob).to_bytes(8, "little")
    blob.extend(values.tobytes() * (sections // n))
    blob.extend(bytes(-len(blob) % 16))
    return np.frombuffer(blob, dtype="<i4"), np.exp2(plain.astype(np.float32) - 127)


def fixture(*, intermediate=I):
    rng = np.random.default_rng(817)
    rates = np.arange(E, dtype=np.int32) % 4
    w13 = np.empty((4, 2), dtype=np.int64)
    w2 = np.empty(4, dtype=np.int64)
    # Each matrix picks from a dictionary of independently decoded tiles.
    chunks = []
    decoded = {}
    words = 0
    for rate, length in enumerate(WORDS):
        for proj in range(3):
            tiles = rng.integers(0, 1 << 32, (128, length), dtype=np.uint32)
            indices = rng.integers(0, len(tiles), H * intermediate // 256)
            decoded[rate, proj] = (decode(tiles, rate), indices)
            if proj == 2:
                w2[rate] = words
            else:
                w13[rate, proj] = words
            chunks.append(tiles[indices].ravel())
            words += chunks[-1].size
    pool = np.concatenate(chunks).view(np.int32)
    del chunks

    up, gu = scales(rng, intermediate, H // 32, 2 * E)
    down, d = scales(rng, H, intermediate // 32, E)
    rotations = rng.choice(np.array([-1, 1], dtype=np.float16), 2 * H + (E + 1) * 3 * intermediate)
    source = rng.integers(-64, 65, (64, H)).astype(np.float32) / 64
    weights = rng.integers(1, 65, (64, K)).astype(np.float32) / 256
    return SimpleNamespace(
        pool=pool, w13=w13[rates].ravel(), w2=w2[rates], rates=rates, up=up, down=down,
        rotations=rotations, decoded=decoded, gu=gu, d=d, source=source, weights=weights,
    )


def multiply(data, rate, projection, x):
    """Accumulate decoded 16 by 16 blocks with their original, unpacked scales."""
    tiles, indices = data.decoded[rate, projection]
    scales = data.d[rate] if projection == 2 else data.gu[2 * rate + 1 - projection]
    rows = len(scales)
    matrix = indices.reshape(-1, rows // 16)
    result = np.zeros((len(x), rows), np.float64)
    for start in range(0, len(matrix), 16):
        block = tiles[matrix[start:start + 16]].transpose(1, 2, 0, 3).reshape(rows, -1)
        lo = start * 16
        hi = lo + block.shape[1]
        block *= scales[:, lo // 32:hi // 32].repeat(32, axis=1)
        result += np.einsum("ik,jk->ij", x[:, lo:hi], block, dtype=np.float64)
    return result.astype(np.float16).astype(np.float32)


def interleave(a, b):
    return np.stack([t.reshape(-1, 32) for t in (a, b)], axis=1).reshape(len(a), -1)


def reference(data, ids, weights):
    """Project all valid routes, then add the contributions in original top-k order."""
    n = len(ids)
    rot = data.rotations.astype(np.float32)
    suh, local, svh, pre, mid = np.split(rot, [H, H + 3 * I * E, -3 * I, -I])
    x = split(hadamard(hadamard(data.source[:n], 512) * suh, 128))
    routes = np.zeros((n, K, H), np.float32)
    for rate in range(4):
        # Each expert has its own rotation even when it shares the weight bank.
        row, slot = np.where((ids >= 0) & (ids < E) & (ids % 4 == rate))
        if not len(row):
            continue
        gs, us, ds = local.reshape(E, 3, I)[ids[row, slot]].transpose(1, 0, 2)
        gate = multiply(data, rate, 0, x[row])
        up = multiply(data, rate, 1, x[row])
        v = hadamard(interleave(gate, up), 128) * interleave(gs, us)
        v = hadamard(v, 128) * pre
        g, u = np.minimum(v[:, ::2], 10), np.clip(v[:, 1::2], -10, 10)
        hidden = g / (1 + np.exp(-g)) * u * mid
        y = split(hadamard(hadamard(hidden, 128) * ds, 128))
        routes[row, slot] = hadamard(multiply(data, rate, 2, y), 128) * svh
    total = np.zeros((n, H), np.float32)
    for slot in range(K):
        total += weights[:, slot, None] * routes[:, slot]
    return hadamard(total, 512)
