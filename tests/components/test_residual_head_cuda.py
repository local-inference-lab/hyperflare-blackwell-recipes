# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check all residuals, full-vocabulary logits, output guards and replay."""

import json
import os
from pathlib import Path

import pytest
import torch
from ignition.preparation.compilation import compile_forward
from b12x.preparation import PreparationSession

from hyperflare_recipes.components import residual_head as h
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection, nvfp4_draft_head

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_TEST_DS41_CHECKPOINT"),
    reason="requires an assigned SM12x device and DeepSeek V4.1 checkpoint",
)


@pytest.fixture(scope="module", params=[(0, 1), (0, 2), (1, 2)])
@torch.no_grad()
def heads(request):
    from safetensors import safe_open

    if torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("requires an assigned SM120 or SM121 device")
    checkpoint = Path(os.environ["FLARE_TEST_DS41_CHECKPOINT"])
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    rank, world = request.param
    rows = h.VOCAB // world
    with safe_open(checkpoint / index["weight_map"]["head.weight"], framework="pt") as file:
        target = file.get_slice("head.weight")[rank * rows:(rank + 1) * rows].to("cuda:0")
    draft = nvfp4_draft_head(target)
    packed = h.pack_head(target, draft)
    assert isinstance(packed, h.ResidualHead)
    assert packed.draft is draft
    assert (target.nbytes - packed.residual.nbytes) * world == 579174400
    return target, packed


@torch.no_grad()
def test_paired_head_bytes(heads):
    """Read the logical MMA coordinates and reconstruct the whole stored row on CPU."""
    target, packed = heads
    draft = packed.draft
    gain = draft.global_scale.cpu()
    edges = torch.tensor([0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    bias = torch.tensor([252] + [2] * 7)
    for row in (0, 31, 32, 127, 128, packed.out_features - 1):
        codes = draft.values[row].cpu().int()
        codes = torch.stack((codes % 16, codes // 16), dim=1).flatten()
        # scale_mma axes: lane, row in quad, row tile, piece, K tile, batch.
        scale = draft.scale_mma[row % 32, row // 32 % 4, row // 128, :, :, 0]
        scale = scale.view(torch.uint8).T.cpu().flatten().int().repeat_interleave(16)
        m = codes % 8
        edge = ((8 + scale % 8) / 1024 * gain) * edges[m]
        base = edge.bfloat16().view(torch.int16).int() + 128 * (scale // 8 % 16) - bias[m]
        words = target[row].cpu().view(torch.int16)
        delta = words.int() % 32768 - base % 65536
        mask = ((words < 0) != (codes >= 8)) | (delta < 0) | (delta >= 255)
        counts = mask.view(-1, 16).sum(1)
        extra = torch.zeros(h.CAPACITY, dtype=torch.int16)
        extra[:mask.sum()] = words[mask]
        expected = torch.cat((delta.masked_fill(mask, 255).byte(),
                              (counts.cumsum(0) - counts).byte(), extra.view(torch.uint8)))
        assert torch.equal(packed.residual[row].cpu(), expected)


@torch.no_grad()
def test_paired_head_overflow(heads):
    target, packed = heads
    draft = packed.draft
    # Flipping signs on non-exceptions forces exactly 160, then 161 exceptions.
    shifted = target.clone()
    mask = packed.residual[-1, :h.WIDTH] == 255
    cols = (~mask).nonzero().flatten()
    n = h.CAPACITY - int(mask.sum())
    words = shifted.view(torch.int16)
    words[-1, cols[:n]] ^= -32768
    full = h.pack_head(shifted, draft)
    assert isinstance(full, h.ResidualHead)
    assert (full.residual[-1, :h.WIDTH] == 255).sum() == h.CAPACITY
    words[-1, cols[n]] ^= -32768
    assert h.pack_head(shifted, draft) is None
    assert torch.equal(h.persist_head(shifted, draft), shifted)


@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16, 17, 32, 33, 64])
@torch.no_grad()
def test_checkpoint_residual_logits(heads, rows):
    target, packed = heads
    device = target.device
    source = target.new_empty((rows, h.WIDTH))
    generator = torch.Generator(device=device).manual_seed(56281)
    source.normal_(generator=generator, std=0.125)
    storage = torch.full((rows + 2, packed.out_features), -99.0, device=device)
    output = storage[1:-1]
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = []
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            for weight in (target, packed):
                head = PreparedVocabularyProjection(
                    source, weight, output, output, gather=False, runtime=None, session=session,
                    coordinator=None, name="vocabulary_target" if weight is target else "vocabulary_residual",
                ).functional(session=session)

                def forward():
                    output.copy_(head(source))

                call = compile_forward(forward)
                call()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    call()
                graphs.append(graph)
            session.freeze()
            for _ in range(3):
                source.normal_(generator=generator, std=0.125)
                # The stock and packed reductions sum in different orders.
                # Use FP64 for both references; chunk the vocabulary to avoid
                # allocating a second full matrix of double precision weights.
                reference = torch.cat([source.double() @ part.double().T
                                       for part in target.split(8192)], dim=1)
                for graph in graphs:
                    output.fill_(float("nan"))
                    before = torch.cuda.memory_stats()
                    graph.replay()
                    torch.cuda.synchronize()
                    after = torch.cuda.memory_stats()
                    for key in ("allocation.all.allocated", "allocation.all.freed",
                                "segment.all.allocated", "segment.all.freed"):
                        assert before[key] == after[key]
                    relative = (output - reference).norm() / reference.norm()
                    assert relative < 1e-5
                    if graph is graphs[1]:
                        torch.testing.assert_close(output.double(), reference, rtol=0, atol=1e-5)
                        assert relative < 1e-6
                    assert (storage[[0, -1]] == -99).all()
                if rows > 16:
                    split = torch.empty_like(output)
                    for piece, part in zip(source.split(16), split.split(16), strict=True):
                        h.ResidualProjection(piece, packed, part, session=None, name="slice")(piece)
                    assert torch.equal(output, split)

            # Single nonzero features expose exact checkpoint columns. Include
            # the final BF16 pair, a scale boundary and both halves of a tile.
            for start in (0, 15, 127, 511, h.WIDTH - rows):
                source.zero_()
                source[:, start:start + rows].fill_diagonal_(1)
                output.fill_(float("nan"))
                graphs[1].replay()
                torch.testing.assert_close(output, target[:, start:start + rows].T.float(), rtol=0, atol=0)
    finally:
        for graph in graphs:
            graph.reset()
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_residual_logits_strided_passes(heads, dtype):
    target, packed = heads
    gen = torch.Generator(device=target.device).manual_seed(911)
    source = target.new_empty((145, h.WIDTH + 8)).normal_(generator=gen)[:, :h.WIDTH]
    output = torch.empty((len(source), packed.out_features), dtype=dtype, device=target.device)
    project = h.ResidualProjection(source, packed, output, session=None, name="strided")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project(source)
    for _ in range(2):
        source.normal_(generator=gen)
        output.fill_(float("nan"))
        graph.replay()
        for x, y in zip(source.split(16), output.split(16), strict=True):
            expected = torch.empty_like(y)
            h.ResidualProjection(x, packed, expected, session=None, name="slice")(x)
            assert torch.equal(y, expected)


@torch.no_grad()
def test_modified_residual(heads):
    target, packed = heads
    source = target.new_zeros((1, h.WIDTH))
    source[0, 0] = 1
    output = torch.empty((1, packed.out_features), dtype=torch.float32, device=source.device)
    head = h.ResidualProjection(source, packed, output, session=None, name="sensitivity")
    row = int((packed.residual[:, 0] < 253).nonzero()[0, 0])
    value = packed.residual[row, 0].clone()
    try:
        packed.residual[row, 0] += 2
        assert head(source)[0, row] != target[row, 0].float()
    finally:
        packed.residual[row, 0] = value
    assert head(source)[0, row] == target[row, 0].float()


class HeadForward:
    def __init__(self, source, head):
        self.source, self.head = source, head

    def __call__(self):
        return self.head(self.source)


@torch.no_grad()
def test_residual_head_compiles_in_worker(heads, tmp_path):
    """An export compiles its forwards in processes that never packed the head."""
    from ignition.preparation.compile_pool import CompilePool

    target, packed = heads
    source = torch.randn((2, h.WIDTH), device=target.device).bfloat16()
    output = torch.empty((2, packed.out_features), dtype=torch.float32, device=source.device)
    forward = HeadForward(source, h.ResidualProjection(source, packed, output, session=None, name="worker"))
    expected = forward().clone()
    path = tmp_path / "head.bin"
    with CompilePool(target.device, compile_workers=1) as pool:
        pool.submit(forward, path).result()
    with path.open("rb") as file:
        compiled = torch.compiler.load_compiled_function(file)
    output.fill_(float("nan"))
    compiled(forward)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_dynamic_head_ticket_reset_alignment_and_concurrency(heads, dtype):
    """Exercise ticket resets, 16-byte stored alignment, multi-pass tails, and concurrent graphs."""
    target, packed = heads
    device = target.device
    vocab = packed.out_features
    gen = torch.Generator(device=device).manual_seed(4242)

    # 1. Poisoned ticket reset, 6-arg compatibility, and ticket validation / overlap guards.
    source = target.new_empty((4, h.WIDTH)).normal_(generator=gen, std=0.125)
    expected = torch.empty((4, vocab), dtype=dtype, device=device)
    actual = torch.empty((4, vocab), dtype=dtype, device=device)
    args = (packed.residual, packed.draft.values, h._scales(packed.draft), packed.draft.global_scale)
    torch.ops.flare.residual_logits(source, *args, expected)
    ticket = torch.empty((1,), dtype=torch.int32, device=device)
    for poison in (-1, 0x7FFFFFFF, 16159):
        ticket.fill_(poison)
        actual.fill_(float("nan"))
        torch.ops.flare.residual_logits(source, *args, actual, ticket)
        assert torch.equal(actual, expected)
        if vocab == h.VOCAB:
            assert ticket.item() >= vocab // 8
        else:
            assert ticket.item() == poison
    with pytest.raises(RuntimeError, match="ticket"):
        torch.ops.flare.residual_logits(source, *args, actual, torch.zeros((2,), dtype=torch.int32, device=device))
    with pytest.raises(RuntimeError, match="ticket"):
        torch.ops.flare.residual_logits(source, *args, actual, torch.zeros((1,), dtype=torch.int64, device=device))
    if dtype == torch.float32:
        with pytest.raises(RuntimeError):
            torch.ops.flare.residual_logits(source, *args, actual, actual.view(torch.int32).reshape(-1)[:1])

    backing = source.new_empty((4, h.WIDTH + 8))
    padded = backing[:, :h.WIDTH]
    padded.copy_(source)
    for row, col in ((0, 0), (1, 0), (3, h.WIDTH - 2)):
        alias = padded[row, col:col + 2].view(torch.int32)
        with pytest.raises(RuntimeError, match="ticket"):
            torch.ops.flare.residual_logits(padded, *args, actual, alias)
    gap = backing[0, h.WIDTH:h.WIDTH + 2].view(torch.int32)
    torch.ops.flare.residual_logits(padded, *args, actual, gap)
    assert torch.equal(actual, expected)
    assert torch.equal(padded, source)

    # 2. 16-byte-only stored alignment exercises the Aligned32=false ld4_na fallback.
    raw_bytes = packed.residual.numel()
    backing = torch.empty((raw_bytes + 32,), dtype=torch.uint8, device=device)
    base_ptr = backing.data_ptr()
    offset = (16 - (base_ptr % 32)) % 32
    unaligned_stored = backing[offset:offset + raw_bytes].view_as(packed.residual)
    assert unaligned_stored.data_ptr() % 16 == 0 and unaligned_stored.data_ptr() % 32 == 16
    unaligned_stored.copy_(packed.residual)
    actual.fill_(float("nan"))
    torch.ops.flare.residual_logits(source, unaligned_stored, *args[1:], actual, ticket)
    assert torch.equal(actual, expected)

    # 3. Multi-pass tail (80 = 64 + 16, 144 = 64 + 64 + 16) mixing project_wide and dynamic project.
    for total_rows in (80, 144):
        wide_src = target.new_empty((total_rows, h.WIDTH)).normal_(generator=gen, std=0.125)
        wide_out = torch.empty((total_rows, vocab), dtype=dtype, device=device)
        h.ResidualProjection(wide_src, packed, wide_out, session=None, name="multipass")(wide_src)
        for piece, part in zip(wide_src.split(16), wide_out.split(16), strict=True):
            ref = torch.empty_like(part)
            h.ResidualProjection(piece, packed, ref, session=None, name="slice")(piece)
            assert torch.equal(part, ref)

    # 4. Concurrent CUDA graphs + shared functional ResidualProjection across streams under SM load.
    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    bg = torch.cuda.Stream(device=device)
    x1 = target.new_empty((4, h.WIDTH)).normal_(generator=gen, std=0.125)
    x2 = target.new_empty((8, h.WIDTH)).normal_(generator=gen, std=0.125)
    y1_ref = torch.empty((4, vocab), dtype=dtype, device=device)
    y2_ref = torch.empty((8, vocab), dtype=dtype, device=device)
    proj = h.ResidualProjection(x1, packed, y1_ref, session=None, name="shared").functional(session=None)
    y1_ref.copy_(proj(x1))
    y2_ref.copy_(proj(x2))
    torch.cuda.synchronize()

    y1 = torch.empty_like(y1_ref)
    y2 = torch.empty_like(y2_ref)
    with torch.cuda.stream(s1):
        y1.copy_(proj(x1))
    with torch.cuda.stream(s2):
        y2.copy_(proj(x2))
    torch.cuda.synchronize()
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s1):
        y1.copy_(proj(x1))
    with torch.cuda.graph(g2, stream=s2):
        y2.copy_(proj(x2))
    bg_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    bg_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()

    for _ in range(3):
        y1.fill_(float("nan"))
        y2.fill_(float("nan"))
        torch.cuda.synchronize()
        with torch.cuda.stream(bg):
            _ = bg_a @ bg_b
        with torch.cuda.stream(s1):
            g1.replay()
        with torch.cuda.stream(s2):
            g2.replay()
        torch.cuda.synchronize()
        assert torch.equal(y1, y1_ref)
        assert torch.equal(y2, y2_ref)
