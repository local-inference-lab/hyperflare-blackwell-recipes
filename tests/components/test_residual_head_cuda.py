# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise packed vocabulary projection and BF16 checkpoint replay."""

import json
import os
from pathlib import Path

import pytest
import torch
from b12x.preparation import PreparationSession
from ignition.preparation.compilation import compile_forward
from safetensors import safe_open

from hyperflare_recipes.components import residual_head as h
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection, nvfp4_draft_head

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


@pytest.fixture(scope="module", autouse=True)
def device():
    if torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    return torch.device("cuda:0")


def _sample_rows(device):
    rng = torch.Generator(device=device).manual_seed(5120)
    codes = torch.randint(256, (128, h.WIDTH // 2), generator=rng, device=device, dtype=torch.uint8)
    scales = torch.randint(1, 127, (128, h.WIDTH // 16), generator=rng, device=device, dtype=torch.uint8)
    bases = h._predictors(torch.tensor([2.0**-14], device=device))
    ids = torch.stack((codes & 15, codes >> 4), -1).flatten(1).int()
    delta = torch.randint(h.ESCAPE, ids.shape, generator=rng, device=device)
    words = bases[scales.int().repeat_interleave(16, 1), ids & 7] + delta
    words = (words | ((ids & 8) << 12)).short()
    # Fill all 240 exception slots, including consecutive escapes at both ends of K.
    groups = torch.linspace(0, h.WIDTH // h.GROUP - 1, 15, device=device).long()
    starts = groups * h.GROUP + (torch.arange(15, device=device) % 3) * 8
    columns = (starts[:, None] + torch.arange(16, device=device)).flatten()
    words[:, columns] ^= -32768
    weight = words.view(torch.bfloat16)
    packed, overflow = h._encode_rows(weight, codes, scales, bases)
    assert not overflow.any() and (packed[:, h.WIDTH - 1] == 255).all()
    # Encode the same weights with progressively fewer exceptions. The
    # forced sign changes cover whole code bytes, two nibbles per byte.
    alternate = codes.clone()
    pairs = columns[::2] // 2
    direct = torch.arange(len(pairs), device=device) < torch.arange(len(weight), device=device)[:, None]
    alternate[:, pairs] ^= direct.byte() * 0x88
    sparse, overflow = h._encode_rows(weight, alternate, scales, bases)
    assert not overflow.any() and (sparse[-1, :h.WIDTH] < h.ESCAPE).all()
    table = bases.view(torch.uint8).view(128, 8, 2).transpose(1, 2).contiguous().view(128, 16)
    indices = torch.randint(len(weight), (h.VOCAB,), generator=rng, device=device)
    indices[:128] = torch.arange(128, device=device)
    indices[-128:] = indices[:128] + 128
    return (weight.repeat(2, 1), indices, torch.cat((packed, sparse)),
            torch.cat((codes, alternate)), scales.repeat(2, 1), table)


@pytest.fixture(scope="module", params=[0, 16])
def synthetic_head(device, request):
    weight, indices, packed, codes, scales, table = _sample_rows(device)
    # Exercise both the full-sector load and the 16-byte-aligned slice.
    offset = request.param
    storage = packed.new_empty(h.VOCAB * h.STRIDE + offset)
    residual = storage[offset:].view(h.VOCAB, h.STRIDE)
    assert residual.data_ptr() % 32 == offset
    torch.index_select(packed, 0, indices, out=residual)
    physical = scales[indices].view(-1, 4, 32, h.WIDTH // 64, 4).permute(0, 3, 2, 1, 4)
    operands = residual, codes[indices], physical.contiguous().unsqueeze(0), table
    bad = torch.empty(h.VOCAB, device=device, dtype=torch.bool)
    h._build(*torch.cuda.get_device_capability(device)).check(weight[indices], *operands, bad)
    assert not bad.any()
    return weight, indices, operands


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 33, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_project_full_exception_rows(synthetic_head, rows, dtype):
    weight, indices, operands = synthetic_head
    source = weight.new_zeros((rows, h.WIDTH + 8))[:, 8:]
    result = weight.new_empty((rows, h.VOCAB), dtype=dtype)
    column = torch.linspace(0, h.WIDTH - 1, rows, device=source.device).long()
    source.scatter_(1, column[:, None], 1)
    h._residual_logits(source, *operands, result)
    assert torch.equal(result, weight[:, column].T[:, indices].to(dtype))

    source.normal_(std=0.125, generator=torch.Generator(device=source.device).manual_seed(rows))
    h._residual_logits(source, *operands, result)
    # The first and last 128 columns differ only in how their weights are stored.
    assert torch.equal(result[:, :128].view(torch.uint8), result[:, -128:].view(torch.uint8))
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = (source.float() @ weight.float().T)[:, indices]
        torch.testing.assert_close(result.float(), ref, rtol=0, atol=1e-4 if dtype == torch.float32 else 1e-2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


@pytest.fixture(scope="module")
def heads():
    if not os.environ.get("FLARE_TEST_DS41_CHECKPOINT"):
        pytest.skip("requires FLARE_TEST_DS41_CHECKPOINT")
    path = Path(os.environ["FLARE_TEST_DS41_CHECKPOINT"])
    filename = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]["head.weight"]
    with safe_open(path / filename, framework="pt") as checkpoint:
        weight = checkpoint.get_tensor("head.weight").to(device="cuda:0")
    draft = nvfp4_draft_head(weight)
    packed = h.pack_head(weight, draft)
    assert isinstance(packed, h.ResidualHead) and packed.draft is draft
    return weight, packed


def test_every_word_is_checked_and_overflow_keeps_bf16(heads):
    weight, packed = heads
    # A change confined to one token must fail its comparison even on the last tile.
    altered = weight.clone()
    altered[-1, -1] = -1 if weight[-1, -1] != -1 else 1
    bad = weight.new_empty((h.VOCAB,), dtype=torch.bool)
    h._build(*torch.cuda.get_device_capability(0)).check(altered, *packed.operands(), bad)
    assert bad.nonzero().flatten().tolist() == [h.VOCAB - 1]
    # Each nibble sets one sign. Force 32 disagreements in the same group.
    codes = packed.draft.values[-1, :16]
    signs = torch.stack((codes & 8, codes & 128), -1).flatten()
    altered[-1, :32] = torch.where(signs != 0, 1.0, -1.0)
    fallback = h.persist_head(altered, packed.draft)
    assert torch.equal(fallback.view(torch.int16), altered.view(torch.int16))


def test_prompt_scores_across_projection_blocks(heads):
    from hyperflare_recipes.components.prompt_logprobs import BLOCK_ROWS, PreparedPromptScoring, PromptOutputs

    weight, head = heads
    rows = BLOCK_ROWS + 1
    indices = torch.arange(rows, device=weight.device)
    columns = indices * (h.WIDTH - 1) // (rows - 1)
    source = weight.new_zeros((rows, h.WIDTH))
    source[indices, columns] = 1
    outputs = PromptOutputs(rows, weight.device)
    outputs.targets.copy_(indices * (h.VOCAB - 1) // (rows - 1))
    frame = outputs.targets.new_ones(1)
    score = PreparedPromptScoring(source, head, outputs, frame, vocabulary=h.VOCAB, session=None,
                                  name="prompt", logits_dtype=torch.float32).functional(session=None)
    score(source)
    reference = weight[:, columns].T.float().log_softmax(1)[indices, outputs.targets.long()]
    assert not outputs.values[0].any()
    assert torch.equal(outputs.values[1, :, 0], outputs.targets)
    torch.testing.assert_close(outputs.values[1, :, 1].view(torch.float32), reference, atol=3e-5, rtol=0)


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 32, 33, 64, 65, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_project_captured_rows(heads, rows, dtype):
    weight, head = heads
    source = weight.new_zeros((rows, h.WIDTH + 8))[:, :h.WIDTH]
    guard = weight.new_full((rows + 2, h.VOCAB), float("nan"), dtype=dtype)
    logits = guard[1:-1]
    column = torch.arange(rows, device=source.device) * 97 % h.WIDTH
    source.scatter_(1, column[:, None], 1)
    with PreparationSession(device=weight.device, autotune=False, compile_workers=2) as session:
        project = PreparedVocabularyProjection(
            source, head, logits, logits, runtime=None, session=session, coordinator=None, name="target", gather=False,
        ).functional(session=session)

        def forward():
            logits.copy_(project(source))

        compiled = compile_forward(forward)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()
        logits.fill_(float("nan"))
        graph.replay()
        assert torch.equal(logits, weight[:, column].T.to(dtype))
        source.normal_(std=0.125, generator=torch.Generator(device=source.device).manual_seed(rows))
        graph.replay()
        result = logits.clone()
        logits.zero_()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
            assert before[key] == after[key]
        assert torch.equal(logits, result)
        assert torch.isnan(guard[[0, -1]]).all()
        graph.reset()

    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = torch.cat([source.float() @ block.float().T for block in weight.split(4096)], dim=1)
        torch.testing.assert_close(result.float(), ref, rtol=1e-4 if dtype == torch.float32 else 0.005, atol=5e-5)
        torch.testing.assert_close(result.float(), ref, rtol=0, atol=1e-4 if dtype == torch.float32 else 1e-2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
