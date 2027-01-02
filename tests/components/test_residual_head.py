# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the BF16 residual layout and the projection's storage contract."""

from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess
import sysconfig

import pytest
import torch
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.quantization import swizzle_block_scale
from ignition.preparation.rebuild_manifest import declare_weights, declared_views

from hyperflare_recipes.components import residual_head as h
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection


def _reconstruct(packed, predictors, codes, scales):
    """Read the indexed bytes without using encoder ranks or prefix sums."""
    delta, offsets, extra = packed.split((5120, 160, 480), 1)
    extra = extra.view(torch.int16)
    code = torch.stack((codes % 16, codes // 16), -1).flatten(1).int()
    scales = scales.int().repeat_interleave(16, dim=1)
    base = predictors[scales, code % 8].int() + (code // 8 << 15)
    words = (base + delta).short()
    row, col = (delta >= 240).nonzero(as_tuple=True)
    words[row, col] = extra[row, offsets[row, col // 32].int() + delta[row, col] - 240]
    return words


def test_bins_signs_and_exception_addresses_round_trip():
    rng = torch.Generator().manual_seed(5120)
    # Cross the conversion batch boundary with a final partial batch of scale tiles.
    rows = 512 + 128
    codes = torch.randint(256, (rows, 2560), generator=rng, dtype=torch.uint8)
    scale = torch.randint(127, (rows, 320), generator=rng, dtype=torch.uint8)
    gain = torch.tensor([2.0**-14])
    bases = h._predictors(gain)
    # Check the guard below each bin with an exact power-of-two multiplier.
    edges = torch.tensor([0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    assert torch.equal(bases[56], (edges * gain).bfloat16().view(torch.int16) - torch.tensor([239] + [1] * 7))
    assert not bases[0].any()
    ids = torch.stack((codes & 15, codes >> 4), -1).flatten(1)
    delta = torch.arange(5120) % 240
    words = bases[scale.int().repeat_interleave(16, 1), (ids & 7).int()].int() + delta
    words = (words | ((ids.int() & 8) << 12)).short()
    # Include subnormals, negative zero, opposite signs and both group boundaries.
    words[:, [0, 1, 31, 32, 127, -1]] = torch.tensor([0, -32768, 1, -1, -32767, 32767], dtype=torch.int16)
    physical = as_grouped_scale_view(swizzle_block_scale(scale).view(1, -1), rows, h.WIDTH)
    draft = NVFP4LinearWeight(codes, physical, gain, "multiplier", h.WIDTH, rows)
    packed, table, overflow = h._encode(words.view(torch.bfloat16), draft)
    assert not overflow.any()
    assert packed.shape == (rows, 5760)
    assert torch.equal(table[:, :8], bases.byte())
    assert torch.equal(table[:, 8:], (bases >> 8).byte())
    assert torch.equal(_reconstruct(packed, bases, codes, scale), words)
    assert torch.equal(packed[:, 2:31], delta[None, 2:31].byte().expand(rows, -1))


def test_exception_capacity_at_group_and_row_boundaries():
    target = torch.zeros((4, h.WIDTH), dtype=torch.bfloat16)
    target[0, :16] = 1
    target[1, :17] = 1
    target[2:, :480:2] = 1
    target[3, -1] = -1
    codes = torch.zeros((4, h.WIDTH // 2), dtype=torch.uint8)
    scale = torch.zeros((4, h.WIDTH // 16), dtype=torch.uint8)
    predictors = h._predictors(torch.ones(1))
    packed, overflow = h._encode_rows(target, codes, scale, predictors)
    assert overflow.tolist() == [False, True, False, True]
    assert packed[0, :16].tolist() == list(range(240, 256))
    assert packed[2, 5120:5136].tolist() == list(range(0, 241, 16))
    selected = ~overflow
    assert torch.equal(_reconstruct(packed[selected], predictors, codes[selected], scale[selected]),
                       target[selected].view(torch.int16))


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_projection_resources(tmp_path, arch):
    from torch.utils.cpp_extension import include_paths

    nvcc, dump = shutil.which("nvcc"), shutil.which("cuobjdump")
    if not nvcc or not dump:
        pytest.skip(f"requires nvcc and cuobjdump for {arch}")
    source = Path(h.__file__).parent / "csrc" / "residual_head.cu"
    cubin = tmp_path / "residual_head.cubin"
    headers = [*include_paths(), sysconfig.get_path("include")]
    build = subprocess.run(
        [nvcc, "-std=c++20", f"-arch={arch}", "-O3", "-cubin", "--expt-relaxed-constexpr",
         "-Xptxas=-v,-warn-spills,-Werror", *(f"-I{path}" for path in headers), source, "-o", cubin],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert build.returncode == 0, build.stdout
    sass = subprocess.check_output([dump, "--dump-sass", cubin], text=True)
    kernels = sass.split("Function : ")[1:]
    clean = r"(?m)^\s*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads$"
    assert len(kernels) == len(re.findall(clean, build.stdout)), build.stdout
    decode = [k for k in kernels if re.search(r"logitsILi(8|16)E", k.splitlines()[0])]
    assert len(decode) == 4
    for body in decode:
        assert "LDGSTS.E.128" in body and body.count("BAR.SYNC") == 1
        # Prime tile zero, then prefetch tile k + 1 before the first MMA of tile k.
        initial, loop = body.split("BAR.SYNC")
        for loads in (initial, loop.split("HMMA.", 1)[0]):
            assert "LDG.E.NA.EFL2.256" in loads and "LDG.E.NA.128" in loads
        # Each escaped byte selects a BF16 word from the staged row.
        assert body.count("LDS.U16") == h.GROUP
        assert "LDG.E.U16" not in body
        assert body.count("HMMA.16816.F32.BF16") == 8
    usage = subprocess.check_output([dump, "--dump-resource-usage", cubin], text=True)
    for body in decode:
        # Two nine-warp blocks fit at 96 registers per thread on SM12x.
        entry = usage.split(body.splitlines()[0] + ":", 1)[1].splitlines()[1]
        assert int(re.search(r"REG:(\d+)", entry)[1]) <= 96
        assert int(re.search(r"SHARED:(\d+)", entry)[1]) <= 48 * 1024
        assert "STACK:0 " in entry and "LOCAL:0 " in entry


def _declaration(device):
    values = torch.empty((h.VOCAB, h.WIDTH // 2), dtype=torch.uint8, device=device)
    scale_bytes = values.new_empty((1, h.VOCAB * h.WIDTH // 16))
    scales = as_grouped_scale_view(scale_bytes, h.VOCAB, h.WIDTH)
    draft = NVFP4LinearWeight(values, scales, values.new_empty((1,), dtype=torch.float32),
                              "multiplier", h.WIDTH, h.VOCAB)
    return h.ResidualHead(values.new_empty((h.VOCAB, h.STRIDE)), values.new_empty((128, 16)), draft)


def test_weight_declaration_counts_the_draft_once():
    head = _declaration("meta")
    groups = declare_weights({"head": head, "draft": head.draft}, components=("head", "draft"))
    tensors = [t for _, _, t, _, _ in declared_views(groups)]
    assert sorted(map(id, tensors)) == sorted(map(id, (
        head.residual, head.predictors, head.draft.values, head.draft.scale_mma, head.draft.global_scale,
    )))
    assert h.VOCAB * h.WIDTH * 2 - head.residual.nbytes - head.predictors.nbytes == 579_172_352
    residual, values, scale, predictors = head.operands()
    assert residual is head.residual and values is head.draft.values and predictors is head.predictors
    assert scale.is_contiguous() and scale.shape == (1, 1010, 80, 32, 4, 4)
    assert scale.dtype == torch.uint8


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128])
def test_functional_vocabulary_projection_traces_padded_input(rows, dtype, gather):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    with FakeTensorMode():
        head = _declaration("cuda:0")
        source = head.residual.new_empty((rows, h.WIDTH + 8), dtype=torch.bfloat16)[:, :h.WIDTH]
        dst = source.new_empty((rows, h.VOCAB), dtype=dtype)
        local = torch.empty_like(dst) if gather else dst
        projection = PreparedVocabularyProjection(
            source, head, local, dst, runtime=None, coordinator=None, name="target", session=None, gather=gather,
        )
        assert projection(source) is dst
        projection.functional(session=None)
        assert projection.projection.output is None
        graph = make_fx(lambda x: projection(x))(source)
        result = graph(source)
        assert (result.shape, result.stride(), result.dtype) == (dst.shape, dst.stride(), dtype)
        assert sum(node.target == torch.ops.flare.residual_logits.default for node in graph.graph.nodes) == 1


def test_reject_mismatched_operands_and_unaligned_rows():
    head = _declaration("meta")
    with pytest.raises(ValueError, match="matching NVFP4 draft"):
        h.pack_head(head.residual.new_empty((h.VOCAB, h.WIDTH), dtype=torch.bfloat16), head.draft)
    with pytest.raises(ValueError, match="residuals"):
        replace(head, draft=replace(head.draft, global_scale_kind="reciprocal"))
    with pytest.raises(ValueError, match="residuals"):
        replace(head, draft=replace(head.draft, scale_mma=head.draft.scale_mma.contiguous()))
    with pytest.raises(ValueError, match="residuals"):
        replace(head, residual=head.residual[:, :-1])
    x = head.residual.new_empty((2, h.WIDTH + 8), dtype=torch.bfloat16)
    out = x.new_empty((2, h.VOCAB), dtype=torch.float32)
    with pytest.raises(ValueError, match="aligned"):
        h.ResidualProjection(x[:, 1:h.WIDTH + 1], head, out, session=None, name="head")
    with pytest.raises(ValueError, match="contiguous"):
        h.ResidualProjection(x[:, :h.WIDTH], head, out.short(), session=None, name="head")
    with pytest.raises(ValueError, match="plan_override"):
        PreparedVocabularyProjection(x[:, :h.WIDTH], head, out, out, name="head", session=None,
                                     runtime=None, coordinator=None, gather=False, plan_override="a16")
