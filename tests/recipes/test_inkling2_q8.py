# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 online Q8_0 storage for the attention group and the target head."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.inkling2.weights import (
    CONVERSION_SCOPES, ConversionScope, conversion_scope,
)

requires_cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                   reason="requires an assigned CUDA device")


def _has_sm120_device():
    """b12x prepares Q8_0 A16 plans only on SM120/SM121, even for CPU tensors."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((12, 0), (12, 1))


def test_conversion_scopes_keep_the_existing_values_and_add_q8_groups():
    # `all` and `with-vocabulary-head` keep the groups they converted before Q8_0
    # storage existed: MXFP8 attention, and the MXFP8 target head for the latter.
    assert conversion_scope("all") == ConversionScope("mxfp8", None)
    assert conversion_scope("with-vocabulary-head") == ConversionScope("mxfp8", "mxfp8")
    assert conversion_scope("q8") == ConversionScope("q8_0", None)
    assert conversion_scope("q8-head") == ConversionScope(None, "q8_0")
    # The combined Q8_0 group is the only Q8_0 value that also converts the head.
    assert conversion_scope("q8-all") == ConversionScope("q8_0", "q8_0")


def test_conversion_scopes_drop_the_unused_group_names():
    # `dense` and `attention` restated `all`, and `head` converted only the MXFP8
    # head; the Q8_0 values replace them without a second CLI contract.
    assert set(CONVERSION_SCOPES) == {"all", "with-vocabulary-head", "q8", "q8-head", "q8-all"}
    assert {"dense", "attention", "head"}.isdisjoint(CONVERSION_SCOPES)


def test_conversion_scope_rejects_an_unknown_name():
    with pytest.raises(ValueError, match=r"q8-nonsense"):
        conversion_scope("q8-nonsense")


def test_mini_recipe_declares_every_mapped_scope_and_keeps_the_inheritance():
    from hyperflare_recipes.recipes.inkling2.recipe import MINI_RECIPE

    parameters = MINI_RECIPE.parameters.online_mxfp8
    # A scope the mapping does not know fails at load, and a mapped scope the
    # recipe does not declare is unreachable from the CLI, so the two sets match.
    assert set(parameters.supported_scopes) == set(CONVERSION_SCOPES)
    assert {"all", "with-vocabulary-head"} <= set(parameters.supported_scopes)
    assert parameters.default_scope == "all"
    # Q8_0 storage is opt-in: no default export changes representation.
    assert not parameters.enabled
    # DFlash2 draft-body inheritance stays limited to the MXFP8 values.
    assert parameters.inherit_draft_body_methods == ("dflash2",)
    assert parameters.inherit_draft_body_scopes == ("all", "with-vocabulary-head")


def test_cli_accepts_the_q8_scopes_and_rejects_the_dropped_names():
    from ignition.cli import parse_args
    from hyperflare_recipes.recipes import recipes

    def parse(scope):
        return parse_args(["export", "inkling-2-mini", "--gpus", "0", "--online-mxfp8",
                           "--online-mxfp8-scope", scope], recipes=recipes())

    for scope in ("all", "with-vocabulary-head", "q8", "q8-head", "q8-all"):
        args = parse(scope)
        assert args.online_mxfp8 is True and args.online_mxfp8_scope == scope
    for name in ("dense", "attention", "head"):
        with pytest.raises(SystemExit):
            parse(name)


@pytest.mark.parametrize("scope", ["q8", "q8-head", "q8-all"])
def test_q8_scopes_convert_the_groups_their_names_claim(scope):
    group = conversion_scope(scope)
    assert group.attention == ("q8_0" if scope in ("q8", "q8-all") else None)
    assert group.head == ("q8_0" if scope in ("q8-head", "q8-all") else None)


@requires_cuda
def test_quantization_chunks_match_a_whole_matrix_encoding():
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

    generator = torch.Generator(device="cuda").manual_seed(17)
    weight = torch.randn((8192 + 64, 128), generator=generator, dtype=torch.bfloat16, device="cuda")
    whole = quantize_bf16_linear_as_q8_0(weight, chunk_rows=weight.shape[0])
    chunked = quantize_bf16_linear_as_q8_0(weight)
    for rows in (64, 8191):
        # A chunk boundary can split rows but never a 32-value block.
        bounded = quantize_bf16_linear_as_q8_0(weight, chunk_rows=rows)
        assert torch.equal(bounded.values, whole.values)
        assert torch.equal(bounded.metadata, whole.metadata)
    assert torch.equal(chunked.values, whole.values)
    assert torch.equal(chunked.metadata, whole.metadata)


@requires_cuda
def test_packed_head_keeps_its_geometry_and_rounds_inside_one_block_step():
    from b12x.gemm.blockscaled._iq2_xs import BlockQuantLinearWeight
    from b12x.testing.q8_0_reference import dequantize_blocks

    from hyperflare_recipes.recipes.inkling2.weights import pack_vocabulary_head

    generator = torch.Generator(device="cuda").manual_seed(17)
    weight = torch.randn((64, 128), generator=generator, dtype=torch.bfloat16, device="cuda")
    packed = pack_vocabulary_head("q8_0", weight)
    assert isinstance(packed, BlockQuantLinearWeight)
    assert packed.codec == "q8_0"
    assert (packed.in_features, packed.padded_in_features, packed.out_features) == (128, 128, 64)
    assert packed.values.dtype == torch.uint8 and packed.values.shape == (64, 128)
    assert packed.metadata.shape == (4, 64, 2)
    blocks = torch.empty((64, 4, 34), dtype=torch.uint8, device="cuda")
    blocks[..., :2] = packed.metadata.permute(1, 0, 2)
    blocks[..., 2:] = packed.values.view(8, 4, 8, 32).permute(0, 2, 1, 3).reshape(64, 4, 32)
    decoded = dequantize_blocks(blocks).float().cpu()
    scale = packed.metadata.view(torch.float16).float().max().item()
    assert (decoded - weight.float().cpu()).abs().max() <= .5001 * scale + 1e-6


@requires_cuda
@torch.no_grad()
def test_packed_weight_runs_on_the_b12x_q8_plan_for_decode_rows():
    from b12x.gemm import blockscaled

    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

    generator = torch.Generator(device="cuda").manual_seed(17)
    # Multiples of 1/16 in [-1, 1] are exactly representable in BF16, so the
    # agreement below isolates the packed GEMM from BF16 input rounding.
    weight = (torch.randint(-16, 17, (8, 128), generator=generator, device="cuda").float() / 16).bfloat16()
    packed = quantize_bf16_linear_as_q8_0(weight)
    for rows in range(1, 9):
        agree = flipped = 0
        for _ in range(32):
            source = torch.randn((rows, 128), generator=generator, device="cuda", dtype=torch.bfloat16)
            output = torch.empty((rows, 8), dtype=torch.bfloat16, device="cuda")
            plan = blockscaled.plan(blockscaled.query_from_call(source, packed, out=output))
            blockscaled.mm(source, packed, out=output, plan=plan, workspace=None)
            reference = torch.nn.functional.linear(source.float(), weight.float())
            flipped += (output.float().argmax(-1) != reference.argmax(-1)).sum().item()
            agree += rows
        assert 1 - flipped / agree >= .97, (rows, 1 - flipped / agree)


@requires_cuda
@pytest.mark.parametrize("shape", [(6, 128), (8, 100)])
def test_q8_conversion_rejects_geometry_its_blocks_cannot_hold(shape):
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

    with pytest.raises(ValueError, match=r"8-aligned output row count|32-aligned input width"):
        quantize_bf16_linear_as_q8_0(torch.zeros(shape, dtype=torch.bfloat16, device="cuda"))


@requires_cuda
def test_q8_conversion_chunked_rejects_nonfinite_and_fp16_scale_overflow():
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

    # Non-finite weight in first or last chunk fails closed.
    for bad_row, bad_val in ((0, float("nan")), (63, float("inf"))):
        weight = torch.zeros((64, 128), dtype=torch.bfloat16, device="cuda")
        weight[bad_row, 5] = bad_val
        with pytest.raises(ValueError, match="finite BF16 weights"):
            quantize_bf16_linear_as_q8_0(weight, chunk_rows=16)

    # Finite BF16 weight whose amax/127 exceeds FP16 max (65504) in the final chunk fails closed.
    overflow = torch.zeros((64, 128), dtype=torch.bfloat16, device="cuda")
    overflow[63, 0] = 1.0e7
    with pytest.raises(ValueError, match="block scales representable in FP16"):
        quantize_bf16_linear_as_q8_0(overflow, chunk_rows=16)

    # Non-finite source takes precedence over FP16 scale overflow across chunks.
    both = overflow.clone()
    both[0, 3] = float("nan")
    with pytest.raises(ValueError, match="finite BF16 weights"):
        quantize_bf16_linear_as_q8_0(both, chunk_rows=16)


@pytest.mark.skipif(not _has_sm120_device(), reason="requires an SM120/SM121 device")
def test_scratch_audit_classifies_a_weight_only_projection(monkeypatch):
    from b12x.gemm.blockscaled._iq2_xs import BlockQuantLinearWeight
    from qualify.graph_execution import _ScratchArenaAudit

    from hyperflare_recipes.components.linear import QuantizedProjection, prepare_projection

    session = SimpleNamespace(prepare=lambda batch: None)
    packed = BlockQuantLinearWeight(torch.zeros((8, 128), dtype=torch.uint8),
                                    torch.zeros((4, 8, 2), dtype=torch.uint8), 128, 8, "q8_0")
    projection = prepare_projection(torch.zeros((2, 128), dtype=torch.bfloat16), packed,
                                    torch.zeros((2, 8), dtype=torch.bfloat16),
                                    session=session, name="q8", workspace=None)
    assert isinstance(projection, QuantizedProjection)
    # b12x's Q8_0 plans reserve no scratch, so the projection binds no arena view.
    assert projection.plan.memory_requirements().scratch_nbytes == 0

    audit = _ScratchArenaAudit(SimpleNamespace(tensor=torch.empty(0, dtype=torch.uint8), nbytes=0,
                                               frozen=True, device=torch.device("cpu")))
    owners = []
    monkeypatch.setattr(audit, "plan_owners", lambda name, plan: owners.append(name))
    audit.projection("decoder.0.lm_head", projection)
    assert owners == ["decoder.0.lm_head"]
    assert audit.families["quantized_projection_without_scratch"] == 1
    assert "quantized_projection" not in audit.families


def test_parallax_rejects_q8_scopes():
    from hyperflare_recipes.recipes.inkling2_parallax.recipe import RECIPE as PARALLAX_RECIPE

    scopes = PARALLAX_RECIPE.parameters.online_mxfp8.supported_scopes
    assert scopes == ("all", "with-vocabulary-head")
    assert all(not s.startswith("q8") for s in scopes)


def test_scratch_audit_rejects_non_arena_workspace_on_zero_scratch_plan():
    from types import SimpleNamespace
    import pytest
    import torch
    from hyperflare_recipes.components.linear import QuantizedProjection
    from qualify.graph_execution import _ScratchArenaAudit

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    buf = torch.empty(1024, dtype=torch.uint8, device="cuda")
    arena = SimpleNamespace(tensor=buf, device=buf.device, nbytes=buf.nbytes)
    audit = _ScratchArenaAudit(arena)
    proj = object.__new__(QuantizedProjection)
    proj.plan = SimpleNamespace(
        query=SimpleNamespace(workspace_form="provided"),
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
        _prepared=None,
    )
    proj.workspace = torch.empty(64, dtype=torch.uint8, device="cuda")
    proj.output = torch.empty(64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError):
        audit.projection("q8.test", proj)


def test_widened_quantized_projection_q8_head_cuda():
    import pytest
    import torch
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0
    from hyperflare_recipes.recipes.inkling2.vocabulary import WidenedQuantizedProjection

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("requires SM120+ CUDA GPU")
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(17)
    source = (torch.randn((2, 256), generator=gen, device=device, dtype=torch.bfloat16) / 4).contiguous()
    bf16_weight = (torch.randn((512, 256), generator=gen, device=device, dtype=torch.bfloat16) / 8).contiguous()
    q8_weight = quantize_bf16_linear_as_q8_0(bf16_weight)
    output = torch.empty((2, 512), device=device, dtype=torch.float32)
    with RecordedPreparationSession(device=device, checkpoint="synthetic-q8-head",
            workload_schema="decode", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        proj = WidenedQuantizedProjection(source, q8_weight, output, session=session,
                                          name="lm_head", workspace=arena).functional(session=session)
        session.tune(show_progress=False)
        logits = proj(source)
        assert logits.dtype is torch.float32 and tuple(logits.shape) == (2, 512)
        ref = source.float() @ bf16_weight.float().t()
        assert torch.equal(logits.argmax(-1), ref.argmax(-1))
