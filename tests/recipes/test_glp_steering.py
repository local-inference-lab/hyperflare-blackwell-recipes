# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for GLP v3 fold and companion-writer execution."""

from __future__ import annotations

from array import array
import os
import subprocess
from types import SimpleNamespace
import sys

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope

from hyperflare_recipes.recipes.deepseek41.bootstrap import _weight_components
from hyperflare_recipes.recipes.deepseek41.decoder import (
    PreparedDecoderBoundary,
    _collapse_and_normalize,
    _glp_carry_flags,
    _steer_dma_fold,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.staged import _apply_glp_post_loop, _assemble_decoder_tail_outputs
from hyperflare_recipes.recipes.deepseek41.steering import (
    GlpLayer,
    GlpSidecar,
    steer_attention,
    steer_fold,
    steer_shared_expert,
)


def _parsed_glp(*, rank: int = 2, hook: str = "hc_fold_pre_engram") -> dict:
    basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    while len(basis) < rank:
        basis.append([0.0, 0.0, 1.0])
    encoded = [array("f", row).tobytes() for row in basis]
    return {
        "spec_version": 3,
        "hook_point": hook,
        "rank": rank,
        "width": 3,
        "directions": {1: encoded, 39: encoded},
        "alphas": {1: [2.0] + [0.5] * (rank - 1), 39: [1.0] * rank},
        "fold_sites": {1: 2, 39: None},
        "sha256": "ab" * 32,
    }


def _install_reader(monkeypatch: pytest.MonkeyPatch, parsed: dict) -> None:
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(read_glp=lambda *args: parsed))


def test_glp_loader_maps_attention_writers_and_fold_sites(tmp_path, monkeypatch) -> None:
    _install_reader(monkeypatch, _parsed_glp())
    sidecar = GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)

    assert sidecar.for_attention_writer(0) is sidecar.layers[1]
    assert sidecar.for_attention_writer(38) is sidecar.layers[39]
    assert sidecar.for_attention_writer(39) is None
    assert sidecar.for_start_fold(2) is sidecar.layers[1]
    assert sidecar.for_start_fold(1) is None
    assert sidecar.for_post_loop() is sidecar.layers[39]
    assert sidecar.sha256 == bytes.fromhex("ab" * 32)
    torch.testing.assert_close(sidecar.layers[1].strength, torch.tensor([2.0, 0.5]))


def test_glp_loader_rejects_wrong_hook_and_excess_rank(tmp_path, monkeypatch) -> None:
    _install_reader(monkeypatch, _parsed_glp(hook="residual_stream_post_layer"))
    with pytest.raises(ValueError, match="requires a GLP v3 hc_fold_pre_engram vector"):
        GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)

    _install_reader(monkeypatch, _parsed_glp(rank=4))
    with pytest.raises(ValueError, match="exceeds the prepared projection limit 3"):
        GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)


@torch.no_grad()
def test_glp_fold_and_writer_use_mean_coefficients_and_preserve_zero_scale() -> None:
    layer = GlpLayer(
        basis=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        strength=torch.tensor([2.0, 0.5]),
    )
    stream = torch.tensor(
        [
            [[2.0, 4.0, 1.0], [4.0, 2.0, 3.0]],
            [[1.0, 2.0, 5.0], [3.0, 1.0, 7.0]],
        ],
        dtype=torch.bfloat16,
    )
    scales = torch.tensor([[1.0], [0.0]])
    original = stream.clone()

    folded = stream.float().mean(1)
    coefficients = folded @ layer.basis.t()
    projected = folded - (coefficients * scales * layer.strength) @ layer.basis
    expected = (stream.float() - (folded - projected).unsqueeze(1)).to(stream.dtype)
    expected = torch.where(scales.unsqueeze(1) != 0.0, expected, original)

    actual = steer_fold(stream, layer, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual[1].view(torch.uint16), original[1].view(torch.uint16))
    assert torch.equal(stream.view(torch.uint16), original.view(torch.uint16))

    output = folded.to(torch.bfloat16)
    writer = steer_attention(output, layer, torch.ones((2, 1)))
    expected_writer = output.float() - ((output.float() @ layer.basis.t()) * layer.strength) @ layer.basis
    torch.testing.assert_close(writer, expected_writer.to(output.dtype))
    assert steer_shared_expert(output, layer, torch.ones((1, 1))) is output

    routed = torch.tensor([[3.0, 5.0, 7.0], [11.0, 13.0, 17.0]], dtype=output.dtype)
    combined = steer_shared_expert(output, layer, scales, addend=routed)
    torch.testing.assert_close(combined, output + routed, rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_glp_fold_and_writer_cuda_replay_preserves_zero_scale_bits() -> None:
    device = torch.device("cuda")
    hidden = 5120
    layer = GlpLayer(
        basis=torch.eye(2, hidden, device=device),
        strength=torch.tensor([2.0, 0.5], device=device),
    )
    generator = torch.Generator(device=device).manual_seed(41)
    stream = torch.randn((2, 4, hidden), generator=generator, device=device, dtype=torch.bfloat16)
    folded = stream.float().mean(1).to(torch.bfloat16)
    scales = torch.tensor([[1.0], [0.0]], device=device)
    stream[1, 0, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    folded[1, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    original_stream = stream.clone()
    original_folded = folded.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        steered = steer_fold(stream, layer, scales)
        writer = steer_attention(folded, layer, scales)

    graph.replay()
    torch.cuda.synchronize()
    mean = original_stream.float().mean(1)
    coefficients = mean @ layer.basis.t()
    projected = mean - (coefficients * scales * layer.strength) @ layer.basis
    expected = (original_stream.float() - (mean - projected).unsqueeze(1)).to(stream.dtype)
    torch.testing.assert_close(steered[0], expected[0], atol=2e-2, rtol=2e-2)
    assert torch.equal(steered[1].view(torch.uint16), original_stream[1].view(torch.uint16))
    expected_writer = original_folded.float() - (
        (original_folded.float() @ layer.basis.t()) * scales * layer.strength
    ) @ layer.basis
    torch.testing.assert_close(writer[0], expected_writer[0].to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    assert torch.equal(writer[1].view(torch.uint16), original_folded[1].view(torch.uint16))

    scales.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(steered.view(torch.uint16), original_stream.view(torch.uint16))
    assert torch.equal(writer.view(torch.uint16), original_folded.view(torch.uint16))


def test_glp_staged_tail_applies_post_loop_before_normalization() -> None:
    layer = GlpLayer(
        basis=torch.tensor([[1.0, 0.0, 0.0]]),
        strength=torch.tensor([2.0]),
    )
    stream = torch.tensor(
        [[[2.0, 4.0, 1.0], [4.0, 2.0, 3.0], [0.0, 1.0, 2.0], [2.0, 0.0, 1.0]]],
        dtype=torch.bfloat16,
    )
    pre_mix = torch.ones((1, 4), dtype=torch.float32)
    norm = torch.ones(3)
    metadata = SimpleNamespace(
        sample_indices=torch.tensor([0]),
        steering_scale=torch.ones((1, 1)),
    )
    decoder = SimpleNamespace(
        aux_layers=(),
        concatenated_feedback=False,
        weights=SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}), norm=norm),
        compact_head=True,
        compact_logits=False,
        head=lambda hidden, row_indices=None: hidden,
        mode="verify",
        packing=None,
        layers=(SimpleNamespace(persistent_decode=None),),
        glp_post_loop=layer,
    )
    hidden, logits, _, _ = _assemble_decoder_tail_outputs(
        decoder,
        metadata,
        metadata,
        SimpleNamespace(angles={}),
        (stream,),
        pre_mix,
        None,
        None,
        None,
        (),
        None,
        commit_table_requests=False,
    )
    residual = steer_fold(stream, layer, metadata.steering_scale)
    expected = _collapse_and_normalize(residual, pre_mix, norm, 1e-6, samples=metadata.sample_indices)
    torch.testing.assert_close(hidden, expected)
    torch.testing.assert_close(logits, expected)


def test_glp_carry_materialization_disables_incompatible_deferrals() -> None:
    for defer in (False, True):
        for defer_mlp_b in (False, True):
            assert _glp_carry_flags(defer, defer_mlp_b, False) == (defer, defer_mlp_b)
            assert _glp_carry_flags(defer, defer_mlp_b, True) == (False, False)


def test_glp_dma_fold_uses_each_shards_request_scales() -> None:
    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([2.0]))
    scales = torch.tensor([[10.0], [20.0], [30.0], [40.0]])
    rows_a = torch.tensor([2, 0])
    rows_b = torch.tensor([3, 1])
    stream_a = torch.ones((2, 4, 3), dtype=torch.bfloat16)
    stream_b = torch.full((2, 4, 3), 2.0, dtype=torch.bfloat16)

    out_a, out_b = _steer_dma_fold((stream_a, stream_b), layer, scales, rows_a, rows_b)
    torch.testing.assert_close(out_a, steer_fold(stream_a, layer, scales[rows_a]))
    torch.testing.assert_close(out_b, steer_fold(stream_b, layer, scales[rows_b])
    )
    with pytest.raises(ValueError, match="materialized A/B streams"):
        _steer_dma_fold((stream_a,), layer, scales, rows_a, rows_b)


def test_glp_boundary_projects_before_mhc_consumes_stream() -> None:
    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([2.0]))
    stream = torch.ones((1, 4, 3), dtype=torch.bfloat16)
    original = stream.clone()
    seen = {}

    def mhc(*incoming, pre_mix, pre_out):
        seen["stream"] = incoming[0]
        return incoming[0], incoming[0], incoming[0], incoming[0]

    class _KV:
        ratio = 1

        def __call__(self, *args, **kwargs):
            return None

    boundary = SimpleNamespace(
        packing=None,
        glp_fold=layer,
        glp_fold_rows=None,
        row_shard_dma=False,
        row_shard_roce=False,
        mhc=mhc,
        global_kv=_KV(),
    )
    metadata = SimpleNamespace(steering_scale=torch.ones((1, 1)))
    indices = SimpleNamespace(angles=None, compressed=lambda ratio: None)
    result = PreparedDecoderBoundary.__call__(
        boundary,
        (stream,),
        torch.ones((1, 4)),
        metadata,
        indices,
    )
    assert result == (None, None, None)
    torch.testing.assert_close(seen["stream"], steer_fold(original, layer, metadata.steering_scale))


def test_glp_staged_post_loop_helper_covers_generation_tail() -> None:
    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([2.0]))
    stream = torch.ones((1, 4, 3), dtype=torch.bfloat16)
    decoder = SimpleNamespace(glp_post_loop=layer)
    torch.testing.assert_close(
        _apply_glp_post_loop(decoder, stream, torch.ones((1, 1))),
        steer_fold(stream, layer, torch.ones((1, 1))),
    )
    decoder.glp_post_loop = None
    assert _apply_glp_post_loop(decoder, stream, torch.ones((1, 1))) is stream


def test_glp_rebuild_components_include_direction_weights() -> None:
    weights = SimpleNamespace(steering=None, glp=SimpleNamespace(), replicated_attention=None)
    assert "glp" in _weight_components(weights)
    weights.glp = None
    assert "glp" not in _weight_components(weights)


def test_glp_zero_strength_layers_do_not_arm_projection(tmp_path, monkeypatch) -> None:
    parsed = _parsed_glp()
    parsed["alphas"][1] = [0.0, 0.0]
    _install_reader(monkeypatch, parsed)
    sidecar = GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)
    assert 1 not in sidecar.layers
    assert sidecar.for_start_fold(2) is None
    assert sidecar.for_post_loop() is sidecar.layers[39]

    parsed["alphas"][39] = [0.0, 0.0]
    sidecar = GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)
    assert not sidecar.layers
    assert sidecar.for_post_loop() is None


def test_glp_cli_help_exposes_flag_without_heavy_imports() -> None:
    script = (
        "import contextlib, io, sys\n"
        "from ignition.cli import main\n"
        "from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    for alias in ('deepseek-v4.1-flash', 'deepseek-v4.1-flash-1214'):\n"
        "        try:\n"
        "            main(['export', alias, '--help'], recipes=(RECIPE,))\n"
        "        except SystemExit as err:\n"
        "            assert err.code == 0\n"
        "assert '--glp' in buf.getvalue()\n"
        "forbidden = {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml', 'safetensors', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports during deepseek41 --help: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glp_cli_validation_and_weight_identity(tmp_path) -> None:
    vector = tmp_path / "vector.gguf"
    vector.write_bytes(b"first")
    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(glp=str(vector)).validate(ctx)

    with pytest.raises(UsageError, match="cannot be combined"):
        DeepSeek41Parameters(glp=str(vector), steering_sidecar=str(vector)).validate(ctx)
    with pytest.raises(UsageError, match="--glp file does not exist"):
        DeepSeek41Parameters(glp=str(tmp_path / "missing.gguf")).validate(ctx)

    def target_weights() -> dict:
        params = DeepSeek41Parameters(glp=str(vector))
        return {
            key: value
            for key, scope, value in params.manifest_parameters(ParameterContext())
            if scope is ParameterScope.TARGET_WEIGHT
        }

    first = target_weights()
    assert "deepseek41.glp_sha256" in first
    vector.write_bytes(b"second")
    assert target_weights() != first


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("rank_zero", "rank must be positive"),
        ("missing_alpha", "missing its effective alphas"),
        ("strength_shape", "invalid strength shape"),
        ("nonfinite_basis", "non-finite direction"),
        ("nonfinite_strength", "non-finite strength"),
        ("duplicate_start", "duplicate start-fold"),
        ("duplicate_post", "multiple post-loop"),
        ("direction_zero", "fold direction 0"),
        ("missing_site", "cover every direction"),
    ],
)
def test_glp_loader_rejects_invalid_binding_payloads(tmp_path, monkeypatch, case, match) -> None:
    parsed = _parsed_glp()
    if case == "rank_zero":
        parsed["rank"] = 0
    elif case == "missing_alpha":
        del parsed["alphas"][1]
    elif case == "strength_shape":
        parsed["alphas"][1] = [[2.0, 0.5]]
    elif case == "nonfinite_basis":
        parsed["directions"][1][0] = array("f", [float("nan"), 0.0, 0.0]).tobytes()
    elif case == "nonfinite_strength":
        parsed["alphas"][1] = [float("inf")]
    elif case == "duplicate_start":
        parsed["fold_sites"] = {1: 2, 39: 2}
    elif case == "duplicate_post":
        parsed["fold_sites"] = {1: None, 39: None}
    elif case == "direction_zero":
        parsed["directions"][0] = parsed["directions"].pop(1)
        parsed["alphas"][0] = parsed["alphas"].pop(1)
        parsed["fold_sites"][0] = parsed["fold_sites"].pop(1)
    elif case == "missing_site":
        del parsed["fold_sites"][1]
    _install_reader(monkeypatch, parsed)
    with pytest.raises(ValueError, match=match):
        GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)


def test_glp_stage_signatures_and_namespaces_include_executed_hooks() -> None:
    from hyperflare_recipes.recipes.deepseek41.staged import (
        _layer_structural_signature,
        _stage_namespace_exclude,
    )

    plain = SimpleNamespace(steering=None, glp_fold=None)
    folded = SimpleNamespace(steering=None, glp_fold=object())
    plain_sig = _layer_structural_signature(plain, in_mode="single", out_mode="single")
    folded_sig = _layer_structural_signature(folded, in_mode="single", out_mode="single")
    assert folded_sig != plain_sig
    assert "steering" in _stage_namespace_exclude((plain,), base_exclude=("steering",))
    assert "steering" not in _stage_namespace_exclude((folded,), base_exclude=("steering",))
    assert "steering" not in _stage_namespace_exclude(
        (plain,), base_exclude=("steering",), glp_post_loop=object()
    )


def test_glp_encoder_namespace_retains_boundary_and_companion_writer() -> None:
    from hyperflare_recipes.recipes.deepseek41.bootstrap import forward_namespace_exclude_for

    layer = GlpLayer(basis=torch.ones((1, 3)), strength=torch.ones(1))
    weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=20),
        steering=None,
        glp=GlpSidecar({20: layer}, {20: 20}, b"digest"),
    )
    assert "steering" not in forward_namespace_exclude_for(
        "prefill", encoder_only=True, weights=weights
    )
    weights.glp = GlpSidecar({21: layer}, {21: 21}, b"digest")
    assert "steering" in forward_namespace_exclude_for(
        "prefill", encoder_only=True, weights=weights
    )
    weights.glp = GlpSidecar({21: layer}, {21: 20}, b"digest")
    assert "steering" not in forward_namespace_exclude_for(
        "prefill", encoder_only=True, weights=weights
    )


def test_glp_weight_loader_rejects_mixed_steering_modes() -> None:
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights

    with pytest.raises(ValueError, match="mutually exclusive"):
        ModelWeights.load(
            None,
            torch.device("cpu"),
            shard=None,
            steering_sidecar="previous.safetensors",
            glp="vector.gguf",
        )


def test_glp_loader_normalizes_scalar_strengths_for_template_sharing(tmp_path, monkeypatch) -> None:
    parsed = _parsed_glp()
    parsed["alphas"][1] = [2.0]
    _install_reader(monkeypatch, parsed)
    sidecar = GlpSidecar.load(tmp_path / "vector.gguf", torch.device("cpu"), hidden_size=3, layer_count=40)
    assert {layer: value.strength.shape for layer, value in sidecar.layers.items()} == {
        1: (2,),
        39: (2,),
    }
    torch.testing.assert_close(sidecar.layers[1].strength, torch.tensor([2.0, 2.0]))


def test_glp_monolithic_signature_uses_the_decoder_start_boundary() -> None:
    from hyperflare_recipes.recipes.deepseek41.staged import _row_shard_monolithic_boundary

    boundary = SimpleNamespace(glp_fold=object())
    decoder = SimpleNamespace(
        weights=SimpleNamespace(config=SimpleNamespace(decoder_start=20)),
        layers=[None] * 20 + [SimpleNamespace(boundary=boundary)],
        encoder_boundary=None,
    )
    assert _row_shard_monolithic_boundary(decoder) is boundary


def test_glp_row_shard_stem_requires_scale_metadata() -> None:
    from hyperflare_recipes.recipes.deepseek41.staged import _RowShardStemStage

    metadata = SimpleNamespace(steering_scale=None)

    class _Batch:
        def validate(self):
            return None, True

        def begin(self, _validation, *, present):
            assert present
            return metadata

    stage = object.__new__(_RowShardStemStage)
    stage.batch = _Batch()
    stage.validation = lambda value: value
    stage._publish_grammar = False
    stage.decoder = SimpleNamespace(weights=SimpleNamespace(steering=None, glp=object()))
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        stage()


def test_glp_builder_materializes_the_next_layers_start_fold(monkeypatch) -> None:
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import decoder

    built = {}

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = None
            self.engram = None
            built[index] = kwargs

    class FakeBoundary:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.packing = None
            self.carry = kwargs["carry"]
            self.glp_fold = kwargs["glp_fold"]

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.PreparedDecoder,
        "_prepare_head",
        lambda *args, **kwargs: pytest.fail("encoder-only decoder must not build an LM head"),
    )

    direction = GlpLayer(basis=torch.ones((1, 3)), strength=torch.ones(1))
    glp = GlpSidecar({1: direction}, {1: 5}, b"digest")
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
            text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)]},
            draft=SimpleNamespace(target_layers=(35,)),
        ),
        draft=object(),
        layers=tuple(SimpleNamespace(engram=None, attention={}) for _ in range(40)),
        shard=SimpleNamespace(world_size=4),
        embedding=torch.zeros((16, 5120)),
        steering=None,
        glp=glp,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((256, 5120)),
        attention=SimpleNamespace(output=torch.zeros((256, 5120))),
        hidden=torch.zeros((1, 5120)),
        local_logits=torch.zeros((1, 1), dtype=torch.float32),
        logits=torch.zeros((1, 1), dtype=torch.float32),
    )
    decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        Metadata.allocate(256, 1, 2, "cpu"),
        None,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="prefill256",
        workspace=None,
        encoder_only=True,
    )

    assert built[4]["defer_post"] is False
    assert built[4]["defer_mlp_b"] is False
    assert built[4]["pace_mlp_b"] is False
    assert built[0]["defer_post"] is True
    assert built[0]["steering"] is direction
    assert built[1]["steering"] is None
    assert built[5]["glp_fold"] is direction


def test_glp_inplace_attention_and_shared_expert_addend() -> None:
    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([0.5]))
    scale = torch.tensor([[1.0], [0.0]], dtype=torch.float32)

    att = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=torch.bfloat16)
    att_ref = steer_attention(att.clone(), layer, scale, inplace=False)
    att_in = att.clone()
    att_out = steer_attention(att_in, layer, scale, inplace=True)
    torch.testing.assert_close(att_out, att_ref)

    shared = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.bfloat16)
    routed = torch.tensor([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]], dtype=torch.bfloat16)
    shared_in = shared.clone()
    fused = steer_shared_expert(shared_in, layer, scale, addend=routed, inplace=True)
    assert fused is shared_in
    torch.testing.assert_close(fused, shared + routed)


def test_glp_disables_persistent_decode_fused_epilogues(monkeypatch) -> None:
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.persistent_decode import EPILOGUE_FUSED_NEXT_PRE_ATTN
    from hyperflare_recipes.recipes.deepseek41 import decoder

    def _run_builder(glp_sidecar):
        built = {}
        linked = {}

        class FakeLayer:
            def __init__(self, index, *args, **kwargs):
                self.index = index
                self.has_image_mask = False
                self.pipelined_ffn = False
                self.pipelined_attn = None
                self.boundary = None
                self.engram = None
                self.persistent_decode = (
                    None
                    if kwargs["steering"] is not None
                    else SimpleNamespace(
                        norm_dtype=torch.bfloat16,
                        device=torch.device("cpu"),
                        hidden_size=4,
                    )
                )
                built[index] = kwargs

        class FakeEmbedding:
            def __init__(self, *args, **kwargs):
                pass

            def functional(self, **kwargs):
                return self

        class FakeIndices:
            def __init__(self, *args, **kwargs):
                pass

            def functional(self):
                return self

        def fake_link(*args, **kwargs):
            linked.update(kwargs)
            return True

        monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
        monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
        monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
        monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
        monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
        monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
        monkeypatch.setattr(decoder, "link_persistent_decode_layers", fake_link)
        monkeypatch.setattr(decoder, "_link_fused_mhc_layers", lambda *args, **kwargs: None)
        monkeypatch.setattr(decoder, "configure_engram_side", lambda *args, **kwargs: None)
        monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *args, **kwargs: None)

        norm_w = torch.ones(4, dtype=torch.bfloat16)
        weights = SimpleNamespace(
            config=SimpleNamespace(
                decoder_start=20,
                sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
                text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)]},
                draft=SimpleNamespace(target_layers=(35,)),
            ),
            draft=None,
            layers=tuple(
                SimpleNamespace(engram=None, attention={}, residual={"attn_norm.weight": norm_w})
                for _ in range(40)
            ),
            shard=SimpleNamespace(world_size=1),
            embedding=torch.zeros((16, 4), dtype=torch.bfloat16),
            norm=norm_w,
            steering=None,
            glp=glp_sidecar,
        )
        scratch = SimpleNamespace(
            embedding=torch.zeros((4, 4), dtype=torch.bfloat16),
            attention=SimpleNamespace(output=torch.zeros((4, 4), dtype=torch.bfloat16)),
            hidden=torch.zeros((4, 4), dtype=torch.bfloat16),
            local_logits=torch.zeros((4, 1), dtype=torch.float32),
            logits=torch.zeros((4, 1), dtype=torch.float32),
        )
        dec = decoder.PreparedDecoder(
            weights,
            None,
            scratch,
            Metadata.allocate(4, 1, 2, "cpu"),
            None,
            mode="decode",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name="decode4",
            workspace=None,
            encoder_only=False,
        )
        return dec, built, linked

    direction = GlpLayer(basis=torch.ones((1, 4)), strength=torch.ones(1))
    glp = GlpSidecar({1: direction, 39: direction}, {1: 5, 39: None}, b"digest")
    dec_glp, built_glp, linked_glp = _run_builder(glp)
    assert dec_glp.glp_post_loop is direction
    assert built_glp[0]["steering"] is direction
    assert built_glp[38]["steering"] is direction
    assert built_glp[4]["steering"] is None
    assert built_glp[5]["glp_fold"] is direction
    assert built_glp[5]["prev_persistent_fused"] is False
    assert built_glp[3]["prev_persistent_fused"] is True
    assert linked_glp["final_epilogue_mode"] is None

    dec_plain, _, linked_plain = _run_builder(None)
    assert dec_plain.glp_post_loop is None
    assert linked_plain["final_epilogue_mode"] == EPILOGUE_FUSED_NEXT_PRE_ATTN


def test_glp_staged_tail_ignores_precomputed_hidden_when_post_loop_active() -> None:
    from hyperflare_recipes.components.persistent_decode import EPILOGUE_FUSED_NEXT_PRE_ATTN
    from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize
    from hyperflare_recipes.recipes.deepseek41.staged import _assemble_decoder_tail_outputs

    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([1.0]))
    residual = torch.tensor(
        [
            [[2.0, 1.0, 0.0], [4.0, 1.0, 0.0], [6.0, 1.0, 0.0], [8.0, 1.0, 0.0]],
            [[1.0, 2.0, 0.0], [3.0, 2.0, 0.0], [5.0, 2.0, 0.0], [7.0, 2.0, 0.0]],
        ],
        dtype=torch.bfloat16,
    )
    pre_mix = torch.full((2, 4), 0.25, dtype=torch.bfloat16)
    norm_weight = torch.ones(3, dtype=torch.bfloat16)
    token_scale = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    poisoned_precomputed = torch.full((2, 3), 999.0, dtype=torch.bfloat16)

    metadata = SimpleNamespace(
        steering_scale=token_scale,
        sample_indices=torch.tensor([0, 1], dtype=torch.int64),
    )
    decoder = SimpleNamespace(
        aux_layers=(),
        concatenated_feedback=False,
        fused_feedback=False,
        scoring=None,
        compact_head=False,
        compact_logits=False,
        weights=SimpleNamespace(norm=norm_weight, config=SimpleNamespace(text={"rms_norm_eps": 1e-6})),
        head=lambda hidden, row_indices=None: hidden,
        mode="verify",
        packing=None,
        layers=(SimpleNamespace(persistent_decode=SimpleNamespace(epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN)),),
        glp_post_loop=layer,
    )
    hidden, logits, _, _ = _assemble_decoder_tail_outputs(
        decoder,
        metadata,
        metadata,
        SimpleNamespace(angles={}),
        (residual, poisoned_precomputed),
        pre_mix,
        None,
        None,
        None,
        (),
        None,
        commit_table_requests=False,
    )
    expected = _collapse_and_normalize(
        steer_fold(residual, layer, token_scale),
        pre_mix,
        norm_weight,
        1e-6,
        samples=metadata.sample_indices,
    )
    torch.testing.assert_close(hidden, expected)
    torch.testing.assert_close(logits, expected)


def test_glp_row_shard_roce_asym_applies_start_and_boundary_folds() -> None:
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoderBoundary, PreparedLayer

    layer = GlpLayer(basis=torch.tensor([[1.0, 0.0, 0.0]]), strength=torch.tensor([1.0]))
    stream_a = torch.tensor(
        [[[2.0, 1.0, 0.0], [4.0, 1.0, 0.0]], [[3.0, 1.0, 0.0], [5.0, 1.0, 0.0]]],
        dtype=torch.bfloat16,
    )
    stream_b = torch.tensor(
        [[[6.0, 2.0, 0.0], [8.0, 2.0, 0.0]], [[1.0, 2.0, 0.0], [3.0, 2.0, 0.0]]],
        dtype=torch.bfloat16,
    )
    rows_a = torch.tensor([0, 2], dtype=torch.int64)
    rows_b = torch.tensor([1, 3], dtype=torch.int64)
    token_scale = torch.tensor([[1.0], [0.5], [0.0], [1.0]], dtype=torch.float32)
    expected_a = steer_fold(stream_a, layer, torch.index_select(token_scale, 0, rows_a))
    expected_b = steer_fold(stream_b, layer, torch.index_select(token_scale, 0, rows_b))

    class _StopAfterCapture(RuntimeError):
        pass

    captured_asym: list[torch.Tensor] = []
    asym_layer = object.__new__(PreparedLayer)
    asym_layer.shard_tokens = 2
    asym_layer.half_tokens = 2
    asym_layer.steering = None
    asym_layer.glp_fold = layer
    asym_layer.shard_rows_a = rows_a
    asym_layer.shard_rows_b = rows_b

    def _capture_engram(combined_in, _metadata):
        captured_asym.append(combined_in)
        raise _StopAfterCapture()

    asym_layer.engram = _capture_engram
    with pytest.raises(_StopAfterCapture):
        asym_layer._run_row_shard_roce_asym(
            (stream_a, stream_b),
            (None, None),
            SimpleNamespace(steering_scale=token_scale),
            SimpleNamespace(),
            None,
        )
    assert len(captured_asym) == 1
    torch.testing.assert_close(captured_asym[0][:2], expected_a)
    torch.testing.assert_close(captured_asym[0][2:], expected_b)

    captured_boundary: list[tuple[torch.Tensor, ...]] = []
    boundary = object.__new__(PreparedDecoderBoundary)
    boundary.glp_fold = layer
    boundary.half_batch_row_shard = True
    boundary.row_shard_dma = False
    boundary.glp_fold_rows = (rows_a, rows_b, None, None)
    boundary.packing = None
    boundary.indexer = None
    boundary.global_kv = SimpleNamespace(ratio=1)
    boundary.deferred_mlp_reduce = None

    def _capture_mhc(*inc_a, **_kwargs):
        captured_boundary.append(inc_a)
        raise _StopAfterCapture()

    boundary.mhc = _capture_mhc
    with pytest.raises(_StopAfterCapture):
        boundary(
            (stream_a, stream_b),
            (torch.zeros((2, 2)), torch.zeros((2, 2))),
            SimpleNamespace(steering_scale=token_scale),
            SimpleNamespace(angles=None),
        )
    assert len(captured_boundary) == 1
    torch.testing.assert_close(captured_boundary[0][0], expected_a)


def test_glp_monolithic_encoder_boundary_requires_scale_metadata() -> None:
    from hyperflare_recipes.recipes.deepseek41.staged import _RowShardMonolithicEncoderBoundaryStage

    metadata = SimpleNamespace(
        steering_scale=None,
        token_ids=torch.zeros(1, dtype=torch.int64),
    )

    class _Batch:
        def validate(self):
            return None, True

        def begin(self, _validation, *, present):
            assert present
            return metadata

    stage = object.__new__(_RowShardMonolithicEncoderBoundaryStage)
    stage._publish_grammar = False
    stage.gen = SimpleNamespace(
        batch=_Batch(),
        validation=lambda value: value,
        decoder=SimpleNamespace(
            weights=SimpleNamespace(
                config=SimpleNamespace(decoder_start=20),
                steering=None,
                glp=object(),
            ),
        ),
    )
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        stage()


def test_glp_prepared_weight_rebuild_loading_and_guards(tmp_path, monkeypatch) -> None:
    from hyperflare_recipes.recipes.deepseek41 import prepared_weights

    class _FakeImporter:
        def __init__(self, view_names: dict[str, torch.Tensor]):
            self._views = view_names

        def rank_catalog(self, _rank: int):
            return SimpleNamespace(
                external_extents=(),
                tuning_graphs=(),
                views={name: SimpleNamespace(memory="device") for name in self._views},
            )

        def load_views(self, **_kwargs):
            return dict(self._views)

    cfg = SimpleNamespace(
        layers=40,
        text={"hidden_size": 3, "num_hidden_layers": 40},
        require_planned_attention_schedule=lambda: None,
    )
    shard = SimpleNamespace(rank=0, world_size=1)

    with pytest.raises(ValueError, match="mutually exclusive"):
        prepared_weights.load_prepared_model_weights(
            _FakeImporter({}),
            cfg,
            torch.device("cpu"),
            shard=shard,
            steering_sidecar="sidecar.safetensors",
            glp="vector.gguf",
        )

    glp_catalog = _FakeImporter({"weights.glp.layers[1].basis": torch.zeros((1, 3))})
    with pytest.raises(ValueError, match="pass --glp PATH explicitly"):
        prepared_weights.load_prepared_model_weights(
            glp_catalog,
            cfg,
            torch.device("cpu"),
            shard=shard,
        )
    with pytest.raises(ValueError, match="cannot be combined with --steering-sidecar"):
        prepared_weights.load_prepared_model_weights(
            glp_catalog,
            cfg,
            torch.device("cpu"),
            shard=shard,
            steering_sidecar="sidecar.safetensors",
        )

    steering_catalog = _FakeImporter({"weights.steering.layers[1].direction": torch.zeros(3)})
    with pytest.raises(ValueError, match="cannot be combined with --glp"):
        prepared_weights.load_prepared_model_weights(
            steering_catalog,
            cfg,
            torch.device("cpu"),
            shard=shard,
            glp="vector.gguf",
        )

    _install_reader(monkeypatch, _parsed_glp())
    monkeypatch.setattr(prepared_weights, "_load_layer_from_views", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(prepared_weights, "annotate_deepseek41_weights", lambda *args, **kwargs: None)
    base_views = {
        "weights.embedding": torch.zeros((4, 3)),
        "weights.norm": torch.ones(3),
        "weights.head": torch.zeros((4, 3)),
    }
    rebuilt = prepared_weights.load_prepared_model_weights(
        _FakeImporter(base_views),
        cfg,
        torch.device("cpu"),
        shard=shard,
        glp=str(tmp_path / "vector.gguf"),
    )
    assert rebuilt.steering is None
    assert rebuilt.glp is not None
    assert set(rebuilt.glp.layers) == {1, 39}


def test_glp_rejected_on_reference_sm103_preparation(tmp_path) -> None:
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, SM103Config
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
    from ignition.errors import UsageError

    glp_file = tmp_path / "vector.gguf"
    glp_file.write_bytes(b"glp")
    sidecar_file = tmp_path / "sidecar.safetensors"
    sidecar_file.write_bytes(b"sidecar")

    def _context(params):
        return ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            world_size=1,
            gpus=(SimpleNamespace(capability=(10, 3)),),
            root=params,
            defaults=RECIPE.parameters,
        )

    params_glp = DeepSeek41Parameters(glp=str(glp_file))
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --glp"):
        params_glp.validate(_context(params_glp))

    params_sidecar = DeepSeek41Parameters(steering_sidecar=str(sidecar_file))
    params_sidecar.validate(_context(params_sidecar))

    from dataclasses import replace as dc_replace

    from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement

    placement = SM103Config(
        placements=(("shard0", object.__new__(ExpertPlacement)),)
    )
    params_sm103 = dc_replace(
        params_glp,
        expert_scale_compression=SimpleNamespace(encoding=None),
    )
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --glp"):
        PreparationConfig(
            parameters=params_sm103,
            devices=(0,),
            kernel_cache=tmp_path / "cache",
            sm103=placement,
        )
