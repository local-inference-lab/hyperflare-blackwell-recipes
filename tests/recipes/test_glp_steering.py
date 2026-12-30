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
        layers=(),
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
