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
