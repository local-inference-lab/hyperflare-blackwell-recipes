# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 steering sidecars, request scales and AttnRes block publication."""

from dataclasses import dataclass, fields, replace
from datetime import timedelta
import hashlib
import json
import os
from types import SimpleNamespace
from typing import ClassVar

import pytest
from safetensors.torch import save_file
import torch
from triton.runtime.interpreter import InterpretedFunction

from ignition import registry
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.steering import STEERING_BUFFER, bind_steering_contract
from hyperflare_recipes.recipes.kimi3 import contract, pointwise, residual
from hyperflare_recipes.recipes.kimi3.decoder import PreparedDecoder, PreparedLatentMoE, PreparedMLP
from hyperflare_recipes.recipes.kimi3.recipe import Kimi3Parameters
from hyperflare_recipes.recipes.kimi3.residual import ADD, KEEP, REPLACE, ResidualStream
from hyperflare_recipes.recipes.kimi3.weights import ModelWeights
from hyperflare_recipes.recipes.kimi31.recipe import Kimi31Parameters, RECIPE
from hyperflare_recipes.recipes.kimi31.steering import (
    KIMI31_DEFAULT_HIDDEN_SIZE,
    KIMI31_MAX_HEADER_BYTES,
    Kimi31LayerSteering,
    Kimi31SteeringSidecar,
    compute_layer_gate,
    effective_layer_scale,
    steer_attnres_mixture,
    steer_residual,
    steering_sidecar_fingerprint,
    validate_kimi31_sidecar_path,
)
from .test_kimi_exl3_integration import _write_exl3_dir


CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0), reason="requires FLARE_RUN_CUDA_TESTS=1 and SM120",
)


def _directions(index=11, width=8, *, gated=True, dual=True):
    vectors = torch.eye(5, width, dtype=torch.bfloat16)
    values = {"basis": vectors[:2].clone(), "strength": torch.tensor([0.5, 4.0])}
    if dual:
        values["read_basis"] = vectors[2:4].float() * 2
    if gated:
        values.update(gate_probe=vectors[4].clone(), gate_tau=torch.tensor(0.25), gate_temp=torch.tensor(0.5))
    return {f"layers.{index}.{name}": value for name, value in values.items()}


@pytest.mark.parametrize("version,gated,dual,site,latch", [
    ("1", False, False, "post_attn_res_mix", True),
    ("2", False, True, "post_mlp_residual", False),
    ("2", True, False, "post_attn_res_mix", True),
    ("3", True, True, "post_mlp_residual", False),
    ("3", False, False, "post_mlp_residual", True),
])
def test_sidecar_persists_and_declares_only_tensor_weights(tmp_path, version, gated, dual, site, latch):
    path = tmp_path / "profile.safetensors"
    tensors = _directions(92, gated=gated, dual=dual)
    if version == "1":
        tensors["layers.92.strength"] = torch.tensor(1.5)
    save_file(tensors, path, metadata={"format": f"flare-runtime-steering-v{version}", "schema_version": version,
                                      "read_site": site, "gate_mode": "hard", "gate_latch": str(latch).lower()})
    weight_bytes = validate_kimi31_sidecar_path(path, hidden_size=8, layer_count=93)
    sidecar = Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    assert sidecar.read_site == site and sidecar.gate_latch is latch and sidecar.gate_mode == "hard"
    layer = sidecar.layers[92]
    assert (layer.gate_tau, layer.gate_temp) == ((0.25, 0.5) if gated else (None, None))
    if version == "1":
        assert layer.strength == 1.5
    decl = declare_weights({"weights.steering": sidecar}, components=("weights.steering",), layers=())
    views = {name: value for name, _, value, _, _ in declared_views(decl)}
    expected = {"weights.steering.layers[92]." + k.split(".")[-1]: v.float() for k, v in tensors.items() if v.ndim}
    assert views.keys() == expected.keys()
    assert weight_bytes == sum(t.nbytes for t in views.values())
    for name, value in views.items():
        assert value.dtype == torch.float32 and value.is_contiguous()
        assert torch.equal(value, expected[name])


@pytest.mark.parametrize("metadata,error", [
    ({"format": "other"}, "format"), ({"schema_version": "4"}, "schema_version"),
    ({"format": "flare-runtime-steering-v2", "schema_version": "3"}, "schema_version"),
    ({"read_site": "pre_o_proj"}, "read_site"), ({"read_site": "post_o_proj"}, "read_site"),
    ({"read_site": ""}, "read_site"), ({"gate_mode": "HARD"}, "gate_mode"),
    ({"gate_mode": ""}, "gate_mode"), ({"gate_latch": "1"}, "gate_latch"),
])
def test_header_and_loader_reject_bad_metadata(tmp_path, metadata, error):
    path = tmp_path / "invalid.safetensors"
    save_file(_directions(), path, metadata=metadata)
    with pytest.raises(ValueError, match=error):
        validate_kimi31_sidecar_path(path)
    with pytest.raises(ValueError, match=error):
        Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    with pytest.raises(UsageError, match=error):
        replace(RECIPE.parameters, steering_sidecar=str(path)).validate(ParameterContext(recipe=RECIPE))


@pytest.mark.parametrize("field,value,error", [
    ("basis", None, "basis and strength"), ("strength", None, "basis and strength"),
    ("basis", torch.eye(4, 8), "rank"), ("basis", torch.ones(8), "rank"),
    ("basis", torch.eye(2, 7), "hidden size"), ("basis", torch.eye(2, 8).half(), "FP32 or BF16"),
    ("strength", torch.ones(1), "strength"), ("read_basis", torch.eye(1, 8), "read_basis"),
    ("gate_probe", torch.ones(1, 8), "gate_probe"), ("gate_tau", torch.ones(1), "gate_tau"),
    ("gate_temp", None, "gate_probe, gate_tau and gate_temp"), ("unknown", torch.ones(1), "unexpected"),
])
def test_header_rejects_incomplete_or_misshapen_layers(tmp_path, field, value, error):
    path = tmp_path / "invalid.safetensors"
    tensors = _directions()
    if value is None:
        del tensors[f"layers.11.{field}"]
    else:
        tensors[f"layers.11.{field}"] = value
    save_file(tensors, path)
    with pytest.raises(ValueError, match=error):
        validate_kimi31_sidecar_path(path, hidden_size=8)


def test_layer_and_payload_bounds(tmp_path):
    path = tmp_path / "invalid.safetensors"
    save_file(_directions(93), path)
    with pytest.raises(ValueError, match="outside"):
        validate_kimi31_sidecar_path(path, layer_count=93)
    with pytest.raises(ValueError, match="outside"):
        Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    header["layers.93.basis"]["data_offsets"] = [0, 1]
    bad = json.dumps(header).encode()
    for image in (b"", raw[:7], raw[:-1], raw + b"x", (KIMI31_MAX_HEADER_BYTES + 1).to_bytes(8, "little"),
                  (1).to_bytes(8, "little") + b"\xff", (1).to_bytes(8, "little") + b"{",
                  len(bad).to_bytes(8, "little") + bad + raw[8 + n:]):
        path.write_bytes(image)
        with pytest.raises(ValueError, match="header|data_offsets"):
            validate_kimi31_sidecar_path(path)
        with pytest.raises(ValueError, match="header|data_offsets"):
            Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8, layer_count=94)


@pytest.mark.parametrize("field,value,error", [
    ("basis", torch.eye(2, 8) * 2, "unit-norm"), ("basis", torch.eye(1, 8).repeat(2, 1), "orthogonal"),
    ("basis", torch.diag(torch.tensor([1., 0.])) @ torch.eye(2, 8), "zero basis row"),
    ("gate_probe", torch.ones(8), "unit-norm"), ("gate_tau", torch.tensor(float("inf")), "finite"),
    ("gate_temp", torch.tensor(float("nan")), "finite"), ("gate_temp", torch.tensor(-1.), "positive"),
    ("gate_temp", torch.tensor(0.), "positive"), ("strength", torch.tensor([-0.1, 1.]), "strength"),
    ("strength", torch.tensor(4.01), "strength"), ("strength", torch.tensor(float("nan")), "finite"),
    ("read_basis", torch.full((2, 8), float("nan")), "finite"),
])
def test_bad_late_layer_rejected_before_any_persistent_copy(tmp_path, monkeypatch, field, value, error):
    path = tmp_path / "invalid.safetensors"
    save_file({**_directions(0), **_directions(92), f"layers.92.{field}": value}, path)
    monkeypatch.setattr("ignition.preparation.persistent.persistent_empty",
                        lambda *args, **kwargs: pytest.fail("allocated before all layers passed validation"))
    with pytest.raises(ValueError, match=error):
        Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)


def test_requires_a_direction_with_nonzero_read_and_write(tmp_path):
    path = tmp_path / "profile.safetensors"
    tensors = _directions(0, gated=False, dual=False)
    tensors["layers.0.basis"].zero_()
    tensors["layers.0.strength"].zero_()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="active direction"):
        Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    tensors.update(_directions(1))
    tensors["layers.1.read_basis"].zero_()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="active direction"):
        Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    tensors["layers.1.read_basis"][0, 0] = 1
    save_file(tensors, path)
    sidecar = Kimi31SteeringSidecar.load(path, "cpu", hidden_size=8)
    assert sidecar.gate_latch and sidecar.read_site == "post_attn_res_mix" and sidecar.gate_mode == "soft"


@dataclass(frozen=True)
class _WithoutSidecar(Kimi31Parameters):
    # Remove the field from dataclass iteration to compare the inherited Kimi serializers.
    steering_sidecar: ClassVar[None] = None


def test_default_serialization_matches_a_recipe_without_the_flag():
    params = RECIPE.parameters
    baseline = _WithoutSidecar(**{f.name: getattr(params, f.name) for f in fields(_WithoutSidecar)})
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=16)
    assert params.steering_sidecar is None and steering_sidecar_fingerprint(None) is None
    assert params.manifest_parameters(context) == Kimi3Parameters.manifest_parameters(baseline, context)
    assert params.to_dict(context) == Kimi3Parameters.to_dict(baseline, context)
    assert params.reproduction_args(context) == Kimi3Parameters.reproduction_args(baseline, context)
    assert params.status_parts(context) == Kimi3Parameters.status_parts(baseline, context)


@pytest.mark.parametrize("world", [16, 8], ids=["native-mxfp4-tp16", "exl3-2bit-tp8"])
def test_cli_and_target_weight_identity(tmp_path, world):
    path = tmp_path / "directions.safetensors"
    tensors = _directions(92, KIMI31_DEFAULT_HIDDEN_SIZE)
    save_file(tensors, path)
    checkpoint = RECIPE.checkpoints[0].alias
    flags = ["--expert-scale-compression", "native"]
    if world == 8:
        directory = tmp_path / "exl3"
        _write_exl3_dir(directory)
        manifest = directory / "exl3-manifest.json"
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "rates": {"structure": "uniform", "bits": 2}}))
        checkpoint, flags = str(directory), []
    model = registry.resolve(checkpoint, recipes=(RECIPE,))
    args = parse_args(["export", checkpoint, "--gpus", f"0-{world - 1}", *flags, "--steering-sidecar", str(path)],
                      recipes=(RECIPE,))
    params = preparation.resolve_parameters(model, args, world_size=world)
    context = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, world_size=world, defaults=RECIPE.parameters)
    assert params.expert_scale_compression.encoding is None
    assert params.to_dict(context)["steering_sidecar"] == str(path)
    repro = params.reproduction_args(context)
    assert repro[repro.index("--steering-sidecar") + 1] == str(path)
    assert any(path.name in part for part in params.status_parts(context))

    def digest(parameters):
        entries = {k: v for k, scope, v in parameters.manifest_parameters(context) if scope == ParameterScope.TARGET_WEIGHT}
        return entries["kimi31.steering_sidecar_sha256"]

    first = digest(params)
    assert first == hashlib.sha256(path.read_bytes()).hexdigest() == steering_sidecar_fingerprint(path)
    sidecar = Kimi31SteeringSidecar.load(path, "cpu")
    weights = ModelWeights(None, None, None, None, None, None, (), None, 0, steering=sidecar)
    weights.verify_steering(params.expected_steering_sha256)
    unsteered = replace(params, steering_sidecar=None)
    extra = params.adjust_weights_bytes(0, context) - unsteered.adjust_weights_bytes(0, context)
    assert extra == sum(t.numel() * 4 for t in tensors.values() if t.ndim)
    tensors["layers.92.strength"][0] = 1.5
    save_file(tensors, path)
    rank_params = replace(params, tensor_parallel=world, compiled_forwards=True)
    assert digest(rank_params) == first
    changed = replace(weights, steering=Kimi31SteeringSidecar.load(path, "cpu"))
    with pytest.raises(ValueError, match="SHA-256"):
        changed.verify_steering(rank_params.expected_steering_sha256)
    fresh = preparation.resolve_parameters(model, args, world_size=world)
    assert digest(fresh) == changed.steering.sha256.hex() != first
    path.unlink()
    with pytest.raises(UsageError, match="--steering-sidecar"):
        params.validate(context)
    with pytest.raises(UsageError, match="non-empty"):
        replace(params, steering_sidecar=" ").validate(context)


@pytest.mark.parametrize("index,width,error", [(93, 7168, "outside"), (92, 8, "hidden size")])
def test_cli_rejects_incompatible_target_geometry(tmp_path, index, width, error):
    path = tmp_path / "directions.safetensors"
    save_file(_directions(index, width), path)
    with pytest.raises(UsageError, match=error):
        replace(RECIPE.parameters, steering_sidecar=str(path)).validate(ParameterContext(recipe=RECIPE))


@pytest.mark.parametrize("maximum", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_maximum_does_not_partially_bind_inputs(maximum):
    inputs = {"prefill": {}, "decode": {}}
    with pytest.raises(ValueError, match="maximum"):
        bind_steering_contract(inputs, enabled=True, maximum=maximum)
    assert inputs == {"prefill": {}, "decode": {}}


@pytest.mark.parametrize("enabled", [False, True])
def test_scale_contract_covers_text_forwards_only(enabled):
    inputs = BatchInputs.allocate(64, 2, "cpu", capacity=4, steering=enabled)
    buffers = inputs.buffers()
    row = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    forward = (*buffers, "sampling_grammar_mask")
    resume = (*row, *((STEERING_BUFFER,) if enabled else ()), "sampling_grammar_mask")
    signatures = {
        "prefill": GraphSignature("prefill", 1, 64, forward),
        "terminal_prefill": GraphSignature("terminal_prefill", 1, 64, forward),
        "scored_prefill": GraphSignature("scored_prefill", 1, 64, (*forward, "prompt_target_tokens")),
        "decode": GraphSignature("decode", 4, 1, forward),
        "speculative": GraphSignature("speculative", 4, 3, forward, speculation_enabled=True),
        "mixed": GraphSignature("mixed", 4, 1, (*forward, "prefill_row"), speculation_enabled=False, prefill_capacity=64),
        "resume": GraphSignature("resume", 4, 1, resume),
        "vision": GraphSignature("vision", 1, 64, ("vision_patches",)),
        **{kind: GraphSignature(kind, 4, 1, row) for kind in ("init", "restore", "snapshot")},
    }
    pool = SimpleNamespace(pages={}, layout=SimpleNamespace(row_bytes=64,
                           region=lambda name: SimpleNamespace(offset=0, nbytes=8)))
    prepared = contract.prepare(signatures, buffers, pool, vocabulary=163840, steering=enabled)
    if enabled:
        assert prepared["core_parameters"] == [
            {"name": "calibration_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 2.5}},
        ]
        assert buffers[STEERING_BUFFER].shape == (4,) and buffers[STEERING_BUFFER].dtype == torch.float32
    else:
        assert prepared == contract.prepare(signatures, buffers, pool, vocabulary=163840)
        assert "core_parameters" not in prepared and STEERING_BUFFER not in buffers
    bound = set()
    for graph in prepared["graphs"]:
        bindings = [b for b in graph["inputs"] if b["buffer"] == STEERING_BUFFER]
        if bindings:
            assert len(bindings) == 1
            binding = bindings[0]
            assert binding["source"] == p.CORE_PARAMETER and binding["indexing"] == p.SUBMISSION_ROW
            assert binding["parameter"] == "calibration_scale"
            bound.add(graph["graph"])
    assert bound == (set(signatures) - {"vision", "init", "restore", "snapshot"} if enabled else set())


def _layer(width, device="cpu"):
    write, read, probe = torch.eye(3, width, device=device)
    return Kimi31LayerSteering(write[None], 1.0, read[None], probe, 0.0, 0.125)


def _same_bits(actual, expected):
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.parametrize("latch", [False, True])
def test_probe_scale_and_projection_fullgraph_cpu(latch):
    layer = _layer(8)
    x = torch.tensor([[1, 2, -1, 0, 1, 2, 0, 3], [2, 1, 0, 3, 2, 1, 1, 0], [1, 3, 1, 0, 2, 0, 1, 2]],
                     dtype=torch.bfloat16)
    scale = torch.tensor([[2.5], [0.25], [1.]])
    previous = torch.tensor([[0.75], [0.1], [0.0]])
    local = torch.sigmoid(x[:, 2:3].float() / 0.125)
    expected_gate = torch.maximum(local, previous) if latch else local
    gate, state = compute_layer_gate(x, layer, previous, latch=latch)
    assert torch.equal(gate, expected_gate)
    assert torch.equal(state, expected_gate if latch else previous)
    assert torch.equal(effective_layer_scale(scale[:, 0], gate), (scale * expected_gate)[:, 0])
    expected = x.float()
    expected[:, :1] -= expected[:, 1:2] * (scale * expected_gate)
    compiled = torch.compile(steer_residual, fullgraph=True, backend="eager")
    actual, updated = compiled(x, layer, scale, previous, latch=latch)
    _same_bits(actual, expected.bfloat16())
    assert torch.equal(updated, state)
    bypass, retained = steer_residual(x, None, None, updated)
    assert bypass is x and retained is updated
    ungated = Kimi31LayerSteering(layer.basis, 1.0, layer.read_basis)
    actual, carried = steer_residual(x.clone(), ungated, scale, updated, latch=latch, inplace=True)
    reference = x.float()
    reference[:, :1] -= reference[:, 1:2] * (scale * state if latch else scale)
    _same_bits(actual, reference.bfloat16())
    assert carried is updated


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_normalized_probe_and_two_roundings_fullgraph_cpu(mode):
    raw = torch.ones(4, 8, dtype=torch.bfloat16)
    raw[:, 0] = 1.375
    raw[:, 2] = torch.tensor([1., 1., -1., 1.])
    raw *= torch.tensor([[0.125], [32.], [4.], [2.]])
    layer = replace(_layer(8), gate_tau=0.75)
    scales = torch.tensor([[1.], [1.], [1.], [0.]])
    norm = torch.linspace(0.25, 1.5, 8).bfloat16()
    # A disabled row must select the reducer output, not a recomputed normalization.
    original = torch.full_like(raw, -2.)
    original[3, :2] = torch.tensor([0x8000, 0x7F81], dtype=torch.uint16).view(torch.bfloat16)
    eps, output_eps = 1.e-5, 0.125
    p = raw[:, 2:3].float() / (raw.float().square().mean(1, keepdim=True) + eps).sqrt()
    gate = (p >= 0.75).float() if mode == "hard" else torch.sigmoid((p - 0.75) / 0.125)
    scale = gate * scales
    mixed = raw.float()
    mixed[:, :1] -= scale * mixed[:, 1:2]
    mixed = mixed.bfloat16()
    x = mixed.float()
    normalized = (x * (x.square().mean(1, keepdim=True) + output_eps).rsqrt()).bfloat16()
    expected = torch.where(scale != 0, (normalized.float() * norm.float()).bfloat16(), original)
    compiled = torch.compile(steer_attnres_mixture, backend="eager", fullgraph=True)
    out, tap, state = compiled(raw, original, norm, eps=eps, output_eps=output_eps, steering=layer,
                               token_scale=scales, gate_mode=mode)
    torch.testing.assert_close(state, gate)
    _same_bits(out, expected)
    _same_bits(tap, mixed)


def test_hard_gate_is_inclusive_and_latches_only_within_each_token():
    layer = _layer(8)
    rows = torch.ones(4, 8, dtype=torch.bfloat16)
    rows[:, 2] = torch.tensor([-1., 0., -1., 1.])
    local, state = compute_layer_gate(rows, layer, None, latch=True, gate_mode="hard", normalize_eps=1e-5)
    assert torch.equal(local, torch.tensor([[0.], [1.], [0.], [1.]]))
    rows[:, 2] = torch.tensor([-1., -1., 1., -1.])
    latched, state = compute_layer_gate(rows, layer, state, latch=True, gate_mode="hard", normalize_eps=1e-5)
    assert torch.equal(latched, torch.tensor([[0.], [1.], [1.], [1.]]))
    ungated = Kimi31LayerSteering(layer.basis, 1.)
    assert compute_layer_gate(rows, ungated, state, latch=True)[0] is state
    assert compute_layer_gate(rows, ungated, state, latch=False)[0] is None
    with pytest.raises(ValueError, match="gate_mode"):
        compute_layer_gate(rows, layer, state, latch=False, gate_mode="unknown")
    with pytest.raises(ValueError, match="shape"):
        compute_layer_gate(rows, layer, state[:, 0], latch=True)


def test_packed_scales_preserve_inactive_rows_and_disabled_nan_payloads():
    meta = Metadata.allocate(5, 2, 1, "cpu", steering=True)
    meta.set(torch.tensor([0, 5]), torch.tensor([2, 1]), torch.tensor([1, 2]), torch.tensor([[0], [1]]),
             torch.arange(6).reshape(2, 3), torch.tensor([2]), steering_scales=torch.tensor([-0., 2.]))
    assert torch.equal(meta.steering_scale[:, 0], torch.tensor([0., 0., 2., 0., 0.]))
    x = torch.ones(5, 8, dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([0x8000, 0x7F81], dtype=torch.uint16).view(torch.bfloat16)
    layer = _layer(8)
    actual, gate = steer_residual(x, layer, meta.steering_scale)
    effective = effective_layer_scale(meta.steering_scale, gate)
    assert torch.isnan(gate[0]) and effective[0] == 0 and torch.signbit(effective[0])
    disabled = meta.steering_scale[:, 0] == 0
    _same_bits(actual[disabled], x[disabled])
    assert actual[2, 0] == -1


def test_missing_metadata_rejected_before_decoder_or_residual_mutation():
    layer = _layer(8)
    decoder = object.__new__(PreparedDecoder)
    decoder.weights = SimpleNamespace(config=SimpleNamespace(text={}), steering=Kimi31SteeringSidecar({0: layer}, bytes(32)))
    with pytest.raises(ValueError, match="steering_scale"):
        decoder(Metadata.allocate(1, 1, 1, "cpu"))
    prefix = torch.ones(1, 8, dtype=torch.bfloat16)
    stream = ResidualStream(prefix, torch.zeros(1, 1, 8, dtype=prefix.dtype), torch.empty_like(prefix))
    with pytest.raises(ValueError, match="token_scale"):
        stream.mix(prefix, ADD, sources=0, write=0, score=prefix[0], norm=prefix[0], eps=1e-5, output_eps=1e-5,
                   steering=layer)
    assert (stream.prefix == 1).all() and (stream.blocks == 0).all()


def _interpret_mix(monkeypatch):
    # The interpreter patches builtins in modules visible to the kernel. The
    # standard reductions and zeros are themselves JIT functions using tl.core.
    monkeypatch.setattr(residual, "tl_core", residual.tl.core, raising=False)
    for name in ("zeros", "sum", "max"):
        monkeypatch.setattr(residual.tl, name, getattr(residual.tl, name).fn)
    monkeypatch.setattr(residual, "_mix", InterpretedFunction(residual._mix.fn))


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=CUDA)])
def mix_device(request, monkeypatch):
    if request.param == "cpu":
        _interpret_mix(monkeypatch)
    return request.param


def _stream(prefix, blocks):
    return ResidualStream(prefix.clone(), blocks.clone(), torch.empty_like(prefix))


@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
@pytest.mark.parametrize("mode", [REPLACE, ADD, KEEP])
def test_zero_scale_preserves_every_attnres_destination(mix_device, mode, tmp_path, site):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    path = tmp_path / "gated.safetensors"
    save_file(_directions(width=width), path, metadata={"schema_version": "3"})
    layer = Kimi31SteeringSidecar.load(path, mix_device, hidden_size=width).layers[11]
    gen = torch.Generator(device=mix_device).manual_seed(31)
    prefix, delta, block = torch.randn(3, 4, width, generator=gen, device=mix_device, dtype=torch.bfloat16).unbind()
    if mix_device == "cpu" and site == "post_mlp_residual" and mode == ADD:
        # The Triton interpreter truncates the commit path's FP32 to BF16 add instead of rounding.
        prefix.mul_(8).round_().div_(8)
        delta.mul_(8).round_().div_(8)
    blocks = torch.stack((block, torch.zeros_like(block)), dim=1)
    args = dict(sources=1, write=1, score=block[0].float() * 0.01, norm=block[1], eps=1e-5, output_eps=1e-5)
    plain, steered = _stream(prefix, blocks), _stream(prefix, blocks)
    tap, tap_ref = torch.empty_like(prefix), torch.empty_like(prefix)
    ref = plain.mix(delta, mode, mixture=tap_ref, **args)
    out, gate = steered.mix(delta, mode, mixture=tap, steering=layer, return_gate_state=True,
                            token_scale=torch.zeros(4, 1, device=mix_device), read_site=site, **args)
    assert gate.shape == (4, 1)
    _same_bits(steered.prefix, plain.prefix)
    _same_bits(steered.blocks, plain.blocks)
    _same_bits(tap, tap_ref)
    _same_bits(out, ref)


@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
def test_hard_gate_selects_original_rows_at_full_scale(mix_device, site):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    rng = torch.Generator(device=mix_device).manual_seed(523)
    x, block = torch.randn(2, 4, width, device=mix_device, generator=rng).bfloat16()
    x[:, 1] = block[:, 1] = 2
    x[:, 2] = block[:, 2] = torch.tensor([-1., 1., 1., -1.], device=mix_device)
    history = torch.stack((block, torch.zeros_like(x)), dim=1)
    plain, stream = _stream(x, history), _stream(x, history)
    original, tap = torch.empty_like(x), torch.empty_like(x)
    args = dict(sources=1, write=1, score=block[0].float() * 0.01, norm=x[1], eps=1e-5, output_eps=0.0625)
    ref = plain.mix(x, REPLACE, mixture=original, **args)
    out, gate = stream.mix(x, REPLACE, mixture=tap, read_site=site, steering=_layer(width, mix_device),
                           token_scale=torch.tensor([[1.], [1.], [0.], [1.]], device=mix_device),
                           gate_mode="hard", return_gate_state=True, **args)
    assert torch.equal(gate[:, 0], torch.tensor([0., 1., 1., 0.], device=mix_device))
    for actual, expected in ((out, ref), (tap, original), (stream.prefix, plain.prefix), (stream.blocks, plain.blocks)):
        _same_bits(actual[[0, 2, 3]], expected[[0, 2, 3]])
    assert tap[1, 0] != original[1, 0] and out[1, 0] != ref[1, 0]
    if site == "post_attn_res_mix":
        _same_bits(stream.prefix, plain.prefix)
        _same_bits(stream.blocks, plain.blocks)
        _same_bits(tap[1, 0], (original[1, 0].float() - 2).bfloat16())
    else:
        _same_bits(stream.blocks[1, 1, 0], (x[1, 0].float() - 2).bfloat16())


def test_mixture_scale_is_linear_across_a_full_raw_block(mix_device):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    update = torch.ones(4, width, dtype=torch.bfloat16, device=mix_device)
    stream = _stream(update, torch.stack((update, torch.zeros_like(update)), dim=1))
    layer = Kimi31LayerSteering(torch.eye(1, width, device=mix_device), 1.)
    scales = torch.tensor([[0.], [1.], [2.], [2.5]], device=mix_device)
    tap = torch.empty_like(update)
    args = dict(sources=1, score=torch.zeros(width, device=mix_device), norm=update[0], eps=1e-5, output_eps=1e-5)
    for index in range(12):
        stream.mix(update, REPLACE if index == 0 else ADD, write=-1, **args)
        stream.mix(update, ADD, write=1 if index == 11 else -1, steering=layer, token_scale=scales,
                   mixture=tap, **args)
        # Equal scores mix the embedding with 2 * (index + 1) unprojected updates.
        expected = torch.full_like(tap, index + 1.5)
        expected[:, 0] *= 1 - scales[:, 0]
        _same_bits(tap, expected)
        _same_bits(stream.prefix, update * (2 * (index + 1)))
    _same_bits(stream.blocks[:, 0], update)
    _same_bits(stream.blocks[:, 1], update * 24)


def test_committed_block_drives_downstream_attnres(mix_device):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    axes = torch.eye(4, width, device=mix_device)
    prefix, delta, history, following = (axes.bfloat16() * 3).unsqueeze(1)
    blocks = torch.stack((history, torch.zeros_like(history)), dim=1)
    stream = _stream(prefix, blocks)
    norm = torch.ones_like(prefix[0])
    score = -axes[0]
    layer = Kimi31LayerSteering(axes[:1], 1.0)
    tap = torch.empty_like(delta)
    stream.mix(delta, ADD, sources=1, write=1, score=score, norm=norm, eps=1e-5, output_eps=1e-5,
               steering=layer, token_scale=torch.ones(1, 1, device=mix_device), mixture=tap, read_site="post_mlp_residual")
    current = (prefix.float() + delta.float()).bfloat16()
    expected = (current.float() - (current.float() @ layer.basis.T) @ layer.basis).bfloat16()
    _same_bits(stream.prefix, expected)
    _same_bits(stream.blocks[:, 1], expected)
    _same_bits(tap, ((history.float() + expected.float()) / 2).bfloat16())

    # Replace the running sum so only the committed block can carry the correction.
    output_eps = 1e-5 if mix_device == "cuda" else 1.0 - 3.0 / width
    out = stream.mix(following, REPLACE, sources=2, write=-1, score=score, norm=norm,
                     eps=1e-5, output_eps=output_eps, mixture=tap)
    values = torch.stack((history, expected, following), dim=1).float()
    logits = (values @ score) * torch.rsqrt(values.square().mean(-1) + 1e-5)
    mixed = (logits.softmax(-1).unsqueeze(-1) * values).sum(1).bfloat16()
    normalized = (mixed.float() * torch.rsqrt(mixed.float().square().mean(-1, keepdim=True) + output_eps)).bfloat16()
    _same_bits(tap, mixed)
    _same_bits(out, (normalized.float() * norm.float()).bfloat16())
    unsteered = _stream(prefix, blocks)
    unsteered.mix(delta, ADD, sources=1, write=1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)
    control = unsteered.mix(following, REPLACE, sources=2, write=-1, score=score, norm=norm,
                            eps=1e-5, output_eps=output_eps)
    assert not torch.equal(out, control)


def test_dual_read_gate_and_latched_ungated_layer(mix_device):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    layer = _layer(width, mix_device)
    source = torch.ones(3, width, device=mix_device, dtype=torch.bfloat16)
    source[:, 1] = 2
    source[:, 2] = torch.tensor([-8., 8., 8.], device=mix_device)
    scale = torch.tensor([[1.], [1.], [0.]], device=mix_device)
    stream = _stream(source, source[:, None])
    args = dict(sources=0, write=-1, score=source[0].float(), norm=source[0], eps=1e-5, output_eps=1e-5,
                token_scale=scale, return_gate_state=True, read_site="post_mlp_residual")
    _, gate = stream.mix(source, REPLACE, steering=layer, **args)
    expected = source.clone()
    expected[1, 0] = -1
    _same_bits(stream.prefix, expected)
    assert gate[0] < 1e-6 and gate[1] > 1 - 1e-6
    _, carried = stream.mix(None, KEEP, gate_state=gate, **args)
    downstream = Kimi31LayerSteering(layer.basis, 0.5, layer.read_basis)
    _, state = stream.mix(source, REPLACE, steering=downstream, gate_state=carried, gate_latch=True, **args)
    expected[1, 0] = 0
    _same_bits(stream.prefix, expected)
    assert torch.equal(state, gate)
    stream.mix(source, REPLACE, steering=downstream, gate_state=gate, gate_latch=False, **args)
    expected[0, 0] = 0
    _same_bits(stream.prefix, expected)


def test_fused_choice_reduces_before_steering_and_preserves_unsteered_dispatch(mix_device):
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    source = torch.ones(2, width, dtype=torch.bfloat16, device=mix_device)
    shared = source * 2
    scale = torch.tensor([[0.], [1.]], device=mix_device)
    state = torch.ones_like(scale)
    options = dict(sources=1, write=1, score=source[0].float() * 0.01, norm=source[0], eps=1e-5, output_eps=1e-5)
    calls = []

    class Reduction:
        fused = True

        def fused_mix(self, stream, delta, *, addend, **kwargs):
            calls.append("fused")
            return stream.mix((delta + addend) * 2, ADD, sources=1, write=1, **kwargs)

        def sum(self, delta):
            calls.append("sum")
            return delta * 2

    for site in (None, "post_attn_res_mix", "post_mlp_residual"):
        layer = None if site is None else _layer(width, mix_device)
        stream = _stream(source, source[:, None].expand(-1, 2, -1))
        ref = _stream(stream.prefix, stream.blocks)
        tap, tap_ref = torch.empty_like(source), torch.empty_like(source)
        actual, carried = stream.mix(source, ADD, steering=layer, token_scale=scale, gate_state=state,
                                     return_gate_state=True, addend=shared, reduction_choice=Reduction(),
                                     mixture=tap, read_site=site, **options)
        expected = ref.mix((source + shared) * 2, ADD, steering=layer, token_scale=scale, gate_state=state,
                           mixture=tap_ref, read_site=site, **options)
        assert torch.equal(carried, state)
        _same_bits(stream.prefix, ref.prefix)
        _same_bits(stream.blocks, ref.blocks)
        _same_bits(tap, tap_ref)
        _same_bits(actual, expected)
        assert stream.prefix[1, 0] == (0 if site == "post_mlp_residual" else 7)
    assert calls == ["fused", "fused", "sum"]


def _fused_mix_rank(rank, world, root):
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce, create_all_reduce_runtime
    from hyperflare_recipes.recipes.kimi3.row_reductions import RowGeometry, RowReductionTuning, _ReductionFixture

    for name, value in RECIPE.b12x_environment.items():
        os.environ.setdefault(name, value)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(minutes=10))
    coordinator = CollectivePreparation(dist.group.WORLD)
    owner = create_all_reduce_runtime(dist.group.WORLD, device, max_tokens=32, hidden_size=7168,
                                      algorithm_override="island_rs",
                                      hierarchical_deferred_consumption=True, hierarchical_threads=256)
    try:
        with RecordedPreparationSession(device=device, checkpoint="kimi-attnres-steering", workload_schema="kimi3",
                                        numerical_policy="default", coordinator=coordinator, compile_workers=world) as session:
            session.cache_dir = root / "cache"
            catalog = RowReductionTuning(coordinator, device, 1e-5, root / "forwards")
            source = torch.empty(4, 7168, dtype=torch.bfloat16, device=device)
            reduction = PreparedChunkedAllReduce(source, torch.empty_like(source), runtime=owner, session=session,
                                                coordinator=coordinator, name="mlp.reduce").functional(session=session)
            spec = RowGeometry(7168, sources=7, write=7, mode=ADD, blocks=8, taps=5, addend=True)
            choice = catalog.register(reduction, spec)
            session.tune()
            # Bind the native peer layout and exercise the fused candidate independent of timing noise.
            assert list(catalog.groups()) and choice.layout is not None
            choice.fused = True
            fixture = _ReductionFixture(choice, 1e-5, defer_patterns=True)
            args = dict(sources=7, write=7, norm=fixture.norm, score=fixture.score, eps=1e-5, output_eps=1e-5,
                        addend=fixture.addend, reduction_choice=choice)
            layer = _layer(7168, device)
            for tap in (None, fixture.tap):
                plain = _stream(fixture.prefix, fixture.blocks)
                ref = plain.mix(fixture.source, ADD, mixture=tap, **args)
                ref_tap = None if tap is None else tap.clone()
                for scale, tau in ((0., 0.), (1., 100.)):
                    stream = _stream(fixture.prefix, fixture.blocks)
                    if tap is not None:
                        tap.fill_(float("nan"))
                    out = stream.mix(fixture.source, ADD, mixture=tap, steering=replace(layer, gate_tau=tau),
                                     token_scale=torch.full((4, 1), scale, device=device), gate_mode="hard", **args)
                    for actual, expected in ((out, ref), (stream.prefix, plain.prefix), (stream.blocks, plain.blocks)):
                        _same_bits(actual, expected)
                    if tap is not None:
                        _same_bits(tap, ref_tap)
    finally:
        torch.cuda.synchronize(device)
        owner.close()
        dist.destroy_process_group()


@CUDA
@pytest.mark.parametrize("world", [8, 16])
def test_native_fused_mixture_preserves_zero_and_hard_closed_bits(tmp_path, world):
    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1" or torch.cuda.device_count() < world:
        pytest.skip(f"requires FLARE_RUN_TP_CUDA_TESTS=1 and {world} peer-accessible SM120 GPUs")
    torch.multiprocessing.spawn(_fused_mix_rank, args=(world, tmp_path), nprocs=world, join=True)


class _RowTransfer:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, *args, **kwargs):
        return self.transform(*args)

    def start(self, *args, **kwargs):
        return SimpleNamespace(output=self(*args))

    def finish(self, pending, dependency):
        return pending.output


def _decoder(device, route="serial", *, count=3, size=2, taps=(1, 2), auxiliary="prefix", subchunks=2):
    """Use unit branch updates to make each decoder boundary independently observable."""
    tokens, width = 8, KIMI31_DEFAULT_HIDDEN_SIZE if device == "cuda" else 16
    shard = 2 // subchunks
    rows = torch.arange(tokens, device=device).view(-1, 2, shard)[:, 1].reshape(-1)
    embedded = torch.ones(tokens, width, dtype=torch.bfloat16, device=device)
    embedded[[1, 7], 2] = -1
    metadata = Metadata.allocate(tokens, 1, 1, device, samples=len(rows), steering=True)
    metadata.sample_indices.copy_(rows)
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], device=device))
    metadata.query_start_loc[1] = tokens
    metadata.steering_scale[:, 0] = torch.tensor([0., 1., 0., 1., 0., 1.5, 0., 2.], device=device)
    norm, score = torch.ones_like(embedded[0]), torch.zeros(width, device=device)
    weights = dict(attention_res_score=score, input_layernorm=norm, mlp_res_score=score, post_attention_layernorm=norm)

    class Attention:
        def __init__(self, index):
            self.index = index

        def __call__(self, x, metadata, records=None):
            return x.sign() if self.index == 0 else torch.ones_like(x)

        run_core = __call__
        project_input_chunk = project_output_chunk = staticmethod(torch.clone)

    class UnitMLP(PreparedMLP):
        def __call__(self, x):
            return torch.ones_like(x)

    # Rank one owns the second contiguous shard of each reduction. Only those rows are sampled.
    rs = (_RowTransfer(lambda x: x[shard:].clone()),) * (2 * subchunks)
    ag = (_RowTransfer(lambda x: x.repeat(2, 1)),) * (2 * subchunks)
    reduction = _RowTransfer(torch.clone)
    reduction.parts = (_RowTransfer(torch.clone),) * (2 * subchunks)
    dec = object.__new__(PreparedDecoder)
    dec.weights = SimpleNamespace(config=SimpleNamespace(text={"attn_res_block_size": size, "rms_norm_eps": 1e-5},
                                  layers=("kda",) * count), shard=SimpleNamespace(world_size=2), steering=None,
                                  output_res_score=score, norm=norm)
    dec.tokens, dec.hidden, dec.sequences, dec.verification_columns = tokens, width, 1, 1
    dec.vision_state = dec.shared_index_type = dec.replay = dec.scoring = dec.row_mixes = None
    dec.auxiliary_layers, dec.auxiliary_stream, dec.residual_blocks = taps, auxiliary, -(-count // size)
    dec.compact_head = False
    dec.embedding = SimpleNamespace(lookup=lambda ids, num_rows: embedded, gather=torch.clone)
    dec.head = torch.clone
    dec.pipeline_chunk, dec.reduce_step, dec.subchunks = 4, 2 * shard, subchunks
    dec.row_shard_prefill = route == "row_shard"
    dec.shard_rows, dec.final_gather = rows.chunk(2), ag[0]
    dec.layers = [(weights, Attention(i), object.__new__(UnitMLP), reduction,
                   reduction.parts if route == "concurrent" else None, (rs, ag, rs, ag) if dec.row_shard_prefill else None)
                  for i in range(count)]
    return dec, metadata, embedded


@pytest.mark.parametrize("route", ["serial", "concurrent", "row_shard"])
def test_decoder_routes_packed_rows_to_the_previous_mlp_and_last_layer(mix_device, route):
    dec, metadata, embedded = _decoder(mix_device, route)
    rows, norm, score = metadata.sample_indices, dec.weights.norm, dec.weights.output_res_score
    first = replace(_layer(dec.hidden, mix_device), gate_tau=1., gate_temp=0.01)
    last = Kimi31LayerSteering(first.basis, 0.5, first.read_basis)
    dec.weights.steering = Kimi31SteeringSidecar({0: first, 2: last}, bytes(32), read_site="post_mlp_residual")
    sampled, _, taps, _ = dec(metadata)
    scale = metadata.steering_scale[rows, 0] * (embedded[rows, 2] > 0)
    first_sum = embedded[rows] + 1
    first_sum[:, 0] -= 2 * scale
    committed = first_sum + 2
    _same_bits(taps[rows], torch.cat((first_sum, committed), dim=1))
    final = torch.full_like(first_sum, 2)
    final[:, 0] -= scale
    reference = _stream(final, torch.stack((embedded[rows], committed), dim=1))
    expected = reference.mix(None, KEEP, sources=2, write=-1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)
    _same_bits(sampled, expected)


@pytest.mark.parametrize("route", ["serial", "concurrent", "row_shard"])
def test_mixture_decoder_steers_only_selected_mlp_boundaries(mix_device, route):
    dec, meta, _ = _decoder(mix_device, route, auxiliary="attn_res")
    rows = meta.sample_indices
    plain, _, raw, _ = dec(meta)
    layer = replace(_layer(dec.hidden, mix_device), gate_tau=0.25)
    final = Kimi31LayerSteering(layer.basis, 1., layer.read_basis)
    dec.weights.steering = Kimi31SteeringSidecar({0: layer, 2: final}, bytes(32), gate_mode="hard")
    sampled, _, taps, _ = dec(meta)
    first, second = taps[rows].chunk(2, dim=1)
    raw_first, raw_second = raw[rows].chunk(2, dim=1)
    expected = raw_first.clone()
    expected[:, 0] -= raw_first[:, 1] * meta.steering_scale[rows, 0] * (raw_first[:, 2] > 0)
    _same_bits(first, expected)
    _same_bits(second, raw_second)
    _same_bits(sampled[[0, 3]], plain[[0, 3]])
    assert sampled[1, 0] == 0 and sampled[2, 0] < 0
    dec.auxiliary_stream = "prefix"
    sums = dec(meta)[2]
    dec.weights.steering = None
    _same_bits(sums, dec(meta)[2])


def test_windowed_dspark_taps_and_final_mix_follow_all_five_tail_boundaries(mix_device):
    layers = (75, 79, 83, 87, 91)
    dec, meta, _ = _decoder(mix_device, count=93, size=12, taps=tuple(i + 1 for i in layers), auxiliary="attn_res")
    meta.steering_scale[5] = 0
    plain, _, raw, _ = dec(meta)
    direction = Kimi31LayerSteering(torch.eye(1, dec.hidden, device=mix_device), 1.)
    dec.weights.steering = Kimi31SteeringSidecar(dict.fromkeys((*layers, 92), direction), bytes(32))
    sampled, _, taps, _ = dec(meta)
    _same_bits(taps[5], raw[5])
    _same_bits(sampled[2], plain[2])
    assert torch.all(raw[3, ::dec.hidden] != 0) and plain[1, 0] != 0
    assert torch.all(taps[3, ::dec.hidden] == 0) and sampled[1, 0] == 0
    _same_bits(taps[3].view(5, -1)[:, 1:], raw[3].view(5, -1)[:, 1:])


@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
def test_serial_gate_splits_across_chunks_and_rejoins_at_output(mix_device, site):
    dec, meta, _ = _decoder(mix_device, count=4, taps=(1, 2, 3), auxiliary="attn_res")
    probe = replace(_layer(dec.hidden, mix_device), gate_tau=0.25)
    inherited = Kimi31LayerSteering(probe.basis, 0.5, probe.read_basis)
    dec.weights.steering = Kimi31SteeringSidecar({0: probe, 1: inherited, 3: inherited}, bytes(32),
                                                read_site=site, gate_mode="hard")
    reference, _, taps, _ = dec(meta)
    for index in (2, 3):
        w, att, mlp, reduce, _, ops = dec.layers[index]
        dec.layers[index] = (w, att, mlp, reduce, reduce.parts, ops)
    sampled, _, actual, _ = dec(meta)
    _same_bits(actual, taps)
    _same_bits(sampled, reference)
    dec.weights.steering = None
    plain, _, raw, _ = dec(meta)
    _same_bits(sampled[[0, 3]], plain[[0, 3]])
    assert torch.all(sampled[1:3, 0] != plain[1:3, 0])
    assert torch.all(actual[[3, 5], dec.hidden] != raw[[3, 5], dec.hidden])


def _latent_layers(dec, device, monkeypatch):
    """Run PreparedLatentMoE with a signed unit routed branch and distinct shared values per layer."""
    if device == "cpu":
        monkeypatch.setattr(pointwise, "tl_core", pointwise.tl.core, raising=False)
        for name in ("_rms_norm", "_rms_norm_rows", "_scale_columns"):
            monkeypatch.setattr(pointwise, name, InterpretedFunction(getattr(pointwise, name).fn))

    class Shared:
        concurrent = False

        def __init__(self, value):
            self.value = value

        def __call__(self, x):
            return torch.full_like(x, self.value)

    for i in range(1, len(dec.layers)):
        w, attention, _, reduce, concurrent, ops = dec.layers[i]
        attention.index = 0  # Carry the sign of the normalized input into the next residual update.
        mlp = object.__new__(PreparedLatentMoE)
        mlp.shared = Shared(i)
        mlp.concurrent_down = mlp.route_gather = mlp.row_norm = None
        mlp.pipelined = mlp.split_moe = dec.row_shard_prefill
        mlp.down, mlp.router_projection, mlp.up = torch.clone, torch.sign, torch.sign
        mlp.prefill_route_gather = _RowTransfer(lambda down, logits: (down, logits))
        mlp.router = lambda logits, **kw: SimpleNamespace(ids=logits.argmax(-1), weights=logits.abs())
        mlp.experts = lambda latent, ids, weights: latent * weights
        mlp.expert_reduce = mlp.concurrent_expert_rs = mlp.expert_a2a = _RowTransfer(torch.clone)
        mlp.expert_rs = _RowTransfer(torch.clone)
        mlp.latent_width, mlp.world, mlp.latent_begin = dec.hidden, 1, None
        mlp.latent_norm, mlp.eps = dec.weights.norm, 1e-5
        dec.layers[i] = (w, attention, mlp, reduce, concurrent, ops)


@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
def test_row_mixes_consume_each_latent_shared_addend_once(mix_device, monkeypatch, site):
    from hyperflare_recipes.recipes.kimi3.row_reductions import hidden_row_choices

    dec, meta, _ = _decoder(mix_device, count=4, taps=(2, 3), auxiliary="attn_res")
    _latent_layers(dec, mix_device, monkeypatch)
    layer = Kimi31LayerSteering(torch.eye(1, dec.hidden, device=mix_device), 1.)
    dec.weights.steering = Kimi31SteeringSidecar({2: layer, 3: layer}, bytes(32), read_site=site)
    reference, _, taps, _ = dec(meta)
    addends = []

    class LocalReduction:
        fused = True

        def __init__(self, spec):
            self.spec = spec

        def sum(self, delta):
            return delta.clone()

        def fused_mix(self, stream, delta, *, addend, **kwargs):
            if addend is not None:
                addends.append(addend)
                delta = delta + addend
            return stream.mix(delta, self.spec.mode, sources=self.spec.sources, write=self.spec.write, **kwargs)

    catalog = SimpleNamespace(register=lambda reduction, geometry: LocalReduction(geometry))
    dec.row_mixes = hidden_row_choices(catalog, [entry[:4] for entry in dec.layers], 2, dec.auxiliary_layers,
                                       dec.residual_blocks, rows=dec.tokens)
    sampled, _, actual, _ = dec(meta)
    _same_bits(actual, taps)
    _same_bits(sampled, reference)
    # The first MoE is unsteered. Commit-time steering consumes the other shared branches before reduction.
    expected = (1, 2, 3) if site == "post_attn_res_mix" else (1,)
    for value, branch in zip(expected, addends, strict=True):
        _same_bits(branch, torch.full_like(branch, value))


@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
@pytest.mark.parametrize("aux_stream", [False, True])
def test_split_kda_single_chunk_steers_both_precomputed_halves(mix_device, monkeypatch, site, aux_stream):
    if aux_stream and mix_device == "cpu":
        pytest.skip("auxiliary kernel requires CUDA streams")
    dec, meta, _ = _decoder(mix_device, "row_shard", count=4, taps=(1,), auxiliary="attn_res", subchunks=1)
    _latent_layers(dec, mix_device, monkeypatch)
    meta.steering_scale.fill_(2.)
    probe = replace(_layer(dec.hidden, mix_device), gate_tau=0.25)
    inherited = Kimi31LayerSteering(probe.basis, 1., probe.read_basis)
    dec.weights.steering = Kimi31SteeringSidecar({1: probe, 2: inherited}, bytes(32),
                                                read_site=site, gate_mode="hard")
    # Without split KDA, both halves are joined before each pre-attention mix.
    reference = dec(meta)[0]
    dec.split_kda = True
    synchronous = []
    for index in range(1, 4):
        def reduce_shard(x, layer=index):
            synchronous.append(layer)
            return x.clone()
        dec.layers[index][2].expert_rs = _RowTransfer(reduce_shard)
    if aux_stream:
        # The synchronous test transfers and the real auxiliary kernel must share the same stream.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        dec._has_aux_stream, dec.stream_handle = True, stream.cuda_stream
        with torch.cuda.stream(stream):
            sampled = dec(meta)[0]
        torch.cuda.current_stream().wait_stream(stream)
    else:
        sampled = dec(meta)[0]
    _same_bits(sampled, reference)
    assert synchronous == ([3] if site == "post_attn_res_mix" else [1, 2, 3])
    dec.weights.steering = None
    dec._has_aux_stream = False
    plain = dec(meta)[0]
    assert torch.any(sampled[:2, 0] != plain[:2, 0]) and torch.any(sampled[2:, 0] != plain[2:, 0])


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
def test_compiled_attnres_replays_live_scales_without_allocations(site):
    width = KIMI31_DEFAULT_HIDDEN_SIZE
    embedded = torch.ones(4, width, dtype=torch.bfloat16, device="cuda")
    branch = torch.ones_like(embedded)
    norm = torch.ones(width, dtype=torch.bfloat16, device="cuda")
    score = torch.zeros(width, device="cuda")
    probe = replace(_layer(width, "cuda"), gate_temp=0.01)
    layers = {11: probe, 12: Kimi31LayerSteering(probe.basis, 0.5, probe.read_basis)}
    scales = torch.tensor([[0.], [1.], [2.], [0.]], device="cuda")
    updates = (scales.clone(), torch.tensor([[1.5], [0.], [0.5], [2.5]], device="cuda"))

    def forward(token_scale, directions):
        blocks = embedded.new_empty((4, 2, width))
        stream = ResidualStream(torch.empty_like(embedded), blocks, torch.empty_like(embedded))
        mixture = torch.empty_like(embedded)
        args = dict(score=score, norm=norm, eps=1e-5, output_eps=1e-5)
        stream.mix(embedded, REPLACE, sources=0, write=0, **args)
        gate = None
        for index in range(13):
            sources = 1 + index // 12
            stream.mix(branch, REPLACE if index % 12 == 0 else ADD, sources=sources, write=-1, **args)
            out, gate = stream.mix(branch, ADD, sources=sources, write=1 if index == 11 else -1,
                                   mixture=mixture, steering=directions.get(index), token_scale=token_scale,
                                   gate_state=gate, read_site=site, return_gate_state=True, **args)
        return stream.prefix, blocks, mixture, out

    baseline = forward(scales, {})

    def check(outputs, update):
        disabled = update[:, 0] == 0
        for actual, plain in zip(outputs, baseline, strict=True):
            _same_bits(actual[disabled], plain[disabled])
        if site == "post_mlp_residual":
            _same_bits(outputs[1][:, 1, 0], (24 * (1 - update[:, 0])).bfloat16())
            _same_bits(outputs[0][:, 0], (2 - update[:, 0]).bfloat16())
        else:
            _same_bits(outputs[0], baseline[0])
            _same_bits(outputs[1], baseline[1])
            _same_bits(outputs[2][:, 0], (9 * (1 - 0.5 * update[:, 0])).bfloat16())

    _check_replays(lambda: forward(scales, layers), scales, updates, check)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("site", ["post_attn_res_mix", "post_mlp_residual"])
def test_compiled_decoder_replays_latched_mlp_and_output_mixes(site):
    dec, meta, _ = _decoder("cuda", auxiliary="attn_res")
    plain, _, raw, _ = dec(meta)
    probe = replace(_layer(dec.hidden, "cuda"), gate_tau=0.25)
    inherited = Kimi31LayerSteering(probe.basis, 1., probe.read_basis)
    dec.weights.steering = Kimi31SteeringSidecar({0: probe, 2: inherited}, bytes(32), read_site=site, gate_mode="hard")
    scales = meta.steering_scale
    updates = (scales.clone(), torch.tensor([1.5, 2., 0.5, 0., 2.5, 1., 0., 1.], device="cuda")[:, None])

    def forward():
        sampled, _, taps, _ = dec(meta)
        return sampled, taps

    def check(outputs, update):
        sampled, taps = outputs
        disabled = update[:, 0] == 0
        disabled[[1, 7]] = True  # Closed probes remain closed through the ungated output mix.
        _same_bits(taps[disabled], raw[disabled])
        mask = disabled[meta.sample_indices]
        _same_bits(sampled[mask], plain[mask])
        assert torch.all(sampled[~mask, 0] != plain[~mask, 0])

    _check_replays(forward, scales, updates, check)


def _check_replays(forward, scales, updates, check):
    compiled = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            compiled()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = compiled()
    try:
        for update in updates:
            scales.copy_(update)
            expected = forward()
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                graph.replay()
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            for actual, reference in zip(outputs, expected, strict=True):
                _same_bits(actual, reference)
            check(outputs, update)
    finally:
        graph.reset()


@pytest.mark.parametrize("mode", [KEEP, REPLACE, ADD])
def test_residual_stream_mix_delta_none_post_mlp_residual(mix_device, mode):
    """ResidualStream.mix handles delta=None for KEEP and fails closed for ADD/REPLACE when read_site='post_mlp_residual'."""
    width = KIMI31_DEFAULT_HIDDEN_SIZE if mix_device == "cuda" else 64
    gen = torch.Generator(device=mix_device).manual_seed(404 + mode)
    prefix, block = torch.randn(2, 4, width, generator=gen, device=mix_device, dtype=torch.bfloat16).unbind()
    blocks = torch.stack((block, torch.zeros_like(block)), dim=1)
    score = block[0].float() * 0.01
    norm = block[1]
    layer = _layer(width, mix_device)
    scales = torch.tensor([[0.0], [1.0], [0.5], [2.0]], device=mix_device)

    args = dict(sources=1, write=1, score=score, norm=norm, eps=1e-5, output_eps=1e-5)
    stream_none = _stream(prefix, blocks)
    tap_none = torch.empty_like(prefix)
    if mode != KEEP:
        with pytest.raises(ValueError, match="requires a delta tensor"):
            stream_none.mix(
                None, mode, mixture=tap_none, steering=layer, token_scale=scales,
                read_site="post_mlp_residual", return_gate_state=True, **args,
            )
        return
    stream_explicit = _stream(prefix, blocks)
    tap_explicit = torch.empty_like(prefix)
    out_none, gate_none = stream_none.mix(
        None, mode, mixture=tap_none, steering=layer, token_scale=scales,
        read_site="post_mlp_residual", return_gate_state=True, **args,
    )
    out_explicit, gate_explicit = stream_explicit.mix(
        prefix.clone(), mode, mixture=tap_explicit, steering=layer, token_scale=scales,
        read_site="post_mlp_residual", return_gate_state=True, **args,
    )
    _same_bits(out_none, out_explicit)
    _same_bits(tap_none, tap_explicit)
    _same_bits(stream_none.prefix, stream_explicit.prefix)
    _same_bits(stream_none.blocks, stream_explicit.blocks)
    torch.testing.assert_close(gate_none, gate_explicit)


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("aliased", [False, True])
def test_steer_attnres_mixture_state_out_writes_directly(device_name, aliased):
    """steer_attnres_mixture writes gate_state directly into state_out, including in-place alias."""
    width = KIMI31_DEFAULT_HIDDEN_SIZE if device_name == "cuda" else 64
    gen = torch.Generator(device=device_name).manual_seed(613)
    raw = torch.randn(4, width, generator=gen, device=device_name, dtype=torch.bfloat16)
    unsteered = torch.randn(4, width, generator=gen, device=device_name, dtype=torch.bfloat16)
    norm = torch.linspace(0.5, 1.5, width, device=device_name).bfloat16()
    scales = torch.tensor([[0.0], [1.0], [1.5], [0.25]], device=device_name)
    prev = torch.tensor([[0.2], [0.1], [0.8], [0.0]], device=device_name)
    layer = _layer(width, device_name)

    ref_out, _, ref_state = steer_attnres_mixture(
        raw, unsteered.clone(), norm, eps=1e-5, output_eps=1e-5,
        steering=layer, token_scale=scales, gate_state=prev.clone(),
        latch=True, gate_mode="soft", inplace_output=True, return_mixed=False,
    )
    gate_in = prev.clone()
    state_buf = gate_in if aliased else torch.full_like(prev, -99.0)
    out, _, returned_state = steer_attnres_mixture(
        raw, unsteered.clone(), norm, eps=1e-5, output_eps=1e-5,
        steering=layer, token_scale=scales, gate_state=gate_in,
        latch=True, gate_mode="soft", inplace_output=True, return_mixed=False,
        state_out=state_buf,
    )
    assert returned_state is state_buf
    _same_bits(out, ref_out)
    torch.testing.assert_close(state_buf, ref_state)

    with pytest.raises(ValueError, match="state_out"):
        steer_attnres_mixture(
            raw, unsteered, norm, eps=1e-5, output_eps=1e-5,
            steering=layer, token_scale=scales, state_out=torch.empty((4,), device=device_name),
        )


def test_steer_attnres_mixture_skips_fused_kernel_when_hidden_is_zero(monkeypatch):
    """can_fuse requires hidden > 0 so zero-width CUDA inputs never allocate uninitialized fused outputs."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.recipes.kimi31 import steering as steering_mod

    def _fail_fused(*_args, **_kwargs):
        raise AssertionError("fused Triton kernel must not be selected when hidden == 0")

    monkeypatch.setattr(steering_mod, "_STEER_ATTNRES_MIXTURE_KERNEL", _fail_fused)

    with FakeTensorMode():
        raw = torch.empty((4, 0), dtype=torch.bfloat16, device="cuda")
        original = torch.empty((4, 0), dtype=torch.bfloat16, device="cuda")
        norm = torch.empty((0,), dtype=torch.bfloat16, device="cuda")
        basis = torch.empty((1, 0), dtype=torch.float32, device="cuda")
        probe = torch.empty((0,), dtype=torch.float32, device="cuda")
        scales = torch.ones((4, 1), dtype=torch.float32, device="cuda")
        layer = Kimi31LayerSteering(basis=basis, strength=1.0, gate_probe=probe, gate_tau=0.0, gate_temp=0.5)
        out, mixed, state = steer_attnres_mixture(
            raw, original, norm, eps=1e-5, output_eps=1e-5,
            steering=layer, token_scale=scales, latch=True, gate_mode="soft",
        )
        assert out.shape == (4, 0) and mixed.shape == (4, 0) and state.shape == (4, 1)
