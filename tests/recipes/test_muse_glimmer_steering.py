# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA tests for Muse-Glimmer Schema-v2 runtime steering sidecars."""

from __future__ import annotations

import dataclasses
import hashlib
import pickle
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views

from hyperflare_recipes.components.steering import (
    STEERING_BUFFER,
    STEERING_PARAMETER,
    SteeringSidecarV2,
)
from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.muse_glimmer.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoder
from hyperflare_recipes.recipes.muse_glimmer.recipe import MuseGlimmerParameters, RECIPE
from hyperflare_recipes.recipes.muse_glimmer.weights import ModelWeights

_CUDA_STEERING_GATE = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)


def _write_schema_v2_sidecar(
    path: Path,
    *,
    hidden: int = 64,
    layers: tuple[int, ...] = (1, 3),
    rank: int = 2,
    strength: float | list[float] = 1.15,
    oblique: bool = True,
    seed: int = 7,
) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        q, _ = torch.linalg.qr(torch.randn((hidden, rank), generator=gen, dtype=torch.float32))
        basis = q.T.contiguous()
        tensors[f"layers.{layer}.basis"] = basis
        if isinstance(strength, list):
            tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        else:
            tensors[f"layers.{layer}.strength"] = torch.tensor(float(strength), dtype=torch.float32)
        if oblique:
            raw = basis + 0.15 * torch.randn((rank, hidden), generator=gen, dtype=torch.float32)
            # Biorthogonalize so read_basis @ basis.T == I_rank.
            rb = torch.linalg.solve(raw @ basis.T, raw).contiguous()
            tensors[f"layers.{layer}.read_basis"] = rb
    metadata = {
        "format": "flare-runtime-steering-v2",
        "schema_version": "2",
        "read_site": "post_o_proj",
    }
    save_file(tensors, str(path), metadata=metadata)
    return path


def _param_context() -> ParameterContext:
    return ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1)


def test_parameters_validate_and_manifest_digest(tmp_path: Path):
    sidecar = _write_schema_v2_sidecar(tmp_path / "muse_v2.safetensors")
    params = MuseGlimmerParameters(steering_sidecar=str(sidecar))
    ctx = _param_context()
    params.validate(ctx)

    entries = params.manifest_parameters(ctx)
    expected_digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert ("muse_glimmer.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, expected_digest) in entries

    # Unsteered default emits no steering manifest parameter.
    default_entries = MuseGlimmerParameters().manifest_parameters(ctx)
    assert all(name != "muse_glimmer.steering_sidecar_sha256" for name, _, _ in default_entries)

    # PreparationConfig forwards the sidecar path.
    cfg = PreparationConfig(parameters=params, draft_snapshot=tmp_path)
    assert cfg.steering_sidecar == str(sidecar)


def test_sidecar_digest_pinned_against_replacement_between_manifest_and_load(tmp_path: Path, monkeypatch):
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "swap.safetensors", hidden=64, layers=(1,), seed=11)
    params = MuseGlimmerParameters(steering_sidecar=str(sidecar_path))
    ctx = _param_context()

    # Manifest generation hashes and pins sidecar A (survives dataclasses.replace copies).
    copied = dataclasses.replace(params, compiled_forwards=True)
    entries = copied.manifest_parameters(ctx)
    digest_a = dict((k, v) for k, _, v in entries)["muse_glimmer.steering_sidecar_sha256"]
    assert params.pinned_steering_sidecar_sha256() == digest_a

    # Replace A on disk with a valid same-shape sidecar B before ModelWeights.load runs.
    _write_schema_v2_sidecar(sidecar_path, hidden=64, layers=(1,), seed=99)
    digest_b = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    assert digest_b != digest_a

    # ModelWeights.load validates and rejects the digest mismatch BEFORE touching GlimmerLoader.
    from hyperflare_recipes.recipes.muse_glimmer import weights as mg_weights

    loader_called = False

    class _ExplodingLoader:
        def __init__(self, *args, **kwargs):
            nonlocal loader_called
            loader_called = True
            raise AssertionError("GlimmerLoader should not run when steering sidecar fails validation")

    fake_cfg = SimpleNamespace(
        hidden=64,
        layers=4,
        draft=None,
        vocabulary_partition=lambda _shard: (0, 8, 8),
    )
    monkeypatch.setattr(mg_weights.ModelConfig, "load", classmethod(lambda cls, _p: fake_cfg))
    monkeypatch.setattr(mg_weights, "GlimmerLoader", _ExplodingLoader)
    monkeypatch.setattr(mg_weights, "allocated_tensor_bytes", lambda _dev: 0)

    fake_manifest = SimpleNamespace(metadata_path=tmp_path)
    with pytest.raises(ValueError, match="changed during preparation"):
        ModelWeights.load(
            fake_manifest,
            torch.device("cpu"),
            shard=SimpleNamespace(rank=0, world_size=1),
            steering_sidecar=sidecar_path,
            expected_steering_sha256=params.pinned_steering_sidecar_sha256(),
        )
    assert not loader_called

    # Replacing steering_sidecar via dataclasses.replace to a distinct path hashes the new path.
    other_path = _write_schema_v2_sidecar(tmp_path / "other.safetensors", hidden=64, layers=(1,), seed=22)
    other_params = dataclasses.replace(params, steering_sidecar=str(other_path))
    assert other_params.pinned_steering_sidecar_sha256() == hashlib.sha256(other_path.read_bytes()).hexdigest()


def test_recipe_singleton_not_poisoned_and_tilde_pin_survives_differing_home(tmp_path: Path, monkeypatch):
    ctx = _param_context()
    assert RECIPE.parameters._pinned_steering_digests is None

    # Plan 1 derived from RECIPE.parameters pins sidecar A without mutating the module singleton.
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "shared.safetensors", hidden=64, layers=(1,), seed=31)
    plan1 = dataclasses.replace(RECIPE.parameters, steering_sidecar=str(sidecar_path))
    plan1_copy = dataclasses.replace(plan1, compiled_forwards=True)
    digest_1 = dict((k, v) for k, _, v in plan1_copy.manifest_parameters(ctx))["muse_glimmer.steering_sidecar_sha256"]
    assert plan1.pinned_steering_sidecar_sha256() == digest_1
    assert RECIPE.parameters._pinned_steering_digests is None

    # Overwrite the same path on disk; Plan 2 derived from RECIPE.parameters must hash freshly.
    _write_schema_v2_sidecar(sidecar_path, hidden=64, layers=(1,), seed=77)
    expected_2 = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    assert expected_2 != digest_1
    plan2 = dataclasses.replace(RECIPE.parameters, steering_sidecar=str(sidecar_path))
    digest_2 = dict((k, v) for k, _, v in plan2.manifest_parameters(ctx))["muse_glimmer.steering_sidecar_sha256"]
    assert digest_2 == expected_2
    assert plan1.pinned_steering_sidecar_sha256() == digest_1
    assert RECIPE.parameters._pinned_steering_digests is None
    assert dataclasses.replace(plan1, steering_sidecar=None)._pinned_steering_digests is None

    # Cross-host TP2: a ~/... path pinned on Host 0 stays pinned after unpickling under a different $HOME.
    host0_home = tmp_path / "host0"
    host1_home = tmp_path / "host1"
    host0_home.mkdir()
    host1_home.mkdir()
    _write_schema_v2_sidecar(host0_home / "tp2.safetensors", hidden=64, layers=(1,), seed=101)
    _write_schema_v2_sidecar(host1_home / "tp2.safetensors", hidden=64, layers=(1,), seed=202)
    host0_digest = hashlib.sha256((host0_home / "tp2.safetensors").read_bytes()).hexdigest()
    host1_digest = hashlib.sha256((host1_home / "tp2.safetensors").read_bytes()).hexdigest()
    assert host0_digest != host1_digest

    monkeypatch.setenv("HOME", str(host0_home))
    host0_params = dataclasses.replace(RECIPE.parameters, steering_sidecar="~/tp2.safetensors")
    assert host0_params.pinned_steering_sidecar_sha256() == host0_digest
    assert RECIPE.parameters._pinned_steering_digests is None

    pickled = pickle.dumps(host0_params)
    monkeypatch.setenv("HOME", str(host1_home))
    host1_params = pickle.loads(pickled)
    assert host1_params.pinned_steering_sidecar_sha256() == host0_digest

    from hyperflare_recipes.recipes.muse_glimmer import weights as mg_weights

    fake_cfg = SimpleNamespace(
        hidden=64,
        layers=4,
        draft=None,
        vocabulary_partition=lambda _shard: (0, 8, 8),
    )
    monkeypatch.setattr(mg_weights.ModelConfig, "load", classmethod(lambda cls, _p: fake_cfg))
    monkeypatch.setattr(mg_weights, "allocated_tensor_bytes", lambda _dev: 0)
    with pytest.raises(ValueError, match="changed during preparation"):
        ModelWeights.load(
            SimpleNamespace(metadata_path=tmp_path),
            torch.device("cpu"),
            shard=SimpleNamespace(rank=1, world_size=2),
            steering_sidecar=Path(host1_params.steering_sidecar).expanduser(),
            expected_steering_sha256=host1_params.pinned_steering_sidecar_sha256(),
        )


def test_parameters_reject_blank_or_missing_sidecar(tmp_path: Path):
    with pytest.raises(ValueError, match="non-empty"):
        MuseGlimmerParameters(steering_sidecar="   ")

    missing = MuseGlimmerParameters(steering_sidecar=str(tmp_path / "missing.safetensors"))
    with pytest.raises(UsageError, match="does not exist"):
        missing.validate(_param_context())


def test_steering_sidecar_cli_flag_registered():
    spec = RECIPE.parameters.__dataclass_fields__["steering_sidecar"].metadata["ignition_param_spec"]
    assert spec.flag == "--steering-sidecar"
    assert spec.scope == ParameterScope.COMBINE
    assert spec.status_label("/tmp/cobalt-v2.safetensors") == "steering sidecar (cobalt-v2.safetensors)"
    assert spec.status_label(None) is None


def test_contract_binds_steering_across_all_text_forward_kinds():
    pool = SimpleNamespace(
        kv_dtype=torch.float8_e4m3fn,
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
            regions=(),
        ),
        pages={},
    )
    buffers = {
        "state_pool": torch.zeros((4, 64), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 2), dtype=torch.int32),
        STEERING_BUFFER: torch.zeros((4,), dtype=torch.float32),
    }
    base_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "sampling_grammar_mask")
    steered_fields = (*base_fields, STEERING_BUFFER)
    signatures = {
        "prefill64": GraphSignature("prefill", 1, 64, (*steered_fields, "token_ids", "query_lengths", "page_tables")),
        "scored_prefill64": GraphSignature(
            "scored_prefill", 1, 64, (*steered_fields, "token_ids", "query_lengths", "page_tables", "prompt_target_tokens")
        ),
        "decode4": GraphSignature("decode", 4, 1, (*steered_fields, "query_lengths", "page_tables")),
        "speculative4x8-tokens32": GraphSignature("speculative", 4, 8, (*steered_fields, "query_lengths", "page_tables")),
        "resume4": GraphSignature("resume", 4, 1, steered_fields),
        "init4": GraphSignature("init", 4, 1, ("request_state_rows",)),
        "restore4": GraphSignature("restore", 4, 1, ("request_state_rows",)),
        "snapshot4": GraphSignature("snapshot", 4, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")),
        "vision1024": GraphSignature("vision", 1, 1024, ("vision_feature_slot",)),
    }

    contract = prepare_contract(signatures, buffers, pool, vocabulary=1024, image_slots=4, steering=True)
    assert len(contract["core_parameters"]) == 1
    param = contract["core_parameters"][0]
    assert param == {"name": STEERING_PARAMETER, "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    graphs = {g["graph"]: g for g in contract["graphs"]}
    for name in ("prefill64", "scored_prefill64", "decode4", "speculative4x8-tokens32", "resume4"):
        steering_inputs = [b for b in graphs[name]["inputs"] if b["buffer"] == STEERING_BUFFER]
        assert len(steering_inputs) == 1
        assert steering_inputs[0]["parameter"] == STEERING_PARAMETER
    for non_text in ("init4", "restore4", "snapshot4", "vision1024"):
        assert STEERING_BUFFER not in {b["buffer"] for b in graphs[non_text]["inputs"]}

    unsteered_sigs = {
        k: dataclasses.replace(v, inputs=tuple(f for f in v.inputs if f != STEERING_BUFFER))
        for k, v in signatures.items()
    }
    unsteered = prepare_contract(unsteered_sigs, buffers, pool, vocabulary=1024, image_slots=4, steering=False)
    assert not unsteered.get("core_parameters")


def test_sidecar_validation_and_rebuild_weight_declaration(tmp_path: Path):
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "valid.safetensors", hidden=64, layers=(0, 2))
    loaded = SteeringSidecarV2.load(
        sidecar_path,
        torch.device("cpu"),
        hidden_size=64,
        layer_count=4,
        label="Muse-Glimmer",
    )
    assert set(loaded.layers.keys()) == {0, 2}

    # Wrong hidden width fails closed.
    with pytest.raises(ValueError, match="shape"):
        SteeringSidecarV2.load(
            sidecar_path,
            torch.device("cpu"),
            hidden_size=128,
            layer_count=4,
            label="Muse-Glimmer",
        )

    # pre_o_proj read_site fails closed (unsupported on Muse-Glimmer).
    pre_path = tmp_path / "pre_o_proj.safetensors"
    q, _ = torch.linalg.qr(torch.randn((64, 1), dtype=torch.float32))
    save_file(
        {
            "layers.0.basis": q.T.contiguous(),
            "layers.0.read_basis": torch.randn((1, 64), dtype=torch.float32),
            "layers.0.strength": torch.tensor(1.0, dtype=torch.float32),
        },
        str(pre_path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2", "read_site": "pre_o_proj"},
    )
    with pytest.raises(ValueError, match="read_site|pre_o_proj"):
        SteeringSidecarV2.load(
            pre_path,
            torch.device("cpu"),
            hidden_size=64,
            layer_count=4,
            label="Muse-Glimmer",
        )

    # declare_weights + declared_views on a real ModelWeights instance traverses steering tensors.
    real_weights = ModelWeights(
        config=SimpleNamespace(),
        shard=SimpleNamespace(),
        embedding=torch.zeros((8, 64), dtype=torch.bfloat16),
        norm=torch.ones((64,), dtype=torch.bfloat16),
        head=torch.zeros((8, 64), dtype=torch.bfloat16),
        layers=(),
        allocated_bytes=0,
        draft=None,
        vision=None,
        steering=loaded,
    )
    declared = declare_weights(real_weights, components=("embedding", "norm", "head", "draft", "vision", "steering"))
    assert ("steering", "steering") in declared.components
    views = declared_views(declared)
    steering_views = [(v[0], v[2]) for v in views if v[0].startswith("weights.steering.")]
    # 2 layers x (basis + read_basis) = 4 tensor views (scalar strength is a Python float).
    assert len(steering_views) == 4
    assert {tuple(t.shape) for _, t in steering_views} == {(2, 64)}

    unsteered_weights = dataclasses.replace(real_weights, steering=None)
    unsteered_views = declared_views(
        declare_weights(unsteered_weights, components=("embedding", "norm", "head", "draft", "vision", "steering"))
    )
    assert all(not v[0].startswith("weights.steering.") for v in unsteered_views)


def test_decoder_call_fails_closed_before_layers_and_steers_before_context_capture(tmp_path: Path):
    sidecar_path = _write_schema_v2_sidecar(tmp_path / "call_test.safetensors", hidden=64, layers=(1,), rank=2)
    loaded = SteeringSidecarV2.load(
        sidecar_path, torch.device("cpu"), hidden_size=64, layer_count=2, label="Muse-Glimmer"
    )
    layer_calls: list[int] = []
    captured_inputs: list[tuple[int, torch.Tensor]] = []

    class _FakeLayer:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.self_attn = SimpleNamespace(_active_metadata=None, _active_records=None)

        def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
            layer_calls.append(self.idx)
            return (hidden + 0.1 * (self.idx + 1)).contiguous()

    class _FakeCapture:
        def begin(self, _m):
            return [torch.zeros((4, 64), dtype=torch.bfloat16)]

        def __call__(self, capture, hidden: torch.Tensor, column: int):
            captured_inputs.append((column, hidden.clone()))
            return capture

    gen = torch.Generator(device="cpu").manual_seed(42)
    embed_out = torch.randn((4, 64), generator=gen, dtype=torch.bfloat16)

    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.weights = SimpleNamespace(steering=loaded)
    decoder.metadata = None
    decoder.mode = "decode"
    decoder.vision = None
    decoder.embedding = lambda token_ids, num_rows: embed_out.clone()
    decoder.embedding_norm = lambda x: x
    decoder.layers = [_FakeLayer(0), _FakeLayer(1)]
    decoder.layer_steering = (None, loaded.layers[1])
    decoder.target_layers = (1,)
    decoder.context_capture = _FakeCapture()
    decoder.scoring = None
    decoder.norm = lambda x: x
    decoder.head = lambda x: x[:, :8]
    decoder.output_multiplier = 1.0
    decoder.softcap = 30.0

    # 1. Missing runtime metadata.steering_scale fails closed BEFORE executing any layer.
    bad_meta = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        live_counts=torch.tensor([4, 4], dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="metadata.steering_scale"):
        decoder(bad_meta)
    assert layer_calls == []

    # Wrong dtype also fails closed before executing any layer.
    bad_dtype_meta = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        live_counts=torch.tensor([4, 4], dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
        steering_scale=torch.zeros((4, 1), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="FP32"):
        decoder(bad_dtype_meta)
    assert layer_calls == []

    # 2. Valid runtime metadata steers layer 1 BEFORE DFlash2 context_capture sees hidden.
    scales = torch.tensor([[0.0], [1.0], [0.5], [0.0]], dtype=torch.float32)
    ok_meta = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        live_counts=torch.tensor([4, 4], dtype=torch.int32),
        sample_indices=torch.arange(4, dtype=torch.int64),
        steering_scale=scales,
    )
    sampled, _, _, _ = decoder(ok_meta)
    assert layer_calls == [0, 1]
    assert len(captured_inputs) == 1
    pre_steer_l1 = (embed_out + 0.1 + 0.2).contiguous()
    expected_l1 = _reference_post_mlp_steer(pre_steer_l1, loaded.layers[1], scales)
    cap_col, cap_hidden = captured_inputs[0]
    assert cap_col == 0
    # Zero-scale rows are bit-exact; active rows match the steered post-MLP reference.
    for row in (0, 3):
        assert torch.equal(cap_hidden[row].view(torch.uint16), pre_steer_l1[row].view(torch.uint16))
    for row in (1, 2):
        assert (cap_hidden[row].float() - expected_l1[row].float()).abs().max().item() <= 2e-2
        assert not torch.equal(cap_hidden[row], pre_steer_l1[row])
    assert torch.equal(sampled.view(torch.uint16), cap_hidden.view(torch.uint16))


def _reference_post_mlp_steer(hidden: torch.Tensor, layer_steering, scale: torch.Tensor) -> torch.Tensor:
    out = hidden.clone()
    active = scale[:, 0] != 0.0
    if not bool(active.any()):
        return out
    x = hidden[active].float()
    b = layer_steering.basis.float()
    rb = b if layer_steering.read_basis is None else layer_steering.read_basis.float()
    s = layer_steering.strength
    if isinstance(s, torch.Tensor):
        s_vec = s.float().reshape(1, -1)
    else:
        s_vec = torch.full((1, b.shape[0]), float(s), dtype=torch.float32, device=x.device)
    proj = (x @ rb.T) * (scale[active] * s_vec)
    y = (x - proj @ b).to(hidden.dtype)
    out[active] = y
    return out


@_CUDA_STEERING_GATE
@pytest.mark.parametrize("rank,oblique,vec_strength", [(1, False, False), (2, True, False), (3, True, True)])
def test_cuda_post_mlp_steering_parity_bit_exact_zero_and_mixed_batch(
    tmp_path: Path, rank: int, oblique: bool, vec_strength: bool
):
    device = torch.device("cuda")
    hidden = 6656
    strength = [0.85, 1.15, 1.4][:rank] if vec_strength else 1.15
    sidecar_path = _write_schema_v2_sidecar(
        tmp_path / f"r{rank}_{oblique}_{vec_strength}.safetensors",
        hidden=hidden,
        layers=(14,),
        rank=rank,
        strength=strength,
        oblique=oblique,
    )
    loaded = SteeringSidecarV2.load(
        sidecar_path, device, hidden_size=hidden, layer_count=52, label="Muse-Glimmer"
    )
    layer_steering = loaded.layers[14]

    gen = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn((8, hidden), generator=gen, device=device, dtype=torch.bfloat16)

    # 1. Scale 0.0 is strictly bit-exact (uint16 equality) across all rows.
    zeros = torch.zeros((8, 1), device=device, dtype=torch.float32)
    y0 = PreparedDecoder._apply_layer_steering(x.clone(), layer_steering, zeros)
    assert torch.equal(y0.view(torch.uint16), x.view(torch.uint16))

    # 2. Mixed batch [0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.0] matches FP32 reference;
    #    zero/inactive rows remain bit-exact.
    scales = torch.tensor([0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.25, 0.0], device=device, dtype=torch.float32).unsqueeze(1)
    y_mix = PreparedDecoder._apply_layer_steering(x.clone(), layer_steering, scales)
    ref_mix = _reference_post_mlp_steer(x, layer_steering, scales)
    for row in (0, 3, 5, 7):
        assert torch.equal(y_mix[row].view(torch.uint16), x[row].view(torch.uint16))
    for row in (1, 2, 4, 6):
        assert (y_mix[row].float() - ref_mix[row].float()).abs().max().item() <= 2e-2
        assert not torch.equal(y_mix[row], x[row])

    # 3. CUDA graph capture + dynamic scale replay (0.0 -> 1.0 -> 0.0 without recapture).
    buf_x = x.clone()
    buf_s = torch.zeros((8, 1), device=device, dtype=torch.float32)
    buf_out = torch.empty_like(buf_x)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        buf_out.copy_(PreparedDecoder._apply_layer_steering(buf_x.clone(), layer_steering, buf_s))
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        buf_out.copy_(PreparedDecoder._apply_layer_steering(buf_x.clone(), layer_steering, buf_s))

    buf_s.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_out.view(torch.uint16), x.view(torch.uint16))

    buf_s.copy_(scales)
    graph.replay()
    torch.cuda.synchronize(device)
    for row in (0, 3, 5, 7):
        assert torch.equal(buf_out[row].view(torch.uint16), x[row].view(torch.uint16))
    for row in (1, 2, 4, 6):
        assert (buf_out[row].float() - ref_mix[row].float()).abs().max().item() <= 2e-2

    buf_s.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_out.view(torch.uint16), x.view(torch.uint16))


@_CUDA_STEERING_GATE
def test_cuda_compiled_post_mlp_steering_matches_eager(tmp_path: Path):
    device = torch.device("cuda")
    hidden = 6656
    sidecar_path = _write_schema_v2_sidecar(
        tmp_path / "compiled_rk2.safetensors", hidden=hidden, layers=(14,), rank=2, strength=1.15, oblique=True
    )
    loaded = SteeringSidecarV2.load(
        sidecar_path, device, hidden_size=hidden, layer_count=52, label="Muse-Glimmer"
    )
    layer_steering = loaded.layers[14]

    def fn(h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return PreparedDecoder._apply_layer_steering(h.clone(), layer_steering, s)

    compiled_fn = torch.compile(fn, fullgraph=True)
    gen = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn((4, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    s_zero = torch.zeros((4, 1), device=device, dtype=torch.float32)
    s_mix = torch.tensor([[0.0], [1.0], [0.5], [0.0]], device=device, dtype=torch.float32)

    out_zero = compiled_fn(x, s_zero)
    assert torch.equal(out_zero.view(torch.uint16), x.view(torch.uint16))

    out_mix = compiled_fn(x, s_mix)
    ref_mix = fn(x, s_mix)
    assert torch.equal(out_mix.view(torch.uint16), ref_mix.view(torch.uint16))
