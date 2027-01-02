# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DeepSeek V4.1 schema-v2 and SM103 reference steering."""

from __future__ import annotations

from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch import nn

from hyperflare_recipes.components.sm103_mhc_overlap import (
    _OverlappedAttnNorm,
    _OverlappedFFNNorm,
    prepare_seam_steering,
)
from hyperflare_recipes.components.steering import LayerSteeringV2, SteeringSidecarV2
from hyperflare_recipes.recipes.deepseek41.reference_model import (
    ReferenceModel,
    _SteeredReferenceAttentionForward,
    _SteeredReferenceMlpForward,
    _resolve_reference_token_scale,
)
from hyperflare_recipes.recipes.deepseek41.steering import (
    LayerSteering,
    SteeringSidecar,
    steer_attention,
    steer_ffn,
)


def _write_v2_sidecar(path: Path, hidden: int = 16, layer: int = 3) -> Path:
    b0 = torch.zeros(hidden, dtype=torch.float32)
    b0[0] = 1.0
    b1 = torch.zeros(hidden, dtype=torch.float32)
    b1[1] = 1.0
    basis = torch.stack((b0, b1), dim=0)
    read_basis = basis.clone()
    read_basis[0] = 1.15 * b0
    strength = torch.tensor([0.8, 0.4], dtype=torch.float32)
    save_file(
        {
            f"layers.{layer}.basis": basis,
            f"layers.{layer}.read_basis": read_basis,
            f"layers.{layer}.strength": strength,
        },
        str(path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    return path


def _write_v1_sidecar(path: Path, hidden: int = 16, layer: int = 3) -> Path:
    direction = torch.zeros(hidden, dtype=torch.bfloat16)
    direction[0] = 1.0
    save_file(
        {
            f"layers.{layer}.alpha": torch.tensor(0.75, dtype=torch.float32),
            f"layers.{layer}.direction": direction,
            f"layers.{layer}.attn_row_gain": torch.ones(hidden, dtype=torch.bfloat16),
        },
        str(path),
    )
    return path


def test_deepseek41_steering_loads_schema_v2_and_v1(tmp_path: Path):
    v2_path = _write_v2_sidecar(tmp_path / "v2.safetensors", hidden=16, layer=3)
    v2 = SteeringSidecar.load(v2_path, torch.device("cpu"), hidden_size=16, layer_count=40)
    assert isinstance(v2, SteeringSidecarV2)
    assert isinstance(v2.layers[3], LayerSteeringV2)
    assert v2.layers[3].basis.shape == (2, 16)
    assert v2.layers[3].read_basis.shape == (2, 16)

    v1_path = _write_v1_sidecar(tmp_path / "v1.safetensors", hidden=16, layer=3)
    v1 = SteeringSidecar.load(v1_path, torch.device("cpu"), hidden_size=16, layer_count=40)
    assert isinstance(v1, SteeringSidecar)
    assert isinstance(v1.layers[3], LayerSteering)


def test_deepseek41_v2_projection_and_zero_scale_identity(tmp_path: Path):
    v2_path = _write_v2_sidecar(tmp_path / "v2.safetensors", hidden=16, layer=2)
    sidecar = SteeringSidecar.load(v2_path, torch.device("cpu"), hidden_size=16, layer_count=40)
    layer_steering = sidecar.layers[2]

    x = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 10.0
    zero_scale = torch.zeros((2, 1), dtype=torch.float32)
    assert torch.equal(steer_attention(x, layer_steering, zero_scale), x)
    assert torch.equal(steer_ffn(x, layer_steering, zero_scale), x)

    scale = torch.tensor([[1.0], [0.5]], dtype=torch.float32)
    y_attn = steer_attention(x, layer_steering, scale)
    y_ffn = steer_ffn(x, layer_steering, scale)
    assert torch.allclose(y_attn, y_ffn, atol=1e-5)

    coeff = (x @ layer_steering.read_basis.t()) * layer_steering.strength
    expected = x - scale * (coeff @ layer_steering.basis)
    assert torch.allclose(y_attn, expected, atol=1e-5)


def test_reference_steering_hooks_preserve_module_types_and_yoco_compaction(tmp_path: Path):
    class _FakeAttn(nn.Module):
        def forward(self, hidden_states, kv_cache, input_metadata, hidden_states_bf16=None):
            return hidden_states

    class _FakeMlp(nn.Module):
        def forward(self, hidden_states, hidden_states_bf16, input_metadata, *, expert_stage=None):
            return hidden_states

    v2_path = _write_v2_sidecar(tmp_path / "v2.safetensors", hidden=16, layer=1)
    sidecar = SteeringSidecar.load(v2_path, torch.device("cpu"), hidden_size=16, layer_count=4)
    layers = [SimpleNamespace(self_attn=_FakeAttn(), mlp=_FakeMlp()) for _ in range(4)]
    fake_ref = SimpleNamespace(
        model=SimpleNamespace(layers=layers, yoco_boundary_layer_idx=2),
        steering=None,
        _active_steering_scales=None,
    )
    ReferenceModel.bind_steering(fake_ref, sidecar)

    assert isinstance(layers[1].self_attn, _FakeAttn)
    assert isinstance(layers[1].mlp, _FakeMlp)
    assert isinstance(layers[1].self_attn.forward, _SteeredReferenceAttentionForward)
    assert isinstance(layers[1].mlp.forward, _SteeredReferenceMlpForward)
    assert not isinstance(layers[0].self_attn.forward, _SteeredReferenceAttentionForward)

    full_scale = torch.tensor([[1.0], [1.0], [0.5], [0.0]], dtype=torch.float32)
    compact_scale = torch.tensor([[0.5], [0.0]], dtype=torch.float32)
    fake_ref._active_steering_scales = (full_scale, compact_scale)
    consumer_view_meta = SimpleNamespace()
    x_compact = torch.ones((2, 16), dtype=torch.float32)
    out_attn = layers[1].self_attn(x_compact, None, consumer_view_meta)
    out_mlp = layers[1].mlp(x_compact, x_compact, consumer_view_meta)
    expected = steer_attention(x_compact, sidecar.layers[1], compact_scale)
    assert torch.allclose(out_attn, expected, atol=1e-5)
    assert torch.allclose(out_mlp, expected, atol=1e-5)

    with pytest.raises(ValueError, match="requires per-token scale"):
        _resolve_reference_token_scale(SimpleNamespace(), 2)


def test_seam_steering_deferral_yoco_prompt_guard_and_pickling(tmp_path: Path):
    class _FakeMlp(nn.Module):
        def forward(self, hidden_states, hidden_states_bf16, input_metadata):
            return hidden_states

    class _StubFusedNorm:
        def __init__(self, eligible: bool):
            self.eligible = eligible
            self._pending_token_scale = None

        def can_fuse_steering(self, rows: int, x: torch.Tensor) -> bool:
            return self.eligible

    v2_path = _write_v2_sidecar(tmp_path / "v2.safetensors", hidden=16, layer=0)
    layer_steering = SteeringSidecar.load(v2_path, torch.device("cpu"), hidden_size=16, layer_count=2).layers[0]
    assert prepare_seam_steering(layer_steering) is None  # CPU / width != 5120 is not eligible

    x = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 10.0
    scale = torch.tensor([[1.0], [0.5]], dtype=torch.float32)
    fused_norm = _StubFusedNorm(eligible=True)
    mlp = _FakeMlp()
    hook = _SteeredReferenceMlpForward(mlp, layer_steering, fused_norm=fused_norm, next_is_yoco_boundary=True)

    # Decode defers steering into the next layer's fused seam.
    out_decode = hook(x, x, SimpleNamespace(is_prompt=False, steering_scale=scale))
    assert out_decode is x
    assert fused_norm._pending_token_scale is scale

    # Prompt at YOCO boundary falls back to standalone steering and clears pending state.
    out_prompt = hook(x, x, SimpleNamespace(is_prompt=True, steering_scale=scale))
    assert fused_norm._pending_token_scale is None
    assert torch.allclose(out_prompt, steer_ffn(x, layer_steering, scale), atol=1e-5)

    # Overlapped norm wrappers drop transient _pending_token_scale during pickling.
    attn_norm = _OverlappedAttnNorm(None, {}, 0)
    attn_norm._pending_token_scale = scale
    assert pickle.loads(pickle.dumps(attn_norm))._pending_token_scale is None
    ffn_norm = _OverlappedFFNNorm(None, {}, 0)
    ffn_norm._pending_token_scale = scale
    assert pickle.loads(pickle.dumps(ffn_norm))._pending_token_scale is None


def test_deepseek41_v2_scalar_strength_normalized_and_staged_signature(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.staged import _layer_structural_signature

    b0 = torch.zeros(16, dtype=torch.float32)
    b0[0] = 1.0
    b1 = torch.zeros(16, dtype=torch.float32)
    b1[1] = 1.0
    basis1 = b0.unsqueeze(0)
    basis2 = torch.stack((b0, b1), dim=0)
    scalar_path = tmp_path / "v2_scalar.safetensors"
    save_file(
        {
            "layers.1.basis": basis1,
            "layers.1.strength": torch.tensor(0.6, dtype=torch.float32),
            "layers.2.basis": basis1.clone(),
            "layers.2.strength": torch.tensor(1.1, dtype=torch.float32),
            "layers.3.basis": basis2,
            "layers.3.strength": torch.tensor([0.7, 0.4], dtype=torch.float32),
            "layers.4.basis": basis2.clone(),
            "layers.4.read_basis": basis2.clone(),
            "layers.4.strength": torch.tensor([0.7, 0.4], dtype=torch.float32),
        },
        str(scalar_path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    sidecar = SteeringSidecar.load(scalar_path, torch.device("cpu"), hidden_size=16, layer_count=8)
    assert isinstance(sidecar, SteeringSidecarV2)
    # Scalar strengths are normalized to FP32[1] tensors so layers share one AOT template.
    assert isinstance(sidecar.layers[1].strength, torch.Tensor)
    assert sidecar.layers[1].strength.shape == (1,)
    assert isinstance(sidecar.layers[2].strength, torch.Tensor)
    assert sidecar.layers[2].strength.shape == (1,)

    def _stub_layer(steering):
        return SimpleNamespace(steering=steering)

    sig1 = _layer_structural_signature(_stub_layer(sidecar.layers[1]), in_mode="x", out_mode="x")
    sig2 = _layer_structural_signature(_stub_layer(sidecar.layers[2]), in_mode="x", out_mode="x")
    sig3 = _layer_structural_signature(_stub_layer(sidecar.layers[3]), in_mode="x", out_mode="x")
    sig4 = _layer_structural_signature(_stub_layer(sidecar.layers[4]), in_mode="x", out_mode="x")
    sig_none = _layer_structural_signature(_stub_layer(None), in_mode="x", out_mode="x")

    assert sig1 == sig2  # same rank, no read_basis, both FP32[1] -> shared AOT template
    assert sig1 != sig3  # different rank & strength shape -> distinct AOT templates
    assert sig3 != sig4  # read_basis presence -> distinct AOT templates
    assert sig1 != sig_none


def test_prepared_weights_reloads_schema_v2_steering_views(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.prepared_weights import _load_steering_from_views

    v2_path = _write_v2_sidecar(tmp_path / "v2.safetensors", hidden=16, layer=5)
    sidecar = SteeringSidecar.load(v2_path, torch.device("cpu"), hidden_size=16, layer_count=10)
    branch = sidecar.layers[5]
    views = {
        "weights.steering.layers[5].basis": branch.basis,
        "weights.steering.layers[5].read_basis": branch.read_basis,
        "weights.steering.layers[5].strength": branch.strength,
    }
    reloaded = _load_steering_from_views(views)
    assert isinstance(reloaded, SteeringSidecarV2)
    assert list(reloaded.layers.keys()) == [5]
    assert torch.equal(reloaded.layers[5].basis, branch.basis)
    assert torch.equal(reloaded.layers[5].read_basis, branch.read_basis)
    assert torch.equal(reloaded.layers[5].strength, branch.strength)

    # Missing strength fails closed instead of silently dropping steering.
    with pytest.raises(ValueError, match="missing required view"):
        _load_steering_from_views({"weights.steering.layers[5].basis": branch.basis})

    # Mixing schema-v1 and schema-v2 views fails closed.
    mixed = dict(views)
    mixed["weights.steering.layers[2].alpha_tensor"] = torch.tensor([0.5])
    with pytest.raises(ValueError, match="mixes schema-v1 and schema-v2"):
        _load_steering_from_views(mixed)


def test_uses_schema_v2_rejects_malformed_or_oversized_headers(tmp_path: Path):
    from hyperflare_recipes.recipes.deepseek41.steering import _uses_schema_v2

    truncated = tmp_path / "truncated.safetensors"
    truncated.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="invalid or truncated"):
        _uses_schema_v2(truncated)

    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes((1 << 40).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError, match="header size"):
        _uses_schema_v2(oversized)

    bad_json = tmp_path / "bad_json.safetensors"
    payload = b"{not-json"
    bad_json.write_bytes(len(payload).to_bytes(8, "little") + payload)
    with pytest.raises(ValueError, match="UTF-8 JSON"):
        _uses_schema_v2(bad_json)

    bad_meta = tmp_path / "bad_meta.safetensors"
    payload = b'{"__metadata__": ["not", "a", "dict"]}'
    bad_meta.write_bytes(len(payload).to_bytes(8, "little") + payload)
    with pytest.raises(ValueError, match="__metadata__ must be a JSON object"):
        _uses_schema_v2(bad_meta)


def test_sm103_mhc_overlap_has_no_recipe_imports():
    import inspect
    from hyperflare_recipes.components import sm103_mhc_overlap

    source = inspect.getsource(sm103_mhc_overlap)
    assert "hyperflare_recipes.recipes" not in source


def test_prepare_seam_steering_rejects_ineligible_and_fallback_matches():
    from hyperflare_recipes.components.sm103_mhc_overlap import (
        _fallback_subspace_steering,
        prepare_seam_steering,
    )
    from hyperflare_recipes.components.steering import LayerSteeringV2, project_subspace_steering

    basis = torch.zeros(2, 16, dtype=torch.float32)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    strided_strength = torch.tensor([0.5, 0.0, 0.8, 0.0], dtype=torch.float32)[::2]
    assert not strided_strength.is_contiguous()
    branch = LayerSteeringV2(basis=basis, strength=strided_strength)
    assert prepare_seam_steering(branch) is None

    x = torch.randn(3, 16, dtype=torch.bfloat16)
    scale = torch.tensor([[1.0], [0.0], [0.5]], dtype=torch.float32)
    got = _fallback_subspace_steering(x, branch, scale)
    ref = project_subspace_steering(x, basis, strided_strength, scale)
    assert torch.equal(got, ref)
