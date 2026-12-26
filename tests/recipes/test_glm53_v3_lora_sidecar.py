# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM attention adapter dispatch and projection parity on a small indexed checkpoint."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2, apply_scaled_lora, gather_token_steering_scale
from hyperflare_recipes.components.steering_header import is_schema_v3_sidecar
from hyperflare_recipes.recipes.glm53.bootstrap import _sidecar_namespace
from hyperflare_recipes.recipes.glm53.recipe import Glm53Parameters
from hyperflare_recipes.recipes.glm53.steering import correct_attention_output, steer_attention
from hyperflare_recipes.recipes.glm53.weights import TEXT_PREFIX, _load_sidecar
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


# An indexed first layer distinguishes checkpoint routing from a periodic layer schedule.
_SHAPES = {
    (0, "q_b_proj"): (16, 5), (0, "kv_a_proj_with_mqa"): (7, 8), (0, "o_proj"): (8, 12),
    (1, "q_proj"): (12, 8), (1, "k_proj"): (12, 8), (1, "v_proj"): (12, 8), (1, "o_proj"): (8, 12),
}


@pytest.fixture
def checkpoint(tmp_path):
    config = SimpleNamespace(hidden_size=8, num_hidden_layers=2, linear_num_heads=4, linear_head_dim=3,
                             num_attention_heads=4, qk_nope_head_dim=3, qk_rope_head_dim=1,
                             v_head_dim=3, q_lora_rank=5, kv_lora_rank=6)
    language = SimpleNamespace(config=config, layers=[SimpleNamespace(block_type=kind)
                               for kind in ("indexed_attention", "linear_attention")])
    save_file({f"{TEXT_PREFIX}.layers.{i}.self_attn.{name}.weight": torch.zeros(shape, dtype=torch.bfloat16)
               for (i, name), shape in _SHAPES.items()}, tmp_path / "model.safetensors")
    return language, inspect_indexed_checkpoint(tmp_path)


@pytest.mark.parametrize("prefix", ["", "model.", "language_model.", "base_model.model.model.language_model."])
@pytest.mark.parametrize("header", [{}, {"schema_version": "3"}, {"format": "flare-runtime-steering-v3"},
                                    {"format": "3"}, {"format": "pt"}, {"format": "pt", "schema_version": "3"}])
def test_peft_inference_matches_weight_budget_and_identity(tmp_path, checkpoint, prefix, header):
    path = tmp_path / "adapter.safetensors"
    key = prefix + "layers.0.self_attn.q_b_proj.lora_"
    assert is_schema_v3_sidecar(header, [key + "A.weight"])
    save_file({key + "A.weight": torch.ones(2, 5), key + "B.weight": torch.ones(16, 2, dtype=torch.bfloat16)},
              path, metadata=header | {"lora_alpha": "6"})
    steering, adapter = _load_sidecar(path, torch.device("cpu"), *checkpoint)
    assert steering is None
    pair = adapter.layers[0].projections["q_b_proj"]
    assert pair.lora_b.eq(3).all()
    params = Glm53Parameters(steering_sidecar=str(path))
    context = ParameterContext()
    assert params.adjust_weights_bytes(0, context) - Glm53Parameters().adjust_weights_bytes(0, context) == 2 * 2 * 21
    assert ("glm53.attention_lora_sidecar_sha256", ParameterScope.TARGET_WEIGHT, adapter.sha256.hex()) in (
        params.manifest_parameters(context))


def test_manifest_hashes_the_inspected_file_even_after_replacement(tmp_path, monkeypatch):
    path = tmp_path / "adapter.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    save_file({"layers.1.q_proj.lora_a": torch.ones(1, 8), "layers.1.q_proj.lora_b": torch.ones(12, 1)}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    replacement.write_bytes(b"replacement")
    original_open = Path.open

    def replace_after_open(self, *args, **kwargs):
        stream = original_open(self, *args, **kwargs)
        if self == path and replacement.exists():
            replacement.replace(path)
        return stream

    monkeypatch.setattr(Path, "open", replace_after_open)
    entries = Glm53Parameters(steering_sidecar=str(path)).manifest_parameters(ParameterContext())
    assert ("glm53.attention_lora_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest) in entries
    assert path.read_bytes() == b"replacement"


@pytest.mark.parametrize("header", [{"format": "pt"}, {"format": "pt", "schema_version": "2"},
                                    {"format": "flare-runtime-steering-v2", "schema_version": "3"}])
def test_non_lora_pt_and_conflicting_headers_are_rejected(tmp_path, header):
    path = tmp_path / "basis.safetensors"
    tensors = {"layers.0.basis": torch.eye(1, 8), "layers.0.strength": torch.ones(1)}
    save_file(tensors, path, metadata=header)
    assert not is_schema_v3_sidecar(header, tensors)
    with pytest.raises(ValueError, match="format|schema_version"):
        SteeringSidecarV2.load(path, torch.device("cpu"), hidden_size=8)


@pytest.mark.parametrize("bad", ["missing", "directory", b"", b"short", b"\xff" * 8,
                                 (3).to_bytes(8, "little") + b"{\xff}", (2).to_bytes(8, "little") + b"{!",
                                 "truncated"])
def test_invalid_sidecar_fails_planning_and_dispatch(tmp_path, checkpoint, bad):
    path = tmp_path / "bad.safetensors"
    if bad == "directory":
        path.mkdir()
    elif bad == "truncated":
        save_file({"layers.1.q_proj.lora_a": torch.ones(2, 8)}, path)
        path.write_bytes(path.read_bytes()[:-1])
    elif isinstance(bad, bytes):
        path.write_bytes(bad)
    params = Glm53Parameters(steering_sidecar=str(path))
    with pytest.raises(UsageError, match="--steering-sidecar"):
        params.adjust_weights_bytes(0, ParameterContext())
    with pytest.raises(UsageError, match="--steering-sidecar"):
        params.manifest_parameters(ParameterContext())
    with pytest.raises(ValueError, match="sidecar|safetensors"):
        _load_sidecar(path, torch.device("cpu"), *checkpoint)


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("peft", [False, True])
@torch.no_grad()
def test_owned_rows_and_reduced_head_partials(tmp_path, checkpoint, world, peft):
    gen = torch.Generator().manual_seed(765)
    path = tmp_path / "attention.safetensors"
    tensors = {}
    reference = {}
    for (index, name), (n, k) in _SHAPES.items():
        a = torch.randn(3, k, generator=gen, dtype=torch.bfloat16)
        b = torch.randn(n, 3, generator=gen)
        reference[index, name] = a.float(), b.bfloat16().float()
        if peft:
            prefix = f"model.layers.{index}.self_attn.{name}.lora_"
            tensors[prefix + "A.weight"], tensors[prefix + "B.weight"] = a, b
        else:
            prefix = f"layers.{index}.{name}.lora_"
            tensors[prefix + "a"], tensors[prefix + "b"] = a, b
    save_file(tensors, path, metadata={"format": "flare-runtime-steering-v3", "schema_version": "3",
                                       "lora_alpha": "12", "alpha_folded": "TrUe"})
    shards = [TensorParallelShard(rank, world) for rank in range(world)]
    adapters = [_load_sidecar(path, torch.device("cpu"), *checkpoint, shard=shard)[1] for shard in shards]
    context = ParameterContext(world_size=world)
    params = Glm53Parameters(steering_sidecar=str(path))
    full_bytes = 2 * 3 * sum(n + k for n, k in _SHAPES.values())
    local_bytes = 2 * 3 * (16 + 12 + 4 * 12) // world if world > 1 else 0
    assert params.adjust_weights_bytes(0, context) - Glm53Parameters().adjust_weights_bytes(0, context) == (
        full_bytes + local_bytes)
    scales = gather_token_steering_scale(torch.tensor([0.5, -0.0, 1.0]), torch.arange(16) % 4)
    for (index, name), (n, k) in _SHAPES.items():
        a, b = reference[index, name]
        x = torch.randn(16, k, generator=gen, dtype=torch.bfloat16)
        base = torch.randn(16, n, generator=gen)
        expected = base + scales * ((x.float() @ a.T) @ b.T)
        parts = []
        for shard, adapter in zip(shards, adapters, strict=True):
            layer = adapter.layers[index]
            owned = slice(*shard.partition(16))
            full = layer.for_shard(shard, row_owned=True).projections[name]
            actual = full.apply(base[owned].clone(), x[owned], scales[owned])
            torch.testing.assert_close(actual, expected[owned], rtol=1e-5, atol=1e-5)
            local = layer.for_shard(shard, row_owned=False).projections[name]
            if name == "o_proj":
                part = local.apply(base / world, x[:, slice(*shard.partition(k))], scales)
            elif name == "kv_a_proj_with_mqa":
                torch.testing.assert_close(local.apply(base.clone(), x, scales), expected)
                continue
            else:
                part = local.apply(base[:, slice(*shard.partition(n))].clone(), x, scales)
            parts.append(part)
        if parts:
            actual = sum(parts) if name == "o_proj" else torch.cat(parts, dim=1)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("index,name", [(1, "b_proj"), (1, "f_a_proj"), (1, "f_b_proj"), (1, "g_a_proj"),
                                        (1, "g_b_proj"), (0, "q_a_proj"), (0, "kv_b_proj")])
def test_unversioned_peft_cannot_target_gates_or_absorbed_weights(tmp_path, checkpoint, index, name):
    path = tmp_path / "invalid.safetensors"
    prefix = f"layers.{index}.self_attn.{name}.lora_"
    save_file({prefix + "A.weight": torch.ones(1, 8), prefix + "B.weight": torch.ones(12, 1)}, path)
    with pytest.raises(ValueError, match="unsupported GLM"):
        _load_sidecar(path, torch.device("cpu"), *checkpoint)


def _mixed_tensors(read_width=12):
    return {
        "layers.1.basis": torch.eye(1, 8, dtype=torch.bfloat16),
        "layers.1.strength": torch.tensor([0.5]),
        "layers.1.read_basis": torch.ones(1, read_width),
        "layers.1.o_proj.lora_a": torch.ones(2, 12, dtype=torch.float16),
        "layers.1.o_proj.lora_b": torch.ones(8, 2, dtype=torch.bfloat16),
    }


@pytest.mark.parametrize("version,site", [("1", "post_o_proj"), ("2", "post_o_proj"), ("2", "pre_o_proj")])
def test_steering_only_dispatch_preserves_file_identity(tmp_path, checkpoint, version, site):
    path = tmp_path / "directions.safetensors"
    tensors = {"layers.1.basis": torch.eye(1, 8), "layers.1.strength": torch.tensor(0.5)}
    if site == "pre_o_proj":
        tensors["layers.1.read_basis"] = torch.ones(1, 12)
    save_file(tensors, path, metadata={"schema_version": version, "read_site": site})
    steering, adapter = _load_sidecar(path, torch.device("cpu"), *checkpoint)
    assert adapter is None and steering.layers[1].read_site == site
    assert steering.sha256 == hashlib.sha256(path.read_bytes()).digest()
    assert _sidecar_namespace(SimpleNamespace(steering=steering, attention_lora=None)) == {
        "steering_sidecar_sha256": steering.sha256.hex()}
    assert torch.equal(steering.layers[1].basis, tensors["layers.1.basis"])


@pytest.mark.parametrize("header", [{"schema_version": "3"}, {"format": "flare-runtime-steering-v3"},
                                    {"format": "pt", "schema_version": "3"}])
@pytest.mark.parametrize("site", ["pre_o_proj", "post_o_proj"])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_mixed_identity_budget_and_projection_order(tmp_path, checkpoint, header, site, world):
    path = tmp_path / "mixed.safetensors"
    pre = site == "pre_o_proj"
    read_width = 12 if pre else 8
    save_file(_mixed_tensors(read_width), path, metadata=header | {"read_site": site})
    shard = TensorParallelShard(world - 1, world)
    steering, adapter = _load_sidecar(path, torch.device("cpu"), *checkpoint, shard=shard)
    digest = hashlib.sha256(path.read_bytes()).digest()
    assert steering.sha256 == adapter.sha256 == digest
    assert _sidecar_namespace(SimpleNamespace(steering=steering, attention_lora=adapter)) == {
        "attention_lora_sidecar_sha256": digest.hex()}
    params = Glm53Parameters(steering_sidecar=str(path))
    context = ParameterContext(world_size=world)
    assert ("glm53.attention_lora_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest.hex()) in (
        params.manifest_parameters(context))
    head_columns = 12 // world if world > 1 else 0
    expected = 4 * (8 + 1 + read_width + (head_columns if pre else 0)) + 2 * 2 * (12 + 8 + head_columns)
    assert params.adjust_weights_bytes(0, context) - Glm53Parameters().adjust_weights_bytes(0, context) == expected

    layer = steering.layers[1].for_attention(shard, row_shard=False)
    lora = adapter.layers[1].for_shard(shard, row_owned=False)
    scale = torch.tensor([[0.0], [-0.0], [0.5], [1.0]])
    h = torch.ones(4, 12 // world, dtype=torch.bfloat16)
    original_h = h.clone()
    base = torch.full((4, 8), 4.0, dtype=torch.bfloat16)
    base[:2, :2] = torch.tensor([0x8000, 0x7FC5], dtype=torch.uint16).view(torch.bfloat16)
    original = base.clone()
    partial = correct_attention_output(base, h, layer, scale, attention_lora=lora)
    assert partial is base and torch.equal(h, original_h)
    assert torch.equal(partial[:2].view(torch.uint16), original[:2].view(torch.uint16))
    # Identical head partitions let a sum stand in for the reduction on active rows.
    expected = original[2:].float() + scale[2:] * (2 * h.shape[1])
    if pre:
        expected[:, :1] -= scale[2:] * (0.5 * h.shape[1])
        assert torch.equal(partial[2:].float(), expected)
    else:
        assert torch.equal(partial[2:].float(), expected)
        reduced = partial.clone()
        reduced[2:] *= world
        actual = steer_attention(reduced, layer, scale)
        expected *= world
        expected[:, :1] -= scale[2:] * 0.5 * expected.sum(1, keepdim=True)
        assert torch.equal(actual[2:].float(), expected)
        assert torch.equal(actual[:2].view(torch.uint16), original[:2].view(torch.uint16))


@pytest.mark.parametrize("header", [{}, {"format": "pt"}, {"format": "3"}, {"schema_version": "2"},
                                    {"schema_version": "3", "format": "flare-runtime-steering-v2"}])
def test_mixed_requires_unambiguous_v3_header(tmp_path, checkpoint, header):
    path = tmp_path / "mixed.safetensors"
    save_file(_mixed_tensors(), path, metadata=header | {"read_site": "pre_o_proj"})
    with pytest.raises(ValueError, match="schema v3"):
        _load_sidecar(path, torch.device("cpu"), *checkpoint)
    params = Glm53Parameters(steering_sidecar=str(path))
    for call in (lambda: params.adjust_weights_bytes(0, ParameterContext()),
                 lambda: params.manifest_parameters(ParameterContext())):
        with pytest.raises(UsageError, match="schema v3"):
            call()


@pytest.mark.parametrize("case,reason", [
    ("post", "read_basis"), ("site", "read_site"), ("missing", "read_basis"), ("invalid", "unit-norm"),
    ("duplicate", "duplicate"), ("extra", "unexpected"), ("fold", "agree"), ("flag", "true or false"),
    ("overflow", "finite"), ("repeated header", "header JSON"),
])
def test_mixed_rejection_precedes_persistent_allocation(tmp_path, checkpoint, monkeypatch, case, reason):
    from hyperflare_recipes.components import steering
    from hyperflare_recipes.recipes.glm53 import lora

    def reject_allocation(*args, **kwargs):
        pytest.fail("invalid sidecar reserved persistent storage")

    monkeypatch.setattr(steering, "persistent_empty", reject_allocation)
    monkeypatch.setattr(lora, "persistent_empty", reject_allocation)
    path = tmp_path / "invalid.safetensors"
    tensors = _mixed_tensors()
    fields = {"schema_version": "3", "read_site": "pre_o_proj"}
    if case == "post":
        fields["read_site"] = "post_o_proj"
    elif case == "site":
        fields["read_site"] = "unknown"
    elif case == "missing":
        del tensors["layers.1.read_basis"]
    elif case == "invalid":
        tensors.update({key.replace("layers.1", "layers.0"): value.clone() for key, value in tensors.items()
                        if ".lora_" not in key})
        tensors["layers.1.basis"] *= 2
    elif case == "duplicate":
        tensors["layers.01.o_proj.lora_a"] = torch.ones(2, 12)
    elif case == "extra":
        tensors["layers.0.o_proj.bias"] = torch.zeros(8)
    elif case == "fold":
        fields.update(alpha_folded="true", scale_folded_into_b="False")
    elif case == "flag":
        fields["scale_folded_into_b"] = "yes"
    elif case == "overflow":
        tensors["layers.1.o_proj.lora_b"] = torch.full((8, 2), torch.finfo(torch.float32).max)
    elif case == "repeated header":
        fields["other_key"] = "post_o_proj"
    save_file(tensors, path, metadata=fields)
    if case == "repeated header":
        path.write_bytes(path.read_bytes().replace(b'"other_key"', b'"read_site"'))
    with pytest.raises(ValueError, match=reason):
        _load_sidecar(path, torch.device("cpu"), *checkpoint)


def test_compiled_projection_preserves_disabled_bf16_payloads():
    project = torch.compile(apply_scaled_lora, backend="eager", fullgraph=True)
    base = torch.tensor([[0x8000, 0x7FC5], [0x7F81, 0x8000], [0, 0]], dtype=torch.uint16).view(torch.bfloat16)
    x = torch.ones(3, 5, dtype=torch.bfloat16)
    a = torch.ones(3, 5, dtype=torch.bfloat16)
    b = torch.ones(2, 3)
    for s in (1.0, 0.0, 0.5):
        result = project(base, x, a, b, torch.tensor([[0.0], [-0.0], [s]]))
        assert torch.equal(result[:2].view(torch.uint16), base[:2].view(torch.uint16))
        assert result[2].eq(s * 15).all()
