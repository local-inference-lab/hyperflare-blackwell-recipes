# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU loads of published steering sidecar layouts through the recipe sidecar loaders.

`PUBLISHED_SIDECARS` records the safetensors header of six published steering sidecar
files: metadata, layer indices, field names, dtypes and shapes. Each test writes a file
with exactly that header and deterministic values that satisfy the loader invariants,
then loads it through the sidecar loader that the recipe weight loader calls for
`--steering-sidecar`. The recipe weight loaders need a checkpoint manifest and a CUDA
device, so the tests call those sidecar loaders directly with the hidden size and layer
count that the weight loader passes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.recipes.deepseek41.config import TEXT_GEOMETRY
from hyperflare_recipes.recipes.deepseek41.steering import SteeringSidecar as DeepSeekSteeringSidecar
from hyperflare_recipes.recipes.glm53.steering import SteeringSidecar as GlmSteeringSidecar
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.steering import SteeringSidecar as QwenSteeringSidecar

CPU = torch.device("cpu")
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16}
# GLM-5.3 text geometry that `GlmWeightLoader` requires of the checkpoint config.
GLM53_HIDDEN_SIZE = 4096
GLM53_LAYER_COUNT = 45

PUBLISHED_SIDECARS = {
    "warmind_glm53_duo": {
        "metadata": {
            "strength": "1.35",
            "model": "GLM-5.3-Flash-FP4-Local",
            "manifest_non_sealed_items": "896",
            "regimes": "off(low)+on(max)",
            "layers": "14..42",
            "method": "protected_rank2_attention_output_subspace",
            "sealed_split_untouched": "true",
        },
        "layers": [
            14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        ],
        "fields": {
            "basis": ["F32", [2, 4096]],
            "strength": ["F32", []],
        },
    },
    "warmind_qwen38_v12": {
        "metadata": None,
        "layers": [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
            34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        ],
        "fields": {
            "basis": ["F32", [2, 2560]],
            "strength": ["F32", []],
        },
    },
    "warmind_1214_v1": {
        "metadata": {
            "base_revision": "8108c1f477ea07125394e8be834696f6f9b13cfe",
            "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "recipe": "deepseek41",
            "variant": "warmind-1214-v1.1-rank2",
            "format": "flare-runtime-steering-v1",
        },
        "layers": [
            4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        ],
        "fields": {
            "alpha": ["F32", []],
            "attn_row_gain": ["BF16", [5120]],
            "direction": ["BF16", [5120]],
        },
    },
    "warmind_1017_v11": {
        "metadata": {
            "variant": "warmind-1017-v1.1-rank2",
            "format": "flare-runtime-steering-v1",
            "recipe": "deepseek41",
        },
        "layers": [
            4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        ],
        "fields": {
            "alpha": ["F32", []],
            "attn_row_gain": ["BF16", [5120]],
            "direction": ["BF16", [5120]],
        },
    },
    "warmind_1017_v12": {
        "metadata": {
            "format": "flare-runtime-steering-v1",
            "recipe": "deepseek41",
            "variant": "warmind-1017-v1.2-rank2",
        },
        "layers": [
            4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        ],
        "fields": {
            "alpha": ["F32", []],
            "attn_row_gain": ["BF16", [5120]],
            "direction": ["BF16", [5120]],
        },
    },
    "warmind_qwen4_v1": {
        "metadata": {
            "winning_trial": "20",
            "format": "warmind-qwen4-duo-steering-sidecar",
            "model": "Qwen4-35B-A3B",
            "hard_gates_passed": "False",
        },
        "layers": [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
            37, 38, 39,
        ],
        "fields": {
            "basis": ["F32", [2, 2048]],
            "strength": ["F32", []],
        },
    },
}


def _field_tensor(
    field: str, dtype: torch.dtype, shape: list[int], layer: int, generator: torch.Generator
) -> torch.Tensor:
    """Return one deterministic tensor whose values satisfy the loader invariants."""
    if field == "basis":
        # Reduced QR of a Gaussian matrix returns orthonormal columns, used as the rows.
        matrix = torch.randn((shape[1], shape[0]), generator=generator)
        return torch.linalg.qr(matrix, mode="reduced")[0].t().contiguous().to(dtype)
    if field == "direction":
        vector = torch.randn(shape, generator=generator)
        return (vector / vector.norm()).to(dtype)
    if field == "attn_row_gain":
        # Row gains within 2% of unit gain.
        return (1.0 + 0.02 * torch.randn(shape, generator=generator)).to(dtype)
    # `strength` and `alpha` are positive scalars within 5% of 1.0.
    return torch.tensor(1.0 + 0.01 * (layer % 11 - 5), dtype=dtype)


def _synthesize(name: str, replaced: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Return loader-valid tensors for every key of one published sidecar layout."""
    spec = PUBLISHED_SIDECARS[name]
    generator = torch.Generator().manual_seed(0)
    tensors = {}
    for layer in spec["layers"]:
        for field, (dtype, shape) in spec["fields"].items():
            tensors[f"layers.{layer}.{field}"] = _field_tensor(field, DTYPES[dtype], shape, layer, generator)
    tensors.update(replaced or {})
    return tensors


def _write_published(tmp_path: Path, name: str, tensors: dict[str, torch.Tensor]) -> Path:
    """Write one published sidecar layout and check the file header against the layout."""
    spec = PUBLISHED_SIDECARS[name]
    path = tmp_path / f"{name}.safetensors"
    save_file(tensors, path, metadata=spec["metadata"])
    raw = path.read_bytes()
    header = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])
    assert header.get("__metadata__") == spec["metadata"]
    assert {key: [entry["dtype"], entry["shape"]] for key, entry in header.items() if key != "__metadata__"} == {
        f"layers.{layer}.{field}": geometry
        for layer in spec["layers"]
        for field, geometry in spec["fields"].items()
    }
    return path


def _load_published(name: str, path: Path):
    """Load through the sidecar loader that the recipe weight loader calls for `--steering-sidecar`."""
    if name == "warmind_glm53_duo":
        return GlmSteeringSidecar.load(
            path, CPU, hidden_size=GLM53_HIDDEN_SIZE, layer_count=GLM53_LAYER_COUNT
        )
    if name == "warmind_qwen38_v12":
        return QwenSteeringSidecar.load(
            path, CPU, hidden_size=QWEN38_GEOMETRY.hidden_size, layer_count=QWEN38_GEOMETRY.num_hidden_layers
        )
    if name == "warmind_qwen4_v1":
        return QwenSteeringSidecar.load(
            path, CPU, hidden_size=QWEN4_35B_GEOMETRY.hidden_size, layer_count=QWEN4_35B_GEOMETRY.num_hidden_layers
        )
    return DeepSeekSteeringSidecar.load(
        path, CPU, hidden_size=TEXT_GEOMETRY["hidden_size"], layer_count=TEXT_GEOMETRY["num_hidden_layers"]
    )


def _assert_round_trip(sidecar, name: str, tensors: dict[str, torch.Tensor]) -> None:
    """Check that every loaded layer returns the values that were written for it."""
    for index, layer in sidecar.layers.items():
        written = {field: tensors[f"layers.{index}.{field}"] for field in PUBLISHED_SIDECARS[name]["fields"]}
        if "basis" in written:
            assert torch.equal(layer.basis, written["basis"])
            assert layer.strength == float(written["strength"])
        else:
            assert layer.alpha_tensor.item() == float(written["alpha"])
            assert torch.equal(layer.direction, written["direction"].float())
            assert torch.equal(layer.attention_gain_delta, written["attn_row_gain"].float() - 1.0)


def test_glm53_published_sidecar_loads_every_steered_layer_at_post_o_proj(tmp_path: Path) -> None:
    name = "warmind_glm53_duo"
    tensors = _synthesize(name)
    path = _write_published(tmp_path, name, tensors)

    sidecar = _load_published(name, path)
    assert sorted(sidecar.layers) == list(range(14, 43))
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    # The header names neither a read site nor a read basis, so every layer reads the
    # reduced attention output. A layer that records its read site reports `post_o_proj`.
    assert all(layer.read_basis is None for layer in sidecar.layers.values())
    assert {getattr(layer, "read_site", "post_o_proj") for layer in sidecar.layers.values()} == {"post_o_proj"}
    _assert_round_trip(sidecar, name, tensors)


def test_qwen38_published_sidecar_loads_every_decoder_layer(tmp_path: Path) -> None:
    name = "warmind_qwen38_v12"
    tensors = _synthesize(name)
    path = _write_published(tmp_path, name, tensors)

    sidecar = _load_published(name, path)
    assert sorted(sidecar.layers) == list(range(QWEN38_GEOMETRY.num_hidden_layers))
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    _assert_round_trip(sidecar, name, tensors)


@pytest.mark.parametrize("name", ["warmind_1214_v1", "warmind_1017_v11", "warmind_1017_v12"])
def test_deepseek41_published_sidecar_loads_every_steered_layer(tmp_path: Path, name: str) -> None:
    tensors = _synthesize(name)
    path = _write_published(tmp_path, name, tensors)

    sidecar = _load_published(name, path)
    assert sorted(sidecar.layers) == list(range(4, 37))
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    _assert_round_trip(sidecar, name, tensors)


def test_qwen4_published_sidecar_loads_with_its_custom_v1_format_tag(tmp_path: Path) -> None:
    name = "warmind_qwen4_v1"
    tensors = _synthesize(name)
    path = _write_published(tmp_path, name, tensors)

    # The Qwen recipe loader accepts the published layout: scalar `strength`, rank-2
    # `basis` and a `format` tag outside the two flare-runtime formats.
    sidecar = _load_published(name, path)
    assert sorted(sidecar.layers) == list(range(3, 40))
    assert sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
    _assert_round_trip(sidecar, name, tensors)

    with pytest.raises(ValueError, match="format"):
        SteeringSidecarV2.load(
            path, CPU, hidden_size=QWEN4_35B_GEOMETRY.hidden_size, layer_count=QWEN4_35B_GEOMETRY.num_hidden_layers
        )


@pytest.mark.parametrize(
    "name, field, match",
    [
        ("warmind_glm53_duo", "basis", "unit-norm"),
        ("warmind_glm53_duo", "strength", "negative-strength"),
        ("warmind_qwen38_v12", "basis", "unit-norm"),
        ("warmind_qwen38_v12", "strength", "negative-strength"),
        ("warmind_1214_v1", "direction", "non-unit-norm"),
        ("warmind_1214_v1", "alpha", "non-positive-alpha"),
        ("warmind_qwen4_v1", "basis", "unit-norm"),
        ("warmind_qwen4_v1", "strength", "negative-strength"),
    ],
)
def test_recipe_sidecar_loader_rejects_one_violated_invariant(
    tmp_path: Path, name: str, field: str, match: str
) -> None:
    tensors = _synthesize(name)
    # Doubling a `basis` or `direction` gives norm 2.0. A negative `strength` or `alpha`
    # breaks the nonnegative-strength or positive-alpha requirement.
    key = f"layers.{PUBLISHED_SIDECARS[name]['layers'][0]}.{field}"
    if field in ("strength", "alpha"):
        tensors[key] = torch.tensor(-0.1, dtype=torch.float32)
    else:
        tensors[key] = 2.0 * tensors[key]
    path = _write_published(tmp_path, name, tensors)

    with pytest.raises(ValueError, match=match):
        _load_published(name, path)
