# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 per-request schema-v2 subspace steering and tensor-parallel bindings."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import MAX_SUBSPACE_RANK, STEERING_BUFFER, STEERING_PARAMETER
from hyperflare_recipes.recipes.glm53 import contract as glm_contract
from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
from hyperflare_recipes.recipes.glm53 import stack as glm_stack
from hyperflare_recipes.recipes.glm53.batch import BatchInputs, PreparedBatch
from hyperflare_recipes.recipes.glm53.lora import LayerAttentionLora, LoraProjection
from hyperflare_recipes.recipes.glm53.speculative import PreparedRound
from hyperflare_recipes.recipes.glm53.steering import (
    LayerSteering, SteeringSidecar, project_attention_output, projection_input_widths, steer_attention,
)
from ignition.components.sampling import DeviceRequestState
from ignition.components.state import StateLayout
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views


def _orthonormal_basis(rank: int, hidden_size: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _write_sidecar(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


def test_glm53_recipe_imports_without_torch_or_safetensors() -> None:
    script = (
        "import sys\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters\n"
        "assert RECIPE.name == 'glm53'\n"
        "assert isinstance(RECIPE.parameters, Glm53Parameters)\n"
        "assert RECIPE.parameters.steering_sidecar is None\n"
        "forbidden = {'torch', 'triton', 'safetensors'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in glm53/recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_cli_help_exposes_steering_sidecar_without_torch() -> None:
    script = (
        "import contextlib, io, sys\n"
        "from ignition.cli import main\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    for alias in ('glm-5.3-flash', 'glm-5.3-flash-nvfp4'):\n"
        "        try:\n"
        "            main(['export', alias, '--help'], recipes=(RECIPE,))\n"
        "        except SystemExit as err:\n"
        "            assert err.code == 0\n"
        "assert '--steering-sidecar' in buf.getvalue()\n"
        "forbidden = {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml', 'safetensors', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports during glm53 --help: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_parameters_validate_steering_sidecar(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters

    ckpt = RECIPE.checkpoints[0]
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)

    # Default unsteered validates cleanly.
    Glm53Parameters().validate(ctx)

    # Existing sidecar file validates cleanly.
    sidecar_file = tmp_path / "glm53-duo.safetensors"
    sidecar_file.write_bytes(b"placeholder")
    params = Glm53Parameters(steering_sidecar=str(sidecar_file))
    params.validate(ctx)

    # Missing path fails closed with UsageError.
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        Glm53Parameters(steering_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)

    # Blank string fails fast in __post_init__.
    with pytest.raises(ValueError, match="non-empty path string"):
        Glm53Parameters(steering_sidecar="   ")


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("basis_dtype", [torch.float32, torch.bfloat16])
def test_glm53_steering_sidecar_load_and_projection(
    tmp_path: Path,
    rank: int,
    basis_dtype: torch.dtype,
) -> None:
    hidden = 64
    basis = _orthonormal_basis(rank, hidden, seed=10 + rank).to(basis_dtype)
    sidecar_path = _write_sidecar(
        tmp_path / f"rank{rank}_{basis_dtype}.safetensors",
        {
            "layers.5.strength": torch.tensor(1.0, dtype=torch.float32),
            "layers.5.basis": basis,
            "layers.12.strength": torch.tensor(0.5, dtype=torch.float32),
            "layers.12.basis": _orthonormal_basis(rank, hidden, seed=99 + rank).to(basis_dtype),
        },
    )
    loaded = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=45)
    assert sorted(loaded.layers) == [5, 12]
    assert loaded.sha256 == hashlib.sha256(sidecar_path.read_bytes()).digest()
    assert loaded.layers[5].basis.dtype == torch.float32
    assert loaded.layers[5].basis.shape == (rank, hidden)

    # Verify declare_weights discovers SteeringSidecar basis tensors under the steering component.
    @dataclass(frozen=True)
    class _StubWeights:
        steering: SteeringSidecar
    decl = declare_weights(_StubWeights(steering=loaded), components={"steering": "steering"})
    views = list(declared_views(decl))
    assert len(views) == 2
    assert all(v[0].startswith("weights.steering.layers[") and v[0].endswith("].basis") for v in views)

    # Verify alpha=0 is bitwise pristine and alpha=1 erases the rank-K subspace.
    torch.manual_seed(7)
    x = torch.randn((4, hidden), dtype=torch.bfloat16)
    zero_scales = torch.zeros((4, 1), dtype=torch.float32)
    out_zero = steer_attention(x, loaded.layers[5], zero_scales)
    assert torch.equal(out_zero, x)

    mixed_scales = torch.tensor([[0.0], [0.5], [1.0], [1.0]], dtype=torch.float32)
    out_mixed = steer_attention(x, loaded.layers[5], mixed_scales)
    assert torch.equal(out_mixed[0], x[0])

    b_f32 = loaded.layers[5].basis
    # Full removal (scale=1, strength=1) zeroes projection onto the orthonormal basis.
    proj_full = (out_mixed[2:].float() @ b_f32.T).abs().max().item()
    assert proj_full < 5e-2 if basis_dtype == torch.bfloat16 else proj_full < 1e-2

    # Half removal (scale=0.5, strength=1) halves the projection component.
    orig_proj = x[1:2].float() @ b_f32.T
    half_proj = out_mixed[1:2].float() @ b_f32.T
    torch.testing.assert_close(half_proj, 0.5 * orig_proj, atol=2e-2, rtol=5e-2)


def test_glm53_steering_sidecar_validation_rejects_malformed(tmp_path: Path) -> None:
    hidden = 32
    valid_b = _orthonormal_basis(2, hidden, seed=1)

    # Out-of-range layer index.
    p = _write_sidecar(
        tmp_path / "oob.safetensors",
        {"layers.45.strength": torch.tensor(1.0), "layers.45.basis": valid_b},
    )
    with pytest.raises(ValueError, match="outside the GLM-5.3 decoder"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    assert MAX_SUBSPACE_RANK == 3
    # Rank > MAX_SUBSPACE_RANK.
    p = _write_sidecar(
        tmp_path / "big_rank.safetensors",
        {
            "layers.0.strength": torch.tensor(1.0),
            "layers.0.basis": _orthonormal_basis(MAX_SUBSPACE_RANK + 1, hidden, seed=2),
        },
    )
    with pytest.raises(ValueError, match="1 <= rank <="):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-orthogonal rows.
    non_orth = torch.stack([valid_b[0], valid_b[0]], dim=0)
    p = _write_sidecar(
        tmp_path / "non_orth.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": non_orth},
    )
    with pytest.raises(ValueError, match="must be orthogonal"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-unit-norm row.
    bad_norm = valid_b.clone()
    bad_norm[0] *= 2.0
    p = _write_sidecar(
        tmp_path / "bad_norm.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": bad_norm},
    )
    with pytest.raises(ValueError, match="zero or unit-norm"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Negative strength.
    p = _write_sidecar(
        tmp_path / "neg.safetensors",
        {"layers.1.strength": torch.tensor(-0.1), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="negative-strength"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Positive strength with all-zero basis.
    p = _write_sidecar(
        tmp_path / "zero_basis.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": torch.zeros((2, hidden))},
    )
    with pytest.raises(ValueError, match="all-zero basis"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Zero effective layers.
    p = _write_sidecar(
        tmp_path / "zero_strength.safetensors",
        {"layers.1.strength": torch.tensor(0.0), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="at least one positive-strength layer"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)


def test_glm53_post_projection_read_basis_and_vector_strength(tmp_path: Path) -> None:
    hidden = 64
    basis = _orthonormal_basis(3, hidden, seed=31)
    gen = torch.Generator().manual_seed(32)
    read = torch.randn((3, hidden), generator=gen) * 0.25
    strength = torch.tensor([0.25, 0.5, 1.5], dtype=torch.float32)
    path = tmp_path / "post_projection.safetensors"
    save_file(
        {"layers.3.basis": basis, "layers.3.read_basis": read, "layers.3.strength": strength},
        path,
        metadata={
            "schema_version": "2",
            "format": "flare-runtime-steering-v2",
            "read_site": "post_o_proj",
            "read_basis_norm_convention": "unnormalized_oblique_projection",
        },
    )
    loaded = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=hidden, layer_count=45)
    layer = loaded.layers[3]
    torch.testing.assert_close(layer.read_basis, read, atol=0, rtol=0)
    torch.testing.assert_close(layer.strength, strength, atol=0, rtol=0)

    x = torch.randn((4, hidden), generator=gen, dtype=torch.float32)
    x[0, 0] = -0.0
    x[1, 0].view(torch.int32).fill_(0x7FC01234)
    original = x.clone()
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]], dtype=torch.float32)
    expected = original.clone()
    expected[2:] -= ((original[2:] @ read.T) * (scales[2:] * strength)) @ basis
    result = steer_attention(x, layer, scales)
    assert result is not x
    assert torch.equal(x.view(torch.int32), original.view(torch.int32))
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))

    declaration = declare_weights({"steering": loaded}, components={"steering": "steering"})
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    assert views.keys() == {
        "steering.layers[3].basis",
        "steering.layers[3].read_basis",
        "steering.layers[3].strength",
    }
    for field, tensor in views.items():
        assert tensor is getattr(layer, field.rsplit(".", 1)[1])


def test_glm53_sidecar_requires_explicit_input_widths_and_read_site(tmp_path: Path) -> None:
    hidden = 32
    tensors = {
        "layers.0.basis": _orthonormal_basis(1, hidden, seed=41),
        "layers.0.strength": torch.tensor(1.0),
        "layers.0.read_basis": torch.ones((1, 2 * hidden)),
    }
    pre_path = tmp_path / "pre_projection.safetensors"
    save_file(
        tensors,
        pre_path,
        metadata={"schema_version": "2", "format": "flare-runtime-steering-v2", "read_site": "pre_o_proj"},
    )
    with pytest.raises(ValueError, match="requires checkpoint projection widths"):
        SteeringSidecar.load(pre_path, torch.device("cpu"), hidden_size=hidden, layer_count=45)
    with pytest.raises(ValueError, match="cover every decoder layer"):
        SteeringSidecar.load(pre_path, torch.device("cpu"), hidden_size=hidden, layer_count=45,
                             pre_o_proj_widths=(2 * hidden,))

    save_file(tensors, pre_path, metadata={"format": "flare-runtime-steering-v2", "read_site": "pre_o_proj"})
    with pytest.raises(ValueError, match="requires schema v2"):
        SteeringSidecar.load(pre_path, torch.device("cpu"), hidden_size=hidden, pre_o_proj_widths=(2 * hidden,))

    ambiguous_path = _write_sidecar(tmp_path / "ambiguous_projection.safetensors", tensors)
    with pytest.raises(ValueError, match=rf"read_basis requires \[R,{hidden}\] for post_o_proj"):
        SteeringSidecar.load(ambiguous_path, torch.device("cpu"), hidden_size=hidden, layer_count=45)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_pre_o_proj_uses_checkpoint_block_order_and_attention_partition(tmp_path, world):
    language = SimpleNamespace(
        config=SimpleNamespace(linear_num_heads=4, linear_head_dim=2, num_attention_heads=4, v_head_dim=5),
        layers=[SimpleNamespace(block_type=kind) for kind in ("indexed_attention", "linear_attention")],
    )
    widths = projection_input_widths(language)
    assert widths == (20, 8)
    gen = torch.Generator().manual_seed(36)
    tensors = {}
    for i, width in enumerate(widths):
        tensors[f"layers.{i}.basis"] = _orthonormal_basis(3, 8, seed=i)
        tensors[f"layers.{i}.read_basis"] = torch.randn(3, width, generator=gen)
        tensors[f"layers.{i}.strength"] = torch.tensor([0.25, 1.5, 0.5]) if i else torch.tensor(0.75)
    path = tmp_path / "inputs.safetensors"
    save_file(tensors, path, metadata={"schema_version": "2", "read_site": "pre_o_proj"})
    shards = [TensorParallelShard(rank, world) for rank in range(world)]
    sidecars = [SteeringSidecar.load(path, torch.device("cpu"), hidden_size=8, pre_o_proj_widths=widths, shard=shard)
                for shard in shards]
    assert sidecars[0].sha256 == hashlib.sha256(path.read_bytes()).digest()
    scales = torch.tensor([[0.0], [0.5], [1.0], [-0.0]])
    for i, layer in sidecars[0].layers.items():
        assert layer.is_pre_o_proj
        h = torch.randn(4, widths[i], generator=gen)
        weight = torch.randn(8, widths[i], generator=gen)
        x = h @ weight.T
        expected = x - ((h @ tensors[f"layers.{i}.read_basis"].T) * scales * layer.strength) @ layer.basis
        partials, owned = [], []
        for shard, sidecar in zip(shards, sidecars, strict=True):
            start, end = shard.partition(widths[i])
            local = sidecar.layers[i].for_attention(shard, row_shard=False)
            partials.append(project_attention_output(
                lambda v: v @ weight[:, start:end].T, h[:, start:end], local, scales))
            rows = slice(*shard.partition(len(h)))
            owned.append(project_attention_output(
                lambda v: v @ weight.T, h[rows], sidecar.layers[i].for_attention(shard, row_shard=True), scales[rows]))
        torch.testing.assert_close(sum(partials), expected)
        torch.testing.assert_close(torch.cat(owned), expected)
        with pytest.raises(ValueError, match="per-token scale"):
            project_attention_output(lambda v: v @ weight.T, h, layer, None)
        with pytest.raises(ValueError, match="projection input"):
            steer_attention(x, layer, scales)


@dataclass
class _PreProjectionStage:
    steering: LayerSteering
    h: torch.Tensor
    weight: torch.Tensor
    scales: torch.Tensor

    def __call__(self):
        return project_attention_output(torch.nn.functional.linear, self.h, self.steering, self.scales,
                                        weight=self.weight)


def _write_pre_projection(path, hidden, width):
    # Dyadic values keep all BF16 partial sums exact while distinguishing the four head partitions.
    bands = torch.arange(1, 5, dtype=torch.float32).repeat_interleave(width // 4)
    read = torch.stack((bands, torch.ones_like(bands))) / width
    save_file({"layers.0.basis": torch.eye(2, hidden), "layers.0.read_basis": read,
               "layers.0.strength": torch.tensor([0.5, 1.5])}, path,
              metadata={"schema_version": "2", "read_site": "pre_o_proj"})
    return read


def _projection_stage(layer, shard):
    hidden, width = layer.basis.shape[1], layer.read_basis.shape[1]
    device = layer.basis.device
    start, end = shard.partition(width)
    bands = 1 + torch.arange(start, end, device=device) // (width // 4)
    h = (torch.tensor([[1], [2], [4]], device=device) * bands).bfloat16()
    weight = torch.full((hidden, end - start), 1 / width, dtype=torch.bfloat16, device=device)
    scales = torch.tensor([[0.0], [0.5], [1.0]], device=device)
    return _PreProjectionStage(layer.for_attention(shard, row_shard=False), h, weight, scales)


@pytest.mark.parametrize("width", [8192, 16384])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_pre_o_proj_head_ranks_bind_one_signature(tmp_path, width, world_size):
    from ignition.preparation.aot import _signature
    from tests.components._triton_test_support import compile_and_check_aot_guards

    path = tmp_path / "heads.safetensors"
    read = _write_pre_projection(path, 8, width)
    signatures, stages = set(), []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        sidecar = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=8, pre_o_proj_widths=(width,), shard=shard)
        layer = sidecar.layers[0]
        stage = _projection_stage(layer, shard)
        stages.append(stage)
        local = stage.steering.read_basis
        start, end = shard.partition(width)
        assert local.storage_offset() == 0 and local.is_contiguous()
        assert torch.equal(local, read[:, start:end])
        signatures.add(_signature((local,)))
        assert stage.steering.head_read_basis is None
        assert layer.for_attention(shard, row_shard=True) is layer
        assert torch.equal(layer.read_basis, read)
        if world_size == 1:
            assert stage.steering is layer
        else:
            decl = declare_weights({"steering": sidecar}, components={"steering": "steering"})
            views = {name: tensor for name, _, tensor, _, _ in declared_views(decl)}
            assert views["steering.layers[0].head_read_basis"] is local
            assert views["steering.layers[0].read_basis"] is layer.read_basis
    assert len(signatures) == 1
    if world_size > 1:
        compiled = compile_and_check_aot_guards(stages[0], stages[1])
        for stage in stages:
            assert compiled.guard_check(stage)
            torch.testing.assert_close(compiled(stage), stage(), rtol=0, atol=0)


@pytest.mark.parametrize("loaded_world", [1, 4])
def test_pre_o_proj_rejects_missing_or_wrong_head_partition(tmp_path, loaded_world):
    path = tmp_path / "heads.safetensors"
    _write_pre_projection(path, 8, 32)
    sidecar = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=8, pre_o_proj_widths=(32,),
                                   shard=TensorParallelShard(0, loaded_world))
    with pytest.raises(ValueError, match="head_read_basis loaded for TP2"):
        sidecar.layers[0].for_attention(TensorParallelShard(0, 2), row_shard=False)


@torch.no_grad()
def _run_pre_projection_rank(rank, world, root):
    import torch.distributed as dist
    from ignition import runtime_patches
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.device_binding import bind_device

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    runtime_patches.apply()
    dist.init_process_group("nccl", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=world,
                            device_id=device)
    try:
        shard = TensorParallelShard(rank, world)
        for width in (8192, 16384):
            sidecar = SteeringSidecar.load(root / f"{width}.safetensors", device, hidden_size=4096,
                                           pre_o_proj_widths=(width,), shard=shard)
            layer = sidecar.layers[0]
            stage = _projection_stage(layer, shard)
            archive = root / f"{width}.pt"
            if rank == 0:
                compiled = aot_forward(stage, options={"compile_threads": 1, "max_autotune": False})
                compiled.save_compiled_function(str(archive))
            dist.barrier()
            with archive.open("rb") as file, bind_device(device):
                compiled = torch.compiler.load_compiled_function(file)
            assert compiled.guard_check(stage)
            partial = compiled(stage)
            raw = stage.h @ stage.weight.T
            assert torch.equal(partial[0].view(torch.uint16), raw[0].view(torch.uint16))
            dist.all_reduce(partial)
            full = _projection_stage(layer, TensorParallelShard(0, 1))
            expected = full()
            unsteered = full.h @ full.weight.T
            assert torch.equal(partial[0].view(torch.uint16), unsteered[0].view(torch.uint16))
            assert (expected[1:, 0] != unsteered[1:, 0]).all()
            torch.testing.assert_close(partial, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
                    reason="requires FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1")
@pytest.mark.parametrize("world", [2, 4])
def test_pre_projection_tp_matches_full_width(tmp_path, world):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} assigned GPUs")
    for width in (8192, 16384):
        _write_pre_projection(tmp_path / f"{width}.safetensors", 4096, width)
    mp.spawn(_run_pre_projection_rank, args=(world, tmp_path), nprocs=world)


def test_kda_prefill_steering_keeps_mxfp8_projection():
    # Triton selects the interpreter when the kernels are imported.
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _check_kda_prefill():
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import gated_norm, sm103_projection
    from hyperflare_recipes.recipes.glm53 import kda

    rows, heads, width = 128, 16, 2048
    scratch = kda.KDAScratch.allocate(rows, heads, "cpu")
    state = kda.DeltaState.allocate(2, "cpu", heads=heads, channels=3 * width)
    metadata = kda.DeltaMetadata.allocate(1, "cpu")
    module = SimpleNamespace(num_heads=64, head_dim=128, conv_kernel_size=4,
                             o_norm=SimpleNamespace(activation="sigmoid", variance_epsilon=1e-6),
                             forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0))
    source = SimpleNamespace(ndim=2, shape=(rows, 4096), dtype=torch.bfloat16, device=torch.device("cuda:0"))
    weights = dict(input_proj=object(), f_b_proj=object(), g_a_proj=object(), g_b_proj=object(),
                   o_proj=MXFP8LinearWeight(None, width, width, 4096), A_log=torch.ones(heads), dt_bias=torch.ones(width))
    weights["conv1d.weight"] = torch.ones(3 * width, 4)
    weights["o_norm.weight"] = torch.ones(128)
    weights["o_norm.weight"][0] = 1.03125  # BF16 distinguishes this value from its MXFP8 rounding.
    rec = torch.full((rows, heads, 128), 8.0, dtype=torch.bfloat16)
    gate = torch.zeros_like(rec)
    live = torch.tensor([rows - 1], dtype=torch.int32)
    scales = torch.ones(rows, 1)
    scales[:2, 0] = torch.tensor([0.0, 0.5])
    basis = torch.eye(1, 2)
    pre = LayerSteering(1.0, basis, torch.eye(1, width), "pre_o_proj")
    planes, gated = [], []

    def launch(kernel, compiled, args, grid, **options):
        kernel[grid](*args, **options)
        gated.append(args[3])

    def project(source, *, encoded_bases, weight):
        # Project the first two encoded columns with an identity weight.
        planes.append(tuple(base.view(torch.uint8) for base in encoded_bases))
        values, compact, _ = encoded_bases
        return (values[:, :2].float() * torch.exp2(compact[0, :, :1].float() - 127)).bfloat16()

    # Only device declarations and the GEMM are replaced. The fused norm and steering run on CPU.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sm103_projection, "is_sm103", lambda device: False)
        mp.setattr(mxfp8, "dense_rows_from_bases", mxfp8.MXFP8Rows)
        mp.setattr(mxfp8, "dense_scale_storage", lambda storage: storage)
        mp.setattr(gated_norm, "launch_triton", launch)
        mp.setattr(kda, "prepare_projection", lambda *args, **kwargs: SimpleNamespace(**kwargs))
        for backend in (kda.short_conv, kda.kda_prefill):
            mp.setattr(backend, "invocation_from_tensors", lambda **inputs: inputs)
            mp.setattr(backend, "plan", lambda caps, invocation: (caps, invocation))
        mp.setattr(kda, "prepare_sequence_binding", lambda plan, *args, **kwargs: plan)
        lora = LayerAttentionLora({"o_proj": LoraProjection(torch.eye(1, width, dtype=torch.bfloat16),
                                                            torch.ones(2, 1, dtype=torch.bfloat16))}, heads=heads)
        for steering, adapter in ((None, None), (LayerSteering(1.0, basis), None), (pre, None),
                                  (None, lora), (pre, lora)):
            op = kda.PreparedGlmKDA(module, weights, source, scratch, state, metadata, mode="prefill",
                                    session=None, name="kda", workspace=SimpleNamespace(overlap=False),
                                    steering=steering, attention_lora=adapter)
            encoded = op.projections["o_proj"].encoded
            assert encoded is not None and encoded is scratch.shared_encoded_o_proj(rows)
            project.encoded_layout = tuple((t.shape, t.dtype) for t in op.output_norm.args[6:])
            op.projections["o_proj"] = project
            norm = op.output_norm.functional(dynamic_live=True)
            needs_gated = steering is pre or adapter is not None
            assert norm.encoded and norm.writes_output == needs_gated
            actual = op._project_output(rec, gate, live, token_scale=scales)
            expected = torch.full((rows, 2), 0.5, dtype=torch.bfloat16)
            expected[-1].zero_()
            if needs_gated:
                reference = (0.5 * module.o_norm.weight).bfloat16().expand_as(rec).clone()
                reference[-1].zero_()
                assert gated[-1].dtype == torch.bfloat16 and gated[-1].storage_offset() == 0
                assert torch.equal(gated[-1], reference)
                if adapter is not None:
                    expected += scales * reference[:, 0, :1]
                if steering is pre:
                    expected[:, 0] -= scales[:, 0] * reference[:, 0, 0]
            else:
                assert gated[-1] is None
            assert torch.equal(actual, expected)
            for base, original in zip(planes[-1], planes[0], strict=True):
                assert torch.equal(base, original)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_kda_functional_gated_norm_mxfp8_steering_cuda():
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm

    device = torch.device("cuda")
    rows, heads, dim = 128, 16, 128
    width = heads * dim
    rec = torch.full((rows, heads, dim), 8.0, dtype=torch.bfloat16, device=device)
    rec[1::2].neg_()
    gate = torch.zeros_like(rec)
    gate[..., 1::2] = 1.0
    weight = torch.ones(dim, device=device)
    weight[0] = 1.03125  # The gated BF16 value 0.515625 rounds to 0.5 in MXFP8.
    live = torch.tensor([rows - 1], dtype=torch.int32, device=device)
    shapes = mxfp8.dense_rows_storage_shapes(rows, width)

    def emit(output):
        bases = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in zip(
            shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True))
        for base in bases:
            base.view(torch.uint8).fill_(0 if output is None else 255)
        norm = PreparedGatedRMSNorm(rec, gate, weight, output, live, eps=1e-6,
                                    encoded=mxfp8.dense_rows_from_bases(*bases)).functional(dynamic_live=True)
        return norm(rec, gate, encoded_bases=bases, live=live), bases

    single, baseline = emit(None)
    gated, encoded = emit(torch.empty_like(rec))
    assert single is None
    for actual, expected in zip(encoded, baseline, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    x = rec.float()
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    reference = (weight * normalized * torch.sigmoid(gate.float())).bfloat16()
    reference[-1].zero_()
    torch.testing.assert_close(gated, reference, rtol=0, atol=0)

    # Project the first two encoded columns, but read the steering coefficient from BF16.
    output = mxfp8.dequantize_mxfp8_rows_torch(*encoded[:2])[:, :2].bfloat16()
    disabled = torch.tensor([0x8000, 0x7FC1], dtype=torch.uint16, device=device)
    output[0] = disabled.view(torch.bfloat16)
    layer = LayerSteering(1.0, torch.eye(1, 2, device=device), torch.eye(1, width, device=device), "pre_o_proj")
    scales = torch.ones(rows, 1, device=device)
    scales[:2, 0] = torch.tensor([0.0, 0.5], device=device)
    coeffs = reference.flatten(1).float() @ layer.read_basis.T
    expected = output.float() - (coeffs * scales) @ layer.basis
    result = steer_attention(output, layer, scales, read_input=gated.view(rows, width), inplace=True)
    assert result is output
    assert torch.equal(result[0].view(torch.uint16), disabled)
    torch.testing.assert_close(result[1:], expected[1:].bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("layout", ["fresh", "alias", "base", "strided"])
def test_pre_o_proj_reuses_only_disjoint_contiguous_outputs(layout, compiled):
    h = torch.arange(1, 13).view(3, 4).float()
    original = h.clone()
    layer = LayerSteering(1.0, torch.eye(4)[:1], torch.ones(1, 4), "pre_o_proj")
    scales = torch.tensor([[0.0], [0.5], [1.0]])

    def run(x):
        if layout == "base":
            output = x
            x = x.view(3, 2, 2)
        elif layout == "alias":
            output = x.view_as(x)
        elif layout == "strided":
            output = x.T.contiguous().T
        else:
            output = x.clone()
        return output, project_attention_output(lambda _: output, x, layer, scales)

    expected = h.clone()
    expected[:, 0] -= h.sum(1) * scales[:, 0]
    output, result = torch.compile(run, backend="eager", fullgraph=True)(h) if compiled else run(h)
    assert (result is output) == (layout == "fresh")
    assert torch.equal(result, expected)
    assert torch.equal(h, original)
    if layout != "fresh":
        assert torch.equal(output, original)


@pytest.mark.parametrize("read", [None, torch.ones(1, 8), torch.ones(2, 20), torch.full((1, 20), torch.nan)])
def test_pre_o_proj_requires_matching_finite_read_basis(tmp_path, read):
    tensors = {"layers.0.basis": torch.eye(8)[:1], "layers.0.strength": torch.tensor(1.0)}
    if read is not None:
        tensors["layers.0.read_basis"] = read
    path = tmp_path / "invalid.safetensors"
    for version, error in (("1", "requires schema v2"), ("2", "read_basis")):
        save_file(tensors, path, metadata={"schema_version": version, "read_site": "pre_o_proj"})
        with pytest.raises(ValueError, match=error):
            SteeringSidecar.load(path, torch.device("cpu"), hidden_size=8, pre_o_proj_widths=(20,))


def test_glm53_batch_inputs_speculative_metadata_and_contract_bindings() -> None:
    dev = torch.device("cpu")

    # Unsteered omits steering_scales buffer and core_parameters.
    plain_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=False)
    assert plain_inputs.steering_scales is None
    assert STEERING_BUFFER not in plain_inputs.buffers()

    # Steered exposes steering_scales buffer.
    steered_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=True)
    assert steered_inputs.steering_scales is not None
    assert steered_inputs.steering_scales.shape == (4,)
    assert steered_inputs.steering_scales.dtype == torch.float32
    assert STEERING_BUFFER in steered_inputs.buffers()

    # PreparedBatch.begin gathers per-token steering_scale with 0.0 on padded tail tokens.
    requests = DeviceRequestState.allocate(dev, vocab_size=154880, capacity=4)
    requests.generation[0] = 1
    requests.generation[1] = 1
    requests.consumed_tokens[0] = 0
    requests.consumed_tokens[1] = 0
    steered_inputs.live_rows.fill_(1)
    steered_inputs.row_slot_ids[0] = 0
    steered_inputs.row_generations[0] = 1
    steered_inputs.query_lengths[0] = 5
    steered_inputs.steering_scales.copy_(torch.tensor([0.75, 0.25, 0.5, 1.0]))
    steered_inputs.page_tables[0, 0] = 0

    batch = object.__new__(PreparedBatch)
    batch.inputs = steered_inputs
    batch.requests = requests
    batch.capacity = requests.capacity
    batch.rows = 1
    batch.tokens = 8
    batch.blocks = 4
    batch.mode = "prefill"
    batch.shard = TensorParallelShard(0, 1)
    batch.sample_count = 1
    batch.verification_columns = 1
    batch._has_steering = True
    batch.shards = SimpleNamespace(token_slots=lambda pos, _pages: pos)
    batch.token_state = SimpleNamespace(
        gather=lambda: (
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
        )
    )
    val_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
    val_sum[0, 4] = 1
    present = torch.tensor([True, False, False, False])
    out_meta = batch.begin(val_sum, present)

    # Unsteered PreparedBatch (_has_steering=False, e.g. PreparedRound.validator) skips steering gather.
    batch._has_steering = False
    unsteered_meta = batch.begin(val_sum, present)
    assert unsteered_meta.steering_scale is None

    # Steered PreparedBatch paired with unsteered BatchInputs fails closed.
    batch._has_steering = True
    batch.inputs = plain_inputs
    with pytest.raises(ValueError, match="requires submission-row steering scales"):
        batch.begin(val_sum, present)
    batch.inputs = steered_inputs
    assert out_meta.steering_scale is not None
    assert out_meta.steering_scale.shape == (8, 1)
    assert out_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75] * 5 + [0.0] * 3)

    # PreparedRound.target_metadata gathers per-token steering scales for speculative [B * W] tokens.
    round_stub = object.__new__(PreparedRound)
    round_stub.batch = 2
    round_stub.width = 3
    round_stub.owner = SimpleNamespace(
        inputs=steered_inputs,
        requests=requests,
        shards=SimpleNamespace(token_slots=lambda pos, _bt: pos),
    )
    slots = torch.tensor([0, 1], dtype=torch.int64)
    limits = torch.tensor([2, 3], dtype=torch.int32)
    active = torch.tensor([True, True], dtype=torch.bool)
    before = torch.tensor([0, 0], dtype=torch.int32)
    candidates = torch.arange(6, dtype=torch.int64).view(2, 3)
    spec_meta = round_stub.target_metadata(slots, limits, active, before, candidates)
    assert spec_meta.steering_scale is not None
    assert spec_meta.steering_scale.shape == (6, 1)
    assert spec_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75, 0.75, 0.25, 0.25, 0.25, 0.0])

    # Contract preparation binds steering_scale ONLY when steering=True and ONLY on text-forward kinds.
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    pool = SimpleNamespace(layout=layout)
    base_fields = tuple(steered_inputs.buffers())
    sigs = {
        "prefill8": GraphSignature("prefill", 1, 8, base_fields),
        "decode2": GraphSignature("decode", 2, 1, tuple(f for f in base_fields if f not in ("token_ids", "query_lengths"))),
        "spec2x3": GraphSignature("speculative", 2, 3, base_fields),
        "resume2": GraphSignature("resume", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", STEERING_BUFFER)),
        "snapshot2": GraphSignature("snapshot", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")),
    }
    plain_sigs = {
        k: GraphSignature(v.kind, v.batch_capacity, v.token_capacity, tuple(f for f in v.inputs if f != STEERING_BUFFER))
        for k, v in sigs.items()
    }
    plain_contract = glm_contract.prepare(plain_sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=False)
    assert not plain_contract.get("core_parameters")

    steered_contract = glm_contract.prepare(sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=True)
    core_params = steered_contract["core_parameters"]
    assert len(core_params) == 1
    assert core_params[0]["name"] == STEERING_PARAMETER
    assert core_params[0]["default_value"] == 0.0
    assert core_params[0]["range"] == {"min": 0.0, "max": 1.0}
    by_name = {g["graph"]: g for g in steered_contract["graphs"]}
    for gname in ("prefill8", "decode2", "spec2x3", "resume2"):
        assert any(inp["buffer"] == STEERING_BUFFER for inp in by_name[gname]["inputs"])
    assert not any(inp["buffer"] == STEERING_BUFFER for inp in by_name["snapshot2"]["inputs"])


def _output_adapter(width, hidden):
    # The first input column contributes to every output column.
    return LayerAttentionLora({"o_proj": LoraProjection(torch.eye(1, width), torch.ones(hidden, 1))}, heads=1)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("pre,row_attention", [(False, False), (True, False), (True, True)])
def test_glm53_decoder_serial_and_sharded_steering_dispatch(
    sharded: bool,
    pre: bool,
    row_attention: bool,
) -> None:
    """Head projections use all rows. Row-owned attention and post-projection reads use residual rows."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=5)
    steering = SteeringSidecar(
        layers={1: LayerSteering(1.0, basis, basis, "pre_o_proj") if pre else LayerSteering(1.0, basis)},
        sha256=b"\x01" * 32,
    )
    recorded: list[tuple[int, list[float]]] = []

    class _StubLayer:
        attention_lora = None

        def __init__(self, idx: int, layer_steering: LayerSteering | None) -> None:
            self.idx = idx
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = row_attention and sharded
            self.row_shard_mla = False

        def __call__(self, source, _meta, _carry=None, *, full_scale, owned_scale, **_kw):
            if self.steering is not None:
                assert full_scale is scales
                att = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, source[:, 0, :], owned_scale)
                scale = full_scale if pre and not self.row_shard_kda else owned_scale
                recorded.append((self.idx, scale.squeeze(1).tolist()))
                source = att[:, None, :].expand(-1, 4, -1).contiguous()
            return source, None

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = False
    dec.shard_rows = torch.tensor([1, 3, 5], dtype=torch.int64) if sharded else None
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubLayer(0, None), _StubLayer(1, steering.layers[1]), _StubLayer(2, None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    local = sharded and (not pre or row_attention)
    expected = [0.2, 0.6, 1.0] if local else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert len(recorded) == 1
    assert recorded[0][0] == 1
    assert recorded[0][1] == pytest.approx(expected)

    # Fail closed if steering_scale is omitted when weights.steering is enabled.
    meta_missing = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        dec(meta_missing)


@pytest.mark.parametrize("async_roce", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_glm53_serial_head_lora_and_steering_share_scale_rows(monkeypatch, async_roce, pre):
    """LoRA sees gathered rows even when steering reads the reduced shard on the same layer."""
    basis = torch.eye(1, 4)
    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.module = SimpleNamespace(block_type="linear_attention")
    layer.steering = LayerSteering(1.0, basis, basis, "pre_o_proj") if pre else LayerSteering(1.0, basis)
    layer.attention_lora = _output_adapter(4, 4)
    layer.has_carry = layer.row_shard_kda = layer.row_shard_mla = False
    layer.attention_hc = lambda x: (x, x, x, x[:, 0])
    layer.mlp_hc = lambda att, *carry: (*carry, att)
    layer.mlp_gather = None
    layer.mlp = layer.mlp_reduce = torch.nn.Identity()
    rows = torch.tensor([1, 3, 5])
    values = torch.arange(1, 7).float()[:, None].expand(-1, 4).contiguous()

    def gather(source):
        assert torch.equal(source, values[rows])
        return values

    gather.single = True
    layer.attention_gather = gather
    layer.attention_reduce = lambda x: x[rows]
    projected = []

    def project(x, metadata, *, records, token_scale):
        y = project_attention_output(torch.clone, x, layer.steering, token_scale, attention_lora=layer.attention_lora)
        projected.append(y)
        return y

    layer.attention = project
    reduced = []

    def post(mlp, *carry):
        reduced.append(mlp)
        return mlp

    layer.post = post
    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(tree=SimpleNamespace(model=SimpleNamespace(language_model=None)),
                                  steering=layer.steering, attention_lora=layer.attention_lora)
    dec.layers = [layer]
    dec.embedding = lambda token_ids, num_rows: values
    dec._tiered_moe = dec.vision = None
    dec.pipelined = dec.need_final_norm = False
    dec.shard_rows, dec.device = rows, values.device
    dec.weight_gather = SimpleNamespace(async_roce=True) if async_roce else None
    monkeypatch.setattr(glm_stack, "order_barrier", lambda *args: None)
    scales = torch.tensor([0.0, 0.25, 1.0, 0.75, 0.5, 0.0])[:, None]
    meta = SimpleNamespace(token_ids=torch.arange(6), recurrent=SimpleNamespace(num_tokens=torch.tensor([6])),
                           indexed=None, steering_scale=scales)
    dec(meta)
    expected = values + scales * values[:, :1]
    if pre:
        expected[:, :1] -= scales * values[:, :1]
    assert torch.equal(projected[0], expected)
    owned = expected[rows]
    if not pre:
        owned[:, :1] *= 1 - scales[rows]
    assert torch.equal(reduced[0], owned)


@pytest.mark.parametrize("mlp_quarters", [False, True])
def test_glm53_decoder_pipelined_passes_exact_shard_scales(
    monkeypatch: pytest.MonkeyPatch,
    mlp_quarters: bool,
) -> None:
    """_call_pipelined indexes scale_a/scale_b with shard_rows_a/shard_rows_b across halves and quarters."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=13)
    steering = SteeringSidecar(
        layers={0: LayerSteering(strength=1.0, basis=basis)},
        sha256=b"\x02" * 32,
    )
    recorded_halves: list[tuple[list[float], list[float]]] = []

    class _StubPipeLayer:
        def __init__(self, layer_steering: LayerSteering | None) -> None:
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = False
            self.row_shard_mla = False

        def forward_pipelined(self, incoming, _meta, *, scale_a=None, scale_b=None, full_scale=None, **_kw):
            if self.steering is not None:
                assert full_scale is scales
                assert scale_a is not None and scale_b is not None
                recorded_halves.append((scale_a.squeeze(1).tolist(), scale_b.squeeze(1).tolist()))
            return incoming, None

    monkeypatch.setattr(glm_stack, "_split_recurrent_metadata", lambda m, _h: (m, m))
    monkeypatch.setattr(glm_stack, "order_barrier", lambda *_a, **_kw: None)

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = True
    dec.mlp_quarters = mlp_quarters
    dec.half_tokens = 4
    dec.shard_rows_a = torch.tensor([0, 2], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([5, 7], dtype=torch.int64)
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubPipeLayer(steering.layers[0]), _StubPipeLayer(None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7], [0.8]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([8], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(8, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    assert len(recorded_halves) == 1
    assert recorded_halves[0][0] == pytest.approx([0.1, 0.3])
    assert recorded_halves[0][1] == pytest.approx([0.6, 0.8])


class _MockAsyncCR:
    """Lightweight async collective double for CPU execution of PreparedGlmLayer pipelined paths."""

    def __init__(self, transform=None) -> None:
        self._transform = transform

    def start(self, x, _channel_token=None, *, dependencies=()):
        del dependencies
        return x if self._transform is None else self._transform(x)

    def finish(self, pending, _dep):
        return pending


@pytest.mark.parametrize("row_mode", ["standard_kda", "standard_mla", "row_shard_kda", "row_shard_mla"])
@pytest.mark.parametrize("has_carry", [False, True])
def test_prepared_glm_layer_call_executes_real_attention_steering(
    row_mode: str,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer.__call__ across KDA/MLA and row-sharded serial paths."""
    hidden = 16
    tokens = 4
    gen = torch.Generator(device="cpu").manual_seed(101)
    basis = _orthonormal_basis(2, hidden, seed=21)
    layer_steering = LayerSteering(strength=0.8, basis=basis)
    raw_att = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16)
    token_scale = torch.tensor([[0.0], [0.5], [1.0], [0.25]], dtype=torch.float32)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.has_carry = has_carry
    layer.row_shard_kda = row_mode == "row_shard_kda"
    layer.row_shard_mla = row_mode == "row_shard_mla"
    layer.module = SimpleNamespace(
        block_type="indexed_attention" if "mla" in row_mode else "linear_attention"
    )
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.attention_gather = None
    layer.attention_reduce = None
    layer.mlp_gather = None
    layer.mlp_reduce = None
    layer.post = None
    layer.mlp = lambda x: x
    layer.sinit_gather = None
    layer.halo_gather = None
    layer.scan_gather = None
    layer.cache_gather = None
    layer._sync_gather = lambda _op, x, _tok, **_kw: x
    layer._sync_reduce = lambda _op, x, _tok, **_kw: x

    if row_mode == "row_shard_kda":
        layer.attention = SimpleNamespace(
            pack_initial_state=lambda _m: torch.zeros(1),
            project_input_shard=lambda x, weights=None: (x, x, x),
            pack_conv_halo=lambda x, _m: x,
            project_forget_shard=lambda x, weights=None: x,
            summarize_segment=lambda *a, **kw: (a[0], a[0]),
            project_gate_shard=lambda x, weights=None: x,
            finalize_segment=lambda *a, **kw: (a[0], a[0], a[0], a[0]),
            output_shard=lambda *a, **kw: raw_att,
            commit_state=lambda *a, **kw: None,
        )
    elif row_mode == "row_shard_mla":
        layer.attention = SimpleNamespace(
            project_shard=lambda x: (x, x, x, x),
            write_and_gather_context=lambda x, _m: (x, x),
            select_shard=lambda *a, metadata=None: (a[0], a[0]),
            attend_selected_shard=lambda *a, **kw: raw_att,
        )
    else:
        layer.attention = lambda x, _m, **kw: raw_att

    src = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    carry = (src, src, src) if has_carry else None
    layer(src, SimpleNamespace(), carry=carry, full_scale=token_scale, owned_scale=token_scale)

    assert len(seen_mlp_att) == 1
    expected = steer_attention(raw_att, layer_steering, token_scale)
    assert torch.equal(seen_mlp_att[0].view(torch.uint16), expected.view(torch.uint16))
    # Row 0 (scale=0.0) must remain bitwise identical to raw_att.
    assert torch.equal(seen_mlp_att[0][0].view(torch.uint16), raw_att[0].view(torch.uint16))

    # A full-chunk scale cannot substitute for missing post-reduction metadata.
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        layer(src, SimpleNamespace(), carry=carry, full_scale=token_scale)

    seen_mlp_att.clear()
    layer.steering = None
    layer(src, SimpleNamespace(), carry=carry)
    assert torch.equal(seen_mlp_att[0].view(torch.uint16), raw_att.view(torch.uint16))


@pytest.mark.parametrize("block_type,contiguous_shards,pre,lora", [
    ("linear_attention", False, False, False), ("linear_attention", True, False, False),
    ("linear_attention", False, True, False), ("linear_attention", False, False, True),
    ("linear_attention", False, True, True),
    ("indexed_attention", False, False, False), ("indexed_attention", True, False, False),
    ("indexed_attention", False, True, False), ("indexed_attention", True, True, False),
    ("indexed_attention", True, False, True), ("indexed_attention", True, True, True),
])
@pytest.mark.parametrize("has_carry", [False, True])
def test_prepared_glm_layer_forward_pipelined_executes_real_steering(
    block_type: str,
    pre: bool,
    lora: bool,
    contiguous_shards: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer.forward_pipelined across KDA/MLA, contiguous_shards, and has_carry."""
    hidden = 16
    world = 2
    shard_tokens = 2
    half_tokens = world * shard_tokens  # 4
    rank = 1
    gen = torch.Generator(device="cpu").manual_seed(202)
    basis = _orthonormal_basis(2, hidden, seed=22)
    h = torch.randn(half_tokens * 2, 2 * hidden, generator=gen, dtype=torch.bfloat16)
    proj_w = torch.randn(hidden, 2 * hidden, generator=gen, dtype=torch.bfloat16)
    read_basis = torch.randn(2, 2 * hidden, generator=gen) if pre else basis
    layer_steering = LayerSteering(0.9, basis, read_basis, "pre_o_proj") if pre else LayerSteering(0.9, basis)
    if contiguous_shards:
        base = rank * (shard_tokens * 2)
        rows_a = torch.arange(base, base + shard_tokens)
        rows_b = torch.arange(base + shard_tokens, base + shard_tokens * 2)
    else:
        rows_a = torch.arange(rank * shard_tokens, (rank + 1) * shard_tokens)
        rows_b = torch.arange(half_tokens + rank * shard_tokens, half_tokens + (rank + 1) * shard_tokens)

    full_scales = torch.tensor([[0.0], [0.15], [0.3], [0.45], [0.6], [0.75], [0.9], [1.0]], dtype=torch.float32)
    scale_a = full_scales.index_select(0, rows_a)
    scale_b = full_scales.index_select(0, rows_b)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    def _rs_slice(x: torch.Tensor) -> torch.Tensor:
        return x[rank * shard_tokens : (rank + 1) * shard_tokens].contiguous()

    def _ag_expand(x: torch.Tensor) -> torch.Tensor:
        return x.repeat(world, 1)

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = False
    layer.row_shard_mla = False
    layer.has_carry = has_carry
    layer.contiguous_shards = contiguous_shards
    layer.shard_tokens = shard_tokens
    layer.half_tokens = half_tokens
    layer.module = SimpleNamespace(block_type=block_type)
    layer.steering = layer_steering
    layer.attention_lora = _output_adapter(2 * hidden, hidden) if lora else None
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_attention_gather_a = _MockAsyncCR(_ag_expand)
    layer.cr_attention_gather_b = _MockAsyncCR(_ag_expand)
    layer.attention_gather_b = object()
    layer._sync_gather = lambda _op, x, _tok, **_kw: _ag_expand(x)
    layer.cr_attention_reduce_a = _MockAsyncCR(_rs_slice)
    layer.cr_attention_reduce_b = _MockAsyncCR(_rs_slice)
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)

    if block_type == "linear_attention":
        halves = h.view(world, 2, shard_tokens, -1).unbind(1) if contiguous_shards else h.chunk(2)
        calls = iter(half.reshape(half_tokens, -1) for half in halves)
    else:
        calls = iter([h])

    def project(_norm, _meta, records=None, token_scale=None):
        return project_attention_output(lambda x: x @ proj_w.T, next(calls), layer_steering, token_scale,
                                        attention_lora=layer.attention_lora)

    layer.attention = project

    a_t = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
    b_t = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
    if has_carry:
        incoming = (a_t, a_t, a_t, a_t, b_t, b_t, b_t)
        pending = (_MockAsyncCR(), b_t)
    else:
        incoming = (a_t, b_t)
        pending = None

    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        meta_a=SimpleNamespace(),
        meta_b=SimpleNamespace(),
        pending_mlp_b=pending,
        scale_a=None if pre else scale_a,
        scale_b=None if pre else scale_b,
        full_scale=full_scales,
    )

    assert len(seen_mlp_att) == 2
    raw = h @ proj_w.T
    if lora:
        raw = (raw.float() + full_scales * h[:, :1].float()).to(raw.dtype)
    coeffs = (h if pre else raw).float() @ read_basis.T
    expected = (raw.float() - (coeffs * (full_scales * 0.9)) @ basis).to(raw.dtype)
    for actual, rows in zip(seen_mlp_att, (rows_a, rows_b), strict=True):
        assert torch.equal(actual.view(torch.uint16), expected[rows].view(torch.uint16))


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("mlp_quarters", [False, True])
@pytest.mark.parametrize("has_carry", [False, True])
def test_prepared_glm_layer_row_shard_kda_pipelined_executes_real_steering(
    monkeypatch: pytest.MonkeyPatch,
    lora: bool,
    mlp_quarters: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer._forward_pipelined_row_shard_kda across half and 4-quarter MLP."""
    hidden = 16
    shard_tokens = 4
    q = shard_tokens // 2
    gen = torch.Generator(device="cpu").manual_seed(303)
    basis = _orthonormal_basis(2, hidden, seed=23)
    layer_steering = LayerSteering(strength=1.0, basis=basis)

    raw_a = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    raw_b = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    scale_a = torch.tensor([[0.0], [0.25], [0.5], [0.75]], dtype=torch.float32)
    scale_b = torch.tensor([[1.0], [0.0], [0.4], [0.8]], dtype=torch.float32)

    monkeypatch.setattr(glm_decoder, "order_barrier", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "dma_gather_enqueue", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "stream_event_wait", lambda *_a, **_kw: None)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = True
    layer.row_shard_mla = False
    layer.mlp_quarters = mlp_quarters
    layer.has_carry = has_carry
    layer.shard_tokens = shard_tokens
    layer.q_shard_tokens = q
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_sinit_gather = _MockAsyncCR()
    layer.cr_halo_gather = _MockAsyncCR()
    layer.cr_scan_gather = _MockAsyncCR()
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer.stream_handle = 0
    layer._ev_handoff = SimpleNamespace(handle=0)
    layer._ev_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer.mlp_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer._op_layout = lambda _op: ((q, hidden), (hidden, 1), torch.bfloat16)
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)
    layer._finish_pipelined_ffn_quarters = lambda ffns, ffn_shs, carries, **_kw: (ffns, None, None)

    raw_chunks = (
        [*raw_a.split(q, dim=0), *raw_b.split(q, dim=0)]
        if mlp_quarters
        else [raw_a, raw_b]
    )
    chunk_iter = iter(raw_chunks)
    layer.attention_lora = _output_adapter(hidden, hidden) if lora else None

    def output_shard(*args, token_scale, **kwargs):
        return project_attention_output(torch.clone, next(chunk_iter), layer_steering, token_scale,
                                        attention_lora=layer.attention_lora)

    layer.attention = SimpleNamespace(
        zero_copy_segment=False,
        segment_projected_width=hidden,
        segment_raw_g_width=hidden,
        pack_initial_state=lambda _m: torch.zeros(1),
        project_input_shard=lambda x, out=None, weights=None, token_scale=None: (x, x, x),
        project_forget_shard=lambda x, out=None, weights=None: x,
        pack_conv_halo=lambda x, _m: x,
        summarize_segment=lambda *a, **kw: (a[0], a[0]),
        project_gate_shard=lambda x, weights=None: x,
        finalize_segment=lambda *a, **kw: (
            torch.zeros((shard_tokens, hidden)),
            torch.zeros((shard_tokens, hidden)),
            torch.tensor([shard_tokens], dtype=torch.int32),
            torch.tensor([shard_tokens], dtype=torch.int32),
            torch.zeros(1),
            torch.zeros(1),
        ),
        output_shard=output_shard,
        commit_state=lambda *a, **kw: None,
    )

    if mlp_quarters:
        qt = torch.zeros((q, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            c = (qt, qt, qt)
            incoming = (qt, qt, qt, c, c, c, c)
            pending = (SimpleNamespace(handle=0), qt, qt)
        else:
            incoming = (qt, qt, qt, qt)
            pending = None
    else:
        ht = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            incoming = (ht, ht, ht, ht, ht, ht, ht)
            pending = (_MockAsyncCR(), ht)
        else:
            incoming = (ht, ht)
            pending = None

    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        pending_mlp_b=pending,
        scale_a=scale_a,
        scale_b=scale_b,
    )

    expected_scales = (
        [*scale_a.split(q, dim=0), *scale_b.split(q, dim=0)]
        if mlp_quarters
        else [scale_a, scale_b]
    )
    assert len(seen_mlp_att) == len(raw_chunks)
    for got, raw, sc in zip(seen_mlp_att, raw_chunks, expected_scales):
        if lora:
            raw = (raw.float() + sc * raw[:, :1].float()).to(raw.dtype)
        exp = steer_attention(raw, layer_steering, sc)
        assert torch.equal(got.view(torch.uint16), exp.view(torch.uint16))


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("mlp_quarters", [False, True])
@pytest.mark.parametrize("has_carry", [False, True])
def test_prepared_glm_layer_row_shard_mla_pipelined_executes_real_steering(
    monkeypatch: pytest.MonkeyPatch,
    lora: bool,
    mlp_quarters: bool,
    has_carry: bool,
) -> None:
    """Directly invoke PreparedGlmLayer._forward_pipelined_row_shard_mla across half and 4-quarter MLP."""
    hidden = 16
    shard_tokens = 4
    q = shard_tokens // 2
    gen = torch.Generator(device="cpu").manual_seed(404)
    basis = _orthonormal_basis(2, hidden, seed=24)
    layer_steering = LayerSteering(strength=0.75, basis=basis)

    raw_a = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    raw_b = torch.randn((shard_tokens, hidden), generator=gen, dtype=torch.bfloat16)
    scale_a = torch.tensor([[0.2], [0.0], [0.6], [1.0]], dtype=torch.float32)
    scale_b = torch.tensor([[0.9], [0.5], [0.0], [0.3]], dtype=torch.float32)

    monkeypatch.setattr(glm_decoder, "order_barrier", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "dma_gather_enqueue", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm_decoder, "stream_event_wait", lambda *_a, **_kw: None)

    seen_mlp_att: list[torch.Tensor] = []

    def _attention_hc(*args):
        x = args[0]
        return x, x, x, x[:, 0, :] if x.ndim == 3 else x

    def _mlp_hc(att, res, post, comb):
        seen_mlp_att.append(att.clone())
        return res, post, comb, att

    layer = object.__new__(glm_decoder.PreparedGlmLayer)
    layer.row_shard_kda = False
    layer.row_shard_mla = True
    layer.mlp_quarters = mlp_quarters
    layer.has_carry = has_carry
    layer.contiguous_shards = False
    layer.shard_tokens = shard_tokens
    layer.half_tokens = shard_tokens
    layer.q_shard_tokens = q
    layer.steering = layer_steering
    layer.attention_hc = _attention_hc
    layer.mlp_hc = _mlp_hc
    layer.cr_cache_gather_a = _MockAsyncCR()
    layer.cr_cache_gather_b = _MockAsyncCR()
    layer.cache_gather_b = object()
    layer._sync_gather = lambda _op, x, _tok, **_kw: x
    layer.cr_mlp_gather_a = _MockAsyncCR()
    layer.stream_handle = 0
    layer._ev_handoff = SimpleNamespace(handle=0)
    layer._ev_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer.mlp_gather_q = tuple(SimpleNamespace(handle=i) for i in range(4))
    layer._op_layout = lambda _op: ((q, hidden), (hidden, 1), torch.bfloat16)
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b, ca, cb, **_kw: ((ffn_a, ffn_b), None, None)
    layer._finish_pipelined_ffn_quarters = lambda ffns, ffn_shs, carries, **_kw: (ffns, None, None)

    queries = iter([raw_a, raw_b])
    if lora:
        pair = LoraProjection(torch.eye(1, hidden), torch.ones(hidden, 1))
        layer.attention_lora = LayerAttentionLora({"q_b_proj": pair}, heads=1)

    def project_query(x, *, token_scale=None, **kwargs):
        return pair.apply(x.clone(), x, token_scale) if lora else x

    def start_query(x, *, token_scale=None, **kwargs):
        return SimpleNamespace(absorbed=project_query(x, token_scale=token_scale)) if lora else None

    layer.attention = SimpleNamespace(
        project_shard=lambda x, token_scale=None: (next(queries), x, x, x.new_zeros((len(x), 768))),
        prepare_query_shard=project_query,
        start_query_shard=start_query,
        write_and_gather_pools=lambda x, _m: (x, torch.zeros(1)),
        finish_query_shard=lambda p, qres, _g, **kw: p.absorbed if p is not None else qres,
        start_select_shards=lambda *a, **kw: None,
        gather_slab=lambda _m, _end: torch.zeros(1),
        finish_select_shards=lambda *a, metadata=None: ((a[1], a[1]), (a[4], a[4])),
        attend_prepared_shard=lambda absorbed, *a, **kw: absorbed,
    )

    if mlp_quarters:
        qt = torch.zeros((q, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            c = (qt, qt, qt)
            incoming = (qt, qt, qt, c, c, c, c)
            pending = (SimpleNamespace(handle=0), qt, qt)
        else:
            incoming = (qt, qt, qt, qt)
            pending = None
    else:
        ht = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
        if has_carry:
            incoming = (ht, ht, ht, ht, ht, ht, ht)
            pending = (_MockAsyncCR(), ht)
        else:
            incoming = (ht, ht)
            pending = None

    pos = torch.arange(shard_tokens, dtype=torch.int32)
    layer.forward_pipelined(
        incoming,
        SimpleNamespace(),
        pos_a=pos,
        pos_b=pos,
        pending_mlp_b=pending,
        scale_a=scale_a,
        scale_b=scale_b,
    )

    raw_chunks = (
        [*raw_a.split(q, dim=0), *raw_b.split(q, dim=0)]
        if mlp_quarters
        else [raw_a, raw_b]
    )
    expected_scales = (
        [*scale_a.split(q, dim=0), *scale_b.split(q, dim=0)]
        if mlp_quarters
        else [scale_a, scale_b]
    )
    assert len(seen_mlp_att) == len(raw_chunks)
    for got, raw, sc in zip(seen_mlp_att, raw_chunks, expected_scales):
        if lora:
            raw = (raw.float() + sc * raw[:, :1].float()).to(raw.dtype)
        exp = steer_attention(raw, layer_steering, sc)
        assert torch.equal(got.view(torch.uint16), exp.view(torch.uint16))


if __name__ == "__main__":
    _check_kda_prefill()
