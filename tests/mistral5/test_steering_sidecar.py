# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and Layer-2 CUDA tests for Mistral 5 per-request schema-v2 subspace steering sidecars."""

from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components import steering as steering_mod
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import (
    MAX_SUBSPACE_RANK,
    STEERING_BUFFER,
    STEERING_PARAMETER,
    LayerSteeringV2,
    SteeringSidecarV2,
)
from hyperflare_recipes.recipes.mistral5 import contract as mistral5_contract
from hyperflare_recipes.recipes.mistral5 import decoder as mistral5_decoder
from hyperflare_recipes.recipes.mistral5.attention import PreparedSparseMQA
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    PAGE_TOKENS,
    PreparationConfig,
    _Mistral5Batch,
    _PreparedSpeculativeRound,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.config import FusedBlockSpec
from hyperflare_recipes.recipes.mistral5.decoder import (
    Mistral5Metadata,
    PreparedMistral5Decoder,
    _PreparedBlock,
    _steer_residual_update,
)
from hyperflare_recipes.recipes.mistral5.gdp import PreparedGDP
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, Mistral5Parameters
from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights
from ignition.components.sampling import RUNNING, DeviceRequestState
from ignition.components.state import StateLayout
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.scratch import ScratchArena


def _orthonormal_basis(rank: int, hidden_size: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


_CUDA_STEERING_SKIP = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU",
)


def _reference_steer_fp32(
    raw: torch.Tensor,
    steering: LayerSteeringV2,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    """Independent FP32 subspace projector oracle preserving exact bits on zero-scale rows."""
    basis = steering.basis.float()
    if basis.ndim == 1:
        basis = basis.unsqueeze(0)
    read = basis if steering.read_basis is None else steering.read_basis.float()
    if read.ndim == 1:
        read = read.unsqueeze(0)
    strength = (
        steering.strength.float()
        if isinstance(steering.strength, torch.Tensor)
        else float(steering.strength)
    )
    raw_f32 = raw.float()
    coeffs = raw_f32 @ read.t()
    projected = raw_f32 - (coeffs * (token_scale.float() * strength)) @ basis
    steered = projected.to(raw.dtype)
    return torch.where(token_scale != 0.0, steered, raw)


def _write_sidecar(
    path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    save_file(tensors, str(path), metadata=metadata)
    return path


def _valid_v2_tensors(hidden_size: int = 16) -> dict[str, torch.Tensor]:
    return {
        "layers.0.basis": _orthonormal_basis(1, hidden_size, seed=1),
        "layers.0.strength": torch.tensor(0.5, dtype=torch.float32),
        "layers.1.basis": _orthonormal_basis(2, hidden_size, seed=2),
        "layers.1.strength": torch.tensor([0.3, 1.4], dtype=torch.float32),
        "layers.1.read_basis": _orthonormal_basis(2, hidden_size, seed=12),
        "layers.2.basis": _orthonormal_basis(3, hidden_size, seed=3),
        "layers.2.strength": torch.tensor([0.2, 0.8, 1.9], dtype=torch.float32),
        "layers.2.read_basis": _orthonormal_basis(3, hidden_size, seed=13),
    }


def _parameter_context(params: Mistral5Parameters, *, world_size: int = 1) -> ParameterContext:
    return ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        world_size=world_size,
        root=params,
    )


# ---------------------------------------------------------------------------
# 1. Subprocess import hygiene
# ---------------------------------------------------------------------------


def test_mistral5_recipe_imports_without_torch_triton_or_safetensors() -> None:
    script = (
        "import sys\n"
        "from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, Mistral5Parameters\n"
        "assert RECIPE.name == 'mistral5'\n"
        "assert isinstance(RECIPE.parameters, Mistral5Parameters)\n"
        "assert RECIPE.parameters.steering_sidecar is None\n"
        "for forbidden in ('torch', 'triton', 'safetensors'):\n"
        "    assert forbidden not in sys.modules, f'unexpectedly imported {forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Mistral5Parameters validation & manifest_parameters
# ---------------------------------------------------------------------------


def test_mistral5_parameters_steering_sidecar_validation_and_manifest(tmp_path: Path) -> None:
    # Default None passes validation and omits manifest hash entry.
    default_params = Mistral5Parameters()
    default_ctx = _parameter_context(default_params)
    default_params.validate(default_ctx)
    default_manifest = default_params.manifest_parameters(default_ctx)
    assert all(key != "mistral5.steering_sidecar_sha256" for key, _, _ in default_manifest)

    # Empty, whitespace-only, and non-string values fail in __post_init__.
    for bad in ("", "   ", "\t\n", 123):
        with pytest.raises(ValueError, match="steering_sidecar"):
            Mistral5Parameters(steering_sidecar=bad)  # type: ignore[arg-type]

    # Missing file and directory fail validate() with UsageError.
    missing = tmp_path / "missing.safetensors"
    missing_params = Mistral5Parameters(steering_sidecar=str(missing))
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        missing_params.validate(_parameter_context(missing_params))

    dir_params = Mistral5Parameters(steering_sidecar=str(tmp_path))
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        dir_params.validate(_parameter_context(dir_params))

    # Valid file passes validate() and emits TARGET_WEIGHT SHA-256 digest.
    sidecar_path = _write_sidecar(tmp_path / "mistral5_steer.safetensors", _valid_v2_tensors())
    expected_digest = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()

    params = Mistral5Parameters(steering_sidecar=str(sidecar_path))
    ctx = _parameter_context(params)
    params.validate(ctx)
    manifest = params.manifest_parameters(ctx)
    assert ("mistral5.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, expected_digest) in manifest
    assert "--steering-sidecar" in params.reproduction_args(ctx)
    assert str(sidecar_path) in params.reproduction_args(ctx)

    # Help text and status label metadata document schema-v2 constraints and Mistral 5 writer sites.
    spec = Mistral5Parameters.__dataclass_fields__["steering_sidecar"].metadata["ignition_param_spec"]
    assert spec.flag == "--steering-sidecar"
    assert "Schema-v2" in spec.help
    assert "1..3" in spec.help
    assert "[0, 2]" in spec.help
    assert "post_o_proj" in spec.help
    assert "pre_o_proj" in spec.help
    assert "mixer" in spec.help and "dense FFN" in spec.help and "MoE" in spec.help
    assert spec.status_label is not None
    assert spec.status_label(str(sidecar_path)) == "steering sidecar (mistral5_steer.safetensors)"
    assert spec.status_label(None) is None

    # Unlinking the sidecar after construction causes manifest_parameters() to raise UsageError.
    sidecar_path.unlink()
    with pytest.raises(UsageError, match="failed to read --steering-sidecar file"):
        params.manifest_parameters(ctx)


# ---------------------------------------------------------------------------
# 3. contract.prepare(steering=False/True) across all graph kinds
# ---------------------------------------------------------------------------


def test_contract_prepare_steering_bindings_across_graph_kinds() -> None:
    dev = torch.device("cpu")
    steered_inputs = BatchInputs.allocate(64, 4, dev, capacity=4, steering=True)
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    pool = SimpleNamespace(layout=layout, pages={})
    buffers = {
        "page_tables": steered_inputs.page_tables,
        "state_pool": torch.zeros((4, layout.row_bytes), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
    }

    base_fields = tuple(steered_inputs.buffers())
    row_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    decode_fields = tuple(f for f in base_fields if f not in ("token_ids", "query_lengths"))
    steered_sigs = {
        "prefill64": GraphSignature("prefill", 1, 64, base_fields),
        "decode4": GraphSignature("decode", 4, 1, decode_fields),
        "spec4x4": GraphSignature("speculative", 4, 4, base_fields),
        "resume4": GraphSignature("resume", 4, 1, (*row_fields, STEERING_BUFFER)),
        "init4": GraphSignature("init", 4, 1, row_fields),
        "restore4": GraphSignature("restore", 4, 1, row_fields),
        "snapshot4": GraphSignature("snapshot", 4, 1, row_fields),
        "vision64": GraphSignature("vision", 1, 64, ("vision_feature_slot",)),
    }
    plain_sigs = {
        name: GraphSignature(
            sig.kind,
            sig.batch_capacity,
            sig.token_capacity,
            tuple(f for f in sig.inputs if f != STEERING_BUFFER),
        )
        for name, sig in steered_sigs.items()
    }

    plain = mistral5_contract.prepare(
        plain_sigs,
        buffers,
        pool,
        include_vision=True,
        steering=False,
    )
    assert not plain.get("core_parameters")
    for graph in plain["graphs"]:
        assert not any(inp["buffer"] == STEERING_BUFFER for inp in graph["inputs"])

    steered = mistral5_contract.prepare(
        steered_sigs,
        buffers,
        pool,
        include_vision=True,
        steering=True,
    )
    core_params = steered["core_parameters"]
    assert len(core_params) == 1
    assert core_params[0]["name"] == STEERING_PARAMETER
    assert core_params[0]["default_value"] == 0.0
    assert core_params[0]["range"] == {"min": 0.0, "max": 1.0}

    by_name = {g["graph"]: g for g in steered["graphs"]}
    for name in ("prefill64", "decode4", "spec4x4", "resume4"):
        matches = [inp for inp in by_name[name]["inputs"] if inp["buffer"] == STEERING_BUFFER]
        assert len(matches) == 1
        assert matches[0]["source"] == p.CORE_PARAMETER
        assert matches[0]["indexing"] == p.SUBMISSION_ROW
        assert matches[0]["parameter"] == STEERING_PARAMETER
    for name in ("init4", "restore4", "snapshot4", "vision64"):
        assert not any(inp["buffer"] == STEERING_BUFFER for inp in by_name[name]["inputs"])


# ---------------------------------------------------------------------------
# 4. BatchInputs.allocate & Mistral5Metadata.allocate / clear
# ---------------------------------------------------------------------------


def test_batch_inputs_and_metadata_steering_allocation_and_clear() -> None:
    device = torch.device("cpu")

    plain_inputs = BatchInputs.allocate(16, 4, device, capacity=3, steering=False)
    assert plain_inputs.steering_scales is None
    assert STEERING_BUFFER not in plain_inputs.buffers()

    steered_inputs = BatchInputs.allocate(16, 4, device, capacity=3, steering=True)
    assert steered_inputs.steering_scales is not None
    assert steered_inputs.steering_scales.shape == (3,)
    assert steered_inputs.steering_scales.dtype == torch.float32
    assert torch.count_nonzero(steered_inputs.steering_scales) == 0
    assert steered_inputs.buffers()[STEERING_BUFFER] is steered_inputs.steering_scales

    # steering_scales is keyword-only on BatchInputs.
    with pytest.raises(TypeError):
        BatchInputs(
            plain_inputs.request_state_rows,
            plain_inputs.row_slot_ids,
            plain_inputs.row_generations,
            plain_inputs.live_rows,
            plain_inputs.query_lengths,
            plain_inputs.token_ids,
            plain_inputs.page_tables,
            plain_inputs.sample_enabled,
            steered_inputs.steering_scales,  # type: ignore[misc]
        )

    plain_meta = Mistral5Metadata.allocate(8, 2, 4, device, steering=False)
    assert plain_meta.steering_scale is None

    steered_meta = Mistral5Metadata.allocate(8, 2, 4, device, steering=True)
    assert steered_meta.steering_scale is not None
    assert steered_meta.steering_scale.shape == (8, 1)
    assert steered_meta.steering_scale.dtype == torch.float32
    assert torch.count_nonzero(steered_meta.steering_scale) == 0
    steered_meta.steering_scale.fill_(0.75)
    steered_meta.clear()
    assert torch.count_nonzero(steered_meta.steering_scale) == 0

    # populate_single_sequence fills [:count] with steering_scale and keeps padded [count:] zeroed.
    count = steered_meta.populate_single_sequence([10, 11, 12], steering_scale=0.65)
    assert count == 3
    expected_single = torch.tensor(
        [[0.65], [0.65], [0.65], [0.0], [0.0], [0.0], [0.0], [0.0]],
        dtype=torch.float32,
    )
    assert torch.equal(steered_meta.steering_scale, expected_single)

    # Default steering_scale=0.0 clears any previous active values.
    steered_meta.populate_single_sequence([10, 11])
    assert torch.count_nonzero(steered_meta.steering_scale) == 0

    # Unsteered metadata accepts steering_scale cleanly as a no-op.
    assert plain_meta.populate_single_sequence([10, 11], steering_scale=0.5) == 2
    assert plain_meta.steering_scale is None


# ---------------------------------------------------------------------------
# 5. _Mistral5Batch.begin on CPU for BOTH prefill and decode
# ---------------------------------------------------------------------------


def _make_cpu_batch(
    mode: str,
    inputs: BatchInputs,
    requests: DeviceRequestState,
    metadata: Mistral5Metadata,
    *,
    pending_tokens: torch.Tensor,
    positions: torch.Tensor,
    active: torch.Tensor,
) -> _Mistral5Batch:
    batch = _Mistral5Batch.__new__(_Mistral5Batch)
    batch.inputs = inputs
    batch.requests = requests
    batch.metadata = metadata
    batch.mode = mode
    batch.shard = TensorParallelShard(0, 1)
    batch.shards = None
    batch.pages = torch.tensor([16], dtype=torch.int64, device=torch.device("cpu"))
    batch.rows = int(metadata.gdp.state_slot_ids.numel())
    batch.tokens = int(metadata.token_ids.numel())
    batch.capacity = requests.capacity
    batch.blocks = int(inputs.page_tables.shape[1])
    batch.validate_prefill = None
    batch.token_ids_i64 = torch.zeros(batch.tokens, dtype=torch.int64, device=torch.device("cpu"))
    batch.token_state = SimpleNamespace(
        gather=lambda: None,
        pending_tokens=pending_tokens,
        positions=positions,
        active=active,
    )
    return batch


def test_mistral5_batch_begin_prefill_gathers_and_masks_unmapped_pages_cpu() -> None:
    device = torch.device("cpu")
    capacity, blocks, tokens = 4, 4, 8
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=capacity)
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=True)
    meta = Mistral5Metadata.allocate(
        tokens, 1, blocks, device, shared_page_table=True, logit_rows=1, steering=True
    )

    requests.status[0] = RUNNING
    inputs.live_rows.fill_(1)
    inputs.row_slot_ids[0] = 0
    inputs.request_state_rows[0, 0] = 0
    inputs.query_lengths[0] = 5
    inputs.token_ids[:5] = torch.tensor([11, 12, 13, 14, 15], dtype=torch.int64)
    # Page 0 is mapped (phys_page=2), page 1 is unmapped (phys_page=-1).
    inputs.page_tables[0, 0] = 2
    inputs.page_tables[0, 1] = -1
    assert inputs.steering_scales is not None
    inputs.steering_scales[0] = 0.75
    inputs.steering_scales[1] = 0.99

    # Start at PAGE_TOKENS - 3 so offsets 0,1,2 map to page 0 (valid_pos=True),
    # offsets 3,4 map to unmapped page 1 (valid_pos=False), offsets 5,6,7 are inactive.
    start_pos = PAGE_TOKENS - 3
    batch = _make_cpu_batch(
        "prefill",
        inputs,
        requests,
        meta,
        pending_tokens=torch.tensor([-1], dtype=torch.int64),
        positions=torch.tensor([start_pos], dtype=torch.int64),
        active=torch.tensor([1], dtype=torch.int32),
    )

    validation_sum = torch.zeros((1, 2 * capacity), dtype=torch.float32)
    validation_sum[0, capacity + 0] = 1.0
    present = torch.tensor([True, False, False, False])
    batch.begin(validation_sum, present)

    expected = torch.tensor([[0.75], [0.75], [0.75], [0.0], [0.0], [0.0], [0.0], [0.0]], dtype=torch.float32)
    assert meta.steering_scale is not None
    assert torch.equal(meta.steering_scale, expected)


def test_mistral5_batch_begin_decode_gathers_per_row_and_masks_unmapped_cpu() -> None:
    device = torch.device("cpu")
    capacity, blocks, rows = 4, 4, 3
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=capacity)
    inputs = BatchInputs.allocate(16, blocks, device, capacity=capacity, steering=True)
    meta = Mistral5Metadata.allocate(rows, rows, blocks, device, logit_rows=rows, steering=True)

    requests.status[:3] = RUNNING
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:3] = torch.tensor([0, 1, 2], dtype=torch.int32)
    inputs.request_state_rows[0, 0] = 0
    inputs.request_state_rows[1, 0] = 1
    inputs.request_state_rows[2, 0] = 2
    # Row 0: mapped on page 0; Row 1: unmapped on page 0 (-1); Row 2: inactive with stale scale.
    inputs.page_tables[0, 0] = 3
    inputs.page_tables[1, 0] = -1
    inputs.page_tables[2, 0] = 5
    assert inputs.steering_scales is not None
    inputs.steering_scales[:3] = torch.tensor([0.25, 0.90, 0.60], dtype=torch.float32)

    batch = _make_cpu_batch(
        "decode",
        inputs,
        requests,
        meta,
        pending_tokens=torch.tensor([101, 102, 103], dtype=torch.int64),
        positions=torch.tensor([5, 7, 9], dtype=torch.int64),
        active=torch.tensor([1, 1, 0], dtype=torch.int32),
    )

    validation_sum = torch.zeros((1, 2 * capacity), dtype=torch.float32)
    validation_sum[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])
    batch.begin(validation_sum, present)

    assert meta.steering_scale is not None
    assert torch.equal(
        meta.steering_scale,
        torch.tensor([[0.25], [0.0], [0.0]], dtype=torch.float32),
    )

    # Now map row 1 and verify distinct per-row steering scales gather cleanly while inactive row 2 stays 0.0.
    inputs.page_tables[1, 0] = 4
    batch.begin(validation_sum, present)
    assert torch.equal(
        meta.steering_scale,
        torch.tensor([[0.25], [0.90], [0.0]], dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# 6. _PreparedSpeculativeRound._populate_verify_metadata on CPU
# ---------------------------------------------------------------------------


def test_speculative_populate_verify_metadata_gathers_steering_scales_cpu() -> None:
    device = torch.device("cpu")
    capacity, blocks, batch_size, width = 4, 4, 2, 3
    inputs = BatchInputs.allocate(16, blocks, device, capacity=capacity, steering=True)
    verify_meta = Mistral5Metadata.allocate(
        batch_size * width, batch_size, blocks, device, logit_rows=batch_size * width, steering=True
    )

    inputs.live_rows.fill_(2)
    inputs.request_state_rows[0, 0] = 0
    inputs.request_state_rows[1, 0] = 1
    # Row 0 starts at PAGE_TOKENS - 2 with page 0 mapped and page 1 unmapped: 2 valid tokens + 1 unmapped.
    inputs.page_tables[0, 0] = 1
    inputs.page_tables[0, 1] = -1
    # Row 1 has page 0 mapped with 2 active tokens out of width 3.
    inputs.page_tables[1, 0] = 2
    assert inputs.steering_scales is not None
    inputs.steering_scales[:2] = torch.tensor([0.4, 0.85], dtype=torch.float32)

    round_op = _PreparedSpeculativeRound.__new__(_PreparedSpeculativeRound)
    round_op.ctx = SimpleNamespace(inputs=inputs, shards=None)
    round_op.batch = batch_size
    round_op.width = width
    round_op.verify_metadata = verify_meta

    safe_slots = torch.tensor([0, 1], dtype=torch.int64)
    limits = torch.tensor([3, 2], dtype=torch.int32)
    active = torch.tensor([True, True])
    before = torch.tensor([PAGE_TOKENS - 2, 4], dtype=torch.int64)
    candidates = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64)

    round_op._populate_verify_metadata(safe_slots, limits, active, before, candidates)

    assert verify_meta.steering_scale is not None
    expected = torch.tensor([[0.4], [0.4], [0.0], [0.85], [0.85], [0.0]], dtype=torch.float32)
    assert torch.equal(verify_meta.steering_scale, expected)


# ---------------------------------------------------------------------------
# 7. _preparation_identities with None vs two SHA-256 digests
# ---------------------------------------------------------------------------


def test_preparation_identities_steering_hash_preserves_tuning_identity() -> None:
    params_dict: dict[str, object] = {"dim": 3072, "n_layers": 72}
    headers = ["shard0", "shard1"]
    cfg = PreparationConfig(parameters=Mistral5Parameters(vision=VisionParameters()))

    t_default, ns_default, id_default = _preparation_identities(params_dict, headers, cfg, 2)
    t_none, ns_none, id_none = _preparation_identities(
        params_dict, headers, cfg, 2, steering_sidecar_sha256=None
    )
    sha_a = "a" * 64
    sha_b = "b" * 64
    t_a, ns_a, id_a = _preparation_identities(
        params_dict, headers, cfg, 2, steering_sidecar_sha256=sha_a
    )
    t_b, ns_b, id_b = _preparation_identities(
        params_dict, headers, cfg, 2, steering_sidecar_sha256=sha_b
    )

    assert (t_default, ns_default, id_default) == (t_none, ns_none, id_none)
    assert t_none == t_a == t_b
    assert ns_none == {}
    assert ns_a == {"steering_sidecar_sha256": sha_a}
    assert ns_b == {"steering_sidecar_sha256": sha_b}
    assert len({id_none, id_a, id_b}) == 3


# ---------------------------------------------------------------------------
# 8. declare_weights + declared_views on Mistral5Weights with weights.steering
# ---------------------------------------------------------------------------


def test_declare_weights_and_declared_views_with_steering_sidecar(tmp_path: Path) -> None:
    hidden = 16
    sidecar_path = _write_sidecar(tmp_path / "v2.safetensors", _valid_v2_tensors(hidden))
    sidecar = SteeringSidecarV2.load(
        sidecar_path,
        torch.device("cpu"),
        hidden_size=hidden,
        layer_count=4,
        label="Mistral 5",
    )

    weights = Mistral5Weights(
        config=SimpleNamespace(dim=hidden),  # type: ignore[arg-type]
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((8, hidden), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
        lm_head=torch.zeros((8, hidden), dtype=torch.bfloat16),
        blocks=(),
        mtp=None,
        allocated_bytes=0,
        steering=sidecar,
    )

    weight_roots = {"weights": weights}
    weight_components = {
        "weights.embedding": "embedding",
        "weights.readout_logit": "readout",
        "weights.norm": "norm",
        "weights.lm_head": "lm_head",
        "weights.steering": "steering",
    }
    declared = declare_weights(weight_roots, components=weight_components, layers=("blocks",))
    assert dict(declared.components)["weights.steering"] == "steering"
    all_views = list(declared_views(declared))
    views = {name: tensor for name, _, tensor, _, _ in all_views}
    steering_names = {name for name in views if name.startswith("weights.steering.")}
    assert steering_names == {
        "weights.steering.layers[0].basis",
        "weights.steering.layers[1].basis",
        "weights.steering.layers[1].strength",
        "weights.steering.layers[1].read_basis",
        "weights.steering.layers[2].basis",
        "weights.steering.layers[2].strength",
        "weights.steering.layers[2].read_basis",
    }
    assert torch.equal(views["weights.steering.layers[0].basis"], sidecar.layers[0].basis)
    assert torch.equal(views["weights.steering.layers[1].strength"], sidecar.layers[1].strength)
    assert torch.equal(views["weights.steering.layers[1].read_basis"], sidecar.layers[1].read_basis)
    assert torch.equal(views["weights.steering.layers[2].basis"], sidecar.layers[2].basis)
    assert torch.equal(views["weights.steering.layers[2].strength"], sidecar.layers[2].strength)
    assert torch.equal(views["weights.steering.layers[2].read_basis"], sidecar.layers[2].read_basis)


# ---------------------------------------------------------------------------
# 9. PreparedMistral5Decoder CPU/stub tests & SteeringSidecarV2 rejections
# ---------------------------------------------------------------------------


def _make_stub_block_spec(block_idx: int, mixer_type: str, ffn_type: str) -> FusedBlockSpec:
    return FusedBlockSpec(
        block_idx=block_idx,
        mixer_sublayer_idx=block_idx * 2,
        ffn_sublayer_idx=None if ffn_type == "none" else block_idx * 2 + 1,
        ffn_weight_layer_idx=(
            None
            if ffn_type == "none"
            else (block_idx * 2 if ffn_type == "moe" else block_idx * 2 + 1)
        ),
        mixer_type=mixer_type,  # type: ignore[arg-type]
        ffn_type=ffn_type,  # type: ignore[arg-type]
        use_sparse=(mixer_type == "sparse_mqa"),
        has_indexer=(mixer_type == "sparse_mqa"),
        has_shortcut_moe=(ffn_type == "moe"),
    )


def test_prepared_decoder_init_fail_fast_and_block_steering_assignment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hidden, tokens, blocks = 16, 4, 2
    device = torch.device("cpu")

    # _PreparedBlock carries only `steering` (no redundant `has_steering` field).
    assert "steering" in _PreparedBlock.__dataclass_fields__
    assert "has_steering" not in _PreparedBlock.__dataclass_fields__

    sidecar_path = _write_sidecar(
        tmp_path / "decoder_steer.safetensors",
        {
            "layers.0.basis": _orthonormal_basis(1, hidden, seed=10),
            "layers.0.strength": torch.tensor(0.6, dtype=torch.float32),
            "layers.2.basis": _orthonormal_basis(2, hidden, seed=11),
            "layers.2.strength": torch.tensor([0.5, 1.2], dtype=torch.float32),
        },
    )
    sidecar = SteeringSidecarV2.load(
        sidecar_path, device, hidden_size=hidden, layer_count=3, label="Mistral 5"
    )

    specs = (
        _make_stub_block_spec(0, "gdp", "dense_ffn"),
        _make_stub_block_spec(1, "sparse_mqa", "none"),
        _make_stub_block_spec(2, "gdp", "none"),
    )
    stub_blocks = tuple(
        SimpleNamespace(
            spec=spec,
            attention_connection=SimpleNamespace(
                read_logit=torch.zeros((3,)),
                write_logit=torch.zeros((3,)),
                retention_logit=torch.zeros((3,)),
            ),
            attention_norm=torch.ones((hidden,)),
            mixer=SimpleNamespace(
                wqkv_gate=torch.zeros((hidden, hidden)),
                wo=torch.zeros((hidden, hidden)),
                qkv_proj=torch.zeros((hidden, hidden)),
            ),
            ffn_connection=(
                None
                if not spec.has_ffn
                else SimpleNamespace(
                    read_logit=torch.zeros((3,)),
                    write_logit=torch.zeros((3,)),
                    retention_logit=torch.zeros((3,)),
                )
            ),
            ffn_norm=None if not spec.has_ffn else torch.ones((hidden,)),
            ffn=None if not spec.has_ffn else SimpleNamespace(w1=torch.zeros((1,)), w2=torch.zeros((1,))),
        )
        for spec in specs
    )
    cfg = SimpleNamespace(
        dim=hidden,
        norm_eps=1e-5,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=SimpleNamespace(),
        dsa=SimpleNamespace(),
        squared_relu_tanh_clamp_scale=16.0,
        blocks=specs,
    )
    weights = Mistral5Weights(
        config=cfg,  # type: ignore[arg-type]
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((8, hidden), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
        lm_head=torch.zeros((8, hidden), dtype=torch.bfloat16),
        blocks=stub_blocks,  # type: ignore[arg-type]
        mtp=None,
        allocated_bytes=0,
        steering=sidecar,
    )
    arena = ScratchArena(device)
    pool = SimpleNamespace(
        include_donor_indices=False,
        gdp=lambda _idx: SimpleNamespace(),
        sparse_mqa=lambda _idx: SimpleNamespace(),
        gdp_recurrent_address_tables=lambda **_kw: (
            torch.zeros((2,), dtype=torch.int64),
            torch.zeros((2,), dtype=torch.int64),
        ),
    )

    # 1) Missing metadata.steering_scale fails fast in __init__.
    meta_missing = Mistral5Metadata.allocate(tokens, 1, blocks, device, steering=False)
    with pytest.raises(ValueError, match="requires metadata.steering_scale"):
        PreparedMistral5Decoder(
            weights,
            pool,  # type: ignore[arg-type]
            meta_missing,
            mode="decode",
            session=SimpleNamespace(),  # type: ignore[arg-type]
            workspace=arena,
            stream_overlap=False,
            compute_logits=False,
        )

    # 2) Wrong shape or wrong dtype fails fast in __init__.
    bad_shape_meta = Mistral5Metadata(
        token_ids=meta_missing.token_ids,
        gdp=meta_missing.gdp,
        sparse_mqa=meta_missing.sparse_mqa,
        steering_scale=torch.zeros((tokens,), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="metadata.steering_scale must be FP32"):
        PreparedMistral5Decoder(
            weights,
            pool,  # type: ignore[arg-type]
            bad_shape_meta,
            mode="decode",
            session=SimpleNamespace(),  # type: ignore[arg-type]
            workspace=arena,
            stream_overlap=False,
            compute_logits=False,
        )

    bad_dtype_meta = Mistral5Metadata(
        token_ids=meta_missing.token_ids,
        gdp=meta_missing.gdp,
        sparse_mqa=meta_missing.sparse_mqa,
        steering_scale=torch.zeros((tokens, 1), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="metadata.steering_scale must be FP32"):
        PreparedMistral5Decoder(
            weights,
            pool,  # type: ignore[arg-type]
            bad_dtype_meta,
            mode="decode",
            session=SimpleNamespace(),  # type: ignore[arg-type]
            workspace=arena,
            stream_overlap=False,
            compute_logits=False,
        )

    # 3) Valid metadata assigns block.steering from weights.steering.layers.get(spec.block_idx).
    monkeypatch.setattr(mistral5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *_a, **_kw: False)
    monkeypatch.setattr(mistral5_decoder, "_should_emit_fused_mxfp8", lambda *_a, **_kw: False)
    monkeypatch.setattr(mistral5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        mistral5_decoder,
        "prepare_triton",
        lambda *a, **kw: SimpleNamespace(compiled=None),
    )
    monkeypatch.setattr(mistral5_decoder, "PreparedWideWriteDualRead", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mistral5_decoder, "PreparedGDP", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mistral5_decoder, "PreparedSparseMQA", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(mistral5_decoder, "PreparedUngatedMLP", lambda *a, **kw: SimpleNamespace())

    valid_meta = Mistral5Metadata.allocate(tokens, 1, blocks, device, steering=True)
    zero_hidden = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    stub_scratch = SimpleNamespace(
        embed_out=zero_hidden,
        streams=torch.zeros((tokens, 3, hidden), dtype=torch.bfloat16),
        mixer_in=zero_hidden,
        mixer_mx=None,
        shortcut_in=zero_hidden,
        ffn_in=zero_hidden,
        ffn_mx=None,
        final_hidden=zero_hidden,
        selected_hidden=zero_hidden,
        gdp=SimpleNamespace(reduced_output=zero_hidden),
        sparse_mqa=SimpleNamespace(reduced_output=zero_hidden),
        dense_ffn=SimpleNamespace(projected=zero_hidden, intermediate=zero_hidden, output=zero_hidden, w2_mx=None),
        reduced_dense_ffn=zero_hidden,
        moe=SimpleNamespace(),
        local_logits=None,
        logits=None,
    )
    dec = PreparedMistral5Decoder(
        weights,
        pool,  # type: ignore[arg-type]
        valid_meta,
        mode="decode",
        session=SimpleNamespace(),  # type: ignore[arg-type]
        workspace=arena,
        scratch=stub_scratch,  # type: ignore[arg-type]
        stream_overlap=False,
        compute_logits=False,
    )
    assert dec.blocks[0].steering is sidecar.layers[0]
    assert dec.blocks[1].steering is None
    assert dec.blocks[2].steering is sidecar.layers[2]


class _StubGDP(PreparedGDP):
    def __init__(self, out: torch.Tensor) -> None:
        self._out = out

    def __call__(self, x: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
        return self._out.clone()


class _StubSparseMQA(PreparedSparseMQA):
    def __init__(self, out: torch.Tensor) -> None:
        self._out = out

    def __call__(self, x: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
        return self._out.clone()


def test_prepared_decoder_forward_embeddings_all_writers_no_double_steer_and_zero_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mixer, dense FFN, MoE routed/shared, mixer-only (no double steer), unsteered, and bit-exact 0.0."""
    hidden, tokens = 16, 4
    device = torch.device("cpu")
    gen = torch.Generator(device=device).manual_seed(77)

    # Row 0: active 0.5, Row 1: exact 0.0 (with -0.0 and varied BF16 bits), Row 2: active 1.0, Row 3: exact 0.0.
    token_scale = torch.tensor([[0.5], [0.0], [1.0], [0.0]], dtype=torch.float32)

    def _raw_bf16() -> torch.Tensor:
        t = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16)
        t[1, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
        t[3, 1] = torch.tensor(-0.0, dtype=torch.bfloat16)
        return t

    raw_b0_mixer, raw_b0_dense = _raw_bf16(), _raw_bf16()
    raw_b1_mixer, raw_b1_routed, raw_b1_shared = _raw_bf16(), _raw_bf16(), _raw_bf16()
    raw_b2_mixer = _raw_bf16()
    raw_b3_mixer, raw_b3_dense = _raw_bf16(), _raw_bf16()

    steer_b0 = LayerSteeringV2(basis=_orthonormal_basis(1, hidden, seed=21), strength=0.8)
    steer_b1 = LayerSteeringV2(
        basis=_orthonormal_basis(2, hidden, seed=22),
        strength=torch.tensor([0.4, 1.5], dtype=torch.float32),
        read_basis=torch.randn((2, hidden), generator=torch.Generator(device=device).manual_seed(32), dtype=torch.float32) * 1.7,
    )
    steer_b2 = LayerSteeringV2(basis=_orthonormal_basis(3, hidden, seed=23), strength=1.1)

    recorded: dict[str, torch.Tensor | None] = {}

    def _capture_transition(tag: str, *, emit_second: bool = False):
        def _fn(streams, update, *, extra_update=None, out_streams=None, out_1=None, mxfp8_out_1=None, out_2=None):
            recorded[f"{tag}.update"] = update.clone()
            recorded[f"{tag}.extra"] = None if extra_update is None else extra_update.clone()
            first = update.clone() if out_1 is None else out_1
            second = (torch.zeros_like(update), None) if emit_second else None
            return streams, (first, None), second

        return _fn

    blocks = (
        # Block 0: GDP + dense FFN, steered
        _PreparedBlock(
            spec=_make_stub_block_spec(0, "gdp", "dense_ffn"),
            mixer=_StubGDP(raw_b0_mixer),
            gdp_layer_idx=0,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition("b0.mixer"),  # type: ignore[arg-type]
            dense_ffn=lambda _x, encoded_bases=None: raw_b0_dense.clone(),  # type: ignore[arg-type]
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition("b0.end", emit_second=True),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=True,
            steering=steer_b0,
        ),
        # Block 1: GDP + Shortcut MoE, steered (vector strength + read_basis)
        _PreparedBlock(
            spec=_make_stub_block_spec(1, "gdp", "moe"),
            mixer=_StubGDP(raw_b1_mixer),
            gdp_layer_idx=1,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition("b1.mixer"),  # type: ignore[arg-type]
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=SimpleNamespace(  # type: ignore[arg-type]
                run_routed=lambda _x: raw_b1_routed.clone(),
                run_shared=lambda _x, encoded_bases=None: raw_b1_shared.clone(),
            ),
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition("b1.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b1,
        ),
        # Block 2: Sparse MQA mixer-only (ffn_type="none"), steered ONCE (no double steer)
        _PreparedBlock(
            spec=_make_stub_block_spec(2, "sparse_mqa", "none"),
            mixer=_StubSparseMQA(raw_b2_mixer),
            gdp_layer_idx=None,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=None,
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition("b2.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b2,
        ),
        # Block 3: GDP + dense FFN, UNSTEERED (steering=None)
        _PreparedBlock(
            spec=_make_stub_block_spec(3, "gdp", "dense_ffn"),
            mixer=_StubGDP(raw_b3_mixer),
            gdp_layer_idx=2,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition("b3.mixer"),  # type: ignore[arg-type]
            dense_ffn=lambda _x, encoded_bases=None: raw_b3_dense.clone(),  # type: ignore[arg-type]
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition("b3.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=None,
        ),
    )

    monkeypatch.setattr(mistral5_decoder, "launch_triton", lambda *_a, **_kw: None)

    meta = Mistral5Metadata.allocate(tokens, 1, 2, device, steering=True)
    assert meta.steering_scale is not None
    meta.steering_scale.copy_(token_scale)

    dec = object.__new__(PreparedMistral5Decoder)
    dec.metadata = meta
    dec.gdp_records = None
    dec.scratch = SimpleNamespace(
        streams=torch.zeros((tokens, 3, hidden), dtype=torch.bfloat16),
        mixer_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        ffn_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        ffn_mx=None,
        final_hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
    )
    dec._expand_compiled = None
    dec._expand_grid = (tokens, 1, 1)
    dec._expand_options = {}
    dec._first_emit_mixer_mxfp8 = False
    dec._first_has_shortcut = False
    dec.entry_read = lambda streams, **_kw: (
        streams,
        (torch.zeros((tokens, hidden), dtype=torch.bfloat16), None),
        None,
    )
    dec.blocks = blocks
    dec.lm_head = None

    logits, _ = dec.forward_embeddings(torch.zeros((tokens, hidden), dtype=torch.bfloat16))
    assert logits is None

    def _assert_steered(got: torch.Tensor | None, raw: torch.Tensor, steering: LayerSteeringV2) -> None:
        assert got is not None
        expected = _reference_steer_fp32(raw, steering, token_scale)
        assert torch.equal(got.view(torch.uint16), expected.view(torch.uint16))
        # Active rows actually changed; 0.0 rows are bit-exact with raw (including -0.0).
        assert not torch.equal(got[0].view(torch.uint16), raw[0].view(torch.uint16))
        assert not torch.equal(got[2].view(torch.uint16), raw[2].view(torch.uint16))
        assert torch.equal(got[1].view(torch.uint16), raw[1].view(torch.uint16))
        assert torch.equal(got[3].view(torch.uint16), raw[3].view(torch.uint16))

    # Direct in-place ownership check on _steer_residual_update.
    direct_buf = raw_b0_mixer.clone()
    direct_out = _steer_residual_update(direct_buf, steer_b0, token_scale)
    assert direct_out is direct_buf
    _assert_steered(direct_out, raw_b0_mixer, steer_b0)

    # Block 0: mixer + dense FFN both steered.
    _assert_steered(recorded["b0.mixer.update"], raw_b0_mixer, steer_b0)
    _assert_steered(recorded["b0.end.update"], raw_b0_dense, steer_b0)
    assert recorded["b0.end.extra"] is None

    # Block 1: mixer + MoE routed + MoE shared all steered.
    _assert_steered(recorded["b1.mixer.update"], raw_b1_mixer, steer_b1)
    _assert_steered(recorded["b1.end.update"], raw_b1_routed, steer_b1)
    _assert_steered(recorded["b1.end.extra"], raw_b1_shared, steer_b1)

    # Block 2: mixer-only steered ONCE (must NOT equal double-steered output).
    _assert_steered(recorded["b2.end.update"], raw_b2_mixer, steer_b2)
    assert recorded["b2.end.extra"] is None
    double_steered = _reference_steer_fp32(
        _reference_steer_fp32(raw_b2_mixer, steer_b2, token_scale), steer_b2, token_scale
    )
    assert not torch.equal(recorded["b2.end.update"][2].view(torch.uint16), double_steered[2].view(torch.uint16))

    # Block 3: unsteered block passes raw mixer and dense FFN through bit-identically.
    assert recorded["b3.mixer.update"] is not None
    assert recorded["b3.end.update"] is not None
    assert torch.equal(recorded["b3.mixer.update"].view(torch.uint16), raw_b3_mixer.view(torch.uint16))
    assert torch.equal(recorded["b3.end.update"].view(torch.uint16), raw_b3_dense.view(torch.uint16))


def test_steering_sidecar_v2_load_negative_rejections(tmp_path: Path) -> None:
    hidden = 16
    device = torch.device("cpu")
    valid_basis = _orthonormal_basis(2, hidden, seed=50)

    def _load(
        name: str,
        tensors: dict[str, torch.Tensor],
        metadata: dict[str, str] | None = None,
        layer_count: int = 4,
    ):
        path = _write_sidecar(tmp_path / f"{name}.safetensors", tensors, metadata=metadata)
        return SteeringSidecarV2.load(
            path, device, hidden_size=hidden, layer_count=layer_count, label="Mistral 5"
        )

    # pre_o_proj rejected
    with pytest.raises(ValueError, match="pre_o_proj"):
        _load(
            "pre_o_proj",
            {"layers.0.basis": valid_basis, "layers.0.strength": torch.tensor(0.5, dtype=torch.float32)},
            metadata={"read_site": "pre_o_proj", "schema_version": "2"},
        )

    # rank 0 and rank > MAX_SUBSPACE_RANK rejected
    with pytest.raises(ValueError, match="1 <= rank"):
        _load(
            "rank0",
            {
                "layers.0.basis": torch.zeros((0, hidden), dtype=torch.float32),
                "layers.0.strength": torch.tensor(0.5, dtype=torch.float32),
            },
        )
    with pytest.raises(ValueError, match="1 <= rank"):
        _load(
            "rank4",
            {
                "layers.0.basis": _orthonormal_basis(MAX_SUBSPACE_RANK + 1, hidden, seed=51),
                "layers.0.strength": torch.tensor(0.5, dtype=torch.float32),
            },
        )

    # negative strength and strength > 2.0 rejected
    with pytest.raises(ValueError, match="nonnegative"):
        _load(
            "neg_strength",
            {"layers.0.basis": valid_basis, "layers.0.strength": torch.tensor(-0.1, dtype=torch.float32)},
        )
    with pytest.raises(ValueError, match="at most 2.0"):
        _load(
            "too_strong",
            {
                "layers.0.basis": valid_basis,
                "layers.0.strength": torch.tensor([0.5, 2.1], dtype=torch.float32),
            },
        )
    # 0-D scalar strength > 2.0 must also be rejected when v1_rank=None (with and without schema_version="2")
    with pytest.raises(ValueError, match="at most 2.0"):
        _load(
            "too_strong_scalar_v2",
            {
                "layers.0.basis": valid_basis,
                "layers.0.strength": torch.tensor(2.1, dtype=torch.float32),
            },
            metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
        )
    with pytest.raises(ValueError, match="at most 2.0"):
        _load(
            "too_strong_scalar_no_meta",
            {
                "layers.0.basis": valid_basis,
                "layers.0.strength": torch.tensor(2.1, dtype=torch.float32),
            },
        )

    # non-unit norm basis and non-orthogonal basis rows rejected
    with pytest.raises(ValueError, match="unit-norm"):
        _load(
            "non_unit",
            {"layers.0.basis": valid_basis * 2.0, "layers.0.strength": torch.tensor(0.5, dtype=torch.float32)},
        )
    non_orth = torch.stack([valid_basis[0], valid_basis[0]], dim=0)
    with pytest.raises(ValueError, match="orthogonal"):
        _load(
            "non_orth",
            {"layers.0.basis": non_orth, "layers.0.strength": torch.tensor(0.5, dtype=torch.float32)},
        )

    # layer index >= layer_count rejected
    with pytest.raises(ValueError, match="outside the Mistral 5 decoder"):
        _load(
            "oob_layer",
            {"layers.4.basis": valid_basis, "layers.4.strength": torch.tensor(0.5, dtype=torch.float32)},
            layer_count=4,
        )

    # all-zero effective sidecar rejected
    with pytest.raises(ValueError, match="at least one positive-strength layer"):
        _load(
            "all_zero_strength",
            {"layers.0.basis": valid_basis, "layers.0.strength": torch.tensor(0.0, dtype=torch.float32)},
        )

    # mismatched read_basis width rejected
    with pytest.raises(ValueError, match="read_basis"):
        _load(
            "bad_read_basis",
            {
                "layers.0.basis": valid_basis,
                "layers.0.strength": torch.tensor(0.5, dtype=torch.float32),
                "layers.0.read_basis": torch.zeros((2, hidden + 4), dtype=torch.float32),
            },
        )



# ---------------------------------------------------------------------------
# 10. Layer-2 CUDA Triton parity & eager CUDAGraph capture/replay tests
# ---------------------------------------------------------------------------


def _forbid_torch_steering_fallback(*_args, **_kwargs):
    raise AssertionError("CUDA BF16 Mistral 5 steering test unexpectedly fell back to PyTorch reference")


@_CUDA_STEERING_SKIP
def test_mistral5_steering_cuda_triton_parity_and_decoder_writers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CUDA Triton _project_subspace_steering_kernel (inplace=True) across writers and configs."""
    device = torch.device("cuda")
    hidden = 3072
    tokens = 4
    gen = torch.Generator(device=device).manual_seed(2026)

    def _raw_bf16_cuda() -> torch.Tensor:
        t = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
        t[0, 0] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
        t[0, 1] = torch.tensor(0x7FC1, device=device, dtype=torch.uint16).view(torch.bfloat16)
        t[3, 0] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
        t[3, 2] = torch.tensor(0x7FC1, device=device, dtype=torch.uint16).view(torch.bfloat16)
        return t

    def _orthonormal_cuda(rank: int, seed: int) -> torch.Tensor:
        return _orthonormal_basis(rank, hidden, seed=seed).to(device=device)

    def _oblique_read_cuda(rank: int, seed: int) -> torch.Tensor:
        g_cpu = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randn((rank, hidden), generator=g_cpu, dtype=torch.float32) * 1.4).to(device=device)

    configs = (
        LayerSteeringV2(basis=_orthonormal_cuda(1, 101), strength=0.85),
        LayerSteeringV2(
            basis=_orthonormal_cuda(1, 102),
            strength=torch.tensor([1.25], device=device, dtype=torch.float32),
            read_basis=_oblique_read_cuda(1, 202),
        ),
        LayerSteeringV2(
            basis=_orthonormal_cuda(2, 103),
            strength=torch.tensor([0.45, 1.6], device=device, dtype=torch.float32),
            read_basis=_oblique_read_cuda(2, 203),
        ),
        LayerSteeringV2(
            basis=_orthonormal_cuda(3, 104),
            strength=torch.tensor([0.3, 0.9, 1.8], device=device, dtype=torch.float32),
            read_basis=_oblique_read_cuda(3, 204),
        ),
    )

    scale_cases = (
        torch.zeros((tokens, 1), device=device, dtype=torch.float32),
        torch.ones((tokens, 1), device=device, dtype=torch.float32),
        torch.tensor([[0.0], [1.0], [0.5], [0.0]], device=device, dtype=torch.float32),
    )

    monkeypatch.setattr(steering_mod, "_project_subspace_steering_torch", _forbid_torch_steering_fallback)

    for cfg in configs:
        for scales in scale_cases:
            raw = _raw_bf16_cuda()
            if (scales[:, 0] != 0.0).all():
                # Keep active rows finite so allclose compares finite BF16 outputs.
                raw = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
            expected = _reference_steer_fp32(raw, cfg, scales)
            buf = raw.clone()
            out = _steer_residual_update(buf, cfg, scales)
            torch.cuda.synchronize()
            assert out is buf
            zero_rows = scales[:, 0] == 0.0
            active_rows = ~zero_rows
            if zero_rows.any():
                assert torch.equal(out[zero_rows].view(torch.uint16), raw[zero_rows].view(torch.uint16))
            if active_rows.any():
                assert not torch.equal(out[active_rows].view(torch.uint16), raw[active_rows].view(torch.uint16))
                assert torch.allclose(
                    out[active_rows].float(),
                    expected[active_rows].float(),
                    atol=1e-4,
                    rtol=2 * (2**-7),
                )

    # Full PreparedMistral5Decoder.forward_embeddings writer suite on CUDA BF16 (dim=3072).
    token_scale = torch.tensor([[0.0], [1.0], [0.5], [0.0]], device=device, dtype=torch.float32)
    raw_b0_mixer, raw_b0_dense = _raw_bf16_cuda(), _raw_bf16_cuda()
    raw_b1_mixer, raw_b1_routed, raw_b1_shared = _raw_bf16_cuda(), _raw_bf16_cuda(), _raw_bf16_cuda()
    raw_b2_mixer = _raw_bf16_cuda()
    raw_b3_mixer, raw_b3_dense = _raw_bf16_cuda(), _raw_bf16_cuda()

    steer_b0, steer_b1, steer_b2 = configs[0], configs[2], configs[1]
    recorded: dict[str, torch.Tensor | None] = {}

    def _capture_transition_cuda(tag: str, *, emit_second: bool = False):
        def _fn(streams, update, *, extra_update=None, out_streams=None, out_1=None, mxfp8_out_1=None, out_2=None):
            recorded[f"{tag}.update"] = update.clone()
            recorded[f"{tag}.extra"] = None if extra_update is None else extra_update.clone()
            first = update.clone() if out_1 is None else out_1
            second = (torch.zeros_like(update), None) if emit_second else None
            return streams, (first, None), second

        return _fn

    blocks = (
        _PreparedBlock(
            spec=_make_stub_block_spec(0, "gdp", "dense_ffn"),
            mixer=_StubGDP(raw_b0_mixer),
            gdp_layer_idx=0,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition_cuda("b0.mixer"),  # type: ignore[arg-type]
            dense_ffn=lambda _x, encoded_bases=None: raw_b0_dense.clone(),  # type: ignore[arg-type]
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition_cuda("b0.end", emit_second=True),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=True,
            steering=steer_b0,
        ),
        _PreparedBlock(
            spec=_make_stub_block_spec(1, "gdp", "moe"),
            mixer=_StubGDP(raw_b1_mixer),
            gdp_layer_idx=1,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition_cuda("b1.mixer"),  # type: ignore[arg-type]
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=SimpleNamespace(  # type: ignore[arg-type]
                run_routed=lambda _x: raw_b1_routed.clone(),
                run_shared=lambda _x, encoded_bases=None: raw_b1_shared.clone(),
            ),
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition_cuda("b1.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b1,
        ),
        _PreparedBlock(
            spec=_make_stub_block_spec(2, "sparse_mqa", "none"),
            mixer=_StubSparseMQA(raw_b2_mixer),
            gdp_layer_idx=None,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=None,
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition_cuda("b2.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b2,
        ),
        _PreparedBlock(
            spec=_make_stub_block_spec(3, "gdp", "dense_ffn"),
            mixer=_StubGDP(raw_b3_mixer),
            gdp_layer_idx=2,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_capture_transition_cuda("b3.mixer"),  # type: ignore[arg-type]
            dense_ffn=lambda _x, encoded_bases=None: raw_b3_dense.clone(),  # type: ignore[arg-type]
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_capture_transition_cuda("b3.end"),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=None,
        ),
    )

    monkeypatch.setattr(mistral5_decoder, "launch_triton", lambda *_a, **_kw: None)

    meta = Mistral5Metadata.allocate(tokens, 1, 2, device, steering=True)
    assert meta.steering_scale is not None
    # Verify populate_single_sequence steering_scale on CUDA before overriding with mixed scales.
    meta.populate_single_sequence([1, 2], steering_scale=0.75)
    assert torch.equal(
        meta.steering_scale,
        torch.tensor([[0.75], [0.75], [0.0], [0.0]], device=device, dtype=torch.float32),
    )
    meta.steering_scale.copy_(token_scale)

    dec = object.__new__(PreparedMistral5Decoder)
    dec.metadata = meta
    dec.gdp_records = None
    dec.scratch = SimpleNamespace(
        streams=torch.zeros((tokens, 3, hidden), device=device, dtype=torch.bfloat16),
        mixer_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        ffn_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        ffn_mx=None,
        final_hidden=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
    )
    dec._expand_compiled = None
    dec._expand_grid = (tokens, 1, 1)
    dec._expand_options = {}
    dec._first_emit_mixer_mxfp8 = False
    dec._first_has_shortcut = False
    dec.entry_read = lambda streams, **_kw: (
        streams,
        (dec.scratch.mixer_in, None),
        None,
    )
    dec.blocks = blocks
    dec.lm_head = None

    logits, _ = dec.forward_embeddings(torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16))
    torch.cuda.synchronize()
    assert logits is None

    def _assert_steered_cuda(got: torch.Tensor | None, raw: torch.Tensor, steering: LayerSteeringV2) -> None:
        assert got is not None
        expected = _reference_steer_fp32(raw, steering, token_scale)
        # Zero-scale rows (0, 3) retain exact bits including -0.0 and NaN payload.
        assert torch.equal(got[0].view(torch.uint16), raw[0].view(torch.uint16))
        assert torch.equal(got[3].view(torch.uint16), raw[3].view(torch.uint16))
        # Active rows (1, 2) match independent FP32 reference and differ from raw.
        for row in (1, 2):
            assert not torch.equal(got[row].view(torch.uint16), raw[row].view(torch.uint16))
            assert torch.allclose(got[row].float(), expected[row].float(), atol=1e-4, rtol=2 * (2**-7))

    _assert_steered_cuda(recorded["b0.mixer.update"], raw_b0_mixer, steer_b0)
    _assert_steered_cuda(recorded["b0.end.update"], raw_b0_dense, steer_b0)
    assert recorded["b0.end.extra"] is None

    _assert_steered_cuda(recorded["b1.mixer.update"], raw_b1_mixer, steer_b1)
    _assert_steered_cuda(recorded["b1.end.update"], raw_b1_routed, steer_b1)
    _assert_steered_cuda(recorded["b1.end.extra"], raw_b1_shared, steer_b1)

    _assert_steered_cuda(recorded["b2.end.update"], raw_b2_mixer, steer_b2)
    assert recorded["b2.end.extra"] is None
    double_steered = _reference_steer_fp32(
        _reference_steer_fp32(raw_b2_mixer, steer_b2, token_scale), steer_b2, token_scale
    )
    assert not torch.allclose(
        recorded["b2.end.update"][1].float(), double_steered[1].float(), atol=1e-4, rtol=2 * (2**-7)
    )

    assert recorded["b3.mixer.update"] is not None and recorded["b3.end.update"] is not None
    assert torch.equal(recorded["b3.mixer.update"].view(torch.uint16), raw_b3_mixer.view(torch.uint16))
    assert torch.equal(recorded["b3.end.update"].view(torch.uint16), raw_b3_dense.view(torch.uint16))


@_CUDA_STEERING_SKIP
def test_mistral5_steering_cuda_graph_capture_live_scale_alloc_stability_and_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify eager CUDAGraph capture & replay with inplace=True: zero allocs, live scale mutation, sentinel safety."""
    device = torch.device("cuda")
    hidden = 3072
    tokens = 8
    gen = torch.Generator(device=device).manual_seed(4242)

    def _make_raw_with_sentinels() -> torch.Tensor:
        t = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
        # Inactive padded rows (5, 6, 7) carry non-finite and extreme sentinel bits.
        t[5, 0] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
        t[5, 1] = torch.tensor(0x7FC1, device=device, dtype=torch.uint16).view(torch.bfloat16)
        t[6, :] = torch.tensor(float("-inf"), device=device, dtype=torch.bfloat16)
        t[7, :] = torch.tensor(65000.0, device=device, dtype=torch.bfloat16)
        # Also include -0.0 in an active-range row to verify 0.0 replay preserves its sign bit.
        t[0, 0] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
        return t

    raw_b0_mixer = _make_raw_with_sentinels()
    raw_b0_routed = _make_raw_with_sentinels()
    raw_b0_shared = _make_raw_with_sentinels()
    raw_b1_mixer = _make_raw_with_sentinels()

    # Pre-allocated fixed-address scratch and output buffers so capture performs zero allocations.
    buf_b0_mixer = torch.empty_like(raw_b0_mixer)
    buf_b0_routed = torch.empty_like(raw_b0_routed)
    buf_b0_shared = torch.empty_like(raw_b0_shared)
    buf_b1_mixer = torch.empty_like(raw_b1_mixer)

    out_b0_mixer = torch.empty_like(raw_b0_mixer)
    out_b0_routed = torch.empty_like(raw_b0_routed)
    out_b0_shared = torch.empty_like(raw_b0_shared)
    out_b1_mixer = torch.empty_like(raw_b1_mixer)

    steer_b0 = LayerSteeringV2(
        basis=_orthonormal_basis(2, hidden, seed=301).to(device=device),
        strength=torch.tensor([0.5, 1.35], device=device, dtype=torch.float32),
        read_basis=(
            torch.randn((2, hidden), generator=torch.Generator(device="cpu").manual_seed(302), dtype=torch.float32)
            * 1.3
        ).to(device=device),
    )
    steer_b1 = LayerSteeringV2(
        basis=_orthonormal_basis(1, hidden, seed=303).to(device=device),
        strength=0.9,
    )

    class _FixedBufGDP(PreparedGDP):
        def __init__(self, src: torch.Tensor, buf: torch.Tensor) -> None:
            self._src = src
            self._buf = buf

        def __call__(self, x: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
            self._buf.copy_(self._src)
            return self._buf

    class _FixedBufSparseMQA(PreparedSparseMQA):
        def __init__(self, src: torch.Tensor, buf: torch.Tensor) -> None:
            self._src = src
            self._buf = buf

        def __call__(self, x: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
            self._buf.copy_(self._src)
            return self._buf

    def _fixed_transition(dst_update: torch.Tensor, dst_extra: torch.Tensor | None = None):
        def _fn(streams, update, *, extra_update=None, out_streams=None, out_1=None, mxfp8_out_1=None, out_2=None):
            dst_update.copy_(update)
            if dst_extra is not None and extra_update is not None:
                dst_extra.copy_(extra_update)
            first = update if out_1 is None else out_1
            second = (out_2, None) if out_2 is not None else None
            return streams, (first, None), second

        return _fn

    def _run_routed(_x: torch.Tensor) -> torch.Tensor:
        buf_b0_routed.copy_(raw_b0_routed)
        return buf_b0_routed

    def _run_shared(_x: torch.Tensor, encoded_bases=None) -> torch.Tensor:
        buf_b0_shared.copy_(raw_b0_shared)
        return buf_b0_shared

    monkeypatch.setattr(steering_mod, "_project_subspace_steering_torch", _forbid_torch_steering_fallback)
    monkeypatch.setattr(mistral5_decoder, "launch_triton", lambda *_a, **_kw: None)

    meta = Mistral5Metadata.allocate(tokens, 1, 2, device, steering=True)
    assert meta.steering_scale is not None

    dec = object.__new__(PreparedMistral5Decoder)
    dec.metadata = meta
    dec.gdp_records = None
    dec.scratch = SimpleNamespace(
        streams=torch.zeros((tokens, 3, hidden), device=device, dtype=torch.bfloat16),
        mixer_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        ffn_in=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
        ffn_mx=None,
        final_hidden=torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16),
    )
    dec._expand_compiled = None
    dec._expand_grid = (tokens, 1, 1)
    dec._expand_options = {}
    dec._first_emit_mixer_mxfp8 = False
    dec._first_has_shortcut = True
    dec.entry_read = lambda streams, **_kw: (
        streams,
        (dec.scratch.mixer_in, None),
        (dec.scratch.shortcut_in, None),
    )
    dec.blocks = (
        _PreparedBlock(
            spec=_make_stub_block_spec(0, "gdp", "moe"),
            mixer=_FixedBufGDP(raw_b0_mixer, buf_b0_mixer),
            gdp_layer_idx=0,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_fixed_transition(out_b0_mixer),  # type: ignore[arg-type]
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=SimpleNamespace(run_routed=_run_routed, run_shared=_run_shared),  # type: ignore[arg-type]
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_fixed_transition(out_b0_routed, out_b0_shared),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b0,
        ),
        _PreparedBlock(
            spec=_make_stub_block_spec(1, "sparse_mqa", "none"),
            mixer=_FixedBufSparseMQA(raw_b1_mixer, buf_b1_mixer),
            gdp_layer_idx=None,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=None,
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=None,
            ffn_emit_mxfp8=False,
            routed_task=None,
            end_write_next_read=_fixed_transition(out_b1_mixer),  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steer_b1,
        ),
    )
    dec.lm_head = None

    emb = torch.zeros((tokens, hidden), device=device, dtype=torch.bfloat16)

    # Eager warmup compiles the Triton steering kernels before CUDA graph capture.
    meta.steering_scale.fill_(0.0)
    dec.forward_embeddings(emb)
    torch.cuda.synchronize()
    # torch.cuda.graph() flushes idle caching-allocator segments on __enter__;
    # clear them beforehand so prior tests in the same process do not inflate reserved_before.
    gc.collect()
    torch.cuda.empty_cache()

    alloc_before = torch.cuda.memory_allocated(device)
    reserved_before = torch.cuda.memory_reserved(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dec.forward_embeddings(emb)
    torch.cuda.synchronize()

    # Allocation stability: inplace=True performs zero graph_pool allocations during capture.
    assert torch.cuda.memory_allocated(device) == alloc_before
    assert torch.cuda.memory_reserved(device) == reserved_before

    valid_pos = torch.tensor([True, True, True, True, True, False, False, False], device=device)
    req_scale = torch.tensor([1.0], device=device, dtype=torch.float32)

    replay_schedules = (
        torch.zeros((tokens, 1), device=device, dtype=torch.float32),
        torch.where(valid_pos, req_scale[0], 0.0).unsqueeze(1),
        torch.tensor([[0.0], [0.5], [1.0], [0.25], [0.0], [0.0], [0.0], [0.0]], device=device, dtype=torch.float32),
        torch.zeros((tokens, 1), device=device, dtype=torch.float32),
    )

    writer_pairs = (
        (out_b0_mixer, raw_b0_mixer, steer_b0),
        (out_b0_routed, raw_b0_routed, steer_b0),
        (out_b0_shared, raw_b0_shared, steer_b0),
        (out_b1_mixer, raw_b1_mixer, steer_b1),
    )

    for schedule in replay_schedules:
        meta.steering_scale.copy_(schedule)
        alloc_pre = torch.cuda.memory_allocated(device)
        reserved_pre = torch.cuda.memory_reserved(device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_pre
        assert torch.cuda.memory_reserved(device) == reserved_pre

        zero_rows = schedule[:, 0] == 0.0
        active_rows = ~zero_rows
        for got, raw, cfg in writer_pairs:
            # Inactive padded sentinel rows (5, 6, 7) and all 0.0 rows retain exact uint16 bits.
            assert torch.equal(got[zero_rows].view(torch.uint16), raw[zero_rows].view(torch.uint16))
            assert torch.equal(got[5:].view(torch.uint16), raw[5:].view(torch.uint16))
            if active_rows.any():
                expected = _reference_steer_fp32(raw, cfg, schedule)
                assert not torch.equal(got[active_rows].view(torch.uint16), raw[active_rows].view(torch.uint16))
                assert torch.allclose(
                    got[active_rows].float(),
                    expected[active_rows].float(),
                    atol=1e-4,
                    rtol=2 * (2**-7),
                )



def test_steering_closed_form_one_hot_and_stream_overlap_ordering_cpu(monkeypatch) -> None:
    """Verify closed-form analytical steering on CPU and post-join ordering under stream_overlap=True."""
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.steering import LayerSteeringV2
    from hyperflare_recipes.recipes.mistral5.decoder import (
        Mistral5Metadata,
        PreparedMistral5Decoder,
        _PreparedBlock,
        _steer_residual_update,
    )
    import hyperflare_recipes.recipes.mistral5.decoder as decoder_mod
    from hyperflare_recipes.recipes.mistral5.gdp import PreparedGDP

    # 1. Closed-form analytical check (independent of _project_subspace_steering_torch):
    #    basis = e_0, read_basis = 2 * e_0, strength = 0.5 -> scale=1.0 zeroes dim 0 and leaves dims 1..3 untouched;
    #    scale=0.5 subtracts 0.5 * x[0]; scale=0.0 preserves exact bits including -0.0.
    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    read_basis = torch.tensor([[2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    steering = LayerSteeringV2(basis=basis, strength=0.5, read_basis=read_basis)
    buf = torch.tensor(
        [
            [4.0, 7.0, -3.0, 1.5],
            [4.0, -2.0, 5.0, 0.25],
            [-0.0, 9.0, -0.0, 2.0],
        ],
        dtype=torch.bfloat16,
    )
    token_scale = torch.tensor([[1.0], [0.5], [0.0]], dtype=torch.float32)
    out = _steer_residual_update(buf, steering, token_scale)
    assert out is buf
    assert torch.equal(
        out[0], torch.tensor([0.0, 7.0, -3.0, 1.5], dtype=torch.bfloat16)
    )
    assert torch.equal(
        out[1], torch.tensor([2.0, -2.0, 5.0, 0.25], dtype=torch.bfloat16)
    )
    assert out[2, 0].view(torch.uint16).item() == 0x8000  # exact -0.0 preserved
    assert out[2, 2].view(torch.uint16).item() == 0x8000
    assert torch.equal(
        out[2], torch.tensor([-0.0, 9.0, -0.0, 2.0], dtype=torch.bfloat16)
    )

    # 2. Shortcut-MoE stream_overlap=True ordering check via side_streams.TRACE:
    #    launch routed_task -> steer mixer_out (disjoint buffer) -> join routed_task -> steer end_update & end_extra.
    tokens = 2
    d = 4
    events: list[tuple[object, ...]] = []
    monkeypatch.setattr(side_streams, "TRACE", events)
    import contextlib

    class _FakeStream:
        def __init__(self, stream=0, device=None):
            self.cuda_stream = stream

        def wait_stream(self, other):
            pass

        def wait_event(self, event):
            pass

    class _FakeEvent:
        def record(self, stream=None):
            pass

    monkeypatch.setattr(
        side_streams,
        "side_stream",
        lambda *args, **kwargs: _FakeStream(13),
    )
    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(decoder_mod, "launch_triton", lambda *_a, **_kw: None)

    orig_steer = decoder_mod._steer_residual_update

    def _spy_steer(tensor, layer_steering, scale):
        events.append(("steer", tensor.data_ptr()))
        return orig_steer(tensor, layer_steering, scale)

    monkeypatch.setattr(decoder_mod, "_steer_residual_update", _spy_steer)

    routed_buf = torch.tensor(
        [[6.0, 1.0, 2.0, 3.0], [8.0, 4.0, 5.0, 6.0]], dtype=torch.bfloat16
    )
    mixer_buf = torch.tensor(
        [[4.0, 2.0, 3.0, 4.0], [10.0, 5.0, 6.0, 7.0]], dtype=torch.bfloat16
    )
    shared_buf = torch.tensor(
        [[2.0, 7.0, 8.0, 9.0], [12.0, 1.0, 2.0, 3.0]], dtype=torch.bfloat16
    )
    assert routed_buf.data_ptr() != mixer_buf.data_ptr()
    assert shared_buf.data_ptr() != routed_buf.data_ptr()

    class _StubGDP(PreparedGDP):
        def __init__(self):
            pass

        def __call__(self, mixer_in, *, encoded_bases=None):
            return mixer_buf

    class _StubMoE:
        has_routed_collective = False

        def run_shared(self, ffn_source, *, encoded_bases=None):
            return shared_buf

        def finish_routed(self, x):
            return x

    def _routed_side_body(inputs, outputs):
        outputs[0].copy_(routed_buf)

    task = side_streams.register(
        _routed_side_body, "mistral5-routed", torch.device("cpu")
    )
    try:
        side_out = torch.empty_like(routed_buf)
        written_end: dict[str, torch.Tensor] = {}

        def _mixer_write_ffn_read(streams, mixer_out, **kwargs):
            return streams, (torch.zeros((tokens, d), dtype=torch.bfloat16), None), None

        def _end_write_next_read(streams, end_update, *, extra_update=None, **kwargs):
            written_end["end_update"] = end_update.clone()
            written_end["end_extra"] = extra_update.clone()
            return streams, (streams[:, 0, :], None), None

        spec = _make_stub_block_spec(0, "gdp", "moe")
        block = _PreparedBlock(
            spec=spec,
            mixer=_StubGDP(),
            gdp_layer_idx=0,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_mixer_write_ffn_read,  # type: ignore[arg-type]
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=_StubMoE(),  # type: ignore[arg-type]
            ffn_emit_mxfp8=False,
            routed_task=task,
            end_write_next_read=_end_write_next_read,  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steering,
        )

        meta = Mistral5Metadata.allocate(tokens, 1, 1, torch.device("cpu"), steering=True)
        assert meta.steering_scale is not None
        meta.steering_scale.fill_(1.0)

        scratch = SimpleNamespace(
            streams=torch.zeros((tokens, 3, d), dtype=torch.bfloat16),
            mixer_in=torch.zeros((tokens, d), dtype=torch.bfloat16),
            mixer_mx=None,
            shortcut_in=torch.zeros((tokens, d), dtype=torch.bfloat16),
            ffn_in=torch.zeros((tokens, d), dtype=torch.bfloat16),
            ffn_mx=None,
            final_hidden=torch.zeros((tokens, d), dtype=torch.bfloat16),
            moe=SimpleNamespace(routed_output=side_out, expert_out=side_out),
        )
        decoder = object.__new__(PreparedMistral5Decoder)
        decoder.metadata = meta
        decoder.gdp_records = None
        decoder.blocks = (block,)
        decoder.lm_head = None
        decoder.scratch = scratch
        decoder._expand_compiled = None
        decoder._expand_grid = (tokens, 1, 1)
        decoder._expand_options = {}
        decoder._first_emit_mixer_mxfp8 = False
        decoder._first_has_shortcut = True
        decoder.entry_read = lambda streams, **_kw: (
            streams,
            (scratch.mixer_in, None),
            (scratch.shortcut_in, None),
        )
        decoder.forward_embeddings(torch.zeros((tokens, d), dtype=torch.bfloat16))

        # Verify exact sequence: launch -> steer(mixer_out) -> join -> steer(end_update) -> steer(end_extra)
        kinds = [e[0] for e in events]
        assert kinds == ["launch", "steer", "join", "steer", "steer"], f"Unexpected event order: {events}"
        assert events[0][2] == "mistral5-routed"
        assert events[1][1] == mixer_buf.data_ptr()
        assert events[2][2] == "mistral5-routed"
        assert events[3][1] == side_out.data_ptr()
        assert events[4][1] == shared_buf.data_ptr()
        # Both end_update (routed_out) and end_extra (shared_out) had dim 0 zeroed by closed-form steering
        assert torch.all(written_end["end_update"][:, 0] == 0.0)
        assert torch.all(written_end["end_extra"][:, 0] == 0.0)
    finally:
        task.close()
