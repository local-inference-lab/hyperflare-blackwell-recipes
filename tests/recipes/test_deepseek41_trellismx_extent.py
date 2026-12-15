# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 expert preparation and P8 must slice the same global sign sequence."""

import hashlib

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from b12x.moe._shared.p8.p8_coupled_scales import validate_coupled_per_expert_v2_component
from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER
from b12x.moe.fused_moe.trellismx import TrellisMxMetadata, prepare_trellismx_experts
from b12x.moe.fused_moe.trellismx_p8 import (
    _packed_boundary,
    _record,
    prepare_trellismx_p8_external_experts,
    verify_trellismx_p8_attachment,
)
from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource
from hyperflare_recipes.components.tiered_moe_offload import trellis_min_dummy_pool_bytes
from hyperflare_recipes.recipes.deepseek41.trellismx import (
    ds41_inline_csf_options,
    load_trellismx_layer_payload,
    resolve_trellismx_source,
)

from .test_deepseek41_trellismx import _write_synthetic_sidecar_dir


def _write_boundary_sidecars(tmp_path, layout, width=1152):
    directory, layers = _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=1, hidden=512, local_inter=width)
    for tp2_rank, tensors in enumerate(layers[0]):
        path = directory / f"layer-000-rank-{tp2_rank}.safetensors"
        with safe_open(path, framework="pt") as reader:
            metadata = reader.metadata()
            payload = {name: tensors[name] for name in reader.keys()}
        # Draw zero is all ones and cannot distinguish two rank slices.
        payload["coupled_sign_draw_u8"].fill_(1)
        metadata.update(
            law="procedural-npk", alphabet="e4m3", compander_scale="2.0", scale="ue8m0-k32",
            pair_mix_multiplier=str(PAIR_MIX_MULTIPLIER), pair_mix_increment=str(PAIR_MIX_INCREMENT),
            rate_assignment_sha256=hashlib.sha256(payload["expert_rate_u8"].numpy()).hexdigest(),
            experts_k2="1", experts_p25="1", experts_k3="1", experts_k4="1",
        )
        if layout == "channels":
            metadata.update(slice_begin=str(tp2_rank * width), slice_end=str((tp2_rank + 1) * width),
                            intermediate_per_rank=str(width))
        elif layout == "atoms":
            metadata.update(local_atom_begin=str(tp2_rank * width // 32), intermediate_size=str(width))
        elif layout == "vectors":
            scales = payload["intermediate_scales_fp16"]
            payload["intermediate_scales_fp16"] = scales.view(4, 3, width)
            metadata["sha256_intermediate_scales_fp16"] = hashlib.sha256(scales.numpy()).hexdigest()
            metadata["slice_end"] = str(width)
        save_file(payload, path, metadata=metadata)


@pytest.mark.parametrize(
    "world_size,rank,layout,global_width",
    [
        (2, 1, "flat", 2304),
        (2, 1, "vectors", 2304),
        (2, 1, "atoms", 2304),
        (3, 1, "flat", 2304),
        (3, 1, "vectors", 2304),
        (1, 0, "vectors", 2304),
        # Expert preparation requires complete 128-channel post-Hadamard blocks.
        (4, 3, "atoms", 2048),
        (6, 5, "channels", 2304),
        (1, 0, "channels", 2304),
    ],
)
def test_trellismx_rank_boundary_matches_p8(tmp_path, world_size, rank, layout, global_width):
    _write_boundary_sidecars(tmp_path, layout, global_width // 2)
    source = resolve_trellismx_source(tmp_path, world_size=world_size, num_layers=1)
    tensors, metadata = load_trellismx_layer_payload(source, layer=0, rank=rank)
    local = global_width // world_size
    if layout == "atoms":
        assert metadata["intermediate_size"] == str(local)
        assert metadata["local_atom_begin"] == str(rank * local // 32)
    if layout == "channels":
        assert metadata["intermediate_per_rank"] == str(local)
    if layout == "atoms" and world_size == 2:
        assert "slice_begin" not in metadata
    else:
        assert metadata["slice_begin"] == str(rank * local)
        assert metadata["slice_end"] == str((rank + 1) * local)
    runtime = validate_coupled_per_expert_v2_component(
        metadata, tensors, layer=0, rank=rank, experts=4, hidden=512, intermediate=local, world_size=world_size,
    )
    prepared = prepare_trellismx_experts(
        tensors, metadata, num_experts=4, hidden_size=512, intermediate_size=local,
        global_intermediate_size=global_width, top_k=2, device="cpu",
    )
    assert torch.equal(_packed_boundary(_record(prepared)), runtime.packed)


def test_tp4_sidecar_extents_at_deepseek_width(tmp_path):
    _write_boundary_sidecars(tmp_path, "atoms")
    source = resolve_trellismx_source(tmp_path, world_size=4, num_layers=1)
    for rank in range(4):
        _, metadata = load_trellismx_layer_payload(source, layer=0, rank=rank, load_streams=False)
        assert metadata["slice_begin"] == str(rank * 576)
        assert metadata["slice_end"] == str((rank + 1) * 576)
        assert metadata["local_atom_begin"] == str(rank * 18)
        parsed = TrellisMxMetadata.from_sidecar(
            metadata, num_experts=4, hidden_size=512, intermediate_size=576, top_k=2, global_intermediate_size=2304,
        )
        assert (parsed.first_slot, parsed.slot_count) == (rank * 18, 18)


def test_native_vector_scales_match_external_pool_boundary(tmp_path):
    _write_boundary_sidecars(tmp_path, "vectors")
    source = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    tensors, metadata = load_trellismx_layer_payload(source, layer=0, rank=1, load_streams=False)
    runtime = P8NativeTPMoE(
        P8TensorSource(tensors, metadata), layer=0, tp_rank=1, world_size=2, device=torch.device("cpu"),
        topk=2, hidden=512, intermediate=1152, options=ds41_inline_csf_options(),
        external_stream_pool=torch.empty(trellis_min_dummy_pool_bytes(4, 512, 1152), dtype=torch.uint8),
    )
    attached = prepare_trellismx_p8_external_experts(runtime, metadata, top_k=2, global_intermediate_size=2304)
    verify_trellismx_p8_attachment(attached)
    tensors, metadata = load_trellismx_layer_payload(source, layer=0, rank=1)
    resident = prepare_trellismx_experts(
        tensors, metadata, num_experts=4, hidden_size=512, intermediate_size=1152,
        global_intermediate_size=2304, top_k=2, device="cpu",
    )
    assert torch.equal(_record(attached).intermediate_rotations, _packed_boundary(_record(resident)))


@pytest.fixture
def native_rank(tmp_path):
    directory, layers = _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=1)
    path = directory / "layer-000-rank-1.safetensors"
    with safe_open(path, framework="pt") as reader:
        metadata = reader.metadata()
        payload = {name: layers[0][1][name] for name in reader.keys()}
    return path, payload, metadata


@pytest.mark.parametrize("offset", [{"slice_begin": "0"}, {"local_atom_begin": "0"}])
def test_native_explicit_offset_precedes_rank(tmp_path, native_rank, offset):
    path, payload, metadata = native_rank
    # An explicit first slice on rank one distinguishes precedence from rank-based inference.
    metadata.update(offset, slice_end="32")
    save_file(payload, path, metadata=metadata)
    source = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    _, loaded = load_trellismx_layer_payload(source, layer=0, rank=1, load_streams=False)
    assert loaded.get("slice_begin") == offset.get("slice_begin")
    assert loaded.get("local_atom_begin") == offset.get("local_atom_begin")
    assert loaded["slice_end"] == "32"


@pytest.mark.parametrize("shape", [None, (96,), (4, 97), (4, 2, 48), (4, 3, 0)])
def test_native_rejects_invalid_intermediate_scales(tmp_path, native_rank, shape):
    path, payload, metadata = native_rank
    if shape is None:
        del payload["intermediate_scales_fp16"]
    else:
        payload["intermediate_scales_fp16"] = torch.ones(shape, dtype=torch.float16)
    save_file(payload, path, metadata=metadata)
    source = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    with pytest.raises(ValueError, match=r"layer-000-rank-1\.safetensors.*intermediate_scales_fp16"):
        load_trellismx_layer_payload(source, layer=0, rank=1, load_streams=False)
