# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 Flash TrellisMX release: detection, sidecar experts, and MTP layer 45.

The release is a routed-expert overlay on a pinned carrier. Every tensor except
the routed experts is read from ``<root>/carrier`` exactly as stored, and each
routed layer takes its experts from ``<root>/sidecars``: one file per layer and
tensor-parallel rank, carrying the eight tensors of the coupled H512/H128
contract. The two trellis payloads are already b12x's assembled ``w13``/``w2``
int16 carriers, so nothing here re-encodes, requantizes, rounds or casts a
codeword or a scale: the only numeric-adjacent operations are ``.contiguous()``
and host-to-device copies.

The codec is procedural NPK (multiplier ``0xCBAC1FED``, mask/or
``0x8FFF8FFF``/``0x3B603B60``, two fp16 halves added), which the sidecar
metadata records under its own older label. Preparation of the prepared expert
bundle belongs to b12x's fused-MoE ``trellismx`` source format; this module
supplies the validated sidecar tensors and metadata and hands them over.

Every sidecar is read once during preparation and parsed and copied from those
same bytes. For uniform K4 overlay releases (``trellismx.hf-overlay-release.v1``),
preparation checks each sidecar's byte size and whole-file SHA-256 against the
release manifest. For per-expert CSF releases
(``trellismx-p8-per-expert-release.v2``), preparation verifies the 168-file byte
total and rate-assignment SHA-256 against the manifest and checks each tensor's
``sha256_<name>`` digest when present in the sidecar's safetensors header.
Serving never reads a sidecar: an exported package holds the prepared tensors.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from hyperflare_recipes.components.trellismx_release import (
    CARRIER_DIRECTORY, MANIFEST_NAME, MANIFEST_SCHEMA, PER_EXPERT_MANIFEST_SCHEMA,
    PER_EXPERT_SCALE_STORAGES, TRANSFORM_PATH, parse_trellismx_allocation, sidecar_path,
    trellismx_overlay, trellismx_per_expert_overlay,
    validate_per_expert_trellismx_manifest, validate_trellismx_manifest,
)


if TYPE_CHECKING:
    import torch
    from b12x.moe.fused_moe import PreparedExperts

CHECKPOINT_ID = "codec-v2-uniform-k4-mtp45-k4"
SIDECAR_SCHEMA = "glm53-p8-coupled-h512-h128-tp4-rank.v1"
PER_EXPERT_SIDECAR_SCHEMA = "trellismx-p8-coupled-per-expert-rank.v2"
PER_EXPERT_RATES = ("k2", "p25", "k3", "k4")
PER_EXPERT_TILE_I16 = {"k2": 32, "p25": 40, "k3": 48, "k4": 64}
PER_EXPERT_CSF_ENCODINGS = frozenset({
    "ue8m0-row-base-offset1-u32-exceptions.v1",
    "ue8m0-row-base-offset1-u24-exceptions.v1",
})

# Geometry the recipe and every sidecar's metadata agree on.
HIDDEN_SIZE = 4096
GLOBAL_INTERMEDIATE = 2048
NUM_EXPERTS = 288
TOP_K = 8
WORLD_SIZE = 4
BITS = 4
FIRST_ROUTED_LAYER = 3
LAST_MAIN_ROUTED_LAYER = 44
ROUTED_LAYERS = tuple(range(FIRST_ROUTED_LAYER, LAST_MAIN_ROUTED_LAYER + 1))
MTP_LAYER = 45
TRELLISMX_OVERLAY = trellismx_overlay()
TRELLISMX_PER_EXPERT_OVERLAY = trellismx_per_expert_overlay()
SLOT_CHANNELS = 32
# GLM-5.3's SwiGLU clamp. The sidecars were encoded for exactly this activation
# (contract ``activation: silu-cap10``), so preparation accepts no other value.
SWIGLU_LIMIT = 10.0

# One sidecar holds exactly these tensors, with these safetensors dtypes.
TENSOR_DTYPES = {
    "w13_trellis": "I16",
    "w2_trellis": "I16",
    "w13_scale_ue8m0": "U8",
    "w2_scale_ue8m0": "U8",
    "intermediate_scales_fp16": "F16",
    "coupled_sign_draw_u8": "U8",
    "gate_up_suh_fp16": "F16",
    "down_svh_fp16": "F16",
}
_NUMPY_DTYPES = {"I16": "int16", "U16": "uint16", "U8": "uint8", "U32": "uint32", "F16": "float16"}
_ELEMENT_BYTES = {"I16": 2, "U16": 2, "U8": 1, "U32": 4, "F16": 2}
# A sidecar header is a few KiB; anything near this bound is not one.
_MAX_HEADER_BYTES = 100 << 20

# Release gates 5: the per-sidecar metadata the release's own loader checks.
SIDECAR_IDENTITY = {
    "schema": SIDECAR_SCHEMA,
    "bits": str(BITS),
    "world_size": str(WORLD_SIZE),
    "tp_slice": "contiguous-atom32-v1",
    "global_intermediate": str(GLOBAL_INTERMEDIATE),
}

# The coupled transform the sidecar tensors are encoded under. b12x's trellismx
# preparation implements exactly this contract, so a different value here means
# the payloads are not what that preparation consumes.
SIDECAR_CONTRACT = {
    "law": "procedural-mcg-alpha2",
    "alphabet": "e4m3",
    "scale": "ue8m0-k32",
    "signed_scales": "true",
    "ldlq": "false",
    "activation": "silu-cap10",
    "h512": "normalized-sylvester-512-v1",
    "h128": "normalized-sylvester-128-v1",
    "boundary": "coupled-h512-h128-suh-svh-v1",
    "composition_target": "coupled-h512-h128-suh-svh-v1",
    "sign_generator": "qsrt-coupled-signs-v1",
    "sign_draw": "0",
    "sign_pre_axis": "1",
    "sign_post_axis": "2",
    "coupled_signs_shared": "true",
    "gate_up_suh_shared": "true",
    "down_svh_shared": "true",
    "coupled_scale_order": "gate_svh-up_svh-down_suh",
    "fc1_scale_plane_order": "up-gate",
    "fc1_trellis_slot_order": "gate-up",
    "fc1_interleave": "slot0-atom32-slot1-atom32-v1",
    "quantized_input_order": "bf16-cvt-rn-fp16-h512-fp32-suh-fp32-h128-fp32-e4m3-ue8m0-k32",
    "quantized_down_order": "silu-cap10-fp32-sign-h128-fp32-down-suh-fp32-h128-fp32-e4m3-ue8m0-k32",
    # The P8 runtime's full-coupled validator requires these too; checking them here keeps a
    # sidecar from passing CPU preparation only to fail when the runtime is attached.
    "component": "p8-coupled-h512-h128-sign-v1",
    "cast_order": "luke-qsrt-coupled-reference-v1",
    "full_coupled": "true",
    "transform_id": "normalized-h512-outer-h128-inner-sign-draw0-v1",
}

# The quantized_layers entries the carrier's config.json declares, exactly: only the
# routed experts are quantized, so the sidecars replace exactly those tensors and every
# other projection is stored. The MTP layer's declared MXFP8 is superseded by its sidecar
# exactly as the main layers' NVFP4 is.
_QUANTIZED_LAYERS = {layer: {"quant_algo": "NVFP4", "group_size": 16}
                     for layer in range(FIRST_ROUTED_LAYER, MTP_LAYER)}
_QUANTIZED_LAYERS[MTP_LAYER] = {"quant_algo": "MXFP8", "group_size": 32}


@dataclass(frozen=True)
class TrellisMxSidecar:
    """One layer and rank's sidecar file as the release manifest declares it."""

    layer: int
    rank: int
    path: Path
    bytes: int
    sha256: str
    source_design_sha256: str


@dataclass(frozen=True)
class TrellisMxRelease:
    """A validated TrellisMX overlay release (uniform K4 v1 or per-expert CSF v2)."""

    root: Path
    manifest_sha256: str
    layers: tuple[int, ...]
    world_size: int
    mtp_layer: int | None
    carrier_repository: str
    carrier_revision: str
    files: tuple[TrellisMxSidecar, ...]
    # SHA-256 of design/transform.json (v1) or rate assignment (v2).
    transform_sha256: str
    per_expert: bool = False
    rate_set: tuple[str, ...] = ()
    achieved_bits: float | None = None
    carrier_at_root: bool = False

    @property
    def carrier_root(self) -> Path:
        """The directory holding every tensor the sidecars do not replace."""
        return self.root if self.carrier_at_root else (self.root / CARRIER_DIRECTORY)

    @property
    def routed_layers(self) -> tuple[int, ...]:
        return tuple(layer for layer in self.layers if layer != self.mtp_layer)

    @property
    def runtime_world_sizes(self) -> tuple[int, ...]:
        """Tensor-parallel world sizes that can load this release at preparation time."""
        if self.per_expert and self.world_size == 4:
            return (2, 4)
        return (self.world_size,)

    @cached_property
    def _sidecars_by_layer_rank(self) -> dict[tuple[int, int], TrellisMxSidecar]:
        return {(entry.layer, entry.rank): entry for entry in self.files}

    def sidecar(self, layer: int, rank: int) -> TrellisMxSidecar:
        entry = self._sidecars_by_layer_rank.get((layer, rank))
        if entry is None:
            raise ValueError(f"trellismx release {self.root} has no sidecar for layer {layer} rank {rank}")
        return entry

    def local_intermediate_size(self, world_size: int | None = None) -> int:
        """Intermediate channels one rank holds; the intermediate axis is cut into 32-channel slots."""
        target = self.world_size if world_size is None else world_size
        return GLOBAL_INTERMEDIATE // target


def _gate(number, message: str) -> ValueError:
    return ValueError(f"trellismx release gate {number}: {message}")


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f"{what} at {path} is unreadable: {error}") from error


def _json_document(raw: bytes, path: Path, what: str) -> dict:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"{what} at {path} is unreadable: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{what} at {path} must be a JSON object")
    return value


def _json_object(path: Path, what: str) -> dict:
    return _json_document(_read_bytes(path, what), path, what)


def _sha256_field(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _int_field(value, what: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{what} must be an integer, got {value!r}")
    return value


def _manifest_files(manifest: dict, root: Path, layers: tuple[int, ...], world_size: int) -> tuple[TrellisMxSidecar, ...]:
    """Gate 4: one entry per layer and rank, named and sized as the release declares."""
    try:
        validate_trellismx_manifest(manifest)
    except ValueError as error:
        raise _gate(4, str(error)) from error
    files = []
    for entry in manifest["files"]:
        layer = _int_field(entry.get("layer"), "sidecar entry layer")
        rank = _int_field(entry.get("rank"), "sidecar entry rank")
        expected_path = sidecar_path(layer, rank, world_size)
        if entry.get("path") != expected_path:
            raise _gate(4, f"sidecar path {entry.get('path')!r} does not name layer {layer} rank {rank}"
                           f" ({expected_path})")
        if entry.get("bits") != BITS:
            raise _gate(4, f"{expected_path}: bits must be {BITS}, got {entry.get('bits')!r}")
        size = entry["bytes"]
        digest = entry.get("sha256")
        design = entry.get("source_design_sha256")
        if not _sha256_field(digest) or not _sha256_field(design):
            raise _gate(4, f"{expected_path}: file and source-design SHA-256 must be 64 lowercase hex digits")
        path = root / expected_path
        if not path.is_file():
            raise _gate(4, f"missing sidecar {path}")
        actual = path.stat().st_size
        if actual != size:
            raise _gate(4, f"{path}: {actual} bytes, manifest declares {size}")
        files.append(TrellisMxSidecar(layer, rank, path, size, digest, design))
    files.sort(key=lambda entry: (entry.layer, entry.rank))
    return tuple(files)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _header_length(prefix: bytes, size: int, path) -> int:
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < length <= min(_MAX_HEADER_BYTES, size - 8):
        raise ValueError(f"sidecar {path} has an invalid safetensors header length")
    return length


def _header_entries(raw: bytes, size: int, path) -> tuple[dict[str, str], dict[str, tuple[str, tuple[int, ...], int]]]:
    """Validate one safetensors header against a file of ``size`` bytes.

    Returns the string metadata and each tensor's dtype, shape and absolute byte
    offset. The tensors must cover the payload exactly, in order, without holes
    or overlap, so no byte of the file is outside a declared tensor.
    """
    try:
        header = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"sidecar {path} header is unreadable: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"sidecar {path} header must be a JSON object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
        raise ValueError(f"sidecar {path} metadata must map names to strings")
    begin, entries = 8 + len(raw), {}
    for name, entry in header.items():
        dtype, shape, offsets = ((entry.get("dtype"), entry.get("shape"), entry.get("data_offsets"))
                                 if isinstance(entry, dict) else (None, None, None))
        if (dtype not in _ELEMENT_BYTES or not isinstance(shape, list)
                or any(type(value) is not int or value < 0 for value in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(value) is not int or value < 0 for value in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * _ELEMENT_BYTES[dtype]):
            raise ValueError(f"sidecar {path}: invalid dtype, shape or byte range for tensor {name!r}")
        entries[name] = (dtype, tuple(shape), begin + offsets[0])
    end = begin
    for name, (dtype, shape, offset) in sorted(entries.items(), key=lambda item: item[1][2]):
        if offset != end:
            raise ValueError(f"sidecar {path}: overlap or hole before tensor {name!r}")
        end += math.prod(shape) * _ELEMENT_BYTES[dtype]
    if end != size:
        raise ValueError(f"sidecar {path}: tensors cover {end} of its {size} bytes")
    return metadata, entries


def sidecar_header(path: Path) -> tuple[dict[str, str], dict[str, tuple[str, tuple[int, ...]]]]:
    """Read one sidecar's metadata and tensor geometry without reading any payload."""
    try:
        with Path(path).open("rb", buffering=0) as source:
            size = os.fstat(source.fileno()).st_size
            length = _header_length(source.read(8), size, path)
            raw = source.read(length)
    except OSError as error:
        raise ValueError(f"sidecar {path} is unreadable: {error}") from error
    if len(raw) != length:
        raise ValueError(f"sidecar {path} has a truncated safetensors header")
    metadata, entries = _header_entries(raw, size, path)
    return metadata, {name: (dtype, shape) for name, (dtype, shape, _) in entries.items()}


def validate_sidecar_metadata(metadata: dict[str, str], *, layer: int, rank: int, world_size: int,
                              expected_design_sha256: str | None = None,
                              expected_transform_sha256: str | None = None) -> None:
    """Gate 5 and the coupled-transform contract, for one sidecar's metadata."""
    for name, expected in SIDECAR_IDENTITY.items():
        if metadata.get(name) != expected:
            raise _gate(5, f"layer {layer} rank {rank}: metadata {name} is {metadata.get(name)!r},"
                           f" expected {expected!r}")
    if metadata.get("layer") != str(layer) or metadata.get("rank") != str(rank):
        raise _gate(5, f"sidecar metadata names layer {metadata.get('layer')!r} rank {metadata.get('rank')!r},"
                       f" not layer {layer} rank {rank}")
    if metadata.get("local_atom_begin") != str(rank * (GLOBAL_INTERMEDIATE // world_size) // SLOT_CHANNELS):
        raise _gate(5, f"layer {layer} rank {rank}: local_atom_begin is {metadata.get('local_atom_begin')!r},"
                       f" expected {rank * (GLOBAL_INTERMEDIATE // world_size) // SLOT_CHANNELS}")
    for name, expected in SIDECAR_CONTRACT.items():
        if metadata.get(name) != expected:
            raise ValueError(f"trellismx sidecar layer {layer} rank {rank}: {name} is {metadata.get(name)!r},"
                             f" but the coupled contract requires {expected!r}")
    if expected_design_sha256 is not None and metadata.get("source_design_sha256") != expected_design_sha256:
        raise _gate(5, f"layer {layer} rank {rank}: source_design_sha256 is"
                       f" {metadata.get('source_design_sha256')!r}, manifest declares {expected_design_sha256!r}")
    if expected_transform_sha256 is not None and metadata.get("encoder_transform_sha256") != expected_transform_sha256:
        raise _gate(5, f"layer {layer} rank {rank}: encoder_transform_sha256 is"
                       f" {metadata.get('encoder_transform_sha256')!r}, but {TRANSFORM_PATH} hashes to"
                       f" {expected_transform_sha256!r}")


def expected_tensor_shapes(local_intermediate_size: int) -> dict[str, tuple[int, ...]]:
    """The eight sidecar tensors' shapes for one rank's contiguous intermediate slice."""
    if (type(local_intermediate_size) is not int or local_intermediate_size <= 0
            or local_intermediate_size % SLOT_CHANNELS or GLOBAL_INTERMEDIATE % local_intermediate_size):
        raise ValueError(f"trellismx local intermediate size must divide {GLOBAL_INTERMEDIATE} into"
                         f" {SLOT_CHANNELS}-channel slots, got {local_intermediate_size!r}")
    row_groups = 2 * local_intermediate_size // SLOT_CHANNELS
    hidden_tiles = HIDDEN_SIZE // 16
    return {
        "w13_trellis": (2, NUM_EXPERTS, hidden_tiles, row_groups, 16 * BITS),
        "w2_trellis": (NUM_EXPERTS, row_groups, hidden_tiles, 16 * BITS),
        "w13_scale_ue8m0": (NUM_EXPERTS, 2 * local_intermediate_size, HIDDEN_SIZE // 32),
        "w2_scale_ue8m0": (NUM_EXPERTS, HIDDEN_SIZE, local_intermediate_size // 32),
        "intermediate_scales_fp16": (NUM_EXPERTS, 3 * local_intermediate_size),
        "coupled_sign_draw_u8": (NUM_EXPERTS,),
        "gate_up_suh_fp16": (HIDDEN_SIZE,),
        "down_svh_fp16": (HIDDEN_SIZE,),
    }


def validate_sidecar_tensors(tensors: dict[str, tuple[str, tuple[int, ...]]], *, layer: int, rank: int,
                             local_intermediate_size: int) -> None:
    """The shape and dtype gate of the release contract, without reading payloads."""
    if set(tensors) != set(TENSOR_DTYPES):
        missing = sorted(set(TENSOR_DTYPES) - set(tensors))
        extra = sorted(set(tensors) - set(TENSOR_DTYPES))
        raise ValueError(f"trellismx sidecar layer {layer} rank {rank} tensor set differs from the release"
                         f" contract: missing {missing}, unexpected {extra}")
    for name, shape in expected_tensor_shapes(local_intermediate_size).items():
        dtype, actual = tensors[name]
        if dtype != TENSOR_DTYPES[name] or actual != shape:
            raise ValueError(f"trellismx sidecar layer {layer} rank {rank}: {name} is {dtype} {actual},"
                             f" expected {TENSOR_DTYPES[name]} {shape}")


def _validate_carrier_geometry(config: dict) -> None:
    """Gate 6: architecture and routed-MoE geometry declared in ``config.json``."""
    if config.get("architectures") != ["Glm5NextForConditionalGeneration"]:
        raise _gate(6, f"config.json architectures is {config.get('architectures')!r},"
                       " expected ['Glm5NextForConditionalGeneration']")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise _gate(6, "config.json has no text_config")
    for name, expected in {"hidden_size": HIDDEN_SIZE, "moe_intermediate_size": GLOBAL_INTERMEDIATE,
                           "n_routed_experts": NUM_EXPERTS, "swiglu_limit": SWIGLU_LIMIT}.items():
        if text.get(name) != expected:
            raise _gate(6, f"config.json text_config.{name} is {text.get(name)!r}, expected {expected!r}")


def _config_gates(config: dict) -> None:
    """Gate 6: the architecture and geometry the recipe prepares, and which tensors are quantized."""
    _validate_carrier_geometry(config)
    from ignition.preparation.quantization import quantized_layers

    # ModelOpt MIXED_PRECISION with unquantized KV, the form Flare's loaders read.
    try:
        quantized = quantized_layers(config)
    except ValueError as error:
        raise _gate(6, f"config.json quantization_config: {error}") from error
    expected = {f"model.language_model.layers.{layer}.mlp.experts": entry
                for layer, entry in _QUANTIZED_LAYERS.items()}
    # Every entry is compared whole, so a malformed or extended declaration is rejected too.
    actual = dict(quantized)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        changed = sorted(name for name in set(actual) & set(expected) if actual[name] != expected[name])
        raise _gate(6, "quantized_layers must declare exactly the routed expert modules the sidecars replace,"
                       f" each as {_QUANTIZED_LAYERS[FIRST_ROUTED_LAYER]} (layer {MTP_LAYER}:"
                       f" {_QUANTIZED_LAYERS[MTP_LAYER]}): missing {missing}, unexpected {unexpected},"
                       f" changed {changed}")


def _validate_per_expert_v2_header(
    metadata: dict[str, str],
    tensors: dict[str, tuple[str, tuple[int, ...]]],
    *,
    layer: int,
    rank: int,
    expected_assignment_sha256: str,
    expected_scale_storage: str,
) -> dict[str, int]:
    """Validate one ``trellismx-p8-coupled-per-expert-rank.v2`` sidecar header."""
    if metadata.get("schema") != PER_EXPERT_SIDECAR_SCHEMA:
        raise _gate(5, f"layer {layer} rank {rank}: schema is {metadata.get('schema')!r}, "
                       f"expected {PER_EXPERT_SIDECAR_SCHEMA!r}")
    if metadata.get("law") not in ("procedural-npk", "procedural-mcg-alpha2"):
        raise _gate(5, f"layer {layer} rank {rank}: unsupported law {metadata.get('law')!r}")
    if metadata.get("alphabet") != "e4m3" or metadata.get("scale") != "ue8m0-k32":
        raise _gate(5, f"layer {layer} rank {rank}: unsupported alphabet/scale")
    if metadata.get("layer") != str(layer) or metadata.get("rank") != str(rank):
        raise _gate(5, f"layer {layer} rank {rank}: metadata layer/rank mismatch")
    if metadata.get("tp_size") != str(WORLD_SIZE) or metadata.get("num_experts") != str(NUM_EXPERTS):
        raise _gate(5, f"layer {layer} rank {rank}: tp_size/num_experts mismatch")
    if metadata.get("rate_assignment_sha256") != expected_assignment_sha256:
        raise _gate(5, f"layer {layer} rank {rank}: rate_assignment_sha256 mismatch")
    if expected_scale_storage not in PER_EXPERT_SCALE_STORAGES:
        raise _gate(5, f"layer {layer} rank {rank}: unsupported expected scale_storage {expected_scale_storage!r}")
    scale_storage = metadata.get("scale_storage")
    if scale_storage not in PER_EXPERT_SCALE_STORAGES:
        raise _gate(5, f"layer {layer} rank {rank}: unsupported scale_storage {scale_storage!r}")
    if scale_storage != expected_scale_storage:
        raise _gate(
            5,
            f"layer {layer} rank {rank}: scale_storage is {scale_storage!r}, "
            f"manifest declares {expected_scale_storage!r}",
        )
    if scale_storage == "csf" and metadata.get("csf_encoding") not in PER_EXPERT_CSF_ENCODINGS:
        raise _gate(5, f"layer {layer} rank {rank}: unsupported csf_encoding {metadata.get('csf_encoding')!r}")
    local = GLOBAL_INTERMEDIATE // WORLD_SIZE
    expected_atom_begin = str((rank * local) // SLOT_CHANNELS)
    if "local_atom_begin" in metadata and metadata["local_atom_begin"] != expected_atom_begin:
        raise _gate(
            5,
            f"layer {layer} rank {rank}: local_atom_begin is {metadata['local_atom_begin']!r}, "
            f"expected {expected_atom_begin!r}",
        )
    h_tiles, l_tiles = HIDDEN_SIZE // 16, local // 16
    counts: dict[str, int] = {}
    for rate in PER_EXPERT_RATES:
        count = int(metadata.get(f"experts_{rate}", "0"))
        counts[rate] = count
        if count > 0:
            words = PER_EXPERT_TILE_I16[rate]
            for tname, exp_shape in (
                (f"w13_trellis_{rate}", (2, count, h_tiles, l_tiles, words)),
                (f"w2_trellis_{rate}", (count, l_tiles, h_tiles, words)),
            ):
                if tname not in tensors or tensors[tname] != ("I16", exp_shape):
                    raise _gate(5, f"layer {layer} rank {rank}: {tname} expected I16 {exp_shape}, "
                                   f"got {tensors.get(tname)!r}")
    if sum(counts.values()) != NUM_EXPERTS:
        raise _gate(5, f"layer {layer} rank {rank}: rate counts {counts} do not sum to {NUM_EXPERTS}")
    if tensors.get("expert_rate_u8") != ("U8", (NUM_EXPERTS,)):
        raise _gate(5, f"layer {layer} rank {rank}: invalid expert_rate_u8")
    slot_entry = tensors.get("expert_slot_u16")
    if slot_entry not in (("U16", (NUM_EXPERTS,)), ("I16", (NUM_EXPERTS,))):
        raise _gate(5, f"layer {layer} rank {rank}: invalid expert_slot_u16 {slot_entry!r}")
    for bname, exp in (
        ("intermediate_scales_fp16", ("F16", (NUM_EXPERTS, 3 * local))),
        ("gate_up_suh_fp16", ("F16", (HIDDEN_SIZE,))),
        ("down_svh_fp16", ("F16", (HIDDEN_SIZE,))),
    ):
        if tensors.get(bname) != exp:
            raise _gate(5, f"layer {layer} rank {rank}: {bname} expected {exp}, got {tensors.get(bname)!r}")
    return counts


def _is_per_expert_v2_overlay(root: Path, manifest: dict, manifest_bytes: bytes) -> TrellisMxRelease:
    """Validate a ``trellismx-p8-per-expert-release.v2`` release (168 CSF sidecars + root BF16 carrier)."""
    try:
        validate_per_expert_trellismx_manifest(manifest)
    except ValueError as error:
        raise _gate(2, str(error)) from error
    assign_sha = manifest["assignment_sha256"]
    declared_counts = manifest["counts"]
    declared_bytes = manifest["total_sidecar_bytes"]
    scale_storage = manifest["scale_storage"]
    for req in ("model.safetensors.index.json", "config.json"):
        if not (root / req).is_file():
            raise _gate(3, f"per-expert release root {root} missing {req}")
    cfg = _json_object(root / "config.json", "release config.json")
    _validate_carrier_geometry(cfg)

    layers = tuple(range(FIRST_ROUTED_LAYER, LAST_MAIN_ROUTED_LAYER + 1))
    files: list[TrellisMxSidecar] = []
    agg_counts = {r: 0 for r in PER_EXPERT_RATES}
    total_size = 0
    seen_rates: set[str] = set()
    for layer in layers:
        layer_counts = None
        for rank in range(WORLD_SIZE):
            rel = sidecar_path(layer, rank, WORLD_SIZE)
            spath = root / rel
            if not spath.is_file():
                raise _gate(4, f"missing per-expert sidecar {spath}")
            sz = spath.stat().st_size
            total_size += sz
            meta, tensors = sidecar_header(spath)
            counts = _validate_per_expert_v2_header(
                meta, tensors, layer=layer, rank=rank, expected_assignment_sha256=assign_sha,
                expected_scale_storage=scale_storage,
            )
            if layer_counts is None:
                layer_counts = counts
            elif counts != layer_counts:
                raise _gate(5, f"layer {layer} rank {rank} counts {counts} disagree with rank 0 {layer_counts}")
            for r, c in counts.items():
                if c > 0:
                    seen_rates.add(r)
            files.append(TrellisMxSidecar(layer, rank, spath, sz, "", assign_sha))
        assert layer_counts is not None
        for r, c in layer_counts.items():
            agg_counts[r] += c
    if total_size != declared_bytes:
        raise _gate(4, f"sidecars total {total_size} bytes, manifest declares {declared_bytes}")
    for r in PER_EXPERT_RATES:
        if agg_counts[r] != int(declared_counts.get(r, 0)):
            raise _gate(4, f"aggregate {r} expert count {agg_counts[r]} != manifest {declared_counts.get(r)}")
    ordered_rates = tuple(r for r in PER_EXPERT_RATES if r in seen_rates)

    return TrellisMxRelease(
        root=root,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        layers=layers,
        world_size=WORLD_SIZE,
        mtp_layer=None,
        carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=tuple(files),
        transform_sha256=assign_sha,
        per_expert=True,
        rate_set=ordered_rates,
        achieved_bits=float(manifest.get("achieved_bits", 0.0)),
        carrier_at_root=True,
    )


def is_trellismx_overlay(root: str | Path) -> TrellisMxRelease | None:
    """Return the validated release rooted at ``root``, or None when ``root`` is not one.

    Supports both uniform K4 overlay releases (``trellismx.hf-overlay-release.v1``)
    and four-rate per-expert CSF QEC releases (``trellismx-p8-per-expert-release.v2``).
    """
    root = Path(root).expanduser()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    # One read: the recorded identity is the digest of the very bytes every gate parses.
    manifest_bytes = _read_bytes(manifest_path, "trellismx manifest")
    manifest = _json_document(manifest_bytes, manifest_path, "trellismx manifest")
    if manifest.get("schema") == PER_EXPERT_MANIFEST_SCHEMA:
        return _is_per_expert_v2_overlay(root, manifest, manifest_bytes)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        return None

    # Gate 2: the uniform K4 checkpoint identity and its per-layer rank allocation.
    if manifest.get("checkpoint") != CHECKPOINT_ID:
        raise _gate(2, f"checkpoint is {manifest.get('checkpoint')!r}, expected {CHECKPOINT_ID!r}")
    try:
        allocated = parse_trellismx_allocation(manifest)
    except ValueError as error:
        raise _gate(2, str(error)) from error
    if set(allocated) != set(range(FIRST_ROUTED_LAYER, MTP_LAYER + 1)):
        raise _gate(2, f"allocation covers layers {sorted(allocated)}, expected"
                       f" {FIRST_ROUTED_LAYER} through {MTP_LAYER}")
    if set(allocated.values()) != {WORLD_SIZE}:
        raise _gate(2, f"allocation world sizes are {sorted(set(allocated.values()))}, expected {WORLD_SIZE}")
    mtp = manifest.get("mtp")
    if not isinstance(mtp, dict) or mtp.get("layer") != MTP_LAYER or mtp.get("bits") != BITS:
        raise _gate(2, f"mtp must declare layer {MTP_LAYER} at {BITS} bits, got {mtp!r}")

    # Gate 3: the pinned carrier this release overlays.
    carrier = manifest.get("carrier")
    if not isinstance(carrier, dict):
        raise _gate(3, "manifest carrier must be an object")
    repository, revision = carrier.get("repo_id"), carrier.get("revision")
    if (not isinstance(repository, str) or not repository
            or not isinstance(revision, str) or len(revision) != 40
            or any(character not in "0123456789abcdef" for character in revision)):
        raise _gate(3, f"manifest carrier must pin a repository and a 40-digit revision, got {carrier!r}")
    carrier_root = root / CARRIER_DIRECTORY
    for name in ("model.safetensors.index.json", "config.json"):
        if not (carrier_root / name).is_file():
            raise _gate(3, f"carrier directory {carrier_root} has no {name}")
    carrier_config = _json_object(carrier_root / "config.json", "carrier config.json")
    root_config = _json_object(root / "config.json", "release config.json")
    if carrier_config != root_config:
        raise _gate(3, "the release's config.json differs from the carrier's: the root does not describe"
                       " the carrier the sidecars overlay")

    # Gate 6 before the 172 sidecar headers: a wrong config rejects the release fastest.
    _config_gates(root_config)

    layers = tuple(sorted(allocated))
    files = _manifest_files(manifest, root, layers, WORLD_SIZE)
    if not (root / TRANSFORM_PATH).is_file():
        raise _gate(4, f"missing {root / TRANSFORM_PATH}, the encoder transform the sidecars pin")
    transform_sha256 = hashlib.sha256((root / TRANSFORM_PATH).read_bytes()).hexdigest()

    # Gate 5: every sidecar's own metadata, checked against the manifest entry.
    for entry in files:
        metadata, tensors = sidecar_header(entry.path)
        validate_sidecar_metadata(metadata, layer=entry.layer, rank=entry.rank, world_size=WORLD_SIZE,
                                  expected_design_sha256=entry.source_design_sha256,
                                  expected_transform_sha256=transform_sha256)
        validate_sidecar_tensors(tensors, layer=entry.layer, rank=entry.rank,
                                 local_intermediate_size=GLOBAL_INTERMEDIATE // WORLD_SIZE)

    return TrellisMxRelease(
        root=root, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        layers=layers, world_size=WORLD_SIZE, mtp_layer=MTP_LAYER,
        carrier_repository=repository, carrier_revision=revision, files=files, transform_sha256=transform_sha256)


def _read_verified(entry: TrellisMxSidecar) -> bytearray:
    """The sidecar's bytes, read once and checked against its declared size and optional manifest SHA-256.

    When the release manifest declares a whole-file digest (uniform K4 v1
    releases), the SHA-256 covers the header, metadata, and every payload before
    the caller parses and copies those same bytes. Per-expert v2 sidecars carry
    an empty ``entry.sha256`` and skip whole-file hashing here; per-tensor header
    digests are checked in ``_verified_sidecar`` when present. Reading directly
    into one pre-sized bytearray avoids duplicating ~547 MB sidecars in host RAM.
    """
    buffer = bytearray(entry.bytes)
    try:
        with entry.path.open("rb") as fh, memoryview(buffer) as view:
            bytes_read = 0
            while bytes_read < entry.bytes:
                chunk = fh.readinto(view[bytes_read:])
                if not chunk:
                    break
                bytes_read += chunk
            extra = fh.read(1) if bytes_read == entry.bytes else b""
    except OSError as error:
        raise ValueError(f"trellismx sidecar {entry.path} is unreadable: {error}") from error
    if bytes_read != entry.bytes or extra:
        detail = f"exceeds {entry.bytes} bytes" if extra else f"is {bytes_read} bytes"
        raise ValueError(
            f"trellismx sidecar {entry.path} {detail}, but the release manifest"
            f" declares {entry.bytes}"
        )
    if entry.sha256:
        digest = hashlib.sha256(buffer).hexdigest()
        if digest != entry.sha256:
            raise ValueError(f"trellismx sidecar {entry.path} SHA-256 is {digest}, but the release manifest"
                             f" declares {entry.sha256}")
    return buffer


def _verified_sidecar(release: TrellisMxRelease, layer: int, rank: int):
    """One sidecar verified against the manifest and validated: its entry, metadata and payload arrays.

    The arrays are views of the verified buffer, which they keep alive.
    """
    import numpy

    entry = release.sidecar(layer, rank)
    buffer = _read_verified(entry)
    raw = bytes(buffer[8:8 + _header_length(bytes(buffer[:8]), len(buffer), entry.path)])
    metadata, entries = _header_entries(raw, len(buffer), entry.path)
    is_per_expert = release.per_expert
    arrays = {}
    for name, (dtype, shape, offset) in entries.items():
        array = numpy.frombuffer(buffer, dtype=numpy.dtype(_NUMPY_DTYPES[dtype]).newbyteorder("<"),
                                 count=math.prod(shape), offset=offset).reshape(shape)
        # Safetensors stores little-endian values at any byte offset; use them in native order and alignment.
        if not (array.dtype.isnative and array.flags.aligned):
            array = array.astype(array.dtype.newbyteorder("="))
        if is_per_expert:
            exp_t_sha = metadata.get(f"sha256_{name}")
            if exp_t_sha is not None and hashlib.sha256(memoryview(array).cast("B")).hexdigest() != exp_t_sha:
                raise ValueError(
                    f"trellismx per-expert sidecar layer {layer} rank {rank} tensor {name} SHA-256 mismatch"
                )
        arrays[name] = array
    return entry, metadata, arrays


def prepared_metadata(
    metadata: dict[str, str], *, global_intermediate_size: int, world_size: int = WORLD_SIZE
) -> dict[str, str]:
    """The sidecar metadata with its rank slice in the source format's units."""
    local = global_intermediate_size // world_size
    rank_begin = int(metadata["rank"]) * local if "rank" in metadata else None
    if "local_atom_begin" in metadata:
        begin = int(metadata["local_atom_begin"]) * SLOT_CHANNELS
        if rank_begin is not None and begin != rank_begin:
            raise ValueError(
                f"trellismx sidecar metadata local_atom_begin={metadata['local_atom_begin']!r} implies"
                f" slice_begin={begin}, disagreeing with rank={metadata['rank']!r} ({rank_begin})"
            )
    else:
        begin = int(metadata["rank"]) * local
    derived = {"slice_begin": str(begin), "slice_end": str(begin + local)}
    for name, value in derived.items():
        if name in metadata and metadata[name] != value:
            raise ValueError(f"trellismx sidecar metadata {name} is {metadata[name]!r},"
                             f" but the release's own fields imply {value!r}")
    return {**derived, **metadata}


def prepare_trellismx_experts(tensors: dict[str, "torch.Tensor"], metadata: dict[str, str], *,
                              num_experts: int, hidden_size: int, intermediate_size: int, top_k: int,
                              device) -> "PreparedExperts":
    """Hand the validated sidecar to b12x's fused-MoE ``trellismx`` source format.

    Until that format lands in this b12x tree the import fails, naming the module:
    a release whose expert format has no prepared execution must not be served.
    The format fixes its activation; preparation rejects a bundle whose activation
    is not the BF16 SiLU capped at GLM-5.3's clamp that the sidecars encode.
    """
    try:
        from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts as prepare
    except ImportError as error:
        raise RuntimeError(
            "this b12x build has no fused-MoE trellismx source format"
            " (b12x.moe.fused_moe.trellismx.prepare_trellismx_experts), so a TrellisMX release's"
            f" routed experts cannot be prepared: {error}") from error
    prepared = prepare(tensors, metadata, num_experts=num_experts, hidden_size=hidden_size,
                       intermediate_size=intermediate_size, top_k=top_k, device=device)
    activation = prepared.plan.activation
    if (activation.nonlinearity, activation.swiglu_limit, activation.swiglu_clamp_after_silu) != (
            "silu", SWIGLU_LIMIT, False):
        raise ValueError(f"b12x prepared TrellisMX experts with activation {activation}, but the sidecars"
                         f" encode SiLU with GLM-5.3's SwiGLU clamp {SWIGLU_LIMIT}")
    return prepared


def _merge_tp4_pair(
    tensors_a: dict[str, "torch.Tensor"],
    meta_a: dict[str, str],
    tensors_b: dict[str, "torch.Tensor"],
    meta_b: dict[str, str],
    *,
    layer: int,
    tp2_rank: int,
) -> tuple[dict[str, "torch.Tensor"], dict[str, str]]:
    """Merge a contiguous TP4 sidecar pair ``(2*r, 2*r+1)`` into one lossless TP2 rank payload."""
    try:
        from b12x.moe._shared.p8.tp2_merge import merge_tp4_pair_to_tp2
    except ImportError as error:
        raise RuntimeError(
            "this b12x build lacks b12x.moe._shared.p8.tp2_merge.merge_tp4_pair_to_tp2, "
            f"required to merge TP4 per-expert TrellisMX sidecars into TP2: {error}"
        ) from error
    return merge_tp4_pair_to_tp2(tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=tp2_rank)


def load_trellis_experts(release: TrellisMxRelease, *, layer: int, rank: int, world_size: int,
                         hidden_size: int, global_intermediate_size: int, num_experts: int, top_k: int,
                         swiglu_limit: float, device, params_dtype) -> "PreparedExperts":
    """Prepare one layer and rank's routed experts from its sidecar (or TP4 pair at TP2).

    At TP4, rank ``r`` loads its single contiguous 512-channel sidecar. For per-expert v2
    releases loaded at TP2 (``release.world_size == 4`` and ``world_size == 2``), rank ``r``
    loads and verifies the contiguous TP4 pair ``(2*r, 2*r + 1)`` and merges them losslessly
    into a 1024-channel TP2 slice through ``b12x.moe._shared.p8.tp2_merge.merge_tp4_pair_to_tp2``.
    """
    import torch

    if not isinstance(release, TrellisMxRelease):
        raise TypeError("trellismx expert loading requires a TrellisMxRelease")
    supported_world_sizes = release.runtime_world_sizes
    if world_size not in supported_world_sizes:
        raise ValueError(
            f"trellismx experts require world_size in {supported_world_sizes}, got {world_size!r}"
        )
    if type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError(f"trellismx rank must be in [0, {world_size}), got {rank!r}")
    for name, actual, expected in (("hidden_size", hidden_size, HIDDEN_SIZE),
                                   ("global_intermediate_size", global_intermediate_size, GLOBAL_INTERMEDIATE),
                                   ("num_experts", num_experts, NUM_EXPERTS),
                                   ("top_k", top_k, TOP_K),
                                   ("swiglu_limit", swiglu_limit, SWIGLU_LIMIT)):
        if actual != expected:
            raise ValueError(f"trellismx experts require {name} {expected}, got {actual!r}")
    if params_dtype is not torch.bfloat16:
        raise ValueError(f"trellismx experts execute BF16 activations, got {params_dtype}")
    local = global_intermediate_size // world_size
    if local != release.local_intermediate_size(world_size):
        raise ValueError(f"trellismx rank width {local} is not the release's"
                         f" {release.local_intermediate_size(world_size)}")
    if layer not in release.layers:
        raise ValueError(f"trellismx release {release.root} has no sidecar for layer {layer}")
    if release.per_expert and release.world_size == 4 and world_size == 2:
        entry_a, meta_a, arrays_a = _verified_sidecar(release, layer, 2 * rank)
        _, meta_b, arrays_b = _verified_sidecar(release, layer, 2 * rank + 1)
        tensors_a = {name: torch.from_numpy(array) for name, array in arrays_a.items()}
        tensors_b = {name: torch.from_numpy(array) for name, array in arrays_b.items()}
        del arrays_a, arrays_b
        merged_tensors, metadata = _merge_tp4_pair(
            tensors_a, meta_a, tensors_b, meta_b, layer=layer, tp2_rank=rank
        )
        del tensors_a, tensors_b
        entry = entry_a
        payload = {name: tensor.to(device) for name, tensor in merged_tensors.items()}
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        del merged_tensors
    else:
        entry, metadata, arrays = _verified_sidecar(release, layer, rank)
        payload = {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        del arrays
    prepared = prepare_trellismx_experts(
        payload,
        prepared_metadata(metadata, global_intermediate_size=global_intermediate_size, world_size=world_size),
        num_experts=num_experts, hidden_size=hidden_size, intermediate_size=local, top_k=top_k,
        device=torch.device(device))
    for name, expected in (("num_experts", num_experts), ("hidden_size", hidden_size),
                           ("intermediate_size", local)):
        if getattr(prepared, name, None) != expected:
            raise ValueError(f"prepared trellismx experts report {name}"
                             f" {getattr(prepared, name, None)!r}, expected {expected}")
    # The P8 kernels execute on CUDA only; loading onto the CPU validates the release and
    # its sidecars without executing experts, so it has no runtime to attach.
    if torch.device(device).type == "cuda":
        attached = attach_p8_runtime(prepared, release, entry, metadata, payload, layer=layer, rank=rank,
                                     world_size=world_size, local_intermediate_size=local, device=device)
        del prepared, payload
        return attached
    return prepared


def _p8_serving_options(*, per_expert: bool):
    from b12x.moe.fused_moe import trellismx_p8_runtime as p8_rt

    if per_expert:
        return p8_rt.GLM53_PER_EXPERT_SERVING_OPTIONS
    return p8_rt.GLM53_SERVING_OPTIONS


def p8_settings(*, per_expert: bool = False) -> dict[str, dict]:
    """The P8 settings preparation records for uniform K4 or four-rate per-expert serving."""
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    backend = in_tree_p8_backend()
    opts = _p8_serving_options(per_expert=per_expert)
    return {"backend": {"package": backend.package, "identity": backend.identity, "upstream": backend.upstream},
            "options": asdict(opts)}


def p8_runtime(release: TrellisMxRelease, entry: TrellisMxSidecar, metadata: dict[str, str],
               payload: dict[str, "torch.Tensor"], *, layer: int, rank: int, world_size: int,
               local_intermediate_size: int, device):
    """b12x's in-tree P8 runtime for one layer and rank (uniform K4 or 4-rate per-expert CSF)."""
    import torch
    from b12x.moe._shared.p8.p8_coupled_scales import SCALE_NAMES
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource

    cpu_names = (*SCALE_NAMES, "coupled_sign_draw_u8", "expert_rate_u8", "expert_slot_u16")
    tensors = {**payload, **{name: payload[name].cpu() for name in cpu_names if name in payload}}
    is_per_expert = release.per_expert
    opts = _p8_serving_options(per_expert=is_per_expert)
    return P8NativeTPMoE(
        P8TensorSource(tensors, metadata), device=torch.device(device), tp_rank=rank, world_size=world_size,
        layer=layer, topk=TOP_K, hidden=HIDDEN_SIZE, intermediate=local_intermediate_size,
        swiglu_limit=SWIGLU_LIMIT, expected_design_sha256=entry.source_design_sha256,
        expected_transform_sha256=None if is_per_expert else release.transform_sha256,
        options=opts)


def attach_p8(prepared, runtime):
    """``prepared`` attached to ``runtime`` under b12x's in-tree backend declaration."""
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend

    expected = _p8_serving_options(per_expert=bool(getattr(runtime, "per_expert_rates", False)))
    if runtime.options != expected:
        raise ValueError("the P8 runtime resolved a configuration other than b12x's GLM-5.3 Flash"
                         f" serving one: {runtime.options!r}")
    return attach_trellismx_p8_runtime(prepared, runtime, backend=in_tree_p8_backend())


def _adopted_record_tensors(runtime) -> set[str]:
    """Return record tensor names that attach_trellismx_p8_runtime replaces with runtime storage."""
    adopted = {"w13_sfb", "w2_sfb"}
    csf_inline = bool(getattr(runtime, "csf_inline_scales", False))
    compact_scales = bool(getattr(runtime, "compact_scale_storage", False))
    per_expert = bool(getattr(runtime, "per_expert_rates", False))
    external_pool = bool(getattr(runtime, "external_stream_pool", False))
    if csf_inline or compact_scales:
        adopted.update(("w13_scale", "w2_scale", "intermediate_rotations"))
    if per_expert and not external_pool:
        adopted.update(("w13", "w2"))
        if not compact_scales:
            adopted.update(("w13_scale", "w2_scale"))
    return adopted


def _persist_prepared_experts(prepared, runtime, *, device, storage_map: dict[int, "torch.Tensor"] | None = None):
    """Copy non-adopted PreparedExperts tensors into persistent CoreStorage before P8 attachment.

    Tensors that attach_trellismx_p8_runtime replaces with runtime storage are skipped so they
    are not duplicated in persistent storage. Bundle tensors that aliased a runtime storage in
    place are rebound as zero-copy views onto that runtime tensor's persisted storage; every
    remaining tensor on the record, its boundary container, and prepared._impl is copied before
    attachment records tensor identities.
    """
    import dataclasses
    import torch
    from b12x.moe.fused_moe.trellismx_p8 import _record, _with_record

    from hyperflare_recipes.components.tiered_moe.packer import (
        _tensor_storage_key,
        _view_persisted_storage,
    )
    from ignition.preparation.persistent import active_core_storage, persistent_copy
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    if active_core_storage() is None:
        return prepared
    device_type = torch.device(device).type
    moved: dict[tuple, torch.Tensor] = {}
    persisted_storages = {} if storage_map is None else dict(storage_map)

    def _move(tensor):
        key = _tensor_storage_key(tensor)
        copied = moved.get(key)
        if copied is None:
            old_storage = tensor.untyped_storage()
            base = persisted_storages.get(old_storage.data_ptr())
            if base is not None:
                copied = _view_persisted_storage(base, tensor)
            if copied is None:
                copied = persistent_copy(tensor)
                if (
                    tensor.storage_offset() == 0
                    and tensor.is_contiguous()
                    and tensor.nbytes == old_storage.nbytes()
                ):
                    persisted_storages[old_storage.data_ptr()] = copied
            record_numeric_tensor(copied)
            moved[key] = copied
        return copied

    adopted = _adopted_record_tensors(runtime)
    record = _record(prepared)
    rec_updates = {}
    for field in dataclasses.fields(record):
        if field.name in adopted:
            continue
        value = getattr(record, field.name)
        if field.name == "boundary" and value is not None and dataclasses.is_dataclass(value):
            boundary_updates = {}
            for bfield in dataclasses.fields(value):
                bval = getattr(value, bfield.name)
                if isinstance(bval, torch.Tensor) and bval.device.type == device_type:
                    boundary_updates[bfield.name] = _move(bval)
            if boundary_updates:
                rec_updates["boundary"] = dataclasses.replace(value, **boundary_updates)
        elif isinstance(value, torch.Tensor) and value.device.type == device_type:
            rec_updates[field.name] = _move(value)
    if rec_updates:
        prepared = _with_record(prepared, dataclasses.replace(record, **rec_updates))

    impl = prepared._impl
    impl_updates = {}
    for field in dataclasses.fields(impl):
        if field.name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale", "representation"):
            continue
        value = getattr(impl, field.name)
        if isinstance(value, torch.Tensor) and value.device.type == device_type:
            impl_updates[field.name] = _move(value)
    if impl_updates:
        prepared = dataclasses.replace(prepared, _impl=dataclasses.replace(impl, **impl_updates))
    return prepared


def attach_p8_runtime(prepared, release: TrellisMxRelease, entry: TrellisMxSidecar, metadata: dict[str, str],
                      payload: dict[str, "torch.Tensor"], *, layer: int, rank: int, world_size: int,
                      local_intermediate_size: int, device):
    """Return ``prepared`` attached to b12x's in-tree P8 runtime for this layer and rank.

    Ownership: b12x returns a new prepared bundle that owns the runtime, and every
    plan, binding and captured graph made from that bundle runs it. The GLM weights
    hold the bundle for the prepared model's whole life, so the runtime, its kernels
    and its persistent tensors outlive every graph that replays them and are released
    with the model after native work drains. A call takes its whole arena from the
    caller: the plan declares the bytes and preparation sizes them in the shared
    scratch arena, so a captured graph holds no P8 scratch of its own.
    """
    import torch

    from hyperflare_recipes.components.tiered_moe.packer import persist_p8_runtime_fields

    device = torch.device(device)
    runtime = p8_runtime(release, entry, metadata, payload, layer=layer, rank=rank, world_size=world_size,
                         local_intermediate_size=local_intermediate_size, device=device)
    storage_map = persist_p8_runtime_fields(runtime, include_streams=True, return_storage_map=True)
    prepared = _persist_prepared_experts(prepared, runtime, device=device, storage_map=storage_map)
    return attach_p8(prepared, runtime)


def agree_on_release(release: TrellisMxRelease | None, group) -> None:
    """Fail on every rank unless all tensor-parallel ranks detected the same release bytes.

    Ranks detect the release independently, so each compares its manifest and transform
    digests with the others' before any of them loads. A checkpoint that is not a release
    takes part as an all-zero identity. Two small all-reduces over the preparation group.
    """
    if group is None:
        return
    import torch
    import torch.distributed as dist

    identity = (bytes(64) if release is None
                else bytes.fromhex(release.manifest_sha256) + bytes.fromhex(release.transform_sha256))
    low = torch.tensor(list(identity), dtype=torch.int64)
    high = low.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
    if not torch.equal(low, high):
        raise ValueError("tensor-parallel ranks detected different TrellisMX release manifests or encoder"
                         " transforms; the release changed while preparation started, or ranks read different"
                         " copies")


def p8_attachments(weights) -> dict[str, list]:
    """This rank's attached P8 runtimes as b12x holds them: the attachment identities (backend
    pin, contract and resolved settings) and every setting each runtime resolved, its serving
    launch geometry included. Each capacity's raced launch configuration belongs to its plan.

    Raises unless every TrellisMX expert layer, the MTP layer's included, carries a live
    runtime: a layer without one would run b12x's own TrellisMX arms instead of the P8 kernels.
    """
    from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment

    from .weights import MoEWeights

    mlps = [layer.mlp for layer in weights.layers] + ([] if weights.mtp is None else [weights.mtp.mlp])
    entries = [trellismx_p8_attachment(mlp.experts) for mlp in mlps
               if isinstance(mlp, MoEWeights) and mlp.trellismx_release is not None]
    if not entries or any(entry is None or not entry.live for entry in entries):
        raise RuntimeError("a TrellisMX expert layer was prepared without a live P8 runtime attached")
    options = {json.dumps(entry.options.as_dict(), sort_keys=True) for entry in entries}
    return {"identities": sorted({entry.identity for entry in entries}),
            "options": [json.loads(value) for value in sorted(options)]}


__all__ = [
    "BITS", "CHECKPOINT_ID", "FIRST_ROUTED_LAYER", "GLOBAL_INTERMEDIATE", "HIDDEN_SIZE", "LAST_MAIN_ROUTED_LAYER",
    "MANIFEST_NAME", "MANIFEST_SCHEMA", "MTP_LAYER", "NUM_EXPERTS", "ROUTED_LAYERS", "SIDECAR_SCHEMA",
    "SWIGLU_LIMIT", "TOP_K", "TRELLISMX_OVERLAY", "TRELLISMX_PER_EXPERT_OVERLAY", "TrellisMxRelease",
    "TrellisMxSidecar", "WORLD_SIZE", "agree_on_release", "attach_p8",
    "attach_p8_runtime", "expected_tensor_shapes", "is_trellismx_overlay",
    "load_trellis_experts", "p8_attachments", "p8_runtime", "p8_settings", "prepare_trellismx_experts",
    "sidecar_header", "validate_sidecar_metadata", "validate_sidecar_tensors",
]
