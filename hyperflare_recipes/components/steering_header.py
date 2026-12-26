# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Read steering sidecar geometry during offline planning without importing PyTorch."""

from collections.abc import Iterable, Mapping
from io import BytesIO, SEEK_END
import json
import math
from pathlib import Path
import re
from typing import BinaryIO


_V3_FORMATS = ("3", "flare-runtime-steering-v3")
STEERING_KEY = re.compile(r"layers\.([0-9]+)\.(basis|strength|read_basis)\Z")
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1,
                **{f"{kind}{bits}": bits // 8 for kind in "IU" for bits in (8, 16, 32, 64)}}


def is_schema_v3_sidecar(metadata: Mapping[str, str] | None, keys: Iterable[str]) -> bool:
    """A PyTorch framework tag alone does not identify a steering schema."""
    metadata = metadata or {}
    version, fmt = metadata.get("schema_version"), metadata.get("format")
    if version is None and fmt in (None, "pt"):
        return any(".lora_" in key for key in keys)
    return version in (None, "3") and fmt in (None, "pt", *_V3_FORMATS)


def validate_v3_metadata(metadata: Mapping[str, str], keys: Iterable[str]) -> None:
    """Validate adapter metadata independently of the v1 and v2 steering formats."""
    if not is_schema_v3_sidecar(metadata, keys):
        raise ValueError("Attention-LoRA requires schema v3; schema_version and format must agree")
    if (metadata.get("schema_version") != "3" and metadata.get("format") != "flare-runtime-steering-v3"
            and any(STEERING_KEY.fullmatch(key) for key in keys)):
        raise ValueError("mixed steering and LoRA tensors require an explicit schema v3 header")
    if metadata.get("read_site", "post_o_proj") not in ("pre_o_proj", "post_o_proj"):
        raise ValueError("steering read_site must be pre_o_proj or post_o_proj")
    flags = {metadata[name].lower() for name in ("alpha_folded", "scale_folded_into_b") if name in metadata}
    if len(flags) > 1 or not flags <= {"true", "false"}:
        raise ValueError("alpha_folded and scale_folded_into_b must be true or false and agree")


def read_sidecar_bytes(path: str | Path | bytes, *, legacy_only: bool = False) -> bytes:
    if isinstance(path, bytes):
        raw = path
    else:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"steering sidecar is not a file: {resolved}")
        raw = resolved.read_bytes()
    if legacy_only:
        # Rank-specific v1 loaders ignore custom format tags, but cannot consume adapters.
        metadata, tensors = read_sidecar_header(raw)
        if is_schema_v3_sidecar(metadata, tensors):
            raise ValueError("schema v3 Attention-LoRA cannot be loaded as v1 steering")
    return raw


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate safetensors header field")
    return fields


def read_sidecar_header(source: bytes | BinaryIO) -> tuple[dict[str, str], dict]:
    """Validate a complete safetensors image using only its header and file size."""
    stream = BytesIO(source) if isinstance(source, bytes) else source
    size = stream.seek(0, SEEK_END)
    stream.seek(0)
    prefix = stream.read(8)
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < length <= min(size - 8, 100_000_000):
        raise ValueError("invalid safetensors header length")
    raw = stream.read(length)
    if len(raw) != length or not raw.startswith(b"{"):
        raise ValueError("invalid safetensors header")
    try:
        tensors = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid safetensors header JSON") from exc
    metadata = tensors.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid safetensors metadata")
    ranges = []
    for name, entry in tensors.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid tensor entry for {name}")
        shape, dtype, offsets = entry.get("shape"), entry.get("dtype"), entry.get("data_offsets")
        if (not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape)
                or not isinstance(dtype, str) or dtype not in _DTYPE_BYTES
                or not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * _DTYPE_BYTES[dtype]):
            raise ValueError(f"invalid safetensors geometry for {name}")
        ranges.append(offsets)
    cursor = 0
    ranges.sort()
    for start, end in ranges:
        if start != cursor:
            raise ValueError("safetensors byte ranges overlap or contain gaps")
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError("safetensors payload length does not match header")
    if (metadata.get("schema_version") == "3" or metadata.get("format") in _V3_FORMATS
            or any(".lora_" in key for key in tensors)):
        validate_v3_metadata(metadata, tensors)
    return metadata, tensors
