# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash unified TP=1 / TP=2 Hybrid TrellisMX P8 sidecar resolution and loading."""

from __future__ import annotations

import dataclasses
import errno
import gc
import hashlib
import json
import math
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
from safetensors import safe_open

from hyperflare_recipes.components.tiered_moe_offload import (
    TRELLIS_RATE_CODE,
    layer_transient_scope,
    normalize_trellis_rate_set,
    pack_trellismx_lcm_atoms,
    persist_p8_runtime_fields,
    trellismx_lcm_atom_bytes,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "DS41_NUM_LAYERS",
    "TRELLISMX_PREDICTOR_MODEL_TAG",
    "TrellisMxSource",
    "decode_row_base_csf_plane",
    "ds41_inline_csf_options",
    "has_trellismx_p8_attachment",
    "load_ds41_trellis_experts",
    "load_trellismx_layer_payload",
    "merge_tp2_layer_to_tp1",
    "pack_trellismx_lcm_atoms",
    "release_integrated_page_cache",
    "release_trellismx_layer_page_cache",
    "reshard_tp2_layer",
    "resolve_trellismx_source",
    "trellismx_lcm_atom_bytes",
    "trellismx_predictor_model_tag",
]

DS41_NUM_LAYERS = 40
TRELLISMX_PREDICTOR_MODEL_TAG = "deepseek41-trellismx-2.35bpw"
_SUPPORTED_WORLD_SIZES = (1, 2, 3, 4, 6)
_ACCEPTED_CSF_ENCODINGS = frozenset({
    "ue8m0-row-base-offset1-u32-exceptions.v1",
    "ue8m0-row-base-offset1-u24-exceptions.v1",
})
_REPLICATED_TENSORS = (
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "coupled_sign_draw_u8",
    "expert_rate_u8",
    "expert_slot_u16",
)
# Boundary tensors that b12x prepare_trellismx_experts requires on the target CUDA device.
_PREPARED_BOUNDARY_DEVICE_KEYS = frozenset({
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "intermediate_scales_fp16",
    "coupled_sign_draw_u8",
})
_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}
_SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    **{k: dt.itemsize * 8 for k, dt in _SAFETENSORS_DTYPES.items()},
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "C64": 64,
}
_DIRECT_SPAN_GAP_BYTES = 1 << 20
_DIRECT_CHUNK_BYTES = 16 << 20
_MAX_SAFETENSORS_HEADER_BYTES = 100 << 20


@dataclass(frozen=True)
class TrellisMxSource:
    """Validated snapshot-local TrellisMX sidecar source for TP=1/2/3/4/6 serving."""

    root_dir: Path
    source_tp_size: int
    target_world_size: int | None
    total_sidecar_bytes: int
    manifest_sha256: str
    num_layers: int = DS41_NUM_LAYERS

    @property
    def needs_tp2_to_tp1_merge(self) -> bool:
        return self.target_world_size == 1 and self.source_tp_size == 2

    @property
    def needs_tp2_reshard(self) -> bool:
        return (
            self.source_tp_size == 2
            and self.target_world_size is not None
            and self.target_world_size != 2
        )

    @property
    def predictor_model_tag(self) -> str:
        return TRELLISMX_PREDICTOR_MODEL_TAG


def trellismx_predictor_model_tag(source: TrellisMxSource | None) -> str:
    """Return the offload predictor model tag for a standard or TrellisMX DeepSeek V4.1 checkpoint."""
    return source.predictor_model_tag if source is not None else "deepseek41"


def has_trellismx_p8_attachment(experts: object) -> bool:
    """Return whether ``experts`` carries a TrellisMX P8 runtime attachment without requiring optional P8 modules."""
    try:
        from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
    except ImportError:
        return False
    return trellismx_p8_attachment(experts) is not None


def _compute_manifest_sha256(sidecar_dir: Path, files: list[Path]) -> str:
    for cand in (sidecar_dir.parent / "manifest.json", sidecar_dir / "manifest.json"):
        if cand.is_file():
            return hashlib.sha256(cand.read_bytes()).hexdigest()

    def _hash_one(path: Path) -> str:
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    if len(files) <= 1:
        file_digests = [_hash_one(path) for path in files]
    else:
        workers = min(len(files), max(2, min(16, os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            file_digests = list(pool.map(_hash_one, files))

    digest = hashlib.sha256()
    for path, content_sha in zip(files, file_digests):
        digest.update(f"{path.name}:{content_sha}\n".encode())
    return digest.hexdigest()


def resolve_trellismx_source(
    snapshot: str | Path | None = None,
    *,
    world_size: int | None = None,
    num_layers: int = DS41_NUM_LAYERS,
) -> TrellisMxSource | None:
    """Resolve and validate snapshot-local TrellisMX sidecars for ``world_size`` in ``(None, 1, 2, 3, 4, 6)``.

    Returns ``None`` for standard MXFP4 checkpoints and for unsupported world sizes (e.g. TP=5/8).

    Prefers native ``trellismx_tp{W}/`` when present and seamlessly falls back to canonical
    ``trellismx_tp2/`` resharded losslessly on the fly in memory for ``W in (1, 3, 4, 6)``.
    """
    if snapshot is None:
        return None
    if world_size is not None and world_size not in _SUPPORTED_WORLD_SIZES:
        return None

    base = Path(snapshot).expanduser().resolve()
    if world_size is None:
        candidates: tuple[tuple[str, int], ...] = (("trellismx_tp2", 2), ("trellismx_tp1", 1))
    elif world_size == 2:
        candidates = (("trellismx_tp2", 2),)
    else:
        candidates = ((f"trellismx_tp{world_size}", world_size), ("trellismx_tp2", 2))

    for name, expected_src_tp in candidates:
        cand = base / name
        if not cand.is_dir():
            continue
        expected_files: list[Path] = []
        missing: list[str] = []
        for layer in range(num_layers):
            for rank in range(expected_src_tp):
                path = cand / f"layer-{layer:03d}-rank-{rank}.safetensors"
                if not path.is_file():
                    missing.append(path.name)
                else:
                    expected_files.append(path)
        if missing:
            sample = ", ".join(missing[:4])
            raise ValueError(
                f"TrellisMX sidecar directory {cand} is incomplete: missing {len(missing)} "
                f"expected file(s) (e.g. {sample})"
            )
        with safe_open(str(expected_files[0]), framework="pt", device="cpu") as fh:
            meta0 = dict(fh.metadata() or {})
        meta_tp = meta0.get("tp_size", meta0.get("world_size"))
        if meta_tp != str(expected_src_tp):
            raise ValueError(
                f"TrellisMX sidecar {expected_files[0]} declares tp_size={meta_tp!r}, "
                f"expected {expected_src_tp!r} for {name}"
            )
        total_bytes = sum(path.stat().st_size for path in expected_files)
        manifest_sha256 = _compute_manifest_sha256(cand, expected_files)
        return TrellisMxSource(
            root_dir=cand,
            source_tp_size=expected_src_tp,
            target_world_size=world_size,
            total_sidecar_bytes=total_bytes,
            manifest_sha256=manifest_sha256,
            num_layers=num_layers,
        )
    return None


def decode_row_base_csf_plane(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Losslessly expand a row-base 1-bit + exception CSF plane into uint8 UE8M0 scales."""
    rows = math.prod(shape[:-1])
    cols = shape[-1]
    packed_cols = (cols + 7) // 8
    rb = row_base.detach().cpu().contiguous()
    bp = bitplane.detach().cpu().contiguous()
    exc = exceptions.detach().cpu().contiguous()
    idx = exc_index.detach().cpu().contiguous()
    if rb.dtype != torch.uint8 or tuple(rb.shape) != (rows,):
        raise ValueError(f"row_base expected uint8 {(rows,)}, got {rb.dtype} {tuple(rb.shape)}")
    if bp.dtype != torch.uint8 or tuple(bp.shape) != (rows, packed_cols):
        raise ValueError(f"bitplane expected uint8 {(rows, packed_cols)}, got {bp.dtype} {tuple(bp.shape)}")
    shifts = torch.arange(8, dtype=torch.uint8)
    unpacked = ((bp[..., None] >> shifts) & 1).reshape(rows, -1)[:, :cols]
    summed = rb[:, None].to(torch.int16) + unpacked.to(torch.int16)
    if summed.numel() and int(summed.max().item()) > 255:
        raise ValueError("row-base CSF decoded scale overflows uint8 (> 255)")
    out = summed.to(torch.uint8).contiguous()
    if exc.numel():
        flat_idx = idx.to(torch.int64)
        if int(flat_idx.min().item()) < 0 or int(flat_idx.max().item()) >= rows * cols:
            raise ValueError("row-base CSF exception index out of bounds")
        out.reshape(-1)[flat_idx] = exc
    return out.reshape(shape).contiguous()


def encode_row_base_csf_plane(
    plane: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Losslessly compress a uint8 UE8M0 scale plane into row-base 1-bit + u32 exception CSF tensors."""
    if plane.dtype != torch.uint8:
        raise TypeError(f"UE8M0 scale plane must be uint8, got {plane.dtype}")
    flat = plane.detach().cpu().contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    base = torch.empty((rows,), dtype=torch.uint8)
    # Chunk histogram computation to keep peak host memory bounded for large [E, 2*I, H/32] planes.
    chunk_rows = 65536
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub = flat[r0:r1]
        hist = torch.zeros((r1 - r0, 256), dtype=torch.int32)
        hist.scatter_add_(1, sub.to(torch.int64), torch.ones_like(sub, dtype=torch.int32))
        pair_counts = hist[:, :-1] + hist[:, 1:]
        base[r0:r1] = pair_counts.argmax(dim=1).to(torch.uint8)

    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = (bits.reshape(rows, -1, 8) << shifts).sum(dim=-1, dtype=torch.int16).to(torch.uint8).contiguous()

    exc_flat_idx = torch.nonzero((~in_range).reshape(-1), as_tuple=False).squeeze(-1).to(torch.int64)
    if exc_flat_idx.numel() and int(exc_flat_idx.max().item()) >= (1 << 32):
        raise ValueError("row-base CSF plane exceeds uint32 exception addressing limit")
    exceptions = flat.reshape(-1)[exc_flat_idx].to(torch.uint8).contiguous()
    exc_index = exc_flat_idx.to(torch.uint32).contiguous()
    return base.contiguous(), bitplane, exceptions, exc_index


def _expand_rank_scales(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, str],
    *,
    experts: int,
    hidden: int,
    local: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    w13_shape = (experts, 2 * local, hidden // 32)
    w2_shape = (experts, hidden, local // 32)
    if "w13_scale_ue8m0" in tensors and "w2_scale_ue8m0" in tensors:
        w13 = tensors["w13_scale_ue8m0"].detach().cpu().contiguous()
        w2 = tensors["w2_scale_ue8m0"].detach().cpu().contiguous()
    elif "w13_scale_csf_base" in tensors and "w2_scale_csf_base" in tensors:
        enc = meta.get("csf_encoding")
        if enc not in _ACCEPTED_CSF_ENCODINGS:
            raise ValueError(f"unsupported TrellisMX CSF scale encoding: {enc!r}")
        w13 = decode_row_base_csf_plane(
            tensors["w13_scale_csf_base"],
            tensors["w13_scale_csf_bitplane"],
            tensors["w13_scale_csf_exceptions"],
            tensors["w13_scale_csf_exc_index"],
            shape=w13_shape,
        )
        w2 = decode_row_base_csf_plane(
            tensors["w2_scale_csf_base"],
            tensors["w2_scale_csf_bitplane"],
            tensors["w2_scale_csf_exceptions"],
            tensors["w2_scale_csf_exc_index"],
            shape=w2_shape,
        )
    else:
        raise ValueError("TrellisMX TP=2 sidecar is missing UE8M0 or row-base CSF scale tensors")
    if w13.dtype != torch.uint8 or tuple(w13.shape) != w13_shape:
        raise ValueError(f"w13 scale mismatch: expected uint8 {w13_shape}, got {w13.dtype} {tuple(w13.shape)}")
    if w2.dtype != torch.uint8 or tuple(w2.shape) != w2_shape:
        raise ValueError(f"w2 scale mismatch: expected uint8 {w2_shape}, got {w2.dtype} {tuple(w2.shape)}")
    return w13, w2


def _slice_tp2_pair_along_dim(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    dim: int,
    start: int,
    end: int,
    split: int,
) -> torch.Tensor:
    """Extract contiguous range ``[start, end)`` across concatenated TP=2 halves ``(a, b)`` along ``dim``."""
    parts: list[torch.Tensor] = []
    if start < split:
        lo0 = start
        hi0 = min(end, split)
        if hi0 > lo0:
            parts.append(a.narrow(dim, lo0, hi0 - lo0))
    if end > split:
        lo1 = max(start, split) - split
        hi1 = end - split
        if hi1 > lo1:
            parts.append(b.narrow(dim, lo1, hi1 - lo1))
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=dim).contiguous()


def _normalize_intermediate_scales(tensors: Mapping[str, torch.Tensor], source_desc: str) -> torch.Tensor:
    """Return flat [E, 3*I] intermediate scales, normalizing [E, 3, I] views."""
    scales = tensors.get("intermediate_scales_fp16")
    if scales is None:
        raise ValueError(f"TrellisMX sidecar {source_desc} is missing 'intermediate_scales_fp16'")
    # Both b12x consumers expect one flat row of gate, up and down scales per expert.
    if scales.ndim == 3 and scales.shape[1] == 3:
        scales = scales.flatten(1)
    if scales.ndim != 2 or not scales.numel() or scales.shape[1] % 3:
        raise ValueError(
            f"TrellisMX sidecar {source_desc} has unexpected intermediate_scales_fp16 shape {tuple(scales.shape)}"
        )
    return scales


def reshard_tp2_layer(
    tensors_0: Mapping[str, torch.Tensor],
    meta_0: Mapping[str, str],
    tensors_1: Mapping[str, torch.Tensor],
    meta_1: Mapping[str, str],
    *,
    target_world_size: int,
    target_rank: int,
    layer: int,
    load_streams: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Losslessly reshard a canonical TP=2 ``(rank 0, rank 1)`` TrellisMX layer to any target ``(W, r)``.

    Supports every divisor ``W`` of ``global_intermediate = 2 * local2`` whose shard width
    ``local_target = global_intermediate // W`` is divisible by 32 (covering ``W in (1, 2, 3, 4, 6)``
    for DeepSeek-V4.1's ``I = 2304``). Emits ``scale_storage="ue8m0"`` matching ``b12x`` ``tp2_merge``.
    """
    if target_world_size <= 0 or not (0 <= target_rank < target_world_size):
        raise ValueError(
            f"invalid target TP geometry: target_world_size={target_world_size}, target_rank={target_rank}"
        )
    for label, meta, expected_rank in (("rank 0", meta_0, "0"), ("rank 1", meta_1, "1")):
        tp_val = meta.get("tp_size", meta.get("world_size"))
        if tp_val != "2":
            raise ValueError(f"TP=2 reshard requires tp_size='2' on {label}, got {tp_val!r}")
        if meta.get("rank") != expected_rank:
            raise ValueError(f"TP=2 reshard expected rank {expected_rank!r} on {label}, got {meta.get('rank')!r}")
        if meta.get("layer") != str(layer):
            raise ValueError(f"TP=2 reshard expected layer {layer!r} on {label}, got {meta.get('layer')!r}")

    experts = int(meta_0["num_experts"])
    hidden = int(meta_0["hidden_size"])
    local2 = int(meta_0["local_intermediate_size"])
    if (
        int(meta_1["num_experts"]) != experts
        or int(meta_1["hidden_size"]) != hidden
        or int(meta_1["local_intermediate_size"]) != local2
    ):
        raise ValueError(f"TP=2 reshard geometry mismatch across ranks at layer {layer}")

    global_inter = 2 * local2
    if global_inter % target_world_size != 0:
        raise ValueError(
            f"global_intermediate={global_inter} is not divisible by target_world_size={target_world_size}"
        )
    local_target = global_inter // target_world_size
    if local_target % 32 != 0:
        raise ValueError(
            f"target local_intermediate={local_target} must be divisible by 32 for UE8M0 & trellis tiles"
        )
    col_start = target_rank * local_target
    col_end = col_start + local_target

    out: dict[str, torch.Tensor] = {}
    for name in _REPLICATED_TENSORS:
        in0, in1 = name in tensors_0, name in tensors_1
        if in0 != in1:
            raise ValueError(f"TP=2 pair disagrees on presence of {name!r} at layer {layer}")
        if not in0:
            continue
        ta = tensors_0[name].detach().cpu().contiguous()
        tb = tensors_1[name].detach().cpu().contiguous()
        if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            raise ValueError(f"replicated tensor {name!r} differs across TP=2 ranks at layer {layer}")
        out[name] = ta

    inter0 = _normalize_intermediate_scales(tensors_0, f"layer {layer} TP=2 rank 0").detach().cpu().contiguous()
    inter1 = _normalize_intermediate_scales(tensors_1, f"layer {layer} TP=2 rank 1").detach().cpu().contiguous()
    if tuple(inter0.shape) != (experts, 3 * local2) or tuple(inter1.shape) != (experts, 3 * local2):
        raise ValueError(f"unexpected intermediate_scales_fp16 shape at layer {layer}: {inter0.shape} vs {inter1.shape}")
    out["intermediate_scales_fp16"] = (
        _slice_tp2_pair_along_dim(
            inter0.reshape(experts, 3, local2),
            inter1.reshape(experts, 3, local2),
            dim=2,
            start=col_start,
            end=col_end,
            split=local2,
        )
        .reshape(experts, 3 * local_target)
        .contiguous()
    )

    w13_s0, w2_s0 = _expand_rank_scales(tensors_0, meta_0, experts=experts, hidden=hidden, local=local2)
    w13_s1, w2_s1 = _expand_rank_scales(tensors_1, meta_1, experts=experts, hidden=hidden, local=local2)
    w13_scale_ue8m0 = (
        _slice_tp2_pair_along_dim(
            w13_s0.reshape(experts, 2, local2, hidden // 32),
            w13_s1.reshape(experts, 2, local2, hidden // 32),
            dim=2,
            start=col_start,
            end=col_end,
            split=local2,
        )
        .reshape(experts, 2 * local_target, hidden // 32)
        .contiguous()
    )
    w2_scale_ue8m0 = _slice_tp2_pair_along_dim(
        w2_s0,
        w2_s1,
        dim=2,
        start=col_start // 32,
        end=col_end // 32,
        split=local2 // 32,
    )
    source_is_csf = (
        "w13_scale_csf_base" in tensors_0
        and "w2_scale_csf_base" in tensors_0
        and meta_0.get("csf_encoding") in _ACCEPTED_CSF_ENCODINGS
    )
    if source_is_csf:
        for prefix, plane in (("w13", w13_scale_ue8m0), ("w2", w2_scale_ue8m0)):
            rb, bp, exc, exc_idx = encode_row_base_csf_plane(plane)
            out[f"{prefix}_scale_csf_base"] = rb
            out[f"{prefix}_scale_csf_bitplane"] = bp
            out[f"{prefix}_scale_csf_exceptions"] = exc
            out[f"{prefix}_scale_csf_exc_index"] = exc_idx
    else:
        out["w13_scale_ue8m0"] = w13_scale_ue8m0
        out["w2_scale_ue8m0"] = w2_scale_ue8m0

    rates_u8 = out["expert_rate_u8"]
    rate_set = normalize_trellis_rate_set(meta_0.get("rate_set", "k2,p25,k3,k4"))
    if load_streams:
        tile_start = col_start // 16
        tile_end = col_end // 16
        tile_split = local2 // 16
        for rate in rate_set:
            code = TRELLIS_RATE_CODE[rate]
            count = int((rates_u8 == code).sum().item())
            if count == 0:
                continue
            k13 = f"w13_trellis_{rate}"
            k2 = f"w2_trellis_{rate}"
            a13 = tensors_0[k13].detach().cpu().contiguous()
            b13 = tensors_1[k13].detach().cpu().contiguous()
            a2 = tensors_0[k2].detach().cpu().contiguous()
            b2 = tensors_1[k2].detach().cpu().contiguous()
            out[k13] = _slice_tp2_pair_along_dim(a13, b13, dim=3, start=tile_start, end=tile_end, split=tile_split)
            out[k2] = _slice_tp2_pair_along_dim(a2, b2, dim=1, start=tile_start, end=tile_end, split=tile_split)

    out_meta = {
        k: str(v)
        for k, v in meta_0.items()
        if not k.startswith("sha256_") and (source_is_csf or k != "csf_encoding")
    }
    out_meta["tp_size"] = str(target_world_size)
    out_meta["world_size"] = str(target_world_size)
    out_meta["rank"] = str(target_rank)
    out_meta["local_intermediate_size"] = str(local_target)
    # b12x also reads these width aliases and slices the coupled signs in global channels.
    for key in ("intermediate_per_rank", "intermediate_size"):
        if key in out_meta:
            out_meta[key] = str(local_target)
    out_meta["slice_begin"] = str(col_start)
    out_meta["slice_end"] = str(col_end)
    if "local_atom_begin" in out_meta:
        out_meta["local_atom_begin"] = str(col_start // 32)
    out_meta["scale_storage"] = "csf" if source_is_csf else "ue8m0"
    if "weight_payload_bits" in meta_0:
        bits_rank2 = int(meta_0["weight_payload_bits"])
        total_bits = bits_rank2 * 2
        if total_bits % target_world_size == 0:
            out_meta["weight_payload_bits"] = str(total_bits // target_world_size)
    return out, out_meta


def merge_tp2_layer_to_tp1(
    tensors_0: Mapping[str, torch.Tensor],
    meta_0: Mapping[str, str],
    tensors_1: Mapping[str, torch.Tensor],
    meta_1: Mapping[str, str],
    *,
    layer: int,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Losslessly merge a TP=2 (rank 0, rank 1) TrellisMX sidecar pair into one TP=1 layer payload."""
    return reshard_tp2_layer(
        tensors_0,
        meta_0,
        tensors_1,
        meta_1,
        target_world_size=1,
        target_rank=0,
        layer=layer,
    )


def _is_weight_bank_key(key: str) -> bool:
    return key in ("w13_trellis", "w2_trellis") or key.startswith(("w13_trellis_", "w2_trellis_"))


def _pread_all(fd: int, buf: memoryview, file_offset: int, expected: int) -> None:
    """Read ``expected`` bytes from ``fd`` at ``file_offset`` into ``buf``, retrying EINTR."""
    done = 0
    while done < expected:
        with buf[done:] as chunk:
            try:
                n = os.preadv(fd, [chunk], file_offset + done)
            except InterruptedError:
                continue
        if n <= 0:
            raise OSError(f"short read at offset {file_offset + done}: got {done}/{expected} bytes")
        done += n


def _load_safetensors_via_safe_open_anon(
    path: Path,
    *,
    load_streams: bool = True,
    validate_metadata: Callable[[dict[str, str]], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Fallback reader returning anonymous CPU tensor copies (never file-backed mmap views)."""
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        metadata = dict(fh.metadata() or {})
        if validate_metadata is not None:
            validate_metadata(metadata)
        tensors = {
            k: fh.get_tensor(k).clone()
            for k in fh.keys()
            if load_streams or not _is_weight_bank_key(k)
        }
    return tensors, metadata


def _load_safetensors_direct_cpu(
    path: Path,
    *,
    load_streams: bool = True,
    validate_metadata: Callable[[dict[str, str]], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read selected safetensors tensors into private anonymous CPU memory via O_DIRECT preadv.

    Uses ``O_DIRECT`` into page-aligned ``MAP_PRIVATE | MAP_ANONYMOUS`` buffers so multi-GiB
    sidecar payloads bypass the Linux page cache (avoiding unified-memory page-cache pressure
    and slow file-backed mmap H2D transfers). Falls back cleanly to buffered ``preadv`` into
    anonymous CPU memory on filesystems that reject ``O_DIRECT`` (such as ``tmpfs``), and to
    cloned ``safe_open`` reads on platforms without ``os.preadv`` / ``MAP_ANONYMOUS``.

    Non-stream tensors are copied into independent allocations so long-lived runtime references
    (such as ``P8NativeTPMoE.scale_component``) never pin a multi-GiB stream buffer.
    """
    if (
        os.name != "posix"
        or not hasattr(os, "preadv")
        or not hasattr(mmap, "MAP_ANONYMOUS")
        or not hasattr(mmap, "MAP_PRIVATE")
    ):
        return _load_safetensors_via_safe_open_anon(
            path, load_streams=load_streams, validate_metadata=validate_metadata,
        )

    align = max(4096, os.sysconf("SC_PAGE_SIZE"))
    o_direct = getattr(os, "O_DIRECT", 0)
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_direct_fallback_errnos = (errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM, errno.EACCES)
    used_direct = False
    fd = -1
    if o_direct:
        try:
            fd = os.open(str(path), os.O_RDONLY | o_direct | o_cloexec)
            used_direct = True
        except OSError as exc:
            if exc.errno not in o_direct_fallback_errnos:
                raise
    if fd < 0:
        fd = os.open(str(path), os.O_RDONLY | o_cloexec)

    try:
        st_size = os.fstat(fd).st_size
        if st_size < 8:
            raise ValueError(f"safetensors file {path} is truncated ({st_size} bytes)")

        mm_hdr = mmap.mmap(-1, align, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            mv_hdr = memoryview(mm_hdr)
            try:
                try:
                    _pread_all(fd, mv_hdr, 0, min(st_size, align))
                except OSError as exc:
                    if used_direct and exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                        os.close(fd)
                        fd = -1
                        fd = os.open(str(path), os.O_RDONLY | o_cloexec)
                        used_direct = False
                        _pread_all(fd, mv_hdr, 0, min(st_size, align))
                    else:
                        raise
                hdr_len = int.from_bytes(mv_hdr[:8], "little")
                hdr_end = 8 + hdr_len
                if hdr_len == 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or hdr_end > st_size:
                    raise ValueError(f"invalid safetensors header length {hdr_len} in {path}")
                if hdr_end <= align:
                    raw_hdr = bytes(mv_hdr[8:hdr_end])
                else:
                    aligned_hdr = ((hdr_end + align - 1) // align) * align
                    mm_hdr2 = mmap.mmap(-1, aligned_hdr, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
                    try:
                        mv_hdr2 = memoryview(mm_hdr2)
                        try:
                            _pread_all(fd, mv_hdr2, 0, min(st_size, aligned_hdr))
                            raw_hdr = bytes(mv_hdr2[8:hdr_end])
                        finally:
                            mv_hdr2.release()
                    finally:
                        mm_hdr2.close()
            finally:
                mv_hdr.release()
        finally:
            mm_hdr.close()

        def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
            out: dict[str, object] = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"duplicate safetensors header key {k!r} in {path}")
                out[k] = v
            return out

        header = json.loads(raw_hdr, object_pairs_hook=_unique_object)
        if not isinstance(header, dict):
            raise ValueError(f"safetensors header in {path} must be a JSON object")
        raw_meta = header.pop("__metadata__", None)
        if raw_meta is not None:
            if not isinstance(raw_meta, Mapping) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in raw_meta.items()
            ):
                raise ValueError(
                    f"safetensors __metadata__ in {path} must map strings to strings"
                )
            metadata = dict(raw_meta)
        else:
            metadata = {}

        data_bytes = st_size - hdr_end
        all_spans: list[tuple[int, int, str]] = []
        selected: list[tuple[str, torch.dtype, tuple[int, ...], int, int]] = []
        tensors: dict[str, torch.Tensor] = {}
        for name, info in header.items():
            if not isinstance(info, Mapping):
                raise ValueError(f"invalid safetensors tensor entry {name!r} in {path}")
            dtype_key = info.get("dtype")
            bits = _SAFETENSORS_DTYPE_BITS.get(dtype_key) if isinstance(dtype_key, str) else None
            if bits is None:
                raise ValueError(f"unsupported safetensors dtype {dtype_key!r} for {name!r} in {path}")
            shape_raw = info.get("shape")
            offsets_raw = info.get("data_offsets")
            if (
                not isinstance(shape_raw, list)
                or any(type(d) is not int or d < 0 or d >= (1 << 64) for d in shape_raw)
                or not isinstance(offsets_raw, list)
                or len(offsets_raw) != 2
                or any(type(o) is not int or o < 0 or o >= (1 << 64) for o in offsets_raw)
            ):
                raise ValueError(f"invalid safetensors metadata for {name!r} in {path}")
            shape = tuple(shape_raw)
            s0, s1 = offsets_raw[0], offsets_raw[1]
            # Match safetensors 0.8.0 checked usize arithmetic: multiply dimensions
            # left-to-right first, then multiply the resulting element count by dtype bits.
            nelements = 1
            for d in shape:
                nelements *= d
                if nelements >= (1 << 64):
                    raise ValueError(
                        f"safetensors shape overflow for {name!r} in {path}"
                    )
            total_bits = nelements * bits
            if total_bits >= (1 << 64):
                raise ValueError(
                    f"safetensors shape overflow for {name!r} in {path}"
                )
            if total_bits % 8 != 0:
                raise ValueError(f"invalid safetensors bit size for {name!r} in {path}")
            nbytes = total_bits // 8
            if s0 < 0 or s1 < s0 or s1 > data_bytes or (s1 - s0) != nbytes:
                raise ValueError(f"invalid safetensors data_offsets for {name!r} in {path}")
            all_spans.append((s0, s1, name))
            if not load_streams and _is_weight_bank_key(name):
                continue
            dt = _SAFETENSORS_DTYPES.get(dtype_key)
            if dt is None:
                raise ValueError(f"unsupported safetensors dtype {dtype_key!r} for {name!r} in {path}")
            if nbytes == 0:
                tensors[name] = torch.empty(shape, dtype=dt)
            else:
                selected.append((name, dt, shape, hdr_end + s0, hdr_end + s1))

        all_spans.sort(key=lambda item: (item[0], item[1]))
        cursor = 0
        for s0, s1, name in all_spans:
            if s0 != cursor:
                raise ValueError(
                    f"invalid safetensors data_offsets layout for {name!r} in {path}: "
                    f"expected offset {cursor}, got [{s0}, {s1}]"
                )
            cursor = s1
        if cursor != data_bytes:
            raise ValueError(
                f"incomplete safetensors payload in {path}: "
                f"tensors cover {cursor} of {data_bytes} bytes"
            )
        if validate_metadata is not None:
            validate_metadata(metadata)

        if not selected:
            return tensors, metadata

        # Coalesce nearby tensor ranges while skipping large unselected stream gaps when load_streams=False.
        selected.sort(key=lambda item: item[3])
        spans: list[list[object]] = []
        for item in selected:
            f0, f1 = item[3], item[4]
            if not spans or f0 - spans[-1][1] > _DIRECT_SPAN_GAP_BYTES:
                spans.append([f0, f1, [item]])
            else:
                spans[-1][1] = max(spans[-1][1], f1)
                spans[-1][2].append(item)

        for span_start, span_end, items in spans:
            a_start = (span_start // align) * align if used_direct else span_start
            raw_len = span_end - a_start
            a_len = ((raw_len + align - 1) // align) * align if used_direct else raw_len
            expected_read = min(st_size - a_start, a_len) if used_direct else raw_len
            mm = mmap.mmap(-1, max(align, a_len), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            mm_kept = False
            try:
                with memoryview(mm) as mv:
                    if expected_read <= _DIRECT_CHUNK_BYTES:
                        with mv[:a_len] as span_mv:
                            _pread_all(fd, span_mv, a_start, expected_read)
                    else:
                        chunks: list[tuple[int, int, int]] = []
                        for off in range(0, expected_read, _DIRECT_CHUNK_BYTES):
                            c_exp = min(_DIRECT_CHUNK_BYTES, expected_read - off)
                            c_buf = ((c_exp + align - 1) // align) * align if used_direct else c_exp
                            chunks.append((off, c_buf, c_exp))

                        def _read_chunk(item: tuple[int, int, int]) -> None:
                            off, c_buf, c_exp = item
                            with mv[off:off + c_buf] as chunk_mv:
                                _pread_all(fd, chunk_mv, a_start + off, c_exp)

                        workers = min(len(chunks), max(2, min(8, os.cpu_count() or 4)))
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            list(pool.map(_read_chunk, chunks))

                base_u8 = torch.frombuffer(mm, dtype=torch.uint8, count=raw_len, offset=0)
                raw_slice: torch.Tensor | None = None
                try:
                    for name, dt, shape, f0, f1 in items:
                        rel0 = f0 - a_start
                        rel1 = f1 - a_start
                        raw_slice = base_u8[rel0:rel1]
                        if _is_weight_bank_key(name) and (rel0 % dt.itemsize) == 0:
                            tensors[name] = raw_slice.view(dt).reshape(shape)
                            mm_kept = True
                        else:
                            # Clone non-stream (or misaligned) tensors into independent allocations
                            # so long-lived consumers never pin a multi-GiB anonymous stream buffer.
                            tensors[name] = raw_slice.clone().view(dt).reshape(shape)
                        raw_slice = None
                finally:
                    raw_slice = None
                    del base_u8
            except BaseException:
                for name, *_ in items:
                    tensors.pop(name, None)
                mm_kept = False
                raise
            finally:
                if not mm_kept:
                    mm.close()

        return tensors, metadata
    finally:
        if fd >= 0:
            os.close(fd)


def _tensor_sha256_zero_copy(tensor: torch.Tensor) -> str:
    """Return the SHA-256 hex digest of contiguous tensor bytes without allocating a bytes copy."""
    host = tensor.detach().cpu().contiguous()
    if host.numel() == 0:
        return hashlib.sha256().hexdigest()
    raw = host.reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _verify_trellismx_tensor_sha256(
    tensors: Mapping[str, object],
    metadata: Mapping[str, object],
) -> None:
    """Verify every tensor sha256_<name> digest on host memory in parallel."""
    ordered_names = sorted(tensors)
    to_hash: list[tuple[str, torch.Tensor, str]] = []
    for name in ordered_names:
        key = f"sha256_{name}"
        expected = metadata.get(key)
        if expected is None:
            raise ValueError(f"verify_sha256 was requested but metadata has no {key!r}")
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor):
            continue
        to_hash.append((name, tensor, str(expected)))

    if len(to_hash) <= 1:
        digests = [_tensor_sha256_zero_copy(t) for _, t, _ in to_hash]
    else:
        workers = min(len(to_hash), max(2, min(8, os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(lambda item: _tensor_sha256_zero_copy(item[1]), to_hash))

    for (name, _tensor, expected), digest in zip(to_hash, digests):
        if digest != expected:
            raise ValueError(
                f"TrellisMX {name} sha256 {digest} does not match the "
                f"metadata value {expected}"
            )


def _should_release_page_cache(device: torch.device | int | None = None) -> bool:
    """Return True when loading onto an integrated GPU whose page cache counts against free memory."""
    if device is not None:
        target = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if target.type != "cuda":
            return False
        return bool(torch.cuda.get_device_properties(target).is_integrated)
    if not torch.cuda.is_initialized():
        return False
    return bool(torch.cuda.get_device_properties(torch.cuda.current_device()).is_integrated)


def release_integrated_page_cache(
    paths: Sequence[Path],
    *,
    device: torch.device | int | None = None,
) -> None:
    """Drop clean file-backed pages from unified-memory page cache on integrated CUDA GPUs."""
    if not paths or not _should_release_page_cache(device):
        return
    from ignition.preparation.host_memory import release_page_cache

    # Unified memory counts cached checkpoint and sidecar pages against the GPU; drop them after reading.
    release_page_cache(paths)


def _trellismx_layer_sidecar_paths(
    source: TrellisMxSource,
    *,
    layer: int,
    rank: int,
) -> tuple[Path, ...]:
    """Return the on-disk sidecar file path(s) read for one layer and rank."""
    if source.needs_tp2_reshard:
        return (
            source.root_dir / f"layer-{layer:03d}-rank-0.safetensors",
            source.root_dir / f"layer-{layer:03d}-rank-1.safetensors",
        )
    return (source.root_dir / f"layer-{layer:03d}-rank-{rank}.safetensors",)


def release_trellismx_layer_page_cache(
    source: TrellisMxSource,
    *,
    layer: int,
    rank: int,
    device: torch.device | int | None = None,
    collect_gc: bool = False,
) -> None:
    """Drop clean sidecar pages cached by buffered fallback reads or manifest hashing after payload ingestion."""
    if not _should_release_page_cache(device):
        return
    if collect_gc:
        # Reclaim cyclic references holding anonymous CPU buffers or fallback reads before POSIX_FADV_DONTNEED.
        gc.collect()
    from ignition.preparation.host_memory import release_page_cache

    release_page_cache(_trellismx_layer_sidecar_paths(source, layer=layer, rank=rank))


def load_trellismx_layer_payload(
    source: TrellisMxSource,
    layer: int,
    load_streams: bool = True,
    *,
    rank: int,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read one layer's CPU TrellisMX sidecar payload, resharding TP=2 ranks losslessly when needed.

    When ``load_streams=False``, skips reading and resharding ``w13_trellis_*`` / ``w2_trellis_*``
    stream banks so extent reuse on layers ``1..L-1`` reads only rates, scales, and metadata.
    """
    if source.needs_tp2_reshard:
        assert source.target_world_size is not None
        target_world = source.target_world_size
        if source.needs_tp2_to_tp1_merge and rank != 0:
            raise ValueError(f"TP=2->TP=1 on-the-fly merge only supports rank 0, got {rank}")
        if not (0 <= rank < target_world):
            raise ValueError(f"TP=2->TP={target_world} reshard rank out of range: {rank}")
        p0 = source.root_dir / f"layer-{layer:03d}-rank-0.safetensors"
        p1 = source.root_dir / f"layer-{layer:03d}-rank-1.safetensors"
        t0, meta0 = _load_safetensors_direct_cpu(p0, load_streams=load_streams)
        t1, meta1 = _load_safetensors_direct_cpu(p1, load_streams=load_streams)
        return reshard_tp2_layer(
            t0,
            meta0,
            t1,
            meta1,
            target_world_size=target_world,
            target_rank=rank,
            layer=layer,
            load_streams=load_streams,
        )

    sidecar_path = source.root_dir / f"layer-{layer:03d}-rank-{rank}.safetensors"
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Missing DS41 TrellisMX sidecar: {sidecar_path}")

    def _validate_native_metadata(meta: dict[str, str]) -> None:
        tp_val = meta.get("tp_size", meta.get("world_size"))
        if tp_val != str(source.source_tp_size):
            raise ValueError(
                f"TrellisMX sidecar {sidecar_path} declares tp_size={tp_val!r}, "
                f"expected {source.source_tp_size!r}"
            )
        if meta.get("rank") != str(rank):
            raise ValueError(
                f"TrellisMX sidecar {sidecar_path} declares rank={meta.get('rank')!r}, "
                f"expected {str(rank)!r}"
            )
        if meta.get("layer") != str(layer):
            raise ValueError(
                f"TrellisMX sidecar {sidecar_path} declares layer={meta.get('layer')!r}, "
                f"expected {str(layer)!r}"
            )

    cpu_tensors, metadata = _load_safetensors_direct_cpu(
        sidecar_path,
        load_streams=load_streams,
        validate_metadata=_validate_native_metadata,
    )
    scales = _normalize_intermediate_scales(cpu_tensors, str(sidecar_path))
    cpu_tensors["intermediate_scales_fp16"] = scales
    if "slice_begin" not in metadata and "local_atom_begin" not in metadata:
        local = scales.shape[1] // 3
        metadata["slice_begin"] = str(rank * local)
        metadata["slice_end"] = str((rank + 1) * local)
    return cpu_tensors, metadata


def ds41_inline_csf_options(*, local_intermediate: int | None = None):
    from b12x.moe._shared.p8.options import GLM53_PER_EXPERT_SERVING_OPTIONS

    aligned128 = True if local_intermediate is None else (int(local_intermediate) % 128 == 0)
    return dataclasses.replace(
        GLM53_PER_EXPERT_SERVING_OPTIONS,
        csf_inline_scales=aligned128,
        small_m_scheduler=aligned128,
    )


def _persist_tiny_prepared_fields(prepared):
    """Move any remaining tiny non-P8 tensors (rotations, boundary vectors, scales, alphas) into persistent arena."""
    from b12x.moe.fused_moe.trellismx_p8 import _record, _with_record

    rec = _record(prepared)
    rec_updates = {}
    for attr in ("gate_suh", "up_suh", "down_svh", "w13_global_scale", "w2_global_scale"):
        t = getattr(rec, attr, None)
        if isinstance(t, torch.Tensor) and t.is_cuda:
            pt = persistent_copy(t)
            record_numeric_tensor(pt)
            rec_updates[attr] = pt
    boundary = getattr(rec, "boundary", None)
    if boundary is not None and dataclasses.is_dataclass(boundary):
        b_updates = {}
        for f in dataclasses.fields(boundary):
            val = getattr(boundary, f.name)
            if isinstance(val, torch.Tensor) and val.is_cuda:
                pt = persistent_copy(val)
                record_numeric_tensor(pt)
                b_updates[f.name] = pt
        if b_updates:
            rec_updates["boundary"] = dataclasses.replace(boundary, **b_updates)
    if rec_updates:
        prepared = _with_record(prepared, dataclasses.replace(rec, **rec_updates))

    impl = prepared._impl
    impl_updates = {}
    for f in dataclasses.fields(impl):
        if f.name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale", "representation"):
            continue
        val = getattr(impl, f.name)
        if isinstance(val, torch.Tensor) and val.is_cuda:
            pt = persistent_copy(val)
            record_numeric_tensor(pt)
            impl_updates[f.name] = pt
    if impl_updates:
        prepared = dataclasses.replace(prepared, _impl=dataclasses.replace(impl, **impl_updates))
    return prepared


def load_ds41_trellis_experts(
    source: TrellisMxSource,
    *,
    layer: int,
    rank: int,
    world_size: int,
    hidden_size: int,
    global_intermediate_size: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float,
    device: torch.device,
):
    """Load one DS41 layer's Hybrid TrellisMX inline-CSF P8 experts into CoreStorage."""
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.moe.fused_moe.trellismx_p8_runtime import (
        P8NativeTPMoE,
        P8TensorSource,
        in_tree_p8_backend,
    )

    if world_size not in _SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"DS41 TrellisMX sidecars require world_size in {_SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    local_inter = global_intermediate_size // world_size
    cpu_tensors, metadata = load_trellismx_layer_payload(source, layer=layer, rank=rank)
    has_all_sha256 = bool(cpu_tensors) and all(f"sha256_{k}" in metadata for k in cpu_tensors)
    if (not source.needs_tp2_reshard) and has_all_sha256:
        # Verify per-tensor digests on host buffers before GPU staging so prepare_trellismx_experts
        # does not read multi-GiB weight banks back from GPU VMM to CPU or allocate bytes copies.
        _verify_trellismx_tensor_sha256(cpu_tensors, metadata)

    # Construct P8NativeTPMoE in an isolated per-layer transient pool, persist all fields
    # (including w13_stream/w2_stream) into CoreStorage, then release the transient pool.
    p8_options = ds41_inline_csf_options(local_intermediate=local_inter)
    with layer_transient_scope():
        runtime = P8NativeTPMoE(
            P8TensorSource(cpu_tensors, metadata),
            layer=layer,
            tp_rank=rank,
            world_size=world_size,
            device=device,
            topk=top_k,
            hidden=hidden_size,
            intermediate=local_inter,
            swiglu_limit=float(swiglu_limit),
            options=p8_options,
        )
        persist_p8_runtime_fields(runtime, include_streams=True)
        runtime.sidecar_manifest_sha256 = source.manifest_sha256

    # Build temporary PreparedExperts in a second isolated transient pool, moving only the
    # small boundary vectors to device while keeping stream banks and scales on CPU so
    # prepare_trellismx_experts avoids redundant stream H2D and GPU->CPU readbacks.
    with layer_transient_scope():
        prep_payload = {
            k: (v.to(device=device) if k in _PREPARED_BOUNDARY_DEVICE_KEYS else v)
            for k, v in cpu_tensors.items()
        }
        del cpu_tensors
        prepared = prepare_trellismx_experts(
            prep_payload,
            metadata,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=local_inter,
            top_k=top_k,
            device=device,
            global_intermediate_size=global_intermediate_size,
            verify_sha256=False,
        )
        del prep_payload
        prepared = _persist_tiny_prepared_fields(prepared)
        attached = attach_trellismx_p8_runtime(prepared, runtime, backend=in_tree_p8_backend())
        del prepared
        gc.collect()
    release_trellismx_layer_page_cache(source, layer=layer, rank=rank, device=device)

    return attached
