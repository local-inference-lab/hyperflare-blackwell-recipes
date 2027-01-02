# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared, fail-closed standalone Hugging Face BVT (PAIR8K) MoE checkpoint loader.

Auto-detects checkpoints declaring ``quantization_config.quant_method == "bvt"``
with a companion ``bvt_manifest.json`` and loads per-rank Pure-CuTeDSL BVT v3.3
PAIR8K routed MoE layers directly into ``CoreStorage`` without unpacking or
environment-variable toggles.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gc
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ignition.preparation.checkpoint_source import BLOCK_BYTES, source_for, tensor_dtype
from ignition.preparation.host_memory import release_page_cache
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "BvtCheckpointSource",
    "BvtLayerShardEntry",
    "detect_bvt_checkpoint",
    "estimate_bvt_rank_bytes",
    "get_bvt33_external_runtime_classes",
    "load_bvt_atom_payload",
    "load_bvt_pair8k_layer",
    "scan_bvt_rate_classes",
]

_SUPPORTED_CODEC_CONTRACTS = frozenset({"bvt_pair_e4m3_v1"})
_SUPPORTED_PAIR8K_FORMATS = frozenset({"bvt_v33_pair8k", "bvt_v4_n32k64"})
_SUPPORTED_PAIR8K_CODEBOOKS = frozenset({"e4m3_pair8k", "hyb_e4m3"})
_REQUIRED_SHARD_TENSORS = (
    "w1_codes",
    "w1_expert_offsets",
    "w1_expert_rates",
    "w1_row_scales",
    "w2_codes",
    "w2_expert_offsets",
    "w2_expert_rates",
    "w2_row_scales",
)
_PERSISTENT_SHARD_DTYPES: dict[str, torch.dtype] = {
    "w1_codes": torch.uint8,
    "w1_expert_offsets": torch.int64,
    "w1_expert_rates": torch.uint8,
    "w1_row_scales": torch.float16,
    "w2_codes": torch.uint8,
    "w2_expert_offsets": torch.int64,
    "w2_expert_rates": torch.uint8,
    "w2_row_scales": torch.float16,
}
_CASTABLE_SCALE_BANKS = frozenset({"w1_row_scales", "w2_row_scales"})


_TOP_LEVEL_META_KEYS = (
    "activation",
    "clamp_scale",
    "apply_h128_in",
    "apply_h128_mid",
    "w2_output_h512_fused",
    "lut",
    "sign_xor_mode",
    "tile_layout",
    "rate_ids",
    "rate_k_step",
    "rate_s_bits",
    "num_experts",
    "hidden_in",
    "intermediate",
)


@dataclass(frozen=True)
class BvtLayerShardEntry:
    """Validated manifest entry for one ``(layer, rank)`` BVT shard."""

    layer: int
    rank: int
    file: str
    key_mapping: dict[str, str]
    meta: dict[str, Any]


@dataclass(frozen=True)
class BvtCheckpointSource:
    """Validated standalone Hugging Face BVT checkpoint descriptor."""

    root_dir: Path
    codec_contract: str
    format: str
    codebook: str
    tp_degree: int
    layers: tuple[int, ...]
    ranks: tuple[int, ...]
    manifest_sha256: str
    lut_sha256: str
    shards: dict[tuple[int, int], BvtLayerShardEntry]
    manifest_defaults: dict[str, Any] = dataclasses.field(default_factory=dict)

    def resolve_shard_meta(self, entry: BvtLayerShardEntry) -> dict[str, Any]:
        """Merge top-level manifest/config defaults with per-shard overrides."""
        merged = dict(self.manifest_defaults)
        top_lut = merged.get("lut")
        shard_meta = entry.meta
        merged.update(shard_meta)
        shard_lut = shard_meta.get("lut")
        if isinstance(top_lut, dict) and isinstance(shard_lut, dict):
            merged["lut"] = {**top_lut, **shard_lut}
        elif isinstance(top_lut, dict) and "lut" not in shard_meta:
            merged["lut"] = dict(top_lut)
        return merged

    def require_tp_degree(self, world_size: int) -> None:
        """Fail closed when serving ``world_size`` does not match pre-sharded ``tp_degree``."""
        if int(world_size) != int(self.tp_degree):
            raise ValueError(
                f"BVT checkpoint {self.root_dir} is pre-sharded for tp_degree={self.tp_degree}, "
                f"but serving requested --gpus count={int(world_size)} "
                "(online TP re-sharding is not enabled for standalone BVT checkpoints)"
            )

    def require_supported_world_size(
        self,
        world_size: int,
        *,
        allow_multi_atom: bool = False,
    ) -> int:
        """Validate ``world_size`` and return ``atoms_per_expert`` (1 resident, or tp_degree//world_size offload)."""
        ws = int(world_size)
        if not allow_multi_atom:
            self.require_tp_degree(ws)
            return 1
        if ws <= 0 or (int(self.tp_degree) % ws) != 0:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} is pre-sharded for tp_degree={self.tp_degree}, "
                f"which cannot be grouped into world_size={ws} multi-atom offload shards "
                f"(world_size must divide tp_degree={self.tp_degree})"
            )
        return int(self.tp_degree) // ws

    def require_shard(self, layer: int, rank: int, *, verify_file: bool = True) -> BvtLayerShardEntry:
        """Return validated shard entry or raise ``FileNotFoundError`` (zero silent fallback)."""
        key = (int(layer), int(rank))
        entry = self.shards.get(key)
        if entry is None:
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} declares quant_method=bvt but is missing "
                f"routed MoE shard for layer={key[0]}, rank={key[1]} in bvt_manifest.json"
            )
        if verify_file:
            shard_path = self.root_dir / entry.file
            remote = source_for(self.root_dir)
            if remote is not None:
                rel = remote.name(shard_path)
                if rel not in remote.files or rel not in remote.headers:
                    raise FileNotFoundError(
                        f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                        f"for layer={key[0]}, rank={key[1]}"
                    )
            elif not shard_path.is_file():
                raise FileNotFoundError(
                    f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                    f"for layer={key[0]}, rank={key[1]}"
                )
        return entry


def _checkpoint_file(root: Path, declared: object, *, label: str) -> Path:
    """Join a file name declared by the checkpoint to ``root``, rejecting names that leave it.

    The check is on the declared name. Resolving symlinks would reject a normal
    Hugging Face cache, whose snapshot files link to ``../../blobs``.
    """
    name = Path(str(declared))
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(
            f"BVT {label} path {str(declared)!r} must stay inside the checkpoint directory {root}"
        )
    return root / name


def _parse_positive_tp_degree(val: object, *, source_label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Invalid tp_degree={val!r} in {source_label}")
    return int(val)


def _is_pair8k_manifest(codec_contract: str, fmt: str, codebook: str) -> bool:
    if codec_contract:
        return codec_contract in _SUPPORTED_CODEC_CONTRACTS
    return fmt in _SUPPORTED_PAIR8K_FORMATS or codebook in _SUPPORTED_PAIR8K_CODEBOOKS


def detect_bvt_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_layers: Iterable[int] | None = None,
    expected_ranks: Iterable[int] | None = None,
    world_size: int | None = None,
    verify_files: bool = True,
    allow_multi_atom: bool = False,
) -> BvtCheckpointSource | None:
    """Auto-detect and fail-closed validate a standalone HF BVT checkpoint.

    Returns ``None`` only when ``config.json`` does NOT declare ``quant_method == "bvt"``.
    Once ``quant_method == "bvt"`` is declared, any missing manifest, missing shard file
    (when ``verify_files=True``), unsupported format, or ``tp_degree`` mismatch raises
    immediately.
    """
    root = Path(checkpoint_dir)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return None
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = raw_cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "bvt":
        return None

    manifest_name = str(qcfg.get("bvt_manifest") or "bvt_manifest.json")
    manifest_path = _checkpoint_file(root, manifest_name, label="manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {root} declares quantization_config.quant_method=bvt "
            f"but is missing {manifest_path}"
        )

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    m_contract = str(manifest.get("codec_contract") or "").strip()
    q_contract = str(qcfg.get("codec_contract") or "").strip()
    fmt = str(manifest.get("format") or qcfg.get("format") or "")
    codebook = str(manifest.get("codebook") or qcfg.get("codebook") or "")
    for declared_contract in (m_contract, q_contract):
        if declared_contract and declared_contract not in _SUPPORTED_CODEC_CONTRACTS:
            raise ValueError(
                f"Unsupported BVT checkpoint codec_contract={declared_contract!r}, format={fmt!r}, "
                f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
                f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
            )
    if m_contract and q_contract and m_contract != q_contract:
        raise ValueError(
            f"Conflicting codec_contract: {manifest_path} declares {m_contract!r}, "
            f"but {cfg_path} declares {q_contract!r}"
        )
    codec_contract = m_contract or q_contract
    if not _is_pair8k_manifest(codec_contract, fmt, codebook):
        raise ValueError(
            f"Unsupported BVT checkpoint codec_contract={codec_contract!r}, format={fmt!r}, "
            f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
            f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
        )
    resolved_contract = codec_contract or "bvt_pair_e4m3_v1"

    raw_m_tp = manifest.get("tp_degree")
    raw_q_tp = qcfg.get("tp_degree")
    m_tp = (
        _parse_positive_tp_degree(raw_m_tp, source_label=str(manifest_path))
        if raw_m_tp is not None
        else None
    )
    q_tp = (
        _parse_positive_tp_degree(raw_q_tp, source_label=str(cfg_path))
        if raw_q_tp is not None
        else None
    )
    if m_tp is not None and q_tp is not None and m_tp != q_tp:
        raise ValueError(
            f"Conflicting tp_degree: {manifest_path} declares {m_tp}, "
            f"but {cfg_path} declares {q_tp}"
        )
    tp_degree = m_tp if m_tp is not None else q_tp
    if tp_degree is None:
        raise ValueError(f"Missing tp_degree in {manifest_path}")

    raw_shards = manifest.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise FileNotFoundError(f"No shard entries found in {manifest_path}")

    shards: dict[tuple[int, int], BvtLayerShardEntry] = {}
    layers_set: set[int] = set()
    ranks_set: set[int] = set()
    for item in raw_shards:
        li = int(item["layer"])
        rk = int(item["rank"])
        key = (li, rk)
        if key in shards:
            raise ValueError(
                f"Duplicate shard entry for layer={li}, rank={rk} in {manifest_path}"
            )
        km = dict(item.get("key_mapping") or {})
        missing_keys = [k for k in _REQUIRED_SHARD_TENSORS if k not in km]
        if missing_keys:
            raise ValueError(
                f"Shard (layer={li}, rank={rk}) in {manifest_path} is missing required "
                f"key_mapping entries: {missing_keys}"
            )
        _checkpoint_file(root, item["file"], label=f"shard (layer={li}, rank={rk})")
        entry = BvtLayerShardEntry(
            layer=li,
            rank=rk,
            file=str(item["file"]),
            key_mapping=km,
            meta=dict(item.get("meta") or {}),
        )
        shards[key] = entry
        layers_set.add(li)
        ranks_set.add(rk)

    layers = tuple(sorted(layers_set))
    ranks = tuple(sorted(ranks_set))
    if ranks != tuple(range(tp_degree)):
        raise ValueError(
            f"Incomplete rank set {ranks} for tp_degree={tp_degree} in {manifest_path}"
        )

    manifest_lut = manifest.get("lut") if isinstance(manifest.get("lut"), dict) else {}
    qcfg_lut = qcfg.get("lut") if isinstance(qcfg.get("lut"), dict) else {}
    manifest_defaults: dict[str, Any] = {}
    for key in _TOP_LEVEL_META_KEYS:
        if key == "lut":
            merged_lut = {**qcfg_lut, **manifest_lut}
            if merged_lut:
                manifest_defaults["lut"] = merged_lut
        elif key in manifest and manifest[key] is not None:
            manifest_defaults[key] = manifest[key]
        elif key in qcfg and qcfg[key] is not None:
            manifest_defaults[key] = qcfg[key]
    lut_sha256 = str(
        manifest_lut.get("sha256")
        or qcfg_lut.get("sha256")
        or manifest.get("codebook_lut_sha256")
        or qcfg.get("codebook_lut_sha256")
        or manifest.get("pair8k_lut_sha256")
        or qcfg.get("pair8k_lut_sha256")
        or ""
    )
    source = BvtCheckpointSource(
        root_dir=root,
        codec_contract=resolved_contract,
        format=fmt,
        codebook=codebook,
        tp_degree=tp_degree,
        layers=layers,
        ranks=ranks,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        lut_sha256=lut_sha256,
        shards=shards,
        manifest_defaults=manifest_defaults,
    )
    if world_size is not None:
        source.require_supported_world_size(world_size, allow_multi_atom=allow_multi_atom)

    check_layers = (
        tuple(int(li) for li in expected_layers)
        if expected_layers is not None
        else layers
    )
    if expected_ranks is not None:
        check_ranks = tuple(int(rk) for rk in expected_ranks)
        invalid_ranks = [rk for rk in check_ranks if rk not in ranks_set]
        if invalid_ranks:
            raise ValueError(
                f"Requested expected_ranks={check_ranks} contains ranks {invalid_ranks} "
                f"outside manifest ranks {ranks} in {manifest_path}"
            )
        check_ranks_set = set(check_ranks)
    else:
        check_ranks_set = set(ranks)
    for li in check_layers:
        for rk in ranks:
            source.require_shard(li, rk, verify_file=(verify_files and rk in check_ranks_set))
    return source


def estimate_bvt_rank_bytes(
    source: BvtCheckpointSource, *, rank: int = 0, verify_files: bool = True
) -> int:
    """Return exact total resident byte size of all BVT routed expert tensors on one TP rank."""
    rk = int(rank)
    total = 0
    seen_files: set[str] = set()
    remote = source_for(source.root_dir)
    for li in source.layers:
        entry = source.require_shard(li, rk, verify_file=verify_files)
        meta = source.resolve_shard_meta(entry)
        ledger = meta.get("byte_ledger")
        if isinstance(ledger, dict) and ledger.get("total_resident_bytes"):
            if "lut_bytes" in ledger:
                lut_bytes = int(ledger["lut_bytes"])
            else:
                lut_cfg = meta.get("lut") if isinstance(meta.get("lut"), dict) else {}
                lut_entries = int(lut_cfg.get("lut_entries", 4096))
                num_luts = int(lut_cfg.get("num_luts", 1))
                lut_bytes = lut_entries * 2 * num_luts
            total += int(ledger["total_resident_bytes"]) + lut_bytes
        else:
            if entry.file in seen_files:
                continue
            seen_files.add(entry.file)
            shard_path = source.root_dir / entry.file
            if remote is not None:
                rel = remote.name(shard_path)
                if verify_files or rel in remote.files:
                    total += int(remote.files[rel]["bytes"])
            elif verify_files or shard_path.is_file():
                total += shard_path.stat().st_size
    return total


_BVT_WEIGHT_ONLY_KEYS = frozenset({
    "w1_codes",
    "w1_expert_offsets",
    "w2_codes",
    "w2_expert_offsets",
})


def scan_bvt_rate_classes(
    source: BvtCheckpointSource,
    *,
    verify_ranks: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Scan tiny per-expert rate tables across all layers to obtain the global sorted ``(r1, r2)`` classes."""
    pairs: set[tuple[int, int]] = set()
    ref_rank = int(source.ranks[0])
    other_ranks = tuple(int(r) for r in source.ranks[1:]) if verify_ranks else ()
    is_remote_shard = source_for(source.root_dir) is not None
    for layer in source.layers:
        ref_entry = source.require_shard(layer, ref_rank)
        ref_path = source.root_dir / ref_entry.file
        ref_loaded = {
            raw_k: t.to(torch.uint8).contiguous()
            for raw_k, _, t in _iter_shard_tensors(
                source.root_dir,
                ref_path,
                {
                    "w1_expert_rates": ref_entry.key_mapping["w1_expert_rates"],
                    "w2_expert_rates": ref_entry.key_mapping["w2_expert_rates"],
                },
            )
        }
        w1_r, w2_r = ref_loaded["w1_expert_rates"], ref_loaded["w2_expert_rates"]
        if not is_remote_shard:
            release_page_cache((ref_path,))
        for r1, r2 in zip(w1_r.tolist(), w2_r.tolist(), strict=True):
            pairs.add((int(r1), int(r2)))
        for rk in other_ranks:
            other_entry = source.require_shard(layer, rk)
            other_path = source.root_dir / other_entry.file
            other_loaded = {
                raw_k: t.to(torch.uint8).contiguous()
                for raw_k, _, t in _iter_shard_tensors(
                    source.root_dir,
                    other_path,
                    {
                        "w1_expert_rates": other_entry.key_mapping["w1_expert_rates"],
                        "w2_expert_rates": other_entry.key_mapping["w2_expert_rates"],
                    },
                )
            }
            ow1_r, ow2_r = other_loaded["w1_expert_rates"], other_loaded["w2_expert_rates"]
            if not is_remote_shard:
                release_page_cache((other_path,))
            if not (torch.equal(w1_r, ow1_r) and torch.equal(w2_r, ow2_r)):
                raise ValueError(
                    f"BVT checkpoint {source.root_dir} layer {layer} rank {rk} expert rates differ from rank {ref_rank}"
                )
    if not pairs:
        raise ValueError(f"BVT checkpoint {source.root_dir} contains no routed expert rate entries")
    return tuple(sorted(pairs))


def get_bvt33_external_runtime_classes() -> tuple[type[Any], type[Any], Any]:
    """Return ``(Bvt33Pair8kNativeTPMoE, Bvt33Pair8kMultiAtomTPMoE, prepare_bvt33_external_experts)``."""
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import (
        Bvt33Pair8kMultiAtomTPMoE,
        prepare_bvt33_external_experts,
    )

    return Bvt33Pair8kNativeTPMoE, Bvt33Pair8kMultiAtomTPMoE, prepare_bvt33_external_experts


def load_bvt_atom_payload(
    source: BvtCheckpointSource,
    layer: int,
    atom_rank: int,
    load_weights: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load one ``(layer, atom_rank)`` BVT shard on CPU for canonical ``LCM`` atom packing.

    When ``load_weights=False``, skips the multi-GB ``w1_codes``/``w2_codes`` and offset banks
    and reads only the resident scales, rates, and codebook LUT.
    """
    entry = source.require_shard(layer, atom_rank)
    shard_path = source.root_dir / entry.file
    is_remote_shard = source_for(source.root_dir) is not None
    selected = {
        raw_k: hf_k
        for raw_k, hf_k in entry.key_mapping.items()
        if load_weights or raw_k not in _BVT_WEIGHT_ONLY_KEYS
    }
    tensors: dict[str, torch.Tensor] = {
        raw_k: t for raw_k, _, t in _iter_shard_tensors(source.root_dir, shard_path, selected)
    }
    if not is_remote_shard:
        release_page_cache((shard_path,))
    meta = source.resolve_shard_meta(entry)
    meta["codec_contract"] = source.codec_contract
    meta["format"] = source.format
    meta["codebook"] = source.codebook
    meta["tp_degree"] = int(source.tp_degree)
    return tensors, meta


def _persist_bvt_prepared_fields(
    prepared,
    *,
    staged_persistent_ids: set[int],
    staged_persistent_storage_ptrs: set[int] | frozenset[int] = frozenset(),
) -> object:
    """Persist any remaining CUDA tensors on ``prepared`` by identity/storage without scale aliasing."""
    persisted: dict[int, torch.Tensor] = {}
    kept_originals: list[torch.Tensor] = []

    def _persist_tensor(t: torch.Tensor) -> torch.Tensor:
        tid = id(t)
        if tid in staged_persistent_ids:
            return t
        if (
            staged_persistent_storage_ptrs
            and t.numel() > 0
            and int(t.untyped_storage().data_ptr()) in staged_persistent_storage_ptrs
        ):
            return t
        cached = persisted.get(tid)
        if cached is not None:
            return cached
        kept_originals.append(t)
        pt = persistent_copy(t)
        record_numeric_tensor(pt)
        persisted[tid] = pt
        return pt

    impl = prepared._impl
    rep = getattr(impl, "representation", None)
    rep_updated = rep
    if rep is not None:
        val = getattr(rep, "value", None)
        if val is not None and dataclasses.is_dataclass(val):
            val_updates: dict[str, Any] = {}
            for f in dataclasses.fields(val):
                field_val = getattr(val, f.name)
                if isinstance(field_val, torch.Tensor) and field_val.is_cuda:
                    new_val = _persist_tensor(field_val)
                    if new_val is not field_val:
                        val_updates[f.name] = new_val
                elif f.name == "boundary" and dataclasses.is_dataclass(field_val):
                    b_updates = {}
                    for bf in dataclasses.fields(field_val):
                        b_val = getattr(field_val, bf.name)
                        if isinstance(b_val, torch.Tensor) and b_val.is_cuda:
                            new_b = _persist_tensor(b_val)
                            if new_b is not b_val:
                                b_updates[bf.name] = new_b
                    if b_updates:
                        val_updates[f.name] = dataclasses.replace(field_val, **b_updates)
            if val_updates:
                rep_updated = dataclasses.replace(
                    rep, value=dataclasses.replace(val, **val_updates)
                )

    impl_updates: dict[str, Any] = {}
    if dataclasses.is_dataclass(impl):
        for f in dataclasses.fields(impl):
            if f.name == "representation":
                continue
            field_val = getattr(impl, f.name)
            if isinstance(field_val, torch.Tensor) and field_val.is_cuda:
                new_val = _persist_tensor(field_val)
                if new_val is not field_val:
                    impl_updates[f.name] = new_val
    if rep_updated is not rep:
        impl_updates["representation"] = rep_updated
    if impl_updates:
        prepared = dataclasses.replace(
            prepared, _impl=dataclasses.replace(impl, **impl_updates)
        )
    return prepared


def _iter_shard_tensors(
    root_dir: Path,
    shard_path: Path,
    key_mapping: dict[str, str],
) -> Iterator[tuple[str, str, torch.Tensor]]:
    """Yield ``(raw_k, hf_k, cpu_tensor)`` from a local safetensors file or active remote source."""
    remote = source_for(root_dir)
    if remote is None:
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for raw_k, hf_k in key_mapping.items():
                yield raw_k, hf_k, fh.get_tensor(hf_k)
        return

    rel = remote.name(shard_path)
    hdr_bytes = remote.headers[rel]
    if len(hdr_bytes) < 8:
        raise ValueError(f"BVT remote shard {rel!r} has truncated safetensors header")
    hdr_len = int.from_bytes(hdr_bytes[:8], "little")
    data_base = 8 + hdr_len
    if data_base > len(hdr_bytes):
        raise ValueError(
            f"BVT remote shard {rel!r} safetensors header length {hdr_len} exceeds admitted header bytes"
        )
    header = json.loads(hdr_bytes[8:data_base].decode("utf-8"))
    file_bytes = int(remote.files[rel]["bytes"])
    workers = min(max(int(getattr(remote, "streams", 1) or 1), 1), 8)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for raw_k, hf_k in key_mapping.items():
            if hf_k not in header:
                raise KeyError(
                    f"BVT remote shard {rel!r} is missing tensor {hf_k!r} (mapped from {raw_k!r})"
                )
            info = header[hf_k]
            dtype = tensor_dtype(info["dtype"])
            shape = tuple(int(dim) for dim in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if start < 0 or end < start or data_base + end > file_bytes:
                raise ValueError(
                    f"BVT remote shard {rel!r} tensor {hf_k!r} offsets [{start}, {end}) "
                    f"exceed file extent ({file_bytes} bytes, data_base={data_base})"
                )
            nbytes = end - start
            expected = math.prod(shape) * dtype.itemsize
            if nbytes != expected:
                raise ValueError(
                    f"BVT remote shard {rel!r} tensor {hf_k!r} byte extent {nbytes} "
                    f"does not match shape {shape} and dtype {dtype} ({expected} bytes)"
                )
            if nbytes == 0:
                yield raw_k, hf_k, torch.empty(shape, dtype=dtype, device="cpu")
                continue

            buf = bytearray(nbytes)
            mv = memoryview(buf)
            try:
                if workers > 1 and nbytes > BLOCK_BYTES:
                    offsets = range(0, nbytes, BLOCK_BYTES)

                    def _fetch_chunk(pos: int, _start: int = start, _nbytes: int = nbytes) -> None:
                        take = min(BLOCK_BYTES, _nbytes - pos)
                        mv[pos : pos + take] = remote.read(rel, data_base + _start + pos, take)

                    futures = [pool.submit(_fetch_chunk, pos) for pos in offsets]
                    for fut in futures:
                        fut.result()
                else:
                    for pos in range(0, nbytes, BLOCK_BYTES):
                        take = min(BLOCK_BYTES, nbytes - pos)
                        mv[pos : pos + take] = remote.read(rel, data_base + start + pos, take)
            finally:
                mv.release()
            t_cpu = torch.frombuffer(buf, dtype=dtype).reshape(shape)
            yield raw_k, hf_k, t_cpu
            del t_cpu, buf


def load_bvt_pair8k_layer(
    source: BvtCheckpointSource,
    *,
    layer: int,
    tp_rank: int,
    world_size: int,
    device: torch.device,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    local_intermediate_size: int,
    global_intermediate_size: int,
    default_swiglu_limit: float = 0.0,
):
    """Load one PAIR8K MoE layer from a standalone HF BVT checkpoint into ``CoreStorage``."""
    source.require_tp_degree(world_size)
    entry = source.require_shard(layer, tp_rank)
    shard_path = source.root_dir / entry.file
    raw_meta = source.resolve_shard_meta(entry)
    declared_experts = raw_meta.get("num_experts")
    if declared_experts is not None and int(declared_experts) != int(num_experts):
        raise ValueError(
            f"BVT shard {shard_path} declares num_experts={declared_experts}, "
            f"expected {int(num_experts)} from model config"
        )
    declared_hidden = raw_meta.get("hidden_in")
    if declared_hidden is not None and int(declared_hidden) != int(hidden_size):
        raise ValueError(
            f"BVT shard {shard_path} declares hidden_in={declared_hidden}, "
            f"expected {int(hidden_size)} from model config"
        )

    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts
    from hyperflare_recipes.components.tiered_moe.packer import layer_transient_scope

    # Stage heavy BVT weight banks directly from host into CoreStorage persistent arenas
    # so Bvt33Pair8kNativeTPMoE reuses them zero-copy without bloating the outer transient pool.
    staged_tensors: dict[str, torch.Tensor] = {}
    staged_persistent_ids: set[int] = set()
    staged_persistent_refs: list[torch.Tensor] = []
    staged_persistent_storage_ptrs: set[int] = set()
    is_remote_shard = source_for(source.root_dir) is not None
    for raw_k, hf_k, t_cpu in _iter_shard_tensors(source.root_dir, shard_path, entry.key_mapping):
        target_dt = _PERSISTENT_SHARD_DTYPES.get(raw_k)
        if target_dt is not None:
            if t_cpu.dtype != target_dt:
                # Row scales may be exported in FP32 and narrowed to FP16 for runtime kernels;
                # all other bank dtypes must match the shard schema fail-closed.
                if raw_k in _CASTABLE_SCALE_BANKS and t_cpu.dtype == torch.float32:
                    t_cpu = t_cpu.to(dtype=target_dt)
                else:
                    raise ValueError(
                        f"BVT shard {shard_path} tensor {raw_k!r} ({hf_k!r}) has dtype "
                        f"{t_cpu.dtype}, expected {target_dt}"
                    )
            if not t_cpu.is_contiguous():
                t_cpu = t_cpu.contiguous()
            if torch.device(device).type == "cuda":
                pt = persistent_empty(t_cpu.shape, target_dt, device)
                pt.copy_(t_cpu)
                record_numeric_tensor(pt)
                staged_tensors[raw_k] = pt
                staged_persistent_ids.add(id(pt))
                staged_persistent_refs.append(pt)
                if pt.numel() > 0:
                    staged_persistent_storage_ptrs.add(int(pt.untyped_storage().data_ptr()))
                del t_cpu
            else:
                staged_tensors[raw_k] = t_cpu
        else:
            staged_tensors[raw_k] = t_cpu

    w2_h512_fused = bool(raw_meta.get("w2_output_h512_fused", False))
    activation = str(raw_meta.get("activation", "silu")).strip().lower()
    gated = bool(raw_meta.get("gated", activation != "clamped_relu2"))
    meta_str = {
        "codec_contract": source.codec_contract,
        "gated": "1" if gated else "0",
        "activation": activation,
        "num_experts": str(raw_meta.get("num_experts", num_experts)),
        "apply_h128_in": "1" if raw_meta.get("apply_h128_in", True) else "0",
        "apply_h128_mid": "1" if raw_meta.get("apply_h128_mid", True) else "0",
        "w2_output_h512_fused": "1" if w2_h512_fused else "0",
        "tp_size": str(int(world_size)),
        "rank": str(int(tp_rank)),
        "layer": str(int(layer)),
    }
    if isinstance(raw_meta.get("lut"), dict):
        meta_str["lut"] = json.dumps(raw_meta["lut"], sort_keys=True)
    if "sign_xor_mode" in raw_meta:
        meta_str["sign_xor_mode"] = str(raw_meta["sign_xor_mode"])
    if raw_meta.get("tile_layout"):
        meta_str["tile_layout"] = str(raw_meta["tile_layout"])
    for rate_key in ("rate_ids", "rate_k_step", "rate_s_bits"):
        if raw_meta.get(rate_key) is not None:
            val = raw_meta[rate_key]
            meta_str[rate_key] = val if isinstance(val, str) else json.dumps(val)
    raw_clamp = raw_meta.get("clamp_scale")
    clamp_val = float(default_swiglu_limit if raw_clamp is None else raw_clamp)

    with layer_transient_scope():
        runtime = Bvt33Pair8kNativeTPMoE(
            staged_tensors,
            meta_str,
            layer=int(layer),
            tp_rank=int(tp_rank),
            world_size=int(world_size),
            device=device,
            topk=int(top_k),
            hidden=int(hidden_size),
            intermediate=int(local_intermediate_size),
            gated=gated,
            activation=activation,
            swiglu_limit=clamp_val,
        )
        runtime.sidecar_manifest_sha256 = source.manifest_sha256

        # Persist any runtime tensor not already backed by a pre-staged CoreStorage allocation
        # (checked by live object identity and persistent storage pointer, deduplicating aliases).
        persisted_rt: dict[int, torch.Tensor] = {}
        kept_transient_refs: list[torch.Tensor] = []
        old_t: Any = None
        for attr in runtime.persistent_tensors:
            old_t = getattr(runtime, attr, None)
            if isinstance(old_t, torch.Tensor) and old_t.is_cuda:
                old_id = id(old_t)
                if old_id in staged_persistent_ids:
                    continue
                if (
                    staged_persistent_storage_ptrs
                    and old_t.numel() > 0
                    and int(old_t.untyped_storage().data_ptr()) in staged_persistent_storage_ptrs
                ):
                    staged_persistent_ids.add(old_id)
                    staged_persistent_refs.append(old_t)
                    continue
                pt = persisted_rt.get(old_id)
                if pt is None:
                    kept_transient_refs.append(old_t)
                    pt = persistent_copy(old_t)
                    record_numeric_tensor(pt)
                    persisted_rt[old_id] = pt
                    staged_persistent_ids.add(id(pt))
                    staged_persistent_refs.append(pt)
                    if pt.numel() > 0:
                        staged_persistent_storage_ptrs.add(int(pt.untyped_storage().data_ptr()))
                setattr(runtime, attr, pt)
        old_t = None

        prepared = prepare_trellismx_bvt32_experts(
            runtime,
            meta_str,
            top_k=int(top_k),
            global_intermediate_size=int(global_intermediate_size),
        )
        prepared = _persist_bvt_prepared_fields(
            prepared,
            staged_persistent_ids=staged_persistent_ids,
            staged_persistent_storage_ptrs=staged_persistent_storage_ptrs,
        )
        del old_t, kept_transient_refs, persisted_rt, staged_persistent_refs, staged_tensors
        gc.collect()

    if not is_remote_shard:
        release_page_cache((shard_path,))
    gc.collect()
    return prepared
