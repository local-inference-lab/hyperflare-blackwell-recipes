# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared, fail-closed standalone Hugging Face BVT (PAIR8K) MoE checkpoint loader.

Auto-detects checkpoints declaring ``quantization_config.quant_method == "bvt"``
with a companion ``bvt_manifest.json`` and loads per-rank Pure-CuTeDSL BVT v3.3
PAIR8K routed MoE layers directly into ``CoreStorage`` without unpacking or
environment-variable toggles.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "BvtCheckpointSource",
    "BvtLayerShardEntry",
    "detect_bvt_checkpoint",
    "estimate_bvt_rank_bytes",
    "load_bvt_pair8k_layer",
]

_SUPPORTED_CODEC_CONTRACTS = frozenset({"bvt_pair_e4m3_v1"})
_SUPPORTED_PAIR8K_FORMATS = frozenset({"bvt_v33_pair8k"})
_SUPPORTED_PAIR8K_CODEBOOKS = frozenset({"e4m3_pair8k"})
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


_TOP_LEVEL_META_KEYS = (
    "activation",
    "clamp_scale",
    "apply_h128_in",
    "apply_h128_mid",
    "w2_output_h512_fused",
    "lut",
    "sign_xor_mode",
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

    def require_shard(self, layer: int, rank: int) -> BvtLayerShardEntry:
        """Return validated shard entry or raise ``FileNotFoundError`` (zero silent fallback)."""
        key = (int(layer), int(rank))
        entry = self.shards.get(key)
        if entry is None:
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} declares quant_method=bvt but is missing "
                f"routed MoE shard for layer={key[0]}, rank={key[1]} in bvt_manifest.json"
            )
        shard_path = self.root_dir / entry.file
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                f"for layer={key[0]}, rank={key[1]}"
            )
        return entry


def _is_pair8k_manifest(codec_contract: str, fmt: str, codebook: str) -> bool:
    if codec_contract:
        return codec_contract in _SUPPORTED_CODEC_CONTRACTS
    return fmt in _SUPPORTED_PAIR8K_FORMATS or codebook in _SUPPORTED_PAIR8K_CODEBOOKS


def detect_bvt_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_layers: tuple[int, ...] | list[int] | None = None,
    world_size: int | None = None,
) -> BvtCheckpointSource | None:
    """Auto-detect and fail-closed validate a standalone HF BVT checkpoint.

    Returns ``None`` only when ``config.json`` does NOT declare ``quant_method == "bvt"``.
    Once ``quant_method == "bvt"`` is declared, any missing manifest, missing shard file,
    unsupported format, or ``tp_degree`` mismatch raises immediately.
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
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {root} declares quantization_config.quant_method=bvt "
            f"but is missing {manifest_path}"
        )

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    codec_contract = str(
        manifest.get("codec_contract") or qcfg.get("codec_contract") or ""
    ).strip()
    fmt = str(manifest.get("format") or qcfg.get("format") or "")
    codebook = str(manifest.get("codebook") or qcfg.get("codebook") or "")
    if not _is_pair8k_manifest(codec_contract, fmt, codebook):
        raise ValueError(
            f"Unsupported BVT checkpoint codec_contract={codec_contract!r}, format={fmt!r}, "
            f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
            f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
        )
    resolved_contract = codec_contract or "bvt_pair_e4m3_v1"

    tp_degree = int(manifest.get("tp_degree") or qcfg.get("tp_degree") or 0)
    if tp_degree <= 0:
        raise ValueError(f"Invalid tp_degree={tp_degree} in {manifest_path}")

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
        source.require_tp_degree(world_size)

    check_layers = (
        tuple(int(li) for li in expected_layers)
        if expected_layers is not None
        else layers
    )
    for li in check_layers:
        for rk in ranks:
            source.require_shard(li, rk)
    return source


def estimate_bvt_rank_bytes(source: BvtCheckpointSource, *, rank: int = 0) -> int:
    """Return exact total resident byte size of all BVT routed expert tensors on one TP rank."""
    rk = int(rank)
    total = 0
    for li in source.layers:
        entry = source.require_shard(li, rk)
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
            total += (source.root_dir / entry.file).stat().st_size
    return total


def _drop_page_cache(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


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
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts

    source.require_tp_degree(world_size)
    entry = source.require_shard(layer, tp_rank)
    shard_path = source.root_dir / entry.file

    cpu_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
        for raw_k, hf_k in entry.key_mapping.items():
            cpu_tensors[raw_k] = fh.get_tensor(hf_k)

    raw_meta = source.resolve_shard_meta(entry)
    w2_h512_fused = bool(raw_meta.get("w2_output_h512_fused", False))
    activation = str(raw_meta.get("activation", "silu")).strip().lower()
    meta_str = {
        "codec_contract": source.codec_contract,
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
    elif "sign_xor_mode" in raw_meta:
        meta_str["sign_xor_mode"] = str(raw_meta["sign_xor_mode"])
    clamp_val = float(raw_meta.get("clamp_scale", default_swiglu_limit))

    runtime = Bvt33Pair8kNativeTPMoE(
        cpu_tensors,
        meta_str,
        layer=int(layer),
        tp_rank=int(tp_rank),
        world_size=int(world_size),
        device=device,
        topk=int(top_k),
        hidden=int(hidden_size),
        intermediate=int(local_intermediate_size),
        activation=activation,
        swiglu_limit=clamp_val,
    )
    runtime.sidecar_manifest_sha256 = source.manifest_sha256
    del cpu_tensors

    # Persist all runtime tensors into CoreStorage immediately and release transient allocations.
    for attr in runtime.persistent_tensors:
        old_t = getattr(runtime, attr, None)
        if isinstance(old_t, torch.Tensor) and old_t.is_cuda:
            pt = persistent_copy(old_t)
            record_numeric_tensor(pt)
            setattr(runtime, attr, pt)
            del old_t
    torch.cuda.empty_cache()

    prepared = prepare_trellismx_bvt32_experts(
        runtime,
        meta_str,
        top_k=int(top_k),
        global_intermediate_size=int(global_intermediate_size),
    )

    impl = prepared._impl
    rep = getattr(impl, "representation", None)
    if rep is not None:
        val = rep.value
        unit_p = persistent_copy(val.w13_global_scale)
        record_numeric_tensor(unit_p)
        val = dataclasses.replace(val, w13_global_scale=unit_p, w2_global_scale=unit_p)
        rep = dataclasses.replace(rep, value=val)
        impl = dataclasses.replace(
            impl,
            a1_gscale=unit_p,
            a2_gscale=unit_p,
            w1_alphas=unit_p,
            w2_alphas=unit_p,
            representation=rep,
        )
        prepared = dataclasses.replace(prepared, _impl=impl)

    _drop_page_cache(shard_path)
    gc.collect()
    return prepared
