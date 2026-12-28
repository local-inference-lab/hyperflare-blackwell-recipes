# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SoloDSpark checkpoint inspection, SHA-256 verification, and weight loading."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.global_kv_tap_weights import (
    ALLOWED_GLOBAL_KV_TAP_PLACEMENTS,
    DEFAULT_GLOBAL_KV_TAP_PREFIXES,
    GlobalKVTapWeights,
    REQUIRED_GLOBAL_KV_TAP_SUFFIXES,
    resolve_global_kv_tap_prefix,
    resolve_manifest_global_kv_tap_config,
    validate_global_kv_tap_config,
)
from hyperflare_recipes.components.litetree_weights import LiteTreeWeights
from ignition.preparation.rebuild_manifest import weight_container

_MTP_MERGED_SUBDIRS = ("", "stage1_v2_mtp_merged", "stage1_mtp_merged", "mtp_merged")

# Stat-keyed inspection cache: (resolved_root, verify_sha256, require_litetree) -> (paths, stat_sig, result).
_INSPECT_CACHE: dict[
    tuple[str, bool, bool],
    tuple[tuple[Path, ...], tuple[tuple[str, int, int] | None, ...], dict[str, Any]],
] = {}


def _stat_entry(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), int(st.st_size), int(st.st_mtime_ns))


def _stat_signature(paths: tuple[Path, ...]) -> tuple[tuple[str, int, int] | None, ...]:
    return tuple(_stat_entry(p) for p in paths)


def _base_candidate_paths(root: Path) -> list[Path]:
    paths: list[Path] = [
        root,
        root / "manifest.json",
        root / "markov_fusion.safetensors",
        root / "litetree",
        root / "litetree" / "config.json",
        root / "litetree" / "head.safetensors",
        root / "litetree" / "markov_fusion.safetensors",
    ]
    for rel in _MTP_MERGED_SUBDIRS:
        cand = root / rel if rel else root
        if rel:
            paths.append(cand)
        paths.append(cand / "mtp_merged.safetensors")
        paths.append(cand / "merge_manifest.json")
    return list(dict.fromkeys(paths))


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_manifest_digests(
    root: Path,
    manifest_name: str,
    *,
    computed_digests: dict[Path, str] | None = None,
    observed_paths: list[Path] | None = None,
) -> dict[str, Any] | None:
    manifest_path = root / manifest_name
    if observed_paths is not None:
        observed_paths.append(manifest_path)
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = manifest.get("files_sha256")
    if isinstance(digests, Mapping):
        for rel_path, expected in digests.items():
            target = root / str(rel_path)
            if observed_paths is not None:
                observed_paths.append(target)
            if not target.is_file():
                raise FileNotFoundError(
                    f"{manifest_name} references missing file: {target}"
                )
            resolved = target.resolve()
            actual = (
                None if computed_digests is None else computed_digests.get(resolved)
            )
            if actual is None:
                actual = file_sha256(target)
                if computed_digests is not None:
                    computed_digests[resolved] = actual
            if actual != str(expected):
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                )
    return manifest


def _composite_directory_sha256(
    root: Path,
    rel_files: tuple[str, ...],
    *,
    known_digests: Mapping[Path, str] | None = None,
) -> str:
    h = hashlib.sha256()
    for rel in sorted(rel_files):
        target = root / rel
        if target.is_file():
            resolved = target.resolve()
            digest = None if known_digests is None else known_digests.get(resolved)
            if digest is None:
                digest = file_sha256(target)
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(digest.encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def resolve_mtp_merged_dir(checkpoint_dir: str | Path) -> Path | None:
    """Return the directory containing ``mtp_merged.safetensors`` under ``checkpoint_dir``, or ``None``."""
    root = Path(checkpoint_dir).expanduser()
    for rel in _MTP_MERGED_SUBDIRS:
        cand = root / rel if rel else root
        if (cand / "mtp_merged.safetensors").is_file():
            return cand
    return None


def _extract_solodspark_runtime_options(
    manifest: Mapping[str, Any] | None,
    merge_manifest: Mapping[str, Any] | None,
    litetree_config: Mapping[str, Any] | None,
    *,
    has_litetree: bool,
) -> dict[str, Any]:
    """Extract ``carry_enabled``, ``block_len``, and ``passes`` from checkpoint metadata.

    Defaults ``carry_enabled`` to ``False`` when metadata explicitly sets ``carry_enabled: false``
    or specifies ``block_len == 8`` or ``passes == 1`` (or when no ``litetree/`` directory exists).
    """
    containers: list[Mapping[str, Any]] = []
    for src in (manifest, merge_manifest, litetree_config):
        if not isinstance(src, Mapping):
            continue
        containers.append(src)
        for nested_key in ("solodspark", "localspark", "training", "stage1", "runtime"):
            nested = src.get(nested_key)
            if isinstance(nested, Mapping):
                containers.append(nested)

    block_len: int | None = None
    passes: int | None = None
    explicit_carry: bool | None = None
    for box in containers:
        if block_len is None:
            for key in ("block_len", "draft_block_len", "dspark_block_len"):
                val = box.get(key)
                if val is not None and not isinstance(val, bool):
                    block_len = int(val)
                    break
        if passes is None:
            for key in ("passes", "num_passes", "draft_passes"):
                val = box.get(key)
                if val is not None and not isinstance(val, bool):
                    passes = int(val)
                    break
        if explicit_carry is None:
            for key in ("carry_enabled", "use_carry", "prediction_carry"):
                val = box.get(key)
                if isinstance(val, bool):
                    explicit_carry = val
                    break

    lt_depth = None
    if (
        isinstance(litetree_config, Mapping)
        and litetree_config.get("depth") is not None
    ):
        lt_depth = int(litetree_config["depth"])
    if explicit_carry is not None:
        carry_enabled = bool(explicit_carry)
    elif (
        not has_litetree
        or block_len == 8
        or passes == 1
        or (lt_depth is not None and lt_depth <= 8)
    ):
        carry_enabled = False
    else:
        carry_enabled = True
    return {
        "carry_enabled": carry_enabled,
        "block_len": block_len,
        "passes": passes,
    }


def inspect_solodspark_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_sha256: bool = True,
    require_litetree: bool = False,
) -> dict[str, Any]:
    """Validate a SoloDSpark checkpoint directory (tree and/or merged MTP) and return its manifest summary.

    Results are cached per ``(resolved_dir, verify_sha256, require_litetree)`` and invalidated
    automatically whenever any observed checkpoint file's size or mtime changes. When
    ``verify_sha256=False``, file hashing is skipped and ``checkpoint_sha256`` is ``None``.
    """
    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"SoloDSpark checkpoint directory does not exist: {root}"
        )
    resolved_root = root.resolve()
    cache_key = (str(resolved_root), bool(verify_sha256), bool(require_litetree))
    cached = _INSPECT_CACHE.get(cache_key)
    if cached is not None:
        cached_paths, cached_sig, cached_result = cached
        if _stat_signature(cached_paths) == cached_sig:
            out = copy.deepcopy(cached_result)
            out["checkpoint_dir"] = str(root)
            return out

    observed_paths = _base_candidate_paths(resolved_root)
    lt_dir = root / "litetree"
    cfg_path = lt_dir / "config.json"
    head_path = lt_dir / "head.safetensors"
    has_litetree = cfg_path.is_file() and head_path.is_file()
    mtp_dir = resolve_mtp_merged_dir(root)
    has_mtp_merged = mtp_dir is not None
    if require_litetree and not has_litetree:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/config.json and litetree/head.safetensors under {root}"
        )
    if not has_litetree and not has_mtp_merged:
        raise FileNotFoundError(
            f"SoloDSpark checkpoint requires litetree/{{config.json,head.safetensors}} or mtp_merged.safetensors under {root}"
        )

    computed_digests: dict[Path, str] = {}
    merge_manifest = None
    if mtp_dir is not None:
        if verify_sha256:
            merge_manifest = _verify_manifest_digests(
                mtp_dir,
                "merge_manifest.json",
                computed_digests=computed_digests,
                observed_paths=observed_paths,
            )
        elif (mtp_dir / "merge_manifest.json").is_file():
            merge_manifest = json.loads(
                (mtp_dir / "merge_manifest.json").read_text(encoding="utf-8")
            )
    manifest = None
    if verify_sha256:
        manifest = _verify_manifest_digests(
            root,
            "manifest.json",
            computed_digests=computed_digests,
            observed_paths=observed_paths,
        )
    elif (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    litetree_config = (
        json.loads(cfg_path.read_text(encoding="utf-8")) if has_litetree else None
    )

    markov_path = lt_dir / "markov_fusion.safetensors"
    root_markov_path = root / "markov_fusion.safetensors"
    rel_files: list[str] = []
    if has_litetree:
        rel_files.extend(["litetree/config.json", "litetree/head.safetensors"])
    if mtp_dir is not None:
        rel_mtp = (mtp_dir / "mtp_merged.safetensors").relative_to(root).as_posix()
        rel_files.append(rel_mtp)
        if (mtp_dir / "merge_manifest.json").is_file():
            rel_files.append(
                (mtp_dir / "merge_manifest.json").relative_to(root).as_posix()
            )
    if markov_path.is_file():
        rel_files.append("litetree/markov_fusion.safetensors")
    elif root_markov_path.is_file():
        rel_files.append("markov_fusion.safetensors")
    if (root / "manifest.json").is_file():
        rel_files.append("manifest.json")

    checkpoint_sha256 = (
        _composite_directory_sha256(
            root, tuple(dict.fromkeys(rel_files)), known_digests=computed_digests
        )
        if verify_sha256
        else None
    )

    gkv_meta = (
        merge_manifest.get("global_kv_tap")
        if isinstance(merge_manifest, Mapping)
        else None
    )
    has_gkv, gkv_placement, gkv_widen_width, gkv_max_batch, gkv_prefix = (
        resolve_manifest_global_kv_tap_config(gkv_meta)
    )
    runtime_opts = _extract_solodspark_runtime_options(
        manifest, merge_manifest, litetree_config, has_litetree=has_litetree
    )
    result = {
        "checkpoint_dir": str(root),
        "has_litetree": has_litetree,
        "has_mtp_merged": has_mtp_merged,
        "mtp_merged_dir": None if mtp_dir is None else str(mtp_dir),
        "has_markov_fusion": markov_path.is_file() or root_markov_path.is_file(),
        "has_global_kv_tap": has_gkv,
        "global_kv_tap_placement": gkv_placement,
        "global_kv_tap_index_widen_width": gkv_widen_width,
        "global_kv_tap_max_batch": gkv_max_batch,
        "global_kv_tap_prefix": gkv_prefix,
        "carry_enabled": bool(runtime_opts["carry_enabled"]),
        "block_len": runtime_opts["block_len"],
        "passes": runtime_opts["passes"],
        "merge_manifest": merge_manifest,
        "manifest": manifest,
        "checkpoint_sha256": checkpoint_sha256,
    }
    tracked_paths = tuple(
        dict.fromkeys(p.resolve() if p.exists() else p for p in observed_paths)
    )
    _INSPECT_CACHE[cache_key] = (
        tracked_paths,
        _stat_signature(tracked_paths),
        copy.deepcopy(result),
    )
    return result


@weight_container(("litetree", "replicated_markov_head"))
@dataclass(frozen=True)
class SoloDSparkArtifacts:
    """Loaded SoloDSpark LiteTree scorer, optional Markov sidecar, and merged MTP metadata."""

    checkpoint_dir: str
    checkpoint_sha256: str | None
    litetree: LiteTreeWeights | None
    has_mtp_merged: bool
    mtp_output_dtype: str | None = None
    merged_modules: tuple[str, ...] = ()
    has_global_kv_tap: bool = False
    global_kv_tap_placement: str = "post_mtp2"
    global_kv_tap_index_widen_width: int = 1
    global_kv_tap_max_batch: int = 15
    global_kv_tap_prefix: str | None = None
    carry_enabled: bool = False
    block_len: int | None = None
    passes: int | None = None
    replicated_markov_head: object | None = None

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        device: torch.device | str,
        *,
        expected_embedding: torch.Tensor | None = None,
        verify_sha256: bool = True,
        require_litetree: bool = False,
        replicated_markov_head: object | None = None,
    ) -> "SoloDSparkArtifacts":
        info = inspect_solodspark_checkpoint(
            checkpoint_dir,
            verify_sha256=verify_sha256,
            require_litetree=require_litetree,
        )
        root = Path(checkpoint_dir).expanduser()
        litetree = (
            LiteTreeWeights.load(
                root,
                device,
                embedding=expected_embedding,
                verify_manifest=verify_sha256,
            )
            if info["has_litetree"]
            else None
        )
        merge_manifest = info["merge_manifest"] or {}
        mtp_dir_str = info.get("mtp_merged_dir")
        if not merge_manifest and mtp_dir_str is not None:
            mm_path = Path(mtp_dir_str) / "merge_manifest.json"
            if mm_path.is_file():
                merge_manifest = json.loads(mm_path.read_text(encoding="utf-8"))
        gkv_meta = (
            merge_manifest.get("global_kv_tap")
            if isinstance(merge_manifest, Mapping)
            else None
        )
        if isinstance(gkv_meta, Mapping):
            has_gkv, gkv_placement, gkv_widen_width, gkv_max_batch, gkv_prefix = (
                resolve_manifest_global_kv_tap_config(gkv_meta)
            )
        else:
            has_gkv = bool(info.get("has_global_kv_tap", False))
            gkv_placement = str(info.get("global_kv_tap_placement", "post_mtp2"))
            gkv_widen_width = int(info.get("global_kv_tap_index_widen_width", 1))
            gkv_max_batch = int(info.get("global_kv_tap_max_batch", 15))
            gkv_prefix = info.get("global_kv_tap_prefix")
        return cls(
            checkpoint_dir=str(root),
            checkpoint_sha256=None
            if info["checkpoint_sha256"] is None
            else str(info["checkpoint_sha256"]),
            litetree=litetree,
            has_mtp_merged=bool(info["has_mtp_merged"]),
            mtp_output_dtype=merge_manifest.get("output_dtype"),
            merged_modules=tuple(
                str(m) for m in merge_manifest.get("merged_modules", ())
            ),
            has_global_kv_tap=has_gkv,
            global_kv_tap_placement=gkv_placement,
            global_kv_tap_index_widen_width=gkv_widen_width,
            global_kv_tap_max_batch=gkv_max_batch,
            global_kv_tap_prefix=gkv_prefix,
            carry_enabled=bool(info["carry_enabled"]),
            block_len=info["block_len"],
            passes=info["passes"],
            replicated_markov_head=replicated_markov_head,
        )


__all__ = [
    "ALLOWED_GLOBAL_KV_TAP_PLACEMENTS",
    "DEFAULT_GLOBAL_KV_TAP_PREFIXES",
    "GlobalKVTapWeights",
    "REQUIRED_GLOBAL_KV_TAP_SUFFIXES",
    "SoloDSparkArtifacts",
    "file_sha256",
    "inspect_solodspark_checkpoint",
    "resolve_global_kv_tap_prefix",
    "resolve_manifest_global_kv_tap_config",
    "resolve_mtp_merged_dir",
    "validate_global_kv_tap_config",
]
