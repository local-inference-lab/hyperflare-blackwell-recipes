# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared external draft checkpoint presence checks and multi-host peer resolution."""

from __future__ import annotations

import json
import os
from pathlib import Path

SINGLE_FILE_DRAFT_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
)
SHARDED_DRAFT_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)


def prefix_draft_allow_patterns(
    allow_patterns: tuple[str, ...],
    repo_subdir: str | None = None,
) -> tuple[str, ...]:
    """Prefix relative Hub ``allow_patterns`` with ``repo_subdir`` when set."""
    subdir = repo_subdir.strip("/") if repo_subdir is not None else ""
    if not subdir:
        return allow_patterns
    prefix = f"{subdir}/"
    return tuple(pattern if pattern.startswith(prefix) else f"{prefix}{pattern}" for pattern in allow_patterns)


def has_draft_checkpoint_files(path: Path | str, *, allow_sharded: bool = False) -> bool:
    """Return True when ``path`` holds a complete draft checkpoint layout.

    The checkpoint loader prefers an index over ``model.safetensors``. Every
    indexed file must be present, and single-file drafts may reference only
    ``model.safetensors``.
    """
    directory = Path(path)
    if not (directory / "config.json").is_file():
        return False
    index_path = directory / "model.safetensors.index.json"
    if not index_path.exists():
        return (directory / "model.safetensors").is_file()
    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(index_data, dict):
        return False
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    shards = set(weight_map.values())
    if not allow_sharded and shards != {"model.safetensors"}:
        return False
    return all(isinstance(shard, str) and bool(shard) and (directory / shard).is_file() for shard in shards)


def resolve_draft_snapshot(
    draft_snapshot: Path | str,
    *,
    repository: str,
    revision: str,
    rank: int,
    hosts: tuple[str, ...] | None = None,
    cache_dir: Path | str | None = None,
    allow_patterns: tuple[str, ...] = SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
    allow_sharded: bool = False,
    local_subdir: Path | str | None = None,
    expect_local_subdir: bool = False,
    allow_hub_fallback: bool = True,
    repo_subdir: str | None = None,
) -> Path:
    """Return a readable local draft checkpoint directory on this rank.

    Rank zero resolves the external draft checkpoint before dispatching
    multi-host preparation. When a peer rank runs on another host whose
    filesystem does not contain rank zero's path:

    - If ``expect_local_subdir`` is True (rank zero selected an embedded draft
      subdirectory inside the model snapshot), the peer resolves ``local_subdir``
      (or rank zero's path on a shared mount) and fails fast with
      ``FileNotFoundError`` instead of downloading a potentially different
      Hugging Face snapshot.
    - If ``expect_local_subdir`` is False (rank zero resolved the pinned Hub
      ``(repository, revision)``), the peer accepts rank zero's path when
      readable on a shared mount and otherwise downloads the pinned
      ``(repository, revision)`` into its own ``HF_HUB_CACHE``, never letting an
      unrelated peer-local subdirectory shadow rank zero's Hub checkpoint. When
      ``repo_subdir`` is set, relative ``allow_patterns`` are prefixed with
      ``repo_subdir`` for the download and that subdirectory inside the
      downloaded Hub snapshot is returned.
    """
    local = Path(draft_snapshot)
    is_remote_peer = not (
        rank == 0
        or hosts is None
        or len(set(hosts)) < 2
        or (0 <= rank < len(hosts) and hosts[rank] == hosts[0])
    )
    if not is_remote_peer:
        return local
    if expect_local_subdir:
        if local_subdir is not None:
            candidate = Path(local_subdir)
            if has_draft_checkpoint_files(candidate, allow_sharded=allow_sharded):
                return candidate
        if has_draft_checkpoint_files(local, allow_sharded=allow_sharded):
            return local
        raise FileNotFoundError(
            f"peer rank {rank} requires an embedded draft checkpoint at "
            f"{local_subdir if local_subdir is not None else local}; "
            f"rank zero resolved embedded draft {local}"
        )
    if has_draft_checkpoint_files(local, allow_sharded=allow_sharded):
        return local
    if not allow_hub_fallback:
        raise FileNotFoundError(
            f"peer rank {rank} requires an explicit local draft checkpoint at {local}; "
            "refusing to fall back to the Hugging Face Hub snapshot"
        )
    from huggingface_hub import snapshot_download

    resolved_cache = cache_dir if cache_dir is not None else os.environ.get("HF_HUB_CACHE")
    subdir = repo_subdir.strip("/") if repo_subdir is not None else ""
    downloaded = Path(
        snapshot_download(
            repository,
            revision=revision,
            cache_dir=resolved_cache,
            allow_patterns=prefix_draft_allow_patterns(allow_patterns, subdir or None),
        )
    )
    return downloaded / subdir if subdir else downloaded
