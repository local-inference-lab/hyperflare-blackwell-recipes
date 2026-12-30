# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Where the GLM-5.3 Flash TrellisMX release tests find the published release.

`FLARE_TRELLISMX_RELEASE` names the release root. Without it the tests look for the
recipe's pinned revision in the default Hugging Face hub cache. Only an unavailable
release skips: once the variable names a root, every release test runs, so a wrong
path, a missing carrier or a missing b12x interface fails instead of skipping.
"""

import os
from pathlib import Path

import pytest
from ignition.preparation.checkpoint import checkpoint_assets_root, read_overlay_manifest

from hyperflare_recipes.components.trellismx_release import CARRIER_DIRECTORY
from hyperflare_recipes.recipes.glm53.trellismx import TRELLISMX_OVERLAY

VARIABLE = "FLARE_TRELLISMX_RELEASE"


def _release() -> Path:
    if VARIABLE in os.environ:
        return Path(os.environ[VARIABLE]).expanduser()
    from hyperflare_recipes.recipes import resolve

    hub_cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    return resolve("glm-5.3-flash-trellismx").snapshot(hub_cache)


def _carrier_root(root: Path) -> Path:
    v1_manifest = read_overlay_manifest(root, TRELLISMX_OVERLAY)
    if v1_manifest is not None:
        return checkpoint_assets_root(root, TRELLISMX_OVERLAY, manifest=v1_manifest)
    return root


RELEASE = _release()
if VARIABLE in os.environ:
    CARRIER = _carrier_root(RELEASE)
    _RELEASE_AVAILABLE = True
else:
    try:
        CARRIER = _carrier_root(RELEASE)
    except ValueError:
        # A metadata-only HF hub cache snapshot (for example from `ignition plan`) has
        # trellismx-manifest.json without downloaded carrier weights and is not a local release.
        CARRIER = RELEASE / CARRIER_DIRECTORY
        _RELEASE_AVAILABLE = False
    else:
        _RELEASE_AVAILABLE = RELEASE.is_dir() and (
            (CARRIER / "model.safetensors.index.json").is_file() or (CARRIER / "model.safetensors").is_file()
        )
requires_release = pytest.mark.skipif(
    VARIABLE not in os.environ and not _RELEASE_AVAILABLE,
    reason=f"the GLM-5.3 Flash TrellisMX release is not available; set {VARIABLE} to its root")
requires_cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA device")
