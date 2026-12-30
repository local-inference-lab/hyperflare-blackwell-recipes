# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate the bundled GLM template, or fetch the pinned canonical source for the calibrated checkpoint."""

import hashlib
from pathlib import Path

from ignition.preparation.frontend import annotated_template_asset, downloaded_template_asset

ASSETS = Path(__file__).with_name("assets")
# SHA-256 of the chat template bundled with local-inference-lab/GLM-5.3-Flash-NVFP4@378ca54585c4.
CALIBRATED_TEMPLATE_SHA256 = "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891"
# SHA-256 of the canonical zai-org/GLM-5.3-Flash chat template (also bundled in TrellisMX v2 releases).
ZAI_TEMPLATE_SHA256 = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"


def chat_template_asset(snapshot, *, cache_dir=None):
    """Return the annotated template for a GLM checkpoint snapshot.

    Checkpoints bundling the canonical zai-org/GLM-5.3-Flash template are
    annotated directly offline. The calibrated checkpoint's bundled template is
    replaced by that canonical template. Any other bytes must match the NVIDIA
    checkpoint's template, or annotation raises.
    """
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest == ZAI_TEMPLATE_SHA256:
        return annotated_template_asset(source, ASSETS / "chat_template.zai.patch.json")
    if digest == CALIBRATED_TEMPLATE_SHA256:
        return downloaded_template_asset(ASSETS / "chat_template.zai.patch.json", cache_dir=cache_dir)
    return annotated_template_asset(source, ASSETS / "chat_template.patch.json")


def processor_config_path(assets_root, *, release=None) -> Path:
    """Return the GLM vision processor configuration path for ``assets_root``.

    Uses ``assets_root / "processor_config.json"`` when present. Per-expert v2
    TrellisMX releases that ship the complete zai-org/GLM-5.3-Flash BF16 vision
    tower without duplicating ``processor_config.json`` fall back to the
    canonical Glm5NextProcessor asset bundled with this recipe.
    """
    local = Path(assets_root) / "processor_config.json"
    if local.is_file() or release is None or not getattr(release, "per_expert", False):
        return local
    return ASSETS / "processor_config.json"
