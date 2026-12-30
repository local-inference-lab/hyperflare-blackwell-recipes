# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualify a GLM-5.3 Flash TrellisMX release by running its tests with none skipped.

Ordinary test runs skip GPU cases without ``FLARE_RUN_CUDA_TESTS=1`` and release
or draft cases when their snapshot variables are unset. Qualification inspects
``<release root>/trellismx-manifest.json`` to select the v1 or v2 release suite
alongside the BF16 carrier suite, exports the required variables, and fails
unless every collected test runs and passes: a single skip fails it, as does a
failure, an error, or an empty collection. Pass ``--dflash2-snapshot <path>``
to also run the DFlash2 MXFP8 and pipelining suite.

    CUDA_VISIBLE_DEVICES=<assigned GPU> python qualify/glm53_trellismx.py --release <release root>
    CUDA_VISIBLE_DEVICES=<assigned GPU> python qualify/glm53_trellismx.py --release <release root> --dflash2-snapshot <draft root>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from hyperflare_recipes.components.trellismx_release import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA,
    PER_EXPERT_MANIFEST_SCHEMA,
)

ROOT = Path(__file__).resolve().parents[1]
V1_TESTS = (
    "tests/recipes/test_glm53_trellismx.py",
    "tests/recipes/test_glm53_bf16_carrier.py",
)
V2_TESTS = (
    "tests/recipes/test_glm53_trellismx_2375_tp2.py",
    "tests/recipes/test_glm53_bf16_carrier.py",
)
DFLASH2_TEST = "tests/recipes/test_glm53_dflash2_and_pipelining.py"


def detect_release_schema(release: Path) -> str:
    """Return the TrellisMX manifest schema declared under ``release``."""
    manifest_path = release / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"--release {release} has no {MANIFEST_NAME}")
    try:
        document = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"--release {release} has an unreadable {MANIFEST_NAME}: {error}") from error
    schema = document.get("schema") if isinstance(document, dict) else None
    if schema not in (MANIFEST_SCHEMA, PER_EXPERT_MANIFEST_SCHEMA):
        raise ValueError(
            f"--release {release} declares unsupported TrellisMX manifest schema {schema!r};"
            f" expected {MANIFEST_SCHEMA!r} or {PER_EXPERT_MANIFEST_SCHEMA!r}"
        )
    return schema


def _validate_dflash2_snapshot(dflash2_snapshot: Path) -> Path:
    """Resolve and validate ``--dflash2-snapshot`` as a checkpoint directory containing ``config.json``."""
    resolved = dflash2_snapshot.resolve()
    if not resolved.is_dir() or not (resolved / "config.json").is_file():
        raise ValueError(
            f"--dflash2-snapshot {dflash2_snapshot} is not a checkpoint directory with config.json"
        )
    return resolved


def select_plan(release: Path, *, dflash2_snapshot: Path | None = None) -> tuple[tuple[str, ...], dict[str, str]]:
    """Select qualification test modules and environment variables for ``release``."""
    resolved_release = release.resolve()
    schema = detect_release_schema(resolved_release)
    env = {
        "FLARE_TRELLISMX_RELEASE": str(resolved_release),
        "FLARE_RUN_CUDA_TESTS": "1",
    }
    if schema == MANIFEST_SCHEMA:
        selected = list(V1_TESTS)
    else:
        selected = list(V2_TESTS)
        env["FLARE_GLM53_2375_SNAPSHOT"] = str(resolved_release)
    if dflash2_snapshot is not None:
        env["FLARE_GLM53_DFLASH2_SNAPSHOT"] = str(_validate_dflash2_snapshot(dflash2_snapshot))
        selected.append(DFLASH2_TEST)
    return tuple(selected), env


class _Outcomes:
    """Every collected test, and every test report that did not pass."""

    def __init__(self):
        self.collected = ()
        self.passed = set()
        self.unpassed = {}

    def pytest_collection_finish(self, session):
        self.collected = tuple(item.nodeid for item in session.items)

    def pytest_runtest_logreport(self, report):
        if report.skipped or report.failed:
            self.unpassed.setdefault(report.nodeid, f"{report.outcome} in {report.when}")
        elif report.when == "call":
            self.passed.add(report.nodeid)


def main(argv=None, *, tests=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", type=Path, required=True, help="the release root to qualify")
    parser.add_argument(
        "--dflash2-snapshot",
        type=Path,
        default=None,
        help="optional DFlash2 checkpoint directory to include tests/recipes/test_glm53_dflash2_and_pipelining.py",
    )
    args = parser.parse_args(argv)
    if not args.release.is_dir():
        parser.error(f"--release {args.release} is not a directory")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("set CUDA_VISIBLE_DEVICES to the GPU assigned for qualification")
    if tests is None:
        try:
            selected_tests, env = select_plan(args.release, dflash2_snapshot=args.dflash2_snapshot)
        except ValueError as error:
            parser.error(str(error))
    else:
        selected_tests = tuple(tests)
        env = {
            "FLARE_TRELLISMX_RELEASE": str(args.release.resolve()),
            "FLARE_RUN_CUDA_TESTS": "1",
        }
        if args.dflash2_snapshot is not None:
            try:
                env["FLARE_GLM53_DFLASH2_SNAPSHOT"] = str(_validate_dflash2_snapshot(args.dflash2_snapshot))
            except ValueError as error:
                parser.error(str(error))
    os.environ.update(env)
    os.chdir(ROOT)
    import pytest

    outcomes = _Outcomes()
    status = pytest.main(["-q", "-rs", "-p", "no:cacheprovider", *selected_tests], plugins=[outcomes])
    unpassed = sorted(outcomes.unpassed.items())
    missing = sorted(set(outcomes.collected) - outcomes.passed - set(outcomes.unpassed))
    print(f"qualification: {len(outcomes.collected)} collected, {len(outcomes.passed)} passed,"
          f" {len(unpassed)} not passed")
    for nodeid, outcome in unpassed:
        print(f"  {outcome}: {nodeid}")
    for nodeid in missing:
        print(f"  not run: {nodeid}")
    qualified = status == 0 and outcomes.collected and not unpassed and not missing
    print("qualification PASSED" if qualified else "qualification FAILED")
    return 0 if qualified else 1


if __name__ == "__main__":
    sys.exit(main())
