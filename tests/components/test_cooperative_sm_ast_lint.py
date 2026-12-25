# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AST lint and runtime SM-reservation tests for OCR megakernels and scoped MoE arenas."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import ScratchArena

_RECIPES_ROOT = Path(__file__).resolve().parents[2] / "hyperflare_recipes"

_COOP_GUARD_NAMES = frozenset(
    {
        "require_min_compute_sms",
        "capture_kernel_sm_scope",
        "record_cooperative_kernel_capture",
        "record_cooperative_grid_policy",
    }
)

_OCR_MEGAKERNEL_FILES = (
    "recipes/dots_ocr/cute_decode_megakernel.py",
    "recipes/nemotron_parse/cute_decode_megakernel.py",
    "recipes/ovis_ocr3/cute_decode_megakernel.py",
)


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_all_recipe_cooperative_launches_have_sm_guards() -> None:
    """Every cooperative=True launch in hyperflare_recipes must carry an SM guard."""
    unprotected: list[str] = []
    discovered = 0
    for py_path in sorted(_RECIPES_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        coop_lines: list[int] = []
        has_guard = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name in _COOP_GUARD_NAMES:
                has_guard = True
            for kw in node.keywords:
                if (
                    kw.arg == "cooperative"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    coop_lines.append(node.lineno)
        if coop_lines:
            discovered += len(coop_lines)
            if not has_guard:
                rel = py_path.relative_to(_RECIPES_ROOT).as_posix()
                unprotected.append(f"{rel}:{sorted(coop_lines)}")
    assert discovered >= 3, f"expected >= 3 cooperative=True sites in recipes, found {discovered}"
    assert not unprotected, f"unprotected cooperative=True launch sites: {unprotected}"


def test_ocr_megakernels_pass_stream_to_get_active_sm_count_and_enforce_require_min_compute_sms() -> None:
    """dots_ocr, nemotron_parse, and ovis_ocr3 must pass stream=... to get_active_sm_count and call require_min_compute_sms."""
    for rel in _OCR_MEGAKERNEL_FILES:
        path = _RECIPES_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        sm_calls = 0
        has_require = False
        missing_stream: list[int] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name == "require_min_compute_sms":
                has_require = True
            elif name == "get_active_sm_count":
                sm_calls += 1
                if not any(kw.arg == "stream" for kw in node.keywords):
                    missing_stream.append(node.lineno)
        assert sm_calls >= 1, f"{rel}: expected >= 1 get_active_sm_count call"
        assert not missing_stream, f"{rel}: get_active_sm_count missing stream= at lines {missing_stream}"
        assert has_require, f"{rel}: missing require_min_compute_sms guard"


def test_ocr_megakernel_active_sm_guards_forward_stream_and_reject_oversized_grid(monkeypatch) -> None:
    """OCR megakernels pass stream=stream to get_active_sm_count and reject grids exceeding active SMs."""
    from b12x._lib.utils import device as b12x_device
    from hyperflare_recipes.recipes.dots_ocr import cute_decode_megakernel as dots_mk
    from hyperflare_recipes.recipes.nemotron_parse import cute_decode_megakernel as nemo_mk
    from hyperflare_recipes.recipes.ovis_ocr3 import cute_decode_megakernel as ovis_mk

    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)

    seen_streams: list[object] = []

    def _fake_active_sms(_dev=None, *, stream=None, available_sms=None):
        seen_streams.append(stream)
        return 40 if stream == 999 else 188

    monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_active_sms)
    for mod in (ovis_mk, nemo_mk, dots_mk):
        monkeypatch.setattr(mod, "get_active_sm_count", _fake_active_sms)

    dev = torch.device("cuda", 0)
    assert ovis_mk.optimal_num_ctas(dev, 1, stream=999) == 80
    assert nemo_mk.optimal_num_ctas(dev, stream=999) == 80
    assert dots_mk.optimal_num_ctas(dev, 1, blocks_per_sm=2, stream=999) == 80
    assert seen_streams[:3] == [999, 999, 999]

    # Oversized CTA grid on a 40-SM Green Context stream fails closed before launch.
    for mod, label in (
        (ovis_mk, "OvisOCR3DecodeMegakernel"),
        (nemo_mk, "NemotronParseDecodeMegakernel"),
        (dots_mk, "DotsOcrDecodeMegakernel"),
    ):
        with pytest.raises(ValueError, match=f"{label} requires 188 co-resident SMs"):
            mod._validate_megakernel_active_sms(
                dev, 376, stream=999, blocks_per_sm=2
            )
        # Valid 40-SM grid succeeds and records only MEGAKERNEL_MIN_COMPUTE_SMS (1 or 2), not 40.
        with b12x_device.track_capture_min_compute_sms() as box:
            assert mod._validate_megakernel_active_sms(
                dev, 80, stream=999, blocks_per_sm=2
            ) == 40
        assert box["min_compute_sms"] == mod.MEGAKERNEL_MIN_COMPUTE_SMS


def test_scoped_scratch_arena_stops_reserve_sms_leak_into_serial_moe_across_recipes() -> None:
    """Unrelated parallel edges on ScratchArena must not steal SMs from serial decode MoE in qwen38, glm53, kimi3/kimi31."""
    from hyperflare_recipes.components import moe

    arena = ScratchArena("cpu", overlap=True)
    # Simulate an unrelated prefill/attention gather edge reserving 4 SMs on the shared arena.
    gather_plan = SimpleNamespace(name="attn_gather")
    attn_plan = SimpleNamespace(name="attn_proj")
    arena.register_parallel(gather_plan, attn_plan, reserve_sms=4)
    assert arena.reserve_sms_floor == 4

    # Serial decode/verify/draft MoE in qwen38, glm53, and kimi3/kimi31 passes reserve_sms=0
    # without exact_reserve_sms=True and must resolve 0 instead of inheriting 4.
    for recipe_name in ("qwen38", "glm53", "kimi3", "kimi31"):
        moe_plan = SimpleNamespace(name=f"{recipe_name}_decode_moe")
        resolved = moe.resolve_moe_reserve_sms(arena, 0)
        assert resolved == 0, f"{recipe_name}: leaked reserve_sms={resolved} from unrelated parallel edge"
        arena.register_cooperative_plan(moe_plan, reserve_sms=resolved)
        # Bidirectional safety remains enforced if a collective edge later touches moe_plan.
        with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
            arena.register_parallel(SimpleNamespace(name="roce_gather"), moe_plan, reserve_sms=4)

    # Explicit arena-wide min_reserve_sms still dominates serial calls.
    floored = ScratchArena("cpu", overlap=True, min_reserve_sms=6)
    assert moe.resolve_moe_reserve_sms(floored, 0) == 6
    assert moe.resolve_moe_reserve_sms(floored, 8) == 8
