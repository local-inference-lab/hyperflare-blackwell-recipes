# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract test for evict_first recurrent state streaming in mamba_speculation._materialize."""

from __future__ import annotations

import ast
from pathlib import Path

from hyperflare_recipes.components import mamba_speculation as module


def test_mamba_materialize_uses_evict_first_on_state_load_and_store():
    tree = ast.parse(Path(module.__file__).read_text())
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_materialize"
    )
    evict_loads = 0
    evict_stores = 0
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"load", "store"}
        ):
            ev_kws = [kw for kw in node.keywords if kw.arg == "eviction_policy"]
            if (
                ev_kws
                and isinstance(ev_kws[0].value, ast.Constant)
                and ev_kws[0].value.value == "evict_first"
            ):
                if node.func.attr == "load":
                    evict_loads += 1
                else:
                    evict_stores += 1
    assert evict_loads == 1
    assert evict_stores == 1
