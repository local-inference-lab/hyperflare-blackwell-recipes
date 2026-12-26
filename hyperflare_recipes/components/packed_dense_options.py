# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Select packed projection layouts before loading weights or GPU libraries."""


def selection(option):
    if option is None:
        return frozenset()
    supported = {"qkv-down": 0, "q-up": 1, "output-down": 2, "output-up": 3, "shared-up": 4}
    parts = option.split(",") if isinstance(option, str) else []
    if not parts or len(parts) != len(set(parts)) or any(name not in supported for name in parts):
        raise ValueError("--pack-dense-mxfp8 expects distinct names from " + ", ".join(supported))
    return frozenset(supported[name] for name in parts)
