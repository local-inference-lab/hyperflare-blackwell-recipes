# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared weak-value integer handle registry for custom-op preparation owners."""

from __future__ import annotations

import itertools
import weakref
from typing import Generic, TypeVar

T = TypeVar("T")


class WeakHandleRegistry(Generic[T]):
    """Process-local monotonic integer handle table backed by a ``WeakValueDictionary``."""

    def __init__(self, label: str) -> None:
        self.label = str(label)
        self._entries: weakref.WeakValueDictionary[int, T] = weakref.WeakValueDictionary()
        self._ids = itertools.count(1)
        self._leases: dict[int, int] = {}

    def register(self, obj: T, *, deduplicate: bool = False) -> int:
        """Register ``obj`` and return its integer handle (optionally deduplicating by identity)."""
        if deduplicate:
            for handle, existing in list(self._entries.items()):
                if existing is obj:
                    self._leases[handle] = self._leases.get(handle, 0) + 1
                    return handle
        handle = next(self._ids)
        self._entries[handle] = obj
        if deduplicate:
            self._leases[handle] = 1
            weakref.finalize(obj, self._leases.pop, handle, None)
        return handle

    def rebind(self, handle: int, obj: T) -> int:
        """Bind an explicit integer handle to ``obj`` (weakly held)."""
        key = int(handle)
        self._entries[key] = obj
        return key

    def release(self, handle: int) -> None:
        """Release one lease on a deduplicated handle, removing it when the last lease ends."""
        key = int(handle)
        if key not in self._leases:
            return
        remaining = self._leases[key] - 1
        if remaining > 0:
            self._leases[key] = remaining
            return
        self._leases.pop(key, None)
        self._entries.pop(key, None)

    def get(self, handle: int) -> T | None:
        return self._entries.get(int(handle))

    def resolve(self, handle: int) -> T:
        obj = self._entries.get(int(handle))
        if obj is None:
            raise RuntimeError(f"unknown {self.label} handle: {handle}")
        return obj

    def __getitem__(self, handle: int) -> T:
        return self.resolve(handle)

    def __contains__(self, handle: object) -> bool:
        return isinstance(handle, int) and handle in self._entries
