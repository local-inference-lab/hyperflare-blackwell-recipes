# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed resource cleanup and idempotency tests for Qwen38 PLETable and Tether PLE tables."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.qwen38 import ple, tether


class _Closer:
    def __init__(self, *, fail_times: int = 0, error: str = "close boom"):
        self.calls = 0
        self.fail_times = fail_times
        self.error = error
        self.host_view = torch.zeros((16,), dtype=torch.int64)

    def close(self):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"{self.error} #{self.calls}")


def _make_ple_table(mailbox, prefetch_mailbox=None):
    return ple.PLETable(
        config={},
        layout=SimpleNamespace(),
        geometry=SimpleNamespace(),
        scale=torch.ones((1,), dtype=torch.float32),
        weights=torch.zeros((1, 1), dtype=torch.uint8),
        scales=None,
        hashes=torch.zeros((1, 1), dtype=torch.int64),
        mailbox=mailbox,
        ready=SimpleNamespace(),
        sources=(),
        global_scale=1.0,
        prefetch_mailbox=prefetch_mailbox,
    )


def test_ple_table_close_guarantees_mailbox_cleanup_and_retry_idempotency():
    """When prefetch_mailbox.close() fails, mailbox still closes and retry only retries prefetch_mailbox."""
    prefetch = _Closer(fail_times=1, error="prefetch failed")
    mailbox = _Closer()
    table = _make_ple_table(mailbox, prefetch)

    with pytest.raises(RuntimeError, match="prefetch failed #1"):
        table.close()
    assert prefetch.calls == 1
    assert mailbox.calls == 1

    # Retry closes only the unclosed prefetch_mailbox; mailbox is not double-closed.
    table.close()
    assert prefetch.calls == 2
    assert mailbox.calls == 1

    # Subsequent close is an idempotent no-op.
    table.close()
    assert prefetch.calls == 2
    assert mailbox.calls == 1


def test_ple_table_close_attaches_secondary_note_and_handles_no_prefetch():
    """Simultaneous close failures preserve primary exception and attach secondary failure via __notes__."""
    prefetch = _Closer(fail_times=1, error="prefetch primary")
    mailbox = _Closer(fail_times=1, error="mailbox secondary")
    table = _make_ple_table(mailbox, prefetch)

    with pytest.raises(RuntimeError, match="prefetch primary #1") as exc_info:
        table.close()
    assert prefetch.calls == 1 and mailbox.calls == 1
    assert any("mailbox secondary #1" in note for note in getattr(exc_info.value, "__notes__", ()))

    # Without prefetch_mailbox, mailbox closes once and repeated close is idempotent.
    solo = _Closer()
    solo_table = _make_ple_table(solo, prefetch_mailbox=None)
    solo_table.close()
    solo_table.close()
    assert solo.calls == 1


def test_ple_table_load_rollback_closes_mailbox_even_if_prefetch_close_raises(monkeypatch, tmp_path):
    """PLETable.load() rollback closes mailbox and preserves the primary load exception if prefetch close raises."""
    (tmp_path / "config.json").write_text(json.dumps({}))
    (tmp_path / "s0.safetensors").write_bytes(b"\x00" * 64)
    geometry = SimpleNamespace(
        ple_embedding_width=16,
        ple_fp8_bytes=64,
        ple_table_planes=1,
        ple_rows_per_plane=4,
    )
    manifest = SimpleNamespace(
        snapshot=tmp_path,
        geometry=geometry,
        tensors={
            f"{ple.PLE_PREFIX}.ngram_embedding.shard_0.weight": SimpleNamespace(
                shape=(4, 16), dtype="F8_E4M3", shard="s0.safetensors", offset=0, nbytes=64
            ),
        },
    )
    monkeypatch.setattr(ple, "_ple_is_fp8", lambda m: True)
    monkeypatch.setattr(ple, "table_layout", lambda m, d, raw_config=None: ({}, SimpleNamespace(caps=SimpleNamespace(head_count=2))))
    monkeypatch.setattr(ple, "_read_small", lambda m, name: torch.tensor([1.0], dtype=torch.bfloat16))
    monkeypatch.setattr(ple, "_supports_advisory_prefetch", lambda: True)

    created: dict[str, _Closer] = {}

    def _alloc(name, shape, dtype):
        closer = _Closer(fail_times=1 if name == "ple_prefetch" else 0, error=f"{name} close boom")
        closer.host_view = torch.zeros(shape, dtype=dtype)
        created[name] = closer
        return closer

    def _boom_event(*args, **kwargs):
        raise RuntimeError("event allocation boom")

    monkeypatch.setattr(torch.cuda, "Event", _boom_event)

    with pytest.raises(RuntimeError, match="event allocation boom") as exc_info:
        ple.PLETable.load(manifest, "cpu", tokens=4, host_allocator=_alloc)

    assert created["ple_prefetch"].calls == 1
    assert created["ple_requests"].calls == 1
    assert any("ple_prefetch close boom #1" in note for note in getattr(exc_info.value, "__notes__", ()))


def test_combined_ple_table_and_tether_channel_close_cleanup_and_idempotency(monkeypatch):
    """CombinedPLETable.close() always closes target when tether fails, retries only unclosed side, and preserves notes."""
    tether_side = _Closer(fail_times=1, error="tether close failed")
    target_side = _Closer()
    combined = tether.CombinedPLETable(target=target_side, tether=tether_side)

    with pytest.raises(RuntimeError, match="tether close failed #1"):
        combined.close()
    assert tether_side.calls == 1
    assert target_side.calls == 1

    combined.close()
    assert tether_side.calls == 2
    assert target_side.calls == 1

    combined.close()
    assert tether_side.calls == 2
    assert target_side.calls == 1

    # Both failing attaches secondary failure note without masking primary error.
    tether_both = _Closer(fail_times=1, error="tether primary")
    target_both = _Closer(fail_times=1, error="target secondary")
    both = tether.CombinedPLETable(target=target_both, tether=tether_both)
    with pytest.raises(RuntimeError, match="tether primary #1") as exc_info:
        both.close()
    assert tether_both.calls == 1 and target_both.calls == 1
    assert any("target secondary #1" in note for note in getattr(exc_info.value, "__notes__", ()))

    # TetherPLEChannel.close() is idempotent and allocate() rollback preserves primary exception.
    mb = _Closer()
    chan = tether.TetherPLEChannel(
        target_table=SimpleNamespace(),
        weights=torch.zeros((1,)),
        scales=None,
        hashes=torch.zeros((1,), dtype=torch.int64),
        mailbox=mb,
        ready=SimpleNamespace(),
        max_batch=1,
    )
    chan.close()
    chan.close()
    assert mb.calls == 1

    failing_mb = _Closer(fail_times=1, error="tether rollback boom")
    failing_mb.host_view = torch.zeros((9,), dtype=torch.int64)
    fake_target = SimpleNamespace(
        weights=torch.zeros((1,), dtype=torch.uint8),
        scales=None,
        layout=SimpleNamespace(caps=SimpleNamespace(head_count=2)),
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("tether event boom")))
    with pytest.raises(RuntimeError, match="tether event boom") as alloc_exc:
        tether.TetherPLEChannel.allocate(
            fake_target, max_tokens=4, max_batch=1, host_allocator=lambda n, s, d: failing_mb
        )
    assert failing_mb.calls == 1
    assert any("tether rollback boom #1" in note for note in getattr(alloc_exc.value, "__notes__", ()))
