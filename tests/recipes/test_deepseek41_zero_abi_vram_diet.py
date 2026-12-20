# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for DeepSeek-V4.1 zero-ABI bootstrap VRAM diet hunks."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.recipes.deepseek41 import bootstrap


def test_dma_runtime_and_memop_sync_kwargs_gating() -> None:
    """_dma_runtime_kwargs and _dma_memop_sync_kwargs gate cleanly on target signature."""

    def _legacy_fn(group, device, *, max_tokens, hidden_size, ipc=None):
        pass

    class _LegacyCls:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
            pass

    class _ModernCls:
        def __init__(
            self,
            *,
            exchange_group,
            device,
            max_bytes,
            ipc=None,
            use_memop_sync: bool = False,
            sym_ag_fast_mode: int = 1,
        ):
            pass

    def _varkw_fn(*args, **kwargs):
        pass

    assert bootstrap._dma_runtime_kwargs(_legacy_fn, use_memop_sync=True, sym_ag_fast_mode=2) == {}
    assert bootstrap._dma_runtime_kwargs(_LegacyCls, use_memop_sync=True, sym_ag_fast_mode=2) == {}
    assert bootstrap._dma_memop_sync_kwargs(_LegacyCls, True) == {}

    assert bootstrap._dma_runtime_kwargs(_ModernCls, use_memop_sync=True, sym_ag_fast_mode=2) == {
        "use_memop_sync": True,
        "sym_ag_fast_mode": 2,
    }
    assert bootstrap._dma_memop_sync_kwargs(_ModernCls, False) == {"use_memop_sync": False}
    assert bootstrap._dma_runtime_kwargs(_varkw_fn, use_memop_sync=False, sym_ag_fast_mode=1) == {
        "use_memop_sync": False,
        "sym_ag_fast_mode": 1,
    }


def test_vocabulary_channels_uses_single_row_under_vp_and_trim_vocab_gather() -> None:
    """Under VP sampling + trim_vocab_gather=True, vocabulary_channels returns 1 row regardless of dspark/mtp_only."""
    policy_trim = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True)
    )
    policy_notrim = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=False, skip_draft_vocab_gather=False)
    )

    cfg_vp_non_mtp = SimpleNamespace(
        policy=policy_trim,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_non_mtp, sample_rows=64) == (1, False)

    cfg_vp_dspark = SimpleNamespace(
        policy=policy_trim,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_dspark, sample_rows=64) == (1, False)

    # Without policy, VP falls back to max(batch_capacities); with trim_vocab_gather=False, preserves sample_rows.
    cfg_vp_no_policy = SimpleNamespace(
        policy=None,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_no_policy, sample_rows=64) == (8, False)

    cfg_vp_no_trim = SimpleNamespace(
        policy=policy_notrim,
        vocabulary_parallel_sampling=True,
        dspark=False,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
    )
    assert bootstrap.vocabulary_channels(cfg_vp_no_trim, sample_rows=64) == (64, False)


def test_small_peer_slab_bytes_2mib_aligned() -> None:
    """_small_peer_slab_bytes stays 2 MiB-aligned."""
    policy = SimpleNamespace(
        memory=SimpleNamespace(trim_vocab_gather=True, skip_draft_vocab_gather=True),
        prefill=SimpleNamespace(defer_cr_mlp1_mode="off", row_shard_weights=None),
        decode=SimpleNamespace(),
    )
    cfg = SimpleNamespace(
        policy=policy,
        vocabulary_parallel_sampling=True,
        dspark=True,
        mtp_only=False,
        is_dfly2=False,
        batch_capacities=(1, 2, 4, 8),
        request_capacity=8,
        draft_block_size=8,
        decode_tokens=8,
        packed_prefill_max_tokens=128,
        row_shard_attention=False,
        prefill_chunk_size=512,
    )

    base_bytes = bootstrap._small_peer_slab_bytes(cfg, verification_samples=64, world=3)
    assert base_bytes % (2 << 20) == 0
    assert base_bytes >= (2 << 20)


def test_register_cublas_auxiliary_streams_trims_to_cublas_purposes_and_sets_skip_flag(monkeypatch) -> None:
    """_register_cublas_auxiliary_streams only registers ds41-index and dspark-context."""
    from hyperflare_recipes.components import side_streams

    requested_purposes: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        side_streams,
        "streams_on",
        lambda device, purposes: requested_purposes.append(tuple(purposes)) or ("streamA", "streamB"),
    )

    added: list[object] = []
    skip_setter_calls: list[bool] = []

    class _ModernSession:
        def add_auxiliary_streams(self, streams):
            added.append(streams)

        def set_skip_arena_aux_cublas_seed(self, flag: bool):
            skip_setter_calls.append(flag)

    policy_on = SimpleNamespace(decode=SimpleNamespace(index_side_stream=True))
    bootstrap._register_cublas_auxiliary_streams(_ModernSession(), torch.device("cpu"), policy=policy_on)
    assert requested_purposes[-1] == ("ds41-index", "dspark-context")
    assert added[-1] == ("streamA", "streamB")
    assert skip_setter_calls == [True]

    # Legacy flare 0.7.4 session lacking setter falls back to _skip_arena_aux_cublas_seed attribute.
    class _LegacySession:
        def add_auxiliary_streams(self, streams):
            added.append(streams)

    legacy = _LegacySession()
    bootstrap._register_cublas_auxiliary_streams(legacy, torch.device("cpu"), policy=policy_on)
    assert getattr(legacy, "_skip_arena_aux_cublas_seed", False) is True

    # When index_side_stream=False, skip flag is not set.
    legacy_off = _LegacySession()
    policy_off = SimpleNamespace(decode=SimpleNamespace(index_side_stream=False))
    bootstrap._register_cublas_auxiliary_streams(legacy_off, torch.device("cpu"), policy=policy_off)
    assert not hasattr(legacy_off, "_skip_arena_aux_cublas_seed")


def test_flush_examples_declaration_pools_supports_modern_and_flare_074_fallback(monkeypatch) -> None:
    """_flush_examples_declaration_pools flushes cleanly both with and without flush_declaration_pool."""

    class _FakePool:
        def __init__(self, tag: str):
            self.tag = tag
            self.pool = object()
            self.unbacked = False
            self.released = 0

        def release_backing(self):
            self.released += 1
            self.unbacked = True

    # 1. Legacy flare 0.7.4 path: flush_declaration_pool is None.
    monkeypatch.setattr(bootstrap, "flush_declaration_pool", None)
    p1 = _FakePool("p1")
    pools = [p1]
    examples: dict[object, object] = {
        ("declaration_tensor.pool_keys",): ("k1", "k2"),
        ("declaration_tensor.pool",): p1,
        ("declaration_tensor.pool_factory",): object(),
        ("declaration_tensor.pool_bytes",): 16 << 20,
        "k1": "v1",
        "k2": "v2",
        "keep": "v3",
    }

    def _new_pool():
        p = _FakePool("p2")
        pools.append(p)
        return p

    bootstrap._flush_examples_declaration_pools(examples, pools, next_pool_factory=_new_pool)
    assert "k1" not in examples and "k2" not in examples and examples["keep"] == "v3"
    assert examples[("declaration_tensor.pool_bytes",)] == 0
    assert p1.released == 1
    assert examples[("declaration_tensor.pool",)] is pools[-1]
    assert ("declaration_tensor.pool_factory",) in examples

    # Final flush drops pool_factory and releases all pools.
    bootstrap._flush_examples_declaration_pools(examples, pools)
    assert ("declaration_tensor.pool_factory",) not in examples
    assert ("declaration_tensor.pool",) not in examples
    assert pools[-1].released == 1

    # 2. Modern ignition path: delegates to flush_declaration_pool and releases prior pools.
    flush_calls: list[tuple[dict, object]] = []
    monkeypatch.setattr(
        bootstrap,
        "flush_declaration_pool",
        lambda ex, next_pool=None: flush_calls.append((ex, next_pool)),
    )
    pa = _FakePool("pa")
    pools2 = [pa]
    ex2: dict[object, object] = {}

    def _new_pool2():
        pb = _FakePool("pb")
        pools2.append(pb)
        return pb

    bootstrap._flush_examples_declaration_pools(ex2, pools2, next_pool_factory=_new_pool2)
    assert len(flush_calls) == 1 and flush_calls[0][1] is pools2[-1]
    assert pa.released == 1 and pools2[-1].released == 0

    bootstrap._flush_examples_declaration_pools(ex2, pools2)
    assert len(flush_calls) == 2 and flush_calls[1][1] is None
    assert pools2[-1].released == 1


def test_graph_instantiation_flags_and_import_isolation() -> None:
    """Graph flags return 9 (AUTO_FREE | USE_NODE_PRIORITY) and set_declaration_pool stays isolated."""
    for kind in ("prefill", "terminal_prefill", "decode", "speculative", "vision", None):
        assert bootstrap._graph_instantiation_flags_for_kind(kind) == 9

    # Verify independent import structure in bootstrap.py source.
    src = Path(inspect.getsourcefile(bootstrap)).read_text()
    tree = ast.parse(src)
    set_decl_try = None
    for node in tree.body:
        if isinstance(node, ast.Try):
            names = [
                alias.name
                for stmt in node.body
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "ignition.preparation.examples"
                for alias in stmt.names
            ]
            if "set_declaration_pool" in names:
                set_decl_try = names
                break
    assert set_decl_try == ["set_declaration_pool"], (
        f"set_declaration_pool must be imported independently of flush/retire helpers, got {set_decl_try}"
    )
