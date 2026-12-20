# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and reference parity tests for GlobalKVTap, GlobalKVIndexState, and tree KV commit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import rebuild_manifest
from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.global_kv_index import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexBroadcast,
)
from hyperflare_recipes.components.global_kv_tap import (
    _GLOBAL_KV_TAP_EXTEND_MIN_ROWS,
    PreparedGlobalKVTap,
    dequantize_packed_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import (
    ALLOWED_GLOBAL_KV_TAP_PLACEMENTS,
    GlobalKVTapWeights,
    REQUIRED_GLOBAL_KV_TAP_SUFFIXES,
    resolve_global_kv_tap_prefix,
    resolve_manifest_global_kv_tap_config,
    validate_global_kv_tap_config,
)
from hyperflare_recipes.components.tree_kv_commit import commit_tree_global_kv_batched


def _make_tap_weights(*, dim: int = 128, num_heads: int = 2, head_dim: int = 64, q_rank: int = 32, o_rank: int = 32):
    torch.manual_seed(7)
    prefix = "mtp.2.global_kv_tap"
    tensors = {
        f"{prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        f"{prefix}.q_down.weight": (torch.randn(q_rank, dim) * 0.05).bfloat16(),
        f"{prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16),
        f"{prefix}.q_up.weight": (torch.randn(num_heads * head_dim, q_rank) * 0.05).bfloat16(),
        f"{prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32),
        f"{prefix}.o_down.weight": (torch.randn(o_rank, num_heads * head_dim) * 0.05).bfloat16(),
        f"{prefix}.o_up.weight": (torch.randn(dim, o_rank) * 0.05).bfloat16(),
    }
    return GlobalKVTapWeights.from_tensors(tensors, "cpu", prefix=prefix, head_dim=head_dim)


def test_global_kv_tap_weights_validation_and_manifest_container():
    """GlobalKVTapWeights validates shapes, rejects non-finite values, and registers with rebuild_manifest."""
    w = _make_tap_weights()
    assert w.dim == 128
    assert w.num_heads == 2
    assert w.head_dim == 64
    assert w.q_rank == 32
    assert w.o_rank == 32
    assert w.parameter_count > 0

    type_key = f"{GlobalKVTapWeights.__module__}.{GlobalKVTapWeights.__qualname__}"
    assert rebuild_manifest.CONTAINER_FIELDS[type_key] == (
        "in_norm",
        "q_down",
        "q_norm",
        "q_up",
        "attn_sink",
        "o_down",
        "o_up",
    )

    # Missing suffix rejected cleanly.
    incomplete = {f"p.{s}": torch.zeros(1) for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES[:-1]}
    with pytest.raises(KeyError, match="missing required tensors"):
        GlobalKVTapWeights.from_tensors(incomplete, "cpu", prefix="p", head_dim=64)

    # Non-finite weight rejected cleanly.
    bad = {
        "p.in_norm.weight": torch.tensor([float("nan")] * 128, dtype=torch.bfloat16),
        "p.q_down.weight": torch.zeros((32, 128), dtype=torch.bfloat16),
        "p.q_norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "p.q_up.weight": torch.zeros((128, 32), dtype=torch.bfloat16),
        "p.attn_sink": torch.zeros(2, dtype=torch.float32),
        "p.o_down.weight": torch.zeros((32, 128), dtype=torch.bfloat16),
        "p.o_up.weight": torch.zeros((128, 32), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="non-finite"):
        GlobalKVTapWeights.from_tensors(bad, "cpu", prefix="p", head_dim=64)


def test_global_kv_index_state_linear_tree_reset_and_oob_invariance():
    """GlobalKVIndexState commits terminal linear and tree-path rows while ignoring inactive and OOB rows."""
    state = GlobalKVIndexState.allocate(slots=4, device="cpu", topk=4)
    assert (state.indices == -1).all()

    selected = torch.tensor(
        [
            [10, 11, 12, 13],  # req 0 node 0
            [20, 21, 22, 23],  # req 0 node 1
            [30, 31, 32, 33],  # req 0 node 2
            [40, 41, 42, 43],  # req 1 node 0
            [50, 51, 52, 53],  # req 1 node 1
            [60, 61, 62, 63],  # req 1 node 2
        ],
        dtype=torch.int32,
    )
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        state_rows=torch.tensor([1, 3], dtype=torch.int32),
    )

    # Linear commit: req 0 commits 2 tokens (terminal = idx 1), req 1 inactive (count = 0).
    state.commit(selected, torch.tensor([2, 0], dtype=torch.int32), meta)
    assert state.indices[1].tolist() == [20, 21, 22, 23]
    assert state.indices[3].tolist() == [-1, -1, -1, -1]

    # Tree commit: req 0 follows accepted_path[0, 1] = node 2; req 1 follows accepted_path[1, 0] = node 0.
    accepted_path = torch.tensor([[0, 2, -1], [0, 1, -1]], dtype=torch.int32)
    state.commit(selected, torch.tensor([2, 1], dtype=torch.int32), meta, accepted_path=accepted_path)
    assert state.indices[1].tolist() == [30, 31, 32, 33]
    assert state.indices[3].tolist() == [40, 41, 42, 43]

    # OOB state_rows must not mutate valid slots or raise.
    oob_meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        state_rows=torch.tensor([99], dtype=torch.int32),
    )
    before = state.indices.clone()
    state.commit(selected[:3], torch.tensor([1], dtype=torch.int32), oob_meta)
    assert torch.equal(state.indices, before)

    # Reset clears all slots to -1.
    state.reset()
    assert (state.indices == -1).all()


def test_prepared_global_kv_index_broadcast_channel_selection(monkeypatch):
    """Fixed PCIe DcpAllToAll uses direct chunked all-gather; SmP2PAllGather and RoCE use PreparedBroadcast."""
    created = []

    class _FakeGather:
        def __init__(self, send_ex, recv_ex, **kw):
            created.append(("gather", tuple(send_ex.shape), tuple(recv_ex.shape)))

        def functional(self, **kw):
            return self

    class _FakeBcast:
        def __init__(self, tensors, **kw):
            created.append(("broadcast", tuple(tensors[0].shape)))

        def functional(self, **kw):
            return self

    monkeypatch.setattr(collectives, "PreparedChunkedAllGather", _FakeGather)
    monkeypatch.setattr(collectives, "PreparedBroadcast", _FakeBcast)
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p")
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, world_size=4)
    b_dcp = PreparedGlobalKVIndexBroadcast(2, 512, "cpu", runtime=dcp_rt, session=None, coordinator=None, name="idx")
    assert b_dcp._direct_gather is True
    assert b_dcp._row_words == 256
    assert b_dcp._gather_rows == 4
    assert created[-1] == ("gather", (4, 512), (4, 2048))

    for kind in ("sm_p2p", "roce"):
        rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, world_size=4, kind=kind)
        b_var = PreparedGlobalKVIndexBroadcast(2, 512, "cpu", runtime=rt, session=None, coordinator=None, name="idx")
        assert b_var._direct_gather is False
        assert created[-1] == ("broadcast", (2, 512))

    # Single-rank pass-through returns input unchanged.
    b_single = PreparedGlobalKVIndexBroadcast(2, 8, "cpu", runtime=None, session=None, coordinator=None, name="idx")
    inp = torch.arange(16, dtype=torch.int32).view(2, 8)
    assert b_single(inp) is inp


def test_prepared_global_kv_tap_cpu_forward_with_dequantized_kv_and_batched_commit_fallback():
    """PreparedGlobalKVTap runs exact sink-softmax cross-attention on CPU and batched commit returns False on CPU."""
    w = _make_tap_weights(dim=128, num_heads=2, head_dim=64, q_rank=32, o_rank=32)
    freqs = torch.zeros((32,), dtype=torch.float32)  # zero angular frequency -> identity RoPE
    latent_page = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    tap = PreparedGlobalKVTap(w, latent_page, freqs, page_size=64, rope_dim=64)

    batch, m_len, k_sel = 2, 3, 4
    hidden = torch.randn((batch * m_len, 128), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
    kv = torch.randn((batch, k_sel, 64), dtype=torch.bfloat16) * 0.2
    kv_valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.int8)

    out = tap.forward_with_dequantized_kv(hidden, positions=positions, kv=kv, kv_valid=kv_valid)
    assert out.shape == (batch * m_len, 128)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # Zero-valid KV rows still produce finite output (all attention weight goes to attn_sink).
    out_empty = tap.forward_with_dequantized_kv(
        hidden,
        positions=positions,
        kv=kv,
        kv_valid=torch.zeros_like(kv_valid),
    )
    assert torch.isfinite(out_empty).all()
    assert out_empty.abs().max().item() == 0.0

    # CPU dequantizer returns zeros & valid=0 when selected_indices are -1.
    kv_dq, valid_dq = dequantize_packed_global_kv_cpu(
        latent_page,
        page_table=torch.zeros((2, 2), dtype=torch.int32),
        selected_indices=torch.full((2, 4), -1, dtype=torch.int32),
        committed_lens=torch.tensor([10, 10], dtype=torch.int64),
    )
    assert kv_dq.shape == (2, 4, 512)
    assert (valid_dq == 0).all()

    # Batched 6-layer tree KV commit fails closed cleanly (returns False) on CPU / wrong layer counts.
    assert commit_tree_global_kv_batched([], [], torch.zeros((2,), dtype=torch.int32), None, None) is False

    # Fused small-M cap covers M=64 (extend begins at 65) and 4-lane pre-FFN preserves padded rows.
    assert _GLOBAL_KV_TAP_EXTEND_MIN_ROWS == 65
    w512 = _make_tap_weights(dim=128, num_heads=2, head_dim=512, q_rank=32, o_rank=32)
    latent_live = torch.zeros((2, 64, 288), dtype=torch.uint8)
    latent_live[0, 0, :256] = 0x33
    latent_live[0, 0, 256:288] = torch.full((32,), 0.5, dtype=torch.float8_e4m3fn).view(torch.uint8)
    tap512 = PreparedGlobalKVTap(w512, latent_live.reshape(2, 64 * 288), freqs, page_size=64, rope_dim=64)
    res4 = torch.randn((batch * m_len, 4, 128), dtype=torch.bfloat16)
    pos_with_pad = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int64)
    idx_table = torch.tensor([[-1, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    out4 = tap512.forward_pre_ffn_4lane(
        hidden,
        res4,
        positions=pos_with_pad,
        starts=torch.tensor([10, 10], dtype=torch.int64),
        page_table=torch.zeros((2, 2), dtype=torch.int32),
        index_table=idx_table,
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
    )
    assert out4.shape == res4.shape and out4.dtype == res4.dtype
    assert not torch.equal(out4[0], res4[0])
    assert torch.equal(out4[-1], res4[-1])


def test_global_kv_tap_placement_manifest_coercion_and_prefix_inference():
    """GlobalKVTap config validation, disabled-manifest short-circuit, null coercion, and prefix inference."""
    assert ALLOWED_GLOBAL_KV_TAP_PLACEMENTS == frozenset({"post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"})
    assert validate_global_kv_tap_config() == ("post_mtp2", 1, 15)
    assert validate_global_kv_tap_config(placement="pre_mtp2_ffn", index_widen_width=8, max_batch=15) == (
        "pre_mtp2_ffn",
        8,
        15,
    )
    assert validate_global_kv_tap_config(placement="pre_mtp1_ffn", index_widen_width=8, max_batch=0) == (
        "pre_mtp1_ffn",
        8,
        0,
    )
    assert validate_global_kv_tap_config(placement=None, index_widen_width=None, max_batch=None) == (
        "post_mtp2",
        1,
        15,
    )
    with pytest.raises(ValueError, match="placement"):
        validate_global_kv_tap_config(placement="invalid_place")
    for bad_widen in (0, 17, True):
        with pytest.raises(ValueError, match="index_widen_width"):
            validate_global_kv_tap_config(index_widen_width=bad_widen)
    for bad_batch in (-1, True):
        with pytest.raises(ValueError, match="max_batch"):
            validate_global_kv_tap_config(max_batch=bad_batch)

    # Disabled manifest entries short-circuit validation even when stale sibling fields are out of bounds.
    assert resolve_manifest_global_kv_tap_config(
        {"enabled": False, "placement": "invalid_stub", "index_widen_width": 0, "max_batch": -1}
    ) == (False, "post_mtp2", 1, 15, None)
    assert resolve_manifest_global_kv_tap_config(
        {"enabled": True, "placement": None, "index_widen_width": None, "max_batch": None}
    ) == (True, "post_mtp2", 1, 15, None)
    assert resolve_manifest_global_kv_tap_config(
        {"enabled": True, "prefix": "mtp.1.global_kv_tap", "placement": None, "index_widen_width": 8, "max_batch": 8}
    ) == (True, "pre_mtp1_ffn", 8, 8, "mtp.1.global_kv_tap")

    for expected_prefix in (
        "mtp.2.global_kv_tap",
        "mtp.1.global_kv_tap",
        "model.layers.mtp.2.global_kv_tap",
        "model.layers.mtp.1.global_kv_tap",
        "global_kv_tap",
    ):
        sample_keys = {f"{expected_prefix}.in_norm.weight": None}
        assert resolve_global_kv_tap_prefix(sample_keys) == expected_prefix

    # Manifest-less mtp.1.global_kv_tap tensors infer pre_mtp1_ffn in both from_tensors and load_from_loader.
    dim, num_heads, head_dim, q_rank, o_rank = 128, 2, 64, 32, 32
    mtp1_prefix = "mtp.1.global_kv_tap"
    mtp1_tensors = {
        f"{mtp1_prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_down.weight": torch.zeros((q_rank, dim), dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16),
        f"{mtp1_prefix}.q_up.weight": torch.zeros((num_heads * head_dim, q_rank), dtype=torch.bfloat16),
        f"{mtp1_prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32),
        f"{mtp1_prefix}.o_down.weight": torch.zeros((o_rank, num_heads * head_dim), dtype=torch.bfloat16),
        f"{mtp1_prefix}.o_up.weight": torch.zeros((dim, o_rank), dtype=torch.bfloat16),
    }
    w_direct = GlobalKVTapWeights.from_tensors(mtp1_tensors, "cpu", head_dim=head_dim)
    assert w_direct.placement == "pre_mtp1_ffn"
    assert w_direct.index_widen_width == 1
    assert w_direct.max_batch == 15

    class _FakeLoader:
        def __init__(self, sources):
            self._sources = sources

        def load_tensor(self, name, dtype=None):
            return self._sources[name].to(dtype=dtype)

    w_loaded = GlobalKVTapWeights.load_from_loader(_FakeLoader(mtp1_tensors), prefix=None, head_dim=head_dim)
    assert w_loaded is not None and w_loaded.placement == "pre_mtp1_ffn"


def test_global_kv_index_broadcast_fits_and_cpu_right_widening(monkeypatch):
    """Broadcast capacity checks gate B <= 8 and CPU widening handles deduplication, ties, and bypass."""
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: False)
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    rt_16k = SimpleNamespace(world_size=4, heads_per_rank=1, query_head_dim=256, max_batch_size=32)
    rt_4k = SimpleNamespace(world_size=4, heads_per_rank=1, query_head_dim=256, max_batch_size=8)
    for b in range(1, 9):
        assert PreparedGlobalKVIndexBroadcast.fits(b, 512, rt_16k) is True
    assert PreparedGlobalKVIndexBroadcast.fits(9, 512, rt_16k) is False
    assert PreparedGlobalKVIndexBroadcast.fits(2, 512, rt_4k) is True
    assert PreparedGlobalKVIndexBroadcast.fits(3, 512, rt_4k) is False
    assert PreparedGlobalKVIndexBroadcast.fits(1, 512, None) is False

    rt_roce = SimpleNamespace(kind="roce", max_gather_bytes=16384)
    assert PreparedGlobalKVIndexBroadcast.fits(8, 512, rt_roce) is True
    assert PreparedGlobalKVIndexBroadcast.fits(9, 512, rt_roce) is False

    with pytest.raises(ValueError, match="widen_width"):
        GlobalKVIndexState.allocate(slots=2, device="cpu", topk=8, widen_width=0)
    with pytest.raises(ValueError, match="widen_width"):
        GlobalKVIndexState.allocate(slots=2, device="cpu", topk=8, widen_width=17)

    # CPU right-widening: peak at 20 (score 5.0) emits [20, 21, 22], peak at 19 (score 1.0)
    # emits only [19] because 20 and 21 are already claimed, peak at 29 clamps at lim=30 -> [29].
    state = GlobalKVIndexState.allocate(slots=4, device="cpu", topk=8, widen_width=3)
    sel = torch.tensor(
        [
            [19, 20, 20, 29, -1, 35, 10, 11],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int32,
    )
    scores = torch.tensor(
        [
            [1.0, 5.0, 2.0, 4.0, 9.0, 8.0, float("nan"), -0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int32),
        starts=torch.tensor([29, 7], dtype=torch.int64),
    )
    # Request 0 has lim=30 > topk=8 (widened); request 1 has lim=8 <= topk=8 (short-context bypass).
    state.commit(sel, torch.tensor([1, 1], dtype=torch.int32), meta, scores=scores)
    assert state.indices[1].tolist() == [20, 21, 22, 29, 19, 11, 12, 13]
    assert state.indices[2].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
