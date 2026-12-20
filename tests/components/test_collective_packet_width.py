# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for collective FP32 packet-width resolution and Markov weight container registration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import rebuild_manifest
from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight


def test_fixed_channel_fp32_words_distinguishes_pcie_dcp_from_variable_transports(monkeypatch):
    """PCIe DcpAllToAll exposes exact channel width; SmP2PAllGather, RoCE, DMA, and None return None."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    roce_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="roce")
    dma_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="dma")
    odd_rt = SimpleNamespace(heads_per_rank=1, query_head_dim=3)
    zero_rt = SimpleNamespace(heads_per_rank=0, query_head_dim=128)

    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p")
    monkeypatch.setattr(collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma")

    assert collectives.fixed_channel_fp32_words(dcp_rt) == 256
    assert collectives.fixed_channel_fp32_words(sm_p2p_rt) is None
    assert collectives.fixed_channel_fp32_words(roce_rt) is None
    assert collectives.fixed_channel_fp32_words(dma_rt) is None
    assert collectives.fixed_channel_fp32_words(None) is None
    assert collectives.fixed_channel_fp32_words(odd_rt) is None
    assert collectives.fixed_channel_fp32_words(zero_rt) is None


def test_resolve_allgather_packet_words_fixed_compact_and_overflow(monkeypatch):
    """Fixed PCIe channels match exact channel width; variable transports size compactly and reject overflow."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    roce_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="roce")

    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce")
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: getattr(rt, "kind", None) == "sm_p2p")
    monkeypatch.setattr(collectives, "_dma", lambda rt: False)

    # Fixed PCIe DcpAllToAll channel always matches heads_per_rank * query_head_dim // 2 (256 words).
    assert collectives.resolve_allgather_packet_words(42, runtime=dcp_rt, compact=True) == 256
    assert collectives.resolve_allgather_packet_words(42, runtime=dcp_rt, compact=False) == 256
    assert collectives.resolve_allgather_packet_words(256, runtime=dcp_rt, compact=True) == 256
    with pytest.raises(ValueError, match="exceeding collective channel width"):
        collectives.resolve_allgather_packet_words(257, runtime=dcp_rt, compact=True)

    # Variable-width transports shrink compact single-parent packets to next power of 2 >= min_compact_words.
    for rt in (None, sm_p2p_rt, roce_rt):
        assert collectives.resolve_allgather_packet_words(42, runtime=rt, compact=True) == 64
        assert collectives.resolve_allgather_packet_words(65, runtime=rt, compact=True) == 128
        assert collectives.resolve_allgather_packet_words(129, runtime=rt, compact=True) == 256
        assert collectives.resolve_allgather_packet_words(42, runtime=rt, compact=False) == 256
        with pytest.raises(ValueError, match="exceeding packet capacity"):
            collectives.resolve_allgather_packet_words(257, runtime=rt, max_words=256, compact=True)

    with pytest.raises(ValueError, match="must be positive"):
        collectives.resolve_allgather_packet_words(0, runtime=None)
    with pytest.raises(ValueError, match="must be positive"):
        collectives.resolve_allgather_packet_words(1, runtime=None, max_words=0)


def test_row_scaled_fp8_markov_weight_is_registered_weight_container():
    """RowScaledFP8MarkovWeight registers ('values', 'scale') for rebuild_manifest traversal."""
    type_key = f"{RowScaledFP8MarkovWeight.__module__}.{RowScaledFP8MarkovWeight.__qualname__}"
    assert rebuild_manifest.CONTAINER_FIELDS[type_key] == ("values", "scale")

    weight = RowScaledFP8MarkovWeight(
        values=torch.zeros((8, 64), dtype=torch.float8_e4m3fn),
        scale=torch.ones((8,), dtype=torch.float32),
    )
    assert weight.out_features == 8
