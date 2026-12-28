# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for collective FP32 packet-width, shared-gather layout, and Markov weight registration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import rebuild_manifest
from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight


def test_fixed_channel_fp32_words_distinguishes_pcie_dcp_from_variable_transports(
    monkeypatch,
):
    """PCIe DcpAllToAll exposes exact channel width; SmP2PAllGather, RoCE, DMA, and None return None."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    roce_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="roce")
    dma_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="dma")
    odd_rt = SimpleNamespace(heads_per_rank=1, query_head_dim=3)
    zero_rt = SimpleNamespace(heads_per_rank=0, query_head_dim=128)

    monkeypatch.setattr(
        collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce"
    )
    monkeypatch.setattr(
        collectives,
        "_sm_p2p_all_gather",
        lambda rt: getattr(rt, "kind", None) == "sm_p2p",
    )
    monkeypatch.setattr(
        collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma"
    )

    assert collectives.fixed_channel_fp32_words(dcp_rt) == 256
    assert collectives.fixed_channel_fp32_words(sm_p2p_rt) is None
    assert collectives.fixed_channel_fp32_words(roce_rt) is None
    assert collectives.fixed_channel_fp32_words(dma_rt) is None
    assert collectives.fixed_channel_fp32_words(None) is None
    assert collectives.fixed_channel_fp32_words(odd_rt) is None
    assert collectives.fixed_channel_fp32_words(zero_rt) is None


def test_allgather_is_rank_major_matches_transport_layouts(monkeypatch):
    """SmP2PAllGather and DmaAllReduce use rank-major layout; DcpAllToAll, RoCE, and None use batch-major."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(kind="sm_p2p")
    roce_rt = SimpleNamespace(kind="roce")
    dma_rt = SimpleNamespace(kind="dma")

    monkeypatch.setattr(
        collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce"
    )
    monkeypatch.setattr(
        collectives,
        "_sm_p2p_all_gather",
        lambda rt: getattr(rt, "kind", None) == "sm_p2p",
    )
    monkeypatch.setattr(
        collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma"
    )

    assert collectives.allgather_is_rank_major(sm_p2p_rt) is True
    assert collectives.allgather_is_rank_major(dma_rt) is True
    assert collectives.allgather_is_rank_major(dcp_rt) is False
    assert collectives.allgather_is_rank_major(roce_rt) is False
    assert collectives.allgather_is_rank_major(None) is False


def test_resolve_allgather_packet_words_fixed_compact_and_overflow(monkeypatch):
    """Fixed PCIe channels match exact channel width; variable transports size compactly and reject overflow."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="sm_p2p")
    roce_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="roce")
    dma_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128, kind="dma")

    monkeypatch.setattr(
        collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce"
    )
    monkeypatch.setattr(
        collectives,
        "_sm_p2p_all_gather",
        lambda rt: getattr(rt, "kind", None) == "sm_p2p",
    )
    monkeypatch.setattr(
        collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma"
    )

    # Fixed PCIe DcpAllToAll channel always matches heads_per_rank * query_head_dim // 2 (256 words).
    assert (
        collectives.resolve_allgather_packet_words(42, runtime=dcp_rt, compact=True)
        == 256
    )
    assert (
        collectives.resolve_allgather_packet_words(42, runtime=dcp_rt, compact=False)
        == 256
    )
    assert (
        collectives.resolve_allgather_packet_words(256, runtime=dcp_rt, compact=True)
        == 256
    )
    with pytest.raises(ValueError, match="exceeding collective channel width"):
        collectives.resolve_allgather_packet_words(257, runtime=dcp_rt, compact=True)

    # Variable-width transports shrink compact single-parent packets to next power of 2 >= min_compact_words.
    for rt in (None, sm_p2p_rt, roce_rt, dma_rt):
        assert (
            collectives.resolve_allgather_packet_words(42, runtime=rt, compact=True)
            == 64
        )
        assert (
            collectives.resolve_allgather_packet_words(65, runtime=rt, compact=True)
            == 128
        )
        assert (
            collectives.resolve_allgather_packet_words(129, runtime=rt, compact=True)
            == 256
        )
        assert (
            collectives.resolve_allgather_packet_words(42, runtime=rt, compact=False)
            == 256
        )
        with pytest.raises(ValueError, match="exceeding packet capacity"):
            collectives.resolve_allgather_packet_words(
                257, runtime=rt, max_words=256, compact=True
            )

    with pytest.raises(ValueError, match="must be positive"):
        collectives.resolve_allgather_packet_words(0, runtime=None)
    with pytest.raises(ValueError, match="must be positive"):
        collectives.resolve_allgather_packet_words(1, runtime=None, max_words=0)


def test_resolve_shared_allgather_layout_derives_and_validates_contracts(monkeypatch):
    """resolve_shared_allgather_layout derives (packet_words, rank_major) and rejects incompatible layouts."""
    dcp_rt = SimpleNamespace(heads_per_rank=4, query_head_dim=128)
    sm_p2p_rt = SimpleNamespace(kind="sm_p2p")
    roce_rt = SimpleNamespace(kind="roce")
    dma_rt = SimpleNamespace(kind="dma")

    monkeypatch.setattr(
        collectives, "_roce", lambda rt: getattr(rt, "kind", None) == "roce"
    )
    monkeypatch.setattr(
        collectives,
        "_sm_p2p_all_gather",
        lambda rt: getattr(rt, "kind", None) == "sm_p2p",
    )
    monkeypatch.setattr(
        collectives, "_dma", lambda rt: getattr(rt, "kind", None) == "dma"
    )

    # Valid batch-major DcpAllToAll and RoCE shared gathers.
    sg_dcp = SimpleNamespace(
        output_layout=((2, 4 * 256), (4 * 256, 1), torch.float32), runtime=dcp_rt
    )
    assert collectives.resolve_shared_allgather_layout(
        sg_dcp, batch=2, world_size=4, required_words=42, runtime=dcp_rt
    ) == (256, False)

    sg_roce = SimpleNamespace(
        output_layout=((2, 4 * 64), (4 * 64, 1), torch.float32),
        roce=True,
        runtime=roce_rt,
    )
    assert collectives.resolve_shared_allgather_layout(
        sg_roce, batch=2, world_size=4, required_words=42, runtime=roce_rt
    ) == (64, False)

    # Valid rank-major SmP2PAllGather and DmaAllReduce shared gathers (both functional output_layout and .output).
    sg_sm = SimpleNamespace(
        output_layout=((4, 2, 64), (128, 64, 1), torch.float32),
        sm_p2p=True,
        runtime=sm_p2p_rt,
    )
    assert collectives.resolve_shared_allgather_layout(
        sg_sm, batch=2, world_size=4, required_words=42, runtime=sm_p2p_rt
    ) == (64, True)

    sg_dma_tensor = SimpleNamespace(
        output=torch.zeros((4, 1, 256), dtype=torch.float32), dma=True, runtime=dma_rt
    )
    assert collectives.resolve_shared_allgather_layout(
        sg_dma_tensor, batch=1, world_size=4, required_words=42, runtime=dma_rt
    ) == (256, True)

    # Reject missing layout, undersized width, wrong dtype, non-contiguous stride, and shape mismatches.
    with pytest.raises(ValueError, match="output_layout"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(), batch=2, world_size=4, required_words=42
        )
    with pytest.raises(ValueError, match="single-rank"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(
                single=True, output_layout=((2, 256), (256, 1), torch.float32)
            ),
            batch=2,
            world_size=4,
            required_words=42,
        )
    with pytest.raises(ValueError, match="smaller than required"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(
                output_layout=((4, 2, 32), (64, 32, 1), torch.float32), sm_p2p=True
            ),
            batch=2,
            world_size=4,
            required_words=42,
            runtime=sm_p2p_rt,
        )
    with pytest.raises(ValueError, match="dtype"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(output_layout=((4, 2, 64), (128, 64, 1), torch.bfloat16)),
            batch=2,
            world_size=4,
            required_words=42,
        )
    with pytest.raises(ValueError, match="contiguous"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(output_layout=((4, 2, 64), (64, 256, 1), torch.float32)),
            batch=2,
            world_size=4,
            required_words=42,
        )
    with pytest.raises(ValueError, match="incompatible with runtime"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(output_layout=((2, 4 * 64), (4 * 64, 1), torch.float32)),
            batch=2,
            world_size=4,
            required_words=42,
            runtime=sm_p2p_rt,
        )
    with pytest.raises(ValueError, match="incompatible with runtime"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(output_layout=((4, 2, 256), (512, 256, 1), torch.float32)),
            batch=2,
            world_size=4,
            required_words=42,
            runtime=roce_rt,
        )
    with pytest.raises(ValueError, match="fixed collective channel width"):
        collectives.resolve_shared_allgather_layout(
            SimpleNamespace(output_layout=((2, 4 * 64), (4 * 64, 1), torch.float32)),
            batch=2,
            world_size=4,
            required_words=42,
            runtime=dcp_rt,
        )
    with pytest.raises(ValueError, match="runtime does not match"):
        collectives.resolve_shared_allgather_layout(
            sg_sm, batch=2, world_size=4, required_words=42, runtime=dma_rt
        )
    with pytest.raises(ValueError, match="does not match"):
        collectives.resolve_shared_allgather_layout(
            sg_sm, batch=3, world_size=4, required_words=42, runtime=sm_p2p_rt
        )


def test_row_scaled_fp8_markov_weight_is_registered_weight_container():
    """RowScaledFP8MarkovWeight registers ('values', 'scale') for rebuild_manifest traversal."""
    type_key = (
        f"{RowScaledFP8MarkovWeight.__module__}.{RowScaledFP8MarkovWeight.__qualname__}"
    )
    assert rebuild_manifest.CONTAINER_FIELDS[type_key] == ("values", "scale")

    weight = RowScaledFP8MarkovWeight(
        values=torch.zeros((8, 64), dtype=torch.float8_e4m3fn),
        scale=torch.ones((8,), dtype=torch.float32),
    )
    assert weight.out_features == 8
