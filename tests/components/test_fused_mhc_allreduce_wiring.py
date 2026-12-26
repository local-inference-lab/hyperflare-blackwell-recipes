# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FX-tracing, and mock multi-rank 0-ULP tests for PreparedFusedMhcAllReducePostYNorm."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import (
    PendingMHCSinkhorn,
    PreparedFusedMhcAllReducePostYNorm,
    _is_roce_fused_mhc_runtime,
    link_fused_mhc_layers,
    pack_mxfp8_scale_mma,
    roce_supports_mhc_post_y_norm,
    supports_fused_mhc_allreduce,
)
from hyperflare_recipes.recipes.deepseek41 import decoder


# ---------------------------------------------------------------------------
# Mock PCIe Oneshot runtime & Lamport sentinel channel
# ---------------------------------------------------------------------------


@dataclass
class _MockOneshotState:
    rank: int
    world_size: int
    signal_ptrs: tuple[int, ...]
    eager_ptrs: tuple[tuple[int, ...], tuple[int, ...]]
    eager_tables: tuple[int, int] | None
    eager_buffer_bytes: int | None
    signal_table_address: int = 0x510000
    plain_payload_ready_region_packs: int = 64
    eager_slot: int = 0
    device_slot_selection: bool = False
    slot_bias: int = 0


class _MockOneshotExt:
    def __init__(self, state: _MockOneshotState):
        self._st = state

    def _state(self, ptr: int) -> _MockOneshotState:
        assert ptr == 1
        return self._st


class _MockOneshotChannel:
    def __init__(
        self,
        *,
        world_size: int = 4,
        rank: int = 0,
        max_size: int = 4 * 1024 * 1024,
        eager_buffer_bytes: int | None = 4 * 1024 * 1024,
        eager_tables: tuple[int, int] | None = (0x100000, 0x100080),
        plain_payload_ready_region_packs: int | None = None,
        device: torch.device | str = "cpu",
    ):
        self.world_size = world_size
        self.rank = rank
        self.max_size = max_size
        self.device = torch.device(device)
        from b12x.comm.pcie.pcie_oneshot import _SIGNAL_BYTES

        shard_bytes = eager_buffer_bytes or 0
        if plain_payload_ready_region_packs is None:
            plain_payload_ready_region_packs = shard_bytes // 16
        slot_bytes = 16 * plain_payload_ready_region_packs + world_size * shard_bytes
        self._eager_ptrs = tuple(tuple(0x10000000 + (slot * world_size + i) * slot_bytes
                                      for i in range(world_size)) for slot in range(2))
        self._state = _MockOneshotState(
            rank=rank, world_size=world_size, eager_ptrs=self._eager_ptrs,
            signal_ptrs=tuple(0x800000 + i * _SIGNAL_BYTES for i in range(world_size)),
            eager_tables=eager_tables,
            eager_buffer_bytes=eager_buffer_bytes,
            plain_payload_ready_region_packs=plain_payload_ready_region_packs,
        )
        self._ext = _MockOneshotExt(self._state)
        self._ptr = 1


class _MockPCIeAllReduceRuntime:
    def __init__(
        self,
        *,
        algorithm: str = "oneshot",
        single_channel: bool = True,
        world_size: int = 4,
        rank: int = 0,
        max_size: int = 4 * 1024 * 1024,
        eager_buffer_bytes: int | None = 4 * 1024 * 1024,
        eager_tables: tuple[int, int] | None = (0x100000, 0x100080),
        plain_payload_ready_region_packs: int | None = None,
        device: torch.device | str = "cpu",
    ):
        self.algorithm = algorithm
        self.single_channel = single_channel
        self.world_size = world_size
        self.rank = rank
        self.max_size = max_size
        self.device = torch.device(device)
        self.channel = _MockOneshotChannel(
            world_size=world_size,
            rank=rank,
            max_size=max_size,
            eager_buffer_bytes=eager_buffer_bytes,
            eager_tables=eager_tables,
            plain_payload_ready_region_packs=plain_payload_ready_region_packs,
            device=device,
        )

    def for_stream(self, stream=None, *, channel_id=None):
        return self.channel


def _mock_sentinel_params(channel, *, capturing: bool | None = None):
    state = channel._ext._state(channel._ptr)
    if state.eager_tables is None or state.eager_buffer_bytes is None:
        raise ValueError("missing eager buffers")
    if state.plain_payload_ready_region_packs <= 0:
        raise ValueError("missing Lamport sentinel storage")
    is_capturing = bool(capturing) if capturing is not None else False
    if is_capturing and not state.device_slot_selection:
        state.slot_bias = state.eager_slot & 1
        state.device_slot_selection = True
    if state.device_slot_selection:
        peer_tbl = int(state.eager_tables[0])
    else:
        slot = state.eager_slot % 2
        state.eager_slot += 1
        peer_tbl = int(state.eager_tables[slot])
    return (
        peer_tbl,
        int(state.signal_table_address),
        int(state.eager_buffer_bytes) // 16,
        int(state.plain_payload_ready_region_packs),
        bool(state.device_slot_selection),
        int(state.slot_bias) & 1 if state.device_slot_selection else 0,
    )


# ---------------------------------------------------------------------------
# Bit-exact CPU arithmetic reference matching ClusterMhcAllReducePostYNorm
# ---------------------------------------------------------------------------


def _encode_bf16_sentinel_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Encode +0.0 BF16 (0x0000) as -0.0 (0x8000), matching _encode_bf16_sentinel_word."""
    bits = tensor.contiguous().view(torch.uint16).to(torch.int32)
    encoded = torch.where(bits == 0, torch.full_like(bits, 0x8000), bits)
    return encoded.to(torch.uint16).view(torch.bfloat16)


def _canonical_allreduce_cpu(
    peer_xs: list[torch.Tensor],
    peer_addends: list[torch.Tensor] | None = None,
    *,
    reverse_order: bool = False,
) -> torch.Tensor:
    """Canonical rank-order 0..W-1 FP32 sum of BF16 payloads with single BF16 rounding seam."""
    order = range(len(peer_xs) - 1, -1, -1) if reverse_order else range(len(peer_xs))
    acc = None
    for r in order:
        val = peer_xs[r]
        if peer_addends is not None:
            # add.rn.bf16x2 rounds local + addend to BF16 before sentinel push.
            val = (val.float() + peer_addends[r].float()).to(torch.bfloat16)
        val = _encode_bf16_sentinel_cpu(val)
        vf = val.float()
        acc = vf.clone() if acc is None else (acc + vf)
    return acc.to(torch.bfloat16)


def _quantize_mxfp8_cpu(y_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact UE8M0 pow2_ceil + FP8 E4M3FN block-32 quantization matching ClusterMhcPostYNorm."""
    tokens, hidden = y_bf16.shape
    blocks = y_bf16.float().view(tokens, hidden // 32, 32)
    max_abs = blocks.abs().amax(dim=-1)
    ratio = max_abs * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = torch.where(max_abs == 0.0, torch.full_like(exponent, 127), exponent)
    scale_u8 = exponent.clamp(0, 255).to(torch.uint8)
    inv_scale = ((254 - exponent).clamp(0, 255) << 23).view(torch.float32)
    q = (blocks * inv_scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).reshape(tokens, hidden), scale_u8


def _post_y_norm_cpu(
    x_reduced: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    norm_eps: float,
    emit_mxfp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU reference for ClusterMhcPostYNorm."""
    xv = x_reduced.float()
    r = residual.float()
    p = prev_post.float()
    c = prev_comb.float()
    out_streams = []
    for s in range(4):
        stream = (
            p[:, s : s + 1] * xv
            + c[:, 0, s : s + 1] * r[:, 0, :]
            + c[:, 1, s : s + 1] * r[:, 1, :]
            + c[:, 2, s : s + 1] * r[:, 2, :]
            + c[:, 3, s : s + 1] * r[:, 3, :]
        ).to(torch.bfloat16)
        out_streams.append(stream)
    out = torch.stack(out_streams, dim=1)
    of = out.float()
    contracted = (
        pre_mix[:, 0:1] * of[:, 0, :]
        + pre_mix[:, 1:2] * of[:, 1, :]
        + pre_mix[:, 2:3] * of[:, 2, :]
        + pre_mix[:, 3:4] * of[:, 3, :]
    ).to(torch.bfloat16)
    yf = contracted.float()
    inv = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + float(norm_eps))
    w = norm_weight.float()
    y = (yf * inv * w).to(torch.bfloat16)
    if emit_mxfp8:
        av, asc = _quantize_mxfp8_cpu(y)
        return out, y, av, asc
    return out, y, None, None


def _make_mhc_weights(hidden: int, norm_dtype: torch.dtype, seed: int = 17) -> MHCWeights:
    g = torch.Generator().manual_seed(seed)
    return MHCWeights(
        fn=torch.randn((24, 4 * hidden), dtype=torch.float32, generator=g) * 0.02,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32),
        base=torch.randn((24,), dtype=torch.float32, generator=g) * 0.1,
        norm=(torch.randn((hidden,), dtype=norm_dtype, generator=g) * 0.2 + 1.0).contiguous(),
    )


def _install_mock_b12x_fused(
    monkeypatch,
    *,
    peer_state: dict,
    compiled_log: list | None = None,
    loaded_log: list | None = None,
    capturing_flag: list[bool] | None = None,
    reverse_rank_order: bool = False,
):
    """Patch b12x fused mHC-AR entry points with a deterministic CPU multi-rank emulator."""
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _split_lagged

    def fake_supports(device, max_tokens, hidden_size, norm_dtype, world_size):
        return (
            1 <= int(max_tokens) <= 32
            and int(hidden_size) in (4096, 5120, 7168)
            and norm_dtype in (torch.bfloat16, torch.float32)
            and int(world_size) in (2, 3, 4, 6, 8)
        )

    def fake_compile(
        ordinal,
        hidden,
        world_size,
        rank,
        norm_eps,
        norm_dtype,
        *,
        cluster_size=None,
        emit_mxfp8=False,
        has_addend=False,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=False,
    ):
        spec = (
            ordinal,
            hidden,
            world_size,
            rank,
            norm_eps,
            norm_dtype,
            cluster_size,
            emit_mxfp8,
            has_addend,
            device_slot_selection,
            slot_bias,
            release_dependents,
        )
        if compiled_log is not None:
            compiled_log.append(spec)

        def runner(
            peer_table_address,
            signal_table_address,
            x,
            residual,
            prev_post,
            prev_comb,
            incoming,
            norm_weight,
            out,
            y,
            *,
            shard_packs,
            payload_ready_region_packs=0,
            input_addend=None,
            a_values=None,
            a_scales=None,
            stream=None,
        ):
            assert shard_packs >= x.shape[0] * (hidden // 8)
            assert payload_ready_region_packs > 0
            if has_addend:
                assert input_addend is not None
            else:
                assert input_addend is None
            if "schedule" in peer_state:
                idx = peer_state.get("cursor", 0) % len(peer_state["schedule"])
                peer_state["cursor"] = idx + 1
                sched_xs, sched_adds = peer_state["schedule"][idx]
                peer_xs = list(sched_xs)
                peer_adds = list(sched_adds) if has_addend else None
            else:
                peer_xs = list(peer_state["xs"])
                peer_adds = list(peer_state["addends"]) if has_addend else None
            peer_xs[rank] = x
            if has_addend:
                peer_adds[rank] = input_addend
            reduced = _canonical_allreduce_cpu(
                peer_xs, peer_adds, reverse_order=reverse_rank_order
            )
            o_ref, y_ref, av_ref, asc_ref = _post_y_norm_cpu(
                reduced,
                residual,
                prev_post,
                prev_comb,
                incoming,
                norm_weight,
                norm_eps=norm_eps,
                emit_mxfp8=emit_mxfp8,
            )
            out.copy_(o_ref)
            y.copy_(y_ref)
            if emit_mxfp8:
                assert a_values is not None and a_scales is not None
                a_values.copy_(av_ref)
                a_scales.copy_(asc_ref)
            peer_state.setdefault("calls", []).append(
                {
                    "peer_table_address": peer_table_address,
                    "signal_table_address": signal_table_address,
                    "device_slot_selection": device_slot_selection,
                    "slot_bias": slot_bias,
                    "has_addend": has_addend,
                    "emit_mxfp8": emit_mxfp8,
                    "release_dependents": release_dependents,
                    "cluster_size": cluster_size,
                    "hidden": hidden,
                    "tokens": int(residual.shape[0]),
                }
            )

        runner._spec = spec
        return runner

    def fake_params(channel, *, capturing=None):
        cap = (
            capturing_flag[0]
            if (capturing is None and capturing_flag is not None)
            else capturing
        )
        return _mock_sentinel_params(channel, capturing=cap)

    def fake_load(obj):
        if loaded_log is not None:
            loaded_log.append(getattr(obj, "_spec", obj))

    monkeypatch.setattr(_split_lagged, "supports_cluster_allreduce_post_y_norm", fake_supports, raising=False)
    monkeypatch.setattr(_split_lagged, "compile_cluster_allreduce_post_y_norm", fake_compile, raising=False)
    monkeypatch.setattr(_split_lagged, "oneshot_channel_sentinel_params", fake_params, raising=False)
    monkeypatch.setattr(compile_plan, "load_programs", fake_load)


# ---------------------------------------------------------------------------
# 1. Eligibility & Backwards-Compatible Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 8, 12, 16, 32])
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_fits_accepts_supported_single_channel_oneshot_geometries(
    monkeypatch, hidden, tokens, world_size, norm_dtype
):
    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    runtime = _MockPCIeAllReduceRuntime(world_size=world_size)
    assert supports_fused_mhc_allreduce(runtime, tokens, hidden, norm_dtype) is True
    assert PreparedFusedMhcAllReducePostYNorm.fits(runtime, tokens, hidden, norm_dtype) is True
    # Direct channel object also accepted
    assert PreparedFusedMhcAllReducePostYNorm.fits(runtime.channel, tokens, hidden, norm_dtype) is True


@pytest.mark.parametrize("world", [2, 4])
def test_sentinel_storage_requires_disjoint_byte_ranges(monkeypatch, world):
    from b12x.comm.pcie.pcie_oneshot import _SIGNAL_BYTES

    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    runtime = _MockPCIeAllReduceRuntime(world_size=world, max_size=5120 * 2)
    channel = runtime.channel
    state = channel._state
    first, second = state.eager_ptrs
    slot_bytes = state.eager_buffer_bytes * (world + 1)
    assert first[-1] + slot_bytes == second[0]

    def fits():
        return supports_fused_mhc_allreduce(runtime, 1, 5120, torch.bfloat16)

    # Exactly adjacent slots and signal regions are valid in either address order.
    signals = tuple(second[-1] + slot_bytes + i * _SIGNAL_BYTES for i in range(world))
    state.signal_ptrs = signals
    assert fits()
    for ptr in (first[0] + 64, first[-1] + slot_bytes - 16, second[1] - 64, (1 << 64) - 16):
        channel._eager_ptrs = state.eager_ptrs = (first, (ptr, *second[1:]))
        assert not fits()
    channel._eager_ptrs = state.eager_ptrs = (second, first)
    assert fits()
    for ptr in (first[0] - _SIGNAL_BYTES + 16, first[0] + 64, second[-1] + slot_bytes - 16,
                signals[1] - 64, state.eager_tables[0] + 16, (1 << 64) - 16):
        state.signal_ptrs = (ptr, *signals[1:])
        assert not fits()
    assert state.eager_slot == 0


@pytest.mark.parametrize("world", [2, 4])
def test_fits_requires_consistent_rank_world_and_live_slots(monkeypatch, world):
    from b12x.norm.mhc import _split_lagged

    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(_split_lagged, "_available_sm_count", lambda *args, **kwargs: 188)
    monkeypatch.setattr(_split_lagged, "_device_sm_count", lambda _: 188)
    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=world - 1, device="cuda:0")
    state = runtime.channel._state

    def fits():
        return PreparedFusedMhcAllReducePostYNorm.fits(
            runtime, 32, 5120, torch.bfloat16, device=torch.device("cuda:0")
        )

    assert fits()
    for owner, field, value in (
        (runtime, "rank", world),
        (runtime.channel, "rank", 0),
        (state, "rank", 0),
        (runtime, "world_size", 3),
        (runtime, "single_channel", False),
        (runtime.channel, "_eager_ptrs", None),
        (state, "eager_ptrs", None),
        (state, "signal_table_address", 0),
        (state, "signal_ptrs", (0,) * world),
        (state, "eager_tables", (0x100000, 0)),
        (state, "eager_tables", (0x100000, 0x100090)),
        (state, "eager_buffer_bytes", 32 * 5120 * 2 + 8),
        (state, "plain_payload_ready_region_packs", 0),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, field, value)
            assert not fits(), field
    assert state.eager_slot == 0


@pytest.mark.parametrize("name", ["_POINTER_TABLE_BYTES", "_SIGNAL_BYTES"])
def test_fits_rejects_unknown_oneshot_storage_layout(monkeypatch, name):
    from b12x.comm.pcie import pcie_oneshot

    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    runtime = _MockPCIeAllReduceRuntime()
    monkeypatch.delattr(pcie_oneshot, name)
    assert not supports_fused_mhc_allreduce(runtime, 8, 5120, torch.bfloat16)
    assert runtime.channel._state.eager_slot == 0


def test_fits_rejects_base_b12x_missing_symbols(monkeypatch):
    from b12x.norm import mhc as _split_lagged

    runtime = _MockPCIeAllReduceRuntime()
    for attr in (
        "supports_cluster_allreduce_post_y_norm",
        "compile_cluster_allreduce_post_y_norm",
        "oneshot_channel_sentinel_params",
    ):
        with monkeypatch.context() as mp:
            mp.setattr(_split_lagged, attr, None, raising=False)
            assert supports_fused_mhc_allreduce(runtime, 8, 5120, torch.bfloat16) is False


def test_fits_rejects_roce_dma_hierarchical_multichannel_and_invalid_shapes(monkeypatch):
    from b12x.comm import pcie
    from ignition.components import roce

    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})

    assert supports_fused_mhc_allreduce(None, 8, 5120, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(object(), 8, 5120, torch.bfloat16) is False

    roce_rt = object.__new__(roce.AllReduce)
    assert supports_fused_mhc_allreduce(roce_rt, 8, 5120, torch.bfloat16) is False

    dma_rt = object.__new__(pcie.DmaAllReduce)
    assert supports_fused_mhc_allreduce(dma_rt, 8, 5120, torch.bfloat16) is False

    hier_rt = _MockPCIeAllReduceRuntime(algorithm="hierarchical", world_size=16)
    assert supports_fused_mhc_allreduce(hier_rt, 8, 5120, torch.bfloat16) is False

    multi_ch = _MockPCIeAllReduceRuntime(single_channel=False)
    assert supports_fused_mhc_allreduce(multi_ch, 8, 5120, torch.bfloat16) is False

    no_sentinel = _MockPCIeAllReduceRuntime(plain_payload_ready_region_packs=0)
    assert supports_fused_mhc_allreduce(no_sentinel, 8, 5120, torch.bfloat16) is False

    no_eager = _MockPCIeAllReduceRuntime(eager_tables=None)
    assert supports_fused_mhc_allreduce(no_eager, 8, 5120, torch.bfloat16) is False

    small_cap = _MockPCIeAllReduceRuntime(max_size=8 * 5120 * 2, eager_buffer_bytes=8 * 5120 * 2)
    assert supports_fused_mhc_allreduce(small_cap, 8, 5120, torch.bfloat16) is True
    assert supports_fused_mhc_allreduce(small_cap, 9, 5120, torch.bfloat16) is False

    good_rt = _MockPCIeAllReduceRuntime()
    assert supports_fused_mhc_allreduce(good_rt, 0, 5120, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(good_rt, 33, 5120, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(good_rt, 64, 5120, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(good_rt, 128, 5120, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(good_rt, 8, 3072, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(good_rt, 8, 5120, torch.float16) is False

    tp1_rt = _MockPCIeAllReduceRuntime(world_size=1)
    assert supports_fused_mhc_allreduce(tp1_rt, 8, 5120, torch.bfloat16) is False


# ---------------------------------------------------------------------------
# 2. Finalization, Lamport Epoch/Slot Tracking, and MXFP8 Scale Swizzle
# ---------------------------------------------------------------------------


def test_finalize_precompiles_all_slot_phases_and_tracks_live_epoch(monkeypatch):
    from b12x.moe import fused_moe as _binding_ops

    compiled_log: list = []
    loaded_log: list = []
    capturing = [False]
    tokens, hidden, world = 16, 5120, 4
    g = torch.Generator().manual_seed(11)
    peer_xs = [torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) for _ in range(world)]
    peer_state = {"xs": peer_xs, "addends": []}
    _install_mock_b12x_fused(
        monkeypatch,
        peer_state=peer_state,
        compiled_log=compiled_log,
        loaded_log=loaded_log,
        capturing_flag=capturing,
    )
    monkeypatch.setattr(_binding_ops, "supports_prequant_mxfp8", lambda plan, m: True)

    finalizers = []
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: finalizers.append(fn),
    )

    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
    weights = _make_mhc_weights(hidden, torch.bfloat16)
    res = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g)
    pp = torch.rand((tokens, 4), dtype=torch.float32, generator=g)
    pc = torch.softmax(torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1)
    pm = torch.softmax(torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1)

    fused = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], res, pp, pc),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=False,
        release_dependents=True,
        experts=SimpleNamespace(plan=object(), integrated_routing=False),
    ).functional(session=object())
    assert len(finalizers) == 1
    finalizers[0]()

    from hyperflare_recipes.components.mhc_overlap import _allreduce_cluster_size_for_tokens

    assert fused.emit_mxfp8 is True
    assert len(compiled_log) == 3
    assert len(loaded_log) == 3
    phases = [(spec[9], spec[10]) for spec in compiled_log]
    assert phases == [(False, 0), (True, 0), (True, 1)]
    expected_cs = _allreduce_cluster_size_for_tokens(tokens)
    assert all(spec[6] == expected_cs and spec[7] is True and spec[11] is True for spec in compiled_log)

    # 1 warmup call advances eager_slot 0 -> 1 (odd phase!)
    fused(peer_xs[0], res, pp, pc, pre_mix=pm)
    assert runtime.channel._state.eager_slot == 1
    assert peer_state["calls"][-1]["device_slot_selection"] is False
    assert peer_state["calls"][-1]["peer_table_address"] == 0x100000

    # Entering graph capture freezes slot_bias = 1 and reuses precompiled (True, 1) with 0 recompiles!
    capturing[0] = True
    fused(peer_xs[0], res, pp, pc, pre_mix=pm)
    assert len(compiled_log) == 3
    assert peer_state["calls"][-1]["device_slot_selection"] is True
    assert peer_state["calls"][-1]["slot_bias"] == 1
    assert peer_state["calls"][-1]["peer_table_address"] == 0x100000


@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("tokens", [1, 8, 12, 16, 32])
def test_pack_mxfp8_scale_mma_layout_and_neutral_padding(hidden, tokens):
    scale_rows = torch.randint(110, 140, (tokens, hidden // 32), dtype=torch.uint8)
    mma = pack_mxfp8_scale_mma(scale_rows, hidden)
    assert mma.shape == (1, 1, hidden // 128, 32, 4, 4)
    assert mma.dtype == torch.uint8
    # Unswizzle and check exact active rows + neutral 127 padding rows
    recovered = (
        mma.view(1, hidden // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(128, hidden // 32)
    )
    assert torch.equal(recovered[:tokens], scale_rows)
    assert torch.all(recovered[tokens:] == 127)


# ---------------------------------------------------------------------------
# 3. 0-ULP Bit-Exact Multi-Rank Parity + make_fx Tracing + Negative Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("tokens", [1, 8, 12, 16, 32])
@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("emit_mxfp8", [False, True])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_zero_ulp_parity_and_make_fx_tracing(
    monkeypatch, hidden, tokens, has_addend, emit_mxfp8, norm_dtype
):
    world = 4
    g = torch.Generator().manual_seed(1000 + hidden + tokens * 7 + int(has_addend) * 31 + int(emit_mxfp8) * 61)
    peer_xs = [
        (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        for _ in range(world)
    ]
    # Inject adversarial +0.0 / -0.0 lanes to exercise Lamport sentinel encoding
    peer_xs[0][0, :16] = 0.0
    peer_xs[1][0, :8] = -0.0
    peer_addends = (
        [
            (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()
            for _ in range(world)
        ]
        if has_addend
        else None
    )
    if peer_addends is not None:
        peer_addends[0][0, :8] = 0.0
        peer_addends[2][0, 8:16] = -peer_xs[2][0, 8:16]

    residual = (torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
    prev_post = torch.rand((tokens, 4), dtype=torch.float32, generator=g).contiguous()
    prev_comb = torch.softmax(
        torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1
    ).contiguous()
    pre_mix = torch.softmax(
        torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1
    ).contiguous()
    weights = _make_mhc_weights(hidden, norm_dtype, seed=hidden + tokens)

    peer_state = {"xs": peer_xs, "addends": peer_addends or []}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )

    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=2)
    fused = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[2], residual, prev_post, prev_comb),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=has_addend,
        emit_mxfp8=emit_mxfp8,
        release_dependents=True,
    ).functional(session=object())
    fused._finalize()

    # Reference: standalone OneshotAllReduce + ClusterMhcPostYNorm
    reduced_ref = _canonical_allreduce_cpu(peer_xs, peer_addends)
    out_ref, y_ref, av_ref, asc_ref = _post_y_norm_cpu(
        reduced_ref,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        weights.norm,
        norm_eps=1e-6,
        emit_mxfp8=emit_mxfp8,
    )

    # Eager call via custom op
    dep = torch.zeros(1, dtype=torch.float32)
    out, y, av, asc = fused(
        peer_xs[2],
        residual,
        prev_post,
        prev_comb,
        pre_mix=pre_mix,
        input_addend=None if not has_addend else peer_addends[2],
        dependencies=(dep,),
    )
    assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))
    if emit_mxfp8:
        assert av is not None and asc is not None
        assert torch.equal(av, av_ref)
        assert torch.equal(asc, asc_ref)
    else:
        assert av is None and asc is None

    # Clean make_fx tracing on representative shapes
    if tokens in (1, 16, 32) and norm_dtype == torch.bfloat16:
        if has_addend:
            def traced_fn(x_, add_, res_, pp_, pc_, pm_):
                o_, y_, av_, asc_ = fused(
                    x_, res_, pp_, pc_, pre_mix=pm_, input_addend=add_, dependencies=(pm_,)
                )
                return (o_, y_, av_, asc_) if emit_mxfp8 else (o_, y_)

            gm = make_fx(traced_fn)(peer_xs[2], peer_addends[2], residual, prev_post, prev_comb, pre_mix)
            res_fx = gm(peer_xs[2], peer_addends[2], residual, prev_post, prev_comb, pre_mix)
        else:
            def traced_fn(x_, res_, pp_, pc_, pm_):
                o_, y_, av_, asc_ = fused(
                    x_, res_, pp_, pc_, pre_mix=pm_, dependencies=(pm_,)
                )
                return (o_, y_, av_, asc_) if emit_mxfp8 else (o_, y_)

            gm = make_fx(traced_fn)(peer_xs[2], residual, prev_post, prev_comb, pre_mix)
            res_fx = gm(peer_xs[2], residual, prev_post, prev_comb, pre_mix)

        op_nodes = [
            n for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default
        ]
        assert len(op_nodes) == 1
        assert torch.equal(res_fx[0].view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(res_fx[1].view(torch.uint16), y_ref.view(torch.uint16))
        if emit_mxfp8:
            assert torch.equal(res_fx[2], av_ref)
            assert torch.equal(res_fx[3], asc_ref)


def test_negative_sensitivity_catches_noncanonical_order_addend_and_pre_mix(monkeypatch):
    tokens, hidden, world = 8, 5120, 4
    g = torch.Generator().manual_seed(909)
    # Construct values across FP32's 24-bit mantissa boundary (2^24 = 16777216.0, exact in BF16)
    # so rank-order 0->1->2->3 vs 3->2->1->0 produces a real IEEE-754 rounding difference:
    # forward: (((2^24 + 0.5) - 2^24) + 0.5) = 0.5; reverse: (((0.5 - 2^24) + 0.5) + 2^24) = 0.0!
    peer_xs = [
        torch.full((tokens, hidden), 16777216.0, dtype=torch.bfloat16),
        torch.full((tokens, hidden), 0.5, dtype=torch.bfloat16),
        torch.full((tokens, hidden), -16777216.0, dtype=torch.bfloat16),
        torch.full((tokens, hidden), 0.5, dtype=torch.bfloat16),
    ]
    peer_addends = [
        torch.zeros((tokens, hidden), dtype=torch.bfloat16) for _ in range(world)
    ]
    residual = (torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
    prev_post = torch.rand((tokens, 4), dtype=torch.float32, generator=g).contiguous()
    prev_comb = torch.softmax(torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()
    pre_mix = torch.softmax(torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()
    weights = _make_mhc_weights(hidden, torch.bfloat16, seed=909)

    reduced_canon = _canonical_allreduce_cpu(peer_xs, peer_addends, reverse_order=False)
    out_ref, y_ref, av_ref, asc_ref = _post_y_norm_cpu(
        reduced_canon, residual, prev_post, prev_comb, pre_mix, weights.norm, norm_eps=1e-6, emit_mxfp8=True
    )

    # 1. Reversed rank summation order must fail bit-exact parity
    peer_state = {"xs": peer_xs, "addends": peer_addends}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state, reverse_rank_order=True)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )
    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
    fused_rev = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], residual, prev_post, prev_comb),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=True,
        emit_mxfp8=True,
    ).functional()
    fused_rev._finalize()
    out_rev, y_rev, _, _ = fused_rev(
        peer_xs[0], residual, prev_post, prev_comb, pre_mix=pre_mix, input_addend=peer_addends[0]
    )
    assert not torch.equal(out_rev.view(torch.uint16), out_ref.view(torch.uint16))

    # 2. Wrong pre_mix must fail bit-exact y/MXFP8 parity
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state, reverse_rank_order=False)
    fused_ok = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], residual, prev_post, prev_comb),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=True,
        emit_mxfp8=True,
    ).functional()
    fused_ok._finalize()
    wrong_pre_mix = pre_mix.roll(1, dims=-1)
    _, y_wrong, av_wrong, asc_wrong = fused_ok(
        peer_xs[0], residual, prev_post, prev_comb, pre_mix=wrong_pre_mix, input_addend=peer_addends[0]
    )
    assert not torch.equal(y_wrong.view(torch.uint16), y_ref.view(torch.uint16))
    assert not torch.equal(av_wrong, av_ref)

    # 3. Missing or unexpected input_addend raises ValueError explicitly
    with pytest.raises(ValueError, match="requires input_addend"):
        fused_ok(peer_xs[0], residual, prev_post, prev_comb, pre_mix=pre_mix)

    fused_no_add = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], residual, prev_post, prev_comb),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=False,
        emit_mxfp8=False,
    ).functional()
    with pytest.raises(ValueError, match="does not accept input_addend"):
        fused_no_add(
            peer_xs[0], residual, prev_post, prev_comb, pre_mix=pre_mix, input_addend=peer_addends[0]
        )


# ---------------------------------------------------------------------------
# 4. DeepSeek-V4.1 PreparedLayer + Multi-Layer Linking + End-to-End Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 8, 16, 32, 33, 64, 128])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("carry", [False, True])
def test_deepseek41_layer_fused_mhc_ar_activation_and_fallback(monkeypatch, rows, mode, carry):
    from b12x.norm import mhc as _split_lagged

    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    monkeypatch.setattr(
        _split_lagged,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= 128,
    )

    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    ar_names = []
    split_compile_flags = []

    class Component:
        plan = object()

        def __init__(self, runtime=None):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    def make_ar(*args, **kwargs):
        ar_names.append(kwargs.get("name"))
        return Component(runtime=kwargs.get("runtime"))

    def make_split(*args, **kwargs):
        split_compile_flags.append(kwargs.get("compile_post_y", True))
        return Component()

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "ConcurrentSharedExpert",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "PreparedAllReduce", make_ar)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", make_split)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda *a, **kw: None,
    )

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual_weights = {
        "hc_attn_fn": torch.empty((24, 4 * 5120), dtype=torch.float32, device="meta"),
        "hc_attn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_attn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "attn_norm.weight": torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
        "hc_ffn_fn": torch.empty((24, 4 * 5120), dtype=torch.float32, device="meta"),
        "hc_ffn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_ffn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "ffn_norm.weight": torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    runtime = _MockPCIeAllReduceRuntime(world_size=4, rank=0, device="meta")
    layer = decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4),
        mode=mode,
        runtime=runtime,
        coordinator=None,
        session=object(),
        name="layer3",
        workspace=FakeArena(),
        carry=carry,
        defer_post=True,
    )

    expect_split = mode in ("decode", "verify", "draft") and rows <= 128
    expect_fused = expect_split and rows <= 32
    assert layer.split_mhc is expect_split
    assert (layer.ffn_fused_mhc is not None) is expect_fused
    assert (layer.attn_fused_mhc is not None) is (expect_fused and carry)
    if expect_fused:
        # attention_reduce is replaced by ffn_fused_mhc and preserves .runtime for CatalogLayerFixture
        assert layer.attention_reduce is layer.ffn_fused_mhc
        assert layer.attention_reduce.runtime is runtime
        assert "layer3.attention_reduce" not in ar_names
        assert "layer3.mlp_reduce" in ar_names
        # attention_hc compiles post_y (fallback for 4-tuple callers); ffn_hc skips unused post_y
        assert split_compile_flags == [True, False]
    else:
        assert "layer3.attention_reduce" in ar_names
        assert "layer3.mlp_reduce" in ar_names


def test_link_fused_mhc_layers_respects_engram_post_and_runtime_boundaries():
    rt_a = object()
    rt_b = object()

    def fake_layer(*, split=True, post=None, carry=True, engram=None, has_attn_fused=True, rt=rt_a):
        return SimpleNamespace(
            split_mhc=split,
            post=post,
            carry=carry,
            engram=engram,
            attn_fused_mhc=SimpleNamespace(runtime=rt) if has_attn_fused else None,
            fused_mhc_runtime=rt,
            defer_mlp_reduce=False,
        )

    layers = [
        fake_layer(carry=False, has_attn_fused=False, post=None, rt=rt_a),  # L0 -> L1 (links!)
        fake_layer(carry=True, has_attn_fused=True, post=object(), rt=rt_a),  # L1 has post -> L2 (no link)
        fake_layer(carry=False, engram=object(), has_attn_fused=False, post=None, rt=rt_a),  # L2 -> L3 (links!)
        fake_layer(carry=True, has_attn_fused=True, post=None, rt=rt_a),  # L3 -> L4 (different runtime -> no link)
        fake_layer(carry=True, has_attn_fused=True, post=object(), rt=rt_b),  # L4 final
    ]
    decoder._link_fused_mhc_layers(layers)
    assert [layer.defer_mlp_reduce for layer in layers] == [True, False, True, False, False]


def test_multilayer_deepseek41_fused_vs_unfused_zero_ulp_parity_and_fx(monkeypatch):
    """Run a 3-layer lagged-mHC chain (L0 -> L1 -> L2) and assert 0-ULP parity vs unfused."""
    tokens, hidden, world, rank = 8, 5120, 4, 1
    g = torch.Generator().manual_seed(2026)

    # Shared multi-rank peer delta tensors injected for every attention and FFN sublayer.
    peer_state = {"xs": [], "addends": []}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )

    layer_weights = [
        (
            _make_mhc_weights(hidden, torch.bfloat16, seed=10 + 2 * i),
            _make_mhc_weights(hidden, torch.bfloat16, seed=11 + 2 * i),
        )
        for i in range(3)
    ]
    # Deterministic per-rank deltas for attention output, routed output, and shared output per layer.
    attn_deltas = [
        [
            (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.05).contiguous()
            for _ in range(world)
        ]
        for _ in range(3)
    ]
    routed_deltas = [
        [
            (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.05).contiguous()
            for _ in range(world)
        ]
        for _ in range(3)
    ]
    shared_deltas = [
        [
            (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.03).contiguous()
            for _ in range(world)
        ]
        for _ in range(3)
    ]

    def _mock_sinkhorn(residual_out: torch.Tensor, scale: float):
        # Deterministic FP32 coefficients derived strictly from residual_out.
        base = residual_out.float().mean(dim=-1)
        pre_out = torch.softmax(base * scale, dim=-1).contiguous()
        post_out = (2.0 * torch.sigmoid(base * (scale + 0.1))).contiguous()
        comb_logits = (base[:, :, None] + base[:, None, :]) * 0.25
        comb_out = torch.softmax(comb_logits, dim=-1).contiguous()
        return pre_out, post_out, comb_out

    class _MockSplitHC:
        def __init__(self, weights: MHCWeights, pre_only: bool, sink_scale: float):
            self.weights = weights
            self.pre_only = pre_only
            self.sink_scale = sink_scale

        def post_y_norm(self, *inputs, pre_mix):
            if self.pre_only:
                (res,) = inputs
                of = res.float()
                contracted = (
                    pre_mix[:, 0:1] * of[:, 0, :]
                    + pre_mix[:, 1:2] * of[:, 1, :]
                    + pre_mix[:, 2:3] * of[:, 2, :]
                    + pre_mix[:, 3:4] * of[:, 3, :]
                ).to(torch.bfloat16)
                yf = contracted.float()
                inv = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-6)
                y = (yf * inv * self.weights.norm.float()).to(torch.bfloat16)
                return res.clone(), y, None, None
            x, res, pp, pc = inputs
            return _post_y_norm_cpu(
                x, res, pp, pc, pre_mix, self.weights.norm, norm_eps=1e-6, emit_mxfp8=True
            )

        def start_sinkhorn(self, residual_out, trigger, trigger2=None, *, anchors=()):
            pre_out, post_out, comb_out = _mock_sinkhorn(residual_out, self.sink_scale)
            return PendingMHCSinkhorn(
                residual_out,
                torch.empty(1, dtype=torch.float32),
                pre_out,
                post_out,
                comb_out,
            )

        def finish_sinkhorn(self, pending, dependency):
            return pending.post_out, pending.comb_out, pending.pre_out

    def _build_chain(*, fused: bool):
        runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=rank)
        layers = []
        for idx in range(3):
            attn_w, ffn_w = layer_weights[idx]
            carry = idx > 0
            defer_post = idx < 2
            layer = object.__new__(decoder.PreparedLayer)
            layer.engram = None
            layer.concurrent_shared = None
            layer.has_image_mask = False
            layer.row_shard_dma = False
            layer.pipelined_attn = None
            layer.pipelined_attn_hc = False
            layer.pipelined_ffn = False
            layer.split_mhc = True
            layer.carry = carry
            layer.defer_mlp_reduce = False
            layer.fused_mhc_runtime = runtime if fused else None
            layer.attention_hc = _MockSplitHC(attn_w, pre_only=not carry, sink_scale=0.3 + 0.1 * idx)
            layer.ffn_hc = _MockSplitHC(ffn_w, pre_only=False, sink_scale=0.5 + 0.1 * idx)

            dummy_x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
            dummy_res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
            dummy_pp = torch.ones((tokens, 4), dtype=torch.float32)
            dummy_pc = torch.eye(4, dtype=torch.float32).expand(tokens, 4, 4).contiguous()

            if fused and carry:
                layer.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    (dummy_x, dummy_res, dummy_pp, dummy_pc),
                    attn_w,
                    runtime=runtime,
                    session=object(),
                    norm_eps=1e-6,
                    has_addend=True,
                    emit_mxfp8=False,
                    release_dependents=True,
                ).functional()
                layer.attn_fused_mhc._finalize()
            else:
                layer.attn_fused_mhc = None

            if fused:
                layer.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    (dummy_x, dummy_res, dummy_pp, dummy_pc),
                    ffn_w,
                    runtime=runtime,
                    session=object(),
                    norm_eps=1e-6,
                    has_addend=False,
                    emit_mxfp8=True,
                    release_dependents=True,
                ).functional()
                layer.ffn_fused_mhc._finalize()
                layer.attention_reduce = layer.ffn_fused_mhc
            else:
                layer.ffn_fused_mhc = None

                def _unfused_attn_ar(src, *, dependencies=(), _idx=idx):
                    peer_xs = list(attn_deltas[_idx])
                    peer_xs[rank] = src
                    return _canonical_allreduce_cpu(peer_xs)

                layer.attention_reduce = _unfused_attn_ar

            def _attn_call(norm, metadata, selection, *, _idx=idx, _layer=layer, **kwargs):
                # Inject peer attention outputs right before collective
                peer_state["xs"] = list(attn_deltas[_idx])
                peer_state["addends"] = []
                _layer._last_attn_norm = norm
                out = (norm * 0.5 + attn_deltas[_idx][rank]).to(torch.bfloat16)
                return out, None, selection

            layer.attention = _attn_call
            layer.router_projection = lambda norm: norm[:, :8].float()

            def _router_call(logits, image_mask=None, *, _layer=layer):
                ids = logits.topk(2, dim=-1).indices.to(torch.int32)
                _layer._last_router_ids = ids
                return SimpleNamespace(
                    ids=ids,
                    weights=torch.softmax(logits.topk(2, dim=-1).values, dim=-1),
                    selected_logits=logits[:, :2],
                )

            layer.router = _router_call

            def _experts(
                norm,
                ids,
                weights_t,
                *,
                prequant_a_values=None,
                prequant_a_scales=None,
                _idx=idx,
                **kwargs,
            ):
                assert prequant_a_values is not None and prequant_a_scales is not None
                # Use both norm and prequant values deterministically so MXFP8 parity affects output!
                q_bias = prequant_a_values.to(torch.float32).mean(dim=-1, keepdim=True) * 1e-4
                return (norm * 0.25 + q_bias + routed_deltas[_idx][rank]).to(torch.bfloat16)

            layer.experts = _experts

            def _shared(norm, *, _idx=idx):
                peer_state["xs"] = list(routed_deltas[_idx])
                peer_state["addends"] = list(shared_deltas[_idx])
                return (norm * 0.125 + shared_deltas[_idx][rank]).to(torch.bfloat16)

            layer.shared = _shared

            class _UnfusedMlpAR:
                fused_addend = True

                def __init__(self, _idx):
                    self._idx = _idx

                def __call__(self, src, *, addend=None, dependencies=()):
                    peer_xs = list(routed_deltas[self._idx])
                    peer_xs[rank] = src
                    peer_adds = list(shared_deltas[self._idx])
                    peer_adds[rank] = addend
                    return _canonical_allreduce_cpu(peer_xs, peer_adds)

            layer.mlp_reduce = _UnfusedMlpAR(idx)
            if defer_post:
                layer.post = None
            else:
                def _post(x, res, pp, pc):
                    o, _, _, _ = _post_y_norm_cpu(
                        x, res, pp, pc,
                        torch.ones((tokens, 4), dtype=torch.float32),
                        torch.ones((hidden,), dtype=torch.bfloat16),
                        norm_eps=1e-6,
                        emit_mxfp8=False,
                    )
                    return o

                layer.post = _post
            layers.append(layer)
        if fused:
            decoder._link_fused_mhc_layers(layers)
        return layers

    unfused_layers = _build_chain(fused=False)
    fused_layers = _build_chain(fused=True)
    assert [layer.defer_mlp_reduce for layer in fused_layers] == [True, True, False]

    init_res = (torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.3).contiguous()
    init_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    init_mix[:, 0] = 1.0
    selection = (torch.zeros((tokens, 1), dtype=torch.int32), None, None)

    def _run_chain(layers, res0, mix0):
        incoming = (res0,)
        pre_mix = mix0
        sel = selection
        norms = []
        rids = []
        for layer in layers:
            incoming, pre_mix, _, sel = layer(incoming, pre_mix, None, None, sel)
            norms.append(layer._last_attn_norm)
            rids.append(layer._last_router_ids)
        return incoming[0], pre_mix, *norms, *rids

    # Deterministic per-sublayer schedule for the 5 fused calls (L0.attn, L0.mlp, L1.attn, L1.mlp, L2.attn)
    # so both eager execution and replayed make_fx graphs receive identical peer payloads.
    peer_state["schedule"] = [
        (attn_deltas[0], []),
        (routed_deltas[0], shared_deltas[0]),
        (attn_deltas[1], []),
        (routed_deltas[1], shared_deltas[1]),
        (attn_deltas[2], []),
    ]
    peer_state["cursor"] = 0

    out_unfused = _run_chain(unfused_layers, init_res, init_mix)
    peer_state["cursor"] = 0
    out_fused = _run_chain(fused_layers, init_res, init_mix)

    # Exact 0-ULP bit-for-bit parity across all 3 layers!
    assert torch.equal(out_fused[0].view(torch.uint16), out_unfused[0].view(torch.uint16))
    assert torch.equal(out_fused[1], out_unfused[1])
    for i in range(3):
        assert torch.equal(out_fused[2 + i].view(torch.uint16), out_unfused[2 + i].view(torch.uint16))
        assert torch.equal(out_fused[5 + i], out_unfused[5 + i])

    # Trace the full 3-layer fused chain cleanly with make_fx:
    # 3 layers -> 3 attn->ffn + 2 ffn->next-attn = 5 fused custom_op nodes!
    peer_state["cursor"] = 0
    gm = make_fx(lambda r0, m0: _run_chain(fused_layers, r0, m0))(init_res, init_mix)
    fused_nodes = [
        n for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default
    ]
    assert len(fused_nodes) == 5
    peer_state["cursor"] = 0
    fx_out = gm(init_res, init_mix)
    assert torch.equal(fx_out[0].view(torch.uint16), out_unfused[0].view(torch.uint16))
    assert torch.equal(fx_out[1], out_unfused[1])


# ---------------------------------------------------------------------------
# 5. Pre-Slot Geometry/Capacity Validation, Operand Checks, and Transport Key
# ---------------------------------------------------------------------------


def test_oversized_launch_rejected_before_advancing_eager_slot(monkeypatch):
    """An oversized call must raise before oneshot_channel_sentinel_params advances eager_slot."""
    tokens, hidden, world = 8, 5120, 4
    shard_bytes = tokens * hidden * 2  # 81,920 bytes: fits exactly 8 rows
    g = torch.Generator().manual_seed(55)
    peer_xs = [
        (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()
        for _ in range(world)
    ]
    peer_state = {"xs": peer_xs, "addends": []}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )

    runtime = _MockPCIeAllReduceRuntime(
        world_size=world,
        rank=0,
        max_size=shard_bytes,
        eager_buffer_bytes=shard_bytes,
    )
    weights = _make_mhc_weights(hidden, torch.bfloat16, seed=55)
    res = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g).contiguous()
    pp = torch.rand((tokens, 4), dtype=torch.float32, generator=g).contiguous()
    pc = torch.softmax(torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()
    pm = torch.softmax(torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()

    fused = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], res, pp, pc),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=False,
        emit_mxfp8=False,
    ).functional()
    fused._finalize()

    # Valid call advances eager_slot 0 -> 1 using slot 0 (0x100000).
    fused(peer_xs[0], res, pp, pc, pre_mix=pm)
    assert runtime.channel._state.eager_slot == 1
    assert peer_state["calls"][-1]["peer_table_address"] == 0x100000

    # 9-row call exceeds prepared capacity and 81,920-byte sentinel shard; eager_slot must stay 1.
    x9 = torch.zeros((9, hidden), dtype=torch.bfloat16)
    res9 = torch.zeros((9, 4, hidden), dtype=torch.bfloat16)
    pp9 = torch.ones((9, 4), dtype=torch.float32)
    pc9 = torch.ones((9, 4, 4), dtype=torch.float32)
    pm9 = torch.ones((9, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="requires 1 <= tokens <="):
        fused(x9, res9, pp9, pc9, pre_mix=pm9)
    assert runtime.channel._state.eager_slot == 1

    # Shrinking live sentinel shard capacity below payload_bytes must also reject without touching eager_slot.
    runtime.channel._state.eager_buffer_bytes = 4 * hidden * 2
    with pytest.raises(ValueError, match="exceeds live sentinel shard capacity"):
        fused(peer_xs[0], res, pp, pc, pre_mix=pm)
    assert runtime.channel._state.eager_slot == 1

    # Restoring capacity allows the next valid call to consume slot 1, aligned with peers.
    runtime.channel._state.eager_buffer_bytes = shard_bytes
    fused(peer_xs[0], res, pp, pc, pre_mix=pm)
    assert runtime.channel._state.eager_slot == 2
    assert peer_state["calls"][-1]["peer_table_address"] == runtime.channel._state.eager_tables[1]


def test_launch_rejects_incomplete_phases_and_channel_mismatch_without_advancing_slot(monkeypatch):
    tokens, hidden, world = 2, 4096, 2
    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )
    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    prev_post = torch.ones((tokens, 4), dtype=torch.float32)
    prev_comb = torch.eye(4, dtype=torch.float32).expand(tokens, -1, -1).contiguous()
    pre_mix = torch.ones((tokens, 4), dtype=torch.float32)
    fused = PreparedFusedMhcAllReducePostYNorm(
        (x, residual, prev_post, prev_comb),
        _make_mhc_weights(hidden, torch.bfloat16),
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
    )
    for runners in (
        {(False, 0): object(), (True, 0): object()},
        {(False, 0): object(), (True, 0): object(), (True, 1): None},
    ):
        fused._runners = runners
        with pytest.raises(RuntimeError, match="requires all channel phases to be prepared"):
            fused(x, residual, prev_post, prev_comb, pre_mix=pre_mix)
        assert runtime.channel._state.eager_slot == 0

    with monkeypatch.context() as patch:
        patch.setattr(runtime.channel, "rank", 1)
        with pytest.raises(ValueError, match="channel does not match the prepared rank and device"):
            fused(x, residual, prev_post, prev_comb, pre_mix=pre_mix)
    assert runtime.channel._state.eager_slot == 0

    for attribute in ("rank", "world_size", "device"):
        with monkeypatch.context() as patch:
            patch.delattr(runtime.channel, attribute)
            with pytest.raises(ValueError, match="channel does not match the prepared rank and device"):
                fused(x, residual, prev_post, prev_comb, pre_mix=pre_mix)
        assert runtime.channel._state.eager_slot == 0


def test_runtime_operand_validation_rejects_bad_layout_dtype_and_alignment(monkeypatch):
    """_cluster_mhc_allreduce_post_y_norm rejects non-contiguous, mistyped, or misaligned operands before slot consumption."""
    tokens, hidden, world = 8, 5120, 4
    g = torch.Generator().manual_seed(77)
    peer_xs = [
        (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()
        for _ in range(world)
    ]
    peer_adds = [
        (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()
        for _ in range(world)
    ]
    peer_state = {"xs": peer_xs, "addends": peer_adds}
    _install_mock_b12x_fused(monkeypatch, peer_state=peer_state)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )

    runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
    weights = _make_mhc_weights(hidden, torch.bfloat16, seed=77)
    res = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g).contiguous()
    pp = torch.rand((tokens, 4), dtype=torch.float32, generator=g).contiguous()
    pc = torch.softmax(torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()
    pm = torch.softmax(torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1).contiguous()

    fused = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[0], res, pp, pc),
        weights,
        runtime=runtime,
        session=object(),
        norm_eps=1e-6,
        has_addend=True,
        emit_mxfp8=True,
    ).functional()
    fused._finalize()

    # 1. Transposed BF16 x with matching [tokens, hidden] shape is non-contiguous.
    x_transposed = torch.randn((hidden, tokens), dtype=torch.bfloat16).T
    assert x_transposed.shape == (tokens, hidden) and not x_transposed.is_contiguous()
    with pytest.raises(ValueError, match="row-major contiguous"):
        fused(x_transposed, res, pp, pc, pre_mix=pm, input_addend=peer_adds[0])
    assert runtime.channel._state.eager_slot == 0

    # 2. FP32 input_addend is rejected instead of being misread as BF16.
    add_fp32 = torch.zeros((tokens, hidden), dtype=torch.float32)
    with pytest.raises(ValueError, match="input_addend requires dtype"):
        fused(peer_xs[0], res, pp, pc, pre_mix=pm, input_addend=add_fp32)
    assert runtime.channel._state.eager_slot == 0

    # 3. Contiguous but non-16-byte-aligned x is rejected.
    flat_x = torch.zeros(tokens * hidden + 1, dtype=torch.bfloat16)
    x_unaligned = flat_x[1:].view(tokens, hidden)
    assert x_unaligned.is_contiguous() and x_unaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        fused(x_unaligned, res, pp, pc, pre_mix=pm, input_addend=peer_adds[0])
    assert runtime.channel._state.eager_slot == 0

    # 4. Contiguous but non-16-byte-aligned input_addend is rejected.
    add_unaligned = flat_x[1:].view(tokens, hidden)
    with pytest.raises(ValueError, match="input_addend must be 16-byte aligned"):
        fused(peer_xs[0], res, pp, pc, pre_mix=pm, input_addend=add_unaligned)
    assert runtime.channel._state.eager_slot == 0

    # 5. Direct custom-op call with wrong output dtype or misaligned output is rejected.
    out_ok = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
    y_ok = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    av_ok = torch.empty((tokens, hidden), dtype=torch.uint8)
    as_ok = torch.empty((tokens, hidden // 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="norm_weight requires dtype"):
        torch.ops.flare.cluster_mhc_allreduce_post_y_norm(
            peer_xs[0],
            peer_adds[0],
            res,
            pp,
            pc,
            pm,
            weights.norm.float(),
            out_ok,
            y_ok,
            av_ok,
            as_ok,
            [],
            fused.handle,
        )
    assert runtime.channel._state.eager_slot == 0

    with pytest.raises(ValueError, match="prev_post requires dtype"):
        fused(peer_xs[0], res, pp.bfloat16(), pc, pre_mix=pm, input_addend=peer_adds[0])
    assert runtime.channel._state.eager_slot == 0

    assert len(peer_state.get("calls", [])) == 0


def test_transport_selection_forwarding_and_runner_cache_key_isolation(monkeypatch):
    """_transport forwards transport when supported and keeps (cs=8, oneshot) distinct from (cs=8, rsag)."""
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _split_lagged
    from hyperflare_recipes.components import mhc_overlap

    before_runners = dict(mhc_overlap._SPLIT_MHC_RUNNERS)
    try:
        mhc_overlap._SPLIT_MHC_RUNNERS.clear()
        seen_transports = []

        def fake_supports(device, max_tokens, hidden_size, norm_dtype, world_size):
            return True

        def fake_compile_with_transport(
            ordinal,
            hidden,
            world_size,
            rank,
            norm_eps,
            norm_dtype,
            *,
            cluster_size=None,
            emit_mxfp8=False,
            has_addend=False,
            device_slot_selection=True,
            slot_bias=0,
            release_dependents=False,
            transport="auto",
        ):
            seen_transports.append((cluster_size, transport, device_slot_selection, slot_bias))
            return SimpleNamespace(tag=(cluster_size, transport, device_slot_selection, slot_bias))

        monkeypatch.setattr(_split_lagged, "supports_cluster_allreduce_post_y_norm", fake_supports, raising=False)
        monkeypatch.setattr(
            _split_lagged, "compile_cluster_allreduce_post_y_norm", fake_compile_with_transport, raising=False
        )
        monkeypatch.setattr(_split_lagged, "oneshot_channel_sentinel_params", _mock_sentinel_params, raising=False)
        monkeypatch.setattr(_split_lagged, "cluster_allreduce_cluster_size", None, raising=False)
        monkeypatch.setattr(_split_lagged, "split_lagged_cluster_size", lambda m: 8 if m <= 16 else 4, raising=False)
        monkeypatch.setattr(
            _split_lagged,
            "cluster_allreduce_transport",
            lambda m, w: "oneshot" if (w <= 2 or m <= 4) else "rsag",
            raising=False,
        )
        monkeypatch.setattr(compile_plan, "load_programs", lambda r: None)
        monkeypatch.setattr(
            "hyperflare_recipes.components.mhc_overlap.register_finalizer",
            lambda session, fn: None,
        )

        hidden, world = 5120, 4
        runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
        weights = _make_mhc_weights(hidden, torch.bfloat16, seed=88)

        def make_fused(tokens):
            x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
            res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
            pp = torch.ones((tokens, 4), dtype=torch.float32)
            pc = torch.ones((tokens, 4, 4), dtype=torch.float32)
            f = PreparedFusedMhcAllReducePostYNorm(
                (x, res, pp, pc),
                weights,
                runtime=runtime,
                session=object(),
                norm_eps=1e-6,
                has_addend=False,
                emit_mxfp8=False,
            )
            f._finalize()
            return f

        f4 = make_fused(4)
        f8 = make_fused(8)
        assert f4._transport() == "oneshot"
        assert f8._transport() == "rsag"
        assert [t for _, t, _, _ in seen_transports] == [
            "oneshot", "oneshot", "oneshot", "rsag", "rsag", "rsag",
        ]
        # Both (cs=8, "oneshot") and (cs=8, "rsag") coexist in _SPLIT_MHC_RUNNERS (3 phases each = 6 entries).
        assert len(mhc_overlap._SPLIT_MHC_RUNNERS) == 6
        tags = {runner.tag[:2] for runner in mhc_overlap._SPLIT_MHC_RUNNERS.values()}
        assert tags == {(8, "oneshot"), (8, "rsag")}
    finally:
        mhc_overlap._SPLIT_MHC_RUNNERS.clear()
        mhc_overlap._SPLIT_MHC_RUNNERS.update(before_runners)


def test_allreduce_cluster_size_uses_b12x_selector_and_fallback_while_split_lagged_keeps_non_ar(monkeypatch):
    """Fused mHC AllReduce uses cluster_allreduce_cluster_size with fallback while SplitLaggedMHC keeps split_lagged_cluster_size."""
    from b12x import preparation as compile_plan
    from b12x.norm import mhc as _split_lagged
    from hyperflare_recipes.components import mhc_overlap

    before_runners = dict(mhc_overlap._SPLIT_MHC_RUNNERS)
    try:
        mhc_overlap._SPLIT_MHC_RUNNERS.clear()
        ar_compiled = []
        post_y_compiled = []

        def fake_supports(device, max_tokens, hidden_size, norm_dtype, world_size):
            return True

        def fake_compile_ar(
            ordinal,
            hidden,
            world_size,
            rank,
            norm_eps,
            norm_dtype,
            *,
            cluster_size=None,
            emit_mxfp8=False,
            has_addend=False,
            device_slot_selection=True,
            slot_bias=0,
            release_dependents=False,
            transport="auto",
        ):
            ar_compiled.append((cluster_size, device_slot_selection, slot_bias))
            return SimpleNamespace(tag=("ar", cluster_size, device_slot_selection, slot_bias))

        def fake_compile_post_y(
            ordinal,
            hidden,
            pre_only,
            norm_eps,
            norm_dtype,
            *,
            cluster_size=None,
            emit_mxfp8=False,
        ):
            post_y_compiled.append(cluster_size)
            return SimpleNamespace(tag=("post_y", cluster_size))

        def fake_compile_fn_sinkhorn(ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, max_tokens=None):
            return SimpleNamespace(tag=("fn_sink", max_tokens))

        monkeypatch.setattr(_split_lagged, "supports_cluster_allreduce_post_y_norm", fake_supports, raising=False)
        monkeypatch.setattr(_split_lagged, "compile_cluster_allreduce_post_y_norm", fake_compile_ar, raising=False)
        monkeypatch.setattr(_split_lagged, "oneshot_channel_sentinel_params", _mock_sentinel_params, raising=False)
        monkeypatch.setattr(_split_lagged, "compile_cluster_post_y_norm", fake_compile_post_y, raising=False)
        monkeypatch.setattr(_split_lagged, "compile_readonly_fn_sinkhorn", fake_compile_fn_sinkhorn, raising=False)
        monkeypatch.setattr(
            _split_lagged,
            "split_lagged_cluster_size",
            lambda m: 8 if m <= 16 else (4 if m <= 48 else 1),
            raising=False,
        )
        monkeypatch.setattr(
            _split_lagged,
            "cluster_allreduce_cluster_size",
            lambda m: 4 if m <= 4 else 1,
            raising=False,
        )
        monkeypatch.setattr(compile_plan, "load_programs", lambda r: None)
        monkeypatch.setattr(
            "hyperflare_recipes.components.mhc_overlap.register_finalizer",
            lambda session, fn: None,
        )

        hidden, world = 5120, 4
        runtime = _MockPCIeAllReduceRuntime(world_size=world, rank=0)
        weights = _make_mhc_weights(hidden, torch.bfloat16, seed=91)

        # 1. With cluster_allreduce_cluster_size exposed: fused AR selects 4 (M<=4) / 1 (M>=5).
        assert mhc_overlap._allreduce_cluster_size_for_tokens(1) == 4
        assert mhc_overlap._allreduce_cluster_size_for_tokens(4) == 4
        assert mhc_overlap._allreduce_cluster_size_for_tokens(8) == 1
        assert mhc_overlap._allreduce_cluster_size_for_tokens(32) == 1
        assert mhc_overlap._cluster_size_for_tokens(4) == 8
        assert mhc_overlap._cluster_size_for_tokens(8) == 8
        assert mhc_overlap._cluster_size_for_tokens(32) == 4

        def finalize_fused(tokens):
            x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
            res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
            pp = torch.ones((tokens, 4), dtype=torch.float32)
            pc = torch.ones((tokens, 4, 4), dtype=torch.float32)
            f = PreparedFusedMhcAllReducePostYNorm(
                (x, res, pp, pc),
                weights,
                runtime=runtime,
                session=object(),
                norm_eps=1e-6,
            )
            f._finalize()
            return f

        finalize_fused(4)
        finalize_fused(8)
        assert [cs for cs, _, _ in ar_compiled] == [4, 4, 4, 1, 1, 1]
        ar_key_cluster_sizes = {
            key[7] for key in mhc_overlap._SPLIT_MHC_RUNNERS if key[0] == "fused_ar_post_y"
        }
        assert ar_key_cluster_sizes == {4, 1}

        # Non-AR SplitLaggedMHC._finalize must keep split_lagged_cluster_size (8 for M=8, 4 for M=32).
        for tokens, expected_cs in ((4, 8), (8, 8), (32, 4)):
            sl = object.__new__(mhc_overlap.SplitLaggedMHC)
            sl.experts = None
            sl.device = torch.device("cpu")
            sl.tokens = tokens
            sl.hidden = hidden
            sl.pre_only = False
            sl.norm_eps = 1e-6
            sl.rms_eps = 1e-6
            sl.hc_eps = 1e-6
            sl.sinkhorn_iters = 20
            sl.weights = weights
            sl.emit_mxfp8 = False
            sl.compile_post_y = True
            sl._finalize()
            assert post_y_compiled[-1] == expected_cs

        # 2. Without cluster_allreduce_cluster_size: falls back cleanly to _cluster_size_for_tokens.
        ar_compiled.clear()
        mhc_overlap._SPLIT_MHC_RUNNERS.clear()
        monkeypatch.setattr(_split_lagged, "cluster_allreduce_cluster_size", None, raising=False)
        assert mhc_overlap._allreduce_cluster_size_for_tokens(4) == 8
        assert mhc_overlap._allreduce_cluster_size_for_tokens(8) == 8
        assert mhc_overlap._allreduce_cluster_size_for_tokens(32) == 4

        finalize_fused(8)
        finalize_fused(32)
        assert [cs for cs, _, _ in ar_compiled] == [8, 8, 8, 4, 4, 4]
        fallback_key_cluster_sizes = {
            key[7] for key in mhc_overlap._SPLIT_MHC_RUNNERS if key[0] == "fused_ar_post_y"
        }
        assert fallback_key_cluster_sizes == {8, 4}
    finally:
        mhc_overlap._SPLIT_MHC_RUNNERS.clear()
        mhc_overlap._SPLIT_MHC_RUNNERS.update(before_runners)


# ---------------------------------------------------------------------------
# 6. RoCE One-Shot Fused mHC Geometry, Wiring, Validation, and Layer Linking
# ---------------------------------------------------------------------------


def _make_live_roce_runtime(
    *,
    world_size: int = 4,
    rank: int = 0,
    rail_count: int = 2,
    max_size: int = 2 * 1024 * 1024,
    pipe_bytes: int = 16 * 1024 * 1024,
    pipe_threshold: int | None = None,
    pipe_threshold_explicit: bool = False,
    ring: bool = False,
    ring_open: bool = False,
    device: torch.device | str = "cpu",
    closed: bool = False,
    proxy: object | None = object(),
    oneshot_ready_address: int = 0x2000,
):
    import threading

    from ignition.components import roce
    from ignition.components.roce._proxy import Layout
    from ignition.components.roce.roce_oneshot import default_pipe_threshold

    rt = object.__new__(roce.AllReduce)
    rt.world_size = world_size
    rt.rank = rank
    rt.rail_count = rail_count
    rt.max_size = max_size
    rt._slot_bytes = max_size
    rt.pipe_bytes = pipe_bytes
    rt.ring = ring
    rt.ring_open = ring_open
    rt.ring_rs_ag = False
    rt.ring_rsag_allreduce = False
    rt._pipe_threshold_explicit = pipe_threshold_explicit
    if pipe_threshold is None:
        try:
            rt.pipe_threshold = default_pipe_threshold(
                world_size, ring=ring, ring_open=ring_open
            )
        except TypeError:
            rt.pipe_threshold = default_pipe_threshold(world_size)
    else:
        rt.pipe_threshold = pipe_threshold
    rt.device = torch.device(device)
    rt._closed = closed
    rt._proxy = proxy
    rt._lock = threading.Lock()
    rt._layout = Layout(world_size, max_size, pipe_bytes, 0)
    rt._blocks = 8
    rt._counter_classes = rt._blocks.bit_length()
    rt.spin_limit = 20_000_000
    rt._recv_base = 0x10000
    rt._flag_base = 0x20000
    rt._send_base = 0x30000
    rt._ctrl_base = 0x40000
    rt._epoch_address = 0x1FF0
    rt._poison_address = 0x1FF8
    rt._oneshot_ready_address = oneshot_ready_address
    return rt


def test_roce_fused_mhc_geometry_and_grid_blocks():
    from hyperflare_recipes.components._roce_mhc_post_y_norm_cute import (
        RoceOneshotMhcPostYNormLaunch,
        _mhc_grid_blocks,
        _mhc_launch_geometry,
    )

    assert _mhc_launch_geometry(4096, 4, 2) == (1, 512, 512)
    assert _mhc_launch_geometry(4128, 4, 2) == (2, 288, 288)
    assert _mhc_launch_geometry(5120, 4, 2) == (2, 320, 320)
    assert _mhc_launch_geometry(7168, 4, 2) == (2, 448, 448)
    assert _mhc_launch_geometry(8192, 4, 2) == (2, 512, 512)
    assert _mhc_launch_geometry(32, 16, 4) == (1, 32, 64)
    with pytest.raises(ValueError, match="divisible by 32"):
        _mhc_launch_geometry(48, 4, 2)

    assert _mhc_grid_blocks(1, 8) == 1
    assert _mhc_grid_blocks(2, 8) == 2
    assert _mhc_grid_blocks(3, 8) == 4
    assert _mhc_grid_blocks(4, 8) == 4
    assert _mhc_grid_blocks(5, 8) == 8
    assert _mhc_grid_blocks(7, 8) == 8
    assert _mhc_grid_blocks(8, 8) == 8
    assert _mhc_grid_blocks(32, 8) == 8
    assert _mhc_grid_blocks(16, 4) == 4
    assert _mhc_grid_blocks(6, 6) == 4

    with pytest.raises(ValueError, match="norm_eps"):
        RoceOneshotMhcPostYNormLaunch(4, 0, 5120, -1e-6, True, 2, 128, 2)
    with pytest.raises(ValueError, match="norm_eps"):
        RoceOneshotMhcPostYNormLaunch(4, 0, 5120, float("nan"), True, 2, 128, 2)
    with pytest.raises(ValueError, match="slots"):
        RoceOneshotMhcPostYNormLaunch(4, 0, 5120, 1e-6, True, 4, 128, 2)
    with pytest.raises(ValueError, match="flag_stride"):
        RoceOneshotMhcPostYNormLaunch(4, 0, 5120, 1e-6, True, 2, 0, 2)
    with pytest.raises(ValueError, match="hca_count"):
        RoceOneshotMhcPostYNormLaunch(4, 0, 5120, 1e-6, True, 2, 128, 0)


def test_is_roce_fused_mhc_runtime_positive_and_negative(monkeypatch):
    from hyperflare_recipes.components.mhc_overlap import (
        roce_prepare_mhc_post_y_norm,
    )
    from ignition.components import roce
    from ignition.components.roce import _cute_intrinsics, _oneshot_cute

    live = _make_live_roce_runtime()
    assert _is_roce_fused_mhc_runtime(live) is True

    assert _is_roce_fused_mhc_runtime(None) is False
    assert _is_roce_fused_mhc_runtime(object()) is False
    assert _is_roce_fused_mhc_runtime(_MockPCIeAllReduceRuntime()) is False
    assert _is_roce_fused_mhc_runtime(object.__new__(roce.AllReduce)) is False
    assert _is_roce_fused_mhc_runtime(_make_live_roce_runtime(closed=True)) is False
    assert _is_roce_fused_mhc_runtime(_make_live_roce_runtime(proxy=None)) is False
    assert _is_roce_fused_mhc_runtime(_make_live_roce_runtime(oneshot_ready_address=0)) is False

    # Non-RoCE inputs return False / raise ValueError (not RuntimeError("RoCE runtime is closed")).
    for non_roce in (None, object(), _MockPCIeAllReduceRuntime()):
        assert roce_supports_mhc_post_y_norm(non_roce, 1, 5120, torch.bfloat16) is False
        with pytest.raises(ValueError, match="live RoCE one-shot runtime"):
            roce_prepare_mhc_post_y_norm(non_roce, 5120, 1e-6, torch.bfloat16)

    for attr in ("HOST_POLL_SLEEP_NS", "GPU_WAKE_SLEEP_NS", "PACK_BYTES"):
        with monkeypatch.context() as patch:
            patch.delattr(_oneshot_cute, attr)
            assert _is_roce_fused_mhc_runtime(live) is False

    with monkeypatch.context() as patch:
        patch.setattr(_oneshot_cute, "PACK_BYTES", 8)
        assert _is_roce_fused_mhc_runtime(live) is False

    # Malformed runtime identity fields raise ValueError (not AttributeError) in prepare.
    for field, bad_value in (
        ("device", None),
        ("world_size", 1),
        ("rank", -1),
        ("rail_count", 0),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(live, field, bad_value)
            with pytest.raises(ValueError, match="live RoCE one-shot runtime"):
                roce_prepare_mhc_post_y_norm(live, 5120, 1e-6, torch.bfloat16)

    for intr in (
        "spin_until_eq_acquire_sys_u64",
        "spin_until_eq_acquire_gpu_u64",
        "st_release_gpu_u64",
        "ld_relaxed_sys_v4_u32",
    ):
        with monkeypatch.context() as patch:
            patch.delattr(_cute_intrinsics, intr)
            assert _is_roce_fused_mhc_runtime(live) is False

    # Spin intrinsics lacking sleep_ns parameter fail capability check cleanly.
    for spin_name in ("spin_until_eq_acquire_sys_u64", "spin_until_eq_acquire_gpu_u64"):
        with monkeypatch.context() as patch:
            patch.setattr(_cute_intrinsics, spin_name, lambda addr, expected, limit=0: 0)
            assert _is_roce_fused_mhc_runtime(live) is False

    for field, bad_value in (
        ("_layout", None),
        ("_layout", SimpleNamespace(slots=4, flag_stride=128)),
        ("_layout", SimpleNamespace(slots=2, flag_stride=0)),
        ("max_size", 0),
        ("_slot_bytes", 0),
        ("_blocks", 0),
        ("_recv_base", 0),
        ("_flag_base", 0),
        ("_send_base", 0),
        ("_ctrl_base", 0),
        ("_epoch_address", 0),
        ("_poison_address", 0),
        ("spin_limit", -1),
        ("_lock", object()),
        ("_counter_addresses", None),
        ("_order_stream", None),
        ("_mark_stream", None),
        ("check_health", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(live, field, bad_value)
            assert _is_roce_fused_mhc_runtime(live) is False


def test_roce_supports_and_fits_with_real_runtime_and_ring_pipe_threshold(monkeypatch):
    from b12x.norm import mhc as _split_lagged

    # RoCE eligibility must not depend on PCIe Lamport b12x symbols.
    for attr in (
        "supports_cluster_allreduce_post_y_norm",
        "compile_cluster_allreduce_post_y_norm",
        "oneshot_channel_sentinel_params",
    ):
        monkeypatch.setattr(_split_lagged, attr, None, raising=False)

    rt = _make_live_roce_runtime(world_size=4, rank=1, device="cpu")
    assert supports_fused_mhc_allreduce(rt, 1, 5120, torch.bfloat16) is True
    assert supports_fused_mhc_allreduce(rt, 8, 5120, torch.float32) is True
    assert PreparedFusedMhcAllReducePostYNorm.fits(
        rt, 25, 5120, torch.bfloat16, device=torch.device("cpu")
    ) is True
    # 26 * 5120 * 2 = 266,240 bytes >= 256 KiB pipe_threshold -> False.
    assert PreparedFusedMhcAllReducePostYNorm.fits(
        rt, 26, 5120, torch.bfloat16, device=torch.device("cpu")
    ) is False
    assert supports_fused_mhc_allreduce(rt, 8, 5128, torch.bfloat16) is False
    assert supports_fused_mhc_allreduce(rt, 8, 5120, torch.float16) is False
    assert supports_fused_mhc_allreduce(
        rt, 8, 5120, torch.bfloat16, device=torch.device("meta")
    ) is False

    # 4-rank closed ring raises default ring2 threshold to 768 KiB (#953), but
    # non-ring2 fused one-shot mHC still enforces the 256 KiB one-shot threshold
    # via _uses_pipe(..., ring2_eligible=False) unless explicitly overridden.
    ring_rt = _make_live_roce_runtime(
        world_size=4, rank=0, ring=True, ring_open=False, device="cpu"
    )
    assert supports_fused_mhc_allreduce(ring_rt, 25, 5120, torch.bfloat16) is True
    assert supports_fused_mhc_allreduce(ring_rt, 26, 5120, torch.bfloat16) is False

    explicit_ring_rt = _make_live_roce_runtime(
        world_size=4,
        rank=0,
        ring=True,
        ring_open=False,
        pipe_threshold=512 * 1024,
        pipe_threshold_explicit=True,
        device="cpu",
    )
    assert supports_fused_mhc_allreduce(explicit_ring_rt, 26, 5120, torch.bfloat16) is True

    # Identity, device, and closed-runtime rejections.
    for field, bad_value in (
        ("world_size", 1),
        ("world_size", True),
        ("rank", -1),
        ("rank", 4),
        ("device", None),
        ("_closed", True),
        ("_proxy", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(rt, field, bad_value)
            assert supports_fused_mhc_allreduce(rt, 8, 5120, torch.bfloat16) is False

    rt._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        roce_supports_mhc_post_y_norm(rt, 1, 5120, torch.bfloat16)


@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("emit_mxfp8", [False, True])
@pytest.mark.parametrize("release_dependents", [False, True])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_roce_prepare_functional_eager_fx_and_compiled_forwarding(
    monkeypatch, has_addend, emit_mxfp8, release_dependents, norm_dtype
):
    from b12x import preparation as compile_plan
    from b12x.moe import fused_moe as _binding_ops
    from b12x.norm import mhc as _split_lagged
    from hyperflare_recipes.components import mhc_overlap

    tokens, hidden, world, rank = 8, 5120, 4, 2
    g = torch.Generator().manual_seed(
        500 + int(has_addend) * 11 + int(emit_mxfp8) * 23 + int(release_dependents) * 37
    )
    peer_xs = [
        (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        for _ in range(world)
    ]
    peer_adds = (
        [
            (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=g) * 0.25).contiguous()
            for _ in range(world)
        ]
        if has_addend
        else None
    )
    residual = (torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
    prev_post = torch.rand((tokens, 4), dtype=torch.float32, generator=g).contiguous()
    prev_comb = torch.softmax(
        torch.randn((tokens, 4, 4), dtype=torch.float32, generator=g), dim=-1
    ).contiguous()
    pre_mix = torch.softmax(
        torch.randn((tokens, 4), dtype=torch.float32, generator=g), dim=-1
    ).contiguous()
    weights = _make_mhc_weights(hidden, norm_dtype, seed=404 + int(has_addend))

    prepare_calls: list[dict] = []
    launch_calls: list[dict] = []
    loaded_runners: list = []
    finalizers: list = []

    def fake_roce_prepare(
        runtime,
        h,
        eps,
        dtype,
        *,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=None,
    ):
        spec = {
            "runtime": runtime,
            "hidden": int(h),
            "norm_eps": float(eps),
            "norm_dtype": dtype,
            "has_addend": bool(has_addend),
            "emit_mxfp8": bool(emit_mxfp8),
            "release_dependents": bool(release_dependents),
            "use_pdl": use_pdl,
        }
        prepare_calls.append(spec)

        def _launcher(*args, **kwargs):
            return None

        _launcher._spec = spec
        return _launcher

    def fake_roce_launch(
        runtime,
        x,
        res,
        pp,
        pc,
        pm,
        nw,
        out,
        y,
        *,
        norm_eps,
        input_addend=None,
        a_values=None,
        a_scales=None,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=None,
        stream=None,
        launcher=None,
    ):
        launch_calls.append(
            {
                "runtime": runtime,
                "norm_eps": norm_eps,
                "input_addend": input_addend,
                "a_values": a_values,
                "a_scales": a_scales,
                "emit_mxfp8": emit_mxfp8,
                "release_dependents": release_dependents,
                "launcher": launcher,
            }
        )
        xs = list(peer_xs)
        adds = list(peer_adds) if input_addend is not None else None
        xs[runtime.rank] = x
        if adds is not None:
            adds[runtime.rank] = input_addend
        reduced = _canonical_allreduce_cpu(xs, adds)
        o_ref, y_ref, av_ref, asc_ref = _post_y_norm_cpu(
            reduced, res, pp, pc, pm, nw, norm_eps=norm_eps, emit_mxfp8=emit_mxfp8
        )
        out.copy_(o_ref)
        y.copy_(y_ref)
        if emit_mxfp8:
            a_values.copy_(av_ref)
            a_scales.copy_(asc_ref)
        return out, y, a_values, a_scales

    monkeypatch.setattr(mhc_overlap, "roce_prepare_mhc_post_y_norm", fake_roce_prepare)
    monkeypatch.setattr(mhc_overlap, "roce_all_reduce_mhc_post_y_norm", fake_roce_launch)
    monkeypatch.setattr(compile_plan, "load_programs", lambda obj: loaded_runners.append(obj))
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: finalizers.append(fn),
    )
    monkeypatch.setattr(
        _split_lagged,
        "compile_cluster_allreduce_post_y_norm",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("PCIe compiler must not run for RoCE")),
        raising=False,
    )
    monkeypatch.setattr(_binding_ops, "supports_prequant_mxfp8", lambda plan, m: emit_mxfp8)

    rt = _make_live_roce_runtime(world_size=world, rank=rank, device="cpu")
    via_experts = emit_mxfp8 and not has_addend
    fused = PreparedFusedMhcAllReducePostYNorm(
        (peer_xs[rank], residual, prev_post, prev_comb),
        weights,
        runtime=rt,
        session=object(),
        norm_eps=1e-6,
        has_addend=has_addend,
        emit_mxfp8=False if via_experts else emit_mxfp8,
        release_dependents=release_dependents,
        experts=SimpleNamespace(plan=object(), integrated_routing=False) if via_experts else None,
    )
    lowered = fused.functional(session=object())
    assert lowered is fused
    assert len(finalizers) == 1
    finalizers[0]()

    assert fused.emit_mxfp8 is emit_mxfp8
    assert len(prepare_calls) == 1
    assert prepare_calls[0] == {
        "runtime": rt,
        "hidden": hidden,
        "norm_eps": 1e-6,
        "norm_dtype": norm_dtype,
        "has_addend": has_addend,
        "emit_mxfp8": emit_mxfp8,
        "release_dependents": release_dependents,
        "use_pdl": None,
    }
    assert loaded_runners == [fused._roce_runner]

    reduced_ref = _canonical_allreduce_cpu(peer_xs, peer_adds)
    out_ref, y_ref, av_ref, asc_ref = _post_y_norm_cpu(
        reduced_ref,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        weights.norm,
        norm_eps=1e-6,
        emit_mxfp8=emit_mxfp8,
    )

    # 1. Eager call
    dep = torch.zeros(1, dtype=torch.float32)
    out, y, av, asc = lowered(
        peer_xs[rank],
        residual,
        prev_post,
        prev_comb,
        pre_mix=pre_mix,
        input_addend=None if not has_addend else peer_adds[rank],
        dependencies=(dep,),
    )
    assert len(launch_calls) == 1
    call = launch_calls[-1]
    assert call["runtime"] is rt
    assert call["norm_eps"] == 1e-6
    assert call["emit_mxfp8"] is emit_mxfp8
    assert call["release_dependents"] is release_dependents
    assert call["launcher"] is fused._roce_runner
    if has_addend:
        assert call["input_addend"] is peer_adds[rank]
    else:
        assert call["input_addend"] is None
    if emit_mxfp8:
        assert call["a_values"] is av and call["a_scales"] is asc
        assert torch.equal(av, av_ref)
        assert torch.equal(asc, asc_ref)
    else:
        assert call["a_values"] is None and call["a_scales"] is None
        assert av is None and asc is None
    assert torch.equal(out.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16))

    # 2. Functional make_fx lowering + torch.compile forwarding (representative subset)
    if norm_dtype == torch.bfloat16:
        if has_addend:
            def run_fn(x_, add_, res_, pp_, pc_, pm_):
                o_, y_, av_, asc_ = lowered(
                    x_, res_, pp_, pc_, pre_mix=pm_, input_addend=add_, dependencies=(pm_,)
                )
                return (o_, y_, av_, asc_) if emit_mxfp8 else (o_, y_)

            args = (peer_xs[rank], peer_adds[rank], residual, prev_post, prev_comb, pre_mix)
        else:
            def run_fn(x_, res_, pp_, pc_, pm_):
                o_, y_, av_, asc_ = lowered(
                    x_, res_, pp_, pc_, pre_mix=pm_, dependencies=(pm_,)
                )
                return (o_, y_, av_, asc_) if emit_mxfp8 else (o_, y_)

            args = (peer_xs[rank], residual, prev_post, prev_comb, pre_mix)

        gm = make_fx(run_fn)(*args)
        op_nodes = [
            n for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default
        ]
        assert len(op_nodes) == 1
        fx_res = gm(*args)
        assert launch_calls[-1]["launcher"] is fused._roce_runner
        assert torch.equal(fx_res[0].view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(fx_res[1].view(torch.uint16), y_ref.view(torch.uint16))
        if emit_mxfp8:
            assert torch.equal(fx_res[2], av_ref)
            assert torch.equal(fx_res[3], asc_ref)

        compiled = torch.compile(run_fn, backend="eager", fullgraph=True)
        comp_res = compiled(*args)
        assert launch_calls[-1]["launcher"] is fused._roce_runner
        assert launch_calls[-1]["release_dependents"] is release_dependents
        assert torch.equal(comp_res[0].view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(comp_res[1].view(torch.uint16), y_ref.view(torch.uint16))
        if emit_mxfp8:
            assert torch.equal(comp_res[2], av_ref)
            assert torch.equal(comp_res[3], asc_ref)


def test_roce_launch_validation_rejects_unfinalized_closed_and_bad_operands(monkeypatch):
    from b12x import preparation as compile_plan
    from hyperflare_recipes.components import mhc_overlap

    tokens, hidden, world = 8, 5120, 4
    launch_calls: list = []
    monkeypatch.setattr(mhc_overlap, "roce_prepare_mhc_post_y_norm", lambda *a, **kw: (lambda *x, **k: None))
    monkeypatch.setattr(mhc_overlap, "roce_all_reduce_mhc_post_y_norm", lambda *a, **kw: launch_calls.append(a))
    monkeypatch.setattr(compile_plan, "load_programs", lambda obj: None)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: None,
    )
    rt = _make_live_roce_runtime(world_size=world, rank=0, device="cpu")
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    add = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    pp = torch.ones((tokens, 4), dtype=torch.float32)
    pc = torch.eye(4, dtype=torch.float32).expand(tokens, -1, -1).contiguous()
    pm = torch.ones((tokens, 4), dtype=torch.float32)
    weights = _make_mhc_weights(hidden, torch.bfloat16, seed=71)

    fused = PreparedFusedMhcAllReducePostYNorm(
        (x, res, pp, pc),
        weights,
        runtime=rt,
        session=object(),
        norm_eps=1e-6,
        has_addend=True,
        emit_mxfp8=True,
    ).functional()

    # 1. Launching before finalization raises RuntimeError without invoking RoCE launch.
    with pytest.raises(RuntimeError, match="requires finalization before launch"):
        fused(x, res, pp, pc, pre_mix=pm, input_addend=add)
    assert len(launch_calls) == 0

    fused._finalize()

    # 2. Closed runtime raises RuntimeError.
    with monkeypatch.context() as patch:
        patch.setattr(rt, "_closed", True)
        with pytest.raises(RuntimeError, match="live RoCE runtime"):
            fused(x, res, pp, pc, pre_mix=pm, input_addend=add)
    assert len(launch_calls) == 0

    # 3. Runtime rank / world_size / device mismatch raises ValueError.
    for field, bad_value in (("rank", 1), ("world_size", 2), ("device", torch.device("meta"))):
        with monkeypatch.context() as patch:
            patch.setattr(rt, field, bad_value)
            with pytest.raises(ValueError, match="does not match the prepared rank, world size, and device"):
                fused(x, res, pp, pc, pre_mix=pm, input_addend=add)
    assert len(launch_calls) == 0

    # 4. Oversized tokens (> prepared capacity) raises ValueError.
    with pytest.raises(ValueError, match="requires 1 <= tokens <="):
        fused(
            torch.zeros((tokens + 1, hidden), dtype=torch.bfloat16),
            torch.zeros((tokens + 1, 4, hidden), dtype=torch.bfloat16),
            torch.ones((tokens + 1, 4), dtype=torch.float32),
            torch.eye(4, dtype=torch.float32).expand(tokens + 1, -1, -1).contiguous(),
            pre_mix=torch.ones((tokens + 1, 4), dtype=torch.float32),
            input_addend=torch.zeros((tokens + 1, hidden), dtype=torch.bfloat16),
        )
    assert len(launch_calls) == 0

    # 5. Non-contiguous and misaligned operands raise ValueError.
    x_t = torch.randn((hidden, tokens), dtype=torch.bfloat16).T
    with pytest.raises(ValueError, match="row-major contiguous"):
        fused(x_t, res, pp, pc, pre_mix=pm, input_addend=add)

    flat = torch.zeros(tokens * hidden + 1, dtype=torch.bfloat16)
    x_unaligned = flat[1:].view(tokens, hidden)
    with pytest.raises(ValueError, match="16-byte aligned"):
        fused(x_unaligned, res, pp, pc, pre_mix=pm, input_addend=add)

    # 6. Shrinking live pipe_threshold rejects via roce_supports_mhc_post_y_norm.
    with monkeypatch.context() as patch:
        patch.setattr(rt, "pipe_threshold", tokens * hidden * 2)
        with pytest.raises(ValueError, match="is not supported by the RoCE runtime"):
            fused(x, res, pp, pc, pre_mix=pm, input_addend=add)
    assert len(launch_calls) == 0


@pytest.mark.parametrize("rows", [1, 8, 25, 26, 32])
def test_roce_deepseek41_prepared_layer_and_link_fused_mhc_layers(monkeypatch, rows):
    from b12x.norm import mhc as _split_lagged

    monkeypatch.setattr(
        _split_lagged,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= 128,
    )
    monkeypatch.setattr(
        _split_lagged,
        "supports_cluster_allreduce_post_y_norm",
        None,
        raising=False,
    )

    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    ar_names: list[str] = []

    class Component:
        plan = object()

        def __init__(self, runtime=None):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    def make_ar(*args, **kwargs):
        ar_names.append(kwargs.get("name"))
        return Component(runtime=kwargs.get("runtime"))

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "ConcurrentSharedExpert",
        "PreparedEngram",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "PreparedAllReduce", make_ar)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        decoder,
        "_runtime_accepts",
        lambda rt, t: 0 < t.numel() * t.element_size() <= max(rt.max_size, rt.pipe_bytes),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda *a, **kw: None,
    )

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual_weights = {
        "hc_attn_fn": torch.empty((24, 4 * 5120), dtype=torch.float32, device="meta"),
        "hc_attn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_attn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "attn_norm.weight": torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
        "hc_ffn_fn": torch.empty((24, 4 * 5120), dtype=torch.float32, device="meta"),
        "hc_ffn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_ffn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "ffn_norm.weight": torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
    }

    def make_layer(idx: int, *, carry: bool, engram: object | None, defer_post: bool, rt):
        weights = SimpleNamespace(
            engram=engram,
            attention=None,
            residual=residual_weights,
            experts=SimpleNamespace(
                vision_correction=None, router=None, correction=None, experts=None, shared=None
            ),
        )
        return decoder.PreparedLayer(
            idx,
            weights,
            None,
            scratch,
            SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
            SimpleNamespace(config=SimpleNamespace(text=text)),
            None,
            shard=SimpleNamespace(world_size=4),
            mode="verify",
            runtime=rt,
            coordinator=None,
            session=object(),
            name=f"layer{idx}",
            workspace=FakeArena(),
            carry=carry,
            defer_post=defer_post,
        )

    rt = _make_live_roce_runtime(world_size=4, rank=0, device="meta")
    rt_other = _make_live_roce_runtime(world_size=4, rank=0, device="meta")
    layers = [
        make_layer(0, carry=False, engram=None, defer_post=True, rt=rt),
        make_layer(1, carry=True, engram=None, defer_post=True, rt=rt),
        make_layer(2, carry=False, engram=object(), defer_post=True, rt=rt),
        make_layer(3, carry=True, engram=None, defer_post=True, rt=rt),
        make_layer(4, carry=True, engram=None, defer_post=False, rt=rt_other),
    ]
    link_fused_mhc_layers(layers)

    expect_fused = rows <= 25
    assert [layer.ffn_fused_mhc is not None for layer in layers] == [expect_fused] * 5
    assert [layer.attn_fused_mhc is not None for layer in layers] == [
        False,
        expect_fused,
        False,
        expect_fused,
        expect_fused,
    ]
    if expect_fused:
        assert [layer.defer_mlp_reduce for layer in layers] == [True, False, True, False, False]
        assert [layer.fused_mhc_runtime for layer in layers] == [rt, rt, rt, rt, rt_other]
        assert not any(name.endswith(".attention_reduce") for name in ar_names)
    else:
        assert [layer.defer_mlp_reduce for layer in layers] == [False, False, False, False, False]
        assert sum(name.endswith(".attention_reduce") for name in ar_names) == 5


def test_roce_wait_sinkhorn_flag_contract_and_rejections(monkeypatch):
    """Verify wait_sinkhorn_flag validation, deferred vs immediate enablement, and FX forwarding."""
    from b12x import preparation as compile_plan
    from hyperflare_recipes.components import mhc_overlap

    tokens, hidden, world = 4, 5120, 4
    prepare_calls: list[dict] = []
    launch_calls: list[dict] = []
    finalizers: list = []

    def fake_roce_prepare(
        runtime,
        h,
        eps,
        dtype,
        *,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=None,
        wait_sinkhorn_flag=False,
    ):
        spec = {
            "has_addend": bool(has_addend),
            "emit_mxfp8": bool(emit_mxfp8),
            "release_dependents": bool(release_dependents),
            "wait_sinkhorn_flag": bool(wait_sinkhorn_flag),
        }
        prepare_calls.append(spec)
        return lambda *a, **kw: None

    def fake_roce_launch(
        runtime,
        x,
        res,
        pp,
        pc,
        pm,
        nw,
        out,
        y,
        *,
        norm_eps,
        input_addend=None,
        a_values=None,
        a_scales=None,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=None,
        sinkhorn_done_flag=None,
        stream=None,
        launcher=None,
    ):
        launch_calls.append(
            {
                "sinkhorn_done_flag": sinkhorn_done_flag,
                "launcher": launcher,
            }
        )
        out.copy_(res)
        y.copy_(x)
        return out, y, a_values, a_scales

    monkeypatch.setattr(mhc_overlap, "roce_prepare_mhc_post_y_norm", fake_roce_prepare)
    monkeypatch.setattr(mhc_overlap, "roce_all_reduce_mhc_post_y_norm", fake_roce_launch)
    monkeypatch.setattr(compile_plan, "load_programs", lambda obj: None)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda session, fn: finalizers.append(fn),
    )

    # 1. PCIe runtime rejects wait_sinkhorn_flag=True.
    _install_mock_b12x_fused(monkeypatch, peer_state={"xs": [], "addends": []})
    pcie_rt = _MockPCIeAllReduceRuntime(world_size=world, device="cpu")
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    pp = torch.ones((tokens, 4), dtype=torch.float32)
    pc = torch.eye(4, dtype=torch.float32).expand(tokens, -1, -1).contiguous()
    pm = torch.ones((tokens, 4), dtype=torch.float32)
    weights = _make_mhc_weights(hidden, torch.bfloat16, seed=91)

    with pytest.raises(ValueError, match="live RoCE one-shot runtime"):
        PreparedFusedMhcAllReducePostYNorm(
            (x, res, pp, pc),
            weights,
            runtime=pcie_rt,
            session=object(),
            norm_eps=1e-6,
            wait_sinkhorn_flag=True,
        )

    # 2. Deferred enable_wait_sinkhorn_flag() before _finalize() compiles only once.
    roce_rt = _make_live_roce_runtime(world_size=world, rank=0, device="cpu")
    fused = PreparedFusedMhcAllReducePostYNorm(
        (x, res, pp, pc),
        weights,
        runtime=roce_rt,
        session=object(),
        norm_eps=1e-6,
    )
    assert fused.wait_sinkhorn_flag is False
    assert fused.sinkhorn_done_flag is None
    fused.enable_wait_sinkhorn_flag()
    assert fused.wait_sinkhorn_flag is True
    assert fused.sinkhorn_done_flag is not None
    assert fused.sinkhorn_done_flag.shape == (1,)
    assert fused.sinkhorn_done_flag.dtype == torch.int32
    assert int(fused.sinkhorn_done_flag.item()) == 0
    assert len(prepare_calls) == 0
    finalizers[-1]()
    assert len(prepare_calls) == 1
    assert prepare_calls[0]["wait_sinkhorn_flag"] is True

    # 3. Calling enable_wait_sinkhorn_flag() after _finalize() upgrades launcher once.
    fused_post = PreparedFusedMhcAllReducePostYNorm(
        (x, res, pp, pc),
        weights,
        runtime=roce_rt,
        session=object(),
        norm_eps=1e-6,
    )
    finalizers[-1]()
    assert prepare_calls[-1]["wait_sinkhorn_flag"] is False
    fused_post.enable_wait_sinkhorn_flag()
    assert prepare_calls[-1]["wait_sinkhorn_flag"] is True
    count_after = len(prepare_calls)
    fused_post.enable_wait_sinkhorn_flag()  # idempotent
    assert len(prepare_calls) == count_after

    # 4. Eager + make_fx forwarding and bad flag rejections.
    out, y, av, asc = fused(
        x, res, pp, pc, pre_mix=pm, sinkhorn_done_flag=fused.sinkhorn_done_flag
    )
    assert launch_calls[-1]["sinkhorn_done_flag"] is fused.sinkhorn_done_flag
    assert av is None and asc is None

    def fn(x_, res_, pp_, pc_, pm_, flag_):
        o_, y_, _, _ = fused(x_, res_, pp_, pc_, pre_mix=pm_, sinkhorn_done_flag=flag_)
        return o_, y_

    gm = make_fx(fn)(x, res, pp, pc, pm, fused.sinkhorn_done_flag)
    gm(x, res, pp, pc, pm, fused.sinkhorn_done_flag)
    assert launch_calls[-1]["sinkhorn_done_flag"] is fused.sinkhorn_done_flag

    with pytest.raises(ValueError, match="sinkhorn_done_flag requires dtype"):
        fused(
            x,
            res,
            pp,
            pc,
            pre_mix=pm,
            sinkhorn_done_flag=torch.zeros((1,), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="sinkhorn_done_flag requires shape"):
        fused(
            x,
            res,
            pp,
            pc,
            pre_mix=pm,
            sinkhorn_done_flag=torch.zeros((2,), dtype=torch.int32),
        )

    fused_no_wait = PreparedFusedMhcAllReducePostYNorm(
        (x, res, pp, pc),
        weights,
        runtime=roce_rt,
        session=object(),
        norm_eps=1e-6,
    )
    finalizers[-1]()
    with pytest.raises(ValueError, match="does not accept sinkhorn_done_flag"):
        fused_no_wait(
            x,
            res,
            pp,
            pc,
            pre_mix=pm,
            sinkhorn_done_flag=torch.zeros((1,), dtype=torch.int32),
        )

    # Post-finalize enable_wait_sinkhorn_flag leaves state unmutated on compile or allocation failure.
    prev_runner = fused_no_wait._roce_runner
    with monkeypatch.context() as patch:
        patch.setattr(
            mhc_overlap,
            "roce_prepare_mhc_post_y_norm",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom-prepare")),
        )
        with pytest.raises(RuntimeError, match="boom-prepare"):
            fused_no_wait.enable_wait_sinkhorn_flag()
    assert fused_no_wait.wait_sinkhorn_flag is False
    assert fused_no_wait.sinkhorn_done_flag is None
    assert fused_no_wait._roce_runner is prev_runner

    with monkeypatch.context() as patch:
        patch.setattr(
            mhc_overlap,
            "persistent_zeros",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom-oom")),
        )
        with pytest.raises(RuntimeError, match="boom-oom"):
            fused_no_wait.enable_wait_sinkhorn_flag()
    assert fused_no_wait.wait_sinkhorn_flag is False
    assert fused_no_wait.sinkhorn_done_flag is None
    assert fused_no_wait._roce_runner is prev_runner


def test_roce_rtt_hidden_sinkhorn_layer_linking_and_storage_dag(monkeypatch):
    """Verify real SplitLaggedMHC + RoCE linking and full _lower_storage DAG ordering for both boundaries."""
    from collections import deque

    from b12x.norm import mhc as _split_lagged
    from hyperflare_recipes.components import mhc_overlap
    from ignition.preparation.compilation import _lower_storage

    monkeypatch.setattr(
        _split_lagged,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= 128,
    )

    tokens, hidden = 4, 5120
    scratch = decoder.Scratch.allocate(tokens, 1, 4, "cpu")

    class Component:
        plan = object()

        def __init__(self, runtime=None):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True
            self._released = False
            self._auxiliary_stream = SimpleNamespace(cuda_stream=77)

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "ConcurrentSharedExpert",
        "PreparedEngram",
        "PreparedAllReduce",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: Component())
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        decoder,
        "_runtime_accepts",
        lambda rt, t: 0 < t.numel() * t.element_size() <= max(rt.max_size, rt.pipe_bytes),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.mhc_overlap.register_finalizer",
        lambda *a, **kw: None,
    )

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }

    def make_layer(idx: int, *, carry: bool, engram: object | None, defer_post: bool, rt):
        weights = SimpleNamespace(
            engram=engram,
            attention=None,
            residual=residual_weights,
            experts=SimpleNamespace(
                vision_correction=None, router=None, correction=None, experts=None, shared=None
            ),
        )
        return decoder.PreparedLayer(
            idx,
            weights,
            None,
            scratch,
            SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
            SimpleNamespace(config=SimpleNamespace(text=text)),
            None,
            shard=SimpleNamespace(world_size=4),
            mode="verify",
            runtime=rt,
            coordinator=None,
            session=object(),
            name=f"layer{idx}",
            workspace=FakeArena(),
            carry=carry,
            defer_post=defer_post,
        )

    rt = _make_live_roce_runtime(world_size=4, rank=0, device="cpu")
    l0 = make_layer(0, carry=False, engram=None, defer_post=True, rt=rt)
    l1 = make_layer(1, carry=True, engram=None, defer_post=True, rt=rt)
    l2 = make_layer(2, carry=False, engram=object(), defer_post=False, rt=rt)
    link_fused_mhc_layers([l0, l1, l2])

    # Boundary A: every layer's attention_hc <-> ffn_fused_mhc uses done_flag.
    for layer in (l0, l1, l2):
        assert layer.attention_hc.emit_done_flag is True
        assert layer.attention_hc.arrive_counter is not None
        assert layer.ffn_fused_mhc.wait_sinkhorn_flag is True
        assert layer.ffn_fused_mhc.sinkhorn_done_flag is not None

    # Boundary B: l0 -> l1 is linked for deferred RTT-hidden Sinkhorn; l1 -> l2 (engram) is not.
    assert l0.defer_mlp_reduce is True
    assert l0.defer_ffn_sinkhorn is True
    assert l0.ffn_hc.emit_done_flag is True
    assert l1.attn_fused_mhc.wait_sinkhorn_flag is True
    assert l1.attn_fused_mhc.sinkhorn_done_flag is not None
    assert l1.prev_ffn_hc is l0.ffn_hc
    assert l1.defer_mlp_reduce is False
    assert l1.defer_ffn_sinkhorn is False
    assert l1.ffn_hc.emit_done_flag is False

    # Trace a 2-layer forward (l0 -> l1) through make_fx + _lower_storage to prove
    # Sinkhorn launches AFTER Attention (not during QKV) and AFTER MoE (not during Router),
    # overlaps with RoCE fused mHC, and joins BEFORE downstream QKV/Router/SharedExpert.
    @torch.library.custom_op("flare::_test_rtt_stage_rw", mutates_args=("out",))
    def _stage_rw(inp: torch.Tensor, out: torch.Tensor, tag: int) -> None:
        pass

    @_stage_rw.register_fake
    def _fake_stage_rw(inp, out, tag):
        pass

    def _storage_root(node):
        seen = set()
        cur = node
        while isinstance(cur, torch.fx.Node) and cur not in seen:
            seen.add(cur)
            if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
                schema = cur.target._schema
                if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                    aliases = schema.returns[0].alias_info.before_set
                    nxt = None
                    for idx, arg_spec in enumerate(schema.arguments):
                        if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                            val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                            if isinstance(val, torch.fx.Node):
                                nxt = val
                                break
                    if nxt is not None:
                        cur = nxt
                        continue
            break
        return cur

    def _wire_stub_layer(layer, base_tag: int):
        def _attn(norm_in, metadata, selection, **kw):
            out = torch.empty_like(norm_in)
            _stage_rw(norm_in, out, base_tag + 1)
            return out, None, selection

        def _router_proj(norm_in):
            out = torch.empty((tokens, 16), dtype=torch.bfloat16)
            _stage_rw(norm_in, out, base_tag + 2)
            return out

        def _router(logits, **kw):
            ids = torch.empty((tokens, 2), dtype=torch.int32)
            wts = torch.empty((tokens, 2), dtype=torch.bfloat16)
            return SimpleNamespace(ids=ids, weights=wts, selected_logits=None)

        def _experts(norm_in, ids, wts, **kw):
            out = torch.empty_like(norm_in)
            _stage_rw(norm_in, out, base_tag + 3)
            return out

        def _shared(norm_in):
            out = torch.empty_like(norm_in)
            _stage_rw(norm_in, out, base_tag + 4)
            return out

        layer.attention = _attn
        layer.router_projection = _router_proj
        layer.router = _router
        layer.experts = _experts
        layer.shared = _shared
        layer.concurrent_shared = None
        layer.mlp_reduce = lambda x, **kw: x

    _wire_stub_layer(l0, 10)
    _wire_stub_layer(l1, 20)

    res_in = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    mix_in = torch.ones((tokens, 4), dtype=torch.float32)
    meta = SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64))

    def two_layer_forward():
        inc, pm, _, sel = l0((res_in,), mix_in, meta, None, None)
        assert len(inc) == 3 and pm is None
        inc2, pm2, _, _ = l1(inc, pm, meta, None, sel)
        return inc2[0].sum() + pm2.sum()

    gm = make_fx(
        two_layer_forward,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        _disable_torch_fn_metadata_mode=True,
    )()
    calls = _lower_storage(gm)
    lowered_ops = [
        n.target._schema.name
        for n in gm.graph.nodes
        if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
    ]
    assert "flare::snapshot" not in lowered_ops

    call_names = []
    call_tags = {}
    for idx, inv in enumerate(calls):
        op_name = (
            inv.target._schema.name
            if isinstance(inv.target, torch._ops.OpOverload)
            else str(inv.target)
        )
        call_names.append(op_name)
        if op_name == "flare::_test_rtt_stage_rw":
            call_tags[inv.leaves[2]] = idx

    storage_nodes = []
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = {_storage_root(x) for x in node.args[0] if isinstance(x, torch.fx.Node)}
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            storage_nodes.append((int(node.args[2]), reads, writes))

    adj = {h: set() for h, _, _ in storage_nodes}
    for i in range(len(storage_nodes)):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, len(storage_nodes)):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)

    def has_path(src: int, dst: int) -> bool:
        seen = {src}
        q = deque([src])
        while q:
            u = q.popleft()
            if u == dst:
                return True
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return False

    starts = [i for i, n in enumerate(call_names) if n == "flare::start_mhc_fn_sinkhorn"]
    joins = [i for i, n in enumerate(call_names) if n == "flare::join_mhc_fn_sinkhorn"]
    fused_ars = [i for i, n in enumerate(call_names) if n == "flare::cluster_mhc_allreduce_post_y_norm"]

    # Boundary A (l0 attn->ffn): l0_attn -> start[0] -> fused_ar[0] -> join[0] -> l0_router_proj
    assert has_path(call_tags[11], starts[0])
    assert has_path(starts[0], fused_ars[0])
    assert has_path(fused_ars[0], joins[0])
    assert has_path(joins[0], call_tags[12])
    assert has_path(joins[0], call_tags[13])

    # Boundary B (l0 ffn->l1 attn): l0_experts & l0_shared -> start[1] -> fused_ar[1] -> join[1] -> l1_attn
    assert has_path(call_tags[13], starts[1])
    assert has_path(call_tags[14], starts[1])
    assert has_path(starts[1], fused_ars[1])
    assert has_path(fused_ars[1], joins[1])
    assert has_path(joins[1], call_tags[21])

    # Boundary A (l1 attn->ffn): l1_attn -> start[2] -> fused_ar[2] -> join[2] -> l1_router_proj
    assert has_path(call_tags[21], starts[2])
    assert has_path(starts[2], fused_ars[2])
    assert has_path(fused_ars[2], joins[2])
    assert has_path(joins[2], call_tags[22])

    # Verify fallback when b12x lacks has_done_flag: RoCE keeps pre-RTT-hide wiring cleanly.
    monkeypatch.setattr(mhc_overlap, "_supports_readonly_fn_done_flag", lambda: False)
    l0_fb = make_layer(0, carry=False, engram=None, defer_post=True, rt=rt)
    l1_fb = make_layer(1, carry=True, engram=None, defer_post=False, rt=rt)
    link_fused_mhc_layers([l0_fb, l1_fb])
    assert l0_fb.attention_hc.emit_done_flag is False
    assert l0_fb.ffn_fused_mhc.wait_sinkhorn_flag is False
    assert l0_fb.defer_mlp_reduce is True
    assert l0_fb.defer_ffn_sinkhorn is False
    assert l1_fb.attn_fused_mhc.wait_sinkhorn_flag is False
    assert l1_fb.prev_ffn_hc is None


def test_staged_deferred3_carry_and_structural_signatures():
    """Verify staged.py deferred3 carry round-trip and structural signatures."""
    from hyperflare_recipes.recipes.deepseek41 import staged

    tokens, hidden = 4, 5120

    # 1. _layer_out_mode / _infer_standard_carry_layout / store+unpack for deferred3.
    layer_d3 = SimpleNamespace(
        defer_mlp_reduce=True,
        defer_ffn_sinkhorn=True,
        ffn_fused_mhc=SimpleNamespace(wait_sinkhorn_flag=True),
        attn_fused_mhc=None,
        post=None,
        prev_ffn_hc=None,
    )
    layer_d5 = SimpleNamespace(
        defer_mlp_reduce=True,
        defer_ffn_sinkhorn=False,
        ffn_fused_mhc=SimpleNamespace(wait_sinkhorn_flag=False),
        attn_fused_mhc=None,
        post=None,
        prev_ffn_hc=None,
    )
    layer_tail = SimpleNamespace(
        defer_mlp_reduce=False,
        defer_ffn_sinkhorn=False,
        ffn_fused_mhc=None,
        attn_fused_mhc=SimpleNamespace(wait_sinkhorn_flag=True),
        post=object(),
        prev_ffn_hc=object(),
    )
    assert staged._layer_out_mode(layer_d3) == "deferred3"
    assert staged._layer_out_mode(layer_d5) == "deferred5"

    layout = staged._infer_standard_carry_layout(
        [layer_d3, layer_tail], tokens=tokens, device=torch.device("cpu"), hidden=hidden
    )
    assert layout.has_deferred5 is True
    bundle = layout.allocate()
    routed = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    shared = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    res = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16)
    staged._store_outgoing_to_carry((routed, shared, res), None, bundle, layout, "deferred3")
    unpacked_inc, unpacked_mix = staged._unpack_incoming_from_carry(bundle, layout, "deferred3")
    assert len(unpacked_inc) == 3
    assert torch.equal(unpacked_inc[0], routed)
    assert torch.equal(unpacked_inc[1], shared)
    assert torch.equal(unpacked_inc[2], res)
    assert unpacked_mix.shape == (tokens, 4)

    # 2. _mhc_sig and _layer_structural_signature distinguish done_flag / wait_sinkhorn_flag / prev_ffn_hc.
    assert staged._mhc_sig(SimpleNamespace(emit_done_flag=False)) != staged._mhc_sig(
        SimpleNamespace(emit_done_flag=True)
    )
    sig_d3 = staged._layer_structural_signature(layer_d3, in_mode="single", out_mode="deferred3")
    sig_d5 = staged._layer_structural_signature(layer_d5, in_mode="single", out_mode="deferred5")
    assert sig_d3 != sig_d5
    layer_tail_no_wait = SimpleNamespace(
        **{**vars(layer_tail), "attn_fused_mhc": SimpleNamespace(wait_sinkhorn_flag=False), "prev_ffn_hc": None}
    )
    assert staged._layer_structural_signature(
        layer_tail, in_mode="deferred3", out_mode="single"
    ) != staged._layer_structural_signature(
        layer_tail_no_wait, in_mode="deferred3", out_mode="single"
    )


def test_prepared_layer_defers_engram_side_collective_after_deferred3_attn_fused_mhc():
    """Verify engram_side collective defers past deferred3 attn_fused_mhc."""
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    def _build_base_layer(call_order, recorded_deps):
        class _RunAttn:
            ratio = 0

            def __call__(self, normalized, metadata, selection, **kw):
                call_order.append("attention")
                return torch.zeros_like(normalized), None, selection

        class _RunHC:
            def __init__(self, label):
                self._label = label

            def post_y_norm(self, src, *, pre_mix, **kw):
                return src, src[:, 0, :], None, None

            def start_sinkhorn(self, residual, attended, trigger2=None, **kw):
                call_order.append((f"{self._label}.start_sinkhorn", trigger2, kw.get("done_flag") is not None))
                return SimpleNamespace(post_out=None, comb_out=None, pre_out=None)

            def finish_sinkhorn(self, pending, residual, anchors=()):
                call_order.append(f"{self._label}.finish_sinkhorn")

        class _RunFused:
            def __init__(self, label):
                self._label = label
                self.wait_sinkhorn_flag = True
                self.sinkhorn_done_flag = torch.zeros(1, dtype=torch.int32)

            def __call__(self, x, residual, post, comb, *, pre_mix, dependencies=(), input_addend=None, sinkhorn_done_flag=None):
                call_order.append(self._label)
                recorded_deps.append((self._label, tuple(dependencies)))
                return residual, x, None, None

        layer = PreparedLayer.__new__(PreparedLayer)
        layer.engram = None
        layer.engram_side = None
        layer.engram_side_stage1 = None
        layer.engram_side_stage2 = None
        layer.engram_low_prio_mode = "off"
        layer.has_image_mask = False
        layer.has_valid_tokens = False
        layer.steering = None
        layer.post = None
        layer.split_mhc = True
        layer.defer_mlp_reduce = False
        layer.defer_ffn_sinkhorn = True
        layer.attention = _RunAttn()
        layer.attention_hc = _RunHC("attn_hc")
        layer.prev_ffn_hc = _RunHC("prev_ffn_hc")
        layer.attn_fused_mhc = _RunFused("attn_fused_mhc")
        layer.ffn_fused_mhc = _RunFused("ffn_fused_mhc")
        layer.router_projection = lambda x: torch.zeros((x.shape[0], 4))
        layer.router = lambda logits, **kw: SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 1), dtype=torch.int64),
            weights=torch.ones((logits.shape[0], 1)),
            selected_logits=None,
        )
        layer.experts = lambda norm, ids, w, **kw: torch.zeros_like(norm)
        layer.shared = lambda norm: torch.zeros_like(norm)
        layer.concurrent_shared = None
        return layer

    # 1. len(incoming) == 3 (deferred3) defers engram_side collective until after attn_fused_mhc completes.
    call_order: list[object] = []
    recorded_deps: list[tuple[str, tuple[object, ...]]] = []
    layer = _build_base_layer(call_order, recorded_deps)

    class _RunEngramSide:
        def start_side(self, anchor, metadata):
            call_order.append("engram_side.start_side")
            return "side"

        def finish_side(self, side, dep):
            call_order.append("engram_side.finish_side")
            return torch.ones((4, 8), dtype=torch.bfloat16)

    layer.engram_side = _RunEngramSide()
    routed_in = torch.zeros((4, 8), dtype=torch.bfloat16)
    shared_in = torch.zeros((4, 8), dtype=torch.bfloat16)
    res_in = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    pm_in = torch.zeros((4, 4), dtype=torch.float32)
    meta = SimpleNamespace(token_ids=torch.zeros((4,), dtype=torch.int64), live_counts=torch.tensor([4]))
    idxs = SimpleNamespace(angles=None, position=None)
    handoff: list[torch.Tensor] = []
    layer._run((routed_in, shared_in, res_in), pm_in, meta, idxs, (None, None, None), engram_handoff=handoff)

    assert call_order.index("attn_fused_mhc") < call_order.index("engram_side.start_side")
    assert call_order.index("engram_side.start_side") < call_order.index("attention")
    assert len(handoff) == 1


def test_l2_prefetch_storage_views_and_roce_fused_mhc_wiring(monkeypatch):
    """Verify contiguous_storage_view, relocatable prefetch tensors, fake-tensor tracing, and staged signatures."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.recipes.deepseek41 import staged as ds41_staged

    # 1. contiguous_storage_view recovers zero-copy physical views for strided MXFP8Rows layouts.
    vals_phys = torch.arange(2 * 8 * 32, dtype=torch.uint8).view(2, 8, 32)
    vals_logical = vals_phys.permute(1, 2, 0)  # [M, K, L], non-contiguous
    assert not vals_logical.is_contiguous()
    vals_view = l2pf.contiguous_storage_view(vals_logical)
    assert vals_view is not None and vals_view.is_contiguous()
    assert vals_view.data_ptr() == vals_phys.data_ptr()
    assert vals_view.nbytes == vals_phys.nbytes

    sc_phys = torch.arange(1 * 2 * 3 * 32 * 4 * 4, dtype=torch.uint8).view(1, 2, 3, 32, 4, 4)
    sc_mma = sc_phys.permute(3, 4, 1, 5, 2, 0)  # [32, 4, m_tiles, 4, k_tiles, L]
    assert not sc_mma.is_contiguous()
    sc_view = l2pf.contiguous_storage_view(sc_mma)
    assert sc_view is not None and sc_view.is_contiguous()
    assert sc_view.data_ptr() == sc_phys.data_ptr()
    assert sc_view.nbytes == sc_phys.nbytes

    # Non-dense strided slice returns None cleanly.
    sliced = torch.zeros((8, 32), dtype=torch.uint8)[:, ::2]
    assert l2pf.contiguous_storage_view(sliced) is None

    # extract_linear_prefetch_tensors / extract_wo_prefetch_tensors handle MXFP8 and BF16 weights.
    lin_w = SimpleNamespace(weight=SimpleNamespace(values=vals_logical, scale_mma=sc_mma))
    lin_t = l2pf.extract_linear_prefetch_tensors(lin_w)
    assert len(lin_t) == 2 and all(t.is_contiguous() for t in lin_t)
    wo_w = SimpleNamespace(
        wo_a=SimpleNamespace(values=vals_logical, scale_mma=sc_mma),
        wo_b=SimpleNamespace(values=vals_phys.clone().permute(1, 2, 0), scale_mma=sc_phys.clone().permute(3, 4, 1, 5, 2, 0)),
    )
    wo_t = l2pf.extract_wo_prefetch_tensors(wo_w)
    assert len(wo_t) == 3 and all(t.is_contiguous() for t in wo_t)

    # 2. PreparedFusedMhcAllReducePostYNorm threads has_l2_prefetch & relocatable pf0..pf2 through custom_op.
    prepare_calls = []
    launch_calls = []
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(
        mhc_overlap,
        "roce_supports_mhc_post_y_norm",
        lambda runtime, tokens, hidden, dtype: True,
    )
    monkeypatch.setattr(
        mhc_overlap,
        "roce_prepare_mhc_post_y_norm",
        lambda runtime, hidden, eps, dtype, **kw: (prepare_calls.append(kw), object())[1],
    )
    monkeypatch.setattr(
        "b12x.preparation.load_programs",
        lambda obj: None,
    )
    monkeypatch.setattr(
        mhc_overlap,
        "roce_all_reduce_mhc_post_y_norm",
        lambda *args, **kw: launch_calls.append(kw),
    )

    rt = _make_live_roce_runtime(world_size=4, rank=0, device="cpu")
    tokens, hidden = 4, 64
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    w = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.zeros((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    fused = PreparedFusedMhcAllReducePostYNorm(
        (x, res, post, comb),
        w,
        runtime=rt,
        session=object(),
        norm_eps=1e-6,
        has_addend=False,
        emit_mxfp8=False,
    )
    pf0 = torch.zeros((16, 64), dtype=torch.uint8)
    pf1 = torch.zeros((8, 64), dtype=torch.uint8)
    assert fused.set_l2_prefetch_tensors((pf0, pf1)) is True
    assert fused.has_l2_prefetch is True
    fused.enable_wait_sinkhorn_flag()
    fused._finalize()
    assert prepare_calls[-1]["has_l2_prefetch"] is True
    assert prepare_calls[-1]["wait_sinkhorn_flag"] is True

    # Verify custom_op passes pf0/pf1 as tensor inputs (relocatable, not mutated) in FX graph.
    def _traced_call(x_in, res_in, post_in, comb_in, pre_in):
        out, y, _, _ = fused(
            x_in,
            res_in,
            post_in,
            comb_in,
            pre_mix=pre_in,
            sinkhorn_done_flag=fused.sinkhorn_done_flag,
        )
        return out, y

    gm = make_fx(
        _traced_call,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        _disable_torch_fn_metadata_mode=True,
    )(x, res, post, comb, pre_mix)
    schema = torch.ops.flare.cluster_mhc_allreduce_post_y_norm.default._schema
    mutated = {arg.name for arg in schema.arguments if arg.alias_info and arg.alias_info.is_write}
    assert not (mutated & {"pf0", "pf1", "pf2"})
    op_names = [
        n.target._schema.name
        for n in gm.graph.nodes
        if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
    ]
    assert "flare::cluster_mhc_allreduce_post_y_norm" in op_names

    # Verify l2_prefetch_tma rejects non-CUDA tensors and traces cleanly with CUDA FakeTensors.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with pytest.raises(ValueError, match="requires CUDA tensors"):
        l2pf._l2_prefetch_tma_op(pf0, pf1, None, 11_000, 250, 4)
    with FakeTensorMode():
        fake_pf0 = torch.empty((16, 64), dtype=torch.uint8, device="cuda:0")
        fake_pf1 = torch.empty((8, 64), dtype=torch.uint8, device="cuda:0")
        gm_pf = make_fx(lambda a, b: l2pf._l2_prefetch_tma_op(a, b, None, 11_000, 250, 4))(
            fake_pf0, fake_pf1
        )
    pf_op_names = [
        n.target._schema.name
        for n in gm_pf.graph.nodes
        if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
    ]
    assert "flare::l2_prefetch_tma" in pf_op_names

    # Eager call forwards pf0, pf1, pf2=None, has_l2_prefetch=True to roce_all_reduce_mhc_post_y_norm.
    fused(x, res, post, comb, pre_mix=pre_mix, sinkhorn_done_flag=fused.sinkhorn_done_flag)
    assert launch_calls[-1]["has_l2_prefetch"] is True
    assert launch_calls[-1]["pf0"] is pf0
    assert launch_calls[-1]["pf1"] is pf1
    assert launch_calls[-1]["pf2"] is None

    # 3. staged.py preserves deferred3 carry mode and L2 prefetch signatures.
    l_def3 = SimpleNamespace(
        defer_ffn_sinkhorn=True,
        defer_mlp_reduce=True,
        ffn_fused_mhc=object(),
        post=None,
    )
    assert ds41_staged._layer_out_mode(l_def3) == "deferred3"

    # 4. _mhc_grid_blocks expands small-token launches up to 8 CTAs only when has_l2_prefetch=True.
    from hyperflare_recipes.components._roce_mhc_post_y_norm_cute import _mhc_grid_blocks

    assert _mhc_grid_blocks(1, 32, has_l2_prefetch=False) == 1
    assert _mhc_grid_blocks(4, 32, has_l2_prefetch=False) == 4
    assert _mhc_grid_blocks(1, 32, has_l2_prefetch=True) == 8
    assert _mhc_grid_blocks(4, 32, has_l2_prefetch=True) == 8
    assert _mhc_grid_blocks(4, 4, has_l2_prefetch=True) == 4
    assert _mhc_grid_blocks(16, 32, has_l2_prefetch=True) == 16


def test_set_l2_prefetch_tensors_after_finalize_refreshes_runner_and_key(monkeypatch):
    """Post-finalization set_l2_prefetch_tensors replaces both _roce_runner and _roce_expected_key."""
    from hyperflare_recipes.components import mhc_overlap

    prepare_calls = []
    launch_calls = []
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(
        mhc_overlap,
        "roce_supports_mhc_post_y_norm",
        lambda runtime, tokens, hidden, dtype: True,
    )

    def _fake_prepare(runtime, hidden, eps, dtype, **kw):
        prepare_calls.append(dict(kw))
        return SimpleNamespace(
            _process_key=("roce-runner", bool(kw.get("wait_sinkhorn_flag", False)), bool(kw.get("has_l2_prefetch", False))),
            has_l2_prefetch=bool(kw.get("has_l2_prefetch", False)),
            wait_sinkhorn_flag=bool(kw.get("wait_sinkhorn_flag", False)),
        )

    def _fake_launch(*args, **kw):
        runner = kw["launcher"]
        if kw.get("has_l2_prefetch", False) and not getattr(runner, "has_l2_prefetch", False):
            raise ValueError(
                "RoCE fused mHC launcher compiled with has_l2_prefetch=False does not accept prefetch ranges"
            )
        launch_calls.append(kw)

    monkeypatch.setattr(mhc_overlap, "roce_prepare_mhc_post_y_norm", _fake_prepare)
    monkeypatch.setattr("b12x.preparation.load_programs", lambda obj: None)
    monkeypatch.setattr(mhc_overlap, "roce_all_reduce_mhc_post_y_norm", _fake_launch)

    rt = _make_live_roce_runtime(world_size=4, rank=0, device="cpu")
    tokens, hidden = 4, 64
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((tokens, 4), dtype=torch.float32)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32)
    w = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.zeros((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    fused = PreparedFusedMhcAllReducePostYNorm(
        (x, res, post, comb),
        w,
        runtime=rt,
        session=object(),
        norm_eps=1e-6,
        has_addend=False,
        emit_mxfp8=False,
        wait_sinkhorn_flag=True,
    )
    # Finalize BEFORE binding prefetch tensors (initial runner compiled with has_l2_prefetch=False).
    fused._finalize()
    initial_runner = fused._roce_runner
    assert initial_runner is not None
    assert initial_runner.has_l2_prefetch is False
    assert initial_runner.wait_sinkhorn_flag is True
    assert fused._roce_expected_key == ("roce-runner", True, False)

    # Bind prefetch tensors AFTER finalization: runner and key must both refresh.
    pf0 = torch.zeros((16, 64), dtype=torch.uint8)
    assert fused.set_l2_prefetch_tensors((pf0,)) is True
    assert fused._roce_runner is not initial_runner
    assert fused._roce_runner.has_l2_prefetch is True
    assert fused._roce_runner.wait_sinkhorn_flag is True
    assert fused._roce_expected_key == ("roce-runner", True, True)
    assert len(prepare_calls) == 2

    # Launch must pass the refreshed runner and key without raising ValueError.
    fused(x, res, post, comb, pre_mix=pre_mix, sinkhorn_done_flag=fused.sinkhorn_done_flag)
    assert len(launch_calls) == 1
    assert launch_calls[0]["launcher"] is fused._roce_runner
    assert fused._roce_expected_key == fused._roce_runner._process_key
    assert launch_calls[0]["has_l2_prefetch"] is True
    assert launch_calls[0]["pf0"] is pf0

    # Re-binding prefetch tensors after has_l2_prefetch is already True does not re-prepare.
    pf1 = torch.zeros((8, 64), dtype=torch.uint8)
    assert fused.set_l2_prefetch_tensors((pf0, pf1)) is True
    assert len(prepare_calls) == 2


def test_prepared_l2_prefetch_registers_low_priority_and_preserves_distinct_meta_storages(monkeypatch):
    """PreparedL2Prefetch registers low_priority=True with caller purpose; meta/zero-ptr views stay distinct."""
    from hyperflare_recipes.components import _l2_prefetch_cute as l2pf
    from hyperflare_recipes.components import side_streams

    reg_calls = []
    monkeypatch.setattr(
        side_streams,
        "register",
        lambda fn, purpose, device, **kw: (reg_calls.append((purpose, device, kw)), SimpleNamespace())[1],
    )
    monkeypatch.setattr(l2pf, "register_finalizer", lambda session, fn: None)

    t0 = torch.empty((16, 64), dtype=torch.uint8, device="meta")
    t1 = torch.empty((16, 64), dtype=torch.uint8, device="meta")
    collected = l2pf.collect_prefetch_tensors((t0, t1, t0), device=torch.device("meta"), max_count=3)
    assert len(collected) == 2

    fake_cuda_view = SimpleNamespace(
        device=torch.device("cuda", 0),
        nbytes=1024,
        data_ptr=lambda: 0,
        untyped_storage=lambda: object(),
    )
    monkeypatch.setattr(l2pf, "collect_prefetch_tensors", lambda *a, **kw: (fake_cuda_view,))
    pf = l2pf.PreparedL2Prefetch(
        (t0,),
        device=torch.device("cuda", 0),
        max_ns=10_000,
        purpose="ds41-l2-prefetch",
        session=object(),
    )
    assert pf.active is True
    assert pf.purpose == "ds41-l2-prefetch"
    assert pf.low_priority is True
    assert len(reg_calls) == 1
    assert reg_calls[0][0] == "ds41-l2-prefetch"
    assert reg_calls[0][2]["low_priority"] is True


def test_concurrent_shared_expert_release_preinit_rejects_split_down():
    """release_preinit fails closed for both defer_launch=True (launch_order=1) and split_down=True (launch_order=2)."""
    from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert, PendingSharedExpert

    owner = ConcurrentSharedExpert.__new__(ConcurrentSharedExpert)
    owner.outputs = None
    dummy_out = torch.zeros((4, 8), dtype=torch.bfloat16)
    pending = PendingSharedExpert(
        source=dummy_out,
        external_encoded=[],
        outputs=[dummy_out, dummy_out, dummy_out],
        workspace=dummy_out,
        encoded=[],
    )
    for launch_order in (1, 2):
        owner.launch_order = launch_order
        owner._defer_launch = launch_order == 1
        with pytest.raises(ValueError, match="release_preinit cannot be used"):
            owner.release_preinit(pending, dummy_out)

