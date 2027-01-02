# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU regression tests for DeepSeek-V4.1 export blockers."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import inspect
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components.collectives import packed_broadcast_layout
from hyperflare_recipes.components.packed_speculation import (
    PreparedPackedSpeculativeRound,
    _pack_confidence_and_valid_kernel,
    _packed_round_prologue_kernel,
    _unpack_and_publish_confidence_kernel,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    _CaptureCollectives,
    _capture_collective_target,
    _release_preparation_session_owners,
)
from hyperflare_recipes.recipes.deepseek41.staged import (
    _PackedProposalStage,
    _ProposalCarryLayout,
)
from ignition.preparation.collectives import WARMUP_SPIN_LIMIT, warmup_wait

_TRITON_LAUNCH_META = frozenset(
    {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion"}
)


class _CudaFlagTensor(torch.Tensor):
    """CPU-backed tensor subclass that reports ``is_cuda=True`` for CPU kernel-dispatch tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        del types
        if kwargs is None:
            kwargs = {}
        plain_args = [
            a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args
        ]
        plain_kwargs = {
            k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v)
            for k, v in kwargs.items()
        }
        out = func(*plain_args, **plain_kwargs)
        if func is torch.Tensor.long and isinstance(out, torch.Tensor):
            return cls(out)
        if func is torch.Tensor.__getitem__ and isinstance(out, torch.Tensor):
            return cls(out)
        return out


@dataclass
class _FakeProposal:
    before: torch.Tensor
    active: torch.Tensor
    candidates: torch.Tensor
    drafts: torch.Tensor
    valid: torch.Tensor
    confidence: torch.Tensor
    rotary_offsets: torch.Tensor | None = None
    tile_masses: torch.Tensor | None = None
    norm_stats: torch.Tensor | None = None

    @classmethod
    def make(
        cls, batch: int, drafts: int, width: int, device: torch.device
    ) -> _FakeProposal:
        candidates = torch.arange(
            batch * width, dtype=torch.int64, device=device
        ).reshape(batch, width)
        return cls(
            before=torch.full((batch,), 4, dtype=torch.int64, device=device),
            active=torch.ones((batch,), dtype=torch.bool, device=device),
            candidates=candidates,
            drafts=candidates[:, 1 : 1 + drafts],
            valid=torch.ones((batch, drafts), dtype=torch.bool, device=device),
            confidence=torch.full(
                (batch, drafts), 0.75, dtype=torch.float32, device=device
            ),
        )


def _make_fused_gather_packed_round(
    *, batch: int, drafts: int, fuse_decode_prologue: bool, world: int = 2
):
    width = drafts + 1
    cap = max(16, batch * 2)
    out_d = max(drafts, 7)
    device = torch.device("cpu")

    offsets, size = packed_broadcast_layout(
        (
            ((batch, drafts), torch.float32),
            ((batch,), torch.int64),
            ((batch,), torch.int32),
            ((batch,), torch.bool),
            ((batch,), torch.bool),
        )
    )
    row_bytes = 256
    rows = (size + row_bytes - 1) // row_bytes
    send_shape = (rows, row_bytes)

    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=_CudaFlagTensor(
                torch.arange(cap, dtype=torch.int32, device=device)
            ),
            row_generations=torch.ones(cap, dtype=torch.int64, device=device),
            query_lengths=torch.full((cap,), width, dtype=torch.int32, device=device),
            request_state_rows=torch.arange(
                cap, dtype=torch.int64, device=device
            ).unsqueeze(1),
            live_rows=torch.tensor([batch], dtype=torch.int32, device=device),
        ),
        requests=SimpleNamespace(
            capacity=cap,
            generation=torch.ones(cap, dtype=torch.int64, device=device),
            status=torch.ones(cap, dtype=torch.int32, device=device),
        ),
        frame=torch.tensor([0], dtype=torch.int32, device=device),
    )

    proposal = _FakeProposal.make(batch, drafts, width, device)
    source = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=width,
        probability_shape=(batch, drafts, 16),
        propose=lambda *, advance_rng=False, probabilities=None, **kw: proposal,
        commit_draft_rng=lambda *, proposal: None,
    )
    target = SimpleNamespace(
        width=width,
        target_token_capacity=batch * width,
        supports_early_engram_publish=False,
    )

    def _fake_gather(send_bf16: torch.Tensor) -> torch.Tensor:
        assert send_bf16.dtype == torch.bfloat16
        assert send_bf16.shape == (rows, row_bytes // 2)
        return torch.zeros(
            (rows, (row_bytes * world) // 2), dtype=torch.bfloat16, device=device
        )

    confidence_tensor = torch.full(
        (batch, drafts), 0.85, dtype=torch.float32, device=device
    )
    prefix_limits = torch.full((cap,), width, dtype=torch.int32, device=device)
    packed = SimpleNamespace(
        source=source,
        target=target,
        prefix_limits=prefix_limits,
        admission_limits=lambda confidence: prefix_limits[:confidence.shape[0]],
        confidence_output=torch.zeros(
            (2, cap, out_d), dtype=torch.float32, device=device
        ),
        confidence_head=lambda _prop: confidence_tensor,
        world=world,
        fuse_decode_prologue=fuse_decode_prologue,
        early_engram_publish=False,
        _can_defer_early_prefetch=False,
        on_tokens_ready=None,
        fused_gather=True,
        gather=_fake_gather,
        broadcast=None,
        validation=None,
        validation_shape=None,
        send_shape=send_shape,
        slot_offset=offsets[1],
        pl_offset=offsets[2],
        sv_offset=offsets[3],
        sub_offset=offsets[4],
        row_bytes=row_bytes,
        allocator=lambda conf, slots, sub, sv, plim, qlen: torch.ones(
            (batch,), dtype=torch.bool, device=device
        ),
        _maybe_publish_early_engram=lambda *args, **kwargs: None,
    )
    layout = _ProposalCarryLayout(
        batch=batch,
        drafts=drafts,
        width=width,
        prob_shape=(batch, drafts, 16),
        has_rotary_offsets=False,
        has_tile_masses=False,
        tile_masses_shape=(),
        has_norm_stats=False,
        norm_stats_shape=(),
        device=device,
    )
    return packed, layout, confidence_tensor, proposal, offsets, row_bytes


def _record_triton_calls(monkeypatch):
    """Intercept ``torch.library.wrap_triton`` and bind every call against ``kernel.fn``."""
    recorded: list[tuple[object, object, dict[str, object]]] = []

    def _fake_wrap_triton(kernel):
        sig = inspect.signature(kernel.fn)

        class _Launcher:
            def __getitem__(self, grid):
                def _invoke(*args, **kwargs):
                    meta_stripped = {
                        k: v for k, v in kwargs.items() if k not in _TRITON_LAUNCH_META
                    }
                    bound = sig.bind(*args, **meta_stripped)
                    recorded.append((kernel, grid, dict(bound.arguments)))

                return _invoke

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)
    return recorded


def _kernel_call_summary(bound_args: dict[str, object]) -> dict[str, object]:
    """Normalize bound arguments to shapes/dtypes for tensors and exact values for scalars."""
    summary: dict[str, object] = {}
    for name, value in bound_args.items():
        if isinstance(value, torch.Tensor):
            summary[name] = (tuple(value.shape), value.dtype)
        else:
            summary[name] = value
    return summary


@pytest.mark.parametrize("batch,drafts", [(6, 7), (4, 5)])
@pytest.mark.parametrize("fuse_decode_prologue", [False, True])
def test_packed_proposal_stage_fused_gather_matches_triton_kernel_signatures(
    monkeypatch, batch: int, drafts: int, fuse_decode_prologue: bool
):
    """_PackedProposalStage binds every tensor and constexpr parameter of the fused-gather kernels."""
    packed, layout, confidence_tensor, proposal, offsets, row_bytes = (
        _make_fused_gather_packed_round(
            batch=batch,
            drafts=drafts,
            fuse_decode_prologue=fuse_decode_prologue,
            world=3,
        )
    )
    stage = _PackedProposalStage(packed, layout)
    assert stage.slot_offset == offsets[1]
    assert stage.pl_offset == offsets[2]
    assert stage.sv_offset == offsets[3]
    assert stage.sub_offset == offsets[4]
    assert stage.row_bytes == row_bytes
    assert stage.send_shape == packed.send_shape

    stage_calls = _record_triton_calls(monkeypatch)
    # When fuse_decode_prologue=True, torch.empty((batch,), dtype=int64, device=row_slots.device)
    # returns a plain CPU tensor (is_cuda=False) unless slots inherits _CudaFlagTensor.
    if fuse_decode_prologue:
        orig_empty = torch.empty

        def _empty_cuda_flag(*args, **kwargs):
            tensor = orig_empty(*args, **kwargs)
            if tuple(tensor.shape) == (batch,) and tensor.dtype == torch.int64:
                return _CudaFlagTensor(tensor)
            return tensor

        monkeypatch.setattr(torch, "empty", _empty_cuda_flag)

    outputs = stage()
    assert len(outputs) == layout.stem_count + layout.verify_count

    expected_kernels = (
        [
            _packed_round_prologue_kernel,
            _pack_confidence_and_valid_kernel,
            _unpack_and_publish_confidence_kernel,
        ]
        if fuse_decode_prologue
        else [_pack_confidence_and_valid_kernel, _unpack_and_publish_confidence_kernel]
    )
    assert [kernel for kernel, _, _ in stage_calls] == expected_kernels

    pack_call = next(
        args
        for kernel, _, args in stage_calls
        if kernel is _pack_confidence_and_valid_kernel
    )
    unpack_call = next(
        args
        for kernel, _, args in stage_calls
        if kernel is _unpack_and_publish_confidence_kernel
    )

    assert pack_call["Conf"] is confidence_tensor
    assert pack_call["Active"] is proposal.active
    assert (
        tuple(pack_call["Slots"].shape) == (batch,)
        and pack_call["Slots"].dtype == torch.int64
    )
    assert (
        tuple(pack_call["PrefixLimits"].shape) == (batch,)
        and pack_call["PrefixLimits"].dtype == torch.int32
    )
    assert (
        tuple(pack_call["Submitted"].shape) == (batch,)
        and pack_call["Submitted"].dtype == torch.bool
    )
    assert (
        tuple(pack_call["Send"].shape) == packed.send_shape
        and pack_call["Send"].dtype == torch.uint8
    )
    assert pack_call["CONF_STRIDE"] == confidence_tensor.stride(0)
    assert pack_call["B"] == batch
    assert pack_call["D"] == drafts
    assert pack_call["SLOT_OFFSET"] == offsets[1]
    assert pack_call["PL_OFFSET"] == offsets[2]
    assert pack_call["SV_OFFSET"] == offsets[3]
    assert pack_call["SUB_OFFSET"] == offsets[4]
    assert pack_call["BLOCK_B"] == triton.next_power_of_2(batch)

    cap = packed.confidence_output.shape[1]
    out_d = packed.confidence_output.shape[2]
    assert tuple(unpack_call["Received"].shape) == (
        packed.send_shape[0],
        row_bytes * packed.world,
    )
    assert unpack_call["Received"].dtype == torch.uint8
    assert unpack_call["Frame"] is packed.source.owner.frame
    assert unpack_call["ConfFrameOut"] is packed.confidence_output
    assert unpack_call["B"] == batch
    assert unpack_call["D"] == drafts
    assert unpack_call["CAP"] == cap
    assert unpack_call["OUT_D"] == out_d
    assert unpack_call["SLOT_OFFSET"] == offsets[1]
    assert unpack_call["PL_OFFSET"] == offsets[2]
    assert unpack_call["SV_OFFSET"] == offsets[3]
    assert unpack_call["SUB_OFFSET"] == offsets[4]
    assert unpack_call["ROW_BYTES"] == row_bytes
    assert unpack_call["WORLD"] == packed.world
    assert unpack_call["BLOCK_CAP"] == triton.next_power_of_2(cap)

    # Verify full signature parity against PreparedPackedSpeculativeRound.__call__
    # (stop cleanly right after the fused-gather allocator by making target.commit raise a sentinel).
    class _StopAfterProposal(Exception):
        pass

    packed.target.commit = lambda *a, **kw: (_ for _ in ()).throw(_StopAfterProposal())
    packed.target.verify = lambda *a, **kw: (_ for _ in ()).throw(_StopAfterProposal())
    ref_calls = _record_triton_calls(monkeypatch)
    with pytest.raises(_StopAfterProposal):
        PreparedPackedSpeculativeRound.__call__(packed)

    ref_pack = next(
        args
        for kernel, _, args in ref_calls
        if kernel is _pack_confidence_and_valid_kernel
    )
    ref_unpack = next(
        args
        for kernel, _, args in ref_calls
        if kernel is _unpack_and_publish_confidence_kernel
    )
    assert _kernel_call_summary(pack_call) == _kernel_call_summary(ref_pack)
    assert _kernel_call_summary(unpack_call) == _kernel_call_summary(ref_unpack)


def test_release_preparation_session_owners_public_private_and_absent():
    """_release_preparation_session_owners prefers public clear_tuning_owners, falls back to private, and never crashes."""
    calls: list[str] = []

    class _PublicAndPrivateSession:
        def clear_tuning_owners(self):
            calls.append("clear_tuning_owners")

        def _clear_tuning_owners(self):
            calls.append("_clear_tuning_owners")

        def release_example_owners(self):
            calls.append("release_example_owners")

        def reclaim_programs(self):
            calls.append("reclaim_programs")

    class _PrivateOnlySession:
        """Matches RecordedPreparationSession on NVIDIA/hyperflare-inference:main."""

        def _clear_tuning_owners(self):
            calls.append("_clear_tuning_owners")

        def reclaim_programs(self):
            calls.append("reclaim_programs")

    class _NeitherSession:
        clear_tuning_owners = None

        def release_example_owners(self):
            calls.append("release_example_owners")

    _release_preparation_session_owners(
        _PublicAndPrivateSession(), tight_tp3_resident=True
    )
    assert calls == [
        "clear_tuning_owners",
        "release_example_owners",
        "reclaim_programs",
    ]

    calls.clear()
    _release_preparation_session_owners(_PrivateOnlySession(), tight_tp3_resident=True)
    assert calls == ["_clear_tuning_owners", "reclaim_programs"]

    calls.clear()
    _release_preparation_session_owners(_NeitherSession(), tight_tp3_resident=True)
    assert calls == ["release_example_owners"]

    calls.clear()
    _release_preparation_session_owners(SimpleNamespace(), tight_tp3_resident=True)
    assert calls == []

    calls.clear()
    _release_preparation_session_owners(
        _PublicAndPrivateSession(), tight_tp3_resident=False
    )
    assert calls == ["release_example_owners", "reclaim_programs"]

    calls.clear()
    _release_preparation_session_owners(_PrivateOnlySession(), tight_tp3_resident=False)
    assert calls == ["reclaim_programs"]


def test_capture_collective_target_selection():
    """_capture_collective_target returns a single object or wraps two distinct runtimes."""
    c1 = object()
    c2 = object()
    assert _capture_collective_target(None, None) is None
    assert _capture_collective_target(c1, None) is c1
    assert _capture_collective_target(None, c2) is c2
    assert _capture_collective_target(c1, c1) is c1
    wrapped = _capture_collective_target(c1, c2)
    assert isinstance(wrapped, _CaptureCollectives)
    assert wrapped._items == (c1, c2)


def test_capture_collectives_order_dedup_none_and_unwind():
    """_CaptureCollectives enters distinct non-None collectives in order and unwinds LIFO on errors."""
    events: list[tuple[str, str, object]] = []

    class _FakeCollective:
        def __init__(self, name: str, *, fail_enter: bool = False):
            self.name = name
            self.fail_enter = fail_enter

        @contextlib.contextmanager
        def capture(self, *, stream=None):
            events.append(("enter", self.name, stream))
            if self.fail_enter:
                raise RuntimeError(f"enter failed: {self.name}")
            try:
                yield
            finally:
                events.append(("exit", self.name, stream))

    c1 = _FakeCollective("decode")
    c2 = _FakeCollective("prefill")
    stream_a = object()
    stream_b = object()

    wrapper = _CaptureCollectives(None, c1, c2, c1, None, c2)
    with wrapper.capture(stream=stream_a):
        events.append(("body", "ok", stream_a))
    assert events == [
        ("enter", "decode", stream_a),
        ("enter", "prefill", stream_a),
        ("body", "ok", stream_a),
        ("exit", "prefill", stream_a),
        ("exit", "decode", stream_a),
    ]

    # Positional stream argument is accepted just like b12x collective.capture(stream).
    events.clear()
    with wrapper.capture(stream_b):
        pass
    assert events == [
        ("enter", "decode", stream_b),
        ("enter", "prefill", stream_b),
        ("exit", "prefill", stream_b),
        ("exit", "decode", stream_b),
    ]

    # Exception in body unwinds in reverse order.
    events.clear()
    with pytest.raises(ValueError, match="body boom"):
        with wrapper.capture(stream=stream_a):
            raise ValueError("body boom")
    assert events == [
        ("enter", "decode", stream_a),
        ("enter", "prefill", stream_a),
        ("exit", "prefill", stream_a),
        ("exit", "decode", stream_a),
    ]

    # Exception entering second collective unwinds first collective cleanly.
    events.clear()
    failing = _FakeCollective("failing", fail_enter=True)
    with pytest.raises(RuntimeError, match="enter failed: failing"):
        with _CaptureCollectives(c1, failing).capture(stream=stream_a):
            raise AssertionError("body must not run")
    assert events == [
        ("enter", "decode", stream_a),
        ("enter", "failing", stream_a),
        ("exit", "decode", stream_a),
    ]

    # All-None wrapper is a clean no-op.
    empty = _CaptureCollectives(None, None)
    with empty.capture(stream=stream_a):
        pass


def test_capture_collectives_forwards_spin_limit_for_warmup_wait():
    """_CaptureCollectives forwards spin_limit reads/writes so warmup_wait widens and restores every RoCE runtime."""
    coordinator = SimpleNamespace(spans_hosts=True)

    # PCIe runtimes without spin_limit leave warmup_wait as a no-op.
    pcie_a = SimpleNamespace()
    pcie_b = SimpleNamespace()
    pcie_wrapper = _CaptureCollectives(pcie_a, pcie_b)
    assert pcie_wrapper.spin_limit is None
    with warmup_wait(pcie_wrapper, coordinator):
        assert not hasattr(pcie_a, "spin_limit")
        assert not hasattr(pcie_b, "spin_limit")

    # RoCE runtimes with distinct spin limits are widened during warmup and restored on exit and error.
    roce_a = SimpleNamespace(spin_limit=20_000_000)
    roce_b = SimpleNamespace(spin_limit=30_000_000)
    mixed_wrapper = _CaptureCollectives(roce_a, pcie_a, roce_b)
    assert mixed_wrapper.spin_limit == 20_000_000

    with warmup_wait(mixed_wrapper, coordinator):
        assert roce_a.spin_limit == WARMUP_SPIN_LIMIT
        assert roce_b.spin_limit == WARMUP_SPIN_LIMIT
        assert not hasattr(pcie_a, "spin_limit")
    assert roce_a.spin_limit == 20_000_000
    assert roce_b.spin_limit == 30_000_000

    with pytest.raises(RuntimeError, match="warmup failure"):
        with warmup_wait(mixed_wrapper, coordinator):
            assert roce_a.spin_limit == WARMUP_SPIN_LIMIT
            assert roce_b.spin_limit == WARMUP_SPIN_LIMIT
            raise RuntimeError("warmup failure")
    assert roce_a.spin_limit == 20_000_000
    assert roce_b.spin_limit == 30_000_000


def _dfly2_cpu_model_config():
    from hyperflare_recipes.recipes.deepseek41.config import (
        DFly2Config,
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
    )

    draft = DFly2Config(
        layers=3,
        block_size=6,
        noise_token=128799,
        target_kv_layers=(28, 32, 36),
        target_index_layers=(28, 32, 36),
        index_topk=512,
        experts=128,
        top_k=3,
        correction_intermediate=5120,
        mtp_fusion="slot0",
        max_block_slots=16,
    )
    text = {
        "num_hidden_layers": 40,
        "hidden_size": 5120,
        "sliding_window": 128,
        "rms_norm_eps": 1e-6,
        **QUALIFIED_ENCODER_SCHEDULE,
    }
    return ModelConfig(text, {}, None, draft_override=draft)


def test_dfly2_target_decoder_wiring_and_attention_guard(monkeypatch):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import attention, decoder
    from hyperflare_recipes.recipes.deepseek41.decoder import Scratch
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    model_cfg = _dfly2_cpu_model_config()
    captured_dfly_layers = []

    class _CpuRingCommit:
        def __init__(self, *args, staging=None, **_kwargs):
            self.staging = staging

        def functional(self, **_kwargs):
            self.staging = None
            return self

    class _FakeLayer:
        def __init__(self, index, layer_weights, tables, layer_scratch, layer_metadata, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            captured_dfly_layers.append(kwargs["dfly_target_layer"])

    class _FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing

    @dataclass(frozen=True)
    class _FakeLayerWeights:
        engram: object
        attention: dict

    monkeypatch.setattr(decoder, "PreparedRingCommit", _CpuRingCommit)
    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder,
        "PreparedEmbedding",
        lambda *args, **kwargs: SimpleNamespace(functional=lambda **kw: None),
    )
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *args, **kwargs: None)

    pool = ContinuationPool.allocate(model_cfg, 8, 2, "cpu", dfly2=True)
    layers = tuple(_FakeLayerWeights(engram=None, attention={}) for _ in range(40))
    weights = SimpleNamespace(
        config=model_cfg,
        draft=SimpleNamespace(),
        layers=layers,
        shard=TensorParallelShard(0, 4),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    meta = Metadata.allocate(16, 2, 2, "cpu", samples=12, max_query_tokens=6)
    storage = Scratch.allocate(16, 12, 4, "cpu")
    dec = decoder.PreparedDecoder(
        weights,
        None,
        storage.rows(16, 12),
        meta,
        pool,
        mode="verify",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="dfly2_verify",
        workspace=None,
        examples={},
    )

    assert dec.dfly2_indices is True
    assert dec.index_capture_layers == model_cfg.draft.target_index_layers
    assert dec.auxiliary_shape == (meta.token_ids.numel(), 3, 512)
    assert dec.auxiliary_dtype is torch.int32
    assert len(captured_dfly_layers) == 40
    assert all(layer_id is None for layer_id in captured_dfly_layers)

    with pytest.raises(ValueError, match="dfly_target_layer is only valid in draft attention mode"):
        attention.PreparedAttention(
            28,
            {},
            None,
            storage.rows(16, 12),
            meta,
            pool,
            None,
            mode="verify",
            world=4,
            session=None,
            name="verify_guard",
            workspace=None,
            dfly_target_layer=28,
        )


def test_dfly2_context_accepts_verify_pending_and_angles_on_cpu(monkeypatch):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import dfly2
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    model_cfg = _dfly2_cpu_model_config()
    pool = ContinuationPool.allocate(model_cfg, 8, 2, "cpu", dfly2=True)
    for ordinal in range(3):
        pool.draft_index(ordinal).fill_(-7)

    def _cpu_save_hidden(src, dst, rows, active):
        dst[rows[active]] = src[active]

    monkeypatch.setattr(dfly2, "save_hidden", _cpu_save_hidden)

    starts = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    lengths = torch.tensor([6, 0, 4, 5], dtype=torch.int32)
    state_rows = torch.tensor([2, 1, 5, 6], dtype=torch.int64)
    pages = torch.zeros((4, 2), dtype=torch.int32)
    toks = torch.zeros((4, 6), dtype=torch.int64)
    meta = Metadata.pack(
        starts,
        lengths,
        state_rows,
        pages,
        toks,
        torch.tensor([4], dtype=torch.int32),
        token_capacity=24,
        sample_count=24,
        max_query_tokens=6,
    )
    aux = torch.arange(24 * 3 * 512, dtype=torch.int32).view(24, 3, 512)
    weights = SimpleNamespace(config=model_cfg)
    ctx = dfly2.PreparedDFly2Context(
        weights, aux, meta, pool, session=None, name="v", workspace=None, compact_prefill=False
    )
    counts = torch.tensor([3, 0, 4, 2], dtype=torch.int32)
    angles = torch.zeros((24, 64), dtype=torch.float32)

    ctx(aux, counts, meta, pending=None, angles=angles)

    for ordinal in range(3):
        assert torch.equal(pool.draft_index(ordinal)[2], aux[2, ordinal, :])
        assert torch.all(pool.draft_index(ordinal)[1] == -7)
        assert torch.equal(pool.draft_index(ordinal)[5], aux[9, ordinal, :])
        assert torch.equal(pool.draft_index(ordinal)[6], aux[11, ordinal, :])
