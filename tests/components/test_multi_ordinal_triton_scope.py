# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU multi-ordinal CUDA device-scoping and tracing tests for GDN recovery, BPE shadow guard, and Ergo Triton kernels."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import (
    bpe_shadow_guard,
    ergo_qk_norm_rope,
    ergo_residual_norm,
    gdn_recovery,
)


class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor usable on CPU-only hosts without CUDA init."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str | torch.device = "cuda:1",
        ptr: int = 4096,
        storage_offset: int = 0,
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self._ptr = ptr
        self._storage_offset = storage_offset
        self._contiguous = contiguous
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._numel = numel
        self.nbytes = numel * dtype.itemsize
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def numel(self) -> int:
        return self._numel

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def storage_offset(self) -> int:
        return self._storage_offset

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self._ptr)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            new_dtype = shape[0]
            new_last = (self.shape[-1] * self.dtype.itemsize) // new_dtype.itemsize
            return _FakeCudaTensor(
                (*self.shape[:-1], new_last),
                new_dtype,
                device=self.device,
                ptr=self._ptr,
                storage_offset=self._storage_offset,
                contiguous=self._contiguous,
            )
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        resolved = list(shape)
        if -1 in resolved:
            idx = resolved.index(-1)
            known = 1
            for i, d in enumerate(resolved):
                if i != idx:
                    known *= d
            resolved[idx] = self._numel // known
        return _FakeCudaTensor(
            tuple(resolved),
            self.dtype,
            device=self.device,
            ptr=self._ptr,
            storage_offset=self._storage_offset,
            contiguous=self._contiguous,
        )

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and item[0] == slice(None) and item[1] == 0:
            return _FakeCudaTensor(
                (self.shape[0],),
                self.dtype,
                device=self.device,
                ptr=self._ptr,
                storage_offset=self._storage_offset,
                contiguous=False,
            )
        raise NotImplementedError(item)

    def copy_(self, _other):
        return self

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype", args[0] if args and isinstance(args[0], torch.dtype) else self.dtype)
        dev = kwargs.get("device", self.device)
        return _FakeCudaTensor(self.shape, dtype, device=dev, ptr=self._ptr, storage_offset=self._storage_offset)

    def contiguous(self):
        return self


class _MultiOrdinalCudaEnv:
    """Simulated two-GPU environment tracking active CUDA device at every kernel launch/warmup."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, initial_device: int = 0):
        self.active = initial_device
        self.events: list[tuple[str, int]] = []
        self.launch_devices: list[int] = []

        @contextmanager
        def _device_ctx(dev):
            parsed = torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
            idx = self.active if parsed.index is None else int(parsed.index)
            prev = self.active
            self.active = idx
            self.events.append(("enter", idx))
            try:
                yield
            finally:
                self.active = prev
                self.events.append(("exit", idx))

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _device_ctx)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(
                L2_cache_size=24 << 20,
                max_threads_per_multi_processor=1536,
                regs_per_multiprocessor=65536,
                shared_memory_per_multiprocessor=101376,
                multi_processor_count=48,
            ),
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))

    def wrap_triton_stub(self):
        env = self

        def _wrap(_kernel):
            class _Launcher:
                def __getitem__(self, _grid):
                    def _call(*_args, **_kwargs):
                        env.launch_devices.append(env.active)

                    return _call

            return _Launcher()

        return _wrap


def _bpe_inputs(dev: str, *, mismatch_on: str | None = None):
    other = "cuda:0" if dev == "cuda:1" else "cuda:1"

    def _d(name: str) -> str:
        return other if mismatch_on == name else dev

    rows, vocab = 2, 16
    logits = _FakeCudaTensor((rows, vocab), torch.float32, device=_d("logits"))
    guard = SimpleNamespace(
        enabled=True,
        vocab_size=vocab,
        pad_size=8,
        penalty=-1.0,
        gap_min=0.05,
        max_tail_r=0.5,
        m_tids=_FakeCudaTensor((8,), torch.int32, device=_d("guard")),
        p_tids=_FakeCudaTensor((8,), torch.int32, device=_d("guard")),
    )
    requests = SimpleNamespace(
        capacity=4,
        generation=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
        status=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
        generated_tokens=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
        max_new_tokens=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
        parameters=_FakeCudaTensor((4, 8), torch.float32, device=_d("requests")),
        top_k=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
        grammar_enabled=_FakeCudaTensor((4,), torch.int32, device=_d("requests")),
    )
    row_slot_ids = _FakeCudaTensor((rows,), torch.int32, device=_d("row_slot_ids"))
    row_generations = _FakeCudaTensor((rows,), torch.int32, device=_d("row_generations"))
    live_rows = _FakeCudaTensor((1,), torch.int32, device=_d("live_rows"))
    lengths = _FakeCudaTensor((rows,), torch.int32, device=_d("lengths"))
    scratch = SimpleNamespace(
        rows=rows,
        m_tid=_FakeCudaTensor((rows,), torch.int32, device=_d("scratch")),
        p_tid=_FakeCudaTensor((rows,), torch.int32, device=_d("scratch")),
        m_val=_FakeCudaTensor((rows,), torch.float32, device=_d("scratch")),
        lp=_FakeCudaTensor((rows,), torch.float32, device=_d("scratch")),
        lp_post=_FakeCudaTensor((rows,), torch.float32, device=_d("scratch")),
        top_p=_FakeCudaTensor((rows,), torch.float32, device=_d("scratch")),
        invalid=_FakeCudaTensor((rows, 32), torch.int32, device=_d("scratch")),
        part_r=_FakeCudaTensor((rows, 32), torch.float32, device=_d("scratch")),
        part_h_lo=_FakeCudaTensor((rows, 32), torch.float32, device=_d("scratch")),
        part_hp_lo=_FakeCudaTensor((rows, 32), torch.float32, device=_d("scratch")),
    )
    return logits, guard, requests, row_slot_ids, row_generations, live_rows, lengths, scratch


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdn_recovery_scopes_warmup_init_handles_and_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    dev = f"cuda:{target}"
    warmup_devices: list[int] = []
    launch_devices: list[int] = []
    init_handle_devices: list[int] = []

    class _Compiled:
        n_regs = 32
        metadata = SimpleNamespace(shared=0)

        def _init_handles(self):
            init_handle_devices.append(env.active)

    monkeypatch.setattr(
        gdn_recovery,
        "warmup_triton",
        lambda *_args, **_kwargs: (warmup_devices.append(env.active), _Compiled())[1],
    )
    monkeypatch.setattr(
        gdn_recovery,
        "launch_triton",
        lambda *_args, **_kwargs: launch_devices.append(env.active),
    )
    monkeypatch.setattr(gdn_recovery, "get_active_sm_count", lambda _d: 48)
    monkeypatch.setattr(
        "ignition.preparation.persistent.persistent_empty",
        lambda shape, dtype, device: _FakeCudaTensor(shape, dtype, device=device),
    )

    # 1. _commit_wave_ctas scopes _init_handles() to target device
    ctas = gdn_recovery._commit_wave_ctas(_Compiled(), torch.device(dev), 4)
    assert ctas > 0
    assert init_handle_devices == [target]
    assert env.active == ambient

    # 2. PreparedRecoveredRecurrence warmup + runtime launch
    metadata = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((3,), torch.int32, device=dev),
        state_indices=_FakeCudaTensor((2, 1), torch.int32, device=dev),
        num_seqs=_FakeCudaTensor((1,), torch.int32, device=dev),
    )
    rec = gdn_recovery.PreparedRecoveredRecurrence(
        mixed_qkv=_FakeCudaTensor((2, 384), torch.bfloat16, device=dev),
        a=_FakeCudaTensor((2, 1), torch.bfloat16, device=dev),
        b=_FakeCudaTensor((2, 1), torch.bfloat16, device=dev),
        A_log=_FakeCudaTensor((1,), torch.float32, device=dev),
        dt_bias=_FakeCudaTensor((1,), torch.float32, device=dev),
        state=_FakeCudaTensor((2, 1, 128, 128), torch.float32, device=dev),
        metadata=metadata,
        output=_FakeCudaTensor((2, 128), torch.bfloat16, device=dev),
        records=None,
        key_heads=1,
        value_heads=1,
    )
    rec()
    assert warmup_devices == [target]
    assert launch_devices == [target]
    assert env.active == ambient

    # 3. PreparedGDNCommit warmup + runtime launch
    backing = _FakeCudaTensor((2, 128 * 128 * 4), torch.uint8, device=dev, ptr=8192)
    state_view = _FakeCudaTensor((2, 1, 128, 128), torch.float32, device=dev, ptr=8192)
    records = gdn_recovery.GDNLayerRecords(
        layers=(0,),
        delta=_FakeCudaTensor((1, 2, 1, 1, 128), torch.float32, device=dev),
        keys=_FakeCudaTensor((1, 2, 1, 1, 128), torch.float32, device=dev),
        decay=_FakeCudaTensor((1, 2, 1, 1), torch.float32, device=dev),
    )
    counts = _FakeCudaTensor((2,), torch.int32, device=dev)
    commit = gdn_recovery.PreparedGDNCommit(
        backing, {0: state_view}, records, metadata, counts, key_heads=1, value_heads=1
    )
    commit()
    assert warmup_devices == [target, target]
    assert launch_devices == [target, target]
    assert env.active == ambient


def test_gdn_recovery_rejects_mismatched_operand_devices(monkeypatch):
    _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(gdn_recovery, "warmup_triton", lambda *_a, **_kw: None)
    metadata = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((3,), torch.int32, device="cuda:1"),
        state_indices=_FakeCudaTensor((2, 1), torch.int32, device="cuda:1"),
        num_seqs=_FakeCudaTensor((1,), torch.int32, device="cuda:1"),
    )
    with pytest.raises(ValueError, match="requires all operands on"):
        gdn_recovery.PreparedRecoveredRecurrence(
            mixed_qkv=_FakeCudaTensor((2, 384), torch.bfloat16, device="cuda:0"),
            a=_FakeCudaTensor((2, 1), torch.bfloat16, device="cuda:1"),
            b=_FakeCudaTensor((2, 1), torch.bfloat16, device="cuda:1"),
            A_log=_FakeCudaTensor((1,), torch.float32, device="cuda:1"),
            dt_bias=_FakeCudaTensor((1,), torch.float32, device="cuda:1"),
            state=_FakeCudaTensor((2, 1, 128, 128), torch.float32, device="cuda:1"),
            metadata=metadata,
            output=_FakeCudaTensor((2, 128), torch.bfloat16, device="cuda:1"),
            records=None,
            key_heads=1,
            value_heads=1,
        )

    # Partial convolution dict with width == 1 must still raise the precomputed ValueError (not KeyError).
    with pytest.raises(ValueError, match="multi-token verification records"):
        gdn_recovery.PreparedRecoveredRecurrence(
            mixed_qkv=_FakeCudaTensor((2, 384), torch.bfloat16, device="cuda:1"),
            a=_FakeCudaTensor((2, 1), torch.bfloat16, device="cuda:1"),
            b=_FakeCudaTensor((2, 1), torch.bfloat16, device="cuda:1"),
            A_log=_FakeCudaTensor((1,), torch.float32, device="cuda:1"),
            dt_bias=_FakeCudaTensor((1,), torch.float32, device="cuda:1"),
            state=_FakeCudaTensor((2, 1, 128, 128), torch.float32, device="cuda:1"),
            metadata=metadata,
            output=_FakeCudaTensor((2, 128), torch.bfloat16, device="cuda:1"),
            records=None,
            key_heads=1,
            value_heads=1,
            convolution={},
        )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdn_recovery_functional_fused_convolution_scopes_and_validates_projected(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"
    warmup_devices: list[int] = []
    launch_devices: list[int] = []

    monkeypatch.setattr(
        gdn_recovery,
        "warmup_triton",
        lambda *_a, **_kw: (warmup_devices.append(env.active), object())[1],
    )
    monkeypatch.setattr(
        gdn_recovery,
        "launch_triton",
        lambda *_a, **_kw: launch_devices.append(env.active),
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype, device: _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        "ignition.preparation.scratch.bind_scratch",
        lambda specs, *, device, workspace=None: {
            name: _FakeCudaTensor(shape, dtype, device=device) for name, (shape, dtype) in specs.items()
        },
    )

    mixed_qkv = _FakeCudaTensor((4, 384), torch.bfloat16, device=dev)
    projected = _FakeCudaTensor((4, 384), torch.bfloat16, device=dev)
    a = _FakeCudaTensor((4, 1), torch.bfloat16, device=dev)
    b = _FakeCudaTensor((4, 1), torch.bfloat16, device=dev)
    A_log = _FakeCudaTensor((1,), torch.float32, device=dev)
    dt_bias = _FakeCudaTensor((1,), torch.float32, device=dev)
    state = _FakeCudaTensor((2, 1, 128, 128), torch.float32, device=dev)
    output = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    metadata = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((3,), torch.int32, device=dev),
        state_indices=_FakeCudaTensor((2, 2), torch.int32, device=dev),
        num_seqs=_FakeCudaTensor((1,), torch.int32, device=dev),
    )
    records = gdn_recovery.GDNRecords(
        delta=_FakeCudaTensor((2, 1, 2, 128), torch.float32, device=dev),
        keys=_FakeCudaTensor((2, 1, 2, 128), torch.float32, device=dev),
        decay=_FakeCudaTensor((2, 1, 2), torch.float32, device=dev),
    )
    convolution = {
        "x": projected,
        "out": mixed_qkv,
        "conv_weight": _FakeCudaTensor((384, 4), torch.bfloat16, device=dev),
        "conv_state": _FakeCudaTensor((4, 384, 4), torch.bfloat16, device=dev),
        "query_start_loc": metadata.query_start_loc,
        "num_seqs": metadata.num_seqs,
        "state_slot_ids": _FakeCudaTensor((2,), torch.int32, device=dev),
        "state_is_fresh": _FakeCudaTensor((2,), torch.int32, device=dev),
        "num_accepted_tokens": _FakeCudaTensor((2,), torch.int32, device=dev),
        "num_tokens": _FakeCudaTensor((2,), torch.int32, device=dev),
    }

    rec = gdn_recovery.PreparedRecoveredRecurrence(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        state=state,
        metadata=metadata,
        output=output,
        records=records,
        key_heads=1,
        value_heads=1,
        convolution=convolution,
    ).functional(dynamic_metadata=True)
    assert warmup_devices == [target, target]
    assert env.active == ambient

    dyn_meta = SimpleNamespace(
        query_start_loc=metadata.query_start_loc,
        state_indices=metadata.state_indices,
        num_seqs=metadata.num_seqs,
        convolution_slots=_FakeCudaTensor((2,), torch.int32, device=dev),
        fresh=_FakeCudaTensor((2,), torch.int32, device=dev),
        accepted_tokens=_FakeCudaTensor((2,), torch.int32, device=dev),
        num_tokens=_FakeCudaTensor((2,), torch.int32, device=dev),
    )
    rec(mixed_qkv, a, b, projected=projected, records=records, metadata=dyn_meta)
    assert launch_devices == [target, target]
    assert env.active == ambient

    # Mismatched projected device on the functional fused-convolution path must fail closed before launch.
    launch_devices.clear()
    bad_projected = _FakeCudaTensor((4, 384), torch.bfloat16, device=other)
    with pytest.raises(ValueError, match="requires all operands on"):
        rec(mixed_qkv, a, b, projected=bad_projected, records=records, metadata=dyn_meta)
    assert launch_devices == []

    # Mismatched dynamic convolution metadata tensor must also fail closed before launch.
    bad_meta = SimpleNamespace(
        query_start_loc=metadata.query_start_loc,
        state_indices=metadata.state_indices,
        num_seqs=metadata.num_seqs,
        convolution_slots=_FakeCudaTensor((2,), torch.int32, device=other),
        fresh=dyn_meta.fresh,
        accepted_tokens=dyn_meta.accepted_tokens,
        num_tokens=dyn_meta.num_tokens,
    )
    with pytest.raises(ValueError, match="requires all operands on"):
        rec(mixed_qkv, a, b, projected=projected, records=records, metadata=bad_meta)
    assert launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_bpe_shadow_guard_scopes_slots_and_verify_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    logits, guard, requests, row_slot_ids, row_generations, live_rows, lengths, scratch = _bpe_inputs(dev)

    bpe_shadow_guard.apply_bpe_shadow_guard_slots(
        logits, guard, requests, row_slot_ids, row_generations, live_rows, scratch=scratch
    )
    assert env.launch_devices == [target, target, target]
    assert env.active == ambient

    env.launch_devices.clear()
    bpe_shadow_guard.apply_bpe_shadow_guard_verify(
        logits,
        guard,
        requests,
        row_slot_ids,
        row_generations,
        live_rows,
        batch=2,
        width=1,
        lengths=lengths,
        scratch=scratch,
    )
    assert env.launch_devices == [target, target, target]
    assert env.active == ambient


@pytest.mark.parametrize("mismatch_on", ["guard", "requests", "scratch"])
def test_bpe_shadow_guard_rejects_mismatched_operand_devices(monkeypatch, mismatch_on):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    logits, guard, requests, row_slot_ids, row_generations, live_rows, lengths, scratch = _bpe_inputs(
        "cuda:1", mismatch_on=mismatch_on
    )
    with pytest.raises(ValueError, match="requires all operands on"):
        bpe_shadow_guard.apply_bpe_shadow_guard_slots(
            logits, guard, requests, row_slot_ids, row_generations, live_rows, scratch=scratch
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        bpe_shadow_guard.apply_bpe_shadow_guard_verify(
            logits,
            guard,
            requests,
            row_slot_ids,
            row_generations,
            live_rows,
            batch=2,
            width=1,
            lengths=lengths,
            scratch=scratch,
        )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_ergo_residual_norm_scopes_launches_and_rejects_mismatch(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    branch = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)
    residual = _FakeCudaTensor((2, 128), torch.float32, device=dev)
    w = _FakeCudaTensor((128,), torch.float32, device=dev)
    res_out = _FakeCudaTensor((2, 128), torch.float32, device=dev)
    next_in = _FakeCudaTensor((2, 128), torch.bfloat16, device=dev)

    ergo_residual_norm.ergo_residual_norm(
        branch,
        residual,
        post_weight=w,
        branch_coef=w,
        residual_coef=w,
        next_weight=w,
        residual_out=res_out,
        next_input=next_in,
    )
    assert env.launch_devices == [target]
    assert env.active == ambient

    env.launch_devices.clear()
    x_fp8 = _FakeCudaTensor((2, 128), torch.float8_e4m3fn, device=dev)
    x_sf = _FakeCudaTensor((2, 1), torch.int32, device=dev)
    shared_sf = _FakeCudaTensor((128, 1), torch.int32, device=dev)
    ergo_residual_norm.ergo_residual_norm(
        branch,
        residual,
        post_weight=w,
        branch_coef=w,
        residual_coef=w,
        next_weight=w,
        residual_out=res_out,
        next_input=next_in,
        x_fp8=x_fp8,
        x_sf=x_sf,
        shared_sf=shared_sf,
    )
    assert env.launch_devices == [target]
    assert env.active == ambient

    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_residual_norm.ergo_residual_norm(
            branch,
            _FakeCudaTensor((2, 128), torch.float32, device=other),
            post_weight=w,
            branch_coef=w,
            residual_coef=w,
            next_weight=w,
            residual_out=res_out,
            next_input=next_in,
        )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_ergo_qk_norm_rope_and_dspark_kernels_scope_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    # 1. ergo_qk_norm_rope (non-scatter, scatter, and scatter+out)
    qkv = _FakeCudaTensor((2, 4 * 64), torch.bfloat16, device=dev)
    qw = _FakeCudaTensor((64,), torch.float32, device=dev)
    kw = _FakeCudaTensor((64,), torch.float32, device=dev)
    q_out = _FakeCudaTensor((2, 2, 64), torch.bfloat16, device=dev)
    k_out = _FakeCudaTensor((2, 1, 64), torch.bfloat16, device=dev)
    v_out = _FakeCudaTensor((2, 1, 64), torch.bfloat16, device=dev)
    ergo_qk_norm_rope.ergo_qk_norm_rope(
        qkv, q_weight=qw, k_weight=kw, num_q_heads=2, num_kv_heads=1, q_out=q_out, k_out=k_out, v_out=v_out
    )
    assert env.launch_devices == [target]

    k_cache = _FakeCudaTensor((4, 8, 1, 64), torch.bfloat16, device=dev)
    v_cache = _FakeCudaTensor((4, 8, 1, 64), torch.bfloat16, device=dev)
    cache_slots = _FakeCudaTensor((2,), torch.int64, device=dev)
    env.launch_devices.clear()
    ergo_qk_norm_rope.ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=2,
        num_kv_heads=1,
        q_out=q_out,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_slots=cache_slots,
    )
    assert env.launch_devices == [target]

    env.launch_devices.clear()
    ergo_qk_norm_rope.ergo_qk_norm_rope(
        qkv,
        q_weight=qw,
        k_weight=kw,
        num_q_heads=2,
        num_kv_heads=1,
        q_out=q_out,
        k_out=k_out,
        v_out=v_out,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_slots=cache_slots,
    )
    assert env.launch_devices == [target]

    # 2. dspark_rms_norm
    env.launch_devices.clear()
    monkeypatch.setattr(torch, "empty_like", lambda t: _FakeCudaTensor(t.shape, t.dtype, device=t.device))
    x = _FakeCudaTensor((2, 64), torch.bfloat16, device=dev)
    ergo_qk_norm_rope.dspark_rms_norm(x, qw, 1e-6)
    assert env.launch_devices == [target]

    # 3. dspark_qk_norm_neox_rope
    env.launch_devices.clear()
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype, device: _FakeCudaTensor(shape, dtype, device=device),
    )
    inv_freq = _FakeCudaTensor((32,), torch.float64, device=dev)
    positions = _FakeCudaTensor((2,), torch.int32, device=dev)
    ergo_qk_norm_rope.dspark_qk_norm_neox_rope(
        qkv, q_weight=qw, k_weight=kw, inv_freq=inv_freq, positions=positions, num_q_heads=2, num_kv_heads=1, eps=1e-6
    )
    assert env.launch_devices == [target]

    # 4. dspark_context_kv_norm_rope_write_5l
    env.launch_devices.clear()
    kv = _FakeCudaTensor((2, 5 * 2 * 64), torch.bfloat16, device=dev)
    key_norms = _FakeCudaTensor((5, 64), torch.float32, device=dev)
    slots = _FakeCudaTensor((2,), torch.int64, device=dev)
    caches = tuple(_FakeCudaTensor((4, 1, 64), torch.bfloat16, device=dev) for _ in range(5))
    ergo_qk_norm_rope.dspark_context_kv_norm_rope_write_5l(
        kv,
        key_norms=key_norms,
        inv_freq=inv_freq,
        positions=positions,
        slots=slots,
        k_caches=caches,
        v_caches=caches,
        num_kv_heads=1,
        head_dim=64,
    )
    assert env.launch_devices == [target]
    assert env.active == ambient

    # Symmetric mismatch rejection on all 4 entry points (including scatter cache operands)
    bad_w = _FakeCudaTensor((64,), torch.float32, device=other)
    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_qk_norm_rope.ergo_qk_norm_rope(
            qkv, q_weight=bad_w, k_weight=kw, num_q_heads=2, num_kv_heads=1, q_out=q_out, k_out=k_out, v_out=v_out
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_qk_norm_rope.ergo_qk_norm_rope(
            qkv,
            q_weight=qw,
            k_weight=kw,
            num_q_heads=2,
            num_kv_heads=1,
            q_out=q_out,
            k_cache=_FakeCudaTensor((4, 8, 1, 64), torch.bfloat16, device=other),
            v_cache=v_cache,
            cache_slots=cache_slots,
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_qk_norm_rope.dspark_rms_norm(x, bad_w, 1e-6)
    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_qk_norm_rope.dspark_qk_norm_neox_rope(
            qkv, q_weight=bad_w, k_weight=kw, inv_freq=inv_freq, positions=positions, num_q_heads=2, num_kv_heads=1, eps=1e-6
        )
    bad_caches = (*caches[:4], _FakeCudaTensor((4, 1, 64), torch.bfloat16, device=other))
    with pytest.raises(ValueError, match="requires all operands on"):
        ergo_qk_norm_rope.dspark_context_kv_norm_rope_write_5l(
            kv,
            key_norms=key_norms,
            inv_freq=inv_freq,
            positions=positions,
            slots=slots,
            k_caches=bad_caches,
            v_caches=caches,
            num_kv_heads=1,
            head_dim=64,
        )


def test_traced_and_functional_fake_paths_skip_cuda_device_switch(monkeypatch):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    monkeypatch.setattr(gdn_recovery, "warmup_triton", lambda *_a, **_kw: object())
    monkeypatch.setattr(gdn_recovery, "launch_triton", lambda *_a, **_kw: None)

    # 1. FunctionalTensor(FakeTensor) must not enter torch.cuda.device(...) across all 4 components
    with FakeTensorMode():
        branch = torch.empty((2, 128), dtype=torch.bfloat16, device="cuda:1")
        residual = torch.empty((2, 128), dtype=torch.float32, device="cuda:1")
        w = torch.empty((128,), dtype=torch.float32, device="cuda:1")
        res_out = torch.empty((2, 128), dtype=torch.float32, device="cuda:1")
        next_in = torch.empty((2, 128), dtype=torch.bfloat16, device="cuda:1")
        qkv = torch.empty((2, 4 * 64), dtype=torch.bfloat16, device="cuda:1")
        qw = torch.empty((64,), dtype=torch.float32, device="cuda:1")
        q_out = torch.empty((2, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        k_out = torch.empty((2, 1, 64), dtype=torch.bfloat16, device="cuda:1")
        v_out = torch.empty((2, 1, 64), dtype=torch.bfloat16, device="cuda:1")
        logits = torch.empty((2, 16), dtype=torch.float32, device="cuda:1")
        m_tids = torch.empty((8,), dtype=torch.int32, device="cuda:1")
        p_tids = torch.empty((8,), dtype=torch.int32, device="cuda:1")
        req_i32 = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        req_f32 = torch.empty((4, 8), dtype=torch.float32, device="cuda:1")
        row_i32 = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        live_rows = torch.empty((1,), dtype=torch.int32, device="cuda:1")
        row_f32 = torch.empty((2,), dtype=torch.float32, device="cuda:1")
        part_i32 = torch.empty((2, 32), dtype=torch.int32, device="cuda:1")
        part_f32 = torch.empty((2, 32), dtype=torch.float32, device="cuda:1")
        gdn_qkv = torch.empty((2, 384), dtype=torch.bfloat16, device="cuda:1")
        gdn_gate = torch.empty((2, 1), dtype=torch.bfloat16, device="cuda:1")
        gdn_param = torch.empty((1,), dtype=torch.float32, device="cuda:1")
        gdn_state = torch.empty((2, 1, 128, 128), dtype=torch.float32, device="cuda:1")
        gdn_qsl = torch.empty((3,), dtype=torch.int32, device="cuda:1")
        gdn_slots = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        gdn_rec = object.__new__(gdn_recovery.PreparedRecoveredRecurrence)
        gdn_rec.args = None
        gdn_rec.prepare_args = None
        gdn_rec.persistent = (gdn_param, gdn_param, gdn_state, gdn_qsl, gdn_slots, live_rows)
        gdn_rec.record_layout = None
        gdn_rec.output_shape = (2, 128)
        gdn_rec.recovery_shapes = None
        gdn_rec.state_strides = (128 * 128, 1)
        gdn_rec.fused_convolution = False
        gdn_rec.compiled = object()
        gdn_rec.grid = (1, 2, 1)
        gdn_rec.options = {}
        with FunctionalTensorMode():
            ergo_residual_norm.ergo_residual_norm(
                FunctionalTensor.to_functional(branch),
                FunctionalTensor.to_functional(residual),
                post_weight=FunctionalTensor.to_functional(w),
                branch_coef=FunctionalTensor.to_functional(w),
                residual_coef=FunctionalTensor.to_functional(w),
                next_weight=FunctionalTensor.to_functional(w),
                residual_out=FunctionalTensor.to_functional(res_out),
                next_input=FunctionalTensor.to_functional(next_in),
            )
            ergo_qk_norm_rope.ergo_qk_norm_rope(
                FunctionalTensor.to_functional(qkv),
                q_weight=FunctionalTensor.to_functional(qw),
                k_weight=FunctionalTensor.to_functional(qw),
                num_q_heads=2,
                num_kv_heads=1,
                q_out=FunctionalTensor.to_functional(q_out),
                k_out=FunctionalTensor.to_functional(k_out),
                v_out=FunctionalTensor.to_functional(v_out),
            )
            guard = SimpleNamespace(
                enabled=True,
                vocab_size=16,
                pad_size=8,
                penalty=-1.0,
                gap_min=0.05,
                max_tail_r=0.5,
                m_tids=FunctionalTensor.to_functional(m_tids),
                p_tids=FunctionalTensor.to_functional(p_tids),
            )
            requests = SimpleNamespace(
                capacity=4,
                generation=FunctionalTensor.to_functional(req_i32),
                status=FunctionalTensor.to_functional(req_i32),
                generated_tokens=FunctionalTensor.to_functional(req_i32),
                max_new_tokens=FunctionalTensor.to_functional(req_i32),
                parameters=FunctionalTensor.to_functional(req_f32),
                top_k=FunctionalTensor.to_functional(req_i32),
                grammar_enabled=FunctionalTensor.to_functional(req_i32),
            )
            scratch = SimpleNamespace(
                rows=2,
                m_tid=FunctionalTensor.to_functional(row_i32),
                p_tid=FunctionalTensor.to_functional(row_i32),
                m_val=FunctionalTensor.to_functional(row_f32),
                lp=FunctionalTensor.to_functional(row_f32),
                lp_post=FunctionalTensor.to_functional(row_f32),
                top_p=FunctionalTensor.to_functional(row_f32),
                invalid=FunctionalTensor.to_functional(part_i32),
                part_r=FunctionalTensor.to_functional(part_f32),
                part_h_lo=FunctionalTensor.to_functional(part_f32),
                part_hp_lo=FunctionalTensor.to_functional(part_f32),
            )
            bpe_shadow_guard.apply_bpe_shadow_guard_slots(
                FunctionalTensor.to_functional(logits),
                guard,
                requests,
                FunctionalTensor.to_functional(row_i32),
                FunctionalTensor.to_functional(row_i32),
                FunctionalTensor.to_functional(live_rows),
                scratch=scratch,
            )
            gdn_rec(
                FunctionalTensor.to_functional(gdn_qkv),
                FunctionalTensor.to_functional(gdn_gate),
                FunctionalTensor.to_functional(gdn_gate),
            )
    assert env.events == []

    # 2. make_fx fake tracing must not enter torch.cuda.device(...)
    def _traced(b, r, pw, bc, rc, nw, qkv_in, qw_in):
        res = ergo_residual_norm.ergo_residual_norm(
            b, r, post_weight=pw, branch_coef=bc, residual_coef=rc, next_weight=nw
        )
        qk = ergo_qk_norm_rope.ergo_qk_norm_rope(
            qkv_in, q_weight=qw_in, k_weight=qw_in, num_q_heads=2, num_kv_heads=1
        )
        return res[0], qk[0]

    with FakeTensorMode():
        b_f = torch.empty((2, 128), dtype=torch.bfloat16, device="cuda:1")
        r_f = torch.empty((2, 128), dtype=torch.float32, device="cuda:1")
        w_f = torch.empty((128,), dtype=torch.float32, device="cuda:1")
        qkv_f = torch.empty((2, 4 * 64), dtype=torch.bfloat16, device="cuda:1")
        qw_f = torch.empty((64,), dtype=torch.float32, device="cuda:1")
        make_fx(_traced, tracing_mode="fake")(b_f, r_f, w_f, w_f, w_f, w_f, qkv_f, qw_f)
    assert env.events == []
