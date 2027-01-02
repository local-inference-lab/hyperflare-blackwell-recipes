# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU multi-ordinal CUDA device-scoping and tracing tests for row_shard_pack, megamoe_kernel.inputs, and vocabulary_topk."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import row_shard_pack, vocabulary_topk
from hyperflare_recipes.components.megamoe_kernel import inputs as megamoe_inputs


class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor usable on CPU-only hosts without CUDA init."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str | torch.device = "cuda:1",
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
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

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            new_dtype = shape[0]
            new_last = (self.shape[-1] * self.dtype.itemsize) // new_dtype.itemsize
            return _FakeCudaTensor(
                (*self.shape[:-1], new_last),
                new_dtype,
                device=self.device,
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
            contiguous=self._contiguous,
        )


class _MultiOrdinalCudaEnv:
    """Simulated two-GPU environment tracking active CUDA device at every kernel launch and warmup."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, initial_device: int = 0):
        self.active = initial_device
        self.events: list[tuple[str, int]] = []
        self.launch_devices: list[int] = []
        self.warmup_devices: list[int] = []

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

    def raw_kernel_stub(self):
        env = self

        class _Kernel:
            def __getitem__(self, _grid):
                def _call(*_args, **_kwargs):
                    env.launch_devices.append(env.active)

                return _call

        return _Kernel()


def _patch_fake_allocators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, *, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda data, *, dtype=torch.int32, device="cpu": _FakeCudaTensor(
            (len(data),) if isinstance(data, (list, tuple)) else (),
            dtype,
            device=device,
        ),
    )


def _fake_requests(dev: str, *, capacity: int = 4, vocab: int = 64, mismatch_field: str | None = None):
    other = "cuda:0" if dev == "cuda:1" else "cuda:1"

    def _d(name: str) -> str:
        return other if mismatch_field == name else dev

    mask_words = (vocab + 31) // 32
    return SimpleNamespace(
        capacity=capacity,
        vocab_size=vocab,
        grammar_delivery=None,
        generation=_FakeCudaTensor((capacity,), torch.int32, device=_d("generation")),
        status=_FakeCudaTensor((capacity,), torch.int32, device=_d("status")),
        seed=_FakeCudaTensor((capacity,), torch.int64, device=_d("seed")),
        top_k=_FakeCudaTensor((capacity,), torch.int32, device=_d("top_k")),
        parameters=_FakeCudaTensor((capacity, 8), torch.float32, device=_d("parameters")),
        histogram=_FakeCudaTensor((capacity, vocab), torch.int32, device=_d("histogram")),
        grammar_mask=_FakeCudaTensor((capacity, mask_words), torch.int32, device=_d("grammar_mask")),
        grammar_enabled=_FakeCudaTensor((capacity,), torch.int32, device=_d("grammar_enabled")),
    )


def _fake_acceptance(dev: str, *, batch: int = 2, width: int = 2, mismatch_field: str | None = None):
    other = "cuda:0" if dev == "cuda:1" else "cuda:1"

    def _d(name: str) -> str:
        return other if mismatch_field == name else dev

    return SimpleNamespace(
        token_ids=_FakeCudaTensor((batch, width), torch.int64, device=_d("token_ids")),
        proposed_count=_FakeCudaTensor((batch,), torch.int32, device=_d("proposed_count")),
        accepted_drafts=_FakeCudaTensor((batch,), torch.int32, device=_d("accepted_drafts")),
        offered_drafts=_FakeCudaTensor((batch,), torch.int32, device=_d("offered_drafts")),
        valid=_FakeCudaTensor((batch,), torch.bool, device=_d("valid")),
        rng_increment=_FakeCudaTensor((batch,), torch.int64, device=_d("rng_increment")),
        survival=_FakeCudaTensor((batch, max(1, width - 1)), torch.float32, device=_d("survival")),
        validate=lambda _b, _w, _dev: None,
    )


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_row_shard_pack_scopes_launches_and_warmups(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    monkeypatch.setattr(
        "ignition.preparation.triton.warmup_triton",
        lambda *_a, **_kw: (env.warmup_devices.append(env.active), object())[1],
    )
    dev = f"cuda:{target}"

    hidden = 128
    extra_cols = 4
    total_cols = row_shard_pack.packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    packed = _FakeCudaTensor((4, total_cols), torch.bfloat16, device=dev)
    extra = _FakeCudaTensor((4, extra_cols), torch.bfloat16, device=dev)
    off = _FakeCudaTensor((1,), torch.int32, device=dev)

    row_shard_pack.write_extra_into_packed_mxfp8(packed, extra, hidden=hidden)
    row_shard_pack.unpack_mxfp8_to_encoded_bases(
        packed, hidden=hidden, extra_bf16_cols=extra_cols, extra_slice_cols=2, extra_col_offset_i32=off
    )
    packed_plain = _FakeCudaTensor((4, row_shard_pack.packed_mxfp8_columns(hidden)), torch.bfloat16, device=dev)
    row_shard_pack.unpack_mxfp8_to_encoded_bases(packed_plain, hidden=hidden)

    x_q = _FakeCudaTensor((4, hidden // 8), torch.int32, device=dev)
    x_sf = _FakeCudaTensor((4, hidden // 64), torch.int32, device=dev)
    ids = _FakeCudaTensor((4, 2), torch.int32, device=dev)
    wts = _FakeCudaTensor((4, 2), torch.float32, device=dev)
    a4_packed = row_shard_pack.pack_a4_routes(x_q, x_sf, ids, wts)
    row_shard_pack.unpack_a4_routes(a4_packed, hidden=hidden, top_k=2)

    assert env.launch_devices == [target] * 5
    assert env.active == ambient

    row_shard_pack.warmup_mxfp8_pack(
        2, 4, hidden=hidden, extra_bf16_cols=extra_cols, extra_slice_cols=2, device=torch.device(dev)
    )
    row_shard_pack.warmup_a4_route_pack(2, 4, hidden=hidden, top_k=2, device=torch.device(dev))
    assert env.warmup_devices == [target] * 4
    assert env.active == ambient


def test_row_shard_pack_rejects_mismatched_and_non_cuda_warmup_devices(monkeypatch):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    hidden = 128
    extra_cols = 4
    total_cols = row_shard_pack.packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)

    with pytest.raises(ValueError, match="requires all operands on"):
        row_shard_pack.write_extra_into_packed_mxfp8(
            _FakeCudaTensor((4, total_cols), torch.bfloat16, device="cuda:1"),
            _FakeCudaTensor((4, extra_cols), torch.bfloat16, device="cuda:0"),
            hidden=hidden,
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        row_shard_pack.unpack_mxfp8_to_encoded_bases(
            _FakeCudaTensor((4, total_cols), torch.bfloat16, device="cuda:1"),
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=2,
            extra_col_offset_i32=_FakeCudaTensor((1,), torch.int32, device="cuda:0"),
        )
    with pytest.raises(ValueError, match="requires all operands on"):
        row_shard_pack.pack_a4_routes(
            _FakeCudaTensor((4, hidden // 8), torch.int32, device="cuda:1"),
            _FakeCudaTensor((4, hidden // 64), torch.int32, device="cuda:1"),
            _FakeCudaTensor((4, 2), torch.int32, device="cuda:1"),
            _FakeCudaTensor((4, 2), torch.float32, device="cuda:0"),
        )
    with pytest.raises(ValueError, match="requires a CUDA device"):
        row_shard_pack.warmup_mxfp8_pack(2, 4, hidden=hidden, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        row_shard_pack.warmup_a4_route_pack(2, 4, hidden=hidden, top_k=2, device=torch.device("cpu"))
    assert env.launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_megamoe_inputs_scopes_launch_and_rejects_mismatch(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    monkeypatch.setattr(megamoe_inputs, "_prepare_megamoe_inputs_kernel", env.raw_kernel_stub())
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    hidden = _FakeCudaTensor((4, 128), torch.bfloat16, device=dev)
    weights = _FakeCudaTensor((4, 2), torch.float32, device=dev)
    ids = _FakeCudaTensor((4, 2), torch.int32, device=dev)
    x_fp8 = _FakeCudaTensor((4, 128), torch.float8_e4m3fn, device=dev)
    x_sf = _FakeCudaTensor((4, 1), torch.int32, device=dev)
    ids_out = _FakeCudaTensor((4, 2), torch.int64, device=dev)
    weights_out = _FakeCudaTensor((4, 2), torch.float32, device=dev)
    is_padding = _FakeCudaTensor((4,), torch.bool, device=dev)
    shared_x_sf = _FakeCudaTensor((128, 1), torch.int32, device=dev)

    megamoe_inputs.prepare_megamoe_inputs(
        hidden,
        weights,
        ids,
        x_fp8,
        x_sf,
        ids_out,
        weights_out,
        is_padding=is_padding,
        shared_x_sf=shared_x_sf,
        shared_block_m=64,
    )
    assert env.launch_devices == [target]
    assert env.active == ambient

    env.launch_devices.clear()
    with pytest.raises(ValueError, match="share one CUDA device"):
        megamoe_inputs.prepare_megamoe_inputs(
            hidden,
            weights,
            ids,
            x_fp8,
            x_sf,
            ids_out,
            weights_out,
            shared_x_sf=_FakeCudaTensor((128, 1), torch.int32, device=other),
            shared_block_m=64,
        )
    assert env.launch_devices == []


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_vocabulary_topk_and_sparse_verify_scope_warmups_and_launches(monkeypatch, ambient, target):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=ambient)
    _patch_fake_allocators(monkeypatch)
    dev = f"cuda:{target}"
    other = f"cuda:{ambient}"

    monkeypatch.setattr(vocabulary_topk, "get_active_sm_count", lambda _d: 48)
    monkeypatch.setattr(
        vocabulary_topk,
        "persistent_copy",
        lambda t: _FakeCudaTensor((1,), torch.int32, device=dev),
    )
    monkeypatch.setattr(
        vocabulary_topk,
        "bind_scratch",
        lambda specs, *, device, workspace=None: {
            name: _FakeCudaTensor(shape, dtype, device=device) for name, (shape, dtype) in specs.items()
        },
    )
    monkeypatch.setattr(
        vocabulary_topk,
        "warmup_triton",
        lambda *_a, **_kw: (env.warmup_devices.append(env.active), object())[1],
    )
    monkeypatch.setattr(
        vocabulary_topk,
        "launch_triton",
        lambda *_a, **_kw: env.launch_devices.append(env.active),
    )
    monkeypatch.setattr(
        vocabulary_topk,
        "_tensor",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        vocabulary_topk,
        "_metadata",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        vocabulary_topk.SpeculativeAcceptance,
        "allocate",
        classmethod(lambda _cls, b, w, d: _fake_acceptance(str(d), batch=b, width=w)),
    )

    requests = _fake_requests(dev)
    logits = _FakeCudaTensor((2, 2, 64), torch.bfloat16, device=dev)
    slots = _FakeCudaTensor((2,), torch.int32, device=dev)
    generations = _FakeCudaTensor((2,), torch.int32, device=dev)
    live_rows = _FakeCudaTensor((1,), torch.int32, device=dev)
    candidates = _FakeCudaTensor((2, 2), torch.int64, device=dev)

    topk = vocabulary_topk.PreparedVocabularyTopKDistributions(
        logits,
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="topk",
        max_top_k=4,
    )
    topk.prepare()
    assert env.warmup_devices == [target, target]
    assert env.active == ambient

    topk()
    assert env.launch_devices == [target, target]
    assert env.active == ambient

    topk_fn = topk.functional(dynamic_inputs=True)
    env.launch_devices.clear()
    topk_fn.run(logits, candidates, slots=slots, generations=generations, live_rows=live_rows)
    assert env.launch_devices == [target, target]
    assert env.active == ambient

    # Mismatched output tensor in run() must fail closed before Stage-1 launches.
    env.launch_devices.clear()
    with pytest.raises(ValueError, match="requires all operands on"):
        topk_fn.run(
            logits,
            candidates,
            slots=slots,
            generations=generations,
            live_rows=live_rows,
            ids=_FakeCudaTensor((2, 2, 4), torch.int64, device=other),
        )
    assert env.launch_devices == []

    # Sharded world == 2 PreparedVocabularyTopKDistributions scopes all 3 warmups and launches + gather.
    gather_devices: list[int] = []

    class _FakeAllGather:
        def __init__(self, _send, recv, **_kw):
            self._recv = recv

        def functional(self, *, session=None):
            del session
            return self

        def __call__(self, _send=None):
            gather_devices.append(env.active)
            return self._recv

    monkeypatch.setattr(vocabulary_topk, "PreparedAllGather", _FakeAllGather)
    env.warmup_devices.clear()
    env.launch_devices.clear()
    topk_tp2 = vocabulary_topk.PreparedVocabularyTopKDistributions(
        _FakeCudaTensor((2, 2, 32), torch.bfloat16, device=dev),
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        start=0,
        runtime=SimpleNamespace(world_size=2),
        session=None,
        coordinator=None,
        name="topk_tp2",
        max_top_k=4,
    )
    topk_tp2.prepare()
    assert env.warmup_devices == [target, target, target]
    assert env.active == ambient

    topk_tp2()
    assert env.launch_devices == [target, target, target]
    assert gather_devices == [target]
    assert env.active == ambient

    # PreparedSparseChainVerification warmup + bound + functional + mismatch rejection.
    env.warmup_devices.clear()
    env.launch_devices.clear()
    rng = SimpleNamespace(
        generation=_FakeCudaTensor((4,), torch.int64, device=dev),
        target_offset=_FakeCudaTensor((4,), torch.int64, device=dev),
    )
    draft_ids = _FakeCudaTensor((2, 1, 4), torch.int64, device=dev)
    draft_probs = _FakeCudaTensor((2, 1, 4), torch.float32, device=dev)
    drafts = _FakeCudaTensor((2, 1), torch.int64, device=dev)
    target_ids = _FakeCudaTensor((2, 2, 4), torch.int64, device=dev)
    target_probs = _FakeCudaTensor((2, 2, 4), torch.float32, device=dev)
    verify = vocabulary_topk.PreparedSparseChainVerification(
        draft_ids,
        draft_probs,
        drafts,
        target_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        rng=rng,
    )
    verify.prepare()
    assert env.warmup_devices == [target]
    assert env.active == ambient

    verify()
    assert env.launch_devices == [target]
    assert env.active == ambient

    verify_fn = verify.functional(dynamic_inputs=True)
    env.launch_devices.clear()
    verify_fn.run(
        draft_ids,
        draft_probs,
        drafts,
        target_ids,
        target_probs,
        slots=slots,
        generations=generations,
        live_rows=live_rows,
    )
    assert env.launch_devices == [target]
    assert env.active == ambient

    env.launch_devices.clear()
    with pytest.raises(ValueError, match="requires all operands on"):
        verify_fn.run(
            draft_ids,
            draft_probs,
            drafts,
            target_ids,
            target_probs,
            slots=slots,
            generations=generations,
            live_rows=live_rows,
            output=_fake_acceptance(dev, batch=2, width=2, mismatch_field="survival"),
        )
    assert env.launch_devices == []


def test_traced_and_functional_fake_paths_skip_cuda_device_switch(monkeypatch):
    env = _MultiOrdinalCudaEnv(monkeypatch, initial_device=0)
    monkeypatch.setattr(torch.library, "wrap_triton", env.wrap_triton_stub())
    monkeypatch.setattr(megamoe_inputs, "_prepare_megamoe_inputs_kernel", env.raw_kernel_stub())
    monkeypatch.setattr(vocabulary_topk, "launch_triton", lambda *_a, **_kw: None)

    hidden = 128
    extra_cols = 4
    total_cols = row_shard_pack.packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)

    # 1. FunctionalTensor(FakeTensor) must not enter torch.cuda.device(...) across all 3 components.
    with FakeTensorMode():
        packed = torch.empty((4, total_cols), dtype=torch.bfloat16, device="cuda:1")
        extra = torch.empty((4, extra_cols), dtype=torch.bfloat16, device="cuda:1")
        off = torch.empty((1,), dtype=torch.int32, device="cuda:1")
        x_q = torch.empty((4, hidden // 8), dtype=torch.int32, device="cuda:1")
        x_sf_a4 = torch.empty((4, hidden // 64), dtype=torch.int32, device="cuda:1")
        r_ids = torch.empty((4, 2), dtype=torch.int32, device="cuda:1")
        r_wts = torch.empty((4, 2), dtype=torch.float32, device="cuda:1")
        mm_x = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda:1")
        mm_fp8 = torch.empty((4, 128), dtype=torch.float8_e4m3fn, device="cuda:1")
        mm_sf = torch.empty((4, 1), dtype=torch.int32, device="cuda:1")
        mm_ids_out = torch.empty((4, 2), dtype=torch.int64, device="cuda:1")
        mm_wts_out = torch.empty((4, 2), dtype=torch.float32, device="cuda:1")

        # Functional vocabulary_topk + sparse verification prepared with FakeTensor persistent state.
        req_f = SimpleNamespace(
            capacity=4,
            vocab_size=64,
            grammar_delivery=None,
            generation=torch.empty((4,), dtype=torch.int32, device="cuda:1"),
            status=torch.empty((4,), dtype=torch.int32, device="cuda:1"),
            seed=torch.empty((4,), dtype=torch.int64, device="cuda:1"),
            top_k=torch.empty((4,), dtype=torch.int32, device="cuda:1"),
            parameters=torch.empty((4, 8), dtype=torch.float32, device="cuda:1"),
            histogram=torch.empty((4, 64), dtype=torch.int32, device="cuda:1"),
            grammar_mask=torch.empty((4, 2), dtype=torch.int32, device="cuda:1"),
            grammar_enabled=torch.empty((4,), dtype=torch.int32, device="cuda:1"),
        )
        topk_op = object.__new__(vocabulary_topk.PreparedVocabularyTopKDistributions)
        topk_op.state = req_f
        topk_op.vocabulary_offset = torch.empty((1,), dtype=torch.int32, device="cuda:1")
        topk_op.grammar_masks = None
        topk_op.grammar_mask_count = None
        topk_op.grammar_delivery = None
        topk_op._grammar_wait = None
        topk_op._has_3d_grammar = False
        topk_op._has_row_offsets = False
        topk_op._has_sample_indices = False
        topk_op._has_token_limits = False
        topk_op.token_limits = None
        topk_op.batch = 2
        topk_op.width = 2
        topk_op.local_vocab = 64
        topk_op.max_top_k = 4
        topk_op.world = 1
        topk_op._total_cands = 4
        topk_op._functional = True
        topk_op.operations = (
            SimpleNamespace(kernel=object(), compiled=object(), grid=(4, 1, 1), options={}),
            SimpleNamespace(kernel=object(), compiled=object(), grid=(4, 1, 1), options={}),
        )

        logits_f = torch.empty((2, 2, 64), dtype=torch.bfloat16, device="cuda:1")
        cand_f = torch.empty((2, 2), dtype=torch.int64, device="cuda:1")
        slots_f = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        gens_f = torch.empty((2,), dtype=torch.int32, device="cuda:1")
        live_f = torch.empty((1,), dtype=torch.int32, device="cuda:1")

        verify_op = object.__new__(vocabulary_topk.PreparedSparseChainVerification)
        verify_op.state = req_f
        verify_op.rng = SimpleNamespace(
            generation=torch.empty((4,), dtype=torch.int64, device="cuda:1"),
            target_offset=torch.empty((4,), dtype=torch.int64, device="cuda:1"),
        )
        verify_op.batch = 2
        verify_op.width = 2
        verify_op._has_drafts = True
        verify_op._has_token_limits = False
        verify_op.token_limits = None
        verify_op._surv_dummy = None
        verify_op._functional = True
        verify_op.kernel = SimpleNamespace(kernel=object(), compiled=object(), grid=(2, 1, 1), options={})
        d_ids_f = torch.empty((2, 1, 4), dtype=torch.int64, device="cuda:1")
        d_probs_f = torch.empty((2, 1, 4), dtype=torch.float32, device="cuda:1")
        drafts_f = torch.empty((2, 1), dtype=torch.int64, device="cuda:1")
        t_ids_f = torch.empty((2, 2, 4), dtype=torch.int64, device="cuda:1")
        t_probs_f = torch.empty((2, 2, 4), dtype=torch.float32, device="cuda:1")
        d_valid_f = torch.empty((2, 1), dtype=torch.bool, device="cuda:1")
        t_valid_f = torch.empty((2, 2), dtype=torch.bool, device="cuda:1")
        out_f = SimpleNamespace(
            token_ids=torch.empty((2, 2), dtype=torch.int64, device="cuda:1"),
            proposed_count=torch.empty((2,), dtype=torch.int32, device="cuda:1"),
            accepted_drafts=torch.empty((2,), dtype=torch.int32, device="cuda:1"),
            offered_drafts=torch.empty((2,), dtype=torch.int32, device="cuda:1"),
            valid=torch.empty((2,), dtype=torch.bool, device="cuda:1"),
            rng_increment=torch.empty((2,), dtype=torch.int64, device="cuda:1"),
            survival=torch.empty((2, 1), dtype=torch.float32, device="cuda:1"),
        )

        with FunctionalTensorMode():
            row_shard_pack.write_extra_into_packed_mxfp8(
                FunctionalTensor.to_functional(packed),
                FunctionalTensor.to_functional(extra),
                hidden=hidden,
            )
            row_shard_pack.unpack_mxfp8_to_encoded_bases(
                FunctionalTensor.to_functional(packed),
                hidden=hidden,
                extra_bf16_cols=extra_cols,
                extra_slice_cols=2,
                extra_col_offset_i32=FunctionalTensor.to_functional(off),
            )
            a4_f = row_shard_pack.pack_a4_routes(
                FunctionalTensor.to_functional(x_q),
                FunctionalTensor.to_functional(x_sf_a4),
                FunctionalTensor.to_functional(r_ids),
                FunctionalTensor.to_functional(r_wts),
            )
            row_shard_pack.unpack_a4_routes(a4_f, hidden=hidden, top_k=2)
            megamoe_inputs.prepare_megamoe_inputs(
                FunctionalTensor.to_functional(mm_x),
                FunctionalTensor.to_functional(r_wts),
                FunctionalTensor.to_functional(r_ids),
                FunctionalTensor.to_functional(mm_fp8),
                FunctionalTensor.to_functional(mm_sf),
                FunctionalTensor.to_functional(mm_ids_out),
                FunctionalTensor.to_functional(mm_wts_out),
            )
            topk_op.run(
                FunctionalTensor.to_functional(logits_f),
                FunctionalTensor.to_functional(cand_f),
                slots=FunctionalTensor.to_functional(slots_f),
                generations=FunctionalTensor.to_functional(gens_f),
                live_rows=FunctionalTensor.to_functional(live_f),
            )
            verify_op.run(
                FunctionalTensor.to_functional(d_ids_f),
                FunctionalTensor.to_functional(d_probs_f),
                FunctionalTensor.to_functional(drafts_f),
                FunctionalTensor.to_functional(t_ids_f),
                FunctionalTensor.to_functional(t_probs_f),
                draft_valid=FunctionalTensor.to_functional(d_valid_f),
                target_valid=FunctionalTensor.to_functional(t_valid_f),
                slots=FunctionalTensor.to_functional(slots_f),
                generations=FunctionalTensor.to_functional(gens_f),
                live_rows=FunctionalTensor.to_functional(live_f),
                output=out_f,
            )
    assert env.events == []

    # 2. make_fx fake tracing must not enter torch.cuda.device(...).
    def _traced(packed_in, extra_in, x_q_in, x_sf_in, ids_in, wts_in):
        row_shard_pack.write_extra_into_packed_mxfp8(packed_in, extra_in, hidden=hidden)
        a4 = row_shard_pack.pack_a4_routes(x_q_in, x_sf_in, ids_in, wts_in)
        return row_shard_pack.unpack_a4_routes(a4, hidden=hidden, top_k=2)[0]

    with FakeTensorMode():
        p_f = torch.empty((4, total_cols), dtype=torch.bfloat16, device="cuda:1")
        e_f = torch.empty((4, extra_cols), dtype=torch.bfloat16, device="cuda:1")
        q_f = torch.empty((4, hidden // 8), dtype=torch.int32, device="cuda:1")
        s_f = torch.empty((4, hidden // 64), dtype=torch.int32, device="cuda:1")
        i_f = torch.empty((4, 2), dtype=torch.int32, device="cuda:1")
        w_f = torch.empty((4, 2), dtype=torch.float32, device="cuda:1")
        make_fx(_traced, tracing_mode="fake")(p_f, e_f, q_f, s_f, i_f, w_f)
    assert env.events == []
