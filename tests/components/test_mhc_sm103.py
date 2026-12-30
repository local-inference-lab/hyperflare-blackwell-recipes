# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, cache-lifecycle, and torch.compile tests for SM103 composed mHC."""

from __future__ import annotations

import gc
import weakref

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import mhc_sm103


def test_split_weights_shares_live_tensor_and_evicts_on_gc():
    mhc_sm103._SPLIT_WEIGHTS.clear()
    fn = torch.randn((24, 128), dtype=torch.float32)

    split_a = mhc_sm103._split_weights(fn)
    split_b = mhc_sm103._split_weights(fn)
    assert split_a is split_b
    assert split_a.shape == (64, 128)
    assert split_a.dtype == torch.bfloat16
    assert split_a.is_contiguous()

    reconstructed = split_a[:24].float() + split_a[32:56].float()
    torch.testing.assert_close(reconstructed, fn, atol=1e-4, rtol=1e-4)
    assert torch.equal(split_a[24:32], torch.zeros((8, 128), dtype=torch.bfloat16))
    assert torch.equal(split_a[56:64], torch.zeros((8, 128), dtype=torch.bfloat16))

    split_ref = weakref.ref(split_a)
    fn_key = id(fn)
    assert fn_key in mhc_sm103._SPLIT_WEIGHTS
    del split_a, split_b, reconstructed, fn
    gc.collect()

    assert fn_key not in mhc_sm103._SPLIT_WEIGHTS
    assert split_ref() is None


def test_split_weights_does_not_hit_stale_entry_on_data_ptr_reuse_or_mutation():
    mhc_sm103._SPLIT_WEIGHTS.clear()
    # Two distinct tensors aliasing the exact same backing storage (identical data_ptr())
    # must not collide when one is replaced or mutated.
    backing = torch.full((24, 64), 1.0, dtype=torch.float32)
    fn_first = backing.view(24, 64)
    first_ptr = fn_first.data_ptr()
    split_first = mhc_sm103._split_weights(fn_first).clone()
    assert split_first[:24].float().mean().item() == 1.0

    # Drop fn_first, overwrite the exact same storage address with 2.0, and wrap a new tensor
    # whose data_ptr() equals first_ptr (modeling CUDA allocator address reuse).
    del fn_first
    gc.collect()
    backing.fill_(2.0)
    fn_reused = backing.view(24, 64)
    assert fn_reused.data_ptr() == first_ptr

    split_reused = mhc_sm103._split_weights(fn_reused)
    torch.testing.assert_close(
        split_reused[:24].float() + split_reused[32:56].float(),
        torch.full((24, 64), 2.0, dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )

    # In-place mutation of a live tensor invalidates the cached split via _version.
    fn_reused.fill_(3.5)
    split_mutated = mhc_sm103._split_weights(fn_reused)
    assert split_mutated is not split_reused
    torch.testing.assert_close(
        split_mutated[:24].float() + split_mutated[32:56].float(),
        torch.full((24, 64), 3.5, dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )


def test_sm103_composed_mhc_schema_declares_all_mutated_buffers():
    schema = torch.ops.flare.sm103_composed_mhc.default._schema
    mutated = {arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write}
    readonly = {arg.name for arg in schema.arguments if arg.alias_info is None or not arg.alias_info.is_write}
    assert mutated == {"residual", "post", "comb", "normalized", "dot", "squares", "collapsed"}
    assert readonly == {"inputs", "handle"}


def test_sm103_composed_mhc_fake_tensor_and_fullgraph_compile_preserve_work_buffer_mutations():
    class _StubOwner:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, inputs, residual, post, comb, normalized, dot, squares, collapsed) -> None:
            self.calls += 1
            residual.copy_(inputs[0])
            post.fill_(1.25)
            comb.fill_(0.5)
            normalized.fill_(2.0)
            dot.fill_(3.0)
            squares.fill_(4.0)
            collapsed.fill_(5.0)

    owner = _StubOwner()
    handle = next(mhc_sm103._HANDLES)
    mhc_sm103._OWNERS[handle] = owner
    rows, hidden = 4, 16

    def invoke(x: torch.Tensor):
        residual = torch.zeros_like(x)
        post = torch.zeros((rows, 4), dtype=torch.float32, device=x.device)
        comb = torch.zeros((rows, 4, 4), dtype=torch.float32, device=x.device)
        normalized = torch.zeros((rows, hidden), dtype=x.dtype, device=x.device)
        dot = torch.zeros((mhc_sm103.SPLITS, rows, 24), dtype=torch.float32, device=x.device)
        squares = torch.zeros((mhc_sm103.SPLITS, rows), dtype=torch.float32, device=x.device)
        collapsed = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=x.device)
        mhc_sm103._composed([x], residual, post, comb, normalized, dot, squares, collapsed, handle)
        return residual, post, comb, normalized, dot, squares, collapsed

    with FakeTensorMode():
        fake_x = torch.empty((rows, 4, hidden), dtype=torch.bfloat16)
        fake_outs = invoke(fake_x)
        assert len(fake_outs) == 7
        assert fake_outs[4].shape == (mhc_sm103.SPLITS, rows, 24)
        assert fake_outs[5].shape == (mhc_sm103.SPLITS, rows)
        assert fake_outs[6].shape == (rows, hidden)

    x = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    compiled = torch.compile(invoke, fullgraph=True, backend="aot_eager")
    residual, post, comb, normalized, dot, squares, collapsed = compiled(x)
    assert owner.calls == 1
    assert torch.equal(residual, x)
    assert torch.equal(post, torch.full_like(post, 1.25))
    assert torch.equal(comb, torch.full_like(comb, 0.5))
    assert torch.equal(normalized, torch.full_like(normalized, 2.0))
    assert torch.equal(dot, torch.full_like(dot, 3.0))
    assert torch.equal(squares, torch.full_like(squares, 4.0))
    assert torch.equal(collapsed, torch.full_like(collapsed, 5.0))


def test_composed_mhc_and_kda_addresses_scope_triton_to_target_cuda_ordinal(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest

    from hyperflare_recipes.components import kda_speculation
    from tests.components.test_multi_ordinal_cuda_device_scope import (
        _FakeCudaTensor as _BaseFakeCudaTensor,
        _MultiOrdinalCudaEnv,
    )

    class _FakeCudaTensor(_BaseFakeCudaTensor):
        def view(self, *shape):
            return _FakeCudaTensor(shape, self.dtype, device=self.device)

        def copy_(self, _other):
            return self

    env = _MultiOrdinalCudaEnv(monkeypatch)

    # 1. ComposedMHC.__init__ warmup and ComposedMHC.run execute under cuda:1 while ambient is cuda:0
    # across both BF16 "pre" and FP32-norm "post_pre" (prepare_triton + mix + launch_triton) paths.
    warmup_devices: list[tuple[str, int]] = []
    run_devices: list[tuple[str, int]] = []

    class _FakeCompiled:
        def __getitem__(self, _grid):
            def _invoke(*_args):
                run_devices.append(("project", env.active))

            return _invoke

    monkeypatch.setattr(
        mhc_sm103,
        "_split_weights",
        lambda fn: _FakeCudaTensor((64, fn.shape[1]), torch.bfloat16, device=fn.device),
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=torch.float32, device="cpu": _FakeCudaTensor(shape, dtype, device=device),
    )
    monkeypatch.setattr(
        mhc_sm103._project,
        "fn",
        SimpleNamespace(
            warmup=lambda *_a, **_kw: (warmup_devices.append(("project", env.active)), _FakeCompiled())[1]
        ),
    )
    import ignition.preparation.triton as prep_triton

    monkeypatch.setattr(
        prep_triton,
        "prepare_triton",
        lambda kernel, _args, grid, **options: (
            warmup_devices.append(("prepare_triton", env.active)),
            SimpleNamespace(kernel=kernel, compiled=object(), grid=grid, options=options, args=_args),
        )[1],
    )
    monkeypatch.setattr(
        prep_triton,
        "launch_triton",
        lambda *_a, **_kw: run_devices.append(("launch_triton", env.active)),
    )
    fake_flashinfer_mhc = SimpleNamespace(
        _mhc_post_impl=lambda *_a: run_devices.append(("mix", env.active)),
        _mhc_pre_big_fuse_impl=lambda *_a: run_devices.append(("fuse", env.active)),
    )
    fake_flashinfer_norm = SimpleNamespace(
        rmsnorm=lambda *_a, **_kw: run_devices.append(("norm", env.active)),
    )
    fake_triton_norm = SimpleNamespace(rms_norm_kernel=object())
    monkeypatch.setitem(sys.modules, "flashinfer.mhc", fake_flashinfer_mhc)
    monkeypatch.setitem(sys.modules, "flashinfer.norm", fake_flashinfer_norm)
    monkeypatch.setitem(sys.modules, "flashinfer.triton.kernels.norm", fake_triton_norm)

    d1, d0 = "cuda:1", "cuda:0"
    hidden, rows = 64, 300
    weights_bf16 = SimpleNamespace(
        fn=_FakeCudaTensor((24, 4 * hidden), torch.float32, device=d1),
        norm=_FakeCudaTensor((hidden,), torch.bfloat16, device=d1),
        scale=_FakeCudaTensor((3,), torch.float32, device=d1),
        base=_FakeCudaTensor((24,), torch.float32, device=d1),
    )
    scratch_d1 = SimpleNamespace(residual=_FakeCudaTensor((rows, 4, hidden), torch.bfloat16, device=d1))

    composed = mhc_sm103.ComposedMHC(
        "pre", weights_bf16, scratch_d1, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=4, norm_eps=1e-6
    )
    assert warmup_devices == [("project", 1)]
    assert env.active == 0

    t_res = _FakeCudaTensor((rows, 4, hidden), torch.bfloat16, device=d1)
    t_post = _FakeCudaTensor((rows, 4), torch.float32, device=d1)
    t_comb = _FakeCudaTensor((rows, 4, 4), torch.float32, device=d1)
    t_norm = _FakeCudaTensor((rows, hidden), torch.bfloat16, device=d1)
    t_dot = _FakeCudaTensor((mhc_sm103.SPLITS, rows, 24), torch.float32, device=d1)
    t_sq = _FakeCudaTensor((mhc_sm103.SPLITS, rows), torch.float32, device=d1)
    t_col = _FakeCudaTensor((rows, hidden), torch.bfloat16, device=d1)
    composed.run([t_res], t_res, t_post, t_comb, t_norm, t_dot, t_sq, t_col)
    assert run_devices == [("project", 1), ("fuse", 1), ("norm", 1)]
    assert env.active == 0

    # FP32 norm + "post_pre" exercises prepare_triton, self.mix, and launch_triton under cuda:1.
    warmup_devices.clear()
    run_devices.clear()
    weights_fp32 = SimpleNamespace(
        fn=weights_bf16.fn,
        norm=_FakeCudaTensor((hidden,), torch.float32, device=d1),
        scale=weights_bf16.scale,
        base=weights_bf16.base,
    )
    composed_post_pre = mhc_sm103.ComposedMHC(
        "post_pre", weights_fp32, scratch_d1, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=4, norm_eps=1e-6
    )
    assert warmup_devices == [("prepare_triton", 1), ("project", 1)]
    assert env.active == 0
    t_src = _FakeCudaTensor((rows, hidden), torch.bfloat16, device=d1)
    composed_post_pre.run([t_src, t_res, t_post, t_comb], t_res, t_post, t_comb, t_norm, t_dot, t_sq, t_col)
    assert run_devices == [("mix", 1), ("project", 1), ("fuse", 1), ("launch_triton", 1)]
    assert env.active == 0

    # Symmetric mixed-device and non-CUDA rejection in ComposedMHC.__init__ and ComposedMHC.run.
    bad_scratch = SimpleNamespace(residual=_FakeCudaTensor((rows, 4, hidden), torch.bfloat16, device=d0))
    with pytest.raises(ValueError, match="requires all operands on cuda:0"):
        mhc_sm103.ComposedMHC(
            "pre", weights_bf16, bad_scratch, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=4, norm_eps=1e-6
        )
    cpu_scratch = SimpleNamespace(residual=_FakeCudaTensor((rows, 4, hidden), torch.bfloat16, device="cpu"))
    with pytest.raises(ValueError, match="requires CUDA operands"):
        mhc_sm103.ComposedMHC(
            "pre", weights_bf16, cpu_scratch, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=4, norm_eps=1e-6
        )
    with pytest.raises(ValueError, match="requires CUDA operands on cuda:1"):
        composed.run([t_res], t_res, t_post, t_comb, t_norm, t_dot, t_sq, _FakeCudaTensor((rows, hidden), device="cpu"))
    assert env.active == 0

    # 2. _pack_kda_addresses scopes _address_tables launch to cuda:1 and rejects mixed/non-CUDA devices.
    kda_devices: list[int] = []

    class _FakeAddrKernel:
        def __getitem__(self, _grid):
            def _invoke(*_args, **_kwargs):
                kda_devices.append(env.active)

            return _invoke

    monkeypatch.setattr(kda_speculation, "_address_tables", _FakeAddrKernel())
    backing = _FakeCudaTensor((16,), torch.uint8, device=d1)
    corr = _FakeCudaTensor((16,), torch.float32, device=d1)
    kg = _FakeCudaTensor((16,), torch.float32, device=d1)
    tables = [_FakeCudaTensor((2,), torch.int64, device=d1) for _ in range(6)]
    kda_speculation._pack_kda_addresses._init_fn(
        backing, corr, kg, tables, [0, 8], [4, 4], 8, 4, 2, 8, 4, 2
    )
    assert kda_devices == [1]
    assert env.active == 0

    bad_tables = list(tables)
    bad_tables[-1] = _FakeCudaTensor((2,), torch.int64, device=d0)
    with pytest.raises(ValueError, match="requires all operands on cuda:1"):
        kda_speculation._pack_kda_addresses._init_fn(
            backing, corr, kg, bad_tables, [0, 8], [4, 4], 8, 4, 2, 8, 4, 2
        )
    with pytest.raises(ValueError, match="requires CUDA operands"):
        kda_speculation._pack_kda_addresses._init_fn(
            _FakeCudaTensor((16,), torch.uint8, device="cpu"),
            corr, kg, tables, [0, 8], [4, 4], 8, 4, 2, 8, 4, 2,
        )
    assert kda_devices == [1]
    assert env.active == 0
