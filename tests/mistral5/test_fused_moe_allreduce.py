# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, FakeTensor/make_fx aliasing, and 2-GPU TP2 CUDA tests for fused Shortcut Latent MoE all-reduce."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import gc
import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from hyperflare_recipes.components import linear, moe as comp_moe
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import mlp as m5_mlp
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5 import mtp as m5_mtp
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights, UngatedMLPWeights
from ignition.preparation.scratch import ScratchArena


def _moe_cfg(*, dim: int, d_lat: int, shared_inter: int = 256, num_experts: int = 8, top_k: int = 2):
    return SimpleNamespace(
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        expert_latent_dim=d_lat,
        shared_intermediate_dim=shared_inter,
        routed_scale=1.0,
        renorm_strategy="NORMALIZED_SIGMOID",
        router_bias_space="score",
        expert_latent_rms_norm=True,
    )


def _dummy_experts(num_experts: int = 8):
    return SimpleNamespace(
        num_experts=num_experts,
        has_csf_blocks=False,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        _impl=SimpleNamespace(w1_fp4=None, w2_fp4=None),
    )


def _dummy_latent_moe_weights(
    dim: int,
    d_lat: int,
    shared_inter: int = 256,
    num_experts: int = 8,
    *,
    routed_up: torch.Tensor | None = None,
    routed_norm: torch.Tensor | None = None,
) -> LatentMoEWeights:
    return LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=None,
        gate=torch.zeros((num_experts, dim), dtype=torch.bfloat16),
        router_biases=torch.zeros((num_experts,), dtype=torch.float32),
        routed_expert_down_proj=torch.zeros((d_lat, dim), dtype=torch.bfloat16),
        routed_expert_norm=(
            torch.ones((d_lat,), dtype=torch.bfloat16) if routed_norm is None else routed_norm
        ),
        routed_expert_up_proj=(
            torch.zeros((dim, d_lat), dtype=torch.bfloat16) if routed_up is None else routed_up
        ),
        experts=_dummy_experts(num_experts),
        shared_experts=UngatedMLPWeights(
            w1=torch.zeros((shared_inter, dim), dtype=torch.bfloat16),
            w2=torch.zeros((dim, shared_inter), dtype=torch.bfloat16),
        ),
    )


class _StubProjection:
    def __init__(self, _source, weight, output, *, name, **_kw):
        self.weight = weight
        self.output = output
        self.name = name
        self._func = False

    def functional(self, **_kw):
        self._func = True
        return self

    def __call__(self, x, *, output=None):
        dst = output if output is not None else (None if self._func else self.output)
        if self.name.endswith(".routed_up"):
            val = torch.matmul(x.float(), self.weight.float().t()).to(torch.bfloat16)
        else:
            val = torch.zeros(
                (x.shape[0], self.weight.shape[0]),
                dtype=torch.float32 if self.name.endswith(".gate") else torch.bfloat16,
                device=x.device,
            )
        if dst is None:
            return val
        dst.copy_(val)
        return dst


class _StubRouter:
    def __init__(self, _logits, scratch, **_kw):
        self.scratch = scratch
        self._func = False

    def functional(self, **_kw):
        self._func = True
        return self

    def __call__(self, _logits, **_kw):
        return self.scratch if self._func else None


class _StubRMSNorm:
    def __init__(self, _src, weight, output, *, eps=1e-5, identity: bool = False, **_kw):
        self.weight = weight
        self.output = output
        self.eps = eps
        self.identity = identity
        self._func = False

    def functional(self, **_kw):
        self._func = True
        return self

    def __call__(self, x):
        if self.identity:
            val = x
        else:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            val = (xf * inv * self.weight.float()).to(torch.bfloat16)
        if self._func:
            return val
        self.output.copy_(val)
        return self.output


def _patch_latent_moe_stubs(
    monkeypatch,
    *,
    routed_val: torch.Tensor,
    shared_val: torch.Tensor,
    ar_cls,
    identity_norm: bool = False,
) -> None:
    class _StubExperts:
        _is_tiered_routed_experts = False

        def __init__(self, _latent, _weights, _ids, _w, output, **_kw):
            self.output = output
            self._func = False

        def functional(self, **_kw):
            self._func = True
            return self

        def __call__(self, *args, output=None, **_kw):
            del args
            dst = output if output is not None else (None if self._func else self.output)
            if dst is None:
                return routed_val.clone()
            dst.copy_(routed_val)
            return dst

    class _StubSharedMLP:
        def __init__(self, _src, _w1, _w2, _proj, _inter, output, **_kw):
            self.output = output
            self._func = False

        def functional(self, **_kw):
            self._func = True
            return self

        def __call__(self, _src, *, encoded_bases=None, output=None):
            del encoded_bases
            dst = output if output is not None else (None if self._func else self.output)
            if dst is None:
                return shared_val.clone()
            dst.copy_(shared_val)
            return dst

    monkeypatch.setattr(m5_moe, "UnquantizedProjection", _StubProjection)
    monkeypatch.setattr(m5_moe, "prepare_projection", _StubProjection)
    monkeypatch.setattr(m5_moe, "PreparedRouter", _StubRouter)
    monkeypatch.setattr(
        m5_moe,
        "PreparedRMSNorm",
        lambda *a, **kw: _StubRMSNorm(*a, identity=identity_norm, **kw),
    )
    monkeypatch.setattr(m5_moe, "PreparedRoutedExperts", _StubExperts)
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", _StubSharedMLP)
    monkeypatch.setattr(m5_moe, "PreparedAllReduce", ar_cls)
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda _t: None)


@pytest.mark.parametrize(
    ("variant", "dim", "d_lat", "shared_inter"),
    [
        ("nano", 3072, 768, 4096),
        ("flash", 5632, 1536, 7168),
    ],
)
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 6, 8, 32, 4096])
def test_latent_moe_scratch_fused_ar_alignment_and_slicing_cpu(
    variant: str,
    dim: int,
    d_lat: int,
    shared_inter: int,
    tokens: int,
) -> None:
    """Fused MoE all-reduce scratch slices are disjoint, contiguous, and 16B/256B-aligned across Nano and Flash."""
    del variant
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=shared_inter)

    # TP=1 keeps aliased local/reduced outputs with no fused all-reduce backing buffer.
    tp1 = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=1)
    assert tp1.fused_ar_in is None
    assert tp1.fused_ar_out is None
    assert tp1.reduced_expert_out is tp1.expert_out
    assert tp1.reduced_shared_output is tp1.shared.output

    # TP=2 packs expert_out and shared.output contiguously into fused_ar_in (and reduced views into fused_ar_out).
    tp2 = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=2)
    assert tp2.fused_ar_in is not None and tp2.fused_ar_out is not None
    expected_elems = tokens * (d_lat + dim)
    assert tp2.fused_ar_in.shape == (expected_elems,)
    assert tp2.fused_ar_out.shape == (expected_elems,)
    assert tp2.expert_out.is_contiguous() and tp2.expert_out.shape == (tokens, d_lat)
    assert tp2.shared.output.is_contiguous() and tp2.shared.output.shape == (tokens, dim)
    assert tp2.reduced_expert_out.is_contiguous() and tp2.reduced_expert_out.shape == (tokens, d_lat)
    assert tp2.reduced_shared_output.is_contiguous() and tp2.reduced_shared_output.shape == (tokens, dim)

    shared_byte_offset = tokens * d_lat * 2
    assert shared_byte_offset % 16 == 0
    assert shared_byte_offset % 256 == 0
    assert (expected_elems * 2) % 16 == 0
    assert (expected_elems * 2) % 256 == 0
    assert tp2.expert_out.data_ptr() == tp2.fused_ar_in.data_ptr()
    assert tp2.shared.output.data_ptr() == tp2.fused_ar_in.data_ptr() + shared_byte_offset
    assert tp2.reduced_expert_out.data_ptr() == tp2.fused_ar_out.data_ptr()
    assert tp2.reduced_shared_output.data_ptr() == tp2.fused_ar_out.data_ptr() + shared_byte_offset
    assert tp2.fused_ar_in.data_ptr() != tp2.fused_ar_out.data_ptr()


def test_ungated_mlp_scratch_output_override_validates_device_cpu() -> None:
    """UngatedMLPScratch.allocate rejects output overrides on a mismatched device immediately."""
    meta_out = torch.empty((4, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="output override must be contiguous BF16"):
        m5_mlp.UngatedMLPScratch.allocate(4, 128, 256, "cpu", output=meta_out)


def test_latent_moe_scratch_rows_repacks_contiguously_without_gap_cpu() -> None:
    """Slicing a larger LatentMoEScratch via .rows(sub) preserves zero-gap contiguous packing."""
    dim, d_lat = 5632, 1536
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=7168)
    full = m5_moe.LatentMoEScratch.allocate(64, dim, moe_cfg, "cpu", world_size=2)

    for sub in (1, 2, 3, 4, 6, 8, 16, 32, 64):
        sliced = full.rows(sub)
        assert sliced.fused_ar_in is not None and sliced.fused_ar_out is not None
        expected_elems = sub * (d_lat + dim)
        assert sliced.fused_ar_in.shape == (expected_elems,)
        assert sliced.fused_ar_out.shape == (expected_elems,)
        assert sliced.fused_ar_in.data_ptr() == full.fused_ar_in.data_ptr()
        assert sliced.fused_ar_out.data_ptr() == full.fused_ar_out.data_ptr()
        shared_off = sub * d_lat * 2
        assert sliced.expert_out.data_ptr() == sliced.fused_ar_in.data_ptr()
        assert sliced.shared.output.data_ptr() == sliced.fused_ar_in.data_ptr() + shared_off
        assert sliced.reduced_expert_out.data_ptr() == sliced.fused_ar_out.data_ptr()
        assert sliced.reduced_shared_output.data_ptr() == sliced.fused_ar_out.data_ptr() + shared_off

        # Writes to expert_out and shared.output populate exact disjoint halves of fused_ar_in.
        sliced.fused_ar_in.zero_()
        sliced.expert_out.fill_(1.5)
        sliced.shared.output.fill_(-2.25)
        assert torch.all(sliced.fused_ar_in[: sub * d_lat] == 1.5)
        assert torch.all(sliced.fused_ar_in[sub * d_lat :] == -2.25)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("tokens", [1, 3, 4, 8])
def test_prepared_latent_moe_fused_allreduce_count_and_bit_exact_parity_cpu(
    monkeypatch,
    world_size: int,
    tokens: int,
) -> None:
    """Fused PreparedLatentMoE halves collectives (2 -> 1) and matches separate all-reduces bit-for-bit."""
    dim, d_lat, shared_inter = 128, 64, 128
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=shared_inter)

    gen = torch.Generator(device="cpu").manual_seed(100 + world_size * 10 + tokens)
    rank_routed_partials = [
        torch.randn((tokens, d_lat), generator=gen, dtype=torch.bfloat16) for _ in range(world_size)
    ]
    rank_shared_partials = [
        torch.randn((tokens, dim), generator=gen, dtype=torch.bfloat16) for _ in range(world_size)
    ]
    up_weight = torch.randn((dim, d_lat), generator=gen, dtype=torch.bfloat16) * 0.25
    norm_weight = torch.randn((d_lat,), generator=gen, dtype=torch.bfloat16).abs() + 0.5

    def _run_mode(*, fuse: bool, use_functional: bool = False):
        ar_records: list[tuple[str, tuple[int, ...], int]] = []
        rank_idx = 0

        class _FakeAR:
            def __init__(self, src, dst, *, runtime, name, **_kw):
                del src
                self.runtime = runtime
                self.output = dst
                self.name = name
                self.single = runtime is None
                self._func = False

            def functional(self, **_kw):
                self._func = True
                return self

            def __call__(self, src, output=None, *, dependencies=(), **_kw):
                dst = output if output is not None else (torch.empty_like(src) if self._func else self.output)
                ar_records.append((self.name, tuple(src.shape), len(dependencies)))
                if self.name.endswith(".moe_all_reduce"):
                    per_rank = [
                        torch.cat((r.reshape(-1), s.reshape(-1))).view(src.shape)
                        for r, s in zip(rank_routed_partials, rank_shared_partials, strict=True)
                    ]
                    assert torch.equal(src, per_rank[rank_idx])
                elif self.name.endswith(".routed_all_reduce"):
                    per_rank = rank_routed_partials
                    assert torch.equal(src, per_rank[rank_idx])
                else:
                    per_rank = rank_shared_partials
                    assert torch.equal(src, per_rank[rank_idx])
                total = sum((t.float() for t in per_rank), torch.zeros_like(src, dtype=torch.float32))
                dst.copy_(total.to(src.dtype))
                return dst

        _patch_latent_moe_stubs(
            monkeypatch,
            routed_val=rank_routed_partials[rank_idx],
            shared_val=rank_shared_partials[rank_idx],
            ar_cls=_FakeAR,
        )

        weights = _dummy_latent_moe_weights(
            dim,
            d_lat,
            shared_inter=shared_inter,
            routed_up=up_weight,
            routed_norm=norm_weight,
        )
        scratch = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=world_size)
        src = torch.zeros((tokens, dim), dtype=torch.bfloat16)
        layer = m5_moe.PreparedLatentMoE(
            weights,
            moe_cfg,
            src,
            src,
            scratch,
            session=SimpleNamespace(),
            name="block3.moe",
            routed_workspace=ScratchArena("cpu"),
            shared_workspace=ScratchArena("cpu"),
            runtime=SimpleNamespace(world_size=world_size),
            fuse_all_reduce=fuse,
        )
        if use_functional:
            layer.functional(session=SimpleNamespace())
        assert layer.has_fused_collective is fuse
        assert layer.has_routed_collective is True
        routed_out, shared_out = layer(src, src)
        return routed_out.clone(), shared_out.clone(), ar_records

    sep_routed, sep_shared, sep_calls = _run_mode(fuse=False)
    fused_routed, fused_shared, fused_calls = _run_mode(fuse=True)
    func_routed, func_shared, func_calls = _run_mode(fuse=True, use_functional=True)

    assert len(sep_calls) == 2
    assert [name for name, _, _ in sep_calls] == ["block3.moe.routed_all_reduce", "block3.moe.shared_all_reduce"]
    assert len(fused_calls) == 1
    assert fused_calls == [("block3.moe.moe_all_reduce", (tokens, d_lat + dim), 2)]
    assert len(func_calls) == 1
    assert func_calls == [("block3.moe.moe_all_reduce", (tokens, d_lat + dim), 0)]

    assert torch.equal(fused_routed, sep_routed)
    assert torch.equal(fused_shared, sep_shared)
    assert torch.equal(func_routed, sep_routed)
    assert torch.equal(func_shared, sep_shared)


def test_prepared_latent_moe_tp1_passthrough_and_fail_closed_guards_cpu(monkeypatch) -> None:
    """TP=1 performs zero collectives and invalid fused/unfused call combinations fail closed."""
    dim, d_lat, shared_inter = 128, 64, 128
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=shared_inter)

    ar_constructed: list[str] = []

    class _RecordingAR:
        def __init__(self, *_a, name, **_kw):
            ar_constructed.append(name)

    routed_dummy = torch.ones((4, d_lat), dtype=torch.bfloat16)
    shared_dummy = torch.ones((4, dim), dtype=torch.bfloat16)
    _patch_latent_moe_stubs(
        monkeypatch,
        routed_val=routed_dummy,
        shared_val=shared_dummy,
        ar_cls=_RecordingAR,
    )
    monkeypatch.setattr(linear, "UnquantizedProjection", _StubProjection)
    monkeypatch.setattr(
        comp_moe.fused_moe,
        "plan_execution",
        lambda *, capacity, **kw: SimpleNamespace(
            capacity=capacity,
            request=lambda **rkw: SimpleNamespace(**rkw),
            scratch_specs=lambda: (),
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
        ),
    )

    weights = _dummy_latent_moe_weights(dim, d_lat, shared_inter=shared_inter)
    src = torch.zeros((4, dim), dtype=torch.bfloat16)

    # TP=1 with fuse_all_reduce=True stays a clean zero-collective passthrough.
    scratch_tp1 = m5_moe.LatentMoEScratch.allocate(4, dim, moe_cfg, "cpu", world_size=1)
    layer_tp1 = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch_tp1,
        session=SimpleNamespace(),
        name="tp1.moe",
        routed_workspace=ScratchArena("cpu"),
        shared_workspace=ScratchArena("cpu"),
        runtime=None,
        fuse_all_reduce=True,
    )
    assert ar_constructed == []
    assert layer_tp1.has_fused_collective is False
    assert layer_tp1.has_routed_collective is False
    with pytest.raises(RuntimeError, match="finish_fused"):
        layer_tp1.finish_fused(scratch_tp1.expert_out, scratch_tp1.shared.output)

    # TP=2 with fuse_all_reduce=True rejects run_shared, finish_routed, and run_routed.
    scratch_tp2 = m5_moe.LatentMoEScratch.allocate(4, dim, moe_cfg, "cpu", world_size=2)
    layer_tp2 = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch_tp2,
        session=SimpleNamespace(),
        name="tp2.moe",
        routed_workspace=ScratchArena("cpu"),
        shared_workspace=ScratchArena("cpu"),
        runtime=SimpleNamespace(world_size=2),
        fuse_all_reduce=True,
    )
    assert ar_constructed == ["tp2.moe.moe_all_reduce"]
    with pytest.raises(RuntimeError, match="run_shared"):
        layer_tp2.run_shared(src)
    with pytest.raises(RuntimeError, match="finish_routed"):
        layer_tp2.finish_routed(scratch_tp2.expert_out)
    with pytest.raises(RuntimeError, match="finish_routed"):
        layer_tp2.run_routed(src)

    # Broken aliasing between fused_ar_in and expert_out fails closed at construction.
    bad_scratch = m5_moe.LatentMoEScratch(
        router_logits=scratch_tp2.router_logits,
        routes=scratch_tp2.routes,
        latent=scratch_tp2.latent,
        expert_out=torch.zeros_like(scratch_tp2.expert_out),
        reduced_expert_out=scratch_tp2.reduced_expert_out,
        normed_latent=scratch_tp2.normed_latent,
        routed_output=scratch_tp2.routed_output,
        shared=scratch_tp2.shared,
        reduced_shared_output=scratch_tp2.reduced_shared_output,
        fused_ar_in=scratch_tp2.fused_ar_in,
        fused_ar_out=scratch_tp2.fused_ar_out,
    )
    with pytest.raises(ValueError, match="alias disjoint contiguous slices"):
        m5_moe.PreparedLatentMoE(
            weights,
            moe_cfg,
            src,
            src,
            bad_scratch,
            session=SimpleNamespace(),
            name="bad.moe",
            routed_workspace=ScratchArena("cpu"),
            shared_workspace=ScratchArena("cpu"),
            runtime=SimpleNamespace(world_size=2),
            fuse_all_reduce=True,
        )


def test_should_fuse_moe_all_reduce_overlap_and_capacity_policy_cpu() -> None:
    """Verify unified fusion eligibility helpers plus decode/verify/serial vs overlapped prefill/mixed policy."""
    dim, d_lat = 5632, 1536
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=7168)
    scratch_4 = m5_moe.LatentMoEScratch.allocate(4, dim, moe_cfg, "cpu", world_size=2)
    scratch_4096 = m5_moe.LatentMoEScratch.allocate(4096, dim, moe_cfg, "cpu", world_size=2)
    roce_rt = SimpleNamespace(world_size=2, max_size=512 * dim * 2, pipe_bytes=4096 * dim * 2)
    dma_rt = SimpleNamespace(world_size=2, max_bytes=4096 * dim * 2)
    pcie_rt = SimpleNamespace(
        world_size=2,
        for_stream=lambda: SimpleNamespace(eager_buffer_bytes=512 * dim * 2),
    )

    assert m5_moe.can_pack_fused_moe_all_reduce(d_lat, dim) is True
    assert m5_moe.can_pack_fused_moe_all_reduce(d_lat + 4, dim) is False
    assert m5_moe.can_fuse_moe_all_reduce(
        world_size=2, tokens=4, latent_dim=d_lat + 4, hidden=dim, runtime=roce_rt
    ) is False

    # TP=1 never fuses.
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=1, stream_overlap=True, mode="decode", tokens=4,
            latent_dim=d_lat, hidden=dim, runtime=None, scratch=scratch_4,
        )
        is False
    )

    # Overlapped decode and verify fuse on both RoCE and PCIe runtimes.
    for mode in ("decode", "verify"):
        for rt in (roce_rt, pcie_rt):
            assert (
                m5_decoder._should_fuse_moe_all_reduce(
                    world_size=2, stream_overlap=True, mode=mode, tokens=4,
                    latent_dim=d_lat, hidden=dim, runtime=rt, scratch=scratch_4,
                )
                is True
            )

    # Overlapped prefill and mixed stay un-fused so shared_all_reduce overlaps behind routed_task.
    for mode in ("prefill", "mixed"):
        assert (
            m5_decoder._should_fuse_moe_all_reduce(
                world_size=2, stream_overlap=True, mode=mode, tokens=4096,
                latent_dim=d_lat, hidden=dim, runtime=roce_rt, scratch=scratch_4096,
            )
            is False
        )

    # Serial prefill (stream_overlap=False) fuses within runtime capacity and stays un-fused when it would exceed capacity.
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=2, stream_overlap=False, mode="prefill", tokens=4,
            latent_dim=d_lat, hidden=dim, runtime=roce_rt, scratch=scratch_4,
        )
        is True
    )
    # 4096 * (1536 + 5632) * 2 = 58.72 MiB > pipe_bytes/max_bytes (4096 * 5632 * 2 = 46.14 MiB).
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=2, stream_overlap=False, mode="prefill", tokens=4096,
            latent_dim=d_lat, hidden=dim, runtime=roce_rt, scratch=scratch_4096,
        )
        is False
    )
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=2, stream_overlap=False, mode="prefill", tokens=4096,
            latent_dim=d_lat, hidden=dim, runtime=dma_rt, scratch=scratch_4096,
        )
        is False
    )
    # Tight PCIe runtime that fits 4 * dim * 2 but NOT 4 * (d_lat + dim) * 2 falls back cleanly.
    tight_pcie = SimpleNamespace(
        world_size=2,
        for_stream=lambda: SimpleNamespace(eager_buffer_bytes=4 * dim * 2),
    )
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=2, stream_overlap=True, mode="decode", tokens=4,
            latent_dim=d_lat, hidden=dim, runtime=tight_pcie, scratch=scratch_4,
        )
        is False
    )

    # PCIe channel with max_size < eager_buffer_bytes uses min(max_size, eager_buffer_bytes),
    # while RoCE runtimes preserve max(max_size, pipe_bytes).
    asymmetric_pcie = SimpleNamespace(
        world_size=2,
        for_stream=lambda: SimpleNamespace(
            max_size=4 * dim * 2,
            eager_buffer_bytes=64 * (d_lat + dim) * 2,
        ),
    )
    assert m5_moe.collective_runtime_max_bytes(asymmetric_pcie) == 4 * dim * 2
    assert m5_moe.collective_runtime_max_bytes(roce_rt) == 4096 * dim * 2
    assert (
        m5_decoder._should_fuse_moe_all_reduce(
            world_size=2, stream_overlap=True, mode="decode", tokens=4,
            latent_dim=d_lat, hidden=dim, runtime=asymmetric_pcie, scratch=scratch_4,
        )
        is False
    )


def test_collective_runtimes_widens_oneshot_for_aligned_moe_only_cpu(monkeypatch) -> None:
    """_collective_runtimes widens one_shot_tokens when fused MoE exceeds base floor and skips non-%8 widths."""
    oneshot_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_reduce_runtime",
        lambda _group, _device, **kw: oneshot_calls.append(kw) or SimpleNamespace(kind="oneshot", world_size=2),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda _group, _device, **kw: SimpleNamespace(kind="dma", world_size=2),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _group, _device, **kw: SimpleNamespace(kind="gather", world_size=2),
    )

    def _run_sizing(
        *,
        prefill_chunk: int,
        max_concurrency: int,
        d_lat: int,
        draft_tokens: int = 3,
        dim: int = 5632,
    ) -> int:
        oneshot_calls.clear()
        params = replace(
            RECIPE.parameters,
            max_concurrency=max_concurrency,
            prefill_chunk=prefill_chunk,
            vision=replace(RECIPE.parameters.vision, language_model_only=True),
            speculation=replace(
                RECIPE.parameters.speculation,
                draft_tokens=draft_tokens,
                token_capacity=128,
            ),
        )
        cfg = m5_bootstrap.PreparationConfig(parameters=params, devices=(0, 1))
        model_cfg = SimpleNamespace(
            dim=dim,
            unemb_logits_in_fp32=True,
            moe=SimpleNamespace(expert_latent_dim=d_lat),
        )
        m5_bootstrap._collective_runtimes(
            cfg,
            model_cfg,
            slots=cfg.request_capacity,
            world_size=2,
            group=object(),
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage=object()),
            cleanup=m5_bootstrap._RankCleanup(torch.device("cpu")),
        )
        assert len(oneshot_calls) == 1
        return int(oneshot_calls[0]["max_tokens"])

    # Default prefill_chunk=4096 keeps base floor 512 >= fused_moe_tokens -> zero extra bytes.
    assert _run_sizing(prefill_chunk=4096, max_concurrency=8, d_lat=1536) == 512

    # When prefill_chunk=128 (below DMA threshold) and sample_rows=128 (concurrency=16, draft_tokens=7 -> width 8),
    # aligned d_lat=1536 widens one_shot_tokens from 128 -> ceil(128 * (1536 + 5632) / 5632) = 163.
    expected_widened = -(-(128 * (1536 + 5632)) // 5632)
    assert expected_widened == 163
    assert _run_sizing(prefill_chunk=128, max_concurrency=16, draft_tokens=7, d_lat=1536) == expected_widened

    # Non-multiple-of-8 latent width disables fused packing and leaves one_shot_tokens at 128.
    assert _run_sizing(prefill_chunk=128, max_concurrency=16, draft_tokens=7, d_lat=1540) == 128


@pytest.mark.parametrize("routed_func,shared_func", [(True, False), (False, True)])
def test_prepared_latent_moe_partial_functional_and_non_aliasing_bound_checks_cpu(
    monkeypatch,
    routed_func: bool,
    shared_func: bool,
) -> None:
    """Partial .functional() reduces fresh outputs (never stale scratch) and bound mode rejects non-aliasing inputs."""
    tokens, dim, d_lat, shared_inter = 4, 128, 64, 128
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=shared_inter)
    gen = torch.Generator(device="cpu").manual_seed(2026 + int(routed_func) * 10 + int(shared_func))
    routed_val = torch.randn((tokens, d_lat), generator=gen, dtype=torch.bfloat16)
    shared_val = torch.randn((tokens, dim), generator=gen, dtype=torch.bfloat16)
    up_weight = torch.randn((dim, d_lat), generator=gen, dtype=torch.bfloat16) * 0.25

    ar_func_calls = 0

    class _TrackingAR:
        def __init__(self, _src, dst, **_kw):
            self.output = dst
            self._func = False

        def functional(self, **_kw):
            nonlocal ar_func_calls
            ar_func_calls += 1
            self._func = True
            return self

        def __call__(self, src, output=None, *, dependencies=(), **_kw):
            del dependencies
            dst = output if output is not None else (torch.empty_like(src) if self._func else self.output)
            dst.copy_((src.float() * 2.0).to(src.dtype))
            return dst

    _patch_latent_moe_stubs(
        monkeypatch,
        routed_val=routed_val,
        shared_val=shared_val,
        ar_cls=_TrackingAR,
        identity_norm=True,
    )

    weights = _dummy_latent_moe_weights(dim, d_lat, shared_inter=shared_inter, routed_up=up_weight)
    src = torch.zeros((tokens, dim), dtype=torch.bfloat16)

    # 1. Bound mode rejects non-aliasing custom outputs instead of silently reducing stale scratch.
    bound_scratch = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=2)
    bound_layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        bound_scratch,
        session=SimpleNamespace(),
        name="bound.moe",
        routed_workspace=ScratchArena("cpu"),
        shared_workspace=ScratchArena("cpu"),
        runtime=SimpleNamespace(world_size=2),
        fuse_all_reduce=True,
    )
    custom_routed = torch.ones((tokens, d_lat), dtype=torch.bfloat16)
    custom_shared = torch.ones((tokens, dim), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="alias scratch.expert_out"):
        bound_layer.finish_fused(custom_routed, bound_scratch.shared.output)
    with pytest.raises(ValueError, match="alias scratch.shared.output"):
        bound_layer.finish_fused(bound_scratch.expert_out, custom_shared)

    # 2. Partial .functional() converts fused_all_reduce and reduces fresh values rather than poisoned scratch.
    part_scratch = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=2)
    assert part_scratch.fused_ar_in is not None
    part_scratch.fused_ar_in.fill_(-999.0)
    part_layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        part_scratch,
        session=SimpleNamespace(),
        name="partial.moe",
        routed_workspace=ScratchArena("cpu"),
        shared_workspace=ScratchArena("cpu"),
        runtime=SimpleNamespace(world_size=2),
        fuse_all_reduce=True,
    )
    part_layer.functional(session=SimpleNamespace(), routed=routed_func, shared=shared_func)
    assert ar_func_calls == 1
    assert part_layer.scratch is not None

    local_routed = part_layer.run_routed_local(src)
    local_shared = part_layer.run_shared_local(src)
    routed_out, shared_out = part_layer.finish_fused(local_routed, local_shared)
    expected_shared = (shared_val.float() * 2.0).to(torch.bfloat16)
    expected_routed = torch.matmul(
        (routed_val.float() * 2.0).to(torch.bfloat16).float(),
        weights.routed_expert_up_proj.float().t(),
    ).to(torch.bfloat16)
    assert float(expected_routed.abs().max().item()) > 0.0
    assert torch.equal(shared_out, expected_shared)
    assert torch.equal(routed_out, expected_routed)

    # Converting the remaining branch later is idempotent on fused_all_reduce and clears scratch.
    part_layer.functional(session=SimpleNamespace(), routed=not routed_func, shared=not shared_func)
    assert ar_func_calls == 1
    assert part_layer.scratch is None


def test_aliases_slice_safe_under_faketensor_and_make_fx_cpu() -> None:
    """_aliases_slice validates storage+offset without calling .data_ptr() under FakeTensorMode and make_fx."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    tokens, dim, d_lat = 4, 128, 64
    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=128)
    shared_off = tokens * d_lat * 2

    with FakeTensorMode():
        fake_scratch = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=2)
        assert fake_scratch.fused_ar_in is not None
        assert m5_moe._aliases_slice(fake_scratch.expert_out, fake_scratch.fused_ar_in, 0) is True
        assert m5_moe._aliases_slice(fake_scratch.shared.output, fake_scratch.fused_ar_in, shared_off) is True
        assert m5_moe._aliases_slice(fake_scratch.expert_out, fake_scratch.fused_ar_in, shared_off) is False
        other = torch.zeros_like(fake_scratch.expert_out)
        assert m5_moe._aliases_slice(other, fake_scratch.fused_ar_in, 0) is False

    base = torch.zeros((tokens * (d_lat + dim),), dtype=torch.bfloat16)
    unrelated = torch.zeros((tokens, d_lat), dtype=torch.bfloat16)
    observed: list[bool] = []

    def _trace(buf: torch.Tensor, other_buf: torch.Tensor) -> torch.Tensor:
        routed_view = buf[: tokens * d_lat].view(tokens, d_lat)
        shared_view = buf[tokens * d_lat :].view(tokens, dim)
        observed.append(m5_moe._aliases_slice(routed_view, buf, 0))
        observed.append(m5_moe._aliases_slice(shared_view, buf, shared_off))
        observed.append(m5_moe._aliases_slice(other_buf, buf, 0))
        return routed_view

    make_fx(_trace)(base, unrelated)
    assert observed == [True, True, False]


@pytest.mark.parametrize("early_tiered", [False, True], ids=["resident", "early_tiered_demand"])
@pytest.mark.parametrize("rows", [1, 4])
def test_mtp_lane_fused_moe_allreduce_count_and_parity_cpu(
    monkeypatch,
    early_tiered: bool,
    rows: int,
) -> None:
    """_MTPLane(fuse_moe_all_reduce=True) reduces routed + shared in one collective with bit-exact parity."""
    dim, d_lat, shared_inter = 128, 64, 128
    gen = torch.Generator(device="cpu").manual_seed(777 + rows + int(early_tiered))
    routed_r0 = torch.randn((rows, d_lat), generator=gen, dtype=torch.bfloat16)
    routed_r1 = torch.randn((rows, d_lat), generator=gen, dtype=torch.bfloat16)
    shared_r0 = torch.randn((rows, dim), generator=gen, dtype=torch.bfloat16)
    shared_r1 = torch.randn((rows, dim), generator=gen, dtype=torch.bfloat16)

    def _run_mtp_lane(*, fuse: bool):
        ar_shapes: list[tuple[int, int]] = []

        def fake_all_reduce(tensor: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
            shape = (int(tensor.shape[0]), int(tensor.shape[1]))
            ar_shapes.append(shape)
            dst = tensor if out is None else out
            if shape[1] == d_lat + dim:
                p0 = torch.cat((routed_r0.reshape(-1), shared_r0.reshape(-1))).view(shape)
                p1 = torch.cat((routed_r1.reshape(-1), shared_r1.reshape(-1))).view(shape)
                assert torch.equal(tensor, p0)
                dst.copy_((p0.float() + p1.float()).to(tensor.dtype))
            elif shape[1] == d_lat:
                assert torch.equal(tensor, routed_r0)
                dst.copy_((routed_r0.float() + routed_r1.float()).to(tensor.dtype))
            elif shape[1] == dim:
                if torch.equal(tensor, shared_r0):
                    dst.copy_((shared_r0.float() + shared_r1.float()).to(tensor.dtype))
                else:
                    dst.copy_(tensor)
            else:
                raise AssertionError(f"unexpected all_reduce shape {shape}")
            return dst

        class _NoOpProj:
            def __init__(self, _src, _w, output, **_kw):
                self.output = output

            def __call__(self, *_a, **_kw):
                return self.output

        class _FakeSharedMLP:
            def __init__(self, _src, _w1, _w2, _proj, _inter, output, **_kw):
                self.output = output

            def __call__(self, _x):
                self.output.copy_(shared_r0)
                return self.output

        class _FakeRoutedExperts:
            _is_tiered_routed_experts = early_tiered
            can_split_demand = early_tiered
            is_tiled_prefill = False

            def __init__(self, _lat, _exp, _ids, _w, output, **_kw):
                self.output = output

            def launch_demand(self, ids, w):
                return ids, w

            def __call__(self, *_a, **_kw):
                self.output.copy_(routed_r0)
                return self.output

            def finish_staged(self, *_a, **_kw):
                self.output.copy_(routed_r0)
                return self.output

        def fake_cache_write_init(self, *, rows, config, mtp_cfg, dsa_cfg, weights, pool, shard, all_reduce, **kw):
            del kw
            self.rows = rows
            self.dim = config.dim
            self.q_size = weights.attention.q_size
            self.mtp_cfg = mtp_cfg
            self.dsa_cfg = dsa_cfg
            self.weights = weights
            self.pool = pool
            self.shard = shard
            self.all_reduce = all_reduce
            self._reduce_accepts_out = True
            self._use_disjoint_reduce = shard.world_size > 1
            self.normed = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.residual = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.qkv = torch.zeros((rows, 256), dtype=torch.bfloat16)
            self.token_ids = torch.zeros((rows,), dtype=torch.int64)
            self.input_hidden = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.embedded = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.fused_in = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.local_residual = torch.zeros((rows, config.dim), dtype=torch.bfloat16)
            self.kw_idx = torch.zeros((rows, 66), dtype=torch.bfloat16) if early_tiered else None
            self.slot_mapping = None
            self.local_state_rows = None
            self.local_positions = None
            self._rms_dim_prog = None
            self._rms_dim_opts = {}
            self.qkv_proj = _NoOpProj(self.normed, None, self.qkv)

        monkeypatch.setattr(m5_mtp._MTPCacheWriteLane, "__init__", fake_cache_write_init)
        monkeypatch.setattr(m5_mtp._MTPCacheWriteLane, "run_cache_write", lambda self: None)
        monkeypatch.setattr(m5_mtp._MTPCacheWriteLane, "_run_prologue_to_residual", lambda self: None)
        monkeypatch.setattr(m5_mtp, "prepare_projection", _NoOpProj)
        monkeypatch.setattr(m5_mtp, "UnquantizedProjection", _NoOpProj)
        monkeypatch.setattr(m5_mtp, "PreparedUngatedMLP", _FakeSharedMLP)
        monkeypatch.setattr(m5_mtp, "PreparedRoutedExperts", _FakeRoutedExperts)
        monkeypatch.setattr(m5_mtp, "PreparedSparseIndexer", lambda *a, **kw: (lambda: None))
        monkeypatch.setattr(m5_mtp.qsa, "compile_sparse_paged_gqa", lambda *a, **kw: {})
        monkeypatch.setattr(m5_mtp.qsa, "launch_sparse_paged_gqa", lambda *a, **kw: None)
        monkeypatch.setattr(m5_mtp, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=lambda *ca, **ckw: None))
        monkeypatch.setattr(m5_mtp, "launch_triton", lambda *a, **kw: None)
        monkeypatch.setattr(m5_mtp, "weight_supports_fused_mxfp8", lambda *a, **kw: False)
        monkeypatch.setattr(m5_mtp, "uses_quantized_dense_activation", lambda *a, **kw: False)

        moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=shared_inter)
        cfg = SimpleNamespace(
            dim=dim,
            head_dim=64,
            n_heads=2,
            norm_eps=1e-5,
            moe=moe_cfg,
            wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
            squared_relu_tanh_clamp_scale=16.0,
            unemb_logits_in_fp32=True,
        )
        mtp_cfg = SimpleNamespace(shortcut_moe=early_tiered, is_moe=True)
        dsa_cfg = SimpleNamespace(n_heads=2, head_dim=64, topk=4, norm_eps=1e-6, weights_scale=1.0)
        ffn_w = _dummy_latent_moe_weights(dim, d_lat, shared_inter=shared_inter)
        if early_tiered:
            ffn_w = LatentMoEWeights(
                shortcut_read_logit=None,
                shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16),
                gate=ffn_w.gate,
                router_biases=ffn_w.router_biases,
                routed_expert_down_proj=ffn_w.routed_expert_down_proj,
                routed_expert_norm=ffn_w.routed_expert_norm,
                routed_expert_up_proj=ffn_w.routed_expert_up_proj,
                experts=ffn_w.experts,
                shared_experts=ffn_w.shared_experts,
            )
        indexer_w = (
            SimpleNamespace(
                wq_b=torch.zeros((128, dim), dtype=torch.bfloat16),
                q_input_norm_weight=torch.ones((dim,), dtype=torch.bfloat16),
                q_input_norm_bias=torch.zeros((dim,), dtype=torch.bfloat16),
            )
            if early_tiered
            else None
        )
        weights = SimpleNamespace(
            attention=SimpleNamespace(
                local_q_heads=2,
                q_size=128,
                wo=torch.zeros((dim, 128), dtype=torch.bfloat16),
                indexer=indexer_w,
            ),
            ffn=ffn_w,
            ffn_norm=torch.ones((dim,), dtype=torch.bfloat16),
            global_kv_tap=None,
            norm=torch.ones((dim,), dtype=torch.bfloat16),
            attention_norm=torch.ones((dim,), dtype=torch.bfloat16),
        )
        if early_tiered:
            pool = object.__new__(m5_mtp.MTPPool)
            object.__setattr__(pool, "key_cache", torch.zeros((2, 64, 1, 64), dtype=torch.bfloat16))
            object.__setattr__(pool, "value_cache", torch.zeros((2, 64, 1, 64), dtype=torch.bfloat16))
            object.__setattr__(pool, "index_k_cache", torch.zeros((2, 64 * 132), dtype=torch.uint8))
        else:
            pool = object.__new__(m5_mtp.LocalMTPPool)
            object.__setattr__(pool, "local_k", torch.zeros((2, 16, 64), dtype=torch.bfloat16))
            object.__setattr__(pool, "local_v", torch.zeros((2, 16, 64), dtype=torch.bfloat16))
            object.__setattr__(pool, "window_size", 16)

        lane = m5_mtp._MTPLane(
            rows=rows,
            mode="decode",
            max_pages=2,
            config=cfg,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            weights=weights,
            prepared_experts=SimpleNamespace(_is_offloaded_layer_scales=early_tiered),
            tok_embeddings=torch.zeros((16, dim), dtype=torch.bfloat16),
            lm_head=None,
            pool=pool,
            shard=TensorParallelShard(0, 2),
            session=SimpleNamespace(),
            workspace=ScratchArena("cpu"),
            all_reduce=fake_all_reduce,
            activation_mode="auto",
            name="mtp.decode",
            fuse_moe_all_reduce=fuse,
        )
        lane.run_full(compute_logits=False)
        return lane.routed_latent.clone(), lane.reduced_shared_out.clone(), ar_shapes

    sep_lat, sep_sh, sep_shapes = _run_mtp_lane(fuse=False)
    fused_lat, fused_sh, fused_shapes = _run_mtp_lane(fuse=True)

    # Attention wo still performs one (rows, dim) all-reduce; MoE drops from 2 -> 1.
    assert len(sep_shapes) == 3
    assert len(fused_shapes) == 2
    assert fused_shapes == [(rows, dim), (rows, d_lat + dim)]
    assert torch.equal(fused_lat, sep_lat)
    assert torch.equal(fused_sh, sep_sh)


def test_mtp_collectives_fused_moe_dispatch_and_runtime_sizing_cpu(monkeypatch) -> None:
    """_MTPCollectives registers and dispatches fused (rows, d_lat + dim) all-reduces directly into caller dst."""
    recorded: list[tuple[str, tuple[int, ...], object]] = []

    class _FakeAR:
        def __init__(self, src, _dst, *, runtime, name, **_kw) -> None:
            self.name = name
            self.runtime = runtime
            recorded.append((name, tuple(src.shape), runtime))

        def functional(self, **_kw):
            return self

        def __call__(self, src: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
            out = torch.empty_like(src) if dst is None else dst
            out.copy_(src * 2.0)
            return out

    monkeypatch.setattr(m5_bootstrap, "PreparedAllReduce", _FakeAR)
    monkeypatch.setattr(
        m5_bootstrap,
        "PreparedAllGather",
        lambda *_a, **_kw: SimpleNamespace(functional=lambda **_f: None),
    )

    oneshot_rt = SimpleNamespace(kind="oneshot", world_size=2)
    comm = m5_bootstrap._MTPCollectives(
        dim_row_counts=(1, 4),
        latent_row_counts=(),
        fused_moe_row_counts=(1, 4),
        vocab_row_counts=(1, 4),
        dim=5632,
        latent_dim=1536,
        vocab_size=256,
        local_vocab=128,
        logits_dtype=torch.float32,
        device=torch.device("cpu"),
        runtime=oneshot_rt,
        prefill_runtime=None,
        vocabulary_runtime=SimpleNamespace(world_size=2),
        coordinator=None,
        session=SimpleNamespace(),
        name="mistral5.mtp",
        include_vocab_gather=False,
    )
    by_name = {name: shape for name, shape, _ in recorded}
    assert by_name["mistral5.mtp.ar_moe_1"] == (1, 7168)
    assert by_name["mistral5.mtp.ar_moe_4"] == (4, 7168)
    assert "mistral5.mtp.ar_latent_1" not in by_name

    src = torch.ones((4, 7168), dtype=torch.bfloat16)
    dst = torch.zeros((4, 7168), dtype=torch.bfloat16)
    res = comm.all_reduce(src, out=dst)
    assert res is dst
    assert torch.equal(dst, torch.full_like(dst, 2.0))
    with pytest.raises(KeyError):
        comm.all_reduce(torch.zeros((4, 1536), dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("mode", "stream_overlap", "expected_fused"),
    [
        ("decode", True, True),
        ("decode", False, True),
        ("verify", True, True),
        ("prefill", True, False),
        ("prefill", False, True),
    ],
)
def test_decoder_forward_embeddings_fused_moe_order_and_overlap_cpu(
    monkeypatch,
    mode: str,
    stream_overlap: bool,
    expected_fused: bool,
) -> None:
    """Verify PreparedMistral5Decoder fuses decode/verify/serial MoE AR and preserves overlapped prefill order."""
    dim, d_lat = 128, 64
    tokens = 4
    events: list[str] = []

    class _FakeSideTask:
        def __init__(self, fn, _name, _device):
            self.fn = fn
            self._ran = False

        def launch(self, _streams, inputs, outputs):
            events.append("side.launch")
            self.fn(inputs, outputs)
            self._ran = True

        def join(self, _anchor, _inputs, _outputs):
            assert self._ran
            events.append("side.join")

        def close(self):
            pass

    class _FakeWideRead:
        def __init__(self, _streams, *_a, read_logit_2=None, **_kw):
            self.has_second = read_logit_2 is not None

        def __call__(self, streams, update=None, *, extra_update=None, out_streams=None, out_1=None, out_2=None, **_kw):
            del out_streams, _kw
            if update is not None:
                events.append("wide.write_extra" if extra_update is not None else "wide.write")
            else:
                events.append("wide.entry")
            return (
                streams,
                (out_1 if out_1 is not None else torch.zeros((tokens, dim), dtype=torch.bfloat16), None),
                (out_2, None) if out_2 is not None else None,
            )

    class _FakeGDP:
        all_reduce = None
        recurrent_plan = SimpleNamespace()

        def __init__(self, *_a, **_kw):
            pass

        def __call__(self, _x, **_kw):
            events.append("mixer")
            return torch.zeros((tokens, dim), dtype=torch.bfloat16)

    class _FakeMoE:
        def __init__(self, *_a, fuse_all_reduce: bool = False, **_kw):
            self.has_fused_collective = fuse_all_reduce
            self.has_routed_collective = True
            self.shared_all_reduce = None if fuse_all_reduce else SimpleNamespace(single=False, plan="sh_plan", runtime=None)
            self.experts = SimpleNamespace(plan="exp_plan")

        def run_routed_local(self, _src, *, output=None):
            events.append("moe.routed_local")
            return torch.zeros((tokens, d_lat), dtype=torch.bfloat16) if output is None else output

        def run_routed(self, _src, *, output=None):
            events.append("moe.routed_full")
            return torch.zeros((tokens, dim), dtype=torch.bfloat16) if output is None else output

        def finish_routed(self, _local, *, output=None):
            events.append("moe.finish_routed")
            return torch.zeros((tokens, dim), dtype=torch.bfloat16) if output is None else output

        def run_shared(self, _src, **_kw):
            events.append("moe.run_shared_with_ar")
            return torch.zeros((tokens, dim), dtype=torch.bfloat16)

        def run_shared_local(self, _src, **_kw):
            events.append("moe.shared_local")
            return torch.zeros((tokens, dim), dtype=torch.bfloat16)

        def finish_fused(self, _local_routed, _local_shared):
            events.append("moe.finish_fused_ar")
            return (
                torch.zeros((tokens, dim), dtype=torch.bfloat16),
                torch.zeros((tokens, dim), dtype=torch.bfloat16),
            )

    parallel_regs: list[tuple[object, object]] = []

    class _TrackingArena(ScratchArena):
        def register_parallel(self, a, b, *, reserve_sms=0):
            del reserve_sms
            parallel_regs.append((a, b))

    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: (lambda: torch.zeros((tokens, dim), dtype=torch.bfloat16)))
    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", _FakeWideRead)
    monkeypatch.setattr(m5_decoder, "PreparedGDP", _FakeGDP)
    monkeypatch.setattr(m5_decoder, "PreparedLatentMoE", _FakeMoE)
    monkeypatch.setattr(m5_decoder, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace(single=True))
    monkeypatch.setattr(m5_decoder, "_collective_reserve_sms", lambda _rt: 2)
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=lambda *ca, **ckw: None))
    monkeypatch.setattr(m5_decoder, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(m5_decoder.side_streams, "register", lambda fn, name, dev: _FakeSideTask(fn, name, dev))

    moe_cfg = _moe_cfg(dim=dim, d_lat=d_lat, shared_inter=128)
    gdp_cfg = SimpleNamespace(
        n_qk_heads=2, n_v_heads=2, qk_head_dim=32, v_head_dim=32,
        conv_kernel_size=4, num_householder=1,
        q_dim=64, k_dim=64, v_dim=64, output_dim=64, conv_dim=192, decay_dim=2, beta_dim=2,
    )
    dsa_cfg = SimpleNamespace(topk=4, n_heads=2, head_dim=32, fp8_kv_cache=True)
    cfg = SimpleNamespace(
        dim=dim, head_dim=64, hidden_dim=128, n_heads=2, n_kv_heads=1,
        norm_eps=1e-5, vocab_size=256, unemb_logits_in_fp32=True,
        squared_relu_tanh_clamp_scale=16.0,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=gdp_cfg, dsa=dsa_cfg, moe=moe_cfg,
    )
    spec = SimpleNamespace(
        block_idx=0, is_gdp=True, is_sparse_mqa=False,
        has_ffn=True, is_dense_ffn=False, is_moe=True, has_shortcut_moe=True,
    )
    block_w = SimpleNamespace(
        spec=spec,
        mixer=SimpleNamespace(wqkv_gate=torch.zeros((1, 1), dtype=torch.bfloat16), wo=torch.zeros((1, 1), dtype=torch.bfloat16)),
        attention_connection=SimpleNamespace(
            read_logit=torch.zeros(3), write_logit=torch.zeros(3), retention_logit=torch.zeros(3)
        ),
        attention_norm=torch.ones(dim, dtype=torch.bfloat16),
        ffn_connection=SimpleNamespace(
            read_logit=torch.zeros(3), write_logit=torch.zeros(3), retention_logit=torch.zeros(3)
        ),
        ffn_norm=torch.ones(dim, dtype=torch.bfloat16),
        ffn=_dummy_latent_moe_weights(dim, d_lat, shared_inter=128),
    )
    block_w.ffn = LatentMoEWeights(
        shortcut_read_logit=torch.zeros(3),
        shortcut_norm=torch.ones(dim, dtype=torch.bfloat16),
        gate=block_w.ffn.gate,
        router_biases=block_w.ffn.router_biases,
        routed_expert_down_proj=block_w.ffn.routed_expert_down_proj,
        routed_expert_norm=block_w.ffn.routed_expert_norm,
        routed_expert_up_proj=block_w.ffn.routed_expert_up_proj,
        experts=block_w.ffn.experts,
        shared_experts=block_w.ffn.shared_experts,
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        embedding=torch.zeros((16, dim), dtype=torch.bfloat16),
        readout_logit=torch.zeros(3),
        norm=torch.ones(dim, dtype=torch.bfloat16),
        lm_head=torch.zeros((128, dim), dtype=torch.bfloat16),
        blocks=(block_w,),
        steering=None,
    )
    pool = SimpleNamespace(
        include_donor_indices=False,
        gdp=lambda _i: SimpleNamespace(),
        gdp_recurrent_address_tables=lambda **_kw: (torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)),
    )
    meta = m5_decoder.Mistral5Metadata.allocate(tokens, 1, 2, "cpu")
    ws_main = _TrackingArena("cpu")
    ws_moe = _TrackingArena("cpu") if stream_overlap else ws_main

    dec = m5_decoder.PreparedMistral5Decoder(
        weights,
        pool,
        meta,
        mode=mode,
        session=SimpleNamespace(),
        workspace=ws_main,
        moe_workspace=ws_moe,
        stream_overlap=stream_overlap,
        compute_logits=False,
        runtime=SimpleNamespace(world_size=2),
    )
    dec.forward_embeddings(torch.zeros((tokens, dim), dtype=torch.bfloat16))
    dec.close()

    assert dec.blocks[0].moe.has_fused_collective is expected_fused
    if expected_fused:
        assert "moe.finish_fused_ar" in events
        assert "moe.run_shared_with_ar" not in events
        assert "moe.finish_routed" not in events
        assert ("sh_plan", "exp_plan") not in parallel_regs
        if stream_overlap:
            assert events.index("moe.shared_local") < events.index("side.join") < events.index("moe.finish_fused_ar")
        else:
            assert events.index("moe.routed_local") < events.index("moe.shared_local") < events.index("moe.finish_fused_ar")
    else:
        assert "moe.run_shared_with_ar" in events
        assert "moe.finish_routed" in events
        assert "moe.finish_fused_ar" not in events
        assert ("sh_plan", "exp_plan") in parallel_regs
        assert events.index("moe.run_shared_with_ar") < events.index("side.join") < events.index("moe.finish_routed")


def test_mtp_speculative_context_capacity_guard_cpu() -> None:
    """_should_fuse_mtp_moe_all_reduce guards decode_caps against runtime and prefill_runtime bounds."""
    dim, d_lat = 5632, 1536
    decode_caps = (1, 2, 4, 8, 16, 32)
    fit_rt = SimpleNamespace(for_stream=lambda: SimpleNamespace(max_size=32 * (d_lat + dim) * 2))
    tight_rt = SimpleNamespace(for_stream=lambda: SimpleNamespace(max_size=32 * dim * 2))

    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2, latent_dim=d_lat, hidden=dim, decode_caps=decode_caps, runtime=fit_rt
        )
        is True
    )
    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2, latent_dim=d_lat, hidden=dim, decode_caps=decode_caps, runtime=tight_rt
        )
        is False
    )
    # Empty decode_caps or missing runtime fails closed to unfused.
    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2, latent_dim=d_lat, hidden=dim, decode_caps=(), runtime=fit_rt
        )
        is False
    )
    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2, latent_dim=d_lat, hidden=dim, decode_caps=decode_caps, runtime=None
        )
        is False
    )
    # When a decode cap crosses DMA_PREFILL_TOKENS, prefill_runtime's bound governs that capacity.
    large_caps = (1, m5_bootstrap.DMA_PREFILL_TOKENS)
    tight_prefill = SimpleNamespace(max_bytes=m5_bootstrap.DMA_PREFILL_TOKENS * dim * 2)
    fit_prefill = SimpleNamespace(max_bytes=m5_bootstrap.DMA_PREFILL_TOKENS * (d_lat + dim) * 2)
    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2,
            latent_dim=d_lat,
            hidden=dim,
            decode_caps=large_caps,
            runtime=fit_rt,
            prefill_runtime=tight_prefill,
        )
        is False
    )
    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2,
            latent_dim=d_lat,
            hidden=dim,
            decode_caps=large_caps,
            runtime=fit_rt,
            prefill_runtime=fit_prefill,
        )
        is True
    )


def test_should_fuse_mtp_moe_all_reduce_k_sharded_up_guard_cpu(monkeypatch) -> None:
    """_should_fuse_mtp_moe_all_reduce short-circuits to False when MTP routed_expert_up_proj is K-sharded."""
    latent_dim, hidden = 768, 2048
    fit_rt = SimpleNamespace(for_stream=lambda: SimpleNamespace(max_size=32 * (latent_dim + hidden) * 2))
    real_can_fuse = m5_bootstrap.can_fuse_moe_all_reduce
    calls: list[int] = []

    def _spy_can_fuse(*, world_size: int, tokens: int, latent_dim: int, hidden: int, runtime) -> bool:
        calls.append(tokens)
        return real_can_fuse(
            world_size=world_size,
            tokens=tokens,
            latent_dim=latent_dim,
            hidden=hidden,
            runtime=runtime,
        )

    monkeypatch.setattr(m5_bootstrap, "can_fuse_moe_all_reduce", _spy_can_fuse)

    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2,
            latent_dim=latent_dim,
            hidden=hidden,
            decode_caps=(1, 2, 4, 8, 16, 32),
            runtime=fit_rt,
            k_sharded_up=True,
        )
        is False
    )
    assert calls == []

    assert (
        m5_bootstrap._should_fuse_mtp_moe_all_reduce(
            world_size=2,
            latent_dim=latent_dim,
            hidden=hidden,
            decode_caps=(1, 2, 4),
            runtime=fit_rt,
            k_sharded_up=False,
        )
        is True
    )
    assert calls == [1, 2, 4]


@pytest.mark.parametrize(
    ("weight_kind", "expected_fused"),
    [
        ("tensor_k_sharded", False),
        ("tensor_replicated", True),
        ("mxfp8_k_sharded", False),
        ("mxfp8_replicated", True),
        ("non_moe_mtp_namespace", True),
        ("dense_ffn_namespace", True),
        ("mxfp8_stub_without_weight", True),
    ],
)
def test_speculative_context_mtp_collectives_k_sharded_up_wiring_cpu(
    monkeypatch,
    weight_kind: str,
    expected_fused: bool,
) -> None:
    """_SpeculativeContext wires separate latent or fused MoE MTP collectives from routed_expert_up_proj width."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from ignition.components.sampling import DeviceRequestState
    from tests.mistral5.test_bootstrap import _tiny_mistral5_config
    from tests.mistral5.test_moe_mtp_projection_workspace import _fake_mxfp8_weight

    base_cfg = _tiny_mistral5_config()
    assert base_cfg.moe is not None
    # Keep dim distinct from expert_latent_dim so _MTPCollectives dispatches dim vs. latent widths
    # separately, with 256-column latent and expert hidden widths satisfying TP2 MXFP8/shard alignments.
    dim = 512
    latent_dim = 256
    cfg = replace(
        base_cfg,
        dim=dim,
        moe=replace(base_cfg.moe, expert_latent_dim=latent_dim, expert_hidden_dim=256),
    )
    shard = TensorParallelShard(0, 2)
    device = torch.device("cpu")
    decode_caps = (1, 4)

    if weight_kind == "tensor_k_sharded":
        mtp_obj = SimpleNamespace(
            draft_head=None,
            global_kv_tap=None,
            ffn=SimpleNamespace(
                routed_expert_up_proj=torch.zeros((dim, latent_dim // 2), dtype=torch.bfloat16)
            ),
        )
    elif weight_kind == "tensor_replicated":
        mtp_obj = SimpleNamespace(
            draft_head=None,
            global_kv_tap=None,
            ffn=SimpleNamespace(
                routed_expert_up_proj=torch.zeros((dim, latent_dim), dtype=torch.bfloat16)
            ),
        )
    elif weight_kind == "mxfp8_k_sharded":
        mtp_obj = SimpleNamespace(
            draft_head=None,
            global_kv_tap=None,
            ffn=SimpleNamespace(routed_expert_up_proj=_fake_mxfp8_weight(dim, latent_dim // 2)),
        )
    elif weight_kind == "mxfp8_replicated":
        mtp_obj = SimpleNamespace(
            draft_head=None,
            global_kv_tap=None,
            ffn=SimpleNamespace(routed_expert_up_proj=_fake_mxfp8_weight(dim, latent_dim)),
        )
    elif weight_kind == "non_moe_mtp_namespace":
        mtp_obj = SimpleNamespace(draft_head=None, global_kv_tap=None)
    elif weight_kind == "dense_ffn_namespace":
        mtp_obj = SimpleNamespace(draft_head=None, global_kv_tap=None, ffn=SimpleNamespace())
    elif weight_kind == "mxfp8_stub_without_weight":
        mtp_obj = SimpleNamespace(
            draft_head=None,
            global_kv_tap=None,
            ffn=SimpleNamespace(
                routed_expert_up_proj=MXFP8LinearWeight(
                    weight=None,
                    in_features=latent_dim // 2,
                    padded_in_features=latent_dim // 2,
                    out_features=dim,
                )
            ),
        )
    else:
        raise AssertionError(f"unexpected weight_kind: {weight_kind}")

    recorded_ar: dict[str, tuple[int, ...]] = {}
    mtp_init_kwargs: dict[str, Any] = {}

    class _FakeAR:
        def __init__(self, src, _dst, *, runtime, name, **_kw) -> None:
            self.name = name
            self.runtime = runtime
            self.single = False
            recorded_ar[name] = tuple(src.shape)

        def functional(self, **_kw):
            return self

        def __call__(self, src: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
            out = torch.empty_like(src) if dst is None else dst
            out.copy_(src * 2.0)
            return out

    def _capture_mtp(*_args, **kwargs):
        mtp_init_kwargs.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(m5_bootstrap, "PreparedAllReduce", _FakeAR)
    monkeypatch.setattr(
        m5_bootstrap,
        "PreparedAllGather",
        lambda *_a, **_kw: SimpleNamespace(functional=lambda **_f: None),
    )
    monkeypatch.setattr(m5_bootstrap, "PreparedMistral5MTP", _capture_mtp)
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_support_fused_w2_mxfp8", lambda *_a, **_kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_gdp_gated_scratch_flags", lambda *_a, **_kw: (False, False))
    monkeypatch.setattr(m5_bootstrap, "decoder_indexer_q_scratch_flags", lambda *_a, **_kw: (False, False))
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_have_tiered_moe", lambda *_a, **_kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_weights_have_mxfp8_inputs", lambda *_a, **_kw: False)
    monkeypatch.setattr(m5_bootstrap, "decoder_needs_tiered_prefill_acc", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        m5_bootstrap.DecoderScratch,
        "allocate",
        classmethod(lambda cls, *_a, **_kw: SimpleNamespace()),
    )

    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=4,
        device=device,
        shard=shard,
        speculative_tokens=3,
        include_mtp=True,
    )
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=4)
    inputs = m5_bootstrap.BatchInputs.allocate(16, 4, device, capacity=4)
    weights = SimpleNamespace(
        config=cfg,
        shard=shard,
        blocks=tuple(SimpleNamespace(spec=spec, mixer=None) for spec in cfg.blocks),
        mtp=mtp_obj,
        embedding=None,
        lm_head=None,
    )
    fit_rt = SimpleNamespace(
        world_size=2,
        for_stream=lambda: SimpleNamespace(max_size=max(decode_caps) * (latent_dim + dim) * 2),
    )

    ctx = m5_bootstrap._SpeculativeContext(
        weights,
        pool,
        requests,
        inputs,
        workspaces=SimpleNamespace(main=None, moe=None),
        completion=None,
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
        sequence=torch.zeros((1,), dtype=torch.int64, device=device),
        session=SimpleNamespace(),
        runtime=fit_rt,
        prefill_runtime=None,
        vocabulary_runtime=SimpleNamespace(world_size=2),
        coordinator=None,
        max_prefill_tokens=16,
        decode_batch_capacities=decode_caps,
        absorb_capacities=(4, 16),
        max_verify_tokens=16,
        min_verify_tokens=1,
        max_draft_tokens=3,
        stream_overlap=False,
    )

    assert ctx.mtp_collectives is not None
    assert mtp_init_kwargs["fuse_moe_all_reduce"] is expected_fused
    assert mtp_init_kwargs["all_reduce"] == ctx.mtp_collectives.all_reduce

    if expected_fused:
        for rows in decode_caps:
            assert recorded_ar[f"mistral5.mtp.ar_moe_{rows}"] == (rows, latent_dim + dim)
            assert f"mistral5.mtp.ar_latent_{rows}" not in recorded_ar
        dst = torch.zeros((4, latent_dim + dim), dtype=torch.bfloat16)
        res = ctx.mtp_collectives.all_reduce(torch.ones((4, latent_dim + dim), dtype=torch.bfloat16), out=dst)
        assert res is dst
        assert torch.equal(dst, torch.full_like(dst, 2.0))
        with pytest.raises(KeyError):
            ctx.mtp_collectives.all_reduce(torch.zeros((4, latent_dim), dtype=torch.bfloat16))
    else:
        for rows in decode_caps:
            assert recorded_ar[f"mistral5.mtp.ar_latent_{rows}"] == (rows, latent_dim)
            assert f"mistral5.mtp.ar_moe_{rows}" not in recorded_ar
        dst = torch.zeros((4, latent_dim), dtype=torch.bfloat16)
        res = ctx.mtp_collectives.all_reduce(torch.ones((4, latent_dim), dtype=torch.bfloat16), out=dst)
        assert res is dst
        assert torch.equal(dst, torch.full_like(dst, 2.0))
        with pytest.raises(KeyError):
            ctx.mtp_collectives.all_reduce(torch.zeros((4, latent_dim + dim), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# Layer-2 real-kernel 2-GPU TP2 CUDA parity & poisoned CUDA-graph replay tests
# ---------------------------------------------------------------------------


def _synthetic_tp2_params_dict() -> dict[str, Any]:
    """Compact 1-block GDP + Shortcut Latent MoE + MTP Mistral 5 config with exact Nano dim/d_lat."""
    return {
        "dim": 3072,
        "n_layers": 2,
        "head_dim": 256,
        "hidden_dim": 1024,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": "ME",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 8,
            "n_v_heads": 8,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": "off,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0,
            "expert_hidden_dim": 512,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.1,
                "retention": {"init": 2.0, "max_forget": 0.1},
            }
        },
        "mtp": {
            "n_layers": 1,
            "depth": 2,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
    }


def _build_mxfp4_experts_for_rank(
    num_experts: int,
    latent: int,
    local_inter: int,
    device: torch.device,
    *,
    seed: int,
):
    from b12x.moe import fused_moe as b12x_moe
    from hyperflare_recipes.components.weights import prepare_experts_weights

    gen = torch.Generator(device=device).manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, local_inter, latent // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, latent, local_inter // 2), dtype=torch.uint8, device=device, generator=gen)
    s1 = torch.full((num_experts, local_inter, latent // 32), 123, dtype=torch.uint8, device=device)
    s2 = torch.full((num_experts, latent, local_inter // 32), 123, dtype=torch.uint8, device=device)
    plan = b12x_moe.plan_weights(
        source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=b12x_moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=16.0,
        ),
        geometry=b12x_moe.MoEGeometry(num_experts=num_experts, hidden_size=latent, intermediate_size=local_inter),
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    packed = b12x_moe.PackedWeights(
        w13=w1,
        w2=w2,
        w13_block_scales=s1,
        w2_block_scales=s2,
        w13_global_scales=ones,
        w2_global_scales=ones,
    )
    return prepare_experts_weights(plan=plan, weights=packed)


def _cosine_and_max_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    max_diff = float((af - bf).abs().max().item()) if af.numel() > 0 else 0.0
    return cos, max_diff


@torch.no_grad()
def _tp2_fused_moe_decoder_mtp_rank(rank: int, rendezvous: str) -> None:
    """Real-kernel TP2 CUDA parity and 3x poisoned CUDA-graph replay across MoE, Decoder, and MTP."""
    from hyperflare_recipes.components.collectives import (
        create_all_gather_runtime,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.recipes.mistral5.bootstrap import _MTPCollectives
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderWorkspaces,
        Mistral5Metadata,
        PreparedMistral5Decoder,
    )
    from hyperflare_recipes.recipes.mistral5.gdp import GDPMultiLayerRecords
    from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch, PreparedLatentMoE
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from hyperflare_recipes.recipes.mistral5.weights import (
        BlockWeights,
        DSAIndexerWeights,
        GDPWeights,
        Mistral5Weights,
        MTPWeights,
        SparseMQAWeights,
        WideResidualWeights,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    try:
        cfg = Mistral5Config.from_dict(_synthetic_tp2_params_dict())
        shard = TensorParallelShard(rank, 2)
        moe = cfg.moe
        dim = cfg.dim
        d_lat = moe.expert_latent_dim
        local_inter = moe.expert_hidden_dim // 2

        coordinator = CollectivePreparation(dist.group.WORLD)
        storage = CoreStorage(rank=rank, world=2, device=rank)
        ar_rt = None
        ag_rt = None
        decoders_to_close: list[PreparedMistral5Decoder] = []
        mtp_to_close: list[PreparedMistral5MTP] = []

        # Deterministic replicated and rank-sharded synthetic weights.
        rep_gen = torch.Generator(device=device).manual_seed(4200)
        rank_gen = torch.Generator(device=device).manual_seed(4300 + rank)
        s = 0.02

        gate_w = torch.randn((moe.num_experts, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * 0.05
        router_bias = torch.randn((moe.num_experts,), dtype=torch.float32, device=device, generator=rep_gen) * 0.2
        down_w = torch.randn((d_lat, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
        lat_norm = torch.ones((d_lat,), dtype=torch.bfloat16, device=device)
        up_w = torch.randn((dim, d_lat), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
        shared_w1 = torch.randn((local_inter, dim), dtype=torch.bfloat16, device=device, generator=rank_gen) * s
        shared_w2 = torch.randn((dim, local_inter), dtype=torch.bfloat16, device=device, generator=rank_gen) * s
        experts = _build_mxfp4_experts_for_rank(
            moe.num_experts, d_lat, local_inter, device, seed=4400 + rank
        )
        moe_weights = LatentMoEWeights(
            shortcut_read_logit=torch.randn((3,), dtype=torch.float32, device=device, generator=rep_gen) * 0.2,
            shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            gate=gate_w,
            router_biases=router_bias,
            routed_expert_down_proj=down_w,
            routed_expert_norm=lat_norm,
            routed_expert_up_proj=up_w,
            experts=experts,
            shared_experts=UngatedMLPWeights(w1=shared_w1, w2=shared_w2),
        )

        with storage:
            try:
                ar_rt = create_all_reduce_runtime(
                    dist.group.WORLD,
                    device,
                    max_tokens=16,
                    hidden_size=dim,
                    ipc=storage.peer_storage,
                )
                ag_rt = create_all_gather_runtime(
                    dist.group.WORLD,
                    device,
                    max_rows=4,
                    columns=2 * cfg.vocab_size,
                    ipc=storage.peer_storage,
                )
                poisons = (float("nan"), -999.0, 777.5)

                # -----------------------------------------------------------------
                # 1. Real-kernel PreparedLatentMoE (M=1, 4): fused vs unfused + 3x
                #    poisoned CUDA-graph replay.
                # -----------------------------------------------------------------
                for tokens in (1, 4):
                    x_sc = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
                    x_ffn = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
                    all_valid = torch.tensor([tokens], dtype=torch.int32, device=device)
                    scratch_sep = LatentMoEScratch.allocate(tokens, dim, moe, device, world_size=2)
                    scratch_fus = LatentMoEScratch.allocate(tokens, dim, moe, device, world_size=2)
                    assert scratch_fus.fused_ar_in is not None and scratch_fus.fused_ar_out is not None
                    assert scratch_fus.fused_ar_in.data_ptr() % 256 == 0
                    assert scratch_fus.shared.output.data_ptr() % 256 == 0
                    assert scratch_fus.fused_ar_out.data_ptr() % 256 == 0
                    assert scratch_fus.reduced_shared_output.data_ptr() % 256 == 0

                    ws_sep = ScratchArena(device)
                    ws_fus = ScratchArena(device)
                    with RecordedPreparationSession(
                        device=device,
                        checkpoint=f"mistral5-tp2-moe-m{tokens}",
                        workload_schema="mistral5-tp2-fused-moe-v1",
                        numerical_policy="default",
                        coordinator=coordinator,
                        benchmark_storage=storage,
                        compile_workers=2,
                    ) as session:
                        moe_sep = PreparedLatentMoE(
                            moe_weights,
                            moe,
                            x_sc,
                            x_ffn,
                            scratch_sep,
                            session=session,
                            name=f"tp2.m{tokens}.sep",
                            routed_workspace=ws_sep,
                            shared_workspace=ws_sep,
                            clamp_scale=16.0,
                            norm_eps=cfg.norm_eps,
                            num_valid_tokens=all_valid,
                            runtime=ar_rt,
                            coordinator=coordinator,
                            fuse_all_reduce=False,
                        )
                        moe_fus = PreparedLatentMoE(
                            moe_weights,
                            moe,
                            x_sc,
                            x_ffn,
                            scratch_fus,
                            session=session,
                            name=f"tp2.m{tokens}.fus",
                            routed_workspace=ws_fus,
                            shared_workspace=ws_fus,
                            clamp_scale=16.0,
                            norm_eps=cfg.norm_eps,
                            num_valid_tokens=all_valid,
                            runtime=ar_rt,
                            coordinator=coordinator,
                            fuse_all_reduce=True,
                        )
                        assert moe_sep.has_fused_collective is False
                        assert moe_fus.has_fused_collective is True
                        session.tune(show_progress=False)
                        ws_sep.finalize()
                        ws_sep.freeze()
                        ws_fus.finalize()
                        ws_fus.freeze()

                        # (a) Bit-exact collective + norm + up-proj parity on identical real-kernel local outputs.
                        in_gen = torch.Generator(device=device).manual_seed(5000 + tokens)
                        x_sc.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=in_gen) * 0.4)
                        x_ffn.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=in_gen) * 0.4)
                        dist.barrier()
                        local_r = moe_fus.run_routed_local(x_sc)
                        local_s = moe_fus.run_shared_local(x_ffn)
                        scratch_sep.expert_out.copy_(local_r)
                        scratch_sep.shared.output.copy_(local_s)
                        torch.cuda.synchronize(device)
                        dist.barrier()
                        fin_fus_r, fin_fus_s = moe_fus.finish_fused(local_r, local_s)
                        fin_fus_r, fin_fus_s = fin_fus_r.clone(), fin_fus_s.clone()
                        fin_sep_r = moe_sep.finish_routed(scratch_sep.expert_out).clone()
                        assert moe_sep.shared_all_reduce is not None
                        fin_sep_s = moe_sep.shared_all_reduce(scratch_sep.shared.output).clone()
                        torch.cuda.synchronize(device)
                        assert torch.equal(scratch_fus.reduced_expert_out, scratch_sep.reduced_expert_out), (
                            f"PreparedLatentMoE M={tokens} reduced_expert_out not bit-exact"
                        )
                        assert torch.equal(scratch_fus.reduced_shared_output, scratch_sep.reduced_shared_output), (
                            f"PreparedLatentMoE M={tokens} reduced_shared_output not bit-exact"
                        )
                        assert torch.equal(fin_fus_r, fin_sep_r), (
                            f"PreparedLatentMoE M={tokens} finish_fused routed output not bit-exact"
                        )
                        assert torch.equal(fin_fus_s, fin_sep_s), (
                            f"PreparedLatentMoE M={tokens} finish_fused shared output not bit-exact"
                        )

                        # (b) Measure same-path separate-baseline repeatability (w4a8_phase1 uses deterministic_output=False).
                        dist.barrier()
                        r_sep_a, s_sep_a = moe_sep(x_sc, x_ffn)
                        r_sep_a, s_sep_a = r_sep_a.clone(), s_sep_a.clone()
                        r_sep_b, s_sep_b = moe_sep(x_sc, x_ffn)
                        r_sep_b, s_sep_b = r_sep_b.clone(), s_sep_b.clone()
                        torch.cuda.synchronize(device)
                        assert torch.equal(s_sep_a, s_sep_b), f"PreparedLatentMoE M={tokens} shared baseline non-deterministic"
                        rep_cos, rep_diff = _cosine_and_max_diff(r_sep_a, r_sep_b)

                        # (c) End-to-end eager parity: bit-exact shared_out, operator-repeatability routed_out.
                        dist.barrier()
                        r_fus, s_fus = moe_fus(x_sc, x_ffn)
                        r_fus, s_fus = r_fus.clone(), s_fus.clone()
                        torch.cuda.synchronize(device)
                        assert torch.equal(s_fus, s_sep_a), f"PreparedLatentMoE M={tokens} eager shared mismatch"
                        eag_cos, eag_diff = _cosine_and_max_diff(r_fus, r_sep_a)
                        torch.testing.assert_close(r_fus, r_sep_a, atol=2e-2, rtol=2e-2)
                        assert eag_cos > 0.9995, (
                            f"PreparedLatentMoE M={tokens} eager routed cosine={eag_cos:.6f} max_diff={eag_diff:.6e}"
                        )
                        if rank == 0:
                            print(
                                f"[TP2-MOE M={tokens}] finish_fused=BIT_EXACT shared=BIT_EXACT "
                                f"sep_repeat(max_diff={rep_diff:.6e}, cos={rep_cos:.6f}) "
                                f"eager_fused(max_diff={eag_diff:.6e}, cos={eag_cos:.6f})"
                            )

                        # Capture fused MoE into CUDA graph and replay 3x with poisoned scratch + fresh inputs.
                        cap_stream = torch.cuda.Stream(device=device)
                        cap_stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(cap_stream):
                            moe_fus(x_sc, x_ffn)
                        cap_stream.synchronize()
                        dist.barrier()

                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=cap_stream):
                            g_routed, g_shared = moe_fus(x_sc, x_ffn)
                        cap_stream.synchronize()
                        dist.barrier()

                        for idx, poison in enumerate(poisons):
                            step_gen = torch.Generator(device=device).manual_seed(5100 + tokens * 10 + idx)
                            x_sc.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=step_gen) * 0.4)
                            x_ffn.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=step_gen) * 0.4)
                            scratch_fus.fused_ar_in.fill_(poison)
                            scratch_fus.fused_ar_out.fill_(poison)
                            scratch_fus.routed_output.fill_(poison)
                            torch.cuda.synchronize(device)
                            dist.barrier()

                            alloc_before = torch.cuda.memory_allocated(device)
                            with torch.cuda.stream(cap_stream):
                                graph.replay()
                            cap_stream.synchronize()
                            assert torch.cuda.memory_allocated(device) == alloc_before
                            out_r = g_routed.clone()
                            out_s = g_shared.clone()
                            assert torch.isfinite(out_r).all() and torch.isfinite(out_s).all()

                            ref_r, ref_s = moe_sep(x_sc, x_ffn)
                            torch.cuda.synchronize(device)
                            assert torch.equal(out_s, ref_s), f"MoE graph replay {idx} M={tokens} shared mismatch"
                            g_cos, g_diff = _cosine_and_max_diff(out_r, ref_r)
                            torch.testing.assert_close(out_r, ref_r, atol=2e-2, rtol=2e-2)
                            assert g_cos > 0.9995, (
                                f"MoE graph replay {idx} M={tokens} routed cosine={g_cos:.6f} max_diff={g_diff:.6e}"
                            )
                            if rank == 0:
                                print(
                                    f"[TP2-MOE M={tokens} replay={idx}] poison={poison} "
                                    f"shared=BIT_EXACT routed(max_diff={g_diff:.6e}, cos={g_cos:.6f}) alloc_delta=0"
                                )

                # -----------------------------------------------------------------
                # 2. Real-kernel PreparedMistral5Decoder (1-block GDP + Shortcut
                #    Latent MoE): decode (overlap & serial) and verify fused vs
                #    unfused + 3x poisoned CUDA-graph replay + prefill unfused check.
                # -----------------------------------------------------------------
                gdp = cfg.gdp
                local_heads = gdp.n_v_heads // 2
                local_q_dim = gdp.q_dim // 2
                local_k_dim = gdp.k_dim // 2
                local_v_dim = gdp.v_dim // 2
                local_out_dim = gdp.output_dim // 2
                local_decay_dim = gdp.decay_dim // 2
                local_beta_dim = gdp.beta_dim // 2

                def _wr() -> WideResidualWeights:
                    return WideResidualWeights(
                        read_logit=torch.randn((3,), dtype=torch.float32, device=device, generator=rep_gen) * 0.2,
                        write_logit=torch.randn((3,), dtype=torch.float32, device=device, generator=rep_gen) * 0.2,
                        retention_logit=torch.full((3,), 2.0, dtype=torch.float32, device=device),
                    )

                wqkv_gate = torch.randn(
                    (local_q_dim + local_k_dim + local_v_dim + local_out_dim, dim),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=rank_gen,
                ) * s
                w_decay_beta = torch.randn(
                    (local_decay_dim + local_beta_dim, dim),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=rank_gen,
                ) * s
                wo = torch.randn((dim, local_out_dim), dtype=torch.bfloat16, device=device, generator=rank_gen) * s
                conv1d = torch.randn(
                    (local_q_dim + local_k_dim + local_v_dim, gdp.conv_kernel_size),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=rank_gen,
                ) * 0.2
                block_w = BlockWeights(
                    spec=cfg.blocks[0],
                    attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    attention_connection=_wr(),
                    mixer=GDPWeights(
                        wqkv_gate=wqkv_gate.contiguous(),
                        w_decay_beta=w_decay_beta.contiguous(),
                        wo=wo.contiguous(),
                        conv1d=conv1d.contiguous(),
                        A_log=torch.zeros((local_heads,), dtype=torch.float32, device=device),
                        dt_bias=torch.zeros((local_heads,), dtype=torch.float32, device=device),
                        o_norm=torch.ones((local_out_dim,), dtype=torch.bfloat16, device=device),
                        q_dim=local_q_dim,
                        k_dim=local_k_dim,
                        v_dim=local_v_dim,
                        output_dim=local_out_dim,
                        local_heads=local_heads,
                    ),
                    ffn_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    ffn_connection=_wr(),
                    ffn=moe_weights,
                )
                model_w = Mistral5Weights(
                    config=cfg,
                    shard=shard,
                    embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device),
                    readout_logit=torch.zeros((3,), dtype=torch.float32, device=device),
                    norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    lm_head=torch.zeros((cfg.vocab_size // 2, dim), dtype=torch.bfloat16, device=device),
                    blocks=(block_w,),
                    mtp=None,
                    allocated_bytes=0,
                )
                pool = Mistral5StatePool.for_model(
                    cfg, slots=5, pages=4, device=device, shard=shard, speculative_tokens=3, include_mtp=False
                )

                # Confirm overlapped prefill stays un-fused on real decoder.
                meta_pre = Mistral5Metadata.allocate(4, 1, 2, device, shared_page_table=False)
                ws_pre = DecoderWorkspaces.create(device, stream_overlap=True)
                with RecordedPreparationSession(
                    device=device,
                    checkpoint="mistral5-tp2-dec-prefill-check",
                    workload_schema="mistral5-tp2-fused-moe-v1",
                    numerical_policy="default",
                    coordinator=coordinator,
                    benchmark_storage=storage,
                    compile_workers=2,
                ) as session:
                    dec_pre = PreparedMistral5Decoder(
                        model_w,
                        pool,
                        meta_pre,
                        mode="prefill",
                        session=session,
                        workspace=ws_pre.main,
                        moe_workspace=ws_pre.moe,
                        stream_overlap=True,
                        compute_logits=False,
                        runtime=ar_rt,
                        coordinator=coordinator,
                        name="tp2.dec.prefill",
                    )
                    decoders_to_close.append(dec_pre)
                    assert dec_pre.blocks[0].moe is not None
                    assert dec_pre.blocks[0].moe.has_fused_collective is False
                    session.tune(show_progress=False)
                    ws_pre.finalize()
                    ws_pre.freeze()

                # Test decode (overlap=True, overlap=False) and verify (overlap=True) fused vs unfused.
                for dec_mode, overlap in (("decode", True), ("decode", False), ("verify", True)):
                    tokens = 4
                    max_seqs = 4 if dec_mode == "decode" else 1
                    meta_fus = Mistral5Metadata.allocate(tokens, max_seqs, 2, device, shared_page_table=False)
                    meta_sep = Mistral5Metadata.allocate(tokens, max_seqs, 2, device, shared_page_table=False)
                    ws_fus = DecoderWorkspaces.create(device, stream_overlap=overlap)
                    ws_sep = DecoderWorkspaces.create(device, stream_overlap=overlap)
                    rec_fus = (
                        GDPMultiLayerRecords.allocate(1, 1, local_heads, 4, device)
                        if dec_mode == "verify"
                        else None
                    )
                    rec_sep = (
                        GDPMultiLayerRecords.allocate(1, 1, local_heads, 4, device)
                        if dec_mode == "verify"
                        else None
                    )
                    with RecordedPreparationSession(
                        device=device,
                        checkpoint=f"mistral5-tp2-dec-{dec_mode}-{int(overlap)}",
                        workload_schema="mistral5-tp2-fused-moe-v1",
                        numerical_policy="default",
                        coordinator=coordinator,
                        benchmark_storage=storage,
                        compile_workers=2,
                    ) as session:
                        dec_fus = PreparedMistral5Decoder(
                            model_w,
                            pool,
                            meta_fus,
                            mode=dec_mode,
                            session=session,
                            workspace=ws_fus.main,
                            moe_workspace=ws_fus.moe,
                            stream_overlap=overlap,
                            max_width=4 if dec_mode == "verify" else 1,
                            gdp_records=rec_fus,
                            compute_logits=False,
                            runtime=ar_rt,
                            coordinator=coordinator,
                            name=f"tp2.dec.{dec_mode}.fus",
                        )
                        decoders_to_close.append(dec_fus)
                        orig_gate = m5_decoder._should_fuse_moe_all_reduce
                        m5_decoder._should_fuse_moe_all_reduce = lambda **_kw: False
                        try:
                            dec_sep = PreparedMistral5Decoder(
                                model_w,
                                pool,
                                meta_sep,
                                mode=dec_mode,
                                session=session,
                                workspace=ws_sep.main,
                                moe_workspace=ws_sep.moe,
                                stream_overlap=overlap,
                                max_width=4 if dec_mode == "verify" else 1,
                                gdp_records=rec_sep,
                                compute_logits=False,
                                runtime=ar_rt,
                                coordinator=coordinator,
                                name=f"tp2.dec.{dec_mode}.sep",
                            )
                            decoders_to_close.append(dec_sep)
                        finally:
                            m5_decoder._should_fuse_moe_all_reduce = orig_gate

                        assert dec_fus.blocks[0].moe is not None
                        assert dec_sep.blocks[0].moe is not None
                        assert dec_fus.blocks[0].moe.has_fused_collective is True
                        assert dec_sep.blocks[0].moe.has_fused_collective is False

                        session.tune(show_progress=False)
                        ws_fus.finalize()
                        ws_fus.freeze()
                        ws_sep.finalize()
                        ws_sep.freeze()

                        def _populate_meta(meta_obj: Mistral5Metadata) -> None:
                            if dec_mode == "verify":
                                meta_obj.populate_single_sequence(
                                    [1, 2, 3, 4], start_pos=1, state_slot=1, fresh=False
                                )
                            else:
                                meta_obj.clear()
                                meta_obj.token_ids.copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device))
                                meta_obj.gdp.query_start_loc.copy_(
                                    torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
                                )
                                meta_obj.gdp.state_slot_ids.copy_(
                                    torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
                                )
                                meta_obj.gdp.state_is_fresh.fill_(False)
                                meta_obj.gdp.num_accepted_tokens.fill_(1)
                                meta_obj.gdp.initial_state_indices.copy_(
                                    torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
                                )
                                meta_obj.gdp.final_state_indices.copy_(
                                    torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
                                )
                                meta_obj.gdp.num_seqs.fill_(4)
                                meta_obj.gdp.num_tokens.fill_(4)

                        _populate_meta(meta_fus)
                        _populate_meta(meta_sep)
                        pool.clear_for_preparation()
                        gdp_rec_snap = pool.gdp(0).recurrent_state.clone()
                        gdp_conv_snap = pool.gdp(0).conv_state.clone()

                        emb = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
                        emb.copy_(
                            torch.randn(
                                (tokens, dim),
                                dtype=torch.bfloat16,
                                device=device,
                                generator=torch.Generator(device=device).manual_seed(6000),
                            )
                            * 0.4
                        )

                        # Measure same-path separate-baseline repeatability on the decoder block.
                        pool.gdp(0).recurrent_state.copy_(gdp_rec_snap)
                        pool.gdp(0).conv_state.copy_(gdp_conv_snap)
                        dist.barrier()
                        _, dec_rep_a = dec_sep.forward_embeddings(emb)
                        dec_rep_a = dec_rep_a.clone()
                        pool.gdp(0).recurrent_state.copy_(gdp_rec_snap)
                        pool.gdp(0).conv_state.copy_(gdp_conv_snap)
                        dist.barrier()
                        _, dec_rep_b = dec_sep.forward_embeddings(emb)
                        dec_rep_b = dec_rep_b.clone()
                        torch.cuda.synchronize(device)
                        dec_rep_cos, dec_rep_diff = _cosine_and_max_diff(dec_rep_a, dec_rep_b)

                        # Capture fused decoder into CUDA graph and verify 3x poisoned replay against unfused.
                        cap_stream = torch.cuda.Stream(device=device)
                        cap_stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(cap_stream):
                            dec_fus.forward_embeddings(emb)
                        cap_stream.synchronize()
                        dist.barrier()

                        pool.gdp(0).recurrent_state.copy_(gdp_rec_snap)
                        pool.gdp(0).conv_state.copy_(gdp_conv_snap)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=cap_stream):
                            _, g_hidden = dec_fus.forward_embeddings(emb)
                        cap_stream.synchronize()
                        dist.barrier()

                        for idx, poison in enumerate(poisons):
                            step_gen = torch.Generator(device=device).manual_seed(6100 + idx)
                            emb.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=step_gen) * 0.4)
                            pool.gdp(0).recurrent_state.copy_(gdp_rec_snap)
                            pool.gdp(0).conv_state.copy_(gdp_conv_snap)
                            assert dec_fus.scratch.moe.fused_ar_in is not None
                            assert dec_fus.scratch.moe.fused_ar_out is not None
                            dec_fus.scratch.moe.fused_ar_in.fill_(poison)
                            dec_fus.scratch.moe.fused_ar_out.fill_(poison)
                            dec_fus.scratch.moe.routed_output.fill_(poison)
                            dec_fus.scratch.final_hidden.fill_(poison)
                            dec_fus.scratch.streams.fill_(poison)
                            torch.cuda.synchronize(device)
                            dist.barrier()

                            alloc_before = torch.cuda.memory_allocated(device)
                            with torch.cuda.stream(cap_stream):
                                graph.replay()
                            cap_stream.synchronize()
                            assert torch.cuda.memory_allocated(device) == alloc_before
                            fus_hidden = g_hidden.clone()
                            fus_streams = dec_fus.scratch.streams.clone()
                            assert torch.isfinite(fus_hidden).all() and torch.isfinite(fus_streams).all()

                            pool.gdp(0).recurrent_state.copy_(gdp_rec_snap)
                            pool.gdp(0).conv_state.copy_(gdp_conv_snap)
                            dist.barrier()
                            _, sep_hidden = dec_sep.forward_embeddings(emb)
                            torch.cuda.synchronize(device)
                            h_cos, h_diff = _cosine_and_max_diff(fus_hidden, sep_hidden)
                            st_cos, st_diff = _cosine_and_max_diff(fus_streams, dec_sep.scratch.streams)
                            torch.testing.assert_close(fus_hidden, sep_hidden, atol=5e-2, rtol=2e-2)
                            torch.testing.assert_close(fus_streams, dec_sep.scratch.streams, atol=5e-2, rtol=2e-2)
                            assert h_cos > 0.9995, (
                                f"Decoder {dec_mode} overlap={overlap} replay {idx} hidden cos={h_cos:.6f} diff={h_diff:.6e}"
                            )
                            assert st_cos > 0.9995, (
                                f"Decoder {dec_mode} overlap={overlap} replay {idx} streams cos={st_cos:.6f} diff={st_diff:.6e}"
                            )
                            if rank == 0:
                                print(
                                    f"[TP2-DEC {dec_mode} ovl={overlap} replay={idx}] poison={poison} "
                                    f"sep_repeat(max_diff={dec_rep_diff:.6e}, cos={dec_rep_cos:.6f}) "
                                    f"hidden(max_diff={h_diff:.6e}, cos={h_cos:.6f}) "
                                    f"streams(max_diff={st_diff:.6e}, cos={st_cos:.6f}) alloc_delta=0"
                                )

                # -----------------------------------------------------------------
                # 3. Real-kernel PreparedMistral5MTP (TP2 _MTPCollectives): fused
                #    vs unfused rollout + 3x poisoned CUDA-graph replay.
                # -----------------------------------------------------------------
                assert cfg.mtp is not None and cfg.mtp.dsa is not None
                dsa = cfg.mtp.dsa
                local_q_heads = cfg.n_heads // 2
                local_q_size = local_q_heads * cfg.head_dim
                kv_size = cfg.n_kv_heads * cfg.head_dim
                local_vocab = cfg.vocab_size // 2

                tok_emb = torch.randn((cfg.vocab_size, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * 0.2
                lm_head_local = torch.randn((local_vocab, dim), dtype=torch.bfloat16, device=device, generator=rank_gen) * 0.05
                wq = torch.randn((local_q_size, dim), dtype=torch.bfloat16, device=device, generator=rank_gen) * s
                wk = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
                wv = torch.randn((kv_size, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
                wo_mtp = torch.randn((dim, local_q_size), dtype=torch.bfloat16, device=device, generator=rank_gen) * s
                wq_b = torch.randn((dsa.n_heads * dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
                wk_idx = torch.randn((dsa.head_dim, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s
                w_proj = torch.randn((dsa.n_heads, dim), dtype=torch.bfloat16, device=device, generator=rep_gen) * s

                mtp_weights = MTPWeights(
                    norm_e=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    norm_h=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    linear=torch.randn((dim, dim), dtype=torch.bfloat16, device=device, generator=rank_gen) * s,
                    norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    attention=SparseMQAWeights(
                        qkv_proj=torch.cat((wq, wk, wv), dim=0).contiguous(),
                        wo=wo_mtp.contiguous(),
                        indexer=DSAIndexerWeights(
                            q_input_norm_weight=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                            q_input_norm_bias=torch.zeros((dim,), dtype=torch.bfloat16, device=device),
                            wq_b=wq_b.contiguous(),
                            wk_weights_proj=torch.cat((wk_idx, w_proj), dim=0).contiguous(),
                            k_norm_weight=torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device),
                            k_norm_bias=torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device),
                            head_dim=dsa.head_dim,
                            n_heads=dsa.n_heads,
                        ),
                        q_size=local_q_size,
                        kv_size=kv_size,
                        local_q_heads=local_q_heads,
                    ),
                    ffn_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
                    ffn=moe_weights,
                )

                mtp_pool_fus = MTPPool.allocate(num_pages=8, device=device, head_dim=cfg.head_dim)
                mtp_pool_sep = MTPPool.allocate(num_pages=8, device=device, head_dim=cfg.head_dim)
                ws_mtp_fus = ScratchArena(device)
                ws_mtp_sep = ScratchArena(device)
                decode_caps = (1, 4)
                absorb_caps = (4,)

                with RecordedPreparationSession(
                    device=device,
                    checkpoint="mistral5-tp2-mtp-fused",
                    workload_schema="mistral5-tp2-fused-moe-v1",
                    numerical_policy="default",
                    coordinator=coordinator,
                    benchmark_storage=storage,
                    compile_workers=2,
                ) as session:
                    comm_fus = _MTPCollectives(
                        dim_row_counts=(1, 4, 8),
                        latent_row_counts=(),
                        fused_moe_row_counts=decode_caps,
                        vocab_row_counts=decode_caps,
                        dim=dim,
                        latent_dim=d_lat,
                        vocab_size=cfg.vocab_size,
                        local_vocab=local_vocab,
                        logits_dtype=torch.float32,
                        device=device,
                        runtime=ar_rt,
                        prefill_runtime=None,
                        vocabulary_runtime=ag_rt,
                        coordinator=coordinator,
                        session=session,
                        name="tp2.mtp.fus",
                        include_vocab_gather=True,
                    )
                    comm_sep = _MTPCollectives(
                        dim_row_counts=(1, 4, 8),
                        latent_row_counts=decode_caps,
                        fused_moe_row_counts=(),
                        vocab_row_counts=decode_caps,
                        dim=dim,
                        latent_dim=d_lat,
                        vocab_size=cfg.vocab_size,
                        local_vocab=local_vocab,
                        logits_dtype=torch.float32,
                        device=device,
                        runtime=ar_rt,
                        prefill_runtime=None,
                        vocabulary_runtime=ag_rt,
                        coordinator=coordinator,
                        session=session,
                        name="tp2.mtp.sep",
                        include_vocab_gather=True,
                    )
                    mtp_fus = PreparedMistral5MTP(
                        cfg,
                        mtp_weights,
                        tok_emb,
                        lm_head_local,
                        mtp_pool_fus,
                        max_batch_size=4,
                        max_prefill_tokens=8,
                        decode_batch_capacities=decode_caps,
                        absorb_capacities=absorb_caps,
                        prefill_cache_only=True,
                        max_pages_per_seq=4,
                        default_depth=2,
                        shard=shard,
                        session=session,
                        workspace=ws_mtp_fus,
                        all_reduce=comm_fus.all_reduce,
                        vocab_all_gather=comm_fus.vocab_all_gather,
                        prefill_compute_logits=False,
                        name="tp2.mtp.fus",
                        fuse_moe_all_reduce=True,
                    )
                    mtp_sep = PreparedMistral5MTP(
                        cfg,
                        mtp_weights,
                        tok_emb,
                        lm_head_local,
                        mtp_pool_sep,
                        max_batch_size=4,
                        max_prefill_tokens=8,
                        decode_batch_capacities=decode_caps,
                        absorb_capacities=absorb_caps,
                        prefill_cache_only=True,
                        max_pages_per_seq=4,
                        default_depth=2,
                        shard=shard,
                        session=session,
                        workspace=ws_mtp_sep,
                        all_reduce=comm_sep.all_reduce,
                        vocab_all_gather=comm_sep.vocab_all_gather,
                        prefill_compute_logits=False,
                        name="tp2.mtp.sep",
                        fuse_moe_all_reduce=False,
                    )
                    mtp_to_close.extend((mtp_fus, mtp_sep))
                    assert mtp_fus._decode_lanes[4].fused_moe_ar_in is not None
                    assert mtp_sep._decode_lanes[4].fused_moe_ar_in is None
                    session.tune(show_progress=False)
                    ws_mtp_fus.finalize()
                    ws_mtp_fus.freeze()
                    ws_mtp_sep.finalize()
                    ws_mtp_sep.freeze()

                    # Populate identical initial KV cache via absorb_batch on both MTP instances.
                    pt_batch = torch.tensor(
                        [
                            [0, 1, -1, -1],
                            [2, 3, -1, -1],
                            [4, 5, -1, -1],
                            [6, 7, -1, -1],
                        ],
                        dtype=torch.int32,
                        device=device,
                    )
                    in_gen = torch.Generator(device=device).manual_seed(7000)
                    acc_toks = torch.randint(1, cfg.vocab_size, (4, 1), dtype=torch.int64, device=device, generator=in_gen)
                    acc_h = torch.randn((4, 1, dim), dtype=torch.bfloat16, device=device, generator=in_gen) * 0.4
                    starts = torch.zeros((4,), dtype=torch.int64, device=device)
                    counts = torch.ones((4,), dtype=torch.int32, device=device)
                    dist.barrier()
                    mtp_fus.absorb_batch(acc_toks, acc_h, start_positions=starts, counts=counts, page_tables=pt_batch)
                    mtp_sep.absorb_batch(acc_toks, acc_h, start_positions=starts, counts=counts, page_tables=pt_batch)
                    torch.cuda.synchronize(device)

                    k_snap = mtp_pool_fus.key_cache.clone()
                    v_snap = mtp_pool_fus.value_cache.clone()
                    i_snap = mtp_pool_fus.index_k_cache.clone()

                    r_toks = torch.randint(1, cfg.vocab_size, (4,), dtype=torch.int64, device=device, generator=in_gen)
                    r_hidden = torch.randn((4, dim), dtype=torch.bfloat16, device=device, generator=in_gen) * 0.4
                    r_pos = torch.ones((4,), dtype=torch.int64, device=device)

                    # Measure same-path separate-baseline repeatability on MTP rollout.
                    mtp_pool_sep.key_cache.copy_(k_snap)
                    mtp_pool_sep.value_cache.copy_(v_snap)
                    mtp_pool_sep.index_k_cache.copy_(i_snap)
                    dist.barrier()
                    mtp_rep_a = mtp_sep.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=2).hidden_states.clone()
                    mtp_pool_sep.key_cache.copy_(k_snap)
                    mtp_pool_sep.value_cache.copy_(v_snap)
                    mtp_pool_sep.index_k_cache.copy_(i_snap)
                    dist.barrier()
                    mtp_rep_b = mtp_sep.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=2).hidden_states.clone()
                    torch.cuda.synchronize(device)
                    mtp_rep_cos, mtp_rep_diff = _cosine_and_max_diff(mtp_rep_a, mtp_rep_b)

                    # Warmup + capture fused MTP depth-2 rollout into a CUDA graph.
                    cap_stream = torch.cuda.Stream(device=device)
                    cap_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(cap_stream):
                        mtp_fus.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=2)
                    cap_stream.synchronize()
                    dist.barrier()

                    mtp_pool_fus.key_cache.copy_(k_snap)
                    mtp_pool_fus.value_cache.copy_(v_snap)
                    mtp_pool_fus.index_k_cache.copy_(i_snap)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=cap_stream):
                        g_out = mtp_fus.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=2)
                    cap_stream.synchronize()
                    dist.barrier()

                    lane4 = mtp_fus._decode_lanes[4]
                    assert lane4.fused_moe_ar_in is not None and lane4.fused_moe_ar_out is not None
                    for idx, poison in enumerate(poisons):
                        step_gen = torch.Generator(device=device).manual_seed(7100 + idx)
                        r_toks.copy_(torch.randint(1, cfg.vocab_size, (4,), dtype=torch.int64, device=device, generator=step_gen))
                        r_hidden.copy_(torch.randn((4, dim), dtype=torch.bfloat16, device=device, generator=step_gen) * 0.4)
                        mtp_pool_fus.key_cache.copy_(k_snap)
                        mtp_pool_fus.value_cache.copy_(v_snap)
                        mtp_pool_fus.index_k_cache.copy_(i_snap)
                        lane4.fused_moe_ar_in.fill_(poison)
                        lane4.fused_moe_ar_out.fill_(poison)
                        lane4.routed_latent.fill_(poison)
                        lane4.reduced_shared_out.fill_(poison)
                        torch.cuda.synchronize(device)
                        dist.barrier()

                        alloc_before = torch.cuda.memory_allocated(device)
                        with torch.cuda.stream(cap_stream):
                            graph.replay()
                        cap_stream.synchronize()
                        assert torch.cuda.memory_allocated(device) == alloc_before
                        fus_drafts = g_out.draft_tokens.clone()
                        fus_h = g_out.hidden_states.clone()
                        assert torch.isfinite(fus_h).all()

                        mtp_pool_sep.key_cache.copy_(k_snap)
                        mtp_pool_sep.value_cache.copy_(v_snap)
                        mtp_pool_sep.index_k_cache.copy_(i_snap)
                        dist.barrier()
                        sep_out = mtp_sep.rollout(r_toks, r_hidden, positions=r_pos, page_table=pt_batch, depth=2)
                        torch.cuda.synchronize(device)
                        m_cos, m_diff = _cosine_and_max_diff(fus_h, sep_out.hidden_states)
                        torch.testing.assert_close(fus_h, sep_out.hidden_states, atol=5e-2, rtol=2e-2)
                        assert m_cos > 0.9995, (
                            f"MTP replay {idx} hidden_states cos={m_cos:.6f} diff={m_diff:.6e}"
                        )
                        assert torch.equal(fus_drafts, sep_out.draft_tokens), f"MTP replay {idx} draft_tokens mismatch"
                        if rank == 0:
                            print(
                                f"[TP2-MTP replay={idx}] poison={poison} "
                                f"sep_repeat(max_diff={mtp_rep_diff:.6e}, cos={mtp_rep_cos:.6f}) "
                                f"hidden(max_diff={m_diff:.6e}, cos={m_cos:.6f}) drafts=EXACT alloc_delta=0"
                            )
            finally:
                for dec in decoders_to_close:
                    dec.close()
                for mtp_obj in mtp_to_close:
                    mtp_obj.close()
                if ag_rt is not None:
                    ag_rt.close()
                if ar_rt is not None:
                    ar_rt.close()
    finally:
        dist.destroy_process_group()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >=2 CUDA devices",
)
def test_tp2_fused_moe_decoder_and_mtp_parity_and_cudagraph_cuda(tmp_path) -> None:
    """Verify world=2 real-kernel PreparedLatentMoE, PreparedMistral5Decoder, and PreparedMistral5MTP parity and 3x poisoned CUDAGraph replay."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'mistral5_tp2_fused_moe_rdzv'}"
    mp.spawn(_tp2_fused_moe_decoder_mtp_rank, args=(rendezvous,), nprocs=2, join=True)
