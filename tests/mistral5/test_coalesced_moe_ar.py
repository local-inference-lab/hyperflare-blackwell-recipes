# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for coalesced Shortcut Latent MoE all-reduce in Mistral 5."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._functorch.aot_autograd import aot_function
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from hyperflare_recipes.components import moe as moe_components
from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import DMA_PREFILL_TOKENS
from hyperflare_recipes.components.steering import LayerSteeringV2
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5.config import FusedBlockSpec
from hyperflare_recipes.recipes.mistral5.decoder import (
    Mistral5Metadata,
    PreparedMistral5Decoder,
    _PreparedBlock,
    _steer_residual_update,
)
from hyperflare_recipes.recipes.mistral5.gdp import PreparedGDP
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPScratch
from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch, PreparedLatentMoE
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE


def _moe_cfg(*, d_lat: int, shared_inter: int = 256, num_experts: int = 8, top_k: int = 2) -> SimpleNamespace:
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


def _fake_experts() -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=8,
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


def _fake_weights(hidden: int, d_lat: int, shared_inter: int, world_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        gate=torch.zeros((8, hidden), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=torch.zeros((d_lat, hidden), dtype=torch.bfloat16),
        routed_expert_up_proj=torch.zeros((hidden, d_lat), dtype=torch.bfloat16),
        routed_expert_norm=torch.ones((d_lat,), dtype=torch.bfloat16),
        experts=_fake_experts(),
        shared_experts=SimpleNamespace(
            w1=torch.zeros((shared_inter // world_size, hidden), dtype=torch.bfloat16),
            w2=torch.zeros((hidden, shared_inter // world_size), dtype=torch.bfloat16),
        ),
    )


def _patch_cpu_moe_ops(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ar_records: list[dict[str, object]],
    ar_fn=None,
    shared_fn=None,
    experts_fn=None,
    norm_fn=None,
    up_fn=None,
) -> None:
    """Patch prepared CUDA sub-ops on ``mistral5.moe`` with deterministic CPU equivalents."""

    def fake_plan_execution(*, experts, capacity, **kwargs):
        return SimpleNamespace(
            capacity=capacity,
            request=lambda **kw: SimpleNamespace(**kw),
            scratch_specs=lambda: (),
        )

    monkeypatch.setattr(moe_components.fused_moe, "plan_execution", fake_plan_execution)
    monkeypatch.setattr(moe_components, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe_components, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe_components, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda tensor: None)

    class _FakeProjection:
        def __init__(self, source, weight, output, *, name, **kwargs):
            self.output = output
            self.name = name
            self._functional = False

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, source, *, output=None):
            dst = output if output is not None else (torch.zeros_like(self.output) if self._functional else self.output)
            if self.name.endswith(".routed_up") and up_fn is not None:
                dst.copy_(up_fn(source))
            return dst

    class _FakeRouter:
        def __init__(self, logits, scratch, **kwargs):
            self.scratch = scratch
            self._functional = False

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, logits, *, num_valid_tokens=None):
            return self.scratch

    class _FakeExperts:
        def __init__(self, latent, weights, ids, rweights, output, **kwargs):
            self.output = output
            self.plan = SimpleNamespace(name=kwargs.get("name", "experts"))
            self._is_tiered_routed_experts = False
            self._functional = False

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, latent=None, ids=None, weights=None, *, output=None):
            dst = output if output is not None else (torch.zeros_like(self.output) if self._functional else self.output)
            if experts_fn is not None:
                dst.copy_(experts_fn())
            return dst

    class _FakeRMSNorm:
        def __init__(self, source, weight, output, *, eps, **kwargs):
            self.weight = weight
            self.output = output
            self.eps = eps
            self._functional = False

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, source):
            dst = torch.zeros_like(self.output) if self._functional else self.output
            if norm_fn is not None:
                dst.copy_(norm_fn(source))
            else:
                x_f32 = source.float()
                inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + self.eps)
                dst.copy_((x_f32 * inv_rms * self.weight.float()).to(source.dtype))
            return dst

    class _FakeSharedMLP:
        def __init__(self, source, w1, w2, projected, intermediate, output, **kwargs):
            self.output = output
            self._functional = False

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, source, *, encoded_bases=None, output=None):
            dst = output if output is not None else (torch.zeros_like(self.output) if self._functional else self.output)
            if shared_fn is not None:
                dst.copy_(shared_fn())
            return dst

    class _FakeAllReduce:
        def __init__(self, source, output, *, runtime=None, name="ar", **kwargs):
            self.source = source
            self.output = output
            self.runtime = runtime
            self.single = runtime is None
            self.name = name
            self.plan = SimpleNamespace(name=name)
            self._functional = False
            self.calls = 0
            ar_records.append(
                {
                    "kind": "init",
                    "name": name,
                    "source_shape": tuple(source.shape),
                    "output_shape": tuple(output.shape),
                    "source_ptr": source.data_ptr(),
                    "output_ptr": output.data_ptr(),
                    "instance": self,
                }
            )

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, source, output=None, *, dependencies=(), addend=None, live_rows=None):
            self.calls += 1
            dst = output if output is not None else (torch.zeros_like(self.output) if self._functional else self.output)
            if ar_fn is not None:
                dst.copy_(ar_fn(source))
            else:
                dst.copy_(source)
            ar_records.append(
                {
                    "kind": "call",
                    "name": self.name,
                    "shape": tuple(source.shape),
                    "source_ptr": source.data_ptr(),
                    "output_ptr": dst.data_ptr(),
                    "num_dependencies": len(dependencies),
                }
            )
            return dst

    monkeypatch.setattr(m5_moe, "UnquantizedProjection", _FakeProjection)
    monkeypatch.setattr(m5_moe, "prepare_projection", _FakeProjection)
    monkeypatch.setattr(m5_moe, "PreparedRouter", _FakeRouter)
    monkeypatch.setattr(m5_moe, "PreparedRoutedExperts", _FakeExperts)
    monkeypatch.setattr(m5_moe, "PreparedTorchRMSNorm", _FakeRMSNorm)
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", _FakeSharedMLP)
    monkeypatch.setattr(m5_moe, "PreparedAllReduce", _FakeAllReduce)


# ---------------------------------------------------------------------------
# 1. LatentMoEScratch layout, .rows(tokens) prefix slicing, and side_streams disjointness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "hidden", "d_lat"),
    [
        ("nano", 3072, 768),
        ("flash", 5632, 1536),
    ],
)
@pytest.mark.parametrize("sub_tokens", [1, 8, 32, 256, 512, 4096])
def test_latent_moe_scratch_coalesced_layout_and_rows_disjoint(
    variant: str,
    hidden: int,
    d_lat: int,
    sub_tokens: int,
) -> None:
    """TP > 1 scratch packs shared.output + expert_out contiguously with zero gap across .rows()."""
    del variant
    max_tokens = 4096
    cfg = _moe_cfg(d_lat=d_lat, shared_inter=512)
    parent = LatentMoEScratch.allocate(max_tokens, hidden, cfg, "cpu", world_size=2)
    scratch = parent if sub_tokens == max_tokens else parent.rows(sub_tokens)

    assert scratch.combined_ar_in is not None
    assert scratch.combined_ar_out is not None
    assert scratch.combined_ar_in.shape == (sub_tokens, hidden + d_lat)
    assert scratch.combined_ar_out.shape == (sub_tokens, hidden + d_lat)
    assert scratch.combined_ar_in.is_contiguous()
    assert scratch.combined_ar_out.is_contiguous()
    assert scratch.combined_ar_in.storage_offset() == 0
    assert scratch.combined_ar_out.storage_offset() == 0
    assert scratch.combined_ar_in.data_ptr() == parent.combined_ar_in.data_ptr()
    assert scratch.combined_ar_out.data_ptr() == parent.combined_ar_out.data_ptr()

    # Zero-gap contiguous partitioning of combined_ar_in -> (shared.output, expert_out)
    # and combined_ar_out -> (reduced_shared_output, reduced_expert_out).
    shared_nbytes = sub_tokens * hidden * 2
    expert_nbytes = sub_tokens * d_lat * 2
    assert shared_nbytes % 256 == 0
    assert scratch.shared.output.is_contiguous()
    assert scratch.expert_out.is_contiguous()
    assert scratch.shared.output.data_ptr() == scratch.combined_ar_in.data_ptr()
    assert scratch.expert_out.data_ptr() == scratch.combined_ar_in.data_ptr() + shared_nbytes
    assert (scratch.expert_out.data_ptr() - scratch.shared.output.data_ptr()) % 256 == 0
    assert shared_nbytes + expert_nbytes == scratch.combined_ar_in.nbytes

    assert scratch.reduced_shared_output.is_contiguous()
    assert scratch.reduced_expert_out.is_contiguous()
    assert scratch.reduced_shared_output.data_ptr() == scratch.combined_ar_out.data_ptr()
    assert scratch.reduced_expert_out.data_ptr() == scratch.combined_ar_out.data_ptr() + shared_nbytes
    assert (scratch.reduced_expert_out.data_ptr() - scratch.reduced_shared_output.data_ptr()) % 256 == 0
    assert scratch.combined_ar_in.data_ptr() != scratch.combined_ar_out.data_ptr()

    # side_streams._check_disjoint accepts shared.output as join dependency with expert_out as output.
    shortcut_in = torch.zeros((sub_tokens, hidden), dtype=torch.bfloat16)
    side_streams._check_disjoint(
        scratch.shared.output,
        [shortcut_in],
        [scratch.expert_out],
        check_storage=True,
    )
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fake_in = mode.from_tensor(scratch.combined_ar_in)
        fake_flat = fake_in.view(-1)
        fake_shared = fake_flat[: sub_tokens * hidden].view(sub_tokens, hidden)
        fake_expert = fake_flat[sub_tokens * hidden :].view(sub_tokens, d_lat)
        fake_sc = mode.from_tensor(shortcut_in)
        side_streams._check_disjoint(fake_shared, [fake_sc], [fake_expert], check_storage=True)


def test_latent_moe_scratch_tp1_omits_combined_buffers() -> None:
    """Single-rank scratch preserves independent output aliases without combined_ar buffers."""
    cfg = _moe_cfg(d_lat=768, shared_inter=256)
    scratch = LatentMoEScratch.allocate(16, 3072, cfg, "cpu", world_size=1)
    assert scratch.combined_ar_in is None
    assert scratch.combined_ar_out is None
    assert scratch.reduced_expert_out is scratch.expert_out
    assert scratch.reduced_shared_output is scratch.shared.output

    sub = scratch.rows(4)
    assert sub.combined_ar_in is None
    assert sub.combined_ar_out is None
    assert sub.expert_out.shape == (4, 768)
    assert sub.shared.output.shape == (4, 3072)


def test_coalesced_side_stream_aot_functionalization_no_aliasing_error() -> None:
    """AOTAutograd functionalization traces launch -> shared write -> join -> combined read cleanly."""
    tokens, hidden, d_lat = 4, 3072, 768
    split = tokens * hidden

    def fn(combined_in: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        flat = combined_in.view(-1)
        sh = flat[:split].view(tokens, hidden)
        ex = flat[split:].view(tokens, d_lat)
        side_streams._launch(x, [x], [ex], 999_101, 0)
        sh.add_(1.0)
        side_streams._join(sh, [x], [ex], 999_101)
        return combined_in.clone()

    traced_graphs: list[torch.fx.GraphModule] = []
    f_aot = aot_function(fn, fw_compiler=lambda gm, _inps: traced_graphs.append(gm) or gm)
    with FakeTensorMode():
        f_aot(
            torch.zeros((tokens, hidden + d_lat), dtype=torch.bfloat16),
            torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        )
    assert len(traced_graphs) == 1
    assert len(list(traced_graphs[0].graph.nodes)) > 0


def test_ungated_mlp_scratch_output_device_validation_with_buffer_pools() -> None:
    """UngatedMLPScratch.allocate validates output device against pooled allocations, including meta probes."""

    class _Pool:
        def __init__(self, device: str) -> None:
            self._device = torch.device(device)

        def zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if self._device.type == "meta":
                return torch.empty(shape, dtype=dtype, device="meta")
            return torch.zeros(shape, dtype=dtype, device=self._device)

    cpu_pool = _Pool("cpu")
    meta_pool = _Pool("meta")

    # Matching device with real buffer pool succeeds.
    cpu_out = torch.zeros((4, 32), dtype=torch.bfloat16, device="cpu")
    scr_cpu = UngatedMLPScratch.allocate(4, 32, 64, "cpu", buffers=cpu_pool, output=cpu_out)
    assert scr_cpu.output is cpu_out

    # Meta-device probe pool (used to measure overlay slab size) accepts a meta-device output override.
    meta_out = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    scr_meta = UngatedMLPScratch.allocate(4, 32, 64, "cpu", buffers=meta_pool, output=meta_out)
    assert scr_meta.output is meta_out

    # Mismatched output device against a real buffer pool fails fast.
    with pytest.raises(ValueError, match="target device"):
        UngatedMLPScratch.allocate(4, 32, 64, "cpu", buffers=cpu_pool, output=meta_out)

    # Mismatched output device against a meta probe pool also fails fast.
    with pytest.raises(ValueError, match="target device"):
        UngatedMLPScratch.allocate(4, 32, 64, "cpu", buffers=meta_pool, output=cpu_out)


# ---------------------------------------------------------------------------
# 2. PreparedLatentMoE validation, single collective call, and numerical parity
# ---------------------------------------------------------------------------


def test_prepared_latent_moe_tp_validation_and_single_rank_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedLatentMoE rejects TP runtime without combined scratch and guards single-branch calls."""
    ar_records: list[dict[str, object]] = []
    _patch_cpu_moe_ops(monkeypatch, ar_records=ar_records)

    cfg = _moe_cfg(d_lat=16, shared_inter=32)
    weights = _fake_weights(32, 16, 32, world_size=2)
    src = torch.zeros((4, 32), dtype=torch.bfloat16)
    tp_rt = SimpleNamespace(world_size=2)

    # TP1 scratch (combined_ar_in=None) passed with TP2 runtime must fail fast.
    tp1_scratch = LatentMoEScratch.allocate(4, 32, cfg, "cpu", world_size=1)
    with pytest.raises(ValueError, match="world_size > 1"):
        PreparedLatentMoE(
            weights, cfg, src, src, tp1_scratch,
            session=SimpleNamespace(), name="m5.bad", routed_workspace=None, runtime=tp_rt,
        )

    # Detached shared.output not aliasing combined_ar_in must fail fast.
    tp2_scratch = LatentMoEScratch.allocate(4, 32, cfg, "cpu", world_size=2)
    detached_shared = replace(tp2_scratch.shared, output=torch.zeros_like(tp2_scratch.shared.output))
    bad_scratch = replace(tp2_scratch, shared=detached_shared)
    with pytest.raises(ValueError, match="partition combined_ar_in/out contiguously"):
        PreparedLatentMoE(
            weights, cfg, src, src, bad_scratch,
            session=SimpleNamespace(), name="m5.detached", routed_workspace=None, runtime=tp_rt,
        )

    # Valid TP2 scratch initializes exactly one PreparedAllReduce (combined_all_reduce).
    ar_records.clear()
    layer = PreparedLatentMoE(
        weights, cfg, src, src, tp2_scratch,
        session=SimpleNamespace(), name="m5.good", routed_workspace=None, runtime=tp_rt,
    )
    init_records = [r for r in ar_records if r["kind"] == "init"]
    assert len(init_records) == 1
    assert init_records[0]["name"] == "m5.good.combined_all_reduce"
    assert init_records[0]["source_shape"] == (4, 48)
    assert layer.has_combined_collective is True
    assert not hasattr(layer, "has_routed_collective")

    # Calling single-branch reducing helpers directly on TP > 1 raises RuntimeError.
    with pytest.raises(RuntimeError, match="coalesces shared and routed reductions"):
        layer.run_shared(src)
    with pytest.raises(RuntimeError, match="coalesces shared and routed reductions"):
        layer.finish_routed(tp2_scratch.expert_out)


@pytest.mark.parametrize(
    ("hidden", "d_lat"),
    [
        (3072, 768),
        (5632, 1536),
    ],
)
@pytest.mark.parametrize("tokens", [1, 8, 32, 256])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_coalesced_all_reduce_exact_numerical_parity_nano_and_flash(
    monkeypatch: pytest.MonkeyPatch,
    hidden: int,
    d_lat: int,
    tokens: int,
    world_size: int,
) -> None:
    """Single coalesced reduction matches separate shared + routed all-reduces bit-for-bit."""
    gen = torch.Generator(device="cpu").manual_seed(hidden + d_lat + tokens + world_size)
    peer_shared = [
        torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) * 0.25
        for _ in range(world_size)
    ]
    peer_expert = [
        torch.randn((tokens, d_lat), generator=gen, dtype=torch.bfloat16) * 0.25
        for _ in range(world_size)
    ]
    peer_combined = [
        torch.cat((s.reshape(-1), e.reshape(-1)), dim=0).view(tokens, hidden + d_lat)
        for s, e in zip(peer_shared, peer_expert, strict=True)
    ]

    # Reference: separate FP32-accumulated rank-ordered all-reduces.
    def _rank_sum(tensors: list[torch.Tensor]) -> torch.Tensor:
        acc = torch.zeros_like(tensors[0], dtype=torch.float32)
        for t in tensors:
            acc = acc + t.float()
        return acc.to(torch.bfloat16)

    ref_shared = _rank_sum(peer_shared)
    ref_expert = _rank_sum(peer_expert)

    # Simulate rank 0 calling PreparedLatentMoE with a single coalesced all-reduce.
    def _combined_reduce(rank0_combined: torch.Tensor) -> torch.Tensor:
        return _rank_sum([rank0_combined, *peer_combined[1:]])

    up_weight = torch.randn((hidden, d_lat), generator=gen, dtype=torch.bfloat16) * 0.05
    norm_weight = (torch.ones((d_lat,), dtype=torch.bfloat16) + 0.1 * torch.randn((d_lat,), generator=gen)).to(
        torch.bfloat16
    )

    def _ref_finish_routed(reduced_latent: torch.Tensor) -> torch.Tensor:
        x_f32 = reduced_latent.float()
        inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + 1e-5)
        normed = (x_f32 * inv_rms * norm_weight.float()).to(torch.bfloat16)
        return (normed.float() @ up_weight.float().T).to(torch.bfloat16)

    ar_records: list[dict[str, object]] = []
    _patch_cpu_moe_ops(
        monkeypatch,
        ar_records=ar_records,
        ar_fn=_combined_reduce,
        shared_fn=lambda: peer_shared[0],
        experts_fn=lambda: peer_expert[0],
        up_fn=lambda normed: (normed.float() @ up_weight.float().T).to(torch.bfloat16),
    )

    cfg = _moe_cfg(d_lat=d_lat, shared_inter=64 * world_size)
    weights = _fake_weights(hidden, d_lat, 64 * world_size, world_size)
    weights = SimpleNamespace(**{**vars(weights), "routed_expert_norm": norm_weight})
    parent_scratch = LatentMoEScratch.allocate(max(tokens, 256), hidden, cfg, "cpu", world_size=world_size)
    scratch = parent_scratch.rows(tokens)
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    layer = PreparedLatentMoE(
        weights,
        cfg,
        src,
        src,
        scratch,
        session=SimpleNamespace(),
        name="m5.parity",
        routed_workspace=None,
        norm_eps=1e-5,
        runtime=SimpleNamespace(world_size=world_size),
    )

    routed_out, shared_out = layer(src, src)

    call_records = [r for r in ar_records if r["kind"] == "call"]
    assert len(call_records) == 1
    assert call_records[0]["shape"] == (tokens, hidden + d_lat)
    assert call_records[0]["source_ptr"] == scratch.combined_ar_in.data_ptr()
    assert call_records[0]["output_ptr"] == scratch.combined_ar_out.data_ptr()
    assert call_records[0]["num_dependencies"] == 2

    # Exact bit-for-bit parity with separate all-reduces.
    assert torch.equal(shared_out, ref_shared)
    assert torch.equal(routed_out, _ref_finish_routed(ref_expert))

    # Functional mode produces identical bits in one collective call as well.
    ar_records.clear()
    layer.functional(session=SimpleNamespace())
    routed_func, shared_func = layer(src, src)
    func_calls = [r for r in ar_records if r["kind"] == "call"]
    assert len(func_calls) == 1
    assert torch.equal(shared_func, ref_shared)
    assert torch.equal(routed_func, _ref_finish_routed(ref_expert))


# ---------------------------------------------------------------------------
# 3. PreparedMistral5Decoder.forward_embeddings: overlap on/off + steering on/off
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stream_overlap", [False, True])
@pytest.mark.parametrize("with_steering", [False, True])
def test_decoder_forward_coalesces_moe_all_reduce_with_overlap_and_steering(
    monkeypatch: pytest.MonkeyPatch,
    stream_overlap: bool,
    with_steering: bool,
) -> None:
    """Decoder executes one combined MoE collective per block across overlap and steering modes."""
    tokens, hidden, d_lat = 8, 64, 16
    gen = torch.Generator(device="cpu").manual_seed(42 + int(stream_overlap) + 2 * int(with_steering))
    peer_shared = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) * 0.25 for _ in range(2)]
    peer_expert = [torch.randn((tokens, d_lat), generator=gen, dtype=torch.bfloat16) * 0.25 for _ in range(2)]
    peer1_combined = torch.cat((peer_shared[1].reshape(-1), peer_expert[1].reshape(-1)), dim=0).view(
        tokens, hidden + d_lat
    )
    mixer_raw = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) * 0.25
    up_weight = torch.randn((hidden, d_lat), generator=gen, dtype=torch.bfloat16) * 0.1
    norm_weight = torch.ones((d_lat,), dtype=torch.bfloat16)

    order_log: list[str] = []

    def _combined_reduce(local_combined: torch.Tensor) -> torch.Tensor:
        order_log.append("combined_ar")
        return (local_combined.float() + peer1_combined.float()).to(torch.bfloat16)

    def _shared_fn() -> torch.Tensor:
        order_log.append("shared_local")
        return peer_shared[0]

    def _experts_fn() -> torch.Tensor:
        order_log.append("routed_local")
        return peer_expert[0]

    def _up_fn(normed: torch.Tensor) -> torch.Tensor:
        order_log.append("routed_up")
        return (normed.float() @ up_weight.float().T).to(torch.bfloat16)

    ar_records: list[dict[str, object]] = []
    _patch_cpu_moe_ops(
        monkeypatch,
        ar_records=ar_records,
        ar_fn=_combined_reduce,
        shared_fn=_shared_fn,
        experts_fn=_experts_fn,
        up_fn=_up_fn,
    )

    cfg = _moe_cfg(d_lat=d_lat, shared_inter=64)
    weights = _fake_weights(hidden, d_lat, 64, world_size=2)
    weights = SimpleNamespace(**{**vars(weights), "routed_expert_norm": norm_weight})
    moe_scratch = LatentMoEScratch.allocate(tokens, hidden, cfg, "cpu", world_size=2)
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    moe_layer = PreparedLatentMoE(
        weights,
        cfg,
        src,
        src,
        moe_scratch,
        session=SimpleNamespace(),
        name="m5.dec.moe",
        routed_workspace=None,
        norm_eps=1e-5,
        runtime=SimpleNamespace(world_size=2),
    )

    class _StubGDP(PreparedGDP):
        def __init__(self):
            pass

        def __call__(self, mixer_in, *, encoded_bases=None):
            order_log.append("mixer")
            return mixer_raw.clone()

    class _FakeSideTask:
        def launch(self, anchor, inputs, outputs):
            side_streams._check_disjoint(anchor, inputs, outputs, check_storage=True)
            order_log.append("side_launch")
            moe_layer.run_routed_local(inputs[0], output=outputs[0])

        def join(self, dependency, inputs, outputs):
            side_streams._check_disjoint(dependency, inputs, outputs, check_storage=True)
            order_log.append("side_join")

    steering = None
    if with_steering:
        raw_basis = torch.randn((hidden, 2), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw_basis, mode="reduced")
        steering = LayerSteeringV2(
            basis=q.T.contiguous(),
            strength=torch.tensor([0.4, 1.1], dtype=torch.float32),
            read_basis=None,
        )

    captured: dict[str, torch.Tensor] = {}

    def _mixer_write(streams, mixer_out, **kwargs):
        captured["mixer_out"] = mixer_out.clone()
        return streams, (torch.zeros((tokens, hidden), dtype=torch.bfloat16), None), None

    def _end_write(streams, end_update, *, extra_update=None, **kwargs):
        captured["end_update"] = end_update.clone()
        captured["end_extra"] = extra_update.clone()
        return streams, (streams[:, 0, :], None), None

    spec = FusedBlockSpec(
        block_idx=0,
        mixer_sublayer_idx=0,
        ffn_sublayer_idx=1,
        ffn_weight_layer_idx=0,
        mixer_type="gdp",
        ffn_type="moe",
        use_sparse=False,
        has_indexer=False,
        has_shortcut_moe=True,
    )
    meta = Mistral5Metadata.allocate(tokens, 1, 2, torch.device("cpu"), steering=with_steering)
    if with_steering:
        assert meta.steering_scale is not None
        meta.steering_scale.copy_(torch.tensor([[0.0], [0.5], [1.0], [0.25], [0.0], [0.75], [0.9], [0.0]]))

    monkeypatch.setattr(m5_decoder, "launch_triton", lambda *_a, **_kw: None)
    dec = object.__new__(PreparedMistral5Decoder)
    dec.metadata = meta
    dec.gdp_records = None
    dec.lm_head = None
    dec.scratch = SimpleNamespace(
        streams=torch.zeros((tokens, 3, hidden), dtype=torch.bfloat16),
        mixer_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        mixer_mx=None,
        shortcut_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        ffn_in=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        ffn_mx=None,
        final_hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        moe=moe_scratch,
    )
    dec._expand_compiled = None
    dec._expand_grid = (tokens, 1, 1)
    dec._expand_options = {}
    dec._first_emit_mixer_mxfp8 = False
    dec._first_has_shortcut = True
    dec.entry_read = lambda streams, **_kw: (
        streams,
        (dec.scratch.mixer_in, None),
        (dec.scratch.shortcut_in, None),
    )
    dec.blocks = (
        _PreparedBlock(
            spec=spec,
            mixer=_StubGDP(),
            gdp_layer_idx=0,
            mixer_emit_mxfp8=False,
            mixer_write_ffn_read=_mixer_write,  # type: ignore[arg-type]
            dense_ffn=None,
            dense_ffn_all_reduce=None,
            moe=moe_layer,
            ffn_emit_mxfp8=False,
            routed_task=_FakeSideTask() if stream_overlap else None,  # type: ignore[arg-type]
            end_write_next_read=_end_write,  # type: ignore[arg-type]
            next_emit_mixer_mxfp8=False,
            next_has_shortcut=False,
            steering=steering,
        ),
    )

    dec.forward_embeddings(torch.zeros((tokens, hidden), dtype=torch.bfloat16))

    # Exactly one collective call per MoE block, strictly after both local branches (and after side_join).
    call_records = [r for r in ar_records if r["kind"] == "call"]
    assert len(call_records) == 1
    if stream_overlap:
        assert order_log == ["side_launch", "routed_local", "mixer", "shared_local", "side_join", "combined_ar", "routed_up"]
    else:
        assert order_log == ["routed_local", "mixer", "shared_local", "combined_ar", "routed_up"]

    # Reference outputs with identical reduction and optional steering.
    expected_shared = (peer_shared[0].float() + peer_shared[1].float()).to(torch.bfloat16)
    reduced_latent = (peer_expert[0].float() + peer_expert[1].float()).to(torch.bfloat16)
    inv_rms = torch.rsqrt(reduced_latent.float().square().mean(dim=-1, keepdim=True) + 1e-5)
    normed = (reduced_latent.float() * inv_rms).to(torch.bfloat16)
    expected_routed = (normed.float() @ up_weight.float().T).to(torch.bfloat16)
    if with_steering:
        assert steering is not None and meta.steering_scale is not None
        expected_routed = _steer_residual_update(expected_routed, steering, meta.steering_scale)
        expected_shared = _steer_residual_update(expected_shared, steering, meta.steering_scale)

    assert torch.equal(captured["end_update"], expected_routed)
    assert torch.equal(captured["end_extra"], expected_shared)


# ---------------------------------------------------------------------------
# 4. _collective_runtimes sizing across Nano/Flash, TP2/TP4/TP8, PCIe + RoCE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "dim", "d_lat"),
    [
        ("nano", 3072, 768),
        ("flash", 5632, 1536),
    ],
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("prefill_chunk", [512, 4096])
def test_collective_runtimes_covers_coalesced_moe_bytes_and_alignments(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    dim: int,
    d_lat: int,
    world_size: int,
    prefill_chunk: int,
) -> None:
    """Oneshot, DMA, tiered-offload, and RoCE runtimes cover M * (dim + d_lat) BF16 payloads."""
    del variant

    # Verify transport alignment invariants for Nano (3840) and Flash (7168).
    combined_width = dim + d_lat
    for m in (1, 8, 32, 256, 512, 1024, 4096):
        numel = m * combined_width
        nbytes = numel * 2
        assert nbytes % 16 == 0, "PCIe oneshot/twoshot/RoCE require 16-byte packs"
        if m >= DMA_PREFILL_TOKENS:
            assert numel % (world_size * 8) == 0, "DmaAllReduce requires world_size * 8 elements"
            assert (numel // world_size) % 128 == 0, "Compressed DMA requires 128-element shards"

    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=prefill_chunk,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
        speculation=None,
    )
    cfg = m5_bootstrap.PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    slots = cfg.request_capacity
    sample_rows = m5_bootstrap._sample_rows(cfg, slots)
    model_cfg = SimpleNamespace(
        dim=dim,
        unemb_logits_in_fp32=True,
        moe=SimpleNamespace(expert_latent_dim=d_lat),
    )

    # 1) Single-host PCIe (oneshot + optional prefill DMA)
    oneshot_calls: list[dict[str, object]] = []
    dma_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_reduce_runtime",
        lambda _g, _d, **kw: oneshot_calls.append(kw) or SimpleNamespace(kind="oneshot"),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda _g, _d, **kw: dma_calls.append(kw) or (None if kw["async_transfer_enabled"] else SimpleNamespace(kind="dma")),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _g, _d, **kw: SimpleNamespace(kind="gather"),
    )

    m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=world_size,
        group=object(),
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
    )

    oneshot_bytes = int(oneshot_calls[0]["max_tokens"]) * dim * 2
    assert oneshot_bytes % 16 == 0
    for cap in (*cfg.prefill_capacities, sample_rows):
        needed_bytes = cap * combined_width * 2
        if prefill_chunk >= DMA_PREFILL_TOKENS and cap >= DMA_PREFILL_TOKENS:
            dma_bytes = int(dma_calls[0]["max_tokens"]) * dim * 2
            assert dma_bytes >= needed_bytes
        else:
            assert oneshot_bytes >= needed_bytes

    # 2) Multi-host RoCE
    roce_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        m5_bootstrap,
        "create_roce_runtime",
        lambda _g, _d, **kw: roce_calls.append(kw) or SimpleNamespace(kind="roce"),
    )
    m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=slots,
        world_size=world_size,
        group=object(),
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=None,
    )
    roce_oneshot_bytes = int(roce_calls[0]["max_tokens"]) * dim * 2
    roce_pipe_bytes = int(roce_calls[0]["pipe_tokens"]) * dim * 2
    assert roce_oneshot_bytes % 16 == 0 and roce_pipe_bytes % 16 == 0
    assert roce_pipe_bytes >= max(prefill_chunk, sample_rows) * combined_width * 2
    small_caps = [cap for cap in cfg.prefill_capacities if cap < DMA_PREFILL_TOKENS]
    if small_caps:
        assert roce_oneshot_bytes >= max(*small_caps, sample_rows) * combined_width * 2

    # 3) Tiered offload (DMA suppressed -> oneshot covers full coalesced prefill chunk)
    if prefill_chunk >= DMA_PREFILL_TOKENS:
        offload_oneshot_calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            m5_bootstrap,
            "create_all_reduce_runtime",
            lambda _g, _d, **kw: offload_oneshot_calls.append(kw) or SimpleNamespace(kind="oneshot"),
        )
        offload_cfg = m5_bootstrap.PreparationConfig(
            parameters=replace(
                params,
                tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True, offload_only=True),
            ),
            devices=tuple(range(world_size)),
        )
        m5_bootstrap._collective_runtimes(
            offload_cfg,
            model_cfg,
            slots=offload_cfg.request_capacity,
            world_size=world_size,
            group=object(),
            device=torch.device("cpu"),
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage=object()),
        )
        offload_oneshot_bytes = int(offload_oneshot_calls[0]["max_tokens"]) * dim * 2
        assert offload_oneshot_bytes >= prefill_chunk * combined_width * 2


def test_collective_runtimes_covers_coalesced_packed_and_mixed_prefill_shapes_cpu(monkeypatch) -> None:
    """Packed and mixed prefill graphs route to coalesced-sized one-shot and DMA collectives."""
    from hyperflare_recipes.components.mixed_batch import mixed_token_capacity
    from hyperflare_recipes.parameters import PackedPrefillParameters
    from ignition.parameters import MixedPrefillParameters

    dim, d_lat = 3072, 768
    combined_width = dim + d_lat
    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=1024,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
        packed_prefill=PackedPrefillParameters(enabled=True),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg = m5_bootstrap.PreparationConfig(parameters=params, devices=(0, 1))
    assert cfg.packed_prefill_shapes
    assert cfg.mixed_shapes
    assert cfg.mixed_max_tokens > cfg.prefill_chunk_size
    model_cfg = SimpleNamespace(
        dim=dim,
        unemb_logits_in_fp32=True,
        moe=SimpleNamespace(expert_latent_dim=d_lat),
    )

    oneshot_calls: list[dict[str, object]] = []
    dma_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_reduce_runtime",
        lambda _g, _d, **kw: oneshot_calls.append(kw) or SimpleNamespace(kind="oneshot"),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda _g, _d, **kw: dma_calls.append(kw) or SimpleNamespace(kind="dma"),
    )
    monkeypatch.setattr(
        m5_bootstrap,
        "create_all_gather_runtime",
        lambda _g, _d, **kw: SimpleNamespace(kind="gather"),
    )

    collective, prefill_collective, _, _ = m5_bootstrap._collective_runtimes(
        cfg,
        model_cfg,
        slots=cfg.request_capacity,
        world_size=2,
        group=object(),
        device=torch.device("cpu"),
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
    )

    oneshot_bytes = int(oneshot_calls[0]["max_tokens"]) * dim * 2
    dma_bytes = int(dma_calls[0]["max_tokens"]) * dim * 2
    all_shapes = [
        *(packed for _, _, packed in cfg.packed_prefill_shapes),
        *(mixed_token_capacity(b, w, p_cap) for _, b, w, p_cap in cfg.mixed_shapes),
    ]
    assert any(t < DMA_PREFILL_TOKENS for t in all_shapes)
    assert any(t >= DMA_PREFILL_TOKENS for t in all_shapes)
    for tokens in all_shapes:
        routed = m5_bootstrap._prefill_collective_runtime(tokens, collective, prefill_collective)
        needed_bytes = tokens * combined_width * 2
        if routed is prefill_collective:
            assert dma_bytes >= needed_bytes
        else:
            assert oneshot_bytes >= needed_bytes
