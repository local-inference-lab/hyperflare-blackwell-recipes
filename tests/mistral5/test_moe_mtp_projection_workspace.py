# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU tests verifying Mistral 5 MoE/MTP routed down/up use prepare_projection and workspace."""

from __future__ import annotations

from types import SimpleNamespace

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8
import pytest
import torch

from hyperflare_recipes.components import linear, moe
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5 import mtp as m5_mtp
from hyperflare_recipes.recipes.mistral5.bootstrap import _moe_workspace_required_bytes
from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights, UngatedMLPWeights
from ignition.preparation.scratch import ScratchArena


def _fake_mxfp8_weight(out_features: int, in_features: int) -> MXFP8LinearWeight:
    v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(out_features, in_features)
    packed = mxfp8.MXFP8Rows(
        values=torch.zeros(v_shape, dtype=torch.float8_e4m3fn),
        scale_rows=torch.full(r_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        scale_mma=torch.full(m_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    )
    weight = object.__new__(MXFP8LinearWeight)
    object.__setattr__(weight, "weight", packed)
    object.__setattr__(weight, "in_features", in_features)
    object.__setattr__(weight, "padded_in_features", in_features)
    object.__setattr__(weight, "out_features", out_features)
    return weight


class _FakeQuantizedProjection:
    def __init__(self, source, weight, output, *, session, name, workspace=None, activation_mode="quantized", **kw):
        self.source = source
        self.weight = weight
        self.output = output
        self.name = name
        self.workspace = workspace
        self.activation_mode = activation_mode
        self.plan = SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=4096))

    def functional(self, **kw):
        return None


class _FakeUnquantizedProjection:
    def __init__(self, source, weight, output, *, session, name, bias=None, **kw):
        self.source = source
        self.weight = weight
        self.output = output
        self.name = name
        self.bias = bias

    def functional(self, **kw):
        return None


@pytest.mark.parametrize("use_mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_latent_moe_dispatches_routed_down_up_via_prepare_projection(monkeypatch, use_mxfp8: bool) -> None:
    monkeypatch.setattr(linear, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(linear, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "PreparedRouter", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_moe, "PreparedRMSNorm", lambda *a, **kw: SimpleNamespace(functional=lambda: SimpleNamespace()))
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_execution",
        lambda *, capacity, **kw: SimpleNamespace(
            capacity=capacity,
            request=lambda **rkw: SimpleNamespace(**rkw),
            scratch_specs=lambda: (),
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=1024),
        ),
    )
    monkeypatch.setattr(moe, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, cb, **kw: None)
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)

    dim, latent = 128, 128
    down_w = _fake_mxfp8_weight(latent, dim) if use_mxfp8 else torch.zeros((latent, dim), dtype=torch.bfloat16)
    up_w = _fake_mxfp8_weight(dim, latent) if use_mxfp8 else torch.zeros((dim, latent), dtype=torch.bfloat16)
    moe_cfg = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=latent,
        shared_intermediate_dim=128,
        routed_scale=1.0,
        renorm_strategy="NORMALIZED_SIGMOID",
        router_bias_space="score",
        expert_latent_rms_norm=True,
    )
    experts = SimpleNamespace(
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
    weights = LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=None,
        gate=torch.zeros((8, dim), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=down_w,
        routed_expert_norm=torch.ones((latent,), dtype=torch.bfloat16),
        routed_expert_up_proj=up_w,
        experts=experts,
        shared_experts=UngatedMLPWeights(
            w1=torch.zeros((128, dim), dtype=torch.bfloat16),
            w2=torch.zeros((dim, 128), dtype=torch.bfloat16),
        ),
    )
    scratch = m5_moe.LatentMoEScratch.allocate(4, dim, moe_cfg, "cpu", world_size=1)
    src = torch.zeros((4, dim), dtype=torch.bfloat16)
    routed_ws = ScratchArena("cpu")
    shared_ws = ScratchArena("cpu")

    layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch,
        session=SimpleNamespace(),
        name="block3.moe",
        routed_workspace=routed_ws,
        shared_workspace=shared_ws,
        activation_mode="fp8",
    )
    expected_cls = _FakeQuantizedProjection if use_mxfp8 else _FakeUnquantizedProjection
    assert isinstance(layer.proj_down, expected_cls)
    assert isinstance(layer.proj_up, expected_cls)
    if use_mxfp8:
        assert layer.proj_down.workspace is routed_ws
        assert layer.proj_up.workspace is routed_ws
        assert layer.proj_down.activation_mode == "fp8"
        assert layer.proj_up.activation_mode == "fp8"

        # _moe_workspace_required_bytes also accounts for proj_down / proj_up plans.
        fake_decoder = SimpleNamespace(stream_overlap=True, blocks=(SimpleNamespace(moe=layer),))
        assert _moe_workspace_required_bytes((fake_decoder,)) == 4096


@pytest.mark.parametrize("use_mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_mtp_lane_dispatches_routed_down_up_via_prepare_projection(monkeypatch, use_mxfp8: bool) -> None:
    monkeypatch.setattr(linear, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(linear, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(m5_mtp, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(m5_mtp, "PreparedUngatedMLP", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None))
    monkeypatch.setattr(m5_mtp, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(functional=lambda **f: None, _is_tiered_routed_experts=False))

    # Stub _MTPCacheWriteLane.__init__ to exercise _MTPLane's projection wiring cleanly without CUDA.
    def fake_cache_write_init(self, *, rows, config, **kw):
        dim = config.dim
        self.rows = rows
        self.normed = torch.zeros((rows, dim), dtype=torch.bfloat16)
        self.residual = torch.zeros((rows, dim), dtype=torch.bfloat16)
        self.qkv = torch.zeros((rows, 128 + 128), dtype=torch.bfloat16)
        self._use_disjoint_reduce = False
        self.all_reduce = None
        self.global_kv_tap = None

    monkeypatch.setattr(m5_mtp._MTPCacheWriteLane, "__init__", fake_cache_write_init)
    monkeypatch.setattr(m5_mtp, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=lambda *ca, **ckw: None))

    dim, latent = 128, 128
    down_w = _fake_mxfp8_weight(latent, dim) if use_mxfp8 else torch.zeros((latent, dim), dtype=torch.bfloat16)
    up_w = _fake_mxfp8_weight(dim, latent) if use_mxfp8 else torch.zeros((dim, latent), dtype=torch.bfloat16)
    moe_cfg = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=latent,
        shared_intermediate_dim=128,
        routed_scale=1.0,
        renorm_strategy="NORMALIZED_SIGMOID",
        router_bias_space="score",
        expert_latent_rms_norm=True,
    )
    cfg = SimpleNamespace(
        dim=dim,
        head_dim=64,
        n_heads=2,
        norm_eps=1e-5,
        moe=moe_cfg,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        squared_relu_tanh_clamp_scale=16.0,
    )
    mtp_cfg = SimpleNamespace(shortcut_moe=False, is_moe=True)
    dsa_cfg = SimpleNamespace(n_heads=2, head_dim=64, topk=4)
    ffn = LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=None,
        gate=torch.zeros((8, dim), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=down_w,
        routed_expert_norm=torch.ones((latent,), dtype=torch.bfloat16),
        routed_expert_up_proj=up_w,
        experts=SimpleNamespace(),
        shared_experts=UngatedMLPWeights(
            w1=torch.zeros((128, dim), dtype=torch.bfloat16),
            w2=torch.zeros((dim, 128), dtype=torch.bfloat16),
        ),
    )
    weights = SimpleNamespace(
        attention=SimpleNamespace(local_q_heads=2, q_size=128, wo=torch.zeros((dim, 128), dtype=torch.bfloat16), indexer=None),
        ffn=ffn,
        ffn_norm=torch.ones((dim,), dtype=torch.bfloat16),
        routed_expert_norm=torch.ones((latent,), dtype=torch.bfloat16),
        global_kv_tap=None,
        mtp_linear=torch.zeros((dim, 2 * dim), dtype=torch.bfloat16),
        norm=torch.ones((dim,), dtype=torch.bfloat16),
        attention_norm=torch.ones((dim,), dtype=torch.bfloat16),
    )
    pool = object.__new__(m5_mtp.LocalMTPPool)
    object.__setattr__(pool, "local_k", torch.zeros((2, 16, 64), dtype=torch.bfloat16))
    object.__setattr__(pool, "local_v", torch.zeros((2, 16, 64), dtype=torch.bfloat16))
    object.__setattr__(pool, "window_size", 16)
    lane_ws = ScratchArena("cpu")

    monkeypatch.setattr(m5_mtp, "w2_weight_supports_fused_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_mtp, "uses_quantized_dense_activation", lambda *a, **kw: False)

    try:
        lane = m5_mtp._MTPLane(
            rows=4,
            mode="decode",
            max_pages=2,
            config=cfg,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            weights=weights,
            prepared_experts=SimpleNamespace(),
            tok_embeddings=torch.zeros((16, dim), dtype=torch.bfloat16),
            lm_head=None,
            pool=pool,
            shard=TensorParallelShard(0, 1),
            session=SimpleNamespace(),
            workspace=lane_ws,
            all_reduce=None,
            activation_mode="fp8",
            name="mtp.decode4",
        )
    except (AttributeError, TypeError, AssertionError, RuntimeError):
        pytest.fail("Unexpected _MTPLane initialization error before checking routed projections")

    expected_cls = _FakeQuantizedProjection if use_mxfp8 else _FakeUnquantizedProjection
    assert isinstance(lane.down_proj, expected_cls)
    assert isinstance(lane.up_proj, expected_cls)
    if use_mxfp8:
        assert lane.down_proj.workspace is lane_ws
        assert lane.up_proj.workspace is lane_ws
        assert lane.down_proj.activation_mode == "fp8"
        assert lane.up_proj.activation_mode == "fp8"
