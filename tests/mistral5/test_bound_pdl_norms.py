# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for Mistral 5 bound PDL wiring, tiling, and norm paths."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import gdp as m5_gdp
from hyperflare_recipes.recipes.mistral5 import mlp as m5_mlp
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5 import wide_residual as m5_wide
from hyperflare_recipes.recipes.mistral5.config import FusedBlockSpec, GDPConfig


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (1024, 1024),
        (2048, 1024),
        (4096, 1024),
        (512, 512),
        (1536, 512),
        (256, 256),
        (1792, 256),
        (2816, 256),
        (384, 128),
        (128, 128),
    ],
)
def test_mxfp8_block_cols_ladder_includes_256(width: int, expected: int) -> None:
    """_mxfp8_block_cols selects 256 for Flash TP4 shared (1792) and TP8 dense (2816)."""
    assert m5_mlp._mxfp8_block_cols(width) == expected


@pytest.mark.parametrize(
    ("num_elements", "expected_block", "expected_warps"),
    [
        (128, 256, 2),
        (4096, 256, 2),
        (16384, 256, 2),
        (16385, 1024, 4),
        (65536, 1024, 4),
    ],
)
def test_clamped_relu2_launch_config_scales_for_small_m(
    num_elements: int, expected_block: int, expected_warps: int
) -> None:
    """_clamped_relu2_launch_config uses 256-element / 2-warp tiles up to 16384 elements."""
    assert m5_mlp._clamped_relu2_launch_config(num_elements) == (expected_block, expected_warps)


@pytest.mark.parametrize("pdl_supported", [False, True])
def test_prepared_wide_write_dual_read_wires_pdl_and_scale_rows_flag(monkeypatch, pdl_supported: bool) -> None:
    """PreparedWideWriteDualRead propagates WRITE_SCALE_ROWS, ENABLE_PDL, and launch_pdl."""
    seen: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_prepare_triton(_kernel, args, _grid, **options):
        seen.append((tuple(args), dict(options)))
        return SimpleNamespace(compiled=object())

    monkeypatch.setattr(m5_wide, "prepare_triton", fake_prepare_triton)
    monkeypatch.setattr(m5_wide, "supports_triton_pdl", lambda _dev: pdl_supported)

    streams = torch.zeros((4, 3, 128), dtype=torch.bfloat16)
    update = torch.zeros((4, 128), dtype=torch.bfloat16)
    logits = torch.zeros((3,), dtype=torch.float32)
    weight = torch.ones((128,), dtype=torch.bfloat16)

    pw = m5_wide.PreparedWideWriteDualRead(
        streams,
        logits,
        weight,
        update=update,
        write_logit=logits,
        retention_logit=logits,
        emit_mxfp8_1=True,
        write_scale_rows=False,
    )
    warm_args, warm_opts = seen[-1]
    assert warm_args[17] is not streams
    assert warm_args[17].shape == streams.shape
    assert pw.options["WRITE_SCALE_ROWS"] is False
    assert pw.options["ENABLE_PDL"] is pdl_supported
    assert warm_opts["WRITE_SCALE_ROWS"] is False
    assert warm_opts["ENABLE_PDL"] is pdl_supported
    if pdl_supported:
        assert pw.options["launch_pdl"] is True
        assert warm_opts["launch_pdl"] is True
    else:
        assert "launch_pdl" not in pw.options
        assert "launch_pdl" not in warm_opts


@pytest.mark.parametrize("pdl_supported", [False, True])
def test_decoder_wires_write_scale_rows_false_and_pdl_options(
    monkeypatch, pdl_supported: bool
) -> None:
    """PreparedMistral5Decoder disables scale_rows writes on all transitions, keeps full stream stores, and gates PDL."""
    from ignition.preparation.scratch import ScratchArena

    tokens = 4
    dim = 128
    block_specs = (
        FusedBlockSpec(
            block_idx=0,
            mixer_sublayer_idx=0,
            ffn_sublayer_idx=1,
            ffn_weight_layer_idx=1,
            mixer_type="gdp",
            ffn_type="dense_ffn",
            use_sparse=False,
            has_indexer=False,
            has_shortcut_moe=False,
        ),
        FusedBlockSpec(
            block_idx=1,
            mixer_sublayer_idx=2,
            ffn_sublayer_idx=3,
            ffn_weight_layer_idx=2,
            mixer_type="gdp",
            ffn_type="moe",
            use_sparse=False,
            has_indexer=False,
            has_shortcut_moe=True,
        ),
        FusedBlockSpec(
            block_idx=2,
            mixer_sublayer_idx=4,
            ffn_sublayer_idx=None,
            ffn_weight_layer_idx=None,
            mixer_type="sparse_mqa",
            ffn_type="none",
            use_sparse=True,
            has_indexer=True,
            has_shortcut_moe=False,
        ),
    )
    cfg = SimpleNamespace(
        dim=dim,
        hidden_dim=256,
        vocab_size=256,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="silu",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=3,
        ),
        dsa=SimpleNamespace(),
        moe=SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            expert_latent_dim=32,
            shared_intermediate_dim=128,
            routed_scale=1.0,
            renorm_strategy="NORMALIZED_SIGMOID",
            router_bias_space="score",
            expert_latent_rms_norm=True,
        ),
        blocks=block_specs,
    )

    wide_calls: list[dict[str, object]] = []
    triton_calls: list[tuple[object, dict[str, object]]] = []

    def fake_wide(*args, **kwargs):
        wide_calls.append(dict(kwargs))
        return SimpleNamespace(**kwargs)

    def fake_prepare_triton(kernel, _args, _grid, **options):
        triton_calls.append((kernel, dict(options)))
        return SimpleNamespace(compiled=object())

    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", fake_wide)
    monkeypatch.setattr(m5_decoder, "prepare_triton", fake_prepare_triton)
    monkeypatch.setattr(m5_decoder, "supports_triton_pdl", lambda _dev: pdl_supported)
    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedGDP", lambda *a, **kw: SimpleNamespace(recurrent_plan=None))
    monkeypatch.setattr(m5_decoder, "PreparedSparseMQA", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedUngatedMLP", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedLatentMoE", lambda *a, **kw: SimpleNamespace(has_routed_collective=False))
    monkeypatch.setattr(m5_decoder, "PreparedVocabularyProjection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_mxfp8_inputs", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_tiered_moe", lambda *a, **kw: False)

    z3 = torch.zeros((3,), dtype=torch.float32)
    zn = torch.ones((dim,), dtype=torch.bfloat16)
    conn = SimpleNamespace(read_logit=z3, write_logit=z3, retention_logit=z3)
    blocks = []
    for spec in cfg.blocks:
        mixer = SimpleNamespace(
            wqkv_gate=torch.zeros((1, 1), dtype=torch.bfloat16),
            wo=torch.zeros((1, 1), dtype=torch.bfloat16),
            qkv_proj=torch.zeros((1, 1), dtype=torch.bfloat16),
        )
        ffn = (
            SimpleNamespace(
                w1=torch.zeros((1, 1), dtype=torch.bfloat16),
                w2=torch.zeros((1, 1), dtype=torch.bfloat16),
                shortcut_read_logit=z3,
                shortcut_norm=zn,
                shared_experts=SimpleNamespace(
                    w1=torch.zeros((1, 1), dtype=torch.bfloat16),
                    w2=torch.zeros((1, 1), dtype=torch.bfloat16),
                ),
                experts=SimpleNamespace(),
            )
            if spec.has_ffn
            else None
        )
        if spec.is_moe:
            from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights

            ffn = object.__new__(LatentMoEWeights)
            object.__setattr__(ffn, "shortcut_read_logit", z3)
            object.__setattr__(ffn, "shortcut_norm", zn)
            object.__setattr__(
                ffn,
                "shared_experts",
                SimpleNamespace(
                    w1=torch.zeros((1, 1), dtype=torch.bfloat16),
                    w2=torch.zeros((1, 1), dtype=torch.bfloat16),
                ),
            )
        blocks.append(
            SimpleNamespace(
                spec=spec,
                mixer=mixer,
                attention_connection=conn,
                attention_norm=zn,
                ffn=ffn,
                ffn_connection=conn if spec.has_ffn else None,
                ffn_norm=zn if spec.has_ffn else None,
            )
        )

    weights = SimpleNamespace(
        config=cfg,
        shard=SimpleNamespace(world_size=1),
        blocks=tuple(blocks),
        embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        lm_head=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        readout_logit=z3,
        norm=zn,
        steering=None,
    )
    pool = SimpleNamespace(
        gdp=lambda _idx: SimpleNamespace(),
        sparse_mqa=lambda _idx: SimpleNamespace(),
        gdp_recurrent_address_tables=lambda **_kw: (
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
        ),
        include_donor_indices=False,
    )
    metadata = m5_decoder.Mistral5Metadata.allocate(
        tokens, max_seqs=1, max_pages_per_seq=2, device="cpu", logit_rows=1
    )
    zero_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16)
    stub_scratch = SimpleNamespace(
        embed_out=zero_hidden,
        streams=torch.zeros((tokens, 3, dim), dtype=torch.bfloat16),
        mixer_in=zero_hidden,
        mixer_mx=None,
        shortcut_in=zero_hidden,
        ffn_in=zero_hidden,
        ffn_mx=None,
        final_hidden=zero_hidden,
        selected_hidden=torch.zeros((1, dim), dtype=torch.bfloat16),
        gdp=SimpleNamespace(reduced_output=zero_hidden),
        sparse_mqa=SimpleNamespace(reduced_output=zero_hidden),
        dense_ffn=SimpleNamespace(projected=zero_hidden, intermediate=zero_hidden, output=zero_hidden, w2_mx=None),
        reduced_dense_ffn=zero_hidden,
        moe=SimpleNamespace(routed_output=zero_hidden, reduced_shared_output=zero_hidden),
        local_logits=None,
        logits=None,
    )
    ws = ScratchArena("cpu")
    dec = m5_decoder.PreparedMistral5Decoder(
        weights,
        pool,
        metadata,
        mode="decode",
        session=SimpleNamespace(),
        workspace=ws,
        scratch=stub_scratch,
        stream_overlap=False,
        compute_logits=False,
    )

    # Every PreparedWideWriteDualRead call skips dead scale_rows stores.
    assert wide_calls
    assert all(call.get("write_scale_rows") is False for call in wide_calls)
    assert len(dec.blocks) == len(cfg.blocks)

    # _expand_embedding_kernel and _gather_rows_bf16_kernel gate ENABLE_PDL / launch_pdl on supports_triton_pdl.
    assert len(triton_calls) == 2
    for _kernel, opts in triton_calls:
        assert opts["ENABLE_PDL"] is pdl_supported
        if pdl_supported:
            assert opts["launch_pdl"] is True
        else:
            assert "launch_pdl" not in opts


@pytest.mark.parametrize("width", [1792, 2816])
@pytest.mark.parametrize("pdl_supported", [False, True])
def test_prepared_ungated_mlp_wires_rhs_prefetch_block_cols_and_pdl(
    monkeypatch, width: int, pdl_supported: bool
) -> None:
    """PreparedUngatedMLP wires rhs_prefetch_ready on MXFP8 w1/w2, BLOCK_COLS=256, WRITE_SCALE_ROWS=False, and PDL."""
    qproj_calls: list[dict[str, object]] = []
    triton_calls: list[dict[str, object]] = []

    class _FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            qproj_calls.append(dict(kwargs))

    monkeypatch.setattr(m5_mlp, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(m5_mlp, "w2_weight_supports_fused_mxfp8", lambda _w, _d, _width: True)
    monkeypatch.setattr(m5_mlp, "uses_quantized_dense_activation", lambda *_a, **_kw: True)
    monkeypatch.setattr(m5_mlp, "supports_triton_pdl", lambda _dev: pdl_supported)
    monkeypatch.setattr(
        m5_mlp,
        "prepare_triton",
        lambda _k, _a, _g, **opts: (triton_calls.append(dict(opts)), SimpleNamespace(compiled=object()))[1],
    )

    tokens, hidden = 32, 256
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    proj = torch.zeros((tokens, width), dtype=torch.bfloat16)
    out = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    fake_w = SimpleNamespace(name="mxfp8_weight")
    fake_encoded = SimpleNamespace(name="preencoded_w1")
    fake_w2_mx = SimpleNamespace(
        values=torch.zeros((tokens, width), dtype=torch.float8_e4m3fn),
        scale_rows=torch.zeros((1, tokens, width // 32), dtype=torch.uint8),
        scale_mma=torch.zeros((1,), dtype=torch.uint8),
        as_mxfp8_rows=lambda: SimpleNamespace(name="w2_mx_rows"),
    )

    mlp = m5_mlp.PreparedUngatedMLP(
        src,
        fake_w,
        fake_w,
        proj,
        None,
        out,
        session=SimpleNamespace(),
        name="block0.ffn",
        workspace=SimpleNamespace(),
        encoded=fake_encoded,
        w2_mx=fake_w2_mx,
    )
    assert len(qproj_calls) == 2
    assert qproj_calls[0]["name"] == "block0.ffn.w1"
    assert qproj_calls[0]["rhs_prefetch_ready"] is True
    assert qproj_calls[1]["name"] == "block0.ffn.w2"
    assert qproj_calls[1]["rhs_prefetch_ready"] is True

    assert mlp._fused_options["BLOCK_COLS"] == 256
    assert mlp._fused_options["WRITE_SCALE_ROWS"] is False
    assert mlp._fused_options["ENABLE_PDL"] is pdl_supported
    if pdl_supported:
        assert mlp._fused_options["launch_pdl"] is True
    else:
        assert "launch_pdl" not in mlp._fused_options

    # Without preencoded w1, w1 must keep rhs_prefetch_ready=False.
    qproj_calls.clear()
    m5_mlp.PreparedUngatedMLP(
        src,
        fake_w,
        fake_w,
        proj,
        None,
        out,
        session=SimpleNamespace(),
        name="block0.ffn_nopre",
        workspace=SimpleNamespace(),
        encoded=None,
        w2_mx=fake_w2_mx,
    )
    assert qproj_calls[0]["rhs_prefetch_ready"] is False
    assert qproj_calls[1]["rhs_prefetch_ready"] is True

    # Overlapped MoE shared experts opt out via enable_pdl=False (disabling both launch_pdl and rhs_prefetch_ready).
    qproj_calls.clear()
    mlp_nopdl = m5_mlp.PreparedUngatedMLP(
        src,
        fake_w,
        fake_w,
        proj,
        None,
        out,
        session=SimpleNamespace(),
        name="block0.shared_overlap",
        workspace=SimpleNamespace(),
        encoded=fake_encoded,
        w2_mx=fake_w2_mx,
        enable_pdl=False,
    )
    assert qproj_calls[0]["rhs_prefetch_ready"] is False
    assert qproj_calls[1]["rhs_prefetch_ready"] is False
    assert mlp_nopdl._fused_options["ENABLE_PDL"] is False
    assert "launch_pdl" not in mlp_nopdl._fused_options


def test_prepared_ungated_mlp_unfused_small_m_uses_256_block_and_2_warps(monkeypatch) -> None:
    """Unfused PreparedUngatedMLP selects BLOCK_SIZE=256 and num_warps=2 for small element counts."""
    monkeypatch.setattr(m5_mlp, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_mlp, "supports_triton_pdl", lambda _dev: True)

    src = torch.zeros((2, 128), dtype=torch.bfloat16)
    proj = torch.zeros((2, 512), dtype=torch.bfloat16)
    inter = torch.zeros_like(proj)
    out = torch.zeros_like(src)
    w1 = torch.zeros((512, 128), dtype=torch.bfloat16)
    w2 = torch.zeros((128, 512), dtype=torch.bfloat16)

    mlp = m5_mlp.PreparedUngatedMLP(
        src, w1, w2, proj, inter, out, session=SimpleNamespace(), name="small_bf16", workspace=None
    )
    assert mlp._act_block == 256
    assert mlp._act_options["BLOCK_SIZE"] == 256
    assert mlp._act_options["num_warps"] == 2
    assert mlp._act_options["ENABLE_PDL"] is True
    assert mlp._act_options["launch_pdl"] is True


def test_prepared_latent_moe_uses_prepared_rmsnorm_and_rebinds_on_functional(monkeypatch) -> None:
    """PreparedLatentMoE wires PreparedRMSNorm for routed_norm and rebinds it on functional()."""
    from hyperflare_recipes.components import moe as comp_moe

    rmsnorm_calls: list[dict[str, object]] = []
    functional_norm = SimpleNamespace(tag="functional_rms_norm")

    def fake_rms_norm(source, weight, output, **kwargs):
        rmsnorm_calls.append(dict(kwargs))

        def _functional():
            return functional_norm

        return SimpleNamespace(functional=_functional)

    monkeypatch.setattr(comp_moe.fused_moe, "plan_execution", lambda **_kw: SimpleNamespace(
        request=lambda **kw: SimpleNamespace(**kw), scratch_specs=lambda: (),
    ))
    monkeypatch.setattr(comp_moe, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(comp_moe, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(comp_moe, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(m5_moe, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace(functional=lambda **_f: None))
    monkeypatch.setattr(m5_moe, "prepare_projection", lambda *a, **kw: SimpleNamespace(functional=lambda **_f: None))
    monkeypatch.setattr(m5_moe, "PreparedRouter", lambda *a, **kw: SimpleNamespace(functional=lambda **_f: None))
    shared_mlp_calls: list[dict[str, object]] = []
    monkeypatch.setattr(m5_moe, "PreparedRMSNorm", fake_rms_norm)
    monkeypatch.setattr(
        m5_moe,
        "PreparedUngatedMLP",
        lambda *a, **kw: (shared_mlp_calls.append(dict(kw)), SimpleNamespace(functional=lambda **_f: None))[1],
    )

    moe_cfg = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=16,
        shared_intermediate_dim=32,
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
    weights = SimpleNamespace(
        gate=torch.zeros((8, 32), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=torch.zeros((16, 32), dtype=torch.bfloat16),
        routed_expert_up_proj=torch.zeros((32, 16), dtype=torch.bfloat16),
        routed_expert_norm=torch.ones((16,), dtype=torch.bfloat16),
        experts=experts,
        shared_experts=SimpleNamespace(
            w1=torch.zeros((32, 32), dtype=torch.bfloat16),
            w2=torch.zeros((32, 32), dtype=torch.bfloat16),
        ),
    )
    scratch = m5_moe.LatentMoEScratch.allocate(4, 32, moe_cfg, "cpu")
    src = torch.zeros((4, 32), dtype=torch.bfloat16)
    session = SimpleNamespace()
    layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch,
        session=session,
        name="block3.moe",
        routed_workspace=None,
        shared_workspace=None,
        norm_eps=1e-5,
    )
    assert len(rmsnorm_calls) == 1
    assert rmsnorm_calls[0]["eps"] == 1e-5
    assert rmsnorm_calls[0]["name"] == "block3.moe.routed_norm"
    assert shared_mlp_calls[-1]["enable_pdl"] is True

    layer.functional(session=session)
    assert layer.routed_norm is functional_norm

    # Overlapped Shortcut MoE uses distinct routed and shared workspaces and disables shared_mlp PDL.
    m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch,
        session=session,
        name="block3.moe_overlap",
        routed_workspace=SimpleNamespace(tag="routed_ws"),
        shared_workspace=SimpleNamespace(tag="shared_ws"),
        norm_eps=1e-5,
    )
    assert shared_mlp_calls[-1]["enable_pdl"] is False


def test_prepared_gdp_wires_rhs_prefetch_ready_on_mxfp8_wo(monkeypatch) -> None:
    """PreparedGDP passes rhs_prefetch_ready=True to QuantizedProjection for fused MXFP8 wo."""
    qproj_calls: list[dict[str, object]] = []

    class _FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            qproj_calls.append(dict(kwargs))

    class _FakeCudaTensor:
        """Minimal wrapper making a CPU tensor report is_cuda=True for constructor wiring checks."""

        def __init__(self, tensor: torch.Tensor):
            self._t = tensor

        @property
        def is_cuda(self) -> bool:
            return True

        def __getattr__(self, name: str):
            val = getattr(self._t, name)
            if callable(val):
                def _wrapped(*a, **kw):
                    res = val(*a, **kw)
                    return _FakeCudaTensor(res) if isinstance(res, torch.Tensor) else res
                return _wrapped
            return val

        def __getitem__(self, item):
            res = self._t[item]
            return _FakeCudaTensor(res) if isinstance(res, torch.Tensor) else res

    cfg = GDPConfig(
        n_qk_heads=6,
        n_v_heads=6,
        qk_head_dim=128,
        v_head_dim=64,
        conv_kernel_size=4,
        output_gate="silu",
        decay_activation="softplus",
        decay_lower_bound=None,
        num_householder=3,
    )
    tokens, dim = 32, 128
    q_dim = cfg.n_v_heads * cfg.qk_head_dim
    k_dim = cfg.n_v_heads * cfg.num_householder * cfg.qk_head_dim
    v_dim = cfg.n_v_heads * cfg.num_householder * cfg.v_head_dim
    conv_dim = q_dim + k_dim + v_dim
    output_dim = cfg.n_v_heads * cfg.v_head_dim

    monkeypatch.setattr(m5_gdp, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(m5_gdp, "prepare_projection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_gdp, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_gdp, "PreparedGatedRMSNorm", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_gdp, "prepare_sequence_binding", lambda *a, **kw: None)
    monkeypatch.setattr(m5_gdp, "_prepare_gdp_binding", lambda *a, **kw: None)
    monkeypatch.setattr(m5_gdp, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(m5_gdp, "should_emit_fused_mxfp8", lambda *_a, **_kw: True)
    monkeypatch.setattr(m5_gdp.short_conv, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(m5_gdp.short_conv, "invocation_from_tensors", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(m5_gdp.short_conv, "plan", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(m5_gdp.gdp_decode, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(m5_gdp.gdp_decode, "invocation_from_tensors", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(m5_gdp.gdp_decode, "plan", lambda *_a, **_kw: SimpleNamespace())

    weights = SimpleNamespace(
        local_heads=cfg.n_v_heads,
        q_dim=q_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        output_dim=output_dim,
        wqkv_gate=SimpleNamespace(name="wqkv"),
        w_decay_beta=torch.zeros((cfg.n_v_heads * (1 + cfg.num_householder), dim), dtype=torch.bfloat16),
        conv1d=torch.zeros((conv_dim, cfg.conv_kernel_size), dtype=torch.bfloat16),
        A_log=torch.zeros((cfg.n_v_heads,), dtype=torch.float32),
        dt_bias=torch.zeros((cfg.n_v_heads,), dtype=torch.float32),
        o_norm=torch.ones((output_dim,), dtype=torch.bfloat16),
        wo=SimpleNamespace(name="mxfp8_wo"),
    )
    scratch = SimpleNamespace(
        projected_qkv_gate=torch.zeros((tokens, conv_dim + output_dim), dtype=torch.bfloat16),
        projected_qkv=torch.zeros((tokens, conv_dim), dtype=torch.bfloat16),
        gate=torch.zeros((tokens, output_dim), dtype=torch.bfloat16),
        decay_beta=torch.zeros((tokens, cfg.n_v_heads * (1 + cfg.num_householder)), dtype=torch.float32),
        convolved_qkv=torch.zeros((tokens, conv_dim), dtype=torch.bfloat16),
        recurrence=torch.zeros((tokens, cfg.n_v_heads, cfg.v_head_dim), dtype=torch.bfloat16),
        gated=None,
        output=torch.zeros((tokens, dim), dtype=torch.bfloat16),
        reduced_output=torch.zeros((tokens, dim), dtype=torch.bfloat16),
        gated_mx=SimpleNamespace(as_mxfp8_rows=lambda: SimpleNamespace(name="gated_mx_rows")),
    )
    state = SimpleNamespace(
        conv_state=torch.zeros((2, conv_dim, cfg.conv_kernel_size - 1), dtype=torch.bfloat16),
        recurrent_state=torch.zeros((2, cfg.n_v_heads, cfg.v_head_dim, cfg.qk_head_dim), dtype=torch.float32),
    )
    metadata = m5_gdp.GDPMetadata.allocate(max_seqs=2, device="cpu")
    src = _FakeCudaTensor(torch.zeros((tokens, dim), dtype=torch.bfloat16))

    m5_gdp.PreparedGDP(
        weights,
        cfg,
        src,  # type: ignore[arg-type]
        scratch,  # type: ignore[arg-type]
        state,  # type: ignore[arg-type]
        metadata,
        mode="decode",
        session=SimpleNamespace(),  # type: ignore[arg-type]
        name="block0.gdp",
        workspace=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert len(qproj_calls) == 1
    assert qproj_calls[0]["name"] == "block0.gdp.wo"
    assert qproj_calls[0]["rhs_prefetch_ready"] is True


# ---------------------------------------------------------------------------
# CUDA parity tests (gated behind FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


_CUDA_SKIP = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


@_CUDA_SKIP
def test_wide_residual_pdl_write_scale_rows_parity_cuda() -> None:
    """PreparedWideWriteDualRead matches full stores when write_scale_rows=False and preserves updated streams."""
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    tokens, num_streams, hidden = 37, 3, 256
    streams = torch.randn((tokens, num_streams, hidden), dtype=torch.bfloat16, device=dev)
    update = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
    extra = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
    wl = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    retl = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    r1 = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    r2 = torch.randn((num_streams,), dtype=torch.float32, device=dev)
    w1 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)
    w2 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)

    ref = m5_wide.PreparedWideWriteDualRead(
        streams, r1, w1,
        update=update, extra_update=extra, write_logit=wl, retention_logit=retl,
        emit_mxfp8_1=True, read_logit_2=r2, norm_weight_2=w2,
        write_scale_rows=True,
    )
    ref_s, (ref_o1, ref_mx1), ref_sec = ref(streams, update, extra_update=extra)
    assert ref_o1 is not None and ref_mx1 is not None and ref_sec is not None

    opt = m5_wide.PreparedWideWriteDualRead(
        streams, r1, w1,
        update=update, extra_update=extra, write_logit=wl, retention_logit=retl,
        emit_mxfp8_1=True, read_logit_2=r2, norm_weight_2=w2,
        write_scale_rows=False,
    )
    out_streams_dst = torch.empty_like(streams)
    mx_dst = m5_wide.allocate_mxfp8_activation(tokens, hidden, dev)
    mx_dst.scale_rows.fill_(0xA5)
    out_s, (opt_o1, opt_mx1), opt_sec = opt(
        streams, update, extra_update=extra, out_streams=out_streams_dst, mxfp8_out_1=mx_dst
    )
    torch.cuda.synchronize()

    assert out_s is out_streams_dst
    assert torch.equal(out_s, ref_s)
    assert opt_o1 is not None and opt_mx1 is not None and opt_sec is not None
    assert torch.equal(opt_o1, ref_o1)
    assert torch.equal(opt_sec[0], ref_sec[0])
    assert torch.equal(opt_mx1.values.view(torch.uint8), ref_mx1.values.view(torch.uint8))
    assert torch.equal(opt_mx1.scale_mma.view(-1), ref_mx1.scale_mma.view(-1))
    assert (opt_mx1.scale_rows == 0xA5).all()


@_CUDA_SKIP
@pytest.mark.parametrize(("tokens", "width"), [(1, 1792), (37, 1792), (65, 2816)])
def test_mlp_clamped_relu2_and_mxfp8_256_block_pdl_parity_cuda(tokens: int, width: int) -> None:
    """clamped_relu2 and _clamped_relu2_mxfp8_kernel match reference across width=1792/2816 and small M."""
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.pdl_compile import supports_triton_pdl

    dev = torch.device("cuda:0")
    torch.manual_seed(tokens * 10000 + width)
    x = torch.randn((tokens, width), dtype=torch.bfloat16, device=dev) * 6.0
    clamp_scale = 16.0

    act = m5_mlp.clamped_relu2(x, clamp_scale)
    ref_act = torch.relu(clamp_scale * torch.tanh(x.float() / clamp_scale)).square().to(torch.bfloat16)
    torch.testing.assert_close(act, ref_act, rtol=2**-7, atol=1e-2)

    ref_mx = m5_wide.allocate_mxfp8_activation(tokens, width, dev)
    ref_mx.scale_mma.zero_()
    ref_enc = ref_mx.as_mxfp8_rows()
    plan = mxfp8.plan(mxfp8.query_from_call(act, ref_enc.values, ref_enc.scale_rows, ref_enc.scale_mma))
    mxfp8.quantize_dense_rows(act, *ref_mx.bases, plan=plan)

    fused_mx = m5_wide.allocate_mxfp8_activation(tokens, width, dev)
    fused_mx.scale_rows.fill_(0x5A)
    fused_mx.scale_mma.zero_()
    block_cols = m5_mlp._mxfp8_block_cols(width)
    assert block_cols == 256
    padded_rows = ((tokens + 127) // 128) * 128
    use_pdl = supports_triton_pdl(dev)
    opts = dict(
        WIDTH=width,
        K_TILES=width // 128,
        BLOCK_COLS=block_cols,
        WRITE_SCALE_ROWS=False,
        ENABLE_PDL=use_pdl,
        num_warps=4,
    )
    if use_pdl:
        opts["launch_pdl"] = True
    m5_mlp._clamped_relu2_mxfp8_kernel[(padded_rows, width // block_cols, 1)](
        x,
        fused_mx.values,
        fused_mx.scale_rows,
        fused_mx.scale_mma,
        int(x.stride(0)),
        tokens,
        clamp_scale,
        1.0 / clamp_scale,
        **opts,
    )
    torch.cuda.synchronize()
    assert torch.equal(fused_mx.values.view(torch.uint8), ref_mx.values.view(torch.uint8))
    assert (fused_mx.scale_rows == 0x5A).all()
    assert torch.equal(fused_mx.scale_mma.view(-1), ref_mx.scale_mma.view(-1))


@_CUDA_SKIP
@pytest.mark.parametrize("latent_dim", [512, 768, 1536])
def test_moe_routed_norm_prepared_rmsnorm_parity_cuda(latent_dim: int) -> None:
    """PreparedRMSNorm matches rms_norm_ref in bound and functional modes for Mistral 5 latent widths."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
    from hyperflare_recipes.recipes.mistral5.reference import rms_norm_ref

    dev = torch.device("cuda:0")
    torch.manual_seed(latent_dim)
    tokens = 17
    src = torch.randn((tokens, latent_dim), dtype=torch.bfloat16, device=dev)
    weight = torch.randn((latent_dim,), dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(src)
    eps = 1e-5

    with PreparationSession(device=dev, autotune=False) as session:
        norm = PreparedRMSNorm(src, weight, out, eps=eps, session=session, name=f"routed_norm_{latent_dim}")
    bound_out = norm(src)
    func_norm = norm.functional()
    func_out = func_norm(src)
    torch.cuda.synchronize()

    expected = rms_norm_ref(src, weight, eps=eps)
    torch.testing.assert_close(bound_out, expected, rtol=2**-6, atol=4e-3)
    assert torch.equal(func_out, bound_out)
