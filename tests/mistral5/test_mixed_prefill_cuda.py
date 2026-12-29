# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, isolation, M-tail padding, and CUDAGraph tests for Mistral 5 MIXED prefill."""

from __future__ import annotations

import gc
import os

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.mixed_batch import mixed_sample_rows, mixed_token_capacity
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import prepare_experts_weights, quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.mistral5.bootstrap import BatchInputs, _SpeculativeContext
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    GDPRecords,
    GDPScratch,
    MixedGDPPacking,
    MixedGDPPartitions,
    MixedGDPScratch,
    PreparedGDP,
)
from hyperflare_recipes.recipes.mistral5.mixed import (
    MixedPromptMTPScratch,
    PreparedMixedSpeculativeRound,
    PreparedMixedW1Core,
    PreparedMixedW1Round,
    populate_mixed_metadata,
)
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.speculative_state import ConvSpeculativeState
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    DSAIndexerWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5Weights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    WideResidualWeights,
)
from hyperflare_recipes.recipes.mistral5.wide_residual import allocate_mxfp8_activation
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import ERROR, RUNNING, DeviceRequestState
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


def _cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _synthetic_mistral5_config(*, include_mtp: bool = False) -> Mistral5Config:
    payload: dict[str, object] = {
        "dim": 256,
        "n_layers": 4,
        "head_dim": 256,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 512,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "hybrid_layer_pattern": "M-*-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 2,
        },
        "dsa": {
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "topk": 2048,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off",
            "fp8_kv_cache": True,
            "fp8_indexer": True,
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0,
            "expert_hidden_dim": 512,
            "num_shared_experts": 1,
            "expert_latent_dim": 256,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
            "route_every_n": 100,
            "first_k_dense_replace": 100,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
    }
    if include_mtp:
        payload["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": False,
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full",
                "fp8_kv_cache": False,
                "fp8_indexer": True,
            },
        }
    return Mistral5Config.from_dict(payload)


def _synthetic_gdp_weights(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    quantize_mxfp8: bool = False,
    seed: int = 11,
) -> GDPWeights:
    torch.manual_seed(seed)
    dim = cfg.dim
    g = cfg.gdp
    n_heads = g.n_v_heads
    q_dim = n_heads * g.qk_head_dim
    k_dim = n_heads * g.num_householder * g.qk_head_dim
    v_dim = n_heads * g.num_householder * g.v_head_dim
    out_dim = n_heads * g.v_head_dim
    beta_dim = n_heads * g.num_householder

    wqkv_bf = torch.randn((q_dim + k_dim + v_dim + out_dim, dim), device=device, dtype=torch.bfloat16) * 0.04
    wdb_bf = torch.randn((n_heads + beta_dim, dim), device=device, dtype=torch.bfloat16) * 0.04
    wo_bf = torch.randn((dim, out_dim), device=device, dtype=torch.bfloat16) * 0.04
    conv1d = torch.randn((q_dim + k_dim + v_dim, g.conv_kernel_size), device=device, dtype=torch.bfloat16) * 0.08
    a_log = torch.full((n_heads,), -1.0, device=device, dtype=torch.float32)
    dt_bias = torch.zeros((n_heads,), device=device, dtype=torch.float32)
    o_norm = torch.ones((out_dim,), device=device, dtype=torch.bfloat16)

    wqkv = quantize_bf16_linear_as_mxfp8(wqkv_bf, allocate=None, rows_per_chunk=1024) if quantize_mxfp8 else wqkv_bf
    wo = quantize_bf16_linear_as_mxfp8(wo_bf, allocate=None, rows_per_chunk=1024) if quantize_mxfp8 else wo_bf
    return GDPWeights(
        wqkv_gate=wqkv,
        w_decay_beta=wdb_bf,
        wo=wo,
        conv1d=conv1d,
        A_log=a_log,
        dt_bias=dt_bias,
        o_norm=o_norm,
        q_dim=q_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        output_dim=out_dim,
        local_heads=n_heads,
    )


def _synthetic_mxfp4_experts(
    num_experts: int,
    d_lat: int,
    d_ff: int,
    clamp_scale: float,
    device: torch.device,
    *,
    seed: int = 77,
):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, d_ff, d_lat // 2), dtype=torch.uint8, device=device, generator=gen)
    s1 = torch.randint(120, 128, (num_experts, d_ff, d_lat // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, d_lat, d_ff // 2), dtype=torch.uint8, device=device, generator=gen)
    s2 = torch.randint(120, 128, (num_experts, d_lat, d_ff // 32), dtype=torch.uint8, device=device, generator=gen)
    if device.type != "cuda":
        return RoutedMXFP4Weights(w1_weight=w1, w1_scale=s1, w2_weight=w2, w2_scale=s2)
    from b12x.moe import fused_moe as moe

    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    activation = moe.ActivationSpec(
        mode="a8",
        nonlinearity="clamped_relu2",
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=clamp_scale,
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=activation,
        geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=d_lat, intermediate_size=d_ff),
    )
    packed = moe.PackedWeights(
        w13=w1.clone(),
        w2=w2.clone(),
        w13_block_scales=s1.clone(),
        w2_block_scales=s2.clone(),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    return prepare_experts_weights(plan=plan, weights=packed)


def _synthetic_mistral5_weights(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    quantize_gdp_mxfp8: bool = False,
    include_mtp: bool = False,
    seed: int = 17,
) -> Mistral5Weights:
    torch.manual_seed(seed)
    dim = cfg.dim
    hidden_dim = cfg.hidden_dim
    num_res = cfg.wide_residual.num_residuals
    shard = TensorParallelShard(0, 1)

    def _mlp(s: int, inter: int = hidden_dim) -> UngatedMLPWeights:
        torch.manual_seed(s)
        return UngatedMLPWeights(
            w1=torch.randn((inter, dim), device=device, dtype=torch.bfloat16) * 0.04,
            w2=torch.randn((dim, inter), device=device, dtype=torch.bfloat16) * 0.04,
        )

    def _wide() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            write_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            retention_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        )

    def _mqa(s: int) -> SparseMQAWeights:
        torch.manual_seed(s)
        q_size = cfg.n_heads * cfg.head_dim
        kv_size = cfg.n_kv_heads * cfg.head_dim
        indexer = DSAIndexerWeights(
            q_input_norm_weight=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            q_input_norm_bias=torch.zeros((dim,), device=device, dtype=torch.bfloat16),
            wq_b=torch.randn((cfg.dsa.n_heads * cfg.dsa.head_dim, dim), device=device, dtype=torch.bfloat16) * 0.04,
            wk_weights_proj=torch.randn((cfg.dsa.head_dim + cfg.dsa.n_heads, dim), device=device, dtype=torch.bfloat16) * 0.04,
            k_norm_weight=torch.ones((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
            k_norm_bias=torch.zeros((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
            head_dim=cfg.dsa.head_dim,
            n_heads=cfg.dsa.n_heads,
        )
        return SparseMQAWeights(
            qkv_proj=torch.randn((q_size + 2 * kv_size, dim), device=device, dtype=torch.bfloat16) * 0.04,
            wo=torch.randn((dim, q_size), device=device, dtype=torch.bfloat16) * 0.04,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=cfg.n_heads,
        )

    blocks: list[BlockWeights] = []
    for spec in cfg.blocks:
        mixer = (
            _synthetic_gdp_weights(cfg, device, quantize_mxfp8=quantize_gdp_mxfp8, seed=seed + spec.block_idx)
            if spec.is_gdp
            else _mqa(seed + 100 + spec.block_idx)
        )
        has_ffn = spec.ffn_type != "none"
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
                attention_connection=_wide(),
                mixer=mixer,
                ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16) if has_ffn else None,
                ffn_connection=_wide() if has_ffn else None,
                ffn=_mlp(seed + 200 + spec.block_idx) if has_ffn else None,
            )
        )

    mtp_w = None
    if include_mtp:
        moe_cfg = cfg.moe
        d_lat = moe_cfg.expert_latent_dim
        d_ff = moe_cfg.expert_hidden_dim
        num_e = moe_cfg.num_experts
        torch.manual_seed(seed + 500)
        mtp_moe = LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=None,
            gate=torch.randn((num_e, dim), device=device, dtype=torch.bfloat16) * 0.04,
            router_biases=torch.zeros((num_e,), device=device, dtype=torch.float32),
            routed_expert_down_proj=torch.randn((d_lat, dim), device=device, dtype=torch.bfloat16) * 0.04,
            routed_expert_norm=torch.ones((d_lat,), device=device, dtype=torch.bfloat16),
            routed_expert_up_proj=torch.randn((dim, d_lat), device=device, dtype=torch.bfloat16) * 0.04,
            experts=_synthetic_mxfp4_experts(num_e, d_lat, d_ff, cfg.squared_relu_tanh_clamp_scale, device, seed=seed + 501),
            shared_experts=_mlp(seed + 502, inter=moe_cfg.shared_intermediate_dim),
        )
        mtp_w = MTPWeights(
            norm_e=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            norm_h=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            linear=torch.randn((dim, 2 * dim), device=device, dtype=torch.bfloat16) * 0.04,
            norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            attention=_mqa(seed + 400),
            ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            ffn=mtp_moe,
        )

    return Mistral5Weights(
        config=cfg,
        shard=shard,
        embedding=torch.randn((cfg.vocab_size, dim), device=device, dtype=torch.bfloat16) * 0.05,
        readout_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        lm_head=torch.randn((cfg.vocab_size, dim), device=device, dtype=torch.bfloat16) * 0.04,
        blocks=tuple(blocks),
        mtp=mtp_w,
        allocated_bytes=0,
    )


@pytest.mark.parametrize("rows", [140, 540, 1052])
@pytest.mark.parametrize("partial_live", [False, True])
def test_gated_rms_norm_mxfp8_non_128_aligned_tail_padding_cuda(rows: int, partial_live: bool) -> None:
    from b12x.quantization import mxfp8

    device = _cuda_device()
    heads, head_dim = 4, 64
    cols = heads * head_dim
    groups = cols // 32
    padded_rows = ((rows + 127) // 128) * 128
    live_count = rows - 13 if partial_live else rows

    torch.manual_seed(42)
    x = torch.randn((rows, heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((rows, heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    weight = torch.ones((heads, head_dim), dtype=torch.bfloat16, device=device)
    out_bf16 = torch.empty((rows, heads, head_dim), dtype=torch.bfloat16, device=device)
    live = torch.tensor([live_count], dtype=torch.int32, device=device)

    mx = allocate_mxfp8_activation(rows, cols, device)
    # Poison entire scale_mma (including M-tail rows [rows, ceil(rows/128)*128)) with UE8M0 NaN (0xFF).
    mx.scale_mma.fill_(0xFF)

    op_bf = PreparedGatedRMSNorm(x, gate, weight, out_bf16, live, eps=1e-5)
    op_mx = PreparedGatedRMSNorm(x, gate, weight, None, live, eps=1e-5, encoded=mx.as_mxfp8_rows())
    op_bf()
    op_mx()
    torch.cuda.synchronize(device)

    # Verify ZERO 0xFF survives and every M-tail row in [rows, padded_rows) carries UE8M0 127.
    dense_mma = mxfp8.dense_scale_storage(mx.as_mxfp8_rows().scale_mma)
    assert not bool((dense_mma == 0xFF).any().item())
    tail_rows = torch.arange(rows, padded_rows, dtype=torch.int64, device=device)[:, None]
    group_idx = torch.arange(groups, dtype=torch.int64, device=device)[None, :]
    row_blocks = ((groups + 3) // 4) * 512
    tail_offsets = (
        (tail_rows // 128) * row_blocks
        + (group_idx // 4) * 512
        + (tail_rows % 32) * 16
        + ((tail_rows % 128) // 32) * 4
        + (group_idx % 4)
    )
    assert bool((dense_mma.reshape(-1)[tail_offsets] == 127).all().item())

    # Verify dequantized MXFP8 values match BF16 output and inactive rows are zeroed.
    scales = torch.pow(2.0, mx.scale_rows.to(torch.float32) - 127.0)
    dequant = (mx.values.to(torch.float32).view(rows, groups, 32) * scales.unsqueeze(-1)).reshape(rows, cols)
    ref_flat = out_bf16.reshape(rows, cols).to(torch.float32)
    assert torch.isfinite(dequant).all()
    assert _cosine(dequant[:live_count], ref_flat[:live_count]) > 0.995
    if partial_live:
        assert float(dequant[live_count:].abs().max().item()) == 0.0
        assert float(ref_flat[live_count:].abs().max().item()) == 0.0
    _cleanup_cuda()


@pytest.mark.parametrize("decode_mode", ["decode", "verify"])
@pytest.mark.parametrize("prefill_row", [-1, 0, 2])
@pytest.mark.parametrize("quantize_mxfp8", [False, True])
def test_prepared_gdp_mixed_parity_and_rollback_isolation_cuda(
    decode_mode: str,
    prefill_row: int,
    quantize_mxfp8: bool,
) -> None:
    device = _cuda_device()
    cfg = _synthetic_mistral5_config()
    gdp_cfg = cfg.gdp
    w_gdp = _synthetic_gdp_weights(cfg, device, quantize_mxfp8=quantize_mxfp8, seed=23)

    batch = 4
    width = 1 if decode_mode == "decode" else 4
    prefill = 128
    tokens = mixed_token_capacity(batch, width, prefill)  # 131 or 140 (non-128-aligned)

    pool_mix = Mistral5StatePool.for_model(cfg, slots=8, pages=4, device=device, speculative_tokens=3)
    pool_ref = Mistral5StatePool.for_model(cfg, slots=8, pages=4, device=device, speculative_tokens=3)

    x_packed = torch.randn((tokens, cfg.dim), dtype=torch.bfloat16, device=device) * 0.3
    x_pre = torch.zeros((prefill, cfg.dim), dtype=torch.bfloat16, device=device)
    x_dec = torch.zeros((batch * width, cfg.dim), dtype=torch.bfloat16, device=device)

    # Construct all metadata zeroed BEFORE preparing PreparedGDP (gdp.py enforces zero live counts at init).
    prompt_gdp_mix = GDPMetadata.allocate(1, device)
    decode_gdp_mix = GDPMetadata.allocate(batch, device)
    packing = MixedGDPPacking.allocate(prefill, batch * width, tokens, device)
    meta_mix = GDPMetadata.allocate(batch, device)
    meta_pre_ref = GDPMetadata.allocate(1, device)
    meta_dec_ref = GDPMetadata.allocate(batch, device)

    rec_mix = (
        GDPRecords.allocate(batch, gdp_cfg.n_v_heads, width, device, num_householder=gdp_cfg.num_householder)
        if decode_mode == "verify"
        else None
    )
    rec_ref = (
        GDPRecords.allocate(batch, gdp_cfg.n_v_heads, width, device, num_householder=gdp_cfg.num_householder)
        if decode_mode == "verify"
        else None
    )

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint="test-gdp-mixed",
        workload_schema="mistral5-hybrid-tp-v1",
        numerical_policy="default",
    ) as session:
        ws = ScratchArena(device)
        session.register_scratch(ws)
        s_mix = GDPScratch.allocate(
            tokens, cfg.dim, gdp_cfg, device,
            include_mxfp8_gated=quantize_mxfp8, include_bf16_gated=not quantize_mxfp8,
        )
        s_pre = GDPScratch.allocate(
            prefill, cfg.dim, gdp_cfg, device,
            include_mxfp8_gated=quantize_mxfp8, include_bf16_gated=not quantize_mxfp8,
        )
        s_dec = GDPScratch.allocate(
            batch * width, cfg.dim, gdp_cfg, device,
            include_mxfp8_gated=False, include_bf16_gated=True,
        )
        m_scratch = MixedGDPScratch.allocate(prefill, batch * width, gdp_cfg, device)
        parts = MixedGDPPartitions(
            prompt_metadata=prompt_gdp_mix,
            decode_metadata=decode_gdp_mix,
            decode_mode=decode_mode,
            scratch=m_scratch.slice(prefill, batch * width),
            packing=packing,
        )
        g_mix = PreparedGDP(
            w_gdp, gdp_cfg, x_packed, s_mix, pool_mix.gdp(0), meta_mix,
            mode="mixed", session=session, name="t.mix", norm_eps=1e-5,
            max_width=width, records=rec_mix, workspace=ws, mixed_partitions=parts,
        )
        g_pre = PreparedGDP(
            w_gdp, gdp_cfg, x_pre, s_pre, pool_ref.gdp(0), meta_pre_ref,
            mode="prefill", session=session, name="t.pre", norm_eps=1e-5, workspace=ws,
        )
        g_dec = PreparedGDP(
            w_gdp, gdp_cfg, x_dec, s_dec, pool_ref.gdp(0), meta_dec_ref,
            mode=decode_mode, session=session, name="t.dec", norm_eps=1e-5,
            max_width=width, records=rec_ref, workspace=ws,
        )
        session.tune(show_progress=False)
        session.freeze()

        # Seed non-zero initial states for decode slots (2, 3, 4, 5) and continuation prompt (slot 1).
        torch.manual_seed(99)
        init_rec = torch.randn_like(pool_mix.gdp(0).recurrent_state) * 0.2
        init_conv = torch.randn_like(pool_mix.gdp(0).conv_state) * 0.2
        init_rec[0].zero_()
        init_conv[0].zero_()
        pool_mix.gdp(0).recurrent_state.copy_(init_rec)
        pool_mix.gdp(0).conv_state.copy_(init_conv)
        pool_ref.gdp(0).recurrent_state.copy_(init_rec)
        pool_ref.gdp(0).conv_state.copy_(init_conv)

        # Populate mixed packing and runtime metadata after session freeze.
        p_len = 0 if prefill_row == -1 else 37
        d_lens_list = [0 if r == prefill_row else (1 if width == 1 else min(width, r + 1)) for r in range(batch)]
        comb_lens = [p_len if r == prefill_row else d_lens_list[r] for r in range(batch)]
        comb_ends = torch.tensor(comb_lens, dtype=torch.int32, device=device).cumsum(0)
        comb_starts = comb_ends - torch.tensor(comb_lens, dtype=torch.int32, device=device)
        d_ends = torch.tensor(d_lens_list, dtype=torch.int32, device=device).cumsum(0)
        d_starts = d_ends - torch.tensor(d_lens_list, dtype=torch.int32, device=device)

        prompt_slot = 1
        decode_slots = [2, 3, 4, 5]
        if prefill_row >= 0:
            prompt_gdp_mix.query_start_loc[1] = p_len
            prompt_gdp_mix.state_slot_ids[0] = prompt_slot
            prompt_gdp_mix.state_is_fresh[0] = False
            prompt_gdp_mix.initial_state_indices[0] = prompt_slot
            prompt_gdp_mix.final_state_indices[0] = prompt_slot
            prompt_gdp_mix.num_seqs[0] = 1
            prompt_gdp_mix.num_tokens[0] = p_len
        else:
            prompt_gdp_mix.clear()

        decode_gdp_mix.query_start_loc[0] = 0
        decode_gdp_mix.query_start_loc[1:].copy_(d_ends)
        decode_gdp_mix.num_seqs[0] = batch
        decode_gdp_mix.num_tokens[0] = int(d_ends[-1].item())
        for r in range(batch):
            if r == prefill_row:
                decode_gdp_mix.state_slot_ids[r] = -1
                decode_gdp_mix.initial_state_indices[r] = 0
                decode_gdp_mix.final_state_indices[r] = 0
            else:
                decode_gdp_mix.state_slot_ids[r] = decode_slots[r]
                decode_gdp_mix.initial_state_indices[r] = decode_slots[r]
                decode_gdp_mix.final_state_indices[r] = decode_slots[r]

        # Unified meta_mix must carry total live token count for output_norm.
        meta_mix.query_start_loc[0] = 0
        meta_mix.query_start_loc[1:].copy_(comb_ends)
        meta_mix.num_seqs[0] = batch
        meta_mix.num_tokens[0] = int(comb_ends[-1].item())

        p_offsets = torch.arange(prefill, dtype=torch.int64, device=device)
        if prefill_row >= 0:
            packing.prompt_indices.copy_((comb_starts[prefill_row].long() + p_offsets).clamp(0, tokens - 1))
            packing.prompt_valid.copy_(p_offsets < p_len)
        d_offsets = torch.arange(batch * width, dtype=torch.int32, device=device)
        d_row = (d_offsets[:, None] >= d_ends[None, :]).sum(1).clamp_max(batch - 1)
        d_within = (d_offsets - d_starts[d_row]).long()
        d_live = d_offsets < d_ends[-1]
        packing.decode_indices.copy_((comb_starts[d_row].long() + d_within).clamp(0, tokens - 1))
        packing.decode_valid.copy_(d_live)
        t_offsets = torch.arange(tokens, dtype=torch.int32, device=device)
        t_row = (t_offsets[:, None] >= comb_ends[None, :]).sum(1).clamp_max(batch - 1)
        t_within = (t_offsets - comb_starts[t_row]).long()
        t_live = t_offsets < comb_ends[-1]
        t_is_p = t_live & (t_row == prefill_row) if prefill_row >= 0 else torch.zeros_like(t_live)
        packing.is_prompt.copy_(t_is_p)
        packing.prompt_source.copy_(t_within.clamp(0, prefill - 1))
        packing.decode_source.copy_((d_starts[t_row].long() + t_within).clamp(0, batch * width - 1))

        meta_pre_ref.query_start_loc.copy_(prompt_gdp_mix.query_start_loc)
        meta_pre_ref.state_slot_ids.copy_(prompt_gdp_mix.state_slot_ids)
        meta_pre_ref.state_is_fresh.copy_(prompt_gdp_mix.state_is_fresh)
        meta_pre_ref.initial_state_indices.copy_(prompt_gdp_mix.initial_state_indices)
        meta_pre_ref.final_state_indices.copy_(prompt_gdp_mix.final_state_indices)
        meta_pre_ref.num_seqs.copy_(prompt_gdp_mix.num_seqs)
        meta_pre_ref.num_tokens.copy_(prompt_gdp_mix.num_tokens)

        meta_dec_ref.query_start_loc.copy_(decode_gdp_mix.query_start_loc)
        meta_dec_ref.state_slot_ids.copy_(decode_gdp_mix.state_slot_ids)
        meta_dec_ref.state_is_fresh.copy_(decode_gdp_mix.state_is_fresh)
        meta_dec_ref.initial_state_indices.copy_(decode_gdp_mix.initial_state_indices)
        meta_dec_ref.final_state_indices.copy_(decode_gdp_mix.final_state_indices)
        meta_dec_ref.num_seqs.copy_(decode_gdp_mix.num_seqs)
        meta_dec_ref.num_tokens.copy_(decode_gdp_mix.num_tokens)

        if prefill_row >= 0:
            x_pre[:p_len].copy_(x_packed[packing.prompt_indices[:p_len]])
        d_live_n = int(d_ends[-1].item())
        x_dec[:d_live_n].copy_(x_packed[packing.decode_indices[:d_live_n]])

        conv_mix = ConvSpeculativeState(
            num_layers=1,
            max_seqs=batch,
            conv_dim=gdp_cfg.conv_dim,
            device=device,
            max_width=width,
            allocate_verify_inputs=False,
        )
        conv_ref = ConvSpeculativeState(
            num_layers=1,
            max_seqs=batch,
            conv_dim=gdp_cfg.conv_dim,
            device=device,
            max_width=width,
            allocate_verify_inputs=False,
        )
        conv_mix.bind_conv_states((pool_mix.gdp(0).conv_state,), index_dtype=torch.int64)
        conv_ref.bind_conv_states((pool_ref.gdp(0).conv_state,), index_dtype=torch.int64)

        if decode_mode == "verify":
            conv_mix.snapshot_history(decode_gdp_mix.initial_state_indices, decode_gdp_mix.num_seqs)
            conv_ref.snapshot_history(meta_dec_ref.initial_state_indices, meta_dec_ref.num_seqs)

        y_mix = g_mix(x_packed).clone()
        y_pre = g_pre(x_pre).clone()
        y_dec = g_dec(x_dec).clone()

        if decode_mode == "verify":
            prompt_rec_before_commit = pool_mix.gdp(0).recurrent_state[prompt_slot].clone()
            prompt_conv_before_commit = pool_mix.gdp(0).conv_state[prompt_slot].clone()
            emitted = torch.tensor(
                [0 if r == prefill_row else max(1, d_lens_list[r] - 1) for r in range(batch)],
                dtype=torch.int32,
                device=device,
            )
            g_mix.commit(
                source_state_indices=decode_gdp_mix.initial_state_indices,
                accepted_lens=emitted,
                num_seqs=decode_gdp_mix.num_seqs,
                final_state_indices=decode_gdp_mix.final_state_indices,
            )
            conv_mix.rollback_speculative_tail(
                decode_gdp_mix.initial_state_indices,
                emitted,
                decode_gdp_mix.num_seqs,
                final_state_indices=decode_gdp_mix.final_state_indices,
            )
            g_dec.commit(
                source_state_indices=meta_dec_ref.initial_state_indices,
                accepted_lens=emitted,
                num_seqs=meta_dec_ref.num_seqs,
                final_state_indices=meta_dec_ref.final_state_indices,
            )
            conv_ref.rollback_speculative_tail(
                meta_dec_ref.initial_state_indices,
                emitted,
                meta_dec_ref.num_seqs,
                final_state_indices=meta_dec_ref.final_state_indices,
            )
            # Prompt GDP recurrent and conv state must be bit-exact untouched by decode commit/rollback!
            assert torch.equal(pool_mix.gdp(0).recurrent_state[prompt_slot], prompt_rec_before_commit)
            assert torch.equal(pool_mix.gdp(0).conv_state[prompt_slot], prompt_conv_before_commit)

    torch.cuda.synchronize(device)
    thresh = 0.995 if quantize_mxfp8 else 0.9995
    if prefill_row >= 0:
        y_mix_p = y_mix[packing.prompt_indices[:p_len]]
        assert torch.isfinite(y_mix_p).all()
        assert float(y_mix_p.abs().max().item()) > 0.0
        assert _cosine(y_mix_p, y_pre[:p_len]) > thresh
        assert _cosine(pool_mix.gdp(0).recurrent_state[prompt_slot], pool_ref.gdp(0).recurrent_state[prompt_slot]) > thresh
        assert _cosine(pool_mix.gdp(0).conv_state[prompt_slot], pool_ref.gdp(0).conv_state[prompt_slot]) > thresh
    else:
        # Prompt slot 1 must remain bit-exact untouched when prefill_row == -1.
        assert torch.equal(pool_mix.gdp(0).recurrent_state[prompt_slot], init_rec[prompt_slot])
        assert torch.equal(pool_mix.gdp(0).conv_state[prompt_slot], init_conv[prompt_slot])

    y_mix_d = y_mix[packing.decode_indices[:d_live_n]]
    assert torch.isfinite(y_mix_d).all()
    assert float(y_mix_d.abs().max().item()) > 0.0
    assert _cosine(y_mix_d, y_dec[:d_live_n]) > thresh
    for r in range(batch):
        if r != prefill_row:
            slot = decode_slots[r]
            assert _cosine(pool_mix.gdp(0).recurrent_state[slot], pool_ref.gdp(0).recurrent_state[slot]) > thresh
            assert _cosine(pool_mix.gdp(0).conv_state[slot], pool_ref.gdp(0).conv_state[slot]) > thresh
    _cleanup_cuda()


@pytest.mark.parametrize("decode_mode", ["decode", "verify"])
def test_prepared_decoder_mixed_parity_and_cudagraph_cuda(decode_mode: str) -> None:
    device = _cuda_device()
    cfg = _synthetic_mistral5_config(include_mtp=False)
    weights = _synthetic_mistral5_weights(cfg, device, quantize_gdp_mxfp8=True, include_mtp=False, seed=31)

    batch = 4
    width = 1 if decode_mode == "decode" else 4
    prefill = 128
    tokens = mixed_token_capacity(batch, width, prefill)
    sample_rows = mixed_sample_rows(batch, width)
    blocks = 8

    pool_mix = Mistral5StatePool.for_model(cfg, slots=8, pages=32, device=device, speculative_tokens=3)
    pool_ref = Mistral5StatePool.for_model(cfg, slots=8, pages=32, device=device, speculative_tokens=3)
    pool_mix.clear_for_preparation()
    pool_ref.clear_for_preparation()

    shared_tpt = torch.zeros((tokens, blocks), dtype=torch.int32, device=device)

    meta_mix = Mistral5Metadata.allocate(
        tokens, batch, blocks, device, shared_page_table=False, token_page_table=shared_tpt, logit_rows=sample_rows
    )
    prompt_gdp = GDPMetadata.allocate(1, device)
    decode_gdp = GDPMetadata.allocate(batch, device)
    packing = MixedGDPPacking.allocate(prefill, batch * width, tokens, device)
    gdp_records = (
        GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks, batch, cfg.gdp.n_v_heads, width, device, num_householder=cfg.gdp.num_householder
        )
        if decode_mode == "verify"
        else None
    )
    meta_pre_ref = Mistral5Metadata.allocate(prefill, 1, blocks, device, shared_page_table=True, logit_rows=1)
    meta_dec_ref = Mistral5Metadata.allocate(
        batch * width, batch, blocks, device, shared_page_table=False, logit_rows=batch * width
    )
    gdp_records_ref = (
        GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks, batch, cfg.gdp.n_v_heads, width, device, num_householder=cfg.gdp.num_householder
        )
        if decode_mode == "verify"
        else None
    )

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint="test-decoder-mixed",
        workload_schema="mistral5-hybrid-tp-v1",
        numerical_policy="default",
    ) as session:
        ws = DecoderWorkspaces.create(device, stream_overlap=False)
        session.register_scratch(ws.main)
        shared_scratch = DecoderScratch.allocate(
            tokens, cfg, device, logit_rows=sample_rows, include_mxfp8_gdp_gated=True, include_bf16_gdp_gated=True
        )
        m_gdp_scratch = MixedGDPScratch.allocate(prefill, batch * width, cfg.gdp, device)
        partitions = MixedGDPPartitions(
            prompt_metadata=prompt_gdp,
            decode_metadata=decode_gdp,
            decode_mode=decode_mode,
            scratch=m_gdp_scratch.slice(prefill, batch * width),
            packing=packing,
        )
        dec_mix = PreparedMistral5Decoder(
            weights, pool_mix, meta_mix, mode="mixed", session=session,
            workspace=ws.main, moe_workspace=ws.main,
            scratch=shared_scratch.rows(tokens, logit_rows=sample_rows),
            name="t.dec.mix", stream_overlap=False, max_width=width,
            gdp_records=gdp_records, mixed_gdp_partitions=partitions,
        )
        dec_pre = PreparedMistral5Decoder(
            weights, pool_ref, meta_pre_ref, mode="prefill", session=session,
            workspace=ws.main, moe_workspace=ws.main,
            name="t.dec.pre", stream_overlap=False,
        )
        dec_dec = PreparedMistral5Decoder(
            weights, pool_ref, meta_dec_ref, mode=decode_mode, session=session,
            workspace=ws.main, moe_workspace=ws.main,
            name="t.dec.dec", stream_overlap=False, max_width=width, gdp_records=gdp_records_ref,
        )
        session.tune(show_progress=False)
        session.freeze()

        # Poison overlay_slab (including aliased gated_mx.scale_mma) with 0xFF to catch unpadded M-tail reads.
        if shared_scratch.overlay_slab is not None:
            shared_scratch.overlay_slab.fill_(0xFF)
        if shared_scratch.gdp.gated_mx is not None:
            shared_scratch.gdp.gated_mx.scale_mma.fill_(0xFF)

        # Populate a fresh mixed cohort: row 1 is prompt (len 23), rows 0/2/3 are decode (len 1 or W).
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=batch, mixed=True)
        p_in = BatchInputs.allocate(prefill, blocks, device, capacity=1, mixed=False)
        d_in = BatchInputs.allocate(batch * width, blocks, device, capacity=batch, mixed=False)
        for s in range(batch):
            inputs.request_state_rows[s, 0] = s + 1
            inputs.page_tables[s, 0] = s
        inputs.live_rows.fill_(batch)
        inputs.prefill_row.fill_(1)
        inputs.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device))
        d_lens_t = torch.tensor([width, 0, width, 1], dtype=torch.int32, device=device)
        inputs.query_lengths.copy_(torch.tensor([width, 23, width, 1], dtype=torch.int32, device=device))
        p_in.row_slot_ids[0] = 1
        p_in.live_rows[0] = 1
        p_in.query_lengths[0] = 23
        p_in.token_ids[:23].copy_(torch.arange(23, dtype=torch.int64, device=device) + 5)
        d_in.row_slot_ids.copy_(torch.tensor([0, -1, 2, 3], dtype=torch.int32, device=device))
        d_in.live_rows[0] = batch
        d_in.query_lengths.copy_(d_lens_t)
        cand = torch.arange(batch * width, dtype=torch.int64, device=device).view(batch, width) + 100

        populate_mixed_metadata(
            meta_mix, prompt_gdp, decode_gdp, packing,
            inputs=inputs, prompt_inputs=p_in, decode_inputs=d_in,
            prompt_active=torch.tensor([True], device=device),
            prompt_before=torch.tensor([0], dtype=torch.int64, device=device),
            prompt_safe=torch.tensor([1], dtype=torch.int64, device=device),
            decode_active=torch.tensor([True, False, True, True], device=device),
            decode_before=torch.zeros((batch,), dtype=torch.int64, device=device),
            decode_safe=torch.tensor([0, 0, 2, 3], dtype=torch.int64, device=device),
            decode_limits=d_in.query_lengths,
            decode_candidates=cand,
            p_row=torch.tensor([1], dtype=torch.int64, device=device),
            batch=batch, width=width, prefill=prefill,
        )
        # Verify padded request_ids == -1 before execution.
        live_tot = int(meta_mix.gdp.num_tokens.item())
        assert (meta_mix.sparse_mqa.request_ids[live_tot:] == -1).all()

        # Run eager mixed decoder.
        logits_mix, _ = dec_mix()
        assert logits_mix is not None
        logits_mix = logits_mix.clone()

        # Run solo prefill reference on exact same prompt tokens.
        meta_pre_ref.populate_single_sequence(p_in.token_ids[:23], start_pos=0, state_slot=2, page_ids=[1])
        logits_pre, _ = dec_pre()
        assert logits_pre is not None

        # Run solo decode/verify reference on the exact same decode rows (row 1 masked inactive).
        meta_dec_ref.clear()
        d_ends = d_lens_t.cumsum(0, dtype=torch.int32)
        d_starts = d_ends - d_lens_t
        meta_dec_ref.gdp.query_start_loc[1:].copy_(d_ends)
        meta_dec_ref.gdp.state_slot_ids.copy_(torch.tensor([1, -1, 3, 4], dtype=torch.int64, device=device))
        meta_dec_ref.gdp.state_is_fresh.fill_(True)
        meta_dec_ref.gdp.initial_state_indices.zero_()
        meta_dec_ref.gdp.final_state_indices.copy_(torch.tensor([1, 0, 3, 4], dtype=torch.int64, device=device))
        meta_dec_ref.gdp.num_seqs[0] = batch
        meta_dec_ref.gdp.num_tokens[0] = int(d_ends[-1].item())
        meta_dec_ref.sparse_mqa.page_table.copy_(inputs.page_tables)
        d_off = torch.arange(batch * width, dtype=torch.int32, device=device)
        d_row = (d_off[:, None] >= d_ends[None, :]).sum(1).clamp_max(batch - 1)
        d_col = (d_off - d_starts[d_row]).long()
        d_live = d_off < d_ends[-1]
        meta_dec_ref.sparse_mqa.token_page_table.copy_(meta_dec_ref.sparse_mqa.page_table[d_row])
        meta_dec_ref.sparse_mqa.request_ids.copy_(torch.where(d_live, d_row, -1).to(torch.int32))
        meta_dec_ref.sparse_mqa.positions.copy_(torch.where(d_live, d_col, -1))
        phys_p = meta_dec_ref.sparse_mqa.page_table[d_row, 0].to(torch.int64)
        meta_dec_ref.sparse_mqa.slots.copy_(torch.where(d_live, phys_p * PAGE_TOKENS + d_col, -1))
        meta_dec_ref.sparse_mqa.cache_lengths.copy_(torch.where(d_live, (d_col + 1).to(torch.int32), 0))
        flat_c = (d_row.long() * width + d_col.clamp(0, width - 1)).clamp(0, batch * width - 1)
        meta_dec_ref.token_ids.copy_(torch.where(d_live, cand.reshape(-1)[flat_c], 0).to(torch.int32))
        cols = torch.arange(width, dtype=torch.int64, device=device)
        assert meta_dec_ref.logit_row_indices is not None
        meta_dec_ref.logit_row_indices.copy_((d_starts[:, None].long() + cols).clamp(0, batch * width - 1).reshape(-1))
        logits_dec, _ = dec_dec()
        assert logits_dec is not None

        assert torch.isfinite(logits_mix).all()
        assert _cosine(logits_mix[-1:], logits_pre) > 0.995
        # Compare every live decode candidate row's logits against solo decode/verify reference.
        mix_d_logits = logits_mix[: batch * width].view(batch, width, -1)
        ref_d_logits = logits_dec.view(batch, width, -1)
        for r in (0, 2, 3):
            ln = int(d_lens_t[r].item())
            assert _cosine(mix_d_logits[r, :ln], ref_d_logits[r, :ln]) > 0.995

        # Capture mixed decoder into a real CUDA graph and replay with identical reset pool.
        pool_mix.clear_for_preparation()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            dec_mix()
        stream.synchronize()
        pool_mix.clear_for_preparation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dec_mix()
        stream.synchronize()

        pool_mix.clear_for_preparation()
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before
        assert dec_mix.scratch.logits is not None
        assert _cosine(dec_mix.scratch.logits, logits_mix) > 0.9999

    _cleanup_cuda()


def test_mixed_w1_and_speculative_round_cudagraph_isolation_cuda() -> None:
    device = _cuda_device()
    cfg = _synthetic_mistral5_config(include_mtp=True)
    weights = _synthetic_mistral5_weights(cfg, device, quantize_gdp_mxfp8=False, include_mtp=True, seed=53)

    batch, width, prefill, blocks = 4, 4, 64, 8
    tokens_w4 = mixed_token_capacity(batch, width, prefill)
    pool = Mistral5StatePool.for_model(
        cfg, slots=8, pages=64, device=device, speculative_tokens=3, include_mtp=True, mtp_trailing_pages=True
    )
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=batch)
    inputs = BatchInputs.allocate(tokens_w4, blocks, device, capacity=batch, mixed=True)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
    prompt_completion = completion.private()
    decode_completion = completion.private()

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint="test-mixed",
        workload_schema="mistral5-hybrid-tp-v1",
        numerical_policy="default",
    ) as session:
        ws = DecoderWorkspaces.create(device, stream_overlap=False)
        session.register_scratch(ws.main)
        spec_ctx = _SpeculativeContext(
            weights,
            pool,
            requests,
            inputs,
            workspaces=ws,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            max_prefill_tokens=tokens_w4,
            decode_batch_capacities=(batch,),
            absorb_capacities=(batch, batch * width, prefill),
            max_verify_tokens=batch * width,
            min_verify_tokens=batch,
            max_draft_tokens=width - 1,
            stream_overlap=False,
            max_conv_batch=batch,
            max_record_slots=batch * width,
        )
        shared_scratch = DecoderScratch.allocate(
            tokens_w4, cfg, device, logit_rows=mixed_sample_rows(batch, width)
        )
        shared_gdp_scratch = MixedGDPScratch.allocate(prefill, batch * width, cfg.gdp, device)
        shared_mtp_scratch = MixedPromptMTPScratch.allocate(prefill, batch, cfg.dim, device)
        shared_tpt = torch.zeros((tokens_w4, blocks), dtype=torch.int32, device=device)

        w1_core = PreparedMixedW1Core(
            weights=weights,
            pool=pool,
            requests=requests,
            inputs=inputs,
            workspaces=ws,
            shared_prefill_scratch=shared_scratch,
            shared_mixed_gdp_scratch=shared_gdp_scratch,
            completion=completion,
            prompt_completion=prompt_completion,
            decode_completion=decode_completion,
            frame=frame,
            sequence=sequence,
            session=session,
            runtime=None,
            prefill_runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            context=None,
            batch=batch,
            prefill=prefill,
            stream_overlap=False,
            indexer_supertile_k=0,
            page_tokens=PAGE_TOKENS,
            name="mixed4x1p64",
            shared_token_page_table=shared_tpt,
        )
        w1_round = PreparedMixedW1Round(w1_core, spec_ctx=spec_ctx, prompt_mtp_scratch=shared_mtp_scratch)
        w4_round = PreparedMixedSpeculativeRound(
            spec_ctx,
            batch=batch,
            width=width,
            prefill=prefill,
            name="mixed4x4p64",
            shared_prefill_scratch=shared_scratch,
            shared_mixed_gdp_scratch=shared_gdp_scratch,
            prompt_mtp_scratch=shared_mtp_scratch,
            prompt_completion=prompt_completion,
            decode_completion=decode_completion,
            prefill_runtime=None,
            stream_overlap=False,
            indexer_supertile_k=0,
            shared_token_page_table=shared_tpt,
        )
        assert w1_round.disposable_tensors() == ()
        assert len(w4_round.disposable_tensors()) == 1
        session.tune(show_progress=False)
        session.freeze()

        def _reset_requests_and_pool() -> None:
            pool.clear_for_preparation()
            requests.generation.fill_(1)
            requests.status.fill_(RUNNING)
            requests.error_code.zero_()
            requests.consumed_tokens.copy_(torch.tensor([4, 0, 5, 6], dtype=torch.int64, device=device))
            requests.generated_tokens.zero_()
            requests.pending_token.copy_(torch.tensor([11, -1, 13, 14], dtype=torch.int64, device=device))
            requests.max_new_tokens.fill_(64)
            requests.parameters[:, 0].fill_(1.0)
            requests.parameters[:, 1].fill_(1.0)
            requests.parameters[:, 2].fill_(0.0)
            requests.parameters[:, 3].fill_(1.0)
            requests.top_k.fill_(-1)
            requests.eos_count.zero_()
            requests.grammar_enabled.zero_()
            spec_ctx.draft_offset.zero_()
            spec_ctx.draft_generation.zero_()
            completion.records.zero_()
            if completion.speculative_survival is not None:
                completion.speculative_survival.fill_(-1.0)
            for s in range(batch):
                inputs.request_state_rows[s, 0] = s + 1
                inputs.page_tables[s, 0] = s
                spec_ctx.draft_tables[s, 0] = 16 + s
            inputs.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device))
            inputs.row_generations.fill_(1)
            inputs.sample_enabled.fill_(1)
            inputs.token_ids.fill_(9)

        # Capture W=4 speculative mixed round into a real CUDA graph.
        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([width, 16, width, 2], dtype=torch.int32, device=device))

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            w4_round()
        stream.synchronize()

        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([width, 16, width, 2], dtype=torch.int32, device=device))
        graph_w4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_w4, stream=stream):
            w4_round()
        stream.synchronize()

        # Replay 1: mixed prompt (row 1, slot 1) + 3 speculative decode lanes (slots 0, 2, 3), 0-alloc check.
        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([width, 16, width, 2], dtype=torch.int32, device=device))
        alloc_before = torch.cuda.memory_allocated(device)
        graph_w4.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before
        assert requests.consumed_tokens[1].item() == 16
        assert requests.pending_token[1].item() >= 0
        assert spec_ctx.draft_offset[1].item() == 0  # prompt RNG draft offset untouched
        assert requests.consumed_tokens[0].item() >= 5
        assert requests.consumed_tokens[2].item() >= 6
        assert requests.consumed_tokens[3].item() >= 7
        assert spec_ctx.draft_offset[0].item() == 4 * (width - 1)
        assert (requests.status == RUNNING).all()
        # Merged completions + prompt speculative_survival == -1.0 + pool.last_hidden updated.
        assert completion.records[0, 1, 2].item() == 16
        assert completion.records[0, 0, 2].item() == requests.consumed_tokens[0].item()
        assert completion.speculative_survival is not None
        assert bool((completion.speculative_survival[0, 1] == -1.0).all().item())
        assert float(pool.last_hidden[2].abs().max().item()) > 0.0
        assert float(pool.last_hidden[1].abs().max().item()) > 0.0

        # Replay 2: prefill_row == -1 (decode-only call into the SAME captured W=4 mixed graph).
        _reset_requests_and_pool()
        requests.status[1] = 0
        slot1_gdp_before = pool.gdp(0).recurrent_state[2].clone()
        slot1_conv_before = pool.gdp(0).conv_state[2].clone()
        slot1_hidden_before = pool.last_hidden[2].clone()
        inputs.live_rows.fill_(3)
        inputs.prefill_row.fill_(-1)
        inputs.row_slot_ids.copy_(torch.tensor([0, 2, 3, -1], dtype=torch.int32, device=device))
        inputs.query_lengths.copy_(torch.tensor([width, width, 2, 0], dtype=torch.int32, device=device))
        graph_w4.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(pool.gdp(0).recurrent_state[2], slot1_gdp_before)
        assert torch.equal(pool.gdp(0).conv_state[2], slot1_conv_before)
        assert torch.equal(pool.last_hidden[2], slot1_hidden_before)
        assert requests.consumed_tokens[0].item() >= 5

        # Replay 3: live_rows == 1, prefill_row == 0 (prompt-only call into the SAME captured W=4 mixed graph).
        _reset_requests_and_pool()
        decode_gdp_before = pool.gdp(0).recurrent_state[1].clone()
        decode_conv_before = pool.gdp(0).conv_state[1].clone()
        decode_hidden_before = pool.last_hidden[1].clone()
        inputs.live_rows.fill_(1)
        inputs.prefill_row.fill_(0)
        inputs.row_slot_ids.copy_(torch.tensor([1, -1, -1, -1], dtype=torch.int32, device=device))
        inputs.query_lengths.copy_(torch.tensor([14, 0, 0, 0], dtype=torch.int32, device=device))
        graph_w4.replay()
        torch.cuda.synchronize(device)
        assert requests.consumed_tokens[1].item() == 14
        assert torch.equal(pool.gdp(0).recurrent_state[1], decode_gdp_before)
        assert torch.equal(pool.gdp(0).conv_state[1], decode_conv_before)
        assert torch.equal(pool.last_hidden[1], decode_hidden_before)
        assert spec_ctx.draft_offset[0].item() == 0

        # Replay 4: cross-role duplicate slot -> rejected cleanly with ERROR (32) and zero GDP mutation.
        _reset_requests_and_pool()
        slot1_gdp_before = pool.gdp(0).recurrent_state[2].clone()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.row_slot_ids.copy_(torch.tensor([0, 1, 1, 3], dtype=torch.int32, device=device))
        inputs.query_lengths.copy_(torch.tensor([width, 16, width, 2], dtype=torch.int32, device=device))
        graph_w4.replay()
        torch.cuda.synchronize(device)
        assert requests.status[1].item() == ERROR
        assert requests.error_code[1].item() == 32
        assert requests.consumed_tokens[1].item() == 0
        assert torch.equal(pool.gdp(0).recurrent_state[2], slot1_gdp_before)

        # Replay 5: out-of-range state_row rejection -> masked before gather_rows (no OOB GPU read).
        _reset_requests_and_pool()
        inputs.request_state_rows[1, 0] = 9999  # far outside pool.memory_capacity[0] == 8
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([width, 16, width, 2], dtype=torch.int32, device=device))
        graph_w4.replay()
        torch.cuda.synchronize(device)
        assert requests.status[1].item() == ERROR
        assert requests.error_code[1].item() == 32
        assert requests.consumed_tokens[0].item() >= 5

        # Capture and replay W=1 MTP mixed round in a real CUDA graph (0-alloc + survival reset + OOB safety).
        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([1, 12, 1, 1], dtype=torch.int32, device=device))
        with torch.cuda.stream(stream):
            w1_round()
        stream.synchronize()

        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([1, 12, 1, 1], dtype=torch.int32, device=device))
        graph_w1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_w1, stream=stream):
            w1_round()
        stream.synchronize()

        _reset_requests_and_pool()
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([1, 12, 1, 1], dtype=torch.int32, device=device))
        alloc_before = torch.cuda.memory_allocated(device)
        graph_w1.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before
        assert requests.consumed_tokens[1].item() == 12
        assert requests.consumed_tokens[0].item() == 5
        assert requests.consumed_tokens[2].item() == 6
        assert requests.consumed_tokens[3].item() == 7
        assert (requests.status == RUNNING).all()
        assert completion.speculative_survival is not None
        assert bool((completion.speculative_survival[0] == -1.0).all().item())

        # Out-of-range state_row rejection on W=1 captured graph (covers masked gather_rows in PreparedMixedW1Core).
        _reset_requests_and_pool()
        inputs.request_state_rows[1, 0] = 9999
        inputs.live_rows.fill_(4)
        inputs.prefill_row.fill_(1)
        inputs.query_lengths.copy_(torch.tensor([1, 12, 1, 1], dtype=torch.int32, device=device))
        graph_w1.replay()
        torch.cuda.synchronize(device)
        assert requests.status[1].item() == ERROR
        assert requests.error_code[1].item() == 32
        assert requests.consumed_tokens[0].item() == 5

        w1_round.close()
        w4_round.close()
    _cleanup_cuda()


def _prepare_mxfp4_experts_from_full(
    w1_full: torch.Tensor,
    s1_full: torch.Tensor,
    w2_full: torch.Tensor,
    s2_full: torch.Tensor,
    clamp_scale: float,
    device: torch.device,
    shard: TensorParallelShard,
):
    num_experts, inter, half_lat = (int(d) for d in w1_full.shape)
    d_lat = half_lat * 2
    e0, e1 = shard.partition(inter, alignment=128)
    local_inter = e1 - e0
    w1 = w1_full[:, e0:e1].contiguous().to(device)
    s1 = s1_full[:, e0:e1].contiguous().to(device)
    w2 = w2_full[:, :, e0 // 2 : e1 // 2].contiguous().to(device)
    s2 = s2_full[:, :, e0 // 32 : e1 // 32].contiguous().to(device)
    if device.type != "cuda":
        return RoutedMXFP4Weights(w1_weight=w1, w1_scale=s1, w2_weight=w2, w2_scale=s2)
    from b12x.moe import fused_moe as moe

    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    activation = moe.ActivationSpec(
        mode="a8",
        nonlinearity="clamped_relu2",
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=clamp_scale,
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=activation,
        geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=d_lat, intermediate_size=local_inter),
    )
    packed = moe.PackedWeights(
        w13=w1.clone(),
        w2=w2.clone(),
        w13_block_scales=s1.clone(),
        w2_block_scales=s2.clone(),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    return prepare_experts_weights(plan=plan, weights=packed)


def _synthetic_mistral5_weights_sharded(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    include_mtp: bool = True,
    seed: int = 53,
) -> Mistral5Weights:
    """Build deterministic synthetic Mistral 5 weights sliced identically to ``Mistral5WeightLoader``."""
    cfg.validate_shard(shard)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = cfg.dim
    hidden_dim = cfg.hidden_dim
    num_res = cfg.wide_residual.num_residuals

    def _randn(shape: tuple[int, ...], scale: float = 0.04, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=dtype) * scale)

    def _mlp(inter: int = hidden_dim) -> UngatedMLPWeights:
        w1_full = _randn((inter, dim))
        w2_full = _randn((dim, inter))
        i0, i1 = shard.partition(inter, alignment=32)
        return UngatedMLPWeights(
            w1=w1_full[i0:i1].contiguous().to(device),
            w2=w2_full[:, i0:i1].contiguous().to(device),
        )

    def _wide() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            write_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
            retention_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        )

    def _gdp() -> GDPWeights:
        g = cfg.gdp
        h0, h1 = shard.partition(g.n_v_heads)
        q0, q1 = shard.partition(g.q_dim, alignment=g.qk_head_dim)
        k0, k1 = shard.partition(g.k_dim, alignment=g.num_householder * g.qk_head_dim)
        v0, v1 = shard.partition(g.v_dim, alignment=g.num_householder * g.v_head_dim)
        o0, o1 = shard.partition(g.output_dim, alignment=g.v_head_dim)
        b0, b1 = shard.partition(g.beta_dim, alignment=g.num_householder)

        wq = _randn((g.q_dim, dim))
        wk = _randn((g.k_dim, dim))
        wv = _randn((g.v_dim, dim))
        wog = _randn((g.output_dim, dim))
        w_decay = _randn((g.n_v_heads, dim))
        w_beta = _randn((g.beta_dim, dim))
        wo_full = _randn((dim, g.output_dim))
        qc = _randn((g.q_dim, g.conv_kernel_size), scale=0.08)
        kc = _randn((g.k_dim, g.conv_kernel_size), scale=0.08)
        vc = _randn((g.v_dim, g.conv_kernel_size), scale=0.08)
        a_log = torch.full((g.n_v_heads,), -1.0, dtype=torch.float32)
        dt_bias = torch.zeros((g.n_v_heads,), dtype=torch.float32)
        o_norm = torch.ones((g.output_dim,), dtype=torch.bfloat16)

        return GDPWeights(
            wqkv_gate=torch.cat((wq[q0:q1], wk[k0:k1], wv[v0:v1], wog[o0:o1]), dim=0).contiguous().to(device),
            w_decay_beta=torch.cat((w_decay[h0:h1], w_beta[b0:b1]), dim=0).contiguous().to(device),
            wo=wo_full[:, o0:o1].contiguous().to(device),
            conv1d=torch.cat((qc[q0:q1], kc[k0:k1], vc[v0:v1]), dim=0).contiguous().to(device),
            A_log=a_log[h0:h1].contiguous().to(device),
            dt_bias=dt_bias[h0:h1].contiguous().to(device),
            o_norm=o_norm[o0:o1].contiguous().to(device),
            q_dim=q1 - q0,
            k_dim=k1 - k0,
            v_dim=v1 - v0,
            output_dim=o1 - o0,
            local_heads=h1 - h0,
        )

    def _mqa() -> SparseMQAWeights:
        q_total = cfg.n_heads * cfg.head_dim
        kv_size = cfg.n_kv_heads * cfg.head_dim
        q0, q1 = shard.partition(q_total, alignment=cfg.head_dim)
        wq = _randn((q_total, dim))
        wk = _randn((kv_size, dim))
        wv = _randn((kv_size, dim))
        wo_full = _randn((dim, q_total))
        indexer = DSAIndexerWeights(
            q_input_norm_weight=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            q_input_norm_bias=torch.zeros((dim,), device=device, dtype=torch.bfloat16),
            wq_b=_randn((cfg.dsa.n_heads * cfg.dsa.head_dim, dim)).to(device),
            wk_weights_proj=_randn((cfg.dsa.head_dim + cfg.dsa.n_heads, dim)).to(device),
            k_norm_weight=torch.ones((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
            k_norm_bias=torch.zeros((cfg.dsa.head_dim,), device=device, dtype=torch.bfloat16),
            head_dim=cfg.dsa.head_dim,
            n_heads=cfg.dsa.n_heads,
        )
        return SparseMQAWeights(
            qkv_proj=torch.cat((wq[q0:q1], wk, wv), dim=0).contiguous().to(device),
            wo=wo_full[:, q0:q1].contiguous().to(device),
            indexer=indexer,
            q_size=q1 - q0,
            kv_size=kv_size,
            local_q_heads=(q1 - q0) // cfg.head_dim,
        )

    blocks: list[BlockWeights] = []
    for spec in cfg.blocks:
        mixer = _gdp() if spec.is_gdp else _mqa()
        has_ffn = spec.ffn_type != "none"
        blocks.append(
            BlockWeights(
                spec=spec,
                attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
                attention_connection=_wide(),
                mixer=mixer,
                ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16) if has_ffn else None,
                ffn_connection=_wide() if has_ffn else None,
                ffn=_mlp() if has_ffn else None,
            )
        )

    mtp_w = None
    if include_mtp:
        moe_cfg = cfg.moe
        d_lat = moe_cfg.expert_latent_dim
        d_ff = moe_cfg.expert_hidden_dim
        num_e = moe_cfg.num_experts
        w1_full = torch.randint(0, 256, (num_e, d_ff, d_lat // 2), generator=gen, dtype=torch.uint8)
        s1_full = torch.randint(120, 128, (num_e, d_ff, d_lat // 32), generator=gen, dtype=torch.uint8)
        w2_full = torch.randint(0, 256, (num_e, d_lat, d_ff // 2), generator=gen, dtype=torch.uint8)
        s2_full = torch.randint(120, 128, (num_e, d_lat, d_ff // 32), generator=gen, dtype=torch.uint8)
        mtp_moe = LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=None,
            gate=_randn((num_e, dim)).to(device),
            router_biases=torch.zeros((num_e,), device=device, dtype=torch.float32),
            routed_expert_down_proj=_randn((d_lat, dim)).to(device),
            routed_expert_norm=torch.ones((d_lat,), device=device, dtype=torch.bfloat16),
            routed_expert_up_proj=_randn((dim, d_lat)).to(device),
            experts=_prepare_mxfp4_experts_from_full(
                w1_full, s1_full, w2_full, s2_full, cfg.squared_relu_tanh_clamp_scale, device, shard
            ),
            shared_experts=_mlp(inter=moe_cfg.shared_intermediate_dim),
        )
        mtp_linear_full = _randn((dim, 2 * dim))
        c0, c1 = shard.partition(2 * dim, alignment=32)
        mtp_w = MTPWeights(
            norm_e=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            norm_h=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            linear=mtp_linear_full[:, c0:c1].contiguous().to(device),
            norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            attention=_mqa(),
            ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            ffn=mtp_moe,
        )

    embedding = _randn((cfg.vocab_size, dim), scale=0.05).to(device)
    lm_head_full = _randn((cfg.vocab_size, dim), scale=0.08)
    v0, v1 = shard.partition(cfg.vocab_size)
    return Mistral5Weights(
        config=cfg,
        shard=shard,
        embedding=embedding,
        readout_logit=torch.zeros((num_res,), device=device, dtype=torch.float32),
        norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        lm_head=lm_head_full[v0:v1].contiguous().to(device),
        blocks=tuple(blocks),
        mtp=mtp_w,
        allocated_bytes=0,
    )


def _seed_mixed_pool_and_requests(
    *,
    cfg: Mistral5Config,
    shard: TensorParallelShard,
    pool: Mistral5StatePool,
    requests: DeviceRequestState,
    inputs: BatchInputs,
    spec_ctx: _SpeculativeContext,
    completion: CompletionOutputs,
    batch: int,
    tokens: int,
    device: torch.device,
) -> None:
    """Populate deterministic initial state shared by TP=1 reference and TP=2 DCP ranks."""
    pool.clear_for_preparation()
    gen = torch.Generator(device="cpu").manual_seed(909)
    # Non-zero last_hidden for active request state rows 1..4 so both halves of column-sharded mtp.linear contribute.
    seed_hidden = (torch.randn((batch, cfg.dim), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    pool.last_hidden[1 : batch + 1].copy_(seed_hidden)

    # Non-zero initial GDP recurrent & conv history for continuing decode slots (state rows 1, 3, 4 -> slots 0, 2, 3).
    g = cfg.gdp
    h0, h1 = shard.partition(g.n_v_heads)
    q0, q1 = shard.partition(g.q_dim, alignment=g.qk_head_dim)
    k0, k1 = shard.partition(g.k_dim, alignment=g.num_householder * g.qk_head_dim)
    v0, v1 = shard.partition(g.v_dim, alignment=g.num_householder * g.v_head_dim)
    hist_w = g.conv_kernel_size - 1
    full_rec = torch.randn((batch, g.n_v_heads, g.v_head_dim, g.qk_head_dim), generator=gen, dtype=torch.float32) * 0.05
    full_conv = torch.randn((batch, g.conv_dim, hist_w), generator=gen, dtype=torch.bfloat16) * 0.05
    full_rec[1].zero_()  # slot 1 is a fresh prompt (consumed_tokens == 0)
    full_conv[1].zero_()
    pool.gdp(0).recurrent_state[1 : batch + 1].copy_(full_rec[:, h0:h1].contiguous().to(device))
    local_conv = torch.cat(
        (
            full_conv[:, q0:q1],
            full_conv[:, g.q_dim + k0 : g.q_dim + k1],
            full_conv[:, g.q_dim + g.k_dim + v0 : g.q_dim + g.k_dim + v1],
        ),
        dim=1,
    )
    pool.gdp(0).conv_state[1 : batch + 1, :, :hist_w].copy_(local_conv.contiguous().to(device))

    requests.generation.fill_(1)
    requests.status.fill_(RUNNING)
    requests.error_code.zero_()
    # Slot 0: mid-page greedy decode; Slot 1: fresh greedy prompt crossing DCP page boundary 128;
    # Slot 2: greedy decode crossing DCP page boundary 128; Slot 3: stochastic min_p decode at draft_pos=0.
    requests.consumed_tokens.copy_(torch.tensor([4, 0, 127, 1], dtype=torch.int64, device=device))
    requests.generated_tokens.zero_()
    requests.pending_token.copy_(torch.tensor([11, -1, 13, 14], dtype=torch.int64, device=device))
    requests.max_new_tokens.fill_(64)
    requests.seed.copy_(torch.tensor([101, 202, 303, 404], dtype=torch.int64, device=device))
    requests.parameters.zero_()
    # Flare RequestAdmission requires temperature > 0 (PreparedSampling divides x / temperature);
    # use temperature=1e-4 with top_k=1 for deterministic greedy parity across PreparedSampling,
    # PreparedDraftDistribution, PreparedSpeculativeDistributions, and PreparedVocabularySoftmax.
    requests.parameters[:3, 0].fill_(1e-4)  # greedy (valid positive FP32 temp + top_k=1)
    requests.parameters[:3, 1].fill_(1.0)
    requests.parameters[:3, 2].fill_(0.0)
    requests.parameters[:3, 3].fill_(1.0)
    requests.parameters[3, 0].fill_(1.0)  # Mistral 5 default stochastic (temp=1.0, min_p=0.005)
    requests.parameters[3, 1].fill_(1.0)
    requests.parameters[3, 2].fill_(0.005)
    requests.parameters[3, 3].fill_(1.0)
    requests.top_k[:3].fill_(1)
    requests.top_k[3].fill_(-1)
    requests.eos_count.zero_()
    requests.grammar_enabled.zero_()

    spec_ctx.draft_offset.zero_()
    spec_ctx.draft_generation.zero_()
    completion.records.zero_()
    completion.logprobs.zero_()
    completion.requested.fill_(1)
    if completion.speculative_survival is not None:
        completion.speculative_survival.fill_(-1.0)

    inputs.page_tables.fill_(-1)
    spec_ctx.draft_tables.fill_(-1)
    for s in range(batch):
        inputs.request_state_rows[s, 0] = s + 1
        for blk in range(4):
            inputs.page_tables[s, blk] = s * 4 + blk
            spec_ctx.draft_tables[s, blk] = 16 + s * 4 + blk
    inputs.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device))
    inputs.row_generations.fill_(1)
    inputs.sample_enabled.fill_(1)
    toks = (torch.arange(tokens, dtype=torch.int64, device=device) * 17 + 5) % cfg.vocab_size
    inputs.token_ids.copy_(toks)


def _run_tp1_mixed_reference(
    cfg: Mistral5Config,
    *,
    batch: int,
    width: int,
    prefill: int,
    blocks: int,
    prompt_len: int,
    device: torch.device,
    seed: int = 53,
) -> dict[str, torch.Tensor]:
    """Run the identical synthetic W=4 and W=1 mixed rounds on TP=1 as a numerical parity reference."""
    shard = TensorParallelShard(0, 1)
    weights = _synthetic_mistral5_weights_sharded(cfg, device, shard=shard, include_mtp=True, seed=seed)
    tokens_w4 = mixed_token_capacity(batch, width, prefill)
    pool = Mistral5StatePool.for_model(
        cfg, slots=8, pages=64, device=device, shard=shard, speculative_tokens=3, include_mtp=True, mtp_trailing_pages=True
    )
    requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=batch)
    inputs = BatchInputs.allocate(tokens_w4, blocks, device, capacity=batch, mixed=True)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
    prompt_completion = completion.private()
    decode_completion = completion.private()

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        device=device,
        checkpoint="test-mixed-tp1-ref",
        workload_schema="mistral5-hybrid-tp-v1",
        numerical_policy="default",
    ) as session:
        ws = DecoderWorkspaces.create(device, stream_overlap=False)
        session.register_scratch(ws.main)
        spec_ctx = _SpeculativeContext(
            weights,
            pool,
            requests,
            inputs,
            workspaces=ws,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            max_prefill_tokens=tokens_w4,
            decode_batch_capacities=(batch,),
            absorb_capacities=(batch, batch * width, prefill),
            max_verify_tokens=batch * width,
            min_verify_tokens=batch,
            max_draft_tokens=width - 1,
            stream_overlap=False,
            max_conv_batch=batch,
            max_record_slots=batch * width,
        )
        shared_scratch = DecoderScratch.allocate(
            tokens_w4, cfg, device, logit_rows=mixed_sample_rows(batch, width), allocate_mxfp8=False
        )
        shared_gdp_scratch = MixedGDPScratch.allocate(prefill, batch * width, cfg.gdp, device)
        shared_mtp_scratch = MixedPromptMTPScratch.allocate(prefill, batch, cfg.dim, device)
        shared_tpt = torch.zeros((tokens_w4, blocks), dtype=torch.int32, device=device)

        w1_core = PreparedMixedW1Core(
            weights=weights,
            pool=pool,
            requests=requests,
            inputs=inputs,
            workspaces=ws,
            shared_prefill_scratch=shared_scratch,
            shared_mixed_gdp_scratch=shared_gdp_scratch,
            completion=completion,
            prompt_completion=prompt_completion,
            decode_completion=decode_completion,
            frame=frame,
            sequence=sequence,
            session=session,
            runtime=None,
            prefill_runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            context=None,
            batch=batch,
            prefill=prefill,
            stream_overlap=False,
            indexer_supertile_k=0,
            page_tokens=PAGE_TOKENS,
            name="tp1ref.mixed4x1",
            shared_token_page_table=shared_tpt,
        )
        w1_round = PreparedMixedW1Round(w1_core, spec_ctx=spec_ctx, prompt_mtp_scratch=shared_mtp_scratch)
        w4_round = PreparedMixedSpeculativeRound(
            spec_ctx,
            batch=batch,
            width=width,
            prefill=prefill,
            name="tp1ref.mixed4x4",
            shared_prefill_scratch=shared_scratch,
            shared_mixed_gdp_scratch=shared_gdp_scratch,
            prompt_mtp_scratch=shared_mtp_scratch,
            prompt_completion=prompt_completion,
            decode_completion=decode_completion,
            prefill_runtime=None,
            stream_overlap=False,
            indexer_supertile_k=0,
            shared_token_page_table=shared_tpt,
        )
        session.tune(show_progress=False)
        session.freeze()
        hist_w = cfg.gdp.conv_kernel_size - 1

        try:
            _seed_mixed_pool_and_requests(
                cfg=cfg,
                shard=shard,
                pool=pool,
                requests=requests,
                inputs=inputs,
                spec_ctx=spec_ctx,
                completion=completion,
                batch=batch,
                tokens=tokens_w4,
                device=device,
            )
            inputs.live_rows.fill_(batch)
            inputs.prefill_row.fill_(1)
            inputs.query_lengths.copy_(torch.tensor([width, prompt_len, width, 2], dtype=torch.int32, device=device))
            w4_round()
            torch.cuda.synchronize(device)
            assert w4_round.mixed_decoder.scratch.logits is not None
            out = {
                "w4_logits": w4_round.mixed_decoder.scratch.logits.detach().cpu().clone(),
                "w4_consumed": requests.consumed_tokens.detach().cpu().clone(),
                "w4_pending": requests.pending_token.detach().cpu().clone(),
                "w4_records": completion.records[0].detach().cpu().clone(),
                "w4_logprobs": completion.logprobs[0].detach().cpu().clone(),
                "w4_rec": pool.gdp(0).recurrent_state[1 : batch + 1].detach().cpu().clone(),
                "w4_conv": pool.gdp(0).conv_state[1 : batch + 1, :, :hist_w].detach().cpu().clone(),
            }

            _seed_mixed_pool_and_requests(
                cfg=cfg,
                shard=shard,
                pool=pool,
                requests=requests,
                inputs=inputs,
                spec_ctx=spec_ctx,
                completion=completion,
                batch=batch,
                tokens=tokens_w4,
                device=device,
            )
            inputs.live_rows.fill_(batch)
            inputs.prefill_row.fill_(1)
            inputs.query_lengths.copy_(torch.tensor([1, prompt_len, 1, 1], dtype=torch.int32, device=device))
            w1_round()
            torch.cuda.synchronize(device)
            assert w1_core.mixed_decoder.scratch.logits is not None
            out.update(
                {
                    "w1_logits": w1_core.mixed_decoder.scratch.logits.detach().cpu().clone(),
                    "w1_consumed": requests.consumed_tokens.detach().cpu().clone(),
                    "w1_pending": requests.pending_token.detach().cpu().clone(),
                    "w1_records": completion.records[0].detach().cpu().clone(),
                    "w1_rec": pool.gdp(0).recurrent_state[1 : batch + 1].detach().cpu().clone(),
                    "w1_conv": pool.gdp(0).conv_state[1 : batch + 1, :, :hist_w].detach().cpu().clone(),
                }
            )
            return out
        finally:
            w1_core.mixed_decoder.close()
            w4_round.mixed_decoder.close()
            w1_round.close()
            w4_round.close()


def _mistral5_tp2_mixed_parity_rank(rank: int, rendezvous: str) -> None:
    from datetime import timedelta

    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation

    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.collectives import (
        _collective_reserve_sms,
        create_all_gather_runtime,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.head_exchange import create_head_exchange
    from hyperflare_recipes.recipes.mistral5.attention import DCP_COMM_STREAM_PURPOSE
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        _SIDE_STREAM_PURPOSE,
        _coalesced_moe_all_reduce_tokens,
        _logprob_summary_columns,
        _sampling_summary_columns,
    )
    from hyperflare_recipes.recipes.mistral5.dcp import ContextParallel, ContextShards

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=180),
    )

    cfg = _synthetic_mistral5_config(include_mtp=True)
    batch, width, prefill, blocks = 4, 4, 256, 8
    prompt_len = 132  # crosses DCP logical page boundary (128 tokens)
    tokens_w4 = mixed_token_capacity(batch, width, prefill)  # 268 (> SLICE_ROWS=256 and non-128-aligned)
    hist_w = cfg.gdp.conv_kernel_size - 1
    tp2_summary: dict[str, torch.Tensor] | None = None

    try:
        shard = TensorParallelShard(rank, 2)
        weights = _synthetic_mistral5_weights_sharded(cfg, device, shard=shard, include_mtp=True, seed=53)
        coordinator = CollectivePreparation(dist.group.WORLD)
        ar_rt = create_all_reduce_runtime(
            dist.group.WORLD,
            device,
            max_tokens=_coalesced_moe_all_reduce_tokens(max(tokens_w4, 2 * batch), cfg),
            hidden_size=cfg.dim,
        )
        vocab_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=128, columns=2 * cfg.vocab_size
        )
        sampling_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=batch * width, columns=_sampling_summary_columns(2, width)
        )
        logprob_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=batch * width, columns=_logprob_summary_columns(2)
        )
        head_rt = create_head_exchange(
            dist.group.WORLD, device, max_rows=256, heads=cfg.n_heads, head_dim=cfg.head_dim
        )
        cand_rt = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=256, columns=2 * cfg.dsa.topk * 2
        )
        shards = ContextShards.on(rank, 2, device)
        dcp_ctx = ContextParallel(
            shards=shards, heads=head_rt, candidates=cand_rt, coordinator=coordinator, remote=False
        )

        try:
            pool = Mistral5StatePool.for_model(
                cfg,
                slots=8,
                pages=64,
                device=device,
                shard=shard,
                speculative_tokens=3,
                include_mtp=True,
                mtp_trailing_pages=True,
                page_tokens=shards.page_tokens,
            )
            requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=batch)
            inputs = BatchInputs.allocate(tokens_w4, blocks, device, capacity=batch, mixed=True)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.ones(1, dtype=torch.int64, device=device)
            completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
            prompt_completion = completion.private()
            decode_completion = completion.private()

            with RecordedPreparationSession(
                compile_workers=2,
                autotune_effort="off",
                device=device,
                checkpoint="test-mixed-tp2-dcp",
                workload_schema="mistral5-hybrid-tp-v1",
                numerical_policy="default",
                coordinator=coordinator,
            ) as session:
                min_reserve_sms = max(
                    _collective_reserve_sms(dcp_ctx.heads),
                    _collective_reserve_sms(dcp_ctx.candidates),
                )
                ws = DecoderWorkspaces.create(
                    device, stream_overlap=True, runtime=ar_rt, min_reserve_sms=min_reserve_sms
                )
                session.register_scratch(ws.main)
                session.add_auxiliary_streams(
                    [
                        side_streams.side_stream(device, _SIDE_STREAM_PURPOSE),
                        side_streams.side_stream(device, DCP_COMM_STREAM_PURPOSE, high_priority=True),
                    ]
                )
                spec_ctx = _SpeculativeContext(
                    weights,
                    pool,
                    requests,
                    inputs,
                    workspaces=ws,
                    completion=completion,
                    frame=frame,
                    sequence=sequence,
                    session=session,
                    runtime=ar_rt,
                    prefill_runtime=ar_rt,
                    vocabulary_runtime=vocab_rt,
                    coordinator=coordinator,
                    sampling_runtime=sampling_rt,
                    logprob_runtime=logprob_rt,
                    max_prefill_tokens=tokens_w4,
                    decode_batch_capacities=(batch,),
                    absorb_capacities=(batch, batch * width, prefill),
                    max_verify_tokens=batch * width,
                    min_verify_tokens=batch,
                    max_draft_tokens=width - 1,
                    stream_overlap=True,
                    context=dcp_ctx,
                    page_tokens=shards.page_tokens,
                    max_conv_batch=batch,
                    max_record_slots=batch * width,
                )
                assert spec_ctx.vocabulary_parallel is True
                assert spec_ctx.shards is shards

                shared_scratch = DecoderScratch.allocate(
                    tokens_w4,
                    cfg,
                    device,
                    world_size=2,
                    logit_rows=mixed_sample_rows(batch, width),
                    full_logit_rows=mixed_sample_rows(batch, 1),
                    compute_logits=True,
                    context_parallel=True,
                    remote=False,
                    gather_logits=True,
                    allocate_mxfp8=False,
                )
                shared_gdp_scratch = MixedGDPScratch.allocate(
                    prefill, batch * width, cfg.gdp, device, world_size=2
                )
                shared_mtp_scratch = MixedPromptMTPScratch.allocate(prefill, batch, cfg.dim, device)
                shared_tpt = torch.zeros((tokens_w4, blocks), dtype=torch.int32, device=device)

                w1_core = PreparedMixedW1Core(
                    weights=weights,
                    pool=pool,
                    requests=requests,
                    inputs=inputs,
                    workspaces=ws,
                    shared_prefill_scratch=shared_scratch,
                    shared_mixed_gdp_scratch=shared_gdp_scratch,
                    completion=completion,
                    prompt_completion=prompt_completion,
                    decode_completion=decode_completion,
                    frame=frame,
                    sequence=sequence,
                    session=session,
                    runtime=ar_rt,
                    prefill_runtime=ar_rt,
                    vocabulary_runtime=vocab_rt,
                    coordinator=coordinator,
                    context=dcp_ctx,
                    batch=batch,
                    prefill=prefill,
                    stream_overlap=True,
                    indexer_supertile_k=0,
                    page_tokens=shards.page_tokens,
                    name="tp2.mixed4x1p256",
                    shared_token_page_table=shared_tpt,
                )
                w1_round = PreparedMixedW1Round(
                    w1_core, spec_ctx=spec_ctx, prompt_mtp_scratch=shared_mtp_scratch
                )
                w4_round = PreparedMixedSpeculativeRound(
                    spec_ctx,
                    batch=batch,
                    width=width,
                    prefill=prefill,
                    name="tp2.mixed4x4p256",
                    shared_prefill_scratch=shared_scratch,
                    shared_mixed_gdp_scratch=shared_gdp_scratch,
                    prompt_mtp_scratch=shared_mtp_scratch,
                    prompt_completion=prompt_completion,
                    decode_completion=decode_completion,
                    prefill_runtime=ar_rt,
                    stream_overlap=True,
                    indexer_supertile_k=0,
                    shared_token_page_table=shared_tpt,
                )
                assert w4_round.vocabulary_parallel is True
                assert w4_round.prompt_vocab_gather is not None
                assert w4_round.sharded_proposal is not None
                assert w4_round.sharded_logprobs is not None
                session.tune(show_progress=False)
                session.freeze()

                def _reset() -> None:
                    _seed_mixed_pool_and_requests(
                        cfg=cfg,
                        shard=shard,
                        pool=pool,
                        requests=requests,
                        inputs=inputs,
                        spec_ctx=spec_ctx,
                        completion=completion,
                        batch=batch,
                        tokens=tokens_w4,
                        device=device,
                    )

                def _sync_ranks() -> None:
                    torch.cuda.synchronize(device)
                    dist.barrier()

                try:
                    # 1. Eager warmup + CUDA DCP populate_mixed_metadata ownership & sentinel verification.
                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(
                        torch.tensor([width, prompt_len, width, 2], dtype=torch.int32, device=device)
                    )
                    stream = torch.cuda.Stream(device=device)
                    _sync_ranks()
                    with torch.cuda.stream(stream):
                        w4_round()
                    stream.synchronize()
                    dist.barrier()

                    mqa = w4_round.mixed_metadata.sparse_mqa
                    live_tot = int(w4_round.mixed_metadata.gdp.num_tokens.item())
                    assert live_tot == width + prompt_len + width + 2
                    assert mqa.local_positions is not None
                    assert (mqa.request_ids[live_tot:] == -1).all()
                    assert (mqa.positions[live_tot:] == -1).all()
                    assert (mqa.slots[live_tot:] == -1).all()
                    assert (mqa.cache_lengths[live_tot:] == 0).all()
                    assert (mqa.local_positions[live_tot:] == -1).all()
                    assert int(w4_round.decode_gdp.state_slot_ids[1].item()) == -1
                    owned_peers: list[list[int] | None] = [None, None]
                    dist.all_gather_object(owned_peers, (mqa.slots >= 0).to(torch.int32).cpu().tolist())
                    assert owned_peers[0] is not None and owned_peers[1] is not None
                    owned_sum = [a + b for a, b in zip(owned_peers[0], owned_peers[1], strict=True)]
                    assert all(v == 1 for v in owned_sum[:live_tot])
                    assert all(v == 0 for v in owned_sum[live_tot:])

                    # 2. Capture W=4 speculative mixed round into a real CUDA graph on both ranks.
                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(
                        torch.tensor([width, prompt_len, width, 2], dtype=torch.int32, device=device)
                    )
                    _sync_ranks()
                    graph_w4 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_w4, stream=stream):
                        w4_round()
                    stream.synchronize()
                    dist.barrier()

                    # Replay 1 (W=4 mixed): 0-alloc check + cross-rank bit-exact + FP64 logprobs.
                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(
                        torch.tensor([width, prompt_len, width, 2], dtype=torch.int32, device=device)
                    )
                    _sync_ranks()
                    alloc_before = torch.cuda.memory_allocated(device)
                    graph_w4.replay()
                    torch.cuda.synchronize(device)
                    assert torch.cuda.memory_allocated(device) == alloc_before
                    dist.barrier()

                    assert int(requests.consumed_tokens[1].item()) == prompt_len
                    assert int(requests.pending_token[1].item()) >= 0, (
                        f"prompt pending_token unset: status={requests.status.tolist()} "
                        f"error_code={requests.error_code.tolist()}"
                    )
                    assert int(spec_ctx.draft_offset[1].item()) == 0
                    assert int(requests.consumed_tokens[0].item()) >= 5
                    assert int(requests.consumed_tokens[2].item()) >= 128
                    assert int(requests.consumed_tokens[3].item()) >= 2
                    assert int(spec_ctx.draft_offset[0].item()) == 4 * (width - 1)
                    assert (requests.status == RUNNING).all()
                    assert completion.speculative_survival is not None
                    assert bool((completion.speculative_survival[0, 1] == -1.0).all().item())

                    assert w4_round._prompt_full_logits is not None
                    assert w4_round.mixed_decoder.scratch.local_logits is not None
                    rank_w4_payload = {
                        "consumed": requests.consumed_tokens.detach().cpu().tolist(),
                        "pending": requests.pending_token.detach().cpu().tolist(),
                        "draft_offset": spec_ctx.draft_offset.detach().cpu().tolist(),
                        "records": completion.records[0].detach().cpu().tolist(),
                        "logprobs": completion.logprobs[0].detach().cpu().tolist(),
                        "survival": completion.speculative_survival[0].detach().cpu().tolist(),
                        "prompt_logits": w4_round._prompt_full_logits.detach().cpu(),
                        "local_logits": w4_round.mixed_decoder.scratch.local_logits[: batch * width]
                        .detach()
                        .cpu()
                        .clone(),
                        "rec": pool.gdp(0).recurrent_state[1 : batch + 1].detach().cpu().clone(),
                        "conv": pool.gdp(0).conv_state[1 : batch + 1, :, :hist_w].detach().cpu().clone(),
                    }
                    all_w4: list[dict | None] = [None, None]
                    dist.all_gather_object(all_w4, rank_w4_payload)
                    r0_w4, r1_w4 = all_w4[0], all_w4[1]
                    assert r0_w4 is not None and r1_w4 is not None
                    for key in ("consumed", "pending", "draft_offset", "records", "logprobs", "survival"):
                        assert r0_w4[key] == r1_w4[key], f"TP2 W=4 rank mismatch on {key}"
                    assert torch.equal(r0_w4["prompt_logits"], r1_w4["prompt_logits"])

                    # Verify published FP32 logprobs against exact FP64 logsumexp of gathered full logits.
                    full_w4_decode = torch.cat((r0_w4["local_logits"], r1_w4["local_logits"]), dim=-1).view(
                        batch, width, cfg.vocab_size
                    )
                    full_w4_prompt = r0_w4["prompt_logits"]
                    full_w4_all = torch.cat((full_w4_decode.view(batch * width, cfg.vocab_size), full_w4_prompt), dim=0)
                    before_map = {0: 4, 2: 127, 3: 1}
                    for s, b_before in before_map.items():
                        emitted_n = int(requests.consumed_tokens[s].item()) - b_before
                        assert 1 <= emitted_n <= width
                        for j in range(emitted_n):
                            tok_j = int(completion.records[0, s, VECTOR_TOKENS_FIELD + j].item())
                            assert int(completion.logprobs[0, s, j, 0].item()) == tok_j
                            got_lp = float(completion.logprobs[0, s, j, 1:2].view(torch.float32).item())
                            row_l = full_w4_decode[s, j].double()
                            ref_lp = float((row_l[tok_j] - torch.logsumexp(row_l, dim=-1)).item())
                            assert abs(got_lp - ref_lp) < 1e-4, f"slot {s} step {j} logprob mismatch: {got_lp} vs {ref_lp}"
                    p_tok = int(requests.pending_token[1].item())
                    assert int(completion.logprobs[0, 1, 0, 0].item()) == p_tok
                    got_p_lp = float(completion.logprobs[0, 1, 0, 1:2].view(torch.float32).item())
                    p_l = full_w4_prompt[0].double()
                    ref_p_lp = float((p_l[p_tok] - torch.logsumexp(p_l, dim=-1)).item())
                    assert abs(got_p_lp - ref_p_lp) < 1e-4, f"prompt logprob mismatch: {got_p_lp} vs {ref_p_lp}"

                    # Replay 2 (W=4 prefill_row == -1 decode-only): prompt slot 1 untouched on both ranks.
                    _reset()
                    requests.status[1] = 0
                    slot1_rec_before = pool.gdp(0).recurrent_state[2].clone()
                    slot1_conv_before = pool.gdp(0).conv_state[2].clone()
                    slot1_hid_before = pool.last_hidden[2].clone()
                    inputs.live_rows.fill_(3)
                    inputs.prefill_row.fill_(-1)
                    inputs.row_slot_ids.copy_(torch.tensor([0, 2, 3, -1], dtype=torch.int32, device=device))
                    inputs.query_lengths.copy_(torch.tensor([width, width, 2, 0], dtype=torch.int32, device=device))
                    _sync_ranks()
                    graph_w4.replay()
                    torch.cuda.synchronize(device)
                    dist.barrier()
                    assert torch.equal(pool.gdp(0).recurrent_state[2], slot1_rec_before)
                    assert torch.equal(pool.gdp(0).conv_state[2], slot1_conv_before)
                    assert torch.equal(pool.last_hidden[2], slot1_hid_before)
                    assert int(requests.consumed_tokens[0].item()) >= 5
                    assert int(requests.consumed_tokens[2].item()) >= 128

                    # Replay 3 (W=4 prompt-only): decode slot 0 untouched on both ranks.
                    _reset()
                    slot0_rec_before = pool.gdp(0).recurrent_state[1].clone()
                    slot0_conv_before = pool.gdp(0).conv_state[1].clone()
                    slot0_hid_before = pool.last_hidden[1].clone()
                    inputs.live_rows.fill_(1)
                    inputs.prefill_row.fill_(0)
                    inputs.row_slot_ids.copy_(torch.tensor([1, -1, -1, -1], dtype=torch.int32, device=device))
                    inputs.query_lengths.copy_(torch.tensor([14, 0, 0, 0], dtype=torch.int32, device=device))
                    _sync_ranks()
                    graph_w4.replay()
                    torch.cuda.synchronize(device)
                    dist.barrier()
                    assert int(requests.consumed_tokens[1].item()) == 14
                    assert torch.equal(pool.gdp(0).recurrent_state[1], slot0_rec_before)
                    assert torch.equal(pool.gdp(0).conv_state[1], slot0_conv_before)
                    assert torch.equal(pool.last_hidden[1], slot0_hid_before)
                    assert int(spec_ctx.draft_offset[0].item()) == 0

                    # Replay 4 (W=4 cross-role duplicate slot): rejected with ERROR (32) + zero GDP mutation.
                    _reset()
                    slot1_rec_before = pool.gdp(0).recurrent_state[2].clone()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.row_slot_ids.copy_(torch.tensor([0, 1, 1, 3], dtype=torch.int32, device=device))
                    inputs.query_lengths.copy_(
                        torch.tensor([width, prompt_len, width, 2], dtype=torch.int32, device=device)
                    )
                    _sync_ranks()
                    graph_w4.replay()
                    torch.cuda.synchronize(device)
                    dist.barrier()
                    assert int(requests.status[1].item()) == ERROR
                    assert int(requests.error_code[1].item()) == 32
                    assert int(requests.consumed_tokens[1].item()) == 0
                    assert torch.equal(pool.gdp(0).recurrent_state[2], slot1_rec_before)

                    # 3. Capture & 0-alloc replay W=1 MTP mixed round on both ranks.
                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(torch.tensor([1, prompt_len, 1, 1], dtype=torch.int32, device=device))
                    _sync_ranks()
                    with torch.cuda.stream(stream):
                        w1_round()
                    stream.synchronize()
                    dist.barrier()

                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(torch.tensor([1, prompt_len, 1, 1], dtype=torch.int32, device=device))
                    _sync_ranks()
                    graph_w1 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph_w1, stream=stream):
                        w1_round()
                    stream.synchronize()
                    dist.barrier()

                    _reset()
                    inputs.live_rows.fill_(batch)
                    inputs.prefill_row.fill_(1)
                    inputs.query_lengths.copy_(torch.tensor([1, prompt_len, 1, 1], dtype=torch.int32, device=device))
                    _sync_ranks()
                    alloc_before = torch.cuda.memory_allocated(device)
                    graph_w1.replay()
                    torch.cuda.synchronize(device)
                    assert torch.cuda.memory_allocated(device) == alloc_before
                    dist.barrier()

                    assert int(requests.consumed_tokens[1].item()) == prompt_len
                    assert int(requests.consumed_tokens[0].item()) == 5
                    assert int(requests.consumed_tokens[2].item()) == 128
                    assert int(requests.consumed_tokens[3].item()) == 2
                    assert (requests.status == RUNNING).all()
                    assert w1_core.mixed_decoder.scratch.logits is not None
                    rank_w1_payload = {
                        "consumed": requests.consumed_tokens.detach().cpu().tolist(),
                        "pending": requests.pending_token.detach().cpu().tolist(),
                        "records": completion.records[0].detach().cpu().tolist(),
                        "logprobs": completion.logprobs[0].detach().cpu().tolist(),
                        "logits": w1_core.mixed_decoder.scratch.logits.detach().cpu().clone(),
                        "rec": pool.gdp(0).recurrent_state[1 : batch + 1].detach().cpu().clone(),
                        "conv": pool.gdp(0).conv_state[1 : batch + 1, :, :hist_w].detach().cpu().clone(),
                    }
                    all_w1: list[dict | None] = [None, None]
                    dist.all_gather_object(all_w1, rank_w1_payload)
                    r0_w1, r1_w1 = all_w1[0], all_w1[1]
                    assert r0_w1 is not None and r1_w1 is not None
                    for key in ("consumed", "pending", "records", "logprobs"):
                        assert r0_w1[key] == r1_w1[key], f"TP2 W=1 rank mismatch on {key}"
                    assert torch.equal(r0_w1["logits"], r1_w1["logits"])

                    if rank == 0:
                        g = cfg.gdp
                        split_sizes = (g.q_dim // 2, g.k_dim // 2, g.v_dim // 2)

                        def _reassemble_conv(c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
                            q0_t, k0_t, v0_t = torch.split(c0, split_sizes, dim=1)
                            q1_t, k1_t, v1_t = torch.split(c1, split_sizes, dim=1)
                            return torch.cat((q0_t, q1_t, k0_t, k1_t, v0_t, v1_t), dim=1)

                        tp2_summary = {
                            "w4_logits": full_w4_all,
                            "w4_consumed": torch.tensor(r0_w4["consumed"], dtype=torch.int64),
                            "w4_pending": torch.tensor(r0_w4["pending"], dtype=torch.int64),
                            "w4_records": torch.tensor(r0_w4["records"], dtype=torch.int64),
                            "w4_logprobs": torch.tensor(r0_w4["logprobs"], dtype=torch.int32),
                            "w4_rec": torch.cat((r0_w4["rec"], r1_w4["rec"]), dim=1),
                            "w4_conv": _reassemble_conv(r0_w4["conv"], r1_w4["conv"]),
                            "w1_logits": r0_w1["logits"],
                            "w1_consumed": torch.tensor(r0_w1["consumed"], dtype=torch.int64),
                            "w1_pending": torch.tensor(r0_w1["pending"], dtype=torch.int64),
                            "w1_records": torch.tensor(r0_w1["records"], dtype=torch.int64),
                            "w1_rec": torch.cat((r0_w1["rec"], r1_w1["rec"]), dim=1),
                            "w1_conv": _reassemble_conv(r0_w1["conv"], r1_w1["conv"]),
                        }
                finally:
                    w1_core.mixed_decoder.close()
                    w4_round.mixed_decoder.close()
                    w1_round.close()
                    w4_round.close()
        finally:
            ar_rt.close()
            vocab_rt.close()
            sampling_rt.close()
            logprob_rt.close()
            head_rt.close()
            cand_rt.close()
    finally:
        dist.destroy_process_group()

    # 4. On rank 0 (after process group teardown), compare TP=2 DCP outputs against an identical TP=1 reference.
    if rank == 0:
        assert tp2_summary is not None
        ref = _run_tp1_mixed_reference(
            cfg,
            batch=batch,
            width=width,
            prefill=prefill,
            blocks=blocks,
            prompt_len=prompt_len,
            device=device,
            seed=53,
        )

        # W=4 target logits parity (prompt + active decode candidate rows; stochastic slot 3 shares input at step 0).
        tp2_w4_d = tp2_summary["w4_logits"][: batch * width].view(batch, width, -1)
        ref_w4_d = ref["w4_logits"][: batch * width].view(batch, width, -1)
        assert _cosine(tp2_summary["w4_logits"][-1:], ref["w4_logits"][-1:]) > 0.995
        for r, ln in ((0, width), (2, width), (3, 1)):
            assert _cosine(tp2_w4_d[r, :ln], ref_w4_d[r, :ln]) > 0.995

        # W=4 greedy slots (0: mid-page decode, 1: prompt across DCP page 128, 2: decode across DCP page 128):
        # exact token/consumption parity, logprob agreement, and GDP recurrent/conv state parity.
        for s in (0, 1, 2):
            assert int(tp2_summary["w4_consumed"][s].item()) == int(ref["w4_consumed"][s].item())
            assert int(tp2_summary["w4_pending"][s].item()) == int(ref["w4_pending"][s].item())
            assert torch.equal(tp2_summary["w4_records"][s], ref["w4_records"][s])
            assert int(tp2_summary["w4_logprobs"][s, 0, 0].item()) == int(ref["w4_logprobs"][s, 0, 0].item())
            lp_tp2 = float(tp2_summary["w4_logprobs"][s, 0, 1:2].view(torch.float32).item())
            lp_tp1 = float(ref["w4_logprobs"][s, 0, 1:2].view(torch.float32).item())
            assert abs(lp_tp2 - lp_tp1) < 5e-2, f"TP2 vs TP1 slot {s} logprob diff: {lp_tp2} vs {lp_tp1}"
            assert _cosine(tp2_summary["w4_rec"][s], ref["w4_rec"][s]) > 0.995
            assert _cosine(tp2_summary["w4_conv"][s], ref["w4_conv"][s]) > 0.995

        # W=1 logits, greedy tokens, and GDP state parity.
        assert _cosine(tp2_summary["w1_logits"], ref["w1_logits"]) > 0.995
        for s in (0, 1, 2):
            assert int(tp2_summary["w1_consumed"][s].item()) == int(ref["w1_consumed"][s].item())
            assert int(tp2_summary["w1_pending"][s].item()) == int(ref["w1_pending"][s].item())
            assert torch.equal(tp2_summary["w1_records"][s], ref["w1_records"][s])
            assert _cosine(tp2_summary["w1_rec"][s], ref["w1_rec"][s]) > 0.995
            assert _cosine(tp2_summary["w1_conv"][s], ref["w1_conv"][s]) > 0.995

    _cleanup_cuda()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >=2 CUDA devices",
)
def test_mixed_w1_and_speculative_round_tp2_dcp_parity_and_cudagraph_cuda(tmp_path) -> None:
    """Verify world=2 TP=2+DCP+vocabulary_parallel MIXED W=1 & W=4 parity, isolation, logprobs, and 0-alloc CUDAGraph."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'mistral5_tp2_mixed_rdzv'}"
    mp.spawn(_mistral5_tp2_mixed_parity_rank, args=(rendezvous,), nprocs=2, join=True)
