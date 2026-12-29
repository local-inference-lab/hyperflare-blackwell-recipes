# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for zero-copy [K; V] slicing in Mistral 5 MTP cache-write lanes."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod
from hyperflare_recipes.recipes.mistral5.localspark import LocalMTPPool
from hyperflare_recipes.recipes.mistral5.mtp import (
    MTP_PAGE_SIZE,
    MTPPool,
    PreparedMistral5MTP,
    _MTPCacheWriteLane,
    _MTPLane,
    _contiguous_kv_view,
    _slice_kv_proj_weight,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    DSAIndexerWeights,
    LatentMoEWeights,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
)
from ignition.preparation.scratch import ScratchArena


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _make_config(
    *,
    dim: int = 3072,
    head_dim: int = 256,
    n_heads: int = 16,
    n_kv_heads: int = 1,
    hidden_dim: int = 512,
    vocab_size: int = 256,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    expert_hidden_dim: int = 128,
    expert_latent_dim: int = 128,
    topk: int = 64,
) -> Mistral5Config:
    return Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": 3,
            "head_dim": head_dim,
            "hidden_dim": hidden_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": vocab_size,
            "tied_embeddings": False,
            "max_position_embeddings": 8192,
            "nope": "nope",
            "hybrid_layer_pattern": "M*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": topk,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": expert_hidden_dim,
                "num_shared_experts": 1,
                "expert_latent_dim": expert_latent_dim,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": topk,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )


def _pack_mxfp8(
    out_features: int,
    in_features: int,
    device: torch.device,
    *,
    seed: int,
    retain_scale_rows: bool = True,
):
    from b12x.gemm import blockscaled

    gen = torch.Generator(device=device).manual_seed(seed)
    w_fp8 = (torch.randn((out_features, in_features), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).to(
        torch.float8_e4m3fn
    )
    scales = torch.randint(123, 129, (out_features, in_features // 32), generator=gen, dtype=torch.uint8, device=device)
    return blockscaled.pack_mxfp8_linear_weight(w_fp8, scales, retain_scale_rows=retain_scale_rows)


def _make_linear(
    out_features: int,
    in_features: int,
    device: torch.device,
    *,
    fmt: str,
    seed: int,
    retain_scale_rows: bool = True,
):
    if fmt == "mxfp8":
        return _pack_mxfp8(out_features, in_features, device, seed=seed, retain_scale_rows=retain_scale_rows)
    if fmt == "bf16":
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.randn((out_features, in_features), generator=gen, device=device, dtype=torch.bfloat16) * 0.04
    raise ValueError(f"unsupported weight format {fmt!r}")


def _make_synthetic_mtp_weights(
    cfg: Mistral5Config,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    qkv_fmt: str = "mxfp8",
    include_full_ffn: bool = False,
    include_indexer: bool = True,
    retain_scale_rows: bool = True,
    seed: int = 100,
) -> tuple[MTPWeights, torch.Tensor, torch.Tensor]:
    dim = cfg.dim
    head_dim = cfg.head_dim
    q_start, q_end = shard.partition(cfg.n_heads * head_dim, alignment=head_dim)
    q_size = q_end - q_start
    kv_size = cfg.n_kv_heads * head_dim
    local_q_heads = q_size // head_dim
    col_start, col_end = shard.partition(2 * dim, alignment=32)
    local_fused_dim = col_end - col_start
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    dsa = cfg.mtp.dsa

    gen = torch.Generator(device=device).manual_seed(seed)
    tok_embeddings = torch.randn((cfg.vocab_size, dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    lm_head = torch.randn((cfg.vocab_size, dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.05

    indexer = (
        DSAIndexerWeights(
            q_input_norm_weight=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            q_input_norm_bias=torch.zeros((dim,), device=device, dtype=torch.bfloat16),
            wq_b=_make_linear(dsa.n_heads * dsa.head_dim, dim, device, fmt=qkv_fmt, seed=seed + 1),
            wk_weights_proj=torch.randn(
                (dsa.head_dim + dsa.n_heads, dim), generator=gen, device=device, dtype=torch.bfloat16
            )
            * 0.04,
            k_norm_weight=torch.ones((dsa.head_dim,), device=device, dtype=torch.bfloat16),
            k_norm_bias=torch.zeros((dsa.head_dim,), device=device, dtype=torch.bfloat16),
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )
        if include_indexer
        else None
    )
    attention = SparseMQAWeights(
        qkv_proj=_make_linear(
            q_size + 2 * kv_size,
            dim,
            device,
            fmt=qkv_fmt,
            seed=seed + 2,
            retain_scale_rows=retain_scale_rows,
        ),
        wo=_make_linear(dim, q_size, device, fmt=qkv_fmt, seed=seed + 3),
        indexer=indexer,
        q_size=q_size,
        kv_size=kv_size,
        local_q_heads=local_q_heads,
    )

    if include_full_ffn:
        moe = cfg.moe
        local_inter = moe.expert_hidden_dim // shard.world_size
        shared_inter = cfg.hidden_dim // shard.world_size
        experts = RoutedMXFP4Weights(
            w1_weight=torch.randint(
                0, 256, (moe.num_experts, local_inter, moe.expert_latent_dim // 2),
                generator=gen, dtype=torch.uint8, device=device,
            ),
            w1_scale=torch.full(
                (moe.num_experts, local_inter, moe.expert_latent_dim // 32),
                125, dtype=torch.uint8, device=device,
            ),
            w2_weight=torch.randint(
                0, 256, (moe.num_experts, moe.expert_latent_dim, local_inter // 2),
                generator=gen, dtype=torch.uint8, device=device,
            ),
            w2_scale=torch.full(
                (moe.num_experts, moe.expert_latent_dim, local_inter // 32),
                125, dtype=torch.uint8, device=device,
            ),
        )
        ffn: LatentMoEWeights | UngatedMLPWeights = LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
            gate=torch.randn((moe.num_experts, dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.05,
            router_biases=torch.zeros((moe.num_experts,), device=device, dtype=torch.float32),
            routed_expert_down_proj=torch.randn(
                (moe.expert_latent_dim, dim), generator=gen, device=device, dtype=torch.bfloat16
            )
            * 0.04,
            routed_expert_norm=torch.ones((moe.expert_latent_dim,), device=device, dtype=torch.bfloat16),
            routed_expert_up_proj=torch.randn(
                (dim, moe.expert_latent_dim), generator=gen, device=device, dtype=torch.bfloat16
            )
            * 0.04,
            experts=experts,
            shared_experts=UngatedMLPWeights(
                w1=_make_linear(shared_inter, dim, device, fmt=qkv_fmt, seed=seed + 4),
                w2=_make_linear(dim, shared_inter, device, fmt=qkv_fmt, seed=seed + 5),
            ),
        )
    else:
        dummy = torch.zeros((1, 1), device=device, dtype=torch.bfloat16)
        ffn = UngatedMLPWeights(w1=dummy, w2=dummy)

    weights = MTPWeights(
        norm_e=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        norm_h=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        linear=_make_linear(dim, local_fused_dim, device, fmt=qkv_fmt, seed=seed + 6),
        norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        attention_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        attention=attention,
        ffn_norm=torch.ones((dim,), device=device, dtype=torch.bfloat16),
        ffn=ffn,
    )
    return weights, tok_embeddings, lm_head


# ---------------------------------------------------------------------------
# CPU unit tests
# ---------------------------------------------------------------------------


def test_slice_kv_proj_weight_bf16_zero_copy_and_fallbacks_cpu() -> None:
    """BF16 [K; V] slicing returns a zero-copy view and returns None for invalid inputs."""
    torch.manual_seed(7)
    dim = 3072
    for q_size, kv_size in ((4096, 256), (2048, 256), (1024, 256), (64, 32)):
        qkv = torch.randn((q_size + 2 * kv_size, dim), dtype=torch.bfloat16)
        sliced = _slice_kv_proj_weight(qkv, q_size, kv_size)
        assert isinstance(sliced, torch.Tensor)
        assert sliced.shape == (2 * kv_size, dim)
        assert sliced.is_contiguous()
        assert sliced.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
        assert sliced.data_ptr() == qkv.data_ptr() + q_size * dim * qkv.element_size()
        assert torch.equal(sliced, qkv[q_size : q_size + 2 * kv_size])

    # Fallbacks for non-contiguous, wrong rank, out-of-range, invalid sizes, and unknown types.
    qkv_small = torch.randn((128, 64), dtype=torch.bfloat16)
    assert _slice_kv_proj_weight(qkv_small.t(), 64, 32) is None
    assert _slice_kv_proj_weight(qkv_small.unsqueeze(0), 64, 32) is None
    assert _slice_kv_proj_weight(qkv_small, 96, 32) is None
    assert _slice_kv_proj_weight(qkv_small, -1, 32) is None
    assert _slice_kv_proj_weight(qkv_small, 64, 0) is None
    assert _slice_kv_proj_weight(object(), 64, 32) is None


def test_contiguous_kv_view_zero_copy_and_validation_cpu() -> None:
    """_contiguous_kv_view aliases offset-zero storage without copying and rejects invalid buffers."""
    exact = torch.zeros((16, 512), dtype=torch.bfloat16)
    assert _contiguous_kv_view(exact, 16, 512) is exact

    wider = torch.zeros((16, 4608), dtype=torch.bfloat16)
    aliased = _contiguous_kv_view(wider, 16, 512)
    assert aliased.shape == (16, 512)
    assert aliased.is_contiguous()
    assert aliased.data_ptr() == wider.data_ptr()
    assert aliased.untyped_storage().data_ptr() == wider.untyped_storage().data_ptr()

    with pytest.raises(ValueError):
        _contiguous_kv_view(torch.zeros((16, 256), dtype=torch.bfloat16), 16, 512)
    with pytest.raises(ValueError):
        _contiguous_kv_view(torch.zeros((8, 512), dtype=torch.bfloat16), 16, 512)
    with pytest.raises(ValueError):
        _contiguous_kv_view(wider[:, ::2], 16, 512)


# ---------------------------------------------------------------------------
# CUDA zero-copy, fallback, parity, and coexistence tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("retain_scale_rows", [True, False])
@pytest.mark.parametrize("q_size,kv_size", [(4096, 256), (2048, 256), (1024, 256)])
def test_slice_kv_proj_weight_mxfp8_zero_copy_cuda(
    q_size: int,
    kv_size: int,
    retain_scale_rows: bool,
) -> None:
    """Aligned MXFP8 [K; V] slicing aliases values, scale_mma, and optional scale_rows with zero copies."""
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    device = _require_cuda()
    dim = 3072
    kv_width = 2 * kv_size
    full = _pack_mxfp8(q_size + kv_width, dim, device, seed=17, retain_scale_rows=retain_scale_rows)
    sliced = _slice_kv_proj_weight(full, q_size, kv_size)

    assert isinstance(sliced, blockscaled.MXFP8LinearWeight)
    assert sliced.out_features == kv_width
    assert sliced.in_features == dim
    assert sliced.padded_in_features == full.padded_in_features

    # Values tensor aliases full weight storage at exact byte offset.
    assert sliced.weight.values.shape == (kv_width, full.padded_in_features)
    assert sliced.weight.values.is_contiguous()
    assert sliced.weight.values.untyped_storage().data_ptr() == full.weight.values.untyped_storage().data_ptr()
    assert sliced.weight.values.data_ptr() == full.weight.values.data_ptr() + q_size * full.padded_in_features

    # scale_mma aliases full scale_mma storage at exact tile offset and preserves canonical storage contract.
    full_phys = mxfp8.dense_scale_storage(full.weight.scale_mma)
    sliced_phys = mxfp8.dense_scale_storage(sliced.weight.scale_mma)
    k_tiles = int(full_phys.shape[2])
    expected_scale_offset = (q_size // 128) * k_tiles * 512
    assert sliced.weight.scale_mma.untyped_storage().data_ptr() == full.weight.scale_mma.untyped_storage().data_ptr()
    assert sliced.weight.scale_mma.data_ptr() == full.weight.scale_mma.data_ptr() + expected_scale_offset
    assert sliced_phys.shape == (1, kv_width // 128, k_tiles, 32, 4, 4)

    # scale_rows is zero-copy sliced when present and stays None when omitted.
    if retain_scale_rows:
        assert full.weight.scale_rows is not None and sliced.weight.scale_rows is not None
        assert sliced.weight.scale_rows.shape == (1, kv_width, dim // 32)
        assert (
            sliced.weight.scale_rows.untyped_storage().data_ptr()
            == full.weight.scale_rows.untyped_storage().data_ptr()
        )
        assert sliced.weight.scale_rows.data_ptr() == full.weight.scale_rows.data_ptr() + q_size * (dim // 32)
    else:
        assert sliced.weight.scale_rows is None

    # Dequantized values match the [q_size : q_size + 2 * kv_size] rows bitwise.
    if retain_scale_rows:
        deq_full = mxfp8.dequantize_mxfp8_rows_torch(full.weight.values, full.weight.scale_rows)[q_size : q_size + kv_width]
        deq_sliced = mxfp8.dequantize_mxfp8_rows_torch(sliced.weight.values, sliced.weight.scale_rows)
        assert torch.equal(deq_sliced, deq_full)


def test_slice_kv_proj_weight_mxfp8_unaligned_fallbacks_cuda() -> None:
    """MXFP8 weights with non-128-aligned q_size/kv_width or tiled values return None to trigger fallback."""
    device = _require_cuda()
    dim = 256

    # Unaligned q_size=64, aligned 2*kv_size=128.
    w_unaligned_q = _pack_mxfp8(192, dim, device, seed=21)
    assert _slice_kv_proj_weight(w_unaligned_q, 64, 64) is None

    # Aligned q_size=128, unaligned 2*kv_size=64.
    w_unaligned_kv = _pack_mxfp8(192, dim, device, seed=22)
    assert _slice_kv_proj_weight(w_unaligned_kv, 128, 32) is None

    # Aligned dimensions but values_tiled present.
    w_aligned = _pack_mxfp8(256, dim, device, seed=23)
    w_tiled = replace(w_aligned, weight=replace(w_aligned.weight, values_tiled=w_aligned.weight.values))
    assert _slice_kv_proj_weight(w_tiled, 128, 64) is None


@pytest.mark.parametrize("weight_fmt", ["mxfp8", "bf16"])
@pytest.mark.parametrize("tp", [1, 2])
def test_mtp_cache_write_lane_kv_only_parity_and_scratch_cuda(weight_fmt: str, tp: int) -> None:
    """_MTPCacheWriteLane with kv_only=True matches full qkv_proj and saves M * q_size * 2 scratch bytes."""
    device = _require_cuda()
    cfg = _make_config(dim=3072, head_dim=256, n_heads=16, n_kv_heads=1)
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    shard = TensorParallelShard(0, tp)
    weights, tok_embeddings, _ = _make_synthetic_mtp_weights(
        cfg, device, shard=shard, qkv_fmt=weight_fmt, include_full_ffn=False, seed=300 + tp
    )
    q_size = weights.attention.q_size
    kv_width = 2 * weights.attention.kv_size
    all_reduce = None if tp == 1 else (lambda src, *, out=None: (out.copy_(src) if out is not None else src))

    for rows in (1, 8, 64, 4096):
        num_pages = max(4, (rows + MTP_PAGE_SIZE - 1) // MTP_PAGE_SIZE + 1)
        pool_kv = MTPPool.allocate(num_pages, device, head_dim=cfg.head_dim)
        pool_full = MTPPool.allocate(num_pages, device, head_dim=cfg.head_dim)
        ws_kv = ScratchArena(device)
        ws_full = ScratchArena(device)

        with (
            PreparationSession(device=device, autotune=False) as sess_kv,
            PreparationSession(device=device, autotune=False) as sess_full,
        ):
            lane_kv = _MTPCacheWriteLane(
                rows=rows,
                config=cfg,
                mtp_cfg=cfg.mtp,
                dsa_cfg=cfg.mtp.dsa,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool_kv,
                shard=shard,
                session=sess_kv,
                workspace=ws_kv,
                all_reduce=all_reduce,
                activation_mode="auto",
                name=f"test.kv.{weight_fmt}.tp{tp}.m{rows}",
                kv_only=True,
            )
            lane_full = _MTPCacheWriteLane(
                rows=rows,
                config=cfg,
                mtp_cfg=cfg.mtp,
                dsa_cfg=cfg.mtp.dsa,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool_full,
                shard=shard,
                session=sess_full,
                workspace=ws_full,
                all_reduce=all_reduce,
                activation_mode="auto",
                name=f"test.full.{weight_fmt}.tp{tp}.m{rows}",
                kv_only=False,
            )
            sess_kv.freeze()
            ws_kv.finalize()
            ws_kv.freeze()
            sess_full.freeze()
            ws_full.finalize()
            ws_full.freeze()

            assert lane_kv._kv_only_proj is True
            assert lane_full._kv_only_proj is False
            assert lane_kv.qkv.shape == (rows, kv_width)
            assert lane_full.qkv.shape == (rows, q_size + kv_width)
            assert lane_full.qkv.nbytes - lane_kv.qkv.nbytes == rows * q_size * 2

            # Poison disposable buffers before populating active inputs to prove no stale state dependency.
            for lane in (lane_kv, lane_full):
                for tensor in lane.disposable_tensors():
                    if tensor.is_floating_point():
                        tensor.fill_(float("nan"))

            gen = torch.Generator(device=device).manual_seed(700 + rows)
            toks = torch.randint(0, cfg.vocab_size, (rows,), generator=gen, dtype=torch.int64, device=device)
            hids = torch.randn((rows, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
            slots = torch.arange(rows, dtype=torch.int64, device=device)
            if rows > 1:
                # Mark final row inactive (-1) and second-to-last out-of-range to verify guards.
                slots[-1] = -1
            if rows >= 8:
                slots[-2] = num_pages * MTP_PAGE_SIZE + 5

            for lane in (lane_kv, lane_full):
                lane.token_ids.copy_(toks)
                lane.input_hidden.copy_(hids)
                lane.slot_mapping.copy_(slots)
                lane.run_cache_write()
            torch.cuda.synchronize(device)

            assert torch.equal(pool_kv.index_k_cache, pool_full.index_k_cache)
            if weight_fmt == "mxfp8":
                assert torch.equal(pool_kv.key_cache, pool_full.key_cache)
                assert torch.equal(pool_kv.value_cache, pool_full.value_cache)
            else:
                k_diff = (pool_kv.key_cache.float() - pool_full.key_cache.float()).abs().max().item()
                v_diff = (pool_kv.value_cache.float() - pool_full.value_cache.float()).abs().max().item()
                # BF16 GEMV split-K selection can vary between N=512 and N=2560/4608 by <= 1 BF16 ULP.
                torch.testing.assert_close(pool_kv.key_cache, pool_full.key_cache, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(pool_kv.value_cache, pool_full.value_cache, rtol=1e-2, atol=1e-2)
                assert max(k_diff, v_diff) <= 0.03125


def test_mtp_cache_write_lane_unaligned_mxfp8_fallback_cuda() -> None:
    """Unaligned synthetic MXFP8 dimensions fall back cleanly to full qkv_proj without errors."""
    device = _require_cuda()
    cfg = _make_config(dim=256, head_dim=32, n_heads=2, n_kv_heads=1)
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    shard = TensorParallelShard(0, 1)
    weights, tok_embeddings, _ = _make_synthetic_mtp_weights(
        cfg, device, shard=shard, qkv_fmt="mxfp8", include_full_ffn=False, seed=404
    )
    assert weights.attention.q_size == 64 and weights.attention.kv_size == 32

    rows = 16
    pool_a = MTPPool.allocate(2, device, head_dim=cfg.head_dim)
    pool_b = MTPPool.allocate(2, device, head_dim=cfg.head_dim)
    ws_a = ScratchArena(device)
    ws_b = ScratchArena(device)
    with (
        PreparationSession(device=device, autotune=False) as sess_a,
        PreparationSession(device=device, autotune=False) as sess_b,
    ):
        lane_a = _MTPCacheWriteLane(
            rows=rows,
            config=cfg,
            mtp_cfg=cfg.mtp,
            dsa_cfg=cfg.mtp.dsa,
            weights=weights,
            tok_embeddings=tok_embeddings,
            pool=pool_a,
            shard=shard,
            session=sess_a,
            workspace=ws_a,
            all_reduce=None,
            activation_mode="auto",
            name="unaligned.kv_req",
            kv_only=True,
        )
        lane_b = _MTPCacheWriteLane(
            rows=rows,
            config=cfg,
            mtp_cfg=cfg.mtp,
            dsa_cfg=cfg.mtp.dsa,
            weights=weights,
            tok_embeddings=tok_embeddings,
            pool=pool_b,
            shard=shard,
            session=sess_b,
            workspace=ws_b,
            all_reduce=None,
            activation_mode="auto",
            name="unaligned.full",
            kv_only=False,
        )
        sess_a.freeze()
        ws_a.finalize()
        ws_a.freeze()
        sess_b.freeze()
        ws_b.finalize()
        ws_b.freeze()

        assert lane_a._kv_only_proj is False
        assert lane_a.qkv.shape == (rows, 128)
        toks = torch.arange(rows, dtype=torch.int64, device=device)
        hids = torch.randn((rows, cfg.dim), dtype=torch.bfloat16, device=device) * 0.2
        slots = torch.arange(rows, dtype=torch.int64, device=device)
        for lane in (lane_a, lane_b):
            lane.token_ids.copy_(toks)
            lane.input_hidden.copy_(hids)
            lane.slot_mapping.copy_(slots)
            lane.run_cache_write()
        torch.cuda.synchronize(device)
        assert torch.equal(pool_a.key_cache, pool_b.key_cache)
        assert torch.equal(pool_a.value_cache, pool_b.value_cache)
        assert torch.equal(pool_a.index_k_cache, pool_b.index_k_cache)


def test_prepared_mistral5_mtp_kv_only_absorb_and_full_lane_coexistence_cuda() -> None:
    """Verify kv_only wiring across prefill_cache_only=True/False, shared scratch aliasing, run_full Q, and CUDA graphs."""
    device = _require_cuda()
    cfg = _make_config(
        dim=3072,
        head_dim=256,
        n_heads=16,
        n_kv_heads=1,
        hidden_dim=512,
        vocab_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=256,
        topk=2048,
    )
    shard = TensorParallelShard(0, 1)
    weights, tok_embeddings, lm_head = _make_synthetic_mtp_weights(
        cfg, device, shard=shard, qkv_fmt="mxfp8", include_full_ffn=True, seed=505
    )

    pool_co = MTPPool.allocate(8, device, head_dim=cfg.head_dim)
    pool_full = MTPPool.allocate(8, device, head_dim=cfg.head_dim)
    with (
        PreparedMistral5MTP(
            cfg,
            weights,
            tok_embeddings,
            lm_head,
            pool_co,
            max_batch_size=2,
            max_prefill_tokens=128,
            decode_batch_capacities=(1, 2),
            absorb_capacities=(4, 16, 64, 128),
            prefill_cache_only=True,
            max_pages_per_seq=8,
            name="m5.mtp.kv_co",
        ) as mtp_co,
        PreparedMistral5MTP(
            cfg,
            weights,
            tok_embeddings,
            lm_head,
            pool_full,
            max_batch_size=2,
            max_prefill_tokens=128,
            decode_batch_capacities=(1, 2),
            absorb_capacities=(4, 16),
            prefill_cache_only=False,
            max_pages_per_seq=8,
            name="m5.mtp.kv_full",
        ) as mtp_full,
    ):
        # prefill_cache_only=True: standalone _prefill and all _absorb_lanes slice [K; V] and share offset-zero storage.
        assert mtp_co._prefill._kv_only_proj is True
        assert mtp_co._prefill.qkv.shape == (128, 512)
        for cap in (4, 16, 64):
            lane = mtp_co.absorb_lane(cap)
            assert lane._kv_only_proj is True
            assert lane.qkv.shape == (cap, 512)
            assert lane.qkv.data_ptr() == mtp_co._prefill.qkv.data_ptr()

        # Decode _MTPLane keeps full QKV and never prepares a redundant kv-only projection.
        for cap in (1, 2):
            dec = mtp_co.decode_lane(cap)
            assert dec._kv_only_proj is False
            assert dec._kv_only_cache_proj is None
            assert dec.qkv.shape == (cap, 4608)

        # prefill_cache_only=False: _prefill _MTPLane keeps full QKV for run_full() and aliases [K; V] for run_cache_write().
        assert mtp_full._prefill.qkv.shape == (128, 4608)
        assert mtp_full._prefill._kv_only_cache_proj is not None
        assert mtp_full._prefill._kv_only_buf is not None
        assert mtp_full._prefill._kv_only_buf.shape == (128, 512)
        assert mtp_full._prefill._kv_only_buf.data_ptr() == mtp_full._prefill.qkv.data_ptr()
        for cap in (4, 16):
            lane = mtp_full.absorb_lane(cap)
            assert lane._kv_only_proj is True
            assert lane.qkv.shape == (cap, 512)
            assert lane.qkv.data_ptr() == mtp_full._prefill.qkv.data_ptr()

        # Compare prefill(cache_only=False) [uses full qkv_proj] vs absorb() [uses kv_only on prefill _MTPLane]
        # vs mtp_co.absorb() [uses kv_only on standalone _MTPCacheWriteLane] at count=128 (same M=128 lane capacity).
        gen = torch.Generator(device=device).manual_seed(909)
        seq_len = 128
        toks = torch.randint(0, cfg.vocab_size, (seq_len,), generator=gen, dtype=torch.int64, device=device)
        hids = torch.randn((seq_len, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
        pt = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)

        # 1. Absorb on standalone cache-write lane (mtp_co._prefill, rows=128) vs _MTPLane cache-only path (mtp_full._prefill, rows=128).
        mtp_co.absorb(toks, hids, page_table=pt)
        mtp_full.absorb(toks, hids, page_table=pt)
        torch.cuda.synchronize(device)
        assert torch.equal(pool_co.key_cache, pool_full.key_cache)
        assert torch.equal(pool_co.value_cache, pool_full.value_cache)
        assert torch.equal(pool_co.index_k_cache, pool_full.index_k_cache)

        # Also verify smaller right-sized absorb lane (rows=64) matches KV bitwise against rows=128.
        pool_co.zero_()
        pool_full.zero_()
        mtp_co.absorb(toks[:64], hids[:64], page_table=pt)
        mtp_full.absorb(toks[:64], hids[:64], page_table=pt)
        torch.cuda.synchronize(device)
        assert torch.equal(pool_co.key_cache, pool_full.key_cache)
        assert torch.equal(pool_co.value_cache, pool_full.value_cache)

        # Restore 128-token absorbed cache in pool_co for step 2 comparison.
        pool_co.zero_()
        mtp_co.absorb(toks, hids, page_table=pt)
        torch.cuda.synchronize(device)

        # 2. Full prefill (cache_only=False) immediately after kv_only absorb must overwrite Q and match clean caches.
        for tensor in mtp_full.disposable_tensors():
            if tensor.is_floating_point():
                tensor.fill_(float("nan"))
        pool_full.zero_()
        out_hidden, out_logits = mtp_full.prefill(toks, hids, page_table=pt, cache_only=False, compute_logits=True)
        torch.cuda.synchronize(device)
        assert out_hidden is not None and out_logits is not None
        assert torch.isfinite(out_hidden).all()
        assert torch.isfinite(out_logits).all()
        # KV and index caches from full qkv_proj match kv_only absorb bitwise.
        assert torch.equal(pool_co.key_cache, pool_full.key_cache)
        assert torch.equal(pool_co.value_cache, pool_full.value_cache)
        assert torch.equal(pool_co.index_k_cache, pool_full.index_k_cache)

        # 3. CUDA graph capture of absorb_batch performs zero dynamic allocations and matches eager.
        b_toks = torch.randint(0, cfg.vocab_size, (2, 3), generator=gen, dtype=torch.int64, device=device)
        b_hids = torch.randn((2, 3, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
        b_starts = torch.tensor([128, 0], dtype=torch.int64, device=device)
        b_counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
        b_pt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=device)

        # Warm up pack_absorb kernel before capture.
        mtp_co.absorb_batch(b_toks, b_hids, start_positions=b_starts, counts=b_counts, page_tables=b_pt)
        torch.cuda.synchronize(device)
        eager_k = pool_co.key_cache.clone()
        eager_v = pool_co.value_cache.clone()
        eager_idx = pool_co.index_k_cache.clone()

        pool_co.zero_()
        mtp_co.absorb(toks, hids, page_table=pt)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        alloc_before = torch.cuda.memory_allocated(device)
        with torch.cuda.graph(graph):
            mtp_co.absorb_batch(b_toks, b_hids, start_positions=b_starts, counts=b_counts, page_tables=b_pt)
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before
        assert torch.equal(pool_co.key_cache, eager_k)
        assert torch.equal(pool_co.value_cache, eager_v)
        assert torch.equal(pool_co.index_k_cache, eager_idx)


@torch.no_grad()
def test_mtp_cache_write_lane_kv_only_autotune_parity_cuda() -> None:
    """Verify autotune=True (a16 vs quantized) kv_only cache-write parity at M=4096 on CUDA."""
    device = _require_cuda()
    cfg = _make_config()
    assert cfg.mtp is not None
    shard = TensorParallelShard(0, 1)
    weights, tok_embeddings, _ = _make_synthetic_mtp_weights(
        cfg, device, shard=shard, qkv_fmt="mxfp8", include_full_ffn=False, seed=419
    )

    rows = 4096
    pages = rows // MTP_PAGE_SIZE + 2
    pool_full = MTPPool.allocate(pages, device, head_dim=cfg.head_dim)
    pool_kv = MTPPool.allocate(pages, device, head_dim=cfg.head_dim)
    arena_full = ScratchArena(device)
    arena_kv = ScratchArena(device)
    with (
        PreparationSession(device=device, autotune=True, compile_workers=0) as sess_full,
        PreparationSession(device=device, autotune=True, compile_workers=0) as sess_kv,
    ):
        lane_full = _MTPCacheWriteLane(
            rows=rows, config=cfg, mtp_cfg=cfg.mtp, dsa_cfg=cfg.mtp.dsa,
            weights=weights, tok_embeddings=tok_embeddings, pool=pool_full,
            shard=shard, session=sess_full, workspace=arena_full,
            all_reduce=None, activation_mode="auto", name="t.auto.full", kv_only=False,
        )
        lane_kv = _MTPCacheWriteLane(
            rows=rows, config=cfg, mtp_cfg=cfg.mtp, dsa_cfg=cfg.mtp.dsa,
            weights=weights, tok_embeddings=tok_embeddings, pool=pool_kv,
            shard=shard, session=sess_kv, workspace=arena_kv,
            all_reduce=None, activation_mode="auto", name="t.auto.kv", kv_only=True,
        )
        sess_full.freeze()
        sess_kv.freeze()
        arena_full.finalize()
        arena_full.freeze()
        arena_kv.finalize()
        arena_kv.freeze()

    gen = torch.Generator(device=device).manual_seed(99)
    tok = torch.randint(0, cfg.vocab_size, (rows,), dtype=torch.int64, device=device, generator=gen)
    hid = torch.randn((rows, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.3
    slots = torch.arange(rows, dtype=torch.int64, device=device)

    pool_full.zero_()
    pool_kv.zero_()
    for lane in (lane_full, lane_kv):
        lane.token_ids.copy_(tok)
        lane.input_hidden.copy_(hid)
        lane.slot_mapping.copy_(slots)
    lane_full.run_cache_write()
    lane_kv.run_cache_write()
    torch.cuda.synchronize(device)

    k_ref = pool_full.key_cache[: rows // MTP_PAGE_SIZE].float().flatten()
    k_got = pool_kv.key_cache[: rows // MTP_PAGE_SIZE].float().flatten()
    v_ref = pool_full.value_cache[: rows // MTP_PAGE_SIZE].float().flatten()
    v_got = pool_kv.value_cache[: rows // MTP_PAGE_SIZE].float().flatten()
    k_cos = torch.nn.functional.cosine_similarity(k_ref, k_got, dim=0).item()
    v_cos = torch.nn.functional.cosine_similarity(v_ref, v_got, dim=0).item()
    k_rel = ((k_got - k_ref).norm() / k_ref.norm().clamp_min(1e-6)).item()
    v_rel = ((v_got - v_ref).norm() / v_ref.norm().clamp_min(1e-6)).item()
    assert k_cos > 0.999 and v_cos > 0.999, f"autotune kv_only cosine diverged: k={k_cos}, v={v_cos}"
    assert k_rel < 0.05 and v_rel < 0.05, f"autotune kv_only rel_l2 diverged: k={k_rel}, v={v_rel}"
    assert torch.equal(pool_full.index_k_cache, pool_kv.index_k_cache)



def _make_sentinel_local_pool(
    num_state_rows: int,
    window_size: int,
    head_dim: int,
    device: torch.device,
    *,
    seed: int,
) -> tuple[LocalMTPPool, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    sentinel_k = torch.randn((num_state_rows, window_size, head_dim), generator=gen, dtype=torch.bfloat16, device=device)
    sentinel_v = torch.randn((num_state_rows, window_size, head_dim), generator=gen, dtype=torch.bfloat16, device=device)
    pool = LocalMTPPool(sentinel_k.clone(), sentinel_v.clone(), window_size=window_size)
    return pool, sentinel_k, sentinel_v


def _max_bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    # Convert IEEE BF16 bits to lexicographically ordered signed int32 magnitudes.
    ai = a.view(torch.uint16).to(torch.int32)
    bi = b.view(torch.uint16).to(torch.int32)
    a_ord = torch.where((ai & 0x8000) != 0, 0x8000 - ai, ai)
    b_ord = torch.where((bi & 0x8000) != 0, 0x8000 - bi, bi)
    return int((a_ord - b_ord).abs().max().item())


def _assert_local_kv_parity(
    got_pool: LocalMTPPool,
    ref_pool: LocalMTPPool,
    *,
    weight_fmt: str,
    require_bitwise_mxfp8: bool,
    sentinel_k: torch.Tensor,
    sentinel_v: torch.Tensor,
    written_slots: set[tuple[int, int]],
) -> None:
    if weight_fmt == "mxfp8" and require_bitwise_mxfp8:
        assert torch.equal(got_pool.local_k, ref_pool.local_k)
        assert torch.equal(got_pool.local_v, ref_pool.local_v)
    elif weight_fmt == "mxfp8":
        # Small-M (M <= 28) MXFP8 a16 tc_gemv can select different split-K ladders for N=512 vs
        # N=2560/4608, changing FP32 partial-sum accumulation order by at most 1 BF16 ULP.
        assert _max_bf16_ulp_diff(got_pool.local_k, ref_pool.local_k) <= 1
        assert _max_bf16_ulp_diff(got_pool.local_v, ref_pool.local_v) <= 1
    else:
        k_diff = (got_pool.local_k.float() - ref_pool.local_k.float()).abs().max().item()
        v_diff = (got_pool.local_v.float() - ref_pool.local_v.float()).abs().max().item()
        # BF16 GEMV split-K selection can vary between N=512 and N=2560/4608 by <= 1 BF16 ULP.
        torch.testing.assert_close(got_pool.local_k, ref_pool.local_k, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(got_pool.local_v, ref_pool.local_v, rtol=1e-2, atol=1e-2)
        assert max(k_diff, v_diff) <= 0.03125

    num_state_rows, window_size = got_pool.local_k.shape[:2]
    assert written_slots, "test must exercise at least one active ring write"
    for s in range(num_state_rows):
        for slot in range(window_size):
            if (s, slot) in written_slots:
                assert not torch.equal(got_pool.local_k[s, slot], sentinel_k[s, slot])
                assert not torch.equal(got_pool.local_v[s, slot], sentinel_v[s, slot])
            else:
                assert torch.equal(got_pool.local_k[s, slot], sentinel_k[s, slot])
                assert torch.equal(got_pool.local_v[s, slot], sentinel_v[s, slot])


@pytest.mark.parametrize("weight_fmt", ["mxfp8", "bf16"])
@pytest.mark.parametrize("tp", [1, 2])
@torch.no_grad()
def test_mtp_local_pool_cache_write_lane_kv_only_parity_cuda(weight_fmt: str, tp: int) -> None:
    """_MTPCacheWriteLane with LocalMTPPool matches full qkv_proj across wrap-around positions and inactive rows."""
    device = _require_cuda()
    cfg = _make_config(dim=3072, head_dim=256, n_heads=16, n_kv_heads=1)
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    shard = TensorParallelShard(0, tp)
    weights, tok_embeddings, _ = _make_synthetic_mtp_weights(
        cfg,
        device,
        shard=shard,
        qkv_fmt=weight_fmt,
        include_full_ffn=False,
        include_indexer=False,
        seed=800 + tp,
    )
    q_size = weights.attention.q_size
    kv_width = 2 * weights.attention.kv_size
    all_reduce = None if tp == 1 else (lambda src, *, out=None: (out.copy_(src) if out is not None else src))

    num_state_rows = 6
    window_size = 16

    for rows in (8, 32):
        pool_kv, sentinel_k, sentinel_v = _make_sentinel_local_pool(
            num_state_rows, window_size, cfg.head_dim, device, seed=850 + rows
        )
        pool_full = LocalMTPPool(sentinel_k.clone(), sentinel_v.clone(), window_size=window_size)
        ws_kv = ScratchArena(device)
        ws_full = ScratchArena(device)

        with (
            PreparationSession(device=device, autotune=False) as sess_kv,
            PreparationSession(device=device, autotune=False) as sess_full,
        ):
            lane_kv = _MTPCacheWriteLane(
                rows=rows,
                config=cfg,
                mtp_cfg=cfg.mtp,
                dsa_cfg=cfg.mtp.dsa,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool_kv,
                shard=shard,
                session=sess_kv,
                workspace=ws_kv,
                all_reduce=all_reduce,
                activation_mode="auto",
                name=f"test.local.kv.{weight_fmt}.tp{tp}.m{rows}",
                kv_only=True,
            )
            lane_full = _MTPCacheWriteLane(
                rows=rows,
                config=cfg,
                mtp_cfg=cfg.mtp,
                dsa_cfg=cfg.mtp.dsa,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool_full,
                shard=shard,
                session=sess_full,
                workspace=ws_full,
                all_reduce=all_reduce,
                activation_mode="auto",
                name=f"test.local.full.{weight_fmt}.tp{tp}.m{rows}",
                kv_only=False,
            )
            sess_kv.freeze()
            ws_kv.finalize()
            ws_kv.freeze()
            sess_full.freeze()
            ws_full.finalize()
            ws_full.freeze()

            assert lane_kv._kv_only_proj is True
            assert lane_full._kv_only_proj is False
            assert lane_kv.qkv.shape == (rows, kv_width)
            assert lane_full.qkv.shape == (rows, q_size + kv_width)
            assert lane_full.qkv.nbytes - lane_kv.qkv.nbytes == rows * q_size * 2

            for lane in (lane_kv, lane_full):
                for tensor in lane.disposable_tensors():
                    if tensor.is_floating_point():
                        tensor.fill_(float("nan"))

            gen = torch.Generator(device=device).manual_seed(900 + rows + tp)
            toks = torch.randint(0, cfg.vocab_size, (rows,), generator=gen, dtype=torch.int64, device=device)
            hids = torch.randn((rows, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25

            # Construct unique (state_row, pos % window_size) pairs including wrap-around positions >= window_size
            # and all three inactive-row guard patterns (pos < 0, state_row == 0, state_row < 0).
            state_rows_list: list[int] = []
            positions_list: list[int] = []
            written_slots: set[tuple[int, int]] = set()
            active_count = rows - 3
            for i in range(active_count):
                s = 1 + (i % (num_state_rows - 1))
                # Advance per-request position across multiple window wrap-arounds without slot collision.
                per_req_idx = i // (num_state_rows - 1)
                pos = (window_size - 2) + per_req_idx + (s - 1) * window_size
                state_rows_list.append(s)
                positions_list.append(pos)
                written_slots.add((s, pos % window_size))

            # Inactive rows targeting valid-looking slots that must remain untouched.
            state_rows_list.extend([1, 0, -1])
            positions_list.extend([-1, 3, 5])

            state_rows_t = torch.tensor(state_rows_list, dtype=torch.int64, device=device)
            positions_t = torch.tensor(positions_list, dtype=torch.int64, device=device)

            for lane in (lane_kv, lane_full):
                assert lane.local_state_rows is not None and lane.local_positions is not None
                lane.token_ids.copy_(toks)
                lane.input_hidden.copy_(hids)
                lane.local_state_rows.copy_(state_rows_t)
                lane.local_positions.copy_(positions_t)
                lane.run_cache_write()
            torch.cuda.synchronize(device)

            _assert_local_kv_parity(
                pool_kv,
                pool_full,
                weight_fmt=weight_fmt,
                require_bitwise_mxfp8=(rows >= 32),
                sentinel_k=sentinel_k,
                sentinel_v=sentinel_v,
                written_slots=written_slots,
            )


@pytest.mark.parametrize("weight_fmt", ["mxfp8", "bf16"])
@torch.no_grad()
def test_prepared_mistral5_mtp_local_pool_kv_only_parity_and_graph_cuda(
    monkeypatch: pytest.MonkeyPatch,
    weight_fmt: str,
) -> None:
    """Verify LocalMTPPool kv_only parity across _MTPLane.run_cache_write, absorb_batch wrap-around, and CUDA graphs."""
    device = _require_cuda()
    cfg = _make_config(
        dim=3072,
        head_dim=256,
        n_heads=16,
        n_kv_heads=1,
        hidden_dim=512,
        vocab_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=256,
        topk=2048,
    )
    shard = TensorParallelShard(0, 1)
    weights, tok_embeddings, lm_head = _make_synthetic_mtp_weights(
        cfg,
        device,
        shard=shard,
        qkv_fmt=weight_fmt,
        include_full_ffn=True,
        include_indexer=False,
        seed=960 if weight_fmt == "mxfp8" else 961,
    )
    q_size = weights.attention.q_size
    kv_width = 2 * weights.attention.kv_size
    num_state_rows = 6
    window_size = 8

    pool_co, sentinel_k, sentinel_v = _make_sentinel_local_pool(
        num_state_rows, window_size, cfg.head_dim, device, seed=970
    )
    pool_full = LocalMTPPool(sentinel_k.clone(), sentinel_v.clone(), window_size=window_size)
    pool_ref = LocalMTPPool(sentinel_k.clone(), sentinel_v.clone(), window_size=window_size)

    with (
        PreparedMistral5MTP(
            cfg,
            weights,
            tok_embeddings,
            lm_head,
            pool_co,
            max_batch_size=5,
            max_prefill_tokens=64,
            decode_batch_capacities=(1, 2),
            absorb_capacities=(16, 64),
            prefill_cache_only=True,
            max_pages_per_seq=4,
            name=f"m5.mtp.local.kv_co.{weight_fmt}",
        ) as mtp_co,
        PreparedMistral5MTP(
            cfg,
            weights,
            tok_embeddings,
            lm_head,
            pool_full,
            max_batch_size=2,
            max_prefill_tokens=64,
            decode_batch_capacities=(1, 2),
            absorb_capacities=(16,),
            prefill_cache_only=False,
            max_pages_per_seq=4,
            name=f"m5.mtp.local.kv_full.{weight_fmt}",
        ) as mtp_full,
    ):
        # Construct reference PreparedMistral5MTP with full qkv_proj (Q_SIZE=q_size) while keeping
        # the default kv_only paths above completely unmocked.
        with monkeypatch.context() as mp:
            mp.setattr(mtp_mod, "_slice_kv_proj_weight", lambda *_args, **_kwargs: None)
            mtp_ref = PreparedMistral5MTP(
                cfg,
                weights,
                tok_embeddings,
                lm_head,
                pool_ref,
                max_batch_size=5,
                max_prefill_tokens=64,
                decode_batch_capacities=(1, 2),
                absorb_capacities=(16, 64),
                prefill_cache_only=True,
                max_pages_per_seq=4,
                name=f"m5.mtp.local.ref.{weight_fmt}",
            )
            mtp_ref.__enter__()

        try:
            # 1. Verify standalone local cache-write lanes use narrowed kv_only scratch and prefill _MTPLane aliases qkv.
            assert mtp_co._prefill._kv_only_proj is True
            assert mtp_co._prefill.qkv.shape == (64, kv_width)
            for cap, lane in mtp_co._absorb_lanes.items():
                assert lane._kv_only_proj is True
                assert lane.qkv.shape == (cap, kv_width)
            assert mtp_ref._prefill._kv_only_proj is False
            assert mtp_ref._prefill.qkv.shape == (64, q_size + kv_width)

            assert isinstance(mtp_full._prefill, _MTPLane)
            assert mtp_full._prefill._kv_only_proj is False
            assert mtp_full._prefill.qkv.shape == (64, q_size + kv_width)
            assert mtp_full._prefill._kv_only_cache_proj is not None
            assert mtp_full._prefill._kv_only_buf is not None
            assert mtp_full._prefill._kv_only_buf.shape == (64, kv_width)
            assert mtp_full._prefill._kv_only_buf.data_ptr() == mtp_full._prefill.qkv.data_ptr()

            # 2. Direct _MTPLane.run_cache_write() (aliased Q_SIZE=0) vs base super().run_cache_write() (full Q_SIZE=q_size).
            gen = torch.Generator(device=device).manual_seed(980)
            lane_toks = torch.randint(0, cfg.vocab_size, (64,), generator=gen, dtype=torch.int64, device=device)
            lane_hids = torch.randn((64, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
            lane_srows = torch.zeros((64,), dtype=torch.int64, device=device)
            lane_pos = torch.full((64,), -1, dtype=torch.int64, device=device)
            lane_written: set[tuple[int, int]] = set()
            # Populate active wrap-around writes across state rows 1..4 plus explicit inactive rows.
            lane_entries = [
                (1, 6), (1, 7), (1, 8), (1, 9),
                (2, 15), (2, 16), (2, 17),
                (3, 24), (3, 25),
                (4, 31),
            ]
            for idx, (s, p) in enumerate(lane_entries):
                lane_srows[idx] = s
                lane_pos[idx] = p
                lane_written.add((s, p % window_size))
            lane_srows[10], lane_pos[10] = 5, -1  # pos < 0 guard
            lane_srows[11], lane_pos[11] = 0, 2   # state_row == 0 guard
            lane_srows[12], lane_pos[12] = -2, 4  # state_row < 0 guard

            prefill_lane = mtp_full._prefill
            assert prefill_lane.local_state_rows is not None and prefill_lane.local_positions is not None
            prefill_lane.token_ids.copy_(lane_toks)
            prefill_lane.input_hidden.copy_(lane_hids)
            prefill_lane.local_state_rows.copy_(lane_srows)
            prefill_lane.local_positions.copy_(lane_pos)
            prefill_lane.run_cache_write()
            torch.cuda.synchronize(device)

            pool_full_base = LocalMTPPool(sentinel_k.clone(), sentinel_v.clone(), window_size=window_size)
            mtp_full.rebind_pool(pool_full_base)
            prefill_lane.token_ids.copy_(lane_toks)
            prefill_lane.input_hidden.copy_(lane_hids)
            prefill_lane.local_state_rows.copy_(lane_srows)
            prefill_lane.local_positions.copy_(lane_pos)
            super(_MTPLane, prefill_lane).run_cache_write()
            torch.cuda.synchronize(device)

            _assert_local_kv_parity(
                pool_full,
                pool_full_base,
                weight_fmt=weight_fmt,
                require_bitwise_mxfp8=True,
                sentinel_k=sentinel_k,
                sentinel_v=sentinel_v,
                written_slots=lane_written,
            )

            # 3. End-to-end absorb_batch(..., state_rows=...) parity with wrap-around, count > window, and inactive rows.
            batch, width = 5, 10
            b_toks = torch.randint(0, cfg.vocab_size, (batch, width), generator=gen, dtype=torch.int64, device=device)
            b_hids = torch.randn((batch, width, cfg.dim), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
            # Row 0: wrap across window=8 (pos 6..10 -> slots 6,7,0,1,2)
            # Row 1: wrap across 2*window (pos 14..16 -> slots 6,7,0)
            # Row 2: count=10 > window=8 -> trailing 8 tokens (pos 4..11 -> slots 4,5,6,7,0,1,2,3)
            # Row 3: inactive state_row == 0 (must not write)
            # Row 4: inactive start_pos == -1 on state_row == 4 (must not write)
            b_starts = torch.tensor([6, 14, 2, 3, -1], dtype=torch.int64, device=device)
            b_counts = torch.tensor([5, 3, 10, 4, 3], dtype=torch.int32, device=device)
            b_state_rows = torch.tensor([1, 2, 3, 0, 4], dtype=torch.int64, device=device)
            batch_written = (
                {(1, p % window_size) for p in range(6, 11)}
                | {(2, p % window_size) for p in range(14, 17)}
                | {(3, p % window_size) for p in range(4, 12)}
            )

            mtp_co.absorb_batch(
                b_toks,
                b_hids,
                start_positions=b_starts,
                counts=b_counts,
                state_rows=b_state_rows,
            )
            mtp_ref.absorb_batch(
                b_toks,
                b_hids,
                start_positions=b_starts,
                counts=b_counts,
                state_rows=b_state_rows,
            )
            torch.cuda.synchronize(device)

            _assert_local_kv_parity(
                pool_co,
                pool_ref,
                weight_fmt=weight_fmt,
                require_bitwise_mxfp8=True,
                sentinel_k=sentinel_k,
                sentinel_v=sentinel_v,
                written_slots=batch_written,
            )
            eager_k = pool_co.local_k.clone()
            eager_v = pool_co.local_v.clone()

            # 4. CUDA graph capture & replay of local absorb_batch performs zero dynamic allocations and matches eager.
            # Warm up the capture stream first so cuBLAS per-stream workspace init (BF16 UnquantizedProjection)
            # happens before measuring dynamic allocations during graph capture and replay.
            capture_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(capture_stream):
                mtp_co.absorb_batch(
                    b_toks,
                    b_hids,
                    start_positions=b_starts,
                    counts=b_counts,
                    state_rows=b_state_rows,
                )
            torch.cuda.synchronize(device)

            pool_co.local_k.copy_(sentinel_k)
            pool_co.local_v.copy_(sentinel_v)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            alloc_before = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph, stream=capture_stream):
                mtp_co.absorb_batch(
                    b_toks,
                    b_hids,
                    start_positions=b_starts,
                    counts=b_counts,
                    state_rows=b_state_rows,
                )
            graph.replay()
            torch.cuda.synchronize(device)
            alloc_after = torch.cuda.memory_allocated(device)
            assert alloc_after == alloc_before
            assert torch.equal(pool_co.local_k, eager_k)
            assert torch.equal(pool_co.local_v, eager_v)
        finally:
            mtp_ref.__exit__(None, None, None)
