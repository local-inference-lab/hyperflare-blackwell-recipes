# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA regression tests for opt-in block-128 FP8 MTP KV caching in Mistral 5."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import os
import types
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from b12x.attention import qsa
from b12x.preparation import compile_only_launches

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import ResolvedModel
from hyperflare_recipes.recipes.mistral5 import contract as m5_contract
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.mtp import (
    MTP_INDEX_PAGE_BYTES,
    MTP_PAGE_SIZE,
    MTPPool,
    PreparedMistral5MTP,
    _MTPCacheWriteLane,
    _MTPLane,
    _select_qsa_splits,
)
from hyperflare_recipes.recipes.mistral5.pool import (
    Mistral5StatePool,
    continuation_layout,
    effective_mtp_dsa,
    page_bytes,
    page_specs,
)
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    MTPKVQuantizationParameters,
    Mistral5Parameters,
    _FLASH_PLAIN_PAGE_BYTES,
    _FLASH_RANKS,
    _FLASH_SPECULATIVE_PAGE_BYTES,
    _MTP_BF16_PAGE_BYTES,
    _MTP_FP8_PAGE_BYTES,
    _MTP_FP8_PAGE_SAVINGS,
    _MTP_FP8_STATE_ROW_SAVINGS,
    _NANO_PLAIN_PAGE_BYTES,
    _NANO_SPECULATIVE_PAGE_BYTES,
)
from hyperflare_recipes.recipes.mistral5.reference import fp8_kv_quant_dequant_ref, mtp_layer_ref
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from ignition.preparation import contract as ignition_contract


def _nano_params_dict() -> dict[str, Any]:
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    sharing = ",".join("full" if sym == "*" else "off" for sym in pattern)
    return {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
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
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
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
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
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


def _flash_params_dict() -> dict[str, Any]:
    pattern = (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM"
        "*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    )
    sharing = ",".join("full" if sym == "*" else "off" for sym in pattern)
    return {
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 16384,
        "n_heads": 32,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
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
                "topk": 2048,
                "n_heads": 8,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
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


def _tiny_config() -> Mistral5Config:
    """Compact Mistral 5 config with 1 GDP block, 1 Sparse MQA block, and 1 MTP drafter."""
    pattern = "M-*"
    sharing = "off,off,full"
    return Mistral5Config.from_dict(
        {
            "dim": 256,
            "n_layers": 3,
            "head_dim": 256,
            "hidden_dim": 512,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 1024,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": pattern,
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
                "num_householder": 3,
            },
            "dsa": {
                "topk": 64,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": sharing,
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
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
                    "topk": 64,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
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
    )


def test_effective_mtp_dsa_explicit_and_non_mutating() -> None:
    cfg = Mistral5Config.from_dict(_nano_params_dict())
    assert cfg.dsa.fp8_kv_cache is True
    assert cfg.mtp is not None and cfg.mtp.dsa is not None and cfg.mtp.dsa.fp8_kv_cache is False

    default_dsa = effective_mtp_dsa(cfg)
    assert default_dsa is cfg.mtp.dsa
    assert default_dsa.fp8_kv_cache is False

    fp8_dsa = effective_mtp_dsa(cfg, mtp_fp8_kv_cache=True)
    assert fp8_dsa.fp8_kv_cache is True
    assert fp8_dsa.head_dim == cfg.mtp.dsa.head_dim
    assert fp8_dsa.topk == cfg.mtp.dsa.topk
    # Target config and checkpoint MTP config remain completely unmutated.
    assert cfg.dsa.fp8_kv_cache is True
    assert cfg.mtp.dsa.fp8_kv_cache is False

    bf16_dsa = effective_mtp_dsa(
        replace(cfg, mtp=replace(cfg.mtp, dsa=replace(cfg.mtp.dsa, fp8_kv_cache=True))),
        mtp_fp8_kv_cache=False,
    )
    assert bf16_dsa.fp8_kv_cache is False

    with pytest.raises(TypeError, match="mtp_fp8_kv_cache"):
        effective_mtp_dsa(cfg, mtp_fp8_kv_cache="fp8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MTP drafter"):
        effective_mtp_dsa(replace(cfg, mtp=None), mtp_fp8_kv_cache=True)


def test_exact_page_and_continuation_row_bytes_nano_and_flash() -> None:
    assert MTPPool.bytes_per_page(fp8_kv_cache=False) == _MTP_BF16_PAGE_BYTES == 73_984
    assert MTPPool.bytes_per_page(fp8_kv_cache=True) == _MTP_FP8_PAGE_BYTES == 42_240
    assert _MTP_FP8_PAGE_SAVINGS == 31_744
    assert _MTP_FP8_STATE_ROW_SAVINGS == 63_488
    # 131,072 local tokens = 2,048 64-token pages -> 65,011,712 B = 62.0 MiB saved.
    assert 2048 * _MTP_FP8_PAGE_SAVINGS == 62 * (1 << 20)

    for label, raw, plain_expected, spec_bf16_expected, spec_fp8_expected, ranks in (
        ("Nano", _nano_params_dict(), _NANO_PLAIN_PAGE_BYTES, _NANO_SPECULATIVE_PAGE_BYTES, 380_160, RECIPE.ranks),
        ("Flash", _flash_params_dict(), _FLASH_PLAIN_PAGE_BYTES, _FLASH_SPECULATIVE_PAGE_BYTES, 549_120, _FLASH_RANKS),
    ):
        cfg = Mistral5Config.from_dict(raw)
        assert page_bytes(cfg, include_mtp=False) == plain_expected
        assert page_bytes(cfg, include_mtp=True) == spec_bf16_expected
        assert page_bytes(cfg, include_mtp=True, mtp_fp8_kv_cache=False) == spec_bf16_expected
        assert page_bytes(cfg, include_mtp=True, mtp_fp8_kv_cache=True) == spec_fp8_expected

        bf16_specs = list(page_specs(cfg, include_mtp=True, mtp_fp8_kv_cache=False))
        fp8_specs = list(page_specs(cfg, include_mtp=True, mtp_fp8_kv_cache=True))
        # Target Sparse MQA specs are bit-for-bit identical.
        assert [s for s in bf16_specs if not s[0].startswith("mtp.")] == [
            s for s in fp8_specs if not s[0].startswith("mtp.")
        ]
        assert [s for s in bf16_specs if s[0].startswith("mtp.")] == [
            ("mtp.key", (32_768,)),
            ("mtp.value", (32_768,)),
            ("mtp.index_k", (8_448,)),
        ]
        assert [s for s in fp8_specs if s[0].startswith("mtp.")] == [
            ("mtp.key", (16_384,)),
            ("mtp.value", (16_384,)),
            ("mtp.key_scales", (512,)),
            ("mtp.value_scales", (512,)),
            ("mtp.index_k", (8_448,)),
        ]

        for ws, rank_costs in ranks.items():
            shard = TensorParallelShard(0, ws)
            lay_bf16 = continuation_layout(
                cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True, mtp_fp8_kv_cache=False
            )
            lay_fp8 = continuation_layout(
                cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True, mtp_fp8_kv_cache=True
            )
            assert lay_bf16.row_bytes == rank_costs.state_row_bytes, f"{label} TP{ws} BF16 mismatch"
            assert lay_bf16.row_bytes - lay_fp8.row_bytes == _MTP_FP8_STATE_ROW_SAVINGS, f"{label} TP{ws} FP8 delta"

    cfg_tiny = _tiny_config()
    with pytest.raises(ValueError, match="include_mtp=True"):
        list(page_specs(cfg_tiny, include_mtp=False, mtp_fp8_kv_cache=True))
    with pytest.raises(ValueError, match="include_mtp=True"):
        continuation_layout(cfg_tiny, include_mtp=False, mtp_fp8_kv_cache=True)


def test_mtp_pool_fp8_allocation_validation_zero_and_views() -> None:
    pool_bf16 = MTPPool.allocate(3, "cpu")
    assert pool_bf16.fp8_kv_cache is False
    assert pool_bf16.key_scales is None and pool_bf16.value_scales is None
    assert pool_bf16.nbytes == 3 * _MTP_BF16_PAGE_BYTES

    pool_fp8 = MTPPool.allocate(3, "cpu", fp8_kv_cache=True)
    assert pool_fp8.fp8_kv_cache is True
    assert pool_fp8.key_cache.dtype == torch.float8_e4m3fn
    assert pool_fp8.value_cache.dtype == torch.float8_e4m3fn
    assert pool_fp8.key_scales is not None and pool_fp8.value_scales is not None
    assert pool_fp8.key_scales.dtype == torch.float32
    assert tuple(pool_fp8.key_scales.shape) == (3, MTP_PAGE_SIZE, 1, 2)
    assert tuple(pool_fp8.value_scales.shape) == (3, MTP_PAGE_SIZE, 1, 2)
    assert pool_fp8.nbytes == 3 * _MTP_FP8_PAGE_BYTES

    # zero_() clears all 5 planes including scales.
    pool_fp8.key_cache.view(torch.uint8).fill_(7)
    pool_fp8.value_cache.view(torch.uint8).fill_(9)
    pool_fp8.key_scales.fill_(2.0)
    pool_fp8.value_scales.fill_(4.0)
    pool_fp8.index_k_cache.fill_(3)
    pool_fp8.zero_()
    assert int(pool_fp8.key_cache.view(torch.uint8).sum().item()) == 0
    assert int(pool_fp8.value_cache.view(torch.uint8).sum().item()) == 0
    assert float(pool_fp8.key_scales.abs().sum().item()) == 0.0
    assert float(pool_fp8.value_scales.abs().sum().item()) == 0.0
    assert int(pool_fp8.index_k_cache.sum().item()) == 0

    # Validation guards.
    with pytest.raises(ValueError, match="provided together"):
        MTPPool(
            pool_fp8.key_cache,
            pool_fp8.value_cache,
            pool_fp8.index_k_cache,
            key_scales=pool_fp8.key_scales,
            value_scales=None,
        )
    with pytest.raises(ValueError, match="requires contiguous float32"):
        MTPPool(pool_fp8.key_cache, pool_fp8.value_cache, pool_fp8.index_k_cache)
    with pytest.raises(ValueError, match="BF16 MTPPool does not accept"):
        MTPPool(
            pool_bf16.key_cache,
            pool_bf16.value_cache,
            pool_bf16.index_k_cache,
            key_scales=pool_fp8.key_scales,
            value_scales=pool_fp8.value_scales,
        )
    with pytest.raises(ValueError, match="contiguous float32"):
        MTPPool(
            pool_fp8.key_cache,
            pool_fp8.value_cache,
            pool_fp8.index_k_cache,
            key_scales=pool_fp8.key_scales.to(torch.bfloat16),
            value_scales=pool_fp8.value_scales.to(torch.bfloat16),
        )
    with pytest.raises(ValueError, match="divisible by 128"):
        MTPPool.allocate(1, "cpu", head_dim=192, fp8_kv_cache=True)

    # Zero-copy binding from Mistral5StatePool.mtp().
    cfg = _tiny_config()
    state_pool = Mistral5StatePool.for_model(
        cfg, slots=4, pages=4, device="cpu", include_mtp=True, mtp_trailing_pages=True, mtp_fp8_kv_cache=True
    )
    assert state_pool.mtp_uses_fp8_kv is True
    mtp_view = state_pool.mtp()
    assert mtp_view.fp8_kv_cache is True
    assert mtp_view.key_scales is not None and mtp_view.value_scales is not None
    assert mtp_view.index_k_cache is not None
    bound = MTPPool.from_views(
        mtp_view.key_cache,
        mtp_view.value_cache,
        mtp_view.index_k_cache,
        key_scales=mtp_view.key_scales,
        value_scales=mtp_view.value_scales,
    )
    assert bound.key_cache.data_ptr() == state_pool.pages["mtp.key"].data_ptr()
    assert bound.value_cache.data_ptr() == state_pool.pages["mtp.value"].data_ptr()
    assert bound.key_scales is not None and bound.key_scales.data_ptr() == state_pool.pages["mtp.key_scales"].data_ptr()
    assert (
        bound.value_scales is not None
        and bound.value_scales.data_ptr() == state_pool.pages["mtp.value_scales"].data_ptr()
    )
    assert bound.index_k_cache.data_ptr() == state_pool.pages["mtp.index_k"].data_ptr()


@pytest.mark.parametrize("mtp_trailing_pages", [True, False])
@pytest.mark.parametrize("consumed", [1, 2, 64, 65, 66, 127, 130])
def test_state_pool_shifted_snapshot_restore_all_five_mtp_fp8_planes_and_zero_target_drift(
    mtp_trailing_pages: bool,
    consumed: int,
) -> None:
    cfg = _tiny_config()
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=10,
        device="cpu",
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=mtp_trailing_pages,
        mtp_fp8_kv_cache=True,
    )
    assert [name for name, _ in pool.draft_pages()] == [
        "mtp.key",
        "mtp.value",
        "mtp.key_scales",
        "mtp.value_scales",
        "mtp.index_k",
    ]
    assert all(not name.startswith("mtp.") for name, _ in pool.target_partial_pages())

    gen = torch.Generator(device="cpu").manual_seed(1000 + consumed + int(mtp_trailing_pages) * 100)
    # Populate GDP states and all page planes with deterministic non-zero payloads.
    gdp0 = pool.gdp(0)
    gdp0.conv_state[1].copy_(torch.randn(gdp0.conv_state[1].shape, generator=gen, dtype=torch.bfloat16))
    gdp0.recurrent_state[1].copy_(torch.randn(gdp0.recurrent_state[1].shape, generator=gen, dtype=torch.float32))
    pool.region("last_hidden")[1].copy_(torch.randn((cfg.dim,), generator=gen, dtype=torch.bfloat16))

    for name, plane in pool.pages.items():
        plane.copy_(torch.randint(1, 250, plane.shape, generator=gen, dtype=torch.uint8))

    target_pages = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    draft_pages = torch.tensor([[5, 6, 7, 8]], dtype=torch.int32)

    orig_pages = {name: plane.clone() for name, plane in pool.pages.items()}
    orig_conv = gdp0.conv_state[1].clone()
    orig_rec = gdp0.recurrent_state[1].clone()
    orig_hidden = pool.region("last_hidden")[1].clone()

    # Snapshot slot 1 -> slot 2.
    pool.snapshot_slots(
        [1],
        [2],
        page_tables=target_pages,
        consumed_tokens=[consumed],
        draft_page_tables=draft_pages,
    )

    # Clobber live pages and slot 3 destination.
    for plane in pool.pages.values():
        plane.fill_(0xAA)
    pool.init_slots([3])

    # Restore slot 2 -> slot 3.
    pool.restore_slots(
        [2],
        [3],
        page_tables=target_pages,
        consumed_tokens=[consumed],
        draft_page_tables=draft_pages,
    )

    # GDP and last_hidden match bit-exact.
    assert torch.equal(gdp0.conv_state[3], orig_conv)
    assert torch.equal(gdp0.recurrent_state[3], orig_rec)
    assert torch.equal(pool.region("last_hidden")[3], orig_hidden)

    # Target partial page restored bit-exact when consumed % 64 != 0, untouched otherwise.
    if consumed % MTP_PAGE_SIZE != 0:
        t_phys = int(target_pages[0, consumed // MTP_PAGE_SIZE].item())
        for name, plane in pool.target_partial_pages():
            assert torch.equal(plane[t_phys], orig_pages[name][t_phys]), f"target plane {name} mismatch"
    else:
        for name, plane in pool.target_partial_pages():
            assert bool((plane == 0xAA).all().item()), f"full target page {name} should not be overwritten"

    # Expected active draft logical pages restored across ALL 5 MTP planes (key, value, key_scales, value_scales, index_k).
    expected_draft_logical: set[int] = set()
    if mtp_trailing_pages:
        for part in (0, 1):
            logical = consumed // MTP_PAGE_SIZE + part - 1
            if consumed > 1 and logical >= 0 and (part == 0 or consumed % MTP_PAGE_SIZE >= 2):
                expected_draft_logical.add(logical)
    else:
        draft_consumed = consumed - 1
        if draft_consumed > 0 and draft_consumed % MTP_PAGE_SIZE != 0:
            expected_draft_logical.add(draft_consumed // MTP_PAGE_SIZE)

    for logical in range(int(draft_pages.shape[1])):
        d_phys = int(draft_pages[0, logical].item())
        for name, plane in pool.draft_pages():
            if logical in expected_draft_logical:
                assert torch.equal(plane[d_phys], orig_pages[name][d_phys]), (
                    f"draft plane {name} logical={logical} consumed={consumed} mismatch"
                )
            else:
                assert bool((plane[d_phys] == 0xAA).all().item()), (
                    f"inactive draft plane {name} logical={logical} consumed={consumed} was modified"
                )


def test_contract_codec_encoding_distinguishes_bf16_and_fp8_mtp() -> None:
    # Direct checkpoint_encoding checks.
    assert (
        m5_contract.checkpoint_encoding("mtp.key", torch.uint8, (2, 32_768), mtp_fp8_kv_cache=False)
        is ignition_contract.CodecEncoding.BFLOAT16
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.value", torch.uint8, (2, 32_768), mtp_fp8_kv_cache=False)
        is ignition_contract.CodecEncoding.BFLOAT16
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.key", torch.uint8, (2, 16_384), mtp_fp8_kv_cache=True)
        is ignition_contract.CodecEncoding.BYTES
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.value", torch.uint8, (2, 16_384), mtp_fp8_kv_cache=True)
        is ignition_contract.CodecEncoding.BYTES
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.key_scales", torch.uint8, (2, 512), mtp_fp8_kv_cache=True)
        is ignition_contract.CodecEncoding.BYTES
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.value_scales", torch.uint8, (2, 512), mtp_fp8_kv_cache=True)
        is ignition_contract.CodecEncoding.BYTES
    )
    assert (
        m5_contract.checkpoint_encoding("mtp.index_k", torch.uint8, (2, MTP_INDEX_PAGE_BYTES), mtp_fp8_kv_cache=True)
        is ignition_contract.CodecEncoding.INDEX_132
    )

    # Full contract.prepare builds a valid codec_layout for an FP8 MTP pool.
    cfg = _tiny_config()
    pool = Mistral5StatePool.for_model(
        cfg,
        slots=3,
        pages=4,
        device="cpu",
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
        mtp_fp8_kv_cache=True,
    )
    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((2,), dtype=torch.int64),
        "page_tables": torch.zeros((2, 4), dtype=torch.int32),
        "draft_page_tables": torch.zeros((2, 4), dtype=torch.int32),
        **{f"cache.{name}": tensor for name, tensor in pool.pages.items()},
    }
    model_contract = m5_contract.prepare(
        signatures={},
        buffers=buffers,
        pool=pool,
        draft_lag=1,
        include_vision=False,
    )
    codec_fields = model_contract["cache"]["codec_layout"]["fields"]
    by_buffer = {entry["buffer"]: entry for entry in codec_fields if entry["buffer"].startswith("cache.mtp.")}
    assert set(by_buffer) == {
        "cache.mtp.key",
        "cache.mtp.value",
        "cache.mtp.key_scales",
        "cache.mtp.value_scales",
        "cache.mtp.index_k",
    }
    assert by_buffer["cache.mtp.key"]["encoding"] == int(ignition_contract.CodecEncoding.BYTES)
    assert by_buffer["cache.mtp.value"]["encoding"] == int(ignition_contract.CodecEncoding.BYTES)
    assert by_buffer["cache.mtp.key_scales"]["encoding"] == int(ignition_contract.CodecEncoding.BYTES)
    assert by_buffer["cache.mtp.value_scales"]["encoding"] == int(ignition_contract.CodecEncoding.BYTES)
    assert by_buffer["cache.mtp.index_k"]["encoding"] == int(ignition_contract.CodecEncoding.INDEX_132)
    # Continuation-row shifted trailing MTP fields also use BYTES (never BFLOAT16) for FP8 KV planes.
    state_by_offset = {
        entry["offset"]: entry for entry in codec_fields if entry["buffer"] == "state_pool"
    }
    for region_name, expected_enc in (
        ("mtp.key", ignition_contract.CodecEncoding.BYTES),
        ("mtp.value", ignition_contract.CodecEncoding.BYTES),
        ("mtp.key_scales", ignition_contract.CodecEncoding.BYTES),
        ("mtp.value_scales", ignition_contract.CodecEncoding.BYTES),
        ("mtp.index_k", ignition_contract.CodecEncoding.INDEX_132),
    ):
        reg = pool.layout.region(region_name)
        assert state_by_offset[reg.offset]["encoding"] == int(expected_enc)

    # Pools carrying MTP planes without explicit mtp_uses_fp8_kv fail closed instead of guessing BF16.
    ambiguous_pool = types.SimpleNamespace(layout=pool.layout, pages=pool.pages)
    with pytest.raises(ValueError, match="mtp_uses_fp8_kv"):
        m5_contract.prepare(
            signatures={},
            buffers=buffers,
            pool=ambiguous_pool,
            draft_lag=1,
            include_vision=False,
        )

    # Pools whose mtp_uses_fp8_kv flag disagrees with scale planes fail closed.
    inconsistent_pool = types.SimpleNamespace(layout=pool.layout, pages=pool.pages, mtp_uses_fp8_kv=False)
    with pytest.raises(ValueError, match="disagrees with MTP scale planes"):
        m5_contract.prepare(
            signatures={},
            buffers=buffers,
            pool=inconsistent_pool,
            draft_lag=1,
            include_vision=False,
        )


@pytest.mark.parametrize(
    ("alias", "checkpoint_idx", "world_size", "expected_bf16_page", "expected_fp8_page"),
    [
        ("nemochonk-nano", 0, 1, 411_904, 380_160),
        ("nemochonk-nano", 0, 2, 411_904, 380_160),
        ("nemochonk-nano", 0, 4, 411_904, 380_160),
        ("nemochonk-flash", 2, 4, 580_864, 549_120),
        ("nemochonk-flash", 2, 8, 580_864, 549_120),
    ],
)
def test_mtp_kv_cache_cli_planning_manifest_and_identities_cpu(
    tmp_path,
    alias: str,
    checkpoint_idx: int,
    world_size: int,
    expected_bf16_page: int,
    expected_fp8_page: int,
) -> None:
    from hyperflare_recipes.recipes.mistral5 import bootstrap
    PreparationConfig = bootstrap.PreparationConfig
    _preparation_identities = bootstrap._preparation_identities

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    checkpoint = RECIPE.checkpoints[checkpoint_idx]
    model = ResolvedModel(RECIPE, checkpoint)

    args_default = parse_args(["export", alias], recipes=(RECIPE,))
    params_default = preparation.resolve_parameters(model, args_default, configuration)
    assert params_default.mtp_kv_cache.mtp_kv_cache is None

    args_fp8 = parse_args(["export", alias, "--mtp-kv-cache", "fp8"], recipes=(RECIPE,))
    params_fp8 = preparation.resolve_parameters(model, args_fp8, configuration)
    assert params_fp8.mtp_kv_cache.mtp_kv_cache == "fp8"

    args_bf16 = parse_args(["export", alias, "--mtp-kv-cache", "bf16"], recipes=(RECIPE,))
    params_bf16 = preparation.resolve_parameters(model, args_bf16, configuration)
    assert params_bf16.mtp_kv_cache.mtp_kv_cache == "bf16"

    prep_default = PreparationConfig(parameters=params_default)
    prep_fp8 = PreparationConfig(parameters=params_fp8)
    prep_bf16 = PreparationConfig(parameters=params_bf16)
    assert prep_default.mtp_kv_cache is None and prep_default.mtp_fp8_kv_cache is None
    assert prep_fp8.mtp_kv_cache == "fp8" and prep_fp8.mtp_fp8_kv_cache is True
    assert prep_bf16.mtp_kv_cache == "bf16" and prep_bf16.mtp_fp8_kv_cache is False

    # Planning reduces speculative page_bytes and state_row_bytes while leaving weights unchanged.
    devices = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i:04d}", 96 << 30, 95 << 30, (12, 0))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_default)
    fp8_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_fp8)
    bf16_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_bf16)

    assert base_plan.page_bytes % base_plan.pages == 0
    assert fp8_plan.page_bytes % fp8_plan.pages == 0
    assert bf16_plan.page_bytes % bf16_plan.pages == 0
    assert base_plan.page_bytes // base_plan.pages == expected_bf16_page
    assert bf16_plan.page_bytes // bf16_plan.pages == expected_bf16_page
    assert fp8_plan.page_bytes // fp8_plan.pages == expected_fp8_page
    assert (base_plan.page_bytes // base_plan.pages) - (fp8_plan.page_bytes // fp8_plan.pages) == _MTP_FP8_PAGE_SAVINGS
    assert base_plan.weights_bytes == fp8_plan.weights_bytes
    assert fp8_plan.pages > base_plan.pages

    # RankCosts adjustment matches exact page_bytes and state_row_bytes deltas.
    ctx_default = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, world_size=world_size, root=params_default)
    ctx_fp8 = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, world_size=world_size, root=params_fp8)
    raw_costs = RECIPE.costs(world_size, params_default.speculation, checkpoint)
    adj_default = params_default.adjust_rank_costs(raw_costs, ctx_default)
    adj_fp8 = params_fp8.adjust_rank_costs(raw_costs, ctx_fp8)
    assert adj_default.page_bytes == expected_bf16_page
    assert adj_fp8.page_bytes == expected_fp8_page
    assert adj_default.page_bytes - adj_fp8.page_bytes == _MTP_FP8_PAGE_SAVINGS
    assert adj_default.state_row_bytes - adj_fp8.state_row_bytes == _MTP_FP8_STATE_ROW_SAVINGS

    # Manifest, reproduction args, and dict serialization.
    assert "--mtp-kv-cache" not in params_default.reproduction_args(ctx_default)
    assert params_fp8.reproduction_args(ctx_fp8)[-2:] == ["--mtp-kv-cache", "fp8"] or (
        "--mtp-kv-cache" in params_fp8.reproduction_args(ctx_fp8) and "fp8" in params_fp8.reproduction_args(ctx_fp8)
    )
    manifest_fp8 = dict((k, (scope, val)) for k, scope, val in params_fp8.manifest_parameters(ctx_fp8))
    assert manifest_fp8["speculation.mtp_kv_cache"] == (ParameterScope.DEPLOYMENT, "fp8")
    manifest_default = {k for k, _, _ in params_default.manifest_parameters(ctx_default)}
    assert "speculation.mtp_kv_cache" not in manifest_default
    assert params_fp8.to_dict(ctx_fp8)["speculation"]["mtp_kv_cache"] == "fp8"
    assert "mtp_kv_cache" not in params_default.to_dict(ctx_default).get("speculation", {})

    # Only an override of the checkpoint's effective draft format changes the graph.
    for params, matching, override in (
        ({"dim": 3072}, prep_bf16, prep_fp8),
        ({"dsa": {"fp8_kv_cache": True}, "mtp": {"dsa": {"fp8_kv_cache": False}}}, prep_bf16, prep_fp8),
        ({"mtp": {"dsa": {"fp8_kv_cache": True}}}, prep_fp8, prep_bf16),
        ({"dsa": {"fp8_kv_cache": True}}, prep_fp8, prep_bf16),
        ({"dsa": {"fp8_kv_cache": True}, "mtp": {"dsa": {}}}, prep_fp8, prep_bf16),
    ):
        t_def, ns_def, id_def = _preparation_identities(params, ["h0"], prep_default, world_size)
        t_match, ns_match, id_match = _preparation_identities(params, ["h0"], matching, world_size)
        t_override, ns_override, id_override = _preparation_identities(params, ["h0"], override, world_size)
        assert t_match == t_def != t_override
        assert ns_match == ns_def == {}
        assert ns_override == {"mtp_kv_cache": override.mtp_kv_cache}
        assert id_match == id_def != id_override

    local = replace(params_default, localspark=replace(params_default.localspark, mtp_local_window=64))
    local_bf16 = replace(local, mtp_kv_cache=params_bf16.mtp_kv_cache)
    params = {"mtp": {"dsa": {"fp8_kv_cache": True}}}
    assert _preparation_identities(params, ["h0"], PreparationConfig(parameters=local), world_size) == (
        _preparation_identities(params, ["h0"], PreparationConfig(parameters=local_bf16), world_size)
    )


@pytest.mark.parametrize(
    ("params", "default_fp8", "matching", "override"),
    [
        ({"mtp": {"dsa": {}}, "dsa": {"fp8_kv_cache": False}}, None, "fp8", "bf16"),
        ({"mtp": {}, "dsa": {}}, None, "fp8", "bf16"),
        ({"mtp": {"dsa": None}, "dsa": {"fp8_kv_cache": False}}, None, "bf16", "fp8"),
        ({}, None, "bf16", "fp8"),
        ({"mtp": {"dsa": {}}}, False, "bf16", "fp8"),
        ({"mtp": {"dsa": {"fp8_kv_cache": False}}}, True, "fp8", "bf16"),
    ],
)
def test_mtp_kv_cache_identity_defaults_cpu(
    params: dict[str, object], default_fp8: bool | None, matching: str, override: str
) -> None:
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig, _preparation_identities

    def identities(cache: str | None):
        options = replace(RECIPE.parameters, mtp_kv_cache=MTPKVQuantizationParameters(mtp_kv_cache=cache))
        return _preparation_identities(
            params, ["h0"], PreparationConfig(parameters=options), 1, default_mtp_fp8_kv_cache=default_fp8
        )

    tuning, namespace, identity = identities(None)
    assert identities(matching) == (tuning, namespace, identity)
    override_tuning, override_namespace, override_identity = identities(override)
    assert override_tuning != tuning
    assert "mtp_kv_cache" not in namespace
    assert override_namespace["mtp_kv_cache"] == override
    assert override_identity != identity


def test_mtp_kv_cache_rejects_disabled_speculation_and_invalid_values(
    tmp_path,
) -> None:
    from hyperflare_recipes.recipes.mistral5 import bootstrap
    PreparationConfig = bootstrap.PreparationConfig

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])

    # CLI rejects --no-mtp combined with --mtp-kv-cache fp8.
    args_conflict = parse_args(["export", "nemochonk-nano", "--no-mtp", "--mtp-kv-cache", "fp8"], recipes=(RECIPE,))
    with pytest.raises(UsageError, match="--no-mtp disables speculation"):
        preparation.resolve_parameters(model, args_conflict, configuration)

    # Validation rejects --mtp-draft-tokens 0 with --mtp-kv-cache fp8.
    params_zero_draft = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=0),
        mtp_kv_cache=MTPKVQuantizationParameters(mtp_kv_cache="fp8"),
    )
    ctx_zero = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1, root=params_zero_draft)
    with pytest.raises(UsageError, match="positive learned draft depth"):
        params_zero_draft.validate(ctx_zero)

    # PreparationConfig fails closed on invalid value or disabled MTP.
    with pytest.raises(ValueError, match="mtp_kv_cache"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                speculation=SpeculationParameters(draft_tokens=3),
                mtp_kv_cache=MTPKVQuantizationParameters(mtp_kv_cache="nvfp4"),
            )
        )
    with pytest.raises(ValueError, match="--mtp-kv-cache requires enabled MTP speculation"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                speculation=None,
                mtp_kv_cache=MTPKVQuantizationParameters(mtp_kv_cache="fp8"),
            )
        )


def test_fp8_block128_scale_packing_and_reference_parity_cpu() -> None:
    """Verify per-128 upward power-of-two FP8 quantization matches b12x formula and reference.py."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    k = torch.randn((8, 256), generator=gen, dtype=torch.bfloat16) * 3.0
    v = torch.randn((8, 256), generator=gen, dtype=torch.bfloat16) * 0.25
    # Include exact-zero row and tiny subnormal-scale edge case.
    k[0].zero_()
    v[1].fill_(1e-7)

    k_ref, v_ref = fp8_kv_quant_dequant_ref(k, v)

    def _quant_pack_cpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_g = x.float().view(x.shape[0], 2, 128)
        amax = x_g.abs().amax(dim=-1).clamp_min(1e-10)
        raw_scale = (amax / 448.0).to(torch.float32)
        bits = raw_scale.view(torch.int32)
        rounded_bits = (bits + 0x7FFFFF) & 0x7F800000
        scales = rounded_bits.view(torch.float32)
        inv = torch.where(scales > 0.0, 1.0 / scales, torch.zeros_like(scales))
        q_fp8 = (x_g * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_fp8.view_as(x), scales

    k_fp8, k_scales = _quant_pack_cpu(k)
    v_fp8, v_scales = _quant_pack_cpu(v)
    k_deq = (k_fp8.float().view(8, 2, 128) * k_scales.unsqueeze(-1)).view_as(k).to(torch.bfloat16)
    v_deq = (v_fp8.float().view(8, 2, 128) * v_scales.unsqueeze(-1)).view_as(v).to(torch.bfloat16)

    assert torch.equal(k_deq, k_ref)
    assert torch.equal(v_deq, v_ref)
    # Every scale is an exact power of two (mantissa bits == 0).
    assert int((k_scales.view(torch.int32) & 0x7FFFFF).sum().item()) == 0
    assert int((v_scales.view(torch.int32) & 0x7FFFFF).sum().item()) == 0

    # Verify mtp_layer_ref runs cleanly with explicit mtp_fp8_kv_cache=True vs False.
    cfg = _tiny_config()
    d = cfg.dim
    h = cfg.n_heads
    hd = cfg.head_dim
    idx_h = cfg.mtp.dsa.n_heads  # type: ignore[union-attr]
    idx_d = cfg.mtp.dsa.head_dim  # type: ignore[union-attr]
    moe = cfg.moe
    weights = {
        "mtp_norm_e.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_norm_h.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_linear.weight": torch.randn((d, 2 * d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_layers.0.attention_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_layers.0.ffn_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_layers.0.shortcut_moe_pre_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_layers.0.attention.wq.weight": torch.randn((h * hd, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.wk.weight": torch.randn((hd, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.wv.weight": torch.randn((hd, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.wo.weight": torch.randn((d, h * hd), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.indexer.q_input_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_layers.0.attention.indexer.q_input_norm.bias": torch.zeros(d, dtype=torch.bfloat16),
        "mtp_layers.0.attention.indexer.wq_b.weight": torch.randn((idx_h * idx_d, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.indexer.wk.weight": torch.randn((idx_d, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.indexer.weights_proj.weight": torch.randn((idx_h, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.attention.indexer.k_norm.weight": torch.ones(idx_d, dtype=torch.bfloat16),
        "mtp_layers.0.attention.indexer.k_norm.bias": torch.zeros(idx_d, dtype=torch.bfloat16),
        "mtp_layers.0.gate.weight": torch.randn((moe.num_experts, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.router_biases": torch.zeros(moe.num_experts, dtype=torch.float32),
        "mtp_layers.0.routed_expert_down_proj.weight": torch.randn((moe.expert_latent_dim, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.routed_expert_norm.weight": torch.ones(moe.expert_latent_dim, dtype=torch.bfloat16),
        "mtp_layers.0.routed_expert_up_proj.weight": torch.randn((d, moe.expert_latent_dim), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.shared_experts.w1.weight": torch.randn((moe.expert_hidden_dim, d), generator=gen, dtype=torch.bfloat16) * 0.02,
        "mtp_layers.0.shared_experts.w2.weight": torch.randn((d, moe.expert_hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.02,
        **{
            f"mtp_layers.0.experts.{e}.w1.weight": torch.randn((moe.expert_hidden_dim, moe.expert_latent_dim), generator=gen, dtype=torch.bfloat16) * 0.02
            for e in range(moe.num_experts)
        },
        **{
            f"mtp_layers.0.experts.{e}.w2.weight": torch.randn((moe.expert_latent_dim, moe.expert_hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.02
            for e in range(moe.num_experts)
        },
    }
    emb = torch.randn((4, d), generator=gen, dtype=torch.bfloat16)
    hid = torch.randn((4, d), generator=gen, dtype=torch.bfloat16)
    out_bf16, idx_bf16 = mtp_layer_ref(emb, hid, weights, cfg, quantize_activation=False, mtp_fp8_kv_cache=False)
    out_fp8, idx_fp8 = mtp_layer_ref(emb, hid, weights, cfg, quantize_activation=False, mtp_fp8_kv_cache=True)
    assert out_bf16.shape == out_fp8.shape == (4, d)
    # Indexer operates on identical pre-KV inputs, so selected indices match exactly.
    assert torch.equal(idx_bf16, idx_fp8)
    # FP8 block-128 KV stays close to BF16 reference output.
    cos = torch.nn.functional.cosine_similarity(out_bf16.float().flatten(), out_fp8.float().flatten(), dim=0)
    assert float(cos.item()) > 0.999


def test_mtp_fp8_kv_write_has_one_triton_candidate_cpu() -> None:
    from hyperflare_recipes.recipes.mistral5.attention import _FP8_KV_WRITE_CONTRACT, _fp8_kv_write_plan

    pool = MTPPool.allocate(2, "cpu", fp8_kv_cache=True)
    qkv = torch.empty((4, 6, 256), dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    plan = _fp8_kv_write_plan(qkv[:, 4:5], qkv[:, 5:], pool, slots, device=pool.device)
    assert plan.contract is _FP8_KV_WRITE_CONTRACT
    space = plan.contract.configure(plan.query, device=None)
    assert [candidate.backend for _, candidate in plan.contract.iterate(space)] == ["triton"]


@pytest.fixture
def _mtp_cpu_inputs(monkeypatch: pytest.MonkeyPatch):
    """Build CPU lane inputs and isolate the CUDA-only projections and indexer."""
    from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.weights import (
        DSAIndexerWeights,
        LatentMoEWeights,
        MTPWeights,
        SparseMQAWeights,
    )

    cfg = _tiny_config()
    fake_w = MTPWeights(
        norm_e=torch.ones(cfg.dim, dtype=torch.bfloat16),
        norm_h=torch.ones(cfg.dim, dtype=torch.bfloat16),
        linear=torch.zeros((cfg.dim, 2 * cfg.dim), dtype=torch.bfloat16),
        attention_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        ffn_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        attention=SparseMQAWeights(
            qkv_proj=torch.zeros((cfg.n_heads * cfg.head_dim + 2 * cfg.head_dim, cfg.dim), dtype=torch.bfloat16),
            wo=torch.zeros((cfg.dim, cfg.n_heads * cfg.head_dim), dtype=torch.bfloat16),
            q_size=cfg.n_heads * cfg.head_dim,
            kv_size=cfg.head_dim,
            local_q_heads=cfg.n_heads,
            indexer=DSAIndexerWeights(
                q_input_norm_weight=torch.ones(cfg.dim, dtype=torch.bfloat16),
                q_input_norm_bias=torch.zeros(cfg.dim, dtype=torch.bfloat16),
                wq_b=torch.zeros((4 * 128, cfg.dim), dtype=torch.bfloat16),
                wk_weights_proj=torch.zeros((128 + 4, cfg.dim), dtype=torch.bfloat16),
                k_norm_weight=torch.ones(128, dtype=torch.bfloat16),
                k_norm_bias=torch.zeros(128, dtype=torch.bfloat16),
                n_heads=4,
                head_dim=128,
            ),
        ),
        ffn=LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
            gate=torch.zeros((cfg.moe.num_experts, cfg.dim), dtype=torch.bfloat16),
            router_biases=torch.zeros(cfg.moe.num_experts, dtype=torch.float32),
            routed_expert_down_proj=torch.zeros((cfg.moe.expert_latent_dim, cfg.dim), dtype=torch.bfloat16),
            routed_expert_norm=torch.ones(cfg.moe.expert_latent_dim, dtype=torch.bfloat16),
            routed_expert_up_proj=torch.zeros((cfg.dim, cfg.moe.expert_latent_dim), dtype=torch.bfloat16),
            experts=MagicMock(),
            shared_experts=UngatedMLPWeights(
                w1=torch.zeros((cfg.moe.expert_hidden_dim, cfg.dim), dtype=torch.bfloat16),
                w2=torch.zeros((cfg.dim, cfg.moe.expert_hidden_dim), dtype=torch.bfloat16),
            ),
        ),
    )
    tok_emb = torch.zeros((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)
    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "prepare_projection", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "UnquantizedProjection", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "PreparedRoutedExperts", lambda *a, **kw: MagicMock(_is_tiered_routed_experts=False))
    monkeypatch.setattr(mtp_mod, "PreparedUngatedMLP", lambda *a, **kw: MagicMock(intermediate=None, w2_mx=None))
    monkeypatch.setattr(mtp_mod, "PreparedSparseIndexer", lambda *a, **kw: MagicMock())
    return cfg, fake_w, tok_emb


def test_mtp_fp8_kv_global_kv_tap_run_full_cpu(monkeypatch: pytest.MonkeyPatch, _mtp_cpu_inputs) -> None:
    from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod

    cfg, weights, tok_emb = _mtp_cpu_inputs
    pool = MTPPool.allocate(2, "cpu", head_dim=cfg.head_dim, fp8_kv_cache=True)
    tap = MagicMock()
    declare = MagicMock()
    write_fp8 = MagicMock()
    launch = MagicMock()
    monkeypatch.setattr(mtp_mod, "PreparedMistral5GlobalKVTap", lambda **kw: tap)
    monkeypatch.setattr(mtp_mod, "prepare_triton", lambda fn, *a, **kw: types.SimpleNamespace(compiled=fn))
    monkeypatch.setattr(mtp_mod, "launch_triton", launch)
    monkeypatch.setattr(mtp_mod, "declare", declare)
    monkeypatch.setattr(mtp_mod, "write_fp8_block128_kv", write_fp8)
    monkeypatch.setattr(qsa, "compile_sparse_paged_gqa", MagicMock())
    monkeypatch.setattr(qsa, "launch_sparse_paged_gqa", MagicMock())
    lane = _MTPLane(
        rows=2,
        mode="decode",
        max_pages=2,
        config=cfg,
        mtp_cfg=cfg.mtp,
        dsa_cfg=effective_mtp_dsa(cfg, mtp_fp8_kv_cache=True),
        weights=replace(weights, global_kv_tap=MagicMock()),
        prepared_experts=MagicMock(_is_offloaded_layer_scales=False),
        tok_embeddings=tok_emb,
        lm_head=None,
        pool=pool,
        donor_kv=MagicMock(),
        shard=TensorParallelShard(0, 1),
        session=MagicMock(),
        workspace=MagicMock(),
        all_reduce=None,
        activation_mode="auto",
        name="mistral5.mtp.tap",
    )
    assert not lane.is_local and lane.metadata is not None
    assert [req.name for req in declare.call_args.args[1]] == ["mistral5.mtp.tap.fp8_kv_write"]
    lane.metadata.slot_mapping.copy_(torch.tensor([3, 65]))
    lane.run_full(compute_logits=False)

    tap.run_and_dual_norm.assert_called_once()
    write_fp8.assert_called_once()
    k, v, kc, vc, ks, vs, slots = write_fp8.call_args.args
    assert k.is_set_to(lane.qkv[:, lane.q_size : lane.q_size + cfg.head_dim].view(2, 1, cfg.head_dim))
    assert v.is_set_to(lane.qkv[:, lane.q_size + cfg.head_dim :].view(2, 1, cfg.head_dim))
    assert kc is pool.key_cache and vc is pool.value_cache
    assert ks is pool.key_scales and vs is pool.value_scales
    assert slots is lane.metadata.slot_mapping
    kernels = [call.args[0] for call in launch.call_args_list]
    assert mtp_mod._write_bf16_kv_kernel not in kernels
    assert kernels.count(mtp_mod._dsa_k_norm_quant_write_kernel) == 1


def test_prepared_mtp_and_lane_fp8_wiring_and_rebind_guards_cpu(monkeypatch: pytest.MonkeyPatch, _mtp_cpu_inputs) -> None:
    """Verify FP8 KV write/read dispatch, DCP scale forwarding, and fail-closed pool guards on CPU."""
    from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod

    cfg, fake_w, tok_emb = _mtp_cpu_inputs
    pool_bf16 = MTPPool.allocate(2, "cpu", head_dim=cfg.head_dim, fp8_kv_cache=False)
    pool_fp8 = MTPPool.allocate(2, "cpu", head_dim=cfg.head_dim, fp8_kv_cache=True)
    pool_fp8_b = MTPPool.allocate(3, "cpu", head_dim=cfg.head_dim, fp8_kv_cache=True)

    # Fail closed on pool vs resolved DSA format mismatch (no silent mutation).
    with pytest.raises(ValueError, match="does not match resolved MTP DSA"):
        PreparedMistral5MTP(cfg, fake_w, tok_emb, None, pool_fp8)
    with pytest.raises(ValueError, match="does not match resolved MTP DSA"):
        PreparedMistral5MTP(cfg, fake_w, tok_emb, None, pool_bf16, mtp_fp8_kv_cache=True)

    # Verify _MTPCacheWriteLane FP8 write declaration, execution, and rebind behavior.
    declared_names: list[str] = []
    write_fp8_calls: list[tuple[torch.Tensor, ...]] = []
    triton_prepared: list[object] = []

    monkeypatch.setattr(
        mtp_mod,
        "prepare_triton",
        lambda fn, *a, **kw: (triton_prepared.append(fn), types.SimpleNamespace(compiled=fn))[1],
    )
    monkeypatch.setattr(mtp_mod, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(mtp_mod, "declare", lambda session, reqs: declared_names.extend(req.name for req in reqs))
    monkeypatch.setattr(mtp_mod, "write_fp8_block128_kv", lambda *args: write_fp8_calls.append(args))

    fp8_dsa = effective_mtp_dsa(cfg, mtp_fp8_kv_cache=True)
    lane = _MTPCacheWriteLane(
        rows=4,
        config=cfg,
        mtp_cfg=cfg.mtp,  # type: ignore[arg-type]
        dsa_cfg=fp8_dsa,
        weights=fake_w,
        tok_embeddings=tok_emb,
        pool=pool_fp8,
        shard=TensorParallelShard(0, 1),
        session=MagicMock(),
        workspace=MagicMock(),
        all_reduce=None,
        activation_mode="auto",
        name="mistral5.mtp.absorb4",
    )
    assert lane.fp8_kv_cache is True
    assert declared_names == ["mistral5.mtp.absorb4.fp8_kv_write"]
    assert mtp_mod._write_bf16_kv_kernel not in triton_prepared

    lane.run_cache_write()
    assert len(write_fp8_calls) == 1
    k_v, v_v, kc, vc, ks, vs, slots = write_fp8_calls[0]
    assert tuple(k_v.shape) == (4, 1, cfg.head_dim)
    assert tuple(v_v.shape) == (4, 1, cfg.head_dim)
    assert kc is pool_fp8.key_cache and vc is pool_fp8.value_cache
    assert ks is pool_fp8.key_scales and vs is pool_fp8.value_scales
    assert slots is lane.slot_mapping

    # Rebind to another FP8 pool succeeds and updates scales passed to write_fp8_block128_kv.
    lane.rebind_pool(pool_fp8_b)
    lane.run_cache_write()
    assert write_fp8_calls[-1][2] is pool_fp8_b.key_cache
    assert write_fp8_calls[-1][4] is pool_fp8_b.key_scales
    assert write_fp8_calls[-1][5] is pool_fp8_b.value_scales

    # Cross-format rebind (FP8 -> BF16) fails closed without mutating lane.pool.
    with pytest.raises(ValueError, match="Cannot rebind MTP lane"):
        lane.rebind_pool(pool_bf16)
    assert lane.pool is pool_fp8_b

    # Verify _MTPLane forwards key_scales & value_scales to qsa.compile_sparse_paged_gqa & launch_sparse_paged_gqa
    # in BOTH non-DCP and DCP modes.
    qsa_compile_calls: list[dict[str, Any]] = []
    qsa_launch_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mtp_mod, "PreparedAllGather", lambda *a, **kw: MagicMock(gated=False))
    monkeypatch.setattr(mtp_mod, "PreparedLseReduceScatter", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "prepare_pack_scores", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(mtp_mod, "prepare_merge_owned_topk", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(mtp_mod, "pack_scores", lambda *a, **kw: None)
    monkeypatch.setattr(mtp_mod, "merge_owned_topk", lambda *a, **kw: None)
    monkeypatch.setattr(
        mtp_mod.qsa,
        "compile_sparse_paged_gqa",
        lambda **kw: (qsa_compile_calls.append(kw), {"direct": object(), "split": object(), "merge": object()})[1],
    )
    monkeypatch.setattr(mtp_mod.qsa, "launch_sparse_paged_gqa", lambda **kw: qsa_launch_calls.append(kw))

    # Non-DCP lane.
    decode_lane = _MTPLane(
        rows=2,
        mode="decode",
        max_pages=4,
        config=cfg,
        mtp_cfg=cfg.mtp,  # type: ignore[arg-type]
        dsa_cfg=fp8_dsa,
        weights=fake_w,
        prepared_experts=MagicMock(_is_offloaded_layer_scales=False),
        tok_embeddings=tok_emb,
        lm_head=None,
        pool=pool_fp8,
        shard=TensorParallelShard(0, 1),
        session=MagicMock(),
        workspace=MagicMock(),
        all_reduce=None,
        activation_mode="auto",
        name="mistral5.mtp.decode2",
        context=None,
    )
    assert qsa_compile_calls[-1]["key_scales"] is pool_fp8.key_scales
    assert qsa_compile_calls[-1]["value_scales"] is pool_fp8.value_scales
    decode_lane.run_full(compute_logits=False)
    assert qsa_launch_calls[-1]["key_scales"] is pool_fp8.key_scales
    assert qsa_launch_calls[-1]["value_scales"] is pool_fp8.value_scales

    # DCP lane.
    fake_context = types.SimpleNamespace(
        shards=types.SimpleNamespace(world=2, index=torch.tensor([0], dtype=torch.int64)),
        slices=lambda rows: [(0, rows)],
        candidates=MagicMock(),
        heads=MagicMock(),
        coordinator=None,
        remote=False,
    )
    dcp_lane = _MTPLane(
        rows=2,
        mode="decode",
        max_pages=4,
        config=cfg,
        mtp_cfg=cfg.mtp,  # type: ignore[arg-type]
        dsa_cfg=fp8_dsa,
        weights=fake_w,
        prepared_experts=MagicMock(_is_offloaded_layer_scales=False),
        tok_embeddings=tok_emb,
        lm_head=None,
        pool=pool_fp8,
        shard=TensorParallelShard(0, 1),
        session=MagicMock(),
        workspace=MagicMock(),
        all_reduce=None,
        activation_mode="auto",
        name="mistral5.mtp.dcp_decode2",
        context=fake_context,  # type: ignore[arg-type]
    )
    assert qsa_compile_calls[-1]["return_lse"] is True
    assert qsa_compile_calls[-1]["key_scales"] is pool_fp8.key_scales
    assert qsa_compile_calls[-1]["value_scales"] is pool_fp8.value_scales
    dcp_lane.run_full(compute_logits=False)
    assert qsa_launch_calls[-1]["key_scales"] is pool_fp8.key_scales
    assert qsa_launch_calls[-1]["value_scales"] is pool_fp8.value_scales
    assert qsa_launch_calls[-1]["output_lse"] is not None


def test_mtp_fp8_kv_rejects_local_window_conflict() -> None:
    """Combining --mtp-kv-cache fp8 with --mtp-local-window fails closed across recipe, bootstrap, and pool."""
    from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.mistral5.recipe import (
        RECIPE,
        LocalSparkParameters,
        Mistral5Parameters,
        MTPKVQuantizationParameters,
    )
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters

    cfg = _tiny_config()
    with pytest.raises(ValueError, match="mtp_local_window"):
        continuation_layout(cfg, include_mtp=True, mtp_local_window=64, mtp_fp8_kv_cache=True)
    with pytest.raises(ValueError, match="mtp_local_window"):
        Mistral5StatePool.for_model(
            cfg, slots=3, pages=4, device="cpu", include_mtp=True, mtp_local_window=64, mtp_fp8_kv_cache=True
        )

    params = Mistral5Parameters(
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=7, token_capacity=64),
        mtp_kv_cache=MTPKVQuantizationParameters(mtp_kv_cache="fp8"),
        localspark=LocalSparkParameters(mtp_local_window=64),
    )
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, gpus=(), world_size=1)
    with pytest.raises(UsageError, match="--mtp-local-window"):
        params.validate(ctx)
    with pytest.raises(ValueError, match="--mtp-local-window"):
        PreparationConfig(parameters=params, devices=(0,))


def test_cache_write_lane_local_mtp_pool_allows_bf16_and_rejects_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_MTPCacheWriteLane accepts LocalMTPPool with BF16 DSA and rejects FP8 DSA."""
    from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod
    from hyperflare_recipes.recipes.mistral5.localspark import LocalMTPPool
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.mtp import _MTPCacheWriteLane
    from hyperflare_recipes.recipes.mistral5.weights import (
        LatentMoEWeights,
        MTPWeights,
        SparseMQAWeights,
    )

    cfg = _tiny_config()
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    bf16_dsa = effective_mtp_dsa(cfg, mtp_fp8_kv_cache=False)
    fp8_dsa = effective_mtp_dsa(cfg, mtp_fp8_kv_cache=True)

    local_pool = LocalMTPPool(
        local_k=torch.zeros((3, 64, cfg.head_dim), dtype=torch.bfloat16),
        local_v=torch.zeros((3, 64, cfg.head_dim), dtype=torch.bfloat16),
        window_size=64,
    )
    fake_w = MTPWeights(
        norm_e=torch.ones(cfg.dim, dtype=torch.bfloat16),
        norm_h=torch.ones(cfg.dim, dtype=torch.bfloat16),
        linear=torch.zeros((cfg.dim, 2 * cfg.dim), dtype=torch.bfloat16),
        attention_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        ffn_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
        attention=SparseMQAWeights(
            qkv_proj=torch.zeros((cfg.n_heads * cfg.head_dim + 2 * cfg.head_dim, cfg.dim), dtype=torch.bfloat16),
            wo=torch.zeros((cfg.dim, cfg.n_heads * cfg.head_dim), dtype=torch.bfloat16),
            q_size=cfg.n_heads * cfg.head_dim,
            kv_size=cfg.head_dim,
            local_q_heads=cfg.n_heads,
            indexer=None,
        ),
        ffn=LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=torch.ones(cfg.dim, dtype=torch.bfloat16),
            gate=torch.zeros((cfg.moe.num_experts, cfg.dim), dtype=torch.bfloat16),
            router_biases=torch.zeros(cfg.moe.num_experts, dtype=torch.float32),
            routed_expert_down_proj=torch.zeros((cfg.moe.expert_latent_dim, cfg.dim), dtype=torch.bfloat16),
            routed_expert_norm=torch.ones(cfg.moe.expert_latent_dim, dtype=torch.bfloat16),
            routed_expert_up_proj=torch.zeros((cfg.dim, cfg.moe.expert_latent_dim), dtype=torch.bfloat16),
            experts=MagicMock(),
            shared_experts=UngatedMLPWeights(
                w1=torch.zeros((cfg.moe.expert_hidden_dim, cfg.dim), dtype=torch.bfloat16),
                w2=torch.zeros((cfg.dim, cfg.moe.expert_hidden_dim), dtype=torch.bfloat16),
            ),
        ),
    )
    tok_emb = torch.zeros((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)

    # LocalMTPPool + FP8 DSA fails closed with ValueError (never AttributeError).
    with pytest.raises(ValueError, match="LocalMTPPool"):
        _MTPCacheWriteLane(
            rows=2,
            config=cfg,
            mtp_cfg=cfg.mtp,
            dsa_cfg=fp8_dsa,
            weights=fake_w,
            tok_embeddings=tok_emb,
            pool=local_pool,
            shard=TensorParallelShard(0, 1),
            session=MagicMock(),
            workspace=MagicMock(),
            all_reduce=None,
            activation_mode="auto",
            name="mistral5.mtp.local_fp8_reject",
        )

    # Non-pool object fails closed with TypeError.
    with pytest.raises(TypeError, match="MTPPool or LocalMTPPool"):
        _MTPCacheWriteLane(
            rows=2,
            config=cfg,
            mtp_cfg=cfg.mtp,
            dsa_cfg=bf16_dsa,
            weights=fake_w,
            tok_embeddings=tok_emb,
            pool=object(),  # type: ignore[arg-type]
            shard=TensorParallelShard(0, 1),
            session=MagicMock(),
            workspace=MagicMock(),
            all_reduce=None,
            activation_mode="auto",
            name="mistral5.mtp.bad_pool_reject",
        )

    # LocalMTPPool + BF16 DSA constructs cleanly with is_local=True and fp8_kv_cache=False.
    monkeypatch.setattr(mtp_mod, "PreparedEmbedding", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "prepare_projection", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "UnquantizedProjection", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(mtp_mod, "prepare_triton", lambda fn, *a, **kw: types.SimpleNamespace(compiled=fn))
    monkeypatch.setattr(mtp_mod, "launch_triton", lambda *a, **kw: None)

    local_lane = _MTPCacheWriteLane(
        rows=2,
        config=cfg,
        mtp_cfg=cfg.mtp,
        dsa_cfg=bf16_dsa,
        weights=fake_w,
        tok_embeddings=tok_emb,
        pool=local_pool,
        shard=TensorParallelShard(0, 1),
        session=MagicMock(),
        workspace=MagicMock(),
        all_reduce=None,
        activation_mode="auto",
        name="mistral5.mtp.local_bf16_ok",
    )
    assert local_lane.is_local is True
    assert local_lane.fp8_kv_cache is False


def _mtp_kv_inputs(pool: MTPPool, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = pool.num_pages * MTP_PAGE_SIZE
    kv = torch.randn((tokens, 2, 1, pool.head_dim), device=pool.device, dtype=torch.bfloat16, generator=gen)
    key, value = kv.mul_(0.5).unbind(1)
    key[..., 128:].mul_(2)
    value[..., :128].mul_(0.5)
    slots = torch.randperm(tokens, generator=gen, device=pool.device)
    return key, value, slots


def _prepare_mtp_qsa(
    pool: MTPPool, query: torch.Tensor, *, return_lse: bool
) -> tuple[Callable[[], torch.Tensor], torch.Tensor | None]:
    rows, heads, dim = query.shape
    device = pool.device
    tokens = pool.num_pages * MTP_PAGE_SIZE
    positions = torch.arange(tokens - rows, tokens, dtype=torch.int64, device=device)
    selected = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
    selected[:, :tokens] = torch.arange(tokens, dtype=torch.int32, device=device)
    selected.masked_fill_(selected > positions[:, None], -1)
    operands = dict(
        query=query,
        key_cache=pool.key_cache,
        value_cache=pool.value_cache,
        key_scales=pool.key_scales,
        value_scales=pool.value_scales,
        request_ids=torch.zeros(rows, dtype=torch.int32, device=device),
        selected_positions=selected,
        direct_kv_warps=2,
    )
    with compile_only_launches():
        programs = qsa.compile_sparse_paged_gqa(**operands, return_lse=return_lse)
    splits = _select_qsa_splits(rows, kv_heads=1, selection_width=selected.shape[1])
    partial_output = partial_lse = None
    if splits > 1:
        partial_output = torch.empty((rows, splits, heads, dim), dtype=torch.float32, device=device)
        partial_lse = torch.empty((rows, splits, heads), dtype=torch.float32, device=device)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=device) if return_lse else None
    launch = partial(
        qsa.launch_sparse_paged_gqa,
        **operands,
        block_table=torch.arange(pool.num_pages, dtype=torch.int32, device=device).unsqueeze(0),
        query_positions=positions,
        output=torch.empty_like(query),
        output_lse=lse,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=dim**-0.5,
        block_n=16,
        splits=splits,
        _prepared=programs,
    )
    return launch, lse


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
def test_mtp_fp8_kv_write_and_qsa_parity_cuda() -> None:
    from hyperflare_recipes.recipes.mistral5.reference import _ceil_pow2_f32

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(271)
    bf16 = MTPPool.allocate(num_pages=16, device=device, head_dim=256)
    fp8 = MTPPool.allocate(num_pages=16, device=device, head_dim=256, fp8_kv_cache=True)
    assert fp8.key_scales is not None and fp8.value_scales is not None
    key, value, slots = _mtp_kv_inputs(fp8, gen)
    bf16.key_cache.flatten(0, 1).index_copy_(0, slots, key)
    bf16.value_cache.flatten(0, 1).index_copy_(0, slots, value)
    qsa.write_fp8_block128_kv(key, value, fp8.key_cache, fp8.value_cache, fp8.key_scales, fp8.value_scales, slots)

    # Inactive padded slots (-1) must leave FP8 KV and scale planes bit-exact.
    k_before, v_before = fp8.key_cache.clone(), fp8.value_cache.clone()
    ks_before, vs_before = fp8.key_scales.clone(), fp8.value_scales.clone()
    inactive_slots = torch.full((4,), -1, dtype=slots.dtype, device=device)
    qsa.write_fp8_block128_kv(
        key[:4] * 10.0, value[:4] * 10.0, fp8.key_cache, fp8.value_cache, fp8.key_scales, fp8.value_scales, inactive_slots
    )
    assert torch.equal(fp8.key_cache, k_before) and torch.equal(fp8.value_cache, v_before)
    assert torch.equal(fp8.key_scales, ks_before) and torch.equal(fp8.value_scales, vs_before)

    k_ref, v_ref = fp8_kv_quant_dequant_ref(bf16.key_cache, bf16.value_cache)
    for source, packed, scales, ref in (
        (bf16.key_cache, fp8.key_cache, fp8.key_scales, k_ref),
        (bf16.value_cache, fp8.value_cache, fp8.value_scales, v_ref),
    ):
        amax = source.float().unflatten(-1, (2, 128)).abs().amax(dim=-1)
        assert torch.equal(scales, _ceil_pow2_f32(amax / 448.0))
        dequant = packed.float().unflatten(-1, (2, 128)) * scales.unsqueeze(-1)
        assert torch.equal(dequant.flatten(-2).bfloat16(), ref)

    # Single-head caches use split attention through 128 rows and direct attention above it.
    for rows in (4, 256):
        query = torch.randn((rows, 16, 256), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
        for return_lse in (False, True):
            run_bf16, lse_bf16 = _prepare_mtp_qsa(bf16, query, return_lse=return_lse)
            run_fp8, lse_fp8 = _prepare_mtp_qsa(fp8, query, return_lse=return_lse)
            expected, actual = run_bf16().float(), run_fp8().float()
            assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
            cos = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
            assert cos.item() > 0.999
            torch.testing.assert_close(actual, expected, rtol=0, atol=0.01)
            if return_lse:
                assert lse_bf16 is not None and lse_fp8 is not None
                assert torch.isfinite(lse_bf16).all() and torch.isfinite(lse_fp8).all()
                torch.testing.assert_close(lse_fp8, lse_bf16, rtol=0, atol=0.01)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
def test_mtp_fp8_kv_cuda_graph_and_state_pool_snapshot_cuda() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(272)
    cfg = _tiny_config()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        state = Mistral5StatePool.for_model(
            cfg, slots=4, pages=16, device=device, speculative_tokens=3,
            include_mtp=True, mtp_trailing_pages=True, mtp_fp8_kv_cache=True,
        )
        # The target-only budget excludes two trailing draft pages per continuation row.
        target_row_bytes = continuation_layout(cfg, speculative_tokens=3).row_bytes
        assert state.backing.untyped_storage().nbytes() == 4 * (target_row_bytes + 2 * _MTP_FP8_PAGE_BYTES)
        assert all(plane.device == device for plane in state.pages.values())
        page_storage = sum(plane.untyped_storage().nbytes() for plane in state.pages.values())
        assert page_storage == 16 * (page_bytes(cfg) + _MTP_FP8_PAGE_BYTES)
        view = state.mtp()
        assert view.index_k_cache is not None and view.key_scales is not None and view.value_scales is not None
        pool = MTPPool.from_views(
            view.key_cache, view.value_cache, view.index_k_cache,
            key_scales=view.key_scales, value_scales=view.value_scales,
        )
        key, value, slots = _mtp_kv_inputs(pool, gen)
        query = torch.randn((4, 16, 256), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
        attend, lse = _prepare_mtp_qsa(pool, query, return_lse=True)
        assert lse is not None

        def run() -> torch.Tensor:
            qsa.write_fp8_block128_kv(key, value, view.key_cache, view.value_cache, view.key_scales, view.value_scales, slots)
            return attend()

        eager = run().clone()
        eager_lse = lse.clone()
        planes = dict(state.draft_pages())
        assert set(planes) == {"mtp.key", "mtp.value", "mtp.key_scales", "mtp.value_scales", "mtp.index_k"}
        eager_kv = {name: plane.clone() for name, plane in planes.items() if name != "mtp.index_k"}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        for _ in range(2):
            pool.zero_()
            output.fill_(torch.nan)
            lse.fill_(torch.nan)
            graph.replay()
            assert torch.equal(output, eager) and torch.equal(lse, eager_lse)
            for name, expected in eager_kv.items():
                assert torch.equal(planes[name], expected), name

        # At 130 consumed tokens the lag-one drafter owns logical pages 1 and 2 as its trailing pair.
        pool.index_k_cache.random_(1, 255, generator=gen)
        target = torch.tensor([[1, 2, 3]], device=device, dtype=torch.int32)
        draft = torch.tensor([[4, 9, 5]], device=device, dtype=torch.int32)
        restored = torch.tensor([[6, 11, 8]], device=device, dtype=torch.int32)
        saved = {name: plane[[9, 5]] for name, plane in planes.items()}
        state.snapshot_slots([1], [2], page_tables=target, consumed_tokens=[130], draft_page_tables=draft)
        for name, plane in planes.items():
            assert torch.equal(state.region(name)[2], saved[name]), name
            plane.zero_()
        state.restore_slots([2], [3], page_tables=target, consumed_tokens=[130], draft_page_tables=restored)
        for name, plane in planes.items():
            assert torch.equal(plane[[11, 8]], saved[name]), name
            assert not plane[6].any(), name


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@torch.no_grad()
def test_prepared_mtp_fp8_kv_lane_rebind_and_global_kv_tap_parity_cuda() -> None:
    """Exercise PreparedMistral5MTP / _MTPLane / _MTPCacheWriteLane with FP8 MTPPool, rebind_pool, and GlobalKVTap."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, SparseMQACacheView
    from tests.mistral5.test_localspark import (
        _canonical_mistral5_config_dict,
        _make_synthetic_mtp_weights,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(273)

    cfg = Mistral5Config.from_dict(
        _canonical_mistral5_config_dict(
            pattern="M*E",
            dim=512,
            head_dim=256,
            n_heads=16,
            vocab_size=512,
            num_experts=8,
            num_experts_per_tok=2,
            expert_hidden_dim=256,
            expert_latent_dim=256,
        )
    )
    tok_emb = torch.randn((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16, device=device) * 0.05
    lm_head = torch.randn((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16, device=device) * 0.05
    weights = _make_synthetic_mtp_weights(cfg, device, include_indexer=True, include_gkv=True)

    donor_kv = SparseMQACacheView(
        key_cache=(torch.randn((4, PAGE_TOKENS, 1, 256), dtype=torch.float32, device=device) * 0.1).to(
            torch.float8_e4m3fn
        ),
        value_cache=(torch.randn((4, PAGE_TOKENS, 1, 256), dtype=torch.float32, device=device) * 0.1).to(
            torch.float8_e4m3fn
        ),
        key_scales=torch.ones((4, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
        value_scales=torch.ones((4, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
        index_k_cache=None,
        fp8_kv_cache=True,
    )

    pool_bf16 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim, fp8_kv_cache=False)
    pool_fp8 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim, fp8_kv_cache=True)
    pool_fp8_larger = MTPPool.allocate(num_pages=6, device=device, head_dim=cfg.head_dim, fp8_kv_cache=True)

    prompt_tokens = torch.randint(0, cfg.vocab_size, (16,), dtype=torch.int64, device=device)
    prompt_hidden = torch.randn((16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.2
    step_tokens = torch.randint(0, cfg.vocab_size, (2,), dtype=torch.int64, device=device)
    step_hidden = torch.randn((2, cfg.dim), dtype=torch.bfloat16, device=device) * 0.2
    page_table = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)

    with (
        PreparationSession(device=device, autotune=False, compile_workers=0) as session_bf16,
        PreparationSession(device=device, autotune=False, compile_workers=0) as session_fp8,
    ):
        mtp_bf16 = PreparedMistral5MTP(
            cfg, weights, tok_emb, lm_head, pool_bf16,
            donor_kv=donor_kv, max_batch_size=2, max_prefill_tokens=16, max_pages_per_seq=4,
            prefill_cache_only=False, mtp_fp8_kv_cache=False, session=session_bf16,
        )
        mtp_fp8 = PreparedMistral5MTP(
            cfg, weights, tok_emb, lm_head, pool_fp8,
            donor_kv=donor_kv, max_batch_size=2, max_prefill_tokens=16, max_pages_per_seq=4,
            prefill_cache_only=False, mtp_fp8_kv_cache=True, session=session_fp8,
        )
        session_bf16.freeze()
        session_fp8.freeze()

        try:
            assert mtp_fp8._prefill.fp8_kv_cache is True
            assert mtp_fp8._prefill.global_kv_tap is not None
            assert mtp_fp8.decode_lane(2).fp8_kv_cache is True
            assert mtp_fp8.decode_lane(2).global_kv_tap is not None

            # Prepare non-empty GlobalKVTap donor slots so prefill and decode both exercise the live tap.
            for mtp_obj in (mtp_bf16, mtp_fp8):
                ptap = mtp_obj._prefill.global_kv_tap
                assert ptap is not None
                sel_prefill = torch.full((ptap.rows, ptap.k_sel), -1, dtype=torch.int32, device=device)
                sel_prefill[:, :16] = torch.arange(16, dtype=torch.int32, device=device)
                ptap.prepare_round_slots(
                    sel_prefill,
                    page_table.unsqueeze(0).expand(ptap.rows, -1).contiguous(),
                    torch.full((ptap.rows,), 16, dtype=torch.int32, device=device),
                )
                assert int(ptap.k_limit.min().item()) > 0
                dtap = mtp_obj.decode_lane(2).global_kv_tap
                assert dtap is not None
                sel_dec = torch.full((dtap.rows, dtap.k_sel), -1, dtype=torch.int32, device=device)
                sel_dec[:, :16] = torch.arange(16, dtype=torch.int32, device=device)
                dtap.prepare_round_slots(
                    sel_dec,
                    page_table.unsqueeze(0).expand(dtap.rows, -1).contiguous(),
                    torch.full((dtap.rows,), 16, dtype=torch.int32, device=device),
                )
                assert int(dtap.k_limit.min().item()) > 0

            # Paged prefill + GlobalKVTap run_full() parity on GPU under active frozen PreparationSessions.
            out_bf16, _ = mtp_bf16.prefill(prompt_tokens, prompt_hidden, page_table=page_table)
            out_fp8, _ = mtp_fp8.prefill(prompt_tokens, prompt_hidden, page_table=page_table)
            assert out_bf16 is not None and out_fp8 is not None
            assert torch.isfinite(out_bf16.float()).all() and torch.isfinite(out_fp8.float()).all()
            cos_prefill = torch.nn.functional.cosine_similarity(
                out_fp8.float().flatten(), out_bf16.float().flatten(), dim=0
            ).item()
            assert cos_prefill > 0.995, f"expected FP8 MTP prefill cosine > 0.995, got {cos_prefill:.6f}"
            assert pool_fp8.key_scales is not None and pool_fp8.key_scales[0, :16].count_nonzero().item() > 0

            # Decode lane parity via step() reading the written FP8 MTP KV pages.
            from hyperflare_recipes.recipes.mistral5.mtp import MTPMetadata

            step_meta = MTPMetadata.allocate(2, 4, device)
            step_meta.positions.copy_(torch.tensor([16, 17], dtype=torch.int32, device=device))
            step_meta.slot_mapping.copy_(torch.tensor([16, 17], dtype=torch.int64, device=device))
            step_meta.cache_lengths.copy_(torch.tensor([17, 18], dtype=torch.int32, device=device))
            step_meta.page_table.copy_(page_table.unsqueeze(0).expand(2, -1))
            _, dec_bf16, _ = mtp_bf16.step(step_tokens, step_hidden, step_meta, compute_logits=True)
            _, dec_fp8, _ = mtp_fp8.step(step_tokens, step_hidden, step_meta, compute_logits=True)
            assert dec_bf16 is not None and dec_fp8 is not None
            assert torch.isfinite(dec_bf16.float()).all() and torch.isfinite(dec_fp8.float()).all()
            cos_dec = torch.nn.functional.cosine_similarity(
                dec_fp8.float().flatten(), dec_bf16.float().flatten(), dim=0
            ).item()
            assert cos_dec > 0.995, f"expected FP8 MTP decode logits cosine > 0.995, got {cos_dec:.6f}"

            # rebind_pool() across different page counts (4 -> 6 pages) on GPU succeeds and reproduces parity.
            mtp_fp8.rebind_pool(pool_fp8_larger)
            assert mtp_fp8._prefill.pool is pool_fp8_larger
            assert mtp_fp8.decode_lane(2).pool is pool_fp8_larger
            out_rebound, _ = mtp_fp8.prefill(prompt_tokens, prompt_hidden, page_table=page_table)
            assert out_rebound is not None
            torch.testing.assert_close(out_rebound, out_fp8, rtol=0, atol=0)
            assert pool_fp8_larger.key_scales is not None and pool_fp8_larger.key_scales[0, :16].count_nonzero().item() > 0
        finally:
            mtp_bf16.close()
            mtp_fp8.close()
