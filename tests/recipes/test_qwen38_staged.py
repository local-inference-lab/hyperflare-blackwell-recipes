# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen-3.8 staged compilation helpers and tiered MoE handle contracts."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.gated_delta import GDNState
from hyperflare_recipes.components.tiered_moe.ops import _PRED_PARAMS, register_pred_params
from hyperflare_recipes.components.tiered_moe_offload import TIERED_MOE_NAMESPACE_KEYS
from hyperflare_recipes.recipes.qwen38.decoder_state import PreparedResume
from hyperflare_recipes.recipes.qwen38.staged import (
    _ensure_rebased_gdn_state,
    _moe_structural_tag,
)
from hyperflare_recipes.recipes.qwen38.vision_state import PreparedVisionGeneration


def test_ensure_rebased_gdn_state_rebases_state_recovered_and_chunked():
    backing = torch.arange(3 * 2 * 4 * 8, dtype=torch.float32).view(3, 2, 4, 8)
    conv_backing = torch.arange(3 * 2 * 6, dtype=torch.bfloat16).view(3, 2, 6)
    rec_slice = backing[2]
    conv_slice = conv_backing[2]
    assert rec_slice.storage_offset() > 0
    assert conv_slice.storage_offset() > 0

    recovered = SimpleNamespace(
        persistent=("a_log", "dt_bias", rec_slice, None, None, None),
        convolution_operands=("weight", conv_slice, None, None, None, None),
    )
    chunked = SimpleNamespace(state=rec_slice)
    attention = SimpleNamespace(
        state=GDNState(conv_slice, rec_slice),
        recovered=recovered,
        chunked=chunked,
    )

    _ensure_rebased_gdn_state(attention)

    assert attention.state.recurrent.storage_offset() == 0
    assert attention.state.convolution.storage_offset() == 0
    assert recovered.persistent[2].storage_offset() == 0
    assert recovered.convolution_operands[1].storage_offset() == 0
    assert chunked.state.storage_offset() == 0
    # Zero-copy storage aliasing: mutating backing updates every rebased view.
    backing[2, 0, 0, 0] = -123.5
    assert attention.state.recurrent[0, 0, 0].item() == -123.5
    assert recovered.persistent[2][0, 0, 0].item() == -123.5
    assert chunked.state[0, 0, 0].item() == -123.5


def test_pred_params_registry_nonnegative_handles():
    params = (0.01, 0.25, 0.5, 1.0, 0.0, 1.1, -0.1, 1)
    handle = register_pred_params(*params)
    assert isinstance(handle, int) and handle >= 0
    assert _PRED_PARAMS[handle] == params


def test_non_moe_forwards_exclude_tiered_moe_namespace_keys():
    assert PreparedResume.compilation_namespace_exclude == TIERED_MOE_NAMESPACE_KEYS
    assert PreparedVisionGeneration.compilation_namespace_exclude == TIERED_MOE_NAMESPACE_KEYS
    assert TIERED_MOE_NAMESPACE_KEYS == ("tiered_moe_offload", "tiered_moe_weights")


def test_moe_structural_tag_distinguishes_guarded_workspace_and_layout_attributes():
    def _moe(exp):
        return SimpleNamespace(
            experts=exp, concurrent_shared=None, _packed_router_gate=True, shared_expert_schedule="serial",
        )

    def _resident(handle: int = 1, **overrides):
        attrs = dict(
            _is_tiered_routed_experts=False, reduces_into_shared=False, binding=None,
            plan=SimpleNamespace(handle=handle), workspace_nbytes=1152800, scale_layouts=(),
            output_layout=((16, 2560), (2560, 1), torch.bfloat16), precision={"a4_prefill": False},
        )
        return _moe(SimpleNamespace(**(attrs | overrides)))

    def _tiered(*, direct_pool: bool, workspace_nbytes=None, staged=None, handle: int = 1):
        return _moe(SimpleNamespace(
            _is_tiered_routed_experts=True, reduces_into_shared=False, is_tiled_prefill=False,
            _use_direct_pool_decode=direct_pool, _use_direct_pool_prefill=False, _csf_resident=False,
            _is_layer_zero=False, _direct_pool_prefill_share_a1=False, _direct_pool_prefill_k_max=0,
            _has_tl_dma=False, _w_router_nvme=None, _bias_dma=None, _bias_nvme=None,
            runtime=SimpleNamespace(config=SimpleNamespace(predictor_mode="none")), _pred_weights_list=(),
            plan=SimpleNamespace(handle=handle), workspace_nbytes=workspace_nbytes, staged=staged,
        ))

    scales = (((512, 16), (16, 1), torch.uint8),)
    res_base = _moe_structural_tag(_resident(handle=1), None)
    assert res_base == _moe_structural_tag(_resident(handle=2), None)
    for override in (
        {"workspace_nbytes": 2305600},
        {"scale_layouts": scales},
        {"output_layout": ((16, 10, 2560), (25600, 2560, 1), torch.bfloat16)},
        {"precision": {"a4_prefill": True}},
    ):
        assert _moe_structural_tag(_resident(**override), None) != res_base

    # Direct-pool tiered MoE (staged=None) vs staged tiered MoE (_use_direct_pool_decode=False).
    dp_base = _moe_structural_tag(_tiered(direct_pool=True, workspace_nbytes=4096, handle=1), object())
    assert dp_base == _moe_structural_tag(_tiered(direct_pool=True, workspace_nbytes=4096, handle=2), object())
    assert _moe_structural_tag(_tiered(direct_pool=True, workspace_nbytes=8192), object()) != dp_base

    st = lambda ws, sc=(), h=1: _tiered(
        direct_pool=False, staged=SimpleNamespace(workspace_nbytes=ws, scale_layouts=sc, plan=SimpleNamespace(handle=h))
    )
    st_base = _moe_structural_tag(st(8192, (), 1), object())
    assert st_base == _moe_structural_tag(st(8192, (), 2), object())
    assert _moe_structural_tag(st(16384), object()) != st_base
    assert _moe_structural_tag(st(8192, scales), object()) != st_base


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_launch_combine_norm_out_buffers_exact_parity():
    from hyperflare_recipes.components.hyperconnection_combine import launch_combine_norm

    dev = torch.device("cuda:0")
    tokens = 128
    state = torch.randn((tokens, 10240), dtype=torch.bfloat16, device=dev)
    block = torch.randn((tokens, 2560), dtype=torch.bfloat16, device=dev)
    inj = torch.randn((tokens, 4), dtype=torch.bfloat16, device=dev)
    gain = torch.ones((10240,), dtype=torch.float32, device=dev)
    grid = (tokens * 4, 1, 1)
    opts = {
        "EPS": 1e-6,
        "H": 2560,
        "S": 4,
        "EVICT_RES": False,
        "FUSE_MLP": False,
        "enable_fp_fusion": False,
    }

    ref_c, ref_n = launch_combine_norm(state, block, inj, gain, grid=grid, options=opts)
    out_c = torch.empty_like(state)
    out_n = torch.empty_like(state)
    got_c, got_n = launch_combine_norm(
        state, block, inj, gain, grid=grid, options=opts, out_combined=out_c, out_normalized=out_n,
    )
    assert got_c is out_c
    assert got_n is out_n
    assert torch.equal(got_c, ref_c)
    assert torch.equal(got_n, ref_n)
