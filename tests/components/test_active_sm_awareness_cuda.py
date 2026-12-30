# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests verifying Mistral 5 and DeepSeek-V4.1 SM sizing honors active SM caps."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch


def _require_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("FLARE_RUN_CUDA_TESTS=1 and CUDA required")


def test_mistral5_and_deepseek41_dcp_honor_live_active_sm_limit(monkeypatch):
    _require_cuda()
    from b12x.preparation import get_active_sm_count, limit_active_sm_count
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder

    device = torch.device("cuda", 0)
    physical_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    capped_sms = min(40, max(16, physical_sms - 8))

    uncapped_reserve = m5_decoder._decoder_moe_reserve_sms(
        stream_overlap=True, mode="decode", device=device, collective_sms=0
    )
    assert uncapped_reserve == max(4, physical_sms // 4)

    with limit_active_sm_count(capped_sms, device=device):
        assert int(get_active_sm_count(device)) == capped_sms
        expected_reserve = max(4, capped_sms // 4)
        assert (
            m5_decoder._decoder_moe_reserve_sms(
                stream_overlap=True, mode="decode", device=device, collective_sms=0
            )
            == expected_reserve
        )
        if physical_sms >= 20:
            assert expected_reserve < uncapped_reserve

        # Under active SM cap < DCP_A2A_REQUIRED_SMS (64), _kv_gather_runtime must reject DCP A2A.
        ag_called = []
        monkeypatch.setattr(
            ds_bootstrap,
            "create_all_gather_runtime",
            lambda *a, **kw: ag_called.append((a, kw)) or "unexpected",
        )
        cfg = SimpleNamespace(
            devices=(0, 1, 2, 3),
            row_shard_attention=True,
            prefill_chunk_size=8192,
            policy=None,
        )
        coord = SimpleNamespace(spans_hosts=False)
        storage = SimpleNamespace(peer_storage="ipc")
        assert (
            ds_bootstrap._kv_gather_runtime(
                cfg, "grp", device, coordinator=coord, core_storage=storage
            )
            is None
        )
        assert ag_called == []


def test_deepseek41_compressor_dual_tc_under_live_active_sm_limit():
    _require_cuda()
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("Dual TC BF16 compressor projection targets SM120/SM121")

    from b12x.gemm import bf16_gemv
    from b12x.gemm.bf16_gemv import dual_tc_split_k
    from b12x.preparation import PreparationSession, limit_active_sm_count
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedCompressor
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from tests.recipes.test_deepseek41_pool import config as ds41_config

    if not getattr(bf16_gemv, "DUAL_TC_SUPPORTS_FP32_OUT_A", False):
        pytest.skip("b12x.gemm.bf16_gemv lacks DUAL_TC_SUPPORTS_FP32_OUT_A")

    physical_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    capped_sms = min(40, max(16, physical_sms - 8))
    tokens = 4
    torch.manual_seed(941)
    cfg = ds41_config()
    pool = ContinuationPool.allocate(cfg, 4, 1, device)
    metadata = Metadata.allocate(tokens, 1, 1, device, samples=tokens)
    metadata.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32, device=device))
    metadata.starts.fill_(128)
    metadata.lengths.fill_(tokens)
    metadata.state_rows.fill_(1)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32, device=device))
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device) * 0.125
    weights = {
        "values": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "gates": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "norm": torch.randn((512,), dtype=torch.float32, device=device),
    }

    with limit_active_sm_count(capped_sms, device=device):
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            comp = PreparedCompressor(
                2, weights, source, metadata, pool, slots,
                session=session, name="comp.dual.capped", deferred=True,
            ).functional(session=session)
        assert comp._dual_proj is not None
        assert comp._dual_proj[6] == dual_tc_split_k(512, 512, 5120, tokens, sm_count=capped_sms)
        values, gates = comp.project_shard(source)
        torch.cuda.synchronize(device)
        ref_values = (source.double() @ weights["values"].double().T).float()
        ref_gates = (source.double() @ weights["gates"].double().T).float()
        torch.testing.assert_close(values, ref_values, rtol=1e-3, atol=2e-3)
        torch.testing.assert_close(gates, ref_gates, rtol=1e-3, atol=2e-3)
