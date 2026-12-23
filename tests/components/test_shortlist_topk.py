# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SM-relative Stage 1 planning in shortlist_topk."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import shortlist_topk as stk
from hyperflare_recipes.components.shortlist_topk import (
    _MAX_CHUNK_ELEMS,
    _MAX_STAGE2_CANDS,
    _plan_stage1,
)


def _forbid_device_properties(*_args, **_kwargs):
    raise AssertionError("physical torch.cuda.get_device_properties must not supply SM count")


def test_plan_stage1_scales_wave_target_with_active_sms():
    # SM103 (160) and SM120 (170, 188) preserve the 2800-CTA and rows<=20 schedule.
    for rows, local_vocab, k in (
        (1, 257, 12),
        (4, 2048, 16),
        (1, 248320, 16),
        (5, 248320, 16),
        (7, 131072, 20),
        (20, 248320, 16),
        (28, 248320, 16),
        (56, 248320, 16),
        (160, 124160, 16),
        (320, 248320, 16),
    ):
        baseline = _plan_stage1(rows, local_vocab, k)
        for sms in (160, 170, 188):
            assert _plan_stage1(rows, local_vocab, k, active_sms=sms) == baseline

    # Very low-CTA shapes (< 2 CTAs/SM at tile=4096) keep the 4-warp single-tile path.
    for rows, local_vocab, k, sms in (
        (1, 248320, 16, 48),
        (2, 124160, 16, 48),
        (2, 131072, 20, 48),
        (5, 4100, 16, 48),
        (1, 248320, 16, 40),
    ):
        assert _plan_stage1(rows, local_vocab, k, active_sms=sms) == _plan_stage1(
            rows, local_vocab, k, active_sms=170,
        )

    # Interactive small-batch shapes (>= 2 CTAs/SM at tile=4096) switch to 1-warp tile=512 streaming.
    for rows, local_vocab, k in (
        (5, 248320, 16),
        (7, 248320, 16),
        (16, 248320, 16),
        (20, 248320, 16),
        (5, 124160, 16),
        (7, 131072, 20),
    ):
        assert _plan_stage1(rows, local_vocab, k, active_sms=170)[3] == 4
        for sms in (32, 40, 44, 48):
            tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, k, active_sms=sms)
            assert tile == 512
            assert num_warps == 1
            assert num_chunks >= 1
            assert num_chunks * tile * tpc >= local_vocab
            assert tile * tpc <= _MAX_CHUNK_ELEMS
            assert num_chunks * k <= _MAX_STAGE2_CANDS

    # Mid/large-batch streaming shapes on 32/40/44/48-SM partitions coalesce into one <= 24 CTAs/SM wave.
    for rows, local_vocab, k in (
        (28, 248320, 16),
        (40, 248320, 16),
        (56, 248320, 16),
        (80, 248320, 16),
        (112, 248320, 16),
        (160, 248320, 16),
        (56, 124160, 16),
        (160, 124160, 16),
        (56, 131072, 8),
        (80, 131072, 20),
    ):
        _, base_tpc, base_chunks, _ = _plan_stage1(rows, local_vocab, k, active_sms=170)
        for sms in (32, 40, 44, 48):
            tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, k, active_sms=sms)
            assert tile == 512
            assert num_warps == 1
            assert num_chunks >= 1
            assert num_chunks * tile * tpc >= local_vocab
            assert tile * tpc <= _MAX_CHUNK_ELEMS
            assert num_chunks * k <= _MAX_STAGE2_CANDS
            assert tpc > base_tpc
            assert num_chunks < base_chunks
            assert rows * num_chunks <= sms * 24

    # Shapes that exceed 24 CTAs/SM even at the tpc=128 ceiling keep the 2800-CTA baseline schedule
    # rather than stepping into a partial second resident wave (26.7 CTAs/SM at 48 SMs).
    assert _plan_stage1(320, 248320, 16, active_sms=48) == _plan_stage1(320, 248320, 16, active_sms=170)
    # Exactly 24.0 CTAs/SM (288 * 4 = 1152 = 48 * 24) fits inside one resident wave and coalesces.
    assert _plan_stage1(288, 248320, 16, active_sms=48) == (512, 128, 4, 1)

    # Structural invariants hold across odd and tiny active SM partitions.
    for sms in (1, 16, 33, 159):
        for rows, local_vocab, k in ((1, 248320, 16), (7, 131072, 20), (56, 248320, 16), (256, 124160, 16)):
            tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, k, active_sms=sms)
            assert num_chunks >= 1
            assert num_chunks * tile * tpc >= local_vocab
            assert tile * tpc <= _MAX_CHUNK_ELEMS
            assert num_chunks * k <= _MAX_STAGE2_CANDS
            assert num_warps in (1, 2, 4)

    # Invalid active_sms is rejected before local_vocab <= 2048 and rows <= 20 early returns.
    for bad_sms in (0, -4, True, False, 48.0, "48"):
        for rows, local_vocab in ((4, 256), (1, 248320), (64, 248320)):
            with pytest.raises(ValueError, match="positive integer"):
                _plan_stage1(rows, local_vocab, 16, active_sms=bad_sms)


def test_resolve_stage1_active_sms_uses_active_sm_count_and_session_identity(monkeypatch):
    from hyperflare_recipes.components.shortlist_topk import _resolve_stage1_active_sms

    seen_devices = []

    def fake_active_sm_count(dev):
        seen_devices.append(dev)
        return 40

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_device_properties)
    monkeypatch.setattr(stk, "get_active_sm_count", fake_active_sm_count)

    cuda_dev = torch.device("cuda", 0)
    assert _resolve_stage1_active_sms(cuda_dev) == 40
    assert seen_devices == [cuda_dev]

    cpu_dev = torch.device("cpu")
    assert _resolve_stage1_active_sms(cpu_dev, SimpleNamespace(device_identity=SimpleNamespace(sm_count=44))) == 44
    assert _resolve_stage1_active_sms(cpu_dev, None) is None
    assert _resolve_stage1_active_sms(cpu_dev, SimpleNamespace()) is None
    for bad in (None, 0, -8, True, False, 48.0, "48"):
        sess = SimpleNamespace(device_identity=SimpleNamespace(sm_count=bad))
        assert _resolve_stage1_active_sms(cpu_dev, sess) is None


def test_shortlist_topk_entrypoints_pass_resolved_active_sms_to_stage1(monkeypatch):
    launches = []

    class _FakeWrapped:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launches.append((self.kernel.__name__, grid, args, kwargs))

            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", lambda fn: _FakeWrapped(fn))

    rows, local_vocab, top_k = 56, 248320, 16
    logits = torch.empty((rows, local_vocab), dtype=torch.bfloat16)
    voff = torch.zeros((1,), dtype=torch.int32)

    for sim_sms, expected_plan in ((170, (512, 8, 61, 1)), (48, (512, 32, 16, 1))):
        monkeypatch.setattr(stk, "_resolve_stage1_active_sms", lambda _dev, s=sim_sms: s)
        launches.clear()
        stk.shortlist_topk(
            logits, voff, top_k=top_k, vocabulary_size=local_vocab,
            multiplier=1.0, softcap=None, padded=False,
        )
        name, grid, args, kwargs = launches[0]
        assert name == "_topk_stage1"
        assert grid == (rows, expected_plan[2])
        assert (args[8], args[9], args[10], kwargs["num_warps"]) == expected_plan

        launches.clear()
        stk.shortlist_topk_pack(
            logits, voff, top_k=top_k, vocabulary_size=local_vocab,
            multiplier=1.0, softcap=None, padded=False, shortlist_cols=64,
        )
        name, grid, args, kwargs = launches[0]
        assert name == "_topk_stage1"
        assert grid == (rows, expected_plan[2])
        assert (args[8], args[9], args[10], kwargs["num_warps"]) == expected_plan

        launches.clear()
        stk.shortlist_topk_logprobs(
            logits, voff, top_k=top_k, vocabulary_size=local_vocab, padded=False,
        )
        name, grid, args, kwargs = launches[0]
        assert name == "_topk_lse_stage1"
        assert grid == (rows, expected_plan[2])
        assert (args[10], args[11], args[12], kwargs["num_warps"]) == expected_plan
