# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM draft embedding and feedback normalization at small decode capacities."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def _assert_within_one_ulp(actual, expected, ctx):
    lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    assert ((actual >= lower) & (actual <= upper)).all(), ctx
    assert (actual != expected).float().mean() < 0.001, ctx


def _check_inputs(device, *, compiled=False):
    from hyperflare_recipes.recipes.glm53.mtp import _draft_inputs

    rng = torch.Generator().manual_seed(53)
    for rows in range(1, 9):
        embedded, hidden = torch.randn(2, rows, 4096, generator=rng).to(device, torch.bfloat16)
        for dtype in (torch.bfloat16, torch.float32):
            enorm = torch.randn(4096, generator=rng).to(device, dtype)
            hnorm = torch.randn(4096, generator=rng).to(device, dtype)

            def _run_fused(emb, hid, pos, ew, hw):
                return _draft_inputs(emb, hid, pos, {"enorm": ew, "hnorm": hw}, 1e-5, fused=True)

            runner = torch.compile(_run_fused, fullgraph=True) if compiled else _run_fused
            for start in (0, 1):
                positions = torch.arange(start, start + rows, device=device)
                if rows > 1:
                    positions[-1] = -1
                expected = _draft_inputs(
                    embedded, hidden, positions, {"enorm": enorm, "hnorm": hnorm}, 1e-5, fused=False
                )
                actual = runner(embedded, hidden, positions, enorm, hnorm)
                _assert_within_one_ulp(actual, expected, (rows, dtype, start, compiled))
                if start == 0:
                    assert not actual[0, :4096].any()
                    assert actual[0, 4096:].any()


def test_prepared_mtp_fused_input_norm_gate_and_wiring(monkeypatch):
    import transformers.models.glm5_next.modeling_glm5_next as glm5_next_mod
    import hyperflare_recipes.recipes.glm53.mtp as mtp_mod

    class _FakeTensor:
        def __init__(self, shape, device):
            self.shape = shape
            self.device = device

        def __getitem__(self, item):
            return self

    class _DummySubmodule:
        def __init__(self, *args, **kwargs):
            pass

        def eval(self):
            return self

    monkeypatch.setattr(glm5_next_mod, "Glm5NextTextAttention", _DummySubmodule)
    monkeypatch.setattr(glm5_next_mod, "Glm5NextTextMoE", _DummySubmodule)
    monkeypatch.setattr(
        mtp_mod,
        "PreparedEmbedding",
        lambda *a, **kw: (lambda **k: torch.zeros((k["token_ids"].shape[0], 4096), dtype=torch.bfloat16)),
    )
    monkeypatch.setattr(mtp_mod, "prepare_projection", lambda *a, **kw: (lambda x: torch.zeros((x.shape[0], 4096), dtype=torch.bfloat16)))
    monkeypatch.setattr(
        mtp_mod,
        "PreparedGlmMLA",
        lambda *a, **kw: SimpleNamespace(
            projections={"qkv_a_proj": lambda x: torch.zeros((x.shape[0], 2176), dtype=torch.bfloat16)},
            module=SimpleNamespace(kv_a_layernorm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16))),
            writer=lambda *args, **kwargs: None,
            indexer=SimpleNamespace(
                module=SimpleNamespace(k_norm=lambda x: torch.zeros((x.shape[0], 128), dtype=torch.bfloat16)),
                gate_projection=lambda x: torch.zeros((x.shape[0], 128), dtype=torch.bfloat16),
                cache=None,
                state=SimpleNamespace(tail=None),
                ape=None,
                pool_plan=None,
            ),
        ),
    )

    def _make_mtp(mode, rows, device, cap):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: cap)
        weights = SimpleNamespace(
            tree=SimpleNamespace(
                config=SimpleNamespace(text_config=SimpleNamespace(indexer_types=[], rms_norm_eps=1e-5)),
                model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=None))),
            ),
            mtp=SimpleNamespace(
                tensors={"eh_proj": None, "input_layernorm": torch.ones(4096, dtype=torch.bfloat16)},
                attention={},
            ),
            shard=SimpleNamespace(world_size=1),
        )
        metadata = SimpleNamespace(
            token_ids=torch.zeros(rows, dtype=torch.int64),
            hidden=_FakeTensor((rows, 4096), device),
            num_tokens=torch.tensor(rows, dtype=torch.int32),
            indexed=SimpleNamespace(
                positions=torch.arange(rows, dtype=torch.int64),
                block_table=torch.zeros((1, 1), dtype=torch.int32),
                token_slots=torch.zeros(rows, dtype=torch.int32),
                state_slots=torch.zeros(1, dtype=torch.int32),
                query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
            ),
        )
        scratch = SimpleNamespace(
            embedded=_FakeTensor((rows, 4096), device),
            joined=_FakeTensor((rows, 8192), device),
            residual=_FakeTensor((rows, 4096), device),
            normalized=_FakeTensor((rows, 4096), device),
            attention_output=_FakeTensor((rows, 4096), device),
            mlp_output=_FakeTensor((rows, 4096), device),
            hidden=_FakeTensor((rows, 4096), device),
            attention=None,
        )
        return mtp_mod.PreparedMTP(
            weights, None, metadata, mode=mode, session=None, name="mtp",
            workspace=None, runtime=None, vocabulary_runtime=None, coordinator=None,
            scratch=scratch, cache_only=True,
        ), metadata

    for mode in ("decode", "prefill"):
        for rows in (1, 8, 9):
            for device in (torch.device("cpu"), torch.device("cuda", 0)):
                for cap in ((12, 0), (12, 1), (10, 3)):
                    mtp, _ = _make_mtp(mode, rows, device, cap)
                    expected = mode == "decode" and rows <= 8 and device.type == "cuda" and cap == (12, 0)
                    assert mtp.fused_input_norm is expected, (mode, rows, device, cap)

    seen_fused = []
    monkeypatch.setattr(
        mtp_mod,
        "_draft_inputs",
        lambda emb, hid, pos, w, eps, *, fused: (
            seen_fused.append(fused) or torch.zeros((emb.shape[0], 8192), dtype=torch.bfloat16)
        ),
    )
    monkeypatch.setattr(mtp_mod, "rms_norm", lambda x, w, out, eps, **kw: out.zero_())
    monkeypatch.setattr(mtp_mod.glm_pool, "update_pools", lambda *args, **kwargs: None)

    for cap, expected_fused in (((12, 0), True), ((12, 1), False)):
        seen_fused.clear()
        mtp, meta = _make_mtp("decode", 2, torch.device("cuda", 0), cap)
        assert mtp.fused_input_norm is expected_fused
        mtp(meta)
        assert seen_fused == [expected_fused]

    # absorb_sharded must stay unfused even when fused_input_norm is True.
    seen_fused.clear()
    mtp_fused, meta = _make_mtp("decode", 2, torch.device("cuda", 0), (12, 0))
    assert mtp_fused.fused_input_norm is True
    mtp_fused.shard_qkv_a_proj = lambda x: torch.zeros((x.shape[0], 2176), dtype=torch.bfloat16)
    mtp_fused.shard_gate_proj = lambda x: torch.zeros((x.shape[0], 128), dtype=torch.bfloat16)
    mtp_fused.cache_gather = lambda x: x
    mtp_fused.absorb_sharded(
        meta.indexed,
        torch.zeros(2, dtype=torch.int64),
        torch.arange(2, dtype=torch.int64),
        torch.zeros((2, 4096), dtype=torch.bfloat16),
        torch.tensor(2, dtype=torch.int32),
    )
    assert seen_fused == [False]


def test_draft_input_norm_interpreter():
    result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120 device")
@pytest.mark.parametrize("compiled", [False, True])
def test_draft_input_norm_cuda(compiled):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    _check_inputs("cuda", compiled=compiled)


if __name__ == "__main__":
    _check_inputs("cpu")
