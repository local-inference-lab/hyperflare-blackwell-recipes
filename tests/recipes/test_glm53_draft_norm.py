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
                    expected = mode == "decode" and rows <= 8 and device.type == "cuda" and cap in ((12, 0), (12, 1))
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

    for cap, expected_fused in (((12, 0), True), ((12, 1), True), ((10, 3), False)):
        seen_fused.clear()
        mtp, meta = _make_mtp("decode", 2, torch.device("cuda", 0), cap)
        assert mtp.fused_input_norm is expected_fused
        mtp(meta)
        assert seen_fused == [expected_fused]

    # absorb_sharded must stay unfused even when fused_input_norm is True.
    for cap in ((12, 0), (12, 1)):
        seen_fused.clear()
        mtp_fused, meta = _make_mtp("decode", 2, torch.device("cuda", 0), cap)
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


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned SM120 or SM121 CUDA device",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_draft_input_norm_cuda(compiled):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    _check_inputs("cuda", compiled=compiled)


class _DraftInputNormStage:
    def __init__(self, embedded, hidden, positions, weights, eps):
        self.embedded = embedded
        self.hidden = hidden
        self.positions = positions
        self.weights = weights
        self.eps = eps

    def __call__(self):
        from hyperflare_recipes.recipes.glm53.mtp import _draft_inputs

        return _draft_inputs(
            self.embedded, self.hidden, self.positions, self.weights, self.eps, fused=True
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned SM120 or SM121 CUDA device",
)
@pytest.mark.parametrize("rows", [1, 4, 8])
@pytest.mark.parametrize("gain_dtype", [torch.bfloat16, torch.float32])
def test_draft_input_norm_aot_cudagraph_cuda(rows, gain_dtype):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")

    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.recipes.glm53.mtp import _draft_inputs

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator().manual_seed(53 + rows)
    embedded = torch.randn((rows, 4096), generator=rng).to(device, torch.bfloat16)
    hidden = torch.randn((rows, 4096), generator=rng).to(device, torch.bfloat16)
    positions = torch.arange(0, rows, dtype=torch.int64, device=device)
    if rows > 1:
        positions[-1] = -1
    weights = {
        "enorm": torch.randn(4096, generator=rng).to(device, gain_dtype),
        "hnorm": torch.randn(4096, generator=rng).to(device, gain_dtype),
    }

    stage = _DraftInputNormStage(embedded, hidden, positions, weights, 1e-5)
    compiled = aot_forward(stage, options={"compile_threads": 1, "max_autotune": False})
    assert compiled.guard_check(stage)

    output = torch.empty((rows, 8192), dtype=torch.bfloat16, device=device)

    def _run():
        output.copy_(compiled(stage))

    _run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    torch.cuda.synchronize()

    # Replay 1: position 0 present (embedded row 0 must mask to exact zero).
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    expected_masked = _draft_inputs(embedded, hidden, positions, weights, 1e-5, fused=False)
    _assert_within_one_ulp(output, expected_masked, (rows, gain_dtype, "aot_cudagraph_masked"))
    assert not output[0, :4096].any()
    assert output[0, 4096:].any()

    # Mutate inputs in place and replay 2: no position 0 (all rows active).
    embedded.copy_(torch.randn((rows, 4096), generator=rng).to(device, torch.bfloat16))
    hidden.copy_(torch.randn((rows, 4096), generator=rng).to(device, torch.bfloat16))
    positions.copy_(torch.arange(1, 1 + rows, dtype=torch.int64, device=device))
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    expected_unmasked = _draft_inputs(embedded, hidden, positions, weights, 1e-5, fused=False)
    _assert_within_one_ulp(output, expected_unmasked, (rows, gain_dtype, "aot_cudagraph_unmasked"))


if __name__ == "__main__":
    _check_inputs("cpu")
