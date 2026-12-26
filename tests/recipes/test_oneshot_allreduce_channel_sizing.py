# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""One-shot all-reduce channel sizing separates >=1024-row DMA prefills cleanly."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    one_shot_all_reduce_tokens,
)
from hyperflare_recipes.components.mixed_batch import mixed_token_capacity
from hyperflare_recipes.parameters import PackedPrefillParameters
from hyperflare_recipes.recipes.deepseek4 import bootstrap as ds4_bootstrap
from hyperflare_recipes.recipes.deepseek4 import recipe as ds4_recipe
from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap
from hyperflare_recipes.recipes.gemma4 import recipe as gemma4_recipe
from hyperflare_recipes.recipes.mimo_v2 import bootstrap as mimo_bootstrap
from hyperflare_recipes.recipes.mimo_v2 import recipe as mimo_recipe
from hyperflare_recipes.recipes.nemotron_h import bootstrap as nem_bootstrap
from hyperflare_recipes.recipes.nemotron_h import recipe as nem_recipe
from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen38_bootstrap
from hyperflare_recipes.recipes.qwen38 import geometry as qwen38_geometry
from hyperflare_recipes.recipes.qwen38 import recipe as qwen38_recipe
from ignition.components.capacity import prefill_capacities
from ignition.parameters import MixedPrefillParameters, PromptLogprobsParameters
from ignition.preparation.selection import BenchmarkSelection


def test_one_shot_all_reduce_tokens_excludes_dma_prefills_and_keeps_small_callers():
    caps_4k = prefill_capacities(4096)
    assert one_shot_all_reduce_tokens(decode_tokens=64, prefill_capacities=caps_4k) == 512
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=64, prefill_capacities=caps_4k, prompt_logprobs=True
        )
        == 512
    )
    # With a later DMA cutover, scoring adds a 2048-row one-shot caller.
    sparse = dict(decode_tokens=64, prefill_capacities=(256, 4096), dma_threshold=4096)
    assert one_shot_all_reduce_tokens(**sparse) == 256
    assert one_shot_all_reduce_tokens(**sparse, prompt_logprobs=True) == 2048
    # Non-power-of-two chunk below 1024 still rides the one-shot channel.
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=32, prefill_capacities=prefill_capacities(768)
        )
        == 768
    )
    # Large decode or draft caller overrides small prefill capacities.
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=1536, prefill_capacities=caps_4k, draft_tokens=256
        )
        == 1536
    )
    assert (
        one_shot_all_reduce_tokens(
            decode_tokens=64, prefill_capacities=caps_4k, draft_tokens=1280
        )
        == 1280
    )


def test_one_shot_all_reduce_tokens_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="decode_tokens"):
        one_shot_all_reduce_tokens(decode_tokens=0, prefill_capacities=(64,))
    with pytest.raises(ValueError, match="dma_threshold"):
        one_shot_all_reduce_tokens(
            decode_tokens=16, prefill_capacities=(64,), dma_threshold=0
        )
    with pytest.raises(ValueError, match="nonnegative"):
        one_shot_all_reduce_tokens(
            decode_tokens=16, prefill_capacities=(64,), draft_tokens=-1
        )
    with pytest.raises(ValueError, match="prefill_capacities"):
        one_shot_all_reduce_tokens(decode_tokens=16, prefill_capacities=())


@pytest.mark.parametrize("prefill_chunk", [512, 768, 1024, 4096, 16384])
@pytest.mark.parametrize("prompt_logprobs", [False, True])
def test_deepseek4_local_channels_size_oneshot_from_actual_callers(
    monkeypatch, prefill_chunk, prompt_logprobs
):
    params = replace(
        ds4_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        prompt_logprobs=PromptLogprobsParameters(enabled=prompt_logprobs),
    )
    config = ds4_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    reductions, dma_calls, gathers = [], [], []
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        ds4_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: gathers.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocabulary = ds4_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
    )
    assert collective is not None
    assert vocabulary is not None
    assert len(gathers) == 1
    expected_oneshot = min(prefill_chunk, 768) if prefill_chunk < 1024 else 512
    assert config.all_reduce_tokens == expected_oneshot
    assert reductions == [{"max_tokens": expected_oneshot, "hidden_size": 4096, "ipc": ipc}]
    if prefill_chunk >= 1024:
        assert prefill is not None
        assert dma_calls == [{"max_tokens": prefill_chunk, "hidden_size": 4096, "ipc": ipc}]
    else:
        assert prefill is collective
        assert dma_calls == []


@pytest.mark.parametrize("prefill_chunk", [512, 768, 1024, 4096, 16384])
@pytest.mark.parametrize("dflash", [False, True])
def test_mimo_v2_local_channels_separate_oneshot_and_preserve_context_gather(
    monkeypatch, prefill_chunk, dflash
):
    params = replace(
        mimo_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        speculation=mimo_recipe.RECIPE.speculation if dflash else None,
    )
    config = mimo_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    hidden = 4096
    draft_block_size = 8 if dflash else 0
    reductions, dma_calls, gathers = [], [], []
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: gathers.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocab, context, vision = mimo_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        hidden=hidden,
        draft_block_size=draft_block_size,
    )
    assert collective is not None and vocab is not None and vision is not None
    expected_oneshot = min(prefill_chunk, 768) if prefill_chunk < 1024 else 512
    assert reductions == [{"max_tokens": expected_oneshot, "hidden_size": hidden, "ipc": ipc}]
    if prefill_chunk >= 1024:
        assert prefill is not None
        assert dma_calls[0] == {"max_tokens": prefill_chunk, "hidden_size": hidden, "ipc": ipc}
    else:
        assert prefill is collective
        assert len(dma_calls) == 1  # vision DMA only
    if dflash:
        assert context is not None
        # MiMo full-prefill context-gather capacity must stay at full prefill_chunk_size!
        assert gathers[1] == {"max_rows": prefill_chunk, "columns": hidden, "ipc": ipc}
    else:
        assert context is None
        assert len(gathers) == 1


@pytest.mark.parametrize("dflash", [False, True])
def test_mimo_v2_remote_roce_separates_oneshot_and_keeps_full_context_gather(
    monkeypatch, dflash
):
    params = replace(
        mimo_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=16384,
        speculation=mimo_recipe.RECIPE.speculation if dflash else None,
    )
    config = mimo_bootstrap.PreparationConfig(
        devices=(0, 0, 0, 0), hosts=("a", "b", "c", "d"), parameters=params
    )
    hidden = 4096
    roce_calls = []
    runtime = object()
    monkeypatch.setattr(
        mimo_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: roce_calls.append(kwargs) or runtime,
    )
    channels = mimo_bootstrap._collective_runtimes(
        config,
        None,
        None,
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=object(),
        hidden=hidden,
        draft_block_size=8 if dflash else 0,
    )
    assert channels == (runtime, runtime, runtime, runtime if dflash else None, runtime)
    (call,) = roce_calls
    assert call["max_tokens"] == 512
    assert call["pipe_tokens"] >= 16384
    # At chunk=16384, context gather (32 MiB) strictly exceeds vocab gather (~9.3 MiB).
    assert call["gather_bytes"] == 16384 * (hidden // 4) * 2


@pytest.mark.parametrize(("prefill_chunk", "contexts", "expected"), [
    (512, None, 512), (4096, None, 512), (16384, None, 512),
    (4096, (0, 4864), 768),  # The prefix needs a 768-row remainder graph.
    (4096, (0, 4096), 128),  # All prefills use DMA; the draft block sets the bound.
])
@pytest.mark.parametrize("spans_hosts", [False, True])
def test_nemotron_h_channels_size_oneshot_from_actual_callers(
    monkeypatch, prefill_chunk, contexts, expected, spans_hosts
):
    spec = nem_recipe.RECIPE.parameters.speculation
    params = replace(
        nem_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        speculation=replace(spec, mtp_only=False) if spec is not None else None,
    )
    config = nem_bootstrap.PreparationConfig(
        devices=(0, 0) if spans_hosts else (0, 1),
        hosts=("a", "b") if spans_hosts else None,
        parameters=params,
        benchmark_selection=(BenchmarkSelection(batches=(1,), contexts=contexts, prefill_chunk=prefill_chunk)
                             if contexts is not None else None),
    )
    reductions, dma_calls, roce_calls = [], [], []
    monkeypatch.setattr(
        nem_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kwargs: reductions.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kwargs: dma_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kwargs: object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_result_broadcast_runtime",
        lambda group, device, **kwargs: object(),
    )
    monkeypatch.setattr(
        nem_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kwargs: roce_calls.append(kwargs) or object(),
    )
    ipc = object()
    collective, prefill, vocab, result = nem_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=spans_hosts),
        core_storage=SimpleNamespace(peer_storage=ipc),
        hidden=4096,
        vocabulary=131072,
        draft_block_size=4,
        drafting=True,
        prefill_sizes=config.prefill_capacities,
    )
    assert collective is not None and vocab is not None and result is not None
    if spans_hosts:
        assert roce_calls[0]["max_tokens"] == expected
        assert roce_calls[0]["pipe_tokens"] == prefill_chunk
        assert roce_calls[0]["gather_bytes"] == 128 * (131072 // 2) * 2
    else:
        assert reductions == [{"max_tokens": expected, "hidden_size": 4096, "ipc": ipc}]
        if prefill_chunk >= 1024:
            assert prefill is not None
            assert dma_calls == [{"max_tokens": prefill_chunk, "hidden_size": 4096, "ipc": ipc}]
        else:
            assert prefill is collective
            assert dma_calls == []


@pytest.mark.parametrize(("scoring", "expected"), [(False, 256), (True, 512)])
def test_nemotron_h_scored_prefill_channel_with_sparse_catalog(monkeypatch, scoring, expected):
    config = nem_bootstrap.PreparationConfig(
        devices=(0, 0), hosts=("a", "b"),
        parameters=replace(nem_recipe.RECIPE.parameters, prefill_chunk=4096, speculation=None,
                           prompt_logprobs=PromptLogprobsParameters(enabled=scoring)),
    )
    monkeypatch.setattr(nem_bootstrap, "create_roce_runtime", lambda group, device, **kwargs: kwargs)
    reduction, *_ = nem_bootstrap._collective_runtimes(
        config, object(), None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=object(),
        hidden=4096, vocabulary=131072, draft_block_size=0, drafting=False, prefill_sizes=(256, 4096),
    )
    assert reduction["max_tokens"] == expected
    assert reduction["pipe_tokens"] == 4096


@pytest.mark.parametrize(
    ("prefill_chunk", "packed_prefill", "prompt_logprobs", "expected_oneshot", "expect_dma"),
    [
        (512, False, False, 512, False),
        (768, False, False, 768, False),
        (4096, False, False, 512, True),
        (8192, False, False, 512, True),
        (4096, True, False, 512, True),
        (4096, False, True, 512, True),
    ],
)
def test_gemma4_single_host_channels_size_oneshot_from_actual_callers(
    monkeypatch, prefill_chunk, packed_prefill, prompt_logprobs, expected_oneshot, expect_dma
):
    params = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=prefill_chunk,
        speculation=None,
        packed_prefill=PackedPrefillParameters(enabled=packed_prefill),
        prompt_logprobs=PromptLogprobsParameters(enabled=prompt_logprobs),
    )
    config = gemma4_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    reductions, dma_calls, gathers = [], [], []
    ar_rt, dma_rt, ag_rt = object(), object(), object()
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: reductions.append(kw) or ar_rt,
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kw: dma_calls.append(kw) or dma_rt,
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: gathers.append(kw) or ag_rt,
    )
    ipc = object()
    collective, prefill, vocab = gemma4_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        hidden=5376,
        local_vocab=65536,
        world_size=4,
        sample_rows=32,
    )
    assert collective is ar_rt
    assert vocab is ag_rt
    assert reductions == [{"max_tokens": expected_oneshot, "hidden_size": 5376, "ipc": ipc}]
    if expect_dma:
        assert prefill is dma_rt
        assert dma_calls == [{"max_tokens": prefill_chunk, "hidden_size": 5376, "ipc": ipc}]
    else:
        assert prefill is ar_rt
        assert dma_calls == []
    assert gathers == [{"max_rows": 32, "columns": 262144, "ipc": ipc}]


def test_gemma4_mixed_and_speculative_callers_preserve_oneshot_and_dma_bounds(monkeypatch):
    # Width-1 mixed graphs >= DMA_PREFILL_TOKENS use DMA; width-1 < 1024 stay on one-shot.
    params_w1 = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=4096,
        speculation=None,
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg_w1 = gemma4_bootstrap.PreparationConfig(devices=(0, 1), parameters=params_w1)
    w1_under = max(
        (mixed_token_capacity(b, w, p) for _, b, w, p in cfg_w1.mixed_shapes if mixed_token_capacity(b, w, p) < DMA_PREFILL_TOKENS),
        default=0,
    )
    w1_dma = max(
        cfg_w1.prefill_chunk_size,
        max((mixed_token_capacity(b, w, p) for _, b, w, p in cfg_w1.mixed_shapes if w == 1), default=0),
    )
    assert cfg_w1.all_reduce_tokens == max(512, w1_under)

    reductions, dma_calls = [], []
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: reductions.append(kw) or object(),
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kw: dma_calls.append(kw) or object(),
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: object(),
    )
    gemma4_bootstrap._collective_runtimes(
        cfg_w1,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
        hidden=5376,
        local_vocab=131072,
        world_size=2,
        sample_rows=cfg_w1.mixed_max_samples,
    )
    assert reductions[-1]["max_tokens"] == max(512, w1_under)
    assert dma_calls[-1]["max_tokens"] == w1_dma

    # Width>1 PreparedMixedRound always routes through collective, so one-shot must cover it.
    spec = gemma4_recipe.RECIPE.parameters.speculation
    params_spec_mixed = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=4096,
        speculation=replace(spec, mtp_only=False),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg_spec_mixed = gemma4_bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=params_spec_mixed,
        draft_checkpoint=Path("/tmp/fake-assistant"),
    )
    max_w_gt1 = max(mixed_token_capacity(b, w, p) for _, b, w, p in cfg_spec_mixed.mixed_shapes if w > 1)
    assert cfg_spec_mixed.all_reduce_tokens >= max_w_gt1

    # Speculative decode_tokens (> prefill_chunk) without mixed sets the one-shot bound.
    params_large_spec = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=64,
        prefill_chunk=256,
        speculation=replace(spec, mtp_only=False, token_capacity=512),
    )
    cfg_large_spec = gemma4_bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=params_large_spec,
        draft_checkpoint=Path("/tmp/fake-assistant"),
    )
    assert cfg_large_spec.decode_tokens == 384
    assert cfg_large_spec.all_reduce_tokens == 384


def test_gemma4_roce_channels_preserve_existing_sizing(monkeypatch):
    params = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=4096,
        speculation=None,
    )
    config = gemma4_bootstrap.PreparationConfig(
        devices=(0, 0), hosts=("a", "b"), parameters=params
    )
    roce_calls = []
    roce_rt = object()
    monkeypatch.setattr(
        gemma4_bootstrap,
        "create_roce_runtime",
        lambda group, device, **kw: roce_calls.append(kw) or roce_rt,
    )
    channels = gemma4_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=True),
        core_storage=object(),
        hidden=5376,
        local_vocab=131072,
        world_size=2,
        sample_rows=16,
    )
    assert channels == (roce_rt, roce_rt, roce_rt)
    assert roce_calls[0]["max_tokens"] == config.decode_tokens
    assert roce_calls[0]["pipe_tokens"] == 4096
    assert roce_calls[0]["gather_bytes"] == 16 * 131072 * 2


@pytest.mark.parametrize("geometry", [qwen38_geometry.QWEN38_GEOMETRY, qwen38_geometry.QWEN4_35B_GEOMETRY])
@pytest.mark.parametrize("prefill_chunk", [512, 4096, 8192])
@pytest.mark.parametrize("shard_hc", [False, True])
def test_qwen38_non_mixed_single_host_sizes_oneshot_from_actual_callers(
    monkeypatch, geometry, prefill_chunk, shard_hc
):
    params = replace(
        qwen38_recipe.RECIPE.parameters,
        max_concurrency=4,
        prefill_chunk=prefill_chunk,
        speculation=None,
        shard_hyperconnections=shard_hc,
    )
    config = qwen38_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params)
    reductions, dma_calls, gather_calls = [], [], []
    ar_rt, dma_rt = object(), object()
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: reductions.append(kw) or ar_rt,
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda group, device, **kw: dma_calls.append(kw) or dma_rt,
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: gather_calls.append(kw) or object(),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_result_broadcast_runtime",
        lambda group, device, **kw: object(),
    )
    ipc = object()
    runtimes = qwen38_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=ipc),
        geometry=geometry,
    )
    expected_width = geometry.residual_width if shard_hc else geometry.hidden_size
    assert runtimes.collective is ar_rt
    assert reductions == [{"max_tokens": 512, "hidden_size": expected_width, "ipc": ipc}]
    if prefill_chunk >= DMA_PREFILL_TOKENS:
        assert runtimes.prefill is dma_rt
        assert dma_calls == [
            {
                "max_tokens": prefill_chunk,
                "hidden_size": expected_width,
                "ipc": ipc,
                "async_transfer_enabled": False,
            }
        ]
    else:
        assert runtimes.prefill is None
        assert dma_calls == []
    # Vocabulary gather remains untouched.
    assert any(call["columns"] == geometry.vocab_size for call in gather_calls)


def test_qwen38_dflash2_draft_rows_mixed_and_tiered_offload_bounds(monkeypatch):
    reductions, dma_calls, gather_calls = [], [], []
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: reductions.append(kw) or object(),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda group, device, **kw: (
            None if kw["async_transfer_enabled"] else (dma_calls.append(kw) or object())
        ),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: gather_calls.append(kw) or object(),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_result_broadcast_runtime",
        lambda group, device, **kw: object(),
    )
    base = qwen38_recipe.RECIPE.parameters
    spec = base.speculation
    fake_draft_config = SimpleNamespace(
        block_size=16,
        attention=SimpleNamespace(window=2048),
        text={"dflash_config": {"selector_top_k": 16}},
    )

    # 1. DFlash2 draft_rows = 64 * 16 = 1024 overrides the 512 prefill bound while staying < 4096.
    cfg_dflash = qwen38_bootstrap.PreparationConfig(
        devices=(0, 1),
        draft_snapshot=Path("/tmp/fake-dflash2"),
        parameters=replace(
            base,
            max_concurrency=64,
            prefill_chunk=4096,
            speculation=replace(spec, method="dflash2", mtp_only=False),
        ),
    )
    qwen38_bootstrap._collective_runtimes(
        cfg_dflash,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
        draft_config=fake_draft_config,
    )
    assert reductions[-1]["max_tokens"] == 1024
    assert dma_calls[-1]["max_tokens"] == 4096
    assert any(
        call["columns"] == qwen38_geometry.QWEN38_GEOMETRY.hidden_size and call["max_rows"] == 2048
        for call in gather_calls
    )

    # 2. Mixed prefill keeps one-shot sized for PreparedMixedRound tokens (>= prefill_chunk).
    cfg_mixed = qwen38_bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=replace(
            base,
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=replace(spec, method="mtp", mtp_only=False),
            mixed_prefill=MixedPrefillParameters(enabled=True),
        ),
    )
    expected_mixed = max(p + (b - 1) * w for _, b, w, p in cfg_mixed.mixed_shapes)
    qwen38_bootstrap._collective_runtimes(
        cfg_mixed,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
    )
    assert reductions[-1]["max_tokens"] == expected_mixed
    assert expected_mixed >= 4096

    # 3. Tiered MoE offload disables DMA prefill so one-shot falls back to full prefill_chunk.
    cfg_offload = qwen38_bootstrap.PreparationConfig(
        devices=(0, 1),
        parameters=replace(
            base,
            max_concurrency=4,
            prefill_chunk=4096,
            speculation=None,
            tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True),
        ),
    )
    rt_offload = qwen38_bootstrap._collective_runtimes(
        cfg_offload,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
    )
    assert rt_offload.prefill is None
    assert reductions[-1]["max_tokens"] == 4096


def test_gemma4_every_graph_reduction_fits_selected_runtime_capacity(monkeypatch):
    from hyperflare_recipes.components.prompt_logprobs import prefill_modes
    from ignition.components.capacity import batch_capacities

    hidden = 5376
    spec = gemma4_recipe.RECIPE.parameters.speculation

    def allocate_bounded(config):
        runtimes = {}
        monkeypatch.setattr(
            gemma4_bootstrap,
            "create_all_reduce_runtime",
            lambda group, device, **kw: runtimes.setdefault(
                "oneshot",
                SimpleNamespace(kind="oneshot", max_tokens=kw["max_tokens"], max_bytes=kw["max_tokens"] * kw["hidden_size"] * 2),
            ),
        )
        monkeypatch.setattr(
            gemma4_bootstrap,
            "create_dma_all_reduce_runtime",
            lambda group, device, **kw: runtimes.setdefault(
                "dma",
                SimpleNamespace(kind="dma", max_tokens=kw["max_tokens"], max_bytes=kw["max_tokens"] * kw["hidden_size"] * 2),
            ),
        )
        monkeypatch.setattr(
            gemma4_bootstrap,
            "create_all_gather_runtime",
            lambda group, device, **kw: SimpleNamespace(kind="gather", **kw),
        )
        return gemma4_bootstrap._collective_runtimes(
            config,
            object(),
            None,
            coordinator=SimpleNamespace(spans_hosts=False),
            core_storage=SimpleNamespace(peer_storage=object()),
            hidden=hidden,
            local_vocab=65536,
            world_size=4,
            sample_rows=max(config.decode_tokens, config.packed_prefill_max_batch, config.mixed_max_samples),
        )

    # Custom packed shape < 1024 (768) must raise one-shot above 512, while 2048 rides DMA.
    params_packed = replace(
        gemma4_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=4096,
        speculation=None,
        packed_prefill=PackedPrefillParameters(enabled=True),
        prompt_logprobs=PromptLogprobsParameters(enabled=True),
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "_packed_prefill_shapes",
        lambda **kw: ((6, 128, 768), (16, 128, 2048)),
    )
    cfg_packed = gemma4_bootstrap.PreparationConfig(devices=(0, 1, 2, 3), parameters=params_packed)
    collective, prefill_collective, _ = allocate_bounded(cfg_packed)
    assert collective.max_tokens == 768
    assert prefill_collective.max_tokens == 4096

    seen_scored_dma = False
    for kind, mode, sizes in prefill_modes(
        prefill_capacities(4096), reversed(batch_capacities(16)), scoring=object()
    ):
        for cap in sizes:
            rt = gemma4_bootstrap._graph_all_reduce_runtime(
                kind=mode, tokens=cap, collective=collective, prefill_collective=prefill_collective
            )
            if kind == "scored_prefill" and cap >= DMA_PREFILL_TOKENS:
                seen_scored_dma = True
                assert rt is prefill_collective
            assert rt is (prefill_collective if mode == "prefill" and cap >= DMA_PREFILL_TOKENS else collective)
            assert cap * hidden * 2 <= rt.max_bytes
    assert seen_scored_dma
    for _, _, packed in cfg_packed.packed_prefill_shapes:
        rt = gemma4_bootstrap._graph_all_reduce_runtime(
            kind="packed_prefill", tokens=packed, collective=collective, prefill_collective=prefill_collective
        )
        assert rt is (prefill_collective if packed >= DMA_PREFILL_TOKENS else collective)
        assert packed * hidden * 2 <= rt.max_bytes

    # Mixed width==1 routes >=1024 to DMA and <1024 to one-shot; width>1 stays on one-shot.
    for cfg in (
        gemma4_bootstrap.PreparationConfig(
            devices=(0, 1),
            parameters=replace(
                gemma4_recipe.RECIPE.parameters,
                max_concurrency=16,
                prefill_chunk=4096,
                speculation=None,
                mixed_prefill=MixedPrefillParameters(enabled=True),
            ),
        ),
        gemma4_bootstrap.PreparationConfig(
            devices=(0, 1),
            draft_checkpoint=Path("/tmp/fake-assistant"),
            parameters=replace(
                gemma4_recipe.RECIPE.parameters,
                max_concurrency=16,
                prefill_chunk=4096,
                speculation=replace(spec, mtp_only=False),
                mixed_prefill=MixedPrefillParameters(enabled=True),
            ),
        ),
    ):
        collective, prefill_collective, _ = allocate_bounded(cfg)
        for _, batch_rows, width, prefill_tokens in cfg.mixed_shapes:
            mixed_tokens = mixed_token_capacity(batch_rows, width, prefill_tokens)
            rt = gemma4_bootstrap._graph_all_reduce_runtime(
                kind="mixed",
                tokens=mixed_tokens,
                width=width,
                collective=collective,
                prefill_collective=prefill_collective,
            )
            if width == 1 and mixed_tokens >= DMA_PREFILL_TOKENS:
                assert rt is prefill_collective
            else:
                assert rt is collective
            assert mixed_tokens * hidden * 2 <= rt.max_bytes
        for batch_rows, width in cfg.speculative_shapes:
            rt = gemma4_bootstrap._graph_all_reduce_runtime(
                kind="speculative",
                tokens=batch_rows * width,
                width=width,
                collective=collective,
                prefill_collective=prefill_collective,
            )
            assert rt is collective
            assert batch_rows * width * hidden * 2 <= rt.max_bytes


@pytest.mark.parametrize("shard_hc", [False, True])
@pytest.mark.parametrize("offload", [False, True])
def test_qwen38_every_graph_reduction_and_tail_payload_fits_selected_runtime(monkeypatch, shard_hc, offload):
    from hyperflare_recipes.components.prompt_logprobs import prefill_modes

    geometry = qwen38_geometry.QWEN38_GEOMETRY
    world_size = 4
    base = qwen38_recipe.RECIPE.parameters
    spec = base.speculation
    fake_draft_config = SimpleNamespace(
        block_size=16,
        attention=SimpleNamespace(window=2048),
        text={"dflash_config": {"selector_top_k": 16}},
    )
    config = qwen38_bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        draft_snapshot=Path("/tmp/fake-dflash2"),
        parameters=replace(
            base,
            max_concurrency=64,
            prefill_chunk=4096,
            shard_hyperconnections=shard_hc,
            prompt_logprobs=PromptLogprobsParameters(enabled=True),
            speculation=replace(spec, method="dflash2", mtp_only=False),
            tiered_moe_offload=replace(base.tiered_moe_offload, enabled=offload),
        ),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_reduce_runtime",
        lambda group, device, **kw: SimpleNamespace(
            kind="oneshot",
            max_tokens=kw["max_tokens"],
            hidden_size=kw["hidden_size"],
            max_bytes=kw["max_tokens"] * kw["hidden_size"] * 2,
        ),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda group, device, **kw: (
            None
            if kw["async_transfer_enabled"]
            else SimpleNamespace(
                kind="dma",
                max_tokens=kw["max_tokens"],
                hidden_size=kw["hidden_size"],
                max_bytes=kw["max_tokens"] * kw["hidden_size"] * 2,
            )
        ),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: SimpleNamespace(kind="gather", **kw),
    )
    monkeypatch.setattr(
        qwen38_bootstrap,
        "create_result_broadcast_runtime",
        lambda group, device, **kw: SimpleNamespace(kind="result", **kw),
    )
    runtimes = qwen38_bootstrap._collective_runtimes(
        config,
        object(),
        None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()),
        geometry=geometry,
        draft_config=fake_draft_config,
    )
    reduction_width = geometry.residual_width if shard_hc else geometry.hidden_size
    base_collectives = {"runtime": runtimes.collective, "vocabulary_runtime": runtimes.vocabulary}

    # Drive production prefill_modes() so scored_prefill, prefill, and decode use their real mode strings.
    seen_scored_large = False
    for kind, mode, capacities in prefill_modes(
        config.prefill_capacities, reversed(config.batch_capacities), scoring=object()
    ):
        for cap in capacities:
            bound = qwen38_bootstrap._decoder_collectives(
                base_collectives,
                mode=mode,
                capacity=cap,
                collective=runtimes.collective,
                prefill_collective=runtimes.prefill,
            )
            rt = bound["runtime"]
            if kind == "scored_prefill" and cap >= DMA_PREFILL_TOKENS:
                seen_scored_large = True
            if not offload and mode == "prefill" and cap >= DMA_PREFILL_TOKENS:
                assert rt is runtimes.prefill
                barrier = bound["barrier_runtime"]
                assert barrier is runtimes.collective
                align = 64 * world_size
                tail_cols = (geometry.hidden_size + geometry.residual_width + geometry.hc_count + align - 1) // align * align
                assert tail_cols * 2 <= barrier.max_bytes
            else:
                assert rt is runtimes.collective
            assert cap * reduction_width * 2 <= rt.max_bytes
    assert seen_scored_large

    # Speculative target verification and DFlash2 draft rows use collective directly.
    for _, _, packed in config.speculative_round_shapes:
        assert packed * reduction_width * 2 <= runtimes.collective.max_bytes
    draft_rows = config.request_capacity * fake_draft_config.block_size
    assert draft_rows * reduction_width * 2 <= runtimes.collective.max_bytes


def test_qwen38_tail_rows_sets_minimum_oneshot_floor_when_prefills_use_dma(monkeypatch):
    geometry = qwen38_geometry.QWEN38_GEOMETRY
    config = qwen38_bootstrap.PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            qwen38_recipe.RECIPE.parameters,
            max_concurrency=1,
            prefill_chunk=4096,
            speculation=None,
            shard_hyperconnections=False,
        ),
    )
    world_size = 4
    reduction_width = geometry.hidden_size
    align = 64 * world_size
    tail_cols = (geometry.hidden_size + geometry.residual_width + geometry.hc_count + align - 1) // align * align
    expected_tail_rows = (tail_cols + reduction_width - 1) // reduction_width
    assert expected_tail_rows > config.request_capacity

    monkeypatch.setattr(
        qwen38_bootstrap.PreparationConfig,
        "prefill_capacities",
        property(lambda self: (4096,)),
    )
    tokens = qwen38_bootstrap._sized_one_shot_tokens(
        config,
        geometry=geometry,
        world_size=world_size,
        reduction_width=reduction_width,
        draft_rows=0,
        uses_prefill_dma=True,
    )
    assert tokens == expected_tail_rows
    assert tokens * reduction_width >= tail_cols


def test_gemma4_uses_prefill_dma_predicate_matches_runtime_dispatch():
    assert gemma4_bootstrap._uses_prefill_dma("prefill", 1024) is True
    assert gemma4_bootstrap._uses_prefill_dma("prefill", 512) is False
    assert gemma4_bootstrap._uses_prefill_dma("packed_prefill", 1024) is True
    assert gemma4_bootstrap._uses_prefill_dma("packed_prefill", 512) is False
    assert gemma4_bootstrap._uses_prefill_dma("mixed", 1024, width=1) is True
    assert gemma4_bootstrap._uses_prefill_dma("mixed", 512, width=1) is False
    assert gemma4_bootstrap._uses_prefill_dma("mixed", 2048, width=2) is False
    assert gemma4_bootstrap._uses_prefill_dma("decode", 2048) is False


def test_tp4_cuda_helper_derives_sizing_from_production_recipe_bootstraps():
    from tests.components.test_oneshot_channel_sizing_tp4_cuda import _recipe_tp4_oneshot_tokens

    gemma_tokens, gemma_tail = _recipe_tp4_oneshot_tokens("gemma4_31b_h5376", 5376, 4096)
    assert gemma_tokens == 512
    assert gemma_tail is None

    qwen_tokens, qwen_tail = _recipe_tp4_oneshot_tokens("qwen38_h2560", 2560, 4096)
    assert qwen_tokens == 512
    assert qwen_tail == 13056
