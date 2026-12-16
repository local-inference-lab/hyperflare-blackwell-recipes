# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prefill capacity and speculative catalog configuration."""

from dataclasses import replace

import pytest

from ignition.parameters import SpeculationParameters
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE


def _cfg(**kwargs):
    params = PreparationConfig().parameters
    param_updates = {}
    if "shard_hyperconnections" in kwargs:
        param_updates["shard_hyperconnections"] = kwargs.pop("shard_hyperconnections")
    if "prefill_chunk_size" in kwargs:
        param_updates["prefill_chunk"] = kwargs.pop("prefill_chunk_size")
    if "max_active" in kwargs:
        param_updates["max_concurrency"] = kwargs.pop("max_active")
    mtp = kwargs.pop("mtp", None)
    widths = kwargs.pop("speculative_widths", None)
    fixed = kwargs.pop("speculative_fixed_width", None)
    if mtp is not None or widths is not None or fixed is not None:
        if mtp is False:
            param_updates["speculation"] = None
        else:
            draft_tokens = RECIPE.speculation.draft_tokens if widths is None else max(widths) - 1
            adaptive = fixed is None
            if fixed is not None:
                draft_tokens = fixed - 1
            param_updates["speculation"] = SpeculationParameters(
                draft_tokens=draft_tokens,
                max_draft_tokens=max(7, draft_tokens if isinstance(draft_tokens, int) else 7),
                adaptive=adaptive,
                token_capacity=None,
                method="mtp",
                supported_methods=("mtp", "dflash2"),
            )
    if param_updates:
        params = replace(params, **param_updates)
    return PreparationConfig(parameters=params, **kwargs)


def test_hyperconnection_sharding_requires_multiple_ranks():
    assert not PreparationConfig().shard_hyperconnections
    with pytest.raises(ValueError, match="tensor parallelism"):
        _cfg(shard_hyperconnections=True)
    for devices, hosts in (((0, 1), None), ((0, 1, 2, 3), None), ((0, 0), ("a", "b"))):
        config = _cfg(devices=devices, hosts=hosts, shard_hyperconnections=True)
        assert config.shard_hyperconnections


@pytest.mark.parametrize("size, expected", [
    (64, (64,)),
    (512, (256, 512)),
    (3072, (256, 512, 1024, 1536, 2048, 2560, 3072)),
    (4096, (256, 512, 1024, 2048, 3072, 4096)),
    (8192, (256, 512, 1024, 2048, 4096, 6144, 8192)),
])
def test_prefill_catalog_covers_aligned_limit_and_partial_tails(size, expected):
    config = _cfg(prefill_chunk_size=size)
    assert config.prefill_capacities == expected
    for tokens in range(1, size + 1):
        assert next(capacity for capacity in config.prefill_capacities if capacity >= tokens) <= size


@pytest.mark.parametrize("size", [True, 4096.0, "4096"])
def test_prefill_chunk_requires_integer(size):
    with pytest.raises(TypeError, match="prefill_chunk_size"):
        _cfg(prefill_chunk_size=size)


@pytest.mark.parametrize("size", [0, 16, 65, 4097, 262208])
def test_prefill_chunk_requires_page_alignment_and_context_bound(size):
    with pytest.raises(ValueError, match="prefill chunk size"):
        _cfg(prefill_chunk_size=size)


def test_prefill_chunk_must_fit_explicit_context():
    with pytest.raises(ValueError, match="prefill chunk size"):
        _cfg(context=2048, prefill_chunk_size=4096)
    assert _cfg(context=64, prefill_chunk_size=64).prefill_capacities == (64,)


@pytest.mark.parametrize("draft_tokens", [-1, 8])
def test_speculative_policy_requires_a_prepared_width_catalog(draft_tokens):
    with pytest.raises(ValueError):
        PreparationConfig(
            parameters=replace(
                PreparationConfig().parameters,
                speculation=SpeculationParameters(
                    draft_tokens=draft_tokens,
                    max_draft_tokens=max(7, draft_tokens),
                    token_capacity=128,
                    method="mtp",
                    supported_methods=("mtp", "dflash2"),
                ),
            )
        )


@pytest.mark.parametrize("concurrency", [1, 2, 3, 4, 64])
@pytest.mark.parametrize("maximum", range(1, 9))
def test_capture_covers_every_runtime_reduction(concurrency, maximum):
    from ignition.components.capacity import batch_capacities, sparse_speculative_widths

    widths = sparse_speculative_widths(maximum - 1)
    config = _cfg(max_active=concurrency, mtp=True, speculative_widths=widths)
    assert set(config.speculative_shapes) == {
        (batch, width) for batch in batch_capacities(concurrency) for width in widths
        if width == 1 or batch * width <= max(batch_capacities(concurrency)[-1], maximum)}
    for active in range(1, concurrency + 1):
        for width in widths:
            assert all((batch, width) in config.speculative_shapes for batch in batch_capacities(active)
                       if width == 1 or batch * width <= max(batch_capacities(concurrency)[-1], maximum))


@pytest.mark.parametrize("drafts", range(8))
def test_fixed_serving_default_does_not_remove_capture_variants(drafts):
    from ignition.components.capacity import sparse_speculative_widths
    from ignition.preparation.execution import GraphSignature

    config = _cfg(mtp=True, speculative_fixed_width=drafts + 1)
    expected_widths = tuple(reversed(sparse_speculative_widths(drafts)))
    assert config.speculative_shapes == tuple(
        (b, w) for b in (1, 2, 4) for w in expected_widths
        if w == 1 or b * w <= max(4, drafts + 1)
    )
    for batch, width in config.speculative_shapes:
        GraphSignature("speculative", batch, width)


def test_ranks_on_separate_hosts_may_share_a_local_device_ordinal():
    config = PreparationConfig(devices=(0, 0), hosts=("boot-a", "boot-b"))
    assert config.devices == (0, 0) and config.hosts == ("boot-a", "boot-b")
    for devices, hosts in (((0, 0), None), ((0, 0), ("boot-a", "boot-a")), ((0, 0), ("boot-a",)),
                           ((0, 0), ["boot-a", "boot-b"]), (None, ("boot-a",))):
        with pytest.raises(ValueError):
            PreparationConfig(devices=devices, hosts=hosts)


@pytest.mark.parametrize("chunk, expected_terminal", [
    (64, ()),
    (256, ()),
    (512, (512,)),
    (2048, (512, 1024, 1536, 2048)),
    (3072, (512, 1024, 1536, 2048, 2560, 3072)),
    (4096, (512, 1024, 2048, 3072, 4096)),
    (8192, (512, 1024, 2048, 4096, 6144, 8192)),
])
def test_terminal_prefill_catalog_split(chunk, expected_terminal):
    from hyperflare_recipes.recipes.qwen38.bootstrap import _terminal_prefill_capacities

    caps = _cfg(prefill_chunk_size=chunk).prefill_capacities
    assert _terminal_prefill_capacities(caps, has_terminal_op=False) == ()
    terminal = _terminal_prefill_capacities(caps, has_terminal_op=True)
    assert terminal == expected_terminal
    if terminal:
        inferred_window = max((c for c in caps if c not in terminal), default=0)
        assert inferred_window == 256


def test_packed_prefill_catalog():
    from hyperflare_recipes.parameters import PackedPrefillParameters
    default = PreparationConfig()
    assert default.packed_prefill_shapes == ()
    params = replace(default.parameters, packed_prefill=PackedPrefillParameters(enabled=True))
    assert PreparationConfig(parameters=params).packed_prefill_shapes == ((4, 128, 512),)
    params = replace(params, max_concurrency=64)
    cfg = PreparationConfig(parameters=params)
    assert cfg.packed_prefill_shapes == ((4, 128, 512), (8, 128, 1024), (16, 128, 2048))
    assert cfg.prefill_capacities == default.prefill_capacities
    assert PreparationConfig(parameters=replace(params, max_concurrency=2)).packed_prefill_shapes == ((2, 128, 256),)
    with pytest.raises(ValueError, match="no packed"):
        PreparationConfig(parameters=replace(params, prefill_chunk=128))
    with pytest.raises(ValueError, match="single"):
        PreparationConfig(parameters=params, devices=(0, 1))


@pytest.mark.parametrize("model", ["qwen3.8-flash", "qwen4-35b-a3b"])
def test_packed_prefill_cli_with_speculation_and_images(model):
    from ignition.cli import parse_args, preparation
    from ignition.errors import UsageError
    from ignition.registry import ResolvedModel
    from hyperflare_recipes.recipes import recipes

    resolved = next(ResolvedModel(recipe, checkpoint) for recipe in recipes()
                    for checkpoint in recipe.checkpoints if checkpoint.alias == model)

    def parameters(*flags):
        args = parse_args(["export", model, "--packed-prefill", *flags], recipes=recipes())
        return preparation.resolve_parameters(resolved, args)

    for flags in ((), ("--no-mtp",), ("--language-model-only",), ("--no-mtp", "--language-model-only"),
                  ("--image-concurrency", "1", "--include-no-mtp", "--prompt-logprobs")):
        params = parameters(*flags)
        assert params.packed_prefill.enabled
        assert (params.speculation is None) == ("--no-mtp" in flags)
        assert (params.vision.effective_image_concurrency(params.max_concurrency) > 0) == (
            "--language-model-only" not in flags)
    assert parameters("--speculative-method", "dflash2").speculation.method == "dflash2"
    assert parameters("--mixed-prefill").mixed_prefill.enabled
    for flag, value in (("--max-concurrency", "1"), ("--prefill-chunk-size", "128")):
        with pytest.raises(UsageError, match="no packed prefill shape"):
            parameters(flag, value)


@pytest.mark.parametrize("method", ["mtp", "dflash2", "tether"])
def test_packed_prefill_contract_separates_vision_and_draft_inputs(method, tmp_path):
    import torch

    from ignition.components.state import StateLayout, StateStorage
    from ignition.preparation import runtime_core_pb2 as p
    from hyperflare_recipes.parameters import PackedPrefillParameters
    from hyperflare_recipes.recipes.qwen38 import contract
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

    base = QWEN4_35B_RECIPE.parameters
    params = replace(base, prefill_chunk=512, max_concurrency=4,
                     packed_prefill=PackedPrefillParameters(enabled=True),
                     speculation=replace(base.speculation, method=method))
    config = PreparationConfig(parameters=params, geometry=QWEN4_35B_GEOMETRY,
                               draft_snapshot=None if method == "mtp" else tmp_path)
    inputs = DecoderInputs.allocate("cpu", context=512)
    buffers = inputs.buffers()
    pool = StateStorage.allocate(StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),)), 5, "cpu")
    buffers["state_pool"] = pool.backing
    if method == "mtp":
        buffers["draft_page_tables"] = torch.zeros_like(inputs.page_tables)
    signatures = {name: sig for name, sig, _ in contract.decoder_signatures(
        config, inputs, modes=(True, False), terminal=(512,), scoring=True, lookahead=True)}
    document = contract.prepare(signatures, buffers, pool, image_slots=1, page_tokens=64,
                                draft_lag=1 if method == "mtp" else 0)
    graphs = {g["graph"]: g for g in document["graphs"]}

    def bindings(name):
        return {item["buffer"] for item in graphs[name]["inputs"]}

    name = "packed-terminal-prefill-b4-w128-p512"
    for suffix in ("", "-no-mtp"):
        packed = name + suffix
        sig = signatures[packed]
        assert (sig.kind, sig.batch_capacity, sig.token_capacity, sig.packed_token_capacity) == (
            "terminal_prefill", 4, 128, 512)
        assert graphs[packed]["kind"] == p.TERMINAL_PREFILL
        assert sig.speculation_enabled == (suffix == "")
        assert ("draft_page_tables" in bindings(packed)) == (method == "mtp" and sig.speculation_enabled)
        assert "prefill_positions" in bindings(packed)
        vision = {"vision_token_indices", "vision_feature_slot"}
        assert vision <= bindings("terminal_prefill512" + suffix)
        assert bindings(packed).isdisjoint(vision | {"prompt_target_tokens", "lookahead_token_ids"})
    scored = [name for name, sig in signatures.items() if sig.kind == "scored_prefill"]
    assert scored and all(signatures[n].batch_capacity == 1 and "prompt_target_tokens" in bindings(n)
                          for n in scored)
