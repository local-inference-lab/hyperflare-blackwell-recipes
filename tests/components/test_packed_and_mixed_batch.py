# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, parameter, and catalog tests for shared packed-prefill and MIXED helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import MixedPrefillParameters, ParameterContext, ParameterScope, VisionParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components import packed_prefill as pp
from hyperflare_recipes.components.mixed_batch import (
    _validate_mixed_vision,
    mixed_contract_inputs,
    mixed_forward_inputs,
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
    non_mixed_forward_inputs,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, RotaryBatchInputs
from hyperflare_recipes.parameters import PackedPrefillParameters
from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap
from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
from hyperflare_recipes.recipes.gemma4 import recipe as gemma4_recipe
from hyperflare_recipes.recipes.inkling2 import bootstrap as inkling2_bootstrap
from hyperflare_recipes.recipes.inkling2 import recipe as inkling2_recipe
from hyperflare_recipes.recipes.qwen38_dense import bootstrap as qwen38_dense_bootstrap
from hyperflare_recipes.recipes.qwen38_dense import contract as qwen38_dense_contract
from hyperflare_recipes.recipes.qwen38_dense import recipe as qwen38_dense_recipe


def _fake_pool(row_bytes: int = 256, *, with_consumed: bool = True):
    consumed = SimpleNamespace(offset=0, nbytes=8)

    class _Layout:
        def __init__(self):
            self.row_bytes = row_bytes
            self.regions = (SimpleNamespace(name="consumed_tokens", offset=0, nbytes=8, dtype=torch.int64, shape=(1,)),)

        def region(self, name: str):
            if name == "consumed_tokens" and with_consumed:
                return consumed
            raise KeyError(name)

    page = torch.zeros((4, 128 * 512), dtype=torch.uint8)
    return SimpleNamespace(layout=_Layout(), pages={"layer0.key": page, "layer0.value": page})


def _fake_buffers(pool):
    return {
        "state_pool": torch.zeros((8, pool.layout.row_bytes), dtype=torch.uint8),
        "request_pending_token": torch.zeros((8,), dtype=torch.int64),
        "page_tables": torch.zeros((8, 4), dtype=torch.int32),
        "cache.layer0.key": pool.pages["layer0.key"],
        "cache.layer0.value": pool.pages["layer0.value"],
    }


def test_packed_prefill_parameter_and_catalog_helpers(monkeypatch):
    default = PackedPrefillParameters()
    assert default.enabled is False
    spec = PackedPrefillParameters.__dataclass_fields__["enabled"].metadata["ignition_param_spec"]
    assert spec.flag == "--packed-prefill"
    assert spec.boolean_optional is True
    assert spec.manifest_key == "packed_prefill"
    assert spec.dict_key == "packed_prefill"
    assert spec.scope == ParameterScope.COMBINE
    assert spec.default_label == "off"
    assert spec.status_label(False) is None
    assert spec.status_label(True) == "packed prefill"

    with pytest.raises(TypeError):
        PackedPrefillParameters(enabled=1)

    assert pp.packed_prefill_shapes(enabled=False, max_active=16, request_capacity=16, prefill_chunk_size=4096) == ()
    assert pp.packed_prefill_shapes(enabled=True, max_active=1, request_capacity=1, prefill_chunk_size=4096) == ()
    assert pp.packed_prefill_shapes(enabled=True, max_active=2, request_capacity=2, prefill_chunk_size=512) == (
        (2, 128, 256),
    )
    assert pp.packed_prefill_shapes(enabled=True, max_active=8, request_capacity=8, prefill_chunk_size=1024) == (
        (4, 128, 512),
        (8, 128, 1024),
    )
    shapes16 = pp.packed_prefill_shapes(enabled=True, max_active=16, request_capacity=16, prefill_chunk_size=4096)
    assert shapes16 == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert pp.packed_prefill_max_tokens(shapes16) == 2048
    assert pp.packed_prefill_max_batch(shapes16) == 16
    assert pp.packed_prefill_graph_name(8, 128, 1024, suffix="-no-mtp") == "packed-terminal-prefill-b8-w128-p1024-no-mtp"

    monkeypatch.setattr(pp, "has_terminal_prefill_op", lambda: False)
    pp.require_packed_prefill_support(False)
    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        pp.require_packed_prefill_support(True)


def test_mixed_batch_helpers_and_batch_inputs_allocation():
    assert mixed_token_capacity(4, 1, 256) == 259
    assert mixed_token_capacity(4, 6, 512) == 530
    assert mixed_sample_rows(4, 1) == 5
    assert mixed_sample_rows(4, 6) == 25
    assert mixed_graph_name(4, 1, 256) == "mixed4x1p256"
    assert mixed_graph_name(4, 6, 512, suffix="-no-mtp") == "mixed4x6p512-no-mtp"

    plain = BatchInputs.allocate(64, 4, torch.device("cpu"), capacity=4, mixed=False)
    assert plain.prefill_row is None
    assert "prefill_row" not in plain.buffers()

    mixed_in = BatchInputs.allocate(64, 4, torch.device("cpu"), capacity=4, mixed=True)
    assert mixed_in.prefill_row is not None
    assert mixed_in.prefill_row.tolist() == [-1]
    assert "prefill_row" in mixed_forward_inputs(mixed_in)
    assert "prefill_row" not in non_mixed_forward_inputs(mixed_in)

    rotary_in = RotaryBatchInputs.allocate(64, 4, torch.device("cpu"), capacity=4, mixed=True)
    assert rotary_in.prefill_row is not None
    assert "prefill_positions" in mixed_forward_inputs(rotary_in)
    assert "prefill_positions" not in non_mixed_forward_inputs(rotary_in, exclude=("prefill_positions",))

    from ignition.preparation import contract as c

    inputs = {"decode": c.text_inputs("decode"), "mixed": c.text_inputs("mixed")}
    mixed_contract_inputs(inputs, world_size=1)
    assert "token_ids" not in inputs["decode"]
    assert inputs["mixed"]["token_ids"]["source"] == p.PROMPT_TOKEN
    assert inputs["mixed"]["token_ids"]["indexing"] == p.PACKED_TOKEN
    assert inputs["mixed"]["prefill_row"]["source"] == p.PREFILL_ROW
    assert inputs["mixed"]["prefill_row"]["indexing"] == p.SCALAR


def test_batch_inputs_persistent_backing_is_wired_through(monkeypatch):
    """The persistent flag backs every upload with persistent storage; the default does not.

    Recipes whose graph inputs survive the preparation transient pool into
    capture and serving pass persistent=True; the recorder proves every buffer
    allocates through the persistent path and the Rotary subclass forwards the
    flag to its base allocation.
    """
    import ignition.preparation.persistent as persistent

    allocated = []

    def recording_zeros(shape, dtype=torch.int32, device=None, **kwargs):
        allocated.append(((shape,) if type(shape) is int else tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype, device=device or "cpu")

    monkeypatch.setattr(persistent, "persistent_zeros", recording_zeros)
    BatchInputs.allocate(64, 4, "cpu", capacity=4)
    assert not allocated
    BatchInputs.allocate(64, 4, "cpu", capacity=4, persistent=True)
    expected = [((4, 8), torch.int64), ((4,), torch.int32), ((4,), torch.int64), ((1,), torch.int32),
                ((4,), torch.int32), ((64,), torch.int64), ((4, 4), torch.int32), ((4,), torch.int32)]
    assert Counter(allocated) == Counter(expected)
    allocated.clear()
    RotaryBatchInputs.allocate(64, 4, "cpu", capacity=4, persistent=True)
    assert Counter(allocated) == Counter(expected + [((64, 3), torch.int64)])
    monkeypatch.undo()
    assert persistent.persistent_zeros is not recording_zeros


def test_gemma4_packed_prefill_and_mixed_config_and_contract(tmp_path):
    base = gemma4_recipe.RECIPE.parameters
    cfg_default = gemma4_bootstrap.PreparationConfig()
    assert cfg_default.packed_prefill is False
    assert cfg_default.packed_prefill_shapes == ()
    assert cfg_default.mixed_prefill is False
    assert cfg_default.mixed_shapes == ()

    # Ordinary (non-speculative) Gemma 4 with both packed prefill and MIXED enabled.
    params_plain = replace(
        base,
        max_concurrency=8,
        prefill_chunk=2048,
        speculation=None,
        packed_prefill=PackedPrefillParameters(enabled=True),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg_plain = gemma4_bootstrap.PreparationConfig(parameters=params_plain)
    assert cfg_plain.packed_prefill_shapes == ((4, 128, 512), (8, 128, 1024))
    assert cfg_plain.packed_prefill_max_tokens == 1024
    assert cfg_plain.packed_prefill_max_batch == 8
    assert cfg_plain.mixed_prefill is True
    assert cfg_plain.mixed_shapes
    assert all(enabled is False and width == 1 for enabled, _, width, _ in cfg_plain.mixed_shapes)
    assert cfg_plain.mixed_max_tokens > 0
    assert cfg_plain.mixed_max_samples == max(b + 1 for _, b, _, _ in cfg_plain.mixed_shapes)

    # Speculative Assistant MTP Gemma 4 with MIXED enabled includes both width==1 and width>1 shapes;
    # disabling mtp_only adds non-speculative width==1 mixed shapes as well.
    params_mtp = replace(
        base,
        max_concurrency=4,
        prefill_chunk=2048,
        speculation=replace(base.speculation, mtp_only=False),
        packed_prefill=PackedPrefillParameters(enabled=True),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    cfg_mtp = gemma4_bootstrap.PreparationConfig(parameters=params_mtp, draft_checkpoint=tmp_path)
    assert any(enabled and width > 1 for enabled, _, width, _ in cfg_mtp.mixed_shapes)
    assert any(enabled and width == 1 for enabled, _, width, _ in cfg_mtp.mixed_shapes)
    assert any(not enabled and width == 1 for enabled, _, width, _ in cfg_mtp.mixed_shapes)

    # Contract preparation validates mixed + packed terminal_prefill signatures cleanly.
    pool = _fake_pool()
    buffers = _fake_buffers(pool)
    inputs = BatchInputs.allocate(2048, 4, torch.device("cpu"), capacity=8, mixed=True)
    signatures = {
        "prefill256": GraphSignature("prefill", 1, 256, non_mixed_forward_inputs(inputs), speculation_enabled=True),
        "packed-terminal-prefill-b4-w128-p512": GraphSignature(
            "terminal_prefill", 4, 128, non_mixed_forward_inputs(inputs), speculation_enabled=True, packed_token_capacity=512
        ),
        "decode4": GraphSignature("decode", 4, 1, non_mixed_forward_inputs(inputs), speculation_enabled=False),
        "mixed4x6p256": GraphSignature(
            "mixed", 4, 6, mixed_forward_inputs(inputs), speculation_enabled=True, prefill_capacity=256
        ),
    }
    contract = gemma4_contract.prepare(signatures, buffers, pool, vocabulary=256000, world_size=1, mtp=True)
    by_name = {g["graph"]: g for g in contract["graphs"]}
    mixed_graph = by_name["mixed4x6p256"]
    assert mixed_graph["kind"] == p.MIXED
    assert mixed_graph["draft_cursor"] is not None
    mixed_sources = {entry["buffer"]: (entry["source"], entry["indexing"]) for entry in mixed_graph["inputs"]}
    assert mixed_sources["token_ids"] == (p.PROMPT_TOKEN, p.PACKED_TOKEN)
    assert mixed_sources["prefill_row"] == (p.PREFILL_ROW, p.SCALAR)
    decode_sources = {entry["buffer"] for entry in by_name["decode4"]["inputs"]}
    assert "token_ids" not in decode_sources
    packed_graph = by_name["packed-terminal-prefill-b4-w128-p512"]
    assert packed_graph["kind"] == p.TERMINAL_PREFILL


def test_qwen38_dense_packed_prefill_and_mixed_config_and_contract(tmp_path):
    base = qwen38_dense_recipe.RECIPE.parameters
    ctx = ParameterContext(
        recipe=qwen38_dense_recipe.RECIPE,
        checkpoint=qwen38_dense_recipe.RECIPE.checkpoints[0],
        world_size=1,
    )

    # DFlash2 + --mixed-prefill must be rejected by both parameter validation and PreparationConfig.
    bad_params = replace(base, mixed_prefill=MixedPrefillParameters(enabled=True))
    with pytest.raises(UsageError, match="--mixed-prefill on qwen38_dense requires --no-speculation"):
        bad_params.validate(ctx)
    with pytest.raises(ValueError, match="--mixed-prefill on qwen38_dense requires --no-speculation"):
        qwen38_dense_bootstrap.PreparationConfig(parameters=bad_params, draft_snapshot=tmp_path)

    # DFlash2 + --packed-prefill is allowed.
    dflash_packed = replace(
        base,
        max_concurrency=16,
        prefill_chunk=4096,
        packed_prefill=PackedPrefillParameters(enabled=True),
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )
    cfg_dflash = qwen38_dense_bootstrap.PreparationConfig(parameters=dflash_packed, draft_snapshot=tmp_path)
    assert cfg_dflash.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert cfg_dflash.mixed_shapes == ()

    # Non-speculative qwen38_dense allows both --packed-prefill and --mixed-prefill (width 1).
    plain_both = replace(
        base,
        max_concurrency=8,
        prefill_chunk=2048,
        speculation=None,
        packed_prefill=PackedPrefillParameters(enabled=True),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    plain_both.validate(ctx)
    cfg_plain = qwen38_dense_bootstrap.PreparationConfig(parameters=plain_both)
    assert cfg_plain.packed_prefill_shapes == ((4, 128, 512), (8, 128, 1024))
    assert cfg_plain.mixed_shapes
    assert all(enabled is False and width == 1 for enabled, _, width, _ in cfg_plain.mixed_shapes)

    # Vision contract requires PROMPT_POSITION on packed terminal_prefill and mixed graphs.
    pool = _fake_pool(with_consumed=False)
    buffers = _fake_buffers(pool)
    rotary_inputs = RotaryBatchInputs.allocate(2048, 4, torch.device("cpu"), capacity=8, mixed=True)
    vision_sigs = {
        "packed-terminal-prefill-b4-w128-p512": GraphSignature(
            "terminal_prefill",
            4,
            128,
            non_mixed_forward_inputs(rotary_inputs),
            speculation_enabled=False,
            packed_token_capacity=512,
        ),
        "mixed4x1p256": GraphSignature(
            "mixed",
            4,
            1,
            mixed_forward_inputs(rotary_inputs, extra=("vision_token_indices", "vision_feature_slot")),
            speculation_enabled=False,
            prefill_capacity=256,
        ),
    }
    contract = qwen38_dense_contract.prepare(vision_sigs, buffers, pool, vocabulary=248320, image_slots=2)
    by_name = {g["graph"]: g for g in contract["graphs"]}
    mixed_sources = {entry["buffer"]: entry["source"] for entry in by_name["mixed4x1p256"]["inputs"]}
    assert mixed_sources["prefill_positions"] == p.PROMPT_POSITION
    assert mixed_sources["vision_token_indices"] == p.IMAGE_FEATURE_INDEX
    assert mixed_sources["vision_feature_slot"] == p.IMAGE_FEATURE_SLOT
    assert mixed_sources["prefill_row"] == p.PREFILL_ROW

    # Omitting prefill_positions from a vision mixed graph must fail closed.
    bad_vision_sigs = {
        "mixed4x1p256": GraphSignature(
            "mixed",
            4,
            1,
            tuple(f for f in mixed_forward_inputs(rotary_inputs) if f != "prefill_positions"),
            speculation_enabled=False,
            prefill_capacity=256,
        )
    }
    with pytest.raises(ValueError, match="three-axis prefill graphs must bind prompt positions"):
        qwen38_dense_contract.prepare(bad_vision_sigs, buffers, pool, vocabulary=248320, image_slots=2)


def test_inkling2_packed_prefill_config():
    cfg_default = inkling2_bootstrap.PreparationConfig()
    assert cfg_default.packed_prefill is False
    assert cfg_default.packed_prefill_shapes == ()
    assert cfg_default.packed_prefill_max_batch == 1

    tp4_params = replace(
        inkling2_recipe.RECIPE.parameters,
        max_concurrency=16,
        prefill_chunk=4096,
        packed_prefill=PackedPrefillParameters(enabled=True),
    )
    cfg_tp4 = inkling2_bootstrap.PreparationConfig(parameters=tp4_params, devices=(0, 1, 2, 3))
    assert cfg_tp4.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert cfg_tp4.packed_prefill_max_tokens == 2048
    assert cfg_tp4.packed_prefill_max_batch == 16

    mini_params = replace(
        inkling2_recipe.MINI_RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=1024,
        packed_prefill=PackedPrefillParameters(enabled=True),
    )
    cfg_mini = inkling2_bootstrap.PreparationConfig(parameters=mini_params, devices=(0,))
    assert cfg_mini.packed_prefill_shapes == ((4, 128, 512), (8, 128, 1024))


def test_validate_mixed_vision_accepts_image_and_video_tokens_and_rejects_invalid():
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from hyperflare_recipes.recipes.qwen38_dense.vision_state import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID

    requests = DeviceRequestState.allocate("cpu", vocab_size=248320, capacity=4)
    batch = RotaryBatchInputs.allocate(4, 1, "cpu", capacity=4)
    prefill = PrefillVisionInputs.allocate(4, "cpu")
    state = VisionState(
        batch,
        prefill,
        requests,
        image_token=IMAGE_TOKEN_ID,
        video_token=VIDEO_TOKEN_ID,
        features=8,
        hidden=16,
        image_slots=4,
    )
    requests.generation[1], requests.status[1] = 9, 1
    state.feature_slot.fill_(2)
    state.generation[1], state.count[1] = 9, 2
    batch.row_slot_ids[0], batch.row_generations[0] = 1, 9

    tokens = torch.tensor([11, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 12], dtype=torch.int64)
    indices = torch.tensor([-1, 1, 0, -1], dtype=torch.int32)
    lengths = torch.tensor([4], dtype=torch.int32)
    assert _validate_mixed_vision(state, batch, indices, tokens, lengths).item()

    # Non-visual token ID paired with a visual index must be rejected.
    bad_tokens = torch.tensor([11, 11, VIDEO_TOKEN_ID, 12], dtype=torch.int64)
    assert not _validate_mixed_vision(state, batch, indices, bad_tokens, lengths).item()

    # Out-of-range vision index and mismatched generation must be rejected.
    bad_indices = torch.tensor([-1, 2, 0, -1], dtype=torch.int32)
    assert not _validate_mixed_vision(state, batch, bad_indices, tokens, lengths).item()
    state.generation[1] = 8
    assert not _validate_mixed_vision(state, batch, indices, tokens, lengths).item()
    state.generation[1] = 9

    # Fallback attribute check without vision_tokens tuple also accepts both image and video tokens.
    stub_state = SimpleNamespace(
        requests=requests,
        count=state.count,
        arena=state.arena,
        generation=state.generation,
        feature_slot=state.feature_slot,
        image_token=IMAGE_TOKEN_ID,
        video_token=VIDEO_TOKEN_ID,
    )
    assert _validate_mixed_vision(stub_state, batch, indices, tokens, lengths).item()
    assert not _validate_mixed_vision(stub_state, batch, indices, bad_tokens, lengths).item()
