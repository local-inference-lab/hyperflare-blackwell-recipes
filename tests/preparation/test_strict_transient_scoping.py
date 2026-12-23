# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify recipe modules scope CoreStorage.transient() strictly around ephemeral work."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import torch

RECIPES_ROOT = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes"

# Documented allow_pinned=True caps in recipe modules:
# - DeepSeek V4.1 retains at most three narrow scopes wrapping third-party
#   deepinfer parameter loading (load_ordinary, ReferenceExpertPreparation.load)
#   and DeepGEMM stream seeding.
_ALLOWED_RECIPE_ALLOW_PINNED_CAPS = {
    "deepseek41/bootstrap.py": 3,
}


def _find_exit_stack_transient_lines(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "enter_context"
            and node.args
            and isinstance(node.args[0], ast.Call)
        ):
            inner_func = node.args[0].func
            if (isinstance(inner_func, ast.Attribute) and inner_func.attr in ("transient", "transient_storage_context")) or (
                isinstance(inner_func, ast.Name) and inner_func.id == "transient_storage_context"
            ):
                lines.append(node.lineno)
    return sorted(lines)


def _find_non_strict_transient_lines(tree: ast.AST) -> list[int]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "transient":
                if node.args:
                    lines.add(node.lineno)
                    continue
                for kw in node.keywords:
                    if kw.arg is None:
                        lines.add(node.lineno)
                        break
                    if kw.arg == "allow_pinned" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is False
                    ):
                        lines.add(node.lineno)
                        break
            elif (
                (isinstance(node.func, ast.Name) and node.func.id == "getattr")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "getattr")
            ):
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "transient"
                ):
                    lines.add(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "transient":
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            # Allow direct strict pass-through `callee(..., transient=core_storage.transient)`
            # where no allow_pinned argument is bound; reject partial(x.transient, ...) and aliases.
            if isinstance(parent, ast.keyword) and parent.arg == "transient" and parent.value is node:
                continue
            lines.add(node.lineno)
    return sorted(lines)


def test_recipe_modules_never_enter_transient_on_long_lived_exit_stack():
    """Model state construction must allocate in CoreStorage.pool, not an ExitStack transient pool."""
    violations: list[str] = []
    modules = sorted(RECIPES_ROOT.glob("**/*.py"))
    assert len(modules) >= 14
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno in _find_exit_stack_transient_lines(tree):
            violations.append(f"{path.relative_to(RECIPES_ROOT)}:{lineno}")
    assert violations == [], f"Long-lived ExitStack transient() scopes found: {violations}"


def test_recipe_modules_disallow_direct_allow_pinned_true_outside_allowlist():
    """Recipe modules must keep transient() calls strict outside the documented allowlist."""
    observed: dict[str, list[int]] = {}
    modules = sorted(RECIPES_ROOT.glob("**/*.py"))
    assert len(modules) >= 14
    for path in modules:
        rel = str(path.relative_to(RECIPES_ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        lines = _find_non_strict_transient_lines(tree)
        if lines:
            observed[rel] = lines
    unexpected = {rel: lines for rel, lines in observed.items() if rel not in _ALLOWED_RECIPE_ALLOW_PINNED_CAPS}
    assert unexpected == {}, (
        f"Unexpected non-strict transient() scopes in recipe modules: {unexpected}"
    )
    exceeded = {
        rel: (len(lines), _ALLOWED_RECIPE_ALLOW_PINNED_CAPS[rel])
        for rel, lines in observed.items()
        if len(lines) > _ALLOWED_RECIPE_ALLOW_PINNED_CAPS[rel]
    }
    assert exceeded == {}, (
        f"Allowlisted non-strict transient() cap exceeded in recipe modules: {exceeded} ({observed})"
    )


def test_strict_transient_ast_guards_catch_indirect_bypasses():
    """AST guards catch partial(), getattr(), aliases, kwargs, and ExitStack helper bypasses."""
    bad_exit_stack = ast.parse(
        "stack.enter_context(core_storage.transient())\n"
        "stack.enter_context(transient_storage_context(core_storage))\n"
    )
    assert _find_exit_stack_transient_lines(bad_exit_stack) == [1, 2]

    bad_non_strict = ast.parse(
        "partial(core_storage.transient, allow_pinned=True)\n"
        "functools.partial(core_storage.transient, allow_pinned=csf is not None)\n"
        "getattr(core_storage, 'transient')(allow_pinned=True)\n"
        "core_storage.transient(True)\n"
        "core_storage.transient(**kwargs)\n"
        "fn = core_storage.transient\n"
        "selection_tuning.tune(session, transient=core_storage.transient)\n"
        "core_storage.transient()\n"
        "core_storage.transient(allow_pinned=False)\n"
    )
    assert _find_non_strict_transient_lines(bad_non_strict) == [1, 2, 3, 4, 5, 6]


def test_gemma4_bootstrap_scopes_strict_transient_around_weight_load_only(monkeypatch, tmp_path):
    """Converted bootstrap entry point runs weight loading in strict transient() and exits before state allocation."""
    from contextlib import contextmanager
    from dataclasses import replace
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.gemma4 import bootstrap

    events: list[object] = []

    class _RecordingCoreStorage:
        def __init__(self):
            self.depth = 0

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            self.depth += 1
            events.append(("enter_transient", allow_pinned))
            try:
                yield
            finally:
                self.depth -= 1
                events.append(("exit_transient", allow_pinned))

    storage = _RecordingCoreStorage()
    stop = RuntimeError("stop at model state allocation")

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 34, 1 << 34))
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda snapshot: SimpleNamespace(shard_paths=()))
    monkeypatch.setattr(bootstrap, "release_unused", lambda: None)
    monkeypatch.setattr(
        bootstrap,
        "continuation_layout",
        lambda cfg, shard, **_kw: SimpleNamespace(snapshot_capacity=lambda b: 4, row_bytes=1024),
    )
    monkeypatch.setattr(bootstrap, "page_bytes", lambda cfg, shard, **_kw: 1024)

    def _fake_load(*args, **kwargs):
        events.append(("load_weights", storage.depth))
        return SimpleNamespace(
            vision=None,
            draft=None,
            config=SimpleNamespace(text={"max_position_embeddings": 8192}),
        )

    def _stop_at_state(*args, **kwargs):
        events.append(("allocate_model_state", storage.depth))
        raise stop

    monkeypatch.setattr(bootstrap.ModelWeights, "load", _fake_load)
    monkeypatch.setattr(bootstrap.ContinuationPool, "for_model", _stop_at_state)

    with pytest.raises(RuntimeError, match="stop at model state allocation"):
        bootstrap.prepare_rank(
            tmp_path,
            bootstrap.PreparationConfig(
                draft_checkpoint=None,
                parameters=replace(
                    bootstrap.RECIPE.parameters,
                    speculation=None,
                    vision=replace(bootstrap.RECIPE.parameters.vision, language_model_only=True),
                    audio=replace(bootstrap.RECIPE.parameters.audio, enabled=False),
                ),
            ),
            core_storage=storage,
        )

    assert storage.depth == 0
    assert events == [
        ("enter_transient", False),
        ("load_weights", 1),
        ("exit_transient", False),
        ("allocate_model_state", 0),
    ]


def test_transient_and_retained_storage_context_helpers():
    """Shared context helpers delegate to CoreStorage when active and fall back to nullcontext."""
    from contextlib import contextmanager
    from unittest.mock import patch

    from hyperflare_recipes.components.weights import retained_storage_context, transient_storage_context

    events: list[str] = []

    class _FakeStorage:
        @contextmanager
        def transient(self):
            events.append("enter_transient")
            try:
                yield
            finally:
                events.append("exit_transient")

        @contextmanager
        def retained_storage(self):
            events.append("enter_retained")
            try:
                yield
            finally:
                events.append("exit_retained")

    with transient_storage_context(None):
        events.append("none_transient")
    fake = _FakeStorage()
    with transient_storage_context(fake):
        events.append("body_transient")
    with patch("hyperflare_recipes.components.weights.active_core_storage", return_value=None):
        with retained_storage_context():
            events.append("none_retained")
    with patch("hyperflare_recipes.components.weights.active_core_storage", return_value=fake):
        with retained_storage_context():
            events.append("body_retained")
    assert events == [
        "none_transient",
        "enter_transient",
        "body_transient",
        "exit_transient",
        "none_retained",
        "enter_retained",
        "body_retained",
        "exit_retained",
    ]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_scale_scratch_and_tuning_finalizers_exit_strict_transient_cleanly():
    """CSF scale scratch and RecordedPreparationSession.tune() finalizers exit strict transient() clean."""
    import subprocess
    import sys

    script = """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import active_core_storage
from ignition.preparation.tuning import RecordedPreparationSession, register_finalizer
from hyperflare_recipes.recipes.qwen38.weights import allocate_expert_scale_scratch

device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        assert active_core_storage() is storage

        # 1. Confirm strict transient() actually detects leaked raw allocations.
        leaked = None
        raised_pin_error = False
        try:
            with storage.transient():
                leaked = torch.empty((16,), dtype=torch.float32, device=device)
        except RuntimeError:
            raised_pin_error = True
        finally:
            del leaked
            torch.cuda.empty_cache()
        assert raised_pin_error, "strict CoreStorage.transient() must reject pinned allocations"

        # 2. Qwen3.8 CSF scale scratch allocated inside strict transient() lands in retained storage.
        with storage.transient():
            scratch_w13, scratch_w2 = allocate_expert_scale_scratch(
                device, shard=SimpleNamespace(world_size=1), expert_count=4
            )
            ephemeral = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral
        assert scratch_w13.is_cuda and scratch_w2.is_cuda
        scratch_w13.zero_()
        scratch_w2.zero_()

        # 3. Nested retained_storage() inside strict transient() routes retained buffers cleanly
        # without triggering PyTorch's duplicate use_mem_pool error, and survives transient() exit.
        with storage.transient():
            with storage.retained_storage():
                with storage.retained_storage():
                    retained = torch.ones((16,), dtype=torch.float32, device=device)
            ephemeral2 = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral2
        assert float(retained.sum().item()) == 16.0

        # 4. RecordedPreparationSession.tune() runs real declarations and registered finalizers
        # inside retained storage so finalizer allocations survive strict transient() exit cleanly.
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from ignition.preparation.persistent import persistent_empty

        finalizer_buffers = []
        src = torch.ones((4, 128), dtype=torch.bfloat16, device=device)
        weight = persistent_empty((128, 128), dtype=torch.bfloat16, device=device).fill_(0.5)
        out = torch.empty((4, 128), dtype=torch.bfloat16, device=device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="strict-transient-test",
            workload_schema="strict-transient-test",
            numerical_policy="default",
            autotune_effort="off",
            benchmark_storage=storage,
        )
        with session:
            projection = UnquantizedProjection(src, weight, out, session=session, name="strict.proj")
            register_finalizer(
                session,
                lambda: finalizer_buffers.append(torch.full((32,), 3.0, dtype=torch.float32, device=device)),
            )
            with storage.transient():
                session.tune(show_progress=False)
        assert len(finalizer_buffers) == 1
        assert float(finalizer_buffers[0].sum().item()) == 96.0
        projection(src)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_mimo_v2_vision_and_draft_load_exit_strict_transient_cleanly(tmp_path):
    """MiMo V2 VisionWeights.load and DraftWeights.load exit strict CoreStorage.transient() cleanly on CUDA."""
    import subprocess
    import sys

    script = f"""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import save_file
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.core_storage import CoreStorage
from hyperflare_recipes.recipes.mimo_v2.draft_weights import DraftWeights
from hyperflare_recipes.recipes.mimo_v2.vision_weights import VisionWeights

root = Path({str(tmp_path)!r})
vision_dir = root / "vision"
vision_dir.mkdir(parents=True, exist_ok=True)
v_tensors = {{
    "visual.patch_embed.proj.weight": torch.ones((1280, 3, 2, 16, 16), dtype=torch.bfloat16),
    "visual.blocks.0.norm1.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.norm2.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.qkv.weight": torch.ones((3072, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.attn.qkv.bias": torch.ones((3072,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.sinks": torch.ones((32,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.proj.weight": torch.ones((1280, 2048), dtype=torch.bfloat16),
    "visual.blocks.0.attn.proj.bias": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.gate_proj.weight": torch.ones((256, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.up_proj.weight": torch.ones((256, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.down_proj.weight": torch.ones((1280, 256), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.gate_proj.bias": torch.ones((256,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.up_proj.bias": torch.ones((256,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.down_proj.bias": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.merger.ln_q.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.merger.mlp.0.weight": torch.ones((5120, 5120), dtype=torch.bfloat16),
    "visual.merger.mlp.2.weight": torch.ones((1280, 5120), dtype=torch.bfloat16),
}}
save_file(v_tensors, vision_dir / "model.safetensors")
(vision_dir / "model.safetensors.index.json").write_text(json.dumps({{
    "metadata": {{"total_size": sum(t.nbytes for t in v_tensors.values())}},
    "weight_map": {{k: "model.safetensors" for k in v_tensors}},
}}))

draft_dir = root / "draft"
draft_dir.mkdir(parents=True, exist_ok=True)
d_tensors = {{
    "fc.weight": torch.ones((64, 64), dtype=torch.bfloat16),
    "hidden_norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.self_attn.q_proj.weight": torch.ones((32, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.k_proj.weight": torch.ones((16, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.v_proj.weight": torch.ones((16, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.o_proj.weight": torch.ones((64, 32), dtype=torch.bfloat16),
    "layers.0.self_attn.q_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
    "layers.0.self_attn.k_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
    "layers.0.self_attn.attention_sink_bias": torch.ones((2,), dtype=torch.float32),
    "layers.0.input_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.post_attention_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.mlp.gate_proj.weight": torch.ones((128, 64), dtype=torch.bfloat16),
    "layers.0.mlp.up_proj.weight": torch.ones((128, 64), dtype=torch.bfloat16),
    "layers.0.mlp.down_proj.weight": torch.ones((64, 128), dtype=torch.bfloat16),
}}
save_file(d_tensors, draft_dir / "model.safetensors")
(draft_dir / "model.safetensors.index.json").write_text(json.dumps({{
    "metadata": {{"total_size": sum(t.nbytes for t in d_tensors.values())}},
    "weight_map": {{k: "model.safetensors" for k in d_tensors}},
}}))
torch.save({{"mask_token_id": 7, "embedding": torch.full((64,), 2.0, dtype=torch.bfloat16)}}, draft_dir / "mask_embedding.pt")

shard = SimpleNamespace(
    partition=lambda width, alignment=1: (0, width),
    replicated_partition=lambda count: (0, count),
)
vision_cfg = {{
    "hidden_size": 1280,
    "vision_config": {{
        "hidden_size": 1280, "num_heads": 32, "num_key_value_heads": 8,
        "qk_channels": 64, "kv_channels": 64, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "patch_size": 16, "out_hidden_size": 1280,
        "hidden_act": "silu", "intermediate_size": 256, "depth": 1,
        "use_sink": True, "fullatt_block_indexes": [],
    }},
}}
draft_cfg = SimpleNamespace(
    text={{"hidden_size": 64, "intermediate_size": 128}},
    attention=SimpleNamespace(heads=2, kv_heads=1, key_dim=16, value_dim=16, sinks=True),
    layers=1,
    noise_token=7,
)

device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        with storage.transient():
            vw = VisionWeights.load(inspect_indexed_checkpoint(vision_dir), vision_cfg, device, shard)
            dw = DraftWeights.load(draft_dir, draft_cfg, device, shard)
        assert vw.layers[0].qkv.is_cuda and vw.layers[0].sink.dtype == torch.float32
        assert dw.context_kv.is_cuda and float(dw.mask_embedding.sum().item()) == 128.0
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_trellismx_dummy_pool_enters_retained_storage_before_detaching_core_storage(tmp_path, monkeypatch):
    """TieredExpertExtentPacker allocates _trellis_dummy_pool inside retained_storage() before temporary_expert_loading()."""
    from contextlib import contextmanager
    from dataclasses import dataclass as _dataclass
    import sys
    from types import SimpleNamespace

    from hyperflare_recipes.components.tiered_moe.packer import (
        TRELLIS_RATE_CODE,
        TRELLIS_RATE_TILE_U32,
        TieredExpertExtentPacker,
        TieredMoeConfig,
    )
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod
    from ignition.preparation.persistent import _ACTIVE_STORAGE

    events: list[str] = []

    class _FakeStorage:
        _retention_scope = True

        @contextmanager
        def retained_storage(self):
            events.append("enter_retained")
            try:
                yield
            finally:
                events.append("exit_retained")

    @_dataclass(frozen=True)
    class _StubCsfPayload:
        storage: torch.Tensor

    class _StubP8NativeTPMoE:
        def __init__(self, source, *, layer, tp_rank, world_size, device, topk, hidden, intermediate, swiglu_limit, options, external_stream_pool=None):
            E = int(source.metadata["num_experts"])
            self.experts = E
            self.hidden = hidden
            self.intermediate = intermediate
            self.external_stream_pool = external_stream_pool
            self.w13_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8))
            self.w2_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8))
            self.w13_sfb = self.w13_csf_payload.storage.view(torch.int32)
            self.w2_sfb = self.w2_csf_payload.storage.view(torch.int32)
            self.w13_scale_mx = self.w13_sfb
            self.w2_scale_mx = self.w2_sfb
            self.scale_component_packed = torch.zeros((E * 16,), dtype=torch.uint8)
            self.ones = torch.ones((8,), dtype=torch.float32)
            self.expert_rate = source.tensors["expert_rate_u8"].to(torch.int32).contiguous()
            self.w13_expert_base = torch.zeros((E,), dtype=torch.int64)
            self.w2_expert_base = torch.zeros((E,), dtype=torch.int64)
            self.w13_expert_base_upload = torch.zeros((E,), dtype=torch.int64)
            self.sentinel = torch.zeros((4,), dtype=torch.int32)
            self.zero_lut = torch.zeros((4,), dtype=torch.int32)
            self.zero_rotation = torch.zeros((4,), dtype=torch.float16)

    class _StubP8TensorSource:
        def __init__(self, tensors, metadata):
            self.tensors = tensors
            self.metadata = metadata

    monkeypatch.setitem(
        sys.modules,
        "b12x.moe.fused_moe.trellismx_p8_runtime",
        SimpleNamespace(P8NativeTPMoE=_StubP8NativeTPMoE, P8TensorSource=_StubP8TensorSource),
    )
    monkeypatch.setattr(packer_mod, "trellis_min_dummy_pool_bytes", lambda E, H, inter: 1024)
    monkeypatch.setattr(packer_mod, "persist_p8_runtime_fields", lambda p8_rt, include_streams=False: None)

    orig_temp = packer_mod.temporary_expert_loading

    @contextmanager
    def _tracking_temp():
        events.append("enter_temp")
        with orig_temp():
            assert _ACTIVE_STORAGE.get() is None
            yield
        events.append("exit_temp")

    monkeypatch.setattr(packer_mod, "temporary_expert_loading", _tracking_temp)

    E, H, inter = 2, 128, 128
    tile_u32 = TRELLIS_RATE_TILE_U32["k4"]
    w13_bank = torch.zeros((2, E, (H // 16) * (inter // 16), tile_u32), dtype=torch.int32)
    w2_bank = torch.zeros((E, (H // 16) * (inter // 16), tile_u32), dtype=torch.int32)
    tensors = {
        "expert_rate_u8": torch.full((E,), TRELLIS_RATE_CODE["k4"], dtype=torch.uint8),
        "expert_slot_u16": torch.arange(E, dtype=torch.int16),
        "w13_trellis_k4": w13_bank,
        "w2_trellis_k4": w2_bank,
    }
    metadata = {"num_experts": str(E), "rate_set": "k4"}
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        hidden_size=H,
        intermediate_size=inter,
        top_k=1,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        rank=0,
        world_size=1,
    )
    packer = TieredExpertExtentPacker(cfg)
    token = _ACTIVE_STORAGE.set(_FakeStorage())
    try:
        layer_obj = packer.ingest_trellismx_layer(
            0,
            lambda _idx, _load_streams=True: (dict(tensors), dict(metadata)),
            global_intermediate_size=inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256="deadbeef",
            options=None,
        )
    finally:
        _ACTIVE_STORAGE.reset(token)

    assert layer_obj.p8_runtime.external_stream_pool is packer._trellis_dummy_pool
    assert events == ["enter_retained", "enter_temp", "exit_temp", "exit_retained"]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_trellismx_ingest_exits_strict_transient_cleanly_before_bind_weights(tmp_path):
    """TieredExpertExtentPacker.ingest_trellismx_layer exits strict CoreStorage.transient() before finalize()."""
    import subprocess
    import sys

    script = f"""
from dataclasses import dataclass as _dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from hyperflare_recipes.components.tiered_moe.packer import (
    TRELLIS_RATE_CODE,
    TRELLIS_RATE_TILE_U32,
    TieredExpertExtentPacker,
    TieredMoeConfig,
)
import hyperflare_recipes.components.tiered_moe.packer as packer_mod

@_dataclass(frozen=True)
class _StubCsfPayload:
    storage: torch.Tensor

class _StubP8NativeTPMoE:
    def __init__(self, source, *, layer, tp_rank, world_size, device, topk, hidden, intermediate, swiglu_limit, options, external_stream_pool=None):
        E = int(source.metadata["num_experts"])
        self.experts = E
        self.hidden = hidden
        self.intermediate = intermediate
        self.external_stream_pool = external_stream_pool
        self.w13_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8, device=device))
        self.w2_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8, device=device))
        self.w13_sfb = self.w13_csf_payload.storage.view(torch.int32)
        self.w2_sfb = self.w2_csf_payload.storage.view(torch.int32)
        self.w13_scale_mx = self.w13_sfb
        self.w2_scale_mx = self.w2_sfb
        self.scale_component_packed = torch.zeros((E * 16,), dtype=torch.uint8, device=device)
        self.ones = torch.ones((8,), dtype=torch.float32, device=device)
        self.expert_rate = source.tensors["expert_rate_u8"].to(device=device, dtype=torch.int32).contiguous()
        self.w13_expert_base = torch.zeros((E,), dtype=torch.int64, device=device)
        self.w2_expert_base = torch.zeros((E,), dtype=torch.int64, device=device)
        self.w13_expert_base_upload = torch.zeros((E,), dtype=torch.int64, device=device)
        self.sentinel = torch.zeros((4,), dtype=torch.int32, device=device)
        self.zero_lut = torch.zeros((4,), dtype=torch.int32, device=device)
        self.zero_rotation = torch.zeros((4,), dtype=torch.float16, device=device)

    def bind_external_stream_pool(self, pool):
        self.external_stream_pool = pool

class _StubP8TensorSource:
    def __init__(self, tensors, metadata):
        self.tensors = tensors
        self.metadata = metadata

sys.modules["b12x.moe.fused_moe.trellismx_p8_runtime"] = SimpleNamespace(
    P8NativeTPMoE=_StubP8NativeTPMoE,
    P8TensorSource=_StubP8TensorSource,
    in_tree_p8_backend=lambda: object(),
)
sys.modules["b12x.moe.fused_moe.trellismx_p8"] = SimpleNamespace(
    prepare_trellismx_p8_external_experts=lambda *args, **kwargs: object(),
)
import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod
packer_mod.trellis_min_dummy_pool_bytes = lambda E, H, inter: 1 << 20
runtime_mod.trellis_min_dummy_pool_bytes = lambda E, H, inter: 1 << 20
runtime_mod.init_tiered_kernel = lambda _cache_dir: object()
empty_cache_devices = []
_orig_empty_cache = torch.cuda.empty_cache
def _track_empty_cache():
    empty_cache_devices.append(torch.cuda.current_device())
    _orig_empty_cache()
torch.cuda.empty_cache = _track_empty_cache

E, H, inter = 2, 128, 128
tile_u32 = TRELLIS_RATE_TILE_U32["k4"]
w13_bank = torch.zeros((2, E, (H // 16) * (inter // 16), tile_u32), dtype=torch.int32)
w2_bank = torch.zeros((E, (H // 16) * (inter // 16), tile_u32), dtype=torch.int32)
tensors = {{
    "expert_rate_u8": torch.full((E,), TRELLIS_RATE_CODE["k4"], dtype=torch.uint8),
    "expert_slot_u16": torch.arange(E, dtype=torch.int16),
    "w13_trellis_k4": w13_bank,
    "w2_trellis_k4": w2_bank,
}}
metadata = {{"num_experts": str(E), "rate_set": "k4"}}
cfg = TieredMoeConfig(
    num_layers=1,
    num_experts=E,
    hidden_size=H,
    intermediate_size=inter,
    top_k=1,
    extents_dir=Path({str(tmp_path / "extents")!r}),
    predictor_mode="none",
    rank=0,
    world_size=1,
)
packer = TieredExpertExtentPacker(cfg)
device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        with storage.transient():
            layer_obj = packer.ingest_trellismx_layer(
                0,
                lambda _idx, _load_streams=True: (dict(tensors), dict(metadata)),
                global_intermediate_size=inter,
                swiglu_limit=10.0,
                device=device,
                manifest_sha256="deadbeef",
                options=None,
            )
        assert packer._trellis_dummy_pool is not None and packer._trellis_dummy_pool.is_cuda
        assert layer_obj.p8_runtime.external_stream_pool is packer._trellis_dummy_pool
        empty_cache_devices.clear()
        runtime = runtime_mod.TieredMoeRuntime(
            cfg,
            packer,
            router_weights=(torch.zeros((E, H), dtype=torch.bfloat16, device=device),),
            device=device,
            kernel_cache=Path({str(tmp_path / "kcache")!r}),
            core_storage=storage,
        )
        assert packer._trellis_dummy_pool is None
        assert layer_obj.p8_runtime.external_stream_pool is runtime.device_pool
        assert empty_cache_devices == [0]
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_retain_prepared_workspace_noop_without_active_core_storage(monkeypatch):
    """_retain_prepared_workspace is a no-op when no CoreStorage is active or no CUDA workspace exists."""
    from dataclasses import dataclass

    import hyperflare_recipes.components.weights as weights_mod

    @dataclass(frozen=True)
    class _Value:
        workspace: torch.Tensor

    @dataclass(frozen=True)
    class _Rep:
        value: _Value

    @dataclass(frozen=True)
    class _Impl:
        representation: _Rep

    @dataclass(frozen=True)
    class _Prepared:
        _impl: _Impl

    cpu_ws = torch.zeros((16,), dtype=torch.int32)
    prepared = _Prepared(_Impl(_Rep(_Value(workspace=cpu_ws))))

    monkeypatch.setattr(weights_mod, "active_core_storage", lambda: None)
    assert weights_mod._retain_prepared_workspace(prepared) is prepared

    monkeypatch.setattr(weights_mod, "active_core_storage", lambda: object())
    assert weights_mod._retain_prepared_workspace(prepared) is prepared


def test_retain_prepared_workspace_relocates_and_deduplicates_on_cpu(monkeypatch):
    """CPU CI covers retained_storage() routing, content preservation, dedup, tiers, and prepare_experts_weights."""
    from contextlib import contextmanager
    from dataclasses import dataclass
    import types

    import hyperflare_recipes.components.weights as weights_mod

    @dataclass(frozen=True)
    class _Tier:
        workspace: torch.Tensor | None

    @dataclass(frozen=True)
    class _TieredValue:
        workspace: torch.Tensor
        tiers: tuple[_Tier, ...] | list[_Tier]

    @dataclass(frozen=True)
    class _Rep:
        value: _TieredValue

    @dataclass(frozen=True)
    class _Impl:
        representation: _Rep

    @dataclass(frozen=True)
    class _Prepared:
        _impl: _Impl

    events = []

    class _FakeCoreStorage:
        def __init__(self):
            self.depth = 0

        @contextmanager
        def retained_storage(self):
            self.depth += 1
            events.append(("enter", self.depth))
            try:
                yield
            finally:
                events.append(("exit", self.depth))
                self.depth -= 1

    fake_storage = _FakeCoreStorage()
    monkeypatch.setattr(weights_mod, "active_core_storage", lambda: fake_storage)
    monkeypatch.setattr(weights_mod, "_is_cuda_tensor", lambda v: isinstance(v, torch.Tensor))

    orig_empty_like = torch.empty_like
    alloc_depths = []

    def _recording_empty_like(tensor, *args, **kwargs):
        alloc_depths.append(fake_storage.depth)
        return orig_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "empty_like", _recording_empty_like)

    shared = torch.tensor([3, 7, 11, 13], dtype=torch.int32)
    offset_view = shared[1:]
    distinct = torch.tensor([19, 23], dtype=torch.int32)
    source = _Prepared(
        _Impl(
            _Rep(
                _TieredValue(
                    workspace=shared,
                    tiers=[_Tier(shared), _Tier(offset_view), _Tier(distinct), _Tier(None)],
                )
            )
        )
    )

    forwarded = {}
    fake_moe = types.SimpleNamespace(
        prepare_weights=lambda **kw: (forwarded.update(kw), source)[1]
    )
    import sys

    fake_b12x_moe = types.ModuleType("b12x.moe")
    fake_b12x_moe.fused_moe = fake_moe
    monkeypatch.setitem(sys.modules, "b12x.moe", fake_b12x_moe)

    relocated = weights_mod.prepare_experts_weights(plan="p", weights="w", allocate="alloc")
    assert forwarded == {"plan": "p", "weights": "w", "allocate": "alloc"}

    val = relocated._impl.representation.value
    assert isinstance(val.tiers, list)
    assert val.workspace is not shared
    assert val.workspace is val.tiers[0].workspace
    assert val.tiers[1].workspace is not val.workspace
    assert val.tiers[2].workspace is not val.workspace
    assert val.tiers[3].workspace is None
    assert torch.equal(val.workspace, shared)
    assert torch.equal(val.tiers[1].workspace, offset_view)
    assert torch.equal(val.tiers[2].workspace, distinct)
    assert alloc_depths == [1, 1, 1]
    assert fake_storage.depth == 0
    assert events == [("enter", 1), ("exit", 1)] * 3


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_w4a16_prepare_weights_workspace_exits_strict_transient_cleanly():
    """prepare_experts_weights moves CUDA W4A16 workspaces out of strict CoreStorage.transient()."""
    import subprocess
    import sys

    script = """
from dataclasses import dataclass
import torch
from b12x.moe import fused_moe as moe
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from hyperflare_recipes.components.weights import _retain_prepared_workspace, prepare_experts_weights

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
E, H, N = 2, 128, 128
plan = moe.plan_weights(
    source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
    activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
    geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=N),
)

def _make_packed():
    w13 = persistent_empty((E, 2 * N, H // 2), dtype=torch.uint8, device=device).zero_()
    w2 = persistent_empty((E, H, N // 2), dtype=torch.uint8, device=device).zero_()
    s13 = torch.ones((E, 2 * N, H // 16), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.ones((E, H, N // 16), dtype=torch.float8_e4m3fn, device=device)
    g = torch.ones((E,), dtype=torch.float32, device=device)
    return moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13,
        w2_block_scales=s2,
        w13_global_scales=g,
        w2_global_scales=g,
    )

@dataclass(frozen=True)
class _Tier:
    workspace: torch.Tensor

@dataclass(frozen=True)
class _TieredValue:
    workspace: torch.Tensor
    tiers: tuple[_Tier, ...]

@dataclass(frozen=True)
class _Rep:
    value: _TieredValue

@dataclass(frozen=True)
class _Impl:
    representation: _Rep

@dataclass(frozen=True)
class _Prepared:
    _impl: _Impl

storage = CoreStorage(device=0)
try:
    with storage:
        # A transient-allocated workspace retained across transient exit triggers pin detection
        # (independent of whether upstream b12x still allocates its workspace via torch.zeros).
        pinned_error = None
        raw = None
        try:
            with storage.transient():
                raw = torch.zeros((66,), dtype=torch.int32, device=device)
        except RuntimeError as exc:
            pinned_error = str(exc)
        finally:
            del raw
            torch.cuda.empty_cache()
        assert pinned_error is not None and "pinned allocation" in pinned_error, pinned_error

        # Real b12x W4A16 prepare_weights routed through prepare_experts_weights exits strict
        # CoreStorage.transient() cleanly with a live zero-initialized writable int32 workspace.
        with storage.transient():
            prepared = prepare_experts_weights(plan=plan, weights=_make_packed(), allocate=persistent_empty)
        ws = prepared._impl.representation.value.workspace
        assert ws.is_cuda and ws.dtype == torch.int32 and ws.numel() >= 2
        assert bool((ws == 0).all())
        ws[0] = 7
        torch.cuda.synchronize(device)
        assert int(ws[0].item()) == 7

        # Multi-tier workspaces sharing one backing tensor remain shared and preserve contents.
        with storage.transient():
            shared = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
            other = torch.tensor([9, 8], dtype=torch.int32, device=device)
            tiered = _retain_prepared_workspace(
                _Prepared(_Impl(_Rep(_TieredValue(workspace=shared, tiers=(_Tier(shared), _Tier(other))))))
            )
            del shared, other
        val = tiered._impl.representation.value
        assert val.workspace is val.tiers[0].workspace
        assert val.workspace is not val.tiers[1].workspace
        assert torch.equal(val.workspace.cpu(), torch.tensor([1, 2, 3, 4], dtype=torch.int32))
        assert torch.equal(val.tiers[1].workspace.cpu(), torch.tensor([9, 8], dtype=torch.int32))
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_prepared_paged_attention_session_tune_exits_strict_transient_cleanly():
    """PreparedPagedAttention (BF16 direct and FP8 page_size=128 functional/autotuned, plus TMA on SM120/SM121) exits strict transient()."""
    import subprocess
    import sys

    script = """
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention

device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        # Direct (non-functional) BF16 paged attention across decode, extend, and verify.
        num_pages, page_size, q_heads, kv_heads, head_dim = 8, 64, 8, 2, 128
        max_batch, max_pages = 2, 4
        k_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        v_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        pages = torch.arange(max_batch * max_pages, dtype=torch.int32, device=device).view(max_batch, max_pages)
        lengths = torch.full((max_batch,), page_size, dtype=torch.int32, device=device)
        arena = ScratchArena(device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="strict-paged-bf16",
            workload_schema="strict-paged-bf16",
            numerical_policy="default",
            autotune_effort="off",
            benchmark_storage=storage,
        )
        session.register_scratch(arena)
        with session:
            ops = []
            for mode, total_q, width in (("decode", max_batch, 1), ("extend", 8, 1), ("verify", 4, 2)):
                q = torch.zeros((total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device)
                out = torch.zeros_like(q)
                if mode == "decode":
                    cu = torch.arange(max_batch + 1, dtype=torch.int32, device=device)
                elif mode == "verify":
                    cu = torch.arange(max_batch + 1, dtype=torch.int32, device=device) * width
                else:
                    cu = torch.tensor([0, 1, total_q], dtype=torch.int32, device=device)
                op = PreparedPagedAttention(
                    q, k_cache, v_cache, pages, lengths, cu, out,
                    mode=mode, width=width, session=session, workspace=arena, name=f"strict.bf16.{mode}",
                )
                ops.append(op)
            with storage.transient():
                session.tune(show_progress=False)
        assert len(ops) == 3

        # Functional FP8 page_size=128 multi-page + autotune_effort="default" + release_preparation()
        # (plus SM120/SM121-only head_dim=256 TMA extend).
        run_tma = torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        fp8_pages, fp8_page_size, fp8_max_pages = 16, 128, 8
        fp8_k = torch.zeros((fp8_pages, fp8_page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
        fp8_v = torch.zeros((fp8_pages, fp8_page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
        k_descale = torch.ones((1,), dtype=torch.float32, device=device)
        v_descale = torch.ones((1,), dtype=torch.float32, device=device)
        fp8_table = torch.arange(max_batch * fp8_max_pages, dtype=torch.int32, device=device).view(
            max_batch, fp8_max_pages
        )
        fp8_lengths = torch.full((max_batch,), fp8_page_size * 4, dtype=torch.int32, device=device)
        if run_tma:
            tma_k = torch.zeros((4, fp8_page_size, kv_heads, 256), dtype=torch.float8_e4m3fn, device=device)
            tma_v = torch.zeros((4, fp8_page_size, kv_heads, 256), dtype=torch.float8_e4m3fn, device=device)
            tma_table = torch.arange(4, dtype=torch.int32, device=device).view(1, 4)
            tma_lengths = torch.tensor([fp8_page_size * 2], dtype=torch.int32, device=device)
            tma_cu = torch.tensor([0, 128], dtype=torch.int32, device=device)
            tma_q = torch.zeros((128, q_heads, 256), dtype=torch.bfloat16, device=device)
            tma_out = torch.zeros_like(tma_q)

        fp8_arena = ScratchArena(device)
        fp8_session = RecordedPreparationSession(
            device=device,
            checkpoint="strict-paged-fp8",
            workload_schema="strict-paged-fp8",
            numerical_policy="default",
            autotune_effort="default",
            benchmark_storage=storage,
        )
        fp8_session.register_scratch(fp8_arena)
        with fp8_session:
            functional_ops = []
            for mode, total_q, width in (("decode", max_batch, 1), ("extend", 16, 1), ("verify", 4, 2)):
                q = torch.zeros((total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device)
                out = torch.zeros_like(q)
                if mode == "decode":
                    cu = torch.arange(max_batch + 1, dtype=torch.int32, device=device)
                elif mode == "verify":
                    cu = torch.arange(max_batch + 1, dtype=torch.int32, device=device) * width
                else:
                    cu = torch.tensor([0, 4, total_q], dtype=torch.int32, device=device)
                op = PreparedPagedAttention(
                    q, fp8_k, fp8_v, fp8_table, fp8_lengths, cu, out,
                    k_descale=k_descale, v_descale=v_descale,
                    mode=mode, width=width, session=fp8_session, workspace=fp8_arena,
                    name=f"strict.fp8.{mode}",
                ).functional(session=fp8_session)
                functional_ops.append(op)
            if run_tma:
                tma_op = PreparedPagedAttention(
                    tma_q, tma_k, tma_v, tma_table, tma_lengths, tma_cu, tma_out,
                    mode="extend", width=1, session=fp8_session, workspace=fp8_arena,
                    name="strict.fp8.tma_extend",
                ).functional(session=fp8_session)
                assert tma_op.tma
                functional_ops.append(tma_op)
            with storage.transient():
                fp8_session.tune(show_progress=False)
        fp8_arena.release_preparation()
        assert len(functional_ops) == (4 if run_tma else 3)
        assert all(op.scratch_layout is not None for op in functional_ops)
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=180)
