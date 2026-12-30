# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU verification of GLM-5.3 2.375 bpw QEC TP2 planning, vision contract, and TP4->TP2 loading."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.trellismx_release import (
    PER_EXPERT_MANIFEST_SCHEMA,
    expected_per_expert_sidecars,
    trellismx_files_present,
    validate_per_expert_trellismx_manifest,
)
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.glm53.frontend import chat_template_asset, processor_config_path
from hyperflare_recipes.recipes.glm53.trellismx import (
    GLOBAL_INTERMEDIATE,
    HIDDEN_SIZE,
    NUM_EXPERTS,
    ROUTED_LAYERS,
    SWIGLU_LIMIT,
    TOP_K,
    TRELLISMX_PER_EXPERT_OVERLAY,
    TrellisMxRelease,
    TrellisMxSidecar,
    is_trellismx_overlay,
    load_trellis_experts,
    p8_runtime,
    prepared_metadata,
)

_CHECKPOINT_2375_ENV = os.environ.get("FLARE_GLM53_2375_SNAPSHOT", "").strip()
CHECKPOINT_2375 = Path(_CHECKPOINT_2375_ENV).expanduser() if _CHECKPOINT_2375_ENV else None
requires_2375_checkpoint = pytest.mark.skipif(
    CHECKPOINT_2375 is None or not CHECKPOINT_2375.is_dir(),
    reason="set FLARE_GLM53_2375_SNAPSHOT to a local GLM-5.3-Flash-TrellisMX-2.375bpw-QEC checkpoint directory",
)


def _sm120_96g_gpus(count: int):
    from ignition import planning

    total = 96 << 30
    free = 95 * (1 << 30) + (512 << 20)
    return tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", f"GPU-WS-{index:04d}", total, free, (12, 0))
        for index in range(count)
    )


def test_2375_qec_alias_and_tp2_planning():
    from dataclasses import replace
    from ignition import planning
    from ignition.errors import CapacityError
    from ignition.parameters import PromptLogprobsParameters, VisionParameters

    model = resolve("glm-5.3-flash-trellismx-2375-qec")
    assert model.checkpoint.alias == "glm-5.3-flash-trellismx-2375-qec"
    assert model.checkpoint.repository == "brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC"
    assert model.checkpoint.overlay is TRELLISMX_PER_EXPERT_OVERLAY
    assert model.checkpoint.draft_bytes == 0
    assert model.recipe.checkpoint_tensor_parallel(model.checkpoint) == (2, 4)

    base_params = replace(
        model.recipe.parameters,
        max_concurrency=32,
        speculation=None,
        vision=VisionParameters(language_model_only=False),
    )
    # TP1 must be rejected cleanly.
    with pytest.raises(CapacityError, match="needs 2 or 4 GPUs"):
        planning.plan(
            model.recipe,
            model.checkpoint,
            _sm120_96g_gpus(2),
            selected=(0,),
            parameters=base_params,
            reserve_bytes=0,
        )

    # Auto-selection on 2x 96 GiB SM120 GPUs picks TP2 with full vision and prompt logprobs.
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        _sm120_96g_gpus(2),
        selected=None,
        parameters=replace(base_params, prompt_logprobs=PromptLogprobsParameters(enabled=True)),
        reserve_bytes=0,
    )
    assert planned.world_size == 2
    assert planned.fits is True
    assert planned.language_model_only is False
    assert planned.image_concurrency == 4
    assert planned.parameters.context_parallel.enabled is True
    assert planned.parameters.stream_overlap.enabled is True
    assert planned.prompt_logprobs is True
    assert planned.page_tokens == 512
    assert planned.page_bytes > 24 << 30
    assert planned.tokens > 8_000_000


def test_tp4_pair_merge_contract_for_tp2_loading(monkeypatch):
    """Verify recipe-side TP4->TP2 pair-merge call and slice wiring.

    Checks that TP2 rank 0 pairs TP4 ranks (0, 1) and TP2 rank 1 pairs TP4 ranks
    (2, 3), forwarding world_size=2, intermediate=1024, and the expected slice
    bounds to b12x preparation and P8 runtime construction using a stubbed merge
    function. Bit-exact numerical losslessness of
    ``b12x.moe._shared.p8.tp2_merge.merge_tp4_pair_to_tp2`` is qualified in the
    paired ``flashinfer`` test suite.
    """
    import numpy as np
    from hyperflare_recipes.recipes.glm53 import trellismx as tm

    verified_calls = []
    merge_calls = []
    prepare_calls = []
    p8_calls = []

    def fake_verified(release, layer, rank):
        verified_calls.append((layer, rank))
        entry = TrellisMxSidecar(layer, rank, Path(f"/fake/layer-{layer}-rank-{rank}.safetensors"), 16, "", "a" * 64)
        meta = {"schema": "trellismx-p8-coupled-per-expert-rank.v2", "layer": str(layer), "rank": str(rank), "tp_size": "4"}
        arrays = {"marker": np.array([rank], dtype=np.int16)}
        return entry, meta, arrays

    def fake_merge(tensors_a, meta_a, tensors_b, meta_b, *, layer, tp2_rank):
        merge_calls.append((layer, tp2_rank, int(tensors_a["marker"].item()), int(tensors_b["marker"].item())))
        merged = {
            "w13_trellis_k2": torch.zeros((2, 1, 1, 1, 1), dtype=torch.int16),
            "gate_up_suh_fp16": torch.ones(HIDDEN_SIZE, dtype=torch.float16),
            "intermediate_scales_fp16": torch.ones((NUM_EXPERTS, 3 * 1024), dtype=torch.float16),
            "down_svh_fp16": torch.ones(HIDDEN_SIZE, dtype=torch.float16),
        }
        merged_meta = {
            "schema": "trellismx-p8-coupled-per-expert-rank.v2",
            "layer": str(layer),
            "rank": str(tp2_rank),
            "tp_size": "2",
            "world_size": "2",
            "local_intermediate_size": "1024",
            "rate_assignment_sha256": "a" * 64,
        }
        return merged, merged_meta

    def fake_prepare(tensors, metadata, **kwargs):
        prepare_calls.append((metadata, kwargs))
        return types.SimpleNamespace(
            num_experts=kwargs["num_experts"],
            hidden_size=kwargs["hidden_size"],
            intermediate_size=kwargs["intermediate_size"],
            plan=types.SimpleNamespace(
                activation=types.SimpleNamespace(nonlinearity="silu", swiglu_limit=SWIGLU_LIMIT, swiglu_clamp_after_silu=False)
            ),
        )

    merge_mod = types.ModuleType("b12x.moe._shared.p8.tp2_merge")
    merge_mod.merge_tp4_pair_to_tp2 = fake_merge
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.tp2_merge", merge_mod)

    src_mod = types.ModuleType("b12x.moe.fused_moe.trellismx")
    src_mod.prepare_trellismx_experts = fake_prepare
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx", src_mod)

    monkeypatch.setattr(tm, "_verified_sidecar", fake_verified)

    release = TrellisMxRelease(
        root=Path("/fake"),
        manifest_sha256="b" * 64,
        layers=(3,),
        world_size=4,
        mtp_layer=None,
        carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=(),
        transform_sha256="a" * 64,
        per_expert=True,
        rate_set=("k2", "p25", "k3", "k4"),
        achieved_bits=2.375,
        carrier_at_root=True,
    )

    for tp2_rank in (0, 1):
        prepared = load_trellis_experts(
            release,
            layer=3,
            rank=tp2_rank,
            world_size=2,
            hidden_size=HIDDEN_SIZE,
            global_intermediate_size=GLOBAL_INTERMEDIATE,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            swiglu_limit=SWIGLU_LIMIT,
            device="cpu",
            params_dtype=torch.bfloat16,
        )
        assert prepared.intermediate_size == 1024

    assert verified_calls == [(3, 0), (3, 1), (3, 2), (3, 3)]
    assert merge_calls == [(3, 0, 0, 1), (3, 1, 2, 3)]
    assert prepare_calls[0][0]["slice_begin"] == "0" and prepare_calls[0][0]["slice_end"] == "1024"
    assert prepare_calls[1][0]["slice_begin"] == "1024" and prepare_calls[1][0]["slice_end"] == "2048"
    assert prepare_calls[0][1]["intermediate_size"] == 1024
    assert prepare_calls[1][1]["intermediate_size"] == 1024

    # Verify p8_runtime forwards world_size=2, tp_rank=1, intermediate=1024 and per-expert serving options.
    sentinel_opts = object()

    class FakeP8Runtime:
        def __init__(self, source, **kwargs):
            p8_calls.append((source, kwargs))

    scales_mod = types.ModuleType("b12x.moe._shared.p8.p8_coupled_scales")
    scales_mod.SCALE_NAMES = ()
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.p8.p8_coupled_scales", scales_mod)

    rt_mod = types.ModuleType("b12x.moe.fused_moe.trellismx_p8_runtime")
    rt_mod.GLM53_PER_EXPERT_SERVING_OPTIONS = sentinel_opts
    rt_mod.GLM53_SERVING_OPTIONS = object()
    rt_mod.P8NativeTPMoE = FakeP8Runtime
    rt_mod.P8TensorSource = lambda tensors, metadata: (tensors, metadata)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8_runtime", rt_mod)
    if "b12x.moe.fused_moe" in sys.modules:
        monkeypatch.setattr(sys.modules["b12x.moe.fused_moe"], "trellismx_p8_runtime", rt_mod, raising=False)

    entry = TrellisMxSidecar(3, 2, Path("/fake"), 16, "", "a" * 64)
    payload = {
        "gate_up_suh_fp16": torch.ones(HIDDEN_SIZE, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones((NUM_EXPERTS, 3072), dtype=torch.float16),
        "down_svh_fp16": torch.ones(HIDDEN_SIZE, dtype=torch.float16),
    }
    p8_runtime(release, entry, {"rank": "1", "tp_size": "2"}, payload, layer=3, rank=1, world_size=2,
               local_intermediate_size=1024, device="cpu")
    assert len(p8_calls) == 1
    assert p8_calls[0][1]["tp_rank"] == 1
    assert p8_calls[0][1]["world_size"] == 2
    assert p8_calls[0][1]["intermediate"] == 1024
    assert p8_calls[0][1]["options"] is sentinel_opts
    assert p8_calls[0][1]["expected_transform_sha256"] is None


def test_prepared_metadata_tp2_slices():
    m0 = prepared_metadata({"rank": "0", "tp_size": "2"}, global_intermediate_size=2048, world_size=2)
    m1 = prepared_metadata({"rank": "1", "tp_size": "2"}, global_intermediate_size=2048, world_size=2)
    assert (m0["slice_begin"], m0["slice_end"]) == ("0", "1024")
    assert (m1["slice_begin"], m1["slice_end"]) == ("1024", "2048")
    # Matching optional local_atom_begin passes; mismatched local_atom_begin vs rank is rejected.
    m1_atom = prepared_metadata(
        {"rank": "1", "tp_size": "2", "local_atom_begin": "32"}, global_intermediate_size=2048, world_size=2
    )
    assert (m1_atom["slice_begin"], m1_atom["slice_end"]) == ("1024", "2048")
    with pytest.raises(ValueError, match="local_atom_begin"):
        prepared_metadata(
            {"rank": "2", "tp_size": "4", "local_atom_begin": "0"}, global_intermediate_size=2048, world_size=4
        )


@requires_2375_checkpoint
def test_real_2375_checkpoint_resolution_planning_and_vision_audit():
    from ignition import planning
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.frontend import prepare_frontend
    from ignition.registry import resolve as core_resolve
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    # 1. Core registry resolution on the local directory path (and exact alias).
    alias_resolved = core_resolve("glm-5.3-flash-trellismx-2375-qec", recipes=recipes())
    assert alias_resolved.checkpoint.stored_bytes == 111_306_433_098
    assert alias_resolved.checkpoint.device_bytes == 111_306_433_098
    assert alias_resolved.checkpoint.expansion_bytes == 17_826_328_030
    assert alias_resolved.checkpoint.draft_bytes == 0

    resolved = core_resolve(str(CHECKPOINT_2375), recipes=recipes())
    assert resolved.checkpoint.alias == "glm-5.3-flash-trellismx-2375-qec"
    assert resolved.checkpoint.stored_bytes == 111_306_433_098
    assert resolved.checkpoint.device_bytes == 111_306_433_098
    assert resolved.checkpoint.expansion_bytes == 17_826_328_030
    assert resolved.checkpoint.draft_bytes == 0
    from ignition.preparation.checkpoint import checkpoint_assets_root, read_overlay_manifest

    manifest_2375 = read_overlay_manifest(CHECKPOINT_2375, TRELLISMX_PER_EXPERT_OVERLAY)
    assert manifest_2375["schema"] == PER_EXPERT_MANIFEST_SCHEMA
    assert checkpoint_assets_root(CHECKPOINT_2375, TRELLISMX_PER_EXPERT_OVERLAY) == CHECKPOINT_2375
    assert trellismx_files_present(
        CHECKPOINT_2375,
        expected_total_bytes=int(manifest_2375["total_sidecar_bytes"]),
        layers=ROUTED_LAYERS,
    ) is True
    resolved.verify(CHECKPOINT_2375.parent)

    from dataclasses import replace
    from ignition.parameters import PromptLogprobsParameters, VisionParameters

    # 2. Planning on 2x 96 GiB SM120 GPUs selects world_size=2 for both alias and local path.
    plan_params = replace(
        alias_resolved.recipe.parameters,
        max_concurrency=32,
        speculation=None,
        vision=VisionParameters(language_model_only=False),
        prompt_logprobs=PromptLogprobsParameters(enabled=True),
    )
    planned_alias = planning.plan(
        alias_resolved.recipe,
        alias_resolved.checkpoint,
        _sm120_96g_gpus(2),
        selected=None,
        parameters=plan_params,
        reserve_bytes=0,
    )
    assert planned_alias.world_size == 2
    assert planned_alias.fits is True
    assert planned_alias.image_concurrency == 4
    assert planned_alias.page_bytes > 24 << 30

    planned = planning.plan(
        resolved.recipe,
        resolved.checkpoint,
        _sm120_96g_gpus(2),
        selected=None,
        parameters=plan_params,
        reserve_bytes=0,
    )
    assert planned.world_size == 2
    assert planned.fits is True
    assert planned.image_concurrency == 4

    # 3. Release overlay validation across all 168 sidecar headers.
    release = is_trellismx_overlay(CHECKPOINT_2375)
    assert release is not None
    assert release.per_expert is True
    assert release.mtp_layer is None
    assert len(release.files) == 168
    assert release.layers == tuple(range(3, 45))
    assert release.rate_set == ("k2", "p25", "k3", "k4")
    assert release.carrier_root == CHECKPOINT_2375

    # 4. Vision tensor header audit: all 347 model.visual.* BF16 tensors match Glm5NextVisionModel.
    manifest = inspect_indexed_checkpoint(CHECKPOINT_2375)
    loader = DirectWeightLoader(manifest, "cpu")
    assert loader.quantization == {}

    cfg = json.loads((CHECKPOINT_2375 / "config.json").read_text())
    with torch.device("meta"):
        model = Glm5NextForConditionalGeneration(Glm5NextConfig.from_dict(cfg))
    expected_visual = {f"model.visual.{name}": tuple(param.shape) for name, param in model.model.visual.named_parameters()}
    actual_visual = {name: meta for name, meta in manifest.tensors.items() if name.startswith("model.visual.")}
    assert len(expected_visual) == 347
    assert set(actual_visual) == set(expected_visual)
    for name, exp_shape in expected_visual.items():
        assert actual_visual[name].dtype == "BF16"
        assert actual_visual[name].shape == exp_shape

    # 5. Offline chat template and GLM vision frontend preparation succeed.
    template = chat_template_asset(CHECKPOINT_2375)
    assert template["sha256"] == "0b7a669ad2225549584e777ff234c5efec0d7c3fac6753b851ded4f491c4a53a"
    from hyperflare_recipes.components.image_specs import GLM53_IMAGE_SPEC

    generation = json.loads((CHECKPOINT_2375 / "generation_config.json").read_text())
    frontend = prepare_frontend(
        CHECKPOINT_2375,
        eos_token_ids=generation["eos_token_id"],
        image_spec=GLM53_IMAGE_SPEC,
        preprocessor=processor_config_path(CHECKPOINT_2375, release=release),
    )
    assert frontend["image"] == {"glm": {}}


def _populate_per_expert_sidecars(root: Path, total_bytes: int, *, omit: int = 0) -> list[Path]:
    """Create per-expert TP4 sidecars under ``root/sidecars`` summing to ``total_bytes``."""
    expected = sorted(expected_per_expert_sidecars(ROUTED_LAYERS))
    selected = expected[:len(expected) - omit]
    base_size, remainder = divmod(total_bytes, len(selected))
    created: list[Path] = []
    for index, rel in enumerate(selected):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        size = base_size + (1 if index < remainder else 0)
        with open(path, "wb") as handle:
            handle.truncate(size)
        created.append(path)
    return created


def _per_expert_manifest_files(total_bytes: int) -> list[dict[str, object]]:
    """Build the 168-entry overlay manifest ``files`` inventory summing to ``total_bytes``."""
    expected = sorted(expected_per_expert_sidecars(ROUTED_LAYERS))
    base_size, remainder = divmod(total_bytes, len(expected))
    return [
        {"path": rel, "bytes": base_size + (1 if index < remainder else 0)}
        for index, rel in enumerate(expected)
    ]


def test_local_v2_resolution_accounts_for_sidecar_bytes_and_rejects_missing_sidecars(tmp_path):
    """Local v2 resolution verifies the exact 168-file sidecar inventory and total byte size."""
    from ignition.errors import UsageError
    from ignition.registry import resolve as core_resolve

    carrier_bytes = 19_339_524_984
    sidecar_bytes = 91_966_908_114
    root = tmp_path / "v2-release"
    (root / "sidecars").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    (root / "model-00001-of-00001.safetensors").write_bytes(b"x" * 16)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": carrier_bytes},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
    }))
    (root / "trellismx-manifest.json").write_text(json.dumps({
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": sidecar_bytes,
        "files": _per_expert_manifest_files(sidecar_bytes),
    }))

    # A 0-sidecar v2 directory must fail local resolution rather than silently scaling by carrier only.
    with pytest.raises(UsageError, match="total_sidecar_bytes"):
        core_resolve(str(root), recipes=recipes())

    # 1 of 168 files truncated to total_sidecar_bytes must be rejected.
    one_sidecar = root / "sidecars" / "p8-layer-003-tp4-rank-0.safetensors"
    with open(one_sidecar, "wb") as handle:
        handle.truncate(sidecar_bytes)
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is False
    with pytest.raises(UsageError, match="168-file"):
        core_resolve(str(root), recipes=recipes())
    one_sidecar.unlink()

    # 167 of 168 files summing to total_sidecar_bytes must also be rejected.
    created_167 = _populate_per_expert_sidecars(root, sidecar_bytes, omit=1)
    assert len(created_167) == 167
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is False
    with pytest.raises(UsageError, match="168-file"):
        core_resolve(str(root), recipes=recipes())
    for path in created_167:
        path.unlink()

    # All 168 files with wrong total byte count must be rejected.
    created_wrong_total = _populate_per_expert_sidecars(root, sidecar_bytes - 16, omit=0)
    assert len(created_wrong_total) == 168
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is False
    with pytest.raises(UsageError, match="total_sidecar_bytes"):
        core_resolve(str(root), recipes=recipes())
    for path in created_wrong_total:
        path.unlink()

    # All 168 files present with positive sizes summing to total_sidecar_bytes pass.
    created_168 = _populate_per_expert_sidecars(root, sidecar_bytes, omit=0)
    assert len(created_168) == 168
    resolved = core_resolve(str(root), recipes=recipes())
    assert resolved.checkpoint.overlay is TRELLISMX_PER_EXPERT_OVERLAY
    assert resolved.checkpoint.stored_bytes == 111_306_433_098
    assert resolved.checkpoint.device_bytes == 111_306_433_098
    assert resolved.checkpoint.expansion_bytes == 17_826_328_030
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is True
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes - 1, layers=ROUTED_LAYERS) is False

    # A zero-byte sidecar file inside the 168-file set must be rejected even if total bytes match.
    first_size = created_168[0].stat().st_size
    second_size = created_168[1].stat().st_size
    with open(created_168[0], "wb") as handle:
        handle.truncate(0)
    with open(created_168[1], "wb") as handle:
        handle.truncate(first_size + second_size)
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is False

    # Restore positive size, then verify an extra unexpected sidecar file is rejected.
    with open(created_168[0], "wb") as handle:
        handle.truncate(first_size)
    with open(created_168[1], "wb") as handle:
        handle.truncate(second_size)
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is True
    extra = root / "sidecars" / "p8-layer-045-tp4-rank-0.safetensors"
    extra.write_bytes(b"extra")
    assert trellismx_files_present(root, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS) is False
    # Custom layer parameterizations produce exact sidecar inventories for arbitrary models.
    assert len(expected_per_expert_sidecars(range(1, 3), world_size=2)) == 4


def test_remote_hub_v2_resolution_accounts_for_sidecar_bytes_without_local_sidecars(tmp_path, monkeypatch):
    """Remote Hub resolution adds total_sidecar_bytes without misclassifying a matching CWD directory as local."""
    import huggingface_hub
    from ignition.errors import UsageError
    from ignition.registry import resolve as core_resolve

    carrier_bytes = 19_339_524_984
    sidecar_bytes = 91_966_908_114
    hub_snapshot = tmp_path / "models--example--glm53-v2" / "snapshots" / ("b" * 40)
    hub_snapshot.mkdir(parents=True)
    (hub_snapshot / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    (hub_snapshot / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": carrier_bytes},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
    }))
    (hub_snapshot / "trellismx-manifest.json").write_text(json.dumps({
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": sidecar_bytes,
        "files": _per_expert_manifest_files(sidecar_bytes),
    }))

    def fake_hf_hub_download(repo_id, filename, *, revision=None, cache_dir=None):
        del revision, cache_dir
        assert repo_id == "example/glm53-v2"
        target = hub_snapshot / filename
        if not target.is_file():
            raise huggingface_hub.errors.EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)

    # Create a colliding relative directory in CWD matching the remote Hub repo ID.
    cwd = tmp_path / "cwd"
    (cwd / "example" / "glm53-v2").mkdir(parents=True)
    monkeypatch.chdir(cwd)

    # Remote Hub pre-download resolution must succeed without sidecars on disk and include sidecar bytes.
    resolved = core_resolve(f"example/glm53-v2@{'b' * 40}", recipes=recipes())
    assert resolved.checkpoint.repository == "example/glm53-v2"
    assert resolved.checkpoint.overlay is TRELLISMX_PER_EXPERT_OVERLAY
    assert resolved.checkpoint.stored_bytes == 111_306_433_098
    assert resolved.checkpoint.device_bytes == 111_306_433_098
    assert resolved.checkpoint.expansion_bytes == 17_826_328_030

    # Local-directory resolution on the same incomplete metadata directory must still reject missing sidecars.
    with pytest.raises(UsageError, match="total_sidecar_bytes"):
        core_resolve(str(hub_snapshot), recipes=recipes())


def test_v2_inspect_replacement_scales_expansion_bytes_only_by_sidecar_bytes(tmp_path):
    """Carrier byte changes do not alter sidecar-only P8 expansion_bytes; sidecar byte changes scale it."""
    from ignition.registry import resolve as core_resolve

    qualified_sidecar_bytes = 91_966_908_114
    qualified_expansion_bytes = 17_826_328_030
    smaller_carrier_bytes = 10_000_000_000

    root = tmp_path / "v2-smaller-carrier"
    (root / "sidecars").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    (root / "model-00001-of-00001.safetensors").write_bytes(b"x" * 16)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": smaller_carrier_bytes},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
    }))
    (root / "trellismx-manifest.json").write_text(json.dumps({
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": qualified_sidecar_bytes,
        "files": _per_expert_manifest_files(qualified_sidecar_bytes),
    }))
    _populate_per_expert_sidecars(root, qualified_sidecar_bytes, omit=0)

    resolved = core_resolve(str(root), recipes=recipes())
    assert resolved.checkpoint.stored_bytes == smaller_carrier_bytes + qualified_sidecar_bytes
    assert resolved.checkpoint.stored_bytes != 111_306_433_098
    assert resolved.checkpoint.expansion_bytes == qualified_expansion_bytes

    # Changing total_sidecar_bytes scales expansion_bytes by the sidecar byte ratio only.
    half_sidecars = qualified_sidecar_bytes // 2
    root_half = tmp_path / "v2-half-sidecars"
    (root_half / "sidecars").mkdir(parents=True)
    (root_half / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    (root_half / "model-00001-of-00001.safetensors").write_bytes(b"x" * 16)
    (root_half / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": smaller_carrier_bytes},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
    }))
    (root_half / "trellismx-manifest.json").write_text(json.dumps({
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": half_sidecars,
        "files": _per_expert_manifest_files(half_sidecars),
    }))
    _populate_per_expert_sidecars(root_half, half_sidecars, omit=0)
    resolved_half = core_resolve(str(root_half), recipes=recipes())
    assert resolved_half.checkpoint.expansion_bytes == round(
        qualified_expansion_bytes * (half_sidecars / qualified_sidecar_bytes)
    )


def test_v2_inspect_replacement_wraps_manifest_validation_errors_as_usage_error(tmp_path):
    """Malformed v2 manifest fields raise UsageError rather than raw ValueError during CLI resolution."""
    from ignition.errors import UsageError
    from ignition.registry import resolve as core_resolve

    root = tmp_path / "v2-bad-manifest"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"]}))
    (root / "model-00001-of-00001.safetensors").write_bytes(b"x" * 16)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 19_339_524_984},
        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
    }))
    (root / "trellismx-manifest.json").write_text(json.dumps({
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "bogus",
        "total_sidecar_bytes": 91_966_908_114,
        "files": _per_expert_manifest_files(91_966_908_114),
    }))
    with pytest.raises(UsageError, match="scale_storage"):
        core_resolve(str(root), recipes=recipes())


def test_trellismx_allocation_rejects_unsupported_world_sizes():
    """parse_trellismx_allocation restricts manifest allocation world sizes to native TP4 sidecars."""
    from hyperflare_recipes.components.trellismx_release import parse_trellismx_allocation

    assert parse_trellismx_allocation({"allocation": {"3": 4}}) == {3: 4}
    for invalid in (0, -1, 1, 2, 3, 5, 8, True):
        with pytest.raises(ValueError, match="supported world sizes"):
            parse_trellismx_allocation({"allocation": {"3": invalid}})


def test_qualify_driver_selects_v1_v2_and_optional_dflash2_suites(tmp_path, monkeypatch):
    """qualify/glm53_trellismx.py auto-selects v1/v2 suites and exports every required env var."""
    import runpy

    script = Path(__file__).resolve().parents[2] / "qualify" / "glm53_trellismx.py"
    mod = runpy.run_path(str(script))
    select_plan = mod["select_plan"]
    main = mod["main"]

    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    (v1_dir / "trellismx-manifest.json").write_text(json.dumps({"schema": "trellismx.hf-overlay-release.v1"}))
    v1_tests, v1_env = select_plan(v1_dir)
    assert v1_tests == (
        "tests/recipes/test_glm53_trellismx.py",
        "tests/recipes/test_glm53_bf16_carrier.py",
    )
    assert v1_env == {
        "FLARE_TRELLISMX_RELEASE": str(v1_dir.resolve()),
        "FLARE_RUN_CUDA_TESTS": "1",
    }

    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    (v2_dir / "trellismx-manifest.json").write_text(json.dumps({"schema": PER_EXPERT_MANIFEST_SCHEMA}))
    v2_tests, v2_env = select_plan(v2_dir)
    assert v2_tests == (
        "tests/recipes/test_glm53_trellismx_2375_tp2.py",
        "tests/recipes/test_glm53_bf16_carrier.py",
    )
    assert v2_env == {
        "FLARE_TRELLISMX_RELEASE": str(v2_dir.resolve()),
        "FLARE_RUN_CUDA_TESTS": "1",
        "FLARE_GLM53_2375_SNAPSHOT": str(v2_dir.resolve()),
    }

    draft_dir = tmp_path / "dflash2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")
    v2_dflash_tests, v2_dflash_env = select_plan(v2_dir, dflash2_snapshot=draft_dir)
    assert v2_dflash_tests == (
        "tests/recipes/test_glm53_trellismx_2375_tp2.py",
        "tests/recipes/test_glm53_bf16_carrier.py",
        "tests/recipes/test_glm53_dflash2_and_pipelining.py",
    )
    assert v2_dflash_env["FLARE_GLM53_2375_SNAPSHOT"] == str(v2_dir.resolve())
    assert v2_dflash_env["FLARE_GLM53_DFLASH2_SNAPSHOT"] == str(draft_dir.resolve())

    # Reject missing manifest, unknown schema, and invalid --dflash2-snapshot directory.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="trellismx-manifest.json"):
        select_plan(empty_dir)
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "trellismx-manifest.json").write_text(json.dumps({"schema": "other.v9"}))
    with pytest.raises(ValueError, match="unsupported TrellisMX manifest schema"):
        select_plan(bad_dir)
    with pytest.raises(ValueError, match="--dflash2-snapshot"):
        select_plan(v2_dir, dflash2_snapshot=empty_dir)

    # Verify main() populates os.environ and invokes pytest.main with the selected suite.
    seen = {}

    def fake_pytest_main(args, plugins=()):
        seen["args"] = tuple(args)
        seen["env"] = {
            k: os.environ.get(k)
            for k in ("FLARE_TRELLISMX_RELEASE", "FLARE_GLM53_2375_SNAPSHOT",
                      "FLARE_GLM53_DFLASH2_SNAPSHOT", "FLARE_RUN_CUDA_TESTS")
        }
        for plugin in plugins:
            plugin.collected = ("synthetic::test_ok",)
            plugin.passed.add("synthetic::test_ok")
        return 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.delenv("FLARE_TRELLISMX_RELEASE", raising=False)
    monkeypatch.delenv("FLARE_GLM53_2375_SNAPSHOT", raising=False)
    monkeypatch.delenv("FLARE_GLM53_DFLASH2_SNAPSHOT", raising=False)
    monkeypatch.delenv("FLARE_RUN_CUDA_TESTS", raising=False)
    monkeypatch.setattr(pytest, "main", fake_pytest_main)
    rc = main(["--release", str(v2_dir), "--dflash2-snapshot", str(draft_dir)])
    assert rc == 0
    assert seen["args"][-3:] == v2_dflash_tests
    assert seen["env"] == {
        "FLARE_TRELLISMX_RELEASE": str(v2_dir.resolve()),
        "FLARE_GLM53_2375_SNAPSHOT": str(v2_dir.resolve()),
        "FLARE_GLM53_DFLASH2_SNAPSHOT": str(draft_dir.resolve()),
        "FLARE_RUN_CUDA_TESTS": "1",
    }


def test_per_expert_v2_scale_storage_and_csf_encoding_validation():
    """Per-expert manifest and sidecar header gates require closed-set scale_storage and matching csf_encoding."""
    from hyperflare_recipes.recipes.glm53.trellismx import (
        PER_EXPERT_CSF_ENCODINGS,
        PER_EXPERT_SIDECAR_SCHEMA,
        _validate_per_expert_v2_header,
    )

    valid_manifest = {
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 100, "k3": 50, "k4": 38},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": 1024,
    }
    validate_per_expert_trellismx_manifest(valid_manifest)
    validate_per_expert_trellismx_manifest({**valid_manifest, "scale_storage": "plain"})

    for bad_storage in (None, "CSF", "csf_v2", ""):
        broken = dict(valid_manifest)
        if bad_storage is None:
            broken.pop("scale_storage")
        else:
            broken["scale_storage"] = bad_storage
        with pytest.raises(ValueError, match="scale_storage"):
            validate_per_expert_trellismx_manifest(broken)

    for zero_counts in ({"k4": 0}, {"k2": 0, "p25": 0, "k3": 0, "k4": 0}):
        with pytest.raises(ValueError, match="positive integer"):
            validate_per_expert_trellismx_manifest({**valid_manifest, "counts": zero_counts})

    local = GLOBAL_INTERMEDIATE // 4
    h_tiles, l_tiles = HIDDEN_SIZE // 16, local // 16
    valid_meta = {
        "schema": PER_EXPERT_SIDECAR_SCHEMA,
        "law": "procedural-npk",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "layer": "3",
        "rank": "0",
        "tp_size": "4",
        "num_experts": str(NUM_EXPERTS),
        "rate_assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "csf_encoding": next(iter(sorted(PER_EXPERT_CSF_ENCODINGS))),
        "experts_k2": "288",
        "experts_p25": "0",
        "experts_k3": "0",
        "experts_k4": "0",
    }
    valid_tensors = {
        "w13_trellis_k2": ("I16", (2, NUM_EXPERTS, h_tiles, l_tiles, 32)),
        "w2_trellis_k2": ("I16", (NUM_EXPERTS, l_tiles, h_tiles, 32)),
        "expert_rate_u8": ("U8", (NUM_EXPERTS,)),
        "expert_slot_u16": ("U16", (NUM_EXPERTS,)),
        "intermediate_scales_fp16": ("F16", (NUM_EXPERTS, 3 * local)),
        "gate_up_suh_fp16": ("F16", (HIDDEN_SIZE,)),
        "down_svh_fp16": ("F16", (HIDDEN_SIZE,)),
    }

    assert _validate_per_expert_v2_header(
        valid_meta, valid_tensors, layer=3, rank=0,
        expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
    ) == {"k2": 288, "p25": 0, "k3": 0, "k4": 0}
    # Optional local_atom_begin must match the rank's 32-channel slot offset when present.
    assert _validate_per_expert_v2_header(
        {**valid_meta, "rank": "2", "local_atom_begin": "32"}, valid_tensors, layer=3, rank=2,
        expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
    ) == {"k2": 288, "p25": 0, "k3": 0, "k4": 0}
    with pytest.raises(ValueError, match="local_atom_begin"):
        _validate_per_expert_v2_header(
            {**valid_meta, "rank": "2", "local_atom_begin": "0"}, valid_tensors, layer=3, rank=2,
            expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
        )
    plain_meta = {k: v for k, v in valid_meta.items() if k != "csf_encoding"}
    plain_meta["scale_storage"] = "plain"
    assert _validate_per_expert_v2_header(
        plain_meta, valid_tensors, layer=3, rank=0,
        expected_assignment_sha256="a" * 64, expected_scale_storage="plain",
    ) == {"k2": 288, "p25": 0, "k3": 0, "k4": 0}

    # Invalid or missing scale_storage in sidecar metadata is rejected.
    for bad_storage in (None, "CSF", "csf_v2"):
        broken_meta = dict(valid_meta)
        if bad_storage is None:
            broken_meta.pop("scale_storage")
        else:
            broken_meta["scale_storage"] = bad_storage
        with pytest.raises(ValueError, match="unsupported scale_storage"):
            _validate_per_expert_v2_header(
                broken_meta, valid_tensors, layer=3, rank=0,
                expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
            )

    # Manifest vs sidecar scale_storage disagreement is rejected in both directions.
    with pytest.raises(ValueError, match="manifest declares"):
        _validate_per_expert_v2_header(
            plain_meta, valid_tensors, layer=3, rank=0,
            expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
        )
    with pytest.raises(ValueError, match="manifest declares"):
        _validate_per_expert_v2_header(
            valid_meta, valid_tensors, layer=3, rank=0,
            expected_assignment_sha256="a" * 64, expected_scale_storage="plain",
        )

    # Invalid or missing csf_encoding when scale_storage == "csf" is rejected.
    for bad_enc in (None, "ue8m0-row-base-offset1-u16-exceptions.v1", ""):
        broken_meta = dict(valid_meta)
        if bad_enc is None:
            broken_meta.pop("csf_encoding")
        else:
            broken_meta["csf_encoding"] = bad_enc
        with pytest.raises(ValueError, match="unsupported csf_encoding"):
            _validate_per_expert_v2_header(
                broken_meta, valid_tensors, layer=3, rank=0,
                expected_assignment_sha256="a" * 64, expected_scale_storage="csf",
            )


def test_inspect_replacement_validates_optional_manifest_files_field(tmp_path):
    """inspect_replacement accepts absent or consistent manifest['files'] and rejects malformed entries."""
    from dataclasses import replace as dc_replace
    from ignition.errors import UsageError
    from hyperflare_recipes.components.trellismx_release import (
        MANIFEST_NAME,
        PER_EXPERT_MANIFEST_SCHEMA,
        expected_per_expert_sidecars,
    )
    from hyperflare_recipes.recipes.glm53.recipe import (
        _TRELLISMX_PER_EXPERT_CHECKPOINT,
        inspect_replacement,
    )

    expected_paths = sorted(expected_per_expert_sidecars(ROUTED_LAYERS))
    valid_files = [{"path": path, "bytes": 10} for path in expected_paths]
    total_sidecar_bytes = 10 * len(expected_paths)

    base_manifest = {
        "schema": PER_EXPERT_MANIFEST_SCHEMA,
        "counts": {"k2": 100, "p25": 200, "k3": 300, "k4": 400},
        "assignment_sha256": "a" * 64,
        "scale_storage": "csf",
        "total_sidecar_bytes": total_sidecar_bytes,
    }
    carrier_bytes = 5000

    # Absent "files": adds total_sidecar_bytes to carrier stored_bytes.
    d_absent = tmp_path / "absent"
    d_absent.mkdir()
    (d_absent / MANIFEST_NAME).write_text(json.dumps(base_manifest))
    repl = dc_replace(_TRELLISMX_PER_EXPERT_CHECKPOINT, repository="example/repo", stored_bytes=carrier_bytes)
    updated = inspect_replacement(d_absent, repl)
    assert updated is not None
    assert updated.stored_bytes == carrier_bytes + total_sidecar_bytes

    # Valid 168-sidecar "files" summing to total_sidecar_bytes: preserves core-summed stored_bytes without double-counting.
    d_valid = tmp_path / "valid"
    d_valid.mkdir()
    (d_valid / MANIFEST_NAME).write_text(json.dumps({**base_manifest, "files": valid_files}))
    repl_with_files = dc_replace(
        _TRELLISMX_PER_EXPERT_CHECKPOINT,
        repository="example/repo",
        stored_bytes=carrier_bytes + total_sidecar_bytes,
    )
    updated_valid = inspect_replacement(d_valid, repl_with_files)
    assert updated_valid is not None
    assert updated_valid.stored_bytes == carrier_bytes + total_sidecar_bytes

    # Malformed "files" values, incomplete/extra/duplicate paths, or sum mismatch raise UsageError.
    missing_one = valid_files[:-1]
    duplicate_one = [*valid_files[:-1], valid_files[0]]
    duplicate_extra = [*valid_files, valid_files[0]]
    extra_one = [*valid_files, {"path": "sidecars/extra.safetensors", "bytes": 10}]
    wrong_sum = [*valid_files[:-1], {"path": expected_paths[-1], "bytes": 9}]
    bad_path = [*valid_files[:-1], {"path": "../escape.safetensors", "bytes": 10}]
    for idx, bad_files in enumerate((
        None,
        [],
        {},
        ["not-a-dict"],
        [{"path": expected_paths[0], "bytes": True}],
        [{"path": expected_paths[0], "bytes": 0}],
        [{"path": expected_paths[0], "bytes": -5}],
        missing_one,
        duplicate_one,
        duplicate_extra,
        extra_one,
        wrong_sum,
        bad_path,
    )):
        d_bad = tmp_path / f"bad_{idx}"
        d_bad.mkdir()
        (d_bad / MANIFEST_NAME).write_text(json.dumps({**base_manifest, "files": bad_files}))
        with pytest.raises(UsageError):
            inspect_replacement(d_bad, repl_with_files)


def test_v2_read_verified_skips_whole_file_sha256_and_verified_sidecar_uses_memoryview(tmp_path, monkeypatch):
    """v2 _read_verified skips whole-file hashing and _verified_sidecar hashes per-tensor views without .tobytes()."""
    import hashlib
    import struct
    import numpy as np
    from hyperflare_recipes.recipes.glm53 import trellismx as tm

    w13 = np.arange(8, dtype=np.int16).reshape(2, 4)
    suh = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float16)
    w13_bytes = w13.tobytes()
    suh_bytes = suh.tobytes()

    def _write_sidecar(path: Path, *, corrupt_w13: bool = False) -> Path:
        payload_w13 = (bytes([w13_bytes[0] ^ 0xFF]) + w13_bytes[1:]) if corrupt_w13 else w13_bytes
        header = {
            "__metadata__": {
                "schema": tm.PER_EXPERT_SIDECAR_SCHEMA,
                "sha256_w13_trellis_k2": hashlib.sha256(w13_bytes).hexdigest(),
                "sha256_gate_up_suh_fp16": hashlib.sha256(suh_bytes).hexdigest(),
            },
            "w13_trellis_k2": {"dtype": "I16", "shape": [2, 4], "data_offsets": [0, len(payload_w13)]},
            "gate_up_suh_fp16": {
                "dtype": "F16",
                "shape": [4],
                "data_offsets": [len(payload_w13), len(payload_w13) + len(suh_bytes)],
            },
        }
        header_raw = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(header_raw)) + header_raw + payload_w13 + suh_bytes)
        return path

    good_path = _write_sidecar(tmp_path / "good.safetensors")
    good_bytes = good_path.read_bytes()
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    real_sha256 = hashlib.sha256
    sha_inputs: list[object] = []

    def recording_sha256(data=b"", *args, **kwargs):
        sha_inputs.append(data)
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(tm.hashlib, "sha256", recording_sha256)

    # 1. _read_verified skips hashlib.sha256 when entry.sha256 == "" (v2 sidecar).
    v2_entry = TrellisMxSidecar(3, 0, good_path, len(good_bytes), "", "a" * 64)
    assert bytes(tm._read_verified(v2_entry)) == good_bytes
    assert sha_inputs == []

    # 2. _read_verified checks whole-file SHA-256 when entry.sha256 is non-empty (v1 sidecar).
    v1_entry = TrellisMxSidecar(3, 0, good_path, len(good_bytes), good_sha, "a" * 64)
    assert bytes(tm._read_verified(v1_entry)) == good_bytes
    assert len(sha_inputs) == 1
    bad_v1_entry = TrellisMxSidecar(3, 0, good_path, len(good_bytes), "0" * 64, "a" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        tm._read_verified(bad_v1_entry)

    # 3. _verified_sidecar verifies per-tensor sha256_<name> via memoryview without calling .tobytes().
    sha_inputs.clear()

    class _NoToBytesArray(np.ndarray):
        def tobytes(self, *args, **kwargs):
            raise AssertionError("array.tobytes() must not be called when hashing sidecar tensors")

    real_frombuffer = np.frombuffer

    def guarded_frombuffer(*args, **kwargs):
        return real_frombuffer(*args, **kwargs).view(_NoToBytesArray)

    monkeypatch.setattr(np, "frombuffer", guarded_frombuffer)
    monkeypatch.setattr(tm, "_validate_per_expert_v2_header", lambda *args, **kwargs: {"k2": NUM_EXPERTS})

    release = TrellisMxRelease(
        root=tmp_path,
        manifest_sha256="b" * 64,
        layers=(3,),
        world_size=4,
        mtp_layer=None,
        carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=(v2_entry,),
        transform_sha256="a" * 64,
        per_expert=True,
        rate_set=("k2",),
        achieved_bits=2.375,
        carrier_at_root=True,
    )
    assert release.runtime_world_sizes == (2, 4)
    v1_release = TrellisMxRelease(
        root=tmp_path,
        manifest_sha256="b" * 64,
        layers=(3,),
        world_size=4,
        mtp_layer=45,
        carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=(v1_entry,),
        transform_sha256="a" * 64,
        per_expert=False,
    )
    assert v1_release.runtime_world_sizes == (4,)

    _, _, arrays = tm._verified_sidecar(release, 3, 0)
    assert len(sha_inputs) == 2
    assert all(isinstance(arg, memoryview) for arg in sha_inputs)
    assert np.array_equal(arrays["w13_trellis_k2"], w13)
    assert np.array_equal(arrays["gate_up_suh_fp16"], suh)

    # Corrupted payload fails per-tensor SHA-256 verification.
    bad_path = _write_sidecar(tmp_path / "bad.safetensors", corrupt_w13=True)
    bad_entry = TrellisMxSidecar(3, 0, bad_path, bad_path.stat().st_size, "", "a" * 64)
    bad_release = TrellisMxRelease(
        root=tmp_path,
        manifest_sha256="b" * 64,
        layers=(3,),
        world_size=4,
        mtp_layer=None,
        carrier_repository="zai-org/GLM-5.3-Flash-BF16",
        carrier_revision="a6c167b62691b2bac901344b65cb651a70f53e43",
        files=(bad_entry,),
        transform_sha256="a" * 64,
        per_expert=True,
        rate_set=("k2",),
        achieved_bits=2.375,
        carrier_at_root=True,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tm._verified_sidecar(bad_release, 3, 0)
