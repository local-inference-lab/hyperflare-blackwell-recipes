# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, planning, parameter, model-tree, pool, and contract tests for GLM-5.4 (`glm54`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from google.protobuf import json_format
import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import CapacityError, UsageError
from ignition.preparation import contract as ignition_contract
from ignition.preparation import rebuild_manifest
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.glm54 import contract as glm54_contract
from hyperflare_recipes.recipes.glm54.model import (
    Glm54Config,
    Glm54TextConfig,
    Glm54VisionConfig,
    create_model_tree,
    indexer_owner_layer,
    is_full_indexer_layer,
)
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, page_bytes, swa_slot_bytes
from hyperflare_recipes.recipes.glm54.recipe import (
    RECIPE,
    Glm54Parameters,
    _EMBED_BYTES,
    _OFFLOADED_EXPERT_BYTES,
    _VISION_INPUT_BYTES,
    _VISION_SLOT_BYTES,
    _VISION_TOTAL_BYTES,
    _nvfp4_draft_head_bytes,
)
from hyperflare_recipes.recipes.glm54.state import LAST_MROPE_POSITION_REGION, continuation_layout
from hyperflare_recipes.recipes.glm54.vision import (
    VisionMetadata,
    VisionScratch,
    compute_mrope_axes,
    compute_mrope_positions,
)
from hyperflare_recipes.recipes.glm54.vision_state import PATCH_CAPACITIES, VisionInputs

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
MIB = 1 << 20
SM120_96G_BYTES = int(95.59 * GIB)


def _find_cached_hub(model) -> Path | None:
    candidates: list[Path] = []
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        candidates.append(Path(env_hub))
    if env_home := os.environ.get("HF_HOME"):
        candidates.append(Path(env_home) / "hub")
    candidates.extend((Path("/data/cache/huggingface/hub"), Path.home() / ".cache/huggingface/hub"))
    for root in candidates:
        if model.cached(root):
            return root
    return None


def _gpu(index: int, free_bytes: int, capability: tuple[int, int] = (12, 0), *, total_bytes: int | None = None):
    total = free_bytes if total_bytes is None else total_bytes
    name = "NVIDIA B300" if capability == (10, 3) else "NVIDIA RTX PRO 6000 Blackwell"
    return planning.Gpu(index, name, f"GPU-{index:04d}", total, free_bytes, capability)


def _resolve_cli(argv: list[str], *, configuration: Configuration | None = None):
    model = resolve("glm-5.4-nvfp4")
    args = parse_args(argv, recipes=recipes())
    return preparation.resolve_parameters(model, args, configuration)


# ---------------------------------------------------------------------------
# Registration, lazy import, and checkpoint declaration
# ---------------------------------------------------------------------------


def test_glm54_registration_aliases_and_lazy_import():
    assert "glm-5.4-nvfp4" in aliases()
    model = resolve("glm-5.4-nvfp4")
    assert model.recipe is RECIPE
    assert model.recipe.name == "glm54"
    assert model.recipe.served_model_name == "GLM-5.4"
    ckpt = model.checkpoint
    assert ckpt.repository == "RadixArk/GLM-5.4-NVFP4"
    assert ckpt.revision == "846b0582a7c70ddbfc435c6f4a974833139c2c97"
    assert ckpt.architecture == "GlmLoopForConditionalGeneration"
    assert resolve(ckpt.repository).checkpoint is ckpt
    assert resolve(f"{ckpt.repository}@{ckpt.revision}").checkpoint is ckpt
    assert RECIPE.context == 1_048_576
    assert RECIPE.page_tokens == 64
    assert RECIPE.tensor_parallel == (4, 8)
    assert RECIPE.b12x_environment == {"B12X_W4A16_A4_PREFILL": "1"}
    assert RECIPE.sampling_defaults.as_dict() == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "seed": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

    # Importing the recipe declaration must not pull PyTorch or serving libraries.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import hyperflare_recipes.recipes.glm54 as pkg;"
            " from hyperflare_recipes.recipes.glm54.recipe import RECIPE;"
            " assert RECIPE.name == 'glm54';"
            " assert not {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml'} & set(sys.modules)",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_glm54_dcp_validation_stays_torch_free():
    """Validating --dcp topology admission must not import torch or triton."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;"
            " from types import SimpleNamespace;"
            " from ignition.parameters import ParameterContext;"
            " from hyperflare_recipes.recipes.glm54.recipe import Glm54Parameters;"
            " ctx = ParameterContext("
            "   world_size=4,"
            "   gpus=(SimpleNamespace(capability=(12, 0)),) * 4,"
            "   explicit_flags=frozenset({'--dcp'}),"
            " );"
            " Glm54Parameters(dcp=True).validate(ctx);"
            " assert not {'torch', 'triton'} & set(sys.modules), sorted({'torch', 'triton'} & set(sys.modules))",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_glm54_cached_checkpoint_bytes_match_declaration():
    model = resolve("glm-5.4-nvfp4")
    hub = _find_cached_hub(model)
    if hub is None:
        pytest.skip("RadixArk/GLM-5.4-NVFP4 is not cached locally")
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    tensors = inspect_indexed_checkpoint(model.snapshot(hub)).tensors
    ckpt = model.checkpoint
    assert ckpt.stored_bytes == sum(t.nbytes for t in tensors.values())
    assert ckpt.device_bytes == ckpt.stored_bytes
    assert ckpt.draft_bytes == sum(
        t.nbytes for name, t in tensors.items() if name.startswith("model.language_model.layers.78.")
    )
    assert _OFFLOADED_EXPERT_BYTES == sum(
        t.nbytes
        for name, t in tensors.items()
        if ".mlp.experts." in name
        and not name.startswith("model.language_model.layers.78.")
        and (name.endswith(".weight") or name.endswith(".weight_scale"))
    )
    assert _VISION_TOTAL_BYTES == sum(
        t.nbytes for name, t in tensors.items() if name.startswith("model.visual.")
    )


# ---------------------------------------------------------------------------
# Planner behavior across SM120 95.6 GiB (TP4 offload / TP8 resident) and 180 GiB TP4
# ---------------------------------------------------------------------------


def test_planner_rejects_tp4_resident_on_95g_sm120_and_accepts_offload():
    model = resolve("glm-5.4-nvfp4")
    gpus_4x96 = tuple(_gpu(i, SM120_96G_BYTES, (12, 0), total_bytes=96 * GIB) for i in range(4))

    resident_fit = planning.fit(model.recipe, model.checkpoint, gpus_4x96, parameters=model.recipe.parameters, reserve_bytes=0)
    assert not resident_fit.fits
    assert 100.5 * GIB < resident_fit.weights_bytes < 101.5 * GIB

    with pytest.raises(CapacityError) as exc_info:
        planning.plan(model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=model.recipe.parameters, reserve_bytes=0)
    assert "--enable-offload --offload-only" in str(exc_info.value)

    # TP4 with --enable-offload fits comfortably on 4x 95.59 GiB SM120.
    offload_params = _resolve_cli(["debug-serve", "glm-5.4-nvfp4", "--enable-offload"])
    assert offload_params.tiered_moe_offload.enabled is True
    assert offload_params.tiered_moe_offload.resolved_predictor_mode(world_size=4) == "none"
    offload_plan = planning.plan(
        model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=offload_params, reserve_bytes=0
    )
    assert offload_plan.fits
    assert offload_plan.world_size == 4
    assert 10.0 * GIB < offload_plan.weights_bytes < 11.0 * GIB

    # --language-model-only omits the replicated BF16 vision encoder (1.22 GiB) and vision arenas.
    lm_offload_params = _resolve_cli(
        ["export", "glm-5.4-nvfp4", "--enable-offload", "--offload-only", "--language-model-only"]
    )
    lm_offload_plan = planning.plan(
        model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=lm_offload_params, reserve_bytes=0
    )
    assert lm_offload_plan.fits
    assert offload_plan.weights_bytes - lm_offload_plan.weights_bytes == _VISION_TOTAL_BYTES
    assert offload_plan.costs.vision_bytes == _VISION_INPUT_BYTES
    assert offload_plan.costs.vision_slot_bytes == _VISION_SLOT_BYTES
    assert (
        offload_plan.fixed_bytes - lm_offload_plan.fixed_bytes
        == _VISION_TOTAL_BYTES + _VISION_INPUT_BYTES + 4 * _VISION_SLOT_BYTES
    )

    # Export with --enable-offload --offload-only also fits on 4x 95.59 GiB SM120.
    export_offload = _resolve_cli(["export", "glm-5.4-nvfp4", "--enable-offload", "--offload-only"])
    export_plan = planning.plan(
        model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=export_offload, reserve_bytes=0
    )
    assert export_plan.fits
    assert export_plan.weights_bytes == offload_plan.weights_bytes


def test_planner_accepts_tp8_resident_on_95g_sm120_and_tp4_resident_on_180g():
    model = resolve("glm-5.4-nvfp4")

    # 8x 95.59 GiB SM120: auto-selection skips TP4 (does not fit) and lands on TP8 resident.
    gpus_8x96 = tuple(_gpu(i, SM120_96G_BYTES, (12, 0), total_bytes=96 * GIB) for i in range(8))
    tp8_plan = planning.plan(model.recipe, model.checkpoint, gpus_8x96, parameters=model.recipe.parameters, reserve_bytes=0)
    assert tp8_plan.fits
    assert tp8_plan.world_size == 8
    assert 52.5 * GIB < tp8_plan.weights_bytes < 53.5 * GIB
    assert tp8_plan.page_tokens == 64

    # 4x 180 GiB SM120 and 4x 180 GiB SM103 both accept TP4 resident.
    for capability in ((12, 0), (10, 3)):
        gpus_4x180 = tuple(_gpu(i, 180 * GIB, capability) for i in range(4))
        tp4_plan = planning.plan(
            model.recipe, model.checkpoint, gpus_4x180, parameters=model.recipe.parameters, reserve_bytes=0
        )
        assert tp4_plan.fits
        assert tp4_plan.world_size == 4
        assert tp4_plan.page_tokens == 64


# ---------------------------------------------------------------------------
# Glm54Parameters CLI parsing, validation, weight/cost adjustments, serialization
# ---------------------------------------------------------------------------


def test_glm54_parameters_cli_resolution_and_validation(tmp_path):
    model = resolve("glm-5.4-nvfp4")
    config_path = tmp_path / "flare.toml"
    config_path.write_text("")
    configuration = Configuration.load(config_path)

    defaults = _resolve_cli(["export", "glm-5.4-nvfp4"], configuration=configuration)
    assert isinstance(defaults, Glm54Parameters)
    assert defaults.online_mxfp8.enabled is True
    assert defaults.compress_expert_scales is True
    assert defaults.draft_expert_quantization == "nvfp4_w4a16"
    assert defaults.draft_projection_quantization == "nvfp4"
    assert defaults.draft_quantization.draft_head_quantization == "nvfp4"
    assert defaults.host_embedding is False
    assert defaults.paged_swa is False
    assert defaults.stream_overlap.enabled is True

    overridden = _resolve_cli(
        [
            "export",
            "glm-5.4-nvfp4",
            "--no-online-mxfp8",
            "--no-compress-expert-scales",
            "--draft-expert-quantization",
            "bf16",
            "--draft-projection-quantization",
            "mxfp8",
            "--draft-head-quantization",
            "bf16",
            "--host-embedding",
            "--paged-swa",
            "--no-stream-overlap",
        ],
        configuration=configuration,
    )
    assert overridden.online_mxfp8.enabled is False
    assert overridden.compress_expert_scales is False
    assert overridden.draft_expert_quantization == "bf16"
    assert overridden.draft_projection_quantization == "mxfp8"
    assert overridden.draft_quantization.draft_head_quantization == "bf16"
    assert overridden.host_embedding is True
    assert overridden.paged_swa is True
    assert overridden.stream_overlap.enabled is False

    # --no-mtp clears draft quantization and rejects explicit draft flags.
    no_mtp = _resolve_cli(["export", "glm-5.4-nvfp4", "--no-mtp"], configuration=configuration)
    assert no_mtp.speculation is None
    assert no_mtp.draft_expert_quantization is None
    assert no_mtp.draft_projection_quantization is None
    assert no_mtp.draft_quantization.draft_head_quantization is None

    for flag_pair in (
        ("--draft-expert-quantization", "bf16"),
        ("--draft-projection-quantization", "bf16"),
        ("--draft-head-quantization", "bf16"),
    ):
        with pytest.raises(UsageError, match="disables speculation"):
            _resolve_cli(["export", "glm-5.4-nvfp4", "--no-mtp", *flag_pair], configuration=configuration)
        with pytest.raises(UsageError, match="positive learned draft depth"):
            _resolve_cli(["export", "glm-5.4-nvfp4", "--mtp-draft-tokens", "0", *flag_pair], configuration=configuration)

    # --mtp-draft-tokens 0 without explicit draft flags validates cleanly.
    depth_zero = _resolve_cli(["export", "glm-5.4-nvfp4", "--mtp-draft-tokens", "0"], configuration=configuration)
    assert depth_zero.speculation is not None and depth_zero.speculation.draft_tokens == 0

    # Explicit --compress-expert-scales is rejected on SM103; implicit default falls back cleanly.
    sm103_gpus = tuple(_gpu(i, 180 * GIB, (10, 3)) for i in range(4))
    explicit_csf = _resolve_cli(["export", "glm-5.4-nvfp4", "--compress-expert-scales"], configuration=configuration)
    with pytest.raises(UsageError, match="SM120/SM121"):
        planning.plan(
            model.recipe,
            model.checkpoint,
            sm103_gpus,
            selected=(0, 1, 2, 3),
            parameters=explicit_csf,
            explicit_flags=frozenset({"--compress-expert-scales"}),
            reserve_bytes=0,
        )

    # Direct constructor type and choice checks.
    with pytest.raises(TypeError, match="compress_expert_scales"):
        Glm54Parameters(compress_expert_scales="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="draft_expert_quantization"):
        Glm54Parameters(draft_expert_quantization="fp8")
    with pytest.raises(ValueError, match="draft_projection_quantization"):
        Glm54Parameters(draft_projection_quantization="fp8")
    with pytest.raises(TypeError, match="host_embedding"):
        Glm54Parameters(host_embedding=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="paged_swa"):
        Glm54Parameters(paged_swa=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("world_size", [4, 8])
def test_glm54_adjust_weights_bytes_tracks_every_diet_component(world_size):
    ckpt = RECIPE.checkpoints[0]
    base = RECIPE.parameters

    diet_dev = RECIPE.weights_bytes(ckpt, world_size, base)
    diet_host = RECIPE.weights_bytes(ckpt, world_size, replace(base, host_embedding=True))
    assert diet_dev - diet_host == _EMBED_BYTES

    no_mxfp8 = RECIPE.weights_bytes(ckpt, world_size, replace(base, online_mxfp8=replace(base.online_mxfp8, enabled=False)))
    assert no_mxfp8 > diet_dev

    no_csf = RECIPE.weights_bytes(ckpt, world_size, replace(base, compress_expert_scales=False))
    assert no_csf > diet_dev

    bf16_draft_experts = RECIPE.weights_bytes(ckpt, world_size, replace(base, draft_expert_quantization="bf16"))
    assert bf16_draft_experts > diet_dev

    bf16_draft_proj = RECIPE.weights_bytes(ckpt, world_size, replace(base, draft_projection_quantization="bf16"))
    assert bf16_draft_proj > diet_dev

    bf16_draft_head = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(base, draft_quantization=replace(base.draft_quantization, draft_head_quantization="bf16")),
    )
    assert diet_dev - bf16_draft_head == _nvfp4_draft_head_bytes(world_size)

    no_mtp = RECIPE.weights_bytes(ckpt, world_size, base.without_speculation())
    assert no_mtp < diet_dev

    offload = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True, offload_only=True)),
    )
    assert offload < diet_dev // 4

    lm_only = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(base, vision=replace(base.vision, language_model_only=True)),
    )
    assert diet_dev - lm_only == _VISION_TOTAL_BYTES

    no_mxfp8_lm_only = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(
            base,
            online_mxfp8=replace(base.online_mxfp8, enabled=False),
            vision=replace(base.vision, language_model_only=True),
        ),
    )
    assert no_mxfp8 - no_mxfp8_lm_only == _VISION_TOTAL_BYTES


def test_glm54_manifest_reproduction_and_to_dict(monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    model = resolve("glm-5.4-nvfp4")
    gpus = tuple(_gpu(i, 180 * GIB, (12, 0)) for i in range(4))

    # Default parameters
    default_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=model.recipe.parameters, reserve_bytes=0)
    default_dict = default_plan.to_dict()
    assert default_dict["online_mxfp8"] is True
    assert default_dict["compress_expert_scales"] is True
    assert default_dict["host_embedding"] is False
    assert default_dict["paged_swa"] is False
    assert default_dict["speculation"]["draft_head_quantization"] == "nvfp4"
    assert default_dict["speculation"]["draft_expert_quantization"] == "nvfp4_w4a16"
    assert default_dict["speculation"]["draft_projection_quantization"] == "nvfp4"

    manifest_dict = rebuild_manifest.from_plan(SimpleNamespace(directory=None), default_plan, compiled_forwards=True)
    encoded = json_format.ParseDict(manifest_dict, proto.PreparationManifest())
    decoded = proto.PreparationManifest.FromString(encoded.SerializeToString())
    manifest_keys = {entry.key for entry in decoded.parameters}
    assert {
        "online_mxfp8",
        "compress_expert_scales",
        "host_embedding",
        "paged_swa",
        "speculation.draft_head_quantization",
        "speculation.draft_expert_quantization",
        "speculation.draft_projection_quantization",
    } <= manifest_keys

    # Non-default parameters reproduce cleanly and round-trip through from_manifest.
    custom_params = _resolve_cli(
        [
            "export",
            "glm-5.4-nvfp4",
            "--no-online-mxfp8",
            "--no-compress-expert-scales",
            "--draft-expert-quantization",
            "bf16",
            "--draft-projection-quantization",
            "mxfp8",
            "--draft-head-quantization",
            "bf16",
            "--host-embedding",
            "--paged-swa",
        ]
    )
    custom_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=custom_params, reserve_bytes=0)
    repro = custom_plan.parameters.reproduction_args(custom_plan.parameter_context)
    assert "--no-online-mxfp8" in repro
    assert "--no-compress-expert-scales" in repro
    assert "--host-embedding" in repro
    assert "--paged-swa" in repro
    assert "--draft-expert-quantization" in repro and "bf16" in repro
    assert "--draft-projection-quantization" in repro and "mxfp8" in repro
    assert "--draft-head-quantization" in repro

    raw_manifest = {
        k: v
        for k, _, v in custom_plan.parameters.manifest_parameters(custom_plan.parameter_context)
    }
    hydrated = model.recipe.parameters.from_manifest(raw_manifest)
    assert hydrated.online_mxfp8.enabled is False
    assert hydrated.compress_expert_scales is False
    assert hydrated.host_embedding is True
    assert hydrated.paged_swa is True
    assert hydrated.draft_expert_quantization == "bf16"
    assert hydrated.draft_projection_quantization == "mxfp8"
    assert hydrated.draft_quantization.draft_head_quantization == "bf16"

    # --no-mtp omits draft quantization entries from manifest, reproduction_args, and to_dict.
    no_mtp_params = model.recipe.parameters.without_speculation()
    no_mtp_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=no_mtp_params, reserve_bytes=0)
    no_mtp_ctx = no_mtp_plan.parameter_context
    no_mtp_keys = {k for k, _, _ in no_mtp_params.manifest_parameters(no_mtp_ctx)}
    assert "speculation.draft_head_quantization" not in no_mtp_keys
    assert "speculation.draft_expert_quantization" not in no_mtp_keys
    assert "speculation.draft_projection_quantization" not in no_mtp_keys
    no_mtp_repro = no_mtp_params.reproduction_args(no_mtp_ctx)
    assert "--no-mtp" in no_mtp_repro
    assert "--draft-expert-quantization" not in no_mtp_repro
    assert "--draft-projection-quantization" not in no_mtp_repro
    assert "--draft-head-quantization" not in no_mtp_repro
    assert no_mtp_plan.to_dict()["speculation"] is None


# ---------------------------------------------------------------------------
# Glm54Config and create_model_tree validation
# ---------------------------------------------------------------------------


def test_glm54_config_and_model_tree_invariants(tmp_path):
    import hyperflare_recipes.recipes.glm54 as glm54_pkg

    cfg = Glm54Config(text_config=Glm54TextConfig())
    text = cfg.text_config
    assert text.loop_prelude_layers + text.loop_layers + text.loop_coda_layers == text.num_hidden_layers == 78
    assert text.effective_num_hidden_layers == 106
    assert text.mrope_section == (8, 12, 12)
    assert sum(text.mrope_section) * 2 == text.qk_rope_head_dim == 64

    full_layers = text.full_indexer_layers
    assert len(full_layers) == 21
    assert full_layers == (0, 1, 2, *range(6, 78, 4))
    shared_layers = tuple(i for i in range(78) if i not in full_layers)
    assert len(shared_layers) == 57
    for idx in shared_layers:
        owner = indexer_owner_layer(cfg, idx)
        assert owner < idx and is_full_indexer_layer(cfg, owner)
    assert is_full_indexer_layer(cfg, 78)

    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    assert glm54_pkg.create_model_tree is create_model_tree
    tree = create_model_tree(tmp_path)
    lm = tree.model.language_model
    assert len(lm.layers) == 78
    assert len(lm.loop_damp_gates) == 2
    for gate in lm.loop_damp_gates:
        assert tuple(gate.weight.shape) == (1, 6144)
        assert tuple(gate.bias.shape) == (1,)
    assert sum(layer.self_attn.indexer is not None for layer in lm.layers) == 21
    assert sum(layer.is_moe for layer in lm.layers) == 75

    # Invalid configuration invariants fail closed.
    with pytest.raises(ValueError, match="num_hidden_layers"):
        Glm54TextConfig(loop_prelude_layers=20, loop_layers=28, loop_coda_layers=24)
    with pytest.raises(ValueError, match="loop_cycles"):
        Glm54TextConfig(loop_cycles=1)
    with pytest.raises(ValueError, match="mrope_section"):
        Glm54TextConfig(
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 8_000_000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [8, 8, 8],
            }
        )
    with pytest.raises(ValueError, match="layer 0"):
        Glm54TextConfig(indexer_types=("shared",) + ("full",) * 77)


# ---------------------------------------------------------------------------
# Continuation layout, ContinuationPool, codec encodings, and Helios contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("paged_swa", [False, True])
def test_glm54_rank_costs_match_continuation_layout_and_page_bytes(world_size, mtp, paged_swa):
    from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig

    cfg = Glm54Config(text_config=Glm54TextConfig())
    params = replace(
        RECIPE.parameters if mtp else RECIPE.parameters.without_speculation(),
        paged_swa=paged_swa,
    )
    gpus = tuple(_gpu(i, 180 * GIB, (12, 0)) for i in range(world_size))
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], gpus, parameters=params, reserve_bytes=0)
    prep = PreparationConfig(parameters=params, devices=tuple(range(world_size)))

    assert plan.page_tokens == prep.page_tokens == 64

    layout = continuation_layout(
        cfg,
        page_tokens=plan.page_tokens,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    expected_page_bytes = page_bytes(
        cfg,
        page_tokens=plan.page_tokens,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    assert plan.costs.state_row_bytes == layout.row_bytes
    assert plan.costs.page_bytes == expected_page_bytes
    assert swa_slot_bytes(cfg) == 2_351_104


def test_glm54_checkpoint_encoding():
    latent_enc = glm54_contract.checkpoint_encoding("cache.0.latent", torch.uint8, (4, 64, 656))
    expected_latent = getattr(ignition_contract.CodecEncoding, "LATENT_656", ignition_contract.CodecEncoding.BYTES)
    assert latent_enc == expected_latent
    assert (
        glm54_contract.checkpoint_encoding("layer0.latent_page", torch.uint8, (64, 656)) == expected_latent
    )
    assert (
        glm54_contract.checkpoint_encoding("layer26.loop1.latent", torch.uint8, (128, 656)) == expected_latent
    )
    assert (
        glm54_contract.checkpoint_encoding("cache.0.index", torch.uint8, (4, 64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )
    assert (
        glm54_contract.checkpoint_encoding("layer0.index_page", torch.uint8, (64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )
    assert (
        glm54_contract.checkpoint_encoding("last_hidden", torch.bfloat16, (6144,))
        == ignition_contract.default_field_encoding("last_hidden", torch.bfloat16, (6144,))
    )


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("paged_swa", [False, True])
def test_glm54_pool_history_regions_and_helios_contract(mtp, paged_swa):
    cfg = Glm54Config(text_config=Glm54TextConfig())
    pt = 64
    pool = ContinuationPool.allocate(
        cfg,
        slots=5,
        pages=4,
        device="meta",
        page_tokens=pt,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    assert len(pool.decoder.layers) == 78
    assert len(pool.decoder.loop_layers) == 28
    assert len(pool.decoder.full_indexer_layers) == 21
    assert (pool.draft is not None) is mtp

    # Ring-mode cycle-1 SWA caches are strided views directly into state_pool spanning all rows.
    first_loop = pool.loop_layer(26)
    if paged_swa:
        assert tuple(first_loop.cache.shape) == (4, 64, 656)
        assert first_loop.cache.is_contiguous()
    else:
        assert tuple(first_loop.cache.shape) == (5, 128, 656)
        assert tuple(first_loop.cache.stride()) == (pool.layout.row_bytes, 656, 1)

    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((5,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
    }
    if mtp:
        buffers["draft_page_tables"] = torch.empty((4, 16), dtype=torch.int32, device="meta")

    regions = pool.history_regions(buffers, replicated=True)
    expected_count = (129 if mtp else 127) if paged_swa else (101 if mtp else 99)
    assert len(regions) == expected_count

    loop_regions = [r for r in regions if ".loop1.latent" in r["storage"]["buffer"]]
    full_latent_regions = [
        r
        for r in regions
        if r["storage"]["buffer"].endswith(".latent") and ".loop1.latent" not in r["storage"]["buffer"]
    ]
    index_regions = [r for r in regions if r["storage"]["buffer"].endswith(".index")]

    assert len(loop_regions) == (28 if paged_swa else 0)
    assert len(full_latent_regions) == (79 if mtp else 78)
    assert len(index_regions) == (22 if mtp else 21)

    for r in full_latent_regions + index_regions + loop_regions:
        assert r["kind"] == proto.PAGED_LATENT
        assert r["window_tokens"] == 0
        assert r["tokens_per_record"] == 1
        assert r["replicated"] is True

    # Verify full Helios ModelContract assembly passes Protobuf schema validation.
    signatures = {
        "decode1": GraphSignature(
            kind="decode",
            batch_capacity=1,
            token_capacity=1,
            inputs=("request_state_rows", "row_slot_ids", "row_generations", "live_rows"),
        ),
    }
    model_contract = glm54_contract.prepare(
        signatures,
        buffers,
        pool,
        page_tokens=pt,
        draft_lag=1 if mtp else None,
        rows=1,
        regions=regions,
    )
    parsed = json_format.ParseDict(model_contract, proto.ModelContract())
    assert parsed.vocabulary == 154_880
    assert parsed.cache.page_tokens == pt
    assert len(parsed.cache.regions) == 1 + expected_count
    assert len(parsed.cache.page_tables) == (2 if mtp else 1)
    assert len(parsed.cache.codec_layout.fields) > 0
    assert parsed.frontend.position_dimensions == 0
    assert parsed.vision.feature_slots == 0
    assert list(parsed.vision.patch_capacities) == []


def test_glm54_chat_template_annotation_patch(tmp_path):
    """GLM-5.4 chat template annotation validates exact digests and inserts six message marks."""
    import hashlib
    import json
    from pathlib import Path
    from hyperflare_recipes.recipes.glm54.frontend import ASSETS, chat_template_asset

    patch_path = ASSETS / "chat_template.patch.json"
    patch = json.loads(patch_path.read_text())
    assert patch["source"]["repository"] == "RadixArk/GLM-5.4-NVFP4"
    assert len(patch["insertions"]) == 6
    assert patch["insertions"] == sorted(patch["insertions"])

    # Mismatched bytes are rejected.
    (tmp_path / "chat_template.jinja").write_bytes(b"invalid template")
    with pytest.raises(ValueError, match="does not match"):
        chat_template_asset(tmp_path)

    # When the pinned snapshot is present in the local Hugging Face cache, verify round-trip.
    for hub_root in (
        Path("/data/cache/huggingface/hub"),
        Path.home() / ".cache/huggingface/hub",
    ):
        candidate = (
            hub_root
            / "models--RadixArk--GLM-5.4-NVFP4"
            / "snapshots"
            / patch["source"]["revision"]
            / "chat_template.jinja"
        )
        if candidate.is_file():
            raw = candidate.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == patch["source_sha256"]
            asset = chat_template_asset(candidate.parent)
            assert asset["sha256"] == patch["result_sha256"]
            assert asset["text"].count("{%- mark -%}") == 6
            assert asset["text"].replace("{%- mark -%}", "").encode("utf-8") == raw
            break


# ---------------------------------------------------------------------------
# Multimodal vision config, MRoPE indexing, Helios contract, and frontend
# ---------------------------------------------------------------------------


def test_glm54_vision_config_tree_and_geometry(tmp_path):
    cfg = Glm54Config()
    vis = cfg.vision_config
    assert vis.model_type == "glm_loop_vision"
    assert vis.depth == 24
    assert vis.hidden_size == 1024
    assert vis.intermediate_size == 4096
    assert vis.num_heads == 16
    assert vis.head_dim == 64
    assert vis.out_hidden_size == 6144
    assert vis.projection_intermediate_size == 10240
    assert vis.rms_norm_eps == 1e-5
    assert vis.swiglu_limit is None

    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    tree = create_model_tree(tmp_path)
    visual = tree.model.visual
    assert len(visual.blocks) == 24
    assert visual.post_layernorm.variance_epsilon == 1e-5
    assert visual.merger.post_projection_norm.eps == 1e-5
    for block in visual.blocks:
        assert block.norm1.variance_epsilon == 1e-5
        assert block.norm2.variance_epsilon == 1e-5
        assert block.attn.q_norm.variance_epsilon == 1e-5
        assert block.attn.k_norm.variance_epsilon == 1e-5
    assert len(list(visual.named_parameters())) == 347

    meta = VisionMetadata.allocate(256, 2, "cpu")
    scratch = VisionScratch.allocate(1024, "cpu").rows(256)
    assert meta.position_ids.shape == (256, 2)
    assert meta.cu_seqlens.shape == (3,)
    assert scratch.patches.shape == (256, 1176)
    assert scratch.output.shape == (64, 6144)
    with pytest.raises(ValueError):
        scratch.rows(255)
    with pytest.raises(ValueError):
        Glm54VisionConfig(model_type="glm5_next_vision")
    with pytest.raises(ValueError):
        Glm54Config(vision_config=Glm54VisionConfig(out_hidden_size=4096))


def test_glm54_mrope_positions_image_and_video():
    axes = compute_mrope_axes((8, 12, 12))
    assert tuple(axes.shape) == (32,)
    assert int((axes == 0).sum()) == 8
    assert int((axes == 1).sum()) == 12
    assert int((axes == 2).sum()) == 12
    # First 24 pairs interleave (T, H, W) cyclically; remaining 8 advance from (pair % 3) skipping exhausted T.
    assert axes[:24].tolist() == [0, 1, 2] * 8
    assert axes[24:].tolist() == [1, 1, 2, 1, 1, 2, 2, 2]

    # Single image (T=1, H=4, W=6 -> 2x3 = 6 merged tokens) surrounded by text.
    img_id, vid_id = 154854, 154855
    seq_img = torch.tensor([10, 11, img_id, img_id, img_id, img_id, img_id, img_id, 12], dtype=torch.long)
    pos_img, delta_img = compute_mrope_positions(
        seq_img,
        image_grid_thw=torch.tensor([[1, 4, 6]], dtype=torch.long),
    )
    assert tuple(pos_img.shape) == (3, 9)
    # Text [0, 1], image starts at 2 (h in 2..3, w in 2..4, max span 3 -> next text at 5).
    assert pos_img[:, 0].tolist() == [0, 0, 0]
    assert pos_img[:, 1].tolist() == [1, 1, 1]
    assert pos_img[:, 2:8].tolist() == [
        [2, 2, 2, 2, 2, 2],
        [2, 2, 2, 3, 3, 3],
        [2, 3, 4, 2, 3, 4],
    ]
    assert pos_img[:, 8].tolist() == [5, 5, 5]
    assert delta_img.item() == 6 - 9

    # Timestamped 2-chunk video (T=2, H=4, W=4 -> two 2x2=4-token spans separated by timestamp tokens).
    seq_vid = torch.tensor(
        [
            10,
            154830, vid_id, vid_id, vid_id, vid_id, 154831, 90,
            154830, vid_id, vid_id, vid_id, vid_id, 154831, 91,
            12,
        ],
        dtype=torch.long,
    )
    pos_vid, delta_vid = compute_mrope_positions(
        seq_vid,
        video_grid_thw=torch.tensor([[2, 4, 4]], dtype=torch.long),
    )
    # Token 0 -> 0; token 1 (<|begin_of_image|>) -> 1; chunk 0 spans pos 2..3 (max 3), next -> 4.
    assert pos_vid[:, 2:6].tolist() == [
        [2, 2, 2, 2],
        [2, 2, 3, 3],
        [2, 3, 2, 3],
    ]
    # <|end_of_image|> -> 4, timestamp -> 5, <|begin_of_image|> -> 6; chunk 1 spans pos 7..8, next -> 9.
    assert pos_vid[:, 6:9].tolist() == [[4, 5, 6], [4, 5, 6], [4, 5, 6]]
    assert pos_vid[:, 9:13].tolist() == [
        [7, 7, 7, 7],
        [7, 7, 8, 8],
        [7, 8, 7, 8],
    ]
    # <|end_of_image|> -> 9, timestamp -> 10, trailing text -> 11.
    assert pos_vid[:, 13:16].tolist() == [[9, 10, 11], [9, 10, 11], [9, 10, 11]]
    assert delta_vid.item() == 12 - 16


def test_glm54_multimodal_contract_and_frontend():
    from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC, GLM54_VIDEO_SPEC
    from ignition.components.vision_state import PrefillVisionInputs
    from ignition.preparation.frontend import prepare_frontend

    cfg = Glm54Config()
    pt = 64
    pool = ContinuationPool.allocate(cfg, slots=5, pages=4, device="meta", page_tokens=pt, mtp=True, paged_swa=False)
    assert any(r.name == LAST_MROPE_POSITION_REGION for r in pool.layout.regions)
    plain_pool = ContinuationPool.allocate(cfg, slots=5, pages=4, device="meta", page_tokens=pt, mtp=False, paged_swa=False)
    assert not any(r.name == LAST_MROPE_POSITION_REGION for r in plain_pool.layout.regions)

    vision_inputs = VisionInputs.allocate("meta")
    prefill_vision = PrefillVisionInputs.allocate(64, "meta")
    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((5,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
        "draft_page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
        "prefill_positions": torch.empty((64, 3), dtype=torch.int64, device="meta"),
        **vision_inputs.buffers(),
        **prefill_vision.buffers(),
    }
    regions = pool.history_regions(buffers, replicated=True)
    prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "draft_page_tables",
        "sample_enabled",
        "prefill_positions",
        "vision_token_indices",
        "vision_feature_slot",
    )
    vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
    signatures = {
        "prefill64": GraphSignature("prefill", 1, 64, prefill_fields, speculation_enabled=True),
        "terminal_prefill64": GraphSignature("terminal_prefill", 1, 64, prefill_fields, speculation_enabled=True),
        "decode1": GraphSignature(
            "decode",
            1,
            1,
            ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "page_tables", "sample_enabled"),
            speculation_enabled=False,
        ),
        **{
            f"vision{cap}": GraphSignature("vision", 1, cap, vision_fields)
            for cap in PATCH_CAPACITIES
        },
    }
    model_contract = glm54_contract.prepare(
        signatures,
        buffers,
        pool,
        page_tokens=pt,
        draft_lag=1,
        rows=1,
        regions=regions,
        image_slots=4,
    )
    parsed = json_format.ParseDict(model_contract, proto.ModelContract())
    assert parsed.frontend.position_dimensions == 3
    assert parsed.frontend.image_preparation == proto.GLM_IMAGE_PREPARATION
    assert parsed.frontend.image_layout == proto.GLM_IMAGE_LAYOUT
    assert parsed.frontend.image_tokens.feature_token == 154854
    assert parsed.frontend.image_tokens.video_feature_token == 154855
    assert list(parsed.frontend.rejected_tokens) == [154834, 154835]
    assert parsed.vision.feature_slots == 4
    assert parsed.vision.features_per_request == 8192
    assert parsed.vision.max_images == 4
    assert parsed.vision.patches_per_feature == 4
    assert list(parsed.vision.patch_capacities) == list(PATCH_CAPACITIES)

    graphs_by_name = {g.graph: g for g in parsed.graphs}
    for name in ("prefill64", "terminal_prefill64"):
        bound_names = {b.buffer for b in graphs_by_name[name].inputs}
        assert {"prefill_positions", "vision_token_indices", "vision_feature_slot"} <= bound_names
    decode_names = {b.buffer for b in graphs_by_name["decode1"].inputs}
    assert not ({"prefill_positions", "vision_token_indices", "vision_feature_slot"} & decode_names)

    # When vision graphs are present, image_slots <= 0 fails closed.
    with pytest.raises(ValueError, match="image_slots"):
        glm54_contract.prepare(signatures, buffers, pool, page_tokens=pt, draft_lag=1, regions=regions, image_slots=0)

    # Verify prepare_frontend against the cached RadixArk/GLM-5.4-NVFP4 snapshot when present.
    model = resolve("glm-5.4-nvfp4")
    hub = _find_cached_hub(model)
    if hub is not None:
        snap = model.snapshot(hub)
        frontend_cfg = prepare_frontend(
            snap,
            eos_token_ids=[154820, 154827, 154829],
            image_spec=GLM54_IMAGE_SPEC,
            video_spec=GLM54_VIDEO_SPEC,
            preprocessor=snap / "processor_config.json",
        )
        assert "glm" in frontend_cfg["image"]
        assert frontend_cfg["video"]["temporal_patch_size"] == 2
        assert frontend_cfg["video"]["chunk_frames"] == 2
        assert frontend_cfg["video"]["fps"] == 2.0
        assert frontend_cfg["video"]["min_frames"] == 2
        assert frontend_cfg["video"]["max_frames"] == 2048
        assert frontend_cfg["video"]["min_pixels"] == 16 * 2 * 28 * 28
        assert frontend_cfg["video"]["max_pixels"] == 240_000 * 2 * 28 * 28
        assert frontend_cfg["video"]["framing"] == proto.TIMESTAMPED_BRACKETED_VIDEO_FRAMING


@dataclass(frozen=True)
class _LegacyDsaIndexerCaps:
    device: object
    num_q_heads: int
    max_q_rows: int
    max_page_table_width: int
    topk: int
    page_size: int
    output_index_space: str
    mode: str


@dataclass(frozen=True)
class _RouteDsaIndexerCaps(_LegacyDsaIndexerCaps):
    route: str = "auto"


def test_glm54_indexer_detects_32h_prefill_fused_support(monkeypatch) -> None:
    from b12x.attention import dsa_indexer

    from hyperflare_recipes.recipes.glm54.indexer import _supports_32h_prefill_fused

    monkeypatch.setattr(dsa_indexer, "Caps", _RouteDsaIndexerCaps)
    mod_name = "b12x.attention.dsa_indexer.fp8_prefill_fused"
    # Missing optional submodule fails closed to False.
    monkeypatch.setitem(sys.modules, mod_name, None)
    assert _supports_32h_prefill_fused() is False

    # Present submodule without supports_fp8_prefill_fused attribute fails closed to False.
    monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace())
    assert _supports_32h_prefill_fused() is False

    # Present predicate returning True/False forwards the exact 32-head GLM-5.4 contract.
    seen_kwargs: list[dict[str, object]] = []

    def _probe_true(**kwargs):
        seen_kwargs.append(kwargs)
        return True

    def _probe_false(**kwargs):
        seen_kwargs.append(kwargs)
        return False

    monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace(supports_fp8_prefill_fused=_probe_true))
    assert _supports_32h_prefill_fused() is True
    monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace(supports_fp8_prefill_fused=_probe_false))
    assert _supports_32h_prefill_fused() is False

    expected = {
        "num_heads": 32,
        "head_dim": 128,
        "page_size": 64,
        "topk": 2048,
        "shared_page_table": True,
    }
    assert seen_kwargs == [expected, expected]

    # Legacy b12x Caps lacking a `route` field fails closed to False even if the submodule predicate returns True.
    monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace(supports_fp8_prefill_fused=_probe_true))
    monkeypatch.setattr(dsa_indexer, "Caps", _LegacyDsaIndexerCaps)
    assert _supports_32h_prefill_fused() is False


def test_glm54_indexer_selector_construction_fused_vs_fallback(monkeypatch) -> None:
    from b12x.attention import dsa_indexer

    from hyperflare_recipes.recipes.glm54 import indexer as glm54_indexer

    rows = 4096
    blocks = 8
    device = torch.device("cpu")

    class _FakePlan:
        def request(self, **_kwargs):
            return SimpleNamespace()

    class _FakeProjection:
        plan = _FakePlan()

        def functional(self, **_kwargs):
            return self

    class _FakeSelector:
        def __init__(self, q_fp8, weights, cache, page_table, cache_lengths, active_width, topk_indices, **kwargs):
            self.q_rows = int(q_fp8.shape[0])
            self.active_width = active_width
            self.caps = kwargs["caps"]
            self.name = kwargs["name"]
            self.plan = _FakePlan()

        def functional(self, **_kwargs):
            return self

    monkeypatch.setattr(dsa_indexer, "Caps", _RouteDsaIndexerCaps)
    monkeypatch.setattr(glm54_indexer.sm103, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(glm54_indexer, "prepare_projection", lambda *_a, **_kw: _FakeProjection())
    monkeypatch.setattr(glm54_indexer, "UnquantizedProjection", lambda *_a, **_kw: _FakeProjection())
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "plan_write_keys", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "plan_prepare_queries", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(glm54_indexer, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm54_indexer, "PreparedSparseIndexer", _FakeSelector)
    monkeypatch.setattr(glm54_indexer, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(glm54_indexer, "persistent_copy", lambda t: t)

    module = SimpleNamespace(
        hidden_size=glm54_indexer.INDEX_HIDDEN_SIZE,
        n_heads=glm54_indexer.INDEX_NUM_HEADS,
        head_dim=glm54_indexer.INDEX_HEAD_DIM,
        qk_rope_head_dim=glm54_indexer.INDEX_ROPE_DIM,
        index_topk=glm54_indexer.INDEX_TOPK,
        k_norm=SimpleNamespace(eps=glm54_indexer.INDEX_K_NORM_EPS),
    )
    weights = {
        "indexer.wk": torch.empty((1,), dtype=torch.bfloat16, device=device),
        "indexer.wq_b": torch.empty((1,), dtype=torch.bfloat16, device=device),
        "indexer.weights_proj": torch.empty((1,), dtype=torch.bfloat16, device=device),
        "indexer.k_norm.weight": torch.ones((glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.float32, device=device),
        "indexer.k_norm.bias": torch.zeros((glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.float32, device=device),
    }
    source = torch.empty((rows, glm54_indexer.INDEX_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    query_residual = torch.empty((rows, glm54_indexer.INDEX_Q_LORA_RANK), dtype=torch.bfloat16, device=device)
    scratch = glm54_indexer.IndexScratch.allocate(rows, blocks, "prefill", device)
    state = glm54_indexer.IndexState.allocate(blocks, device)
    metadata = glm54_indexer.IndexMetadata.allocate(rows, 1, blocks, device)

    monkeypatch.setattr(glm54_indexer, "_supports_32h_prefill_fused", lambda: True)
    fused = glm54_indexer.PreparedGlm54Indexer(
        module,
        weights,
        source,
        query_residual,
        scratch,
        state,
        metadata,
        mode="prefill",
        session=SimpleNamespace(),
        name="idx_fused",
        workspace=None,
    )
    assert len(fused.selectors) == 1
    assert fused.select_step == rows
    assert fused._use_prefill_fused is True
    assert fused._use_active_width is True
    assert fused._active_width is scratch.active_width
    assert fused.selectors[0].caps.route == "prefill_fused"
    assert fused.selectors[0].caps.max_q_rows == rows
    assert fused.selectors[0].active_width is scratch.active_width
    fused.functional(session=SimpleNamespace())
    assert fused._active_width is None

    monkeypatch.setattr(glm54_indexer, "_supports_32h_prefill_fused", lambda: False)
    fallback = glm54_indexer.PreparedGlm54Indexer(
        module,
        weights,
        source,
        query_residual,
        scratch,
        state,
        metadata,
        mode="prefill",
        session=SimpleNamespace(),
        name="idx_fallback",
        workspace=None,
    )
    assert len(fallback.selectors) == 8
    assert fallback.select_step == 512
    assert fallback._use_prefill_fused is False
    assert fallback._use_active_width is True
    assert fallback._active_width is scratch.active_width
    assert all(sel.caps.route == "auto" for sel in fallback.selectors)
    assert all(sel.caps.max_q_rows == 512 for sel in fallback.selectors)
    assert all(sel.active_width is scratch.active_width for sel in fallback.selectors)

    # Legacy Caps without a `route` field must construct cleanly in both prefill fallback and decode modes.
    monkeypatch.setattr(dsa_indexer, "Caps", _LegacyDsaIndexerCaps)
    monkeypatch.setattr(
        glm54_indexer,
        "_supports_32h_prefill_fused",
        lambda: glm54_indexer.supports_fp8_prefill_fused_route(
            num_heads=glm54_indexer.INDEX_NUM_HEADS,
            head_dim=glm54_indexer.INDEX_HEAD_DIM,
            page_size=glm54_indexer.PAGE_RECORDS,
            topk=glm54_indexer.INDEX_TOPK,
            shared_page_table=True,
        ),
    )
    legacy_prefill = glm54_indexer.PreparedGlm54Indexer(
        module,
        weights,
        source,
        query_residual,
        scratch,
        state,
        metadata,
        mode="prefill",
        session=SimpleNamespace(),
        name="idx_legacy_prefill",
        workspace=None,
    )
    assert len(legacy_prefill.selectors) == 8
    assert legacy_prefill._use_prefill_fused is False
    assert all(isinstance(sel.caps, _LegacyDsaIndexerCaps) for sel in legacy_prefill.selectors)

    decode_rows = 4
    decode_src = torch.empty((decode_rows, glm54_indexer.INDEX_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    decode_qr = torch.empty((decode_rows, glm54_indexer.INDEX_Q_LORA_RANK), dtype=torch.bfloat16, device=device)
    decode_scratch = glm54_indexer.IndexScratch.allocate(decode_rows, blocks, "decode", device)
    decode_meta = glm54_indexer.IndexMetadata.allocate(decode_rows, decode_rows, blocks, device)
    legacy_decode = glm54_indexer.PreparedGlm54Indexer(
        module,
        weights,
        decode_src,
        decode_qr,
        decode_scratch,
        state,
        decode_meta,
        mode="decode",
        session=SimpleNamespace(),
        name="idx_legacy_decode",
        workspace=None,
    )
    assert len(legacy_decode.selectors) == 1
    assert legacy_decode._use_prefill_fused is False
    assert legacy_decode._use_active_width is False
    assert legacy_decode._active_width is None
    assert isinstance(legacy_decode.selectors[0].caps, _LegacyDsaIndexerCaps)


def test_indexer_benchmark_inputs_updates_active_width_per_trial() -> None:
    from hyperflare_recipes.fixtures.indexer import IndexerBenchmarkInputs

    pages = 16
    rows = 64
    original = {
        "q_fp8": torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn),
        "query_weights": torch.empty((rows, 32), dtype=torch.float32),
        "index_k_cache": torch.empty((pages, 64 * 132), dtype=torch.uint8),
        "page_table": torch.empty((1, pages), dtype=torch.int32).expand(rows, pages),
        "cache_lengths": torch.empty((rows,), dtype=torch.int32),
        "active_width": torch.empty((1,), dtype=torch.int32),
        "output_indices": torch.empty((rows, 2048), dtype=torch.int32),
        "output_scores": None,
    }
    inputs = IndexerBenchmarkInputs(original)
    assert len(inputs.producers) == 2
    assert int(inputs.arguments["active_width"].item()) == pages * 64
    assert bool((inputs.arguments["cache_lengths"] == pages * 64).all().item())

    inputs.producers[0]()
    assert int(inputs.arguments["active_width"].item()) == 512
    assert bool((inputs.arguments["cache_lengths"] == 512).all().item())

    inputs.producers[1]()
    assert int(inputs.arguments["active_width"].item()) == pages * 64
    assert bool((inputs.arguments["cache_lengths"] == pages * 64).all().item())


def test_glm54_indexer_shared_active_width_computed_once(monkeypatch) -> None:
    """Prefill active_width is computed once per invocation and shared across bound and functional layers."""
    from dataclasses import replace

    from b12x.attention import dsa_indexer
    from torch.utils._python_dispatch import TorchDispatchMode

    from hyperflare_recipes.recipes.glm54 import indexer as glm54_indexer

    rows = 64
    blocks = 4
    device = torch.device("cpu")

    # 1. compute_active_width contract (active rows, padded tail, all-padded -1, negative positions).
    pos_mixed = torch.full((rows,), -1, dtype=torch.int64, device=device)
    pos_mixed[:17] = torch.arange(10, 27, dtype=torch.int64, device=device)
    aw_mixed = glm54_indexer.compute_active_width(pos_mixed)
    assert aw_mixed.shape == (1,) and aw_mixed.dtype == torch.int32 and aw_mixed.is_contiguous()
    assert int(aw_mixed.item()) == 27

    aw_all_padded = glm54_indexer.compute_active_width(torch.full((rows,), -1, dtype=torch.int64, device=device))
    assert aw_all_padded.shape == (1,) and aw_all_padded.dtype == torch.int32
    assert int(aw_all_padded.item()) == 0

    aw_all_neg = glm54_indexer.compute_active_width(torch.full((rows,), -5, dtype=torch.int64, device=device))
    assert int(aw_all_neg.item()) == 0

    # 2. IndexScratch.allocate / rows active_width contract for prefill vs decode.
    prefill_scratch = glm54_indexer.IndexScratch.allocate(rows, blocks, "prefill", device)
    assert prefill_scratch.active_width is not None
    assert prefill_scratch.active_width.shape == (1,)
    assert prefill_scratch.active_width.dtype == torch.int32
    assert prefill_scratch.rows(rows // 2, "prefill").active_width is prefill_scratch.active_width
    assert prefill_scratch.rows(1, "decode").active_width is None
    decode_scratch = glm54_indexer.IndexScratch.allocate(4, blocks, "decode", device)
    assert decode_scratch.active_width is None

    class _FakePlan:
        def request(self, **_kwargs):
            return SimpleNamespace()

    class _FakeProjection:
        def __init__(self, out_dim: int):
            self.out_dim = out_dim
            self.plan = _FakePlan()

        def functional(self, **_kwargs):
            return self

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], self.out_dim), dtype=torch.bfloat16, device=x.device)

    class _FakeWeightProjection:
        plan = _FakePlan()

        def functional(self, **_kwargs):
            return self

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], glm54_indexer.INDEX_NUM_HEADS), dtype=torch.float32, device=x.device)

    seen_functional_aw: list[torch.Tensor | None] = []

    class _FakeSelector:
        def __init__(self, q_fp8, weights, cache, page_table, cache_lengths, active_width, topk_indices, **kwargs):
            self.q_rows = int(q_fp8.shape[0])
            self.active_width = active_width
            self.topk_indices = topk_indices
            self.caps = kwargs["caps"]
            self.plan = _FakePlan()
            self._functional = False

        def functional(self, **_kwargs):
            self._functional = True
            return self

        def __call__(self, *args, **_kwargs):
            if self._functional:
                seen_functional_aw.append(args[4])
                return torch.full(
                    (self.q_rows, glm54_indexer.INDEX_TOPK), -1, dtype=torch.int32, device=args[0].device
                )
            return self.topk_indices

    def _fake_proj(_src, weight, _out, **_kwargs):
        return _FakeProjection(int(weight.shape[0]))

    monkeypatch.setattr(dsa_indexer, "Caps", _RouteDsaIndexerCaps)
    monkeypatch.setattr(glm54_indexer.sm103, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(glm54_indexer, "_supports_32h_prefill_fused", lambda: True)
    monkeypatch.setattr(glm54_indexer, "prepare_projection", _fake_proj)
    monkeypatch.setattr(glm54_indexer, "UnquantizedProjection", lambda *_a, **_kw: _FakeWeightProjection())
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "plan_write_keys", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "plan_prepare_queries", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "write_unpooled_keys", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm54_indexer.glm_unpooled, "prepare_unpooled_queries", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm54_indexer, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(glm54_indexer, "PreparedSparseIndexer", _FakeSelector)
    monkeypatch.setattr(glm54_indexer, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(glm54_indexer, "persistent_copy", lambda t: t)

    module = SimpleNamespace(
        hidden_size=glm54_indexer.INDEX_HIDDEN_SIZE,
        n_heads=glm54_indexer.INDEX_NUM_HEADS,
        head_dim=glm54_indexer.INDEX_HEAD_DIM,
        qk_rope_head_dim=glm54_indexer.INDEX_ROPE_DIM,
        index_topk=glm54_indexer.INDEX_TOPK,
        k_norm=SimpleNamespace(eps=glm54_indexer.INDEX_K_NORM_EPS),
    )
    weights = {
        "indexer.wk": torch.empty((glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=device),
        "indexer.wq_b": torch.empty(
            (glm54_indexer.INDEX_NUM_HEADS * glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=device
        ),
        "indexer.weights_proj": torch.empty((glm54_indexer.INDEX_NUM_HEADS,), dtype=torch.bfloat16, device=device),
        "indexer.k_norm.weight": torch.ones((glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.float32, device=device),
        "indexer.k_norm.bias": torch.zeros((glm54_indexer.INDEX_HEAD_DIM,), dtype=torch.float32, device=device),
    }
    source = torch.zeros((rows, glm54_indexer.INDEX_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    query_residual = torch.zeros((rows, glm54_indexer.INDEX_Q_LORA_RANK), dtype=torch.bfloat16, device=device)
    state = glm54_indexer.IndexState.allocate(blocks, device)
    meta = glm54_indexer.IndexMetadata.allocate(rows, 1, blocks, device)

    class _ActiveWidthTrace(TorchDispatchMode):
        def __init__(self, target_aw: torch.Tensor | None = None):
            super().__init__()
            self.target_aw = target_aw
            self.int_amax_count = 0
            self.aw_copy_count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            if func is torch.ops.aten.amax.default and args and isinstance(args[0], torch.Tensor):
                if args[0].dtype in (torch.int32, torch.int64):
                    self.int_amax_count += 1
            if (
                self.target_aw is not None
                and func is torch.ops.aten.copy_.default
                and args
                and args[0] is self.target_aw
            ):
                self.aw_copy_count += 1
            return func(*args, **kwargs)

    # 3. Bound multi-layer sharing via shared IndexScratch.active_width.
    indexers = [
        glm54_indexer.PreparedGlm54Indexer(
            module,
            weights,
            source,
            query_residual,
            prefill_scratch,
            state,
            meta,
            mode="prefill",
            session=SimpleNamespace(),
            name=f"idx_l{i}",
            workspace=None,
        )
        for i in range(3)
    ]
    shared_aw = prefill_scratch.active_width
    assert shared_aw is not None
    assert all(op._active_width is shared_aw for op in indexers)
    assert all(sel.active_width is shared_aw for op in indexers for sel in op.selectors)

    # Compute once + share across 3 layers: 1 reduction + 1 copy total, 0 inside the 3 layers.
    for pos, expected in (
        (pos_mixed, 27),
        (torch.full((rows,), -1, dtype=torch.int64, device=device), 0),
    ):
        meta.positions.copy_(pos)
        with _ActiveWidthTrace(shared_aw) as trace:
            shared_aw.copy_(glm54_indexer.compute_active_width(meta.positions))
            shared_meta = replace(meta, active_width=shared_aw)
            for op in indexers:
                op(source, query_residual, shared_meta)
        assert int(shared_aw.item()) == expected
        assert trace.int_amax_count == 1
        assert trace.aw_copy_count == 1

    # Standalone bound caller (metadata.active_width is None) falls back locally, including all-padded -> 0.
    meta.positions.fill_(-1)
    shared_aw.fill_(99)
    with _ActiveWidthTrace(shared_aw) as trace:
        indexers[0](source, query_residual, meta)
    assert int(shared_aw.item()) == 0
    assert trace.int_amax_count == 1
    assert trace.aw_copy_count == 1

    # Explicit metadata.active_width at __init__ time binds separate scratches to one shared scalar.
    explicit_aw = torch.zeros((1,), dtype=torch.int32, device=device)
    explicit_meta = replace(meta, active_width=explicit_aw)
    sep_ops = [
        glm54_indexer.PreparedGlm54Indexer(
            module,
            weights,
            source,
            query_residual,
            glm54_indexer.IndexScratch.allocate(rows, blocks, "prefill", device),
            state,
            explicit_meta,
            mode="prefill",
            session=SimpleNamespace(),
            name=f"idx_sep_{i}",
            workspace=None,
        )
        for i in range(2)
    ]
    assert all(op._active_width is explicit_aw for op in sep_ops)
    assert all(sel.active_width is explicit_aw for op in sep_ops for sel in op.selectors)

    # 4. Functional multi-layer sharing passes the single computed active_width to all layers.
    for op in indexers:
        op.functional(session=SimpleNamespace())
        assert op._active_width is None

    for pos, expected in (
        (pos_mixed, 27),
        (torch.full((rows,), -1, dtype=torch.int64, device=device), 0),
    ):
        meta.positions.copy_(pos)
        seen_functional_aw.clear()
        with _ActiveWidthTrace() as trace:
            precomputed = glm54_indexer.compute_active_width(meta.positions)
            shared_meta = replace(meta, active_width=precomputed)
            for op in indexers:
                op(source, query_residual, shared_meta)
        assert trace.int_amax_count == 1
        assert len(seen_functional_aw) == 3
        assert all(aw is precomputed for aw in seen_functional_aw)
        assert int(precomputed.item()) == expected

    # Standalone functional caller (metadata.active_width is None) falls back locally.
    meta.positions.fill_(-1)
    seen_functional_aw.clear()
    with _ActiveWidthTrace() as trace:
        indexers[0](source, query_residual, meta)
    assert trace.int_amax_count == 1
    assert len(seen_functional_aw) == 1 and seen_functional_aw[0] is not None
    assert int(seen_functional_aw[0].item()) == 0


def _collect_tensor_spans(obj) -> list[tuple[int, int, int, torch.dtype]]:
    """Return (storage_ptr, byte_start, byte_end, dtype) for every leaf tensor in a scratch tree."""
    spans: list[tuple[int, int, int, torch.dtype]] = []
    seen_ids: set[int] = set()

    def walk(value):
        if isinstance(value, torch.Tensor):
            if id(value) in seen_ids:
                return
            seen_ids.add(id(value))
            storage = value.untyped_storage()
            start = value.storage_offset() * value.element_size()
            end = start + value.numel() * value.element_size()
            spans.append((storage.data_ptr(), start, end, value.dtype))
        elif hasattr(value, "__dataclass_fields__"):
            for name in value.__dataclass_fields__:
                walk(getattr(value, name))

    walk(obj)
    return spans


def _unique_storage_bytes(*objs) -> int:
    seen: dict[int, int] = {}

    def walk(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        elif hasattr(value, "__dataclass_fields__"):
            for name in value.__dataclass_fields__:
                walk(getattr(value, name))

    for obj in objs:
        walk(obj)
    return sum(seen.values())


def _assert_disjoint_tensors(tensors: list[torch.Tensor]) -> None:
    spans: list[tuple[int, int, int]] = []
    for tensor in tensors:
        start = tensor.untyped_storage().data_ptr() + tensor.storage_offset() * tensor.element_size()
        end = start + tensor.numel() * tensor.element_size()
        spans.append((start, end, id(tensor)))
    spans.sort()
    for (s0, e0, _), (s1, e1, _) in zip(spans, spans[1:]):
        assert e0 <= s1, f"unexpected overlapping scratch spans [{s0:#x}, {e0:#x}) and [{s1:#x}, {e1:#x})"


def test_glm54_vision_and_decoder_scratch_graph_buffer_pool_aliasing():
    """VisionScratch aliases BF16 chunks with DecoderScratch while keeping per-cursor tensors disjoint."""
    from ignition.preparation.scratch import GraphBufferPool
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm54.indexer import IndexScratch
    from hyperflare_recipes.recipes.glm54.mla import MLAScratch
    from hyperflare_recipes.recipes.glm54.stack import DecoderScratch

    shard = TensorParallelShard(0, 4)
    patches, prefill_tokens, decode_tokens, blocks = 1024, 128, 16, 16

    pool = GraphBufferPool("cpu", chunk_bytes=2 << 20)
    decoder_buffers = pool.cursor()
    vision = VisionScratch.allocate(patches, "cpu", buffers=pool.cursor())
    prefill = DecoderScratch.allocate(
        prefill_tokens, blocks, "prefill", "cpu", shard=shard, sample_rows=1, buffers=decoder_buffers
    )
    decode = DecoderScratch.allocate(
        decode_tokens, blocks, "decode", "cpu", shard=shard, sample_rows=decode_tokens, buffers=decoder_buffers
    )

    # Every tensor inside VisionScratch must be mutually disjoint.
    _assert_disjoint_tensors([getattr(vision, f) for f in vision.__dataclass_fields__])

    # Every non-view tensor across prefill + decode shares one decoder cursor and must stay disjoint
    # (preventing int32/fp32 priming metadata overlap between prefill and decode modes).
    def non_view_tensors(dec: DecoderScratch) -> list[torch.Tensor]:
        mla = dec.mla
        idx = mla.index
        assert idx is not None
        return [
            dec.embedding,
            dec.residual,
            dec.normalized,
            dec.hidden,
            dec.local_logits,
            dec.logits,
            dec.attention_output,
            dec.mlp_output,
            dec.dense.gate_up,
            dec.dense.intermediate,
            dec.dense.output,
            dec.moe.router_logits,
            dec.moe.router.selected_logits,
            dec.moe.router.ids,
            dec.moe.router.weights,
            dec.moe.shared.gate_up,
            dec.moe.shared.intermediate,
            dec.moe.shared.output,
            dec.moe.routed,
            dec.moe.output,
            mla.projected_input,
            mla.query_residual,
            mla.latent,
            mla.k_pe,
            mla.query,
            mla.absorbed_query,
            mla.attended,
            mla.expanded,
            mla.output,
            mla.visible,
            mla.swa_selected_indices,
            mla.swa_selected_lengths,
            idx.key,
            idx.query,
            idx.query_fp8,
            idx.query_scales,
            idx.raw_weights,
            idx.weights,
            idx.cache_lengths,
            idx.topk_indices,
            idx.selected_lengths,
            idx.page_table,
            *([] if idx.active_width is None else [idx.active_width]),
        ]

    _assert_disjoint_tensors(non_view_tensors(prefill) + non_view_tensors(decode))

    # VisionScratch shares BF16 chunk storages with DecoderScratch, reducing total backing bytes,
    # while MLAScratch.latent and k_pe stay outside GraphBufferPool so plan_glm_nsa_cache_writer's
    # Plan._materialize closure cannot pin large VisionScratch BF16 chunks across retire().
    vision_storages = {getattr(vision, f).untyped_storage().data_ptr() for f in vision.__dataclass_fields__}
    prefill_bf16_storages = {
        ptr for ptr, _, _, dtype in _collect_tensor_spans(prefill) if dtype == torch.bfloat16
    }
    assert vision_storages & prefill_bf16_storages, "VisionScratch BF16 tensors must alias DecoderScratch BF16 chunks"
    pool_storages = {chunk.untyped_storage().data_ptr() for chunk in pool.chunks.get(torch.bfloat16, ())}
    for dec in (prefill, decode):
        assert dec.mla.latent.untyped_storage().data_ptr() not in pool_storages
        assert dec.mla.k_pe.untyped_storage().data_ptr() not in pool_storages

    separate_bytes = _unique_storage_bytes(
        VisionScratch.allocate(patches, "cpu"),
        DecoderScratch.allocate(prefill_tokens, blocks, "prefill", "cpu", shard=shard, sample_rows=1),
        DecoderScratch.allocate(decode_tokens, blocks, "decode", "cpu", shard=shard, sample_rows=decode_tokens),
    )
    pooled_bytes = _unique_storage_bytes(vision, prefill, decode)
    assert pooled_bytes < separate_bytes, f"expected pooled bytes ({pooled_bytes}) < separate ({separate_bytes})"

    # rows() slicing preserves shapes and aliases the same underlying chunks.
    sub_v = vision.rows(256)
    assert sub_v.patches.shape == (256, 1176) and sub_v.output.shape == (64, 6144)
    assert sub_v.patches.untyped_storage().data_ptr() == vision.patches.untyped_storage().data_ptr()

    # Combining GraphBuffers with empty=True is rejected explicitly.
    with pytest.raises(ValueError, match="empty=True"):
        IndexScratch.allocate(16, 4, "prefill", "cpu", empty=True, buffers=pool.cursor())
    with pytest.raises(ValueError, match="empty=True"):
        MLAScratch.allocate(16, 16, 4, "prefill", "cpu", empty=True, buffers=pool.cursor())
    with pytest.raises(ValueError, match="empty=True"):
        DecoderScratch.allocate(16, 4, "prefill", "cpu", shard=shard, sample_rows=1, empty=True, buffers=pool.cursor())


def test_glm54_bootstrap_aliases_vision_scratch_in_core_scratch_pool(monkeypatch, tmp_path):
    """prepare_rank aliases VisionScratch+DecoderScratch in scratch_pool() and releases owners before retire() without DCP."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.glm54 import bootstrap

    cfg = Glm54Config()
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))

    events: list[tuple] = []
    recorded_buffers: list[tuple[str, object, int]] = []

    class _FakeScratchPool:
        def __init__(self):
            self.depth = 0
            self.retired = False

        def __enter__(self):
            self.depth += 1
            events.append(("enter_scratch_pool", self.depth))
            return self

        def __exit__(self, *args):
            self.depth -= 1
            events.append(("exit_scratch_pool", self.depth))
            return False

        def retire(self):
            self.retired = True
            events.append(("retire_scratch_pool",))

    fake_scratch_pool = _FakeScratchPool()

    class _FakeCoreStorage:
        peer_storage = None
        graph_pool = SimpleNamespace(id=0)

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            yield

        def scratch_pool(self):
            return fake_scratch_pool

        def host_allocate(self, *args, **kwargs):
            return None

    class _FakeGraphBufferPool:
        def __init__(self, device, *, chunk_bytes=64 << 20):
            self.device = device
            self.chunk_bytes = chunk_bytes
            self.cursors: list[object] = []

        def cursor(self):
            c = SimpleNamespace(pool=self, index=len(self.cursors))
            self.cursors.append(c)
            return c

    class _FakeSession:
        def __enter__(self):
            return self

        def register_scratch(self, *a, **kw):
            return None

        def tune(self, *a, **kw):
            events.append(("session_tune",))
            return {"selection_counts": {}}

        def close(self):
            return None

    class _FakeArena:
        nbytes = 0

        def release_preparation(self):
            events.append(("arena_release_preparation",))

    fake_session = _FakeSession()
    stop = RuntimeError("stop after scratch_pool.retire")

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda *a, **kw: (_ for _ in ()).throw(stop),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(is_integrated=False, major=12, minor=1),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 34, 1 << 34))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: torch.empty(1))
    monkeypatch.setattr(
        bootstrap,
        "inspect_indexed_checkpoint",
        lambda snapshot: SimpleNamespace(metadata_path=tmp_path, shards=(), shard_paths=()),
    )
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        lambda *a, **kw: SimpleNamespace(
            config=cfg, vision=object(), head=object(), allocated_bytes=0, host_embedding_owner=None
        ),
    )
    monkeypatch.setattr(
        bootstrap.ContinuationPool,
        "allocate",
        lambda *a, **kw: SimpleNamespace(
            backing=torch.empty(1),
            decoder=object(),
            memory_capacity=torch.zeros(2, dtype=torch.int64),
            clear_for_preparation=lambda: None,
        ),
    )
    monkeypatch.setattr(
        bootstrap.DeviceRequestState,
        "allocate",
        lambda *a, **kw: SimpleNamespace(grammar_mask=torch.empty(1)),
    )
    monkeypatch.setattr(bootstrap.BatchInputs, "allocate", lambda *a, **kw: SimpleNamespace(buffers=lambda: {}))
    monkeypatch.setattr(bootstrap.AdmissionBuffers, "allocate", lambda *a, **kw: SimpleNamespace(__dataclass_fields__=()))
    monkeypatch.setattr(bootstrap.StateCommands, "allocate", lambda *a, **kw: SimpleNamespace(buffers=lambda: {}))
    monkeypatch.setattr(bootstrap.CompletionOutputs, "allocate", lambda *a, **kw: SimpleNamespace(buffers=lambda: {}))
    monkeypatch.setattr(bootstrap, "attach_recipe_grammar_delivery", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "RecordedPreparationSession", lambda *a, **kw: fake_session)
    monkeypatch.setattr(bootstrap, "register_benchmark_state", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "ScratchArena", lambda *a, **kw: _FakeArena())
    monkeypatch.setattr(bootstrap, "GraphBufferPool", _FakeGraphBufferPool)
    monkeypatch.setattr(bootstrap.PromptScoring, "allocate", lambda *a, **kw: None)
    monkeypatch.setattr(
        bootstrap.VisionInputs,
        "allocate",
        lambda device: (events.append(("vision_inputs", fake_scratch_pool.depth)) or SimpleNamespace(buffers=lambda: {})),
    )
    monkeypatch.setattr(
        bootstrap.PrefillVisionInputs,
        "allocate",
        lambda cap, device: (events.append(("vision_prefill", fake_scratch_pool.depth)) or SimpleNamespace(buffers=lambda: {})),
    )
    monkeypatch.setattr(
        bootstrap,
        "VisionState",
        lambda *a, **kw: (events.append(("vision_state", fake_scratch_pool.depth)) or SimpleNamespace(validate_prefill=None)),
    )
    monkeypatch.setattr(bootstrap, "PATCH_CAPACITIES", (64,))
    monkeypatch.setattr(bootstrap, "VisionMetadata", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(
        bootstrap,
        "PreparedVision",
        lambda *a, **kw: SimpleNamespace(functional=lambda *, session: None),
    )
    monkeypatch.setattr(bootstrap, "PreparedVisionGeneration", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "DecoderMetadata", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(bootstrap, "PreparedGlm54Stack", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "PreparedBatch", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "PreparedGeneration", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "PreparedResume", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "PreparedMaintenance", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "_projection_activation_mode", lambda *a, **kw: "auto")
    monkeypatch.setattr(
        bootstrap,
        "release_preparation_session_owners",
        lambda sess: events.append(("release_preparation_session_owners", sess is fake_session)),
    )

    def _record_vision(patches, device, *, buffers=None):
        recorded_buffers.append(("vision", buffers, fake_scratch_pool.depth))
        return SimpleNamespace(rows=lambda cap: SimpleNamespace())

    def _record_decoder(tokens, blocks, mode, device, **kw):
        recorded_buffers.append((mode, kw.get("buffers"), fake_scratch_pool.depth))
        return SimpleNamespace(rows=lambda cap, m, *, sample_rows: SimpleNamespace())

    monkeypatch.setattr(bootstrap.VisionScratch, "allocate", _record_vision)
    monkeypatch.setattr(bootstrap.DecoderScratch, "allocate", _record_decoder)
    monkeypatch.setattr(bootstrap, "reset_failed_preparation_graphs", lambda *a, **kw: None)

    from dataclasses import replace

    prep_cfg = bootstrap.PreparationConfig(
        parameters=replace(
            bootstrap._default_parameters(),
            max_concurrency=1,
            prefill_chunk=64,
            compiled_forwards=False,
        ),
        devices=(0,),
        chat_template={"path": "unused"},
    )
    with pytest.raises(RuntimeError, match="stop after scratch_pool.retire"):
        bootstrap.prepare_rank(tmp_path, prep_cfg, rank=0, group=None, core_storage=_FakeCoreStorage())

    # Permanent vision inputs/state must allocate OUTSIDE scratch_pool().
    assert ("vision_inputs", 0) in events
    assert ("vision_prefill", 0) in events
    assert ("vision_state", 0) in events

    # VisionScratch, prefill DecoderScratch, and decode DecoderScratch all allocate INSIDE scratch_pool(),
    # with VisionScratch first on its own cursor and prefill+decode sharing the decoder cursor on the same pool.
    assert [name for name, _, _ in recorded_buffers] == ["vision", "prefill", "decode"]
    assert all(depth == 1 for _, _, depth in recorded_buffers)
    vision_buf, prefill_buf, decode_buf = (buf for _, buf, _ in recorded_buffers)
    assert vision_buf is not None and prefill_buf is not None and decode_buf is not None
    assert vision_buf.pool is prefill_buf.pool
    assert prefill_buf is decode_buf
    assert vision_buf is not prefill_buf
    assert fake_scratch_pool.depth == 0

    # Even on non-DCP exports (dcp_ctx is None), session tuning owners MUST be released
    # after arena.release_preparation() and strictly BEFORE scratch_pool.retire().
    assert fake_scratch_pool.retired is True
    tune_i = events.index(("session_tune",))
    arena_i = events.index(("arena_release_preparation",))
    owners_i = events.index(("release_preparation_session_owners", True))
    retire_i = events.index(("retire_scratch_pool",))
    assert tune_i < arena_i < owners_i < retire_i


def test_glm54_decoder_ops_do_not_retain_scratch_tensors_in_prepared_call_owners(monkeypatch):
    """PreparedGlmNsaLatentCacheWriter, PreparedAllReduceRMSNorm, and PreparedAllReduceAdd omit scratch from owners."""
    from types import SimpleNamespace
    import b12x.comm.pcie as pcie_mod
    from b12x.preparation import PreparedCall
    from hyperflare_recipes.components import collectives as coll_mod
    from hyperflare_recipes.components import sparse_mla as sm_mod

    captured_requests: list[object] = []

    class _FakePlan:
        def request(self, **kw):
            req = SimpleNamespace(**kw)
            captured_requests.append(req)
            return req

    # 1. PreparedGlmNsaLatentCacheWriter keeps only cache in PreparedCall.owners (not latent/k_pe/slots).
    monkeypatch.setattr(sm_mod.sparse_mla, "plan_glm_nsa_cache_writer", lambda *a, **kw: _FakePlan())
    monkeypatch.setattr(sm_mod, "declare", lambda session, reqs, **kw: None)
    latent = torch.zeros((16, 512), dtype=torch.bfloat16)
    k_pe = torch.zeros((16, 64), dtype=torch.bfloat16)
    cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
    slots = torch.zeros((16,), dtype=torch.int32)
    sm_mod.PreparedGlmNsaLatentCacheWriter(latent, k_pe, cache, slots, session=object(), name="writer")
    writer_call = captured_requests[-1].prepare_call(SimpleNamespace(run=lambda *a, **kw: None))
    assert isinstance(writer_call, PreparedCall)
    assert len(writer_call.owners) == 1 and writer_call.owners[0] is cache
    owner_ids = {id(owner) for owner in writer_call.owners}
    assert id(latent) not in owner_ids and id(k_pe) not in owner_ids and id(slots) not in owner_ids

    # 2. PreparedAllReduceRMSNorm and PreparedAllReduceAdd keep only runtime in PreparedCall.owners.
    fake_runtime = SimpleNamespace(
        world_size=2,
        algorithm="oneshot",
        single_channel=True,
        exchange_group=object(),
        plan=lambda *a, **kw: _FakePlan(),
    )
    monkeypatch.setattr(coll_mod, "declare", lambda session, reqs, **kw: None)
    monkeypatch.setattr(coll_mod.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda rt, src: True))
    monkeypatch.setattr(coll_mod.PreparedAllReduceAdd, "fits", staticmethod(lambda rt, src: True))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda grp: [0, 1])
    monkeypatch.setattr(
        pcie_mod,
        "oneshot_prepare_fused_call",
        lambda state, **kw: PreparedCall(run=lambda: None, owners=tuple(kw.get("owners", ()))),
    )

    src = torch.zeros((16, 6144), dtype=torch.bfloat16)
    res = torch.zeros((16, 6144), dtype=torch.bfloat16)
    weight = torch.ones((6144,), dtype=torch.bfloat16)
    out = torch.zeros((16, 6144), dtype=torch.bfloat16)
    addend = torch.zeros((16, 6144), dtype=torch.bfloat16)

    coll_mod.PreparedAllReduceRMSNorm(
        src,
        res,
        weight,
        out,
        eps=1e-5,
        runtime=fake_runtime,
        session=object(),
        coordinator=None,
        name="ar_rmsnorm",
        input_addend=addend,
    )
    rmsnorm_call = captured_requests[-1].prepare_call(SimpleNamespace())
    assert rmsnorm_call.owners == (fake_runtime,)

    coll_mod.PreparedAllReduceAdd(
        src,
        res,
        runtime=fake_runtime,
        session=object(),
        coordinator=None,
        name="ar_add",
        input_addend=addend,
    )
    add_call = captured_requests[-1].prepare_call(SimpleNamespace())
    assert add_call.owners == (fake_runtime,)


def test_glm54_moe_prefill_skip_zero_scatter_preinit_path(monkeypatch) -> None:
    """PreparedGlm54Moe enables skip_zero_scatter on prefill P8/BVT experts and accumulates into shared output."""
    from types import SimpleNamespace

    import torch

    from hyperflare_recipes.recipes.glm54 import moe as glm54_moe_mod

    recorded_init_kwargs: list[dict[str, object]] = []
    recorded_expert_calls: list[dict[str, object]] = []
    call_order: list[str] = []

    class _FakeUnquantizedProjection:
        def __init__(self, *_a, **_kw):
            self.plan = object()

        def functional(self, *, session=None):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], glm54_moe_mod.NUM_EXPERTS), dtype=torch.bfloat16)

    class _FakePreparedRouter:
        def __init__(self, *_a, **_kw):
            self.plan = object()

        def functional(self, *, session=None):
            return self

        def __call__(self, logits, *, num_valid_tokens=None):
            return SimpleNamespace(
                ids=torch.zeros((logits.shape[0], glm54_moe_mod.TOP_K), dtype=torch.int32),
                weights=torch.ones((logits.shape[0], glm54_moe_mod.TOP_K), dtype=torch.float32),
            )

    class _FakePreparedRoutedExperts:
        def __init__(self, *_a, **kw):
            recorded_init_kwargs.append(dict(kw))
            self.plan = object()
            self.supports_preinit_scatter = bool(kw.get("skip_zero_scatter", False))

        def functional(self, *, session=None):
            return self

        def __call__(self, source, ids, weights, *, num_valid_tokens=None, output=None, skip_zero_scatter=False):
            call_order.append("routed")
            recorded_expert_calls.append(
                {
                    "output": output,
                    "skip_zero_scatter": skip_zero_scatter,
                    "num_valid_tokens": num_valid_tokens,
                }
            )
            return output * 3.0 + 5.0 if output is not None else source

    class _FakePreparedMLP:
        supports_residual = True

        def __init__(self, *_a, **_kw):
            self.plan = object()

        def functional(self, *, session=None):
            return self

        def __call__(self, source, *, residual=None):
            if residual is not None:
                raise AssertionError("pre-init scatter path should not invoke residual MLP add")
            call_order.append("shared")
            return source * 2.0 + 1.0

    monkeypatch.setattr(glm54_moe_mod, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(glm54_moe_mod, "PreparedRouter", _FakePreparedRouter)
    monkeypatch.setattr(glm54_moe_mod, "PreparedRoutedExperts", _FakePreparedRoutedExperts)
    monkeypatch.setattr(glm54_moe_mod, "PreparedMLP", _FakePreparedMLP)
    monkeypatch.setattr(glm54_moe_mod, "_shared_activation_mode", lambda _w: "silu")
    monkeypatch.setattr(
        glm54_moe_mod,
        "_expert_geometry",
        lambda _e: (glm54_moe_mod.NUM_EXPERTS, glm54_moe_mod.HIDDEN_SIZE, 512),
    )
    monkeypatch.setattr(glm54_moe_mod, "_is_trellismx_p8_experts", lambda _e: True)
    monkeypatch.setattr(glm54_moe_mod, "_b12x_p8_supports_skip_zero_scatter", lambda: True)

    fake_module = SimpleNamespace(
        gate=SimpleNamespace(
            num_experts=glm54_moe_mod.NUM_EXPERTS,
            top_k=glm54_moe_mod.TOP_K,
            routed_scaling_factor=glm54_moe_mod.ROUTED_SCALING_FACTOR,
            num_group=1,
            topk_group=1,
            norm_topk_prob=True,
        )
    )
    fake_weights = SimpleNamespace(
        shared=object(),
        router=torch.zeros((glm54_moe_mod.NUM_EXPERTS, glm54_moe_mod.HIDDEN_SIZE), dtype=torch.bfloat16),
        correction=torch.zeros((glm54_moe_mod.NUM_EXPERTS,), dtype=torch.float32),
        experts=object(),
        experts_a4_prefill=False,
    )
    source = torch.zeros((4, glm54_moe_mod.HIDDEN_SIZE), dtype=torch.bfloat16)
    fake_scratch = SimpleNamespace(
        output=torch.zeros_like(source),
        router_logits=torch.zeros((4, glm54_moe_mod.NUM_EXPERTS), dtype=torch.bfloat16),
        router=SimpleNamespace(
            ids=torch.zeros((4, glm54_moe_mod.TOP_K), dtype=torch.int32),
            weights=torch.zeros((4, glm54_moe_mod.TOP_K), dtype=torch.float32),
        ),
        routed=torch.zeros_like(source),
        shared=SimpleNamespace(
            gate_up=torch.zeros((4, 1024), dtype=torch.bfloat16),
            intermediate=torch.zeros((4, 512), dtype=torch.bfloat16),
            output=torch.zeros_like(source),
        ),
    )

    moe_prefill = glm54_moe_mod.PreparedGlm54Moe(
        fake_module,
        source,
        fake_weights,
        fake_scratch,
        session=None,
        name="glm54_prefill_moe",
        workspace=None,
        prefill=True,
    )
    assert recorded_init_kwargs[-1]["skip_zero_scatter"] is True
    moe_prefill.functional(session=None)
    assert moe_prefill.scratch is None
    call_order.clear()
    out = moe_prefill(source)
    # shared(0) = 1.0, routed(output=1.0) = 1.0 * 3.0 + 5.0 = 8.0 (asymmetric order check).
    assert call_order == ["shared", "routed"]
    assert torch.equal(out, torch.full_like(source, 8.0))
    assert recorded_expert_calls[-1]["skip_zero_scatter"] is True
    assert recorded_expert_calls[-1]["output"] is not None

    call_order.clear()
    out_sched = moe_prefill._run_schedule(source, schedule="serial")
    assert call_order == ["shared", "routed"]
    assert torch.equal(out_sched, torch.full_like(source, 8.0))
    assert recorded_expert_calls[-1]["skip_zero_scatter"] is True

    glm54_moe_mod.PreparedGlm54Moe(
        fake_module,
        source,
        fake_weights,
        fake_scratch,
        session=None,
        name="glm54_decode_moe",
        workspace=None,
        prefill=False,
    )
    assert recorded_init_kwargs[-1]["skip_zero_scatter"] is False
