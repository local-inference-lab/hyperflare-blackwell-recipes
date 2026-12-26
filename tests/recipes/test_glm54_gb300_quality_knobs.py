# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contracts for GLM-5.4 GB300 precision knobs, prompt logprobs, and recipe fixes."""

from __future__ import annotations

import ast
from dataclasses import replace
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hyperflare_recipes.components.sm103_cutedsl_moe import NVFP4_4O6_GSCALE_INV
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.glm54_gb300.bootstrap import Glm54PreparationConfig
from hyperflare_recipes.recipes.glm54_gb300.config import Glm54Config
from hyperflare_recipes.recipes.glm54_gb300.contract import VIDEO_SETTINGS
from hyperflare_recipes.recipes.glm54_gb300.generation import Glm54LmHeadScratch
from hyperflare_recipes.recipes.glm54_gb300.linear import Mxfp8Weight
from hyperflare_recipes.recipes.glm54_gb300.recipe import RECIPE, prepare as prepare_glm54
from hyperflare_recipes.recipes.glm54_gb300.weights import (
    Glm54ParallaxConfig,
    _maybe_quantize_linear,
    _moe_quant_scale_tensors,
)
from ignition.cli import parse_args
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def test_quality_knob_defaults_and_boolean_optional_cli():
    params = RECIPE.parameters
    assert params.mxfp8_dense is True
    assert params.mxfp8_shared_dense is True
    assert params.mxfp8_lm_head is False
    assert params.moe_quant_format == "nvfp4_static"
    assert params.indexer_schedule_reuse is False
    assert params.shadow_lookahead is True
    assert params.draft_snapshot is None
    parallax = Glm54ParallaxConfig()
    assert parallax.mxfp8_shared_dense is True
    assert parallax.mxfp8_lm_head is False
    assert parallax.moe_quant_format == "nvfp4_static"

    enabled = parse_args(
        [
            "export",
            "glm-5.4-nvfp4-gb300",
            "--mxfp8-lm-head",
            "--mxfp8-shared-dense",
            "--moe-quant-format",
            "nvfp4",
            "--indexer-schedule-reuse",
            "--draft-snapshot",
            "/tmp/example-dflash2",
        ],
        recipes=recipes(),
    )
    assert enabled.mxfp8_lm_head is True
    assert enabled.mxfp8_shared_dense is True
    assert enabled.moe_quant_format == "nvfp4"
    assert enabled.indexer_schedule_reuse is True
    assert enabled.draft_snapshot == "/tmp/example-dflash2"
    disabled = parse_args(
        [
            "export",
            "glm-5.4-nvfp4-gb300",
            "--no-mxfp8-lm-head",
            "--no-mxfp8-shared-dense",
            "--moe-quant-format",
            "nvfp4_static",
            "--no-indexer-schedule-reuse",
            "--no-shadow-lookahead",
        ],
        recipes=recipes(),
    )
    assert disabled.mxfp8_lm_head is False
    assert disabled.mxfp8_shared_dense is False
    assert disabled.moe_quant_format == "nvfp4_static"
    assert disabled.indexer_schedule_reuse is False
    assert disabled.shadow_lookahead is False


def test_preparation_decouples_precision_and_moe_quant_knobs():
    params = replace(
        RECIPE.parameters,
        mxfp8_dense=False,
        mxfp8_shared_dense=False,
        mxfp8_lm_head=True,
        moe_quant_format="nvfp4",
    )
    config = SimpleNamespace(parameters=params)
    parallax = Glm54PreparationConfig.parallax.fget(config)
    assert parallax.mxfp8_dense is False
    assert parallax.mxfp8_shared_dense is False
    assert parallax.mxfp8_lm_head is True
    assert parallax.moe_quant_format == "nvfp4"


def test_dflash2_requires_explicit_draft_snapshot_directory(tmp_path):
    import hyperflare_recipes.recipes.glm54_gb300.dflash as dflash

    assert not hasattr(dflash, "DEFAULT_DFLASH2_SNAPSHOT")

    with pytest.raises(ValueError, match="draft_snapshot"):
        replace(RECIPE.parameters, draft_snapshot="   ")

    # Dry-run CLI planning validates cleanly without a local draft checkpoint on disk.
    context = ParameterContext(world_size=1)
    RECIPE.parameters.validate(context)

    # An explicitly supplied non-existent --draft-snapshot fails closed during validation.
    missing_dir = tmp_path / "missing-draft"
    with pytest.raises(UsageError, match="does not exist"):
        replace(RECIPE.parameters, draft_snapshot=str(missing_dir)).validate(context)

    valid_dir = tmp_path / "dflash2-snapshot"
    valid_dir.mkdir()
    replace(RECIPE.parameters, draft_snapshot=str(valid_dir)).validate(context)

    # Export preparation and prepare_single_gpu fail closed when DFlash2 has no valid draft snapshot.
    import hyperflare_recipes.recipes.glm54_gb300.bootstrap as glm54_bootstrap
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive as derive_plan
    from ignition.planning import Gpu
    from hyperflare_recipes.recipes import ResolvedModel

    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    host = Host((Gpu(0, "Blackwell", "GPU-0", 256 << 30, 255 << 30, (10, 3)),), None)
    cfg_file = tmp_path / "flare.toml"
    cfg_file.write_text("")
    plan_missing = derive_plan(Configuration.load(cfg_file), model, host, gpus="0", parameters=RECIPE.parameters)
    with pytest.raises(UsageError, match="--draft-snapshot"):
        prepare_glm54(tmp_path, plan_missing, kernel_cache=tmp_path, progress=None)

    with pytest.raises(UsageError, match="does not exist"):
        replace(plan_missing, parameters=replace(RECIPE.parameters, draft_snapshot=str(missing_dir)))

    vanishing_dir = tmp_path / "vanishing-draft"
    vanishing_dir.mkdir()
    plan_vanishing = replace(plan_missing, parameters=replace(RECIPE.parameters, draft_snapshot=str(vanishing_dir)))
    vanishing_dir.rmdir()
    with pytest.raises(UsageError, match="does not exist"):
        prepare_glm54(tmp_path, plan_vanishing, kernel_cache=tmp_path, progress=None)

    cfg_missing = Glm54PreparationConfig(drafting=True, speculative_method="dflash2", draft_snapshot=None)
    assert cfg_missing.draft_snapshot is None
    with pytest.raises(ValueError, match="--draft-snapshot"):
        glm54_bootstrap.prepare_single_gpu(tmp_path, cfg_missing)

    with pytest.raises(ValueError, match="does not exist"):
        Glm54PreparationConfig(drafting=True, speculative_method="dflash2", draft_snapshot=missing_dir)

    cfg = Glm54PreparationConfig(drafting=True, speculative_method="dflash2", draft_snapshot=valid_dir)
    assert cfg.draft_snapshot == valid_dir


def test_video_settings_temporal_pair_pixel_limits():
    assert VIDEO_SETTINGS["min_pixels"] == 16 * 2 * 28 * 28
    assert VIDEO_SETTINGS["min_pixels"] == 25_088
    assert VIDEO_SETTINGS["max_pixels"] == 240_000 * 2 * 28 * 28
    assert VIDEO_SETTINGS["max_pixels"] == 376_320_000


def test_lm_head_bf16_fallback_and_mxfp8_toggle(monkeypatch):
    weight = torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32).to(torch.bfloat16)
    marker = object()
    monkeypatch.setattr(Mxfp8Weight, "from_bf16", classmethod(lambda cls, value, **kwargs: marker))
    assert _maybe_quantize_linear(weight, use_mxfp8=True, use_persistent=False) is marker
    bf16 = _maybe_quantize_linear(weight, use_mxfp8=False, use_persistent=False)
    assert bf16.dtype == torch.bfloat16
    assert torch.equal(bf16, weight)

    cfg = replace(Glm54Config(), vocab_size=4, hidden_size=32)
    scratch = Glm54LmHeadScratch.allocate(
        max_rows=2,
        config=cfg,
        device=torch.device("cpu"),
        workspace=torch.empty(0, dtype=torch.uint8),
    )
    hidden = torch.linspace(-1, 1, 2 * 32, dtype=torch.float32).reshape(2, 32).to(torch.bfloat16)
    logits = scratch.project(hidden, bf16)
    expected = torch.empty((2, 4), dtype=torch.bfloat16)
    torch.matmul(hidden, bf16.T, out=expected)
    assert logits.dtype == torch.bfloat16
    assert scratch.logits.dtype == torch.bfloat16
    assert torch.equal(logits, expected)

    # PreparedSampling binds these same BF16 logits; no FP8/FP32 sampling conversion is introduced.
    generation_source = Path(inspect.getfile(Glm54LmHeadScratch)).read_text()
    assert "PreparedSampling(\n            lm_head_scratch.logits[: self.rows]," in generation_source
    assert "self.completion.run(logits)" in generation_source


def _synthetic_scales():
    return (
        np.array([3.0, 5.0], dtype=np.float32),
        np.array([7.0, 11.0], dtype=np.float32),
        np.array([0.5, 0.5], dtype=np.float32),
        np.array([2.0, 4.0], dtype=np.float32),
    )


def test_nvfp4_static_scale_algebra_is_bit_identical():
    w13, w2, a1, a2 = _synthetic_scales()
    alpha13, alpha2, norm, gscale = _moe_quant_scale_tensors(w13, w2, a1, a2, "nvfp4_static")
    torch.testing.assert_close(alpha13, torch.from_numpy(w13 * float(a1[0])), rtol=0, atol=0)
    torch.testing.assert_close(alpha2, torch.from_numpy(w2 * a2), rtol=0, atol=0)
    torch.testing.assert_close(norm, torch.from_numpy(1.0 / np.maximum(a2, 1e-12)), rtol=0, atol=0)
    torch.testing.assert_close(
        gscale,
        torch.tensor([1.0 / max(float(a1[0]), 1e-12)], dtype=torch.float32),
        rtol=0,
        atol=0,
    )


def test_nvfp4_dynamic_uses_weight_only_scales_and_4o6_gscale():
    w13, w2, a1, a2 = _synthetic_scales()
    alpha13, alpha2, norm, gscale = _moe_quant_scale_tensors(w13, w2, a1, a2, "nvfp4")
    torch.testing.assert_close(alpha13, torch.from_numpy(w13), rtol=0, atol=0)
    torch.testing.assert_close(alpha2, torch.from_numpy(w2), rtol=0, atol=0)
    assert norm is None
    torch.testing.assert_close(
        gscale,
        torch.tensor([1.0 / (6.0 * 256)], dtype=torch.float32),
        rtol=0,
        atol=0,
    )
    assert gscale.item() == pytest.approx(NVFP4_4O6_GSCALE_INV)

    other13, other2, other_norm, other_gscale = _moe_quant_scale_tensors(
        w13,
        w2,
        np.array([1000.0, 1000.0], dtype=np.float32),
        np.array([1000.0, 1000.0], dtype=np.float32),
        "nvfp4",
    )
    assert torch.equal(alpha13, other13)
    assert torch.equal(alpha2, other2)
    assert other_norm is None
    assert torch.equal(gscale, other_gscale)
    with pytest.raises(ValueError, match="unsupported GLM-5.4 MoE quant_format"):
        _moe_quant_scale_tensors(w13, w2, a1, a2, "mxfp8")


def _quant_call_values(module) -> list[tuple[str, str]]:
    source = Path(inspect.getfile(module)).read_text()
    tree = ast.parse(source)
    values = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg in ("quant_format", "moe_quant_format"):
                values.append((keyword.arg, ast.unparse(keyword.value)))
    return values


def test_all_former_static_moe_call_sites_honor_selected_format():
    import hyperflare_recipes.recipes.glm54_gb300.bootstrap as bootstrap
    import hyperflare_recipes.recipes.glm54_gb300.decoder as decoder
    import hyperflare_recipes.recipes.glm54_gb300.mtp as mtp
    import hyperflare_recipes.recipes.glm54_gb300.weights as weights

    for module in (weights, decoder, bootstrap, mtp):
        values = _quant_call_values(module)
        assert values, module.__name__
        assert all(value != "'nvfp4_static'" and value != '"nvfp4_static"' for _, value in values)

    weight_values = _quant_call_values(weights)
    assert weight_values.count(("quant_format", "quant_format")) == 3
    assert weight_values.count(("quant_format", "parallax.moe_quant_format")) == 2
    assert _quant_call_values(decoder).count(("quant_format", "moe_quant_format")) == 1
    assert _quant_call_values(decoder).count(("quant_format", "weights.parallax.moe_quant_format")) == 1
    assert _quant_call_values(bootstrap).count(("quant_format", "parallax.moe_quant_format")) == 1
    assert _quant_call_values(bootstrap).count(("moe_quant_format", "parallax.moe_quant_format")) == 4
    assert _quant_call_values(mtp).count(("quant_format", "moe_quant_format")) == 1
    assert _quant_call_values(mtp).count(("quant_format", "weights.parallax.moe_quant_format")) == 1


def test_dynamic_gemm1_scratch_is_written_before_bounded_consumption():
    import hyperflare_recipes.components.sm103_cutedsl_moe as moe

    source = Path(inspect.getfile(moe)).read_text()
    assert 'need_gemm1_raw = quant_format != "nvfp4_static"' in source
    assert 'scratch["cdsl_hbm_gemm1_raw"]' in source
    assert "out=gemm1_out," in source
    assert "valid_rows=total_num_padded_tokens," in source
    assert "row_limits=tile_idx_to_mn_limit," in source
    assert "situ_beta=None," in inspect.getsource(
        __import__("hyperflare_recipes.recipes.glm54_gb300.decoder", fromlist=["PreparedGlm54Decoder"])
    )
    assert "situ_beta=None," in inspect.getsource(
        __import__("hyperflare_recipes.recipes.glm54_gb300.mtp", fromlist=["PreparedGlm54Mtp"])
    )


def test_indexer_schedule_reuse_is_guarded_and_forwarded():
    import hyperflare_recipes.recipes.glm54_gb300.bootstrap as bootstrap
    import hyperflare_recipes.recipes.glm54_gb300.decoder as decoder
    import hyperflare_recipes.recipes.glm54_gb300.mla as mla

    decoder_source = Path(inspect.getfile(decoder)).read_text()
    assert decoder_source.count(
        'compute_idx_schedule=(not idx_schedule_built) or not getattr(self, "indexer_schedule_reuse", False),'
    ) == 3
    mla_source = Path(inspect.getfile(mla)).read_text()
    guarded = "if compute_idx_schedule:\n                    flashinfer.compute_paged_mqa_logits_schedule("
    assert guarded in mla_source
    bootstrap_source = Path(inspect.getfile(bootstrap)).read_text()
    assert bootstrap_source.count("indexer_schedule_reuse=config.parameters.indexer_schedule_reuse,") == 2


def test_prompt_logprobs_scored_prefill_wiring_and_contract(monkeypatch):
    """Verify --prompt-logprobs wires SCORED_PREFILL graphs, buffers, contract, and BF16/MXFP8 lm_head scoring."""
    import hyperflare_recipes.recipes.glm54_gb300.bootstrap as bootstrap
    import hyperflare_recipes.recipes.glm54_gb300.contract as glm54_contract
    import hyperflare_recipes.recipes.glm54_gb300.generation as generation
    from hyperflare_recipes.components.prompt_logprobs import (
        BLOCK_ROWS,
        PROMPT_FIELDS,
        PromptScoring,
        prefill_modes,
        scored_prefill_capacities,
    )
    from hyperflare_recipes.recipes.glm54_gb300.pool import continuation_layout
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature

    # 1. CLI flag & Glm54PreparationConfig.prompt_logprobs propagation
    default_args = parse_args(["export", "glm-5.4-nvfp4-gb300"], recipes=recipes())
    enabled_args = parse_args(["export", "glm-5.4-nvfp4-gb300", "--prompt-logprobs"], recipes=recipes())
    assert bool(default_args.prompt_logprobs) is False
    assert bool(enabled_args.prompt_logprobs) is True
    cfg_off = Glm54PreparationConfig(
        parameters=replace(RECIPE.parameters, prompt_logprobs=replace(RECIPE.parameters.prompt_logprobs, enabled=False)),
        drafting=False,
    )
    cfg_on = Glm54PreparationConfig(
        parameters=replace(RECIPE.parameters, prompt_logprobs=replace(RECIPE.parameters.prompt_logprobs, enabled=True)),
        drafting=False,
    )
    assert cfg_off.prompt_logprobs is False
    assert cfg_on.prompt_logprobs is True

    # 2. PromptScoring.allocate allocates buffers ONLY when prompt_logprobs is enabled
    frame = torch.zeros(1, dtype=torch.int32)
    bufs_off: dict[str, torch.Tensor] = {}
    assert PromptScoring.allocate(cfg_off, torch.device("cpu"), bufs_off, frame=frame) is None
    assert "prompt_target_tokens" not in bufs_off
    assert "prompt_logprobs" not in bufs_off

    bufs_on: dict[str, torch.Tensor] = {}
    scoring = PromptScoring.allocate(cfg_on, torch.device("cpu"), bufs_on, frame=frame)
    assert scoring is not None
    assert bufs_on["prompt_target_tokens"].shape == (cfg_on.prefill_chunk_size,)
    assert bufs_on["prompt_target_tokens"].dtype == torch.int32
    assert bool((bufs_on["prompt_target_tokens"] == -1).all())
    assert bufs_on["prompt_logprobs"].shape == (2, cfg_on.prefill_chunk_size, PROMPT_FIELDS)
    assert bufs_on["prompt_logprobs"].dtype == torch.int32
    assert scoring.memory_report()["prompt_output_bytes"] == (
        bufs_on["prompt_target_tokens"].nbytes + bufs_on["prompt_logprobs"].nbytes
    )

    # 3. Bootstrap source wiring invariants: scored_prefill modes, MLA cap coverage (128), lm_head sizing, zero_ranges
    boot_src = Path(inspect.getfile(bootstrap)).read_text()
    assert "scoring = PromptScoring.allocate(" in boot_src
    assert 'if kind == "scored_prefill":' in boot_src
    assert "forward = PreparedScoredPrefill(forward, requests, inputs)" in boot_src
    assert 'fields = (*fields, "prompt_target_tokens")' in boot_src
    assert "for kind, _, caps in prefill_modes(prefills, (), scoring):" in boot_src
    assert 'scoring=scoring if kind == "scored_prefill" else None,' in boot_src
    assert "scored_caps = scored_prefill_capacities(max_prefill_cap) if config.prompt_logprobs else ()" in boot_src
    assert "*scored_caps," in boot_src
    assert "lm_head_rows = max(max_decode_cap, PROMPT_SCORING_BLOCK_ROWS) if config.prompt_logprobs else max_decode_cap" in boot_src
    assert "memory.update(scoring.memory_report())" in boot_src
    assert "*(scoring.zero_ranges() if scoring is not None else ())," in boot_src
    assert "close_resources=(scoring,) if scoring is not None else ()," in boot_src

    # 4. End-to-end ModelContract verification: SCORED_PREFILL omitted when off, present when on
    model_cfg = Glm54Config()
    layout = continuation_layout(model_cfg, mtp=False, dflash_config=None)
    mock_pool = SimpleNamespace(layout=layout)
    base_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "token_ids",
        "prefill_positions",
        "query_lengths",
        "sample_enabled",
        "sampling_grammar_mask",
    )

    def _build_contract(*, enable_scoring: bool):
        active_scoring = scoring if enable_scoring else None
        sigs: dict[str, GraphSignature] = {}
        for kind, _, caps in prefill_modes(cfg_on.prefill_capacities, (), active_scoring):
            for cap in caps:
                fields = (*base_fields, "prompt_target_tokens") if kind == "scored_prefill" else base_fields
                sigs[f"{kind}{cap}"] = GraphSignature(kind, 1, cap, fields, speculation_enabled=False)
        contract_bufs = {"completion_records": torch.zeros(1), "completion_logprobs": torch.zeros(1)}
        if enable_scoring:
            contract_bufs.update(bufs_on)
        return glm54_contract.prepare(sigs, contract_bufs, mock_pool)

    contract_off = _build_contract(enable_scoring=False)
    assert [g for g in contract_off["graphs"] if g["kind"] == p.SCORED_PREFILL] == []

    contract_on = _build_contract(enable_scoring=True)
    scored_graphs = [g for g in contract_on["graphs"] if g["kind"] == p.SCORED_PREFILL]
    expected_caps = scored_prefill_capacities(cfg_on.prefill_chunk_size)
    assert expected_caps == (128, 512, 2048, 8192)
    assert {g["graph"] for g in scored_graphs} == {f"scored_prefill{c}" for c in expected_caps}
    for graph in scored_graphs:
        in_bufs = {inp["buffer"] for inp in graph["inputs"]}
        out_kinds = {(out["buffer"], out["kind"]) for out in graph["outputs"]}
        assert "prompt_target_tokens" in in_bufs
        assert ("prompt_logprobs", p.PROMPT_LOGPROBS) in out_kinds
        assert ("completion_records", p.TEXT_TOKENS) in out_kinds

    # 5. PreparedGlm54PromptScoring blocked projection over BLOCK_ROWS=64 with real BF16 Glm54LmHeadScratch
    small_cfg = replace(Glm54Config(), vocab_size=8, hidden_size=32)
    lm_w = torch.randn((8, 32), dtype=torch.bfloat16)
    small_scratch = Glm54LmHeadScratch.allocate(
        max_rows=BLOCK_ROWS,
        config=small_cfg,
        device=torch.device("cpu"),
        workspace=torch.empty(0, dtype=torch.uint8),
    )
    undersized_scratch = Glm54LmHeadScratch.allocate(
        max_rows=16,
        config=small_cfg,
        device=torch.device("cpu"),
        workspace=torch.empty(0, dtype=torch.uint8),
    )
    recorded_chunks: list[tuple[int, int, torch.Tensor]] = []

    class _FakePromptReduction:
        def __init__(self, logits, targets, values, frame_t, *, start, vocabulary, offset, runtime, session, coordinator, name):
            assert vocabulary == 8
            assert int(offset.item()) == 0
            assert runtime is None
            self._start = start
            self._rows = int(logits.shape[0])

        def functional(self, *, session):
            start, rows = self._start, self._rows

            def _run(logits_chunk: torch.Tensor) -> None:
                assert tuple(logits_chunk.shape) == (rows, 8)
                recorded_chunks.append((start, rows, logits_chunk.clone()))

            return _run

    monkeypatch.setattr(generation, "PreparedPromptReduction", _FakePromptReduction)
    with pytest.raises(ValueError, match="lm_head_scratch.max_rows"):
        generation.PreparedGlm54PromptScoring(
            130,
            lm_w,
            undersized_scratch,
            scoring,
            vocabulary=8,
            session=None,
            name="scored_prefill130.prompt_scoring",
            device=torch.device("cpu"),
        )
    scorer = generation.PreparedGlm54PromptScoring(
        130,
        lm_w,
        small_scratch,
        scoring,
        vocabulary=8,
        session=None,
        name="scored_prefill130.prompt_scoring",
        device=torch.device("cpu"),
    )
    normed = torch.randn((130, 32), dtype=torch.bfloat16)
    scorer(normed)
    assert [(s, r) for s, r, _ in recorded_chunks] == [(0, 64), (64, 64), (128, 2)]
    expected_logits = torch.matmul(normed, lm_w.T)
    for start, rows, got in recorded_chunks:
        torch.testing.assert_close(got, expected_logits[start : start + rows], rtol=0, atol=0)

    # Verify PreparedGlm54Generation.forward calls prompt_scoring before sampling lm_head projection
    gen_src = inspect.getsource(generation.PreparedGlm54Generation.forward)
    assert gen_src.index("self.prompt_scoring(s.normed_hidden)") < gen_src.index("self.lm_head_scratch.project(sample_h")
