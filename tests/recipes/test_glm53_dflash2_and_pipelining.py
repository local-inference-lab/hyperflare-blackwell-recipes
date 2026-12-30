# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verification of GLM-5.3 DFlash2-MXFP8 loading, target capture, row-sharded prefill, and TerminalPrefill."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dflash2_weights import DraftWeights, validate_metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import terminal_prefill_capacities
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm53.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm53.draft_config import EXPECTED as DFLASH2_EXPECTED, load as load_draft_config
from hyperflare_recipes.recipes.glm53.pool import ContinuationPool, continuation_layout
from hyperflare_recipes.recipes.glm53.recipe import RECIPE
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

_DFLASH2_ENV = os.environ.get("FLARE_GLM53_DFLASH2_SNAPSHOT", "").strip()
DFLASH2_SNAPSHOT = Path(_DFLASH2_ENV).expanduser() if _DFLASH2_ENV else None
_CHECKPOINT_2375_ENV = os.environ.get("FLARE_GLM53_2375_SNAPSHOT", "").strip()
CHECKPOINT_2375 = Path(_CHECKPOINT_2375_ENV).expanduser() if _CHECKPOINT_2375_ENV else None


def _synthetic_dflash2_dir(tmp_path: Path) -> Path:
    draft_dir = tmp_path / "dflash2"
    draft_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * DFLASH2_EXPECTED["num_hidden_layers"],
        **DFLASH2_EXPECTED,
    }
    (draft_dir / "config.json").write_text(json.dumps(config))
    return draft_dir


requires_dflash2 = pytest.mark.skipif(
    DFLASH2_SNAPSHOT is None or not (DFLASH2_SNAPSHOT / "config.json").is_file(),
    reason="set FLARE_GLM53_DFLASH2_SNAPSHOT to a local GLM-5.3-Flash-DFlash2 checkpoint directory",
)
requires_cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on assigned CUDA GPU",
)


def _sm120_96g_gpus(count: int):
    from ignition import planning

    total = 96 << 30
    free = 95 * (1 << 30) + (512 << 20)
    return tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", f"GPU-WS-{index:04d}", total, free, (12, 0))
        for index in range(count)
    )


def test_glm53_online_mxfp8_disabled_and_dflash2_planning():
    from dataclasses import replace
    from ignition import planning
    from ignition.parameters import SpeculationParameters

    assert PreparationConfig().online_mxfp8 is False
    assert "dflash2" in RECIPE.speculative_methods
    model = resolve("glm-5.3-flash-trellismx-2375-qec")
    params = replace(
        model.recipe.parameters,
        max_concurrency=32,
        speculation=SpeculationParameters(
            draft_tokens=7, token_capacity=128, method="dflash2", mtp_only=True,
            max_draft_tokens=7, supported_methods=("mtp", "dflash2"),
        ),
        vision=replace(model.recipe.parameters.vision, language_model_only=True),
    )
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        _sm120_96g_gpus(2),
        selected=None,
        parameters=params,
        reserve_bytes=0,
    )
    assert planned.world_size == 2
    assert planned.fits is True
    assert planned.parameters.online_mxfp8.enabled is False
    assert planned.speculation.method == "dflash2"
    assert planned.costs.state_row_bytes == 102_286_336
    # DFlash2 retains the 11 target MLA KV layers (no layer-45 draft KV pool).
    assert planned.costs.page_bytes == 11 * (4 * 64 * 528 + 64 * 132)
    assert planned.page_tokens == 512


def _make_config(*, mtp=False, mtp_only=False, speculative_method="mtp", speculative_widths=(1, 2, 4, 8),
                 prefill_chunk_size=8192, context_parallel=True, max_active=4, prompt_logprobs=False,
                 row_shard_prefill=False, row_shard_attention=False, draft_snapshot=None):
    from dataclasses import replace
    from hyperflare_recipes.parameters import ContextParallelParameters
    from ignition.parameters import PromptLogprobsParameters, SpeculationParameters

    draft_tokens = max(speculative_widths) - 1
    spec = (
        SpeculationParameters(
            draft_tokens=draft_tokens,
            token_capacity=128,
            mtp_only=mtp_only,
            method=speculative_method,
            max_draft_tokens=max(draft_tokens, 7),
            supported_methods=("mtp", "dflash2"),
        )
        if mtp else None
    )
    params = replace(
        PreparationConfig().parameters,
        max_concurrency=max_active,
        prefill_chunk=prefill_chunk_size,
        prompt_logprobs=PromptLogprobsParameters(enabled=prompt_logprobs),
        speculation=spec,
        context_parallel=ContextParallelParameters(enabled=context_parallel),
        row_shard_prefill=row_shard_prefill,
        row_shard_attention=row_shard_attention,
    )
    return PreparationConfig(parameters=params, draft_snapshot=draft_snapshot)


def test_glm53_preparation_config_dflash2_and_8192_terminal_prefill(tmp_path):
    draft_dir = _synthetic_dflash2_dir(tmp_path)
    cfg = _make_config(
        mtp=True,
        mtp_only=True,
        speculative_method="dflash2",
        draft_snapshot=draft_dir,
        speculative_widths=(1, 2, 4, 8),
        prefill_chunk_size=8192,
        context_parallel=True,
    )
    assert cfg.prefill_capacities[-1] == 8192
    assert terminal_prefill_capacities(cfg.prefill_capacities, has_terminal_op=True) == tuple(
        c for c in cfg.prefill_capacities if c > 256
    )
    assert terminal_prefill_capacities(cfg.prefill_capacities, has_terminal_op=False) == ()
    # DFlash2 does not reserve extra MTP draft pages.
    plain = _make_config(mtp=False, prefill_chunk_size=8192, context_parallel=True)
    assert cfg.page_capacity == plain.page_capacity

    with pytest.raises(ValueError, match="draft checkpoint"):
        _make_config(mtp=True, speculative_method="dflash2", draft_snapshot=None)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_glm53_dflash2_pool_layout_matches_recipe_and_omits_draft_kv(world, tmp_path):
    draft_cfg = load_draft_config(_synthetic_dflash2_dir(tmp_path))
    kinds = tuple("indexed_attention" if index % 4 == 3 else "linear_attention" for index in range(45))
    layout = continuation_layout(kinds, world, mtp=False, draft_config=draft_cfg)
    assert layout.row_bytes == RECIPE.speculative_methods["dflash2"].ranks[world].state_row_bytes
    names = {region.name for region in layout.regions}
    assert not any(name.startswith("draft.") for name in names)
    for layer in range(5):
        for kind in ("key", "value"):
            reg = layout.region(f"draft{layer}.{kind}")
            assert reg.shape == (2048, 8 // world, 128)
            assert reg.dtype == torch.bfloat16
    assert layout.region("layer0.convolution").shape == (3 * (64 // world) * 128, 10)
    assert layout.region("layer3.index_tail").shape == (2, 12, 128)

    pool = ContinuationPool.allocate(("linear_attention", "indexed_attention"), world, 4, 2, "cpu",
                                     mtp=False, draft_config=draft_cfg)
    assert pool.draft is None
    assert pool.reserved_region("draft0.key").shape == (4, 2048, 8 // world, 128)
    assert pool.reserved_region("draft0.key").untyped_storage().data_ptr() == pool.backing.data_ptr()


@requires_dflash2
def test_glm53_dflash2_mxfp8_metadata_validation():
    draft_cfg = load_draft_config(DFLASH2_SNAPSHOT)
    manifest = inspect_indexed_checkpoint(DFLASH2_SNAPSHOT)
    linear_prefixes = validate_metadata(manifest, draft_cfg)
    assert len(linear_prefixes) == 47
    assert "fc" in linear_prefixes
    assert "candidate_selector.hidden_projection" in linear_prefixes
    assert "layers.0.attention_conv.kernel_projection" in linear_prefixes
    assert "layers.4.mlp.down_proj" in linear_prefixes


@requires_cuda
@requires_dflash2
@pytest.mark.parametrize("world_rank", [(1, 0), (2, 0), (2, 1)])
@torch.no_grad()
def test_glm53_dflash2_mxfp8_real_checkpoint_load_context_and_draft_cuda(world_rank):
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
    from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.dflash2 import DraftScratch, PreparedContext, PreparedDraft
    from hyperflare_recipes.components.dflash2_weights import _is_modelopt_mxfp8
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    world, rank = world_rank
    device = torch.device("cuda:0")
    draft_cfg = load_draft_config(DFLASH2_SNAPSHOT)
    shard = TensorParallelShard(rank, world)
    native_mxfp8 = _is_modelopt_mxfp8(draft_cfg.text)

    def _decode(w):
        if isinstance(w, MXFP8LinearWeight):
            return dequantize_mxfp8_rows_torch(w.weight.values, w.weight.scale_rows)[:, :w.in_features].bfloat16()
        return w

    def _shape(w):
        return (w.out_features, w.in_features) if isinstance(w, MXFP8LinearWeight) else tuple(w.shape)

    def _assert_weight_types_and_parity(obj, *, expect_body_mxfp8: bool, expect_aux_mxfp8: bool):
        body_cls = MXFP8LinearWeight if expect_body_mxfp8 else torch.Tensor
        aux_cls = MXFP8LinearWeight if expect_aux_mxfp8 else torch.Tensor
        assert isinstance(obj.projection, body_cls)
        assert isinstance(obj.context_kv, body_cls)
        assert isinstance(obj.selector["projection"], aux_cls)
        assert _shape(obj.projection) == (4096 // world, 20480)
        assert _shape(obj.selector["projection"]) == (256, 4096)
        for layer in obj.layers:
            assert isinstance(layer.qkv, body_cls)
            assert isinstance(layer.output, body_cls)
            assert isinstance(layer.mlp.gate_up, body_cls)
            assert isinstance(layer.mlp.down, body_cls)
            assert isinstance(layer.attention_conv["projection"], aux_cls)
            assert isinstance(layer.mlp_conv["projection"], aux_cls)
        decoded_ctx = _decode(obj.context_kv)
        q_width = (32 // world) * 128
        kv_width = 2 * (8 // world) * 128
        for idx, layer in enumerate(obj.layers):
            qkv_dec = _decode(layer.qkv)
            assert torch.equal(decoded_ctx[idx * kv_width:(idx + 1) * kv_width], qkv_dec[q_width:])

    if native_mxfp8:
        weights_obj = DraftWeights.load(DFLASH2_SNAPSHOT, draft_cfg, device, shard)
        _assert_weight_types_and_parity(weights_obj, expect_body_mxfp8=True, expect_aux_mxfp8=True)
    else:
        bf16_weights = DraftWeights.load(DFLASH2_SNAPSHOT, draft_cfg, device, shard, online_mxfp8=False)
        _assert_weight_types_and_parity(bf16_weights, expect_body_mxfp8=False, expect_aux_mxfp8=False)
        del bf16_weights
        weights_obj = DraftWeights.load(DFLASH2_SNAPSHOT, draft_cfg, device, shard, online_mxfp8=True)
        _assert_weight_types_and_parity(weights_obj, expect_body_mxfp8=True, expect_aux_mxfp8=False)

    # On TP1 run full end-to-end PreparedContext + PreparedDraft + CUDA graph capture/replay.
    if world != 1:
        return

    pool = ContinuationPool.allocate(("linear_attention", "indexed_attention"), 1, 3, 2, device,
                                     mtp=False, draft_config=draft_cfg)
    facade = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": 4096, "vocab_size": 154880}, draft=draft_cfg),
        draft=weights_obj,
        shard=shard,
    )
    torch.manual_seed(53)
    embedding = torch.randn((154880, 4096), device=device, dtype=torch.bfloat16) * 0.02
    head = torch.randn((154880, 4096), device=device, dtype=torch.bfloat16) * 0.02
    aux = torch.randn((16, 20480), device=device, dtype=torch.bfloat16) * 0.05
    ctx_meta = Metadata.allocate(16, 1, 1, device, samples=16)
    ctx_meta.set(
        torch.tensor([0], device=device), torch.tensor([12], device=device, dtype=torch.int32),
        torch.tensor([1], device=device), torch.zeros((1, 1), device=device, dtype=torch.int32),
        torch.arange(16, device=device, dtype=torch.int64).view(1, 16),
        torch.tensor([1], device=device, dtype=torch.int32),
    )
    counts = torch.tensor([12], device=device, dtype=torch.int32)
    draft_meta = Metadata.allocate(8, 1, 1, device, samples=8)
    draft_meta.set(
        torch.tensor([12], device=device), torch.tensor([8], device=device, dtype=torch.int32),
        torch.tensor([1], device=device), torch.zeros((1, 1), device=device, dtype=torch.int32),
        torch.tensor([[42, *([154856] * 7)]], device=device, dtype=torch.int64),
        torch.tensor([1], device=device, dtype=torch.int32),
    )
    arena = ScratchArena(device)
    examples = {}
    with PreparationSession(device=device, autotune=False) as session:
        ctx = PreparedContext(
            facade, aux, ctx_meta, pool,
            session=session, name="glm53.dflash.ctx", workspace=arena,
            runtime=None, coordinator=None, examples=examples,
        ).functional()
        d_scratch = DraftScratch.allocate(draft_cfg, shard, 8, device)
        draft = PreparedDraft(
            facade, d_scratch, draft_meta, pool,
            runtime=None, vocabulary_runtime=None, embedding_runtime=None,
            coordinator=None, session=session, name="glm53.dflash.draft",
            workspace=arena, embedding=embedding, head=head,
            output_multiplier=1.0, final_logit_softcapping=None,
            examples=examples, shortlist_only=True,
        )
        examples.clear()
        arena.finalize()

        out_unary = torch.empty((1, 8, 16), dtype=torch.float32, device=device)
        out_ids = torch.empty((1, 8, 16), dtype=torch.int64, device=device)
        out_scores = torch.empty((1, 16), dtype=torch.float32, device=device)

        def step():
            ctx(aux, counts, ctx_meta)
            (unary, ids), sel_features, _ = draft(draft_meta)
            scores = draft.selector.score_shortlist(
                torch.tensor([42], device=device, dtype=torch.int64), 1, sel_features, unary, ids
            )
            out_unary.copy_(unary)
            out_ids.copy_(ids)
            out_scores.copy_(scores)

        compiled = compile_forward(step)
        compiled()
        torch.cuda.synchronize()
        ref_unary, ref_ids, ref_scores = out_unary.clone(), out_ids.clone(), out_scores.clone()
        assert bool(torch.isfinite(ref_unary).all())
        assert bool(torch.isfinite(ref_scores).all())
        assert int(ref_ids.min()) >= 0 and int(ref_ids.max()) < 154880
        # Draft ring 0 slots [0..11] populated; slot 12 untouched.
        ring0 = pool.reserved_region("draft0.key")
        assert ring0[1, :12].float().abs().sum().item() > 0
        assert ring0[1, 12:].float().abs().sum().item() == 0

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        out_unary.zero_()
        out_ids.zero_()
        out_scores.zero_()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for stat in ("allocation.all.allocated", "allocation.all.freed"):
            assert before[stat] == after[stat], stat
        assert torch.equal(out_unary, ref_unary)
        assert torch.equal(out_ids, ref_ids)
        assert torch.equal(out_scores, ref_scores)
        graph.reset()


@requires_cuda
@torch.no_grad()
def test_glm53_layer_defer_post_residual_capture_parity_cuda():
    """PreparedGlmLayer(defer_post=True) followed by layer 1's attention_hc yields exact post-layer-0 residual."""
    from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC, PreparedMHCPost
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    tokens = 16
    gen = torch.Generator(device=device).manual_seed(101)
    src = (torch.randn((tokens, 4, 4096), generator=gen, device=device) * 0.05).bfloat16()
    mlp_out = (torch.randn((tokens, 4096), generator=gen, device=device) * 0.05).bfloat16()

    def rand_mhc():
        return MHCWeights(
            torch.randn((24, 16384), generator=gen, device=device, dtype=torch.float32) * 0.01,
            torch.ones((3,), device=device, dtype=torch.float32) * 0.01,
            torch.zeros((24,), device=device, dtype=torch.float32),
            torch.ones((4096,), device=device, dtype=torch.bfloat16),
        )

    w0, w1 = rand_mhc(), rand_mhc()
    s0 = MHCScratch.allocate(tokens, 4096, device)
    s1 = MHCScratch.allocate(tokens, 4096, device)
    post_out = torch.empty((tokens, 4, 4096), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    opts = dict(rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-5)
    with RecordedPreparationSession(
        device=device, checkpoint="glm53-mhc-capture-test",
        workload_schema="glm53-mhc-capture-v1", numerical_policy="default", autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        hc0 = PreparedMHC((src,), w0, s0, session=session, name="hc0", workspace=arena, **opts).functional()
        post0 = PreparedMHCPost(mlp_out, s0.residual, s0.post, s0.comb, post_out, session=session, name="post0").functional()
        hc1 = PreparedMHC((mlp_out, s0.residual, s0.post, s0.comb), w1, s1,
                          session=session, name="hc1", workspace=arena, **opts).functional()
        session.tune()

        res0, p0, c0, _ = hc0(src)
        explicit_post = post0(mlp_out, res0, p0, c0)
        fused_res, _, _, _ = hc1(mlp_out, res0, p0, c0)
        torch.cuda.synchronize()

    assert torch.allclose(fused_res.float(), explicit_post.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(fused_res.mean(dim=1).float(), explicit_post.mean(dim=1).float(), atol=1e-3, rtol=1e-3)


def test_glm53_dflash2_8192_export_cli_dry_run_cpu(monkeypatch, tmp_path):
    """Dry-run CPU verification of export CLI, planning, PreparationConfig, and contract for DFlash2+8192."""
    from dataclasses import replace
    from types import SimpleNamespace

    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.glm53 import contract as glm_contract
    from hyperflare_recipes.recipes.glm53 import recipe as glm_recipe
    from hyperflare_recipes.recipes.glm53.pool import continuation_layout
    from ignition import planning
    from ignition.cli import _parser
    from ignition.parameters import SpeculationParameters, VisionParameters
    from ignition.preparation import runtime_core_pb2 as contract_proto
    from ignition.preparation.execution import GraphSignature

    model = resolve("glm-5.3-flash-trellismx-2375-qec")
    parser = _parser(recipes=recipes(), recipe=model.recipe, checkpoint=model.checkpoint)
    args = parser.parse_args([
        "export",
        "glm-5.3-flash-trellismx-2375-qec",
        "--gpus", "0,1",
        "--speculative-method", "dflash2",
        "--prefill-chunk-size", "8192",
    ])
    assert args.command == "export"
    assert args.model == "glm-5.3-flash-trellismx-2375-qec"
    assert args.speculative_method == "dflash2"
    assert args.include_no_mtp is False
    assert args.prefill_chunk_size == 8192

    gpus = tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                     f"GPU-WS-{index:04d}", 96 << 30, (95 << 30) + (512 << 20), (12, 0))
        for index in range(2)
    )
    spec = SpeculationParameters(
        draft_tokens=5, token_capacity=128, method=args.speculative_method, mtp_only=not args.include_no_mtp,
        max_draft_tokens=7, supported_methods=("mtp", "dflash2"),
    )
    params = replace(
        model.recipe.parameters,
        max_concurrency=32,
        prefill_chunk=args.prefill_chunk_size,
        speculation=spec,
        vision=VisionParameters(language_model_only=False),
    )
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus,
        selected=(0, 1),
        parameters=params,
        reserve_bytes=0,
    )
    assert planned.world_size == 2
    assert planned.fits is True
    assert planned.prefill_chunk == 8192
    assert planned.parameters.online_mxfp8.enabled is False
    assert planned.page_tokens == 512
    assert planned.costs.state_row_bytes == 102_286_336
    assert planned.costs.page_bytes == 11 * (4 * 64 * 528 + 64 * 132)
    assert planned.speculation is not None
    assert planned.speculation.method == "dflash2"
    assert planned.speculation.mtp_only is True

    captured = {}

    def fake_prepare_group(snapshot, config, prepare_rank, **kwargs):
        captured["snapshot"] = snapshot
        captured["config"] = config
        captured["kwargs"] = kwargs
        return SimpleNamespace(memory_report={"ranks": [{"pages": 12000, "free_device_bytes": 1 << 30}] * 2})

    monkeypatch.setattr("ignition.preparation.rank_group.prepare_group", fake_prepare_group)
    monkeypatch.setattr("hyperflare_recipes.recipes.glm53.frontend.chat_template_asset",
                        lambda *a, **k: {"template": "stub"})
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    draft_dir = _synthetic_dflash2_dir(tmp_path)
    monkeypatch.setattr("hyperflare_recipes.recipes.glm53.draft_config.resolve_draft_snapshot",
                        lambda *a, **k: draft_dir)
    monkeypatch.setattr("ignition.preparation.checkpoint.checkpoint_assets_root",
                        lambda root, overlay=None: root)

    glm_recipe.prepare(checkpoint_dir, planned, compile_forwards=True, kernel_cache=None, progress=None)
    config = captured["config"]
    assert config.mtp is True
    assert config.mtp_only is True
    assert config.speculative_method == "dflash2"
    assert config.prefill_chunk_size == 8192
    assert config.prefill_capacities == (256, 512, 1024, 2048, 4096, 6144, 8192)
    assert terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=True) == (
        512, 1024, 2048, 4096, 6144, 8192,
    )
    assert config.online_mxfp8 is False
    assert config.stream_overlap is True
    assert config.context_parallel is True
    assert config.draft_snapshot == draft_dir

    # Verify contract dry-run with draft_lag=0, TERMINAL_PREFILL @ 8192, and mtp_only=True.
    draft_cfg = load_draft_config(draft_dir)
    kinds = tuple("indexed_attention" if index % 4 == 3 else "linear_attention" for index in range(45))
    layout = continuation_layout(kinds, 2, mtp=False, draft_config=draft_cfg)
    assert layout.row_bytes == 102_286_336
    pool = SimpleNamespace(layout=layout)
    signatures = {
        "prefill_8192": GraphSignature(
            kind="prefill", batch_capacity=1, token_capacity=8192,
            inputs=("token_ids", "positions", "token_slots", "requests", "query_start_loc",
                    "state_slots", "convolution_slots", "fresh", "accepted_tokens",
                    "state_indices", "initial_state_indices", "final_state_indices",
                    "checkpoint_state_indices", "checkpoint_offsets", "num_seqs", "num_tokens",
                    "page_tables", "sample_indices"),
            speculation_enabled=True,
        ),
        "terminal_prefill_8192": GraphSignature(
            kind="terminal_prefill", batch_capacity=1, token_capacity=8192,
            inputs=("token_ids", "positions", "token_slots", "requests", "query_start_loc",
                    "state_slots", "convolution_slots", "fresh", "accepted_tokens",
                    "state_indices", "initial_state_indices", "final_state_indices",
                    "checkpoint_state_indices", "checkpoint_offsets", "num_seqs", "num_tokens",
                    "page_tables", "sample_indices", "draft_mask", "draft_block", "context_length",
                    "context_positions", "target_context_offset"),
            speculation_enabled=True,
        ),
        "speculative_1x6": GraphSignature(
            kind="speculative", batch_capacity=1, token_capacity=6,
            inputs=("token_ids", "positions", "token_slots", "requests", "query_start_loc",
                    "state_slots", "convolution_slots", "fresh", "accepted_tokens",
                    "state_indices", "initial_state_indices", "final_state_indices",
                    "checkpoint_state_indices", "checkpoint_offsets", "num_seqs", "num_tokens",
                    "page_tables", "sample_indices", "draft_mask", "draft_block", "context_length",
                    "context_positions", "target_context_offset"),
            speculation_enabled=True,
        ),
    }
    contract = glm_contract.prepare(
        signatures, {"page_tables": None}, pool, page_tokens=512, draft_lag=0,
    )
    by_name = {g["graph"]: g for g in contract["graphs"]}
    assert by_name["prefill_8192"]["kind"] == contract_proto.PREFILL
    assert by_name["terminal_prefill_8192"]["kind"] == contract_proto.TERMINAL_PREFILL
    assert by_name["speculative_1x6"]["kind"] == contract_proto.SPECULATIVE
    assert by_name["speculative_1x6"]["draft_cursor"]["lag_tokens"] == 0
    assert not any(g["kind"] == contract_proto.DECODE for g in contract["graphs"])
    assert contract["cache"]["page_tokens"] == 512
    assert len(contract["cache"]["page_tables"]) == 1


def test_glm53_dflash2_w8_and_pcie_reduce_tokens_cpu(tmp_path):
    """Verify DFlash2 W=8 planning and PCIe all-reduce sizing below the DMA prefill threshold."""
    from dataclasses import replace
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.glm53.bootstrap import _pcie_reduce_tokens
    from ignition import planning
    from ignition.cli import _parser
    from ignition.parameters import SpeculationParameters, VisionParameters

    draft_dir = _synthetic_dflash2_dir(tmp_path)

    model = resolve("glm-5.3-flash-trellismx-2375-qec")
    parser = _parser(recipes=recipes(), recipe=model.recipe, checkpoint=model.checkpoint)
    args = parser.parse_args([
        "export",
        "glm-5.3-flash-trellismx-2375-qec",
        "--gpus", "0,1",
        "--speculative-method", "dflash2",
        "--mtp-draft-tokens", "7",
        "--prefill-chunk-size", "8192",
    ])
    assert args.mtp_draft_tokens == 7
    assert args.include_no_mtp is False
    params = replace(
        model.recipe.parameters,
        max_concurrency=32,
        prefill_chunk=args.prefill_chunk_size,
        speculation=SpeculationParameters(
            draft_tokens=args.mtp_draft_tokens,
            token_capacity=128,
            method=args.speculative_method,
            mtp_only=not args.include_no_mtp,
            max_draft_tokens=7,
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(language_model_only=False),
    )
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        _sm120_96g_gpus(2),
        selected=(0, 1),
        parameters=params,
        reserve_bytes=0,
    )
    assert planned.fits is True
    assert planned.speculation is not None
    assert planned.speculation.widths == (1, 2, 4, 8)
    assert planned.parameters.online_mxfp8.enabled is False

    cfg_8k = _make_config(
        mtp=True,
        mtp_only=True,
        speculative_method="dflash2",
        draft_snapshot=draft_dir,
        speculative_widths=planned.speculation.widths,
        prefill_chunk_size=8192,
        max_active=32,
        prompt_logprobs=True,
        context_parallel=True,
    )
    assert cfg_8k.speculative_widths == (1, 2, 4, 8)
    assert _pcie_reduce_tokens(cfg_8k, sample_rows=128, draft_rows=32 * 8) == 512

    cfg_small_chunk = _make_config(
        mtp=True,
        mtp_only=True,
        speculative_method="dflash2",
        draft_snapshot=draft_dir,
        speculative_widths=(1, 2, 3, 4, 5, 6, 7, 8),
        prefill_chunk_size=768,
        max_active=32,
        prompt_logprobs=False,
        context_parallel=True,
    )
    assert _pcie_reduce_tokens(cfg_small_chunk, sample_rows=128, draft_rows=32 * 8) == 768

    cfg_max_active = _make_config(
        mtp=True,
        mtp_only=True,
        speculative_method="dflash2",
        draft_snapshot=draft_dir,
        speculative_widths=(1, 2, 3, 4, 5, 6, 7, 8),
        prefill_chunk_size=8192,
        max_active=64,
        prompt_logprobs=True,
        context_parallel=True,
    )
    assert _pcie_reduce_tokens(cfg_max_active, sample_rows=128, draft_rows=64 * 8) == 512


def test_glm53_indexer_select_rows_scales_with_page_table_width():
    """Prefill DSA indexer uses 2048-row slices at TP2/TP4 1M context and caps TP1 to 1024."""
    from hyperflare_recipes.recipes.glm53.indexer import _select_rows

    assert _select_rows(1024) == 2048  # TP4 1M context
    assert _select_rows(2048) == 2048  # TP2 1M context
    assert _select_rows(4096) == 1024  # TP1 1M context
    assert _select_rows(16384) == 512  # Floor remains 512 rows


def test_glm53_candidate_slices_pcie_vs_roce_cpu():
    """Verify PCIe candidate gathers widen to 2048 rows while RoCE/head slices stay 512."""
    from hyperflare_recipes.recipes.glm53.dcp import CANDIDATE_SLICE_ROWS, SLICE_ROWS, ContextParallel, ContextShards
    from hyperflare_recipes.recipes.glm53.indexer import gather_candidates

    assert SLICE_ROWS == 512
    assert CANDIDATE_SLICE_ROWS == 2048
    shards = ContextShards(0, 2, torch.tensor([0], dtype=torch.int64))
    cp_pcie = ContextParallel(shards, heads=None, candidates=None, coordinator=None, remote=False)
    cp_roce = ContextParallel(shards, heads=None, candidates=None, coordinator=None, remote=True)
    assert cp_pcie.slices(4096) == [(s, s + 512) for s in range(0, 4096, 512)]
    assert cp_pcie.candidate_slices(4096) == [(0, 2048), (2048, 4096)]
    assert cp_roce.candidate_slices(4096) == [(s, s + 512) for s in range(0, 4096, 512)]

    seen_slices = []

    class RecordingGather:
        def __call__(self, source, output=None):
            seen_slices.append(tuple(source.shape))
            output[:, :source.shape[1]].copy_(source)
            output[:, source.shape[1]:].copy_(source)
            return output

    cand = torch.randn((4096, 512, 2), dtype=torch.float32)
    slices = cp_pcie.candidate_slices(4096)
    gathered = gather_candidates([RecordingGather(), RecordingGather()], slices, cand, (4096, 1024, 2))
    assert seen_slices == [(2048, 2048), (2048, 2048)]
    assert torch.equal(gathered[:, :512].view(torch.int32), cand.view(torch.int32))
    assert torch.equal(gathered[:, 512:].view(torch.int32), cand.view(torch.int32))


@requires_cuda
@torch.no_grad()
def test_sparse_mla_functional_zero_copy_in_scratch_parity_cuda():
    """Functional extend PreparedSparseMLA aliases scratch output directly with bit-exact parity and 0-length safety."""
    from b12x.attention import sparse_mla
    from hyperflare_recipes.components.sparse_mla import PreparedLatentCacheWriter, PreparedSparseMLA
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    rows, heads = 2048, 32
    records = ((rows + 63) // 64) * 64
    torch.manual_seed(91)
    source = (torch.randn((rows, 512), device=device) * 0.1).bfloat16()
    query = (torch.randn((rows, heads, 512), device=device) * 0.1).bfloat16()
    cache = torch.zeros((records // 64, 64, 528), dtype=torch.uint8, device=device)
    slots = torch.arange(rows, dtype=torch.int64, device=device)
    selected = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    visible = min(rows, 2051)
    selected[:, :visible] = slots[:visible].to(torch.int32)
    lengths = torch.arange(1, rows + 1, dtype=torch.int32, device=device).clamp_max(2051)
    # Include zero-length tail rows to verify zero-copy scratch aliasing outputs exact zeros without pre-zeroing.
    lengths[-4:] = 0
    selected[-4:, :] = -1
    out_eager = torch.empty_like(query)
    out_func = torch.empty_like(query)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-zero-copy",
            workload_schema="glm-latent-v1", numerical_policy="default", autotune_effort="off") as session:
        session.register_scratch(arena)
        writer = PreparedLatentCacheWriter(source, cache, slots, session=session, name="cache-write")
        caps = sparse_mla.Caps(device=device, num_q_heads=heads, max_q_rows=rows, max_width=2051,
            softmax_scale=256**-.5, max_batch=rows, max_kv_rows=records, kv_dtype=torch.uint8,
            head_dim=512, v_head_dim=512, page_size=64, model_type=sparse_mla.ModelType.GLM_NEXT,
            cache_record_bytes=528, mode="extend")
        attn_eager = PreparedSparseMLA(query, cache, selected, lengths, lengths, out_eager,
            caps=caps, session=session, name="attn-eager", workspace=arena)
        attn_func = PreparedSparseMLA(query, cache, selected, lengths, lengths, out_func,
            caps=caps, session=session, name="attn-func", workspace=arena).functional(session=session)
        session.tune()
        assert attn_func._scratch_output_view is not None
        writer()
        ref = attn_eager().clone()

        def run_func():
            out_func.copy_(attn_func(query, selected, lengths, lengths))

        compiled = compile_forward(run_func)
        compiled()
        torch.cuda.synchronize()
        assert torch.equal(out_func, ref)
        assert not out_func[-4:].count_nonzero()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        out_func.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_func, ref)
        assert not out_func[-4:].count_nonzero()
        graph.reset()


@pytest.mark.parametrize("layout_kind,tokens,count", [
    ("quarters", 16384, 9000),
    ("quarters", 16384, 16384),
    ("quarters", 16384, 700),
    ("halves_interleaved", 8192, 5500),
    ("halves_interleaved", 8192, 8192),
    ("serial_shard", 4096, 2500),
])
def test_glm53_row_shard_dflash2_context_capture_bit_exact_cpu(layout_kind, tokens, count):
    """Row-sharded DFlash2 context capture matches unsharded PreparedContextCapture bit-for-bit."""
    from hyperflare_recipes.components.dflash2 import PreparedContextCapture
    from hyperflare_recipes.recipes.glm53.dflash import CaptureMetadata
    from hyperflare_recipes.recipes.glm53.stack import PreparedDecoder

    torch.manual_seed(5300 + count)
    world = 2
    window = 2048
    target_layers = (2, 10, 18, 26, 34)
    # Build synthetic [tokens, 4, 4096] residuals per captured layer with a simple per-token hc_head.
    full_residuals = [
        (torch.randn((tokens, 4, 4096), dtype=torch.float32) * 0.1).bfloat16()
        for _ in target_layers
    ]
    language = SimpleNamespace(hc_head=lambda x: x.mean(dim=2))

    positions = torch.full((tokens,), -1, dtype=torch.int64)
    positions[:count] = torch.arange(count, dtype=torch.int64)
    capture_meta = CaptureMetadata(
        positions=positions,
        starts=torch.zeros(1, dtype=torch.int64),
        lengths=torch.tensor([count], dtype=torch.int32),
        requests=torch.zeros(tokens, dtype=torch.int64),
        state_rows=torch.ones(1, dtype=torch.int64),
        query_start_loc=torch.tensor([0, count], dtype=torch.int32),
    )

    ref_cap = PreparedContextCapture(capture_meta, 4096 * len(target_layers), window, compact_prefill=True)
    ref_state = ref_cap.begin(capture_meta)
    for col_idx, res in enumerate(full_residuals):
        ref_cap(ref_state, language.hc_head(res[:, None]).squeeze(1), col_idx * 4096)
    expected = ref_state[0]

    # Run per-rank _capture_sharded_parts and simulate BF16 all-reduce across TP2 ranks.
    rank_outputs = []
    for rank in range(world):
        dec = object.__new__(PreparedDecoder)
        dec.tokens = tokens
        dec.half_tokens = tokens // 2 if layout_kind != "serial_shard" else 0
        dec.weights = SimpleNamespace(shard=TensorParallelShard(rank, world))
        dec._capture_rank_index = torch.tensor([rank], dtype=torch.int64)
        dec.context_layers = target_layers
        dec.context_capture = ref_cap
        dec.contiguous_shards = layout_kind == "quarters"
        dec.shard_rows = (
            torch.arange(*dec.weights.shard.partition(tokens))
            if layout_kind == "serial_shard" else None
        )
        state = ref_cap.begin(capture_meta)
        for col_idx, res in enumerate(full_residuals):
            if layout_kind == "quarters":
                base = rank * (tokens // world)
                q = tokens // (4 * world)
                parts = tuple(res[base + i * q:base + (i + 1) * q] for i in range(4))
            elif layout_kind == "halves_interleaved":
                first, last = dec.weights.shard.partition(tokens // 2)
                parts = (res[first:last], res[tokens // 2 + first:tokens // 2 + last])
            else:
                first, last = dec.weights.shard.partition(tokens)
                parts = (res[first:last],)
            dec._capture_sharded_parts(language, state, parts, col_idx * 4096)
        rank_outputs.append(state[0])

    # Simulated TP2 all-reduce (sum in fp32 -> bf16, matching DmaAllReduce).
    reduced = (rank_outputs[0].float() + rank_outputs[1].float()).bfloat16()
    assert torch.equal(reduced, expected)


@pytest.mark.parametrize("chunk", [8192, 16384, 32768])
def test_glm53_dflash2_row_shard_16k_32k_cli_and_config_cpu(chunk, tmp_path):
    """Verify --row-shard-prefill --row-shard-attention + DFlash2 planning/config for 8K/16K/32K."""
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.glm53.bootstrap import _pcie_reduce_tokens
    from ignition.cli import _parser

    model = resolve("glm-5.3-flash-trellismx-2375-qec")
    parser = _parser(recipes=recipes(), recipe=model.recipe, checkpoint=model.checkpoint)
    args = parser.parse_args([
        "export",
        "glm-5.3-flash-trellismx-2375-qec",
        "--gpus", "0,1",
        "--speculative-method", "dflash2",
        "--mtp-draft-tokens", "7",
        "--prefill-chunk-size", str(chunk),
        "--row-shard-prefill",
        "--row-shard-attention",
    ])
    assert args.prefill_chunk_size == chunk
    assert args.row_shard_prefill is True
    assert args.row_shard_attention is True
    cfg = _make_config(
        mtp=True,
        mtp_only=True,
        speculative_method="dflash2",
        draft_snapshot=_synthetic_dflash2_dir(tmp_path),
        speculative_widths=(1, 2, 3, 4, 5, 6, 7, 8),
        prefill_chunk_size=chunk,
        max_active=32,
        context_parallel=True,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    assert cfg.row_shard_prefill is True
    assert cfg.row_shard_attention is True
    assert cfg.prefill_chunk_size == chunk
    assert cfg.online_mxfp8 is False
    # PCIe all-reduce runtime stays bounded at 512 rows even for 16K/32K chunks.
    assert _pcie_reduce_tokens(cfg, sample_rows=128, draft_rows=32 * 8) == 512


def test_glm53_dflash_target_scratch_adapter_and_draft_embedding_cpu():
    """CPU unit tests for _TargetScratchAdapter and zero-offset TP draft_embedding in glm53/dflash.py."""
    from hyperflare_recipes.recipes.glm53.dflash import _TargetScratchAdapter, draft_embedding

    calls = []

    class FakeScratch:
        local_logits = torch.empty((4, 32), dtype=torch.bfloat16)

        def rows(self, tokens, mode, *, sample_rows):
            calls.append((tokens, mode, sample_rows))
            return ("rows", tokens, mode, sample_rows)

    scratch = FakeScratch()
    adapter = _TargetScratchAdapter(scratch)
    assert adapter.local_logits is scratch.local_logits
    assert adapter.rows(16, 4) == ("rows", 16, "decode", 4)
    assert calls == [(16, "decode", 4)]

    full_embed = torch.arange(8 * 256, dtype=torch.bfloat16).view(8, 256)
    shard0 = TensorParallelShard(0, 2)
    shard1 = TensorParallelShard(1, 2)
    part0 = draft_embedding(full_embed, shard0)
    part1 = draft_embedding(full_embed, shard1)
    assert part0.shape == (8, 128) and part1.shape == (8, 128)
    assert part0.is_contiguous() and part1.is_contiguous()
    assert part0.storage_offset() == 0 and part1.storage_offset() == 0
    assert torch.equal(part0, full_embed[:, :128])
    assert torch.equal(part1, full_embed[:, 128:])


def test_glm53_dflash_prepared_target_metadata_cpu():
    """PreparedTarget._target_metadata converts DFlash2 Metadata into DecoderMetadata with exact masks and dtypes."""
    from hyperflare_recipes.recipes.glm53.dcp import ContextShards
    from hyperflare_recipes.recipes.glm53.dflash import PreparedTarget

    target = object.__new__(PreparedTarget)
    target.rows = 3
    target.verification_columns = 8
    target.owner = SimpleNamespace(shards=ContextShards())

    # 3 rows (row 0 active len 2, row 1 inactive len 0, row 2 active len 1), 6 total token slots.
    meta = SimpleNamespace(
        token_ids=torch.tensor([10, 11, 12, 0, 0, 0], dtype=torch.int64),
        sample_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
        lengths=torch.tensor([2, 0, 1], dtype=torch.int32),
        positions=torch.tensor([0, 1, 256, -1, -1, -1], dtype=torch.int64),
        requests=torch.tensor([0, 0, 2, -1, -1, -1], dtype=torch.int64),
        state_rows=torch.tensor([5, 7, 9], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2, 2, 3], dtype=torch.int32),
        live_counts=torch.tensor([3, 2], dtype=torch.int32),
        page_table=torch.tensor([
            [4, 5],
            [6, 7],
            [8, 9],
        ], dtype=torch.int32),
    )

    out = target._target_metadata(meta)
    assert out.token_ids is meta.token_ids
    assert out.sample_indices is meta.sample_indices

    g = out.recurrent
    assert g.state_indices.shape == (3, 8)
    assert g.state_indices[:, 0].tolist() == [5, 0, 9]
    assert int(g.state_indices[:, 1:].abs().sum().item()) == 0
    assert g.convolution_slots.tolist() == [5, -1, 9]
    assert g.initial_state_indices.tolist() == [5, 0, 9]
    assert g.final_state_indices.tolist() == [5, 0, 9]
    assert g.fresh.tolist() == [False, False, False]
    assert g.accepted_tokens.tolist() == [1, 1, 1]
    assert g.num_seqs.tolist() == [2]
    assert g.num_tokens.tolist() == [3]

    idx = out.indexed
    assert idx.positions.dtype == torch.int64
    assert idx.token_slots.dtype == torch.int64
    assert idx.requests.dtype == torch.int32
    assert idx.state_slots.dtype == torch.int64
    assert idx.query_start_loc.dtype == torch.int32
    assert idx.block_table.dtype == torch.int32
    # Row 0 positions 0, 1 map to page_table[0, 0] = 4 -> slots 4*256 + 0, 4*256 + 1;
    # Row 2 position 256 maps to page_table[2, 1] = 9 -> slot 9*256 + 0; invalid positions -> -1.
    assert idx.token_slots.tolist() == [4 * 256, 4 * 256 + 1, 9 * 256, -1, -1, -1]
    assert idx.requests.tolist() == [0, 0, 2, 0, 0, 0]
    assert idx.state_slots.tolist() == [5, -1, 9]


def test_prepared_draft_with_explicit_templates_skips_pool_draft0_probe_cpu(monkeypatch, tmp_path):
    """PreparedDraft must not probe pool.reserved_region('draft0.key') when explicit templates are supplied."""
    from hyperflare_recipes.components import dflash2 as dflash2_mod

    draft_cfg = load_draft_config(_synthetic_dflash2_dir(tmp_path))
    probed = []

    class PoolWithoutDraft0:
        def reserved_region(self, name):
            probed.append(name)
            raise KeyError(name)

    class StubOp:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(dflash2_mod, "PreparedShardedEmbedding", StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedGroupedConvolution", StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedMLP", StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedAllReduce", StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedVocabularyProjection", StubOp)
    monkeypatch.setattr(dflash2_mod, "PreparedCandidateSelector", StubOp)
    monkeypatch.setattr(dflash2_mod, "_norm", lambda *a, **k: StubOp())

    hidden = torch.zeros((8, 4096), dtype=torch.bfloat16)
    explicit_templates = SimpleNamespace(
        local_embedding=hidden,
        embedding=hidden,
        normalized=hidden,
        convolution={"before": hidden},
        mlp=SimpleNamespace(gate_up=hidden, intermediate=hidden, output=hidden),
        output=hidden,
        hidden=hidden,
        local_logits=torch.zeros((8, 154880), dtype=torch.bfloat16),
        gathered_logits=torch.zeros((8, 154880), dtype=torch.float32),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_cfg),
        shard=TensorParallelShard(0, 1),
        draft=SimpleNamespace(
            layers=(
                SimpleNamespace(
                    input_norm=object(),
                    post_attention_norm=object(),
                    attention_conv=object(),
                    mlp_conv=object(),
                    mlp=SimpleNamespace(gate_up=object(), down=object()),
                ),
            ),
            norm=object(),
            selector=object(),
        ),
    )
    scratch = SimpleNamespace(
        logit_shape=(8, 154880),
        tokens=8,
        hidden_size=4096,
        vocabulary_size=154880,
        local_vocabulary_size=154880,
        block_size=8,
    )
    metadata = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int64),
        token_ids=torch.zeros((8,), dtype=torch.int64),
        live_counts=torch.tensor([8, 1], dtype=torch.int32),
    )

    draft = dflash2_mod.PreparedDraft(
        weights,
        scratch,
        metadata,
        PoolWithoutDraft0(),
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=None,
        name="test.draft",
        workspace=None,
        embedding=torch.zeros((16, 4096), dtype=torch.bfloat16),
        head=torch.zeros((16, 4096), dtype=torch.bfloat16),
        output_multiplier=1.0,
        final_logit_softcapping=None,
        templates=explicit_templates,
        attention_factory=lambda *a, **k: StubOp(),
        shortlist_only=False,
    )
    assert probed == []
    assert len(draft.layers) == 1


def test_sparse_mla_in_scratch_bounds_guard_cpu(monkeypatch):
    """_finalize_functional disables scratch aliasing on out-of-bounds, unaligned, or mismatched-caps layouts."""
    import sys
    import types

    from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA

    rows, heads, v_dim = 4, 2, 16
    out_bytes = rows * heads * v_dim * torch.bfloat16.itemsize  # 256
    lse_bytes = rows * heads * 4  # 32

    def _run_case(
        scratch_nbytes,
        out_off,
        lse_off,
        *,
        return_lse,
        caps_rows=rows,
        caps_heads=heads,
        caps_v_dim=v_dim,
        lse_shape=None,
        scratch_shape=None,
        has_extra_cache=False,
    ):
        fake_state = SimpleNamespace(
            caps=SimpleNamespace(
                head_major_output=False,
                dtype=torch.bfloat16,
                max_q_rows=caps_rows,
                num_q_heads=caps_heads,
                v_head_dim=caps_v_dim,
            ),
            layout=SimpleNamespace(
                layout=SimpleNamespace(
                    split=False,
                    output_offset_bytes=out_off,
                    final_lse_offset_bytes=lse_off,
                ),
            ),
        )
        prep_mod = types.ModuleType("b12x.attention.sparse_mla._preparation")
        prep_mod.state = lambda plan, device: fake_state
        monkeypatch.setitem(sys.modules, "b12x.attention.sparse_mla._preparation", prep_mod)

        op = object.__new__(PreparedSparseMLA)
        op.has_extra_cache = has_extra_cache
        shape = (scratch_nbytes,) if scratch_shape is None else scratch_shape
        op.plan = SimpleNamespace(
            scratch_specs=lambda: (SimpleNamespace(shape=shape, dtype=torch.uint8),)
        )
        op.inputs = {"kv_cache": torch.empty(1, dtype=torch.uint8), "attention_sink": None}
        if has_extra_cache:
            op.inputs["extra_kv_cache"] = torch.empty(1, dtype=torch.uint8)
        op.output_layout = ((rows, heads, v_dim), (heads * v_dim, v_dim, 1), torch.bfloat16)
        op.return_lse = return_lse
        effective_lse_shape = (rows, heads) if lse_shape is None else lse_shape
        op.lse_layout = (effective_lse_shape, (effective_lse_shape[1], 1)) if return_lse else None
        op.output = op.lse = op.binding = op._finalize = None
        op._finalize_functional()
        return op._scratch_output_view, op._scratch_lse_view

    # In-bounds, dtype-aligned output and LSE views enable scratch aliasing.
    out_view, lse_view = _run_case(512, 0, 256, return_lse=True)
    assert out_view == (0, out_bytes, (rows, heads, v_dim), torch.bfloat16)
    assert lse_view == (256, 256 + lse_bytes, (rows, heads))

    # Out-of-bounds or negative output offset disables scratch aliasing.
    assert _run_case(out_bytes - 2, 0, 0, return_lse=False) == (None, None)
    assert _run_case(512, 512 - out_bytes + 2, 0, return_lse=False) == (None, None)
    assert _run_case(512, -16, 256, return_lse=False) == (None, None)

    # Out-of-bounds or negative LSE offset disables both views when return_lse=True.
    assert _run_case(out_bytes + lse_bytes - 4, 0, out_bytes, return_lse=True) == (None, None)
    assert _run_case(512, 0, -4, return_lse=True) == (None, None)

    # Unaligned output (BF16 = 2B) or LSE (FP32 = 4B) byte offsets disable scratch aliasing.
    assert _run_case(512, 1, 256, return_lse=False) == (None, None)
    assert _run_case(512, 0, 258, return_lse=True) == (None, None)

    # Overlapping output and LSE byte spans inside scratch disable scratch aliasing.
    assert _run_case(512, 0, 0, return_lse=True) == (None, None)
    assert _run_case(512, 0, out_bytes - 4, return_lse=True) == (None, None)
    assert _run_case(512, lse_bytes - 4, 0, return_lse=True) == (None, None)

    # Mismatched caps dimensions against output_layout or lse_layout disable scratch aliasing.
    assert _run_case(512, 0, 256, return_lse=False, caps_rows=rows - 1) == (None, None)
    assert _run_case(512, 0, 256, return_lse=False, caps_heads=heads + 1) == (None, None)
    assert _run_case(512, 0, 256, return_lse=False, caps_v_dim=v_dim * 2) == (None, None)
    assert _run_case(512, 0, 256, return_lse=True, lse_shape=(rows + 1, heads)) == (None, None)
    assert _run_case(512, 0, 256, return_lse=True, lse_shape=(rows, heads + 1)) == (None, None)

    # Non-1D uint8 scratch layouts disable 1D byte-slice aliasing.
    assert _run_case(512, 0, 256, return_lse=True, scratch_shape=(2, 256)) == (None, None)

    # Dual-bank sparse MLA plans disable single-bank in-scratch aliasing.
    assert _run_case(512, 0, 256, return_lse=True, has_extra_cache=True) == (None, None)


def test_dflash2_mxfp8_manifest_validation_synthetic_cpu(tmp_path):
    """Synthetic tmp_path coverage for validate_metadata across MXFP8 and BF16 draft checkpoints."""
    draft_dir = tmp_path / "dflash2-mxfp8"
    draft_dir.mkdir()
    config = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * DFLASH2_EXPECTED["num_hidden_layers"],
        "quantization_config": {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None},
        },
        **DFLASH2_EXPECTED,
    }
    (draft_dir / "config.json").write_text(json.dumps(config))
    draft_cfg = load_draft_config(draft_dir)

    c = draft_cfg.text
    h, i = c["hidden_size"], c["intermediate_size"]
    q, kv, head = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"], c["head_dim"]
    d = c["dflash_config"]
    linear_shapes = {
        "fc": (h, h * len(draft_cfg.target_layers)),
        "candidate_selector.hidden_projection": (d["selector_rank"], h),
    }
    bf16_tensors = {
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], d["selector_rank"]),
        "candidate_selector.successor_codebook": (c["vocab_size"], d["selector_rank"]),
    }
    for layer in range(draft_cfg.layers):
        p = f"layers.{layer}."
        linear_shapes.update({
            f"{p}self_attn.q_proj": (q, h),
            f"{p}self_attn.k_proj": (kv, h),
            f"{p}self_attn.v_proj": (kv, h),
            f"{p}self_attn.o_proj": (h, q),
            f"{p}mlp.gate_proj": (i, h),
            f"{p}mlp.up_proj": (i, h),
            f"{p}mlp.down_proj": (h, i),
            f"{p}attention_conv.kernel_projection": (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
            f"{p}mlp_conv.kernel_projection": (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
        })
        bf16_tensors.update({
            f"{p}self_attn.q_norm.weight": (head,),
            f"{p}self_attn.k_norm.weight": (head,),
            f"{p}input_layernorm.weight": (h,),
            f"{p}post_attention_layernorm.weight": (h,),
            f"{p}attention_conv.base_kernel": (2, d["conv_kernel_size"], h),
            f"{p}mlp_conv.base_kernel": (2, d["conv_kernel_size"], h),
        })

    def _build_mxfp8_manifest(scale_dtype="U8"):
        tensors = {name: SimpleNamespace(shape=shape, dtype="BF16") for name, shape in bf16_tensors.items()}
        for prefix, shape in linear_shapes.items():
            tensors[f"{prefix}.weight"] = SimpleNamespace(shape=shape, dtype="F8_E4M3")
            tensors[f"{prefix}.weight_scale"] = SimpleNamespace(shape=(shape[0], shape[1] // 32), dtype=scale_dtype)
        return SimpleNamespace(tensors=tensors)

    # Both U8 and F8_E8M0 scale dtypes are accepted and return all 47 linear prefixes.
    for scale_dtype in ("U8", "F8_E8M0"):
        prefixes = validate_metadata(_build_mxfp8_manifest(scale_dtype), draft_cfg)
        assert prefixes == set(linear_shapes)
        assert len(prefixes) == 47

    # Missing scale tensor fails tensor-name validation.
    missing_scale = _build_mxfp8_manifest()
    del missing_scale.tensors["fc.weight_scale"]
    with pytest.raises(ValueError, match="tensor names disagree"):
        validate_metadata(missing_scale, draft_cfg)

    # Non-FP8 linear weight fails storage-dtype validation.
    wrong_weight = _build_mxfp8_manifest()
    wrong_weight.tensors["fc.weight"] = SimpleNamespace(shape=linear_shapes["fc"], dtype="BF16")
    with pytest.raises(ValueError, match="requires F8_E4M3 storage"):
        validate_metadata(wrong_weight, draft_cfg)

    # Invalid scale dtype or shape fails MXFP8 scale validation.
    wrong_scale_dtype = _build_mxfp8_manifest()
    wrong_scale_dtype.tensors["fc.weight_scale"] = SimpleNamespace(
        shape=(linear_shapes["fc"][0], linear_shapes["fc"][1] // 32), dtype="BF16"
    )
    with pytest.raises(ValueError, match="requires U8/F8_E8M0 scales"):
        validate_metadata(wrong_scale_dtype, draft_cfg)

    wrong_scale_shape = _build_mxfp8_manifest()
    wrong_scale_shape.tensors["fc.weight_scale"] = SimpleNamespace(
        shape=(linear_shapes["fc"][0], linear_shapes["fc"][1] // 16), dtype="U8"
    )
    with pytest.raises(ValueError, match="requires U8/F8_E8M0 scales"):
        validate_metadata(wrong_scale_shape, draft_cfg)

    # Non-multiple-of-32 columns are rejected for MXFP8.
    bad_cols_cfg = SimpleNamespace(
        layers=1,
        target_layers=(0,),
        text={
            "hidden_size": 48,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 64,
            "dflash_config": {"selector_rank": 16, "conv_kernel_size": 2, "conv_group_size": 16},
            "quantization_config": {
                "quant_method": "modelopt",
                "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None},
            },
        },
    )
    with pytest.raises(ValueError, match="divisible by 32"):
        validate_metadata(SimpleNamespace(tensors={}), bad_cols_cfg)

    # Plain BF16 draft checkpoint passes validate_metadata without scale tensors.
    bf16_cfg = load_draft_config(_synthetic_dflash2_dir(tmp_path))
    bf16_manifest = SimpleNamespace(
        tensors={
            **{name: SimpleNamespace(shape=shape, dtype="BF16") for name, shape in bf16_tensors.items()},
            **{f"{prefix}.weight": SimpleNamespace(shape=shape, dtype="BF16")
               for prefix, shape in linear_shapes.items()},
        }
    )
    assert validate_metadata(bf16_manifest, bf16_cfg) == set(linear_shapes)


@pytest.mark.parametrize("mode", ["mxfp8", "bf16", "online_mxfp8"])
def test_dflash2_weights_load_unified_loop_cpu(monkeypatch, mode):
    """DraftWeights.load executes the unified loop for MXFP8, BF16, and online-MXFP8 checkpoints."""
    from hyperflare_recipes.components import dflash2_weights as dw

    h, inter, heads, kv_heads, head_dim = 64, 128, 2, 2, 32
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    d_cfg = {"selector_rank": 16, "conv_kernel_size": 2, "conv_group_size": 32}
    text = {
        "hidden_size": h,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": 32,
        "dflash_config": d_cfg,
    }
    if mode == "mxfp8":
        text["quantization_config"] = {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None},
        }
    cfg = SimpleNamespace(
        text=text,
        layers=2,
        target_layers=(0, 1),
        attention=SimpleNamespace(heads=heads, kv_heads=kv_heads, key_dim=head_dim),
        validate_shard=lambda shard: None,
    )
    linear_calls = []
    group_calls = []

    class FakeLoader:
        def __init__(self, manifest, device, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_linear(self, prefix, *, rows=None, columns=None):
            linear_calls.append((prefix, rows, columns))
            return ("mxfp8_linear", prefix, rows, columns)

        def load_linear_group(self, prefixes, *, row_ranges=None):
            group_calls.append((tuple(prefixes), tuple(row_ranges)))
            return ("mxfp8_group", tuple(prefixes), tuple(row_ranges))

        def load_tensor(self, name, *, extent=None, temporary=False):
            if name.endswith(".weight"):
                if "q_proj" in name:
                    base = torch.ones((q_dim, h), dtype=torch.bfloat16)
                elif "k_proj" in name or "v_proj" in name:
                    base = torch.full((kv_dim, h), 2.0, dtype=torch.bfloat16)
                elif "o_proj" in name:
                    base = torch.ones((h, q_dim), dtype=torch.bfloat16)
                elif "gate_proj" in name or "up_proj" in name:
                    base = torch.ones((inter, h), dtype=torch.bfloat16)
                elif "down_proj" in name:
                    base = torch.ones((h, inter), dtype=torch.bfloat16)
                elif name == "fc.weight":
                    base = torch.ones((h, h * 2), dtype=torch.bfloat16)
                elif "kernel_projection" in name:
                    base = torch.ones((8, h), dtype=torch.bfloat16)
                elif "hidden_projection" in name:
                    base = torch.ones((16, h), dtype=torch.bfloat16)
                else:
                    base = torch.ones((h,), dtype=torch.bfloat16)
            else:
                base = torch.ones((4,), dtype=torch.bfloat16)
            if extent is not None:
                return base[extent]
            return base

        def load_tensors(self, names):
            return tuple(self.load_tensor(name) for name in names)

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda snapshot: SimpleNamespace(tensors={}))
    monkeypatch.setattr(dw, "validate_metadata", lambda manifest, config: {"fc"})
    monkeypatch.setattr(dw, "_DraftWeightLoader", FakeLoader)
    monkeypatch.setattr(dw, "DirectWeightLoader", FakeLoader)
    monkeypatch.setattr(dw, "persistent_cat", lambda parts: torch.cat(parts))
    monkeypatch.setattr(dw, "quantize_bf16_linear_as_mxfp8", lambda w: ("online_mxfp8", tuple(w.shape)))

    loaded = DraftWeights.load(
        Path("/fake"), cfg, "cpu", TensorParallelShard(0, 1), online_mxfp8=(mode == "online_mxfp8")
    )
    assert len(loaded.layers) == 2
    if mode == "mxfp8":
        assert loaded.projection == ("mxfp8_linear", "fc", (0, h), None)
        assert loaded.selector["projection"] == ("mxfp8_linear", "candidate_selector.hidden_projection", None, None)
        assert loaded.context_kv[0] == "mxfp8_group"
        assert loaded.context_kv[1] == (
            "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj",
            "layers.1.self_attn.k_proj", "layers.1.self_attn.v_proj",
        )
        assert loaded.layers[0].attention_conv["projection"][0] == "mxfp8_linear"
    elif mode == "online_mxfp8":
        assert loaded.projection == ("online_mxfp8", (h, h * 2))
        assert loaded.context_kv == ("online_mxfp8", (4 * kv_dim, h))
        assert loaded.layers[0].qkv == ("online_mxfp8", (q_dim + 2 * kv_dim, h))
        assert isinstance(loaded.layers[0].attention_conv["projection"], torch.Tensor)
        assert isinstance(loaded.selector["projection"], torch.Tensor)
    else:
        assert isinstance(loaded.projection, torch.Tensor) and loaded.projection.shape == (h, h * 2)
        assert isinstance(loaded.context_kv, torch.Tensor) and loaded.context_kv.shape == (4 * kv_dim, h)
        assert isinstance(loaded.layers[0].qkv, torch.Tensor) and loaded.layers[0].qkv.shape == (q_dim + 2 * kv_dim, h)
        assert isinstance(loaded.selector["projection"], torch.Tensor)


def test_dflash2_round_rebind_pages_hook_and_no_dead_prefill_cpu():
    """PreparedDFlash2Round exposes rebind_pages cleanly and GLM SpeculativePreparation inherits round without prefill."""
    from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation, PreparedDFlash2Round
    from hyperflare_recipes.recipes.glm53.dflash import SpeculativePreparation

    assert not hasattr(SpeculativePreparation, "prefill")
    assert SpeculativePreparation.round is DFlash2Preparation.round

    rebound = []
    op = object.__new__(PreparedDFlash2Round)
    op.decoder = SimpleNamespace(rebind_pages=lambda: rebound.append("rebound"))
    op.rebind_pages(128)
    assert rebound == ["rebound"]

    # Decoders without rebind_pages and proposal-only rounds (decoder=None) are clean no-ops.
    op.decoder = SimpleNamespace()
    op.rebind_pages(128)
    op.decoder = None
    op.rebind_pages(128)
    assert rebound == ["rebound"]


def test_is_modelopt_mxfp8_handles_nested_and_flat_layouts():
    """_is_modelopt_mxfp8 accepts nested and flat ModelOpt MXFP8 schemas and rejects others."""
    from hyperflare_recipes.components.dflash2_weights import _is_modelopt_mxfp8

    assert _is_modelopt_mxfp8({
        "quantization_config": {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None},
        }
    })
    assert _is_modelopt_mxfp8({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MXFP8",
            "kv_cache_quant_algo": None,
        }
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MXFP8",
            "kv_cache_quant_algo": "FP8",
        }
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": "FP8"},
        }
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {
            "quant_method": "modelopt",
            "kv_cache_quant_algo": "FP8",
            "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None},
        }
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {"quant_method": "modelopt", "quantization": None}
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {"quant_method": "modelopt", "quantization": "MXFP8"}
    })
    assert not _is_modelopt_mxfp8({
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    })
    assert not _is_modelopt_mxfp8({"quantization_config": {"quant_method": "fp8", "quant_algo": "MXFP8"}})
    assert not _is_modelopt_mxfp8({})


def test_glm53_dflash_steering_grammar_and_vp_sampling_contracts(tmp_path):
    """DFlash2 forwards steering_scale, publishes prefill grammar proposals, and rejects --vocabulary-parallel-sampling."""
    from dataclasses import replace

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, SpeculationParameters
    from ignition.planning import Gpu

    from hyperflare_recipes.recipes.glm53.dcp import ContextShards
    from hyperflare_recipes.recipes.glm53.dflash import PreparedGlmContextAbsorption, PreparedTarget
    from hyperflare_recipes.recipes.glm53.recipe import RECIPE

    # 1. PreparedTarget._target_metadata forwards optional steering_scale unchanged.
    target = object.__new__(PreparedTarget)
    target.rows = 1
    target.verification_columns = 1
    target.owner = SimpleNamespace(shards=ContextShards())
    scale = torch.tensor([[0.5]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.tensor([10], dtype=torch.int64),
        sample_indices=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([1], dtype=torch.int32),
        positions=torch.tensor([0], dtype=torch.int64),
        requests=torch.tensor([0], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        live_counts=torch.tensor([1, 1], dtype=torch.int32),
        page_table=torch.tensor([[2]], dtype=torch.int32),
        steering_scale=scale,
    )
    assert target._target_metadata(meta).steering_scale is scale

    # 2. PreparedGlmContextAbsorption publishes single-token grammar proposals before running decoder.
    events = []
    decoder_meta = SimpleNamespace(
        recurrent=SimpleNamespace(num_tokens=torch.tensor([1], dtype=torch.int32)),
        indexed=SimpleNamespace(
            positions=torch.tensor([0], dtype=torch.int64),
            requests=torch.tensor([0], dtype=torch.int32),
            state_slots=torch.tensor([1], dtype=torch.int64),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        ),
    )
    generation = SimpleNamespace(
        batch=SimpleNamespace(
            validate=lambda: ("v", True),
            begin=lambda validated, present: decoder_meta,
        ),
        validation=lambda v: v,
        _publish_grammar_proposals=lambda: events.append("grammar"),
        decoder=lambda m, *, capture_metadata=None: (events.append("decoder") or ("h", "l", "aux", None)),
        _finish_step=lambda m, h, logits: events.append("finish"),
        compilation_variant="sample.g",
    )
    ctx_op = SimpleNamespace(
        functional=lambda: (lambda aux, lengths, capture: events.append(("context", aux))),
    )
    absorption = PreparedGlmContextAbsorption(
        generation,
        ctx_op,
        inputs=SimpleNamespace(row_slot_ids=torch.tensor([0], dtype=torch.int32)),
        requests=SimpleNamespace(capacity=2, consumed_tokens=torch.zeros(2, dtype=torch.int64)),
    )
    assert absorption.compilation_variant == "sample.g"
    absorption()
    assert events == ["grammar", "decoder", "finish", ("context", "aux")]

    # 3. Vocabulary-parallel sampling rejects DFlash2 in both Glm53Parameters.validate and PreparationConfig.
    sm120 = tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(2)
    )
    dflash_vp_params = replace(
        RECIPE.parameters,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, method="dflash2"),
        vocabulary_parallel_sampling=True,
    )
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=sm120, world_size=2)
    with pytest.raises(UsageError, match="--vocabulary-parallel-sampling requires MTP speculation"):
        dflash_vp_params.validate(ctx)
    with pytest.raises(ValueError, match="vocabulary-parallel sampling requires MTP speculation"):
        PreparationConfig(
            parameters=dflash_vp_params,
            devices=(0, 1),
            draft_snapshot=_synthetic_dflash2_dir(tmp_path),
        )
