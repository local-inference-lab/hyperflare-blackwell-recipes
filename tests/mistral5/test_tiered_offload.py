# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU planning/contract tests and SM120 CUDA parity tests for Mistral 5 tiered MoE offloading."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tiered_moe.ops import _UNGATED_MOE_ACTIVATIONS, nvfp4_w1_rows
from hyperflare_recipes.components.tiered_moe_offload import (
    OffloadedLayerScales,
    TieredMoeAttachment,
)
from hyperflare_recipes.recipes import resolve as resolve_recipe
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    _FLASH_OFFLOADED_EXPERT_BYTES,
    _NANO_OFFLOADED_EXPERT_BYTES,
)

from .test_flash_variant import _flash_params_dict

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="CUDA test requires GPU and FLARE_RUN_CUDA_TESTS=1",
)


def _gpu(index: int, total_gib: int, free_gib: int, capability: tuple[int, int] = (12, 0)):
    from ignition.planning import Gpu

    return Gpu(index, "NVIDIA RTX PRO 5000 Blackwell", f"GPU-{index:04d}", total_gib << 30, free_gib << 30, capability)


def _tiny_flash_moe_config(*, num_experts: int = 16, top_k: int = 4, dim: int = 256, d_lat: int = 128, d_ff: int = 256):
    raw = _flash_params_dict()
    raw["n_layers"] = 2
    raw["hybrid_layer_pattern"] = "M-"
    raw["dsa"]["sharing"] = "off,off"
    raw["dim"] = dim
    raw["n_heads"] = 4
    raw["hidden_dim"] = dim
    raw["gdp"]["n_qk_heads"] = 4
    raw["gdp"]["n_v_heads"] = 4
    raw["moe"]["num_experts"] = num_experts
    raw["moe"]["num_experts_per_tok"] = top_k
    raw["moe"]["expert_latent_dim"] = d_lat
    raw["moe"]["expert_hidden_dim"] = d_ff
    raw["moe"]["shared_expert_intermediate_size"] = d_ff
    raw["moe"]["moe_layer_freq"] = 1
    raw["moe"]["first_k_dense_replace"] = 0
    raw["vocab_size"] = 512
    return Mistral5Config.from_dict(raw)


# ---------------------------------------------------------------------------
# CPU planning, admission, and wiring tests (zero GPU touch)
# ---------------------------------------------------------------------------


def test_clamped_relu2_ungated_activation_registered_cpu() -> None:
    """Verify clamped_relu2 is registered in tiered_moe ungated activations."""
    assert "clamped_relu2" in _UNGATED_MOE_ACTIVATIONS
    assert nvfp4_w1_rows("clamped_relu2", 3584) == 3584


def test_flash_tp2_offload_planning_and_validation_cpu(tmp_path) -> None:
    """Verify Flash TP=2 offload planning on 2x72 GiB SM120 and explicit admission guards."""
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)

    flash_model = resolve_recipe("nemochonk-flash")
    nano_model = resolve_recipe("nemochonk-nano")

    # Flash TP1 and TP2 continuation layouts match declared _FLASH_RANKS and _FLASH_PLAIN_RANKS.
    cfg = Mistral5Config.from_dict(_flash_params_dict())
    assert flash_model.checkpoint.ranks is not None and flash_model.checkpoint.plain_ranks is not None
    for world_size, expected_spec_row, expected_plain_row in (
        (1, 75_623_168, 59_705_600),
        (2, 38_144_768, 30_112_000),
    ):
        shard = TensorParallelShard(0, world_size)
        assert (
            flash_model.checkpoint.ranks[world_size].state_row_bytes
            == continuation_layout(cfg, shard, speculative_tokens=7, include_mtp=True, mtp_trailing_pages=True).row_bytes
            == expected_spec_row
        )
        assert (
            flash_model.checkpoint.plain_ranks[world_size].state_row_bytes
            == continuation_layout(cfg, shard, speculative_tokens=0, include_mtp=False, mtp_trailing_pages=False).row_bytes
            == expected_plain_row
        )
        assert flash_model.checkpoint.ranks[world_size].page_bytes == page_bytes(cfg, shard, include_mtp=True) == 580_864
        assert flash_model.checkpoint.plain_ranks[world_size].page_bytes == page_bytes(cfg, shard, include_mtp=False) == 506_880

    # 1x72 GiB SM120 TP=1 offload-only export fits with --gdp-quantization mxfp8 (including vision + MTP).
    from hyperflare_recipes.recipes.mistral5.recipe import (
        _FLASH_GDP_LAYERS,
        _FLASH_GDP_OUT_COLS,
        _FLASH_GDP_QKV_GATE_ROWS,
        _FLASH_HIDDEN_SIZE,
        _mxfp8_gdp_weight_savings,
    )

    tp1_args = parse_args(
        [
            "export",
            "nemochonk-flash",
            "--enable-offload",
            "--offload-only",
            "--gdp-quantization",
            "mxfp8",
        ],
        recipes=(RECIPE,),
    )
    tp1_params = preparation.resolve_parameters(flash_model, tp1_args, configuration)
    assert tp1_params.tiered_moe_offload.resolved_predictor_mode(world_size=1) == "none"
    tp1_host = preparation.Host((_gpu(0, 72, 71),), None)
    tp1_plan = preparation.derive(configuration, flash_model, tp1_host, gpus="0", parameters=tp1_params)
    assert tp1_plan.world_size == 1
    expected_tp1_gdp_savings = _mxfp8_gdp_weight_savings(
        1,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    )
    assert tp1_plan.weights_bytes == (
        flash_model.checkpoint.device_bytes - _FLASH_OFFLOADED_EXPERT_BYTES - expected_tp1_gdp_savings
    )
    assert tp1_plan.costs.vision_bytes == flash_model.checkpoint.ranks[1].vision_bytes
    assert tp1_plan.pages > 0

    # 2x72 GiB SM120 offload-only export fits with exact Flash offloaded_expert_bytes subtraction.
    args = parse_args(
        ["export", "nemochonk-flash", "--enable-offload", "--offload-only"],
        recipes=(RECIPE,),
    )
    params = preparation.resolve_parameters(flash_model, args, configuration)
    assert params.tiered_moe_offload.enabled is True
    assert params.tiered_moe_offload.offload_only is True
    assert params.tiered_moe_offload.resolved_predictor_mode(world_size=2) == "none"
    assert params.max_concurrency == 4
    assert params.speculation is not None and params.speculation.draft_tokens == 3
    assert params.speculation.token_capacity == 8

    gpus = (_gpu(0, 72, 71), _gpu(1, 72, 71))
    host = preparation.Host(gpus, None)
    plan = preparation.derive(configuration, flash_model, host, gpus="0,1", parameters=params)
    assert plan.world_size == 2
    expected_weights = (flash_model.checkpoint.device_bytes - _FLASH_OFFLOADED_EXPERT_BYTES) // 2
    assert plan.weights_bytes == expected_weights
    assert plan.costs.vision_bytes == flash_model.checkpoint.ranks[2].vision_bytes
    assert plan.pages > 0

    # Nano offload uses Nano's exact 28-layer expert byte count rather than Flash's 36-layer total.
    nano_ctx = ParameterContext(recipe=RECIPE, checkpoint=nano_model.checkpoint, world_size=2, root=params)
    flash_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_model.checkpoint, world_size=2, root=params)
    base = 200_000_000_000
    assert params.adjust_weights_bytes(base, nano_ctx) == base - _NANO_OFFLOADED_EXPERT_BYTES // 2
    assert params.adjust_weights_bytes(base, flash_ctx) == base - _FLASH_OFFLOADED_EXPERT_BYTES // 2

    # Unsupported predictor modes are explicitly rejected at admission.
    for bad_mode in ("direct", "learned"):
        bad_offload = replace(
            params.tiered_moe_offload,
            predictor_mode=bad_mode,
            predictor_weights=str(tmp_path / "dummy.safetensors") if bad_mode == "learned" else None,
        )
        bad_params = replace(params, tiered_moe_offload=bad_offload)
        bad_ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=flash_model.checkpoint,
            world_size=2,
            gpus=gpus,
            root=bad_params,
        )
        with pytest.raises(UsageError, match="offload-predictor"):
            bad_params.validate(bad_ctx)

    # Non-SM120/SM121 (e.g., SM103) is rejected for --enable-offload.
    sm103_gpus = (_gpu(0, 96, 95, capability=(10, 3)), _gpu(1, 96, 95, capability=(10, 3)))
    sm103_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=flash_model.checkpoint,
        world_size=2,
        gpus=sm103_gpus,
        root=params,
    )
    with pytest.raises(UsageError, match="SM120/SM121"):
        params.validate(sm103_ctx)


def test_tiered_scratch_identity_and_bind_weights_cpu() -> None:
    """Verify DecoderScratch tiered buffers, identity hashing, DMA suppression, and weights.blocks discovery."""
    from hyperflare_recipes.components.collectives import create_prefill_dma_all_reduce_runtime
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        PreparationConfig,
        _decoder_scratch_tensors,
        _preparation_identities,
    )
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderScratch,
        decoder_weights_have_tiered_moe,
    )

    cfg = _tiny_flash_moe_config()
    scratch = DecoderScratch.allocate(
        8,
        cfg,
        "cpu",
        world_size=1,
        compute_logits=False,
        allocate_mxfp8=False,
        allocate_tiered_scratch=True,
        allocate_tiered_prefill_acc=True,
    )
    assert scratch.moe.tiered_local_ids is not None and scratch.moe.tiered_local_ids.shape == (8, 4)
    assert scratch.moe.tiered_local_weights is not None and scratch.moe.tiered_local_weights.shape == (8, 4)
    assert scratch.moe.tiered_prefill_acc is not None and scratch.moe.tiered_prefill_acc.shape == (8, 128)
    sliced = scratch.rows(4)
    assert sliced.moe.tiered_local_ids is not None and sliced.moe.tiered_local_ids.shape == (4, 4)
    assert sliced.moe.tiered_local_weights is not None and sliced.moe.tiered_local_weights.shape == (4, 4)
    assert sliced.moe.tiered_prefill_acc is not None and sliced.moe.tiered_prefill_acc.shape == (4, 128)

    # All tiered scratch tensors are dataclass fields on LatentMoEScratch walked by _decoder_scratch_tensors on CUDA.
    from dataclasses import fields as dc_fields

    moe_field_names = {f.name for f in dc_fields(scratch.moe)}
    assert {"tiered_local_ids", "tiered_local_weights", "tiered_prefill_acc"} <= moe_field_names
    assert _decoder_scratch_tensors(scratch) == []  # CPU tensors are excluded; CUDA tensors are collected.

    # Identity fields flow into forward_namespace and identity cleanly.
    base_cfg = PreparationConfig()
    t0, ns0, id0 = _preparation_identities({"dim": 5632}, ["h0"], base_cfg, 2)
    t1, ns1, id1 = _preparation_identities(
        {"dim": 5632},
        ["h0"],
        base_cfg,
        2,
        tiered_identity={"tiered_moe_offload": "none", "tiered_moe_weights": ""},
    )
    assert t0 == t1
    assert ns0 == {}
    assert ns1 == {"tiered_moe_offload": "none", "tiered_moe_weights": ""}
    assert id0 != id1

    # Peer DMA prefill ring is suppressed whenever AsyncTransfer (tiered offload) is enabled.
    assert create_prefill_dma_all_reduce_runtime(
        None, torch.device("cpu"), max_tokens=4096, hidden_size=5632, async_transfer_enabled=True
    ) is None

    # TieredMoeAttachment.bind_weights and TieredMoeRuntime.from_weights discover weights.blocks.
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

    ones = torch.ones((16,), dtype=torch.float32)
    scales = OffloadedLayerScales(
        a1_gscale=ones, w1_alphas=ones, a2_gscale=ones, w2_alphas=ones,
        num_experts=16, hidden_size=128, intermediate_size=256, layer=0,
    )
    fake_rt = SimpleNamespace()
    scales.bind_runtime(fake_rt)
    gate = torch.zeros((16, 256), dtype=torch.bfloat16)
    bias = torch.zeros((16,), dtype=torch.float32)
    fake_block = SimpleNamespace(
        spec=SimpleNamespace(is_moe=True),
        ffn=SimpleNamespace(experts=scales, gate=gate, router_biases=bias),
    )
    fake_weights = SimpleNamespace(blocks=(fake_block,))
    assert not decoder_weights_have_tiered_moe(fake_weights)  # SimpleNamespace is not LatentMoEWeights
    assert TieredMoeRuntime.from_weights(fake_weights) is fake_rt

    captured: dict[str, object] = {}

    class _ProbeAttachment(TieredMoeAttachment):
        def bind_routers(self, router_weights, *, router_biases=None, device, core_storage):
            captured["router_weights"] = router_weights
            captured["router_biases"] = router_biases
            return None

    probe = _ProbeAttachment(
        params=SimpleNamespace(enabled=True),
        config=SimpleNamespace(num_layers=1),
        packer=object(),
    )
    probe.bind_weights(fake_weights, device=torch.device("cpu"), core_storage=None)
    assert captured["router_weights"] == (gate,)
    assert captured["router_biases"] == (bias,)

    # decoder_needs_tiered_prefill_acc reads runtime.config instead of hardcoding > 8.
    from hyperflare_recipes.recipes.mistral5.decoder import decoder_needs_tiered_prefill_acc
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights

    small_rt = SimpleNamespace(config=SimpleNamespace(s_active_decode=16, max_decode_tokens=4))
    scales_small = OffloadedLayerScales(
        a1_gscale=ones, w1_alphas=ones, a2_gscale=ones, w2_alphas=ones,
        num_experts=16, hidden_size=128, intermediate_size=256, layer=0,
    )
    scales_small.bind_runtime(small_rt)
    moe_w = object.__new__(LatentMoEWeights)
    object.__setattr__(moe_w, "experts", scales_small)
    tiered_weights = SimpleNamespace(
        config=SimpleNamespace(moe=SimpleNamespace(num_experts_per_tok=4)),
        blocks=(SimpleNamespace(spec=SimpleNamespace(is_moe=True), ffn=moe_w),),
    )
    assert decoder_needs_tiered_prefill_acc(tiered_weights, 4, mode="decode") is False
    assert decoder_needs_tiered_prefill_acc(tiered_weights, 5, mode="decode") is True
    assert decoder_needs_tiered_prefill_acc(tiered_weights, 1, mode="prefill") is True

    # --offload-predictor-weights is uniformly rejected across TP1 and TP>=2.
    from dataclasses import replace as dc_replace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    params_with_pw = dc_replace(
        RECIPE.parameters,
        tiered_moe_offload=dc_replace(
            RECIPE.parameters.tiered_moe_offload,
            enabled=True,
            predictor_weights="/tmp/fake-predictor.safetensors",
        ),
    )
    for ws in (1, 2):
        with pytest.raises(UsageError, match="--offload-predictor-weights"):
            params_with_pw.validate(ParameterContext(checkpoint=flash_ckpt, world_size=ws))

    # _sync_eager_cuda_stream must remain a no-op under make_fx(..., tracing_mode="fake").
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components.tiered_moe.experts import _sync_eager_cuda_stream

    def _trace_fn(x: torch.Tensor) -> torch.Tensor:
        _sync_eager_cuda_stream(x)
        return x + 1

    gm = make_fx(_trace_fn, tracing_mode="fake")(torch.empty((2, 4), dtype=torch.bfloat16, device="meta"))
    assert gm is not None
    with torch._subclasses.fake_tensor.FakeTensorMode() as fake_mode:
        fake_cuda = torch.empty((2, 4), dtype=torch.bfloat16, device="cuda")
        gm_cuda = make_fx(_trace_fn, tracing_mode="fake")(fake_cuda)
        assert gm_cuda is not None


# ---------------------------------------------------------------------------
# SM120 CUDA parity, inactive-row, eviction, and 0-alloc CUDA-graph tests
# ---------------------------------------------------------------------------


@CUDA
def test_logit_bias_router_excludes_nan_entries() -> None:
    """NaN routing logits/biases are excluded; < TOP_K finite entries emit -1 without OOB or duplicate IDs."""
    from hyperflare_recipes.components.moe import RouterScratch
    from hyperflare_recipes.recipes.mistral5.moe import _PreparedLogitBiasRouter

    device = torch.device("cuda", 0)
    # Non-power-of-two expert count (12, BLOCK_E=16) exercises OOB guard when < TOP_K entries are finite.
    tokens, num_experts, top_k = 5, 12, 4
    logits = torch.arange(num_experts, device=device, dtype=torch.bfloat16).unsqueeze(0).repeat(tokens, 1) * 0.1
    bias = torch.zeros(num_experts, device=device, dtype=torch.float32)
    # Row 0: single NaN logit at expert 2
    logits[0, 2] = float("nan")
    # Row 1: clean logits (tested with NaN bias below)
    # Row 2: only 2 finite experts (< TOP_K=4): experts 1 and 7
    logits[2, :] = float("nan")
    logits[2, 1] = 0.5
    logits[2, 7] = 1.0
    # Row 3: all-NaN row (0 finite experts)
    logits[3, :] = float("nan")
    # Row 4: clean finite row

    bias_row1 = bias.clone()
    bias_row1[5] = float("nan")

    routes = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
    router = _PreparedLogitBiasRouter(
        logits,
        routes,
        routed_scaling_factor=1.0,
        correction_bias=bias,
    )
    router(logits)
    torch.cuda.synchronize()
    assert 2 not in routes.ids[0].tolist(), f"NaN logit expert 2 selected: {routes.ids[0].tolist()}"
    assert torch.isfinite(routes.weights[0]).all() and float(routes.weights[0].sum()) > 0.99

    # Row 2: exactly {7, 1} in slots 0..1, -1 in slots 2..3, finite normalized weights on valid slots and 0 on -1 slots.
    row2_ids = routes.ids[2].tolist()
    assert row2_ids == [7, 1, -1, -1], f"unexpected partial-valid topk_ids: {row2_ids}"
    assert torch.isfinite(routes.weights[2]).all()
    assert float(routes.weights[2, :2].sum()) == pytest.approx(1.0, abs=1e-4)
    assert routes.weights[2, 2:].tolist() == [0.0, 0.0]

    # Row 3: all -1 IDs and zero weights (no OOB expert >= 12, no NaN weights).
    assert routes.ids[3].tolist() == [-1, -1, -1, -1], f"all-NaN row ids: {routes.ids[3].tolist()}"
    assert routes.weights[3].tolist() == [0.0, 0.0, 0.0, 0.0]

    router_bias_nan = _PreparedLogitBiasRouter(
        logits,
        routes,
        routed_scaling_factor=1.0,
        correction_bias=bias_row1,
    )
    router_bias_nan(logits)
    torch.cuda.synchronize()
    assert 5 not in routes.ids[1].tolist(), f"NaN bias expert 5 selected: {routes.ids[1].tolist()}"
    assert torch.isfinite(routes.weights[1]).all() and float(routes.weights[1].sum()) > 0.99


def _build_synthetic_mxfp4_experts(
    num_experts: int,
    d_lat: int,
    d_ff: int,
    clamp_scale: float,
    device: torch.device,
    seed: int = 1234,
):
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.weights import prepare_experts_weights

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, d_ff, d_lat // 2), dtype=torch.uint8, device=device, generator=gen)
    s1 = torch.randint(120, 130, (num_experts, d_ff, d_lat // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, d_lat, d_ff // 2), dtype=torch.uint8, device=device, generator=gen)
    s2 = torch.randint(120, 130, (num_experts, d_lat, d_ff // 32), dtype=torch.uint8, device=device, generator=gen)
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)

    activation = moe.ActivationSpec(
        mode="a8",
        nonlinearity="clamped_relu2",
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=clamp_scale,
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=activation,
        geometry=moe.MoEGeometry(num_experts=num_experts, hidden_size=d_lat, intermediate_size=d_ff),
    )
    packed = moe.PackedWeights(
        w13=w1.clone(),
        w2=w2.clone(),
        w13_block_scales=s1.clone(),
        w2_block_scales=s2.clone(),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    return prepare_experts_weights(plan=plan, weights=packed)


@CUDA
@torch.no_grad()
def test_flash_tiered_moe_clamped_relu2_parity_eviction_and_graph_replay_cuda(tmp_path) -> None:
    """Verify resident vs offloaded MXFP4 clamped_relu2 parity, -1 padded rows, eviction, and 0-alloc graph replay."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )
    from hyperflare_recipes.recipes.mistral5.bootstrap import _decoder_scratch_tensors
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch, PreparedLatentMoE
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = _tiny_flash_moe_config(num_experts=32, top_k=4, dim=512, d_lat=256, d_ff=512)
    # Verify _decoder_scratch_tensors collects CUDA tiered scratch buffers for export_zero_ranges.
    cuda_dec_scratch = DecoderScratch.allocate(
        12,
        cfg,
        device,
        world_size=1,
        compute_logits=False,
        allocate_mxfp8=False,
        allocate_tiered_scratch=True,
        allocate_tiered_prefill_acc=True,
    )
    collected_cuda_ids = {id(t) for t in _decoder_scratch_tensors(cuda_dec_scratch)}
    assert id(cuda_dec_scratch.moe.tiered_local_ids) in collected_cuda_ids
    assert id(cuda_dec_scratch.moe.tiered_local_weights) in collected_cuda_ids
    assert id(cuda_dec_scratch.moe.tiered_prefill_acc) in collected_cuda_ids
    del cuda_dec_scratch
    moe_cfg = cfg.moe
    dim = cfg.dim
    d_lat = moe_cfg.expert_latent_dim
    d_ff = moe_cfg.expert_hidden_dim
    E = moe_cfg.num_experts

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    gate = torch.randn((E, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    router_biases = torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.1
    down_proj = torch.randn((d_lat, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    latent_norm = torch.ones((d_lat,), dtype=torch.bfloat16, device=device)
    up_proj = torch.randn((dim, d_lat), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    shared = UngatedMLPWeights(
        w1=torch.randn((d_ff, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        w2=torch.randn((dim, d_ff), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
    )

    resident_experts = _build_synthetic_mxfp4_experts(E, d_lat, d_ff, 16.0, device, seed=77)
    extents_dir = tmp_path / "extents"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tiered_cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        hidden_size=d_lat,
        intermediate_size=d_ff,
        top_k=moe_cfg.num_experts_per_tok,
        extents_dir=extents_dir,
        predictor_mode="none",
        s_active_decode=16,
        s_active_prefill=16,
        max_decode_tokens=4,
        is_sigmoid_router=True,
        router_score_mode="sigmoid",
    )
    packer = TieredExpertExtentPacker(tiered_cfg, lcm_shards=None)
    offloaded_scales = packer.load_or_ingest(
        0,
        lambda: _build_synthetic_mxfp4_experts(E, d_lat, d_ff, 16.0, device, seed=77),
        device=device,
    )
    rt = TieredMoeRuntime(
        tiered_cfg,
        packer,
        router_weights=(gate,),
        router_biases=(router_biases,),
        device=device,
        kernel_cache=cache_dir,
        core_storage=None,
    )
    worker = None
    try:
        # Run a live in-process Helios AsyncTransfer ABI v1 worker with partial VRAM (persist=8,
        # bypass=16 -> 24 total slots < E=32) and partial RAM (16 slots) so misses trigger real
        # RAM promotions, NVMe->VRAM loads, and VRAM evictions across batches.
        import struct
        from tests.components.test_tiered_moe_offload_cuda import STATE_STOPPED, _HostTransferWorker
        from hyperflare_recipes.components.tiered_moe.ops import _op_prefill_prefetch_tile

        # Pre-load tiered_moe_prefill_prefetch_tile while dir_meta[0] == 0 (no-op exit) so
        # CUDA lazy module loading cannot deadlock against a spinning wait_kernel + Python GIL
        # on the first tiled-prefill launch under the in-process Python host worker.
        _dummy_ids = torch.zeros((1, moe_cfg.num_experts_per_tok), dtype=torch.int32, device=device)
        _op_prefill_prefetch_tile(
            rt.dir_meta,
            rt._state_reads,
            rt.dir_meta,
            _dummy_ids,
            _dummy_ids,
            None,
            0,
            E,
            0,
            E,
            rt.cache_dir,
        )
        torch.cuda.synchronize(device)

        class _GuardedHostTransferWorker(_HostTransferWorker):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.error: BaseException | None = None

            def _run(self) -> None:
                try:
                    super()._run()
                except BaseException as exc:
                    self.error = exc
                    struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
                    raise

        assert rt.layout is not None and rt.control_region is not None
        slab_bytes = rt.layout.slab_bytes
        seg_bytes = rt.seg_paths[0].read_bytes()
        raw_dir = rt.dir_path.read_bytes()

        disk_slabs = torch.zeros((E, slab_bytes), dtype=torch.uint8)
        for e in range(E):
            _seg_idx, _pad, rel_off, nbytes = struct.unpack_from("<IIQQ", raw_dir, e * 24)
            disk_slabs[e, :nbytes].copy_(
                torch.frombuffer(bytearray(seg_bytes[rel_off : rel_off + nbytes]), dtype=torch.uint8)
            )
        # Shrink device_pool to 24 slabs (16 bypass + 8 persistent VRAM) so E=32 forces misses + evictions.
        rt.device_pool = torch.zeros((24, slab_bytes), dtype=torch.uint8, device=device)
        worker = _GuardedHostTransferWorker(
            control=rt.control_region,
            device_pool=rt.device_pool,
            device_completions=rt.device_completions,
            disk_slabs=disk_slabs,
            host_pool_bytes=16 * slab_bytes,
            ring_capacity=tiered_cfg.ring_capacity,
            completion_slots=tiered_cfg.completion_slots,
            use_device_completions=True,
        )
        worker.start()
        init_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(init_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor,
                rt.device_completions,
                rt.dir_meta,
                rt.layer_weights,
                rt.priority_order,
                *rt._state_reads[2:21],
                rt.init_status,
                1,
                E,
                slab_bytes,
                24,
                16,
                tiered_cfg.s_active_max,
                tiered_cfg.s_active_max,
            )
        init_stream.synchronize()
        assert rt.init_status.item() == 0
        assert rt.dir_meta[0].item() > 0
        assert rt.dir_meta[12].item() == 0  # partial VRAM cache (non-full residency)

        res_w = LatentMoEWeights(
            shortcut_read_logit=None, shortcut_norm=None, gate=gate, router_biases=router_biases,
            routed_expert_down_proj=down_proj, routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj, experts=resident_experts, shared_experts=shared,
        )
        off_w = LatentMoEWeights(
            shortcut_read_logit=None, shortcut_norm=None, gate=gate, router_biases=router_biases,
            routed_expert_down_proj=down_proj, routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj, experts=offloaded_scales, shared_experts=shared,
        )

        # Verify decode (T=1), verify with inactive rows + multi-batch eviction (T=4, valid=2),
        # and tiled prefill (T=12 > max_decode_tokens=4) on a non-blocking compute stream.
        compute_stream = torch.cuda.Stream(device=device)
        for tokens, valid_count in ((1, 1), (4, 2), (12, 9)):
            x = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4
            valid = torch.tensor([valid_count], dtype=torch.int32, device=device)

            ws_res = ScratchArena(device)
            ws_off = ScratchArena(device)
            scr_res = LatentMoEScratch.allocate(tokens, dim, moe_cfg, device)
            scr_off = LatentMoEScratch.allocate(
                tokens,
                dim,
                moe_cfg,
                device,
                allocate_tiered_scratch=True,
                allocate_tiered_prefill_acc=(tokens > 4),
            )
            with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
                layer_res = PreparedLatentMoE(
                    res_w, moe_cfg, x, x, scr_res,
                    session=session, name=f"res.t{tokens}",
                    routed_workspace=ws_res, shared_workspace=ws_res,
                    clamp_scale=16.0, num_valid_tokens=valid,
                )
                layer_off = PreparedLatentMoE(
                    off_w, moe_cfg, x, x, scr_off,
                    session=session, name=f"off.t{tokens}",
                    routed_workspace=ws_off, shared_workspace=ws_off,
                    clamp_scale=16.0, num_valid_tokens=valid,
                )
                session.freeze()
                ws_res.finalize()
                ws_res.freeze()
                ws_off.finalize()
                ws_off.freeze()

                if tokens <= 4:
                    assert layer_off.experts.can_split_demand
                else:
                    assert layer_off.experts.is_tiled_prefill

                # Run 3 distinct input draws to force cache misses + evictions across all 32 experts.
                for step_idx in range(3):
                    with torch.cuda.stream(compute_stream):
                        if step_idx > 0:
                            x.copy_(torch.randn((tokens, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.4)
                        out_res = layer_res.run_routed(x).clone()
                        out_off = layer_off.run_routed(x).clone()
                    compute_stream.synchronize()
                    assert worker.error is None, f"worker thread failed: {worker.error!r}"
                    worker.wait_idle()
                    assert worker._thread is not None and worker._thread.is_alive()
                    assert torch.isfinite(out_off).all()
                    cos = torch.nn.functional.cosine_similarity(
                        out_res[:valid_count].float().flatten(),
                        out_off[:valid_count].float().flatten(),
                        dim=0,
                    ).item()
                    assert cos > 0.9999, f"T={tokens} step={step_idx} valid={valid_count} cos={cos:.6f}"
                    if valid_count < tokens:
                        assert torch.all(scr_off.routes.ids[valid_count:] == -1)
                        assert torch.all(out_off[valid_count:] == 0)

                # Zero-allocation CUDA graph capture + NaN-poisoned scratch replay check on both
                # T=4 (split demand path) and T=12 (multi-tile prefill with tiered_prefill_acc).
                if tokens in (4, 12):
                    with torch.cuda.stream(compute_stream):
                        _ = layer_off.run_routed(x)
                    compute_stream.synchronize()
                    assert worker.error is None, f"worker thread failed: {worker.error!r}"
                    worker.wait_idle()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=compute_stream, capture_error_mode="thread_local"):
                        _ = layer_off.run_routed(x)
                    compute_stream.synchronize()
                    assert worker.error is None, f"worker thread failed: {worker.error!r}"
                    worker.wait_idle()
                    assert worker._thread is not None and worker._thread.is_alive()

                    # Poison disposable scratch (including tiered_prefill_acc on T=12) with NaN
                    # and verify exact replay with 0 steady-state allocations and clean inactive rows.
                    poison_tensors = [
                        scr_off.router_logits,
                        scr_off.latent,
                        scr_off.expert_out,
                        scr_off.normed_latent,
                        scr_off.routed_output,
                        scr_off.tiered_local_weights,
                    ]
                    if scr_off.tiered_prefill_acc is not None:
                        poison_tensors.append(scr_off.tiered_prefill_acc)
                    with torch.cuda.stream(compute_stream):
                        for t in poison_tensors:
                            assert t is not None
                            t.fill_(float("nan"))
                        assert scr_off.tiered_local_ids is not None
                        scr_off.tiered_local_ids.fill_(-99)
                    compute_stream.synchronize()
                    before_alloc = torch.cuda.memory_allocated(device)
                    with torch.cuda.stream(compute_stream):
                        graph.replay()
                    compute_stream.synchronize()
                    assert worker.error is None, f"worker thread failed: {worker.error!r}"
                    worker.wait_idle()
                    assert worker._thread is not None and worker._thread.is_alive()
                    after_alloc = torch.cuda.memory_allocated(device)
                    assert after_alloc == before_alloc
                    assert torch.isfinite(scr_off.routed_output).all()
                    replay_cos = torch.nn.functional.cosine_similarity(
                        scr_off.routed_output[:valid_count].float().flatten(),
                        out_off[:valid_count].float().flatten(),
                        dim=0,
                    ).item()
                    assert replay_cos > 0.9999, f"T={tokens} graph replay cosine={replay_cos:.6f}"
                    assert torch.allclose(scr_off.routed_output, out_off, atol=3e-2, rtol=2e-2)
                    assert torch.all(scr_off.routes.ids[valid_count:] == -1)
                    assert torch.all(scr_off.routed_output[valid_count:] == 0)
                    graph.reset()
        assert len(worker.commands_seen) > 0, "expected real AsyncTransfer H2D demand commands under partial VRAM cache"
    finally:
        if worker is not None:
            worker.stop()
        rt.close()
        packer.close()


def test_cold_mtp_budget_and_low_vram_host_mapped_weights_cpu() -> None:
    """Verify L+1 Cold MTP offload budget, low-VRAM discrete host-mapping, and non-low-VRAM/integrated gating."""
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.mistral5.recipe import (
        _FLASH_BACKBONE_OFFLOADED_EXPERT_BYTES,
        _FLASH_EMBEDDING_BYTES,
        _FLASH_MTP_OFFLOADED_EXPERT_BYTES,
        _FLASH_OFFLOADED_EXPERT_BYTES,
        _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES,
        _NANO_EMBEDDING_BYTES,
        _NANO_MTP_OFFLOADED_EXPERT_BYTES,
        _NANO_OFFLOADED_EXPERT_BYTES,
        _flash_vision_bytes,
        _nano_vision_bytes,
    )
    from ignition.planning import Gpu

    nano_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    params_mtp = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True, offload_only=True),
    )
    params_no_mtp = replace(params_mtp, speculation=None)

    # Cold MTP adds +1 MoE layer to offloaded_expert_bytes when speculation/MTP is enabled.
    assert _NANO_OFFLOADED_EXPERT_BYTES == 49_627_004_928
    assert _FLASH_OFFLOADED_EXPERT_BYTES == 221_610_246_144

    assert not hasattr(params_mtp, "mapped_host_bytes")

    gpu_72 = (_gpu(0, 72, 71),)
    gpu_32 = (_gpu(0, 32, 31),)
    gpu_32_tp2 = (_gpu(0, 32, 31), _gpu(1, 32, 31))
    gpu_32_tp4 = tuple(_gpu(i, 32, 31) for i in range(4))
    gpu_spark = (Gpu(0, "NVIDIA GB10", "GPU-SPARK", 128 << 30, 120 << 30, (12, 1), integrated=True),)

    base = 300_000_000_000
    # 72 GiB discrete GPU: Cold MTP offloaded (L+1 with MTP, L without MTP), zero host-mapped weights.
    ctx_nano_72_mtp = ParameterContext(recipe=RECIPE, checkpoint=nano_ckpt, world_size=1, gpus=gpu_72, root=params_mtp)
    ctx_nano_72_no_mtp = ParameterContext(recipe=RECIPE, checkpoint=nano_ckpt, world_size=1, gpus=gpu_72, root=params_no_mtp)
    assert params_mtp.uses_low_vram_host_mapped_weights(ctx_nano_72_mtp) is False
    assert params_mtp.adjust_weights_bytes(base, ctx_nano_72_mtp) == base - _NANO_OFFLOADED_EXPERT_BYTES
    assert params_no_mtp.adjust_weights_bytes(base, ctx_nano_72_no_mtp) == base - _NANO_BACKBONE_OFFLOADED_EXPERT_BYTES
    assert params_mtp.adjust_rank_costs(nano_ckpt.ranks[1], ctx_nano_72_mtp).vision_bytes == _nano_vision_bytes(1)

    # 32 GiB discrete GPU: low-VRAM host-mapping subtracts embed_bytes // world_size and zeroes vision_bytes.
    for world_size, gpus in ((1, gpu_32), (2, gpu_32_tp2), (4, gpu_32_tp4)):
        ctx_nano_32 = ParameterContext(
            recipe=RECIPE, checkpoint=nano_ckpt, world_size=world_size, gpus=gpus, root=params_mtp
        )
        assert params_mtp.uses_low_vram_host_mapped_weights(ctx_nano_32) is True
        assert params_mtp.adjust_weights_bytes(base, ctx_nano_32) == (
            base - _NANO_OFFLOADED_EXPERT_BYTES // world_size - _NANO_EMBEDDING_BYTES // world_size
        )
        assert params_mtp.adjust_rank_costs(nano_ckpt.ranks[world_size], ctx_nano_32).vision_bytes == 0

        ctx_flash_32 = ParameterContext(
            recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, gpus=gpus, root=params_mtp
        )
        assert params_mtp.uses_low_vram_host_mapped_weights(ctx_flash_32) is True
        assert params_mtp.adjust_weights_bytes(base, ctx_flash_32) == (
            base - _FLASH_OFFLOADED_EXPERT_BYTES // world_size - _FLASH_EMBEDDING_BYTES // world_size
        )
        assert params_mtp.adjust_rank_costs(flash_ckpt.ranks[world_size], ctx_flash_32).vision_bytes == 0

    # Integrated GPU (SM121 Spark): never enables discrete low-VRAM host-mapping.
    ctx_nano_spark = ParameterContext(recipe=RECIPE, checkpoint=nano_ckpt, world_size=1, gpus=gpu_spark, root=params_mtp)
    assert params_mtp.uses_low_vram_host_mapped_weights(ctx_nano_spark) is False
    assert params_mtp.adjust_weights_bytes(base, ctx_nano_spark) == base - _NANO_OFFLOADED_EXPERT_BYTES
    assert params_mtp.adjust_rank_costs(nano_ckpt.ranks[1], ctx_nano_spark).vision_bytes == _nano_vision_bytes(1)


def test_decoder_scratch_overlay_slab_disjointness_and_sizing_cpu() -> None:
    """Verify DecoderScratch.overlay_slab shares one backing across mutually-exclusive branches with disjoint intra-branch views."""
    from dataclasses import fields as dc_fields
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch

    cfg = _tiny_flash_moe_config(dim=256, d_lat=128, d_ff=256)

    def _collect_ranges(obj, *, skip_aliases: bool = True) -> list[tuple[int, int, str]]:
        seen_ids: set[int] = set()
        ranges: list[tuple[int, int, str]] = []
        for f in dc_fields(obj):
            val = getattr(obj, f.name)
            if isinstance(val, torch.Tensor):
                if skip_aliases and id(val) in seen_ids:
                    continue
                seen_ids.add(id(val))
                start = val.data_ptr()
                end = start + val.numel() * val.element_size()
                ranges.append((start, end, f.name))
            elif val is not None and hasattr(val, "__dataclass_fields__"):
                ranges.extend(_collect_ranges(val, skip_aliases=skip_aliases))
        return ranges

    for allocate_w2_mx in (False, True):
        scratch = DecoderScratch.allocate(
            8,
            cfg,
            "cpu",
            world_size=1,
            compute_logits=False,
            allocate_w2_mx=allocate_w2_mx,
            allocate_mxfp8=False,
            allocate_tiered_scratch=True,
        )
        assert scratch.overlay_slab is not None
        if allocate_w2_mx:
            assert scratch.dense_ffn.w2_mx is not None
        else:
            assert scratch.dense_ffn.w2_mx is None
        slab_ptr = scratch.overlay_slab.data_ptr()
        slab_end = slab_ptr + scratch.overlay_slab.nbytes

        # GDP has intentional slice aliases (projected_qkv, gate slice projected_qkv_gate; reduced_output aliases output on TP1).
        gdp_ranges = [
            (s, e, n)
            for s, e, n in _collect_ranges(scratch.gdp)
            if n not in ("projected_qkv", "gate", "reduced_output")
        ]
        mqa_ranges = [(s, e, n) for s, e, n in _collect_ranges(scratch.sparse_mqa) if n != "reduced_output"]
        ffn_ranges = _collect_ranges(scratch.dense_ffn)

        for branch_name, ranges in (("gdp", gdp_ranges), ("sparse_mqa", mqa_ranges), ("dense_ffn", ffn_ranges)):
            assert ranges, f"{branch_name} had no tensors"
            for s, e, n in ranges:
                assert slab_ptr <= s < e <= slab_end, (
                    f"{branch_name}.{n} outside overlay_slab (allocate_w2_mx={allocate_w2_mx})"
                )
                assert (s - slab_ptr) % 256 == 0, f"{branch_name}.{n} not 256-byte aligned"
            sorted_r = sorted(ranges)
            for (s0, e0, n0), (s1, e1, n1) in zip(sorted_r, sorted_r[1:]):
                assert e0 <= s1, f"intra-branch overlap in {branch_name}: {n0} [{s0},{e0}) vs {n1} [{s1},{e1})"

        # Branches overlay from offset 0 so slab size equals max branch footprint (strictly smaller than sum of branches).
        branch_max = max(max(e for _, e, _ in r) - slab_ptr for r in (gdp_ranges, mqa_ranges, ffn_ranges))
        branch_sum = sum(max(e for _, e, _ in r) - slab_ptr for r in (gdp_ranges, mqa_ranges, ffn_ranges))
        assert scratch.overlay_slab.nbytes == max(256, branch_max)
        assert scratch.overlay_slab.nbytes < branch_sum


def test_pixtral_vision_host_allocator_uses_single_contiguous_slab_cpu() -> None:
    """PixtralVisionWeights._assemble with host_allocator packs all 2D+ tensors into ONE contiguous host slab."""
    from hyperflare_recipes.recipes.mistral5.vision import PixtralVisionSpec, PixtralVisionWeights

    tiny_spec = PixtralVisionSpec(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        spatial_merge_size=2,
        max_image_size=64,
        text_hidden_size=64,
    )
    alloc_calls: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    def fake_host_allocator(name: str, shape: tuple[int, ...], dtype: torch.dtype):
        alloc_calls.append((name, shape, dtype))
        buf = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(host_view=buf, device_view=buf, nbytes=buf.numel() * buf.element_size())

    def fake_read_slice(name, full_shape, extent, local_shape):
        return torch.ones(local_shape, dtype=torch.bfloat16)

    vw = PixtralVisionWeights._assemble(
        fake_read_slice,
        "cpu",
        cfg=tiny_spec,
        active_shard=TensorParallelShard(0, 1),
        host_allocator=fake_host_allocator,
    )
    assert len(alloc_calls) == 1
    assert alloc_calls[0][0] == "mistral5.vision_weights"
    assert vw.mapped_host_bytes == alloc_calls[0][1][0]
    assert vw.mapped_host_bytes > 0


def test_mtp_lane_tiled_prefill_allocates_and_passes_tiered_prefill_acc_cpu(monkeypatch) -> None:
    """_MTPLane with tiled offloaded MTP experts allocates tiered_prefill_acc, passes it on run_full, and marks it disposable."""
    from contextlib import nullcontext
    import hyperflare_recipes.recipes.mistral5.mtp as mtp_mod
    from hyperflare_recipes.recipes.mistral5.config import DSAConfig, MTPConfig
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights

    cfg = _tiny_flash_moe_config(dim=64, d_lat=32, d_ff=64)
    dsa_cfg = DSAConfig(
        topk=8,
        n_heads=2,
        head_dim=32,
        rope_head_dim=16,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-6,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=False,
    )
    mtp_cfg = MTPConfig(
        n_layers=1,
        depth=3,
        target_activation_layers="last",
        norm_strategy="megatron",
        is_moe=True,
        nope=None,
        shortcut_moe=True,
        dsa=dsa_cfg,
    )
    rows = 16
    dim = cfg.dim
    head_dim = cfg.head_dim
    local_q_heads = cfg.n_heads
    q_size = local_q_heads * head_dim

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    routed_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _FakeTieredExperts:
        def __init__(self, *, is_tiered: bool, is_tiled_prefill: bool) -> None:
            self._is_tiered_routed_experts = is_tiered
            self.is_tiled_prefill = is_tiled_prefill
            self.can_split_demand = False

        def __call__(self, *args, **kwargs):
            if not self._is_tiered_routed_experts and "prefill_acc" in kwargs:
                raise TypeError("non-tiered PreparedRoutedExperts does not accept prefill_acc")
            routed_calls.append((args, kwargs))

    def _build_lane(*, is_offloaded: bool, is_tiled_prefill: bool):
        fake_experts_handle = SimpleNamespace(_is_offloaded_layer_scales=is_offloaded)
        fake_routed = _FakeTieredExperts(is_tiered=is_offloaded, is_tiled_prefill=is_tiled_prefill)
        ffn = object.__new__(LatentMoEWeights)
        for k, v in {
            "gate": torch.zeros((cfg.moe.num_experts, dim), dtype=torch.bfloat16),
            "router_biases": None,
            "shortcut_norm": torch.ones((dim,), dtype=torch.bfloat16),
            "routed_expert_down_proj": torch.zeros((cfg.moe.expert_latent_dim, dim), dtype=torch.bfloat16),
            "routed_expert_up_proj": torch.zeros((dim, cfg.moe.expert_latent_dim), dtype=torch.bfloat16),
            "routed_expert_norm": torch.ones((cfg.moe.expert_latent_dim,), dtype=torch.bfloat16),
            "shared_experts": SimpleNamespace(
                w1=torch.zeros((64, dim), dtype=torch.bfloat16),
                w2=torch.zeros((dim, 64), dtype=torch.bfloat16),
            ),
        }.items():
            object.__setattr__(ffn, k, v)
        weights = SimpleNamespace(
            attention=SimpleNamespace(
                local_q_heads=local_q_heads,
                q_size=q_size,
                kv_size=head_dim,
                qkv_proj=None,
                wo=torch.zeros((dim, q_size), dtype=torch.bfloat16),
                indexer=SimpleNamespace(
                    wq_b=torch.zeros((dsa_cfg.n_heads * dsa_cfg.head_dim, dim), dtype=torch.bfloat16),
                    q_input_norm_weight=torch.ones((dim,), dtype=torch.bfloat16),
                    q_input_norm_bias=torch.zeros((dim,), dtype=torch.bfloat16),
                ),
            ),
            ffn=ffn,
            ffn_norm=torch.ones((dim,), dtype=torch.bfloat16),
            norm=torch.ones((dim,), dtype=torch.bfloat16),
        )
        pool = SimpleNamespace(
            device=torch.device("cpu"),
            key_cache=torch.zeros((1, 16, 1, head_dim), dtype=torch.bfloat16),
            value_cache=torch.zeros((1, 16, 1, head_dim), dtype=torch.bfloat16),
            index_k_cache=torch.zeros((1, 16, dsa_cfg.head_dim), dtype=torch.float8_e4m3fn),
        )

        def _fake_cache_write_init(self, *, rows, config, mtp_cfg, dsa_cfg, weights, tok_embeddings, pool, shard, **_kw):
            self.rows = rows
            self.config = config
            self.mtp_cfg = mtp_cfg
            self.dsa_cfg = dsa_cfg
            self.weights = weights
            self.pool = pool
            self.q_size = q_size
            self._use_disjoint_reduce = False
            self._reduce = lambda src, dst: None
            self.residual = torch.zeros((rows, dim), dtype=torch.bfloat16)
            self.normed = torch.zeros((rows, dim), dtype=torch.bfloat16)
            self.qkv = torch.zeros((rows, q_size + 2 * head_dim), dtype=torch.bfloat16)
            self.kw_idx = torch.zeros((rows, dsa_cfg.n_heads), dtype=torch.bfloat16)
            self._rms_dim_prog = None
            self._rms_dim_opts = {}
            self._ln_q_prog = None
            self._ln_q_opts = {}
            self._dsa_q_prog = None
            self._dsa_q_opts = {}
            self._extract_q_prog = None
            self._extract_q_grid = (1,)
            self._extract_q_opts = {}
            self._res_add_rms_prog = None
            self._res_add_rms_opts = {}
            self._rms_latent_prog = None
            self._rms_latent_opts = {}
            self._res_add2_rms_prog = None
            self._res_add2_rms_opts = {}
            self._router_prog = None
            self._router_opts = {}

        with monkeypatch.context() as mp:
            mp.setattr(mtp_mod._MTPCacheWriteLane, "__init__", _fake_cache_write_init)
            mp.setattr(mtp_mod._MTPCacheWriteLane, "disposable_tensors", lambda self: [])
            mp.setattr(mtp_mod._MTPCacheWriteLane, "run_cache_write", lambda self: None)
            mp.setattr(mtp_mod, "prepare_projection", lambda *a, **kw: (lambda *x, **y: None))
            mp.setattr(mtp_mod, "UnquantizedProjection", lambda *a, **kw: (lambda *x, **y: None))
            mp.setattr(mtp_mod, "PreparedRoutedExperts", lambda *a, **kw: fake_routed)
            mp.setattr(mtp_mod, "PreparedUngatedMLP", lambda *a, **kw: (lambda *x, **y: None))
            mp.setattr(mtp_mod, "PreparedSparseIndexer", lambda *a, **kw: (lambda *x, **y: None))
            mp.setattr(mtp_mod, "compile_only_launches", lambda: nullcontext())
            mp.setattr(mtp_mod.qsa, "compile_sparse_paged_gqa", lambda **kw: None)
            mp.setattr(mtp_mod.qsa, "launch_sparse_paged_gqa", lambda **kw: None)
            mp.setattr(mtp_mod, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=None))
            mp.setattr(mtp_mod, "launch_triton", lambda *a, **kw: None)
            mp.setattr(mtp_mod, "w2_weight_supports_fused_mxfp8", lambda *a, **kw: False)

            lane = mtp_mod._MTPLane(
                rows=rows,
                mode="prefill",
                max_pages=2,
                config=cfg,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                prepared_experts=fake_experts_handle,
                tok_embeddings=torch.zeros((16, dim), dtype=torch.bfloat16),
                lm_head=None,
                pool=pool,
                shard=TensorParallelShard(0, 1),
                session=None,
                workspace=None,
                all_reduce=None,
                activation_mode="a16",
                name="test_mtp.prefill",
            )
            routed_calls.clear()
            lane.run_full(compute_logits=False)
            return lane

    # Tiled offloaded prefill lane (PreparedMistral5MTP prefill_cache_only=False) allocates and passes tiered_prefill_acc.
    tiled_lane = _build_lane(is_offloaded=True, is_tiled_prefill=True)
    assert tiled_lane.tiered_prefill_acc is not None
    assert tuple(tiled_lane.tiered_prefill_acc.shape) == (rows, cfg.moe.expert_latent_dim)
    assert tiled_lane.tiered_prefill_acc.dtype == torch.float32
    assert len(routed_calls) == 1
    assert routed_calls[0][1].get("prefill_acc") is tiled_lane.tiered_prefill_acc
    # Confirm disposable_tensors() includes tiered_prefill_acc (using a CUDA-flagged Tensor subclass on CPU).
    tiled_lane.tiered_prefill_acc = tiled_lane.tiered_prefill_acc.as_subclass(_FakeCudaTensor)
    with monkeypatch.context() as mp:
        mp.setattr(mtp_mod._MTPCacheWriteLane, "disposable_tensors", lambda self: [])
        assert any(t is tiled_lane.tiered_prefill_acc for t in tiled_lane.disposable_tensors())

    # Non-tiled offloaded decode lane does not allocate tiered_prefill_acc (passes prefill_acc=None).
    decode_lane = _build_lane(is_offloaded=True, is_tiled_prefill=False)
    assert decode_lane.tiered_prefill_acc is None
    assert len(routed_calls) == 1
    assert routed_calls[0][1].get("prefill_acc") is None

    # Non-tiered resident MTP lane does not allocate tiered_prefill_acc and does not pass prefill_acc kwarg.
    resident_lane = _build_lane(is_offloaded=False, is_tiled_prefill=False)
    assert resident_lane.tiered_prefill_acc is None
    assert len(routed_calls) == 1
    assert "prefill_acc" not in routed_calls[0][1]


def test_decoder_scratch_overlay_slab_gdp_mxfp8_buffers_aligned_cpu() -> None:
    """gdp.gated_mx values, scale_rows, and scale_mma sit 256B-aligned and disjoint inside overlay_slab."""
    from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch

    cfg = _tiny_flash_moe_config(dim=256, d_lat=128, d_ff=256)

    for tokens in (1, 32, 256):
        scratch = DecoderScratch.allocate(
            tokens,
            cfg,
            "cpu",
            world_size=1,
            compute_logits=False,
            include_mxfp8_gdp_gated=True,
            include_bf16_gdp_gated=False,
            allocate_w2_mx=True,
            allocate_mxfp8=False,
            allocate_tiered_scratch=True,
        )
        assert scratch.overlay_slab is not None
        assert scratch.gdp.gated_mx is not None
        slab_ptr = scratch.overlay_slab.data_ptr()
        slab_end = slab_ptr + scratch.overlay_slab.nbytes

        # _gated_rms_norm_mxfp8 overwrites padded M-tail scale_mma rows with UE8M0 127 on every call,
        # so values, scale_rows, and scale_mma all share DecoderScratch.overlay_slab cleanly.
        ranges: list[tuple[int, int, str]] = []
        for name, t in (
            ("values", scratch.gdp.gated_mx.values),
            ("scale_rows", scratch.gdp.gated_mx.scale_rows),
            ("scale_mma", scratch.gdp.gated_mx.scale_mma),
        ):
            s = t.data_ptr()
            e = s + t.numel() * t.element_size()
            assert slab_ptr <= s < e <= slab_end, f"gdp.gated_mx.{name} not inside overlay_slab"
            assert (s - slab_ptr) % 256 == 0, f"gdp.gated_mx.{name} not 256B aligned"
            ranges.append((s, e, name))
        ranges.sort()
        for (s0, e0, n0), (s1, e1, n1) in zip(ranges, ranges[1:]):
            assert e0 <= s1, f"gdp.gated_mx.{n0} [{s0},{e0}) overlaps {n1} [{s1},{e1})"

        if tokens % 128 != 0:
            assert int(scratch.gdp.gated_mx.scale_mma.max().item()) == 0
            assert int(scratch.gdp.gated_mx.scale_mma.min().item()) == 0
        if tokens == 256:
            sliced = scratch.rows(64)
            assert sliced.gdp.gated_mx is not None
            assert sliced.gdp.gated_mx.values.data_ptr() == scratch.gdp.gated_mx.values.data_ptr()
            assert sliced.gdp.gated_mx.scale_rows.data_ptr() == scratch.gdp.gated_mx.scale_rows.data_ptr()
            assert sliced.gdp.gated_mx.scale_mma.data_ptr() == scratch.gdp.gated_mx.scale_mma.data_ptr()
