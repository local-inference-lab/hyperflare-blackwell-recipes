# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Mistral 5 opt-in --dense-quantization mxfp8."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import ResolvedModel
from hyperflare_recipes.recipes.mistral5 import weights as wmod
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    PreparationConfig,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    _is_mxfp8_weight,
    decoder_indexer_q_scratch_flags,
    decoder_weights_have_mxfp8_inputs,
    decoder_weights_support_fused_w2_mxfp8,
)
from hyperflare_recipes.recipes.mistral5.recipe import (
    DenseQuantizationParameters,
    GDPQuantizationParameters,
    LocalSparkParameters,
    Mistral5Parameters,
    RECIPE,
    _FLASH_GDP_LAYERS,
    _FLASH_GDP_OUT_COLS,
    _FLASH_GDP_QKV_GATE_ROWS,
    _FLASH_HIDDEN_SIZE,
    _mxfp8_dense_weight_savings,
    _mxfp8_gdp_weight_savings,
)
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters

from tests.mistral5.test_flash_variant import _flash_params_dict


def _tiny_mistral5_config(*, with_quantization: bool) -> Mistral5Config:
    """Build a minimal 128-aligned Mistral 5 config covering GDP, Dense FFN, Sparse MQA/DSA, MoE, and MTP."""
    raw = _flash_params_dict()
    raw["dim"] = 256
    raw["n_layers"] = 4
    raw["hybrid_layer_pattern"] = "M-*E"
    raw["head_dim"] = 128
    raw["hidden_dim"] = 256
    raw["n_heads"] = 2
    raw["n_kv_heads"] = 1
    raw["vocab_size"] = 512
    raw["gdp"]["n_qk_heads"] = 2
    raw["gdp"]["n_v_heads"] = 2
    raw["gdp"]["qk_head_dim"] = 64
    raw["gdp"]["v_head_dim"] = 64
    raw["gdp"]["num_householder"] = 2
    raw["dsa"]["n_heads"] = 2
    raw["dsa"]["head_dim"] = 64
    raw["dsa"]["sharing"] = "off,off,full,off"
    raw["moe"]["num_experts"] = 4
    raw["moe"]["num_experts_per_tok"] = 2
    raw["moe"]["expert_hidden_dim"] = 256
    raw["moe"]["expert_latent_dim"] = 128
    raw["mtp"]["dsa"]["n_heads"] = 2
    raw["mtp"]["dsa"]["head_dim"] = 64
    raw.pop("vision_encoder", None)
    if with_quantization:
        raw["quantization"] = {
            "qscheme_act": "BLOCK",
            "qformat_act": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        }
    return Mistral5Config.from_dict(raw)


def _cpu_loader_for_config(
    cfg: Mistral5Config,
    *,
    dense_quantization: str | None,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
) -> wmod.Mistral5WeightLoader:
    """Construct an opened Mistral5WeightLoader backed by in-memory CPU tensors matching ``cfg``."""
    specs = cfg.expected_checkpoint_tensors(include_mtp=True, include_vision=False)
    dtype_map = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "U8": torch.uint8,
    }
    sources: dict[str, torch.Tensor] = {}
    for name, (dtype_name, shape) in specs.items():
        dtype = dtype_map[dtype_name]
        if dtype == torch.float32 and name.endswith(".qscale_weight"):
            sources[name] = torch.ones(shape, dtype=dtype)
        elif dtype == torch.uint8:
            sources[name] = torch.zeros(shape, dtype=dtype)
        else:
            sources[name] = torch.zeros(shape, dtype=dtype)

    manifest = SimpleNamespace(config=cfg, tensors={})
    loader = object.__new__(wmod.Mistral5WeightLoader)
    loader.manifest = manifest
    loader.device = torch.device("cpu")
    loader.prefixes = None
    loader._display = None
    loader.config = cfg
    loader.shard = shard
    loader.include_mtp = True
    loader.include_vision = False
    loader.validate_scales = True
    loader.host_allocator = None
    loader.mapped_host_bytes = 0
    loader.mtp_overlay = None
    loader.load_mtp_indexer = True
    loader.expert_scale_compression = None
    loader.dense_quantization = dense_quantization
    loader._expert_scale_scratch = None
    loader._overlay_keys = set()
    loader._overlay_storage_ptrs = set()
    loader._overlay_copied_bytes = 0
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None, payload_bytes=0)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, *, numeric=True: dst.copy_(src)
    return loader


def _fake_mxfp8_weight(rows: int, cols: int) -> MXFP8LinearWeight:
    return MXFP8LinearWeight(
        weight=None,
        in_features=cols,
        padded_in_features=cols,
        out_features=rows,
    )


@pytest.mark.parametrize(
    ("world_size", "expected_total", "expected_no_mtp", "expected_local_window"),
    [
        (1, 5_641_912_320, 5_395_906_560, 5_636_505_600),
        (2, 3_173_744_640, 3_038_576_640, 3_168_337_920),
        (4, 1_939_660_800, 1_859_911_680, 1_934_254_080),
        (8, 1_322_618_880, 1_270_579_200, 1_317_212_160),
    ],
)
def test_flash_dense_quantization_cli_planning_and_identities_cpu(
    tmp_path,
    world_size: int,
    expected_total: int,
    expected_no_mtp: int,
    expected_local_window: int,
) -> None:
    """--dense-quantization mxfp8 parses, validates, reproduces, and plans exact Flash byte deltas."""
    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    assert _mxfp8_dense_weight_savings(world_size, flash_ckpt, include_mtp=True, include_mtp_indexer=True) == expected_total
    assert _mxfp8_dense_weight_savings(world_size, flash_ckpt, include_mtp=False, include_mtp_indexer=True) == expected_no_mtp
    assert (
        _mxfp8_dense_weight_savings(world_size, flash_ckpt, include_mtp=True, include_mtp_indexer=False)
        == expected_local_window
    )

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, flash_ckpt)

    args_default = parse_args(["export", "nemochonk-flash"], recipes=(RECIPE,))
    params_default = preparation.resolve_parameters(model, args_default, configuration)
    assert params_default.dense_quantization.dense_quantization is None

    args_dense = parse_args(["export", "nemochonk-flash", "--dense-quantization", "mxfp8"], recipes=(RECIPE,))
    params_dense = preparation.resolve_parameters(model, args_dense, configuration)
    assert params_dense.dense_quantization.dense_quantization == "mxfp8"

    assert PreparationConfig(parameters=params_default).dense_quantization is None
    assert PreparationConfig(parameters=params_dense).dense_quantization == "mxfp8"

    # TP1/TP2/TP4/TP8 are all 128-aligned for non-GDP Flash dense projections (including TP8 where GDP fails).
    ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, root=params_dense)
    params_dense.validate(ctx)
    assert "--dense-quantization" not in params_default.reproduction_args(ctx)
    repro = params_dense.reproduction_args(ctx)
    assert "--dense-quantization" in repro
    assert repro[repro.index("--dense-quantization") + 1] == "mxfp8"

    # Derive real memory plan on SM103 (admits TP1/2/4/8 resident) and check exact byte delta.
    devices = tuple(
        planning.Gpu(i, "NVIDIA Blackwell", f"GPU-{i:04d}", 288 << 30, 280 << 30, (10, 3))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_default)
    dense_plan = preparation.derive(configuration, model, host, gpus=gpu_sel, parameters=params_dense)
    assert base_plan.weights_bytes - dense_plan.weights_bytes == expected_total

    # Without MTP, only backbone dense savings are subtracted.
    no_mtp_default = replace(params_default, speculation=SpeculationParameters(draft_tokens=0))
    no_mtp_dense = replace(params_dense, speculation=SpeculationParameters(draft_tokens=0))
    ctx_no_mtp = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, root=no_mtp_dense)
    base_no_mtp = no_mtp_default.adjust_weights_bytes(flash_ckpt.device_bytes, replace(ctx_no_mtp, root=no_mtp_default))
    assert base_no_mtp - no_mtp_dense.adjust_weights_bytes(flash_ckpt.device_bytes, ctx_no_mtp) == expected_no_mtp

    # With --mtp-local-window, MTP DSA indexer wq_b is omitted and not double-subtracted.
    lw_default = replace(params_default, localspark=LocalSparkParameters(mtp_local_window=256))
    lw_dense = replace(params_dense, localspark=LocalSparkParameters(mtp_local_window=256))
    ctx_lw = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, root=lw_dense)
    base_lw = lw_default.adjust_weights_bytes(flash_ckpt.device_bytes, replace(ctx_lw, root=lw_default))
    assert base_lw - lw_dense.adjust_weights_bytes(flash_ckpt.device_bytes, ctx_lw) == expected_local_window

    # Combined --gdp-quantization mxfp8 + --dense-quantization mxfp8 adds cleanly at TP1/2/4.
    if world_size in (1, 2, 4):
        both = replace(params_dense, gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"))
        ctx_both = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=world_size, root=both)
        both.validate(ctx_both)
        expected_gdp = _mxfp8_gdp_weight_savings(
            world_size,
            hidden_size=_FLASH_HIDDEN_SIZE,
            gdp_layers=_FLASH_GDP_LAYERS,
            qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
            out_cols=_FLASH_GDP_OUT_COLS,
        )
        base_adj = params_default.adjust_weights_bytes(flash_ckpt.device_bytes, replace(ctx, root=params_default))
        assert base_adj - both.adjust_weights_bytes(flash_ckpt.device_bytes, ctx_both) == expected_total + expected_gdp

    t_bf, ns_bf, id_bf = _preparation_identities({"dim": 5632}, ["h0"], PreparationConfig(parameters=params_default), world_size)
    t_dn, ns_dn, id_dn = _preparation_identities({"dim": 5632}, ["h0"], PreparationConfig(parameters=params_dense), world_size)
    assert ns_bf == {}
    assert ns_dn == {"dense_quantization": "mxfp8"}
    assert t_bf != t_dn
    assert id_bf != id_dn


def test_dense_quantization_validation_rejects_invalid_format_and_unaligned_tp_cpu() -> None:
    """Invalid dense_quantization values and non-128-aligned TP widths fail closed."""
    flash_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")

    with pytest.raises(ValueError, match="dense_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                dense_quantization=DenseQuantizationParameters(dense_quantization="nvfp4")
            )
        )

    with pytest.raises(ValueError, match="dense_quantization"):
        wmod.Mistral5Weights.load(None, "cpu", dense_quantization="nvfp4")  # type: ignore[arg-type]

    params_dense = Mistral5Parameters(
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8")
    )
    unaligned_ctx = ParameterContext(recipe=RECIPE, checkpoint=flash_ckpt, world_size=3, root=params_dense)
    with pytest.raises(UsageError, match="128-aligned"):
        params_dense.validate(unaligned_ctx)
    # Planning probe with unaligned world_size does not crash.
    assert params_dense.adjust_weights_bytes(flash_ckpt.device_bytes, unaligned_ctx) == flash_ckpt.device_bytes


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_nano_dense_quantization_plans_only_bf16_latent_projections_cpu(world_size: int) -> None:
    """On Nano, --dense-quantization mxfp8 only accounts for checkpoint-BF16 latent down/up projections."""
    nano_ckpt = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    params_default = replace(RECIPE.parameters)
    params_dense = replace(
        RECIPE.parameters,
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
    )
    ctx_default = ParameterContext(recipe=RECIPE, checkpoint=nano_ckpt, world_size=world_size, root=params_default)
    ctx_dense = ParameterContext(recipe=RECIPE, checkpoint=nano_ckpt, world_size=world_size, root=params_dense)
    params_dense.validate(ctx_dense)
    base = params_default.adjust_weights_bytes(nano_ckpt.device_bytes, ctx_default)
    after = params_dense.adjust_weights_bytes(nano_ckpt.device_bytes, ctx_dense)
    # 29 MoE layers (28 backbone + 1 MTP) x (768x3072 + 3072x768) BF16 -> MXFP8 packed.
    assert base - after == 128_286_720

    no_mtp_default = replace(params_default, speculation=SpeculationParameters(draft_tokens=0))
    no_mtp_dense = replace(params_dense, speculation=SpeculationParameters(draft_tokens=0))
    base_no_mtp = no_mtp_default.adjust_weights_bytes(
        nano_ckpt.device_bytes, replace(ctx_default, root=no_mtp_default)
    )
    after_no_mtp = no_mtp_dense.adjust_weights_bytes(
        nano_ckpt.device_bytes, replace(ctx_dense, root=no_mtp_dense)
    )
    assert base_no_mtp - after_no_mtp == 123_863_040


def test_loader_converts_all_flash_dense_groups_and_preserves_bf16_gates_norms_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Online MXFP8 converts all 5 Flash dense groups + MTP while preserving BF16 gates, GDP, and wk_weights."""
    cfg = _tiny_mistral5_config(with_quantization=False)
    calls: list[tuple[tuple[int, int], int | None]] = []

    def _fake_quantize(weight: torch.Tensor, *, allocate=None, rows_per_chunk: int | None = None):
        assert weight.dtype == torch.bfloat16
        calls.append((tuple(int(d) for d in weight.shape), rows_per_chunk))
        return _fake_mxfp8_weight(int(weight.shape[0]), int(weight.shape[1]))

    monkeypatch.setattr(wmod, "quantize_bf16_linear_as_mxfp8", _fake_quantize)

    # Default (dense_quantization=None): all Flash non-expert weights stay BF16 tensors.
    loader_bf16 = _cpu_loader_for_config(cfg, dense_quantization=None)
    b0_bf16 = loader_bf16.load_block(0, prepare_b12x=False, temporary=True)
    b1_bf16 = loader_bf16.load_block(1, prepare_b12x=False, temporary=True)
    mtp_bf16 = loader_bf16.load_mtp(0, prepare_b12x=False, temporary=True)
    assert calls == []
    assert isinstance(b0_bf16.ffn.w1, torch.Tensor)
    assert isinstance(b0_bf16.ffn.w2, torch.Tensor)
    assert isinstance(b1_bf16.mixer.qkv_proj, torch.Tensor)
    assert isinstance(b1_bf16.mixer.wo, torch.Tensor)
    assert isinstance(b1_bf16.mixer.indexer.wq_b, torch.Tensor)
    assert isinstance(b1_bf16.ffn.routed_expert_down_proj, torch.Tensor)
    assert isinstance(b1_bf16.ffn.routed_expert_up_proj, torch.Tensor)
    assert isinstance(b1_bf16.ffn.shared_experts.w1, torch.Tensor)
    assert isinstance(b1_bf16.ffn.shared_experts.w2, torch.Tensor)
    assert isinstance(mtp_bf16.linear, torch.Tensor)

    # Enabled (dense_quantization="mxfp8"): all 5 dense groups + MTP convert via quantize_bf16_linear_as_mxfp8.
    loader_mx = _cpu_loader_for_config(cfg, dense_quantization="mxfp8")
    b0_mx = loader_mx.load_block(0, prepare_b12x=False, gdp_quantization=None, temporary=True)
    b1_mx = loader_mx.load_block(1, prepare_b12x=False, gdp_quantization=None, temporary=True)
    mtp_mx = loader_mx.load_mtp(0, prepare_b12x=False, temporary=True)
    emb = loader_mx.load_embeddings(temporary=True)
    lm_head = loader_mx.load_lm_head(temporary=True)

    # Group 1: Dense FFN converted; GDP untouched when gdp_quantization=None.
    assert isinstance(b0_mx.ffn.w1, MXFP8LinearWeight)
    assert isinstance(b0_mx.ffn.w2, MXFP8LinearWeight)
    assert isinstance(b0_mx.mixer.wqkv_gate, torch.Tensor)
    assert isinstance(b0_mx.mixer.wo, torch.Tensor)
    assert isinstance(b0_mx.mixer.w_decay_beta, torch.Tensor)
    assert isinstance(b0_mx.mixer.conv1d, torch.Tensor)

    # Group 2: Sparse MQA + DSA wq_b converted; wk_weights_proj stays BF16.
    assert isinstance(b1_mx.mixer.qkv_proj, MXFP8LinearWeight)
    assert isinstance(b1_mx.mixer.wo, MXFP8LinearWeight)
    assert isinstance(b1_mx.mixer.indexer.wq_b, MXFP8LinearWeight)
    assert isinstance(b1_mx.mixer.indexer.wk_weights_proj, torch.Tensor)

    # Groups 3 & 4: MoE latent down/up + shared experts converted; router gate & norms stay BF16.
    assert isinstance(b1_mx.ffn.routed_expert_down_proj, MXFP8LinearWeight)
    assert isinstance(b1_mx.ffn.routed_expert_up_proj, MXFP8LinearWeight)
    assert isinstance(b1_mx.ffn.shared_experts.w1, MXFP8LinearWeight)
    assert isinstance(b1_mx.ffn.shared_experts.w2, MXFP8LinearWeight)
    assert isinstance(b1_mx.ffn.gate, torch.Tensor)
    assert isinstance(b1_mx.ffn.routed_expert_norm, torch.Tensor)

    # Group 5: MTP dense linears converted; MTP router gate & wk_weights_proj stay BF16.
    assert isinstance(mtp_mx.linear, MXFP8LinearWeight)
    assert isinstance(mtp_mx.attention.qkv_proj, MXFP8LinearWeight)
    assert isinstance(mtp_mx.attention.wo, MXFP8LinearWeight)
    assert isinstance(mtp_mx.attention.indexer.wq_b, MXFP8LinearWeight)
    assert isinstance(mtp_mx.attention.indexer.wk_weights_proj, torch.Tensor)
    assert isinstance(mtp_mx.ffn.routed_expert_down_proj, MXFP8LinearWeight)
    assert isinstance(mtp_mx.ffn.routed_expert_up_proj, MXFP8LinearWeight)
    assert isinstance(mtp_mx.ffn.shared_experts.w1, MXFP8LinearWeight)
    assert isinstance(mtp_mx.ffn.shared_experts.w2, MXFP8LinearWeight)
    assert isinstance(mtp_mx.ffn.gate, torch.Tensor)

    # Embeddings and lm_head remain BF16.
    assert isinstance(emb, torch.Tensor)
    assert isinstance(lm_head, torch.Tensor)

    # 2 (dense FFN) + 3 (MQA+DSA) + 4 (MoE latent+shared) + 8 (MTP) = 17 converted matrices.
    assert len(calls) == 17
    assert all(chunk == 1024 for _, chunk in calls)


def test_loader_dense_quantization_alignment_guard_fails_closed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-128-aligned rows or columns fail closed before invoking online MXFP8 quantization."""
    cfg = _tiny_mistral5_config(with_quantization=False)
    loader = _cpu_loader_for_config(cfg, dense_quantization="mxfp8")
    loader._sources["bad_rows.weight"] = torch.zeros((192, 256), dtype=torch.bfloat16)
    loader._sources["bad_cols.weight"] = torch.zeros((256, 192), dtype=torch.bfloat16)

    called = False

    def _must_not_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("quantize_bf16_linear_as_mxfp8 should not be called on unaligned dimensions")

    monkeypatch.setattr(wmod, "quantize_bf16_linear_as_mxfp8", _must_not_run)

    with pytest.raises(ValueError, match="128-aligned"):
        loader.load_mxfp8_linear("bad_rows", temporary=True)
    with pytest.raises(ValueError, match="128-aligned"):
        loader.load_mxfp8_linear("bad_cols", temporary=True)
    assert called is False


def test_loader_nano_qscale_weight_preserved_under_dense_quantization_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checkpoints with .qscale_weight keep checkpoint scales instead of online requantization."""
    cfg = _tiny_mistral5_config(with_quantization=True)
    qscale_calls: list[tuple[int, int]] = []
    online_calls: list[tuple[int, int]] = []

    def _fake_with_qscale(weight, qscale, **kwargs):
        qscale_calls.append((int(weight.shape[0]), int(weight.shape[1])))
        return _fake_mxfp8_weight(int(weight.shape[0]), int(weight.shape[1]))

    def _fake_online(weight, **kwargs):
        online_calls.append((int(weight.shape[0]), int(weight.shape[1])))
        return _fake_mxfp8_weight(int(weight.shape[0]), int(weight.shape[1]))

    monkeypatch.setattr(wmod, "quantize_bf16_with_qscale_to_mxfp8", _fake_with_qscale)
    monkeypatch.setattr(wmod, "quantize_bf16_linear_as_mxfp8", _fake_online)

    loader = _cpu_loader_for_config(cfg, dense_quantization="mxfp8")
    b0 = loader.load_block(0, prepare_b12x=False, temporary=True)
    b1 = loader.load_block(1, prepare_b12x=False, temporary=True)
    mtp = loader.load_mtp(0, prepare_b12x=False, temporary=True)

    # Dense FFN (2), Sparse MQA+DSA (3), shared experts (2), MTP linear+MQA+DSA+shared (6) = 13 use checkpoint qscale.
    assert len(qscale_calls) == 13
    # Only backbone + MTP routed_expert_{down,up}_proj (4 matrices) lack .qscale_weight and use online quantization.
    assert online_calls == [(128, 256), (256, 128), (128, 256), (256, 128)]
    assert isinstance(b0.ffn.w1, MXFP8LinearWeight)
    assert isinstance(b1.ffn.routed_expert_down_proj, MXFP8LinearWeight)
    assert isinstance(mtp.ffn.routed_expert_up_proj, MXFP8LinearWeight)


def test_dense_quantization_activates_fused_w2_wide_residual_and_indexer_mxfp8_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Online MXFP8 Flash weights activate fused w2, wide-residual MXFP8 inputs, and fused DSA LayerNorm+MXFP8."""
    cfg = _tiny_mistral5_config(with_quantization=False)
    monkeypatch.setattr(
        wmod,
        "quantize_bf16_linear_as_mxfp8",
        lambda w, **kw: _fake_mxfp8_weight(int(w.shape[0]), int(w.shape[1])),
    )
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: False)

    loader_bf16 = _cpu_loader_for_config(cfg, dense_quantization=None)
    weights_bf16 = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        blocks=(
            loader_bf16.load_block(0, prepare_b12x=False, temporary=True),
            loader_bf16.load_block(1, prepare_b12x=False, temporary=True),
        ),
    )
    assert decoder_weights_support_fused_w2_mxfp8(weights_bf16, "cuda:0") is False
    assert decoder_weights_have_mxfp8_inputs(weights_bf16) is False
    assert decoder_indexer_q_scratch_flags(
        weights_bf16, 64, 4096, activation_mode="auto", session=None, device="cuda:0"
    ) == (False, True)

    loader_mx = _cpu_loader_for_config(cfg, dense_quantization="mxfp8")
    weights_mx = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        blocks=(
            loader_mx.load_block(0, prepare_b12x=False, temporary=True),
            loader_mx.load_block(1, prepare_b12x=False, temporary=True),
        ),
    )
    assert decoder_weights_support_fused_w2_mxfp8(weights_mx, "cuda:0") is True
    assert decoder_weights_have_mxfp8_inputs(weights_mx) is True
    assert decoder_indexer_q_scratch_flags(
        weights_mx, 64, 4096, activation_mode="auto", session=None, device="cuda:0"
    ) == (True, False)
    assert _is_mxfp8_weight(weights_mx.blocks[0].ffn.w1) is True
    assert _is_mxfp8_weight(torch.zeros(4, 4)) is False
    assert _is_mxfp8_weight(object()) is False


def test_local_flash_checkpoint_directory_planning_and_validation_cpu(tmp_path) -> None:
    """Local Flash checkpoint directories with params.json dim=5632 plan Flash savings and reject TP3."""
    import json
    from ignition.declaration import Checkpoint

    local_dir = tmp_path / "local-flash-ckpt"
    local_dir.mkdir()
    (local_dir / "params.json").write_text(json.dumps({"dim": 5632}), encoding="utf-8")
    local_ckpt = Checkpoint(
        alias="local-flash",
        repository=str(local_dir),
        revision="local",
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=100_000_000_000,
        device_bytes=100_000_000_000,
    )
    assert _mxfp8_dense_weight_savings(2, local_ckpt, include_mtp=True, include_mtp_indexer=True) == 3_173_744_640
    params_dense = Mistral5Parameters(
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8")
    )
    with pytest.raises(UsageError, match="128-aligned"):
        params_dense.validate(ParameterContext(recipe=RECIPE, checkpoint=local_ckpt, world_size=3, root=params_dense))


def test_loader_dense_quantization_persistent_allocation_path_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_mxfp8_linear(temporary=False) stages temporary BF16 and allocates packed MXFP8 via persistent_empty."""
    cfg = _tiny_mistral5_config(with_quantization=False)
    loader = _cpu_loader_for_config(cfg, dense_quantization="mxfp8")
    bf16_temps: list[bool] = []
    allocs: list[object] = []

    orig_bf16 = loader.load_bf16_linear_group

    def _spy_bf16(*args, **kwargs):
        bf16_temps.append(bool(kwargs.get("temporary", False)))
        return orig_bf16(*args, **kwargs)

    def _spy_quantize(weight: torch.Tensor, *, allocate=None, rows_per_chunk: int | None = None):
        allocs.append(allocate)
        assert rows_per_chunk == 1024
        return _fake_mxfp8_weight(int(weight.shape[0]), int(weight.shape[1]))

    monkeypatch.setattr(loader, "load_bf16_linear_group", _spy_bf16)
    monkeypatch.setattr(wmod, "quantize_bf16_linear_as_mxfp8", _spy_quantize)

    packed = loader.load_mxfp8_linear("layers.1.ffn.ffn.w1", temporary=False)
    assert isinstance(packed, MXFP8LinearWeight)
    assert bf16_temps == [True]
    assert allocs == [wmod.persistent_empty]
