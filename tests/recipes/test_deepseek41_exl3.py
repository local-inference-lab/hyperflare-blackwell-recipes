# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for DeepSeek V4.1 Flash uniform EXL3 MUL1 support."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import bootstrap, recipe
from hyperflare_recipes.recipes.deepseek41.config import (
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
    ModelConfig,
)
from hyperflare_recipes.recipes.deepseek41.exl3 import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    EXL3_MUL1_SENTINEL,
    Exl3DequantCache,
    _exl3_bits_from_tile_i16,
    _inspect_local_exl3_layer_bits,
    _normalize_exl3_bits,
    dequantize_mul1_linear,
    dequantize_mul1_source_slice,
    dequantize_mul1_tiles,
    quantize_mul1_source_to_mxfp8_blocks,
    estimate_exl3_checkpoint_bytes,
    expected_exl3_linear_shape,
    hadamard_128_matrix,
    load_exl3_mul1_experts,
    mul1_codebook_lut,
    quantize_float_source_to_mxfp8_blocks,
    validate_exl3_quantization,
    validate_mul1_sentinel,
)
from hyperflare_recipes.recipes.deepseek41.weights import (
    DeepSeekWeightLoader,
    annotate_deepseek41_weights,
)
from ignition import planning
from ignition.parameters import SpeculationParameters
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.rebuild_manifest import Replicated, lookup_partition
from ignition.errors import UsageError


_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
_EXL3_SNAPSHOT_ENV = "FLARE_DEEPSEEK41_EXL3_SNAPSHOT"
_EXL3_HALF_BIT_SNAPSHOT_ENV = "FLARE_DEEPSEEK41_EXL3_HALF_BIT_SNAPSHOT"
_EXL3_MIA1214_FP16_ENGRAM_ENV = "FLARE_DEEPSEEK41_MIA1214_FP16_ENGRAM"


def _base_exl3_config(
    *,
    codebook: str = "mul1",
    out_scales: str = "always",
    hidden_size: int = 5120,
    moe_intermediate_size: int = 2304,
    num_hidden_layers: int = 40,
    n_routed_experts: int = 384,
    num_experts_per_tok: int = 6,
) -> dict:
    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "n_routed_experts": n_routed_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "swiglu_limit": 10.0,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    text["compress_ratios"] = list(text["compress_ratios"]) + [0, 0, 0]
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.6.1",
            "avg_bits": 2.9,
            "head_bits": 6,
            "out_scales": out_scales,
            "codebook": codebook,
            "mtp_bits": 4,
        },
    }


def _make_exl3_tensors(
    prefix: str,
    *,
    in_features: int,
    out_features: int,
    bits: int | float,
    gen: torch.Generator,
    scale: float = 0.08,
    mul1_value: int = (-2082680531),
) -> dict[str, torch.Tensor]:
    half_bits = int(round(float(bits) * 2))
    assert half_bits * 0.5 == float(bits)
    trellis = torch.randint(
        -32768,
        32768,
        (in_features // 16, out_features // 16, 8 * half_bits),
        generator=gen,
        dtype=torch.int16,
    )
    suh = torch.where(
        torch.randint(0, 2, (in_features,), generator=gen) == 0, -1.0, 1.0
    ).to(torch.float16)
    svh = (
        torch.where(torch.randint(0, 2, (out_features,), generator=gen) == 0, -1.0, 1.0)
        * (scale * (0.5 + torch.rand((out_features,), generator=gen)))
    ).to(torch.float16)
    mul1 = torch.tensor(mul1_value, dtype=torch.int32)
    return {
        f"{prefix}.trellis": trellis,
        f"{prefix}.suh": suh,
        f"{prefix}.svh": svh,
        f"{prefix}.mul1": mul1,
    }


def _write_indexed_checkpoint(
    root: Path, config: dict, tensors: dict[str, torch.Tensor]
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_name))
    weight_map = {name: shard_name for name in sorted(tensors)}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    return root


# ---------------------------------------------------------------------------
# CPU-only contract & validation tests
# ---------------------------------------------------------------------------


def test_exl3_config_and_mul1_sentinel_validation(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "valid"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps(_base_exl3_config()))
    loaded = ModelConfig.load(cfg_dir)
    assert loaded.is_exl3

    # Signed int32 sentinel (-2082680531) and unsigned 0x83DCD12D both validate.
    validate_mul1_sentinel(EXL3_MUL1_SENTINEL, name="unsigned")
    validate_mul1_sentinel((-2082680531), name="signed")
    validate_mul1_sentinel(
        torch.tensor((-2082680531), dtype=torch.int32), name="i32_tensor"
    )

    with pytest.raises(ValueError, match="expected EXL3 MUL1 sentinel"):
        validate_mul1_sentinel(0x12345678, name="bad_val")
    with pytest.raises(ValueError, match="expected scalar"):
        validate_mul1_sentinel(
            torch.tensor([(-2082680531), 0], dtype=torch.int32), name="vec"
        )

    for bad_cb in ("mcg", "3inst", "lut_e4m3", ""):
        with pytest.raises(ValueError, match="mul1"):
            validate_exl3_quantization(
                {"quant_method": "exl3", "codebook": bad_cb, "out_scales": "always"}
            )

    bad_dir = tmp_path / "bad_cb"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps(_base_exl3_config(codebook="mcg")))
    with pytest.raises(ValueError, match="mul1"):
        ModelConfig.load(bad_dir)


def test_exl3_recipe_inspection_gb10_tp2_planning_and_rejections(
    tmp_path: Path,
) -> None:
    meta = tmp_path / "exl3_meta"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps(_base_exl3_config()))

    ckpt = recipe.RECIPE.inspect_replacement(meta, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None
    assert ckpt.exl3_codebook == "mul1"
    assert tuple(ckpt.ranks.keys()) == (1, 2, 3, 6)
    assert tuple(ckpt.plain_ranks.keys()) == (1, 2, 3, 6)
    assert ckpt.device_bytes < recipe.RECIPE.checkpoints[0].device_bytes

    gpus_2 = tuple(
        planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1))
        for i in range(2)
    )
    params_plain = replace(
        recipe.RECIPE.parameters, max_concurrency=4, speculation=None
    )
    plan_plain = planning.fit(
        recipe.RECIPE, ckpt, gpus_2, parameters=params_plain, reserve_bytes=6 << 30
    )
    assert len(plan_plain.gpus) == 2
    assert plan_plain.pages > 0
    assert not plan_plain.parameters.tiered_moe_offload.enabled

    params_dspark = replace(
        recipe.RECIPE.parameters,
        max_concurrency=4,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=64,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=32,
        ),
    )
    plan_dspark = planning.fit(
        recipe.RECIPE, ckpt, gpus_2, parameters=params_dspark, reserve_bytes=6 << 30
    )
    assert len(plan_dspark.gpus) == 2
    assert plan_dspark.pages > 0

    # Explicit TP=4 must be rejected because 2304 // 4 = 576 is not divisible by Hadamard block_size=128.
    gpus_4 = tuple(
        planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1))
        for i in range(4)
    )
    with pytest.raises(UsageError, match="moe_intermediate_size/128"):
        planning.plan(
            recipe.RECIPE,
            ckpt,
            gpus_4,
            parameters=replace(params_plain, tensor_parallel=4),
        )

    # Offload must be rejected cleanly for EXL3 checkpoints.
    params_offload = replace(
        params_plain,
        tiered_moe_offload=replace(params_plain.tiered_moe_offload, enabled=True),
    )
    with pytest.raises(UsageError, match="--enable-offload"):
        planning.fit(
            recipe.RECIPE,
            ckpt,
            gpus_2,
            parameters=params_offload,
            reserve_bytes=6 << 30,
        )


def test_exl3_preparation_config_world_sizes_and_guards() -> None:
    cfg_tp2 = bootstrap.PreparationConfig(devices=(0, 1), is_exl3=True)
    assert cfg_tp2.is_exl3 and cfg_tp2.devices == (0, 1)

    with pytest.raises(ValueError, match="TP1/TP2/TP3/TP6 with EXL3"):
        bootstrap.PreparationConfig(devices=(0, 1, 2, 3), is_exl3=True)

    with pytest.raises(ValueError, match="offload"):
        bootstrap.PreparationConfig(
            devices=(0, 1),
            is_exl3=True,
            parameters=replace(
                recipe.RECIPE.parameters,
                tiered_moe_offload=replace(
                    recipe.RECIPE.parameters.tiered_moe_offload, enabled=True
                ),
            ),
        )


def test_exl3_mixed_bitrate_and_alignment_rejected_fail_closed() -> None:
    gen = torch.Generator().manual_seed(7)
    H, inter = 256, 256

    class _CpuStubLoader:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._sources = tensors
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src: torch.Tensor, **_kwargs) -> None:
            dst.copy_(src)

    prefixes = [f"layers.0.ffn.experts.{e}" for e in range(2)]

    # Mixed bitrate layer (expert 0 = 3-bit, expert 1 = 2-bit) must fail closed.
    mixed_tensors: dict[str, torch.Tensor] = {}
    for e, bits in ((0, 3), (1, 2)):
        mixed_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w1",
                in_features=H,
                out_features=inter,
                bits=bits,
                gen=gen,
            )
        )
        mixed_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w3",
                in_features=H,
                out_features=inter,
                bits=bits,
                gen=gen,
            )
        )
        mixed_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w2",
                in_features=inter,
                out_features=H,
                bits=bits,
                gen=gen,
            )
        )
    with pytest.raises(ValueError, match="uniform"):
        load_exl3_mul1_experts(
            _CpuStubLoader(mixed_tensors),
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, inter),
            swiglu_limit=10.0,
            layer=0,
        )

    # Non-128-aligned intermediate_range must fail closed.
    uniform_tensors: dict[str, torch.Tensor] = {}
    for e in range(2):
        uniform_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w1",
                in_features=H,
                out_features=inter,
                bits=3,
                gen=gen,
            )
        )
        uniform_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w3",
                in_features=H,
                out_features=inter,
                bits=3,
                gen=gen,
            )
        )
        uniform_tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w2",
                in_features=inter,
                out_features=H,
                bits=3,
                gen=gen,
            )
        )
    with pytest.raises(ValueError, match="128"):
        load_exl3_mul1_experts(
            _CpuStubLoader(uniform_tensors),
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, 192),
            swiglu_limit=10.0,
            layer=0,
        )

    # Bad MUL1 sentinel must fail closed.
    bad_mul1_tensors = dict(uniform_tensors)
    bad_mul1_tensors["layers.0.ffn.experts.0.w1.mul1"] = torch.tensor(
        0x11111111, dtype=torch.int32
    )
    with pytest.raises(ValueError, match="MUL1 sentinel"):
        load_exl3_mul1_experts(
            _CpuStubLoader(bad_mul1_tensors),
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, inter),
            swiglu_limit=10.0,
            layer=0,
        )


# ---------------------------------------------------------------------------
# CUDA parity & CUDAGraph tests (GB10 / SM12x)
# ---------------------------------------------------------------------------


def _mxfp8_to_fp32(proj) -> torch.Tensor:
    rows = (
        proj.weight
        if hasattr(proj, "weight") and not isinstance(proj.weight, torch.Tensor)
        else proj
    )
    w_fp8 = getattr(rows, "values", None)
    if w_fp8 is None:
        w_fp8 = rows.weight
    sc = getattr(rows, "scale_rows", None)
    if sc is None:
        sc = rows.scales
    sc_u8 = sc.view(torch.uint8) if sc.dtype != torch.uint8 else sc
    scale_f32 = torch.pow(2.0, (sc_u8.to(torch.int32) - 127).to(torch.float32))
    if w_fp8.ndim == 2:
        n_dim, k_dim = w_fp8.shape
        return (
            w_fp8.float().view(n_dim, k_dim // 32, 32) * scale_f32.unsqueeze(-1)
        ).reshape(n_dim, k_dim)
    n_dim, k_dim, groups = w_fp8.shape
    w_gnk = w_fp8.permute(2, 0, 1).contiguous()
    sc_gnk = (
        scale_f32.permute(2, 0, 1).contiguous()
        if scale_f32.shape == (n_dim, k_dim // 32, groups)
        else scale_f32.reshape(groups, n_dim, k_dim // 32)
    )
    return (
        w_gnk.float().view(groups, n_dim, k_dim // 32, 32) * sc_gnk.unsqueeze(-1)
    ).reshape(groups, n_dim, k_dim)


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU"
)
def test_exl3_mul1_dequantizer_8bpw_finite_cuda() -> None:
    """Dequantizer-only CUDA check for 8-bpw dense EXL3 MUL1 projections (b12x trellis_linear covers up to 6 bpw)."""
    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(116)
    K, N = 512, 256
    raw = _make_exl3_tensors(
        "proj", in_features=K, out_features=N, bits=8, gen=gen, scale=0.1
    )
    w_nk = dequantize_mul1_linear(
        raw["proj.trellis"].to(device),
        raw["proj.suh"].to(device),
        raw["proj.svh"].to(device),
        mul1=raw["proj.mul1"].to(device),
        out_dtype=torch.float32,
    )
    assert w_nk.shape == (N, K) and torch.isfinite(w_nk).all()


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU"
)
@pytest.mark.parametrize("bits", [1.5, 2, 2.5, 3, 3.5, 4, 5, 6])
def test_exl3_mul1_dequantizer_matches_b12x_trellis_linear_cuda(
    bits: int | float,
) -> None:
    from b12x.gemm import trellis_linear
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(100 + int(round(float(bits) * 2)))
    K, N, M = 512, 256, 8
    raw = _make_exl3_tensors(
        "proj", in_features=K, out_features=N, bits=bits, gen=gen, scale=0.1
    )
    trellis = raw["proj.trellis"].to(device)
    suh = raw["proj.suh"].to(device)
    svh = raw["proj.svh"].to(device)
    mul1 = raw["proj.mul1"].to(device)

    w_nk = dequantize_mul1_linear(trellis, suh, svh, out_dtype=torch.float32)
    assert w_nk.shape == (N, K) and torch.isfinite(w_nk).all()

    had = hadamard_128_matrix(device)

    def _ref_hadamard_128(source, destination, pre_scale, post_scale, scale):
        work = source.float()
        if pre_scale is not None:
            work = work * pre_scale.float()
        rows, width = work.shape
        work = (work.view(rows, width // 128, 128) @ had).reshape(rows, width)
        if post_scale is not None:
            work = work * post_scale.float()
        if scale != 1.0:
            work = work * scale
        destination.copy_(work.to(destination.dtype))

    x = (torch.randn((M, K), generator=gen, dtype=torch.float32) * 0.1).to(
        device=device, dtype=torch.float16
    )
    y_deq = (x.float() @ w_nk.T).float()

    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, mul1=mul1, params_dtype=torch.float16
    )
    output = torch.full((M, N), float("nan"), dtype=torch.float16, device=device)
    gemm_output = torch.empty_like(output)
    rotated_f16 = torch.empty_like(x)
    c_tmp = torch.empty((1 << 18,), dtype=torch.float32, device=device)
    kwargs = {"output": output, "gemm_output": gemm_output, "rotated_f16": rotated_f16}
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=M,
        input_dtype=x.dtype,
        output_mode="provided",
        c_tmp_mode="provided",
        hadamard_128=_ref_hadamard_128,
        rotated_f16_provided=True,
        gemm_output_provided=True,
    )
    plan = trellis_linear.plan(
        query, weight=weight, c_tmp=c_tmp, hadamard_128=_ref_hadamard_128
    )
    req = plan.request(
        name=f"test_deq_k{bits}",
        prepare_call=lambda state: PreparedCall(run=lambda: state.run(x, **kwargs)),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((req,))
        output.fill_(float("nan"))
        y_b12x = trellis_linear.run(x, plan=plan, **kwargs).float()
        torch.cuda.synchronize(device)

    rel_l2 = (y_deq - y_b12x).norm().item() / max(y_deq.norm().item(), 1e-12)
    cos = F.cosine_similarity(y_deq.flatten(), y_b12x.flatten(), dim=0).item()
    assert rel_l2 < 1e-3 and cos > 0.99999, f"bits={bits}: rel_l2={rel_l2}, cos={cos}"


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU"
)
@pytest.mark.parametrize("bits", [1.5, 2, 2.5, 3, 3.5, 4])
def test_exl3_synthetic_moe_tp1_tp2_swiglu_limit_and_cudagraph_cuda(
    tmp_path: Path, bits: int | float
) -> None:
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(200 + int(round(float(bits) * 2)))
    H, inter, E, top_k, M = 512, 512, 8, 2, 4
    limit = 10.0

    cfg = _base_exl3_config()
    tensors: dict[str, torch.Tensor] = {}
    for e in range(E):
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w1",
                in_features=H,
                out_features=inter,
                bits=bits,
                gen=gen,
                scale=0.6,
            )
        )
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w3",
                in_features=H,
                out_features=inter,
                bits=bits,
                gen=gen,
                scale=0.6,
            )
        )
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.ffn.experts.{e}.w2",
                in_features=inter,
                out_features=H,
                bits=bits,
                gen=gen,
                scale=0.2,
            )
        )

    ckpt_dir = _write_indexed_checkpoint(tmp_path / f"moe_k{bits}", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)

    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 3.0).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(E, generator=gen)[:top_k].to(torch.int32) for _ in range(M)]
    ).to(device)
    topk_weights = torch.softmax(
        torch.randn((M, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    # Exact FP32 ExLlamaV3 reference
    def _ref_moe(clamp_limit: float | None) -> tuple[torch.Tensor, float]:
        out = torch.zeros((M, H), device=device, dtype=torch.float32)
        max_pre = 0.0
        for e in sorted(set(topk_ids.flatten().tolist())):
            w1 = dequantize_mul1_linear(
                tensors[f"layers.0.ffn.experts.{e}.w1.trellis"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w1.suh"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w1.svh"].to(device),
                out_dtype=torch.float32,
            )
            w3 = dequantize_mul1_linear(
                tensors[f"layers.0.ffn.experts.{e}.w3.trellis"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w3.suh"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w3.svh"].to(device),
                out_dtype=torch.float32,
            )
            w2 = dequantize_mul1_linear(
                tensors[f"layers.0.ffn.experts.{e}.w2.trellis"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w2.suh"].to(device),
                tensors[f"layers.0.ffn.experts.{e}.w2.svh"].to(device),
                out_dtype=torch.float32,
            )
            for m in range(M):
                for k_idx in range(top_k):
                    if int(topk_ids[m, k_idx].item()) != e:
                        continue
                    xm = x[m : m + 1].float()
                    gate = xm @ w1.T
                    up = xm @ w3.T
                    max_pre = max(max_pre, gate.max().item(), up.abs().max().item())
                    if clamp_limit is not None:
                        gate = gate.clamp(max=clamp_limit)
                        up = up.clamp(min=-clamp_limit, max=clamp_limit)
                    out[m : m + 1] += float(topk_weights[m, k_idx].item()) * (
                        (F.silu(gate) * up) @ w2.T
                    )
        return out, max_pre

    y_ref, max_pre = _ref_moe(limit)
    y_unclamped, _ = _ref_moe(None)
    assert max_pre > 12.0, f"expected clamping to trigger, max_pre={max_pre}"
    assert (y_ref - y_unclamped).norm().item() / max(y_ref.norm().item(), 1e-12) > 0.1

    def _run(experts, tag: str) -> torch.Tensor:
        out = torch.full((M, H), float("nan"), device=device, dtype=torch.bfloat16)
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=M,
                top_k=top_k,
                route_num_experts=0,
                output_layout="token",
                input_format="bf16",
            ),
        )
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        }
        req = plan.request(
            name=tag,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(
                    state.bind(
                        a=x,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        output=out,
                        scratch={
                            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
                            for s in state.scratch.scratch_specs()
                        },
                        input_scales_static=True,
                    )
                )
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((req,))
            binding = fused_moe.bind(
                plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=scratch,
                input_scales_static=True,
            )
            out.fill_(float("nan"))
            fused_moe.run(binding=binding)
            torch.cuda.synchronize(device)
            eager = out.clone()
            out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_moe.run(binding=binding)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(eager, out), f"{tag}: CUDAGraph replay not bit-exact"
        return eager.float()

    prefixes = [f"layers.0.ffn.experts.{e}" for e in range(E)]
    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("layers.0.ffn.experts.",),
    ) as loader:
        w_tp1 = load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, inter),
            swiglu_limit=10.0,
            layer=0,
        )
    y_tp1 = _run(w_tp1, f"syn_k{bits}_tp1")

    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 2),
        prefixes=("layers.0.ffn.experts.",),
    ) as loader:
        w_r0 = load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, inter // 2),
            swiglu_limit=limit,
            layer=0,
        )
    y_r0 = _run(w_r0, f"syn_k{bits}_r0")

    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(1, 2),
        prefixes=("layers.0.ffn.experts.",),
    ) as loader:
        w_r1 = load_exl3_mul1_experts(
            loader,
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(inter // 2, inter),
            swiglu_limit=limit,
            layer=0,
        )
    y_r1 = _run(w_r1, f"syn_k{bits}_r1")

    y_tp2 = y_r0 + y_r1
    for label, y in (("TP=1", y_tp1), ("TP=2", y_tp2)):
        rel = (y - y_ref).norm().item() / max(y_ref.norm().item(), 1e-12)
        cos = F.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item()
        assert cos > 0.9995 and rel < 0.03, f"bits={bits} {label}: cos={cos}, rel={rel}"
    assert F.cosine_similarity(y_tp2.flatten(), y_tp1.flatten(), dim=0).item() > 0.9999

    # Verify annotate_deepseek41_weights marks MUL1 suh/svh tensors Replicated.
    if bits in (2.5, 3):
        from b12x.gemm import blockscaled, wo_projection

        rep_val = w_r0._impl.representation.value

        def zero_bf16(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=device, dtype=torch.bfloat16)

        def dummy_mxfp8(n_out: int, k_in: int):
            return blockscaled.pack_mxfp8_linear_weight(
                torch.zeros((n_out, k_in), device=device, dtype=torch.float8_e4m3fn),
                torch.full(
                    (n_out, k_in // 32), 127, device=device, dtype=torch.uint8
                ).view(torch.float8_e8m0fnu),
            )

        dummy_wo = wo_projection.pack_weights(
            torch.zeros((4 * 1024, 4096), device=device, dtype=torch.float8_e4m3fn),
            torch.full(
                (4 * 1024, 4096 // 32), 127, device=device, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu),
            torch.zeros((5120, 4 * 1024), device=device, dtype=torch.float8_e4m3fn),
            torch.full(
                (5120, 4 * 1024 // 32), 127, device=device, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu),
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            block_size=(1, 32),
        )
        fake_layer = SimpleNamespace(
            attention={
                "qkv_a": dummy_mxfp8(128, 128),
                "q_b": dummy_mxfp8(128, 128),
                "output": dummy_wo,
                "q_norm": zero_bf16(128),
                "kv_norm": zero_bf16(128),
                "sink": torch.zeros((32,), device=device, dtype=torch.float32),
            },
            experts=SimpleNamespace(
                experts=w_r0,
                router=zero_bf16(E, H),
                correction=torch.zeros((E,), device=device, dtype=torch.float32),
                vision_correction=None,
                shared=SimpleNamespace(
                    gate_up=dummy_mxfp8(2 * 1152, 5120),
                    down=dummy_mxfp8(5120, 1152),
                ),
            ),
            residual=SimpleNamespace(),
            engram=None,
        )
        fake_weights = SimpleNamespace(
            config=ModelConfig.load(ckpt_dir),
            shard=TensorParallelShard(0, 2),
            embedding=zero_bf16(128, 5120),
            norm=zero_bf16(5120),
            head=zero_bf16(128, 5120),
            layers=(fake_layer,),
            draft=None,
            vision=None,
            replicated_attention=None,
            steering=None,
        )
        annotate_deepseek41_weights(fake_weights, lcm_shards=2)
        for attr in ("gate_suh", "up_suh", "down_svh"):
            assert isinstance(lookup_partition(getattr(rep_val, attr)), Replicated)


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU"
)
def test_exl3_synthetic_dense_mxfp8_wo_slices_and_f16_promotions_cuda(
    tmp_path: Path,
) -> None:
    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(303)
    cfg = _base_exl3_config()
    text = cfg["text_config"]
    H = text["hidden_size"]
    o_rank = text["o_lora_rank"]
    group_width = (text["num_attention_heads"] * text["head_dim"]) // text["o_groups"]

    tensors: dict[str, torch.Tensor] = {}
    tensors.update(
        _make_exl3_tensors(
            "layers.0.attn.wq_a", in_features=H, out_features=1280, bits=6, gen=gen
        )
    )
    for g in range(2):
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.attn.wo_a.slice.{g}",
                in_features=group_width,
                out_features=o_rank,
                bits=5,
                gen=gen,
            )
        )
    tensors.update(
        _make_exl3_tensors(
            "layers.0.attn.wo_b",
            in_features=text["o_groups"] * o_rank,
            out_features=H,
            bits=5,
            gen=gen,
        )
    )
    tensors.update(
        _make_exl3_tensors(
            "layers.2.attn.indexer.wk",
            in_features=512,
            out_features=128,
            bits=8,
            gen=gen,
        )
    )
    tensors.update(
        _make_exl3_tensors("head", in_features=H, out_features=256, bits=6, gen=gen)
    )
    tensors["layers.0.ffn.gate.weight"] = torch.randn(
        (384, H), generator=gen, dtype=torch.float16
    )
    tensors["mtp.0.ffn.gate.bias"] = torch.randn(
        (128,), generator=gen, dtype=torch.float16
    )
    tensors["mtp.2.markov_head.head.weight"] = torch.randn(
        (256, 256), generator=gen, dtype=torch.float16
    )

    ckpt_dir = _write_indexed_checkpoint(tmp_path / "dense", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)
    shard = TensorParallelShard(0, 1)

    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=shard,
        prefixes=(
            "layers.0.attn.",
            "layers.0.ffn.gate.",
            "layers.2.attn.indexer.",
            "head.",
            "mtp.",
        ),
        dspark=True,
    ) as loader:
        wq_a = loader.load_linear("layers.0.attn.wq_a")
        w_ref = dequantize_mul1_linear(
            tensors["layers.0.attn.wq_a.trellis"].to(device),
            tensors["layers.0.attn.wq_a.suh"].to(device),
            tensors["layers.0.attn.wq_a.svh"].to(device),
            out_dtype=torch.float32,
        )
        w_got = _mxfp8_to_fp32(wq_a)
        assert (
            F.cosine_similarity(w_got.flatten(), w_ref.flatten(), dim=0).item() > 0.999
        )

        wo = loader.load_attention_output("layers.0.attn", (0, 2 * o_rank))
        wo_a_ref = torch.cat(
            [
                dequantize_mul1_linear(
                    tensors[f"layers.0.attn.wo_a.slice.{g}.trellis"].to(device),
                    tensors[f"layers.0.attn.wo_a.slice.{g}.suh"].to(device),
                    tensors[f"layers.0.attn.wo_a.slice.{g}.svh"].to(device),
                    out_dtype=torch.float32,
                )
                for g in range(2)
            ],
            dim=0,
        )
        wo_a_got = _mxfp8_to_fp32(wo.wo_a).reshape(-1, group_width)
        assert (
            F.cosine_similarity(wo_a_got.flatten(), wo_a_ref.flatten(), dim=0).item()
            > 0.999
        )

        idx_wk = loader.load_tensor(
            "layers.2.attn.indexer.wk.weight", dtype=torch.bfloat16
        )
        assert (
            idx_wk.dtype == torch.bfloat16
            and idx_wk.shape == (128, 512)
            and torch.isfinite(idx_wk).all()
        )

        # Narrow loader.config.text["vocab_size"] to the synthetic 256-row head/markov fixture
        # so global shape validation checks exact equality against the synthetic vocab size while
        # still exercising TP padding (256 -> 320).
        loader.config.text["vocab_size"] = 256
        head = loader.load_padded_tensor("head.weight", rows=(0, 320))
        assert head.dtype == torch.bfloat16 and head.shape == (320, H)
        assert (head[256:] == 0).all()

        assert loader.load_tensor("layers.0.ffn.gate.weight").dtype == torch.bfloat16
        assert loader.load_tensor("mtp.0.ffn.gate.bias").dtype == torch.float32
        markov = loader.load_padded_tensor(
            "mtp.2.markov_head.head.weight", rows=(0, 256)
        )
        assert markov.dtype == torch.bfloat16 and markov.shape == (256, 256)


def _read_indexed_tensor(
    snap: Path, weight_map: dict[str, str], key: str, device: torch.device
) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(snap / weight_map[key], framework="pt", device="cpu") as fh:
        return fh.get_tensor(key).to(device)


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU"
)
def test_exl3_synthetic_fp16_dense_mxfp8_quantization_cuda(tmp_path: Path) -> None:
    """Unquantized FP16/BF16 dense .weight projections without .scale quantize to MXFP8 via _dense_blocks."""
    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(4109)
    cfg = _base_exl3_config(out_scales="auto")
    H = int(cfg["text_config"]["hidden_size"])
    q_lora = int(cfg["text_config"]["q_lora_rank"])

    head_dim = int(cfg["text_config"]["head_dim"])
    wq_a_fp16 = (torch.randn((q_lora, H), generator=gen, dtype=torch.float32) * 0.08).to(
        torch.float16
    )
    wkv_fp16 = (torch.randn((head_dim, H), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.float16
    )
    tensors = {
        "layers.0.attn.wq_a.weight": wq_a_fp16,
        "layers.0.attn.wkv.weight": wkv_fp16,
    }
    ckpt_dir = _write_indexed_checkpoint(tmp_path / "fp16_dense_exl3", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)

    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("layers.0.attn.",),
    ) as loader:
        wq_a = loader.load_linear("layers.0.attn.wq_a")
        wq_a_got = _mxfp8_to_fp32(wq_a)
        assert wq_a_got.shape == (q_lora, H) and torch.isfinite(wq_a_got).all()
        wq_a_ref = wq_a_fp16.to(device=device, dtype=torch.float32)
        assert F.cosine_similarity(wq_a_got.flatten(), wq_a_ref.flatten(), dim=0).item() > 0.999

        # Column-gather across disjoint 32-col + 96-col slices summing to 128 columns (plus 256-col gather).
        for col_ranges in (((0, 32), (32, 128)), ((0, 256), (512, 768))):
            gathered = loader.load_linear_columns("layers.0.attn.wkv", col_ranges)
            gathered_got = _mxfp8_to_fp32(gathered)
            gathered_ref = torch.cat(
                [wkv_fp16[:, c0:c1] for c0, c1 in col_ranges], dim=1
            ).to(device=device, dtype=torch.float32)
            expected_cols = sum(c1 - c0 for c0, c1 in col_ranges)
            assert gathered_got.shape == (head_dim, expected_cols) and torch.isfinite(gathered_got).all()
            assert (
                F.cosine_similarity(gathered_got.flatten(), gathered_ref.flatten(), dim=0).item()
                > 0.999
            )

        # Padded row/column slice zero-fills out-of-bounds entries and sets neutral UE8M0 scale 127.
        vals, scales, rblk, cblk = quantize_float_source_to_mxfp8_blocks(
            loader,
            "layers.0.attn.wkv",
            rows=(head_dim - 256, head_dim + 128),
            columns=(H - 256, H + 128),
            pad=True,
            temporary=True,
        )
        assert (rblk, cblk) == (1, 32)
        assert vals.shape == (384, 384) and scales.shape == (384, 12)
        assert (vals[256:, :].float() == 0).all()
        assert (vals[:, 256:].float() == 0).all()
        assert (scales[256:, :] == 127).all()
        assert (scales[:, 8:] == 127).all()

    # Mixed sliced EXL3 wo_a.slice.{0,1} + unquantized FP16 wo_b.weight plus BF16/FP32 float projections.
    o_groups = int(cfg["text_config"]["o_groups"])
    o_rank = int(cfg["text_config"]["o_lora_rank"])
    group_width = (
        int(cfg["text_config"]["num_attention_heads"]) * head_dim // o_groups
    )
    mixed_tensors: dict[str, torch.Tensor] = {}
    for g in range(2):
        mixed_tensors.update(
            _make_exl3_tensors(
                f"layers.0.attn.wo_a.slice.{g}",
                in_features=group_width,
                out_features=o_rank,
                bits=5,
                gen=gen,
            )
        )
    wo_b_fp16 = (
        torch.randn((H, o_groups * o_rank), generator=gen, dtype=torch.float32) * 0.04
    ).to(torch.float16)
    mixed_tensors["layers.0.attn.wo_b.weight"] = wo_b_fp16
    wq_a_bf16 = wq_a_fp16.to(torch.bfloat16)
    wkv_fp32 = wkv_fp16.to(torch.float32)
    mixed_tensors["layers.0.attn.wq_a.weight"] = wq_a_bf16
    mixed_tensors["layers.0.attn.wkv.weight"] = wkv_fp32
    mixed_dir = _write_indexed_checkpoint(tmp_path / "mixed_wo_and_dtypes", cfg, mixed_tensors)
    mixed_manifest = inspect_indexed_checkpoint(mixed_dir)
    with DeepSeekWeightLoader(
        mixed_manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("layers.0.attn.",),
    ) as loader:
        wo = loader.load_attention_output("layers.0.attn", (0, 2 * o_rank))
        wo_b_got = _mxfp8_to_fp32(wo.wo_b)
        wo_b_ref = wo_b_fp16[:, : 2 * o_rank].to(device=device, dtype=torch.float32)
        assert wo_b_got.shape == (H, 2 * o_rank) and torch.isfinite(wo_b_got).all()
        assert F.cosine_similarity(wo_b_got.flatten(), wo_b_ref.flatten(), dim=0).item() > 0.999

        bf16_got = _mxfp8_to_fp32(loader.load_linear("layers.0.attn.wq_a"))
        fp32_got = _mxfp8_to_fp32(loader.load_linear("layers.0.attn.wkv"))
        assert F.cosine_similarity(bf16_got.flatten(), wq_a_bf16.to(device).float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(fp32_got.flatten(), wkv_fp32.to(device).flatten(), dim=0).item() > 0.999


@pytest.mark.skipif(
    not _RUN_CUDA or not os.environ.get(_EXL3_SNAPSHOT_ENV),
    reason=f"requires FLARE_RUN_CUDA_TESTS=1 and {_EXL3_SNAPSHOT_ENV}",
)
def test_exl3_real_checkpoint_layer0_tp2_parity_cuda() -> None:
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    snap = Path(os.environ[_EXL3_SNAPSHOT_ENV])
    idx = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snap)
    cfg = ModelConfig.load(snap)
    assert cfg.is_exl3
    text = cfg.text
    E, H, inter, top_k = (
        int(text["n_routed_experts"]),
        int(text["hidden_size"]),
        int(text["moe_intermediate_size"]),
        int(text["num_experts_per_tok"]),
    )
    limit = float(text["swiglu_limit"])
    gen = torch.Generator().manual_seed(7)
    M = 4
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 2.5).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(E, generator=gen)[:top_k].to(torch.int32) for _ in range(M)]
    ).to(device)
    topk_weights = torch.softmax(
        torch.randn((M, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    y_ref = torch.zeros((M, H), device=device, dtype=torch.float32)
    for e in sorted(set(topk_ids.flatten().tolist())):
        mats = {}
        for proj in ("w1", "w3", "w2"):
            key = f"layers.0.ffn.experts.{e}.{proj}"
            mats[proj] = dequantize_mul1_linear(
                _read_indexed_tensor(snap, idx, f"{key}.trellis", device),
                _read_indexed_tensor(snap, idx, f"{key}.suh", device),
                _read_indexed_tensor(snap, idx, f"{key}.svh", device),
                out_dtype=torch.float32,
            )
        for m in range(M):
            for k_idx in range(top_k):
                if int(topk_ids[m, k_idx].item()) != e:
                    continue
                xm = x[m : m + 1].float()
                gate = (xm @ mats["w1"].T).clamp(max=limit)
                up = (xm @ mats["w3"].T).clamp(min=-limit, max=limit)
                y_ref[m : m + 1] += float(topk_weights[m, k_idx].item()) * (
                    (F.silu(gate) * up) @ mats["w2"].T
                )

    prefixes = [f"layers.0.ffn.experts.{i}" for i in range(E)]
    partials = []
    for rank, interval in ((0, (0, inter // 2)), (1, (inter // 2, inter))):
        with DeepSeekWeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(rank, 2),
            prefixes=("layers.0.ffn.experts.",),
        ) as loader:
            experts = loader.load_experts(prefixes, interval, layer=0)
        out = torch.full((M, H), float("nan"), device=device, dtype=torch.bfloat16)
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=M,
                top_k=top_k,
                route_num_experts=0,
                output_layout="token",
                input_format="bf16",
            ),
        )
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        }
        req = plan.request(
            name=f"real_l0_r{rank}",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(
                    state.bind(
                        a=x,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        output=out,
                        scratch={
                            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
                            for s in state.scratch.scratch_specs()
                        },
                        input_scales_static=True,
                    )
                )
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((req,))
            binding = fused_moe.bind(
                plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=scratch,
                input_scales_static=True,
            )
            out.fill_(float("nan"))
            fused_moe.run(binding=binding)
            torch.cuda.synchronize(device)
            eager = out.clone()
            out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_moe.run(binding=binding)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(
                eager, out
            ), f"real Layer0 r{rank}: CUDAGraph replay not bit-exact"
            partials.append(eager.float())
        del experts
        torch.cuda.empty_cache()

    y_tp2 = partials[0] + partials[1]
    rel = (y_tp2 - y_ref).norm().item() / max(y_ref.norm().item(), 1e-12)
    cos = F.cosine_similarity(y_tp2.flatten(), y_ref.flatten(), dim=0).item()
    assert cos > 0.9995 and rel < 0.02, f"real Layer0 TP=2: cos={cos}, rel={rel}"


@pytest.mark.skipif(
    not _RUN_CUDA
    or not (
        os.environ.get(_EXL3_HALF_BIT_SNAPSHOT_ENV)
        or os.environ.get(_EXL3_SNAPSHOT_ENV)
    ),
    reason=(
        f"requires FLARE_RUN_CUDA_TESTS=1 and "
        f"{_EXL3_HALF_BIT_SNAPSHOT_ENV} or {_EXL3_SNAPSHOT_ENV}"
    ),
)
def test_exl3_real_checkpoint_layer18_half_bit_tp2_parity_cuda() -> None:
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall
    from safetensors import safe_open

    explicit_half_bit = os.environ.get(_EXL3_HALF_BIT_SNAPSHOT_ENV)
    snap = Path(explicit_half_bit or os.environ[_EXL3_SNAPSHOT_ENV])
    idx = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    probe_key = "layers.18.ffn.experts.0.w1.trellis"
    with safe_open(snap / idx[probe_key], framework="pt", device="cpu") as f:
        tile_i16 = int(f.get_slice(probe_key).get_shape()[2])
    if tile_i16 % 16 == 0:
        msg = (
            f"snapshot {snap} Layer 18 has integer tile width {tile_i16}; "
            "half-bit checkpoint required"
        )
        if explicit_half_bit:
            pytest.fail(msg)
        pytest.skip(msg)
    expected_bits = _exl3_bits_from_tile_i16(
        tile_i16, allowed=EXL3_EXPERT_BITS, name=probe_key
    )
    assert type(expected_bits) is float and tile_i16 in (24, 40, 56), (
        f"expected half-bit tile width in (24, 40, 56) on Layer 18, got {tile_i16}"
    )

    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snap)
    cfg = ModelConfig.load(snap)
    assert cfg.is_exl3
    text = cfg.text
    E, H, inter, top_k = (
        int(text["n_routed_experts"]),
        int(text["hidden_size"]),
        int(text["moe_intermediate_size"]),
        int(text["num_experts_per_tok"]),
    )
    limit = float(text["swiglu_limit"])
    gen = torch.Generator().manual_seed(18)
    M = 4
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 2.5).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(E, generator=gen)[:top_k].to(torch.int32) for _ in range(M)]
    ).to(device)
    topk_weights = torch.softmax(
        torch.randn((M, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    y_ref = torch.zeros((M, H), device=device, dtype=torch.float32)
    for e in sorted(set(topk_ids.flatten().tolist())):
        mats = {}
        for proj in ("w1", "w3", "w2"):
            key = f"layers.18.ffn.experts.{e}.{proj}"
            mats[proj] = dequantize_mul1_linear(
                _read_indexed_tensor(snap, idx, f"{key}.trellis", device),
                _read_indexed_tensor(snap, idx, f"{key}.suh", device),
                _read_indexed_tensor(snap, idx, f"{key}.svh", device),
                out_dtype=torch.float32,
            )
        for m in range(M):
            for k_idx in range(top_k):
                if int(topk_ids[m, k_idx].item()) != e:
                    continue
                xm = x[m : m + 1].float()
                gate = (xm @ mats["w1"].T).clamp(max=limit)
                up = (xm @ mats["w3"].T).clamp(min=-limit, max=limit)
                y_ref[m : m + 1] += float(topk_weights[m, k_idx].item()) * (
                    (F.silu(gate) * up) @ mats["w2"].T
                )

    prefixes = [f"layers.18.ffn.experts.{i}" for i in range(E)]
    partials = []
    for rank, interval in ((0, (0, inter // 2)), (1, (inter // 2, inter))):
        with DeepSeekWeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(rank, 2),
            prefixes=("layers.18.ffn.experts.",),
        ) as loader:
            experts = loader.load_experts(prefixes, interval, layer=18)
        trellis = experts.representation.value.trellis
        assert trellis.bits == expected_bits and type(trellis.bits) is float
        out = torch.full((M, H), float("nan"), device=device, dtype=torch.bfloat16)
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=M,
                top_k=top_k,
                route_num_experts=0,
                output_layout="token",
                input_format="bf16",
            ),
        )
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        }
        req = plan.request(
            name=f"real_l18_r{rank}",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(
                    state.bind(
                        a=x,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        output=out,
                        scratch={
                            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
                            for s in state.scratch.scratch_specs()
                        },
                        input_scales_static=True,
                    )
                )
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((req,))
            binding = fused_moe.bind(
                plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=scratch,
                input_scales_static=True,
            )
            out.fill_(float("nan"))
            fused_moe.run(binding=binding)
            torch.cuda.synchronize(device)
            eager = out.clone()
            out.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_moe.run(binding=binding)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(eager, out), f"real Layer18 r{rank}: CUDAGraph replay not bit-exact"
            partials.append(eager.float())
        del experts
        torch.cuda.empty_cache()

    y_tp2 = partials[0] + partials[1]
    max_abs = (y_tp2 - y_ref).abs().max().item()
    rel = (y_tp2 - y_ref).norm().item() / max(y_ref.norm().item(), 1e-12)
    cos = F.cosine_similarity(y_tp2.flatten(), y_ref.flatten(), dim=0).item()
    assert cos > 0.9995 and rel < 0.02, (
        f"real Layer18 ({expected_bits} bpw) TP=2: cos={cos}, rel={rel}, max_abs={max_abs}"
    )


@pytest.mark.skipif(
    not _RUN_CUDA
    or not (
        os.environ.get(_EXL3_HALF_BIT_SNAPSHOT_ENV)
        or os.environ.get(_EXL3_SNAPSHOT_ENV)
    ),
    reason=(
        f"requires FLARE_RUN_CUDA_TESTS=1 and "
        f"{_EXL3_HALF_BIT_SNAPSHOT_ENV} or {_EXL3_SNAPSHOT_ENV}"
    ),
)
def test_exl3_real_checkpoint_engram_wkv_fp16_mxfp8_cuda() -> None:
    """Real EXL3 checkpoint layers.1.engram.wkv loads via load_linear_columns into MXFP8 across EXL3, float, or native FP8 encodings."""
    from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
    from safetensors import safe_open

    snap = Path(
        os.environ.get(_EXL3_HALF_BIT_SNAPSHOT_ENV)
        or os.environ[_EXL3_SNAPSHOT_ENV]
    )
    idx = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "layers.1.engram.wkv"
    weight_key = f"{prefix}.weight"
    scale_key = f"{prefix}.scale"
    trellis_key = f"{prefix}.trellis"
    require_fp16_engram = os.environ.get(_EXL3_MIA1214_FP16_ENGRAM_ENV) == "1"

    if require_fp16_engram:
        assert weight_key in idx, f"snapshot {snap} must contain unquantized {weight_key}"
        assert scale_key not in idx and trellis_key not in idx
        with safe_open(snap / idx[weight_key], framework="pt", device="cpu") as fh:
            assert fh.get_slice(weight_key).get_dtype() == "F16"
    elif weight_key not in idx and trellis_key not in idx:
        pytest.skip(f"snapshot {snap} does not store {prefix}")

    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snap)
    engram_heads = tuple(EmbeddingHeadPartition.rank_heads(24, 0, 2))
    col_ranges = tuple((head * 256, (head + 1) * 256) for head in engram_heads)

    with DeepSeekWeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 2),
        prefixes=("layers.1.engram.",),
    ) as loader:
        proj = loader.load_linear_columns(prefix, col_ranges)

    got = _mxfp8_to_fp32(proj)
    assert got.shape == (25600, len(engram_heads) * 256)
    assert torch.isfinite(got).all()

    if trellis_key in idx:
        full_ref = dequantize_mul1_linear(
            _read_indexed_tensor(snap, idx, trellis_key, device),
            _read_indexed_tensor(snap, idx, f"{prefix}.suh", device),
            _read_indexed_tensor(snap, idx, f"{prefix}.svh", device),
            out_dtype=torch.float32,
        )
        ref = torch.cat([full_ref[:, c0:c1] for c0, c1 in col_ranges], dim=1)
        del full_ref
    elif scale_key in idx:
        w_fp8 = _read_indexed_tensor(snap, idx, weight_key, device)
        sc_u8 = _read_indexed_tensor(snap, idx, scale_key, device).view(torch.uint8)
        sc_f32 = torch.pow(2.0, (sc_u8.to(torch.int32) - 127).to(torch.float32))
        if sc_f32.shape == (w_fp8.shape[0] // 32, w_fp8.shape[1] // 32):
            sc_f32 = sc_f32.repeat_interleave(32, dim=0)
        full_ref = (
            w_fp8.float().view(w_fp8.shape[0], w_fp8.shape[1] // 32, 32)
            * sc_f32.unsqueeze(-1)
        ).reshape(w_fp8.shape)
        ref = torch.cat([full_ref[:, c0:c1] for c0, c1 in col_ranges], dim=1)
        del w_fp8, sc_u8, sc_f32, full_ref
    else:
        with safe_open(snap / idx[weight_key], framework="pt", device="cpu") as fh:
            assert fh.get_slice(weight_key).get_dtype() in ("F16", "BF16", "F32")
        src_float = _read_indexed_tensor(snap, idx, weight_key, device)
        ref = torch.cat([src_float[:, c0:c1] for c0, c1 in col_ranges], dim=1).float()
        del src_float

    rel_l2 = (got - ref).norm().item() / max(ref.norm().item(), 1e-12)
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999 and rel_l2 < 0.05, (
        f"real Layer1 engram.wkv -> MXFP8: cos={cos}, rel_l2={rel_l2}"
    )
    del proj, got, ref
    torch.cuda.empty_cache()


def test_exl3_registry_resolve_preserves_backbone_and_dspark_budgets(
    tmp_path: Path,
) -> None:
    """Finding 2 & 3: registry.resolve must not clamp non-MoE backbone bytes to zero,
    DSpark replicated suh/svh scales must be charged per rank, and explicit method='dspark'
    must match default DSpark weights, graph_bytes, and KV pages exactly.
    """
    from ignition import registry
    from hyperflare_recipes.recipes.deepseek41.exl3 import estimate_exl3_checkpoint_bytes

    ckpt_dir = tmp_path / "exl3_registry_ckpt"
    ckpt_dir.mkdir()
    cfg = _base_exl3_config()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    # Write a realistic small stored_bytes (~413.7 GB vs native 510.3 GB) so registry._replacement
    # pre-scales replacement.device_bytes far below native offloaded_expert_bytes.
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 413_674_114_542},
                "weight_map": {"embed.weight": "model-00001-of-00001.safetensors"},
            }
        )
    )

    resolved = registry.resolve(str(ckpt_dir), recipes=(recipe.RECIPE,))
    ckpt = resolved.checkpoint
    direct = recipe.RECIPE.inspect_replacement(ckpt_dir, recipe.RECIPE.checkpoints[0])
    est = estimate_exl3_checkpoint_bytes(ckpt_dir, cfg)

    assert ckpt.device_bytes == direct.device_bytes == est.device_bytes
    assert ckpt.draft_bytes == direct.draft_bytes == est.draft_bytes
    assert est.backbone_non_moe_bytes > (9 << 30)
    assert ckpt.exl3_replicated_bytes == est.backbone_replicated_bytes
    assert ckpt.exl3_draft_replicated_bytes == est.draft_replicated_bytes
    assert est.draft_routed_replicated_bytes == 3 * (128 * 3 * 5120 * 2 + 128 * 4 + 8)
    assert ckpt.exl3_replicated_bytes > (129280 * 5120 * 2 + 40 * 384 * 3 * 5120 * 2)

    gpus_2 = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1), integrated=True)
        for i in range(2)
    )
    params_plain = replace(recipe.RECIPE.parameters, speculation=None, reserve_bytes=6 << 30)
    plan_plain = planning.plan(recipe.RECIPE, ckpt, gpus_2, parameters=params_plain)

    params_dspark_default = replace(recipe.RECIPE.parameters, reserve_bytes=6 << 30)
    plan_dspark_default = planning.plan(
        recipe.RECIPE, ckpt, gpus_2, parameters=params_dspark_default
    )

    params_dspark_explicit = replace(
        recipe.RECIPE.parameters,
        speculation=replace(recipe.RECIPE.parameters.speculation, method="dspark"),
        reserve_bytes=6 << 30,
    )
    plan_dspark_explicit = planning.plan(
        recipe.RECIPE, ckpt, gpus_2, parameters=params_dspark_explicit
    )

    # Explicit --speculative-method dspark must preserve checkpoint-specific EXL3 costs identically.
    assert plan_dspark_explicit.weights_bytes == plan_dspark_default.weights_bytes
    assert plan_dspark_explicit.costs == plan_dspark_default.costs
    assert plan_dspark_explicit.costs.graph_bytes == (4 << 30)
    assert plan_dspark_explicit.pages == plan_dspark_default.pages

    # DSpark delta over plain must include replicated draft tables plus 3 x 16 MiB tiled WO-A at TP=2.
    expected_draft_delta = (
        est.rank_weights_bytes(2, include_dspark=True)
        - est.rank_weights_bytes(2, include_dspark=False)
    )
    actual_draft_delta = plan_dspark_default.weights_bytes - plan_plain.weights_bytes
    assert actual_draft_delta == expected_draft_delta
    assert plan_plain.weights_bytes == est.rank_weights_bytes(2, include_dspark=False)
    assert plan_dspark_default.weights_bytes == est.rank_weights_bytes(2, include_dspark=True)


def test_exl3_rejects_sm103_and_offload_extents_dir_fail_closed(tmp_path: Path) -> None:
    """Finding 5: EXL3 must reject SM103 unconditionally (even with plan.sm103=None)
    and reject --offload-extents-dir even when offload is disabled.
    """
    meta = tmp_path / "exl3_meta"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps(_base_exl3_config()))
    ckpt = recipe.RECIPE.inspect_replacement(meta, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None

    params_plain = replace(recipe.RECIPE.parameters, speculation=None, reserve_bytes=6 << 30)

    # 2x SM103 with default plan.sm103=None must be rejected by both planning.plan and planning.fit.
    sm103_2 = tuple(
        planning.Gpu(i, "NVIDIA B300", f"GPU-SM103-{i}", 256 << 30, 240 << 30, (10, 3))
        for i in range(2)
    )
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, sm103_2, parameters=params_plain)
    with pytest.raises(UsageError, match="SM103"):
        planning.fit(recipe.RECIPE, ckpt, sm103_2, parameters=params_plain)

    # --offload-extents-dir alone (enabled=False) must be rejected in planning and PreparationConfig.
    gb10_2 = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1), integrated=True)
        for i in range(2)
    )
    params_extents = replace(
        params_plain,
        tiered_moe_offload=replace(
            params_plain.tiered_moe_offload, enabled=False, extents_dir="/tmp/exl3-extents"
        ),
    )
    with pytest.raises(UsageError, match="--offload-extents-dir"):
        planning.plan(recipe.RECIPE, ckpt, gb10_2, parameters=params_extents)
    with pytest.raises(UsageError, match="--offload-extents-dir"):
        planning.fit(recipe.RECIPE, ckpt, gb10_2, parameters=params_extents)
    with pytest.raises(ValueError, match="offload"):
        bootstrap.PreparationConfig(devices=(0, 1), is_exl3=True, parameters=params_extents)


def test_exl3_declared_views_and_mul1_annotations_for_backbone_and_dspark() -> None:
    """Finding 4: Real rebuild_manifest.declared_views walker must enumerate every
    TrellisWeightState scale/rotation tensor and _impl tensor for both backbone and DSpark,
    with Replicated() on suh/svh/alphas and Opaque() on sharded codes and intermediate_rotations.
    """
    from b12x.moe._shared.kernels.w4a16.prepare import TrellisWeightState
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights,
        ExpertWeights,
        LayerWeights,
        ModelWeights,
    )
    from ignition.preparation.rebuild_manifest import (
        Opaque,
        declare_weights,
        declared_views,
    )

    class _FakeImpl:
        __module__ = "b12x.moe.fused_moe._impl"
        __qualname__ = "B12XFP4ExpertWeights"

        def __init__(self, trellis: TrellisWeightState) -> None:
            self.a1_gscale = torch.ones((2,), dtype=torch.float32)
            self.w1_fp4 = torch.zeros((2, 16), dtype=torch.uint8)
            self.w1_blockscale = torch.zeros((2, 4), dtype=torch.uint8)
            self.w1_alphas = torch.ones((2,), dtype=torch.float32)
            self.a2_gscale = torch.ones((2,), dtype=torch.float32)
            self.w2_fp4 = torch.zeros((2, 16), dtype=torch.uint8)
            self.w2_blockscale = torch.zeros((2, 4), dtype=torch.uint8)
            self.w2_alphas = torch.ones((2,), dtype=torch.float32)
            self.nvfp4_csf = None
            self.representation = SimpleNamespace(
                value=SimpleNamespace(trellis_codebook="mul1", trellis=trellis)
            )

    class _FakePreparedExperts:
        __module__ = "b12x.moe.fused_moe.weights"
        __qualname__ = "PreparedExperts"

        def __init__(self, impl: _FakeImpl) -> None:
            self._impl = impl

    def _make_layer() -> tuple[LayerWeights, _FakeImpl, TrellisWeightState]:
        trellis = TrellisWeightState(
            codebook="mul1",
            bits=3,
            gate_suh=torch.ones((2, 128), dtype=torch.float16),
            up_suh=torch.ones((2, 128), dtype=torch.float16),
            intermediate_rotations=torch.ones((2, 384), dtype=torch.float16),
            down_svh=torch.ones((2, 128), dtype=torch.float16),
        )
        impl = _FakeImpl(trellis)
        experts = _FakePreparedExperts(impl)
        def _cpu_mxfp8(rows: int, cols: int):
            return SimpleNamespace(
                weight=SimpleNamespace(
                    values=torch.zeros((rows, cols), dtype=torch.uint8),
                    scale_rows=torch.zeros((rows, cols // 32), dtype=torch.uint8),
                    scale_mma=torch.zeros((32, 4, max(1, rows // 128), 4, max(1, cols // 128), 1), dtype=torch.uint8),
                )
            )

        def _cpu_wo():
            return SimpleNamespace(
                wo_a=_cpu_mxfp8(24, 64).weight,
                wo_b=_cpu_mxfp8(64, 96).weight,
                groups=4,
            )

        shared = MLPWeights(
            gate_up=_cpu_mxfp8(48, 64),
            down=_cpu_mxfp8(64, 96),
        )
        exp = ExpertWeights(
            router=torch.zeros((2, 64), dtype=torch.bfloat16),
            correction=torch.zeros((2,), dtype=torch.float32),
            experts=experts,
            shared=shared,
            expert_trellis=trellis,
        )
        attn = {
            "qkv_a": _cpu_mxfp8(24, 64),
            "q_b": _cpu_mxfp8(24, 64),
            "output": _cpu_wo(),
            "q_norm": torch.zeros((16,), dtype=torch.bfloat16),
            "kv_norm": torch.zeros((16,), dtype=torch.bfloat16),
            "sink": torch.zeros((4,), dtype=torch.float32),
        }
        residual = {"attn_norm.weight": torch.ones((16,), dtype=torch.bfloat16)}
        return LayerWeights(attn, exp, residual, None), impl, trellis

    bb_layer, bb_impl, bb_trellis = _make_layer()
    dr_layer, dr_impl, dr_trellis = _make_layer()

    cfg = SimpleNamespace(
        text={
            **_base_exl3_config()["text_config"],
            "vocab_size": 128,
            "hidden_size": 128,
            "moe_intermediate_size": 256,
            "n_routed_experts": 2,
        },
        quantization={"quant_method": "exl3", "codebook": "mul1"},
        is_exl3=True,
    )
    draft = DSparkWeights(
        layers=(dr_layer,),
        main_projection=SimpleNamespace(
            weight=SimpleNamespace(
                values=torch.zeros((64, 128), dtype=torch.uint8),
                scale_rows=torch.zeros((64, 4), dtype=torch.uint8),
                scale_mma=torch.zeros((32, 4, 1, 4, 1, 1), dtype=torch.uint8),
            )
        ),
        context_kv=torch.zeros((16, 128), dtype=torch.bfloat16),
        main_norm=torch.ones((128,), dtype=torch.bfloat16),
        norm=torch.ones((128,), dtype=torch.bfloat16),
        markov_embedding=torch.zeros((128, 16), dtype=torch.bfloat16),
        markov_head=torch.zeros((128, 16), dtype=torch.bfloat16),
        confidence_head=torch.zeros((128,), dtype=torch.bfloat16),
    )
    weights = ModelWeights(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        embedding=torch.zeros((128, 128), dtype=torch.bfloat16),
        norm=torch.ones((128,), dtype=torch.bfloat16),
        head=torch.zeros((64, 128), dtype=torch.bfloat16),
        layers=(bb_layer,),
        draft=draft,
        allocated_bytes=0,
    )

    annotate_deepseek41_weights(weights, lcm_shards=6)

    views = list(
        declared_views(
            declare_weights(weights, components=("embedding", "norm", "head", "vision", "draft"))
        )
    )
    declared_ids = {id(tensor): name for name, _owner, tensor, _group, _storage in views}

    for label, impl, trellis in (("backbone", bb_impl, bb_trellis), ("dspark", dr_impl, dr_trellis)):
        for attr in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
            t = getattr(impl, attr)
            assert id(t) in declared_ids, f"{label} _impl.{attr} missing from declared_views"
            assert lookup_partition(t) == Opaque(), f"{label} _impl.{attr} should be Opaque"
        for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
            t = getattr(impl, attr)
            assert id(t) in declared_ids, f"{label} _impl.{attr} missing from declared_views"
            assert lookup_partition(t) == Replicated(), f"{label} _impl.{attr} should be Replicated"
        for attr in ("gate_suh", "up_suh", "down_svh"):
            t = getattr(trellis, attr)
            assert id(t) in declared_ids, f"{label} trellis.{attr} missing from declared_views"
            assert lookup_partition(t) == Replicated(), f"{label} trellis.{attr} should be Replicated"
        inter_rot = trellis.intermediate_rotations
        assert id(inter_rot) in declared_ids, f"{label} trellis.intermediate_rotations missing from declared_views"
        assert lookup_partition(inter_rot) == Opaque(), f"{label} trellis.intermediate_rotations should be Opaque"


def test_exl3_rejects_truncated_head_and_wo_b_before_tp_padding() -> None:
    """Finding 6: Truncated global dimensions must fail closed before TP padding."""
    from hyperflare_recipes.recipes.deepseek41.exl3 import (
        dequantize_mul1_source_slice,
        load_exl3_attention_output,
        quantize_mul1_source_to_mxfp8_blocks,
    )

    cfg = SimpleNamespace(text=_base_exl3_config()["text_config"], is_exl3=True)

    class _StubLoader:
        def __init__(self, sources: dict[str, torch.Tensor]) -> None:
            self._sources = sources
            self.config = cfg
            self.device = torch.device("cpu")
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src: torch.Tensor, **_kwargs) -> None:
            dst.copy_(src)

    # 1. Truncated head: 129,152 rows instead of vocab_size=129,280 with TP=2 pad=True.
    trunc_head_sources = {
        "head.trellis": torch.empty((5120 // 16, 129152 // 16, 96), dtype=torch.int16),
        "head.suh": torch.empty((5120,), dtype=torch.float16),
        "head.svh": torch.empty((129152,), dtype=torch.float16),
        "head.mul1": torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32),
    }
    with pytest.raises(ValueError, match=r"expected global EXL3 source shape \(129280, 5120\)"):
        dequantize_mul1_source_slice(
            _StubLoader(trunc_head_sources),
            "head",
            rows=(64640, 129280),
            pad=True,
        )

    # 2. Truncated wo_b: 7 groups (7 * 1024 = 7168 columns) instead of 8 * 1024 = 8192 with pad=True.
    trunc_wob_sources = {
        "layers.0.attn.wo_b.trellis": torch.empty((7168 // 16, 5120 // 16, 80), dtype=torch.int16),
        "layers.0.attn.wo_b.suh": torch.empty((7168,), dtype=torch.float16),
        "layers.0.attn.wo_b.svh": torch.empty((5120,), dtype=torch.float16),
        "layers.0.attn.wo_b.mul1": torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32),
    }
    with pytest.raises(ValueError, match=r"expected global EXL3 source shape \(5120, 8192\)"):
        quantize_mul1_source_to_mxfp8_blocks(
            _StubLoader(trunc_wob_sources),
            "layers.0.attn.wo_b",
            columns=(0, 8192),
            pad=True,
        )

    # 3. Truncated wo_a.slice.0 inside load_exl3_attention_output.
    trunc_woa_sources = {
        "layers.0.attn.wo_a.slice.0.trellis": torch.empty((3968 // 16, 1024 // 16, 80), dtype=torch.int16),
        "layers.0.attn.wo_a.slice.0.suh": torch.empty((3968,), dtype=torch.float16),
        "layers.0.attn.wo_a.slice.0.svh": torch.empty((1024,), dtype=torch.float16),
        "layers.0.attn.wo_a.slice.0.mul1": torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32),
    }
    with pytest.raises(ValueError, match=r"expected global EXL3 source shape \(1024, 4096\)"):
        load_exl3_attention_output(
            _StubLoader(trunc_woa_sources),
            "layers.0.attn",
            (0, 1024),
            pad=True,
        )


def test_exl3_suppresses_trellismx_sidecar_rediscovery(tmp_path: Path) -> None:
    """Finding 7: Existing trellismx_tp2/ sidecars must never hijack EXL3 checkpoints."""
    cfg = _base_exl3_config()
    gen = torch.Generator().manual_seed(77)
    tensors = _make_exl3_tensors(
        "layers.0.ffn.experts.0.w1",
        in_features=int(cfg["text_config"]["hidden_size"]),
        out_features=int(cfg["text_config"]["moe_intermediate_size"]),
        bits=3,
        gen=gen,
    )
    ckpt_dir = _write_indexed_checkpoint(tmp_path / "exl3_with_tmx", cfg, tensors)

    # Plant a valid-looking trellismx_tp2 sidecar directory inside the EXL3 checkpoint directory.
    tmx_dir = ckpt_dir / "trellismx_tp2"
    tmx_dir.mkdir()
    (tmx_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "trellismx-v1",
                "world_size": 2,
                "num_layers": 1,
                "layers": [{"layer": 0, "ranks": [{"rank": 0, "file": "layer_0_r0.safetensors", "bytes": 1024}]}],
            }
        )
    )

    inspected = recipe.RECIPE.inspect_replacement(ckpt_dir, recipe.RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.exl3_codebook == "mul1"
    assert inspected.trellismx_sidecar_bytes is None

    manifest = inspect_indexed_checkpoint(ckpt_dir)
    loader = DeepSeekWeightLoader(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 2),
    )
    assert loader.trellismx_source is None
    assert "layers.0.ffn.experts.0.w1.trellis" in loader._selected_names()

    with pytest.raises(ValueError, match="TrellisMX sidecars"):
        bootstrap.PreparationConfig(
            devices=(0, 1), is_exl3=True, trellismx_sidecar_sha256="deadbeef"
        )


def test_exl3_loader_cache_is_scoped_and_cleared_on_exit(tmp_path: Path) -> None:
    """Finding 1 (CPU): exl3 module keeps no global GPU tensor caches and loader clears
    its helper cache on close / __exit__ even after an exception.
    """
    from hyperflare_recipes.recipes.deepseek41 import exl3 as exl3_mod

    for stale_global in ("_MUL1_LUT_CACHE", "_HAD128_CACHE", "_TILE_INDEX_CACHE"):
        assert not hasattr(exl3_mod, stale_global)

    cfg = _base_exl3_config()
    gen = torch.Generator().manual_seed(91)
    tensors = _make_exl3_tensors(
        "layers.0.attn.wq_a", in_features=256, out_features=128, bits=6, gen=gen
    )
    ckpt_dir = _write_indexed_checkpoint(tmp_path / "exl3_cache", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)
    loader = DeepSeekWeightLoader(manifest, torch.device("cpu"), shard=TensorParallelShard(0, 1))
    exl3_mod.mul1_codebook_lut(torch.device("cpu"), cache=loader._exl3_cache)
    exl3_mod.hadamard_128_matrix(torch.device("cpu"), cache=loader._exl3_cache)
    exl3_mod._tile_index_tables(torch.device("cpu"), 6, cache=loader._exl3_cache)
    assert loader._exl3_cache._lut and loader._exl3_cache._had128 and loader._exl3_cache._tile_indices
    loader.close()
    assert not loader._exl3_cache._lut
    assert not loader._exl3_cache._had128
    assert not loader._exl3_cache._tile_indices


@pytest.mark.skipif(not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 on CUDA GPU")
def test_exl3_strict_core_storage_transient_pool_zero_pinned_cuda(tmp_path: Path) -> None:
    """Finding 1 (GPU): Real CoreStorage.transient() must exit with 0 pinned bytes after
    loading EXL3 dense MXFP8, EXL3 wo_a/wo_b, EXL3 BF16 head, and EXL3 MUL1 routed experts.
    """
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import ExpertWeights, LayerWeights, ModelWeights

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(404)
    H, inter, E = 256, 256, 2
    cfg = _base_exl3_config()
    group_width = 256

    tensors: dict[str, torch.Tensor] = {}
    tensors.update(_make_exl3_tensors("layers.0.attn.wq_a", in_features=H, out_features=128, bits=6, gen=gen))
    for g in range(2):
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.attn.wo_a.slice.{g}",
                in_features=group_width,
                out_features=128,
                bits=5,
                gen=gen,
            )
        )
    tensors.update(_make_exl3_tensors("layers.0.attn.wo_b", in_features=256, out_features=H, bits=5, gen=gen))
    tensors.update(_make_exl3_tensors("head", in_features=H, out_features=256, bits=6, gen=gen))
    for e in range(E):
        for proj, k_in, n_out in (("w1", H, inter), ("w3", H, inter), ("w2", inter, H)):
            tensors.update(
                _make_exl3_tensors(
                    f"layers.0.ffn.experts.{e}.{proj}",
                    in_features=k_in,
                    out_features=n_out,
                    bits=3,
                    gen=gen,
                )
            )

    ckpt_dir = _write_indexed_checkpoint(tmp_path / "exl3_transient", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)
    shard = TensorParallelShard(0, 1)

    storage = CoreStorage(device=0)
    wq_a = wo = head = experts = trellis = layer = mw = None
    try:
        with storage:
            with storage.transient():
                with DeepSeekWeightLoader(
                    manifest,
                    device,
                    shard=shard,
                    prefixes=("layers.0.", "head."),
                ) as loader:
                    loader.config.text.update(
                        hidden_size=H,
                        moe_intermediate_size=inter,
                        vocab_size=256,
                        q_lora_rank=128,
                        head_dim=128,
                        num_attention_heads=4,
                        o_groups=2,
                        o_lora_rank=128,
                    )
                    wq_a = loader.load_linear("layers.0.attn.wq_a")
                    wo = loader.load_attention_output("layers.0.attn", (0, 256), pad=True)
                    head = loader.load_padded_tensor("head.weight", rows=(0, 320))
                    experts = loader.load_experts(
                        [f"layers.0.ffn.experts.{e}" for e in range(E)],
                        (0, inter),
                        layer=0,
                        draft=False,
                    )
                    assert loader._exl3_cache._lut
                # Loader __exit__ must have cleared every transient helper tensor before leaving transient().
                assert not loader._exl3_cache._lut
                assert not loader._exl3_cache._had128
                assert not loader._exl3_cache._tile_indices
            # Reaching here confirms CoreStorage._assert_no_pinned_transient_allocations saw 0 pinned bytes.
            assert wq_a is not None and wo is not None and head.shape == (320, H)
            trellis = experts.representation.value.trellis
            assert trellis is not None and trellis.codebook == "mul1"

            # Confirm declared_views enumerates all real GPU Trellis scale tables as well.
            layer = LayerWeights(
                attention={"wq_a": wq_a, "wo": wo},
                experts=ExpertWeights(
                    router=torch.zeros((E, H), dtype=torch.bfloat16, device=device),
                    correction=torch.zeros((E,), dtype=torch.float32, device=device),
                    experts=experts,
                    shared=MLPWeights(
                        gate_up=torch.zeros((16, 16), dtype=torch.bfloat16, device=device),
                        down=torch.zeros((16, 16), dtype=torch.bfloat16, device=device),
                    ),
                    expert_trellis=trellis,
                ),
                residual={},
                engram=None,
            )
            mw = ModelWeights(
                config=ModelConfig.load(ckpt_dir),
                shard=shard,
                embedding=torch.zeros((16, 16), dtype=torch.bfloat16, device=device),
                norm=torch.ones((16,), dtype=torch.bfloat16, device=device),
                head=head,
                layers=(layer,),
                draft=None,
                allocated_bytes=0,
            )
            views = {id(t) for _, _, t, _, _ in declared_views(declare_weights(mw, components=("embedding", "norm", "head")))}
            for attr in ("gate_suh", "up_suh", "intermediate_rotations", "down_svh"):
                assert id(getattr(trellis, attr)) in views
    finally:
        del wq_a, wo, head, experts, trellis, layer, mw
        storage.close()
        torch.cuda.empty_cache()


def test_exl3_planned_weights_match_exact_resident_loader_allocations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify planned weights_bytes matches every resident tensor allocated by DeepSeekWeightLoader.

    Covers TP=1, TP=2, and TP=3 across plain and DSpark configurations with full DeepSeek V4.1
    dimensions, Engram projections, vision/aligner/image tensors, MXFP8 34/32 scale storage,
    replicated non-MoE tensors, and TP=2 retained tiled WO-A storage (640 MiB backbone, 688 MiB
    with DSpark), using meta-device tensors so the full 40-layer model audit runs on CPU.
    """
    from dataclasses import fields as dc_fields, is_dataclass

    from b12x.moe._shared.kernels.w4a16.prepare import TrellisWeightState
    from hyperflare_recipes.recipes.deepseek41.exl3 import estimate_exl3_checkpoint_bytes
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS

    cfg = _base_exl3_config()
    cfg["text_config"]["engram_layer_ids"] = [1, 15]
    cfg["vision_config"] = {
        "num_hidden_layers": 32,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 2816,
        "patch_size": 14,
        "rope_theta": 10000,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    }
    cfg["image_token_id"] = 129264
    cfg["quantization_config"]["avg_bits"] = 3.0
    cfg["quantization_config"]["mtp_bits"] = 4.0

    meta_dir = tmp_path / "full_exl3_meta"
    meta_dir.mkdir()
    (meta_dir / "config.json").write_text(json.dumps(cfg))

    ckpt = recipe.RECIPE.inspect_replacement(meta_dir, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None
    est = estimate_exl3_checkpoint_bytes(meta_dir, cfg)
    assert ckpt.exl3_estimate == est

    text = cfg["text_config"]
    hidden = int(text["hidden_size"])
    inter = int(text["moe_intermediate_size"])
    vocab = int(text["vocab_size"])
    num_layers = int(text["num_hidden_layers"])
    num_experts = int(text["n_routed_experts"])
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    q_lora = int(text["q_lora_rank"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    group_width = num_heads * head_dim // o_groups
    hc_mult = int(text["hc_mult"])
    hc_rows = hc_mult * 6
    draft_layers = int(text["num_nextn_predict_layers"])
    draft_experts = int(text["dspark_n_routed_experts"])
    markov_rank = int(text["dspark_markov_rank"])

    def _meta_mxfp8_rows(rows: int, cols: int, *, num_groups: int = 1):
        # Match b12x MXFP8Rows + wo_mxfp8 tiled WO-A trigger exactly.
        if num_groups == 1:
            values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="meta")
            scale_rows = torch.empty((1, rows, cols // 32), dtype=torch.float8_e8m0fnu, device="meta")
        else:
            values = torch.empty((rows, cols, num_groups), dtype=torch.float8_e4m3fn, device="meta")
            scale_rows = torch.empty((num_groups, rows, cols // 32), dtype=torch.float8_e8m0fnu, device="meta")
        scale_mma = torch.empty(
            (32, 4, rows // 128, 4, cols // 128, num_groups),
            dtype=torch.float8_e8m0fnu,
            device="meta",
        )
        values_tiled = (
            torch.empty((num_groups, rows // 64, cols // 128, 64, 128), dtype=torch.float8_e4m3fn, device="meta")
            if (num_groups, rows, cols) == (4, 1024, 4096)
            else None
        )
        return SimpleNamespace(
            values=values,
            scale_rows=scale_rows,
            scale_mma=scale_mma,
            values_tiled=values_tiled,
        )

    def _meta_linear_weight(rows: int, cols: int):
        return SimpleNamespace(
            weight=_meta_mxfp8_rows(rows, cols, num_groups=1),
            in_features=cols,
            padded_in_features=cols,
            out_features=rows,
        )

    def _meta_source_shapes() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        sources: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "embed.weight": ((vocab, hidden), torch.bfloat16),
            "norm.weight": ((hidden,), torch.bfloat16),
            "head.weight": ((vocab, hidden), torch.bfloat16),
            "vision.patch_embed.proj.weight": ((1024, 588), torch.bfloat16),
            "vision.patch_embed.proj.bias": ((1024,), torch.bfloat16),
            "vision.norm.weight": ((1024,), torch.bfloat16),
            "aligner.w1.weight": ((hidden, 9 * 1024), torch.bfloat16),
            "aligner.w1.bias": ((hidden,), torch.bfloat16),
            "aligner.w2.weight": ((hidden, hidden), torch.bfloat16),
            "aligner.w2.bias": ((hidden,), torch.bfloat16),
            "image_start": ((hidden,), torch.bfloat16),
            "image_end": ((hidden,), torch.bfloat16),
            "image_newline": ((hidden,), torch.bfloat16),
        }
        for i in range(32):
            p = f"vision.blocks.{i}"
            sources[f"{p}.norm1.weight"] = ((1024,), torch.bfloat16)
            sources[f"{p}.attn.wqkv.weight"] = ((3072, 1024), torch.bfloat16)
            sources[f"{p}.attn.wqkv.bias"] = ((3072,), torch.bfloat16)
            sources[f"{p}.attn.wo.weight"] = ((1024, 1024), torch.bfloat16)
            sources[f"{p}.attn.wo.bias"] = ((1024,), torch.bfloat16)
            sources[f"{p}.norm2.weight"] = ((1024,), torch.bfloat16)
            sources[f"{p}.mlp.w1.weight"] = ((2 * 2816, 1024), torch.bfloat16)
            sources[f"{p}.mlp.w2.weight"] = ((1024, 2816), torch.bfloat16)

        def _add_layer(prefix: str, n_exp: int, *, is_draft: bool, layer_id: int) -> None:
            attn = f"{prefix}.attn"
            sources[f"{attn}.q_norm.weight"] = ((q_lora,), torch.bfloat16)
            sources[f"{attn}.kv_norm.weight"] = ((head_dim,), torch.bfloat16)
            sources[f"{attn}.attn_sink"] = ((num_heads,), torch.float32)
            if not is_draft and layer_id in text["kv_source_layer_ids"]:
                sources[f"{attn}.compressor.wkv.weight"] = ((head_dim, hidden), torch.bfloat16)
                sources[f"{attn}.compressor.norm.weight"] = ((head_dim,), torch.float32)
                if text["compress_ratios"][layer_id] == 2:
                    sources[f"{attn}.compressor.wgate.weight"] = ((head_dim, hidden), torch.bfloat16)
                sources[f"{attn}.indexer.wk.weight"] = ((128, head_dim), torch.bfloat16)
                sources[f"{attn}.indexer.k_norm.weight"] = ((128,), torch.bfloat16)
            if not is_draft and layer_id in text["index_source_layer_ids"]:
                sources[f"{attn}.indexer.weights_proj.weight"] = ((32, hidden), torch.bfloat16)
            ffn = f"{prefix}.ffn"
            sources[f"{ffn}.gate.weight"] = ((n_exp, hidden), torch.bfloat16)
            sources[f"{ffn}.gate.bias"] = ((n_exp,), torch.float32)
            sources[f"{ffn}.gate.bias_vl"] = ((n_exp,), torch.float32)
            for sub in ("hc_attn", "hc_ffn"):
                sources[f"{prefix}.{sub}_fn"] = ((hc_rows, hc_mult * hidden), torch.float32)
                sources[f"{prefix}.{sub}_base"] = ((hc_rows,), torch.float32)
                sources[f"{prefix}.{sub}_scale"] = ((3,), torch.float32)
            sources[f"{prefix}.attn_norm.weight"] = ((hidden,), torch.bfloat16)
            sources[f"{prefix}.ffn_norm.weight"] = ((hidden,), torch.bfloat16)
            if not is_draft and layer_id in text["engram_layer_ids"]:
                sources[f"{prefix}.engram.q_weight"] = ((hc_mult, hidden), torch.float32)
                sources[f"{prefix}.engram.k_weight"] = ((hc_mult, hidden), torch.float32)

        for i in range(num_layers):
            _add_layer(f"layers.{i}", num_experts, is_draft=False, layer_id=i)
        for i in range(draft_layers):
            _add_layer(f"mtp.{i}", draft_experts, is_draft=True, layer_id=i)
        last = f"mtp.{draft_layers - 1}"
        sources["mtp.0.main_norm.weight"] = ((hidden,), torch.bfloat16)
        sources[f"{last}.norm.weight"] = ((hidden,), torch.bfloat16)
        sources[f"{last}.markov_head.embed.weight"] = ((vocab, markov_rank), torch.bfloat16)
        sources[f"{last}.markov_head.head.weight"] = ((vocab, markov_rank), torch.bfloat16)
        sources[f"{last}.confidence_head.proj.weight"] = ((1, hidden + markov_rank), torch.bfloat16)
        return sources

    source_shapes = _meta_source_shapes()

    def _linear_dims(prefix: str) -> tuple[int, int]:
        if prefix.endswith(".attn.wq_a"):
            return q_lora, hidden
        if prefix.endswith(".attn.wkv"):
            return head_dim, hidden
        if prefix.endswith(".attn.wq_b"):
            return num_heads * head_dim, q_lora
        if prefix.endswith(".attn.indexer.wq_b"):
            return 32 * 128, q_lora
        if prefix.endswith((".shared_experts.w1", ".shared_experts.w3")):
            return inter, hidden
        if prefix.endswith(".shared_experts.w2"):
            return hidden, inter
        if prefix.endswith(".engram.wkv"):
            return (hc_mult + 1) * hidden, 3 * 8 * 256
        if prefix == "mtp.0.main_proj":
            return hidden, 3 * hidden
        raise AssertionError(f"unexpected linear prefix: {prefix}")

    def _fake_init_direct(
        self, manifest, device, *, progress=None, prefixes=None, progress_label="Load weights"
    ):
        del manifest, progress, prefixes, progress_label
        self.device = device
        self._sources = {
            k: SimpleNamespace(shape=sh, dtype=dt) for k, (sh, dt) in source_shapes.items()
        }
        self._session = SimpleNamespace(flush=lambda: None)

    def _fake_enter(self):
        return self

    def _fake_exit(self, *exc):
        self.close()
        return False

    def _fake_load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        del extent, temporary
        sh, dt = source_shapes[name]
        return torch.empty(sh, dtype=dt if dtype is None else dtype, device="meta")

    def _fake_load_tensors(self, names, *, extents=None, temporary=False):
        del extents, temporary
        return tuple(_fake_load_tensor(self, n) for n in names)

    def _fake_load_padded(self, name, *, rows, temporary=False):
        del temporary
        sh, dt = source_shapes[name]
        return torch.empty((rows[1] - rows[0], *sh[1:]), dtype=dt, device="meta")

    def _fake_load_linear_group(
        self, prefixes, *, row_ranges=None, column_range=None, pad=False, temporary=False, k_alignment=128
    ):
        del pad, temporary, k_alignment
        ranges = (None,) * len(prefixes) if row_ranges is None else row_ranges
        total_rows = 0
        cols = 0
        for pfx, rr in zip(prefixes, ranges, strict=True):
            n_dim, k_dim = _linear_dims(pfx)
            total_rows += n_dim if rr is None else (rr[1] - rr[0])
            cols = k_dim if column_range is None else (column_range[1] - column_range[0])
        return _meta_linear_weight(total_rows, cols)

    def _fake_load_linear(self, prefix, *, rows=None, columns=None, temporary=False):
        return _fake_load_linear_group(
            self, (prefix,), row_ranges=None if rows is None else (rows,), column_range=columns, temporary=temporary
        )

    def _fake_load_linear_columns(self, prefix, column_ranges, *, rows=None):
        n_dim, _ = _linear_dims(prefix)
        out_rows = n_dim if rows is None else (rows[1] - rows[0])
        out_cols = sum(c1 - c0 for c0, c1 in column_ranges)
        return _meta_linear_weight(out_rows, out_cols)

    def _fake_load_attention_output(self, prefix, groups, *, pad=False, retain_scale_rows=False):
        del prefix, pad, retain_scale_rows
        local_groups = (groups[1] - groups[0]) // o_rank
        return SimpleNamespace(
            wo_a=_meta_mxfp8_rows(o_rank, group_width, num_groups=local_groups),
            wo_b=_meta_mxfp8_rows(hidden, local_groups * o_rank, num_groups=1),
            groups=local_groups,
        )

    def _fake_load_experts(self, prefixes, interval, *, scale_compression=..., layer=None, draft=False):
        del scale_compression, layer
        n_exp = len(prefixes)
        local_inter = interval[1] - interval[0]
        bits = 4 if draft else 3
        w13 = torch.empty((2 * n_exp * hidden * local_inter * bits // 8,), dtype=torch.uint8, device="meta")
        w2 = torch.empty((n_exp * hidden * local_inter * bits // 8,), dtype=torch.uint8, device="meta")
        dummy = torch.empty((4,), dtype=torch.uint8, device="meta")
        unit = torch.empty((), dtype=torch.float32, device="meta")
        alphas = torch.empty((n_exp,), dtype=torch.float32, device="meta")
        trellis = TrellisWeightState(
            codebook="mul1",
            bits=bits,
            gate_suh=torch.empty((n_exp, hidden), dtype=torch.float16, device="meta"),
            up_suh=torch.empty((n_exp, hidden), dtype=torch.float16, device="meta"),
            intermediate_rotations=torch.empty((n_exp, 3 * local_inter), dtype=torch.float16, device="meta"),
            down_svh=torch.empty((n_exp, hidden), dtype=torch.float16, device="meta"),
        )
        impl = SimpleNamespace(
            a1_gscale=unit,
            a2_gscale=unit,
            w1_fp4=w13,
            w2_fp4=w2,
            w1_blockscale=dummy,
            w2_blockscale=dummy,
            w1_alphas=alphas,
            w2_alphas=alphas,
            representation=SimpleNamespace(value=SimpleNamespace(trellis=trellis)),
        )
        return SimpleNamespace(_impl=impl, representation=impl.representation)

    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights

    monkeypatch.setattr(DirectWeightLoader, "__init__", _fake_init_direct)
    monkeypatch.setattr(DirectWeightLoader, "__enter__", _fake_enter)
    monkeypatch.setattr(DeepSeekWeightLoader, "__exit__", _fake_exit)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_tensor", _fake_load_tensor)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_tensors", _fake_load_tensors)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_padded_tensor", _fake_load_padded)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_linear_group", _fake_load_linear_group)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_linear", _fake_load_linear)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_linear_columns", _fake_load_linear_columns)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_attention_output", _fake_load_attention_output)
    monkeypatch.setattr(DeepSeekWeightLoader, "load_experts", _fake_load_experts)
    monkeypatch.setattr(ds_weights, "allocated_tensor_bytes", lambda _dev: 0)
    monkeypatch.setattr(ds_weights, "persistent_copy", lambda t: t)
    monkeypatch.setattr(ds_weights, "should_pack_unpadded_k64", lambda *_a, **_kw: False)

    def _sum_resident_bytes(root) -> int:
        seen_objs: set[int] = set()
        seen_tensors: set[int] = set()
        total = 0

        def _walk(obj) -> None:
            nonlocal total
            if obj is None or isinstance(obj, (int, float, str, bytes, bool)):
                return
            if isinstance(obj, torch.Tensor):
                if id(obj) not in seen_tensors:
                    seen_tensors.add(id(obj))
                    total += obj.numel() * obj.element_size()
                return
            oid = id(obj)
            if oid in seen_objs:
                return
            seen_objs.add(oid)
            if isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, (tuple, list)):
                for v in obj:
                    _walk(v)
            elif isinstance(obj, SimpleNamespace):
                for v in vars(obj).values():
                    _walk(v)
            elif is_dataclass(obj) and not isinstance(obj, type):
                type_key = f"{type(obj).__module__}.{type(obj).__qualname__}"
                names = CONTAINER_FIELDS.get(type_key) or tuple(f.name for f in dc_fields(obj))
                for name in names:
                    if hasattr(obj, name):
                        _walk(getattr(obj, name))

        _walk(root)
        return total

    fake_manifest = SimpleNamespace(metadata_path=meta_dir, snapshot=meta_dir)
    for world_size in (1, 2, 3):
        for include_dspark in (False, True):
            params = replace(
                recipe.RECIPE.parameters,
                speculation=recipe.RECIPE.parameters.speculation if include_dspark else None,
            )
            planned = recipe.RECIPE.weights_bytes(ckpt, world_size, params)
            loaded = ModelWeights.load(
                fake_manifest,
                torch.device("meta"),
                shard=TensorParallelShard(0, world_size),
                dspark=include_dspark,
                confidence=include_dspark,
                vocabulary_parallel_sampling=False,
                engram_full_projection=(world_size > 1),
            )
            actual = _sum_resident_bytes(loaded)
            assert planned >= actual, (
                f"TP={world_size} dspark={include_dspark}: planned {planned:,} undercharged actual {actual:,}"
            )
            assert planned == actual, (
                f"TP={world_size} dspark={include_dspark}: planned {planned:,} != actual {actual:,} "
                f"(delta={planned - actual:+,})"
            )

    # Confirm TP=2 explicitly charges the 640 MiB backbone / 688 MiB total tiled WO-A copy
    # and does not divide replicated embed.weight (1,262.5 MiB) across ranks.
    tp1_plain = recipe.RECIPE.weights_bytes(ckpt, 1, replace(recipe.RECIPE.parameters, speculation=None))
    tp2_plain = recipe.RECIPE.weights_bytes(ckpt, 2, replace(recipe.RECIPE.parameters, speculation=None))
    assert tp2_plain > tp1_plain // 2 + (129280 * 5120 * 2 // 2) + (640 << 20)


def test_exl3_bf16_head_and_markov_global_shape_validation(tmp_path: Path) -> None:
    """Global row and column validation must reject truncated BF16 heads before TP zero-fill."""
    cfg = _base_exl3_config()
    ckpt_dir = tmp_path / "bf16_head_validation"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))

    class _StubBf16Loader(DeepSeekWeightLoader):
        def __init__(self, sources: dict[str, SimpleNamespace]) -> None:
            self.config = ModelConfig.load(ckpt_dir)
            self.device = torch.device("cpu")
            self._sources = sources
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src: torch.Tensor, **_kwargs) -> None:
            dst.copy_(src)

    # Truncated 129,152-row BF16 head.weight must raise ValueError instead of silently zero-filling.
    truncated_loader = _StubBf16Loader(
        {"head.weight": torch.empty((129_152, 5120), dtype=torch.bfloat16, device="meta")}
    )
    with pytest.raises(ValueError, match=r"expected global shape \(129280, 5120\)"):
        truncated_loader.load_padded_tensor("head.weight", rows=(0, 64_640))

    # Wrong hidden width on BF16 head.weight must also raise ValueError.
    wrong_width_loader = _StubBf16Loader(
        {"head.weight": torch.empty((129_280, 4096), dtype=torch.bfloat16, device="meta")}
    )
    with pytest.raises(ValueError, match=r"expected global shape \(129280, 5120\)"):
        wrong_width_loader.load_padded_tensor("head.weight", rows=(0, 64_640))

    # Truncated BF16 markov head must raise ValueError before TP zero-fill.
    bad_markov_loader = _StubBf16Loader(
        {"mtp.2.markov_head.head.weight": torch.empty((129_152, 256), dtype=torch.bfloat16, device="meta")}
    )
    with pytest.raises(ValueError, match=r"expected global shape \(129280, 256\)"):
        bad_markov_loader.load_padded_tensor("mtp.2.markov_head.head.weight", rows=(0, 64_640))

    # Exact global (vocab_size, hidden_size) BF16 head passes validation and pads tail cleanly.
    valid_head = torch.ones((192, 128), dtype=torch.bfloat16)
    valid_loader = _StubBf16Loader({"head.weight": valid_head})
    valid_loader.config.text["vocab_size"] = 192
    valid_loader.config.text["hidden_size"] = 128
    padded = valid_loader.load_padded_tensor("head.weight", rows=(128, 256), temporary=True)
    assert padded.shape == (128, 128) and padded.dtype == torch.bfloat16
    assert (padded[:64] == 1).all() and (padded[64:] == 0).all()


def test_exl3_mixed_sm103_and_sm120_automatic_gpu_selection(tmp_path: Path) -> None:
    """Mixed SM120 + SM103 hosts auto-select eligible SM120 GPUs while SM103-only hosts fail closed."""
    ckpt_dir = tmp_path / "exl3_mixed_gpus"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(_base_exl3_config()))
    ckpt = recipe.RECIPE.inspect_replacement(ckpt_dir, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None
    params_plain = replace(
        recipe.RECIPE.parameters, max_concurrency=4, speculation=None, reserve_bytes=6 << 30
    )

    # Mixed (SM120, SM120, SM103) must auto-select (SM120, SM120) cleanly.
    mixed_tail = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-SM120-0", 128 << 30, 120 << 30, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-SM120-1", 128 << 30, 120 << 30, (12, 0)),
        planning.Gpu(2, "NVIDIA B300", "GPU-SM103-2", 256 << 30, 240 << 30, (10, 3)),
    )
    selected_tail = planning.plan(recipe.RECIPE, ckpt, mixed_tail, parameters=params_plain)
    assert tuple(gpu.index for gpu in selected_tail.gpus) == (0, 1)
    assert all(gpu.capability == (12, 0) for gpu in selected_tail.gpus)

    # Mixed (SM103, SM120, SM120) with SM103 at index 0 must skip index 0 and select (1, 2).
    mixed_head = (
        planning.Gpu(0, "NVIDIA B300", "GPU-SM103-0", 256 << 30, 240 << 30, (10, 3)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-SM120-1", 128 << 30, 120 << 30, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-SM120-2", 128 << 30, 120 << 30, (12, 0)),
    )
    selected_head = planning.plan(recipe.RECIPE, ckpt, mixed_head, parameters=params_plain)
    assert tuple(gpu.index for gpu in selected_head.gpus) == (1, 2)

    # Mixed (3x 96 GiB SM120 + 1x 240 GiB SM103) must auto-select the 3x SM120 group.
    mixed_96g = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-SM120-0", 96 << 30, 92 << 30, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-SM120-1", 96 << 30, 92 << 30, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-SM120-2", 96 << 30, 92 << 30, (12, 0)),
        planning.Gpu(3, "NVIDIA B300", "GPU-SM103-3", 256 << 30, 240 << 30, (10, 3)),
    )
    selected_96g = planning.plan(recipe.RECIPE, ckpt, mixed_96g, parameters=params_plain)
    assert tuple(gpu.index for gpu in selected_96g.gpus) == (0, 1, 2)

    # Homogeneous SM103 (TP=2 and TP=1) and explicit SM103 selections must still fail closed.
    sm103_2 = (
        planning.Gpu(0, "NVIDIA B300", "GPU-SM103-0", 256 << 30, 240 << 30, (10, 3)),
        planning.Gpu(1, "NVIDIA B300", "GPU-SM103-1", 256 << 30, 240 << 30, (10, 3)),
    )
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, sm103_2, parameters=params_plain)
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, sm103_2[:1], parameters=params_plain)
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, mixed_tail, selected=(0, 2), parameters=params_plain)
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, mixed_tail, selected=(2,), parameters=params_plain)
    with pytest.raises(UsageError, match="SM103"):
        planning.fit(recipe.RECIPE, ckpt, sm103_2, parameters=params_plain)


def test_exl3_rank_weights_bytes_markov_quant_confidence_and_vision() -> None:
    """Verify markov_head_quantization, confidence head, and vision toggle exact byte deltas."""
    from hyperflare_recipes.recipes.deepseek41.exl3 import Exl3CheckpointBytes

    vocab, hidden, markov_rank = 129280, 5120, 256
    est = Exl3CheckpointBytes(
        backbone_sharded_group_bytes=1024 * 64,
        backbone_sharded_head_bytes=vocab * hidden * 2,
        backbone_sharded_inter_bytes=1024 * 128,
        backbone_sharded_engram_bytes=1024 * 256,
        backbone_replicated_bytes=1024 * 32,
        backbone_routed_sharded_bytes=1024 * 64,
        backbone_routed_replicated_bytes=1024 * 16,
        draft_sharded_group_bytes=1024 * 16,
        draft_sharded_inter_bytes=1024 * 32,
        draft_main_proj_bytes=1024 * 64,
        draft_markov_head_bytes=vocab * markov_rank * 2,
        draft_replicated_bytes=1024 * 8,
        draft_routed_replicated_bytes=1024 * 4,
        vision_replicated_bytes=800_000_000,
        draft_confidence_head_bytes=(hidden + markov_rank) * 2,
        num_layers=40,
        draft_layers=3,
        vocab_size=vocab,
        hidden_size=hidden,
        o_groups=64,
        o_lora_rank=512,
        group_width=128,
    )
    bf16 = est.rank_weights_bytes(2, include_dspark=True)
    fp8 = est.rank_weights_bytes(2, include_dspark=True, markov_head_quantization="fp8")
    assert bf16 - fp8 == 32_578_560
    no_conf = est.rank_weights_bytes(2, include_dspark=True, include_confidence_head=False)
    assert bf16 - no_conf == 10_752
    no_vis = est.rank_weights_bytes(2, include_dspark=True, include_vision=False)
    assert bf16 - no_vis == 800_000_000
    # Aggregate draft_bytes and device_bytes must include the confidence head and vision weights.
    assert est.draft_bytes == (
        est.draft_sharded_bytes + est.draft_replicated_bytes + est.draft_confidence_head_bytes
    )
    assert est.device_bytes == (
        est.backbone_sharded_group_bytes
        + est.backbone_sharded_head_bytes
        + est.backbone_sharded_inter_bytes
        + est.backbone_sharded_engram_bytes
        + est.backbone_replicated_bytes
        + est.vision_replicated_bytes
        + est.draft_bytes
    )
    # NVFP4 Markov head includes the 4-byte FP32 global gain; TP6 draft head includes 128-row scale padding + 4-byte gain.
    nvfp4_markov = est.rank_weights_bytes(2, include_dspark=True, markov_head_quantization="nvfp4")
    assert (bf16 - nvfp4_markov) == vocab * markov_rank * 2 - (vocab * markov_rank * 9 // 16 + 4)
    tp6_base = est.rank_weights_bytes(6, include_dspark=True)
    tp6_nvfp4 = est.rank_weights_bytes(6, include_dspark=True, draft_head_quantization="nvfp4")
    local_vocab_tp6 = -(-vocab // (6 * 64)) * 64
    padded_scale_rows_tp6 = -(-local_vocab_tp6 // 128) * 128
    assert tp6_nvfp4 - tp6_base == (
        local_vocab_tp6 * (hidden // 2) + padded_scale_rows_tp6 * (hidden // 16) + 4
    )


def test_exl3_mixed_sm103_tp3_fit_and_row_shard_prefill_auto_selection(tmp_path: Path) -> None:
    """Mixed SM120/SM103 hosts must select TP3 when 3x SM120 at 104 GiB cannot fit TP2+graph+headroom,
    and --row-shard-prefill must not fail during single-GPU SM103 probes before selecting eligible SM120 GPUs.
    """
    meta = tmp_path / "exl3_mixed_tp3"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps(_base_exl3_config()))
    ckpt = recipe.RECIPE.inspect_replacement(meta, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None

    # 3x SM120 at 104 GiB free + 1x SM103 at 280 GiB free -> TP2 needs > 104 GiB with graphs/headroom,
    # so automatic selection must pick the 3 SM120 GPUs (TP3).
    mixed_3 = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-0", 110 << 30, 104 << 30, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-1", 110 << 30, 104 << 30, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-2", 110 << 30, 104 << 30, (12, 0)),
        planning.Gpu(3, "B300", "GPU-3", 288 << 30, 280 << 30, (10, 3)),
    )
    plan_tp3 = planning.plan(recipe.RECIPE, ckpt, mixed_3)
    assert len(plan_tp3.gpus) == 3
    assert all(gpu.capability == (12, 0) for gpu in plan_tp3.gpus)

    # --row-shard-prefill on 2x SM121 (120 GiB free) + 1x SM103 (280 GiB free) must select the 2 SM121 GPUs.
    mixed_rs = (
        planning.Gpu(0, "GB10", "GPU-0", 128 << 30, 120 << 30, (12, 1)),
        planning.Gpu(1, "GB10", "GPU-1", 128 << 30, 120 << 30, (12, 1)),
        planning.Gpu(2, "B300", "GPU-2", 288 << 30, 280 << 30, (10, 3)),
    )
    params_rs = replace(recipe.RECIPE.parameters, row_shard_prefill=True, max_concurrency=4)
    plan_rs = planning.plan(recipe.RECIPE, ckpt, mixed_rs, parameters=params_rs, reserve_bytes=4 << 30)
    assert len(plan_rs.gpus) == 2
    assert all(gpu.capability == (12, 1) for gpu in plan_rs.gpus)

    # --engram-quantization nvfp4 on mixed SM121 + SM103 must also disqualify SM103 probes and select SM121 GPUs.
    params_nvfp4 = replace(
        recipe.RECIPE.parameters,
        row_shard_prefill=True,
        max_concurrency=4,
        engram_quantization="nvfp4",
    )
    plan_nvfp4 = planning.plan(recipe.RECIPE, ckpt, mixed_rs, parameters=params_nvfp4, reserve_bytes=4 << 30)
    assert len(plan_nvfp4.gpus) == 2
    assert all(gpu.capability == (12, 1) for gpu in plan_nvfp4.gpus)


    # 3x SM120 at 107.375 GiB free (0 reserve; above weights+graphs+headroom at 107.19 GiB, below
    # live state + min KV pages at 107.50 GiB) and 110 GiB free (4 GiB reserve) + 1x SM103 at 280 GiB free:
    # TP2 cannot fit with live state, min KV pages, and configured reserve, so planning.fit must select TP3.
    tp2_borderline_free = (107 << 30) + (384 << 20)
    mixed_108 = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-0", 112 << 30, tp2_borderline_free, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-1", 112 << 30, tp2_borderline_free, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-2", 112 << 30, tp2_borderline_free, (12, 0)),
        planning.Gpu(3, "B300", "GPU-3", 288 << 30, 280 << 30, (10, 3)),
    )
    plan_108 = planning.plan(recipe.RECIPE, ckpt, mixed_108, reserve_bytes=0)
    assert len(plan_108.gpus) == 3
    assert all(gpu.capability == (12, 0) for gpu in plan_108.gpus)

    mixed_110 = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-0", 114 << 30, 110 << 30, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-1", 114 << 30, 110 << 30, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-2", 114 << 30, 110 << 30, (12, 0)),
        planning.Gpu(3, "B300", "GPU-3", 288 << 30, 280 << 30, (10, 3)),
    )
    plan_110 = planning.plan(recipe.RECIPE, ckpt, mixed_110, reserve_bytes=4 << 30)
    assert len(plan_110.gpus) == 3
    assert all(gpu.capability == (12, 0) for gpu in plan_110.gpus)


def test_exl3_expert_scale_compression_clears_implicit_csf_and_rejects_explicit_csf(
    tmp_path: Path,
) -> None:
    """EXL3 checkpoints must clear implicit default CSF scale compression and reject explicit --expert-scale-compression csf."""
    from types import SimpleNamespace

    from ignition.parameters import ParameterContext

    meta = tmp_path / "exl3_scale_comp"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps(_base_exl3_config()))
    ckpt = recipe.RECIPE.inspect_replacement(meta, recipe.RECIPE.checkpoints[0])
    assert ckpt is not None
    assert ckpt.scale_compressed_device_bytes == {}

    gpus_2 = tuple(
        planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1))
        for i in range(2)
    )
    default_ctx = ParameterContext(
        recipe=recipe.RECIPE,
        checkpoint=ckpt,
        root=recipe.RECIPE.parameters,
        defaults=recipe.RECIPE.parameters,
        gpus=gpus_2,
        world_size=2,
        explicit_flags=frozenset(),
    )
    resolved_default = recipe.RECIPE.parameters.expert_scale_compression.resolve(
        SimpleNamespace(), {}, ckpt.alias, default_ctx
    )
    assert resolved_default.encoding is None
    assert (
        recipe.RECIPE.parameters.expert_scale_compression.effective_encoding(
            default_ctx
        )
        is None
    )

    explicit_native_ctx = replace(
        default_ctx, explicit_flags=frozenset({"--expert-scale-compression"})
    )
    resolved_native = recipe.RECIPE.parameters.expert_scale_compression.resolve(
        SimpleNamespace(expert_scale_compression="native"),
        {},
        ckpt.alias,
        explicit_native_ctx,
    )
    assert resolved_native.encoding is None

    resolved_csf = recipe.RECIPE.parameters.expert_scale_compression.resolve(
        SimpleNamespace(expert_scale_compression="csf"),
        {},
        ckpt.alias,
        explicit_native_ctx,
    )
    assert resolved_csf.encoding == "csf"
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        resolved_csf.validate(explicit_native_ctx)

    # Native checkpoint with --enable-offload must preserve pre-PR CSF default across CLI adjust_resolved and direct planning.
    native_ckpt = recipe.RECIPE.checkpoints[0]
    assert "csf" in native_ckpt.scale_compressed_device_bytes
    native_offload_params = replace(
        recipe.RECIPE.parameters,
        tiered_moe_offload=replace(recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    native_offload_ctx = ParameterContext(
        recipe=recipe.RECIPE,
        checkpoint=native_ckpt,
        root=native_offload_params,
        defaults=recipe.RECIPE.parameters,
        gpus=gpus_2,
        world_size=2,
        explicit_flags=frozenset({"--enable-offload"}),
    )
    assert not native_offload_params.expert_scale_compression.is_implicit_default(native_offload_ctx)
    assert native_offload_params.expert_scale_compression.effective_encoding(native_offload_ctx) == "csf"
    adjusted_native = native_offload_params.tiered_moe_offload.adjust_resolved(
        native_offload_params, native_offload_ctx
    )
    assert adjusted_native.expert_scale_compression.encoding == "csf"


def test_exl3_fp16_dtype_promotion_covers_load_tensors_vision_biases_and_attn_sink_cpu() -> None:
    """EXL3 FP16 promotion covers load_tensors (embed/norm -> BF16), keeps vision/aligner biases BF16, and promotes router biases and attn_sink to FP32."""
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    class _FakeSource:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor
            self.shape = tuple(tensor.shape)
            self.dtype = tensor.dtype

        def __getitem__(self, item):
            return self._t[item]

    class _CpuExl3Loader(DeepSeekWeightLoader):
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self.config = SimpleNamespace(
                is_exl3=True,
                text={
                    "vocab_size": 129280,
                    "hidden_size": 5120,
                    "num_attention_heads": 64,
                },
            )
            self._sources = {k: _FakeSource(v) for k, v in tensors.items()}
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src, **_kwargs) -> None:
            raw = src._t if isinstance(src, _FakeSource) else src
            dst.copy_(raw.to(dst.dtype))

    tensors = {
        "embed.weight": torch.ones((4, 8), dtype=torch.float16),
        "norm.weight": torch.ones((8,), dtype=torch.float16),
        "vision.blocks.0.proj.bias": torch.ones((8,), dtype=torch.float16),
        "aligner.fc.bias": torch.ones((8,), dtype=torch.float16),
        "layers.0.ffn.gate.bias": torch.ones((8,), dtype=torch.float16),
        "layers.0.ffn.gate.bias_vl": torch.ones((8,), dtype=torch.float16),
        "layers.0.attn.attn_sink": torch.ones((64,), dtype=torch.float16),
    }
    loader = _CpuExl3Loader(tensors)
    embed, norm = loader.load_tensors(("embed.weight", "norm.weight"), temporary=True)
    assert embed.dtype == torch.bfloat16
    assert norm.dtype == torch.bfloat16
    assert loader.load_tensor("vision.blocks.0.proj.bias", temporary=True).dtype == torch.bfloat16
    assert loader.load_tensor("aligner.fc.bias", temporary=True).dtype == torch.bfloat16
    assert loader.load_tensor("layers.0.ffn.gate.bias", temporary=True).dtype == torch.float32
    assert loader.load_tensor("layers.0.ffn.gate.bias_vl", temporary=True).dtype == torch.float32
    sink = loader.load_padded_tensor("layers.0.attn.attn_sink", rows=(0, 32), temporary=True)
    assert sink.dtype == torch.float32
    assert sink.shape == (32,)


# ---------------------------------------------------------------------------
# Half-bit EXL3 (1.5, 2.5, 3.5 bpw) CPU contract & estimation tests
# ---------------------------------------------------------------------------


def _scalar_half_bit_state_reference(
    tile_i16: torch.Tensor, half_bits: int
) -> torch.Tensor:
    """Independent MASK=0xAAAA bit-cursor oracle returning raw 16-bit trellis states [16, 16]."""
    ka = half_bits // 2
    mask = 0xAAAA
    width = 4 * half_bits
    ring_bits = 32 * width
    u16 = tile_i16.view(torch.uint16).to(torch.int64).reshape(width, 2)
    words = (u16[:, 0] | (u16[:, 1] << 16)).tolist()
    bitstream = []
    for w in words:
        for b in range(31, -1, -1):
            bitstream.append((w >> b) & 1)
    out = torch.empty((16, 16), dtype=torch.float32)
    bit_pos = 0
    for idx in range(256):
        step = ka + ((mask >> (idx & 15)) & 1)
        bit_pos += step
        state = 0
        for offset in range(-16, 0):
            state = (state << 1) | bitstream[(bit_pos + offset) % ring_bits]
        lane = idx // 8
        j = idx % 8
        r = lane % 4
        n_local = 2 * (lane // 8) + ((lane >> 2) & 1) + (8 if j >= 4 else 0)
        k_local = (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)[j % 4]
        out[k_local, n_local] = float(state)
    return out


def test_exl3_half_bit_normalization_dequant_and_cache_cpu() -> None:
    """Half-bit EXL3 bitrates normalize canonically, decode identical 16-bit states to MASK=0xAAAA oracle, and keep distinct cache keys."""
    assert EXL3_EXPERT_BITS == (1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
    assert EXL3_DENSE_BITS == (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)

    for b in (1.5, 2.5, 3.5):
        norm = _normalize_exl3_bits(b, allowed=EXL3_EXPERT_BITS)
        assert type(norm) is float and norm == b
        decoded = _exl3_bits_from_tile_i16(int(round(b * 16)), allowed=EXL3_EXPERT_BITS)
        assert type(decoded) is float and decoded == b

    for b in (2, 3, 4, 5, 6):
        norm_int = _normalize_exl3_bits(b, allowed=EXL3_EXPERT_BITS)
        norm_flt = _normalize_exl3_bits(float(b), allowed=EXL3_EXPERT_BITS)
        assert type(norm_int) is int and norm_int == b
        assert type(norm_flt) is int and norm_flt == b
        decoded = _exl3_bits_from_tile_i16(16 * b, allowed=EXL3_EXPERT_BITS)
        assert type(decoded) is int and decoded == b

    for bad in (True, False, 0.5, 1.25, 4.5, 5.5, float("nan"), float("inf"), "2.5"):
        with pytest.raises(ValueError):
            _normalize_exl3_bits(bad, allowed=EXL3_EXPERT_BITS)

    for bad_width in (0, -8, 12, 20, 16, 72, 112, 128):
        with pytest.raises(ValueError):
            _exl3_bits_from_tile_i16(bad_width, allowed=EXL3_EXPERT_BITS)

    # Compare exact 16-bit trellis state indices using an identity LUT (no MUL1 LUT collisions).
    cache = Exl3DequantCache()
    identity_lut = torch.arange(65536, dtype=torch.float32)
    gen = torch.Generator().manual_seed(4125)
    for bits in (1.5, 2, 2.5, 3, 3.5):
        half_bits = int(round(bits * 2))
        trellis = torch.randint(
            -32768, 32768, (2, 3, 8 * half_bits), generator=gen, dtype=torch.int16
        )
        got_states = dequantize_mul1_tiles(trellis, lut=identity_lut, cache=cache)
        assert got_states.shape == (32, 48) and torch.isfinite(got_states).all()
        if half_bits % 2 == 1:
            for kt in range(2):
                for nt in range(3):
                    ref_states = _scalar_half_bit_state_reference(
                        trellis[kt, nt], half_bits
                    )
                    assert torch.equal(
                        got_states[kt * 16 : (kt + 1) * 16, nt * 16 : (nt + 1) * 16],
                        ref_states,
                    )

    cpu_dev = torch.device("cpu")
    expected_keys = {
        (cpu_dev, 1.5),
        (cpu_dev, 2),
        (cpu_dev, 2.5),
        (cpu_dev, 3),
        (cpu_dev, 3.5),
    }
    assert set(cache._tile_indices.keys()) == expected_keys
    assert all(
        type(k[1]) is (float if k[1] in (1.5, 2.5, 3.5) else int)
        for k in cache._tile_indices
    )

    # Full linear dequantization with MUL1 LUT + Hadamard + scales on CPU for 1.5, 2.5, 3.5 bpw.
    lut = mul1_codebook_lut("cpu", cache=cache)
    assert lut.shape == (65536,)
    for bits in (1.5, 2.5, 3.5):
        raw = _make_exl3_tensors(
            "dense", in_features=128, out_features=128, bits=bits, gen=gen
        )
        w = dequantize_mul1_linear(
            raw["dense.trellis"],
            raw["dense.suh"],
            raw["dense.svh"],
            mul1=raw["dense.mul1"],
            out_dtype=torch.float32,
            cache=cache,
        )
        assert w.shape == (128, 128) and torch.isfinite(w).all()


def test_exl3_half_bit_estimate_and_mia1214_config_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local header inspection validates I16 dtype & 3D tile grid, handles partial caches and single-file safetensors, isolates draft errors, and validates fallback bounds."""
    # Full DeepSeek V4.1 geometry Mia-1214 config check + partial-cache planning (layers 0..1 at 3 bpw, 18 at 2.5 bpw).
    full_cfg = _base_exl3_config(out_scales="auto")
    full_cfg["quantization_config"].update(
        {
            "version": "1.7.1",
            "avg_bits": 2.92,
            "mtp_bits": 4,
            "head_bits": 6,
            "original_quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        }
    )
    full_meta = tmp_path / "mia1214_full_meta"
    full_meta.mkdir()
    (full_meta / "config.json").write_text(json.dumps(full_cfg))
    assert ModelConfig.load(full_meta).is_exl3

    # Compact synthetic geometry (H=256, I=256 -> tile grid 16x16, 4 backbone + 3 draft layers)
    # so every test validates exact real 3D tile grids (16, 16, tile_i16) without gigabyte temp files.
    cfg = _base_exl3_config(
        out_scales="auto",
        hidden_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=4,
        n_routed_experts=8,
    )
    cfg["quantization_config"].update(
        {"version": "1.7.1", "avg_bits": 2.92, "mtp_bits": 4, "head_bits": 6}
    )
    H, inter, E, E_draft = 256, 256, 8, 128
    ht, it = H // 16, inter // 16

    # Backbone: layers 0, 1, 3 at 3 bpw (48), layer 2 at 2.5 bpw (40); draft: mtp.0..2 at 4 bpw (64).
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(4):
        tile_i16 = 40 if layer == 2 else 48
        tensors[f"layers.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (ht, it, tile_i16), dtype=torch.int16
        )
        tensors[f"layers.{layer}.ffn.experts.0.w2.trellis"] = torch.zeros(
            (it, ht, tile_i16), dtype=torch.int16
        )
    for layer in range(3):
        tensors[f"mtp.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (ht, it, 64), dtype=torch.int16
        )
    ckpt_dir = _write_indexed_checkpoint(tmp_path / "mixed_compact", cfg, tensors)

    bb_bits, dr_bits, dr_err = _inspect_local_exl3_layer_bits(
        ckpt_dir, 4, 3, hidden_size=H, intermediate_size=inter
    )
    assert bb_bits == [3, 3, 2.5, 3]
    assert dr_bits == [4, 4, 4]
    assert dr_err is None
    assert all(type(b) is int for b in (bb_bits[0], bb_bits[1], bb_bits[3]))
    assert type(bb_bits[2]) is float

    est = estimate_exl3_checkpoint_bytes(ckpt_dir, cfg, include_draft=True)
    expected_routed_w = (
        3 * (3 * E * ht * it * 48 * 2) + 1 * (3 * E * ht * it * 40 * 2)
    )
    expected_routed_inter = 4 * E * 3 * inter * 2
    assert type(est.backbone_routed_sharded_bytes) is int
    assert est.backbone_routed_sharded_bytes == expected_routed_w + expected_routed_inter

    # Single-file model.safetensors (without model.safetensors.index.json) inspects identically.
    single_dir = tmp_path / "single_file_compact"
    single_dir.mkdir()
    (single_dir / "config.json").write_text(json.dumps(cfg))
    save_file(tensors, str(single_dir / "model.safetensors"))
    assert estimate_exl3_checkpoint_bytes(single_dir, cfg, include_draft=True) == est

    # Partial local cache: shard 1 (layers 0=3 bpw, 2=2.5 bpw) present, shard 2 (layers 1, 3) missing.
    # Lighter-than-avg_bits cached layers must NEVER understate below checkpoint-wide avg_bits.
    partial_dir = tmp_path / "partial_cache"
    partial_dir.mkdir()
    (partial_dir / "config.json").write_text(json.dumps(cfg))
    present_tensors = {
        k: v
        for k, v in tensors.items()
        if k.startswith(("layers.0.", "layers.2."))
    }
    save_file(present_tensors, str(partial_dir / "model-00001-of-00002.safetensors"))
    partial_wmap = {
        k: (
            "model-00001-of-00002.safetensors"
            if k in present_tensors
            else "model-00002-of-00002.safetensors"
        )
        for k in sorted(tensors)
    }
    (partial_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": partial_wmap})
    )
    p_bb, p_dr, p_err = _inspect_local_exl3_layer_bits(
        partial_dir, 4, 3, hidden_size=H, intermediate_size=inter
    )
    assert p_bb == [3, None, 2.5, None] and p_dr is None and p_err is None
    est_partial = estimate_exl3_checkpoint_bytes(partial_dir, cfg)
    full_avg_w = int(round(4 * 3 * E * H * inter * 2.92 / 8.0))
    assert est_partial.backbone_routed_sharded_bytes == full_avg_w + expected_routed_inter

    # Heavier-than-avg_bits partial cache (layers 0, 2 at 3.5 bpw, layers 1, 3 missing) charges the heavier known layers.
    heavy_partial_dir = tmp_path / "partial_cache_heavy"
    heavy_partial_dir.mkdir()
    (heavy_partial_dir / "config.json").write_text(json.dumps(cfg))
    heavy_present = {
        "layers.0.ffn.experts.0.w1.trellis": torch.zeros((ht, it, 56), dtype=torch.int16),
        "layers.2.ffn.experts.0.w1.trellis": torch.zeros((ht, it, 56), dtype=torch.int16),
    }
    save_file(heavy_present, str(heavy_partial_dir / "model-00001-of-00002.safetensors"))
    (heavy_partial_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "layers.0.ffn.experts.0.w1.trellis": "model-00001-of-00002.safetensors",
                    "layers.1.ffn.experts.0.w1.trellis": "model-00002-of-00002.safetensors",
                    "layers.2.ffn.experts.0.w1.trellis": "model-00001-of-00002.safetensors",
                    "layers.3.ffn.experts.0.w1.trellis": "model-00002-of-00002.safetensors",
                },
            }
        )
    )
    est_heavy_partial = estimate_exl3_checkpoint_bytes(heavy_partial_dir, cfg)
    expected_heavy_w = 2 * (3 * E * ht * it * 56 * 2) + 2 * int(
        round(3 * E * H * inter * 2.92 / 8.0)
    )
    assert est_heavy_partial.backbone_routed_sharded_bytes == expected_heavy_w + expected_routed_inter
    assert est_heavy_partial.backbone_routed_sharded_bytes > full_avg_w + expected_routed_inter

    # Full 40-layer DeepSeek V4.1 TP2 regression: 20 cached 2.5-bpw layers + 20 uncached layers with avg_bits=3.0
    # must stay conservative (>= full avg_bits=3.0 estimate, never understating by 7.91 GiB/rank).
    from hyperflare_recipes.recipes.deepseek41 import exl3 as exl3_mod

    full_avg3_cfg = _base_exl3_config(out_scales="auto")
    full_avg3_cfg["quantization_config"]["avg_bits"] = 3.0
    est_full_avg3 = estimate_exl3_checkpoint_bytes(full_meta, full_avg3_cfg)
    monkeypatch.setattr(
        exl3_mod,
        "_inspect_local_exl3_layer_bits",
        lambda *_a, **_kw: ([2.5] * 20 + [None] * 20, None, None),
    )
    est_partial_20x25 = estimate_exl3_checkpoint_bytes(full_meta, full_avg3_cfg)
    monkeypatch.undo()
    assert est_partial_20x25.rank_weights_bytes(
        2, include_dspark=False
    ) == est_full_avg3.rank_weights_bytes(2, include_dspark=False)

    # P1 #1: Out-of-range expert index (>= num_experts, e.g. experts.8 when E=8 or experts.384 when E=384)
    # must NOT populate layer_bits or bypass the conservative avg_bits floor.
    oor_dir = tmp_path / "out_of_range_expert_idx"
    oor_dir.mkdir()
    (oor_dir / "config.json").write_text(json.dumps(cfg))
    oor_tensors = {
        f"layers.{layer}.ffn.experts.{E}.w1.trellis": torch.zeros(
            (ht, it, 40), dtype=torch.int16
        )
        for layer in range(4)
    }
    save_file(oor_tensors, str(oor_dir / "model-00001-of-00001.safetensors"))
    (oor_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    k: "model-00001-of-00001.safetensors" for k in sorted(oor_tensors)
                },
            }
        )
    )
    oor_bb, oor_dr, oor_err = _inspect_local_exl3_layer_bits(
        oor_dir, 4, 3, hidden_size=H, intermediate_size=inter, num_experts=E, draft_experts=E_draft
    )
    assert oor_bb is None and oor_dr is None and oor_err is None
    est_oor = estimate_exl3_checkpoint_bytes(oor_dir, cfg)
    assert est_oor.backbone_routed_sharded_bytes == full_avg_w + expected_routed_inter

    # P2 #1: Trailing-newline key names must not match trellis regexes or bypass conservative avg_bits floor.
    assert exl3_mod._EXL3_BACKBONE_EXPERT_TRELLIS_RE.fullmatch("layers.0.ffn.experts.0.w1.trellis\n") is None
    assert exl3_mod._EXL3_DRAFT_EXPERT_TRELLIS_RE.fullmatch("mtp.0.ffn.experts.0.w1.trellis\n") is None
    nl_dir = tmp_path / "trailing_newline_keys"
    nl_dir.mkdir()
    (nl_dir / "config.json").write_text(json.dumps(cfg))
    nl_tensors = {
        f"layers.{layer}.ffn.experts.0.w1.trellis\n": torch.zeros(
            (ht, it, 40), dtype=torch.int16
        )
        for layer in range(4)
    }
    save_file(nl_tensors, str(nl_dir / "model-00001-of-00001.safetensors"))
    (nl_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    k: "model-00001-of-00001.safetensors" for k in sorted(nl_tensors)
                },
            }
        )
    )
    nl_bb, nl_dr, nl_err = _inspect_local_exl3_layer_bits(
        nl_dir, 4, 3, hidden_size=H, intermediate_size=inter, num_experts=E, draft_experts=E_draft
    )
    assert nl_bb is None and nl_dr is None and nl_err is None
    est_nl = estimate_exl3_checkpoint_bytes(nl_dir, cfg)
    assert est_nl.backbone_routed_sharded_bytes == full_avg_w + expected_routed_inter

    # Half-bit backbone (1.5 / 3.5 bpw) AND half-bit MTP draft (2.5 bpw) exact byte accounting.
    half_tensors: dict[str, torch.Tensor] = {}
    for layer in range(4):
        w = 24 if layer < 2 else 56
        half_tensors[f"layers.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (ht, it, w), dtype=torch.int16
        )
    for layer in range(3):
        half_tensors[f"mtp.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (ht, it, 40), dtype=torch.int16
        )
    half_dir = _write_indexed_checkpoint(tmp_path / "half_15_35", cfg, half_tensors)
    est_half = estimate_exl3_checkpoint_bytes(half_dir, cfg, include_draft=True)
    half_4bpw_draft = dict(half_tensors)
    for layer in range(3):
        half_4bpw_draft[f"mtp.{layer}.ffn.experts.0.w1.trellis"] = torch.zeros(
            (ht, it, 64), dtype=torch.int16
        )
    half_4bpw_dir = _write_indexed_checkpoint(
        tmp_path / "half_15_35_draft4", cfg, half_4bpw_draft
    )
    est_half_draft4 = estimate_exl3_checkpoint_bytes(
        half_4bpw_dir, cfg, include_draft=True
    )
    draft_25_delta = est_half.rank_weights_bytes(
        2, include_dspark=True
    ) - est_half.rank_weights_bytes(2, include_dspark=False)
    draft_40_delta = est_half_draft4.rank_weights_bytes(
        2, include_dspark=True
    ) - est_half_draft4.rank_weights_bytes(2, include_dspark=False)
    expected_tp2_draft_diff = (
        3 * (3 * E_draft * ht * it * (64 - 40) * 2) // 2
    )
    assert draft_40_delta - draft_25_delta == expected_tp2_draft_diff

    # Invalid backbone bitrate (4.5 bpw), dtype (F16), tile grid, and mixed-rate layer fail closed even in partial caches.
    bad_bb_rate = dict(present_tensors)
    bad_bb_rate["layers.2.ffn.experts.0.w1.trellis"] = torch.zeros(
        (ht, it, 72), dtype=torch.int16
    )
    bad_bb_dir = _write_indexed_checkpoint(tmp_path / "bad_bb_45", cfg, bad_bb_rate)
    with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
        estimate_exl3_checkpoint_bytes(bad_bb_dir, cfg)

    bad_dtype = dict(tensors)
    bad_dtype["layers.2.ffn.experts.0.w1.trellis"] = torch.zeros(
        (ht, it, 40), dtype=torch.float16
    )
    with pytest.raises(ValueError, match="expected I16 EXL3 trellis dtype"):
        estimate_exl3_checkpoint_bytes(
            _write_indexed_checkpoint(tmp_path / "bad_dtype", cfg, bad_dtype), cfg
        )

    bad_grid = dict(tensors)
    bad_grid["layers.2.ffn.experts.0.w1.trellis"] = torch.zeros(
        (ht - 1, it, 40), dtype=torch.int16
    )
    with pytest.raises(ValueError, match="expected EXL3 tile grid"):
        estimate_exl3_checkpoint_bytes(
            _write_indexed_checkpoint(tmp_path / "bad_grid", cfg, bad_grid), cfg
        )

    mixed_bb = dict(tensors)
    mixed_bb["layers.2.ffn.experts.1.w1.trellis"] = torch.zeros(
        (ht, it, 48), dtype=torch.int16
    )
    with pytest.raises(ValueError, match="mixed-bitrate EXL3 routed expert layer"):
        estimate_exl3_checkpoint_bytes(
            _write_indexed_checkpoint(tmp_path / "mixed_bb", cfg, mixed_bb), cfg
        )

    # Corrupt draft-only shard (SafetensorError) AND invalid available mtp.0 while mtp.2 is missing:
    # both preserve exact backbone estimate for plain mode and fail closed when draft is requested.
    corrupt_draft_dir = tmp_path / "corrupt_draft_only"
    corrupt_draft_dir.mkdir()
    (corrupt_draft_dir / "config.json").write_text(json.dumps(cfg))
    bb_only = {k: v for k, v in tensors.items() if k.startswith("layers.")}
    save_file(bb_only, str(corrupt_draft_dir / "model-00001-of-00002.safetensors"))
    (corrupt_draft_dir / "model-00002-of-00002.safetensors").write_bytes(b"not-a-safetensors-file")
    corrupt_wmap = {
        **{k: "model-00001-of-00002.safetensors" for k in bb_only},
        "mtp.0.ffn.experts.0.w1.trellis": "model-00002-of-00002.safetensors",
        "mtp.2.ffn.experts.0.w1.trellis": "model-00003-of-00003.safetensors",
    }
    (corrupt_draft_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": corrupt_wmap})
    )
    est_corrupt_draft = estimate_exl3_checkpoint_bytes(
        corrupt_draft_dir, cfg, include_draft=False
    )
    assert (
        est_corrupt_draft.backbone_routed_sharded_bytes
        == est.backbone_routed_sharded_bytes
    )
    with pytest.raises(ValueError):
        est_corrupt_draft.rank_weights_bytes(2, include_dspark=True)
    with pytest.raises(ValueError):
        estimate_exl3_checkpoint_bytes(corrupt_draft_dir, cfg, include_draft=True)

    # Invalid available mtp.0 (7 bpw) while mtp.2 shard is missing must still be caught,
    # and recipe planning must surface deferred draft errors as UsageError while allowing plain fit.
    bad_draft_partial_dir = tmp_path / "bad_draft_partial_fullcfg"
    bad_draft_partial_dir.mkdir()
    (bad_draft_partial_dir / "config.json").write_text(json.dumps(full_cfg))
    bad_mtp0 = {
        "mtp.0.ffn.experts.0.w1.trellis": torch.zeros(
            (5120 // 16, 2304 // 16, 112), dtype=torch.int16
        )
    }
    save_file(bad_mtp0, str(bad_draft_partial_dir / "model-draft.safetensors"))
    (bad_draft_partial_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "mtp.0.ffn.experts.0.w1.trellis": "model-draft.safetensors",
                    "mtp.2.ffn.experts.0.w1.trellis": "model-missing.safetensors",
                },
            }
        )
    )
    ckpt_bad_draft = recipe.RECIPE.inspect_replacement(
        bad_draft_partial_dir, recipe.RECIPE.checkpoints[0]
    )
    assert ckpt_bad_draft is not None
    gpus_2 = tuple(
        planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1))
        for i in range(2)
    )
    plan_plain = planning.fit(
        recipe.RECIPE,
        ckpt_bad_draft,
        gpus_2,
        parameters=replace(recipe.RECIPE.parameters, max_concurrency=4, speculation=None),
        reserve_bytes=6 << 30,
    )
    assert len(plan_plain.gpus) == 2 and plan_plain.pages > 0
    with pytest.raises(UsageError, match="unsupported EXL3 MUL1 bitrate"):
        planning.fit(
            recipe.RECIPE,
            ckpt_bad_draft,
            gpus_2,
            parameters=replace(
                recipe.RECIPE.parameters,
                max_concurrency=4,
                speculation=SpeculationParameters(
                    draft_tokens=5,
                    max_draft_tokens=7,
                    token_capacity=64,
                    packed_verification=True,
                    draft_prefix_selection="gpu",
                    graph_budget=32,
                ),
            ),
            reserve_bytes=6 << 30,
        )

    # Invalid fallback avg_bits (including <1.5, >8.0, and big-int 10**400) and mtp_bits fail closed with ValueError.
    meta_only = tmp_path / "meta_only_validation"
    meta_only.mkdir()
    (meta_only / "config.json").write_text(json.dumps(cfg))
    for bad_avg in (
        False,
        True,
        -1.0,
        0.0,
        1.0,
        1.49,
        8.01,
        9,
        10**400,
        float("nan"),
        float("inf"),
        "3.0",
    ):
        bad_cfg = _base_exl3_config()
        bad_cfg["quantization_config"]["avg_bits"] = bad_avg
        with pytest.raises(ValueError, match="avg_bits"):
            validate_exl3_quantization(bad_cfg["quantization_config"])
        with pytest.raises(ValueError, match="avg_bits"):
            estimate_exl3_checkpoint_bytes(meta_only, bad_cfg)
    for bad_mtp in (False, True, 4.5, -1, 0, 10**400, float("nan"), float("inf"), 7, "4"):
        bad_cfg = _base_exl3_config()
        bad_cfg["quantization_config"]["mtp_bits"] = bad_mtp
        with pytest.raises(ValueError, match="mtp_bits"):
            validate_exl3_quantization(bad_cfg["quantization_config"])
        with pytest.raises(ValueError, match="mtp_bits"):
            estimate_exl3_checkpoint_bytes(meta_only, bad_cfg)


def test_exl3_half_bit_expert_validation_rejected_fail_closed() -> None:
    """Half-bit mixed-rate layers (e.g. 2.5 + 3) and unsupported widths (4.5 bpw, non-multiple of 8) fail closed."""
    gen = torch.Generator().manual_seed(91)
    H, inter = 256, 256

    class _CpuStubLoader:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._sources = tensors
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src: torch.Tensor, **_kwargs) -> None:
            dst.copy_(src)

    prefixes = [f"layers.18.ffn.experts.{e}" for e in range(2)]

    # Mixed 2.5 + 3 within one layer must fail closed.
    mixed_tensors: dict[str, torch.Tensor] = {}
    for e, bits in ((0, 2.5), (1, 3)):
        for proj, (inf, outf) in (("w1", (H, inter)), ("w3", (H, inter)), ("w2", (inter, H))):
            mixed_tensors.update(
                _make_exl3_tensors(
                    f"layers.18.ffn.experts.{e}.{proj}",
                    in_features=inf,
                    out_features=outf,
                    bits=bits,
                    gen=gen,
                )
            )
    with pytest.raises(ValueError, match="uniform"):
        load_exl3_mul1_experts(
            _CpuStubLoader(mixed_tensors),
            prefixes,
            hidden_size=H,
            intermediate_size=inter,
            intermediate_range=(0, inter),
            swiglu_limit=10.0,
            layer=18,
        )

    # Unsupported tile widths (4.5 bpw / tile_i16=72 and non-multiple-of-8 tile_i16=20) must fail closed.
    for bad_width, match in ((72, "unsupported EXL3 MUL1 bitrate"), (20, "invalid tile width")):
        bad_tensors = dict(mixed_tensors)
        bad_tensors["layers.18.ffn.experts.0.w1.trellis"] = torch.zeros(
            (H // 16, inter // 16, bad_width), dtype=torch.int16
        )
        with pytest.raises(ValueError, match=match):
            load_exl3_mul1_experts(
                _CpuStubLoader(bad_tensors),
                prefixes,
                hidden_size=H,
                intermediate_size=inter,
                intermediate_range=(0, inter),
                swiglu_limit=10.0,
                layer=18,
            )


def test_exl3_float_dense_validation_conflict_single_rounding_and_engram_preflight_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unsliced wo_a and native FP8 wo_b truncation rejection, all conflict paths with meta tensors, FP16 single-rounding MXFP8, corrupt backbone UsageError mapping, and local/remote Engram preflight."""
    from hyperflare_recipes.recipes.deepseek41.exl3 import load_exl3_attention_output
    from ignition import registry
    from ignition.preparation import checkpoint_source

    cfg = _base_exl3_config(out_scales="auto")
    cfg_dir = tmp_path / "cfg_only"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps(cfg))
    model_cfg = ModelConfig.load(cfg_dir)

    assert expected_exl3_linear_shape(model_cfg, "layers.0.attn.wo_a") == (8192, 4096)

    class _FakeSource:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor
            self.shape = tuple(tensor.shape)
            self.dtype = tensor.dtype

        def __getitem__(self, item):
            return self._t[item]

    class _CpuExl3Loader(DeepSeekWeightLoader):
        def __init__(self, sources: dict[str, torch.Tensor]) -> None:
            self.config = model_cfg
            self._sources = {k: _FakeSource(v) for k, v in sources.items()}
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src, **_kwargs) -> None:
            raw = src._t if isinstance(src, _FakeSource) else src
            dst.copy_(raw.to(dst.dtype))

    # P1 #1: Truncated unsliced FP16 attn.wo_a (4096x4096 instead of 8192x4096) fails closed on TP2 and TP3 (meta tensors -> 0 RAM).
    trunc_loader = _CpuExl3Loader(
        {"layers.0.attn.wo_a.weight": torch.empty((4096, 4096), dtype=torch.float16, device="meta")}
    )
    for rows in ((4096, 8192), (6144, 9216)):
        with pytest.raises(ValueError, match="expected global EXL3 source shape"):
            quantize_float_source_to_mxfp8_blocks(
                trunc_loader, "layers.0.attn.wo_a", rows=rows, pad=True, temporary=True
            )

    # P1 #3: Truncated native scaled FP8 wo_b ([5120, 7168] E4M3 + E8M0 scale) on TP2 rank 1 fails closed instead of zero-padding.
    trunc_fp8_wo_b = _CpuExl3Loader(
        {
            "layers.0.attn.wo_b.weight": torch.empty(
                (5120, 7168), dtype=torch.float8_e4m3fn, device="meta"
            ),
            "layers.0.attn.wo_b.scale": torch.empty(
                (5120 // 32, 7168 // 32), dtype=torch.float8_e8m0fnu, device="meta"
            ),
        }
    )
    with pytest.raises(ValueError, match="expected global EXL3 source shape"):
        trunc_fp8_wo_b._dense_blocks(
            "layers.0.attn.wo_b", columns=(4096, 8192), pad=True, temporary=False
        )

    # P1 #2 + P2 #7: All conflict paths tested with meta tensors (0 bytes host RAM).
    for stray_dtype in (torch.float16, torch.bfloat16, torch.float32):
        conflict_loader = _CpuExl3Loader(
            {
                "layers.0.attn.wq_a.weight": torch.empty((1280, 5120), dtype=stray_dtype, device="meta"),
                "layers.0.attn.wq_a.trellis": torch.empty((320, 80, 80), dtype=torch.int16, device="meta"),
                "head.weight": torch.empty((129280, 5120), dtype=stray_dtype, device="meta"),
                "head.suh": torch.empty((5120,), dtype=torch.float16, device="meta"),
            }
        )
        with pytest.raises(ValueError, match="conflicting dense"):
            conflict_loader._dense_blocks("layers.0.attn.wq_a")
        with pytest.raises(ValueError, match="conflicting dense"):
            conflict_loader.load_linear_columns("layers.0.attn.wq_a", ((0, 128),))
        with pytest.raises(ValueError, match="conflicting dense"):
            conflict_loader.load_tensor("head.weight", temporary=True)
        with pytest.raises(ValueError, match="conflicting dense"):
            conflict_loader.load_padded_tensor("head.weight", rows=(0, 64), temporary=True)
        # P1 #2c: batched load_tensors(("head.weight",)) with head.suh must also fail closed.
        with pytest.raises(ValueError, match="conflicting dense"):
            conflict_loader.load_tensors(("head.weight",), temporary=True)

    # P1 #2a: wo_a.slice.0.weight alongside EXL3 companions, and sliced + unsliced wo_a coexistence.
    slice_conflict_loader = _CpuExl3Loader(
        {
            "layers.0.attn.wo_a.slice.0.weight": torch.empty((1024, 4096), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.trellis": torch.empty((256, 64, 80), dtype=torch.int16, device="meta"),
            "layers.0.attn.wo_a.slice.0.suh": torch.empty((4096,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.svh": torch.empty((1024,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.mul1": torch.empty((), dtype=torch.int32, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="conflicting dense"):
        load_exl3_attention_output(slice_conflict_loader, "layers.0.attn", (0, 1024))

    coexist_wo_a_loader = _CpuExl3Loader(
        {
            "layers.0.attn.wo_a.weight": torch.empty((8192, 4096), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.trellis": torch.empty((256, 64, 80), dtype=torch.int16, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="conflicting sliced"):
        coexist_wo_a_loader.load_attention_output("layers.0.attn", (0, 1024))
    with pytest.raises(ValueError, match="conflicting sliced"):
        load_exl3_attention_output(coexist_wo_a_loader, "layers.0.attn", (0, 1024))

    # P1 #2b: routed expert w1.weight alongside EXL3 expert companions must fail closed.
    expert_conflict_loader = _CpuExl3Loader(
        {
            "layers.0.ffn.experts.0.w1.weight": torch.empty((256, 256), dtype=torch.float16, device="meta"),
            "layers.0.ffn.experts.0.w1.trellis": torch.empty((16, 16, 48), dtype=torch.int16, device="meta"),
            "layers.0.ffn.experts.0.w1.suh": torch.empty((256,), dtype=torch.float16, device="meta"),
            "layers.0.ffn.experts.0.w1.svh": torch.empty((256,), dtype=torch.float16, device="meta"),
            "layers.0.ffn.experts.0.w1.mul1": torch.empty((), dtype=torch.int32, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="conflicting dense"):
        load_exl3_mul1_experts(
            expert_conflict_loader,
            ("layers.0.ffn.experts.0",),
            hidden_size=256,
            intermediate_size=256,
            intermediate_range=(0, 256),
            swiglu_limit=10.0,
            layer=0,
        )

    # P2 #4: Corrupt backbone shard raises ValueError (NOT raw SafetensorError) and maps to UsageError via registry.
    corrupt_bb_dir = tmp_path / "corrupt_backbone_shard"
    corrupt_bb_dir.mkdir()
    (corrupt_bb_dir / "config.json").write_text(json.dumps(cfg))
    (corrupt_bb_dir / "model-00001-of-00001.safetensors").write_bytes(b"corrupt-backbone-bytes")
    (corrupt_bb_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "layers.0.ffn.experts.0.w1.trellis": "model-00001-of-00001.safetensors"
                },
            }
        )
    )
    with pytest.raises(ValueError, match="failed to open EXL3 safetensors shard"):
        estimate_exl3_checkpoint_bytes(corrupt_bb_dir, cfg)
    with pytest.raises(UsageError, match="unreadable checkpoint metadata"):
        registry._resolve_replacement(
            recipe.RECIPE,
            recipe.RECIPE.checkpoints[0],
            corrupt_bb_dir,
            "local/corrupt-exl3",
            "main",
            1 << 30,
            "local/corrupt-exl3",
        )

    # P2 #6: Direct FP32 single-rounding (no BF16 double rounding) on FP16 0.06646728515625 -> 0.0703125,
    # plus disjoint 32-col + 96-col gather directly via quantize_float_source_to_mxfp8_blocks.
    row_fp16 = torch.zeros((1, 128), dtype=torch.float16)
    row_fp16[0, 0] = torch.tensor(0.06646728515625, dtype=torch.float16)
    row_fp16[0, 1] = torch.tensor(1.0, dtype=torch.float16)
    sr_loader = _CpuExl3Loader({"custom.single_round.weight": row_fp16})
    vals, scales, rblk, cblk = quantize_float_source_to_mxfp8_blocks(
        sr_loader,
        "custom.single_round",
        columns=((0, 32), (32, 128)),
        temporary=True,
    )
    assert (rblk, cblk) == (1, 32) and vals.shape == (1, 128) and scales.shape == (1, 4)
    scale0 = float(2.0 ** (int(scales[0, 0].item()) - 127))
    reconstructed = float(vals[0, 0].float().item()) * scale0
    assert reconstructed == 0.0703125, f"expected single-rounded 0.0703125, got {reconstructed}"

    # Invalid dtype/shape/missing sources fail closed.
    bad_loader = _CpuExl3Loader(
        {
            "bad_1d.weight": torch.empty((64,), dtype=torch.float16, device="meta"),
            "bad_int.weight": torch.empty((64, 64), dtype=torch.int16, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="expected 2D float16/bfloat16/float32 weight"):
        quantize_float_source_to_mxfp8_blocks(bad_loader, "bad_1d")
    with pytest.raises(ValueError, match="expected 2D float16/bfloat16/float32 weight"):
        quantize_float_source_to_mxfp8_blocks(bad_loader, "bad_int")
    with pytest.raises(ValueError, match="missing floating-point weight"):
        quantize_float_source_to_mxfp8_blocks(bad_loader, "missing_proj")

    # P1 #2: Conflict validation MUST consult the complete unfiltered manifest before _selected_names() / prefixes filter _sources.
    # Reproduce all four previously bypassed triggers with zero-allocation meta tensors:
    #   (1) embed.weight + embed.suh, (2) norm.weight + norm.svh,
    #   (3) prefixes=("head.weight",) + head.mul1,
    #   (4) batched load_tensors(("layers.0.attn.wo_a.weight",)) + layers.0.attn.wo_a.slice.0.suh.
    class _UnfilteredManifestLoader(DeepSeekWeightLoader):
        def __init__(self, all_tensors: dict[str, torch.Tensor], *, prefixes=None) -> None:
            self.config = model_cfg
            self.dspark = False
            self.trellismx_source = None
            self._all_names = frozenset(all_tensors.keys())
            self._unfiltered_sources = {k: _FakeSource(v) for k, v in all_tensors.items()}
            # Apply the exact same _selected_names() + prefix filtering that DirectWeightLoader performs.
            selected = set(all_tensors.keys())
            if prefixes is not None:
                selected = {k for k in selected if any(k.startswith(p) for p in prefixes)}
            # Simulate DeepSeekWeightLoader._selected_names() dropping embed.suh / norm.svh.
            allowed_root = {
                "embed.weight", "norm.weight", "head.weight",
                "head.trellis", "head.suh", "head.svh", "head.mul1",
            }
            selected = {
                k for k in selected
                if k.startswith(("layers.", "vision.", "aligner.", "image_")) or k in allowed_root
            }
            self._sources = {k: self._unfiltered_sources[k] for k in selected}
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src, **_kwargs) -> None:
            del dst, src

    embed_norm_conflict = _UnfilteredManifestLoader(
        {
            "embed.weight": torch.empty((129280, 5120), dtype=torch.bfloat16, device="meta"),
            "embed.suh": torch.empty((5120,), dtype=torch.float16, device="meta"),
            "norm.weight": torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
            "norm.svh": torch.empty((5120,), dtype=torch.float16, device="meta"),
        }
    )
    assert "embed.suh" not in embed_norm_conflict._sources
    assert "norm.svh" not in embed_norm_conflict._sources
    with pytest.raises(ValueError, match="conflicting dense"):
        embed_norm_conflict.load_tensor("embed.weight", temporary=True)
    with pytest.raises(ValueError, match="conflicting dense"):
        embed_norm_conflict.load_tensors(("embed.weight",), temporary=True)
    with pytest.raises(ValueError, match="conflicting dense"):
        embed_norm_conflict.load_tensor("norm.weight", temporary=True)
    with pytest.raises(ValueError, match="conflicting dense"):
        embed_norm_conflict.load_tensors(("norm.weight",), temporary=True)

    head_prefix_conflict = _UnfilteredManifestLoader(
        {
            "head.weight": torch.empty((129280, 5120), dtype=torch.bfloat16, device="meta"),
            "head.mul1": torch.empty((), dtype=torch.int32, device="meta"),
        },
        prefixes=("head.weight",),
    )
    assert "head.mul1" not in head_prefix_conflict._sources
    with pytest.raises(ValueError, match="conflicting dense"):
        head_prefix_conflict.load_padded_tensor("head.weight", rows=(0, 64), temporary=True)
    with pytest.raises(ValueError, match="conflicting dense"):
        head_prefix_conflict.load_tensor("head.weight", temporary=True)

    batched_wo_a_conflict = _UnfilteredManifestLoader(
        {
            "layers.0.attn.wo_a.weight": torch.empty((8192, 4096), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.suh": torch.empty((4096,), dtype=torch.float16, device="meta"),
        },
        prefixes=("layers.0.attn.wo_a.weight",),
    )
    assert "layers.0.attn.wo_a.slice.0.suh" not in batched_wo_a_conflict._sources
    # P2 #5: _manifest_names() returns cached _all_names in O(1) without rebuilding.
    assert batched_wo_a_conflict._manifest_names() is batched_wo_a_conflict._all_names
    with pytest.raises(ValueError, match="conflicting unsliced"):
        batched_wo_a_conflict.load_tensors(("layers.0.attn.wo_a.weight",), temporary=True)

    # P2 #2: FP16 weight + .scale filtered out of _sources by prefixes must still be rejected via _manifest_names().
    fp16_with_scale = _UnfilteredManifestLoader(
        {
            "layers.0.attn.wkv.weight": torch.empty((512, 5120), dtype=torch.float16, device="meta"),
            "layers.0.attn.wkv.scale": torch.empty((16, 160), dtype=torch.float8_e8m0fnu, device="meta"),
        },
        prefixes=("layers.0.attn.wkv.weight",),
    )
    assert "layers.0.attn.wkv.scale" not in fp16_with_scale._sources
    with pytest.raises(ValueError, match="conflicting floating-point"):
        fp16_with_scale._dense_blocks("layers.0.attn.wkv")
    with pytest.raises(ValueError, match="conflicting floating-point"):
        fp16_with_scale.load_linear_columns("layers.0.attn.wkv", ((0, 128),))

    # P2 #3: Direct public helper calls enforce exclusivity (quantize_float_source_to_mxfp8_blocks and dequantize_mul1_source_slice).
    direct_float_conflict = _CpuExl3Loader(
        {
            "layers.0.attn.wkv.weight": torch.empty((512, 5120), dtype=torch.float16, device="meta"),
            "layers.0.attn.wkv.suh": torch.empty((5120,), dtype=torch.float16, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="conflicting dense"):
        quantize_float_source_to_mxfp8_blocks(direct_float_conflict, "layers.0.attn.wkv")
    scale_conflict_loader = _CpuExl3Loader(
        {"layers.0.attn.wkv.weight": torch.empty((512, 5120), dtype=torch.float16, device="meta")}
    )
    scale_conflict_loader._all_names = frozenset(
        {"layers.0.attn.wkv.weight", "layers.0.attn.wkv.scale"}
    )
    with pytest.raises(ValueError, match="conflicting floating-point"):
        quantize_float_source_to_mxfp8_blocks(scale_conflict_loader, "layers.0.attn.wkv")

    # DirectWeightLoader-shaped loader (has manifest.tensors + prefix-filtered _sources, no _manifest_names()):
    # must still detect unfiltered .scale / .suh / .weight conflicts in public conversion helpers.
    class _DirectLikeLoader:
        def __init__(self, all_keys: set[str], sources: dict[str, torch.Tensor]) -> None:
            self.config = model_cfg
            self.manifest = SimpleNamespace(tensors={k: object() for k in all_keys})
            self._sources = {k: _FakeSource(v) for k, v in sources.items()}
            self.device = torch.device("cpu")
            self.progress = None
            self._session = SimpleNamespace(flush=lambda: None)

        def _require_open(self) -> None:
            return None

    direct_fp16_with_scale = _DirectLikeLoader(
        {"layers.0.attn.wkv.weight", "layers.0.attn.wkv.scale"},
        {"layers.0.attn.wkv.weight": torch.empty((512, 5120), dtype=torch.float16, device="meta")},
    )
    with pytest.raises(ValueError, match="conflicting floating-point"):
        quantize_float_source_to_mxfp8_blocks(direct_fp16_with_scale, "layers.0.attn.wkv")

    direct_fp16_with_suh = _DirectLikeLoader(
        {"layers.0.attn.wkv.weight", "layers.0.attn.wkv.suh"},
        {"layers.0.attn.wkv.weight": torch.empty((512, 5120), dtype=torch.float16, device="meta")},
    )
    with pytest.raises(ValueError, match="conflicting dense"):
        quantize_float_source_to_mxfp8_blocks(direct_fp16_with_suh, "layers.0.attn.wkv")

    # 2.5-bpw EXL3 projection filtered to its 4 EXL3 companions with stray .weight in manifest.tensors.
    direct_exl3_with_weight = _DirectLikeLoader(
        {
            "layers.0.attn.wkv.trellis",
            "layers.0.attn.wkv.suh",
            "layers.0.attn.wkv.svh",
            "layers.0.attn.wkv.mul1",
            "layers.0.attn.wkv.weight",
        },
        {
            "layers.0.attn.wkv.trellis": torch.empty((5120 // 16, 512 // 16, 40), dtype=torch.int16, device="meta"),
            "layers.0.attn.wkv.suh": torch.empty((5120,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wkv.svh": torch.empty((512,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wkv.mul1": torch.empty((), dtype=torch.int32, device="meta"),
        },
    )
    with pytest.raises(ValueError, match="conflicting dense"):
        dequantize_mul1_source_slice(direct_exl3_with_weight, "layers.0.attn.wkv")
    with pytest.raises(ValueError, match="conflicting dense"):
        quantize_mul1_source_to_mxfp8_blocks(direct_exl3_with_weight, "layers.0.attn.wkv")

    # P2 #3: Non-finite (NaN / +Inf / -Inf) weights in FP16, BF16, and FP32 must fail closed.
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_w = torch.zeros((1, 64), dtype=dt)
            bad_w[0, 7] = bad_val
            nf_loader = _CpuExl3Loader({"custom.nonfinite.weight": bad_w})
            with pytest.raises(ValueError, match="non-finite"):
                quantize_float_source_to_mxfp8_blocks(
                    nf_loader, "custom.nonfinite", temporary=True
                )

    direct_mul1_wo_conflict = _CpuExl3Loader(
        {
            "layers.0.attn.wo_a.slice.0.trellis": torch.empty((256, 64, 80), dtype=torch.int16, device="meta"),
            "layers.0.attn.wo_a.slice.0.suh": torch.empty((4096,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.svh": torch.empty((1024,), dtype=torch.float16, device="meta"),
            "layers.0.attn.wo_a.slice.0.mul1": torch.empty((), dtype=torch.int32, device="meta"),
            "layers.0.attn.wo_a.weight": torch.empty((8192, 4096), dtype=torch.float16, device="meta"),
        }
    )
    with pytest.raises(ValueError, match="conflicting sliced"):
        dequantize_mul1_source_slice(direct_mul1_wo_conflict, "layers.0.attn.wo_a.slice.0")

    # P2 #4: Floating-point sliced wo_a.slice.{0..7}.weight (no scales) + FP16 wo_b.weight loads via load_attention_output.
    from b12x.gemm import wo_projection

    small_cfg = SimpleNamespace(
        is_exl3=True,
        text={
            "hidden_size": 128,
            "num_attention_heads": 8,
            "head_dim": 64,
            "o_groups": 8,
            "o_lora_rank": 32,
            "q_lora_rank": 64,
            "moe_intermediate_size": 128,
        },
    )
    gen_wo = torch.Generator().manual_seed(512)
    fp16_sliced_sources: dict[str, torch.Tensor] = {
        f"layers.0.attn.wo_a.slice.{g}.weight": (
            torch.randn((32, 64), generator=gen_wo, dtype=torch.float32) * 0.05
        ).to(torch.float16)
        for g in range(8)
    }
    fp16_sliced_sources["layers.0.attn.wo_b.weight"] = (
        torch.randn((128, 8 * 32), generator=gen_wo, dtype=torch.float32) * 0.05
    ).to(torch.float16)

    class _CpuSmallWoLoader(_CpuExl3Loader):
        def __init__(self, sources: dict[str, torch.Tensor]) -> None:
            super().__init__(sources)
            self.config = small_cfg
            self._all_names = frozenset(sources.keys())
            self._wo_a_sliced_prefixes = frozenset({"layers.0.attn"})

    captured_pack: dict[str, object] = {}

    def _fake_pack_weights(a, sa, b, sb, **kwargs):
        captured_pack["a_shape"] = tuple(a.shape)
        captured_pack["sa_shape"] = tuple(sa.shape)
        captured_pack["b_shape"] = tuple(b.shape)
        captured_pack["sb_shape"] = tuple(sb.shape)
        captured_pack["kwargs"] = kwargs
        return SimpleNamespace(a=a, sa=sa, b=b, sb=sb)

    monkeypatch.setattr(wo_projection, "pack_weights", _fake_pack_weights)
    small_loader = _CpuSmallWoLoader(fp16_sliced_sources)
    packed_wo = small_loader.load_attention_output("layers.0.attn", (0, 8 * 32))
    monkeypatch.undo()
    assert packed_wo.a.dtype == torch.float8_e4m3fn
    assert captured_pack["a_shape"] == (8 * 32, 64)
    assert captured_pack["sa_shape"] == (8 * 32, 2)
    assert captured_pack["b_shape"] == (128, 8 * 32)
    assert captured_pack["sb_shape"] == (128, 8)
    assert captured_pack["kwargs"]["groups"] == 8

    # P1 #1 + P2 #3 + P2 #5: Engram preflight checks mismatched config lengths (including empty layer_ids), local files, AND RemoteSource non-local ranks.
    for bad_ids, bad_counts, tag in (
        ([1, 14], [100], "engram_len_mismatch"),
        ([], [100], "engram_empty_ids_nonempty_counts"),
    ):
        bad_len_cfg = _base_exl3_config(out_scales="auto")
        bad_len_cfg["text_config"]["engram_layer_ids"] = bad_ids
        bad_len_cfg["text_config"]["engram_num_embeddings"] = bad_counts
        bad_len_dir = tmp_path / tag
        bad_len_dir.mkdir()
        (bad_len_dir / "config.json").write_text(json.dumps(bad_len_cfg))
        with pytest.raises(ValueError, match="mismatched engram_layer_ids"):
            bootstrap._preflight_exl3_engram_tables(
                bad_len_dir, SimpleNamespace(snapshot=bad_len_dir, tensors={})
            )

    engram_cfg = _base_exl3_config(out_scales="auto")
    engram_cfg["text_config"]["engram_layer_ids"] = [1, 14]
    engram_cfg["text_config"]["engram_num_embeddings"] = [100, 200]
    engram_dir = tmp_path / "engram_preflight"
    engram_dir.mkdir()
    (engram_dir / "config.json").write_text(json.dumps(engram_cfg))
    missing_manifest = SimpleNamespace(snapshot=engram_dir, tensors={})
    with pytest.raises(ValueError, match="model-00047-of-00048"):
        bootstrap._preflight_exl3_engram_tables(engram_dir, missing_manifest)

    # RemoteSource-like non-root rank: local shard files do NOT exist on disk (Path.is_file() is False),
    # yet checkpoint_source.source_size resolves shard sizes cleanly via RemoteSource catalog.
    remote_dir = tmp_path / "engram_remote_rank"
    remote_dir.mkdir()
    (remote_dir / "config.json").write_text(json.dumps(engram_cfg))
    remote_manifest = SimpleNamespace(
        snapshot=remote_dir,
        tensors={
            "layers.1.engram.embed.weight": SimpleNamespace(
                shape=(100, 256), dtype="F8_E4M3", shard="model-00047-of-00048.safetensors", offset=0
            ),
            "layers.1.engram.embed.scale": SimpleNamespace(
                shape=(100, 8), dtype="F8_E8M0", shard="model-00047-of-00048.safetensors", offset=100 * 256
            ),
            "layers.14.engram.embed.weight": SimpleNamespace(
                shape=(200, 256), dtype="F8_E4M3", shard="model-00048-of-00048.safetensors", offset=0
            ),
            "layers.14.engram.embed.scale": SimpleNamespace(
                shape=(200, 8), dtype="F8_E8M0", shard="model-00048-of-00048.safetensors", offset=200 * 256
            ),
        },
    )
    assert not (remote_dir / "model-00047-of-00048.safetensors").is_file()
    remote_sizes = {
        (remote_dir / "model-00047-of-00048.safetensors").resolve(): 100 * 256 + 100 * 8,
        (remote_dir / "model-00048-of-00048.safetensors").resolve(): 200 * 256 + 200 * 8,
    }
    monkeypatch.setattr(
        checkpoint_source,
        "source_size",
        lambda p: remote_sizes[Path(p).resolve()],
    )
    bootstrap._preflight_exl3_engram_tables(remote_dir, remote_manifest)

    # Truncated remote shard payload fails closed.
    remote_sizes[(remote_dir / "model-00048-of-00048.safetensors").resolve()] = 1024
    with pytest.raises(ValueError, match="exceeds shard"):
        bootstrap._preflight_exl3_engram_tables(remote_dir, remote_manifest)
    monkeypatch.undo()

    # Local rank with real shard files on disk passes cleanly.
    (engram_dir / "model-00047-of-00048.safetensors").write_bytes(b"\0" * (100 * 256 + 100 * 8))
    (engram_dir / "model-00048-of-00048.safetensors").write_bytes(b"\0" * (200 * 256 + 200 * 8))
    ok_manifest = SimpleNamespace(
        snapshot=engram_dir,
        tensors=remote_manifest.tensors,
    )
    bootstrap._preflight_exl3_engram_tables(engram_dir, ok_manifest)


def test_exl3_flush_batching_single_projection_and_wo_a_slices_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """EXL3 single-chunk loads use 1 flush, batched wo_a.slice.* uses 1 flush, and bad sentinels fail closed."""
    from b12x.gemm import wo_projection
    from b12x.quantization import mxfp8 as b12x_mxfp8
    from hyperflare_recipes.recipes.deepseek41.exl3 import (
        _apply_h128_and_scales,
        _quantize_fp32_to_mxfp8_blocks,
        dequantize_mul1_tiles,
        hadamard_128_matrix,
        load_exl3_attention_output,
        mul1_codebook_lut,
        quantize_float_source_to_mxfp8_blocks,
    )

    def _cpu_quantize_mxfp8_rows(src: torch.Tensor):
        vals, scales = _quantize_fp32_to_mxfp8_blocks(src.to(torch.float32))
        return SimpleNamespace(values=vals, scale_rows=scales.view(torch.float8_e8m0fnu))

    monkeypatch.setattr(b12x_mxfp8, "quantize_mxfp8_rows_torch", _cpu_quantize_mxfp8_rows)

    cfg = _base_exl3_config()
    ckpt_dir = tmp_path / "exl3_flush_batch"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    small_cfg = ModelConfig.load(ckpt_dir)
    small_cfg.text["q_lora_rank"] = 128
    small_cfg.text["o_groups"] = 4
    small_cfg.text["o_lora_rank"] = 128
    small_cfg.text["num_attention_heads"] = 4
    small_cfg.text["head_dim"] = 128
    small_cfg.text["hidden_size"] = 256
    small_cfg.text["engram_max_ngram_size"] = 2
    small_cfg.text["engram_n_heads"] = 1
    small_cfg.text["engram_head_dim"] = 128
    small_cfg.text["hc_mult"] = 0

    class _CountingSession:
        def __init__(self) -> None:
            self.flushes = 0
            self._pending: list[tuple[torch.Tensor, torch.Tensor]] = []

        def enqueue(self, dst: torch.Tensor, src: torch.Tensor) -> None:
            self._pending.append((dst, src))

        def flush(self) -> None:
            self.flushes += 1
            for dst, src in self._pending:
                dst.copy_(src)
            self._pending.clear()

    class _CountingExl3Loader:
        def __init__(self, sources: dict[str, torch.Tensor]) -> None:
            self.config = small_cfg
            self.device = torch.device("cpu")
            self._sources = sources
            self._session = _CountingSession()
            self._exl3_cache = None

        def _require_open(self) -> None:
            return None

        def _copy(self, dst: torch.Tensor, src: torch.Tensor, **_kwargs) -> None:
            self._session.enqueue(dst, src)

    gen = torch.Generator().manual_seed(4242)
    single_tensors = _make_exl3_tensors(
        "layers.0.attn.wq_a", in_features=256, out_features=128, bits=4, gen=gen
    )
    loader = _CountingExl3Loader(single_tensors)
    dense = dequantize_mul1_source_slice(
        loader, "layers.0.attn.wq_a", out_dtype=torch.bfloat16, temporary=True
    )
    assert loader._session.flushes == 1
    lut = mul1_codebook_lut(torch.device("cpu"))
    h128 = hadamard_128_matrix(torch.device("cpu"))
    ref_dense = _apply_h128_and_scales(
        dequantize_mul1_tiles(single_tensors["layers.0.attn.wq_a.trellis"], lut=lut),
        single_tensors["layers.0.attn.wq_a.suh"],
        single_tensors["layers.0.attn.wq_a.svh"],
        h128,
    ).to(torch.bfloat16)
    assert torch.equal(dense, ref_dense)

    loader_q = _CountingExl3Loader(single_tensors)
    qv, qs, _, _ = quantize_mul1_source_to_mxfp8_blocks(
        loader_q, "layers.0.attn.wq_a", temporary=True
    )
    assert loader_q._session.flushes == 1
    assert qv.shape == (128, 256) and qs.shape == (128, 8)

    # Empty-slice path (nr == 0) must still validate .mul1 and reject bad sentinel.
    bad_single = dict(single_tensors)
    bad_single["layers.0.attn.wq_a.mul1"] = torch.tensor(0x12345678, dtype=torch.int32)
    with pytest.raises(ValueError, match="layers.0.attn.wq_a.mul1"):
        dequantize_mul1_source_slice(
            _CountingExl3Loader(bad_single),
            "layers.0.attn.wq_a",
            rows=(256, 384),
            pad=True,
            temporary=True,
        )
    with pytest.raises(ValueError, match="layers.0.attn.wq_a.mul1"):
        quantize_mul1_source_to_mxfp8_blocks(
            _CountingExl3Loader(bad_single),
            "layers.0.attn.wq_a",
            rows=(256, 384),
            pad=True,
            temporary=True,
        )

    # 4-slice wo_a + single-chunk wo_b must issue exactly 2 flushes total (1 for all wo_a slices + 1 for wo_b)
    # and match per-slice quantize_mul1_source_to_mxfp8_blocks bitwise.
    attn_tensors: dict[str, torch.Tensor] = {}
    for grp in range(4):
        attn_tensors.update(
            _make_exl3_tensors(
                f"layers.0.attn.wo_a.slice.{grp}",
                in_features=128,
                out_features=128,
                bits=4,
                gen=gen,
            )
        )
    attn_tensors.update(
        _make_exl3_tensors(
            "layers.0.attn.wo_b", in_features=512, out_features=256, bits=4, gen=gen
        )
    )
    captured_pack: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        wo_projection,
        "pack_weights",
        lambda a, sa, b, sb, **kw: captured_pack.update(a=a, sa=sa, b=b, sb=sb) or captured_pack,
    )
    wo_loader = _CountingExl3Loader(attn_tensors)
    load_exl3_attention_output(wo_loader, "layers.0.attn", (0, 512))
    assert wo_loader._session.flushes == 2
    for grp in range(4):
        ref_v, ref_s, _, _ = quantize_mul1_source_to_mxfp8_blocks(
            _CountingExl3Loader(attn_tensors),
            f"layers.0.attn.wo_a.slice.{grp}",
            temporary=True,
        )
        assert torch.equal(captured_pack["a"][grp * 128 : (grp + 1) * 128], ref_v)
        assert torch.equal(
            captured_pack["sa"].view(torch.uint8)[grp * 128 : (grp + 1) * 128], ref_s
        )

    # Bad sentinel value, non-scalar shape, and float dtype on slice 2 must fail closed.
    bad_val = dict(attn_tensors)
    bad_val["layers.0.attn.wo_a.slice.2.mul1"] = torch.tensor(0x0BADF00D, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"layers\.0\.attn\.wo_a\.slice\.2\.mul1"):
        load_exl3_attention_output(_CountingExl3Loader(bad_val), "layers.0.attn", (0, 512))

    bad_shape = dict(attn_tensors)
    bad_shape["layers.0.attn.wo_a.slice.2.mul1"] = torch.tensor(
        [-2082680531, -2082680531], dtype=torch.int32
    )
    with pytest.raises(ValueError, match=r"layers\.0\.attn\.wo_a\.slice\.2\.mul1"):
        load_exl3_attention_output(_CountingExl3Loader(bad_shape), "layers.0.attn", (0, 512))

    bad_dtype = dict(attn_tensors)
    bad_dtype["layers.0.attn.wo_a.slice.2.mul1"] = torch.tensor(1.5, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"layers\.0\.attn\.wo_a\.slice\.2\.mul1"):
        load_exl3_attention_output(_CountingExl3Loader(bad_dtype), "layers.0.attn", (0, 512))

    # Multi-chunk quantize_float_source_to_mxfp8_blocks matches reference bitwise and rejects NaN/Inf in any chunk.
    fp_w = torch.randn((256, 128), generator=gen, dtype=torch.float16)
    fp_loader = _CountingExl3Loader({"layers.1.engram.wkv.weight": fp_w})
    fp_v, fp_s, _, _ = quantize_float_source_to_mxfp8_blocks(
        fp_loader, "layers.1.engram.wkv", chunk_n=64, temporary=True
    )
    assert fp_loader._session.flushes == 4
    ref_fp_v, ref_fp_s = _quantize_fp32_to_mxfp8_blocks(fp_w.to(torch.float32))
    assert torch.equal(fp_v, ref_fp_v) and torch.equal(fp_s, ref_fp_s)

    for bad_row, bad_num in ((0, float("nan")), (255, float("inf"))):
        bad_fp = fp_w.clone()
        bad_fp[bad_row, 7] = bad_num
        with pytest.raises(ValueError, match="non-finite"):
            quantize_float_source_to_mxfp8_blocks(
                _CountingExl3Loader({"layers.1.engram.wkv.weight": bad_fp}),
                "layers.1.engram.wkv",
                chunk_n=64,
                temporary=True,
            )


def test_exl3_flush_batching_direct_loader_cuda(tmp_path: Path) -> None:
    """Real DirectWeightLoader EXL3 flush batching on CUDA matches per-slice reference bitwise."""
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("Set FLARE_RUN_CUDA_TESTS=1 on a CUDA GPU to run EXL3 CUDA flush-batching test")

    from hyperflare_recipes.recipes.deepseek41.exl3 import (
        load_exl3_attention_output,
        quantize_float_source_to_mxfp8_blocks,
    )
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    cfg = _base_exl3_config()
    gen = torch.Generator().manual_seed(9001)
    tensors: dict[str, torch.Tensor] = {}
    for grp in range(8):
        tensors.update(
            _make_exl3_tensors(
                f"layers.0.attn.wo_a.slice.{grp}",
                in_features=128,
                out_features=128,
                bits=4,
                gen=gen,
            )
        )
    tensors.update(
        _make_exl3_tensors(
            "layers.0.attn.wo_b", in_features=1024, out_features=256, bits=4, gen=gen
        )
    )
    tensors["layers.1.engram.wkv.weight"] = torch.randn(
        (256, 256), generator=gen, dtype=torch.float16
    )
    ckpt_dir = _write_indexed_checkpoint(tmp_path / "exl3_cuda_flush", cfg, tensors)
    manifest = inspect_indexed_checkpoint(ckpt_dir)
    device = torch.device("cuda:0")

    with DeepSeekWeightLoader(manifest, device, shard=TensorParallelShard(0, 1)) as loader:
        loader.config.text["o_groups"] = 8
        loader.config.text["o_lora_rank"] = 128
        loader.config.text["num_attention_heads"] = 8
        loader.config.text["head_dim"] = 128
        loader.config.text["hidden_size"] = 256
        loader.config.text["engram_max_ngram_size"] = 2
        loader.config.text["engram_n_heads"] = 1
        loader.config.text["engram_head_dim"] = 256
        loader.config.text["hc_mult"] = 0
        orig_flush = loader._session.flush
        flushes = 0

        def _counting_flush() -> None:
            nonlocal flushes
            flushes += 1
            orig_flush()

        loader._session.flush = _counting_flush
        packed = load_exl3_attention_output(loader, "layers.0.attn", (0, 1024))
        assert flushes == 2, f"expected 2 flushes for 8-slice wo_a + wo_b, got {flushes}"

        ref_a_parts, ref_sa_parts = [], []
        for grp in range(8):
            rv, rs, _, _ = quantize_mul1_source_to_mxfp8_blocks(
                loader, f"layers.0.attn.wo_a.slice.{grp}", temporary=True
            )
            ref_a_parts.append(rv)
            ref_sa_parts.append(rs)
        ref_b, ref_sb, _, _ = quantize_mul1_source_to_mxfp8_blocks(
            loader, "layers.0.attn.wo_b", columns=(0, 1024), temporary=True
        )
        from b12x.gemm import wo_projection

        ref_packed = wo_projection.pack_weights(
            torch.cat(ref_a_parts, dim=0),
            torch.cat(ref_sa_parts, dim=0).view(torch.float8_e8m0fnu),
            ref_b,
            ref_sb.view(torch.float8_e8m0fnu),
            groups=8,
            group_width=128,
            rank=128,
            hidden=256,
            block_size=(1, 32),
            allocate=torch.empty,
        )
        assert torch.equal(packed.wo_a.values.view(torch.uint8), ref_packed.wo_a.values.view(torch.uint8))
        assert torch.equal(packed.wo_a.scale_rows.view(torch.uint8), ref_packed.wo_a.scale_rows.view(torch.uint8))
        assert torch.equal(packed.wo_b.values.view(torch.uint8), ref_packed.wo_b.values.view(torch.uint8))
        assert torch.equal(packed.wo_b.scale_rows.view(torch.uint8), ref_packed.wo_b.scale_rows.view(torch.uint8))

        # Multi-chunk float quantization on CUDA matches full-matrix quantization bitwise.
        qv_chunk, qs_chunk, _, _ = quantize_float_source_to_mxfp8_blocks(
            loader, "layers.1.engram.wkv", chunk_n=64, temporary=True
        )
        qv_full, qs_full, _, _ = quantize_float_source_to_mxfp8_blocks(
            loader, "layers.1.engram.wkv", chunk_n=256, temporary=True
        )
        assert torch.equal(qv_chunk.view(torch.uint8), qv_full.view(torch.uint8))
        assert torch.equal(qs_chunk, qs_full)
