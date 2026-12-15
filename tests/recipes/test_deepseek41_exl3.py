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
    EXL3_MUL1_SENTINEL,
    dequantize_mul1_linear,
    hadamard_128_matrix,
    load_exl3_mul1_experts,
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
    bits: int,
    gen: torch.Generator,
    scale: float = 0.08,
    mul1_value: int = (-2082680531),
) -> dict[str, torch.Tensor]:
    trellis = torch.randint(
        -32768,
        32768,
        (in_features // 16, out_features // 16, 16 * bits),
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
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_exl3_mul1_dequantizer_matches_b12x_trellis_linear_cuda(bits: int) -> None:
    from b12x.gemm import trellis_linear
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(100 + bits)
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

    if bits > 6:
        return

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
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_exl3_synthetic_moe_tp1_tp2_swiglu_limit_and_cudagraph_cuda(
    tmp_path: Path, bits: int
) -> None:
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(200 + bits)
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
    if bits == 3:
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


@pytest.mark.skipif(
    not _RUN_CUDA or not os.environ.get(_EXL3_SNAPSHOT_ENV),
    reason=f"requires FLARE_RUN_CUDA_TESTS=1 and {_EXL3_SNAPSHOT_ENV}",
)
def test_exl3_real_checkpoint_layer0_tp2_parity_cuda() -> None:
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall
    from safetensors import safe_open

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
            with safe_open(
                snap / idx[f"{key}.trellis"], framework="pt", device="cpu"
            ) as f:
                mats[proj] = dequantize_mul1_linear(
                    f.get_tensor(f"{key}.trellis").to(device),
                    f.get_tensor(f"{key}.suh").to(device),
                    f.get_tensor(f"{key}.svh").to(device),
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
            partials.append(out.float().clone())
        del experts
        torch.cuda.empty_cache()

    y_tp2 = partials[0] + partials[1]
    rel = (y_tp2 - y_ref).norm().item() / max(y_ref.norm().item(), 1e-12)
    cos = F.cosine_similarity(y_tp2.flatten(), y_ref.flatten(), dim=0).item()
    assert cos > 0.9995 and rel < 0.02, f"real Layer0 TP=2: cos={cos}, rel={rel}"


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
        "layers.0.ffn.experts.0.w1", in_features=256, out_features=256, bits=3, gen=gen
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

    def _fake_init_direct(self, manifest, device, *, progress=None, prefixes=None, progress_label="Load weights"):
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

    def _fake_load_attention_output(self, prefix, groups, *, pad=False):
        del prefix, pad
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


    # 3x SM120 at 108 GiB free (0 reserve) and 110 GiB free (4 GiB reserve) + 1x SM103 at 280 GiB free:
    # TP2 cannot fit with live state, min KV pages, and configured reserve, so planning.fit must select TP3.
    mixed_108 = (
        planning.Gpu(0, "RTX PRO 6000", "GPU-0", 112 << 30, 108 << 30, (12, 0)),
        planning.Gpu(1, "RTX PRO 6000", "GPU-1", 112 << 30, 108 << 30, (12, 0)),
        planning.Gpu(2, "RTX PRO 6000", "GPU-2", 112 << 30, 108 << 30, (12, 0)),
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
