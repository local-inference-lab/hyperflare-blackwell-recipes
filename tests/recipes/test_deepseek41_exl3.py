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
            in_features=2 * o_rank,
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
