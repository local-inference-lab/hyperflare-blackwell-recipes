# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for Gemma 4 NVFP4 routed GeGLU MoE loading and b12x execution."""

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.moe import PreparedMoE, geglu_moe_reference
from hyperflare_recipes.recipes.gemma4.weights import Gemma4WeightLoader, NVFP4ExpertsWeight
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.tuning import RecordedPreparationSession
from tests.recipes.test_gemma4 import _moe_26b_raw

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)


def _synthetic_gemma4_moe_config(
    *,
    hidden: int,
    inter: int,
    experts: int,
    top_k: int,
    compressed: bool = False,
) -> ModelConfig:
    raw = _moe_26b_raw(nvfp4=True)
    raw["text_config"].update(
        {
            "hidden_size": hidden,
            "intermediate_size": inter,
            "moe_intermediate_size": inter,
            "num_experts": experts,
            "top_k_experts": top_k,
            "vocab_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "max_position_embeddings": 4096,
            "layer_types": ["full_attention"],
        }
    )
    if compressed:
        raw["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "targets": ["re:.*experts\\.[0-9]+\\.(gate|up|down)_proj$"],
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                },
            },
            "ignore": ["lm_head", "*mlp*", "*router*", "*self_attn*"],
        }
    return ModelConfig.from_dict(raw)


def _write_expert_checkpoint(
    directory: Path,
    *,
    hidden: int,
    inter: int,
    experts: int,
    has_input_scales: bool,
    paired_fc1_scales: bool,
    compressed: bool = False,
    return_ref: bool = True,
) -> tuple[NVFP4ExpertsWeight | None, Path]:
    torch.manual_seed(17)
    gate_up_w = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    gate_up_s = (torch.rand((experts, 2 * inter, hidden // 16)) * 1.5 + 0.5).to(torch.float8_e4m3fn)
    gate_up_g = torch.full((experts, 2), 0.5, dtype=torch.float32)
    if paired_fc1_scales:
        gate_up_g[:, 1] = 0.25
    down_w = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8)
    down_s = (torch.rand((experts, hidden, inter // 16)) * 1.5 + 0.5).to(torch.float8_e4m3fn)
    down_g = torch.full((experts,), 0.25, dtype=torch.float32)

    w_suffix = "weight_packed" if compressed else "weight"
    g_suffix = "weight_global_scale" if compressed else "weight_scale_2"
    a_suffix = "input_global_scale" if compressed else "input_scale"
    stored_gate_up_g = gate_up_g.reciprocal() if compressed else gate_up_g
    stored_down_g = down_g.reciprocal() if compressed else down_g

    prefix = "model.language_model.layers.0"
    tensors = {}
    for expert in range(experts):
        tensors[f"{prefix}.experts.{expert}.gate_proj.{w_suffix}"] = gate_up_w[expert, :inter].contiguous()
        tensors[f"{prefix}.experts.{expert}.gate_proj.weight_scale"] = gate_up_s[expert, :inter].contiguous()
        tensors[f"{prefix}.experts.{expert}.gate_proj.{g_suffix}"] = stored_gate_up_g[expert, 0].reshape(1).contiguous()
        tensors[f"{prefix}.experts.{expert}.up_proj.{w_suffix}"] = gate_up_w[expert, inter:].contiguous()
        tensors[f"{prefix}.experts.{expert}.up_proj.weight_scale"] = gate_up_s[expert, inter:].contiguous()
        tensors[f"{prefix}.experts.{expert}.up_proj.{g_suffix}"] = stored_gate_up_g[expert, 1].reshape(1).contiguous()
        tensors[f"{prefix}.experts.{expert}.down_proj.{w_suffix}"] = down_w[expert].contiguous()
        tensors[f"{prefix}.experts.{expert}.down_proj.weight_scale"] = down_s[expert].contiguous()
        tensors[f"{prefix}.experts.{expert}.down_proj.{g_suffix}"] = stored_down_g[expert].reshape(1).contiguous()
        if has_input_scales:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"{prefix}.experts.{expert}.{proj}.{a_suffix}"] = torch.tensor([1.0], dtype=torch.float32)

    save_file(tensors, str(directory / "model.safetensors"))
    if not return_ref:
        return None, directory
    ref_weights = NVFP4ExpertsWeight(
        gate_up_weight=gate_up_w.cuda(),
        gate_up_scale=gate_up_s.cuda(),
        gate_up_scale_2=gate_up_g.cuda(),
        down_weight=down_w.cuda(),
        down_scale=down_s.cuda(),
        down_scale_2=down_g.cuda(),
    )
    return ref_weights, directory


def _slice_ref_weights(ref: NVFP4ExpertsWeight, *, inter: int, shard: TensorParallelShard) -> NVFP4ExpertsWeight:
    if shard.world_size == 1:
        return ref
    r0, r1 = shard.partition(inter, alignment=16)
    return NVFP4ExpertsWeight(
        gate_up_weight=torch.cat(
            [ref.gate_up_weight[:, r0:r1], ref.gate_up_weight[:, inter + r0 : inter + r1]], dim=1
        ).contiguous(),
        gate_up_scale=torch.cat(
            [ref.gate_up_scale[:, r0:r1], ref.gate_up_scale[:, inter + r0 : inter + r1]], dim=1
        ).contiguous(),
        gate_up_scale_2=ref.gate_up_scale_2,
        down_weight=ref.down_weight[:, :, r0 // 2 : r1 // 2].contiguous(),
        down_scale=ref.down_scale[:, :, r0 // 16 : r1 // 16].contiguous(),
        down_scale_2=ref.down_scale_2,
    )


def _run_prepared_moe(experts, config, *, hidden: int, num_experts: int, top_k: int, tokens: int = 4):
    device = torch.device("cuda")
    torch.manual_seed(99)
    residual = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    pre_norm = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    post_norm = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    router_scale = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    per_expert_scale = torch.linspace(0.75, 1.25, num_experts, dtype=torch.bfloat16, device=device)
    router_proj = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.1
    layer_weights = {
        "pre_feedforward_layernorm_2": pre_norm,
        "post_feedforward_layernorm_2": post_norm,
        "router_scale": router_scale,
        "per_expert_scale": per_expert_scale,
        "router_proj": router_proj,
        "experts": experts,
    }
    num_valid = torch.tensor([tokens], dtype=torch.int32, device=device)
    session = RecordedPreparationSession(
        device=device,
        checkpoint="test-gemma4-moe",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
        compile_workers=1,
    )
    moe = PreparedMoE(
        layer_weights,
        config,
        residual,
        num_valid,
        session=session,
        name="layer0.moe",
        workspace=None,
        examples={},
    ).functional(session=session)
    session.tune()

    eager_out = moe(residual, num_valid_tokens=num_valid)
    compiled = torch.compile(lambda x, nv: moe(x, num_valid_tokens=nv), fullgraph=True)
    compiled_out = compiled(residual, num_valid)

    # Capture and replay inside a CUDA graph to verify zero steady-state allocations.
    graph_in = residual.clone()
    graph_nv = num_valid.clone()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        compiled(graph_in, graph_nv)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        graph_out = compiled(graph_in, graph_nv)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, compiled_out, rtol=0, atol=0)
    return residual, pre_norm, post_norm, router_scale, per_expert_scale, router_proj, eager_out, compiled_out


@pytest.mark.parametrize(
    "inter,world_size",
    [
        pytest.param(128, 1, id="inter128-tp1"),
        pytest.param(704, 1, id="26b-inter704-tp1"),
        pytest.param(704, 2, id="26b-inter704-tp2-local352"),
    ],
)
def test_gemma4_weight_only_nvfp4_uses_b12x_w4a16_geglu_and_matches_reference(tmp_path, inter, world_size):
    from b12x.moe import fused_moe

    hidden, num_experts, top_k = 256, 4, 2
    shard = TensorParallelShard(0, world_size)
    config = _synthetic_gemma4_moe_config(hidden=hidden, inter=inter, experts=num_experts, top_k=top_k)
    ref_weights, snap = _write_expert_checkpoint(
        tmp_path,
        hidden=hidden,
        inter=inter,
        experts=num_experts,
        has_input_scales=False,
        paired_fc1_scales=False,
    )
    assert ref_weights is not None
    manifest = inspect_indexed_checkpoint(snap)
    with Gemma4WeightLoader(manifest, torch.device("cuda"), config=config, shard=shard) as loader:
        experts = loader._load_experts("model.language_model.layers.0")

    assert isinstance(experts, fused_moe.PreparedExperts)
    assert experts.plan.activation.mode is fused_moe.ActivationMode.A16
    assert experts.plan.activation.nonlinearity == "geglu"
    assert experts.plan.geometry.intermediate_size == inter // world_size

    residual, pre_norm, post_norm, router_scale, per_expert_scale, router_proj, eager_out, compiled_out = (
        _run_prepared_moe(experts, config, hidden=hidden, num_experts=num_experts, top_k=top_k)
    )
    shard_ref = _slice_ref_weights(ref_weights, inter=inter, shard=shard)
    ref = geglu_moe_reference(
        residual,
        pre_norm_weight=pre_norm,
        post_norm_weight=post_norm,
        router_scale=router_scale,
        per_expert_scale=per_expert_scale,
        router_proj_weight=router_proj,
        experts=shard_ref,
        top_k=top_k,
        eps=config.rms_norm_eps,
    )
    torch.testing.assert_close(eager_out, ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)


@pytest.mark.parametrize("compressed", [pytest.param(False, id="modelopt"), pytest.param(True, id="compressed-tensors")])
def test_gemma4_calibrated_nvfp4_swizzles_block_scales_with_paired_fc1_gains(tmp_path, compressed):
    from b12x.moe import fused_moe

    hidden, inter, num_experts, top_k = 256, 128, 8, 2
    config = _synthetic_gemma4_moe_config(
        hidden=hidden, inter=inter, experts=num_experts, top_k=top_k, compressed=compressed
    )
    ref_weights, snap = _write_expert_checkpoint(
        tmp_path,
        hidden=hidden,
        inter=inter,
        experts=num_experts,
        has_input_scales=True,
        paired_fc1_scales=True,
        compressed=compressed,
    )
    assert ref_weights is not None
    manifest = inspect_indexed_checkpoint(snap)
    with Gemma4WeightLoader(manifest, torch.device("cuda"), config=config, shard=TensorParallelShard(0, 1)) as loader:
        experts = loader._load_experts("model.language_model.layers.0")

    assert isinstance(experts, fused_moe.PreparedExperts)
    assert experts.plan.activation.mode is fused_moe.ActivationMode.A4
    assert experts.plan.activation.nonlinearity == "geglu"
    assert tuple(experts.w1_alphas.shape) == (num_experts, 2)

    residual, pre_norm, post_norm, router_scale, per_expert_scale, router_proj, eager_out, _ = _run_prepared_moe(
        experts, config, hidden=hidden, num_experts=num_experts, top_k=top_k
    )
    ref = geglu_moe_reference(
        residual,
        pre_norm_weight=pre_norm,
        post_norm_weight=post_norm,
        router_scale=router_scale,
        per_expert_scale=per_expert_scale,
        router_proj_weight=router_proj,
        experts=ref_weights,
        top_k=top_k,
        eps=config.rms_norm_eps,
    )
    cos = torch.nn.functional.cosine_similarity(eager_out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.97, f"expected swizzled A4 GeGLU cosine > 0.97, got {cos:.6f}"


def test_gemma4_weight_only_paired_scales_or_tp4_unaligned_preserves_exact_fallback(tmp_path):
    # Case 1: paired distinct FC1 weight scales must not be rescaled to force W4A16.
    paired_dir = tmp_path / "paired"
    paired_dir.mkdir()
    config_paired = _synthetic_gemma4_moe_config(hidden=256, inter=128, experts=4, top_k=2)
    _write_expert_checkpoint(
        paired_dir,
        hidden=256,
        inter=128,
        experts=4,
        has_input_scales=False,
        paired_fc1_scales=True,
        return_ref=False,
    )
    manifest = inspect_indexed_checkpoint(paired_dir)
    with Gemma4WeightLoader(manifest, torch.device("cuda"), config=config_paired, shard=TensorParallelShard(0, 1)) as loader:
        experts_paired = loader._load_experts("model.language_model.layers.0")
    assert isinstance(experts_paired, NVFP4ExpertsWeight)

    # Case 2: TP4 shard with local_inter=176 (2 * local_inter = 352, not divisible by 64).
    tp4_dir = tmp_path / "tp4"
    tp4_dir.mkdir()
    config_tp4 = _synthetic_gemma4_moe_config(hidden=256, inter=704, experts=4, top_k=2)
    _write_expert_checkpoint(
        tp4_dir,
        hidden=256,
        inter=704,
        experts=4,
        has_input_scales=False,
        paired_fc1_scales=False,
        return_ref=False,
    )
    manifest_tp4 = inspect_indexed_checkpoint(tp4_dir)
    with Gemma4WeightLoader(manifest_tp4, torch.device("cuda"), config=config_tp4, shard=TensorParallelShard(0, 4)) as loader:
        experts_tp4 = loader._load_experts("model.language_model.layers.0")
    assert isinstance(experts_tp4, NVFP4ExpertsWeight)


def _make_triton_bf16_experts(*, num_experts: int, hidden: int, inter: int, seed: int = 77):
    from hyperflare_recipes.recipes.gemma4.weights import BF16ExpertsWeight

    gen = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = torch.randn((num_experts, 2 * inter, hidden), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.1
    down = torch.randn((num_experts, hidden, inter), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.1
    return BF16ExpertsWeight(gate_up_proj=gate_up, down_proj=down)


def _run_triton_prepared_moe_with_poisoned_scratch(
    experts, config, *, hidden: int, num_experts: int, top_k: int, tokens: int, live_counts: tuple[int, ...],
    poison_scratch: bool = False, monkeypatch=None,
):
    from hyperflare_recipes.recipes.gemma4 import moe as gemma4_moe

    device = torch.device("cuda")
    torch.manual_seed(123 + tokens)
    residual = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    pre_norm = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    post_norm = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    router_scale = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    per_expert_scale = torch.linspace(0.75, 1.25, num_experts, dtype=torch.bfloat16, device=device)
    router_proj = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.1
    layer_weights = {
        "pre_feedforward_layernorm_2": pre_norm,
        "post_feedforward_layernorm_2": post_norm,
        "router_scale": router_scale,
        "per_expert_scale": per_expert_scale,
        "router_proj": router_proj,
        "experts": experts,
    }
    num_valid = torch.tensor([live_counts[0]], dtype=torch.int32, device=device)
    session = RecordedPreparationSession(
        device=device,
        checkpoint="test-gemma4-triton-moe",
        workload_schema="test",
        numerical_policy="test",
        autotune_effort="off",
        compile_workers=1,
    )
    moe = PreparedMoE(
        layer_weights,
        config,
        residual,
        num_valid,
        session=session,
        name=f"layer0.triton_moe_{tokens}",
        workspace=None,
        examples={},
    )
    assert moe.b12x_experts is None
    if tokens == 1:
        assert moe.bins == ()
    else:
        assert len(moe.bins) == 4
    moe.functional(session=session)
    session.tune()

    if poison_scratch and monkeypatch is not None:
        orig_bind = gemma4_moe.bind_scratch

        def poisoned_bind(layout, *, device):
            scratch = orig_bind(layout, device=device)
            for tensor in scratch.values():
                if tensor.is_floating_point():
                    tensor.fill_(123.5)
                else:
                    tensor.fill_(777)
            return scratch

        monkeypatch.setattr(gemma4_moe, "bind_scratch", poisoned_bind)

    from ignition.preparation.compilation import compile_forward

    # Wrap mutable input/count tensors so compile_forward runs with live inputs across replays.
    graph_in = residual.clone()
    graph_nv = torch.tensor([live_counts[0]], dtype=torch.int32, device=device)
    compiled_fn = compile_forward(lambda: moe(graph_in, num_valid_tokens=graph_nv))
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        compiled_fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        graph_out = compiled_fn()

    residual_alt = -residual + torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    ids_a = torch.topk(residual.float() @ router_proj.float().T, top_k, dim=-1).indices
    ids_b = torch.topk(residual_alt.float() @ router_proj.float().T, top_k, dim=-1).indices
    assert not torch.equal(ids_a, ids_b), "replay test requires two inputs with distinct expert routing"

    ref_cases = [
        (
            res,
            geglu_moe_reference(
                res,
                pre_norm_weight=pre_norm,
                post_norm_weight=post_norm,
                router_scale=router_scale,
                per_expert_scale=per_expert_scale,
                router_proj_weight=router_proj,
                experts=experts,
                top_k=top_k,
                eps=config.rms_norm_eps,
            ),
        )
        for res in (residual, residual_alt)
    ]

    for res, ref_full in ref_cases:
        for live in live_counts:
            nv = torch.tensor([live], dtype=torch.int32, device=device)
            eager_out = moe(res, num_valid_tokens=nv)
            graph_in.copy_(res)
            graph_nv.copy_(nv)
            compiled_out = compiled_fn().clone()
            graph.replay()
            torch.cuda.synchronize()

            # Single-token local GeGLU is deterministic; multi-token down_proj uses atomic_add.
            replay_tol = dict(rtol=0, atol=0) if tokens == 1 else dict(rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(compiled_out, eager_out, **replay_tol)
            torch.testing.assert_close(graph_out, compiled_out, **replay_tol)

            expected = torch.zeros_like(ref_full)
            if live > 0:
                expected[:live] = ref_full[:live]
            torch.testing.assert_close(eager_out, expected, rtol=2e-2, atol=2e-2)
            if live < tokens:
                torch.testing.assert_close(eager_out[live:], torch.zeros_like(eager_out[live:]), rtol=0, atol=0)
    graph.reset()


@pytest.mark.parametrize("kind", ["bf16", "nvfp4_fallback"])
@pytest.mark.parametrize("tokens,live_counts,poison", [
    pytest.param(1, (1, 0, 1), True, id="tokens1-live-and-inactive-poisoned"),
    pytest.param(4, (4, 3, 0, 4), True, id="tokens4-partial-poisoned"),
])
def test_gemma4_triton_prepared_moe_eager_inductor_and_cudagraph_cuda(
    tmp_path, monkeypatch, kind, tokens, live_counts, poison
):
    """Exercise PreparedMoE(...).functional() on Triton BF16 and NVFP4 fallback paths."""
    hidden, inter, num_experts, top_k = 256, 128, 8, 4
    config = _synthetic_gemma4_moe_config(hidden=hidden, inter=inter, experts=num_experts, top_k=top_k)
    if kind == "bf16":
        experts = _make_triton_bf16_experts(num_experts=num_experts, hidden=hidden, inter=inter)
    else:
        # Construct NVFP4ExpertsWeight directly to exercise the exact Triton NVFP4 fallback path.
        snap = tmp_path / f"nvfp4_fallback_{tokens}"
        snap.mkdir()
        ref_weights, _ = _write_expert_checkpoint(
            snap,
            hidden=hidden,
            inter=inter,
            experts=num_experts,
            has_input_scales=False,
            paired_fc1_scales=True,
            return_ref=True,
        )
        assert isinstance(ref_weights, NVFP4ExpertsWeight)
        experts = ref_weights

    _run_triton_prepared_moe_with_poisoned_scratch(
        experts,
        config,
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        tokens=tokens,
        live_counts=live_counts,
        poison_scratch=poison,
        monkeypatch=monkeypatch,
    )
