# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct packed-weight loading and graph replay for ordinary FP4 storage."""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


def checkpoint(path, tensors, layers):
    save_file(tensors, str(path / "weights.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors}}))
    (path / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers}}))
    return inspect_indexed_checkpoint(path)


@pytest.mark.parametrize("local,tokens", [(96, 1), (192, 7), (384, 128), (864, 4), (1728, 1), (384, 4096)])
@torch.no_grad()
def test_mxfp8_gate_up_conversion_and_compiled_mlp(local, tokens):
    from torch.multiprocessing.reductions import StorageWeakRef
    from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8, quantize_mxfp8_activation

    gen = torch.Generator().manual_seed(570)
    hidden, limit = 4096, .5
    original = (torch.randn(2 * local, hidden, generator=gen) * .03125).bfloat16()
    original[0].zero_()
    source = original.cuda()
    old_storage = StorageWeakRef(source.untyped_storage())
    packed = quantize_bf16_linear_as_mxfp8(source)
    del source
    assert old_storage.expired()
    decoded = decode_mxfp8(packed.weight.values.cpu(), packed.weight.scale_rows[0].view(torch.uint8).cpu())
    assert not decoded[0].any()
    assert (decoded - original.float()).norm() / original.float().norm() < .035
    down = (torch.randn(hidden, local, generator=gen) / local**.5).bfloat16()
    cpu = (torch.randn(tokens, hidden, generator=gen) * .5).bfloat16()
    x = cpu.cuda()
    scratch = MLPScratch.allocate(tokens, hidden, local, x.device)
    arena = ScratchArena(x.device)
    with RecordedPreparationSession(device=x.device, checkpoint="mxfp8-conversion",
            workload_schema="packed-swiglu", numerical_policy="auto") as session:
        session.register_scratch(arena)
        mlp = PreparedMLP(x, MLPWeights(packed, down.cuda()), scratch.gate_up, scratch.intermediate,
            scratch.output, session=session, name="mxfp8-mlp", workspace=arena,
            swiglu_limit=limit, round_silu=False, clamp_after_silu=True)
        session.tune(show_progress=False)
        compiled = compile_forward(lambda: mlp(x))
        compiled()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        for factor in (1, -.5):
            current = (cpu * factor).bfloat16()
            x.copy_(current)
            operand = current.float()
            if mlp.up_projection.plan.selection.config.mode == "quantized":
                operand = quantize_mxfp8_activation(operand)
            gate, up = (operand @ decoded.T).bfloat16().float().chunk(2, -1)
            intermediate = (torch.nn.functional.silu(gate).clamp(max=limit)
                            * up.clamp(-limit, limit)).bfloat16()
            expected = intermediate.float() @ down.float().T
            scratch.gate_up.fill_(float("nan"))
            scratch.intermediate.fill_(float("nan"))
            scratch.output.fill_(float("nan"))
            arena.tensor.fill_(0x7f)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            actual = scratch.output.float().cpu()
            assert torch.isfinite(actual).all()
            assert (actual - expected).norm() / expected.norm() < .025
        graph.reset()


def test_mxfp8_conversion_padding_and_nonfinite_weights():
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8

    weight = torch.ones((64, 288), device="cuda", dtype=torch.bfloat16)
    packed = quantize_bf16_linear_as_mxfp8(weight)
    assert (packed.in_features, packed.padded_in_features) == (288, 384)
    decoded = decode_mxfp8(packed.weight.values.cpu(), packed.weight.scale_rows[0].view(torch.uint8).cpu())
    torch.testing.assert_close(decoded[:, :288], weight.float().cpu(), atol=0, rtol=0)
    assert not decoded[:, 288:].any()
    weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite BF16 weights"):
        quantize_bf16_linear_as_mxfp8(weight)


def packed(rows, columns, fmt, generator):
    if fmt == "mxfp8":
        from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8

        w = (torch.randn((rows, columns), generator=generator) * 8).to(torch.float8_e4m3fn)
        s = torch.randint(121, 125, (rows, columns // 32), dtype=torch.uint8, generator=generator)
        return {"weight": w, "weight_scale": s}, decode_mxfp8(w, s)
    group = 32 if fmt == "mxfp4" else 16
    w = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
    if fmt == "mxfp4":
        s = torch.randint(121, 125, (rows, columns // group), dtype=torch.uint8, generator=generator)
    else:
        s = (torch.rand((rows, columns // group), generator=generator) * .02 + .01).to(torch.float8_e4m3fn)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    values = lut[torch.stack((w & 15, w >> 4), dim=-1).long()].flatten(-2)
    scales = torch.exp2(s.float() - 127) if fmt == "mxfp4" else s.float()
    tensors = {"weight": w, "weight_scale": s}
    if fmt != "mxfp4":
        tensors["weight_scale_2"] = torch.tensor(.5)
        scales = scales * .5
    return tensors, values * scales.repeat_interleave(group, dim=-1)


def mxfp4_activation(x):
    from hyperflare_recipes.reference.qwen38_quant import _FP4_VALUES

    groups = x.float().reshape(x.shape[0], -1, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.where(amax > 0, amax / 6, 1).log2().ceil().clamp(-127, 127))
    v = groups / scale
    z = v.abs()
    code = ((z > .25).int() + (z >= .75).int() + (z > 1.25).int() + (z >= 1.75).int()
            + (z > 2.5).int() + (z >= 3.5).int() + (z > 5).int())
    code |= torch.where((v < 0) & (code != 0), 8, 0)
    return (torch.tensor(_FP4_VALUES)[code] * scale).reshape(x.shape)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("rows", [1, 17, 128])
@pytest.mark.parametrize("fmt", ["nvfp4", "nvfp4_a4", "mxfp4"])
def test_ordinary_fp4_linear_graph(tmp_path, rows, fmt, native):
    from hyperflare_recipes.components.linear import QuantizedProjection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    gen = torch.Generator().manual_seed(871)
    tensors, weight = packed(256, 512, fmt, gen)
    algo, group = ("MXFP4", 32) if fmt == "mxfp4" else ("W4A16_NVFP4", 16)
    if fmt == "nvfp4_a4":
        algo = "NVFP4"
        tensors["input_scale"] = torch.tensor(.03125)
    manifest = checkpoint(tmp_path, {"proj." + name: t for name, t in tensors.items()},
                          {"proj": {"quant_algo": algo, "group_size": group}})
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        w = loader.load_linear("proj", rows=(128, 256), columns=(32, 320))
        assert loader._session.torch_copy_bytes == 0
    cpu = torch.randn(rows, 288, generator=gen).to(torch.bfloat16)
    x, out = cpu.cuda(), torch.empty((rows, 128), device="cuda", dtype=torch.bfloat16)
    with RecordedPreparationSession(device=x.device, checkpoint="fp4-linear", workload_schema="fp4-linear",
            numerical_policy="default", autotune_effort="off", native_dense_activations=native) as session:
        if native and fmt == "nvfp4":
            with pytest.raises(ValueError, match="activation global scale"):
                QuantizedProjection(x, w, out, session=session, name="linear", activation_mode="auto")
            return
        with pytest.raises(ValueError, match="output must not overlap bias"):
            QuantizedProjection(x, w, out, bias=out[0], session=session, name="aliased",
                                workspace=ScratchArena(x.device))
        arena = ScratchArena(x.device)
        session.register_scratch(arena)
        projection = QuantizedProjection(x, w, out, session=session, name="linear", activation_mode="auto",
                                         workspace=arena)
        session.tune(show_progress=False)
        if native:
            assert projection.activation_mode == "quantized"
            assert projection.plan.selection.config.mode == "quantized"
        if not projection.sm103:
            assert projection.plan.query.allow_bf16_atomic_reduction is True
        projection(x)
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            projection(x)
        for factor in (1, -.5):
            x.copy_(cpu * factor)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            source = mxfp4_activation(cpu * factor) if fmt == "mxfp4" else (cpu * factor).float()
            expected = source @ weight[128:256, 32:320].T
            if fmt == "nvfp4_a4":
                from hyperflare_recipes.reference.qwen38_quant import Nvfp4Projection, nvfp4_linear_reference

                stored = Nvfp4Projection(tensors["weight"][128:256, 16:160],
                    tensors["weight_scale"][128:256, 2:20], tensors["weight_scale_2"], tensors["input_scale"])
                expected = nvfp4_linear_reference(cpu * factor, stored)
            torch.testing.assert_close(out.float().cpu(), expected, rtol=.025, atol=.015)


@pytest.mark.parametrize("fmt,mode", [("nvfp4", "a16"), ("nvfp4", "a4"), ("mxfp4", "a8"), ("mxfp8", "a8")])
@pytest.mark.parametrize("compression", [None, "csf"])
def test_ordinary_fp4_experts_graph(tmp_path, monkeypatch, fmt, mode, compression):
    if fmt == "mxfp8" and compression is not None:
        pytest.skip("MXFP8 experts keep their uncompressed scales")
    from torch.multiprocessing.reductions import StorageWeakRef
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.reference.qwen38_quant import Nvfp4Projection, nvfp4_expert_reference, quantize_mxfp8_activation

    gen = torch.Generator().manual_seed(192)
    tensors, decoded, serialized = {}, [], []
    for expert in range(2):
        weights, stored = [], []
        for projection in ("gate_proj", "up_proj", "down_proj"):
            data, logical = packed(256, 256, fmt, gen)
            tensors.update({f"experts.{expert}.{projection}.{name}": t for name, t in data.items()})
            if mode == "a4":
                data["input_scale"] = torch.tensor(.03125)
                tensors[f"experts.{expert}.{projection}.input_scale"] = data["input_scale"]
            weights.append(logical)
            stored.append(data)
        decoded.append(weights)
        serialized.append(stored)
    manifest = checkpoint(tmp_path, tensors, {})
    scale_vectors = (torch.full((2,), .5), torch.full((2,), .5), torch.full((2,), 32.), torch.full((2,), 32.))
    buffers = None
    if compression is not None:
        shapes = ((2, 256, 16), (2, 256, 8)) if fmt == "nvfp4" else ((2, 8, 256), (2, 4, 256))
        dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
        buffers = tuple(torch.empty(shape, dtype=dtype, device="cuda") for shape in shapes)
    native_scales = []
    prepare_weights = fused_moe.prepare_weights

    def inspect_scales(*, plan, weights, scale_scratch=None, allocate=None, **kwargs):
        if fmt == "mxfp8":
            for expert in range(2):
                for projection, values, scales in (
                    ("up_proj", weights.w13[expert, :128], weights.w13_block_scales[expert, :128]),
                    ("gate_proj", weights.w13[expert, 128:], weights.w13_block_scales[expert, 128:]),
                    ("down_proj", weights.w2[expert], weights.w2_block_scales[expert]),
                ):
                    extent = (slice(None), slice(128, 256)) if projection == "down_proj" else (slice(128, 256), slice(None))
                    scale_extent = (slice(None), slice(4, 8)) if projection == "down_proj" else extent
                    name = f"experts.{expert}.{projection}"
                    assert torch.equal(values.cpu().view(torch.uint8), tensors[name + ".weight"][extent].view(torch.uint8))
                    assert torch.equal(scales.cpu(), tensors[name + ".weight_scale"][scale_extent])
        if compression is not None:
            native_scales.extend(StorageWeakRef(t.untyped_storage())
                                 for t in (weights.w13_block_scales, weights.w2_block_scales))
        return prepare_weights(plan=plan, weights=weights, scale_scratch=scale_scratch, allocate=allocate, **kwargs)

    monkeypatch.setattr(fused_moe, "prepare_weights", inspect_scales)
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        if fmt == "mxfp8":
            experts = loader.load_mxfp8_experts(("experts.0", "experts.1"), hidden_size=256, intermediate_size=256,
                                              intermediate_range=(128, 256))
        else:
            experts = loader.load_fp4_experts(("experts.0", "experts.1"), hidden_size=256, intermediate_size=256,
                intermediate_range=(128, 256), format=fmt, activation_mode=mode,
                scale_vectors=scale_vectors if mode == "a4" else None,
                scale_compression=compression, scale_scratch=buffers)
        assert loader._session.torch_copy_bytes == 0
    assert experts.plan.scale_compression == compression
    assert all(reference.expired() for reference in native_scales)
    cpu = (torch.randn(2, 256, generator=gen) * .1).to(torch.bfloat16)
    x, out = cpu.cuda(), torch.empty_like(cpu, device="cuda")
    ids = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    probabilities = torch.ones((2, 1), dtype=torch.float32, device="cuda")
    with PreparationSession(device=x.device, autotune=False, compile_workers=0) as session:
        operation = PreparedRoutedExperts(x, experts, ids, probabilities, out, session=session, name="moe")
        assert operation.plan.query.a4_prefill is False
        with pytest.raises(ValueError, match="a4_prefill differs from the prepared numerical contract"):
            fused_moe.bind(operation.plan, a=x, topk_ids=ids, topk_weights=probabilities,
                output=out, scratch=operation.scratch, a4_prefill=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        for order in ((0, 1), (1, 0)):
            ids.copy_(torch.tensor(order, dtype=torch.int32)[:, None])
            for buffer in buffers or ():
                buffer.view(torch.uint8).fill_(0x7f)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            expected = []
            for row, expert in enumerate(order):
                gate, up, down = decoded[expert]
                source = cpu[row:row + 1].float()
                if mode == "a4":
                    projections = []
                    for index, data in enumerate(serialized[expert]):
                        w, sf = data["weight"], data["weight_scale"]
                        w, sf = (w[:, 64:128], sf[:, 8:16]) if index == 2 else (w[128:256], sf[128:256])
                        projections.append(Nvfp4Projection(w, sf, data["weight_scale_2"], data["input_scale"]))
                    result = nvfp4_expert_reference(source, *projections).down
                else:
                    if mode == "a8":
                        source = quantize_mxfp8_activation(source)
                    hidden = (torch.nn.functional.silu(source @ gate[128:256].T) * (source @ up[128:256].T)).to(torch.bfloat16).float()
                    if mode == "a8":
                        hidden = quantize_mxfp8_activation(hidden)
                    result = hidden @ down[:, 128:256].T
                expected.append(result)
            expected = torch.cat(expected)
            relative = torch.linalg.vector_norm(out.float().cpu() - expected) / torch.linalg.vector_norm(expected)
            assert relative < .035, float(relative)


@pytest.mark.parametrize("tokens", [1, 7, 33])
@torch.no_grad()
def test_mxfp8_experts_match_a_reference_at_glm_geometry_with_swiglu_limit(tmp_path, tokens):
    """GLM's draft layer: hidden 4096, one TP4 shard of the 2048-wide experts, top-2 routing, limit 10."""
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8, quantize_mxfp8_activation

    hidden, intermediate, first, last, limit, count = 4096, 2048, 1536, 2048, 10., 4
    gen = torch.Generator().manual_seed(4096)
    tensors, decoded = {}, []
    for expert in range(count):
        projections = {}
        for projection, shape in (("gate_proj", (intermediate, hidden)), ("up_proj", (intermediate, hidden)),
                                  ("down_proj", (hidden, intermediate))):
            weight = (torch.randn(shape, generator=gen) * 8).to(torch.float8_e4m3fn)
            scale = torch.randint(119, 122, (shape[0], shape[1] // 32), dtype=torch.uint8, generator=gen)
            tensors[f"experts.{expert}.{projection}.weight"] = weight
            tensors[f"experts.{expert}.{projection}.weight_scale"] = scale
            projections[projection] = decode_mxfp8(weight, scale)
        decoded.append(projections)
    manifest = checkpoint(tmp_path, tensors, {})
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        experts = loader.load_mxfp8_experts(tuple(f"experts.{i}" for i in range(count)), hidden_size=hidden,
            intermediate_size=intermediate, intermediate_range=(first, last), swiglu_limit=limit)
        assert loader._session.torch_copy_bytes == 0
    assert experts.plan.activation.mode == "a8" and experts.plan.activation.swiglu_limit == limit
    cpu = torch.randn(tokens, hidden, generator=gen).bfloat16()
    ids = (torch.arange(tokens * 2, dtype=torch.int32).reshape(tokens, 2) + tokens) % count
    routes = torch.softmax(torch.randn(tokens, 2, generator=gen), -1)
    x, out = cpu.cuda(), torch.empty_like(cpu, device="cuda")

    def reference(clamp):
        result = torch.zeros(tokens, hidden)
        reached = 0
        for row in range(tokens):
            source = quantize_mxfp8_activation(cpu[row:row + 1].float())
            for choice in range(2):
                weights = decoded[int(ids[row, choice])]
                gate, up = source @ weights["gate_proj"][first:last].T, source @ weights["up_proj"][first:last].T
                reached += int(((gate > limit) | (up.abs() > limit)).sum())
                if clamp:
                    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
                activation = quantize_mxfp8_activation((torch.nn.functional.silu(gate) * up).bfloat16().float())
                result[row] += (activation @ weights["down_proj"][:, first:last].T)[0] * routes[row, choice]
        return result, reached

    expected, reached = reference(True)
    unclamped, _ = reference(False)
    assert reached, "no activation reaches the limit, so the test would not notice its absence"
    assert torch.linalg.vector_norm(unclamped - expected) / torch.linalg.vector_norm(expected) > .1
    with PreparationSession(device=x.device, autotune=False, compile_workers=0) as session:
        operation = PreparedRoutedExperts(x, experts, ids.cuda(), routes.cuda(), out, session=session, name="moe")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    relative = torch.linalg.vector_norm(out.float().cpu() - expected) / torch.linalg.vector_norm(expected)
    assert relative < .035, float(relative)


@pytest.mark.parametrize("local", [96, 192, 384])
@pytest.mark.parametrize("tokens", [1, 7, 128])
@pytest.mark.parametrize("compression", [None, "csf"])
@torch.no_grad()
def test_bf16_experts_convert_to_nvfp4_w4a16(tmp_path, monkeypatch, local, tokens, compression):
    from torch.multiprocessing.reductions import StorageWeakRef
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.w4a16.host import unswizzle_block_scale
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    gen = torch.Generator().manual_seed(501)
    count, hidden, intermediate, topk, limit = 4, 256, 1536, 2, .5
    tensors = {}
    for name, scale in (("up", .125), ("gate", .5), ("down", .0625)):
        shape = (count, hidden, intermediate) if name == "down" else (count, intermediate, hidden)
        value = (torch.randn(shape, generator=gen) * scale).bfloat16()
        value[0].zero_()
        tensors[f"moe.{name}_proj.weight"] = value
    manifest = checkpoint(tmp_path, tensors, {})
    decoded = {}
    prepare_weights = fused_moe.prepare_weights
    native_scales = []
    padded = (local + 127) // 128 * 128
    buffers = None if compression is None else tuple(
        torch.empty(shape, dtype=torch.float8_e4m3fn, device="cuda")
        for shape in ((count, 2 * padded, hidden // 16), (count, hidden, padded // 16)))

    def inspect_quantized(*, plan, weights, scale_scratch=None, allocate=None, **kwargs):
        assert plan.activation.mode is fused_moe.ActivationMode.A16
        assert plan.scale_compression == compression
        assert weights.input_scale is None and weights.intermediate_scale is None
        if compression is not None:
            native_scales.extend(StorageWeakRef(t.untyped_storage())
                                 for t in (weights.w13_block_scales, weights.w2_block_scales))
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
        for name, packed_weights, blocks, gains in (
            ("up_gate", weights.w13, weights.w13_block_scales, weights.w13_global_scales),
            ("down", weights.w2, weights.w2_block_scales, weights.w2_global_scales),
        ):
            packed_weights, blocks, gains = packed_weights.cpu(), blocks.cpu(), gains.cpu()
            assert (torch.isfinite(gains) & (gains > 0)).all()
            rows, columns = packed_weights.shape[1], packed_weights.shape[2] * 2
            scales = torch.stack([unswizzle_block_scale(blocks[e], rows, columns // 16) for e in range(count)])
            values = lut[torch.stack((packed_weights & 15, packed_weights >> 4), -1).long()].flatten(-2)
            decoded[name] = values * scales.repeat_interleave(16, -1) * gains[:, None, None]
            assert not decoded[name][0].any()
        return prepare_weights(plan=plan, weights=weights, scale_scratch=scale_scratch, allocate=allocate, **kwargs)

    monkeypatch.setattr(fused_moe, "prepare_weights", inspect_quantized)
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        experts = loader.load_bf16_experts_as_nvfp4("moe", num_experts=count, hidden_size=hidden,
            intermediate_size=intermediate, intermediate_range=(local, 2 * local),
            swiglu_limit=limit, swiglu_clamp_after_silu=True,
            scale_compression=compression, scale_scratch=buffers)
        assert loader._session.torch_copy_bytes == 0
    assert all(reference.expired() for reference in native_scales)
    assert experts.intermediate_size == padded
    up, gate = decoded["up_gate"].chunk(2, 1)
    down = decoded["down"]
    assert not up[:, local:].any() and not gate[:, local:].any() and not down[:, :, local:].any()
    for name, quantized in (("up", up[:, :local]), ("gate", gate[:, :local]), ("down", down[:, :, :local])):
        original = tensors[f"moe.{name}_proj.weight"].float()
        original = original[:, :, local:2 * local] if name == "down" else original[:, local:2 * local]
        assert (quantized - original).norm() / original.norm() < .12

    cpu = (torch.randn(tokens, hidden, generator=gen) * .5).bfloat16()
    x, output = cpu.cuda(), torch.empty_like(cpu, device="cuda")
    ids = (torch.arange(tokens * topk, dtype=torch.int32).reshape(tokens, topk) % count).cuda()
    routes = torch.randn(tokens, topk, generator=gen).softmax(-1).cuda()
    arena = ScratchArena(x.device)
    with PreparationSession(device=x.device, autotune=False, compile_workers=0) as session:
        operation = PreparedRoutedExperts(x, experts, ids, routes, output, session=session,
                                          name="converted-experts", workspace=arena)
        session.freeze()
        arena.finalize()
        arena.freeze()
        compiled = compile_forward(operation)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        for shift in (0, 1):
            ids.add_(shift).remainder_(count)
            expected = torch.zeros_like(cpu, dtype=torch.float32)
            for expert in range(count):
                rows, choices = (ids.cpu() == expert).nonzero(as_tuple=True)
                if not rows.numel():
                    continue
                g = cpu[rows].float() @ gate[expert].T
                u = cpu[rows].float() @ up[expert].T
                activation = (torch.nn.functional.silu(g).clamp(max=limit) * u.clamp(-limit, limit)).bfloat16()
                expected[rows] += (activation.float() @ down[expert].T) * routes.cpu()[rows, choices, None]
            output.fill_(float("nan"))
            arena.tensor.fill_(0x7f)
            for buffer in buffers or ():
                buffer.view(torch.uint8).fill_(0x7f)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            actual = output.float().cpu()
            assert torch.isfinite(actual).all()
            assert (actual - expected).norm() / expected.norm() < .025
        graph.reset()


def ggml_blocks(rows, columns, codec):
    from b12x._lib.quant.block_codec import block_codec
    spec = block_codec(codec)
    raw = torch.randint(0, 256, (rows, columns // spec.block_weights, spec.block_bytes), dtype=torch.uint8)
    raw[..., :2] = torch.full((rows, columns // spec.block_weights, 1), .003, dtype=torch.float16).view(torch.uint8)
    entry = dict(quant_algo=codec.upper(), group_size=spec.block_weights,
                 block_payload_bytes=spec.block_bytes, packing="ggml")
    return raw, entry


@pytest.mark.parametrize("codec", ["iq2_xxs", "q8_0"])
@pytest.mark.parametrize("rows", [1, 17])
def test_ggml_projection_fusion_and_sharding_graph(tmp_path, codec, rows):
    from importlib import import_module
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.linear import QuantizedProjection
    from ignition.preparation.scratch import ScratchArena

    torch.manual_seed(72)
    tensors, entries, decoded = {}, {}, []
    for name in ("q", "k"):
        raw, entries[name] = ggml_blocks(256, 768, codec)
        tensors[name + ".weight"] = raw
        decoded.append(import_module(f"b12x.testing.{codec}_reference").dequantize_blocks(raw)[8:136, 256:512])
    manifest = checkpoint(tmp_path, tensors, entries)
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        weight = loader.load_linear_group(("q", "k"), row_ranges=((8, 136), (8, 136)), column_range=(256, 512))
        assert loader._session.torch_copy_bytes == 0
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(rows, 256, device="cuda", dtype=torch.bfloat16)
    with PreparationSession(device=x.device, autotune=False, compile_workers=1) as session:
        projection = QuantizedProjection(x, weight, out, session=session, name="blocks",
                                         activation_mode="auto", workspace=ScratchArena(x.device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projection(x)
        for _ in range(2):
            x.normal_()
            expected = x.float().cpu() @ torch.cat(decoded).bfloat16().float().T
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            torch.testing.assert_close(out.float().cpu(), expected, rtol=.015, atol=.025)
        graph.reset()


@pytest.mark.parametrize("rows", [1, 8])
def test_native_mxfp8_dense_graph(rows):
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8, quantize_mxfp8_activation

    gen = torch.Generator().manual_seed(195)
    weight = quantize_bf16_linear_as_mxfp8(
        (torch.randn(256, 512, generator=gen) * .03125).bfloat16().cuda())
    decoded = decode_mxfp8(weight.weight.values.cpu(), weight.weight.scale_rows[0].view(torch.uint8).cpu())
    cpu = torch.randn(rows, 512, generator=gen).bfloat16()
    source = cpu.cuda()
    output = torch.empty(rows, 256, device="cuda", dtype=torch.bfloat16)
    with RecordedPreparationSession(device=source.device, checkpoint="native-mxfp8",
            workload_schema="dense", numerical_policy="default", autotune_effort="off",
            native_dense_activations=True) as session:
        arena = ScratchArena(source.device)
        session.register_scratch(arena)
        projection = QuantizedProjection(source, weight, output, session=session, name="dense",
                                         activation_mode="auto", workspace=arena)
        session.tune(show_progress=False)
        assert projection.activation_mode == "quantized"
        assert projection.plan.selection.config.mode == "quantized"
        assert session.tuning_report["native_dense_activations"] is True
        projection(source)
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            projection(source)
        for factor in (1, -.5):
            source.copy_(cpu * factor)
            expected = quantize_mxfp8_activation((cpu * factor).float()) @ decoded.T
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            torch.testing.assert_close(output.float().cpu(), expected, rtol=.025, atol=.015)
        graph.reset()


@pytest.mark.parametrize("rows", [1, 8, 16, 32])
@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_nvfp4_grouped_mlp_layout_and_mutable_replay(tmp_path, rows, native):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.reference.qwen38_quant import Nvfp4Projection, nvfp4_linear_reference

    gen = torch.Generator().manual_seed(871)
    tensors, parts = {}, []
    for part in ("gate", "up"):
        stored, _ = packed(256, 512, "nvfp4", gen)
        stored["input_scale"] = torch.tensor(.03125)
        parts.append(stored)
        tensors.update({part + "." + name: value for name, value in stored.items()})
    manifest = checkpoint(tmp_path, tensors,
        {part: {"quant_algo": "NVFP4", "group_size": 16} for part in ("gate", "up")})
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        weight = loader.load_linear_group(("gate", "up"))
    assert torch.equal(weight.values.cpu(), torch.cat([part["weight"] for part in parts]))
    scales = torch.cat([part["weight_scale"] for part in parts]).cuda()
    from b12x.gemm.blockscaled._a16 import scale_storage

    assert torch.equal(scale_storage(weight.scale_mma, 512, 512, 16),
                       swizzle_block_scale(scales).view(torch.uint8).flatten())
    cpu = (torch.randn(rows, 512, generator=gen) * .5).bfloat16()
    down = (torch.randn(512, 256, generator=gen) / 16).bfloat16()
    x = cpu.cuda()
    scratch = MLPScratch.allocate(rows, 512, 256, x.device)
    arena = ScratchArena(x.device)
    with RecordedPreparationSession(device=x.device, checkpoint="nvfp4-grouped-mlp",
            workload_schema="packed-swiglu", numerical_policy="auto", autotune_effort="off",
            native_dense_activations=native) as session:
        session.register_scratch(arena)
        mlp = PreparedMLP(x, MLPWeights(weight, down.cuda()), scratch.gate_up, scratch.intermediate,
                          scratch.output, session=session, name="mlp", workspace=arena)
        session.tune(show_progress=False)
        mlp(x)
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            mlp(x)
        for factor in (1, -.5):
            current = (cpu * factor).bfloat16()
            x.copy_(current)
            references = []
            for part in parts:
                stored = Nvfp4Projection(part["weight"], part["weight_scale"], part["weight_scale_2"],
                    part["input_scale"] if mlp.up_projection.plan.selection.config.mode == "quantized" else None)
                references.append(nvfp4_linear_reference(current, stored).bfloat16())
            gate, up = references
            intermediate = (torch.nn.functional.silu(gate.float()).bfloat16() * up).bfloat16()
            expected = intermediate.float() @ down.float().T
            scratch.gate_up.fill_(float("nan"))
            scratch.intermediate.fill_(float("nan"))
            scratch.output.fill_(float("nan"))
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            torch.testing.assert_close(scratch.gate_up.float().cpu(), torch.cat(references, -1).float(),
                                       rtol=.025, atol=.015)
            actual = scratch.output.float().cpu()
            assert torch.isfinite(actual).all()
            assert (actual - expected).norm() / expected.norm() < .025
        graph.reset()


@pytest.mark.parametrize("difference", ["weight_scale_2", "input_scale"])
def test_mixed_nvfp4_group_preserves_unequal_calibration(tmp_path, difference):
    from hyperflare_recipes.components.weights import GroupedLinearWeights

    gen = torch.Generator().manual_seed(871)
    tensors = {}
    for part in ("gate", "up"):
        stored, _ = packed(128, 256, "nvfp4", gen)
        stored["input_scale"] = torch.tensor(.03125)
        if part == "up":
            stored[difference] *= 2
        tensors.update({part + "." + name: value for name, value in stored.items()})
    manifest = checkpoint(tmp_path, tensors,
        {part: {"quant_algo": "NVFP4", "group_size": 16} for part in ("gate", "up")})
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        with pytest.raises(ValueError, match="identical weight and activation calibration"):
            loader.load_linear_group(("gate", "up"))
        result = loader.load_mixed_linear_group(("gate", "up"))
    assert isinstance(result, GroupedLinearWeights)
    assert result.widths == (128, 128)
    for name, part in zip(("gate", "up"), result.parts, strict=True):
        assert torch.equal(part.values.cpu(), tensors[name + ".weight"])
        assert torch.equal(part.global_scale.cpu(), tensors[name + ".weight_scale_2"])
        assert torch.equal(part.activation_global_scale.cpu(), tensors[name + ".input_scale"].reciprocal())


@torch.no_grad()
def test_native_mxfp8_weight_scale_inv_linear_and_experts_cuda(tmp_path):
    """Native HF quant_method='mxfp8' with weight_scale_inv loads linears (retain_scale_rows=False/True) and experts."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.parameters import mxfp8_linear_bytes
    from hyperflare_recipes.reference.qwen38_quant import quantize_mxfp8_activation
    from ignition.preparation.persistent import allocated_tensor_bytes
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    gen = torch.Generator().manual_seed(749)
    tensors: dict[str, torch.Tensor] = {}

    # Two linear projections with weight_scale_inv (concatenated 256 x 256) + one excluded BF16 projection.
    proj_a_data, proj_a_ref = packed(128, 256, "mxfp8", gen)
    proj_b_data, proj_b_ref = packed(128, 256, "mxfp8", gen)
    for prefix, data in (("proj_a", proj_a_data), ("proj_b", proj_b_data)):
        tensors[f"{prefix}.weight"] = data["weight"]
        tensors[f"{prefix}.weight_scale_inv"] = data["weight_scale"]
    plain_ref = (torch.randn((64, 256), generator=gen) * 0.25).to(torch.bfloat16)
    tensors["plain_proj.weight"] = plain_ref

    # Two routed MXFP8 experts using weight_scale_inv.
    expert_refs: list[list[torch.Tensor]] = []
    for expert in range(2):
        ref_parts = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            data, logical = packed(256, 256, "mxfp8", gen)
            tensors[f"experts.{expert}.{proj}.weight"] = data["weight"]
            tensors[f"experts.{expert}.{proj}.weight_scale_inv"] = data["weight_scale"]
            ref_parts.append(logical)
        expert_refs.append(ref_parts)

    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors},
    }))
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "mxfp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
            "modules_to_not_convert": ["plain_proj"],
        },
    }))
    manifest = inspect_indexed_checkpoint(tmp_path)

    device = torch.device("cuda:0")
    with DirectWeightLoader(manifest, device) as loader:
        assert loader.linear_format("plain_proj") == "bfloat16"
        assert loader.linear_format("proj_a") == "mxfp8"
        plain = loader.load_linear("plain_proj")
        assert torch.equal(plain.cpu(), plain_ref)

        before_keep = allocated_tensor_bytes(device)
        packed_keep = loader.load_linear_group(("proj_a", "proj_b"), retain_scale_rows=True)
        keep_bytes = allocated_tensor_bytes(device) - before_keep

        before_drop = allocated_tensor_bytes(device)
        packed_drop = loader.load_linear_group(("proj_a", "proj_b"), retain_scale_rows=False)
        drop_bytes = allocated_tensor_bytes(device) - before_drop

        experts = loader.load_mxfp8_experts(
            ("experts.0", "experts.1"),
            hidden_size=256,
            intermediate_size=256,
            intermediate_range=(128, 256),
        )
        assert loader._session.torch_copy_bytes == 0

    assert packed_keep.weight.scale_rows is not None
    assert packed_drop.weight.scale_rows is None
    assert keep_bytes == mxfp8_linear_bytes(256, 256, retain_scale_rows=True)
    assert drop_bytes == mxfp8_linear_bytes(256, 256, retain_scale_rows=False)
    assert keep_bytes - drop_bytes == 256 * (256 // 32)

    # Verify QuantizedProjection CUDA graph parity for retain_scale_rows=False.
    cpu_x = (torch.randn(17, 256, generator=gen) * 0.5).to(torch.bfloat16)
    x = cpu_x.to(device)
    out = torch.empty((17, 256), device=device, dtype=torch.bfloat16)
    expected_linear = quantize_mxfp8_activation(cpu_x.float()) @ torch.cat((proj_a_ref, proj_b_ref), dim=0).T
    with RecordedPreparationSession(
        device=device,
        checkpoint="native-mxfp8-linear",
        workload_schema="native-mxfp8-linear",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        proj = QuantizedProjection(x, packed_drop, out, session=session, name="mxfp8_drop", workspace=arena)
        session.tune(show_progress=False)
        proj(x)
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            proj(x)
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        rel = torch.linalg.vector_norm(out.float().cpu() - expected_linear) / torch.linalg.vector_norm(expected_linear)
        assert rel < 0.025, float(rel)
        graph.reset()

    # Verify PreparedRoutedExperts CUDA graph parity for weight_scale_inv MXFP8 experts.
    moe_cpu = (torch.randn(2, 256, generator=gen) * 0.1).to(torch.bfloat16)
    moe_x, moe_out = moe_cpu.to(device), torch.empty((2, 256), device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    probs = torch.ones((2, 1), dtype=torch.float32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        op = PreparedRoutedExperts(moe_x, experts, ids, probs, moe_out, session=session, name="native_mxfp8_moe")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        expected_rows = []
        for row, expert in enumerate((0, 1)):
            gate, up, down = expert_refs[expert]
            src = quantize_mxfp8_activation(moe_cpu[row : row + 1].float())
            mid = (torch.nn.functional.silu(src @ gate[128:256].T) * (src @ up[128:256].T)).to(torch.bfloat16).float()
            expected_rows.append(quantize_mxfp8_activation(mid) @ down[:, 128:256].T)
        expected_moe = torch.cat(expected_rows, dim=0)
        rel_moe = torch.linalg.vector_norm(moe_out.float().cpu() - expected_moe) / torch.linalg.vector_norm(expected_moe)
        assert rel_moe < 0.035, float(rel_moe)
        graph.reset()


@pytest.mark.parametrize("local", [256, 208])
@torch.no_grad()
def test_bf16_experts_batched_matches_single_expert_and_counts_flushes(tmp_path, monkeypatch, local):
    from b12x.moe import fused_moe
    from hyperflare_recipes.components import weights as weights_mod

    gen = torch.Generator().manual_seed(911 + local)
    count, hidden, intermediate = 20, 256, 512
    tensors = {}
    for name, scale in (("up", .125), ("gate", .5), ("down", .0625)):
        shape = (count, hidden, intermediate) if name == "down" else (count, intermediate, hidden)
        value = (torch.randn(shape, generator=gen) * scale).bfloat16()
        value[0].zero_()
        tensors[f"moe.{name}_proj.weight"] = value
    manifest = checkpoint(tmp_path, tensors, {})

    captured = []
    real_prepare = fused_moe.prepare_weights

    def record_prepare(*, plan, weights, scale_scratch=None, allocate=None, **kwargs):
        captured.append((
            weights.w13.cpu().clone(),
            weights.w13_block_scales.view(torch.uint8).cpu().clone(),
            weights.w13_global_scales.cpu().clone(),
            weights.w2.cpu().clone(),
            weights.w2_block_scales.view(torch.uint8).cpu().clone(),
            weights.w2_global_scales.cpu().clone(),
        ))
        return real_prepare(plan=plan, weights=weights, scale_scratch=scale_scratch, allocate=allocate, **kwargs)

    monkeypatch.setattr(fused_moe, "prepare_weights", record_prepare)

    with DirectWeightLoader(manifest, "cuda:0") as loader:
        flushes = 0
        real_flush = loader._session.flush

        def counted_flush():
            nonlocal flushes
            flushes += 1
            return real_flush()

        monkeypatch.setattr(loader._session, "flush", counted_flush)
        loader.load_bf16_experts_as_nvfp4(
            "moe",
            num_experts=count,
            hidden_size=hidden,
            intermediate_size=intermediate,
            intermediate_range=(0, local),
        )
        assert flushes == 2
        assert loader._session.torch_copy_bytes == 0

    monkeypatch.setattr(weights_mod, "_bf16_nvfp4_stage_batch_size", lambda *a, **kw: 1)
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        loader.load_bf16_experts_as_nvfp4(
            "moe",
            num_experts=count,
            hidden_size=hidden,
            intermediate_size=intermediate,
            intermediate_range=(0, local),
        )

    assert len(captured) == 2
    for batched, single in zip(captured[0], captured[1], strict=True):
        assert torch.equal(batched, single)


@pytest.mark.parametrize("bad_proj", ["up", "down"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@torch.no_grad()
def test_bf16_experts_batched_rejects_nonfinite_weights(tmp_path, bad_proj, bad_value):
    gen = torch.Generator().manual_seed(912)
    count, hidden, intermediate = 20, 256, 256
    tensors = {}
    for name in ("up", "gate", "down"):
        shape = (count, hidden, intermediate) if name == "down" else (count, intermediate, hidden)
        tensors[f"moe.{name}_proj.weight"] = (torch.randn(shape, generator=gen) * .125).bfloat16()
    tensors[f"moe.{bad_proj}_proj.weight"][17, 0, 0] = bad_value
    manifest = checkpoint(tmp_path, tensors, {})
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        with pytest.raises(ValueError, match="moe: expert 17 contains nonfinite BF16 weights"):
            loader.load_bf16_experts_as_nvfp4(
                "moe",
                num_experts=count,
                hidden_size=hidden,
                intermediate_size=intermediate,
            )


@torch.no_grad()
def test_glm54_per_expert_bf16_as_nvfp4_batched_parity_and_nonfinite(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from b12x.moe import fused_moe
    from hyperflare_recipes.components import weights as weights_mod
    from hyperflare_recipes.recipes.glm54.weights import Glm54WeightLoader

    gen = torch.Generator().manual_seed(913)
    count, hidden, intermediate, local = 20, 256, 256, 208
    tensors = {}
    for e in range(count):
        for name, scale in (("up_proj", .125), ("gate_proj", .5), ("down_proj", .0625)):
            shape = (hidden, intermediate) if name == "down_proj" else (intermediate, hidden)
            value = (torch.randn(shape, generator=gen) * scale).bfloat16()
            if e == 0:
                value.zero_()
            tensors[f"moe.{e}.{name}.weight"] = value
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    manifest = checkpoint(clean_dir, tensors, {})

    captured = []
    real_prepare = fused_moe.prepare_weights

    def record_prepare(*, plan, weights, scale_scratch=None, allocate=None, **kwargs):
        captured.append((
            weights.w13.cpu().clone(),
            weights.w13_block_scales.view(torch.uint8).cpu().clone(),
            weights.w13_global_scales.cpu().clone(),
            weights.w2.cpu().clone(),
            weights.w2_block_scales.view(torch.uint8).cpu().clone(),
            weights.w2_global_scales.cpu().clone(),
        ))
        return real_prepare(plan=plan, weights=weights, scale_scratch=scale_scratch, allocate=allocate, **kwargs)

    monkeypatch.setattr(fused_moe, "prepare_weights", record_prepare)
    fake_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            hidden_size=hidden,
            moe_intermediate_size=intermediate,
            n_routed_experts=count,
        )
    )

    with DirectWeightLoader(manifest, "cuda:0") as loader:
        loader.config = fake_cfg
        loader.compress_expert_scales = False
        flushes = 0
        real_flush = loader._session.flush

        def counted_flush():
            nonlocal flushes
            flushes += 1
            return real_flush()

        monkeypatch.setattr(loader._session, "flush", counted_flush)
        Glm54WeightLoader._load_per_expert_bf16_as_nvfp4(
            loader,
            "moe",
            ids=tuple(range(count)),
            intermediate_range=(0, local),
            scale_scratch=None,
        )
        assert flushes == 2
        assert loader._session.torch_copy_bytes == 0

    monkeypatch.setattr(weights_mod, "_bf16_nvfp4_stage_batch_size", lambda *a, **kw: 1)
    with DirectWeightLoader(manifest, "cuda:0") as loader:
        loader.config = fake_cfg
        loader.compress_expert_scales = False
        Glm54WeightLoader._load_per_expert_bf16_as_nvfp4(
            loader,
            "moe",
            ids=tuple(range(count)),
            intermediate_range=(0, local),
            scale_scratch=None,
        )

    assert len(captured) == 2
    for batched, single in zip(captured[0], captured[1], strict=True):
        assert torch.equal(batched, single)

    bad_tensors = {k: v.clone() for k, v in tensors.items()}
    bad_tensors["moe.17.gate_proj.weight"][0, 0] = float("nan")
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad_manifest = checkpoint(bad_dir, bad_tensors, {})
    with DirectWeightLoader(bad_manifest, "cuda:0") as loader:
        loader.config = fake_cfg
        loader.compress_expert_scales = False
        with pytest.raises(ValueError, match="moe.17: contains nonfinite BF16 weights"):
            Glm54WeightLoader._load_per_expert_bf16_as_nvfp4(
                loader,
                "moe",
                ids=tuple(range(count)),
                intermediate_range=(0, local),
                scale_scratch=None,
            )
