# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM KDA decode projection partitions, BF16 boundaries and SM120 compilation."""

import json
import os
import subprocess
import sys

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.recipes.glm53.kda_projections import (
    DecodeGates, _gate_inputs, _gate_outputs, decode_fusion_max_rows,
    decode_projection_weights, should_fuse_decode_projections,
)
from hyperflare_recipes.recipes.glm53.weight_gather import _mxfp8_from_parts, full_kda_template
from hyperflare_recipes.recipes.glm53.weights import GlmWeightLoader, LayerWeights, TEXT_PREFIX
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration


def test_decode_gates_preserve_checkpoint_partitions_and_manifest(tmp_path):
    from tests.components.test_weight_destinations import CopySession

    config = {
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"first_k_dense_replace": 3},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    loader = GlmWeightLoader(IndexedCheckpoint(tmp_path, {}, ()), "cpu", shard=TensorParallelShard(3, 4))
    loader._session = CopySession()
    prefix = f"{TEXT_PREFIX}.layers.0.self_attn."
    for i, (key, rows, cols) in enumerate((
        ("q_proj", 8192, 4096), ("k_proj", 8192, 4096), ("v_proj", 8192, 4096),
        ("b_proj", 64, 4096), ("f_a_proj", 128, 4096), ("g_a_proj", 128, 4096),
        ("f_b_proj", 8192, 128), ("g_b_proj", 8192, 128), ("o_proj", 4096, 8192),
    )):
        values = (torch.arange(rows) % 113 + i * 128).bfloat16()
        loader._sources[prefix + key + ".weight"] = values[:, None].expand(rows, cols)
    for name, shape in (("A_log", (64,)), ("dt_bias", (8192,)), ("o_norm.weight", (128,)),
                        *((f"{k}_conv1d.weight", (8192, 1, 4)) for k in "qkv")):
        loader._sources[prefix + name] = torch.ones(shape, dtype=torch.bfloat16)
    weights = loader.load_attention(0)
    declaration = declare_weights({"weights": {"layers": [LayerWeights(weights, None, {})]}}, components=("head",))
    manifest = weight_payload_declaration(declaration)
    x = torch.ones((2, 4096), dtype=torch.bfloat16)
    qkv, (bf, ga, fb, gb) = decode_projection_weights(x, weights, 16)
    assert qkv.data_ptr() == weights["input_proj"].data_ptr()
    assert bf.data_ptr() == qkv.data_ptr() + qkv.nbytes
    for actual, key, start in zip((*qkv.chunk(3), bf[:16], bf[16:], ga, fb, gb),
                                  ("q", "k", "v", "b", "f_a", "g_a", "f_b", "g_b"),
                                  (6144, 6144, 6144, 48, 0, 0, 6144, 6144), strict=True):
        assert torch.equal(actual, loader._sources[prefix + key + "_proj.weight"][start:])
    assert weight_payload_declaration(declaration) == manifest
    views = {v["name"]: v for v in manifest["views"]}
    packed = views["weights.layers[0].attention['input_proj']"]
    assert [s["tensor"] for s in packed["sources"]] == [prefix + k + "_proj.weight" for k in ("q", "k", "v", "b", "f_a")]
    assert [s["ranges"][0] for s in packed["sources"]] == [(6144, 8192)] * 3 + [(48, 64), (0, 128)]
    for key, actual in (("g_a_proj", ga), ("f_b_proj", fb), ("g_b_proj", gb)):
        assert views[f"weights.layers[0].attention['{key}']"]["address"] == actual.data_ptr()
    # Row-sharded prefill gathers QKV and beta while retaining the layer's replicated g_a.
    template = full_kda_template(weights, world_size=4, device=torch.device("meta"))
    assert template["input_proj"].shape == (24768, 4096)
    assert {**weights, **template}["g_a_proj"] is ga


def _case(heads, rows, device):
    gen = torch.Generator(device=device).manual_seed(310 + heads + rows)
    width = heads * 128

    def matrix(n, k):
        return (torch.randn((n, k), device=device, generator=gen) * 0.02).bfloat16()

    x = matrix(rows, 4096) * 5
    if rows > 1:
        x[-1].zero_()
    beta, fa, ga = matrix(heads, 4096), matrix(128, 4096), matrix(128, 4096)
    fb, gb = matrix(width, 128), matrix(width, 128)
    return x, (beta, fa, ga, fb, gb)


def test_mixed_input_preserves_mxfp8_and_excludes_incompatible_gates():
    x, (beta, fa, ga, fb, gb) = _case(16, 2, "cpu")
    qkv = _mxfp8_from_parts(
        torch.zeros((6144, 4096), dtype=torch.float8_e4m3fn),
        torch.full((1, 48, 32, 32, 4, 4), 127, dtype=torch.uint8),
        in_features=4096, padded_in_features=4096, out_features=6144,
    )
    bf = torch.cat((beta, fa))
    weights = {"input_proj": GroupedLinearWeights((qkv, bf), (6144, 144)),
               "f_b_proj": fb, "g_a_proj": ga, "g_b_proj": gb}
    main, gates = decode_projection_weights(x, weights, 16)
    assert main is qkv and gates[0] is bf
    assert decode_projection_weights(x, {**weights, "f_b_proj": fb.float()}, 16) is None
    assert decode_projection_weights(x, {**weights, "g_b_proj": gb.t().contiguous().t()}, 16) is None
    assert decode_projection_weights(x, {**weights, "g_a_proj": ga[:-1]}, 16) is None
    assert decode_projection_weights(x, weights, 32) is None
    assert decode_projection_weights(x.t().contiguous().t(), weights, 16) is None


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_decode_gates_sm120_compilation(heads):
    for kernel, constants in ((_gate_inputs, {"HEADS": heads}), (_gate_outputs, {"HEADS": heads, "BLOCK": 16})):
        signature = {key: "*bf16" for key in kernel.arg_names if key not in constants}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
        source = ASTSource(kernel, signature=signature, constexprs=constants, attrs=attrs)
        compiled = triton.compile(source, target=GPUTarget("cuda", 120, 32))
        assert compiled.asm["cubin"]


def _reference(x, matrices, dtype):
    beta, fa, ga, fb, gb = matrices

    def linear(value, weight):
        return (value.to(dtype) @ weight.to(dtype).T).bfloat16()

    forget = linear(x, fa)
    gate = linear(x, ga)
    return torch.cat((linear(x, beta), forget, gate), dim=1), linear(forget, fb), linear(gate, gb)


def _interpret(x, gates, heads):
    # Triton's CPU interpreter truncates FP32 stores to BF16. Keep its reductions in FP32
    # and apply torch's round-to-nearest-even cast at both projection boundaries.
    bf, ga, fb, gb = gates
    rows, width = x.shape[0], fb.shape[0]
    packed = torch.empty((rows, heads + 256))
    raw_g, z = torch.empty((rows, width)), torch.empty((rows, width))
    _gate_inputs[(heads + 256, rows)](x, bf, ga, packed, heads)
    packed = packed.bfloat16()
    _gate_outputs[(width // 16, rows, 2)](packed, fb, gb, raw_g, z, heads, 16)
    return packed, raw_g.bfloat16(), z.bfloat16()


CASES = [(16, 1), (16, 3), (16, 4), (32, 2), (64, 2)]


def _check_projections(heads, rows, device):
    x, matrices = _case(heads, rows, device)
    beta, fa, ga, fb, gb = matrices
    gates = (torch.cat((beta, fa)), ga, fb, gb)
    if device == "cpu":
        actual = _interpret(x, gates, heads)
    else:
        outputs = [x.new_empty((rows, n)) for n in (heads + 256, heads * 128, heads * 128)]
        side = DecodeGates(gates, outputs, None)
        side.finish(side.start(x), x)
        actual = outputs
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        for result, reference in zip(actual, _reference(x, matrices, dtype), strict=True):
            torch.testing.assert_close(result, reference, atol=1e-2, rtol=1e-2)
            assert (result.float() - reference.float()).norm() <= 0.015 * reference.float().norm()
            if rows > 1:
                assert result[-1].count_nonzero() == 0


def test_decode_gate_projections_cpu():
    # Triton must import its nested reductions in interpreter mode too.
    subprocess.run([sys.executable, __file__], check=True, timeout=90,
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))


def test_decode_fusion_gate_envelope_and_fallbacks(monkeypatch):
    assert decode_fusion_max_rows(16) == 4
    assert decode_fusion_max_rows(32) == 2
    assert decode_fusion_max_rows(64) == 2
    assert decode_fusion_max_rows(8) == 0

    cuda_dev = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    for heads, rows in ((16, 1), (16, 4), (32, 1), (32, 2), (64, 1), (64, 2)):
        assert should_fuse_decode_projections("decode", rows, heads, cuda_dev) is True
    for heads, rows in ((16, 5), (16, 8), (32, 3), (32, 4), (32, 8), (64, 3), (64, 8)):
        assert should_fuse_decode_projections("decode", rows, heads, cuda_dev) is False
    assert should_fuse_decode_projections("prefill", 1, 16, cuda_dev) is False
    assert should_fuse_decode_projections("decode", 1, 16, cpu_dev) is False

    for cap in ((10, 3), (12, 1), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None, c=cap: c)
        assert should_fuse_decode_projections("decode", 1, 16, cuda_dev) is False


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120 GPU")
@pytest.mark.parametrize("heads,rows", CASES)
def test_decode_gate_projections_cuda(heads, rows):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("GLM fused gate projections require SM120")
    _check_projections(heads, rows, "cuda")


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120 GPU")
@pytest.mark.parametrize("heads,rows", [(16, 4), (32, 2), (64, 2)])
def test_decode_gate_projections_cuda_graph_replay(heads, rows):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("GLM fused gate projections require SM120")
    x, matrices = _case(heads, rows, "cuda")
    beta, fa, ga, fb, gb = matrices
    gates = (torch.cat((beta, fa)), ga, fb, gb)
    outputs = [x.new_empty((rows, n)) for n in (heads + 256, heads * 128, heads * 128)]
    side = DecodeGates(gates, outputs, None)
    for _ in range(3):
        side.finish(side.start(x), x)
    torch.cuda.synchronize()
    for out in outputs:
        out.zero_()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            side.finish(side.start(x), x)
        graph.replay()
        torch.cuda.synchronize()
        for result, reference in zip(outputs, _reference(x, matrices, torch.float32), strict=True):
            torch.testing.assert_close(result, reference, atol=1e-2, rtol=1e-2)
            if rows > 1:
                assert result[-1].count_nonzero() == 0
    finally:
        graph.reset()


if __name__ == "__main__":
    for heads, rows in CASES:
        _check_projections(heads, rows, "cpu")
    # Exercise actual BF16 destinations and the functional chain with exactly representable products.
    x, matrices = _case(16, 2, "cpu")
    x.zero_()
    x[0, 4095], x[1, 0] = 1.0, -0.5
    for matrix in matrices:
        matrix.sign_()
    beta, fa, ga, fb, gb = matrices
    side = DecodeGates((torch.cat((beta, fa)), ga, fb, gb),
                       (x.new_empty((2, 272)), x.new_empty((2, 2048)), x.new_empty((2, 2048))), None)
    side.functional(session=None)
    bf, raw_g, gate, z = side.finish(side.start(x), x)
    packed, expected_g, expected_z = _reference(x, matrices, torch.float64)
    assert bf.stride() == (272, 1)
    assert torch.equal(bf, packed[:, :-128]) and torch.equal(gate, packed[:, -128:])
    assert torch.equal(raw_g, expected_g) and torch.equal(z, expected_z)
