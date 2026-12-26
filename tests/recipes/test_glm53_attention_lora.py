# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM schema v3 attention projection, partition, and preparation contracts."""

import hashlib
import os
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2, apply_scaled_lora, apply_scaled_lora_group_
from hyperflare_recipes.components.steering_header import validate_v3_metadata
from hyperflare_recipes.recipes.glm53 import contract, decoder, stack
from hyperflare_recipes.recipes.glm53.batch import BatchInputs
from hyperflare_recipes.recipes.glm53.bootstrap import _sidecar_namespace
from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA
from hyperflare_recipes.recipes.glm53.lora import AttentionLoraSidecar
from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA
from hyperflare_recipes.recipes.glm53.recipe import Glm53Parameters
from hyperflare_recipes.recipes.glm53.steering import correct_attention_output
from hyperflare_recipes.recipes.glm53.weights import ModelWeights, TEXT_PREFIX, _load_sidecar
from ignition.components.state import StateLayout
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import (
    Opaque, Replicated, declare_weights, declared_views, lookup_partition, partition_dim0, partition_dim1,
    rebuild_weights_metadata, weight_payload_declaration,
)


CPU = torch.device("cpu")
V3 = {"format": "flare-runtime-steering-v3", "schema_version": "3"}
# The first layer is indexed to distinguish checkpoint geometry from a periodic schedule.
BLOCKS = ("indexed_attention", "linear_attention")
CONFIG = SimpleNamespace(hidden_size=16, num_hidden_layers=2, linear_num_heads=8, linear_head_dim=3,
                         num_attention_heads=4, qk_nope_head_dim=6, qk_rope_head_dim=2, v_head_dim=5,
                         q_lora_rank=7, kv_lora_rank=9)
SHAPES = {
    (0, "q_b_proj"): (32, 7), (0, "kv_a_proj_with_mqa"): (11, 16), (0, "o_proj"): (16, 20),
    (1, "q_proj"): (24, 16), (1, "k_proj"): (24, 16), (1, "v_proj"): (24, 16), (1, "o_proj"): (16, 24),
}


def _manifest(shapes):
    return SimpleNamespace(tensors={
        f"{TEXT_PREFIX}.layers.{index}.self_attn.{name}.weight": torch.empty(shape, device="meta")
        for (index, name), shape in shapes.items()
    })


def _native(index=1, name="q_proj", rank=2, shape=(24, 16)):
    prefix = f"layers.{index}.{name}"
    return {f"{prefix}.lora_a": torch.ones(rank, shape[1], dtype=torch.bfloat16),
            f"{prefix}.lora_b": torch.ones(shape[0], rank)}


def _save(tmp_path, tensors, metadata=V3):
    path = tmp_path / "adapter.safetensors"
    save_file(tensors, str(path), metadata=metadata)
    return path


def _load(path, shard=TensorParallelShard(0, 1), device=CPU):
    return AttentionLoraSidecar.load(path, device, config=CONFIG, block_types=BLOCKS, manifest=_manifest(SHAPES),
                                     shard=shard)


@pytest.mark.parametrize("rank", [1, 4, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [True, False])
def test_strided_projection_preserves_disabled_rows_and_neighbors(rank, dtype, inplace):
    gen = torch.Generator().manual_seed(31)
    fused = torch.randn(5, 29, dtype=dtype, generator=gen)
    base = fused[:, 9:18]
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    base[0, 0] = -0.0
    base[2].view(bits)[3] = 0x7FC12345 if dtype == torch.float32 else 0x7FC1
    original = fused.clone()
    x = torch.randn(5, 27, generator=gen, dtype=torch.bfloat16)[:, 2:21]
    a = torch.randn(rank, 38, generator=gen)[:, 19:]
    b = torch.randn(25, rank, generator=gen)[4:13]
    scale = torch.tensor([[0.0], [0.25], [-0.0], [1.0], [0.75]])
    expected = (base.float() + scale * ((x.float() @ a.T) @ b.T)).to(dtype)
    result = apply_scaled_lora(base, x, a, b, scale, inplace=inplace)
    assert (result is base) == inplace
    assert torch.equal(result[[0, 2]].view(bits), original[[0, 2], 9:18].view(bits))
    torch.testing.assert_close(result[[1, 3, 4]], expected[[1, 3, 4]])
    if inplace:
        original[:, 9:18].copy_(result)
    assert torch.equal(fused.view(bits), original.view(bits))


@pytest.mark.parametrize("operand,invalid,reason", [
    (0, torch.ones(3, 5, 1), "expected"), (0, torch.ones(3, 5, dtype=torch.int32), "base"),
    (1, torch.ones(2, 4), "shapes"), (1, torch.ones(3, 4, dtype=torch.float16), "x"),
    (2, torch.ones(2, 4, dtype=torch.float64), "FP32"), (2, torch.ones(33, 4), "rank"),
    (3, torch.ones(5, 3), "shapes"), (3, torch.ones(5, 2, device="meta"), "device"),
    (4, torch.ones(3), "token_scale"), (4, torch.ones(3, 1, dtype=torch.bfloat16), "token_scale"),
])
def test_invalid_projection(operand, invalid, reason):
    args = [torch.ones(3, 5), torch.ones(3, 4), torch.ones(2, 4), torch.ones(5, 2), torch.ones(3, 1)]
    args[operand] = invalid
    with pytest.raises(ValueError, match=reason):
        apply_scaled_lora(*args)


def test_inplace_rejects_overlapping_inputs_before_writing():
    base = torch.ones(3, 5)
    with pytest.raises(ValueError, match="overlap"):
        apply_scaled_lora(base, base[:, 1:], torch.ones(2, 4), torch.ones(5, 2), torch.ones(3, 1), inplace=True)
    assert base.eq(1).all()
    with pytest.raises(ValueError, match="overlap"):
        apply_scaled_lora(base[:1].expand(3, -1), torch.ones(3, 4), torch.ones(2, 4), torch.ones(5, 2),
                         torch.ones(3, 1), inplace=True)


@pytest.mark.parametrize("operand,invalid,reason", [
    (0, torch.ones(3, 4, 1), "expected"), (0, torch.ones(2, 4), "shapes"), (0, torch.ones(3, 5), "shapes"),
    (1, torch.ones(4), "expected"), (1, torch.ones(2, 4), "shapes"), (1, torch.ones(3, 5), "shapes"),
    (2, torch.ones(12), "expected"), (2, torch.ones(4, 4), "ranks"), (2, torch.ones(3, 5), "width"),
    (3, torch.ones(8), "expected"), (3, torch.ones(5, 2), "shapes"),
    (3, torch.ones(4, 0), "rank"), (3, torch.ones(4, 33), "rank"),
    (4, torch.ones(3), "token_scale"), (4, torch.ones(2, 1), "token_scale"), (4, None, "token_scale"),
    (0, torch.ones(3, 4, dtype=torch.int32), "base"), (1, torch.ones(3, 4, dtype=torch.float16), "x"),
    (2, torch.ones(3, 4, dtype=torch.float64), "lora_a"), (3, torch.ones(4, 2, dtype=torch.int8), "lora_b"),
    (4, torch.ones(3, 1, dtype=torch.bfloat16), "token_scale"),
    (0, torch.empty(3, 4, device="meta"), "device"), (1, torch.empty(3, 4, device="meta"), "device"),
    (2, torch.empty(3, 4, device="meta"), "device"), (3, torch.empty(4, 2, device="meta"), "device"),
    (4, torch.empty(3, 1, device="meta"), "device"),
])
def test_grouped_lora_validates_all_operands_before_writing(operand, invalid, reason):
    first = torch.zeros(3, 4)
    args = [torch.zeros(3, 4), torch.ones(3, 4), torch.ones(3, 4), torch.ones(4, 2), torch.ones(3, 1)]
    args[operand] = invalid
    second, x, a, b, scale = args
    before = second.clone()
    with pytest.raises(ValueError, match=reason):
        apply_scaled_lora_group_([first, second], x, a, [torch.ones(4, 1), b], scale)
    assert first.eq(0).all()
    if second.device == CPU:
        assert torch.equal(second, before)


@pytest.mark.parametrize("count,ranks,reason", [
    (0, (), "at least one"), (2, (1,), "one LoRA B"), (1, (1, 2), "one LoRA B"),
    (4, (32, 32, 32, 1), "at most 96"),
])
def test_grouped_lora_requires_matching_outputs_and_bounded_rank(count, ranks, reason):
    outputs = [torch.zeros(3, 4) for _ in range(count)]
    bs = [torch.ones(4, rank) for rank in ranks]
    with pytest.raises(ValueError, match=reason):
        apply_scaled_lora_group_(outputs, torch.ones(3, 4), torch.ones(sum(ranks), 4), bs, torch.ones(3, 1))
    assert all(base.eq(0).all() for base in outputs)


@pytest.mark.parametrize("alias", ["self", "columns", "rows", "x", "a", "b", "scale"])
def test_grouped_lora_rejects_overlap_before_writing(alias):
    owner = torch.ones(4, 8)
    outputs = [owner[:3, :4], owner[:3, 4:]]
    x, a, scale = torch.ones(3, 4), torch.ones(3, 4), torch.ones(3, 1)
    bs = [torch.ones(4, 1), torch.ones(4, 2)]
    if alias == "self":
        outputs[1] = owner[:1, 4:].expand(3, 4)
    elif alias == "columns":
        outputs[1] = owner[:3, 3:7]
    elif alias == "rows":
        outputs[1] = owner[1:, :4]
    elif alias == "x":
        x = outputs[1]
    elif alias == "a":
        a = outputs[1]
    elif alias == "b":
        outputs[1] = outputs[1].clone()
        bs[1] = outputs[0][:2].T
    else:
        scale = outputs[1][:, :1]
    with pytest.raises(ValueError, match="overlap"):
        apply_scaled_lora_group_(outputs, x, a, bs, scale)
    assert owner.eq(1).all() and outputs[1].eq(1).all()


def test_grouped_lora_cpu_preserves_fp32_math_on_interleaved_columns():
    x = torch.tensor([[0.001, 1.0, 1.0], [1.0, -1.0, 0.25]])
    a = torch.tensor([[0.125, 3.75, -4.25], [2.0, 1.0, 3.0]], dtype=torch.float16)
    bs = [torch.tensor([[1.75], [-0.125]], dtype=torch.bfloat16), torch.tensor([[0.75], [0.25]])]
    scale = torch.tensor([[0.75], [0.0]])
    owner = torch.zeros(2, 4)
    outputs = [owner[:, ::2], owner[:, 1::2]]
    apply_scaled_lora_group_(outputs, x, a, bs, scale)
    for base, row, b in zip(outputs, a, bs, strict=True):
        # Allow 1-ULP FP32 BLAS/FMA rounding across CPU ISAs while still rejecting FP16/BF16 truncation.
        torch.testing.assert_close(base, scale * ((x @ row.float()[:, None]) @ b.float().T), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("strided", ["base", "x", "a", "b"])
def test_grouped_lora_requires_unit_cuda_column_strides(strided):
    def matrix(name, rows, cols):
        stride = 2 if name == strided else 1
        return torch.empty_strided((rows, cols), (cols * stride, stride), device="cuda:0")

    with FakeTensorMode(), pytest.raises(ValueError, match="unit column strides"):
        apply_scaled_lora_group_([matrix("first", 3, 4), matrix("base", 3, 4)], matrix("x", 3, 4),
                                 matrix("a", 3, 4), [matrix("first_b", 4, 1), matrix("b", 4, 2)],
                                 matrix("scale", 3, 1))


@pytest.mark.parametrize("inplace", [False, True])
def test_fake_tensor_projection_has_static_rows(inplace):
    with FakeTensorMode():
        base = torch.empty(4, 24, dtype=torch.bfloat16)[:, 8:16]
        output = apply_scaled_lora(base, torch.empty(4, 7), torch.empty(3, 7), torch.empty(8, 3),
                                  torch.empty(4, 1), inplace=inplace)
        assert output.shape == (4, 8) and output.dtype == torch.bfloat16
        assert (output is base) == inplace


@pytest.mark.parametrize("suffix", [".weight", ".default.weight"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("metadata,fold", [({}, False), ({"lora_alpha": "5"}, True),
    ({"lora_alpha": "5", "alpha_folded": "true"}, False),
    ({"lora_alpha": "5", "scale_folded_into_b": "TrUe"}, False),
    ({"lora_alpha": "5", "alpha_folded": "False", "scale_folded_into_b": "FALSE"}, True)])
def test_peft_folding_is_projection_local(tmp_path, suffix, dtype, metadata, fold):
    prefix = "base_model.model.model.language_model.layers.0.self_attn.q_b_proj.lora_"
    tensors = _native(rank=3) | {prefix + "A" + suffix: torch.ones(2, 7), prefix + "B" + suffix: torch.ones(32, 2)}
    tensors = {key: value.to(dtype).fill_(1.003) for key, value in tensors.items()}
    loaded = _load(_save(tmp_path, tensors, V3 | metadata))
    for index, name, key in ((0, "q_b_proj", prefix + "B" + suffix), (1, "q_proj", "layers.1.q_proj.lora_b")):
        pair = loaded.layers[index].projections[name]
        assert pair.lora_a.dtype == pair.lora_b.dtype == torch.bfloat16
        expected = tensors[key].float() * (5 / tensors[key].shape[1] if fold else 1)
        assert torch.equal(pair.lora_b, expected.bfloat16())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_factor_math_uses_fp32_on_cpu(dtype):
    a = torch.tensor([[0.125, 3.75, -4.25]], dtype=dtype)
    b = torch.tensor([[1.75], [-0.125]], dtype=dtype)
    x = torch.tensor([[0.001, 1.0, 1.0]])
    actual = apply_scaled_lora(torch.zeros(1, 2), x, a, b, torch.ones(1, 1))
    assert torch.equal(actual, (x @ a.float().T) @ b.float().T)


@pytest.mark.parametrize("name", ["f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj",
                                  "q_b_proj", "kv_a_proj_with_mqa", "other_proj"])
def test_kda_target_restrictions(tmp_path, name):
    with pytest.raises(ValueError, match="unsupported GLM linear_attention"):
        _load(_save(tmp_path, _native(name=name)))


@pytest.mark.parametrize("name", ["q_a_proj", "kv_b_proj", "q_proj", "k_proj", "v_proj", "indexer.wq_b"])
def test_mla_target_restrictions(tmp_path, name):
    with pytest.raises(ValueError, match="unsupported GLM indexed_attention|unexpected"):
        _load(_save(tmp_path, _native(0, name)))


@pytest.mark.parametrize("index", [2, 45, 46])
def test_only_decoder_layers(tmp_path, index):
    with pytest.raises(ValueError, match="outside"):
        _load(_save(tmp_path, _native(index)))


@pytest.mark.parametrize("rank", [0, 33])
def test_rank_bounds(tmp_path, rank):
    with pytest.raises(ValueError, match="rank"):
        _load(_save(tmp_path, _native(rank=rank)))


@pytest.mark.parametrize("factor,value,reason", [
    ("a", None, "both"), ("b", None, "both"), ("b", torch.ones(24, 3), "rank"),
    ("a", torch.ones(2, 17), "shapes"), ("b", torch.ones(23, 2), "shapes"),
    ("a", torch.full((2, 16), float("nan")), "finite"), ("b", torch.full((24, 2), float("inf")), "finite"),
    ("a", torch.ones(2, 16, dtype=torch.float64), "FP32"), ("b", torch.ones(24, 2, dtype=torch.int32), "FP32"),
    ("b", torch.zeros(24, 2), "nonzero"),
])
def test_invalid_pair(tmp_path, factor, value, reason):
    tensors = _native()
    key = "layers.1.q_proj.lora_" + factor
    if value is None:
        del tensors[key]
    else:
        tensors[key] = value
    with pytest.raises(ValueError, match=reason):
        _load(_save(tmp_path, tensors))


@pytest.mark.parametrize("key,reason", [
    ("layers.1.self_attn.q_proj.lora_A.weight", "mixed"),
    ("layers.01.q_proj.lora_a", "duplicate"), ("extra", "unexpected"),
    ("layers.1.basis", "unexpected"), ("layers.1.strength", "unexpected"), ("layers.1.read_basis", "unexpected"),
])
def test_extraneous_keys(tmp_path, key, reason):
    with pytest.raises(ValueError, match=reason):
        _load(_save(tmp_path, _native() | {key: torch.ones(2, 16)}))


@pytest.mark.parametrize("version", ["1", "2"])
def test_schema_dispatch_is_exclusive(tmp_path, version):
    meta = {"format": f"flare-runtime-steering-v{version}", "schema_version": version}
    with pytest.raises(ValueError, match="requires schema v3"):
        _load(_save(tmp_path, _native(), meta))
    with pytest.raises(ValueError, match="schema_version"):
        SteeringSidecarV2.load(_save(tmp_path, _native()), CPU, hidden_size=16)
    for field in meta:
        with pytest.raises(ValueError, match="schema_version"):
            validate_v3_metadata(V3 | {field: meta[field]}, _native())


def test_full_widths_and_checkpoint_mismatch(tmp_path):
    config = SimpleNamespace(hidden_size=4096, num_hidden_layers=45, linear_num_heads=64, linear_head_dim=128,
                             num_attention_heads=64, qk_nope_head_dim=256, qk_rope_head_dim=0, v_head_dim=256,
                             q_lora_rank=1536, kv_lora_rank=512)
    shapes = {(0, "q_b_proj"): (16384, 1536), (0, "kv_a_proj_with_mqa"): (512, 4096),
              (0, "o_proj"): (4096, 16384), (1, "o_proj"): (4096, 8192),
              **{(1, name): (8192, 4096) for name in ("q_proj", "k_proj", "v_proj")}}
    tensors = {key: value for target, shape in shapes.items() for key, value in _native(*target, 1, shape).items()}
    path = _save(tmp_path, tensors)
    manifest = _manifest(shapes)
    loaded = AttentionLoraSidecar.load(path, CPU, config=config, block_types=BLOCKS, manifest=manifest)
    for (index, name), shape in shapes.items():
        pair = loaded.layers[index].projections[name]
        assert (pair.lora_b.size(0), pair.lora_a.size(1)) == shape
    manifest.tensors[f"{TEXT_PREFIX}.layers.0.self_attn.o_proj.weight"] = torch.empty(4096, 8192, device="meta")
    with pytest.raises(ValueError, match="checkpoint projection"):
        AttentionLoraSidecar.load(path, CPU, config=config, block_types=BLOCKS, manifest=manifest)


@pytest.mark.parametrize("nvfp4", [True, False])
def test_packed_projection_uses_logical_input_width(tmp_path, nvfp4):
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    config = SimpleNamespace(hidden_size=32, num_hidden_layers=2, linear_num_heads=8, linear_head_dim=3)
    path = _save(tmp_path, _native(shape=(24, 32)))
    prefix = f"{TEXT_PREFIX}.layers.1.self_attn.q_proj"
    tensors = {prefix + ".weight": torch.zeros(24, 16, dtype=torch.uint8)}
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="checkpoint projection"):
        AttentionLoraSidecar.load(path, CPU, config=config, block_types=BLOCKS,
                                  manifest=inspect_indexed_checkpoint(tmp_path))
    if nvfp4:
        tensors[prefix + ".weight_scale_2"] = torch.ones(1)
    tensors[prefix + ".weight_scale"] = torch.zeros(24, 2 if nvfp4 else 1,
                                                   dtype=torch.float8_e4m3fn if nvfp4 else torch.uint8)
    save_file(tensors, tmp_path / "model.safetensors")
    manifest = inspect_indexed_checkpoint(tmp_path)
    loaded = AttentionLoraSidecar.load(path, CPU, config=config, block_types=BLOCKS, manifest=manifest)
    assert loaded.layers[1].projections["q_proj"].lora_a.shape == (2, 32)


def test_non_divisor_shard_has_no_four_way_rebuild_mapping(tmp_path):
    config = SimpleNamespace(**(vars(CONFIG) | {"linear_num_heads": 6, "linear_head_dim": 4}))
    shard = TensorParallelShard(2, 3)
    adapter = AttentionLoraSidecar.load(_save(tmp_path, _native()), CPU, config=config, block_types=BLOCKS,
                                        manifest=_manifest(SHAPES), shard=shard)
    pair = adapter.layers[1].for_shard(shard, row_owned=False).projections["q_proj"]
    assert pair.lora_b.shape == (8, 2) and lookup_partition(pair.lora_b) == Opaque()


def test_head_factors_require_matching_rank_and_world(tmp_path):
    path = _save(tmp_path, _native())
    adapter = _load(path, TensorParallelShard(0, 2))
    with pytest.raises(TypeError):
        adapter.layers[0] = adapter.layers[1]
    for shard in (TensorParallelShard(1, 2), TensorParallelShard(0, 4)):
        with pytest.raises(ValueError, match="not materialized"):
            adapter.layers[1].for_shard(shard, row_owned=False)
    with pytest.raises(ValueError, match="not materialized"):
        _load(path).layers[1].for_shard(TensorParallelShard(0, 2), row_owned=False)


def test_lora_only_contract_rebuild_and_cache_identity(tmp_path):
    language = SimpleNamespace(config=CONFIG, layers=[SimpleNamespace(block_type=t) for t in BLOCKS])
    tensors = _native(rank=32)
    namespaces = []
    for value in (1, 2):
        tensors["layers.1.q_proj.lora_b"].fill_(value)
        path = _save(tmp_path, tensors)
        steering, sidecar = _load_sidecar(path, CPU, language, _manifest(SHAPES))
        assert steering is None and sidecar.sha256 == hashlib.sha256(path.read_bytes()).digest()
        weights = ModelWeights(None, TensorParallelShard(0, 2), (), None, 0, None, attention_lora=sidecar)
        declaration = declare_weights(weights, components={"attention_lora": "attention_lora"})
        views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
        assert len(views) == 2
        for name, tensor in views.items():
            assert name.startswith("weights.attention_lora.layers[1].projections")
            assert tensor is getattr(sidecar.layers[1].projections["q_proj"], name.rsplit(".", 1)[1])
            assert tensor.dtype == torch.bfloat16 and lookup_partition(tensor) == Replicated()
        namespace = _sidecar_namespace(weights)
        assert namespace == {"attention_lora_sidecar_sha256": sidecar.sha256.hex()}
        namespaces.append(namespace)
        params = Glm53Parameters(steering_sidecar=str(path))
        context = ParameterContext()
        assert ("glm53.attention_lora_sidecar_sha256", ParameterScope.TARGET_WEIGHT, sidecar.sha256.hex()) in (
            params.manifest_parameters(context))
        assert params.adjust_weights_bytes(0, context) == Glm53Parameters().adjust_weights_bytes(0, context) + 2 * 32 * 40
    assert namespaces[0] != namespaces[1]
    enabled = bool(namespace)
    inputs = BatchInputs.allocate(8, 4, CPU, capacity=4, steering=enabled)
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    sigs = {kind: GraphSignature(kind, 1, 8, tuple(inputs.buffers())) for kind in ("prefill", "speculative")}
    result = contract.prepare(sigs, {"page_tables": torch.zeros(1)}, SimpleNamespace(layout=layout),
                              page_tokens=256, draft_lag=1, steering=enabled)
    assert [p["name"] for p in result["core_parameters"]] == ["steering_scale"]
    assert all(any(i["buffer"] == "steering_scales" for i in g["inputs"]) for g in result["graphs"])


def test_kda_rebuild_views_cover_packed_qkv_a_once(tmp_path):
    ranks = {"q_proj": 1, "k_proj": 2, "v_proj": 3}
    tensors = {key: t for name, rank in ranks.items() for key, t in _native(name=name, rank=rank).items()}
    sidecar = _load(_save(tmp_path, tensors))
    layer = sidecar.layers[1]
    weights = ModelWeights(None, layer.shard, (), None, 0, None, attention_lora=sidecar)
    declaration = declare_weights(weights, components={"attention_lora": "attention_lora"})
    payload = weight_payload_declaration(declaration)
    catalog = rebuild_weights_metadata(declaration)
    views = {v["name"]: v for v in payload["views"]}
    entries = {t["name"]: t for t in catalog["tensors"]}
    assert not catalog["unavailable"]
    assert len(payload["views"]) == len(catalog["tensors"]) == 2 * len(ranks)

    # Only the individual A views declare the packed allocation, without gaps or duplicate bytes.
    cursor = layer.qkv_a.data_ptr()
    for name, rank in ranks.items():
        pair = layer.projections[name]
        assert pair.lora_a.storage_offset() == 0 and pair.lora_a.data_ptr() == cursor
        for field, shape in (("lora_a", [rank, 16]), ("lora_b", [24, rank])):
            key = f"weights.attention_lora.layers[1].projections[{name!r}].{field}"
            view, entry = views[key], entries[key]
            assert view["address"] == entry["address"] == getattr(pair, field).data_ptr()
            assert view["shape"] == entry["shape"] == shape
            assert view["stride"] == entry["stride"] == [shape[1], 1]
            assert view["partition"] == Replicated().to_dict()
            assert entry["dtype"] == "bfloat16" and entry["extent"] == 2 * shape[0] * shape[1]
        cursor += pair.lora_a.nbytes
    assert cursor == layer.qkv_a.data_ptr() + layer.qkv_a.nbytes


class _HeadStage:
    def __init__(self, steering, adapter, shard, device):
        layers = [adapter.layers[i].for_shard(shard, row_owned=False) for i in range(2)]
        self.pairs = tuple(layers[i].projections[name] for i, name in SHAPES)
        self.kda = layers[1]
        self.steering = steering.layers[1].for_attention(shard, row_shard=False)
        self.gated = KDAScratch.allocate(3, 64 // shard.world_size, device).gated.fill_(1)
        self.scale = torch.tensor([[0.0], [0.5], [1.0]], device=device)

    def __call__(self):
        results = []
        for pair in self.pairs:
            x = pair.lora_a.new_ones((3, pair.lora_a.shape[1]))
            base = pair.lora_b.new_zeros((3, pair.lora_b.shape[0]))
            results.append(pair.apply(base, x, self.scale))
        qkv = self.gated.new_zeros((3, self.gated.shape[1] * 3))
        self.kda.apply_qkv(qkv.chunk(3, dim=1), self.gated.new_ones((3, 16)), self.scale)
        adapted = correct_attention_output(self.gated.new_zeros((3, 16)), self.gated, self.steering,
                                            self.scale, attention_lora=self.kda)
        return (*results, qkv, adapted)


def _head_stages(tmp_path, world, device):
    config = SimpleNamespace(**(vars(CONFIG) | {"linear_num_heads": 64, "linear_head_dim": 128}))
    language = SimpleNamespace(config=config, layers=[SimpleNamespace(block_type=t) for t in BLOCKS])
    shapes = {key: tuple(8192 if dim == 24 else dim for dim in shape) for key, shape in SHAPES.items()}
    tensors = {key: value for target, shape in shapes.items() for key, value in _native(*target, 3, shape).items()}
    tensors.update({"layers.1.basis": torch.eye(1, 16), "layers.1.strength": torch.tensor(0.5),
                    "layers.1.read_basis": torch.arange(1, 5).float().repeat_interleave(2048)[None]})
    path = _save(tmp_path, tensors, V3 | {"read_site": "pre_o_proj"})
    stages = []
    for rank in range(world):
        shard = TensorParallelShard(rank, world)
        steering, adapter = _load_sidecar(path, device, language, _manifest(shapes), shard=shard)
        stage = _HeadStage(steering, adapter, shard, device)
        for (_, name), pair in zip(SHAPES, stage.pairs, strict=True):
            for axis, tensor in enumerate((pair.lora_a, pair.lora_b)):
                assert tensor.storage_offset() == 0 and tensor.is_contiguous()
                if world == 1 or name == "kv_a_proj_with_mqa" or (name == "o_proj") != (axis == 0):
                    assert lookup_partition(tensor) == Replicated()
                else:
                    partition = partition_dim1 if name == "o_proj" else partition_dim0
                    assert lookup_partition(tensor) == partition(tensor, 4, range(*shard.partition(4)))
        stages.append(stage)
    return stages


@pytest.mark.parametrize("world", [1, 2, 4])
def test_all_head_bindings_share_aot_signature_and_guards(tmp_path, world):
    from ignition.preparation.aot import _signature
    from tests.components._triton_test_support import compile_and_check_aot_guards

    stages = _head_stages(tmp_path, world, CPU)
    signatures = set()
    for stage in stages:
        bindings = [t for pair in stage.pairs for t in (pair.lora_a, pair.lora_b)]
        bindings.extend((stage.kda.qkv_a, stage.steering.read_basis, stage.steering.basis, stage.gated, stage.scale))
        assert all(t.storage_offset() == 0 and t.is_contiguous() for t in bindings)
        signatures.add(_signature(bindings))
    assert len(signatures) == 1
    compiled = compile_and_check_aot_guards(stages[0], stages[-1])
    for stage in stages:
        assert compiled.guard_check(stage)
        actual = compiled(stage)
        torch.testing.assert_close(actual, stage(), rtol=0, atol=0)
        assert torch.equal(actual[-2], torch.cat(actual[3:6], dim=1))
        assert all(t[0].view(torch.int16).eq(0).all() for t in actual)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_cuda_head_stages_rebind_across_ranks(tmp_path):
    from ignition.preparation.aot import aot_forward

    first, second = _head_stages(tmp_path, 2, torch.device("cuda"))
    compiled = aot_forward(first, options={"compile_threads": 1, "max_autotune": False})
    for stage in (first, second):
        assert compiled.guard_check(stage)
        torch.testing.assert_close(compiled(stage), stage())


@pytest.mark.parametrize("world", [1, 2, 4])
def test_sharded_projection_equivalence(tmp_path, world):
    gen = torch.Generator().manual_seed(154)
    tensors = {key: torch.randn(t.shape, generator=gen) * 0.125 for target, shape in SHAPES.items()
               for key, t in _native(*target, 4, shape).items()}
    path = _save(tmp_path, tensors)
    adapters = [_load(path, TensorParallelShard(rank, world)) for rank in range(world)]
    scale = torch.tensor([[0.5], [-0.0], [1.0]])
    for (index, name), (_, inputs) in SHAPES.items():
        pair = adapters[0].layers[index].projections[name]
        x = torch.randn(3, inputs, generator=gen)
        expected = scale * ((x @ pair.lora_a.float().T) @ pair.lora_b.float().T)
        outputs = []
        for rank in range(world):
            shard = TensorParallelShard(rank, world)
            layer = adapters[rank].layers[index]
            assert layer.for_shard(shard, row_owned=True) is layer
            local = layer.for_shard(shard, row_owned=False).projections[name]
            source = x.chunk(world, dim=1)[rank] if name == "o_proj" else x
            base = torch.zeros(3, local.lora_b.shape[0])
            base[1, 0] = -0.0
            disabled = base[1].view(torch.int32).clone()
            outputs.append(local.apply(base, source, scale))
            assert torch.equal(outputs[-1][1].view(torch.int32), disabled)
        if name == "kv_a_proj_with_mqa":
            actual = outputs[0]
            for replica in outputs[1:]:
                assert torch.equal(actual.view(torch.int32), replica.view(torch.int32))
        else:
            actual = sum(outputs) if name == "o_proj" else torch.cat(outputs, dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_packed_attention_updates_only_target_columns(tmp_path):
    tensors = _native(1, "k_proj") | _native(0, "kv_a_proj_with_mqa", shape=(11, 16))
    loaded = _load(_save(tmp_path, tensors))
    source = torch.ones(3, 16)
    scale = torch.tensor([[1.0], [0.0], [0.5]])
    kda = object.__new__(PreparedGlmKDA)
    kda.attention_lora = loaded.layers[1]
    fused = torch.arange(3 * 82, dtype=torch.float32).view(3, 82)
    expected = fused.clone()
    expected[:, 24:48] += scale * 32
    kda._apply_qkv_lora(fused[:, :72], source, scale)
    assert torch.equal(fused, expected)
    mla = object.__new__(PreparedGlmMLA)
    mla.module, mla.attention_lora = CONFIG, loaded.layers[0]
    projection = torch.nn.Linear(16, 28, bias=False)
    projection.weight.fill_(0.125)
    mla.projections = {"qkv_a_proj": projection}
    expected = projection(source)
    expected[:, 7:18] += scale * 32
    assert torch.equal(mla._project("qkv_a_proj", source, scale), expected)


@pytest.mark.parametrize("targets", [("q_proj", "v_proj"), ("k_proj", "v_proj"), ("q_proj", "k_proj", "v_proj")])
@pytest.mark.parametrize("row_owned", [False, True])
def test_grouped_qkv_uses_one_packed_a_and_preserves_inactive_segments(tmp_path, targets, row_owned):
    shard = TensorParallelShard(1, 2)
    tensors = {}
    for rank, name in enumerate(targets, 1):
        pair = _native(name=name, rank=rank)
        pair[f"layers.1.{name}.lora_a"].fill_(rank)
        tensors.update(pair)
    full = _load(_save(tmp_path, tensors), shard).layers[1]
    layer = full.for_shard(shard, row_owned=row_owned)
    assert layer.qkv_a is full.qkv_a and layer.qkv_a.storage_offset() == 0
    assert lookup_partition(layer.qkv_a) == Replicated()
    offset = 0
    for name in targets:
        a = layer.projections[name].lora_a
        assert a.data_ptr() == layer.qkv_a[offset:].data_ptr() and a.storage_offset() == 0
        offset += a.shape[0]
    assert offset == layer.qkv_a.shape[0]
    op = object.__new__(PreparedGlmKDA)
    op.attention_lora = layer
    width = 24 if row_owned else 12
    owner = torch.arange(6 * (3 * width + 5), dtype=torch.float32).reshape(6, -1)
    owner[4, :2] = torch.tensor([-0.0, torch.nan])
    expected = owner.clone()
    scales = torch.tensor([[1.0], [-0.0], [0.5]])
    for i, name in enumerate(("q_proj", "k_proj", "v_proj")):
        if name in targets:
            rank = targets.index(name) + 1
            expected[[3, 5], i * width:(i + 1) * width] += scales[[0, 2]] * (rank * rank * 16)
    op._apply_qkv_lora(owner[3:, :3 * width], torch.ones(3, 16), scales)
    assert torch.equal(owner.view(torch.int32), expected.view(torch.int32))
    with pytest.raises(ValueError, match="per-token scale"):
        op._apply_qkv_lora(owner[3:, :3 * width], torch.ones(3, 16), None)


class _CpuCollective:
    single = True

    def __init__(self, transform=lambda x: x):
        self.transform = transform

    def __call__(self, x, **kwargs):
        return self.transform(x)

    def start(self, x, channel_token, *, dependencies):
        return self.transform(x)

    def finish(self, pending, dependency):
        return pending


class _CpuAttention:
    """Use uniform attention features so the output delta identifies the scale on every row."""

    zero_copy_segment = False
    segment_projected_width = 16

    def __init__(self, adapter):
        self.pair = adapter.projections["o_proj"]
        self.input_scales = []
        self.query_scales = []
        self.output_scales = []

    def __call__(self, x, *args, token_scale, **kwargs):
        self.output_scales.append(token_scale)
        features = x.new_ones((len(x), self.pair.lora_a.shape[1]))
        return self.pair.apply(x.new_zeros((len(x), 16)), features, token_scale)

    output_shard = attend_prepared_shard = attend_selected_shard = __call__

    def project_input_shard(self, x, *, token_scale, **kwargs):
        self.input_scales.append(token_scale)
        return x, x, x

    def summarize_segment(self, a, b, *args, **kwargs):
        return (a, b), a

    def finalize_segment(self, summary, *args, **kwargs):
        a, b = summary
        live = torch.tensor([len(a)])
        return (a, live, a, a) if b is None else (a, b, live, live, a, b)

    def project_shard(self, x, *, token_scale):
        self.input_scales.append(token_scale)
        return x, x, x, x

    def prepare_query_shard(self, x, *, token_scale, **kwargs):
        self.query_scales.append(token_scale)
        return x

    def finish_query_shard(self, pending, x, cache, **kwargs):
        return self.prepare_query_shard(x, **kwargs)

    def finish_select_shards(self, pending, a, wa, pa, b, wb, pb, *args, **kwargs):
        return (a, pa), (b, pb)

    def pack_initial_state(self, metadata):
        return metadata.num_tokens

    def pack_conv_halo(self, x, metadata):
        return x

    def project_gate_shard(self, x, **kwargs):
        return x

    project_forget_shard = project_gate_shard

    def commit_state(self, state, conv, metadata):
        self.committed = state

    def write_and_gather_pools(self, cache, metadata):
        return cache, cache

    write_and_gather_context = write_and_gather_pools

    def gather_slab(self, metadata, end):
        return end

    def select_shard(self, query, weights, positions, cache, **kwargs):
        return query, positions

    def start_query_shard(self, *args, **kwargs):
        return None

    start_select_shards = start_query_shard


@pytest.mark.parametrize("index", [0, 1], ids=["mla", "kda"])
@pytest.mark.parametrize("pipelined,row_owned,quarters", [
    (False, False, False), (False, True, False), (True, False, False), (True, True, False), (True, True, True),
])
def test_decoder_layer_scales_reach_projection_rows(tmp_path, monkeypatch, index, pipelined, row_owned, quarters):
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    shard = TensorParallelShard(1, 2)
    width = SHAPES[index, "o_proj"][1]
    adapter = _load(_save(tmp_path, _native(index, "o_proj", shape=(16, width))), shard)
    layer = object.__new__(decoder.PreparedGlmLayer)
    layer.attention_lora = adapter.layers[index].for_shard(shard, row_owned=row_owned)
    layer.attention = _CpuAttention(layer.attention_lora)
    layer.module = SimpleNamespace(block_type=BLOCKS[index])
    layer.steering = None
    layer.row_shard_kda, layer.row_shard_mla = row_owned and index == 1, row_owned and index == 0
    layer.has_carry = layer.contiguous_shards = False
    layer.mlp_quarters = quarters
    layer.half_tokens, layer.shard_tokens, layer.q_shard_tokens = 8, 4, 2
    layer.attention_hc = lambda x: (x, x, x, x[:, 0])
    layer.mlp_hc = lambda att, *carry: (*carry, att)
    layer.mlp = torch.nn.Identity()
    outputs = []

    def post(x, *carry):
        outputs.append(x)
        return x

    layer.post = post
    # Rank 1 owns the second half of each gathered block. Uniform features make both halves identical.
    gather = _CpuCollective(lambda x: x.repeat(2, 1))
    reduce = _CpuCollective(lambda x: x.chunk(2)[1])
    local = _CpuCollective()
    layer.attention_gather = layer.attention_gather_b = gather
    layer.cr_attention_gather_a = layer.cr_attention_gather_b = gather
    layer.attention_reduce = layer.cr_attention_reduce_a = layer.cr_attention_reduce_b = reduce
    layer.sinit_gather = layer.halo_gather = layer.scan_gather = layer.cache_gather = local
    layer.cr_sinit_gather = layer.cr_halo_gather = layer.cr_scan_gather = local
    layer.cr_cache_gather_a = layer.cr_cache_gather_b = layer.cache_gather_b = local
    layer.mlp_gather = None
    layer.mlp_reduce = layer.cr_mlp_reduce_a = layer.cr_mlp_reduce_b = local
    layer.cr_mlp_gather_a = layer.cr_mlp_gather_b = local
    monkeypatch.setattr(stack, "order_barrier", lambda *args: None)
    monkeypatch.setattr(decoder, "order_barrier", lambda *args: None)
    if quarters:
        ops = tuple(SimpleNamespace(handle=i, output_layout=((2, 16), (16, 1), torch.float32)) for i in range(4))
        layer.mlp_gather_q = layer.mlp_reduce_q = layer._ev_gather_q = layer._ev_reduce_q = ops
        layer.stream_handle, layer._ev_handoff = 0, ops[0]
        monkeypatch.setattr(decoder, "stream_event_wait", lambda *args: None)
        monkeypatch.setattr(decoder, "dma_gather_enqueue", lambda src, dst, *args: dst.copy_(src))
        monkeypatch.setattr(decoder, "dma_reduce_enqueue", lambda src, dst, *args: dst.copy_(src))

    dec = object.__new__(stack.PreparedDecoder)
    dec.weights = SimpleNamespace(tree=SimpleNamespace(model=SimpleNamespace(language_model=None)),
                                  attention_lora=adapter, steering=None)
    dec.embedding = lambda token_ids, num_rows: torch.ones(len(token_ids), 16)
    dec._tiered_moe = dec.vision = None
    dec.mode, dec.device, dec.layers = "prefill", CPU, [layer]
    dec.pipelined, dec.mlp_quarters, dec.need_final_norm = pipelined, quarters, False
    dec.half_tokens = 8
    dec.shard_rows_a, dec.shard_rows_b = torch.arange(4, 8), torch.arange(12, 16)
    dec.shard_rows = torch.arange(8, 16)
    dec.weight_gather = SimpleNamespace(async_roce=False, gather_sync=lambda *args, **kw: adapter) if row_owned else None
    scales = torch.arange(16, dtype=torch.float32).reshape(-1, 1) / 16
    scales[12] = 0
    metadata = SimpleNamespace(token_ids=torch.arange(16), indexed=SimpleNamespace(positions=torch.arange(16)),
                               recurrent=DeltaMetadata.allocate(1, CPU), steering_scale=scales)
    metadata.recurrent.num_tokens.fill_(16)
    metadata.recurrent.num_seqs.fill_(1)
    dec(metadata)
    owned = scales[torch.cat((dec.shard_rows_a, dec.shard_rows_b)) if pipelined else dec.shard_rows]
    assert torch.equal(torch.cat(layer.attention.output_scales), owned if row_owned else scales)
    if row_owned:
        assert torch.equal(torch.cat(layer.attention.input_scales), owned)
        if index == 0 and pipelined:
            assert torch.equal(torch.cat(layer.attention.query_scales), owned)
    expected = owned * (2 * width if row_owned else width)
    torch.testing.assert_close(torch.cat(outputs), expected.expand(-1, 16))
    metadata.steering_scale = None
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        dec(metadata)


@pytest.mark.parametrize("target", [None, "q_proj", "o_proj"])
def test_kda_prefill_keeps_encoded_base_and_only_writes_needed_rows(tmp_path, monkeypatch, target):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import gated_norm, sm103_projection
    from hyperflare_recipes.recipes.glm53 import kda

    rows, heads = 128, 16
    width = heads * 128
    scratch = kda.KDAScratch.allocate(rows, heads, CPU)
    state = kda.DeltaState.allocate(2, CPU, heads=heads, channels=3 * width)
    metadata = kda.DeltaMetadata.allocate(1, CPU)
    module = SimpleNamespace(num_heads=64, head_dim=128, conv_kernel_size=4,
                             o_norm=SimpleNamespace(activation="sigmoid", variance_epsilon=1e-6),
                             forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0))
    source = SimpleNamespace(ndim=2, shape=(rows, 4096), dtype=torch.bfloat16, device=torch.device("cuda:0"))
    weights = dict(input_proj=object(), f_b_proj=object(), g_a_proj=object(), g_b_proj=object(),
                   o_proj=MXFP8LinearWeight(None, width, width, 4096), A_log=torch.ones(heads),
                   dt_bias=torch.ones(width))
    weights.update({"o_norm.weight": torch.ones(128), "conv1d.weight": torch.ones(3 * width, 4)})
    # Keep the real scratch, projection selection and norm declaration. No device plans run on CPU.
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda device: False)
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", mxfp8.MXFP8Rows)
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda storage: storage)
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda kernel, *args, **kwargs: kernel)
    monkeypatch.setattr(kda, "prepare_projection", lambda *args, **kwargs: SimpleNamespace(**kwargs))
    for backend in (kda.short_conv, kda.kda_prefill):
        monkeypatch.setattr(backend, "invocation_from_tensors", lambda **inputs: inputs)
        monkeypatch.setattr(backend, "plan", lambda caps, invocation: (caps, invocation))
    monkeypatch.setattr(kda, "prepare_sequence_binding", lambda plan, *args, **kwargs: plan)
    adapter = None if target is None else _load(_save(tmp_path, _native(1, target, shape=SHAPES[1, target]))).layers[1]
    prepared = PreparedGlmKDA(module, weights, source, scratch, state, metadata, mode="prefill", session=None,
                              name="kda", workspace=SimpleNamespace(overlap=False), attention_lora=adapter)
    norm = prepared.output_norm.functional(dynamic_live=True)
    assert norm.encoded and prepared.projections["o_proj"].encoded is scratch.shared_encoded_o_proj(rows)
    assert norm.writes_output == (target == "o_proj")


def test_encoded_kda_delta_reads_gated_rows_not_recurrence(tmp_path):
    op = object.__new__(PreparedGlmKDA)
    op.attention_lora = _load(_save(tmp_path, _native(1, "o_proj", shape=(16, 24)))).layers[1]
    rec = torch.ones(3, 4, 6, dtype=torch.bfloat16)
    scale = torch.tensor([[0.0], [0.5], [1.0]])

    class EncodedProjection:
        encoded_layout = [((3, 16), torch.float32)]

        def __call__(self, source, *, encoded_bases, weight):
            assert source.data_ptr() == rec.data_ptr()
            return encoded_bases[0]

    def norm(x, z, *, encoded_bases, live):
        encoded_bases[0].fill_(5)
        return x * z

    norm.encoded = True
    op.output_norm = norm
    op.projections = {"o_proj": EncodedProjection()}
    result = op._project_output(rec, rec * 3, torch.tensor([3]), token_scale=scale)
    torch.testing.assert_close(result, (5 + scale * 144).expand(3, 16))


@pytest.mark.parametrize("target", [None, "q_b_proj", "kv_a_proj_with_mqa", "o_proj"])
def test_mla_decode_query_overlap_preserves_query_adapter(tmp_path, monkeypatch, target):
    from hyperflare_recipes.recipes.glm53 import mla

    module = SimpleNamespace(num_heads=64, q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=256,
                             qk_rope_head_dim=0, v_head_dim=256, indexer=object(), skip_topk=False, scaling=1.0,
                             get_submodule=lambda name: SimpleNamespace())
    scratch = mla.MLAScratch.allocate(2, 16, 1, "decode", CPU)
    state = mla.MLAState.allocate(1, 2, CPU)
    metadata = mla.IndexMetadata.allocate(2, 2, 1, CPU)
    weights = {"q_b_proj": torch.empty(4096, 1536, device="meta"), "kv_b_proj": torch.empty(8192, 512, device="meta"),
               "q_a_layernorm.weight": torch.ones(1536), "kv_a_layernorm.weight": torch.ones(512),
               "qkv_a_proj": object(), "o_proj": object()}
    workspace = SimpleNamespace(overlap=True, auxiliary_stream=SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(mla, "prepare_projection", lambda *args, **kw: SimpleNamespace(bias=None))
    monkeypatch.setattr(mla, "PreparedGlmIndexer", lambda *args, **kw: SimpleNamespace(scratch_plans=()))
    for name in ("BatchedUnquantizedProjection", "PreparedLatentCacheWriter", "PreparedSparseMLA"):
        monkeypatch.setattr(mla, name, lambda *args, **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(mla.sparse_mla, "Caps", SimpleNamespace)
    finalizers = []
    monkeypatch.setattr(mla, "register_finalizer", lambda session, fn, **kw: finalizers.append(fn))
    adapter = None if target is None else _load(_save(tmp_path, _native(0, target, shape=SHAPES[0, target]))).layers[0]
    prepared = PreparedGlmMLA(module, weights, torch.ones(2, 4096, dtype=torch.bfloat16), scratch, state, metadata,
                              mode="decode", session=None, name="mla", workspace=workspace, attention_lora=adapter)
    assert isinstance(prepared.query_chain, mla.QueryChain)
    assert prepared.query_chain.projection is prepared.projections["q_b_proj"]
    assert prepared.query_chain.query_lora is (adapter.projections[target] if target == "q_b_proj" else None)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_cuda_query_chain_lora_auxiliary_stream_graph_replay():
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.linear import (
        BatchedUnquantizedProjection,
        UnquantizedProjection,
    )
    from hyperflare_recipes.recipes.glm53.lora import LoraProjection
    from hyperflare_recipes.recipes.glm53.mla import QueryChain

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(541)
    rows, inputs, heads, width, latent, rank = 4, 256, 2, 64, 32, 4

    # Small integers keep every partial sum of the 256-column down projection exact in BF16.
    def values(*shape):
        return torch.randint(-1, 2, shape, generator=gen, device=device).bfloat16()

    x = values(rows, inputs)
    q_b = values(heads * width, inputs)
    absorb_weight = values(heads, width, latent)
    a, b = values(rank, inputs), values(heads * width, rank)
    scale = torch.ones(rows, 1, device=device)
    query = x.new_empty((rows, heads, width))
    absorbed = x.new_empty((rows, heads, latent))
    gathered = x.new_empty((1,))
    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(device=device, checkpoint="glm53-query-lora", workload_schema="query-chain",
                                    numerical_policy="default", autotune_effort="off") as session:
        session.register_scratch(arena)
        projection = UnquantizedProjection(x, q_b, query.flatten(1), session=session, name="q_b_proj")
        absorb = BatchedUnquantizedProjection(query.transpose(0, 1), absorb_weight, absorbed.transpose(0, 1),
                                              major="n", session=session, name="absorb_query")

        def prepare(adapter):
            chain = QueryChain(projection, absorb, x, query, absorbed, session=session, workspace=arena,
                               parallel_plans=(), query_lora=adapter)
            return chain.functional(session=session)

        plain, adapted = prepare(None), prepare(LoraProjection(a, b))
        session.tune()
        stream = torch.cuda.Stream(device=device)
        assert arena.auxiliary_stream.cuda_stream != stream.cuda_stream
        arena.release_preparation()

        def run(chain):
            pending = chain.start(x, query, absorbed, gathered, token_scale=scale)
            result = chain.finish(pending, x)
            # Consume both outputs on the capture stream immediately after the join.
            return query.clone(), result.clone()

        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            base_query, base_absorbed = run(plain)
            run(adapted)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            actual_query, actual_absorbed = run(adapted)
        try:
            base = x @ q_b.T
            coeff = x.float() @ a.float().T
            for gain in (0.0, 0.5, 1.0, 0.0):
                scale.zero_()
                scale[1::2].fill_(gain)
                query.fill_(torch.nan)
                absorbed.fill_(torch.nan)
                graph.replay()
                torch.cuda.synchronize(device)
                disabled = scale[:, 0] == 0
                for actual, original in ((actual_query, base_query), (actual_absorbed, base_absorbed)):
                    assert torch.equal(actual[disabled].view(torch.int16), original[disabled].view(torch.int16))
                delta = (coeff * scale).bfloat16().float() @ b.float().T
                expected_query = (base.float() + delta).bfloat16().view_as(query)
                expected_absorbed = torch.bmm(expected_query.transpose(0, 1), absorb_weight).transpose(0, 1)
                torch.testing.assert_close(actual_query, expected_query, rtol=0, atol=0)
                torch.testing.assert_close(actual_absorbed, expected_absorbed, rtol=0, atol=0)
                if gain:
                    assert not torch.equal(actual_absorbed, base_absorbed)
        finally:
            graph.reset()


class _CapturedLoraStage:
    def __call__(self, fused, x, a, b, scale):
        apply_scaled_lora(fused[:, 128:384], x, a, b, scale, inplace=True)
        return fused


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_captured_lora_replays_strided_projection(monkeypatch):
    from ignition.preparation.aot import aot_forward

    def forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA projection must use Triton")

    monkeypatch.setattr("hyperflare_recipes.components.steering._apply_lora_delta_torch", forbid_fallback)
    gen = torch.Generator(device="cuda").manual_seed(935)
    fused = torch.randn(40, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
    fused[0, 128:130] = torch.tensor([0x8000, 0x7FC1], device="cuda", dtype=torch.uint16).view(torch.bfloat16)
    original = fused.clone()
    x = torch.randn(40, 129, device="cuda", dtype=torch.bfloat16, generator=gen)
    a = torch.randn(17, 258, device="cuda", generator=gen)[:, :129]
    b = torch.randn(256, 17, device="cuda", generator=gen) * 0.01
    scale = torch.zeros(40, 1, device="cuda")
    args = (fused, x, a, b, scale)
    stage = _CapturedLoraStage()
    compiled = aot_forward(stage, example_args=args, options={"compile_threads": 1, "max_autotune": False})
    compiled(stage, args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(stage, args)
    for s in (0.0, 1.0, 0.5):
        fused.copy_(original)
        scale[17::2] = s
        graph.replay()
        torch.cuda.synchronize()
        expected = original.clone()
        reduced = x[17::2].float() @ a.bfloat16().float().T
        delta = (s * reduced).bfloat16().float() @ b.bfloat16().float().T
        expected[17::2, 128:384] = (original[17::2, 128:384].float() + delta).bfloat16()
        torch.testing.assert_close(fused, expected, rtol=0.02, atol=0.02, equal_nan=True)
        disabled = scale[:, 0] == 0
        assert torch.equal(fused[disabled].view(torch.uint16), original[disabled].view(torch.uint16))
