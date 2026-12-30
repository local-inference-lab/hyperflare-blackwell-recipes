# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact checkpoint partitioning for GLM tensor-parallel weights."""

import json
import os
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader, GroupedLinearWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.recipes.glm53 import weights as glm_weights
from hyperflare_recipes.recipes.glm53.weights import TEXT_PREFIX, GlmWeightLoader, _expert_scales
from hyperflare_recipes.reference.qwen38_quant import decode_csf_scales, decode_csf_slab_scales


@pytest.fixture(scope="module")
def manifest():
    snapshot = Path(os.environ.get("FLARE_GLM53_SNAPSHOT",
        "/data/checkpoint-releases/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD"))
    if not snapshot.is_dir():
        pytest.skip("GLM 5.3 Flash checkpoint is not available")
    return inspect_indexed_checkpoint(snapshot)


def read(manifest, name, extent=None):
    with safe_open(str(manifest.snapshot / manifest.tensors[name].shard), framework="pt") as source:
        if extent is not None:
            return source.get_slice(name)[extent].clone()
        return source.get_tensor(name).clone()


def declaration(manifest, prefix):
    """The checkpoint's quantization declaration of a layer prefix, or None when it declares none."""
    config = json.loads((manifest.snapshot / "config.json").read_text())
    return config["quantization_config"]["quantized_layers"].get(prefix)


@pytest.mark.parametrize("world", [2, 4])
def test_tp_partitions_cover_checkpoint_exactly(world):
    for extent, alignment in ((64, 1), (8192, 128), (16384, 256), (32768, 512), (2048, 128)):
        partitions = [TensorParallelShard(rank, world).partition(extent, alignment=alignment)
                      for rank in range(world)]
        assert partitions[0][0] == 0 and partitions[-1][1] == extent
        assert all(a[1] == b[0] for a, b in pairwise(partitions))
        assert all(a % alignment == b % alignment == 0 for a, b in partitions)


@pytest.mark.parametrize("rank,world", [(1, 1), (0, 0), (-1, 2), (2, 2), (True, 2)])
def test_invalid_tp(rank, world):
    with pytest.raises(ValueError, match="positive world size and a rank within it"):
        TensorParallelShard(rank, world)


def test_loader_construction_leaves_cuda_uninitialized(manifest):
    initialized = torch.cuda.is_initialized()
    loader = GlmWeightLoader(manifest, "cuda:0", shard=TensorParallelShard(0, 2))
    with pytest.raises(RuntimeError, match="open GlmWeightLoader"):
        loader.load_tensor(f"{TEXT_PREFIX}.embed_tokens.weight")
    assert torch.cuda.is_initialized() == initialized


def _attention_manifest(tmp_path, layer_types):
    config = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"first_k_dense_replace": 3, "layer_types": layer_types},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return SimpleNamespace(snapshot=tmp_path)


@pytest.mark.parametrize("layer_types", [
    ["linear_attention"] * 44,
    ["indexed_attention"] * 46,
    ["linear_attention"] * 44 + ["unknown_attention"],
    ["linear_attention"] * 44 + ["sliding_attention"],
    "linear_attention",
])
def test_glm_loader_rejects_invalid_layer_types(tmp_path, layer_types):
    with pytest.raises(ValueError, match="layer_types"):
        GlmWeightLoader(_attention_manifest(tmp_path, layer_types), "cpu", shard=TensorParallelShard(0, 1))


@pytest.mark.parametrize("last_type,last_projection", [
    ("linear_attention", "f_b_proj"),
    ("indexed_attention", "indexer.wq_b"),
    ("deepseek_sparse_attention", "indexer.wq_b"),
])
def test_glm_loader_routes_nonperiodic_decoder_and_mtp_attention(tmp_path, last_type, last_projection):
    # Stop at the checkpoint boundary, before any device transfer.
    class ProjectionReader(GlmWeightLoader):
        def load_linear(self, prefix, **kwargs):
            raise KeyError(prefix)

    kinds = ["indexed_attention"] + ["linear_attention"] * 43 + [last_type]
    loader = ProjectionReader(_attention_manifest(tmp_path, kinds), "cpu", shard=TensorParallelShard(1, 2))
    for layer, projection in ((0, "indexer.wq_b"), (3, "f_b_proj"), (44, last_projection), (45, "indexer.wq_b")):
        with pytest.raises(KeyError) as exc:
            loader.load_attention(layer)
        assert exc.value.args == (f"{TEXT_PREFIX}.layers.{layer}.self_attn.{projection}",)


# Routed-expert declarations of both checkpoints: the NVIDIA checkpoint's layers 3..44 declare compressed
# scales and its draft layer W4A16; the calibrated checkpoint declares plain NVFP4 and an MXFP8 draft layer.
NVIDIA_CSF = {"group_size": 16, "quant_algo": "NVFP4", "weight_scale_encoding": "csf_32x2_v1"}
NVIDIA_DRAFT = {"group_size": 16, "quant_algo": "W4A16_NVFP4"}
PLAIN_NVFP4 = {"group_size": 16, "quant_algo": "NVFP4"}
MXFP8_DRAFT = {"group_size": 32, "quant_algo": "MXFP8"}
# layer, declaration, expert activation, expert loader, whether prefill binds A4 launches
EXPERT_SELECTION = [
    (3, NVIDIA_CSF, "a4", "load_nvfp4_experts", False),
    (3, NVIDIA_CSF, "a16", "load_nvfp4_experts", True),
    (45, NVIDIA_DRAFT, "a16", "load_fp4_experts", False),
    (3, PLAIN_NVFP4, "a4", "load_fp4_experts", False),
    (45, MXFP8_DRAFT, "a16", "load_mxfp8_experts", False),
]


def selection_loader(monkeypatch, layer, declaration, activation):
    loader = object.__new__(GlmWeightLoader)
    DirectWeightLoader.__init__(loader, SimpleNamespace(), "cpu")
    loader.__dict__["quantization"] = {f"{TEXT_PREFIX}.layers.{layer}.mlp.experts": declaration}
    loader.shard, loader.expert_activation = TensorParallelShard(0, 4), activation
    chosen = []
    for name in ("load_mxfp8_experts", "load_fp4_experts", "load_nvfp4_experts"):
        monkeypatch.setattr(loader, name, lambda prefixes, *, _name=name, **kwargs: chosen.append(_name) or _name)
    monkeypatch.setattr(glm_weights, "_expert_scales", lambda sources, prefixes: None)
    return loader, chosen


@pytest.mark.parametrize("layer,declaration,activation,expected,a4_prefill", EXPERT_SELECTION)
def test_load_mlp_classifies_experts_without_rejecting_a_declaration(monkeypatch, layer, declaration, activation,
                                                                     expected, a4_prefill):
    """Classification only: the three expert loaders are replaced, as no one snapshot declares all five shapes.

    The CUDA tests below drive the real loaders on each snapshot and check the plan they produce: compressed
    scales (test_actual_nvfp4_shards_and_shared_scale_storage), plain NVFP4 and W4A16 experts
    (test_plain_scale_nvfp4_experts_preserve_packed_weights) and MXFP8 experts
    (test_mxfp8_draft_experts_preserve_tp_partitions).
    """
    loader, chosen = selection_loader(monkeypatch, layer, declaration, activation)
    for name in ("load_tensor", "load_linear_group", "_projection"):
        monkeypatch.setattr(loader, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "load_tensors", lambda names, **kwargs: (None,) * len(names))
    mlp = loader.load_mlp(layer)
    assert chosen == [expected]
    assert mlp.experts_a4_prefill is a4_prefill


@pytest.mark.parametrize("prefill,weights_a4,expected_a4,expected_terms", [
    (True, True, True, 2),
    (False, True, False, None),
    (True, False, False, None),
    (False, False, False, None),
])
def test_glm_moe_uses_two_term_a4_only_during_a4_prefill(
    monkeypatch, prefill, weights_a4, expected_a4, expected_terms,
):
    from hyperflare_recipes.recipes.glm53 import moe
    from ignition.preparation.scratch import ScratchArena

    captured = {}

    class Stub:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    def record_experts(*args, **kwargs):
        captured["a4_prefill"] = kwargs["a4_prefill"]
        captured["a4_prefill_terms"] = kwargs["a4_prefill_terms"]
        return Stub()

    monkeypatch.setattr(moe, "UnquantizedProjection", Stub)
    monkeypatch.setattr(moe, "PreparedRouter", Stub)
    monkeypatch.setattr(moe, "PreparedMLP", Stub)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", record_experts)
    gate = SimpleNamespace(num_group=1, topk_group=1, top_k=8, num_experts=288,
                           norm_topk_prob=True, routed_scaling_factor=2.5)
    weights = SimpleNamespace(
        router=torch.zeros((288, 4096), dtype=torch.bfloat16),
        correction=torch.zeros(288),
        shared=None,
        experts_a4_prefill=weights_a4,
        experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=512),
    )
    source = torch.zeros((4, 4096), dtype=torch.bfloat16)
    moe.PreparedGlmMoe(
        SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
        source, weights, moe.MoeScratch.allocate(4, 4, "cpu"),
        session=None, name="moe", workspace=ScratchArena("cpu", overlap=False), prefill=prefill,
    )
    assert captured == {"a4_prefill": expected_a4, "a4_prefill_terms": expected_terms}


@pytest.mark.parametrize(
    "activation,sm103_device,expected_a4_prefill",
    [("a16", False, True), ("a16", True, None), ("a4", False, None)],
)
def test_glm_csf_loader_declares_a4_prefill_capability_without_env(
    monkeypatch, activation, sm103_device, expected_a4_prefill
):
    from hyperflare_recipes.components import sm103 as sm103_mod

    monkeypatch.delenv("B12X_FUSED_MOE_W4A16_KEEP_A4_SCALES", raising=False)
    monkeypatch.setattr(sm103_mod, "is_sm103", lambda _device: sm103_device)
    seen = {}
    loader = GlmWeightLoader.__new__(GlmWeightLoader)
    loader.device = torch.device("cuda:0" if sm103_device else "cpu")
    loader.quantization = {f"{TEXT_PREFIX}.layers.3.mlp.experts": NVIDIA_CSF}
    loader.shard = TensorParallelShard(0, 1)
    loader.expert_activation = activation
    loader._sources = {}
    monkeypatch.setattr("hyperflare_recipes.recipes.glm53.weights._expert_scales", lambda _sources, _prefixes: ())
    monkeypatch.setattr(
        loader,
        "load_nvfp4_experts",
        lambda *args, **kwargs: seen.update(kwargs) or "loaded",
    )
    assert loader.load_experts(3, expert_ids=(0,)) == "loaded"
    assert seen["activation_mode"] == activation
    assert seen["a4_prefill"] is expected_a4_prefill


def test_glm_explicit_sm103_a16_disables_a4_prefill_while_preserving_component_guard(monkeypatch):
    from hyperflare_recipes.components import sm103 as sm103_mod

    monkeypatch.setattr(sm103_mod, "is_sm103", lambda _device: True)
    loader, chosen = selection_loader(monkeypatch, 3, NVIDIA_CSF, "a16")
    for name in ("load_tensor", "load_linear_group", "_projection"):
        monkeypatch.setattr(loader, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "load_tensors", lambda names, **kwargs: (None,) * len(names))
    mlp = loader.load_mlp(3)
    assert chosen == ["load_nvfp4_experts"]
    assert mlp.experts_a4_prefill is False

    # Direct load_nvfp4_experts(a4_prefill=True) on SM103 still raises ValueError.
    direct = DirectWeightLoader.__new__(DirectWeightLoader)
    direct.device = torch.device("cuda:0")
    direct._session = object()
    with pytest.raises(ValueError, match="calibrated A4 prefill requires SM120/121"):
        direct.load_nvfp4_experts(
            ("expert.0",),
            hidden_size=128,
            intermediate_size=128,
            scale_vectors=(),
            activation_mode="a16",
            a4_prefill=True,
        )


class ProceededPastRefusal(Exception):
    pass


@pytest.mark.parametrize("sm103,declaration,mtp,refused", [
    (True, MXFP8_DRAFT, True, True), (False, MXFP8_DRAFT, True, False),
    (True, NVIDIA_DRAFT, True, False), (True, MXFP8_DRAFT, False, False)])
def test_mxfp8_draft_experts_are_refused_on_sm103_before_any_layer_loads(monkeypatch, sm103, declaration, mtp,
                                                                          refused):
    """Drive ModelWeights.load with a loader that fails on the first tensor request."""
    from hyperflare_recipes.components import sm103 as capability
    from hyperflare_recipes.recipes.glm53 import model

    class Loader:
        quantization = {f"{TEXT_PREFIX}.layers.45.mlp.experts": declaration}

        def __init__(self, *args, **options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

        def __getattr__(self, name):
            raise ProceededPastRefusal(name)

    monkeypatch.setattr(capability, "is_sm103", lambda device: sm103)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: next(iter(glm_weights.SUPPORTED_CAPABILITIES)))
    monkeypatch.setattr(glm_weights, "GlmWeightLoader", Loader)
    monkeypatch.setattr(glm_weights, "allocated_tensor_bytes", lambda device: 0)
    monkeypatch.setattr(model, "create_model_tree",
                        lambda snapshot: SimpleNamespace(get_submodule=lambda path: SimpleNamespace()))
    arguments = (SimpleNamespace(snapshot=Path("unused")), "cuda:0")
    if refused:
        with pytest.raises(ValueError, match="draft layer stores MXFP8 experts.*--no-mtp"):
            glm_weights.ModelWeights.load(*arguments, shard=TensorParallelShard(0, 4), mtp=mtp)
    else:
        with pytest.raises(ProceededPastRefusal):
            glm_weights.ModelWeights.load(*arguments, shard=TensorParallelShard(0, 4), mtp=mtp)


def test_gate_up_activation_scale_uses_larger_calibration():
    values = {f"expert.{name}.{suffix}": torch.tensor(value) for name in ("up_proj", "gate_proj", "down_proj")
              for suffix, value in (("input_scale", .25), ("weight_scale_2", .01))}
    values["expert.gate_proj.input_scale"] = torch.tensor(.5)
    scales = _expert_scales(values, ("expert",))
    assert scales[2].item() == 2
    assert scales[3].item() == 4
    values["expert.gate_proj.weight_scale_2"] *= 2
    with pytest.raises(ValueError, match="global scales differ"):
        _expert_scales(values, ("expert",))


cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                         reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")


@cuda
def test_bf16_text_projections_preserve_tp_partitions(manifest):
    if manifest.tensors["lm_head.weight"].dtype != "BF16":
        pytest.skip("requires BF16 GLM text projections")
    shard = TensorParallelShard(3, 4)
    kda = f"{TEXT_PREFIX}.layers.0.self_attn"
    dense = f"{TEXT_PREFIX}.layers.0.mlp"
    shared = f"{TEXT_PREFIX}.layers.3.mlp.shared_experts"
    with GlmWeightLoader(manifest, "cuda:0", shard=shard,
                         prefixes=tuple(p + "." for p in (kda, dense, f"{TEXT_PREFIX}.layers.3.mlp"))) as loader:
        attention, mlp = loader.load_attention(0), loader.load_mlp(0)
        # The recipe's own partition of the shared experts, loaded with the routed experts of layer 3.
        moe = loader.load_mlp(3)
        extent = shard.partition(2048, alignment=128)
        shared_up, shared_down = moe.shared.gate_up, moe.shared.down
        assert loader._session.torch_copy_bytes == 0
    mla = f"{TEXT_PREFIX}.layers.3.self_attn"
    with GlmWeightLoader(manifest, "cuda:0", shard=shard, prefixes=(mla + ".",)) as loader:
        latent = loader.load_attention(3)
        assert loader._session.torch_copy_bytes == 0
    for name, width in (("q_b_proj", 16384), ("kv_b_proj", 32768)):
        assert latent[name].dtype == torch.bfloat16
        assert torch.equal(latent[name].cpu(), read(manifest, f"{mla}.{name}.weight", slice(*shard.partition(width))))
    assert latent["o_proj"].dtype == torch.bfloat16
    assert torch.equal(latent["o_proj"].cpu(),
                       read(manifest, mla + ".o_proj.weight", (slice(None), slice(*shard.partition(16384)))))
    channels, heads = shard.partition(8192), shard.partition(64)
    expected = torch.cat([read(manifest, kda + "." + name + ".weight", slice(*rows) if rows else None)
        for name, rows in (("q_proj", channels), ("k_proj", channels), ("v_proj", channels),
                           ("b_proj", heads), ("f_a_proj", None))])
    assert attention["input_proj"].dtype == torch.bfloat16
    assert torch.equal(attention["input_proj"].cpu(), expected)
    for prefix, up, down, rows in ((dense, mlp.gate_up, mlp.down, shard.partition(12288)),
                                    (shared, shared_up, shared_down, extent)):
        assert up.dtype == down.dtype == torch.bfloat16
        assert torch.equal(up.cpu(), torch.cat([read(manifest, prefix + "." + name + ".weight", slice(*rows))
                                                for name in ("gate_proj", "up_proj")]))
        assert torch.equal(down.cpu(), read(manifest, prefix + ".down_proj.weight", (slice(None), slice(*rows))))


@cuda
def test_mxfp8_draft_experts_preserve_tp_partitions(manifest):
    import json
    from b12x._lib.intrinsics.reference import swizzle_block_scale

    prefix = f"{TEXT_PREFIX}.layers.45.mlp.experts"
    declarations = json.loads((manifest.snapshot / "config.json").read_text())["quantization_config"]["quantized_layers"]
    if declarations[prefix]["quant_algo"] != "MXFP8":
        pytest.skip("requires MXFP8 GLM draft experts")
    shard = TensorParallelShard(3, 4)
    with GlmWeightLoader(manifest, "cuda:0", shard=shard, prefixes=(prefix + ".",)) as loader:
        experts = loader.load_experts(45)
        assert loader._session.torch_copy_bytes == 0
    assert experts.plan.activation.mode == "a8" and experts.plan.activation.swiglu_limit == 10
    first, last = shard.partition(2048, alignment=128)
    local = last - first
    for expert in (0, 287):
        for projection, values, scales in (
            ("up_proj", experts._impl.w1_fp4[expert, :local], experts._impl.w1_blockscale[expert, :local]),
            ("gate_proj", experts._impl.w1_fp4[expert, local:], experts._impl.w1_blockscale[expert, local:]),
            ("down_proj", experts._impl.w2_fp4[expert], experts._impl.w2_blockscale[expert]),
        ):
            rows = (slice(None), slice(first, last)) if projection == "down_proj" else (slice(first, last), slice(None))
            blocks = (slice(None), slice(first // 32, last // 32)) if projection == "down_proj" else rows
            name = f"{prefix}.{expert}.{projection}"
            assert torch.equal(values.cpu().view(torch.uint8), read(manifest, name + ".weight", rows).view(torch.uint8))
            expected_scales = swizzle_block_scale(read(manifest, name + ".weight_scale", blocks))
            assert torch.equal(scales.cpu().view(torch.uint8), expected_scales.view(torch.uint8))


@cuda
def test_nvfp4_draft_head_bytes_match_the_declared_expansion():
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_head
    from ignition.preparation.persistent import allocated_tensor_bytes
    from hyperflare_recipes.recipes import resolve

    device = torch.device("cuda:0")
    shard = torch.randn(154880 // 4, 4096, device=device).bfloat16()
    before = allocated_tensor_bytes(device)
    head = nvfp4_draft_head(shard)
    torch.cuda.synchronize(device)
    # Four shards, each within the allocator's 512-byte rounding of the declared bytes.
    declared = resolve("glm-5.3-flash-nvfp4").checkpoint.expansion_bytes
    measured = 4 * (allocated_tensor_bytes(device) - before)
    assert abs(measured - declared) <= 4 * 512, (measured, declared, type(head))


def assert_projection(manifest, packed, name, *, rows=None, columns=None, output_rows=None):
    """Compare a loaded projection with its checkpoint slice across BF16, block-FP8, MXFP8, NVFP4, and grouped weights."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight

    if output_rows is not None:
        start, stop = output_rows
        if start < 0 or start >= stop:
            raise AssertionError(f"{name}: invalid output_rows {output_rows}")
    if isinstance(packed, GroupedLinearWeights):
        if output_rows is None:
            raise AssertionError(f"{name}: grouped projection requires an output_rows slice")
        start, stop = output_rows
        offset = 0
        for part, width in zip(packed.parts, packed.widths, strict=True):
            end = offset + width
            if start >= offset and stop <= end:
                part_rows = None if (start == offset and stop == end) else (start - offset, stop - offset)
                return assert_projection(manifest, part, name, rows=rows, columns=columns, output_rows=part_rows)
            offset = end
        raise AssertionError(f"{name}: output_rows {output_rows} does not fit within grouped widths {packed.widths}")
    if isinstance(packed, BlockFP8Weight):
        return assert_block_fp8(manifest, packed, name, rows=rows, columns=columns, output_rows=output_rows)
    if isinstance(packed, MXFP8LinearWeight):
        return assert_mxfp8(manifest, packed, name, rows=rows, columns=columns, output_rows=output_rows)
    if isinstance(packed, NVFP4LinearWeight):
        return assert_nvfp4(manifest, packed, name, rows=rows, columns=columns, output_rows=output_rows)
    if not isinstance(packed, torch.Tensor):
        raise AssertionError(f"{name}: unsupported projection container {type(packed).__name__}")
    expected = read(manifest, name + ".weight", (slice(None) if rows is None else slice(*rows),
                                                 slice(None) if columns is None else slice(*columns)))
    actual = packed.cpu() if output_rows is None else packed[slice(*output_rows)].cpu()
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def assert_block_fp8(manifest, packed, name, *, rows=None, columns=None, output_rows=None):
    for label, extent in (("rows", rows), ("columns", columns), ("output_rows", output_rows)):
        if extent is not None:
            start, stop = extent
            assert 0 <= start < stop and start % 128 == 0 and stop % 128 == 0, (
                f"{name}: BlockFP8Weight {label} {extent} must be positive and 128-aligned"
            )
    row_slice = slice(None) if rows is None else slice(*rows)
    col_slice = slice(None) if columns is None else slice(*columns)
    expected = read(manifest, name + ".weight", (row_slice, col_slice)).view(torch.uint8)
    raw_scales = read(manifest, name + ".weight_scale")
    raw_scales = raw_scales.reshape(raw_scales.shape[0], -1)
    scale_rows = slice(None) if rows is None else slice(rows[0] // 128, rows[1] // 128)
    scale_cols = slice(None) if columns is None else slice(columns[0] // 128, columns[1] // 128)
    expected_scales = raw_scales[scale_rows, scale_cols]
    actual = packed.values.cpu().view(torch.uint8)
    scales = packed.scales.cpu()
    if output_rows is not None:
        start, stop = output_rows
        actual = actual[start:stop]
        scales = scales[start // 128:stop // 128]
    assert packed.values.dtype == torch.float8_e4m3fn
    assert torch.equal(actual, expected)
    assert scales.dtype == expected_scales.dtype == torch.float32
    assert torch.equal(scales, expected_scales)


def assert_mxfp8(manifest, packed, name, *, rows=None, columns=None, output_rows=None):
    rows = slice(None) if rows is None else slice(*rows)
    columns = slice(None) if columns is None else slice(*columns)
    expected = read(manifest, name + ".weight", (rows, columns)).view(torch.uint8)
    scale_columns = slice(None) if columns.start is None else slice(columns.start // 32, columns.stop // 32)
    expected_scales = read(manifest, name + ".weight_scale", (rows, scale_columns))
    actual = packed.weight.values.view(torch.uint8).reshape(packed.out_features, -1).cpu()
    scales = packed.weight.scale_rows.view(torch.uint8).reshape(packed.out_features, -1).cpu()
    if output_rows is not None:
        actual, scales = actual[slice(*output_rows)], scales[slice(*output_rows)]
    assert torch.equal(actual[:, :expected.shape[1]], expected)
    assert torch.equal(scales[:, :expected_scales.shape[1]], expected_scales)


def assert_nvfp4(manifest, packed, name, *, rows=None, columns=None, output_rows=None):
    from b12x.gemm.blockscaled import scale_storage

    if columns is not None:
        assert 0 <= columns[0] < columns[1] and columns[0] % 16 == 0 and columns[1] % 16 == 0, (
            f"{name}: NVFP4 columns {columns} must be positive and 16-aligned"
        )
    row_slice = slice(None) if rows is None else slice(*rows)
    col_slice = slice(None) if columns is None else slice(columns[0] // 2, columns[1] // 2)
    expected = read(manifest, name + ".weight", (row_slice, col_slice)).view(torch.uint8)
    actual = packed.values.view(torch.uint8).reshape(packed.out_features, -1).cpu()
    stored_k = actual.shape[1] * 2
    actual_slice = actual if output_rows is None else actual[slice(*output_rows)]
    assert torch.equal(actual_slice[:, :expected.shape[1]], expected)

    scale_col_slice = slice(None) if columns is None else slice(columns[0] // 16, columns[1] // 16)
    expected_scales = read(manifest, name + ".weight_scale", (row_slice, scale_col_slice))
    expected_scales = expected_scales[:expected.shape[0], :expected.shape[1] // 8]
    physical = scale_storage(packed.scale_mma, packed.out_features, stored_k, 16).cpu()
    m_tiles = (packed.out_features + 127) // 128
    k_tiles = (stored_k // 16 + 3) // 4
    logical_scales = (
        physical.reshape(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(m_tiles * 128, k_tiles * 4)[:packed.out_features, :stored_k // 16]
    )
    if output_rows is not None:
        logical_scales = logical_scales[slice(*output_rows)]
    assert torch.equal(logical_scales[:, :expected_scales.shape[1]], expected_scales.view(torch.uint8))

    assert torch.equal(packed.global_scale.cpu(), read(manifest, name + ".weight_scale_2"))
    config = json.loads((manifest.snapshot / "config.json").read_text())
    decl = config.get("quantization_config", {}).get("quantized_layers", {}).get(name)
    quant_algo = decl.get("quant_algo") if isinstance(decl, dict) else None
    if quant_algo == "NVFP4":
        assert packed.activation_global_scale is not None, f"{name}: NVFP4 projection missing activation_global_scale"
        assert torch.equal(packed.activation_global_scale.cpu(), read(manifest, name + ".input_scale").reciprocal())
    elif quant_algo == "W4A16_NVFP4":
        assert packed.activation_global_scale is None, (
            f"{name}: W4A16_NVFP4 projection should not set activation_global_scale"
        )
    elif name + ".input_scale" in manifest.tensors:
        assert packed.activation_global_scale is not None, (
            f"{name}: checkpoint has input_scale but activation_global_scale is None"
        )
        assert torch.equal(packed.activation_global_scale.cpu(), read(manifest, name + ".input_scale").reciprocal())


@cuda
@pytest.mark.parametrize("world,rank", [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_actual_dense_and_attention_shards(manifest, world, rank):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    shard = TensorParallelShard(rank, world)
    prefixes = tuple(f"{TEXT_PREFIX}.layers.{layer}." for layer in (0, 3))
    with GlmWeightLoader(manifest, "cuda:0", shard=shard, prefixes=prefixes) as loader:
        kda = loader.load_attention(0)
        mla = loader.load_attention(3)
        dense = loader.load_mlp(0)
        residual = loader.load_residual(3)
        assert loader._session.torch_copy_bytes == 0
    channels = shard.partition(8192)
    prefix = f"{TEXT_PREFIX}.layers.0.self_attn"
    width = channels[1] - channels[0]
    for index, name in enumerate(("q_proj", "k_proj", "v_proj")):
        assert_projection(manifest, kda["input_proj"], f"{prefix}.{name}", rows=channels,
                        output_rows=(index * width, (index + 1) * width))
    for name in ("f_b_proj", "g_b_proj"):
        assert_projection(manifest, kda[name], f"{prefix}.{name}", rows=channels)
    heads = 64 // world
    assert_projection(manifest, kda["input_proj"], f"{prefix}.b_proj", rows=shard.partition(64),
                    output_rows=(3 * width, 3 * width + heads))
    assert_projection(manifest, kda["input_proj"], f"{prefix}.f_a_proj",
                    output_rows=(3 * width + heads, 3 * width + heads + 128))
    assert_projection(manifest, kda["o_proj"], f"{prefix}.o_proj", columns=channels)
    assert_projection(manifest, kda["g_a_proj"], f"{prefix}.g_a_proj")
    expected_conv = torch.cat([read(manifest, f"{prefix}.{name}_conv1d.weight", slice(*channels))
                               for name in ("q", "k", "v")]).squeeze(1)
    assert torch.equal(kda["conv1d.weight"].cpu(), expected_conv)
    assert torch.equal(kda["A_log"].cpu(), read(manifest, prefix + ".A_log", slice(*shard.partition(64))))
    assert torch.equal(kda["dt_bias"].cpu(), read(manifest, prefix + ".dt_bias", slice(*channels)))
    prefix = f"{TEXT_PREFIX}.layers.3.self_attn"
    for name, width in (("q_b_proj", 16384), ("kv_b_proj", 32768)):
        assert_projection(manifest, mla[name], f"{prefix}.{name}", rows=shard.partition(width))
    assert_projection(manifest, mla["o_proj"], f"{prefix}.o_proj", columns=shard.partition(16384))
    assert_projection(manifest, mla["qkv_a_proj"], f"{prefix}.q_a_proj", output_rows=(0, 1536))
    assert_projection(manifest, mla["qkv_a_proj"], f"{prefix}.kv_a_proj_with_mqa", output_rows=(1536, 2048))
    assert_projection(manifest, mla["qkv_a_proj"], f"{prefix}.indexer.wk", output_rows=(2048, 2176))
    assert_projection(manifest, mla["qkv_a_proj"], f"{prefix}.indexer.weights_proj", output_rows=(2176, 2208))
    assert_projection(manifest, mla["indexer.wq_b"], f"{prefix}.indexer.wq_b")
    prefix = f"{TEXT_PREFIX}.layers.0.mlp"
    extent = shard.partition(12288)
    mlp_width = extent[1] - extent[0]
    assert_projection(manifest, dense.gate_up, f"{prefix}.gate_proj", rows=extent, output_rows=(0, mlp_width))
    assert_projection(manifest, dense.gate_up, f"{prefix}.up_proj", rows=extent, output_rows=(mlp_width, 2 * mlp_width))
    assert_projection(manifest, dense.down, f"{prefix}.down_proj", columns=extent)
    for name, value in residual.items():
        assert torch.equal(value.cpu(), read(manifest, f"{TEXT_PREFIX}.layers.3.{name}"))


def test_assert_projection_handles_grouped_bf16_block_fp8_mxfp8_and_nvfp4(tmp_path):
    from b12x._lib.intrinsics.reference import as_grouped_scale_view, swizzle_block_scale
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight, scale_storage
    from b12x.quantization import mxfp8
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(85)
    k_dim = 128

    # Synthetic MXFP8 fused pair (q + k), BF16 (b), fused NVFP4 pair (fa + fb, with padded checkpoint scale on fa),
    # standalone W4A16_NVFP4 (w4), and BlockFP8Weight (standalone 4D-scale qb + grouped 2D-scale qa + kva + BF16 idx).
    q_w = torch.randint(0, 120, (32, k_dim), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    q_s = torch.randint(120, 134, (32, k_dim // 32), generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    k_w = torch.randint(0, 120, (32, k_dim), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    k_s = torch.randint(120, 134, (32, k_dim // 32), generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    b_w = torch.randn((16, k_dim), generator=gen, dtype=torch.bfloat16)

    fa_w = torch.randint(0, 255, (128, k_dim // 2), generator=gen, dtype=torch.uint8)
    fa_s = torch.randint(1, 100, (128, k_dim // 16), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    fa_s_padded = torch.zeros((136, 12), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fa_s_padded[:128, : k_dim // 16] = fa_s
    fb_w = torch.randint(0, 255, (16, k_dim // 2), generator=gen, dtype=torch.uint8)
    fb_s = torch.randint(1, 100, (16, k_dim // 16), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    nv_s2 = torch.tensor([0.25], dtype=torch.float32)
    nv_in = torch.tensor([0.5], dtype=torch.float32)

    w4_w = torch.randint(0, 255, (16, k_dim // 2), generator=gen, dtype=torch.uint8)
    w4_s = torch.randint(1, 100, (16, k_dim // 16), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    w4_s2 = torch.tensor([0.125], dtype=torch.float32)

    qb_w = torch.randint(0, 120, (256, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    qb_s_4d = torch.randn((2, 1, 2, 1), generator=gen, dtype=torch.float32)
    qa_w = torch.randint(0, 120, (128, k_dim), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    qa_s = torch.randn((1, 1), generator=gen, dtype=torch.float32)
    kva_w = torch.randint(0, 120, (128, k_dim), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    kva_s = torch.randn((1, 1), generator=gen, dtype=torch.float32)
    idx_w = torch.randn((32, k_dim), generator=gen, dtype=torch.bfloat16)

    tensors = {
        "p.q.weight": q_w,
        "p.q.weight_scale": q_s.view(torch.uint8),
        "p.k.weight": k_w,
        "p.k.weight_scale": k_s.view(torch.uint8),
        "p.b.weight": b_w,
        "p.fa.weight": fa_w,
        "p.fa.weight_scale": fa_s_padded,
        "p.fa.weight_scale_2": nv_s2,
        "p.fa.input_scale": nv_in,
        "p.fb.weight": fb_w,
        "p.fb.weight_scale": fb_s,
        "p.fb.weight_scale_2": nv_s2.clone(),
        "p.fb.input_scale": nv_in.clone(),
        "p.w4.weight": w4_w,
        "p.w4.weight_scale": w4_s,
        "p.w4.weight_scale_2": w4_s2,
        "p.qb.weight": qb_w,
        "p.qb.weight_scale": qb_s_4d,
        "p.qa.weight": qa_w,
        "p.qa.weight_scale": qa_s,
        "p.kva.weight": kva_w,
        "p.kva.weight_scale": kva_s,
        "p.idx.weight": idx_w,
    }
    shard_name = "model.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: shard_name for name in tensors}})
    )
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "quantization_config": {
            "quantized_layers": {
                "p.fa": {"quant_algo": "NVFP4", "group_size": 16},
                "p.fb": {"quant_algo": "NVFP4", "group_size": 16},
                "p.w4": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            }
        },
    }))
    synthetic_manifest = inspect_indexed_checkpoint(tmp_path)

    cat_mxfp8_w = torch.cat((q_w, k_w), dim=0)
    cat_mxfp8_s = torch.cat((q_s, k_s), dim=0)
    mxfp8_mma = swizzle_block_scale(cat_mxfp8_s).reshape(1, 1, 1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    mxfp8_part = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(values=cat_mxfp8_w, scale_rows=cat_mxfp8_s, scale_mma=mxfp8_mma),
        in_features=k_dim,
        padded_in_features=k_dim,
        out_features=64,
    )

    cat_nv_w = torch.cat((fa_w, fb_w), dim=0)
    cat_nv_s = torch.cat((fa_s, fb_s), dim=0)
    nv_phys = scale_storage(swizzle_block_scale(cat_nv_s), 144, k_dim, 16)
    nvfp4_part = NVFP4LinearWeight(
        values=cat_nv_w,
        scale_mma=as_grouped_scale_view(nv_phys.view(1, -1), 144, k_dim),
        global_scale=nv_s2.clone(),
        global_scale_kind="multiplier",
        in_features=k_dim,
        out_features=144,
        activation_global_scale=nv_in.reciprocal(),
    )
    assert not nvfp4_part.scale_mma.is_contiguous() and nvfp4_part.scale_mma.shape == (32, 4, 2, 4, 2, 1)

    w4_phys = scale_storage(swizzle_block_scale(w4_s), 16, k_dim, 16)
    w4_weight = NVFP4LinearWeight(
        values=w4_w.clone(),
        scale_mma=as_grouped_scale_view(w4_phys.view(1, -1), 16, k_dim),
        global_scale=w4_s2.clone(),
        global_scale_kind="multiplier",
        in_features=k_dim,
        out_features=16,
        activation_global_scale=None,
    )

    grouped = GroupedLinearWeights(parts=(mxfp8_part, b_w.clone(), nvfp4_part), widths=(64, 16, 144))
    assert_projection(synthetic_manifest, grouped, "p.q", output_rows=(0, 32))
    assert_projection(synthetic_manifest, grouped, "p.k", output_rows=(32, 64))
    assert_projection(synthetic_manifest, grouped, "p.b", output_rows=(64, 80))
    assert_projection(synthetic_manifest, grouped, "p.fa", output_rows=(80, 208))
    assert_projection(synthetic_manifest, grouped, "p.fb", output_rows=(208, 224))
    assert_projection(synthetic_manifest, grouped, "p.q", rows=(0, 16), output_rows=(0, 16))
    assert_projection(synthetic_manifest, w4_weight, "p.w4")

    # Standalone 4D-scale BlockFP8Weight (full + row/column slices) and grouped MLA-style BlockFP8Weight + BF16.
    qb_weight = BlockFP8Weight(qb_w.clone(), qb_s_4d.reshape(2, 2).clone())
    assert_projection(synthetic_manifest, qb_weight, "p.qb")
    assert_projection(synthetic_manifest, BlockFP8Weight(qb_w[128:, :].clone(), qb_s_4d[1:, 0, :, 0].clone()),
                      "p.qb", rows=(128, 256))
    assert_projection(synthetic_manifest, BlockFP8Weight(qb_w[:, 128:].clone(), qb_s_4d[:, 0, 1:, 0].clone()),
                      "p.qb", columns=(128, 256))
    mla_bfp8 = BlockFP8Weight(torch.cat((qa_w, kva_w), dim=0), torch.cat((qa_s, kva_s), dim=0))
    mla_grouped = GroupedLinearWeights(parts=(mla_bfp8, idx_w.clone()), widths=(256, 32))
    assert_projection(synthetic_manifest, mla_grouped, "p.qa", output_rows=(0, 128))
    assert_projection(synthetic_manifest, mla_grouped, "p.kva", output_rows=(128, 256))
    assert_projection(synthetic_manifest, mla_grouped, "p.idx", output_rows=(256, 288))

    # Boundary, inverted/empty slice, alignment, and container validation fail closed.
    with pytest.raises(AssertionError, match="does not fit within grouped widths"):
        assert_projection(synthetic_manifest, grouped, "p.k", output_rows=(48, 72))
    with pytest.raises(AssertionError, match="requires an output_rows slice"):
        assert_projection(synthetic_manifest, grouped, "p.b")
    for bad_slice in ((72, 48), (16, 16), (-1, 16)):
        with pytest.raises(AssertionError, match="invalid output_rows"):
            assert_projection(synthetic_manifest, grouped, "p.q", output_rows=bad_slice)
    with pytest.raises(AssertionError, match="128-aligned"):
        assert_projection(synthetic_manifest, mla_grouped, "p.qa", output_rows=(0, 64))
    with pytest.raises(AssertionError, match="unsupported projection container"):
        assert_projection(synthetic_manifest, SimpleNamespace(values=fa_w), "p.fa")

    # Corrupted fused NVFP4 scale_mma byte in the second fused part (m_tile 1) fails closed.
    bad_nv_s = cat_nv_s.clone()
    bad_nv_s_u8 = bad_nv_s.view(torch.uint8)
    bad_nv_s_u8[132, 3] ^= 1
    bad_nv_phys = scale_storage(swizzle_block_scale(bad_nv_s), 144, k_dim, 16)
    bad_nv_scale = NVFP4LinearWeight(
        values=cat_nv_w.clone(),
        scale_mma=as_grouped_scale_view(bad_nv_phys.view(1, -1), 144, k_dim),
        global_scale=nv_s2.clone(),
        global_scale_kind="multiplier",
        in_features=k_dim,
        out_features=144,
        activation_global_scale=nv_in.reciprocal(),
    )
    assert_projection(synthetic_manifest, bad_nv_scale, "p.fa", output_rows=(0, 128))
    with pytest.raises(AssertionError):
        assert_projection(synthetic_manifest, bad_nv_scale, "p.fb", output_rows=(128, 144))

    # Corrupted global_scale, missing/unexpected activation_global_scale, and corrupted BlockFP8 scale fail closed.
    with pytest.raises(AssertionError):
        assert_projection(
            synthetic_manifest,
            NVFP4LinearWeight(
                values=cat_nv_w.clone(),
                scale_mma=nvfp4_part.scale_mma,
                global_scale=nv_s2 + 1.0,
                global_scale_kind="multiplier",
                in_features=k_dim,
                out_features=144,
                activation_global_scale=nv_in.reciprocal(),
            ),
            "p.fa",
            output_rows=(0, 128),
        )
    with pytest.raises(AssertionError, match="missing activation_global_scale"):
        assert_projection(
            synthetic_manifest,
            NVFP4LinearWeight(
                values=cat_nv_w.clone(),
                scale_mma=nvfp4_part.scale_mma,
                global_scale=nv_s2.clone(),
                global_scale_kind="multiplier",
                in_features=k_dim,
                out_features=144,
                activation_global_scale=None,
            ),
            "p.fa",
            output_rows=(0, 128),
        )
    with pytest.raises(AssertionError, match="should not set activation_global_scale"):
        assert_projection(
            synthetic_manifest,
            NVFP4LinearWeight(
                values=w4_w.clone(),
                scale_mma=w4_weight.scale_mma,
                global_scale=w4_s2.clone(),
                global_scale_kind="multiplier",
                in_features=k_dim,
                out_features=16,
                activation_global_scale=torch.tensor([1.0], dtype=torch.float32),
            ),
            "p.w4",
        )
    with pytest.raises(AssertionError):
        assert_projection(synthetic_manifest, BlockFP8Weight(qb_w.clone(), qb_s_4d.reshape(2, 2) + 1.0), "p.qb")


@cuda
@pytest.mark.parametrize("world,rank", [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_actual_nvfp4_shards_and_shared_scale_storage(manifest, world, rank):
    from b12x.moe import fused_moe as moe

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    shard = TensorParallelShard(rank, world)
    ids = (0, 287)
    prefix = f"{TEXT_PREFIX}.layers.3.mlp.experts"
    experts = declaration(manifest, prefix)
    if experts is None or not experts.get("weight_scale_encoding"):
        pytest.skip("requires NVFP4 experts with compressed block scales;"
                    " test_plain_scale_nvfp4_experts_preserve_packed_weights covers plain scales")
    with GlmWeightLoader(manifest, "cuda:0", shard=shard,
                         prefixes=tuple(f"{prefix}.{i}." for i in ids)) as loader:
        scratch = loader.allocate_expert_scale_scratch(len(ids))
        experts = loader.load_experts(3, expert_ids=ids, scale_scratch=scratch)
        assert loader._session.torch_copy_bytes == 0
    assert experts.plan.activation.swiglu_limit == 10
    assert experts._impl.w1_blockscale.data_ptr() == scratch[0].data_ptr()
    assert experts._impl.w2_blockscale.data_ptr() == scratch[1].data_ptr()
    moe.expand_scales(experts)
    local = 2048 // world
    decoded = []
    for storage, rows, columns in ((scratch[0], 2 * local, 256), (scratch[1], 4096, local // 16)):
        logical = storage.view(torch.uint8).reshape(len(ids), rows // 128, columns // 4, 32, 4, 4)
        decoded.append(logical.permute(0, 1, 4, 3, 2, 5).reshape(len(ids), rows, columns).cpu())
    first, last = shard.partition(2048)
    for index, expert in enumerate(ids):
        scales, weights = {}, {}
        for name, rows, columns in (("up_proj", 2048, 256), ("gate_proj", 2048, 256), ("down_proj", 4096, 128)):
            name_prefix = f"{prefix}.{expert}.{name}"
            if f"{name_prefix}.weight_scale.csf32_bases" in manifest.tensors:
                planes = [read(manifest, f"{name_prefix}.weight_scale.csf32_{suffix}")
                          for suffix in ("bases", "codes", "page_bases", "offsets", "exceptions")]
                full = decode_csf_scales(*planes, rows=rows, columns=columns)
            else:
                full = decode_csf_slab_scales(
                    read(manifest, f"{name_prefix}.weight_scale.nvfp4_csf_fixed"),
                    read(manifest, f"{name_prefix}.weight_scale.nvfp4_csf_exceptions"),
                    rows=rows, columns=columns)
            scales[name] = full[:, first // 16:last // 16] if name == "down_proj" else full[first:last]
            extent = (slice(None), slice(first // 2, last // 2)) if name == "down_proj" else slice(first, last)
            weights[name] = read(manifest, f"{name_prefix}.weight", extent)
        assert torch.equal(experts._impl.w1_fp4[index].cpu(), torch.cat((weights["up_proj"], weights["gate_proj"])))
        assert torch.equal(experts._impl.w2_fp4[index].cpu(), weights["down_proj"])
        assert torch.equal(decoded[0][index], torch.cat((scales["up_proj"], scales["gate_proj"])))
        assert torch.equal(decoded[1][index], scales["down_proj"])


@cuda
@pytest.mark.parametrize("layer", [3, 45])
@pytest.mark.parametrize("world,rank", [(2, 1), (4, 3)])
def test_plain_scale_nvfp4_experts_preserve_packed_weights(manifest, layer, world, rank, monkeypatch):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe

    prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
    experts = declaration(manifest, prefix)
    if experts is None or experts["quant_algo"] not in ("NVFP4", "W4A16_NVFP4") or experts.get("weight_scale_encoding"):
        pytest.skip("requires NVFP4 experts with plain E4M3 block scales")
    packed = {}
    prepare = fused_moe.prepare_weights

    def capture(*, plan, weights, **options):
        for name in ("w13", "w2", "w13_block_scales", "w2_block_scales"):
            packed[name] = getattr(weights, name).clone()
        return prepare(plan=plan, weights=weights, **options)

    monkeypatch.setattr(fused_moe, "prepare_weights", capture)

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    shard = TensorParallelShard(rank, world)
    ids = (0, 287)
    with GlmWeightLoader(manifest, "cuda:0", shard=shard,
                         prefixes=tuple(f"{prefix}.{i}." for i in ids)) as loader:
        experts_loaded = loader.load_experts(layer, expert_ids=ids)
        assert loader._session.torch_copy_bytes == 0
    # The loader read the declaration itself: W4A16 declarations run 16-bit activations, NVFP4 ones A4.
    assert experts_loaded.plan.activation.mode == ("a16" if experts["quant_algo"] == "W4A16_NVFP4" else "a4")
    assert experts_loaded.plan.activation.swiglu_limit == 10
    first, last = shard.partition(2048)
    weights, scales = {}, {}
    for projection in ("up_proj", "gate_proj", "down_proj"):
        extent = (slice(None), slice(first // 2, last // 2)) if projection == "down_proj" else slice(first, last)
        scale_extent = (slice(None), slice(first // 16, last // 16)) if projection == "down_proj" else slice(first, last)
        weights[projection] = torch.stack([read(manifest, f"{prefix}.{expert}.{projection}.weight", extent) for expert in ids])
        scales[projection] = torch.stack([read(manifest, f"{prefix}.{expert}.{projection}.weight_scale", scale_extent) for expert in ids])
    assert torch.equal(packed["w13"].cpu(), torch.cat((weights["up_proj"], weights["gate_proj"]), dim=1))
    assert torch.equal(packed["w2"].cpu(), weights["down_proj"])
    for actual, expected in ((packed["w13_block_scales"], torch.cat((scales["up_proj"], scales["gate_proj"]), dim=1)),
                             (packed["w2_block_scales"], scales["down_proj"])):
        expected = swizzle_block_scale(expected.cuda())
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_glm_weight_loader_batches_non_projection_flushes_and_preserves_values(monkeypatch):
    """Verify every batched non-projection load path in GlmWeightLoader uses one flush and preserves values."""
    shard = TensorParallelShard(1, 2)
    heads = shard.partition(64)
    channels = shard.partition(8192, alignment=128)
    gen = torch.Generator().manual_seed(6101)

    def rand(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(dtype)

    p_idx = f"{TEXT_PREFIX}.layers.0"
    p_kda = f"{TEXT_PREFIX}.layers.1"
    p_moe = f"{TEXT_PREFIX}.layers.3"
    p_mtp = f"{TEXT_PREFIX}.layers.45"

    sources = {
        # Indexed attention norms (6 tensors -> 1 flush)
        f"{p_idx}.self_attn.q_a_layernorm.weight": rand((16,)),
        f"{p_idx}.self_attn.kv_a_layernorm.weight": rand((16,)),
        f"{p_idx}.self_attn.indexer.k_norm.weight": rand((16,)),
        f"{p_idx}.self_attn.indexer.k_norm.bias": rand((16,)),
        f"{p_idx}.self_attn.indexer.index_kpool_compress_ape": rand((16,)),
        f"{p_idx}.self_attn.indexer.index_kpool_compress_gate": rand((16,)),
        # KDA non-projections (6 tensors -> 1 flush)
        f"{p_kda}.self_attn.A_log": rand((64,), dtype=torch.float32),
        f"{p_kda}.self_attn.dt_bias": rand((8192,), dtype=torch.float32),
        f"{p_kda}.self_attn.o_norm.weight": rand((128,)),
        f"{p_kda}.self_attn.q_conv1d.weight": rand((8192, 1, 4)),
        f"{p_kda}.self_attn.k_conv1d.weight": rand((8192, 1, 4)),
        f"{p_kda}.self_attn.v_conv1d.weight": rand((8192, 1, 4)),
        # MoE router + correction (2 tensors -> 1 flush)
        f"{p_moe}.mlp.gate.weight": rand((16, 32)),
        f"{p_moe}.mlp.gate.e_score_correction_bias": rand((16,), dtype=torch.float32),
        # Residual + mHC (8 tensors -> 1 flush)
        f"{p_idx}.input_layernorm.weight": rand((32,)),
        f"{p_idx}.post_attention_layernorm.weight": rand((32,)),
        f"{p_idx}.hc_attn_base": rand((4,)),
        f"{p_idx}.hc_attn_fn": rand((4,)),
        f"{p_idx}.hc_attn_scale": rand((4,)),
        f"{p_idx}.hc_ffn_base": rand((4,)),
        f"{p_idx}.hc_ffn_fn": rand((4,)),
        f"{p_idx}.hc_ffn_scale": rand((4,)),
        # MTP norms + eh_proj (6 tensors -> 1 flush)
        f"{p_mtp}.enorm.weight": rand((32,)),
        f"{p_mtp}.hnorm.weight": rand((32,)),
        f"{p_mtp}.eh_proj.weight": rand((32, 64)),
        f"{p_mtp}.input_layernorm.weight": rand((32,)),
        f"{p_mtp}.post_attention_layernorm.weight": rand((32,)),
        f"{p_mtp}.shared_head.norm.weight": rand((32,)),
    }

    loader = object.__new__(GlmWeightLoader)
    DirectWeightLoader.__init__(loader, SimpleNamespace(), "cpu")
    loader.shard = shard
    loader.layer_types = ["indexed_attention", "linear_attention"] + ["linear_attention"] * 43
    loader.__dict__["quantization"] = {f"{p_moe}.mlp.experts": PLAIN_NVFP4}
    loader.expert_activation = "a4"

    pending: list[tuple[torch.Tensor, torch.Tensor]] = []
    flush_count = 0
    temp_flags: dict[str, bool] = {}

    def _flush():
        nonlocal flush_count
        flush_count += 1
        for dst, src in pending:
            dst.copy_(src)
        pending.clear()

    def _queue_tensor(name, *, dtype=None, extent=None, temporary=False):
        src = sources[name]
        if extent is not None:
            src = src[extent]
        out_dtype = src.dtype if dtype is None else dtype
        dst = torch.empty(src.shape, dtype=out_dtype)
        temp_flags[name] = bool(temporary)
        pending.append((dst, src.to(out_dtype)))
        return dst

    loader._session = SimpleNamespace(flush=_flush)
    monkeypatch.setattr(loader, "_queue_tensor", _queue_tensor)
    monkeypatch.setattr(loader, "load_tensor", lambda name, **kw: (_ for _ in ()).throw(AssertionError(name)))
    monkeypatch.setattr(glm_weights, "persistent_cat", lambda parts, dim=0: torch.cat(list(parts), dim=dim))
    for stub_name in ("_projection", "_load_group_projection", "_load_mixed_projection", "load_linear", "load_linear_group"):
        monkeypatch.setattr(loader, stub_name, lambda *a, **kw: "proj")
    monkeypatch.setattr(loader, "linear_format", lambda _p: "bfloat16")
    monkeypatch.setattr(loader, "load_experts", lambda *a, **kw: "experts")

    # 1. load_residual: 8 tensors -> 1 flush, hc_* cast to FP32.
    flush_count = 0
    res = loader.load_residual(0)
    assert flush_count == 1
    assert torch.equal(res["input_layernorm.weight"], sources[f"{p_idx}.input_layernorm.weight"])
    assert torch.equal(res["post_attention_layernorm.weight"], sources[f"{p_idx}.post_attention_layernorm.weight"])
    for key in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
        assert res[key].dtype == torch.float32
        assert torch.equal(res[key], sources[f"{p_idx}.{key}"].float())

    # 2. Indexed load_attention norms: 6 tensors -> 1 flush.
    flush_count = 0
    attn_idx = loader.load_attention(0)
    assert flush_count == 1
    for key in ("q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.k_norm.weight",
                "indexer.k_norm.bias", "indexer.index_kpool_compress_ape", "indexer.index_kpool_compress_gate"):
        assert torch.equal(attn_idx[key], sources[f"{p_idx}.self_attn.{key}"])

    # 3. KDA non-projections: 6 tensors (3 persistent + 3 temporary conv1d) -> 1 flush.
    flush_count = 0
    attn_kda = loader.load_attention(1)
    assert flush_count == 1
    assert torch.equal(attn_kda["A_log"], sources[f"{p_kda}.self_attn.A_log"][slice(*heads)])
    assert torch.equal(attn_kda["dt_bias"], sources[f"{p_kda}.self_attn.dt_bias"][slice(*channels)])
    assert torch.equal(attn_kda["o_norm.weight"], sources[f"{p_kda}.self_attn.o_norm.weight"])
    exp_conv = torch.cat(
        [sources[f"{p_kda}.self_attn.{n}_conv1d.weight"][slice(*channels)] for n in ("q", "k", "v")],
        dim=0,
    ).squeeze(1)
    assert torch.equal(attn_kda["conv1d.weight"], exp_conv)
    assert temp_flags[f"{p_kda}.self_attn.A_log"] is False
    assert temp_flags[f"{p_kda}.self_attn.dt_bias"] is False
    assert temp_flags[f"{p_kda}.self_attn.o_norm.weight"] is False
    for n in ("q", "k", "v"):
        assert temp_flags[f"{p_kda}.self_attn.{n}_conv1d.weight"] is True

    # 4. load_mlp router + correction: 2 tensors -> 1 flush.
    flush_count = 0
    mlp = loader.load_mlp(3)
    assert flush_count == 1
    assert torch.equal(mlp.router, sources[f"{p_moe}.mlp.gate.weight"])
    assert torch.equal(mlp.correction, sources[f"{p_moe}.mlp.gate.e_score_correction_bias"])

    # 5. load_mtp norms + eh_proj: 6 tensors -> 1 flush (temporary only on eh_proj when requested).
    monkeypatch.setattr(loader, "load_attention", lambda *a, **kw: {"attn": True})
    monkeypatch.setattr(loader, "load_mlp", lambda *a, **kw: "mlp")
    for temp_draft in (False, True):
        flush_count = 0
        mtp = loader.load_mtp(None, temporary_draft_proj=temp_draft)
        assert flush_count == 1
        for key in ("enorm", "hnorm", "eh_proj", "input_layernorm", "post_attention_layernorm", "shared_head.norm"):
            assert torch.equal(mtp.tensors[key], sources[f"{p_mtp}.{key}.weight"])
            assert temp_flags[f"{p_mtp}.{key}.weight"] is (temp_draft and key == "eh_proj")


@cuda
def test_glm_weight_loader_batched_flushes_on_disk_cuda(tmp_path, monkeypatch):
    """Exercise real on-disk safetensors DirectWeightLoader batching in GlmWeightLoader."""
    from safetensors.torch import save_file

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    shard = TensorParallelShard(1, 2)
    heads = shard.partition(64)
    channels = shard.partition(8192, alignment=128)

    config = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 45,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 288,
            "n_shared_experts": 1,
            "first_k_dense_replace": 3,
            "num_attention_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 256,
            "qk_rope_head_dim": 0,
            "v_head_dim": 256,
            "linear_num_heads": 64,
            "linear_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "swiglu_limit": 10.0,
            "hc_mult": 4,
            "layer_types": ["indexed_attention"] + ["linear_attention"] * 44,
        },
    }
    gen = torch.Generator().manual_seed(6201)

    def rand(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(dtype)

    p0 = f"{TEXT_PREFIX}.layers.0"
    p1 = f"{TEXT_PREFIX}.layers.1"
    p3 = f"{TEXT_PREFIX}.layers.3"
    p45 = f"{TEXT_PREFIX}.layers.45"
    tensors = {
        f"{p0}.self_attn.q_a_layernorm.weight": rand((1536,)),
        f"{p0}.self_attn.kv_a_layernorm.weight": rand((512,)),
        f"{p0}.self_attn.indexer.k_norm.weight": rand((128,)),
        f"{p0}.self_attn.indexer.k_norm.bias": rand((128,)),
        f"{p0}.self_attn.indexer.index_kpool_compress_ape": rand((128,)),
        f"{p0}.self_attn.indexer.index_kpool_compress_gate": rand((128,)),
        f"{p0}.input_layernorm.weight": rand((4096,)),
        f"{p0}.post_attention_layernorm.weight": rand((4096,)),
        f"{p0}.hc_attn_base": rand((4,)),
        f"{p0}.hc_attn_fn": rand((4,)),
        f"{p0}.hc_attn_scale": rand((4,)),
        f"{p0}.hc_ffn_base": rand((4,)),
        f"{p0}.hc_ffn_fn": rand((4,)),
        f"{p0}.hc_ffn_scale": rand((4,)),
        f"{p1}.self_attn.A_log": rand((64,), dtype=torch.float32),
        f"{p1}.self_attn.dt_bias": rand((8192,), dtype=torch.float32),
        f"{p1}.self_attn.o_norm.weight": rand((128,)),
        f"{p1}.self_attn.q_conv1d.weight": rand((8192, 1, 4)),
        f"{p1}.self_attn.k_conv1d.weight": rand((8192, 1, 4)),
        f"{p1}.self_attn.v_conv1d.weight": rand((8192, 1, 4)),
        f"{p3}.mlp.gate.weight": rand((288, 4096)),
        f"{p3}.mlp.gate.e_score_correction_bias": rand((288,), dtype=torch.float32),
        f"{p45}.enorm.weight": rand((4096,)),
        f"{p45}.hnorm.weight": rand((4096,)),
        f"{p45}.eh_proj.weight": rand((4096, 8192)),
        f"{p45}.input_layernorm.weight": rand((4096,)),
        f"{p45}.post_attention_layernorm.weight": rand((4096,)),
        f"{p45}.shared_head.norm.weight": rand((4096,)),
    }
    ckpt = tmp_path / "glm53_batched"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(config))
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt / shard_name))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sorted(tensors)}})
    )
    manifest = inspect_indexed_checkpoint(ckpt)

    with GlmWeightLoader(manifest, device, shard=shard) as loader:
        flushes = 0
        orig_flush = loader._session.flush

        def _counted_flush():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        loader._session.flush = _counted_flush
        for stub_name in ("_projection", "_load_group_projection", "_load_mixed_projection", "load_linear", "load_linear_group"):
            monkeypatch.setattr(loader, stub_name, lambda *a, **kw: "proj")
        monkeypatch.setattr(loader, "linear_format", lambda _p: "bfloat16")
        monkeypatch.setattr(loader, "load_experts", lambda *a, **kw: "experts")
        loader.__dict__["quantization"] = {f"{p3}.mlp.experts": PLAIN_NVFP4}

        res = loader.load_residual(0)
        attn0 = loader.load_attention(0)
        attn1 = loader.load_attention(1)
        mlp3 = loader.load_mlp(3)
        monkeypatch.setattr(loader, "load_attention", lambda *a, **kw: {"attn": True})
        monkeypatch.setattr(loader, "load_mlp", lambda *a, **kw: "mlp")
        mtp = loader.load_mtp(None, temporary_draft_proj=False)
        assert flushes == 5
    torch.cuda.synchronize(device)

    assert torch.equal(res["input_layernorm.weight"].cpu(), tensors[f"{p0}.input_layernorm.weight"])
    assert torch.equal(res["hc_attn_base"].cpu(), tensors[f"{p0}.hc_attn_base"].float())
    assert torch.equal(attn0["indexer.index_kpool_compress_gate"].cpu(), tensors[f"{p0}.self_attn.indexer.index_kpool_compress_gate"])
    assert torch.equal(attn1["A_log"].cpu(), tensors[f"{p1}.self_attn.A_log"][slice(*heads)])
    assert torch.equal(attn1["dt_bias"].cpu(), tensors[f"{p1}.self_attn.dt_bias"][slice(*channels)])
    exp_conv = torch.cat(
        [tensors[f"{p1}.self_attn.{n}_conv1d.weight"][slice(*channels)] for n in ("q", "k", "v")],
        dim=0,
    ).squeeze(1)
    assert torch.equal(attn1["conv1d.weight"].cpu(), exp_conv)
    assert torch.equal(mlp3.router.cpu(), tensors[f"{p3}.mlp.gate.weight"])
    assert torch.equal(mlp3.correction.cpu(), tensors[f"{p3}.mlp.gate.e_score_correction_bias"])
    assert torch.equal(mtp.tensors["eh_proj"].cpu(), tensors[f"{p45}.eh_proj.weight"])
