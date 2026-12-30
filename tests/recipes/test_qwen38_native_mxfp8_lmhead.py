# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for checkpoint-native MXFP8 lm_head support in Qwen3.8 / Qwen4-35B."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization.mxfp8 import MXFP8Rows
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation.checkpoint import CheckpointError, TensorMetadata
from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import checkpoint, checkpoint_schema as qwen38
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    Qwen38Checkpoint,
    inspect_replacement,
)


def _modelopt_config(geometry, *, lm_head_quant=None):
    quantized = dict(qwen38.expected_quantization(geometry))
    if lm_head_quant is not None:
        quantized["lm_head"] = lm_head_quant
    text = {
        **geometry.text_geometry,
        "layer_types": [
            "full_attention" if i % 4 == 3 else "linear_attention"
            for i in range(geometry.num_hidden_layers)
        ],
        "rope_parameters": {**qwen38.ROPE_GEOMETRY, "rope_type": "default"},
    }
    return {
        "architectures": [geometry.architecture],
        "model_type": geometry.model_type,
        "text_config": text,
        "vision_config": dict(geometry.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized,
        },
    }


def _metadata_map(quantization, geometry):
    tensors = {}
    for name, dtype, shape in qwen38.expected_tensors(quantization, geometry):
        concrete_dtype = dtype[0] if isinstance(dtype, tuple) else dtype
        concrete_shape = tuple(0 if dim is None else dim for dim in shape)
        tensors[name] = TensorMetadata(name, "shard.safetensors", 0, 0, concrete_shape, concrete_dtype)
    return tensors


def _fake_mxfp8_weight(out_features: int, in_features: int, *, device="cpu") -> MXFP8LinearWeight:
    rows = MXFP8Rows(
        values=torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn, device=device),
        scale_rows=torch.full((out_features, in_features // 32), 127, dtype=torch.uint8, device=device),
        scale_mma=torch.full((out_features, in_features // 32), 127, dtype=torch.uint8, device=device),
    )
    return MXFP8LinearWeight(
        weight=rows,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
    )


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
def test_checkpoint_validation_accepts_bf16_and_mxfp8_lm_head(geometry):
    bf16_cfg = _modelopt_config(geometry)
    bf16_geom, bf16_quant = checkpoint._validate_config_and_quantization(bf16_cfg)
    assert bf16_geom is geometry
    assert "lm_head" not in bf16_quant
    bf16_lm = [item for item in qwen38.expected_tensors(bf16_quant, geometry) if item[0].startswith("lm_head.")]
    assert bf16_lm == [("lm_head.weight", "BF16", (geometry.vocab_size, geometry.hidden_size))]
    bf16_tensors = _metadata_map(bf16_quant, geometry)
    checkpoint._validate_tensors(bf16_tensors, bf16_quant, geometry)

    bf16_with_stray_scale = dict(bf16_tensors)
    bf16_with_stray_scale["lm_head.weight_scale"] = TensorMetadata(
        "lm_head.weight_scale", "shard.safetensors", 0, 0, (geometry.vocab_size, geometry.hidden_size // 32), "U8"
    )
    with pytest.raises(CheckpointError, match="unmapped tensor: lm_head.weight_scale"):
        checkpoint._validate_tensors(bf16_with_stray_scale, bf16_quant, geometry)

    mxfp8_cfg = _modelopt_config(geometry, lm_head_quant={"quant_algo": "MXFP8", "group_size": 32})
    mxfp8_geom, mxfp8_quant = checkpoint._validate_config_and_quantization(mxfp8_cfg)
    assert mxfp8_geom is geometry
    assert mxfp8_quant["lm_head"] == {"quant_algo": "MXFP8", "group_size": 32}
    mxfp8_lm = [item for item in qwen38.expected_tensors(mxfp8_quant, geometry) if item[0].startswith("lm_head.")]
    assert mxfp8_lm == [
        ("lm_head.weight", "F8_E4M3", (geometry.vocab_size, geometry.hidden_size)),
        ("lm_head.weight_scale", "U8", (geometry.vocab_size, geometry.hidden_size // 32)),
    ]
    checkpoint._validate_tensors(_metadata_map(mxfp8_quant, geometry), mxfp8_quant, geometry)


def test_checkpoint_validation_accepts_mxfp8_weight_block_size_lm_head():
    cfg = _modelopt_config(
        QWEN4_35B_GEOMETRY,
        lm_head_quant={"quant_algo": "MXFP8", "weight_block_size": [1, 32]},
    )
    geometry, quantized = checkpoint._validate_config_and_quantization(cfg)
    assert geometry is QWEN4_35B_GEOMETRY
    assert quantized["lm_head"] == {"quant_algo": "MXFP8", "weight_block_size": [1, 32]}
    checkpoint._validate_tensors(_metadata_map(quantized, geometry), quantized, geometry)


@pytest.mark.parametrize(
    "bad_entry, match",
    [
        ({"quant_algo": "NVFP4", "group_size": 16}, "BF16 or MXFP8"),
        ({"quant_algo": "W4A16_NVFP4", "group_size": 16}, "BF16 or MXFP8"),
        ({"quant_algo": "MXFP4", "group_size": 32}, "BF16 or MXFP8"),
        ({"quant_algo": "FP8"}, "BF16 or MXFP8"),
        ({"quant_algo": "MXFP8", "group_size": 16}, "unsupported linear quantization"),
        ({"quant_algo": "MXFP8", "group_size": 32, "weight_scale_encoding": "csf"}, "ordinary block scales"),
    ],
)
def test_checkpoint_validation_rejects_unsupported_or_malformed_lm_head(bad_entry, match):
    cfg = _modelopt_config(QWEN4_35B_GEOMETRY, lm_head_quant=bad_entry)
    with pytest.raises(CheckpointError, match=match):
        checkpoint._validate_config_and_quantization(cfg)


def test_checkpoint_tensor_validation_rejects_bad_mxfp8_lm_head_tensors():
    cfg = _modelopt_config(QWEN4_35B_GEOMETRY, lm_head_quant={"quant_algo": "MXFP8", "group_size": 32})
    geometry, quantized = checkpoint._validate_config_and_quantization(cfg)
    base = _metadata_map(quantized, geometry)

    missing_scale = dict(base)
    del missing_scale["lm_head.weight_scale"]
    with pytest.raises(CheckpointError, match="missing required tensor: lm_head.weight_scale"):
        checkpoint._validate_tensors(missing_scale, quantized, geometry)

    wrong_weight_dtype = dict(base)
    wrong_weight_dtype["lm_head.weight"] = TensorMetadata(
        "lm_head.weight", "shard.safetensors", 0, 0, (geometry.vocab_size, geometry.hidden_size), "BF16"
    )
    with pytest.raises(CheckpointError, match="lm_head.weight: expected F8_E4M3"):
        checkpoint._validate_tensors(wrong_weight_dtype, quantized, geometry)

    wrong_scale_shape = dict(base)
    wrong_scale_shape["lm_head.weight_scale"] = TensorMetadata(
        "lm_head.weight_scale", "shard.safetensors", 0, 0, (geometry.vocab_size, geometry.hidden_size // 16), "U8"
    )
    with pytest.raises(CheckpointError, match="lm_head.weight_scale: expected U8"):
        checkpoint._validate_tensors(wrong_scale_shape, quantized, geometry)

    stray_input_scale = dict(base)
    stray_input_scale["lm_head.input_scale"] = TensorMetadata(
        "lm_head.input_scale", "shard.safetensors", 0, 0, (), "F32"
    )
    with pytest.raises(CheckpointError, match="unmapped tensor: lm_head.input_scale"):
        checkpoint._validate_tensors(stray_input_scale, quantized, geometry)


@pytest.mark.parametrize("native_mxfp8", [False, True], ids=["bf16_lm_head", "mxfp8_lm_head"])
def test_model_weights_load_and_declare_weights_for_bf16_and_mxfp8_lm_head(monkeypatch, native_mxfp8):
    import hyperflare_recipes.recipes.qwen38.decoder as decoder_mod

    mini_geometry = replace(QWEN4_35B_GEOMETRY, num_hidden_layers=0)
    shard = TensorParallelShard(1, 2)
    expected_rows = shard.partition(mini_geometry.vocab_size)
    loaded_calls = []

    meta_head = torch.nn.Parameter(torch.empty((4, 32), dtype=torch.bfloat16, device="meta"), requires_grad=False)
    packed_mxfp8 = _fake_mxfp8_weight(128, 128)
    bf16_tensor = torch.zeros((128, 128), dtype=torch.bfloat16)

    class FakeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = meta_head

    class FakeLanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = FakeModule()
            self.hyper_connection_mixer = SimpleNamespace(block_inject_weight=None)
            self.layers = torch.nn.ModuleList()

    class FakeTree(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = FakeModule()
            self.model = SimpleNamespace(language_model=FakeLanguageModel(), visual=object())
            self._extra = {}

        def get_submodule(self, name):
            if name == "lm_head":
                return self.lm_head
            if name == f"{qwen38.TEXT_PREFIX}.embed_tokens":
                return self.model.language_model.embed_tokens
            if name == f"{qwen38.TEXT_PREFIX}.hyper_connection_mixer":
                return self.model.language_model.hyper_connection_mixer
            return self._extra.setdefault(name, SimpleNamespace(block_inject_weight=None))

    class FakeLoader:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, paths, extents=None, *, temporary=False):
            return [torch.zeros((4, 32), dtype=torch.bfloat16) for _ in paths]

        def load_linear(self, prefix, *, rows=None, columns=None, temporary=False):
            loaded_calls.append((prefix, rows, columns, temporary))
            return packed_mxfp8 if native_mxfp8 else bf16_tensor

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(decoder_mod, "device_memory_info", lambda _dev: (64 << 30, 64 << 30))
    monkeypatch.setattr(decoder_mod, "allocated_tensor_bytes", lambda _dev: 0)
    monkeypatch.setattr(decoder_mod, "create_model_tree", lambda _m: FakeTree())
    monkeypatch.setattr(decoder_mod, "packed_down_projection", lambda _m: None)
    monkeypatch.setattr(decoder_mod, "QwenWeightLoader", FakeLoader)
    monkeypatch.setattr(decoder_mod.VisionWeights, "load", classmethod(lambda cls, visual, loader: None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev: None)

    manifest = SimpleNamespace(
        geometry=mini_geometry,
        tensors={},
        quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}} if native_mxfp8 else {},
    )
    weights = decoder_mod.ModelWeights.load(manifest, torch.device("cuda:0"), shard=shard)
    assert loaded_calls == [("lm_head", expected_rows, None, False)]

    # With online_mxfp8=True, BF16 lm_head loads transiently (temporary=True) for online conversion,
    # whereas native MXFP8 lm_head stays persistent (temporary=False).
    loaded_calls.clear()
    decoder_mod.ModelWeights.load(manifest, torch.device("cuda:0"), shard=shard, online_mxfp8=True)
    assert loaded_calls == [("lm_head", expected_rows, None, not native_mxfp8)]
    if native_mxfp8:
        assert weights.lm_head is packed_mxfp8
        assert weights.target_lm_head is packed_mxfp8
        assert weights.tree.lm_head.weight.device.type == "meta"
    else:
        assert weights.lm_head is None
        assert weights.target_lm_head is weights.tree.lm_head.weight
        assert weights.tree.lm_head.weight.device.type == "cpu"

    declaration = declare_weights(
        {"weights": weights},
        components={"tree.lm_head": "head", "lm_head": "head"},
        layers=(),
    )
    payload = weight_payload_declaration(declaration)
    views = payload["views"]
    names = [entry["name"] for entry in views]
    addresses = {entry["address"] for entry in views}
    if native_mxfp8:
        assert not any(name.startswith("weights.tree.lm_head.") for name in names)
        assert all(name.startswith("weights.lm_head.") for name in names)
        assert packed_mxfp8.weight.values.data_ptr() in addresses
        assert packed_mxfp8.weight.scale_rows.data_ptr() in addresses
        assert packed_mxfp8.weight.scale_mma.data_ptr() in addresses
    else:
        assert names == ["weights.tree.lm_head.weight"]
        assert addresses == {weights.tree.lm_head.weight.data_ptr()}


@pytest.mark.parametrize("tp_world", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("native_mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_prepared_decoder_dispatches_lm_head_and_scoring(monkeypatch, tp_world, native_mxfp8):
    from tests.recipes.test_qwen38_bootstrap import _build_stub_decoder_env
    import hyperflare_recipes.components.linear as linear_mod
    import hyperflare_recipes.components.vocabulary as vocab_mod

    decoder_mod, weights, scratch, state, qsa_states, _events = _build_stub_decoder_env(
        monkeypatch, tokens=4, rows=1, mode="decode", world_size=tp_world
    )
    packed_head = _fake_mxfp8_weight(128, 128)
    bf16_head = torch.zeros((128, 128), dtype=torch.bfloat16)
    expected_head = packed_head if native_mxfp8 else bf16_head
    weights = SimpleNamespace(
        tree=SimpleNamespace(
            model=weights.tree.model,
            lm_head=SimpleNamespace(weight=torch.empty((128, 128), device="meta") if native_mxfp8 else bf16_head),
        ),
        layers=weights.layers,
        shard=weights.shard,
        lm_head=packed_head if native_mxfp8 else None,
        target_lm_head=expected_head,
    )
    calls = {"quantized": [], "unquantized": [], "vocab": [], "scoring": []}

    class RecordOp:
        def __init__(self, bucket, *args, **kwargs):
            calls[bucket].append((args, kwargs))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(linear_mod, "QuantizedProjection", lambda *a, **kw: RecordOp("quantized", *a, **kw))
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", lambda *a, **kw: RecordOp("unquantized", *a, **kw))
    monkeypatch.setattr(vocab_mod, "PreparedVocabularyProjection", lambda *a, **kw: RecordOp("vocab", *a, **kw))

    workspaces = object()
    vocab_rt = None if tp_world == 1 else object()
    scoring = SimpleNamespace(prepare=lambda src, weight, **kw: calls["scoring"].append((src, weight, kw)) or "scored")

    dec = decoder_mod.PreparedDecoder(
        weights, scratch, state, qsa_states, None, None, workspaces,
        None, None, None, session=None, name="decode1",
        vocabulary_runtime=vocab_rt, scoring=scoring,
    )
    assert dec.scoring == "scored"
    assert calls["scoring"][0][1] is expected_head
    if tp_world == 1:
        assert calls["vocab"] == []
        if native_mxfp8:
            assert len(calls["quantized"]) == 1 and calls["unquantized"] == []
            args, kw = calls["quantized"][0]
            assert args[1] is packed_head
            assert kw["activation_mode"] == "auto" and kw["workspace"] is workspaces
        else:
            assert len(calls["unquantized"]) == 1 and calls["quantized"] == []
            assert calls["unquantized"][0][0][1] is bf16_head
    else:
        assert calls["quantized"] == [] and calls["unquantized"] == []
        assert len(calls["vocab"]) == 1
        args, kw = calls["vocab"][0]
        assert args[1] is expected_head
        assert kw["activation_mode"] == "auto" and kw["workspace"] is workspaces

    # sample=False keeps lm_head=None even when lm_head is native MXFP8.
    prefill_state = SimpleNamespace(**{**vars(state), "mode": "prefill"})
    nonterm = decoder_mod.PreparedDecoder(
        weights, scratch, prefill_state, qsa_states, None, None, workspaces,
        None, None, None, session=None, name="prefill4",
        vocabulary_runtime=vocab_rt, sample=False,
    )
    assert nonterm.lm_head is None


@pytest.mark.parametrize("tp_world", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("native_mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_prepared_resume_dispatches_bf16_and_mxfp8_lm_head(monkeypatch, tp_world, native_mxfp8):
    import hyperflare_recipes.components.collectives as collectives_mod
    import hyperflare_recipes.components.linear as linear_mod
    import hyperflare_recipes.components.vocabulary as vocab_mod
    import hyperflare_recipes.recipes.qwen38.decoder_state as state_mod
    import ignition.components.sampling as sampling_mod

    calls = {"quantized": [], "unquantized": [], "vocab": []}
    monkeypatch.setattr(state_mod, "compile_kernel", lambda *a, **kw: SimpleNamespace(args=(None, None)))
    monkeypatch.setattr(linear_mod, "QuantizedProjection", lambda *a, **kw: calls["quantized"].append((a, kw)) or "q")
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", lambda *a, **kw: calls["unquantized"].append((a, kw)) or "u")
    monkeypatch.setattr(vocab_mod, "PreparedVocabularyProjection", lambda *a, **kw: calls["vocab"].append((a, kw)) or "v")
    monkeypatch.setattr(
        sampling_mod,
        "PreparedSampling",
        lambda *a, **kw: SimpleNamespace(prepare=lambda: None, functional=lambda **_: None),
    )
    monkeypatch.setattr(collectives_mod, "prepare_sampling_broadcast", lambda *a, **kw: None)

    hidden_size, vocab = 128, 256
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros((2,), dtype=torch.int32),
        row_generations=torch.zeros((2,), dtype=torch.int64),
        live_rows=torch.zeros((1,), dtype=torch.int32),
        request_state_rows=torch.zeros((2,), dtype=torch.int32),
        sample_enabled=torch.ones((2,), dtype=torch.int32),
    )
    requests = SimpleNamespace(
        capacity=2,
        vocab_size=vocab,
        generation=torch.zeros((2,), dtype=torch.int64),
        status=torch.zeros((2,), dtype=torch.int32),
        error_code=torch.zeros((2,), dtype=torch.int32),
        consumed_tokens=torch.zeros((2, 1), dtype=torch.int32),
        pending_token=torch.zeros((2,), dtype=torch.int32),
    )
    pool = SimpleNamespace(
        last_hidden=torch.zeros((2, hidden_size), dtype=torch.bfloat16),
        layout=SimpleNamespace(geometry=SimpleNamespace(hidden_size=hidden_size)),
    )
    head = _fake_mxfp8_weight(vocab // tp_world, hidden_size) if native_mxfp8 else torch.zeros((vocab // tp_world, hidden_size), dtype=torch.bfloat16)
    workspace = object()
    vocab_rt = None if tp_world == 1 else object()
    resume = state_mod.PreparedResume(
        inputs, requests, pool,
        torch.zeros((2, hidden_size), dtype=torch.bfloat16),
        torch.zeros((2, vocab), dtype=torch.bfloat16),
        head, None, None, None,
        session=None, name="resume2",
        local_logits=torch.zeros((2, vocab // tp_world), dtype=torch.bfloat16) if tp_world > 1 else None,
        vocabulary_runtime=vocab_rt, workspace=workspace,
    )
    if tp_world == 1:
        if native_mxfp8:
            assert resume.projection == "q"
            args, kw = calls["quantized"][0]
            assert args[1] is head and kw["activation_mode"] == "auto" and kw["workspace"] is workspace
        else:
            assert resume.projection == "u"
            assert calls["unquantized"][0][0][1] is head
    else:
        assert resume.projection == "v"
        args, kw = calls["vocab"][0]
        assert args[1] is head and kw["activation_mode"] == "auto" and kw["workspace"] is workspace


@pytest.mark.parametrize("tp_world", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("case", ["native_mxfp8", "separate_draft_head"])
def test_prepared_mtp_head_dispatch_and_activation_mode(monkeypatch, tp_world, case):
    import hyperflare_recipes.components.vocabulary as vocab_mod
    from hyperflare_recipes.recipes.qwen38 import mtp

    class _Stub:
        def __init__(self, *args, **kwargs):
            self.output = torch.zeros((4, 2560), dtype=torch.bfloat16)
            self.experts = SimpleNamespace(reduces_into_shared=False)

        def prepare_combine_norm(self, *args, **kwargs):
            pass

    calls = {"quantized": [], "unquantized": [], "vocab": []}
    for attr in ("PreparedEmbedding", "PreparedMTPFeedback", "PreparedHyperconnection", "PreparedAttention", "PreparedQwenMoe"):
        monkeypatch.setattr(mtp, attr, _Stub)
    monkeypatch.setattr(mtp, "QuantizedProjection", lambda *a, **kw: calls["quantized"].append((a, kw)) or "q")
    monkeypatch.setattr(mtp, "UnquantizedProjection", lambda *a, **kw: calls["unquantized"].append((a, kw)) or "u")
    monkeypatch.setattr(vocab_mod, "PreparedVocabularyProjection", lambda *a, **kw: calls["vocab"].append((a, kw)) or "v")

    scratch = mtp.MTPScratch.allocate(4, 2, "cpu", world_size=tp_world)
    ids = torch.zeros(4, dtype=torch.int64)
    target = torch.zeros((4, 10240), dtype=torch.bfloat16)
    selected = torch.zeros(2, dtype=torch.int64)
    metadata = SimpleNamespace(request_ids=torch.zeros(4, dtype=torch.int64))
    layer = SimpleNamespace(attn_hyper_connection=object(), mlp_hyper_connection=object(), self_attn=object())
    mxfp8_head = _fake_mxfp8_weight(248320 // tp_world, 2560)
    nvfp4_draft = SimpleNamespace(out_features=248320 // tp_world, in_features=2560)
    weights = SimpleNamespace(
        module=SimpleNamespace(layers=[layer], hyper_connection_mixer=object()),
        attention={},
        moe=object(),
        embedding=SimpleNamespace(device=torch.device("cpu")),
        lm_head=mxfp8_head if case == "native_mxfp8" else torch.zeros((248320 // tp_world, 2560), dtype=torch.bfloat16),
        draft_head=None if case == "native_mxfp8" else nvfp4_draft,
    )
    workspace = ScratchArena("cpu")
    vocab_rt = None if tp_world == 1 else object()
    op = mtp.PreparedMTP(
        weights, scratch, ids, target, object(), metadata, object(),
        workspace, output_indices=selected, session=SimpleNamespace(prepare=lambda _: None),
        name="mtp", vocabulary_runtime=vocab_rt,
    )
    expected_head = mxfp8_head if case == "native_mxfp8" else nvfp4_draft
    expected_mode = "auto" if case == "native_mxfp8" else "a16"
    if tp_world == 1:
        assert op.lm_head == "q" and calls["unquantized"] == []
        args, kw = calls["quantized"][0]
        assert args[1] is expected_head and kw["activation_mode"] == expected_mode and kw["workspace"] is workspace
    else:
        assert op.lm_head == "v"
        args, kw = calls["vocab"][0]
        assert args[1] is expected_head and kw["activation_mode"] == expected_mode and kw["workspace"] is workspace


def test_mtp_weights_load_accepts_mxfp8_without_nvfp4_conversion_and_rejects_bad_heads(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import mtp_weights as mtp_w

    mini_geometry = replace(QWEN4_35B_GEOMETRY, vocab_size=256, hidden_size=128)
    manifest = SimpleNamespace(geometry=mini_geometry, tensors={})
    device = torch.device("cpu")

    class _FakeModule:
        def __init__(self):
            subs = {
                "q_proj": SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16)),
                "k_proj": SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16)),
                "v_proj": SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16)),
                "o_proj": SimpleNamespace(weight=torch.zeros((128, 8), dtype=torch.bfloat16)),
                "indexer.index_qk_proj": SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16)),
            }
            self.layers = [
                SimpleNamespace(
                    attn_hyper_connection=object(),
                    mlp_hyper_connection=object(),
                    self_attn=SimpleNamespace(
                        get_submodule=lambda n: subs[n],
                        register_buffer=lambda *a, **kw: None,
                    ),
                )
            ]

        def named_parameters(self):
            return ()

    class _FakeLoader:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def load_shared(self):
            return object()

        def load_tensor(self, _name):
            return torch.zeros((1,), dtype=torch.bfloat16)

        def load_experts(self):
            return object()

    nvfp4_calls = []
    orig_device = torch.device
    monkeypatch.setattr(mtp_w.torch, "device", lambda *a: orig_device(*a) if len(a) == 1 else device)
    monkeypatch.setattr(mtp_w, "allocated_tensor_bytes", lambda _dev: 0)
    monkeypatch.setattr(mtp_w, "create_mtp_modules", lambda _m: _FakeModule())
    monkeypatch.setattr(mtp_w, "MTPWeightLoader", _FakeLoader)
    monkeypatch.setattr(mtp_w, "packed_down_projection", lambda _m: None)
    monkeypatch.setattr(mtp_w, "persistent_cat", lambda tensors: torch.cat(tensors, dim=0))
    monkeypatch.setattr(mtp_w, "nvfp4_draft_head", lambda w: nvfp4_calls.append(w) or "nvfp4_head")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev: None)

    # Need small split widths matching the fake q/k/v tensors in _FakeModule.
    tiny_geom = replace(mini_geometry, num_attention_heads=1, num_key_value_heads=1, head_dim=8)
    manifest = SimpleNamespace(geometry=tiny_geom, tensors={})
    emb = torch.zeros((256, 128), dtype=torch.bfloat16)
    shard = TensorParallelShard(0, 2)

    mxfp8_head = _fake_mxfp8_weight(128, 128, device=device)
    loaded = mtp_w.MTPWeights.load(manifest, orig_device("cuda:0"), embedding_weight=emb, lm_head_weight=mxfp8_head, shard=shard)
    assert loaded.lm_head is mxfp8_head
    assert loaded.draft_head is None
    assert nvfp4_calls == []

    # Reject wrong shape or unsupported non-MXFP8 packed head.
    bad_shape = _fake_mxfp8_weight(256, 128, device=device)
    with pytest.raises(ValueError, match="BF16 or MXFP8"):
        mtp_w.MTPWeights.load(manifest, orig_device("cuda:0"), embedding_weight=emb, lm_head_weight=bad_shape, shard=shard)
    with pytest.raises(ValueError, match="BF16 or MXFP8"):
        mtp_w.MTPWeights.load(manifest, orig_device("cuda:0"), embedding_weight=emb, lm_head_weight=object(), shard=shard)

    # BF16 lm_head continues to synthesize the NVFP4 draft head.
    bf16_head = torch.zeros((128, 128), dtype=torch.bfloat16)
    loaded_bf16 = mtp_w.MTPWeights.load(manifest, orig_device("cuda:0"), embedding_weight=emb, lm_head_weight=bf16_head, shard=shard)
    assert loaded_bf16.lm_head is bf16_head
    assert loaded_bf16.draft_head == "nvfp4_head"
    assert nvfp4_calls == [bf16_head]


@pytest.mark.parametrize("with_draft_head", [False, True], ids=["shared_mxfp8_head", "explicit_draft_head"])
def test_qwen38_dflash_speculative_preparation_threads_head_and_activation_mode(monkeypatch, with_draft_head):
    from hyperflare_recipes.components import dflash2_preparation
    from hyperflare_recipes.recipes.qwen38 import dflash

    captured = {}

    def fake_base_init(self, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(dflash2_preparation.DFlash2Preparation, "__init__", fake_base_init)
    monkeypatch.setattr(dflash.GDNLayerRecords, "allocate", classmethod(lambda cls, *a, **kw: "records"))

    packed_head = _fake_mxfp8_weight(128, 128)
    explicit_draft = SimpleNamespace(out_features=128, in_features=128)
    weights = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        shard=TensorParallelShard(0, 1),
        tree=SimpleNamespace(lm_head=SimpleNamespace(weight=torch.empty((128, 128), device="meta"))),
        lm_head=packed_head,
        target_lm_head=packed_head,
    )
    pool = SimpleNamespace(
        backing=torch.zeros((1,), dtype=torch.bfloat16),
        gdn={0: SimpleNamespace(recurrent=torch.zeros((1, 48, 1, 1)))},
    )
    requests = SimpleNamespace(capacity=2)
    draft_config = SimpleNamespace(block_size=8)

    dflash.SpeculativePreparation(
        weights=weights,
        draft_weights=object(),
        draft_config=draft_config,
        draft_embedding=object(),
        pool=pool,
        requests=requests,
        inputs=object(),
        scratch=object(),
        workspaces=object(),
        rotary=object(),
        cache={},
        table=object(),
        session=object(),
        completion=object(),
        frame=object(),
        sequence=object(),
        context=1024,
        prefill_capacity=128,
        max_cache_pages=16,
        draft_head=explicit_draft if with_draft_head else None,
    )
    if with_draft_head:
        assert captured["head"] is explicit_draft
        assert captured["head_activation_mode"] == "a16"
    else:
        assert captured["head"] is packed_head
        assert captured["head_activation_mode"] == "auto"


def test_dflash2_preparation_preserves_default_a16_and_forwards_custom_head_activation_mode(monkeypatch):
    from hyperflare_recipes.components import dflash2_preparation

    monkeypatch.setattr(dflash2_preparation.SpeculativeRngState, "allocate", classmethod(lambda cls, *a, **kw: None))
    monkeypatch.setattr(dflash2_preparation.DraftScratch, "allocate", classmethod(lambda cls, *a, **kw: None))
    monkeypatch.setattr(dflash2_preparation, "conv_geometry", lambda _cfg: (4, 16))

    weights = SimpleNamespace(
        config=SimpleNamespace(draft=SimpleNamespace(attention=SimpleNamespace(window=256))),
        shard=TensorParallelShard(0, 1),
    )
    pool = SimpleNamespace(backing=torch.zeros((1,)))
    requests = SimpleNamespace(capacity=2, generation=torch.zeros((2,), dtype=torch.int64))

    default_prep = dflash2_preparation.DFlash2Preparation(
        weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
        page_tokens=64, completion=None, frame=None, sequence=None, session=None, workspace=None,
    )
    assert default_prep.forwards.draft.keywords["head_activation_mode"] == "a16"

    auto_prep = dflash2_preparation.DFlash2Preparation(
        weights, pool, requests, None, None, decoder=None, embedding=None, head=None,
        page_tokens=64, completion=None, frame=None, sequence=None, session=None, workspace=None,
        head_activation_mode="auto",
    )
    assert auto_prep.forwards.draft.keywords["head_activation_mode"] == "auto"


def test_inspect_replacement_tracks_mxfp8_lm_head_and_device_bytes(tmp_path):
    # Plain NVFP4 Qwen4-35B with native MXFP8 lm_head (like local-inference-lab/Qwen4-35B-A3B).
    cfg = _modelopt_config(QWEN4_35B_GEOMETRY, lm_head_quant={"quant_algo": "MXFP8", "group_size": 32})
    for layer in range(QWEN4_35B_GEOMETRY.num_hidden_layers):
        cfg["quantization_config"]["quantized_layers"][
            f"{qwen38.TEXT_PREFIX}.layers.{layer}.mlp.experts"
        ] = {"quant_algo": "NVFP4", "group_size": 16}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    base = QWEN4_35B_RECIPE.checkpoints[0]
    stored = 34_500_000_000
    replacement = replace(base, repository="local-inference-lab/Qwen4-35B-A3B", revision="abc123", stored_bytes=stored)
    inspected = inspect_replacement(tmp_path, replacement)
    assert isinstance(inspected, Qwen38Checkpoint)
    assert inspected.mxfp8_lm_head is True
    scale_mma_bytes = QWEN4_35B_GEOMETRY.vocab_size * (QWEN4_35B_GEOMETRY.hidden_size // 32)
    assert inspected.device_bytes == stored - QWEN4_35B_GEOMETRY.ple_table_bytes + scale_mma_bytes
    assert inspected.expansion_bytes == 0

    # CSF Qwen3.8 checkpoint whose only difference from baseline is MXFP8 lm_head.
    csf_dir = tmp_path / "csf"
    csf_dir.mkdir()
    csf_cfg = _modelopt_config(QWEN38_GEOMETRY, lm_head_quant={"quant_algo": "MXFP8", "group_size": 32})
    (csf_dir / "config.json").write_text(json.dumps(csf_cfg))
    csf_base = RECIPE.checkpoints[0]
    csf_stored = csf_base.stored_bytes - 615_000_000
    csf_replacement = replace(csf_base, repository="local/qwen38-mxfp8-head", revision="def456", stored_bytes=csf_stored)
    csf_inspected = inspect_replacement(csf_dir, csf_replacement)
    assert isinstance(csf_inspected, Qwen38Checkpoint)
    assert csf_inspected.mxfp8_lm_head is True
    q38_scale_mma = QWEN38_GEOMETRY.vocab_size * (QWEN38_GEOMETRY.hidden_size // 32)
    expected_device = csf_stored - QWEN38_GEOMETRY.ple_table_bytes + q38_scale_mma
    assert csf_inspected.device_bytes == expected_device
    assert csf_inspected.scale_compressed_device_bytes["csf"] == expected_device - csf_inspected.expansion_bytes

    # Verify Recipe.weights_bytes does not double-count expansion_bytes and reflects VRAM savings across TP1/2/4.
    embedding = QWEN38_GEOMETRY.vocab_size * QWEN38_GEOMETRY.hidden_size * 2
    sharded = expected_device - embedding
    router_pad_q38 = QWEN38_GEOMETRY.num_hidden_layers * 15 * QWEN38_GEOMETRY.hidden_size * 2
    for world_size in (1, 2, 4):
        default_q38 = RECIPE.weights_bytes(csf_inspected, world_size)
        base_q38 = RECIPE.weights_bytes(csf_base, world_size)
        assert default_q38 < base_q38
        expected_q38_default = -(-(sharded + csf_inspected.expansion_bytes) // world_size) + embedding + router_pad_q38
        assert default_q38 == expected_q38_default

        csf_params = replace(
            RECIPE.parameters,
            expert_scale_compression=replace(RECIPE.parameters.expert_scale_compression, encoding="csf"),
        )
        csf_q38 = RECIPE.weights_bytes(csf_inspected, world_size, csf_params)
        base_csf_q38 = RECIPE.weights_bytes(csf_base, world_size, csf_params)
        assert csf_q38 < base_csf_q38
        assert csf_q38 == -(-sharded // world_size) + embedding + router_pad_q38

        # --online-mxfp8 --online-mxfp8-scope all must not double-subtract lm_head savings
        # when checkpoint.mxfp8_lm_head is already True.
        online_all_params = replace(
            QWEN4_35B_RECIPE.parameters,
            speculation=SpeculationParameters(
                draft_tokens=5,
                max_draft_tokens=7,
                token_capacity=128,
                packed_verification=True,
                method="dflash2",
                supported_methods=("mtp", "dflash2"),
            ),
            online_mxfp8=replace(QWEN4_35B_RECIPE.parameters.online_mxfp8, enabled=True, scope="all"),
        )
        online_mxfp8_q4 = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size, online_all_params)
        online_draft_params = replace(
            online_all_params,
            online_mxfp8=replace(online_all_params.online_mxfp8, scope="draft"),
        )
        online_draft_q4 = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size, online_draft_params)
        assert online_mxfp8_q4 == online_draft_q4

        default_q4 = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size)
        base_q4 = QWEN4_35B_RECIPE.weights_bytes(base, world_size)
        assert default_q4 < base_q4
        csf_q4_params = replace(
            QWEN4_35B_RECIPE.parameters,
            expert_scale_compression=replace(QWEN4_35B_RECIPE.parameters.expert_scale_compression, encoding="csf"),
        )
        csf_q4 = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size, csf_q4_params)
        assert csf_q4 < default_q4


@pytest.mark.parametrize("draft_head_quant", ["nvfp4", "mxfp8"])
def test_validate_and_bootstrap_draft_head_quantization_on_mxfp8_lm_head(monkeypatch, draft_head_quant):
    from hyperflare_recipes.recipes.qwen38 import bootstrap

    base_ckpt = QWEN4_35B_RECIPE.checkpoints[0]
    mxfp8_ckpt = Qwen38Checkpoint(
        **{f.name: getattr(base_ckpt, f.name) for f in base_ckpt.__dataclass_fields__.values()},
        mxfp8_lm_head=True,
    )
    bf16_ckpt = Qwen38Checkpoint(
        **{f.name: getattr(base_ckpt, f.name) for f in base_ckpt.__dataclass_fields__.values()},
        mxfp8_lm_head=False,
    )
    dflash_params = replace(
        QWEN4_35B_RECIPE.parameters,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            method="dflash2",
            supported_methods=("mtp", "dflash2"),
        ),
        draft_quantization=replace(
            QWEN4_35B_RECIPE.parameters.draft_quantization,
            draft_head_quantization=draft_head_quant,
        ),
    )
    ctx_mxfp8 = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=mxfp8_ckpt,
        root=dflash_params,
        defaults=QWEN4_35B_RECIPE.parameters,
        gpus=(),
        world_size=1,
    )
    if draft_head_quant == "mxfp8":
        with pytest.raises(UsageError, match="--draft-head-quantization mxfp8 requires BF16"):
            dflash_params.validate(ctx_mxfp8)
    else:
        dflash_params.validate(ctx_mxfp8)

    # Without --draft-head-quantization, DFlash2 validates cleanly on an MXFP8-head checkpoint.
    default_dflash = replace(
        dflash_params,
        draft_quantization=replace(dflash_params.draft_quantization, draft_head_quantization=None),
    )
    default_dflash.validate(replace(ctx_mxfp8, root=default_dflash))

    # On a BF16-head checkpoint, --draft-head-quantization remains valid.
    dflash_params.validate(replace(ctx_mxfp8, checkpoint=bf16_ckpt))

    # bootstrap.prepare_model rejects mxfp8 fast before ModelWeights.load, while allowing nvfp4.
    load_called = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_qwen38_checkpoint",
        lambda _snap: SimpleNamespace(
            geometry=QWEN4_35B_GEOMETRY,
            quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}},
        ),
    )

    class _StopAfterLoad(RuntimeError):
        pass

    def _fake_load(cls, *a, **kw):
        load_called.append(True)
        raise _StopAfterLoad()

    monkeypatch.setattr(bootstrap.ModelWeights, "load", classmethod(_fake_load))
    cfg = bootstrap.PreparationConfig(
        parameters=dflash_params,
        geometry=QWEN4_35B_GEOMETRY,
        draft_snapshot="/tmp/fake-draft",
        snapshot_budget_bytes=256 << 20,
    )
    if draft_head_quant == "mxfp8":
        with pytest.raises(ValueError, match="MXFP8 draft head conversion requires BF16"):
            bootstrap.prepare_model("/tmp/fake-snap", cfg)
        assert load_called == []
    else:
        with pytest.raises(_StopAfterLoad):
            bootstrap.prepare_model("/tmp/fake-snap", cfg)
        assert load_called == [True]


@pytest.mark.parametrize("shortlist_only", [True, False], ids=["shortlist_only", "full_gather"])
@pytest.mark.parametrize("head_activation_mode", ["a16", "auto"])
def test_prepared_draft_forwards_head_activation_mode_for_both_projection_paths(
    monkeypatch, shortlist_only, head_activation_mode
):
    from hyperflare_recipes.components import dflash2

    recorded = []

    class _DummyOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    class _RecordVocab:
        def __init__(self, *args, **kwargs):
            recorded.append((args, kwargs))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dflash2, "PreparedShardedEmbedding", _DummyOp)
    monkeypatch.setattr(dflash2, "PreparedCandidateSelector", _DummyOp)
    monkeypatch.setattr(dflash2, "PreparedVocabularyProjection", _RecordVocab)
    monkeypatch.setattr(dflash2, "persistent_copy", lambda tensor: tensor)
    monkeypatch.setattr(dflash2, "_norm", lambda weight, eps: (weight, eps))

    block_size, hidden, vocab = 4, 64, 128
    templates = SimpleNamespace(
        local_embedding=torch.zeros((block_size, hidden), dtype=torch.bfloat16),
        embedding=torch.zeros((block_size, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((block_size, hidden), dtype=torch.bfloat16),
        local_logits=torch.zeros((block_size, vocab), dtype=torch.bfloat16),
        gathered_logits=torch.zeros((block_size, vocab), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        tokens=block_size,
        block_size=block_size,
        hidden_size=hidden,
        vocabulary_size=vocab,
        local_vocabulary_size=vocab,
    )
    metadata = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int64),
        token_ids=torch.zeros((block_size,), dtype=torch.int64),
        live_counts=torch.ones((1,), dtype=torch.int32),
    )
    draft_cfg = SimpleNamespace(
        text={"rms_norm_eps": 1e-6, "dflash_config": {"selector_top_k": 8, "conv_kernel_size": 4, "conv_group_size": 16}},
        attention=SimpleNamespace(window=64),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_cfg),
        draft=SimpleNamespace(layers=(), norm=torch.ones((hidden,), dtype=torch.bfloat16), selector=object()),
        shard=TensorParallelShard(0, 1),
    )
    head = _fake_mxfp8_weight(vocab, hidden)
    workspace = object()
    dflash2.PreparedDraft(
        weights,
        scratch,
        metadata,
        pool=None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=None,
        name="draft",
        workspace=workspace,
        embedding=torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        head=head,
        output_multiplier=1.0,
        final_logit_softcapping=None,
        templates=templates,
        shortlist_only=shortlist_only,
        head_activation_mode=head_activation_mode,
    )
    assert len(recorded) == 1
    args, kw = recorded[0]
    assert args[1] is head
    assert kw["activation_mode"] == head_activation_mode
    assert kw["workspace"] is workspace
    assert kw.get("gather", True) is (not shortlist_only)


def test_compressed_tensors_still_rejects_quantized_lm_head():
    geometry = QWEN4_35B_GEOMETRY
    cfg = {
        "architectures": [geometry.architecture],
        "model_type": geometry.model_type,
        "text_config": {
            **geometry.text_geometry,
            "layer_types": [
                "full_attention" if i % 4 == 3 else "linear_attention"
                for i in range(geometry.num_hidden_layers)
            ],
            "rope_parameters": {**qwen38.ROPE_GEOMETRY, "rope_type": "default"},
        },
        "vision_config": dict(geometry.vision_geometry),
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "ignore": [
                "re:.*embed_tokens.*",
                "re:.*hyper_connection.*",
                "re:.*ple.*",
                "re:.*visual.*",
                "re:.*mtp.*",
                "re:.*shared_expert_gate$",
                r"re:.*\.mlp\.gate$",
            ],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "group_size": 16,
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        },
    }
    with pytest.raises(CheckpointError, match="lm_head"):
        checkpoint._validate_config_and_quantization(cfg)


@pytest.mark.parametrize(
    ("recipe", "rank_bytes"),
    [
        (QWEN4_35B_RECIPE, (286_064_644, 143_032_324, 71_516_164)),
        (RECIPE, (357_580_804, 178_790_404, 89_395_204)),
    ],
)
@pytest.mark.parametrize("native_mxfp8", [True, False])
def test_dflash2_nvfp4_draft_head_budgets_separate_storage(recipe, rank_bytes, native_mxfp8):
    checkpoint = Qwen38Checkpoint(**vars(recipe.checkpoints[0]), mxfp8_lm_head=native_mxfp8)
    shared = replace(
        recipe.parameters,
        speculation=replace(recipe.parameters.speculation, method="dflash2", draft_tokens=7),
    )
    separate = replace(
        shared,
        draft_quantization=replace(shared.draft_quantization, draft_head_quantization="nvfp4"),
    )
    for world_size, expected in zip((1, 2, 4), rank_bytes, strict=True):
        context = ParameterContext(
            recipe=recipe,
            checkpoint=checkpoint,
            root=separate,
            defaults=recipe.parameters,
            gpus=(),
            world_size=world_size,
        )
        separate.validate(context)
        baseline = recipe.weights_bytes(checkpoint, world_size, shared)
        assert recipe.weights_bytes(checkpoint, world_size, separate) == baseline + expected


def test_dflash2_nvfp4_draft_head_from_mxfp8_lm_head_converts_and_accounts_bytes(monkeypatch):
    from dataclasses import dataclass
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from hyperflare_recipes.recipes.qwen38 import bootstrap

    class _StopAtBind(RuntimeError):
        pass

    fake_mxfp8_head = object.__new__(MXFP8LinearWeight)
    fake_nvfp4 = SimpleNamespace(
        values=torch.empty((64, 64), dtype=torch.uint8),
        scale_mma=torch.empty((128, 8), dtype=torch.uint8),
        global_scale=torch.ones((), dtype=torch.float32),
    )
    expected_extra = (
        fake_nvfp4.values.nbytes + fake_nvfp4.scale_mma.nbytes + fake_nvfp4.global_scale.nbytes
    )
    converted: list[object] = []
    bound_weights: list[object] = []

    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_qwen38_checkpoint",
        lambda _snap: SimpleNamespace(
            geometry=QWEN4_35B_GEOMETRY,
            quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}},
        ),
    )
    monkeypatch.setattr(
        vocab_mod,
        "nvfp4_draft_projection",
        lambda head: converted.append(head) or fake_nvfp4,
    )

    @dataclass(frozen=True)
    class _FakeLoadedWeights:
        target_lm_head: object
        lm_head: object
        allocated_bytes: int

    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        classmethod(
            lambda cls, *a, **kw: _FakeLoadedWeights(
                target_lm_head=fake_mxfp8_head,
                lm_head=fake_mxfp8_head,
                allocated_bytes=10_000,
            )
        ),
    )
    monkeypatch.setattr(
        TieredMoeAttachment,
        "bind_weights",
        lambda self, weights, **kw: (bound_weights.append(weights), (_ for _ in ()).throw(_StopAtBind())),
    )

    dflash_nvfp4 = replace(
        QWEN4_35B_RECIPE.parameters,
        speculation=replace(QWEN4_35B_RECIPE.parameters.speculation, method="dflash2", draft_tokens=7),
        draft_quantization=replace(
            QWEN4_35B_RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4",
        ),
    )
    cfg = bootstrap.PreparationConfig(
        parameters=dflash_nvfp4,
        geometry=QWEN4_35B_GEOMETRY,
        draft_snapshot="/tmp/fake-draft",
        snapshot_budget_bytes=256 << 20,
    )
    with pytest.raises(_StopAtBind):
        bootstrap.prepare_model("/tmp/fake-snap", cfg)
    assert converted == [fake_mxfp8_head]
    assert len(bound_weights) == 1
    assert bound_weights[0].allocated_bytes == 10_000 + expected_extra

    # Unsupported non-BF16 / non-MXFP8 target head raises ValueError cleanly.
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        classmethod(
            lambda cls, *a, **kw: _FakeLoadedWeights(
                target_lm_head=torch.empty((64, 64), dtype=torch.float16),
                lm_head=None,
                allocated_bytes=10_000,
            )
        ),
    )
    with pytest.raises(ValueError, match="NVFP4 draft head conversion requires BF16 or MXFP8"):
        bootstrap.prepare_model("/tmp/fake-snap", cfg)
