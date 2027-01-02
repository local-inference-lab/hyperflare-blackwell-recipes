# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SoloSpec release validation, CPU planning and the learned-chain contract."""

from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views, weight_payload_declaration
from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.qwen38_dense import contract
from hyperflare_recipes.recipes.qwen38_dense.bootstrap import PreparationConfig, _declared_weight_roots
from hyperflare_recipes.recipes.qwen38_dense.config import MODEL_ID, REVISION, ModelConfig
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.qwen38_dense.solospec_config import (
    FILES, MANIFEST_SHA256, REPOSITORY, SoloSpecConfig, checked_bytes,
)
from hyperflare_recipes.recipes.qwen38_dense.solospec_weights import (
    HEAD_SHAPES, SoloSpecWeights, adapter_sites, validate_embedding, validate_tensors,
)


LAYERS = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 16
FLAGS = ("--max-concurrency", "1", "--language-model-only", "--speculative-method", "solospec")


def _parameters(*flags, alias="qwen3.8-27b"):
    args = parse_args(["export", alias, "--gpus", "0", *flags], recipes=recipes())
    return preparation.resolve_parameters(resolve(alias), args)


def _pair(path, *, section=None, field=None, value=None):
    adapter = dict(base_model_name_or_path=MODEL_ID, revision=REVISION, peft_type="LORA", task_type="CAUSAL_LM",
                   r=128, lora_alpha=256, target_modules=["o_proj", "out_proj"], inference_mode=True,
                   bias="none", use_dora=False, use_rslora=False, fan_in_fan_out=False, lora_bias=False,
                   lora_dropout=0.0, rank_pattern={}, alpha_pattern={}, modules_to_save=None,
                   layers_to_transform=None, layer_replication=None, exclude_modules=None)
    head = dict(K=20, d_embed=5120, d_h=5120, depth=31, drop=0.5, drop_h=0.1, hid=512, m_h=32, r=512)
    manifest = dict(format="SoloSpec two-pass LoRA and LiteTree",
                    checkpoint=dict(repository=REPOSITORY, revision="2e1c77c5e46b2553cb15bafde6ea8a33852eb879"),
                    base_model=dict(repository=MODEL_ID, revision=REVISION, precision="NVFP4"),
                    adapter=dict(alpha=256, config=FILES[0], dtype="float32", parameters=92274688,
                                 rank=128, tensors=128, weights=FILES[1]),
                    litetree=dict(config=FILES[2], dtype="float32", parameters=8279929,
                                  state_dict="named parameters, strict loading", tensors=17, weights=FILES[3]))
    if section is not None:
        {"manifest": manifest, "target": manifest["base_model"], "adapter": adapter,
         "head": head, "weights": manifest["adapter"]}[section][field] = value
    (path / "litetree").mkdir()
    contents = (json.dumps(adapter).encode(), save({"a": torch.ones(2, 3)}),
                json.dumps(head).encode(), save({"w": torch.ones(1, 3)}))
    manifest["files_sha256"] = {}
    for name, data in zip(FILES, contents, strict=True):
        (path / name).write_bytes(data)
        manifest["files_sha256"][name] = hashlib.sha256(data).hexdigest()
    raw = json.dumps(manifest).encode()
    (path / "manifest.json").write_bytes(raw)
    return dict(target_repository=MODEL_ID, target_revision=REVISION, manifest_sha256=hashlib.sha256(raw).hexdigest())


def test_solospec_weight_declaration_enumerates_all_persistent_tensors():
    draft = SoloSpecWeights(
        tuple((torch.empty(1), torch.empty(1)) for _ in LAYERS),
        {name: torch.empty(1) for name in HEAD_SHAPES},
    )
    weights = SimpleNamespace(
        tree=SimpleNamespace(embed_tokens=None, norm=None, layers=()),
        head=None, draft=draft, draft_head=None, projections={}, vision=None,
    )
    roots, components = _declared_weight_roots(weights)
    assert roots["draft"] is draft
    declaration = declare_weights(roots, components=components, layers=())
    views = list(declared_views(declaration))
    names = [name for name, *_ in views]
    expected = {f"draft.factors[{layer}][{side}]" for layer in range(64) for side in range(2)}
    expected.update(f"draft.head[{name!r}]" for name in HEAD_SHAPES)
    assert len(names) == 145
    assert set(names) == expected
    payload = weight_payload_declaration(declaration)
    assert [view["name"] for view in payload["views"]] == names


def test_pair_metadata_and_declared_tensor_geometry(tmp_path):
    config = SoloSpecConfig.load(tmp_path, **_pair(tmp_path))
    assert config.noise_token == 248063
    assert sum(torch.Size(shape).numel() for shape in HEAD_SHAPES.values()) == config.text["litetree"]["parameters"]
    sites = tuple(adapter_sites(LAYERS))
    assert sites[0] == "base_model.model.model.layers.0.linear_attn.out_proj"
    assert sites[-1] == "base_model.model.model.layers.63.self_attn.o_proj"
    assert len(sites) * 128 * (6144 + 5120) == config.text["adapter"]["parameters"]
    with pytest.raises(ValueError, match="SHA-256"):
        SoloSpecConfig.load(tmp_path, target_repository=MODEL_ID, target_revision=REVISION,
                            manifest_sha256=MANIFEST_SHA256)


@pytest.mark.parametrize("section,field,value", [
    ("manifest", "format", "one-pass"), ("target", "revision", "0" * 40),
    ("target", "repository", "Qwen/Qwen3.8-27B"), ("target", "precision", "BF16"),
    ("adapter", "revision", "1" * 40), ("adapter", "base_model_name_or_path", "different"),
    ("adapter", "r", 64), ("adapter", "lora_alpha", 128), ("adapter", "use_dora", True),
    ("adapter", "target_modules", ["o_proj"]), ("adapter", "rank_pattern", {"out_proj": 32}),
    ("weights", "weights", "other.safetensors"), ("weights", "tensors", 126),
    ("head", "depth", 15), ("head", "d_embed", 4096), ("head", "K", 10), ("head", "r", 256),
])
def test_reject_incompatible_pair_even_with_consistent_digests(tmp_path, section, field, value):
    options = _pair(tmp_path, section=section, field=field, value=value)
    with pytest.raises(ValueError, match="SoloSpec|LiteTree"):
        SoloSpecConfig.load(tmp_path, **options)


@pytest.mark.parametrize("name", FILES)
def test_reject_replaced_pair_member(tmp_path, name):
    config = SoloSpecConfig.load(tmp_path, **_pair(tmp_path))
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_bytes(path, config.text["files_sha256"][name])
    path.unlink()
    with pytest.raises(FileNotFoundError):
        checked_bytes(path, config.text["files_sha256"][name])


def test_litetree_binds_exact_embedding_and_rejects_malformed_tensors():
    embedding = torch.arange(20).view(5, 4).bfloat16()
    info = dict(source="base_model", dtype="BF16", shape=[5, 4], safetensors_key="model.language_model.embed_tokens.weight",
                raw_tensor_sha256=hashlib.sha256(embedding.view(torch.uint8).numpy()).hexdigest())
    validate_embedding(embedding, info)
    with pytest.raises(ValueError, match="digest"):
        validate_embedding(embedding.flip(0), info)
    with pytest.raises(ValueError, match="BF16"):
        validate_embedding(embedding.float(), info)
    head = {name: torch.empty(shape, device="meta") for name, shape in HEAD_SHAPES.items()}
    validate_tensors(head, HEAD_SHAPES)
    for bad in (head["T"].half(), head["T"].transpose(1, 2)):
        with pytest.raises(ValueError, match="FP32 T"):
            validate_tensors({**head, "T": bad}, HEAD_SHAPES)
    del head["Wh.weight"]
    with pytest.raises(ValueError, match="names"):
        validate_tensors(head, HEAD_SHAPES)


@pytest.mark.parametrize("flags,alias", [
    (FLAGS, "qwen3.8-27b-qad"), (FLAGS[2:], "qwen3.8-27b"), (FLAGS[:2] + FLAGS[3:], "qwen3.8-27b"),
    ((*FLAGS, "--online-mxfp8"), "qwen3.8-27b"), ((*FLAGS, "--mtp-draft-tokens", "0"), "qwen3.8-27b"),
    ((*FLAGS, "--draft-head-quantization", "mxfp8"), "qwen3.8-27b"),
])
def test_reject_incompatible_plans(flags, alias):
    with pytest.raises(UsageError):
        _parameters(*flags, alias=alias)


def test_chain_plan_uses_one_target_and_stock_speculative_storage():
    model = resolve("qwen3.8-27b")
    params = _parameters(*FLAGS, "--mtp-draft-tokens", "15")
    params.validate_solospec_parameters()
    with pytest.raises(UsageError, match="revision"):
        params.validate_solospec(None)
    with pytest.raises(UsageError, match="revision"):
        params.validate_solospec(replace(model.checkpoint, revision="0" * 40))
    gpu = planning.Gpu(0, "GB10", "GPU-test", 128 << 30, 127 << 30, (12, 1))
    plan = planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)
    ar = model.recipe.weights_bytes(model.checkpoint, 1, params.without_speculation())
    assert plan.weights_bytes == ar + 402_218_468
    assert ("solospec.manifest_sha256", ParameterScope.DRAFT_WEIGHT, MANIFEST_SHA256) in params.manifest_parameters(
        plan.parameter_context)
    config = ModelConfig(dict(layer_types=LAYERS, num_key_value_heads=4, head_dim=256,
                              hidden_size=5120, vocab_size=248320), {}, draft=SoloSpecConfig({}))
    layout = continuation_layout(config, mtp=True, verification_width=16)
    assert layout.row_bytes == plan.costs.state_row_bytes
    assert page_bytes(config) == plan.costs.page_bytes
    assert not any(r.name.startswith("draft") for r in layout.regions)
    assert layout.region("layer0.convolution").shape == (10240, 18)
    prepared = PreparationConfig(parameters=params, draft_snapshot=model.checkpoint.repository)
    assert (1, 1, 1) in prepared.speculative_round_shapes
    assert (1, 16, 16) in prepared.speculative_round_shapes
    pool = ContinuationPool.for_model(config, 3, 2, "meta", mtp=True, verification_width=16)
    inputs = BatchInputs.allocate(16, 2, "meta", capacity=1)
    buffers = dict(inputs.buffers(), state_pool=pool.backing, request_pending_token=torch.zeros(1, dtype=torch.int64))
    signatures = {"chain": GraphSignature("speculative", 1, 16, tuple(inputs.buffers()), speculation_enabled=True)}
    document = contract.prepare(signatures, buffers, pool, vocabulary=config.vocabulary)
    graph, = document["graphs"]
    assert graph["kind"] == proto.SPECULATIVE and graph["state_rows_per_request"] == 1
    assert graph["draft_cursor"]["lag_tokens"] == 0
    assert graph["pending_token"]["buffer"] == "request_pending_token"
    assert len(document["cache"]["regions"]) == 33


def test_default_and_ar_plans_do_not_declare_solospec():
    for flags, method in (((), "dflash2"), (("--no-mtp",), None)):
        params = _parameters(*flags)
        assert (params.speculation.method if params.speculation else None) == method
        assert not any(key.startswith("solospec.") for key, _, _ in params.manifest_parameters(
            ParameterContext(recipe=resolve("qwen3.8-27b").recipe, root=params)))
