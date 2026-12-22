# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for Ergo steering weights, graph inputs and residual boundaries."""

from dataclasses import replace
import hashlib

import pytest
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from hyperflare_recipes.components.mixed_batch import combine_mixed_metadata
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2, TEXT_FORWARD_GRAPH_KINDS
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.ergo import bootstrap, contract
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.decoder import PreparedDecoder, PreparedLayer
from hyperflare_recipes.recipes.ergo.pool import ContinuationPool
from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters, RECIPE
from hyperflare_recipes.recipes.ergo.steering import SteeringSidecar, steer_attention, steer_shared_expert
from hyperflare_recipes.recipes.ergo.weights import ModelWeights
from hyperflare_recipes.reference.ergo import create_synthetic_checkpoint, create_synthetic_dspark_checkpoint
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.tensor_metadata import NumericStorage, merge_ranges, tensor_ranges


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    root = tmp_path_factory.mktemp("ergo")
    target = create_synthetic_checkpoint(
        root / "target", quantization="bf16", hidden=4, layers=2, heads=2, kv_heads=1,
        num_experts=2, top_k=1, global_attention_every_n_layers=2, vocab_size=32,
    )
    draft = create_synthetic_dspark_checkpoint(root / "draft", target, target_layer_ids=(0, 1))
    return ModelConfig.load(target, draft_snapshot=draft)


def _load(path, config, tensors, **metadata):
    save_file(tensors, path, metadata=metadata)
    return SteeringSidecar.load(path, torch.device("cpu"), config=config)


def _weights(config, steering=None):
    return ModelWeights(config, TensorParallelShard(0, 1), torch.empty(0), torch.empty(0), torch.empty(0), (), 0,
                        steering=steering)


def _dual():
    return {
        "layers.1.basis": torch.eye(2, 4, dtype=torch.bfloat16),
        "layers.1.strength": torch.tensor([0.5, 2.0]),
        "layers.1.read_basis": torch.tensor([[0., 0., 2., 0.], [0., 0., 0., -1.]]),
        "layers.1.shared_basis": torch.tensor([[0., 0., 1., 0.]]),
        "layers.1.shared_strength": torch.tensor([1.0]),
        "layers.1.shared_read_basis": torch.tensor([[3., 0., 0., 0.]], dtype=torch.bfloat16),
    }


@pytest.mark.parametrize("alias", ["ergo", "ergo-mxfp8"])
def test_export_and_cache_identity_follow_sidecar_bytes(tmp_path, config, alias):
    path = tmp_path / "weights.safetensors"
    args = parse_args(["export", alias, "--steering-sidecar", str(path)], recipes=(RECIPE,))
    model = resolve(alias)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint)
    with pytest.raises(UsageError, match="--steering-sidecar"):
        ErgoParameters(steering_sidecar=str(path)).validate(ctx)
    for invalid in ("", "   ", 7):
        with pytest.raises(ValueError, match="non-empty path"):
            ErgoParameters(steering_sidecar=invalid)
    key = "ergo.steering_sidecar_sha256"
    assert key not in {k for k, _, _ in RECIPE.parameters.manifest_parameters(ctx)}
    weights = _weights(config)
    identities = set()
    for strength in (None, 1., 0.5):
        if strength is not None:
            sidecar = _load(path, config, {"layers.0.basis": torch.eye(1, 4), "layers.0.strength": torch.tensor(strength)})
            params = preparation.resolve_parameters(model, args)
            params.validate(ctx)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert (key, ParameterScope.TARGET_WEIGHT, digest) in params.manifest_parameters(ctx)
            assert sidecar.sha256.hex() == digest
            weights = replace(weights, steering=sidecar)
        for draft in (None, config.draft):
            identities.add(bootstrap._checkpoint_identity(replace(weights, draft=draft), ["header"], "float8_e4m3fn"))
    assert len(identities) == 6


@pytest.mark.parametrize("shared", [False, True])
def test_v1_independent_branches(tmp_path, config, shared):
    index = int(shared)
    prefix = "layers.1.shared_" if shared else "layers.0."
    sidecar = _load(tmp_path / "v1", config, {
        prefix + "basis": torch.eye(3, 4), prefix + "strength": torch.tensor(3.0),
    }, schema_version="1", format="flare-runtime-steering-v1")
    layer = sidecar.layers[index]
    x = torch.ones(1, 4)
    scales = torch.ones(1, 1)
    expected = torch.tensor([[-2., -2., -2., 1.]])
    assert torch.equal(steer_attention(x, layer, scales), x if shared else expected)
    assert torch.equal(steer_shared_expert(x, layer, scales), expected if shared else x)
    assert torch.equal(x, torch.ones_like(x))


@pytest.mark.parametrize("dtype,bits,payload", [(torch.float32, torch.int32, 0x7FC00123), (torch.bfloat16, torch.int16, 0x7FC1)])
def test_v2_oblique_branches_preserve_disabled_bits_and_rebuild_views(tmp_path, config, dtype, bits, payload):
    with NumericStorage() as registry:
        sidecar = _load(tmp_path / "v2", config, _dual(), schema_version="2", read_site="post_o_proj")
    decl = declare_weights(_weights(config, sidecar), components=("steering",))
    views = {name: value for name, _, value, _, _ in declared_views(decl)}
    assert set(views) == {
        f"weights.steering.layers[1].{site}.{field}"
        for site in ("attention", "shared") for field in ("basis", "read_basis", "strength")
    }
    assert all(t.dtype == torch.float32 for t in views.values())
    assert registry.ranges() == merge_ranges(span for t in views.values() for span in tensor_ranges(t))
    x = torch.tensor([[-0., 1., 2., 3.], [2., 4., 6., 8.]], dtype=dtype)
    x.view(bits)[0, 1] = payload
    original = x.view(bits).clone()
    scales = torch.tensor([[0.], [0.5]])
    for steer, expected in ((steer_attention, [-1., 12., 6., 8.]), (steer_shared_expert, [2., 4., 3., 8.])):
        out = steer(x, sidecar.layers[1], scales)
        assert out.data_ptr() != x.data_ptr()
        assert torch.equal(out[0].view(bits), original[0])
        assert torch.equal(out[1], torch.tensor(expected, dtype=dtype))
        assert torch.equal(x.view(bits), original)


@pytest.mark.parametrize("field,value,error", [
    ("basis", torch.eye(4), "rank"),
    ("basis", torch.zeros(2, 4), "all-zero basis"),
    ("basis", torch.tensor([[1., 0., 0., 0.]] * 2), "must be orthogonal"),
    ("basis", torch.eye(2, 5), "shape"),
    ("basis", torch.eye(2, 4, dtype=torch.float16), "FP32 or BF16"),
    ("shared_basis", torch.full((1, 4), 2.), "zero or unit-norm"),
    ("shared_basis", torch.full((1, 4), 1e-30), "zero or unit-norm"),
    ("shared_strength", torch.tensor(-1.), "nonnegative"),
    ("strength", torch.tensor(float("inf")), "finite"),
    ("strength", torch.tensor([1.]), "scalar or"),
    ("strength", torch.tensor(2.1), "at most 2.0"),
    ("shared_strength", torch.tensor([2.1]), "at most 2.0"),
    ("shared_strength", torch.tensor(1, dtype=torch.int32), "FP32"),
    ("read_basis", torch.zeros(1, 4), "shape"),
    ("shared_read_basis", torch.full((1, 4), float("nan")), "finite"),
    ("unknown", torch.ones(1), "unexpected"),
])
def test_invalid_branch(tmp_path, config, field, value, error):
    with pytest.raises(ValueError, match=error):
        _load(tmp_path / "bad", config, {**_dual(), "layers.1." + field: value}, schema_version="2")


@pytest.mark.parametrize("version,strength", [("1", [2.1]), ("2", 2.1)])
def test_invalid_late_layer_registers_no_persistent_weights(tmp_path, config, version, strength):
    path = tmp_path / "invalid"
    save_file({
        "layers.0.basis": torch.eye(1, 4), "layers.0.strength": torch.tensor(1.),
        "layers.1.basis": torch.eye(1, 4), "layers.1.strength": torch.tensor(strength),
    }, path, metadata={"schema_version": version})
    for loader, kwargs in ((SteeringSidecar, {"config": config}), (SteeringSidecarV2, {"hidden_size": 4})):
        with NumericStorage() as registry, pytest.raises(ValueError, match="at most 2.0 for vectors and schema v2"):
            loader.load(path, torch.device("cpu"), **kwargs)
        assert not registry.entries


def test_zero_read_on_only_positive_direction_is_ineffective(tmp_path):
    path = tmp_path / "ineffective"
    save_file({
        "layers.0.basis": torch.eye(2, 4), "layers.0.strength": torch.tensor([0., 1.]),
        "layers.0.read_basis": torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]]),
    }, path, metadata={"format": "flare-runtime-steering-v2"})
    with NumericStorage() as registry, pytest.raises(ValueError, match="positive-strength"):
        SteeringSidecarV2.load(path, torch.device("cpu"), hidden_size=4)
    assert not registry.entries


def test_layer_and_metadata_rejections(tmp_path, config):
    path = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Ergo pre_o_proj steering is not implemented"):
        _load(path, config, _dual(), read_site="pre_o_proj")
    with pytest.raises(ValueError, match="schema_version"):
        _load(path, config, _dual(), schema_version="1", format="flare-runtime-steering-v2")
    with pytest.raises(ValueError, match="outside the Ergo decoder"):
        _load(path, config, {"layers.2.basis": torch.eye(1, 4)})
    for field in ("basis", "strength", "read_basis"):
        with pytest.raises(ValueError, match="dense layer 0"):
            _load(path, config, {"layers.0.shared_" + field: torch.ones(1)})
    for field in ("basis", "strength", "shared_basis", "shared_strength"):
        weights = _dual()
        del weights["layers.1." + field]
        with pytest.raises(ValueError, match="requires both"):
            _load(path, config, weights)
    with pytest.raises(ValueError, match="effective positive-strength"):
        _load(path, config, {"layers.0.basis": torch.eye(1, 4), "layers.0.strength": torch.tensor(0.)})
    with pytest.raises(ValueError, match="effective positive-strength"):
        _load(path, config, {"layers.1.shared_basis": torch.eye(2, 4), "layers.1.shared_strength": torch.tensor([0., 1.]),
                             "layers.1.shared_read_basis": torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]])})


@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_text_contract_and_maintenance(config, drafting, enabled):
    cfg = config if drafting else replace(config, draft=None)
    pool = ContinuationPool.allocate(cfg, TensorParallelShard(0, 1), slots=3, pages=4, device="meta")
    inputs = BatchInputs.allocate(64, 4, "meta", capacity=2, steering=enabled)
    buffers = dict(inputs.buffers(), state_pool=pool.backing, request_pending_token=torch.empty(2, device="meta"))
    signatures = {}
    for kind in TEXT_FORWARD_GRAPH_KINDS | {"init", "restore", "snapshot"}:
        if kind == "speculative" and not drafting:
            continue
        fields = bootstrap._forward_inputs(inputs, resume=kind == "resume")
        rows, width = (1, 64) if kind.endswith("prefill") else (2, 1)
        if kind == "scored_prefill":
            fields = (*fields, "prompt_target_tokens")
        if kind == "mixed":
            buffers["prefill_row"] = torch.empty(1, dtype=torch.int32, device="meta")
            fields = (*fields, "prefill_row")
        if drafting and kind in ("speculative", "mixed"):
            width = 3
        signatures[kind] = GraphSignature(
            kind, rows, width, fields, speculation_enabled=drafting and kind != "decode",
            prefill_capacity=64 if kind == "mixed" else 0,
        )
    doc = contract.prepare(signatures, buffers, pool, vocabulary=cfg.vocabulary, drafting=drafting, steering_enabled=enabled)
    assert doc.get("core_parameters", []) == ([
        {"name": "steering_scale", "default_value": 0., "range": {"min": 0., "max": 1.}}
    ] if enabled else [])
    for graph in doc["graphs"]:
        bindings = [item for item in graph["inputs"] if item["source"] == p.CORE_PARAMETER]
        if enabled and graph["graph"] in TEXT_FORWARD_GRAPH_KINDS:
            binding, = bindings
            assert binding["indexing"] == p.SUBMISSION_ROW
            assert binding["parameter"] == "steering_scale"
            assert binding["buffer"] == "steering_scales"
        else:
            assert bindings == []


def _pack(lengths, scales):
    rows = len(lengths)
    return Metadata.pack(
        torch.arange(rows), torch.tensor(lengths, dtype=torch.int32), torch.arange(rows),
        torch.zeros(rows, 1, dtype=torch.int32), torch.arange(rows * 2).reshape(rows, 2),
        torch.tensor([rows], dtype=torch.int32), token_capacity=rows * 2, steering_scales=torch.tensor(scales),
    )


class _CpuLayer(PreparedLayer):
    """Run PreparedLayer.forward with small PyTorch projections and gated residuals."""

    def __init__(self, config, index, steering):
        nn.Module.__init__(self)
        self.is_moe = config.is_moe_layer(index)
        self.steering = steering
        self.qkv = nn.Linear(4, 12, bias=False)
        self.output = nn.Linear(4, 4, bias=False)
        self.ffn = nn.Linear(4, 4, bias=False)
        self.shared = nn.Linear(4, 4, bias=False) if self.is_moe else None
        self.norm = nn.RMSNorm(4, eps=config.eps, elementwise_affine=False)

    def attention(self, hidden, metadata):
        query, key, value = self.qkv(hidden).chunk(3, dim=1)
        return self.output(query), (key, value)

    def feed_forward(self, hidden, metadata=None):
        branch = self.ffn(hidden)
        return branch if self.shared is None else (branch, self.shared(hidden))

    def post_attention(self, branch, residual):
        updated = 0.6 * self.norm(branch) + 0.8 * residual
        return updated, self.norm(updated)

    def post_ffn(self, branch, residual, *, shared=None):
        if shared is not None:
            branch = branch + self.norm(shared)
        return self.post_attention(branch, residual)


class _CpuDecoder(PreparedDecoder):
    def __init__(self, config, sidecar):
        self.weights = _weights(config, sidecar)
        self.mode = "verify"
        self.embeddings = nn.Embedding(config.vocabulary, 4)
        self.initial_norm = nn.RMSNorm(4, eps=config.eps, elementwise_affine=False)
        self.layers = [_CpuLayer(config, i, sidecar.layers[i]) for i in range(config.layers)]
        self.auxiliary_projections = {}
        self.scoring = None
        self.compact_logits = False
        self.head = nn.Linear(4, config.vocabulary, bias=False)

    def embedding(self, *, token_ids, num_rows):
        return self.embeddings(token_ids)


@pytest.mark.parametrize("layout", ["packed", "mixed"])
@torch.no_grad()
def test_decoder_steers_only_reduced_branches_before_residual_joins(tmp_path, config, layout):
    sidecar = _load(tmp_path / "dual", config, {
        **_dual(), "layers.0.basis": torch.eye(1, 4), "layers.0.strength": torch.tensor(1.),
    }, schema_version="2")
    scales = [0.5, 1., 0.]
    if layout == "mixed":
        metadata, _ = combine_mixed_metadata(
            _pack([2], [0.5]), _pack([0, 1, 1], scales), prompt_row=torch.tensor(0),
            tokens=6, width=1, live_rows=torch.tensor([3]),
        )
    else:
        metadata = _pack([2, 1, 1], scales)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        decoder = _CpuDecoder(config, sidecar)
    hidden, logits, _, records = decoder(metadata)

    def norm(x):
        return F.rms_norm(x, (4,), eps=config.eps)

    scale = torch.tensor([0.5, 0.5, 1., 0., 0., 0.])
    residual = decoder.embeddings.weight[metadata.token_ids]
    for index, (layer, retained) in enumerate(zip(decoder.layers, records, strict=True)):
        query, key, value = F.linear(norm(residual), layer.qkv.weight).chunk(3, dim=1)
        assert torch.equal(retained[0], key) and torch.equal(retained[1], value)
        attention = F.linear(query, layer.output.weight)
        if index == 0:
            attention[:, 0] -= scale * attention[:, 0]
        else:
            # The two oblique reads select 2*x[2] and -x[3] at strengths 0.5 and 2.
            attention[:, 0] -= scale * attention[:, 2]
            attention[:, 1] += 2 * scale * attention[:, 3]
        residual = 0.6 * norm(attention) + 0.8 * residual
        source = norm(residual)
        branch = F.linear(source, layer.ffn.weight)
        if index == 1:
            shared = F.linear(source, layer.shared.weight)
            shared[:, 2] -= scale * (3 * shared[:, 0])
            branch += norm(shared)
        residual = 0.6 * norm(branch) + 0.8 * residual
    expected = norm(residual)[metadata.sample_indices]
    assert torch.equal(hidden, expected)
    assert torch.equal(logits, F.linear(expected, decoder.head.weight))
    with pytest.raises(ValueError, match="steering-enabled Ergo decoder requires steering scales"):
        decoder(replace(metadata, steering_scale=None))
