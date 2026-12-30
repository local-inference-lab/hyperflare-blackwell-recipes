# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-safetensors parity and flush-count tests for batched Kimi DSpark DraftWeights.load."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch

from hyperflare_recipes.components import markov_sampling, vocabulary, weights as common
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.kimi3 import dspark_weights as kimi3_dspark_weights
from hyperflare_recipes.recipes.kimi31 import dspark_weights as kimi31_dspark_weights
from ignition.preparation import persistent


def _write_indexed_checkpoint(directory: Path, tensors: dict[str, torch.Tensor]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    weight_map = {name: shard_name for name in sorted(tensors)}
    index = {"metadata": {"total_size": sum(t.nbytes for t in tensors.values())}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return directory


def _tensor_storages(value) -> set[int]:
    if isinstance(value, torch.Tensor):
        return {value.untyped_storage().data_ptr()}
    if is_dataclass(value):
        return set().union(*(_tensor_storages(getattr(value, f.name)) for f in fields(value)))
    if isinstance(value, dict):
        return set().union(*(_tensor_storages(item) for item in value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*(_tensor_storages(item) for item in value))
    return set()


def _make_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.bfloat16)


class _CountingCopySession:
    def __init__(self, counts: list[int]):
        self._counts = counts

    def __call__(self, destination: torch.Tensor, source: torch.Tensor) -> bool:
        destination.copy_(source)
        return True

    def flush(self) -> None:
        self._counts[-1] += 1


class _CountingDirectWeightLoader(common.DirectWeightLoader):
    """Real DirectWeightLoader backed by safetensors on disk while recording flush counts."""

    flush_counts: list[int] = []
    batch_records: list[tuple[bool, tuple[str, ...]]] = []

    def load_tensors(self, names, *, extents=None, temporary=False):
        self.batch_records.append((bool(temporary), tuple(names)))
        return super().load_tensors(names, extents=extents, temporary=temporary)

    def __enter__(self):
        sources: dict[str, torch.Tensor] = {}
        for shard_path in self.manifest.shard_paths:
            sources.update(load_file(str(shard_path), device="cpu"))
        self._sources = sources
        self.flush_counts.append(0)
        self._session = _CountingCopySession(self.flush_counts)
        self.peers = None
        return self

    def __exit__(self, *exc):
        self._sources = None
        self._session = None
        return False


@pytest.fixture
def tracked_persistent(monkeypatch):
    allocated: list[torch.Tensor] = []
    orig_empty = persistent.persistent_empty

    def allocate(*args, **kwargs):
        value = orig_empty(*args, **kwargs)
        allocated.append(value)
        return value

    for module in (persistent, common, kimi31_dspark_weights):
        monkeypatch.setattr(module, "persistent_empty", allocate)
    return allocated


def _kimi3_fixture_tensors(
    *,
    hidden: int = 128,
    vocabulary_size: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 16,
    intermediate: int = 64,
    layers: int = 4,
    markov_rank: int = 8,
    auxiliary_layers: tuple[int, ...] = (0, 1),
    include_embed_and_head: bool = True,
) -> tuple[SimpleNamespace, dict[str, torch.Tensor]]:
    text = {"intermediate_size": intermediate}
    draft = SimpleNamespace(
        text=text,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        markov_rank=markov_rank,
        auxiliary_layers=auxiliary_layers,
        validate_shard=lambda shard: None,
    )
    config = SimpleNamespace(draft=draft, hidden=hidden, vocabulary=vocabulary_size, dsa=None)
    tensors: dict[str, torch.Tensor] = {
        "fc.weight": _make_bf16((hidden, len(auxiliary_layers) * hidden), 1),
        "hidden_norm.weight": _make_bf16((hidden,), 2),
        "norm.weight": _make_bf16((hidden,), 3),
        "markov_head.markov_w1.weight": _make_bf16((vocabulary_size, markov_rank), 4),
        "markov_head.markov_w2.weight": _make_bf16((vocabulary_size, markov_rank), 5),
    }
    if include_embed_and_head:
        tensors["embed_tokens.weight"] = _make_bf16((vocabulary_size, hidden), 6)
        tensors["lm_head.weight"] = _make_bf16((vocabulary_size, hidden), 7)
    seed = 100
    for idx in range(layers):
        p = f"layers.{idx}"
        tensors[f"{p}.self_attn.q_proj.weight"] = _make_bf16((heads * head_dim, hidden), seed + 1)
        tensors[f"{p}.self_attn.k_proj.weight"] = _make_bf16((kv_heads * head_dim, hidden), seed + 2)
        tensors[f"{p}.self_attn.v_proj.weight"] = _make_bf16((kv_heads * head_dim, hidden), seed + 3)
        tensors[f"{p}.self_attn.o_proj.weight"] = _make_bf16((hidden, heads * head_dim), seed + 4)
        tensors[f"{p}.self_attn.q_norm.weight"] = _make_bf16((head_dim,), seed + 5)
        tensors[f"{p}.self_attn.k_norm.weight"] = _make_bf16((head_dim,), seed + 6)
        tensors[f"{p}.input_layernorm.weight"] = _make_bf16((hidden,), seed + 7)
        tensors[f"{p}.post_attention_layernorm.weight"] = _make_bf16((hidden,), seed + 8)
        tensors[f"{p}.mlp.gate_proj.weight"] = _make_bf16((intermediate, hidden), seed + 9)
        tensors[f"{p}.mlp.up_proj.weight"] = _make_bf16((intermediate, hidden), seed + 10)
        tensors[f"{p}.mlp.down_proj.weight"] = _make_bf16((hidden, intermediate), seed + 11)
        seed += 20
    return config, tensors


@pytest.mark.parametrize("rank", [0, 1])
def test_kimi3_dspark_batched_bf16_load_exact_parity_and_flush_count(tmp_path, monkeypatch, tracked_persistent, rank):
    config, tensors = _kimi3_fixture_tensors(layers=4)
    snapshot = _write_indexed_checkpoint(tmp_path / f"k3-bf16-r{rank}", tensors)
    shard = TensorParallelShard(rank, 2)
    h0, h1 = shard.partition(config.hidden, alignment=64)
    v0, v1 = shard.partition(config.vocabulary, alignment=64)
    q0, q1 = shard.partition(config.draft.heads * config.draft.head_dim, alignment=config.draft.head_dim)
    kv0, kv1 = shard.partition(config.draft.kv_heads * config.draft.head_dim, alignment=config.draft.head_dim)
    m0, m1 = shard.partition(config.draft.text["intermediate_size"], alignment=32)

    _CountingDirectWeightLoader.flush_counts = []
    _CountingDirectWeightLoader.batch_records = []
    monkeypatch.setattr(kimi3_dspark_weights, "DirectWeightLoader", _CountingDirectWeightLoader)

    target_head = torch.zeros((v1 - v0, config.hidden), dtype=torch.bfloat16)
    loaded = kimi3_dspark_weights.DraftWeights.load(
        snapshot, config, "cpu", shard, target_head=target_head, online_mxfp8=False
    )

    # 1 persistent + 1 top-level temp (lm_head) + 4 per-layer temp = 6 flushes (down from 38).
    assert _CountingDirectWeightLoader.flush_counts == [6]
    assert _tensor_storages(tracked_persistent) == _tensor_storages(loaded)

    assert torch.equal(loaded.projection, tensors["fc.weight"][h0:h1])
    assert torch.equal(loaded.hidden_norm, tensors["hidden_norm.weight"])
    assert torch.equal(loaded.norm, tensors["norm.weight"])
    assert torch.equal(loaded.embedding, tensors["embed_tokens.weight"][:, h0:h1])
    assert loaded.head is not None and torch.equal(loaded.head, tensors["lm_head.weight"][v0:v1])
    assert torch.equal(loaded.markov_embedding, tensors["markov_head.markov_w1.weight"])
    assert torch.equal(loaded.markov_head, tensors["markov_head.markov_w2.weight"][v0:v1])

    expected_context = []
    for idx, layer in enumerate(loaded.layers):
        p = f"layers.{idx}"
        q = tensors[f"{p}.self_attn.q_proj.weight"][q0:q1]
        k = tensors[f"{p}.self_attn.k_proj.weight"][kv0:kv1]
        v = tensors[f"{p}.self_attn.v_proj.weight"][kv0:kv1]
        expected_context.extend((k, v))
        assert torch.equal(layer.qkv, torch.cat((q, k, v)))
        assert torch.equal(layer.output, tensors[f"{p}.self_attn.o_proj.weight"][:, q0:q1])
        assert torch.equal(layer.query_norm, tensors[f"{p}.self_attn.q_norm.weight"])
        assert torch.equal(layer.key_norm, tensors[f"{p}.self_attn.k_norm.weight"])
        assert torch.equal(layer.input_norm, tensors[f"{p}.input_layernorm.weight"])
        assert torch.equal(layer.post_attention_norm, tensors[f"{p}.post_attention_layernorm.weight"])
        assert torch.equal(
            layer.mlp.gate_up,
            torch.cat((tensors[f"{p}.mlp.gate_proj.weight"][m0:m1], tensors[f"{p}.mlp.up_proj.weight"][m0:m1])),
        )
        assert torch.equal(layer.mlp.down, tensors[f"{p}.mlp.down_proj.weight"][:, m0:m1])
    assert torch.equal(loaded.context_kv, torch.cat(expected_context))


def test_kimi3_dspark_batched_online_mxfp8_shared_target_and_fp8_markov(tmp_path, monkeypatch, tracked_persistent):
    config, tensors = _kimi3_fixture_tensors(layers=4, include_embed_and_head=False)
    config.dsa = SimpleNamespace(heads=4, head_dim=16)
    snapshot = _write_indexed_checkpoint(tmp_path / "k3-mxfp8", tensors)
    shard = TensorParallelShard(1, 2)
    h0, h1 = shard.partition(config.hidden, alignment=64)
    v0, v1 = shard.partition(config.vocabulary, alignment=64)

    _CountingDirectWeightLoader.flush_counts = []
    _CountingDirectWeightLoader.batch_records = []
    monkeypatch.setattr(kimi3_dspark_weights, "DirectWeightLoader", _CountingDirectWeightLoader)

    quantized_inputs: list[tuple[int, int]] = []

    def fake_mxfp8(weight: torch.Tensor) -> torch.Tensor:
        # Every input to online MXFP8 conversion must come from temporary storage, not persistent.
        assert weight.untyped_storage().data_ptr() not in _tensor_storages(tracked_persistent)
        quantized_inputs.append(tuple(weight.shape))
        return persistent.persistent_empty(weight.shape, weight.dtype, weight.device).copy_(weight)

    fp8_markov_seen: list[torch.Tensor] = []

    def fake_fp8_markov(weight: torch.Tensor) -> torch.Tensor:
        assert weight.untyped_storage().data_ptr() not in _tensor_storages(tracked_persistent)
        fp8_markov_seen.append(weight.clone())
        return persistent.persistent_empty(weight.shape, weight.dtype, weight.device).copy_(weight)

    monkeypatch.setattr(common, "quantize_bf16_linear_as_mxfp8", fake_mxfp8)
    monkeypatch.setattr(markov_sampling, "fp8_markov_head", fake_fp8_markov)

    target_embedding = _make_bf16((config.vocabulary, h1 - h0), 901)
    target_head = _make_bf16((v1 - v0, config.hidden), 902)
    loaded = kimi3_dspark_weights.DraftWeights.load(
        snapshot,
        config,
        "cpu",
        shard,
        target_head=target_head,
        target_embedding=target_embedding,
        online_mxfp8=True,
        markov_head_quantization="fp8",
    )

    # 1 persistent + 1 top-level temp (fc + markov_w2) + 4 per-layer temp = 6 flushes (down from 36).
    assert _CountingDirectWeightLoader.flush_counts == [6]
    assert loaded.embedding is target_embedding
    assert loaded.head is None
    assert len(fp8_markov_seen) == 1
    assert torch.equal(fp8_markov_seen[0], tensors["markov_head.markov_w2.weight"])
    # fc + 4 * (qkv, o_proj, gate_up, down) + context_kv = 18 quantized linear matrices.
    assert len(quantized_inputs) == 18
    assert _tensor_storages(tracked_persistent) == _tensor_storages(loaded) - _tensor_storages(target_embedding)


def test_kimi3_dspark_batched_zero_top_temp_flushes_and_validation_errors(tmp_path, monkeypatch):
    config, tensors = _kimi3_fixture_tensors(layers=3, include_embed_and_head=False)
    snapshot = _write_indexed_checkpoint(tmp_path / "k3-notoptemp", tensors)
    shard = TensorParallelShard(0, 2)
    h0, h1 = shard.partition(config.hidden, alignment=64)
    v0, v1 = shard.partition(config.vocabulary, alignment=64)

    _CountingDirectWeightLoader.flush_counts = []
    _CountingDirectWeightLoader.batch_records = []
    monkeypatch.setattr(kimi3_dspark_weights, "DirectWeightLoader", _CountingDirectWeightLoader)
    monkeypatch.setattr(vocabulary, "mxfp8_draft_head", lambda w: w.clone())

    target_embedding = _make_bf16((config.vocabulary, h1 - h0), 911)
    target_head = _make_bf16((v1 - v0, config.hidden), 912)
    loaded = kimi3_dspark_weights.DraftWeights.load(
        snapshot,
        config,
        "cpu",
        shard,
        target_head=target_head,
        target_embedding=target_embedding,
        online_mxfp8=False,
        draft_head_quantization="mxfp8",
    )
    # 1 persistent + 0 top-level temp + 3 per-layer temp = 4 flushes.
    assert _CountingDirectWeightLoader.flush_counts == [4]
    assert loaded.head is not None and torch.equal(loaded.head, target_head)

    # Validation checks preserved: non-BF16 matrix rejected cleanly.
    bad_tensors = dict(tensors)
    bad_tensors["fc.weight"] = bad_tensors["fc.weight"].to(torch.float32)
    bad_snapshot = _write_indexed_checkpoint(tmp_path / "k3-bad-dtype", bad_tensors)
    with pytest.raises(ValueError, match="Kimi K3 DSpark requires BF16 matrices: fc"):
        kimi3_dspark_weights.DraftWeights.load(
            bad_snapshot,
            config,
            "cpu",
            shard,
            target_head=target_head,
            target_embedding=target_embedding,
        )


def _kimi31_fixture_tensors(
    *,
    hidden: int = 128,
    vocabulary_size: int = 128,
    heads: int = 2,
    layers: int = 4,
    q_lora_rank: int = 16,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    intermediate: int = 64,
    markov_rank: int = 8,
    auxiliary_layers: tuple[int, ...] = (0, 1),
) -> tuple[SimpleNamespace, dict[str, torch.Tensor]]:
    text = {
        "hidden_size": hidden,
        "vocab_size": vocabulary_size,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "qk_head_dim": 192,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "intermediate_size": intermediate,
    }
    draft = SimpleNamespace(
        text=text,
        heads=heads,
        layers=layers,
        markov_rank=markov_rank,
        auxiliary_layers=auxiliary_layers,
        validate_shard=lambda shard: None,
    )
    config = SimpleNamespace(draft=draft, hidden=hidden, vocabulary=vocabulary_size)
    tensors: dict[str, torch.Tensor] = {
        "context_proj.weight": _make_bf16((hidden, len(auxiliary_layers) * hidden), 201),
        "context_norm.weight": _make_bf16((hidden,), 202),
        "final_norm.weight": _make_bf16((hidden,), 203),
        "markov_head.markov_w1.weight": _make_bf16((vocabulary_size, markov_rank), 204),
        "markov_head.markov_w2.weight": _make_bf16((vocabulary_size, markov_rank), 205),
    }
    seed = 300
    for idx in range(layers):
        p = f"layers.{idx}"
        tensors[f"{p}.self_attn.q_a_proj.weight"] = _make_bf16((q_lora_rank, hidden), seed + 1)
        tensors[f"{p}.self_attn.q_b_proj.weight"] = _make_bf16((heads * 192, q_lora_rank), seed + 2)
        tensors[f"{p}.self_attn.q_a_layernorm.weight"] = _make_bf16((q_lora_rank,), seed + 3)
        tensors[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = _make_bf16(
            (kv_lora_rank + qk_rope_head_dim, hidden), seed + 4
        )
        tensors[f"{p}.self_attn.kv_b_proj.weight"] = _make_bf16((heads * 256, kv_lora_rank), seed + 5)
        tensors[f"{p}.self_attn.kv_a_layernorm.weight"] = _make_bf16((kv_lora_rank,), seed + 6)
        tensors[f"{p}.self_attn.o_proj.weight"] = _make_bf16((hidden, heads * 128), seed + 7)
        tensors[f"{p}.input_layernorm.weight"] = _make_bf16((hidden,), seed + 8)
        tensors[f"{p}.post_attention_layernorm.weight"] = _make_bf16((hidden,), seed + 9)
        tensors[f"{p}.mlp.gate_proj.weight"] = _make_bf16((intermediate, hidden), seed + 10)
        tensors[f"{p}.mlp.up_proj.weight"] = _make_bf16((intermediate, hidden), seed + 11)
        tensors[f"{p}.mlp.down_proj.weight"] = _make_bf16((hidden, intermediate), seed + 12)
        seed += 20
    return config, tensors


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("online_mxfp8", [False, True])
def test_kimi31_dspark_batched_load_exact_parity_and_flush_count(
    tmp_path, monkeypatch, tracked_persistent, rank, online_mxfp8
):
    config, tensors = _kimi31_fixture_tensors(layers=4)
    snapshot = _write_indexed_checkpoint(tmp_path / f"k31-r{rank}-mxfp8-{online_mxfp8}", tensors)
    shard = TensorParallelShard(rank, 2)
    h0, h1 = shard.partition(config.draft.heads)
    q0, q1 = shard.partition(config.draft.text["q_lora_rank"])
    kv_width = config.draft.text["kv_lora_rank"] + config.draft.text["qk_rope_head_dim"]
    kv0, kv1 = shard.partition(kv_width)
    hid0, hid1 = shard.partition(config.hidden, alignment=64)
    m0, m1 = shard.partition(config.draft.text["intermediate_size"], alignment=32)
    v0, v1 = shard.partition(config.vocabulary, alignment=64)

    _CountingDirectWeightLoader.flush_counts = []
    _CountingDirectWeightLoader.batch_records = []
    monkeypatch.setattr(kimi31_dspark_weights, "DirectWeightLoader", _CountingDirectWeightLoader)

    def fake_mxfp8(weight: torch.Tensor) -> torch.Tensor:
        assert weight.untyped_storage().data_ptr() not in _tensor_storages(tracked_persistent)
        return persistent.persistent_empty(weight.shape, weight.dtype, weight.device).copy_(weight)

    monkeypatch.setattr(common, "quantize_bf16_linear_as_mxfp8", fake_mxfp8)

    target_embedding = _make_bf16((config.vocabulary, hid1 - hid0), 951)
    target_head = _make_bf16((v1 - v0, config.hidden), 952)
    loaded = kimi31_dspark_weights.DraftWeights.load(
        snapshot,
        config,
        "cpu",
        shard,
        target_embedding=target_embedding,
        target_head=target_head,
        online_mxfp8=online_mxfp8,
    )

    # 1 persistent + 1 top-level temp (kv_a_proj_with_mqa [+ context_proj]) + 4 per-layer temp = 6 flushes (down from 37).
    assert _CountingDirectWeightLoader.flush_counts == [6]
    assert loaded.embedding is target_embedding
    assert loaded.head is None
    assert _tensor_storages(tracked_persistent) == _tensor_storages(loaded) - _tensor_storages(target_embedding)

    assert torch.equal(loaded.projection, tensors["context_proj.weight"][hid0:hid1])
    assert torch.equal(loaded.hidden_norm, tensors["context_norm.weight"])
    assert torch.equal(loaded.norm, tensors["final_norm.weight"])
    assert torch.equal(loaded.markov_embedding, tensors["markov_head.markov_w1.weight"])
    assert torch.equal(loaded.markov_head, tensors["markov_head.markov_w2.weight"][v0:v1])
    expected_context = torch.cat(
        [tensors[f"layers.{idx}.self_attn.kv_a_proj_with_mqa.weight"] for idx in range(config.draft.layers)]
    )
    assert torch.equal(loaded.context_kv, expected_context)

    for idx, layer in enumerate(loaded.layers):
        p = f"layers.{idx}"
        q_a = tensors[f"{p}.self_attn.q_a_proj.weight"][q0:q1]
        kv_a = expected_context[idx * kv_width + kv0 : idx * kv_width + kv1]
        pad = -(q_a.shape[0] + kv_a.shape[0]) % 8
        expected_latent = torch.cat((q_a, kv_a, torch.zeros((pad, config.hidden), dtype=torch.bfloat16)))
        assert torch.equal(layer.attention["latent_gate"], expected_latent)
        assert torch.equal(layer.attention["q_b"], tensors[f"{p}.self_attn.q_b_proj.weight"][h0 * 192 : h1 * 192])
        kv_b = tensors[f"{p}.self_attn.kv_b_proj.weight"][h0 * 256 : h1 * 256].view(h1 - h0, 256, 512)
        assert torch.equal(layer.attention["key"], kv_b[:, :128])
        assert torch.equal(layer.attention["value"], kv_b[:, 128:].transpose(1, 2))
        assert layer.attention["key"].is_contiguous() and layer.attention["value"].is_contiguous()
        assert torch.equal(layer.attention["query_norm"], tensors[f"{p}.self_attn.q_a_layernorm.weight"])
        assert torch.equal(layer.attention["kv_norm"], tensors[f"{p}.self_attn.kv_a_layernorm.weight"])
        assert torch.equal(layer.attention["output"], tensors[f"{p}.self_attn.o_proj.weight"][:, h0 * 128 : h1 * 128])
        assert torch.equal(layer.input_norm, tensors[f"{p}.input_layernorm.weight"])
        assert torch.equal(layer.post_attention_norm, tensors[f"{p}.post_attention_layernorm.weight"])
        assert torch.equal(
            layer.mlp.gate_up,
            torch.cat((tensors[f"{p}.mlp.gate_proj.weight"][m0:m1], tensors[f"{p}.mlp.up_proj.weight"][m0:m1])),
        )
        assert torch.equal(layer.mlp.down, tensors[f"{p}.mlp.down_proj.weight"][:, m0:m1])
