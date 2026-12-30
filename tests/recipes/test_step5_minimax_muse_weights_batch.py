# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer small-tensor flush-batching tests for Step-5, MiniMax M3, and Muse Spark weight loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.minimax_m3 import weights as minimax_weights
from hyperflare_recipes.recipes.muse_spark import weights as muse_weights
from hyperflare_recipes.recipes.step5 import weights as step5_weights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _identity_shard():
    return SimpleNamespace(
        rank=0,
        world_size=1,
        partition=lambda width, alignment=1: (0, width),
        replicated_partition=lambda count: (0, count),
    )


def _save_indexed(root: Path, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_file for k in sorted(tensors)}})
    )
    return root


def _step5_sources(hidden: int = 32, dim: int = 16, proxy_dim: int = 8, experts: int = 4, *, seed: int = 7101):
    gen = torch.Generator().manual_seed(seed)

    def fp32(shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25

    tensors = {}
    for layer in (0, 1, 2):
        p = f"model.layers.{layer}"
        a = p + ".self_attn"
        tensors[a + ".q_norm.weight"] = fp32((dim,))
        tensors[a + ".k_norm.weight"] = fp32((dim,))
        tensors[p + ".input_layernorm.weight"] = fp32((hidden,))
        tensors[p + ".post_attention_layernorm.weight"] = fp32((hidden,))
        if layer in (0, 2):
            tensors[a + ".sparse_indexer_q_norm.weight"] = fp32((proxy_dim,))
            tensors[a + ".sparse_indexer_k_norm.weight"] = fp32((proxy_dim,))
            tensors[a + ".sparse_indexer_k_norm.bias"] = fp32((proxy_dim,))
        if layer in (1, 2):
            tensors[p + ".moe.router_bias"] = fp32((experts,))
    # MTP predictor on layer 2
    p2 = "model.layers.2"
    tensors[p2 + ".enorm.weight"] = fp32((hidden,))
    tensors[p2 + ".hnorm.weight"] = fp32((hidden,))
    tensors[p2 + ".transformer.shared_head.norm.weight"] = fp32((hidden,))
    return tensors


def _minimax_sources(hidden: int = 32, dim: int = 16, experts: int = 4, *, seed: int = 7201):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def fp32(shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25

    tensors = {}
    for layer in (0, 1):
        p = f"language_model.model.layers.{layer}"
        a = p + ".self_attn"
        tensors[a + ".q_norm.weight"] = bf16((dim,))
        tensors[a + ".k_norm.weight"] = bf16((dim,))
        tensors[p + ".input_layernorm.weight"] = bf16((hidden,))
        tensors[p + ".post_attention_layernorm.weight"] = bf16((hidden,))
        if layer == 1:
            tensors[a + ".index_q_norm.weight"] = bf16((dim,))
            tensors[a + ".index_k_norm.weight"] = bf16((dim,))
            tensors[p + ".block_sparse_moe.gate.weight"] = fp32((experts, hidden))
            tensors[p + ".block_sparse_moe.e_score_correction_bias"] = fp32((experts,))
    return tensors


def _muse_sources(hidden: int = 32, moe_hidden: int = 24, experts: int = 4, *, seed: int = 7301):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    p = f"{muse_weights.PREFIX}.layers.0"
    return {
        p + ".input_layernorm.weight": bf16((hidden,)),
        p + ".pre_feedforward_layernorm.weight": bf16((hidden,)),
        p + ".post_feedforward_layernorm.weight": bf16((hidden,)),
        p + ".post_attention_residual_gate.gate": bf16((hidden,)),
        p + ".post_feedforward_residual_gate.gate": bf16((hidden,)),
        p + ".mlp.gate.weight": bf16((experts, hidden)),
        p + ".mlp.gate.e_score_correction_bias": bf16((experts,)),
        p + ".mlp.pre_expert_norm.weight": bf16((moe_hidden,)),
        p + ".mlp.experts.post_expert_norm.weight": bf16((moe_hidden,)),
    }


def _make_step5_cfg(hidden: int = 32, dim: int = 16, proxy_dim: int = 8, experts: int = 4):
    return SimpleNamespace(
        layers=2,
        hidden=hidden,
        text={
            "hidden_size": hidden,
            "intermediate_size": hidden,
            "share_expert_dim": hidden,
            "moe_num_experts": experts,
            "moe_layer_list": [1, 2],
            "swiglu_limits": [7.0, 7.0, 7.0],
        },
        sparse={"proxy_dim": proxy_dim, "sparse_indexer_num_heads": 2, "num_provider_groups": 1},
        attention=lambda layer: SimpleNamespace(heads=2, kv_heads=1, dimension=dim, window=-1 if layer in (0, 2) else 512),
    )


def _make_minimax_cfg(hidden: int = 32, dim: int = 16, experts: int = 4):
    return SimpleNamespace(
        text={
            "hidden_size": hidden,
            "head_dim": dim,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_local_experts": experts,
            "intermediate_size": 32,
            "shared_intermediate_size": 32,
            "dense_intermediate_size": 32,
            "swiglu_alpha": 1.0,
            "swiglu_limit": 7.0,
        },
        sparse=lambda layer: layer == 1,
        routed=lambda layer: layer == 1,
        projection_format=lambda name: "nvfp4",
    )


def _make_muse_cfg(hidden: int = 32, moe_hidden: int = 24):
    return SimpleNamespace(
        text={"hidden_size": hidden, "moe_hidden_size": moe_hidden},
        attention=lambda layer: SimpleNamespace(heads=2, kv_heads=1, key_dim=16),
    )


def test_step5_load_layer_and_predictor_batch_norms_into_single_flush():
    """Step5WeightLoader.load_layer and load_predictor flush all per-layer norms/biases together."""
    sources = _step5_sources()
    flushes = 0
    queued: list[tuple[str, torch.dtype | None]] = []

    loader = step5_weights.Step5WeightLoader.__new__(step5_weights.Step5WeightLoader)
    loader.config = _make_step5_cfg()
    loader.shard = _identity_shard()
    loader.device = torch.device("cpu")
    loader._sources = sources

    def _flush():
        nonlocal flushes
        flushes += 1

    loader._session = SimpleNamespace(flush=_flush)
    loader._require_open = lambda: None

    def _queue(name, *, dtype=None, extent=None, temporary=False):
        queued.append((name, dtype))
        t = sources[name]
        return t.to(dtype) if dtype is not None else t.clone()

    loader._queue_tensor = _queue
    loader.load_tensor = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected single load_tensor"))
    loader.load_linear = lambda prefix, **kw: ("linear", prefix)
    loader.load_linear_group = lambda prefixes, **kw: ("group", prefixes)
    loader.mlp = lambda prefix, inter: ("mlp", prefix)
    loader.load_experts = lambda prefix, limit: ("experts", prefix)
    loader.head = lambda name: ("head", name)

    # Layer 0 (sparse dense): 7 norms -> 1 flush.
    l0 = loader.load_layer(0)
    assert flushes == 1 and len(queued) == 7
    assert l0.indexer["q_norm"].dtype == torch.bfloat16
    assert torch.equal(l0.indexer["q_norm"], sources["model.layers.0.self_attn.sparse_indexer_q_norm.weight"].bfloat16())
    assert torch.equal(l0.q_norm, sources["model.layers.0.self_attn.q_norm.weight"])
    assert l0.correction is None

    # Layer 1 (non-sparse MoE): 5 norms/biases -> 1 flush.
    queued.clear()
    l1 = loader.load_layer(1)
    assert flushes == 2 and len(queued) == 5
    assert l1.indexer is None
    assert torch.equal(l1.correction, sources["model.layers.1.moe.router_bias"])

    # Predictor 0 (layer 2: sparse MoE + 3 predictor norms): 1 predictor flush + 1 layer flush = 2 flushes.
    queued.clear()
    pred = loader.load_predictor(0)
    assert flushes == 4 and len(queued) == 11
    assert torch.equal(pred["enorm"], sources["model.layers.2.enorm.weight"])
    assert torch.equal(pred["hnorm"], sources["model.layers.2.hnorm.weight"])
    assert torch.equal(pred["norm"], sources["model.layers.2.transformer.shared_head.norm.weight"])
    assert torch.equal(pred["layer"].correction, sources["model.layers.2.moe.router_bias"])

    # Wrong dtype must fail fast before queueing/flushing.
    flushes = 0
    queued.clear()
    sources["model.layers.0.input_layernorm.weight"] = sources["model.layers.0.input_layernorm.weight"].bfloat16()
    with pytest.raises(ValueError, match="expected a 32-element FP32 normalization parameter"):
        loader.load_layer(0)
    assert flushes == 0 and queued == []


def test_minimax_m3_load_layer_batches_small_tensors_and_validates():
    """MiniMaxWeightLoader.load_layer validates and loads all per-layer norms/router/bias in one load_tensors call."""
    sources = _minimax_sources()
    batches: list[tuple[str, ...]] = []

    loader = minimax_weights.MiniMaxWeightLoader.__new__(minimax_weights.MiniMaxWeightLoader)
    loader.config = _make_minimax_cfg()
    loader.shard = _identity_shard()
    loader.device = torch.device("cpu")
    loader._sources = sources
    loader.expert_scale_compression = None
    loader.expert_scale_scratch = {}
    loader.load_tensor = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected single load_tensor"))

    def _load_tensors(names, *, extents=None, temporary=False):
        batches.append(tuple(names))
        return tuple(sources[n].clone() for n in names)

    loader.load_tensors = _load_tensors
    loader.load_linear_group = lambda prefixes, **kw: ("group", prefixes)
    loader.load_linear = lambda prefix, **kw: ("linear", prefix)
    loader.mlp = lambda prefix, inter: ("mlp", prefix)
    loader.load_fp4_experts = lambda names, **kw: ("experts", len(names))

    l0 = loader.load_layer(0)
    l1 = loader.load_layer(1)
    assert len(batches) == 2
    assert len(batches[0]) == 4
    assert len(batches[1]) == 8
    assert torch.equal(l0.q_norm, sources["language_model.model.layers.0.self_attn.q_norm.weight"])
    assert l0.index_q_norm is None and l0.router is None and l0.correction is None
    assert torch.equal(l1.index_k_norm, sources["language_model.model.layers.1.self_attn.index_k_norm.weight"])
    assert torch.equal(l1.router, sources["language_model.model.layers.1.block_sparse_moe.gate.weight"])
    assert torch.equal(l1.correction, sources["language_model.model.layers.1.block_sparse_moe.e_score_correction_bias"])

    # Bad router dtype must fail fast before issuing load_tensors.
    batches.clear()
    sources["language_model.model.layers.1.block_sparse_moe.gate.weight"] = (
        sources["language_model.model.layers.1.block_sparse_moe.gate.weight"].bfloat16()
    )
    with pytest.raises(ValueError, match="MiniMax M3 router weights must retain their FP32 checkpoint precision"):
        loader.load_layer(1)
    assert batches == []


def test_muse_spark_load_layer_batches_nine_small_tensors_into_one_flush():
    """MuseSparkWeightLoader.load_layer queues all 9 small tensors into a single _session.flush()."""
    sources = _muse_sources()
    flushes = 0
    queued: list[tuple[str, torch.dtype | None]] = []

    loader = muse_weights.MuseSparkWeightLoader.__new__(muse_weights.MuseSparkWeightLoader)
    loader.config = _make_muse_cfg()
    loader.shard = _identity_shard()
    loader.device = torch.device("cpu")

    def _flush():
        nonlocal flushes
        flushes += 1

    loader._session = SimpleNamespace(flush=_flush)
    loader._require_open = lambda: None

    def _queue(name, *, dtype=None, extent=None, temporary=False):
        queued.append((name, dtype))
        t = sources[name]
        return t.to(dtype) if dtype is not None else t.clone()

    loader._queue_tensor = _queue
    loader.load_tensor = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected single load_tensor"))
    loader.load_linear_group = lambda prefixes, **kw: ("group", prefixes)
    loader.load_linear = lambda prefix, **kw: ("linear", prefix)
    loader.load_experts = lambda layer: ("experts", layer)

    layer = loader.load_layer(0)
    assert flushes == 1
    assert len(queued) == 9
    assert layer.attention_gate.dtype == torch.float32
    assert layer.feedforward_gate.dtype == torch.float32
    p = f"{muse_weights.PREFIX}.layers.0"
    assert torch.equal(layer.input_norm, sources[p + ".input_layernorm.weight"])
    assert torch.equal(layer.attention_gate, sources[p + ".post_attention_residual_gate.gate"].float())
    assert torch.equal(layer.feedforward_gate, sources[p + ".post_feedforward_residual_gate.gate"].float())
    assert torch.equal(layer.router, sources[p + ".mlp.gate.weight"])
    assert torch.equal(layer.correction, sources[p + ".mlp.gate.e_score_correction_bias"])
    assert torch.equal(layer.pre_expert_norm, sources[p + ".mlp.pre_expert_norm.weight"])
    assert torch.equal(layer.post_expert_norm, sources[p + ".mlp.experts.post_expert_norm.weight"])


@cuda
def test_step5_minimax_muse_batched_flushes_on_disk_cuda(tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching on CUDA for all three loaders."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    # 1. Step-5 on-disk CUDA test
    s_tensors = _step5_sources(seed=7401)
    s_dir = _save_indexed(tmp_path / "step5", s_tensors)

    class _Step5Harness(step5_weights.Step5WeightLoader):
        def __init__(self, manifest):
            DirectWeightLoader.__init__(self, manifest, device)
            self.config = _make_step5_cfg()
            self.shard = _identity_shard()
            self.mtp = True
            self.expert_scale_compression = None

        _selected_names = DirectWeightLoader._selected_names

        def load_linear(self, prefix, **kw):
            return ("linear", prefix)

        def load_linear_group(self, prefixes, **kw):
            return ("group", prefixes)

        def mlp(self, prefix, inter):
            return ("mlp", prefix)

        def load_experts(self, prefix, limit):
            return ("experts", prefix)

        def head(self, name):
            return ("head", name)

    with _Step5Harness(inspect_indexed_checkpoint(s_dir)) as loader:
        flushes = 0
        orig = loader._session.flush

        def _count():
            nonlocal flushes
            if loader._session.records:
                flushes += 1
            return orig()

        loader._session.flush = _count
        l0 = loader.load_layer(0)
        l1 = loader.load_layer(1)
        pred = loader.load_predictor(0)
        # 1 non-empty batch flush per layer/predictor (4 total; same-dtype FP32 norms including
        # router_bias are queued before the 3 FP32->BF16 sparse-indexer direct transforms).
        assert flushes == 4
    torch.cuda.synchronize(device)
    assert torch.equal(l0.indexer["q_norm"].cpu(), s_tensors["model.layers.0.self_attn.sparse_indexer_q_norm.weight"].bfloat16())
    assert torch.equal(l1.correction.cpu(), s_tensors["model.layers.1.moe.router_bias"])
    assert torch.equal(pred["enorm"].cpu(), s_tensors["model.layers.2.enorm.weight"])

    # 2. MiniMax M3 on-disk CUDA test
    mm_tensors = _minimax_sources(seed=7501)
    mm_dir = _save_indexed(tmp_path / "minimax", mm_tensors)

    class _MiniMaxHarness(minimax_weights.MiniMaxWeightLoader):
        def __init__(self, manifest):
            DirectWeightLoader.__init__(self, manifest, device)
            self.config = _make_minimax_cfg()
            self.shard = _identity_shard()
            self.expert_scale_compression = None
            self.expert_scale_scratch = {}

        _selected_names = DirectWeightLoader._selected_names

        def load_linear(self, prefix, **kw):
            return ("linear", prefix)

        def load_linear_group(self, prefixes, **kw):
            return ("group", prefixes)

        def mlp(self, prefix, inter):
            return ("mlp", prefix)

        def load_fp4_experts(self, names, **kw):
            return ("experts", len(names))

    with _MiniMaxHarness(inspect_indexed_checkpoint(mm_dir)) as loader:
        flushes = 0
        orig = loader._session.flush

        def _count_mm():
            nonlocal flushes
            flushes += 1
            return orig()

        loader._session.flush = _count_mm
        ml0 = loader.load_layer(0)
        ml1 = loader.load_layer(1)
        assert flushes == 2  # 1 (layer 0) + 1 (layer 1)
    torch.cuda.synchronize(device)
    assert torch.equal(ml0.q_norm.cpu(), mm_tensors["language_model.model.layers.0.self_attn.q_norm.weight"])
    assert torch.equal(ml1.router.cpu(), mm_tensors["language_model.model.layers.1.block_sparse_moe.gate.weight"])
    assert torch.equal(ml1.correction.cpu(), mm_tensors["language_model.model.layers.1.block_sparse_moe.e_score_correction_bias"])

    # 3. Muse Spark on-disk CUDA test
    mu_tensors = _muse_sources(seed=7601)
    mu_dir = _save_indexed(tmp_path / "muse", mu_tensors)

    class _MuseHarness(muse_weights.MuseSparkWeightLoader):
        def __init__(self, manifest):
            DirectWeightLoader.__init__(self, manifest, device)
            self.config = _make_muse_cfg()
            self.shard = _identity_shard()

        _selected_names = DirectWeightLoader._selected_names

        def load_linear(self, prefix, **kw):
            return ("linear", prefix)

        def load_linear_group(self, prefixes, **kw):
            return ("group", prefixes)

        def load_experts(self, layer):
            return ("experts", layer)

    with _MuseHarness(inspect_indexed_checkpoint(mu_dir)) as loader:
        flushes = 0
        orig = loader._session.flush

        def _count_mu():
            nonlocal flushes
            flushes += 1
            return orig()

        loader._session.flush = _count_mu
        ul0 = loader.load_layer(0)
        assert flushes == 1
    torch.cuda.synchronize(device)
    p = f"{muse_weights.PREFIX}.layers.0"
    assert ul0.attention_gate.dtype == torch.float32
    assert torch.equal(ul0.attention_gate.cpu(), mu_tensors[p + ".post_attention_residual_gate.gate"].float())
    assert torch.equal(ul0.post_expert_norm.cpu(), mu_tensors[p + ".mlp.experts.post_expert_norm.weight"])
