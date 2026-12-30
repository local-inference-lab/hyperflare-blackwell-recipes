# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and field-parity tests for Ling-3.3-flash Ling33WeightLoader."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.ling33.config import Ling33Config
from hyperflare_recipes.recipes.ling33 import weights as ling33_weights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _build_ling33_checkpoint(
    root: Path,
    *,
    num_layers: int = 3,
    layer_group_size: list[int] | None = None,
    first_k_dense_replace: int = 1,
    num_experts: int = 16,
    hidden: int = 256,
    vocab: int = 260,
    heads: int = 4,
    head_dim: int = 128,
    inter_dense: int = 512,
    inter_moe: int = 256,
    inter_shared: int = 640,
    seed: int = 9701,
) -> tuple[Ling33Config, dict[str, torch.Tensor]]:
    if layer_group_size is None:
        layer_group_size = [1, 1, 0][:num_layers]
    raw_cfg = {
        "text_config": {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden,
            "intermediate_size": inter_dense,
            "first_k_dense_replace": first_k_dense_replace,
            "moe_intermediate_size": inter_moe,
            "num_experts_per_tok": 2,
            "num_attention_heads": heads,
            "q_lora_rank": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": num_experts,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 2,
            "topk_group": 1,
            "moe_shared_expert_intermediate_size": inter_shared,
            "num_shared_experts": 1,
            "layer_group_size": layer_group_size,
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "expert_swiglu_limit_list": [0] * num_layers,
            "share_expert_swiglu_limit_list": [0] * num_layers,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
        }
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw_cfg))

    gen = torch.Generator().manual_seed(seed)

    def _bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def _fp32(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25

    def _put_fp8(tensors: dict[str, torch.Tensor], name: str, rows: int, cols: int) -> None:
        w = (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.25).to(
            torch.float8_e4m3fn
        )
        s = (
            torch.rand(((rows + 127) // 128, (cols + 127) // 128), generator=gen, dtype=torch.float32)
            + 0.1
        )
        tensors[f"{name}.weight"] = w
        tensors[f"{name}.weight_scale_inv"] = s

    tensors: dict[str, torch.Tensor] = {
        "model.word_embeddings.weight": _bf16((vocab, hidden)),
        "model.norm.weight": _bf16((hidden,)),
        "lm_head.weight": _bf16((vocab, hidden)),
    }

    for idx, grp in enumerate(layer_group_size):
        p = f"model.layers.{idx}"
        tensors[f"{p}.input_layernorm.weight"] = _bf16((hidden,))
        tensors[f"{p}.post_attention_layernorm.weight"] = _bf16((hidden,))
        ap = f"{p}.attention"
        if grp != 0:
            for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                _put_fp8(tensors, f"{ap}.{proj}", heads * head_dim, hidden)
            _put_fp8(tensors, f"{ap}.o_proj", hidden, heads * head_dim)
            tensors[f"{ap}.b_proj.weight"] = _bf16((heads, hidden))
            for conv in ("q_conv1d", "k_conv1d", "v_conv1d"):
                tensors[f"{ap}.{conv}.weight"] = _bf16((heads * head_dim, 1, 4))
            tensors[f"{ap}.A_log"] = _fp32((heads,))
            tensors[f"{ap}.dt_bias"] = _fp32((heads * head_dim,))
            tensors[f"{ap}.o_norm.weight"] = _bf16((head_dim,))
        else:
            _put_fp8(tensors, f"{ap}.q_a_proj", 128, hidden)
            tensors[f"{ap}.q_a_layernorm.weight"] = _bf16((128,))
            _put_fp8(tensors, f"{ap}.q_b_proj", heads * 192, 128)
            _put_fp8(tensors, f"{ap}.kv_a_proj_with_mqa", 576, hidden)
            tensors[f"{ap}.kv_a_layernorm.weight"] = _bf16((512,))
            tensors[f"{ap}.w_kc"] = _bf16((heads, 128, 512))
            tensors[f"{ap}.w_vc"] = _bf16((heads, 512, 128))
            tensors[f"{ap}.g_proj.weight"] = _bf16((heads, hidden))
            _put_fp8(tensors, f"{ap}.dense", hidden, heads * 128)
            ip = f"{ap}.indexer"
            tensors[f"{ip}.wq_b.weight"] = _bf16((32 * 128, 128))
            tensors[f"{ip}.wk.weight"] = _bf16((128, hidden))
            tensors[f"{ip}.wk_gate.weight"] = _bf16((128, hidden))
            tensors[f"{ip}.wk_gate_ape"] = _bf16((4, 128))
            tensors[f"{ip}.k_norm.weight"] = _bf16((128,))
            tensors[f"{ip}.k_norm.bias"] = _bf16((128,))
            tensors[f"{ip}.weights_proj.weight"] = _bf16((32, hidden))

        mp = f"{p}.mlp"
        if idx < first_k_dense_replace:
            _put_fp8(tensors, f"{mp}.gate_proj", inter_dense, hidden)
            _put_fp8(tensors, f"{mp}.up_proj", inter_dense, hidden)
            _put_fp8(tensors, f"{mp}.down_proj", hidden, inter_dense)
        else:
            tensors[f"{mp}.gate.weight"] = _fp32((num_experts, hidden))
            tensors[f"{mp}.gate.expert_bias"] = _fp32((num_experts,))
            _put_fp8(tensors, f"{mp}.shared_experts.gate_proj", inter_shared, hidden)
            _put_fp8(tensors, f"{mp}.shared_experts.up_proj", inter_shared, hidden)
            _put_fp8(tensors, f"{mp}.shared_experts.down_proj", hidden, inter_shared)
            for e in range(num_experts):
                _put_fp8(tensors, f"{mp}.experts.{e}.gate_proj", inter_moe, hidden)
                _put_fp8(tensors, f"{mp}.experts.{e}.up_proj", inter_moe, hidden)
                _put_fp8(tensors, f"{mp}.experts.{e}.down_proj", hidden, inter_moe)

    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_file for k in sorted(tensors)}})
    )
    return Ling33Config.load(root), tensors


def _assert_weights_equal(
    actual: ling33_weights.Ling33Weights,
    expected: ling33_weights.Ling33Weights,
) -> None:
    def _eq(a: torch.Tensor | None, b: torch.Tensor | None) -> None:
        if a is None or b is None:
            assert a is None and b is None
            return
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.cpu(), b.cpu())

    def _eq_fp8(a, b) -> None:
        if isinstance(a, torch.Tensor):
            _eq(a, b)
        else:
            _eq(a.values, b.values)
            _eq(a.scales, b.scales)

    _eq(actual.embedding, expected.embedding)
    _eq(actual.norm, expected.norm)
    _eq(actual.head, expected.head)
    assert len(actual.layers) == len(expected.layers)
    for la, lb in zip(actual.layers, expected.layers, strict=True):
        assert la.kind == lb.kind
        _eq(la.input_layernorm, lb.input_layernorm)
        _eq(la.post_attention_layernorm, lb.post_attention_layernorm)
        if la.kind == "kda":
            _eq_fp8(la.attention.qkv_proj, lb.attention.qkv_proj)
            _eq_fp8(la.attention.f_proj, lb.attention.f_proj)
            _eq_fp8(la.attention.g_proj, lb.attention.g_proj)
            _eq(la.attention.b_proj, lb.attention.b_proj)
            _eq(la.attention.convolution, lb.attention.convolution)
            _eq(la.attention.A_log, lb.attention.A_log)
            _eq(la.attention.dt_bias, lb.attention.dt_bias)
            _eq(la.attention.o_norm, lb.attention.o_norm)
            _eq_fp8(la.attention.o_proj, lb.attention.o_proj)
        else:
            _eq_fp8(la.attention.q_a_proj, lb.attention.q_a_proj)
            _eq(la.attention.q_a_layernorm, lb.attention.q_a_layernorm)
            _eq_fp8(la.attention.q_b_proj, lb.attention.q_b_proj)
            _eq_fp8(la.attention.kv_a_proj, lb.attention.kv_a_proj)
            _eq(la.attention.kv_a_layernorm, lb.attention.kv_a_layernorm)
            _eq(la.attention.w_kc, lb.attention.w_kc)
            _eq(la.attention.w_vc, lb.attention.w_vc)
            _eq(la.attention.g_proj, lb.attention.g_proj)
            _eq_fp8(la.attention.dense, lb.attention.dense)
            for field in (
                "wq_b",
                "wk",
                "wk_gate",
                "wk_gate_ape",
                "k_norm_weight",
                "k_norm_bias",
                "weights_proj",
            ):
                _eq(getattr(la.attention.indexer, field), getattr(lb.attention.indexer, field))
        if hasattr(la.mlp, "experts"):
            _eq(la.mlp.router_weight, lb.mlp.router_weight)
            _eq(la.mlp.expert_bias, lb.mlp.expert_bias)
            _eq_fp8(la.mlp.shared_expert.gate_up_proj, lb.mlp.shared_expert.gate_up_proj)
            _eq_fp8(la.mlp.shared_expert.down_proj, lb.mlp.shared_expert.down_proj)
            assert la.mlp.shared_expert.valid_intermediate == lb.mlp.shared_expert.valid_intermediate
            _eq(la.mlp.experts.w1_weight, lb.mlp.experts.w1_weight)
            _eq(la.mlp.experts.w1_weight_sf, lb.mlp.experts.w1_weight_sf)
            _eq(la.mlp.experts.w2_weight, lb.mlp.experts.w2_weight)
            _eq(la.mlp.experts.w2_weight_sf, lb.mlp.experts.w2_weight_sf)
        else:
            _eq_fp8(la.mlp.gate_up_proj, lb.mlp.gate_up_proj)
            _eq_fp8(la.mlp.down_proj, lb.mlp.down_proj)
            assert la.mlp.valid_intermediate == lb.mlp.valid_intermediate


def test_ling33_weight_loader_batches_transfers_with_fake_direct_loader(monkeypatch, tmp_path):
    """Verify Ling33WeightLoader uses batched load_tensors + direct expert copy with zero single-tensor load_tensor calls."""
    cfg, tensors = _build_ling33_checkpoint(tmp_path, num_layers=3, num_experts=16)
    shard = TensorParallelShard(1, 4)

    # CPU reference load via safetensors.safe_open.
    cpu_ref = ling33_weights.Ling33WeightLoader(tmp_path, cfg, shard, "cpu").load()

    batch_calls: list[int] = []
    direct_flushes = 0
    direct_copies = 0
    pending: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeSession:
        def flush(self):
            nonlocal direct_flushes
            direct_flushes += 1
            for dest, src in pending:
                dest.copy_(src)
            pending.clear()

    class _FakeDirectLoader:
        def __init__(self, manifest, device):
            self.device = torch.device("cpu")
            self._sources = dict(tensors)
            self._session = _FakeSession()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _require_open(self):
            return None

        def _copy(self, dest, src, *, numeric=True):
            nonlocal direct_copies
            direct_copies += 1
            pending.append((dest, src))

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            t = self._sources[name]
            if extent is not None:
                t = t[extent]
            out = torch.empty_like(t)
            pending.append((out, t))
            return out

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("Ling33WeightLoader must not issue single-tensor load_tensor flushes")

        def load_tensors(self, names, *, extents=None, temporary=False):
            batch_calls.append(len(names))
            extents = (None,) * len(names) if extents is None else extents
            out = []
            for name, extent in zip(names, extents, strict=True):
                t = self._sources[name]
                if extent is not None:
                    t = t[extent]
                out.append(t.clone())
            return tuple(out)

    # Drive _CheckpointReader's direct path without requiring a CUDA GPU.
    orig_enter = ling33_weights._CheckpointReader.__enter__

    def _enter_fake(self):
        self._direct = _FakeDirectLoader(self.manifest, self.device)
        self._direct.__enter__()
        return self

    monkeypatch.setattr(ling33_weights._CheckpointReader, "__enter__", _enter_fake)
    monkeypatch.setattr("ignition.preparation.tensor_metadata.record_numeric_tensor", lambda t: None)
    try:
        batched = ling33_weights.Ling33WeightLoader(tmp_path, cfg, shard, "cpu").load()
    finally:
        monkeypatch.setattr(ling33_weights._CheckpointReader, "__enter__", orig_enter)

    # 1 top-level + (1 small + 6 linear) dense KDA + (1 small + 6 linear) MoE KDA + (1 small + 6 linear) MoE MLA = 22 load_tensors calls
    # plus 2 direct-copy expert flushes (1 per MoE layer; 4 local experts * 3 weights * 2 MoE layers = 24 direct copies).
    assert len(batch_calls) == 22
    assert direct_flushes == 2
    assert direct_copies == 24
    assert not pending
    _assert_weights_equal(batched, cpu_ref)

    # Mismatched expert weight dtype or broadcastable shape must fail explicitly with ValueError
    # on both the direct CUDA path and the CPU chunked path (never silently cast or broadcast).
    bad_key = "model.layers.1.mlp.experts.4.up_proj.weight"
    for bad_tensor in (
        torch.zeros_like(tensors[bad_key], dtype=torch.bfloat16),
        torch.zeros((1, tensors[bad_key].shape[1]), dtype=torch.float8_e4m3fn),
    ):
        bad_sources = dict(tensors)
        bad_sources[bad_key] = bad_tensor

        def _enter_bad(self, _sources=bad_sources):
            fake = _FakeDirectLoader(self.manifest, self.device)
            fake._sources = _sources
            self._direct = fake
            self._direct.__enter__()
            return self

        monkeypatch.setattr(ling33_weights._CheckpointReader, "__enter__", _enter_bad)
        try:
            with pytest.raises(ValueError, match="Block-FP8 expert weight"):
                ling33_weights.Ling33WeightLoader(tmp_path, cfg, shard, "cpu").load()
        finally:
            monkeypatch.setattr(ling33_weights._CheckpointReader, "__enter__", orig_enter)

        # Also validate the CPU safetensors chunked path rejects the malformed expert tensor.
        bad_dir = tmp_path / f"bad_{bad_tensor.dtype}_{bad_tensor.shape[0]}"
        bad_dir.mkdir(exist_ok=True)
        (bad_dir / "config.json").write_text((tmp_path / "config.json").read_text())
        save_file(bad_sources, str(bad_dir / "model-00001-of-00001.safetensors"))
        (bad_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(bad_sources)}})
        )
        with pytest.raises(ValueError, match="Block-FP8 expert weight"):
            ling33_weights.Ling33WeightLoader(bad_dir, cfg, shard, "cpu").load()


@cuda
def test_ling33_weight_loader_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Verify real on-disk safetensors DirectWeightLoader flush reduction and bitwise parity on CUDA."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    cfg, _ = _build_ling33_checkpoint(tmp_path, num_layers=3, num_experts=16, seed=9801)
    shard = TensorParallelShard(1, 4)
    cpu_ref = ling33_weights.Ling33WeightLoader(tmp_path, cfg, shard, "cpu").load()

    flushes = 0
    direct_expert_copies = 0
    orig_enter = DirectWeightLoader.__enter__

    def _counting_enter(self):
        loader = orig_enter(self)
        orig_flush = loader._session.flush
        orig_copy = loader._copy

        def _count():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        def _count_copy(dest, src, *, numeric=True):
            nonlocal direct_expert_copies
            if not numeric:
                direct_expert_copies += 1
            return orig_copy(dest, src, numeric=numeric)

        loader._session.flush = _count
        loader._copy = _count_copy
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", _counting_enter)
    cuda_loaded = ling33_weights.Ling33WeightLoader(tmp_path, cfg, shard, device).load()
    torch.cuda.synchronize(device)

    # 1 top-level + 7 (layer 0 KDA+Dense) + 8 (layer 1 KDA+MoE) + 8 (layer 2 MLA+MoE) + 1 __exit__ = 25 flushes
    # (down from 3 + 27 + 53 + 54 + 1 = 138 flushes even at 4 local experts/layer).
    assert flushes == 25
    assert direct_expert_copies == 24  # 4 local experts * 3 weights * 2 MoE layers copied directly into w1/w2
    _assert_weights_equal(cuda_loaded, cpu_ref)
