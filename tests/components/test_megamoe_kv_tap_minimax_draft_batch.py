# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching, validation, and parity tests for MegaMoE shared FP8, GlobalKVTap, and MiniMax M3 DSpark loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.global_kv_tap_weights import GlobalKVTapWeights
from hyperflare_recipes.components.megamoe_weights import load_shared_fp8_planes
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.minimax_m3 import draft as minimax_draft

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _save_indexed(root: Path, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_file for k in sorted(tensors)}})
    )
    return root


def _shared_fp8_sources(prefix: str, *, hidden: int = 128, inter: int = 128, block: tuple[int, int] = (64, 64), seed: int = 8101):
    gen = torch.Generator().manual_seed(seed)
    bm, bk = block
    tensors = {}
    for index, proj in enumerate(("w1", "w3", "w2")):
        rows, cols = (hidden, inter) if index == 2 else (inter, hidden)
        w = (torch.randn((rows, cols), generator=gen) * 0.25).to(torch.float8_e4m3fn)
        s = torch.randint(1, 200, ((rows + bm - 1) // bm, (cols + bk - 1) // bk), generator=gen, dtype=torch.uint8)
        tensors[f"{prefix}.{proj}.weight"] = w
        tensors[f"{prefix}.{proj}.scale"] = s
    return tensors


def _global_kv_tap_sources(prefix: str = "mtp.1.global_kv_tap", *, dim: int = 128, num_heads: int = 2,
                           head_dim: int = 64, q_rank: int = 32, o_rank: int = 32,
                           sink_dtype: torch.dtype = torch.bfloat16, seed: int = 8201):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen) * 0.25).to(torch.bfloat16)

    return {
        f"{prefix}.in_norm.weight": bf16((dim,)),
        f"{prefix}.q_down.weight": bf16((q_rank, dim)),
        f"{prefix}.q_norm.weight": bf16((q_rank,)),
        f"{prefix}.q_up.weight": bf16((num_heads * head_dim, q_rank)),
        f"{prefix}.attn_sink": (torch.randn((num_heads,), generator=gen) * 0.25).to(sink_dtype),
        f"{prefix}.o_down.weight": bf16((o_rank, num_heads * head_dim)),
        f"{prefix}.o_up.weight": bf16((dim, o_rank)),
    }


def _minimax_draft_setup(root: Path, *, layers: int = 2, hidden: int = 256, dim: int = 32, heads: int = 4,
                         kv_heads: int = 4, inter: int = 128, vocab: int = 64, rank: int = 16, seed: int = 8301):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen) * 0.25).to(torch.bfloat16)

    p = minimax_draft.PREFIX
    tensors = {
        f"{p}.fc.weight": bf16((hidden, hidden * 2)),
        f"{p}.hidden_norm.weight": bf16((hidden,)),
        f"{p}.final_norm.weight": bf16((hidden,)),
        f"{p}.markov_head.markov_w1.weight": bf16((vocab, rank)),
        f"{p}.markov_head.markov_w2.weight": bf16((vocab, rank)),
        f"{p}.confidence_head.proj.weight": bf16((1, hidden + rank)),
        f"{p}.confidence_head.proj.bias": bf16((1,)),
    }
    for i in range(layers):
        lp = f"{p}.layers.{i}.decoder_layer"
        a = f"{lp}.self_attn"
        tensors[f"{a}.q_proj.weight"] = bf16((heads * dim, hidden))
        tensors[f"{a}.k_proj.weight"] = bf16((kv_heads * dim, hidden))
        tensors[f"{a}.v_proj.weight"] = bf16((kv_heads * dim, hidden))
        tensors[f"{a}.o_proj.weight"] = bf16((hidden, heads * dim))
        tensors[f"{a}.q_norm.weight"] = bf16((dim,))
        tensors[f"{a}.k_norm.weight"] = bf16((dim,))
        tensors[f"{lp}.input_layernorm.weight"] = bf16((hidden,))
        tensors[f"{lp}.post_attention_layernorm.weight"] = bf16((hidden,))
        tensors[f"{lp}.mlp.gate_proj.weight"] = bf16((inter, hidden))
        tensors[f"{lp}.mlp.up_proj.weight"] = bf16((inter, hidden))
        tensors[f"{lp}.mlp.down_proj.weight"] = bf16((hidden, inter))

    _save_indexed(root / "dspark", tensors)
    cfg = minimax_draft.DraftConfig(
        text={
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": dim,
            "sliding_window": 16,
            "dspark_block_size": 4,
            "dspark_noise_token_id": 7,
            "dspark_markov_rank": rank,
            "dspark_ffn_hidden_size": inter,
            "vocab_size": vocab,
        },
        quantization={"ignored_layers": ["*"]},
        auxiliary_layers=(0, 1),
    )
    return cfg, tensors


def test_load_shared_fp8_planes_batches_six_tensors_and_validates():
    """load_shared_fp8_planes validates all 6 tensors up front and issues 1 load_tensors(..., temporary=True) call."""
    prefix = "layers.0.ffn.shared_experts"
    sources = _shared_fp8_sources(prefix, hidden=128, inter=128, block=(64, 64))
    batch_calls: list[tuple[tuple[str, ...], bool]] = []

    class _FakeLoader:
        def __init__(self, srcs):
            self._sources = srcs

        def _require_open(self):
            return None

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("load_shared_fp8_planes must batch via load_tensors")

        def load_tensors(self, names, *, temporary=False):
            batch_calls.append((tuple(names), temporary))
            return tuple(self._sources[n].clone() for n in names)

    planes = load_shared_fp8_planes(_FakeLoader(sources), prefix, hidden_size=128, intermediate_size=128, block_size=(64, 64))
    assert batch_calls == [(
        (
            f"{prefix}.w1.weight", f"{prefix}.w1.scale",
            f"{prefix}.w3.weight", f"{prefix}.w3.scale",
            f"{prefix}.w2.weight", f"{prefix}.w2.scale",
        ),
        True,
    )]
    assert torch.equal(planes.w13, torch.cat((sources[f"{prefix}.w1.weight"], sources[f"{prefix}.w3.weight"])))
    assert torch.equal(planes.w2, sources[f"{prefix}.w2.weight"])
    expected_s1 = sources[f"{prefix}.w1.scale"].repeat_interleave(64, dim=0).repeat_interleave(2, dim=1)
    expected_s3 = sources[f"{prefix}.w3.scale"].repeat_interleave(64, dim=0).repeat_interleave(2, dim=1)
    expected_s2 = sources[f"{prefix}.w2.scale"].repeat_interleave(64, dim=0).repeat_interleave(2, dim=1)
    assert torch.equal(planes.s13, torch.cat((expected_s1, expected_s3)))
    assert torch.equal(planes.s2, expected_s2)

    # Geometry/dtype mismatch fails fast before queueing/flushing.
    batch_calls.clear()
    bad = dict(sources)
    bad[f"{prefix}.w2.scale"] = torch.zeros((2, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="shared FP8 checkpoint geometry or scale format mismatch"):
        load_shared_fp8_planes(_FakeLoader(bad), prefix, hidden_size=128, intermediate_size=128, block_size=(64, 64))
    assert batch_calls == []


def test_global_kv_tap_load_from_loader_batches_seven_tensors():
    """GlobalKVTapWeights.load_from_loader queues all 7 tensors into 1 _session.flush() call."""
    prefix = "mtp.1.global_kv_tap"
    sources = _global_kv_tap_sources(prefix, sink_dtype=torch.bfloat16)
    flushes = 0
    queued: list[tuple[str, torch.dtype | None]] = []

    class _FakeLoader:
        def __init__(self, srcs):
            self._sources = srcs
            self._session = SimpleNamespace(flush=self._flush)

        def _flush(self):
            nonlocal flushes
            flushes += 1

        def _require_open(self):
            return None

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("GlobalKVTapWeights.load_from_loader must batch via _queue_tensor")

        def _queue_tensor(self, name, *, dtype=None):
            queued.append((name, dtype))
            return self._sources[name].to(dtype=dtype)

    loaded = GlobalKVTapWeights.load_from_loader(
        _FakeLoader(sources), head_dim=64, kv_source_layer=20, index_source_layer=36
    )
    assert loaded is not None
    assert flushes == 1 and len(queued) == 7
    assert queued[-1] == (f"{prefix}.attn_sink", torch.float32)
    assert loaded.attn_sink.dtype == torch.float32
    assert torch.equal(loaded.attn_sink, sources[f"{prefix}.attn_sink"].float())
    assert torch.equal(loaded.in_norm, sources[f"{prefix}.in_norm.weight"])
    assert torch.equal(loaded.o_up, sources[f"{prefix}.o_up.weight"])


def test_minimax_m3_draft_weights_batches_norms_and_tail_into_one_flush(monkeypatch, tmp_path):
    """MiniMax M3 DraftWeights.load batches all norms, markov_embedding, markov_head copy, and confidence head into 1 flush."""
    layers = 2
    cfg, sources = _minimax_draft_setup(tmp_path / "mm_draft", layers=layers)
    shard = TensorParallelShard(rank=1, world_size=4)
    flushes = 0
    queued: list[tuple[str, torch.dtype | None]] = []
    copies: list[tuple[int, int]] = []

    class _RecordingDraftLoader:
        def __init__(self, manifest, device, *, prefixes=(), progress=None, progress_label=None):
            self.device = device
            self._sources = dict(sources)
            self._session = SimpleNamespace(flush=self._flush)

        def _flush(self):
            nonlocal flushes
            flushes += 1

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _require_open(self):
            return None

        def norm(self, *args, **kwargs):
            raise AssertionError("DraftWeights.load must batch norms instead of serial loader.norm()")

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("DraftWeights.load must batch tail tensors into 1 flush")

        def _queue_tensor(self, name, *, dtype=None):
            queued.append((name, dtype))
            t = self._sources[name]
            return t.to(dtype) if dtype is not None else t.clone()

        def _copy(self, dst, src):
            copies.append(tuple(dst.shape))
            dst.copy_(src)

        def load_linear(self, prefix, *, rows=None, columns=None):
            t = self._sources[prefix + ".weight"]
            if rows is not None:
                t = t[rows[0]:rows[1]]
            if columns is not None:
                t = t[:, columns[0]:columns[1]]
            return t.clone()

        def load_linear_group(self, prefixes, *, row_ranges=None):
            parts = []
            for pref, r in zip(prefixes, row_ranges, strict=True):
                parts.append(self._sources[pref + ".weight"][r[0]:r[1]].clone())
            return torch.cat(parts, dim=0)

    monkeypatch.setattr(minimax_draft, "_DraftLoader", _RecordingDraftLoader)
    monkeypatch.setattr(minimax_draft, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

    target_emb = torch.zeros((64, 64), dtype=torch.bfloat16)
    target_head = torch.zeros((16, 256), dtype=torch.bfloat16)
    loaded = minimax_draft.DraftWeights.load(
        tmp_path / "mm_draft", torch.device("cpu"), shard=shard,
        target_embedding=target_emb, target_head=target_head, config=cfg,
    )
    # 1 single flush covering 2 top norms + 4 * 2 layer norms + markov_w1 + markov_w2 copy + conf weight + conf bias.
    assert flushes == 1
    assert len(queued) == 2 + 4 * layers + 3
    assert copies == [(16, 16)]
    p = minimax_draft.PREFIX
    assert torch.equal(loaded.hidden_norm, sources[f"{p}.hidden_norm.weight"])
    assert torch.equal(loaded.norm, sources[f"{p}.final_norm.weight"])
    assert torch.equal(loaded.layers[1].query_norm, sources[f"{p}.layers.1.decoder_layer.self_attn.q_norm.weight"])
    assert torch.equal(loaded.markov_embedding, sources[f"{p}.markov_head.markov_w1.weight"])
    assert torch.equal(loaded.markov_head, sources[f"{p}.markov_head.markov_w2.weight"][16:32])
    assert torch.equal(loaded.confidence_head, sources[f"{p}.confidence_head.proj.weight"])
    assert loaded.confidence_bias.dtype == torch.float32
    assert torch.equal(loaded.confidence_bias, sources[f"{p}.confidence_head.proj.bias"].float())

    # Invalid Markov dtype fails fast before queueing/flushing.
    flushes = 0
    queued.clear()
    sources[f"{p}.markov_head.markov_w1.weight"] = sources[f"{p}.markov_head.markov_w1.weight"].float()
    with pytest.raises(ValueError, match="DSpark requires BF16 Markov weights"):
        minimax_draft.DraftWeights.load(
            tmp_path / "mm_draft", torch.device("cpu"), shard=shard,
            target_embedding=target_emb, target_head=target_head, config=cfg,
        )
    assert flushes == 0 and queued == []


@cuda
def test_megamoe_kv_tap_minimax_draft_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching on CUDA across all three loaders."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    flushes = 0
    orig_enter = DirectWeightLoader.__enter__

    def _counting_enter(self):
        loader = orig_enter(self)
        orig_flush = loader._session.flush

        def _count():
            nonlocal flushes
            if loader._session.records:
                flushes += 1
            return orig_flush()

        loader._session.flush = _count
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", _counting_enter)

    # 1. MegaMoE load_shared_fp8_planes: 6 -> 1 flush.
    mm_prefix = "layers.0.ffn.shared_experts"
    mm_src = _shared_fp8_sources(mm_prefix, hidden=128, inter=128, block=(64, 64), seed=8401)
    mm_dir = _save_indexed(tmp_path / "megamoe", mm_src)
    flushes = 0
    with DirectWeightLoader(inspect_indexed_checkpoint(mm_dir), device) as loader:
        planes = load_shared_fp8_planes(loader, mm_prefix, hidden_size=128, intermediate_size=128, block_size=(64, 64))
    torch.cuda.synchronize(device)
    assert flushes == 1
    assert torch.equal(planes.w13.cpu(), torch.cat((mm_src[f"{mm_prefix}.w1.weight"], mm_src[f"{mm_prefix}.w3.weight"])))
    assert torch.equal(planes.w2.cpu(), mm_src[f"{mm_prefix}.w2.weight"])
    del planes

    # 2. GlobalKVTapWeights.load_from_loader: 7 -> 1 flush (BF16 weights + BF16->FP32 attn_sink expand).
    kv_prefix = "mtp.1.global_kv_tap"
    kv_src = _global_kv_tap_sources(kv_prefix, sink_dtype=torch.bfloat16, seed=8501)
    kv_dir = _save_indexed(tmp_path / "kvtap", kv_src)
    flushes = 0
    with DirectWeightLoader(inspect_indexed_checkpoint(kv_dir), device) as loader:
        kv_w = GlobalKVTapWeights.load_from_loader(loader, head_dim=64, kv_source_layer=20, index_source_layer=36)
    torch.cuda.synchronize(device)
    assert flushes == 1
    assert kv_w is not None and kv_w.attn_sink.dtype == torch.float32
    assert torch.equal(kv_w.attn_sink.cpu(), kv_src[f"{kv_prefix}.attn_sink"].float())
    assert torch.equal(kv_w.in_norm.cpu(), kv_src[f"{kv_prefix}.in_norm.weight"])
    del kv_w

    # 3. MiniMax M3 DraftWeights.load (2L, TP4 rank 1): 1 (fc) + 1 (all 10 norms + markov + conf) + 2*4 (layer linears) + 1 (context) = 11 flushes (down from 23).
    md_dir = tmp_path / "minimax_draft"
    md_cfg, md_src = _minimax_draft_setup(md_dir, layers=2, seed=8601)
    flushes = 0
    target_emb = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
    target_head = torch.zeros((16, 256), dtype=torch.bfloat16, device=device)
    md_loaded = minimax_draft.DraftWeights.load(
        md_dir, device, shard=TensorParallelShard(1, 4),
        target_embedding=target_emb, target_head=target_head, config=md_cfg,
    )
    torch.cuda.synchronize(device)
    assert flushes == 11
    p = minimax_draft.PREFIX
    assert torch.equal(md_loaded.hidden_norm.cpu(), md_src[f"{p}.hidden_norm.weight"])
    assert torch.equal(md_loaded.markov_head.cpu(), md_src[f"{p}.markov_head.markov_w2.weight"][16:32])
    assert md_loaded.confidence_bias.dtype == torch.float32
    assert torch.equal(md_loaded.confidence_bias.cpu(), md_src[f"{p}.confidence_head.proj.bias"].float())
    del md_loaded
