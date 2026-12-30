# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and parity tests for Kimi31 DFlash, Inkling2 DSpark, and MiMo V2 target/draft loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.inkling2 import dspark_weights as inkling_dspark
from hyperflare_recipes.recipes.kimi31 import dflash_weights as kimi_dflash
from hyperflare_recipes.recipes.mimo_v2 import draft_weights as mimo_draft
from hyperflare_recipes.recipes.mimo_v2 import weights as mimo_weights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _shard(rank: int = 0, world_size: int = 1):
    def partition(width: int, alignment: int = 1) -> tuple[int, int]:
        step = width // world_size
        assert step % alignment == 0
        return rank * step, (rank + 1) * step

    def replicated_partition(count: int) -> tuple[int, int]:
        step = count // world_size
        return rank * step, (rank + 1) * step

    return SimpleNamespace(
        rank=rank,
        world_size=world_size,
        partition=partition,
        replicated_partition=replicated_partition,
    )


def _save_indexed(root: Path, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_file))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_file for k in sorted(tensors)}})
    )
    return root


def _kimi_dflash_setup(root: Path, *, layers: int = 2, h: int = 128, inter: int = 64, heads: int = 2, vocab: int = 128, seed: int = 6101):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    rank = 16
    aux = (0, 1)
    tensors = {
        "fc.weight": bf16((h, h * len(aux))),
        "hidden_norm.weight": bf16((h,)),
        "norm.weight": bf16((h,)),
        "candidate_selector.hidden_projection.weight": bf16((rank, h)),
        "candidate_selector.predecessor_codebook": bf16((vocab, rank)),
        "candidate_selector.successor_codebook": bf16((vocab, rank)),
    }
    for i in range(layers):
        p = f"layers.{i}."
        tensors[p + "self_attn.q_a_proj.weight"] = bf16((1536, h))
        tensors[p + "self_attn.kv_a_proj_with_mqa.weight"] = bf16((576, h))
        tensors[p + "self_attn.q_b_proj.weight"] = bf16((heads * 192, 1536))
        tensors[p + "self_attn.kv_b_proj.weight"] = bf16((heads * 256, 512))
        tensors[p + "self_attn.q_a_layernorm.weight"] = bf16((1536,))
        tensors[p + "self_attn.kv_a_layernorm.weight"] = bf16((512,))
        tensors[p + "self_attn.o_proj.weight"] = bf16((h, heads * 128))
        tensors[p + "input_layernorm.weight"] = bf16((h,))
        tensors[p + "post_attention_layernorm.weight"] = bf16((h,))
        tensors[p + "mlp.gate_proj.weight"] = bf16((inter, h))
        tensors[p + "mlp.up_proj.weight"] = bf16((inter, h))
        tensors[p + "mlp.down_proj.weight"] = bf16((h, inter))
        for kind in ("attention_conv", "mlp_conv"):
            tensors[p + kind + ".base_kernel"] = bf16((2, 2, h))
            tensors[p + kind + ".kernel_projection.weight"] = bf16((4 * h // 16, h))
    _save_indexed(root, tensors)
    draft_cfg = SimpleNamespace(
        layers=layers,
        heads=heads,
        auxiliary_layers=aux,
        text={
            "hidden_size": h,
            "intermediate_size": inter,
            "num_attention_heads": heads,
            "vocab_size": vocab,
            "dflash_config": {"selector_rank": rank},
        },
        validate_shard=lambda s: None,
    )
    cfg = SimpleNamespace(draft=draft_cfg, hidden=h)
    return cfg, tensors


def _inkling_dspark_setup(root: Path, *, layers: int = 2, h: int = 32, head_dim: int = 16, heads: int = 2, kv_heads: int = 1, inter: int = 32, rank: int = 8, vocab: int = 32, seed: int = 6201):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    aux = (0, 1)
    tensors = {
        "fuse_weight": bf16((layers + 1, len(aux))),
        "markov_head.rnn_proj.weight": bf16((3 * rank, 2 * rank + 2 * h)),
        "markov_head.markov_w1.weight": bf16((vocab, rank)),
        "markov_head.hidden_out.weight": bf16((h, rank)),
        "markov_head.hidden_out.bias": bf16((h,)),
        "markov_head.rnn_proj.bias": bf16((3 * rank,)),
        "markov_head.dflare_norm.weight": bf16((h,)),
        "mask_embed": bf16((h,)),
        "norm.weight": bf16((h,)),
    }
    for i in range(layers):
        p = f"layers.{i}"
        a = p + ".self_attn."
        tensors[a + "q_proj.weight"] = bf16((heads * head_dim, h))
        tensors[a + "k_proj.weight"] = bf16((kv_heads * head_dim, h))
        tensors[a + "v_proj.weight"] = bf16((kv_heads * head_dim, h))
        tensors[a + "k_proj_ctx.weight"] = bf16((kv_heads * head_dim, h))
        tensors[a + "v_proj_ctx.weight"] = bf16((kv_heads * head_dim, h))
        tensors[a + "o_proj.weight"] = bf16((h, heads * head_dim))
        tensors[p + ".mlp.gate_proj.weight"] = bf16((inter, h))
        tensors[p + ".mlp.up_proj.weight"] = bf16((inter, h))
        tensors[p + ".mlp.down_proj.weight"] = bf16((h, inter))
        tensors[a + "q_norm.weight"] = bf16((head_dim,))
        tensors[a + "k_norm.weight"] = bf16((head_dim,))
        tensors[a + "k_norm_ctx.weight"] = bf16((head_dim,))
        tensors[p + ".dflare_norm.weight"] = bf16((h,))
        tensors[p + ".input_layernorm.weight"] = bf16((h,))
        tensors[p + ".post_attention_layernorm.weight"] = bf16((h,))

    root.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(root / "mtp.safetensors"))
    quant_cfg = {
        "mtp": {
            "parameter_groups": [
                {
                    "tensors": sorted(tensors),
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "weight_transform": "cast",
                    "required_activation_quantization": None,
                    "weight_block_shape": [],
                }
            ]
        }
    }
    (root / "hf_quant_config.json").write_text(json.dumps(quant_cfg))
    draft_cfg = SimpleNamespace(
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        markov_rank=rank,
        auxiliary_layers=aux,
        text={"intermediate_size": inter},
    )
    cfg = SimpleNamespace(draft=draft_cfg, text={"hidden_size": h}, vocabulary=vocab)
    return cfg, tensors


def _mimo_draft_setup(root: Path, *, layers: int = 2, h: int = 64, inter: int = 128, seed: int = 6301):
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    tensors = {
        "fc.weight": bf16((h, h)),
        "hidden_norm.weight": bf16((h,)),
        "norm.weight": bf16((h,)),
    }
    for i in range(layers):
        p = f"layers.{i}"
        tensors[p + ".self_attn.q_proj.weight"] = bf16((32, h))
        tensors[p + ".self_attn.k_proj.weight"] = bf16((16, h))
        tensors[p + ".self_attn.v_proj.weight"] = bf16((16, h))
        tensors[p + ".self_attn.o_proj.weight"] = bf16((h, 32))
        tensors[p + ".self_attn.q_norm.weight"] = bf16((16,))
        tensors[p + ".self_attn.k_norm.weight"] = bf16((16,))
        tensors[p + ".self_attn.attention_sink_bias"] = bf16((2,))
        tensors[p + ".input_layernorm.weight"] = bf16((h,))
        tensors[p + ".post_attention_layernorm.weight"] = bf16((h,))
        tensors[p + ".mlp.gate_proj.weight"] = bf16((inter, h))
        tensors[p + ".mlp.up_proj.weight"] = bf16((inter, h))
        tensors[p + ".mlp.down_proj.weight"] = bf16((h, inter))
    _save_indexed(root, tensors)
    torch.save({"mask_token_id": 7, "embedding": bf16((h,))}, root / "mask_embedding.pt")
    cfg = SimpleNamespace(
        text={"hidden_size": h, "intermediate_size": inter},
        attention=SimpleNamespace(heads=2, kv_heads=1, key_dim=16, value_dim=16, sinks=True),
        layers=layers,
        noise_token=7,
    )
    return cfg, tensors


def test_kimi31_dflash_weights_batch_flushes_and_parity(monkeypatch, tmp_path):
    """Kimi31 DFlash DraftWeights.load uses 1 persistent flush + 1 temporary flush per layer."""
    layers = 2
    cfg, sources = _kimi_dflash_setup(tmp_path / "kimi_dflash", layers=layers)
    shard = _shard(rank=1, world_size=2)
    batch_calls: list[tuple[int, bool]] = []

    class _RecordingLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("Kimi31 DFlash DraftWeights.load (BF16) must not call load_tensor")

        def load_tensors(self, names, *, extents=None, temporary=False):
            batch_calls.append((len(names), temporary))
            extents = (None,) * len(names) if extents is None else extents
            out = []
            for name, ext in zip(names, extents, strict=True):
                t = sources[name]
                out.append(t[ext].clone() if ext is not None else t.clone())
            return tuple(out)

    monkeypatch.setattr(kimi_dflash, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(kimi_dflash, "persistent_cat", lambda ts, dim=0: torch.cat(ts, dim=dim))
    monkeypatch.setattr(kimi_dflash, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    loaded = kimi_dflash.DraftWeights.load(
        tmp_path / "kimi_dflash", cfg, torch.device("cpu"), shard, target_head=None, online_mxfp8=False
    )
    # 1 persistent batch (6 top-level + 11 * 2 layer persistent tensors = 28) + 2 temporary batches (5 each).
    assert batch_calls == [(6 + 11 * layers, False), (5, True), (5, True)]
    assert torch.equal(loaded.projection, sources["fc.weight"][64:128, :])
    assert torch.equal(loaded.hidden_norm, sources["hidden_norm.weight"])
    assert torch.equal(loaded.layers[1].attention["q_b"], sources["layers.1.self_attn.q_b_proj.weight"][192:384, :])
    assert torch.equal(loaded.layers[0].mlp.down, sources["layers.0.mlp.down_proj.weight"][:, 32:64])
    assert torch.equal(loaded.selector["successor"], sources["candidate_selector.successor_codebook"])

    # online_mxfp8=True path: 1 persistent batch (5 top-level + 8 * layers) + 1 temporary fc.weight + 1 temp batch/layer (8 tensors).
    mxfp8_single_calls: list[tuple[str, bool]] = []
    mxfp8_batch_calls: list[tuple[int, bool]] = []

    class _RecordingMxfp8Loader(_RecordingLoader):
        def load_tensor(self, name, *, extent=None, temporary=False):
            mxfp8_single_calls.append((name, temporary))
            t = sources[name]
            return t[extent].clone() if extent is not None else t.clone()

        def load_tensors(self, names, *, extents=None, temporary=False):
            mxfp8_batch_calls.append((len(names), temporary))
            extents = (None,) * len(names) if extents is None else extents
            return tuple(
                sources[n][e].clone() if e is not None else sources[n].clone()
                for n, e in zip(names, extents, strict=True)
            )

    monkeypatch.setattr(kimi_dflash, "DirectWeightLoader", _RecordingMxfp8Loader)
    monkeypatch.setattr(kimi_dflash, "quantize_bf16_linear_as_mxfp8", lambda weight, retain_scale_rows=False: ("mxfp8", weight.shape))
    loaded_mx = kimi_dflash.DraftWeights.load(
        tmp_path / "kimi_dflash", cfg, torch.device("cpu"), shard, target_head=None, online_mxfp8=True
    )
    assert mxfp8_single_calls == [("fc.weight", True)]
    assert mxfp8_batch_calls == [(5 + 8 * layers, False), (8, True), (8, True)]
    assert loaded_mx.projection == ("mxfp8", (64, 256))
    assert loaded_mx.layers[0].mlp.down == ("mxfp8", (128, 32))


def test_inkling2_dspark_weights_batch_flushes_and_validation(monkeypatch, tmp_path):
    """Inkling2 DSpark DraftWeights.load batches 6 layer norms/layer + all 9 recurrent/tail tensors into 1 flush each."""
    layers = 2
    cfg, sources = _inkling_dspark_setup(tmp_path / "dspark", layers=layers)
    shard = _shard(rank=0, world_size=1)
    flushes = 0
    queued: list[tuple[str, bool]] = []
    batch_calls: list[int] = []

    class _RecordingDraftLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            self.device = device
            self._sources = dict(sources)
            self.quantization = {}

            def _flush():
                nonlocal flushes
                flushes += 1

            self._session = SimpleNamespace(flush=_flush)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _require_open(self):
            return None

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            queued.append((name, temporary))
            return self._sources[name].clone()

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("Inkling2 DSpark DraftWeights.load must batch via load_tensors / _queue_tensor")

        def load_tensors(self, names, *, extents=None, temporary=False):
            batch_calls.append(len(names))
            return tuple(self._sources[n].clone() for n in names)

        def load_linear_group(self, prefixes, *, row_ranges=None, temporary=False):
            return torch.cat([self._sources[p + ".weight"].clone() for p in prefixes], dim=0)

        def load_linear(self, prefix, *, columns=None, temporary=False):
            return self._sources[prefix + ".weight"].clone()

    monkeypatch.setattr(inkling_dspark, "DraftWeightLoader", _RecordingDraftLoader)
    monkeypatch.setattr(inkling_dspark, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(inkling_dspark, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    target_head = torch.ones((32, 32), dtype=torch.bfloat16)
    loaded = inkling_dspark.DraftWeights.load(
        tmp_path / "dspark", cfg, torch.device("cpu"), shard, target_head=target_head
    )
    assert batch_calls == [6, 6]
    assert flushes == 1 and len(queued) == 9
    assert torch.equal(loaded.norm, sources["norm.weight"])
    assert torch.equal(loaded.mask_embedding, sources["mask_embed"])
    assert torch.equal(loaded.layers[1].query_norm, sources["layers.1.self_attn.q_norm.weight"])
    assert torch.equal(loaded.recurrent.embedding, sources["markov_head.markov_w1.weight"])
    assert torch.equal(loaded.recurrent.bias, sources["markov_head.rnn_proj.bias"].float())

    # Invalid dtype on tail vector must fail fast before queueing/flushing.
    flushes = 0
    queued.clear()
    sources["mask_embed"] = sources["mask_embed"].float()
    with pytest.raises(ValueError, match="mask_embed requires BF16 shape"):
        inkling_dspark.DraftWeights.load(
            tmp_path / "dspark", cfg, torch.device("cpu"), shard, target_head=target_head
        )
    assert flushes == 0 and queued == []


def test_mimo_v2_target_and_draft_weights_batch_flushes(monkeypatch, tmp_path):
    """MiMo V2 target load_layer and DraftWeights.load coalesce small tensors and per-layer temporary matrices."""
    # 1. Target MiMoWeightLoader.load_layer: 1 flush for sink + input_norm + post_norm + router + correction.
    flushes = 0
    queued: list[tuple[str, torch.dtype | None]] = []
    sources = {
        "model.layers.0.self_attn.attention_sink_bias": torch.ones((4,), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": torch.ones((8, 32), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.e_score_correction_bias": torch.ones((8,), dtype=torch.float32),
    }
    loader = mimo_weights.MiMoWeightLoader.__new__(mimo_weights.MiMoWeightLoader)
    loader.device = torch.device("cpu")
    loader.shard = _shard(0, 1)
    loader.config = SimpleNamespace(
        text={"hidden_size": 32, "moe_intermediate_size": 32, "n_routed_experts": 8, "moe_layer_freq": [1]},
        attention=lambda layer: SimpleNamespace(heads=4, value_dim=8, sinks=True),
    )

    def _flush():
        nonlocal flushes
        flushes += 1

    loader._session = SimpleNamespace(flush=_flush)
    loader._require_open = lambda: None

    def _queue(name, *, dtype=None, extent=None, temporary=False):
        queued.append((name, dtype))
        t = sources[name]
        if extent is not None:
            t = t[extent]
        return t.to(dtype) if dtype is not None else t.clone()

    loader._queue_tensor = _queue
    loader.load_tensor = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected load_tensor"))
    loader.load_tensors = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected separate load_tensors"))
    loader.load_qkv = lambda layer: "qkv"
    loader.load_linear = lambda prefix, **kw: ("linear", prefix)
    loader.load_fp4_experts = lambda names, **kw: ("experts", len(names))

    layer = loader.load_layer(0)
    assert flushes == 1 and len(queued) == 5
    assert layer.sink.dtype == torch.float32
    assert torch.equal(layer.router, sources["model.layers.0.mlp.gate.weight"])
    assert torch.equal(layer.correction, sources["model.layers.0.mlp.gate.e_score_correction_bias"])

    # Dense non-sink layer: 1 flush for input_norm + post_norm only.
    flushes = 0
    queued.clear()
    loader.config = SimpleNamespace(
        text={"hidden_size": 32, "intermediate_size": 128, "moe_layer_freq": [0]},
        attention=lambda layer: SimpleNamespace(heads=4, value_dim=8, sinks=False),
    )
    loader.load_linear_group = lambda prefixes, **kw: ("linear_group", prefixes)
    dense_layer = loader.load_layer(0)
    assert flushes == 1 and len(queued) == 2
    assert dense_layer.sink is None and dense_layer.router is None and dense_layer.correction is None
    assert dense_layer.mlp is not None

    # 2. MiMo V2 DraftWeights.load: 1 persistent flush + 1 temporary flush per layer.
    d_layers = 2
    d_cfg, d_sources = _mimo_draft_setup(tmp_path / "mimo_draft", layers=d_layers)
    d_flushes = 0
    d_temp_batches: list[int] = []

    class _RecordingDraftLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            self.device = device

            def _d_flush():
                nonlocal d_flushes
                d_flushes += 1

            self._session = SimpleNamespace(flush=_d_flush)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _require_open(self):
            return None

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            t = d_sources[name]
            if extent is not None:
                t = t[extent]
            return t.to(dtype) if dtype is not None else t.clone()

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("MiMo V2 DraftWeights.load must batch transfers")

        def load_tensors(self, names, *, extents=None, temporary=False):
            d_temp_batches.append(len(names))
            extents = (None,) * len(names) if extents is None else extents
            return tuple(
                d_sources[n][e].clone() if e is not None else d_sources[n].clone()
                for n, e in zip(names, extents, strict=True)
            )

    monkeypatch.setattr(mimo_draft, "DirectWeightLoader", _RecordingDraftLoader)
    monkeypatch.setattr(mimo_draft, "persistent_cat", lambda ts, dim=0: torch.cat(ts, dim=dim))
    monkeypatch.setattr(mimo_draft, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    loaded_d = mimo_draft.DraftWeights.load(tmp_path / "mimo_draft", d_cfg, torch.device("cpu"), _shard(0, 1))
    assert d_flushes == 1 and d_temp_batches == [5, 5]
    assert loaded_d.layers[0].sink.dtype == torch.float32
    assert torch.equal(loaded_d.layers[1].sink, d_sources["layers.1.self_attn.attention_sink_bias"].float())
    assert torch.equal(loaded_d.projection, d_sources["fc.weight"])

    # Non-BF16 matrix in MiMo V2 draft must still fail loudly.
    d_sources["layers.0.self_attn.q_proj.weight"] = d_sources["layers.0.self_attn.q_proj.weight"].float()
    with pytest.raises(ValueError, match="DFlash requires BF16 matrices: layers.0.self_attn.q_proj"):
        mimo_draft.DraftWeights.load(tmp_path / "mimo_draft", d_cfg, torch.device("cpu"), _shard(0, 1))


@cuda
def test_draft_and_mimo_loaders_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching on CUDA across all four loaders."""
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

    # 1. Kimi31 DFlash DraftWeights.load (2L, TP2): 1 persistent + 2 temp = 3 flushes (down from 35).
    k_dir = tmp_path / "kimi_df"
    k_cfg, k_src = _kimi_dflash_setup(k_dir, layers=2, seed=6401)
    flushes = 0
    k_loaded = kimi_dflash.DraftWeights.load(k_dir, k_cfg, device, _shard(1, 2), target_head=None, online_mxfp8=False)
    torch.cuda.synchronize(device)
    assert flushes == 3
    assert torch.equal(k_loaded.projection.cpu(), k_src["fc.weight"][64:128, :])
    assert torch.equal(k_loaded.layers[0].mlp.down.cpu(), k_src["layers.0.mlp.down_proj.weight"][:, 32:64])
    del k_loaded

    # 2. Inkling2 DSpark DraftWeights.load (2L): 5 linear + 1 norm flush per layer + 1 tail flush = 13 flushes (down from 31).
    d_dir = tmp_path / "ink_ds"
    d_cfg, d_src = _inkling_dspark_setup(d_dir, layers=2, seed=6501)
    flushes = 0
    d_loaded = inkling_dspark.DraftWeights.load(
        d_dir, d_cfg, device, _shard(0, 1), target_head=torch.ones((32, 32), dtype=torch.bfloat16, device=device)
    )
    torch.cuda.synchronize(device)
    assert flushes == 13
    assert torch.equal(d_loaded.norm.cpu(), d_src["norm.weight"])
    assert torch.equal(d_loaded.recurrent.bias.cpu(), d_src["markov_head.rnn_proj.bias"].float())
    del d_loaded

    # 3. MiMo V2 DraftWeights.load (2L): 1 persistent (incl. BF16->FP32 sink expand) + 2 temp = 3 flushes (down from 18).
    md_dir = tmp_path / "mimo_df"
    md_cfg, md_src = _mimo_draft_setup(md_dir, layers=2, seed=6601)
    flushes = 0
    md_loaded = mimo_draft.DraftWeights.load(md_dir, md_cfg, device, _shard(0, 1))
    torch.cuda.synchronize(device)
    assert flushes == 3
    assert md_loaded.layers[0].sink.dtype == torch.float32
    assert torch.equal(md_loaded.layers[0].sink.cpu(), md_src["layers.0.self_attn.attention_sink_bias"].float())
    del md_loaded

    # 4. MiMo V2 target load_layer (1 MoE+sink layer): 1 flush for all 5 small tensors (down from 3).
    mt_src = {
        "model.layers.0.self_attn.attention_sink_bias": torch.ones((4,), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": torch.ones((8, 32), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.e_score_correction_bias": torch.ones((8,), dtype=torch.float32),
    }
    mt_dir = _save_indexed(tmp_path / "mimo_tgt", mt_src)

    class _MiMoHarness(mimo_weights.MiMoWeightLoader):
        def __init__(self, manifest):
            DirectWeightLoader.__init__(self, manifest, device)
            self.config = SimpleNamespace(
                text={"hidden_size": 32, "moe_intermediate_size": 32, "n_routed_experts": 8, "moe_layer_freq": [1]},
                attention=lambda layer: SimpleNamespace(heads=4, value_dim=8, sinks=True),
            )
            self.shard = _shard(0, 1)

        _selected_names = DirectWeightLoader._selected_names

        def load_qkv(self, layer):
            return "qkv"

        def load_linear(self, prefix, **kw):
            return ("linear", prefix)

        def load_fp4_experts(self, names, **kw):
            return ("experts", len(names))

    flushes = 0
    with _MiMoHarness(inspect_indexed_checkpoint(mt_dir)) as loader:
        ml0 = loader.load_layer(0)
    torch.cuda.synchronize(device)
    assert flushes == 1
    assert ml0.sink.dtype == torch.float32
    assert torch.equal(ml0.router.cpu(), mt_src["model.layers.0.mlp.gate.weight"])
