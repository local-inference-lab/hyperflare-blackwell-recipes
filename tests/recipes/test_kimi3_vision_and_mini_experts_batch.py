# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and field-parity tests for Kimi3 VisionWeights and Inkling2 Mini experts."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.inkling2 import mini_experts
from hyperflare_recipes.recipes.kimi3 import vision as kimi3_vision

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _kimi_shard(rank: int, world_size: int):
    def partition(width: int, alignment: int = 1) -> tuple[int, int]:
        step = width // world_size
        assert step % alignment == 0
        return rank * step, (rank + 1) * step

    return SimpleNamespace(rank=rank, world_size=world_size, partition=partition)


def _kimi_vision_sources(blocks: int = 3, *, seed: int = 8701) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "vision_tower.patch_embed.proj.weight": bf16((1024, 3, 14, 14)),
        "vision_tower.patch_embed.pos_emb.weight": bf16((16, 1024)),
        "vision_tower.encoder.final_layernorm.weight": bf16((1024,)),
        "mm_projector.post_norm.weight": bf16((1024,)),
        "mm_projector.proj.0.weight": bf16((4096, 1024)),
        "mm_projector.proj.2.weight": bf16((1024, 4096)),
    }
    for i in range(blocks):
        p = f"vision_tower.encoder.blocks.{i}"
        tensors[p + ".norm0.weight"] = bf16((1024,))
        tensors[p + ".norm1.weight"] = bf16((1024,))
        tensors[p + ".wqkv.weight"] = bf16((3 * 12 * 128, 1024))
        tensors[p + ".wo.weight"] = bf16((1024, 12 * 128))
        tensors[p + ".mlp.fc0.weight"] = bf16((4096, 1024))
        tensors[p + ".mlp.fc1.weight"] = bf16((1024, 4096))
    return tensors


def _mini_expert_precision(layer: int, fmt: str) -> dict:
    prefix = f"model.llm.layers.{layer}.mlp.experts."
    req = (
        dict(
            amax_type="per_token",
            block_size=16,
            format="nvfp4_e2m1",
            rounding="nearest",
            scale_dtype="float8_e4m3fn",
            scale_selection_rule="fouroversix_mae",
        )
        if fmt == "nvfp4"
        else dict(
            block_size=32,
            format="mxfp8_e4m3",
            rounding="nearest",
            scale_dtype="ue8m0",
        )
    )
    return {
        "model": {
            "parameter_groups": [
                {
                    "tensors": [prefix + "w13_weight", prefix + "w2_weight"],
                    "compute_dtype": fmt,
                    "required_activation_quantization": req,
                }
            ]
        }
    }


def _mini_expert_sources(
    layer: int, fmt: str, *, experts: int = 4, hidden: int = 64, inter: int = 32, seed: int = 8801
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    prefix = f"model.llm.layers.{layer}.mlp.experts."
    pack, block = (2, 16) if fmt == "nvfp4" else (1, 32)
    w_dtype = torch.uint8 if fmt == "nvfp4" else torch.float8_e4m3fn
    s_dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
    tensors: dict[str, torch.Tensor] = {}
    for proj, n, k in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
        if w_dtype == torch.uint8:
            tensors[prefix + proj + "_weight"] = torch.randint(
                0, 256, (experts, n, k // pack), generator=gen, dtype=torch.uint8
            )
        else:
            tensors[prefix + proj + "_weight"] = (
                torch.randn((experts, n, k // pack), generator=gen, dtype=torch.float32) * 0.25
            ).to(torch.float8_e4m3fn)
        if s_dtype == torch.uint8:
            tensors[prefix + proj + "_weight_scale"] = torch.randint(
                120, 135, (experts, n, k // block), generator=gen, dtype=torch.uint8
            )
        else:
            tensors[prefix + proj + "_weight_scale"] = (
                torch.rand((experts, n, k // block), generator=gen, dtype=torch.float32) + 0.1
            ).to(torch.float8_e4m3fn)
        if fmt == "nvfp4":
            tensors[prefix + proj + "_weight_amax"] = (
                torch.rand((experts,), generator=gen, dtype=torch.float32) + 0.5
            )
            tensors[prefix + proj + "_weight_outer_scale_denominator"] = torch.tensor(
                [1.25], dtype=torch.float32
            )
    return tensors


def test_kimi3_vision_tp_and_mxfp8_batches_persistent_and_per_block_linears(monkeypatch):
    """Kimi3 VisionWeights.load batches non-linears into 1 flush and each block's linears into 1 temporary flush."""
    blocks = 3
    sources = _kimi_vision_sources(blocks=blocks)
    calls: list[tuple[int, bool]] = []

    class _RecordingLoader:
        def __init__(self, manifest, device, *, prefixes=(), progress=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _selected_names(self):
            return list(sources)

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("Kimi3 VisionWeights.load must batch via load_tensors")

        def load_tensors(self, names, *, extents=None, temporary=False):
            calls.append((len(names), temporary))
            extents = (None,) * len(names) if extents is None else extents
            out = []
            for name, extent in zip(names, extents, strict=True):
                t = sources[name]
                out.append(t[extent].clone() if extent is not None else t.clone())
            return tuple(out)

    monkeypatch.setattr(kimi3_vision, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(kimi3_vision, "persistent_copy", lambda t: t.clone())

    # Active TP8 rank (rank 1 -> heads 2..4, mlp 512..1024): 1 persistent + 1 projector batch + 3 block batches = 5 calls.
    loaded = kimi3_vision.VisionWeights.load(
        None, "cpu", shard=_kimi_shard(1, 8), tp_enabled=True, online_mxfp8=False
    )
    assert calls == [(4 + 2 * blocks, False), (2, True)] + [(4, True)] * blocks
    assert loaded.tp_size == 8 and loaded.local_heads == 2
    for i in range(blocks):
        p = f"vision_tower.encoder.blocks.{i}"
        exp_wqkv = (
            sources[p + ".wqkv.weight"]
            .view(3, 12, 128, 1024)[:, 2:4, :, :]
            .reshape(3 * 2 * 128, 1024)
        )
        exp_wo = sources[p + ".wo.weight"][:, 2 * 128 : 4 * 128]
        assert torch.equal(loaded.tensors[p + ".wqkv.weight"], exp_wqkv)
        assert torch.equal(loaded.tensors[p + ".wo.weight"], exp_wo)
        assert torch.equal(loaded.tensors[p + ".mlp.fc0.weight"], sources[p + ".mlp.fc0.weight"][512:1024, :])
        assert torch.equal(loaded.tensors[p + ".mlp.fc1.weight"], sources[p + ".mlp.fc1.weight"][:, 512:1024])
        assert torch.equal(loaded.tensors[p + ".norm0.weight"], sources[p + ".norm0.weight"])
    assert torch.equal(loaded.tensors["mm_projector.proj.0.weight"], sources["mm_projector.proj.0.weight"][512:1024, :])
    assert torch.equal(loaded.tensors["mm_projector.proj.2.weight"], sources["mm_projector.proj.2.weight"][:, 512:1024])

    # Zero-padded TP16 rank (rank 12 -> h0=12 >= 12): wqkv/wo zero-filled without loading from disk (only fc0/fc1 per block).
    calls.clear()
    loaded_pad = kimi3_vision.VisionWeights.load(
        None, "cpu", shard=_kimi_shard(12, 16), tp_enabled=True, online_mxfp8=False
    )
    assert calls == [(4 + 2 * blocks, False), (2, True)] + [(2, True)] * blocks
    assert torch.count_nonzero(loaded_pad.tensors["vision_tower.encoder.blocks.0.wqkv.weight"]) == 0
    assert torch.count_nonzero(loaded_pad.tensors["vision_tower.encoder.blocks.0.wo.weight"]) == 0


def test_mini_experts_load_batches_flushes_nvfp4_and_mxfp8(monkeypatch):
    """Inkling2 Mini load_experts batches all 8 NVFP4 dense or 4 MXFP8 tensors into 1 flush (2 under CSF)."""
    experts, hidden, inter = 4, 64, 32
    shard = SimpleNamespace(world_size=1)

    def _make_loader(layer: int, fmt: str, sources: dict[str, torch.Tensor]):
        flushes = 0
        queued: list[tuple[str, bool]] = []

        def _flush():
            nonlocal flushes
            flushes += 1

        def _queue(name, *, dtype=None, extent=None, temporary=False):
            queued.append((name, temporary))
            return sources[name].clone()

        loader = SimpleNamespace(
            device=torch.device("cpu"),
            config=SimpleNamespace(
                quantization=_mini_expert_precision(layer, fmt),
                text=SimpleNamespace(experts=experts, hidden=hidden, intermediate=inter),
            ),
            _session=SimpleNamespace(flush=_flush),
            _require_open=lambda: None,
            _queue_tensor=_queue,
            load_tensor=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected single load_tensor")),
        )
        return loader, lambda: flushes, queued

    monkeypatch.setattr("ignition.preparation.persistent.persistent_copy", lambda t: t.clone())

    # 1. NVFP4 dense -> 1 flush for all 8 tensors.
    nv_sources = _mini_expert_sources(0, "nvfp4")
    loader, get_flushes, queued = _make_loader(0, "nvfp4", nv_sources)
    res_nv = mini_experts.load_experts(loader, 0, shard=shard, scale_compression=None)
    assert get_flushes() == 1 and len(queued) == 8
    assert res_nv.nvfp4 is True
    assert torch.equal(res_nv.w13, nv_sources["model.llm.layers.0.mlp.experts.w13_weight"])
    assert torch.equal(res_nv.s2, nv_sources["model.llm.layers.0.mlp.experts.w2_weight_scale"])
    exp_g13 = torch.stack((
        nv_sources["model.llm.layers.0.mlp.experts.w13_weight_amax"],
        nv_sources["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"].expand(experts),
    ))
    assert torch.equal(res_nv.g13, exp_g13)

    # 2. MXFP8 -> 1 flush for all 4 tensors.
    mx_sources = _mini_expert_sources(1, "mxfp8")
    loader_mx, get_flushes_mx, queued_mx = _make_loader(1, "mxfp8", mx_sources)
    monkeypatch.setattr(
        "b12x.moe.situ_moe.prepare_mxfp8_scale",
        lambda scale, **kw: ("mxfp8_prepared", tuple(scale.shape)),
    )
    res_mx = mini_experts.load_experts(loader_mx, 1, shard=shard, scale_compression=None)
    assert get_flushes_mx() == 1 and len(queued_mx) == 4
    assert res_mx.nvfp4 is False
    assert torch.equal(res_mx.w2, mx_sources["model.llm.layers.1.mlp.experts.w2_weight"])
    assert res_mx.s13_prepared == ("mxfp8_prepared", (experts, 2 * inter, hidden // 32))

    # 3. NVFP4 CSF -> 2 flushes (1 per projection to bound transient dense scale VRAM).
    loader_csf, get_flushes_csf, queued_csf = _make_loader(0, "nvfp4", nv_sources)
    monkeypatch.setattr("b12x.quantization.encode_csf_source", lambda s, quantization: ("csf", s.shape))
    monkeypatch.setattr(
        "b12x.moe.situ_moe.prepare_csf_scales",
        lambda csf: SimpleNamespace(
            fixed=torch.ones(4, dtype=torch.uint8),
            exceptions=torch.zeros(2, dtype=torch.uint8),
            slab_offsets=torch.zeros(2, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        "b12x.moe.situ_moe.PreparedCsfScales",
        lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setattr(mini_experts, "record_numeric_tensor", lambda t: None)
    res_csf = mini_experts.load_experts(loader_csf, 0, shard=shard, scale_compression="csf")
    assert get_flushes_csf() == 2 and len(queued_csf) == 8
    assert res_csf.s13_exc is not None and res_csf.s2_exc is not None
    assert sum(1 for _, temp in queued_csf if temp) == 6  # 2 dense scales + 4 outer scales


@cuda
def test_kimi3_vision_and_mini_experts_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching on CUDA for both paths."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    # 1. Kimi3 VisionWeights.load (TP8) on-disk CUDA parity & flush count.
    blocks = 3
    k_tensors = _kimi_vision_sources(blocks=blocks, seed=8901)
    k_dir = tmp_path / "kimi_vit"
    k_dir.mkdir()
    save_file(k_tensors, str(k_dir / "model-00001-of-00001.safetensors"))
    (k_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(k_tensors)}})
    )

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
    loaded_k = kimi3_vision.VisionWeights.load(
        inspect_indexed_checkpoint(k_dir), device, shard=_kimi_shard(1, 8), tp_enabled=True, online_mxfp8=False
    )
    torch.cuda.synchronize(device)
    # 1 persistent batch + 3 block batches + 1 projector batch = 5 non-empty flushes (down from 24).
    assert flushes == 1 + blocks + 1
    assert torch.equal(
        loaded_k.tensors["vision_tower.encoder.blocks.0.wo.weight"].cpu(),
        k_tensors["vision_tower.encoder.blocks.0.wo.weight"][:, 2 * 128 : 4 * 128],
    )
    assert torch.equal(
        loaded_k.tensors["vision_tower.encoder.blocks.0.mlp.fc0.weight"].cpu(),
        k_tensors["vision_tower.encoder.blocks.0.mlp.fc0.weight"][512:1024, :],
    )
    del loaded_k

    # 2. Inkling2 Mini load_experts (NVFP4 dense) on-disk CUDA parity & flush count (8 -> 1 flush).
    m_tensors = _mini_expert_sources(0, "nvfp4", seed=8951)
    m_dir = tmp_path / "mini_exp"
    m_dir.mkdir()
    save_file(m_tensors, str(m_dir / "model-00001-of-00001.safetensors"))
    (m_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(m_tensors)}})
    )
    flushes = 0
    with DirectWeightLoader(inspect_indexed_checkpoint(m_dir), device) as loader:
        loader.config = SimpleNamespace(
            quantization=_mini_expert_precision(0, "nvfp4"),
            text=SimpleNamespace(experts=4, hidden=64, intermediate=32),
        )
        res = mini_experts.load_experts(loader, 0, shard=SimpleNamespace(world_size=1), scale_compression=None)
    torch.cuda.synchronize(device)
    assert flushes == 1
    assert torch.equal(res.w13.cpu(), m_tensors["model.llm.layers.0.mlp.experts.w13_weight"])
    assert torch.equal(res.s13.cpu(), m_tensors["model.llm.layers.0.mlp.experts.w13_weight_scale"])
    assert torch.equal(res.w2.cpu(), m_tensors["model.llm.layers.0.mlp.experts.w2_weight"])
    assert torch.equal(res.s2.cpu(), m_tensors["model.llm.layers.0.mlp.experts.w2_weight_scale"])
