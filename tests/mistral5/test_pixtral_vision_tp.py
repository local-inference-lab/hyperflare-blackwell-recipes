# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel sharding tests for the Mistral 5 Pixtral vision encoder."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.parallel import TensorParallelShard
import hyperflare_recipes.recipes.mistral5.vision as vision_mod
from hyperflare_recipes.recipes.mistral5.vision import (
    PixtralVisionSpec,
    PixtralVisionWeights,
    PreparedPixtralVisionEncoder,
    ReferencePixtralVisionModel,
    VISION_IMAGE_TOKEN_ID,
    VisionMetadata,
    VisionScratch,
    build_pixtral_rotary_cache,
    pack_pixtral_image_patches,
)
from hyperflare_recipes.recipes.mistral5.vision_state import PreparedVisionGeneration, VisionInputs

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1",
)

# Exact persistent BF16 weight byte counts for the 30-layer Mistral 5 Pixtral vision spec:
# - Replicated tensors (patch_conv, ln_pre, 30x attention_norm + ffn_norm,
#   pre_mm_projector_norm, patch_merger, adapter_w_in, adapter_w_out): 67,674,112 bytes.
# - Sharded 30-layer attention (qkv, wo) + SwiGLU MLP (gate_up, down): 3,271,557,120 bytes / world_size.
REPLICATED_VISION_BYTES = 67_674_112
SHARDED_VISION_BYTES_TP1 = 3_271_557_120
EXPECTED_VISION_BYTES_BY_TP = {
    1: REPLICATED_VISION_BYTES + SHARDED_VISION_BYTES_TP1,
    2: REPLICATED_VISION_BYTES + SHARDED_VISION_BYTES_TP1 // 2,
    4: REPLICATED_VISION_BYTES + SHARDED_VISION_BYTES_TP1 // 4,
    8: REPLICATED_VISION_BYTES + SHARDED_VISION_BYTES_TP1 // 8,
}


def _cosine_and_diffs(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float, float]:
    a = actual.float()
    b = expected.float()
    diff = (a - b).abs()
    cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())
    rel_l2 = float((a - b).norm().item() / max(b.norm().item(), 1e-12))
    return cos, rel_l2, float(diff.max().item()), float(diff.mean().item())


def _synthetic_vision_weights(
    spec: PixtralVisionSpec,
    *,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Generate deterministic BF16 Pixtral vision weights with realistic fan-in scaling."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = spec.hidden_size
    inter = spec.intermediate_size
    m2 = spec.patches_per_feature
    target = torch.device(device)

    def linear_weight(out_dim: int, in_dim: int) -> torch.Tensor:
        scale = 0.5 / (in_dim ** 0.5)
        return (torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float32) * scale).to(
            device=target, dtype=torch.bfloat16
        )

    def norm_weight(dim: int) -> torch.Tensor:
        return (1.0 + 0.05 * torch.randn((dim,), generator=gen, dtype=torch.float32)).to(
            device=target, dtype=torch.bfloat16
        )

    raw: dict[str, torch.Tensor] = {
        "vision_encoder.patch_conv.weight": (
            torch.randn(
                (h, spec.num_channels, spec.patch_size, spec.patch_size),
                generator=gen,
                dtype=torch.float32,
            )
            * (0.5 / (spec.patch_features ** 0.5))
        ).to(device=target, dtype=torch.bfloat16),
        "vision_encoder.ln_pre.weight": norm_weight(h),
        "pre_mm_projector_norm.weight": norm_weight(h),
        "patch_merger.merging_layer.weight": linear_weight(h, h * m2),
        "vision_language_adapter.w_in.weight": linear_weight(spec.text_hidden_size, h),
        "vision_language_adapter.w_out.weight": linear_weight(spec.text_hidden_size, spec.text_hidden_size),
    }
    for idx in range(spec.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{idx}"
        raw[f"{p}.attention_norm.weight"] = norm_weight(h)
        raw[f"{p}.attention.wq.weight"] = linear_weight(h, h)
        raw[f"{p}.attention.wk.weight"] = linear_weight(h, h)
        raw[f"{p}.attention.wv.weight"] = linear_weight(h, h)
        raw[f"{p}.attention.wo.weight"] = linear_weight(h, h)
        raw[f"{p}.ffn_norm.weight"] = norm_weight(h)
        raw[f"{p}.feed_forward.w1.weight"] = linear_weight(inter, h)
        raw[f"{p}.feed_forward.w2.weight"] = linear_weight(h, inter)
        raw[f"{p}.feed_forward.w3.weight"] = linear_weight(inter, h)
    return raw


def _zero_reader_for_spec(spec: PixtralVisionSpec):
    """Return a name -> zero-tensor reader sharing one CPU tensor per unique shape."""
    h = spec.hidden_size
    inter = spec.intermediate_size
    m2 = spec.patches_per_feature
    cache: dict[tuple[int, ...], torch.Tensor] = {}

    def get(shape: tuple[int, ...]) -> torch.Tensor:
        tensor = cache.get(shape)
        if tensor is None:
            tensor = torch.zeros(shape, dtype=torch.bfloat16)
            cache[shape] = tensor
        return tensor

    def read(name: str) -> torch.Tensor:
        if name == "vision_encoder.patch_conv.weight":
            return get((h, spec.num_channels, spec.patch_size, spec.patch_size))
        if name in ("vision_encoder.ln_pre.weight", "pre_mm_projector_norm.weight") or name.endswith(
            (".attention_norm.weight", ".ffn_norm.weight")
        ):
            return get((h,))
        if name == "patch_merger.merging_layer.weight":
            return get((h, h * m2))
        if name == "vision_language_adapter.w_in.weight":
            return get((spec.text_hidden_size, h))
        if name == "vision_language_adapter.w_out.weight":
            return get((spec.text_hidden_size, spec.text_hidden_size))
        if name.endswith((".wq.weight", ".wk.weight", ".wv.weight", ".wo.weight")):
            return get((h, h))
        if name.endswith((".w1.weight", ".w3.weight")):
            return get((inter, h))
        if name.endswith(".w2.weight"):
            return get((h, inter))
        raise KeyError(name)

    return read


class _LockstepSumCollective:
    """In-process multi-rank all-reduce synchronizing ``world_size`` threads on one GPU."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._partials: list[torch.Tensor | None] = [None] * world_size
        self._reduced: torch.Tensor | None = None
        self._enter = threading.Barrier(world_size, action=self._sum_partials)
        self._exit = threading.Barrier(world_size)

    def _sum_partials(self) -> None:
        tensors = [t for t in self._partials if t is not None]
        assert len(tensors) == self.world_size
        self._reduced = torch.stack(tensors, dim=0).float().sum(dim=0).to(tensors[0].dtype)

    def rank_collective(self, rank: int):
        def _reduce(source: torch.Tensor) -> torch.Tensor:
            self._partials[rank] = source.clone()
            self._lock.release()
            try:
                self._enter.wait()
                reduced = self._reduced
                assert reduced is not None
                out = reduced.clone()
                self._exit.wait()
            finally:
                self._lock.acquire()
            return out

        return _reduce

    def abort(self) -> None:
        self._enter.abort()
        self._exit.abort()


class _LockstepRankRuntime:
    """Per-rank collective runtime adapter backed by ``_LockstepSumCollective``."""

    def __init__(self, rank: int, lockstep: _LockstepSumCollective) -> None:
        self.rank = rank
        self.world_size = lockstep.world_size
        self._reduce = lockstep.rank_collective(rank)

    def reduce(self, source: torch.Tensor) -> torch.Tensor:
        return self._reduce(source)


class _LockstepPreparedAllReduce:
    """Drop-in ``PreparedAllReduce`` test double verifying shipped runtime wiring."""

    def __init__(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        *,
        runtime: _LockstepRankRuntime,
        coordinator: Any = None,
        session: Any = None,
        name: str = "",
    ) -> None:
        assert isinstance(runtime, _LockstepRankRuntime)
        assert source.shape == output.shape and source.dtype == output.dtype
        self.source = source
        self.output: torch.Tensor | None = output
        self.runtime = runtime
        self.coordinator = coordinator
        self.session = session
        self.name = name
        self.functional_session: Any = None
        self.call_count = 0

    def functional(self, *, session: Any) -> _LockstepPreparedAllReduce:
        self.functional_session = session
        self.output = None
        return self

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        self.call_count += 1
        reduced = self.runtime.reduce(source)
        target = self.output if output is None else output
        if target is not None:
            target.copy_(reduced)
            return target
        return reduced


@dataclass
class _EncoderForward:
    encoder: PreparedPixtralVisionEncoder
    pixels: torch.Tensor
    metadata: VisionMetadata
    output: torch.Tensor

    def __call__(self) -> torch.Tensor:
        self.output.copy_(self.encoder(self.pixels, self.metadata))
        return self.output


# ---------------------------------------------------------------------------
# CPU weight accounting, slicing, metadata, and validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_pixtral_vision_tp_weight_byte_accounting_full_spec_cpu(world_size: int) -> None:
    """Verify exact per-rank persistent weight bytes and tensor shapes for the 30-layer Pixtral spec."""
    spec = PixtralVisionSpec()
    shard = TensorParallelShard(0, world_size)
    weights = PixtralVisionWeights.from_reader(
        _zero_reader_for_spec(spec),
        torch.device("cpu"),
        spec=spec,
        shard=shard,
    )
    assert weights.shard == shard
    assert weights.allocated_bytes == EXPECTED_VISION_BYTES_BY_TP[world_size]
    assert weights.patch_conv.shape == (2048, 588)
    assert weights.ln_pre.shape == (2048,)
    assert weights.pre_mm_projector_norm.shape == (2048,)
    assert weights.patch_merger.shape == (2048, 8192)
    assert weights.adapter_w_in.shape == (3072, 2048)
    assert weights.adapter_w_out.shape == (3072, 3072)

    local_h = 2048 // world_size
    local_inter = 6144 // world_size
    assert len(weights.layers) == 30
    for layer in weights.layers:
        assert layer.attention_norm.shape == (2048,)
        assert layer.qkv.shape == (3 * local_h, 2048)
        assert layer.wo.shape == (2048, local_h)
        assert layer.ffn_norm.shape == (2048,)
        assert layer.mlp.gate_up.shape == (2 * local_inter, 2048)
        assert layer.mlp.down.shape == (2048, local_inter)

    if world_size == 2:
        saved = EXPECTED_VISION_BYTES_BY_TP[1] - weights.allocated_bytes
        assert saved == 1_635_778_560  # 1,560.00 MiB / 1.523 GiB per rank (~48.99%)
        assert 0.48 <= saved / EXPECTED_VISION_BYTES_BY_TP[1] <= 0.50
    elif world_size == 4:
        saved = EXPECTED_VISION_BYTES_BY_TP[1] - weights.allocated_bytes
        assert saved == 2_453_667_840  # 2,340.00 MiB / 2.285 GiB per rank (~73.48%)
        assert 0.72 <= saved / EXPECTED_VISION_BYTES_BY_TP[1] <= 0.75


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_pixtral_vision_tp_weight_slicing_metadata_and_direct_loader_cpu(
    monkeypatch,
    world_size: int,
) -> None:
    """Verify exact shard reconstruction, DirectWeightLoader extent slicing, numeric metadata, and @weight_container."""
    from hyperflare_recipes.recipes.mistral5 import vision as vision_mod
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    spec = PixtralVisionSpec(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=2,
        spatial_merge_size=2,
        text_hidden_size=48,
        image_size=8,
        max_image_size=8,
    )
    raw = _synthetic_vision_weights(spec, seed=101, device="cpu")
    recorded: list[int] = []
    monkeypatch.setattr(vision_mod, "record_numeric_tensor", lambda t: recorded.append(id(t)))

    class _StubDirectLoader:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self.device = torch.device("cpu")
            self._sources = tensors
            self.extents: dict[str, Any] = {}

        def load_tensor(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
            assert temporary is True
            self.extents[name] = extent
            tensor = self._sources[name]
            return tensor.clone() if extent is None else tensor[extent].contiguous()

    shards_from_reader: list[PixtralVisionWeights] = []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        recorded.clear()
        w_reader = PixtralVisionWeights.from_reader(raw.__getitem__, torch.device("cpu"), spec=spec, shard=shard)
        expected_tensors = [
            w_reader.patch_conv,
            w_reader.ln_pre,
            w_reader.pre_mm_projector_norm,
            w_reader.patch_merger,
            w_reader.adapter_w_in,
            w_reader.adapter_w_out,
            *(
                t
                for layer in w_reader.layers
                for t in (
                    layer.attention_norm,
                    layer.qkv,
                    layer.wo,
                    layer.ffn_norm,
                    layer.mlp.gate_up,
                    layer.mlp.down,
                )
            ),
        ]
        assert len(recorded) == len(expected_tensors)
        assert set(recorded) == {id(t) for t in expected_tensors}

        # Verify @weight_container exposes every persistent tensor for rebuild manifests.
        declared = declare_weights({"vision": w_reader}, components={"vision": "vision"})
        views = list(declared_views(declared))
        assert len(views) == len(expected_tensors)

        # Verify DirectWeightLoader path passes extent slices for TP > 1 and matches from_reader bit-for-bit.
        stub = _StubDirectLoader(raw)
        w_loader = PixtralVisionWeights.load(stub, spec=spec, shard=shard)
        assert w_loader.allocated_bytes == w_reader.allocated_bytes
        for idx in range(spec.num_hidden_layers):
            p = f"vision_encoder.transformer.layers.{idx}"
            if world_size == 1:
                assert stub.extents[f"{p}.attention.wq.weight"] is None
                assert stub.extents[f"{p}.attention.wo.weight"] is None
                assert stub.extents[f"{p}.feed_forward.w1.weight"] is None
                assert stub.extents[f"{p}.feed_forward.w2.weight"] is None
            else:
                assert stub.extents[f"{p}.attention.wq.weight"] is not None
                assert stub.extents[f"{p}.attention.wo.weight"] is not None
                assert stub.extents[f"{p}.feed_forward.w1.weight"] is not None
                assert stub.extents[f"{p}.feed_forward.w2.weight"] is not None
            torch.testing.assert_close(w_loader.layers[idx].qkv, w_reader.layers[idx].qkv, rtol=0, atol=0)
            torch.testing.assert_close(w_loader.layers[idx].wo, w_reader.layers[idx].wo, rtol=0, atol=0)
            torch.testing.assert_close(
                w_loader.layers[idx].mlp.gate_up, w_reader.layers[idx].mlp.gate_up, rtol=0, atol=0
            )
            torch.testing.assert_close(w_loader.layers[idx].mlp.down, w_reader.layers[idx].mlp.down, rtol=0, atol=0)
        shards_from_reader.append(w_reader)

    # Reconstruct full tensors from sharded ranks and verify bit-for-bit equality with raw weights.
    local_h = spec.hidden_size // world_size
    local_m = spec.intermediate_size // world_size
    for idx in range(spec.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{idx}"
        q_full = torch.cat([w.layers[idx].qkv[:local_h] for w in shards_from_reader], dim=0)
        k_full = torch.cat([w.layers[idx].qkv[local_h : 2 * local_h] for w in shards_from_reader], dim=0)
        v_full = torch.cat([w.layers[idx].qkv[2 * local_h :] for w in shards_from_reader], dim=0)
        wo_full = torch.cat([w.layers[idx].wo for w in shards_from_reader], dim=1)
        w1_full = torch.cat([w.layers[idx].mlp.gate_up[:local_m] for w in shards_from_reader], dim=0)
        w3_full = torch.cat([w.layers[idx].mlp.gate_up[local_m:] for w in shards_from_reader], dim=0)
        w2_full = torch.cat([w.layers[idx].mlp.down for w in shards_from_reader], dim=1)
        torch.testing.assert_close(q_full, raw[f"{p}.attention.wq.weight"], rtol=0, atol=0)
        torch.testing.assert_close(k_full, raw[f"{p}.attention.wk.weight"], rtol=0, atol=0)
        torch.testing.assert_close(v_full, raw[f"{p}.attention.wv.weight"], rtol=0, atol=0)
        torch.testing.assert_close(wo_full, raw[f"{p}.attention.wo.weight"], rtol=0, atol=0)
        torch.testing.assert_close(w1_full, raw[f"{p}.feed_forward.w1.weight"], rtol=0, atol=0)
        torch.testing.assert_close(w3_full, raw[f"{p}.feed_forward.w3.weight"], rtol=0, atol=0)
        torch.testing.assert_close(w2_full, raw[f"{p}.feed_forward.w2.weight"], rtol=0, atol=0)


def test_pixtral_vision_tp_scratch_and_validation_errors_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VisionScratch TP shapes, zero extra buffers on TP1, and strict contract rejections."""
    spec = PixtralVisionSpec()

    # TP1 leaves scratch completely unchanged (no reduced buffer).
    s1 = VisionScratch.allocate(256, "cpu", spec=spec)
    assert s1.world_size == 1
    assert s1.reduced is None
    assert s1.num_heads == 16
    assert s1.qkv.shape == (256, 6144)
    assert s1.attention.shape == (256, 2048)
    assert s1.mlp.intermediate.shape == (256, 6144)
    assert s1.rows(64).reduced is None

    # TP2, TP4, and TP8 shard qkv, attention, and MLP scratch and allocate reduced buffer.
    for ws in (2, 4, 8):
        s = VisionScratch.allocate(256, "cpu", spec=spec, shard=TensorParallelShard(0, ws))
        assert s.world_size == ws
        assert s.num_heads == 16 // ws
        assert s.qkv.shape == (256, 3 * (2048 // ws))
        assert s.query.shape == (256, 16 // ws, 128)
        assert s.attention.shape == (256, 2048 // ws)
        assert s.mlp.gate_up.shape == (256, 2 * (6144 // ws))
        assert s.mlp.intermediate.shape == (256, 6144 // ws)
        assert s.mlp.output.shape == (256, 2048)
        assert s.reduced is not None and s.reduced.shape == (256, 2048)
        sub = s.rows(64)
        assert sub.world_size == ws
        assert sub.reduced is not None and sub.reduced.shape == (64, 2048)

    # Non-divisible head count or intermediate size raises ValueError.
    with pytest.raises(ValueError, match="num_attention_heads"):
        VisionScratch.allocate(64, "cpu", spec=spec, shard=TensorParallelShard(0, 3))
    bad_inter_spec = PixtralVisionSpec(
        hidden_size=64,
        intermediate_size=102,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=2,
        spatial_merge_size=2,
        text_hidden_size=32,
        image_size=8,
        max_image_size=8,
    )
    with pytest.raises(ValueError, match="intermediate_size"):
        VisionScratch.allocate(16, "cpu", spec=bad_inter_spec, shard=TensorParallelShard(0, 4))

    # Encoder validation checks (rejected before any CUDA operator declaration).
    tiny_spec = PixtralVisionSpec(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=2,
        spatial_merge_size=2,
        text_hidden_size=32,
        image_size=8,
        max_image_size=8,
    )
    raw = _synthetic_vision_weights(tiny_spec, seed=7, device="cpu")
    w1 = PixtralVisionWeights.from_reader(raw.__getitem__, "cpu", spec=tiny_spec)
    w2 = PixtralVisionWeights.from_reader(raw.__getitem__, "cpu", spec=tiny_spec, shard=TensorParallelShard(0, 2))
    meta = VisionMetadata.allocate(16, 1, "cpu")
    s1_tiny = VisionScratch.allocate(16, "cpu", spec=tiny_spec)
    s2_tiny = VisionScratch.allocate(16, "cpu", spec=tiny_spec, shard=TensorParallelShard(0, 2))

    rt2 = SimpleNamespace(world_size=2)
    with pytest.raises(ValueError, match="requires a collective runtime"):
        PreparedPixtralVisionEncoder(w2, s2_tiny, meta, session=None)
    with pytest.raises(ValueError, match="does not match weights partition"):
        PreparedPixtralVisionEncoder(w2, s1_tiny, meta, session=None, runtime=rt2)
    with pytest.raises(TypeError):
        PreparedPixtralVisionEncoder(w2, s2_tiny, meta, session=None, collective=lambda x: x)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="multi-rank collective runtime"):
        PreparedPixtralVisionEncoder(w1, s1_tiny, meta, session=None, runtime=rt2)
    with pytest.raises(ValueError, match="runtime world_size"):
        PreparedPixtralVisionEncoder(
            w2, s2_tiny, meta, session=None, runtime=SimpleNamespace(world_size=4)
        )

    # Verify TP>1 routes runtime + coordinator through PreparedAllReduce with scratch.projected/reduced.
    sentinel_session = object()
    sentinel_coord = object()
    captured: dict[str, Any] = {}

    class _StopAfterAllReduce(RuntimeError):
        pass

    def _recording_all_reduce(
        source: torch.Tensor,
        output: torch.Tensor,
        *,
        runtime: Any = None,
        coordinator: Any = None,
        session: Any = None,
        name: str = "",
    ) -> Any:
        captured.update(
            source=source,
            output=output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name,
        )
        raise _StopAfterAllReduce()

    monkeypatch.setattr(vision_mod, "PreparedAllReduce", _recording_all_reduce)
    with pytest.raises(_StopAfterAllReduce):
        PreparedPixtralVisionEncoder(
            w2,
            s2_tiny,
            meta,
            session=sentinel_session,
            name="vision_tp2_check",
            runtime=rt2,
            coordinator=sentinel_coord,
        )
    assert captured["source"] is s2_tiny.projected
    assert captured["output"] is s2_tiny.reduced
    assert captured["runtime"] is rt2
    assert captured["coordinator"] is sentinel_coord
    assert captured["session"] is sentinel_session
    assert captured["name"] == "vision_tp2_check.reduce"


# ---------------------------------------------------------------------------
# GPU numerical parity, VRAM measurement, and CUDA graph capture/replay tests
# ---------------------------------------------------------------------------


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(("height", "width", "capacity"), [(224, 224, 256), (168, 224, 256)])
def test_pixtral_vision_tp_exact_parity_vs_tp1_and_reference_cuda(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    height: int,
    width: int,
    capacity: int,
) -> None:
    """Verify simulated TP2/TP4 lockstep Pixtral encoder matches TP1 and pure PyTorch reference."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", 0)
    # Full Pixtral width (2048 hidden, 6144 intermediate, 16 heads, 128 head_dim) with 4 layers.
    spec = PixtralVisionSpec(num_hidden_layers=4)
    raw = _synthetic_vision_weights(spec, seed=4242 + world_size, device=device)
    reference = ReferencePixtralVisionModel(spec, raw, device)
    rotary_cache = build_pixtral_rotary_cache(spec, device)

    gen = torch.Generator(device=device).manual_seed(height * 17 + width)
    img = torch.randn((3, height, width), dtype=torch.float32, device=device, generator=gen).clamp(-2.0, 2.0)
    ref_out = reference.forward([img], use_eager_attention=True)

    pixels, positions = pack_pixtral_image_patches(img)
    n_patches = pixels.shape[0]
    n_merged = n_patches // 4
    pix_buf = torch.zeros((capacity, spec.patch_features), dtype=torch.float32, device=device)
    pix_buf[:n_patches].copy_(pixels)
    meta = VisionMetadata.allocate(capacity, 1, device)
    meta.position_ids[:n_patches].copy_(positions)
    meta.cu_seqlens[1] = n_patches
    meta.num_patches.fill_(n_patches)

    # TP1 baseline (verify reduce is None and reduced scratch is None).
    w_tp1 = PixtralVisionWeights.from_reader(raw.__getitem__, device, spec=spec)
    scratch_tp1 = VisionScratch.allocate(capacity, device, spec=spec)
    assert scratch_tp1.reduced is None
    prep_meta_tp1 = VisionMetadata.allocate(capacity, 1, device)
    arena_tp1 = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        enc_tp1 = PreparedPixtralVisionEncoder(
            w_tp1,
            scratch_tp1,
            prep_meta_tp1,
            session=session,
            name="vision_tp1",
            attention_workspace=arena_tp1,
            rotary_cache=rotary_cache,
        ).functional(session=session)
        assert enc_tp1.reduce is None
        arena_tp1.finalize()
        session.freeze()
        tp1_stages = enc_tp1.forward_stages(pix_buf, meta)
        tp1_out = enc_tp1(pix_buf, meta)
    torch.testing.assert_close(tp1_out, tp1_stages["output"], rtol=0, atol=0)
    assert torch.count_nonzero(tp1_out[n_merged:]) == 0

    # Simulated TP{world_size}: load rank 0..W-1 shards and route through shipped runtime -> PreparedAllReduce wiring.
    lockstep = _LockstepSumCollective(world_size)
    sentinel_coord = object()
    monkeypatch.setattr(vision_mod, "PreparedAllReduce", _LockstepPreparedAllReduce)
    encoders: list[PreparedPixtralVisionEncoder] = []
    arenas: list[ScratchArena] = []
    sessions: list[PreparationSession] = []
    try:
        for rank in range(world_size):
            shard = TensorParallelShard(rank, world_size)
            w_r = PixtralVisionWeights.from_reader(raw.__getitem__, device, spec=spec, shard=shard)
            s_r = VisionScratch.allocate(capacity, device, spec=spec, shard=shard)
            pm_r = VisionMetadata.allocate(capacity, 1, device)
            ar_r = ScratchArena(device)
            sess_r = PreparationSession(device=device, autotune=False, compile_workers=0)
            sess_r.__enter__()
            rank_rt = _LockstepRankRuntime(rank, lockstep)
            enc_r = PreparedPixtralVisionEncoder(
                w_r,
                s_r,
                pm_r,
                session=sess_r,
                name=f"vision_tp{world_size}_r{rank}",
                attention_workspace=ar_r,
                rotary_cache=rotary_cache,
                runtime=rank_rt,
                coordinator=sentinel_coord,
            ).functional(session=sess_r)
            assert isinstance(enc_r.reduce, _LockstepPreparedAllReduce)
            assert enc_r.reduce.source is s_r.projected
            assert enc_r.reduce.runtime is rank_rt
            assert enc_r.reduce.coordinator is sentinel_coord
            assert enc_r.reduce.session is sess_r
            assert enc_r.reduce.functional_session is sess_r
            assert enc_r.reduce.name == f"vision_tp{world_size}_r{rank}.reduce"
            ar_r.finalize()
            sess_r.freeze()
            encoders.append(enc_r)
            arenas.append(ar_r)
            sessions.append(sess_r)

        outputs: list[torch.Tensor | None] = [None] * world_size
        stages_out: list[dict[str, torch.Tensor] | None] = [None] * world_size
        errors: list[BaseException] = []

        def run_rank(r: int) -> None:
            torch.cuda.set_device(device)
            try:
                with lockstep._lock:
                    outputs[r] = encoders[r](pix_buf, meta).clone()
                    stages_out[r] = encoders[r].forward_stages(pix_buf, meta)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                lockstep.abort()

        threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        for enc_r in encoders:
            # Each forward (__call__ + forward_stages) runs 2 all-reduces per block (wo + mlp).
            assert enc_r.reduce.call_count == 4 * spec.num_hidden_layers
    finally:
        for sess_r in sessions:
            sess_r.__exit__(None, None, None)

    # All TP ranks must produce bit-identical outputs and zero inactive tails.
    tp_out = outputs[0]
    assert tp_out is not None
    assert torch.count_nonzero(tp_out[n_merged:]) == 0
    for r in range(1, world_size):
        assert outputs[r] is not None
        torch.testing.assert_close(outputs[r], tp_out, rtol=0, atol=0)

    # Verify per-layer parity between TP{world_size} and unsharded TP1.
    assert stages_out[0] is not None
    for idx in range(spec.num_hidden_layers):
        cos_l, rel_l, max_l, _ = _cosine_and_diffs(
            stages_out[0][f"layer.{idx}"][:n_patches],
            tp1_stages[f"layer.{idx}"][:n_patches],
        )
        assert cos_l > 0.99995 and rel_l < 0.01, (idx, cos_l, rel_l, max_l)

    # End-to-end parity against unsharded TP1 PreparedPixtralVisionEncoder and pure PyTorch ReferencePixtralVisionModel.
    cos_tp1, rel_tp1, max_tp1, mean_tp1 = _cosine_and_diffs(tp_out[:n_merged], tp1_out[:n_merged])
    assert cos_tp1 > 0.9999 and rel_tp1 < 0.015, (cos_tp1, rel_tp1, max_tp1, mean_tp1)
    torch.testing.assert_close(tp_out[:n_merged], tp1_out[:n_merged], rtol=2e-2, atol=2e-2)

    cos_ref, rel_ref, max_ref, mean_ref = _cosine_and_diffs(tp_out[:n_merged], ref_out)
    assert cos_ref > 0.9999 and rel_ref < 0.015, (cos_ref, rel_ref, max_ref, mean_ref)
    torch.testing.assert_close(tp_out[:n_merged], ref_out, rtol=2e-2, atol=2e-2)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("world_size", [1, 2])
def test_pixtral_vision_tp_cudagraph_capture_replay_and_poisoning_cuda(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    """Verify compiled/AOT CUDA graph capture, 0-alloc replay, NaN overwrite, and scratch poisoning for TP1 and TP2."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", 0)
    spec = PixtralVisionSpec(num_hidden_layers=2)
    raw = _synthetic_vision_weights(spec, seed=9001 + world_size, device=device)
    shard = TensorParallelShard(0, world_size)
    weights = PixtralVisionWeights.from_reader(raw.__getitem__, device, spec=spec, shard=shard)
    rotary_cache = build_pixtral_rotary_cache(spec, device)
    capacity = 256
    height, width = 224, 224

    gen = torch.Generator(device=device).manual_seed(77)
    img = torch.randn((3, height, width), dtype=torch.float32, device=device, generator=gen).clamp(-2.0, 2.0)
    pixels, positions = pack_pixtral_image_patches(img)
    n_patches = pixels.shape[0]
    n_merged = n_patches // 4

    # 1. compile_forward + CUDAGraph capture/replay with 0 allocations, NaN output prefill, and arena poisoning.
    scratch = VisionScratch.allocate(capacity, device, spec=spec, shard=shard)
    prep_meta = VisionMetadata.allocate(capacity, 1, device)
    arena = ScratchArena(device)
    sentinel_rt = SimpleNamespace(world_size=world_size) if world_size > 1 else None
    sentinel_coord = object() if world_size > 1 else None
    recorded_reduces: list[dict[str, Any]] = []

    def _adapter_all_reduce(
        source: torch.Tensor,
        output: torch.Tensor,
        *,
        runtime: Any = None,
        coordinator: Any = None,
        session: Any = None,
        name: str = "",
    ) -> PreparedAllReduce:
        recorded_reduces.append(
            {
                "source": source,
                "output": output,
                "runtime": runtime,
                "coordinator": coordinator,
                "session": session,
                "name": name,
            }
        )
        return PreparedAllReduce(
            source,
            output,
            runtime=None,
            coordinator=None,
            session=session,
            name=name,
        )

    monkeypatch.setattr(vision_mod, "PreparedAllReduce", _adapter_all_reduce)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder = PreparedPixtralVisionEncoder(
            weights,
            scratch,
            prep_meta,
            session=session,
            name=f"vision_cg_tp{world_size}",
            attention_workspace=arena,
            rotary_cache=rotary_cache,
            runtime=sentinel_rt,
            coordinator=sentinel_coord,
        ).functional(session=session)
        assert (encoder.reduce is None) == (world_size == 1)
        if world_size > 1:
            assert len(recorded_reduces) == 1
            assert recorded_reduces[0]["source"] is scratch.projected
            assert recorded_reduces[0]["output"] is scratch.reduced
            assert recorded_reduces[0]["runtime"] is sentinel_rt
            assert recorded_reduces[0]["coordinator"] is sentinel_coord
            assert recorded_reduces[0]["session"] is session
            assert recorded_reduces[0]["name"] == f"vision_cg_tp{world_size}.reduce"
            assert isinstance(encoder.reduce, PreparedAllReduce)
            assert encoder.reduce.output is None
        else:
            assert not recorded_reduces
        arena.finalize()
        session.freeze()

        pix_buf = torch.zeros((capacity, spec.patch_features), dtype=torch.float32, device=device)
        meta = VisionMetadata.allocate(capacity, 1, device)
        out_buf = torch.empty((capacity // 4, spec.text_hidden_size), dtype=torch.bfloat16, device=device)
        forward = _EncoderForward(encoder, pix_buf, meta, out_buf)
        compiled = compile_forward(forward)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            compiled()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            compiled()

        stream.synchronize()
        try:
            # Fill inactive pixel rows with non-zero values to verify cu_seqlens padding isolation.
            pix_buf.fill_(7.0)
            pix_buf[:n_patches].copy_(pixels)
            meta.position_ids.zero_()
            meta.position_ids[:n_patches].copy_(positions)
            meta.cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            meta.num_patches.fill_(n_patches)
            eager_out = encoder(pix_buf, meta).clone()

            # NaN-prefill output and poison disposable scratch arena before graph replay.
            out_buf.fill_(float("nan"))
            arena.tensor.fill_(0xFF)
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before
            assert torch.isfinite(out_buf).all()
            torch.testing.assert_close(out_buf, eager_out, rtol=0, atol=0)
            assert torch.count_nonzero(out_buf[n_merged:]) == 0
        finally:
            graph.reset()

    # 2. PreparedVisionGeneration AOT + CUDAGraph publication and stale-generation safety.
    scratch_gen = VisionScratch.allocate(capacity, device, spec=spec, shard=shard)
    prep_meta_gen = VisionMetadata.allocate(capacity, 1, device)
    arena_gen = ScratchArena(device)
    inputs = VisionInputs.allocate(device, max_patches=capacity)
    requests = DeviceRequestState.allocate(device, vocab_size=262144, capacity=2)
    batch = BatchInputs.allocate(4, 1, device, capacity=2)
    prefill = PrefillVisionInputs.allocate(4, device)
    state = VisionState(
        batch,
        prefill,
        requests,
        image_token=VISION_IMAGE_TOKEN_ID,
        features=256,
        hidden=spec.text_hidden_size,
        image_slots=1,
    )
    completion_out = CompletionOutputs.allocate((2, 2, 32), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    requests.generation[1] = 5
    requests.status[1] = 1
    inputs.vision_slot.fill_(1)
    inputs.vision_generation.fill_(5)
    state.feature_slot.zero_()

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder_gen = PreparedPixtralVisionEncoder(
            weights,
            scratch_gen,
            prep_meta_gen,
            session=session,
            name=f"vision_gen_tp{world_size}",
            attention_workspace=arena_gen,
            rotary_cache=rotary_cache,
            runtime=sentinel_rt,
            coordinator=sentinel_coord,
        ).functional(session=session)
        if world_size > 1:
            assert len(recorded_reduces) == 2
            assert recorded_reduces[1]["source"] is scratch_gen.projected
            assert recorded_reduces[1]["output"] is scratch_gen.reduced
            assert recorded_reduces[1]["runtime"] is sentinel_rt
            assert recorded_reduces[1]["coordinator"] is sentinel_coord
            assert recorded_reduces[1]["session"] is session
            assert recorded_reduces[1]["name"] == f"vision_gen_tp{world_size}.reduce"
            assert isinstance(encoder_gen.reduce, PreparedAllReduce)
            assert encoder_gen.reduce.output is None
        arena_gen.finalize()
        session.freeze()

        op = PreparedVisionGeneration(encoder_gen, inputs, state, completion_out, frame, sequence)
        artifact = aot_forward(op)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            artifact(op)
        stream.synchronize()
        requests.status[1] = 1
        requests.error_code.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            artifact(op)

        try:
            inputs.vision_pixel_values.zero_()
            inputs.vision_pixel_values[:n_patches].copy_(pixels)
            inputs.vision_position_ids.zero_()
            inputs.vision_position_ids[:n_patches].copy_(positions)
            inputs.vision_cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            inputs.vision_num_patches.fill_(n_patches)
            inputs.vision_feature_offset.zero_()
            state.arena.fill_(float("nan"))

            # Expected eager output for the rank shard.
            meta_check = VisionMetadata.allocate(capacity, 1, device)
            meta_check.position_ids[:n_patches].copy_(positions)
            meta_check.cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            meta_check.num_patches.fill_(n_patches)
            expected = encoder_gen(inputs.vision_pixel_values[:capacity], meta_check)[:n_merged].clone()

            arena_gen.tensor.fill_(0xFF)
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before
            assert requests.error_code[1].item() == 0
            assert state.count[1].item() == n_merged
            torch.testing.assert_close(state.arena[0, :n_merged], expected, rtol=0, atol=0)
            assert torch.isnan(state.arena[0, n_merged:]).all()

            # Stale generation upload runs collectives cleanly without mutating arena.
            before_arena = state.arena.clone()
            requests.generation[1] = 6
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert state.count[1].item() == n_merged
            torch.testing.assert_close(state.arena, before_arena, rtol=0, atol=0, equal_nan=True)
        finally:
            graph.reset()


@CUDA
@torch.no_grad()
def test_pixtral_vision_tp_full_30_layer_cuda_vram_savings() -> None:
    """Measure exact CUDA persistent weight bytes for full 30-layer Pixtral across TP1, TP2, and TP4."""
    device = torch.device("cuda", 0)
    spec = PixtralVisionSpec()
    reader = _zero_reader_for_spec(spec)
    measured: dict[int, int] = {}
    for ws in (1, 2, 4):
        torch.cuda.empty_cache()
        weights = PixtralVisionWeights.from_reader(reader, device, spec=spec, shard=TensorParallelShard(0, ws))
        measured[ws] = weights.allocated_bytes
        del weights
        torch.cuda.empty_cache()

    for ws in (1, 2, 4):
        assert measured[ws] == EXPECTED_VISION_BYTES_BY_TP[ws], (ws, measured[ws], EXPECTED_VISION_BYTES_BY_TP[ws])
    assert measured[1] - measured[2] == 1_635_778_560
    assert measured[1] - measured[4] == 2_453_667_840


def test_recipe_rank_costs_match_tp_sharded_vision_bytes():
    """Verify Mistral 5 declared RankCosts.vision_bytes matches exact TP-sharded bytes."""
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    for world_size in (1, 2, 4):
        expected = EXPECTED_VISION_BYTES_BY_TP[world_size]
        assert RECIPE.ranks[world_size].vision_bytes == expected
        assert RECIPE.plain_ranks[world_size].vision_bytes == expected
