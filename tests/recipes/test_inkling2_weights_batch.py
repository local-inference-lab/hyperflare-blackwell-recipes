# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and field-parity tests for Inkling 2 and Inkling 2 Mini weight loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.inkling2 import experts as inkling_experts
from hyperflare_recipes.recipes.inkling2 import mini_weights
from hyperflare_recipes.recipes.inkling2 import weights as inkling_weights
from hyperflare_recipes.recipes.inkling2.config import TEXT_PREFIX
from hyperflare_recipes.recipes.inkling2.loop import STREAMS

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _build_layer_sources(
    *,
    index: int,
    local: bool,
    heads: int,
    kv_heads: int,
    head_dim: int,
    conv_width: int,
    hidden: int,
    experts: int,
    gen: torch.Generator,
    router_exact_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    def rand(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(dtype)

    prefix = f"{TEXT_PREFIX}.layers.{index}"
    a = prefix + ".self_attn"
    out = {
        f"{a}.q_l2_clip.scale": rand((heads,)),
        f"{a}.rel_l2_clip.scale": rand((heads,)),
        f"{a}.rel_logits_proj.proj": rand((heads, 8)),
        f"{prefix}.mlp.gate.e_score_correction_bias": rand((experts,), dtype=torch.float32),
        f"{prefix}.post_attention_convolution.conv1d.weight": rand((hidden, 1, conv_width)),
        f"{prefix}.post_mlp_convolution.conv1d.weight": rand((hidden, 1, conv_width)),
        f"{prefix}.post_attention_layernorm.weight": rand((hidden,)),
        f"{prefix}.mlp_input.query": rand((hidden,)),
    }
    if index > 0:
        out[f"{prefix}.attention_input.query"] = rand((hidden,))
    if router_exact_bf16:
        out[f"{prefix}.mlp.gate.weight"] = rand((experts, hidden), dtype=torch.bfloat16).float()
    else:
        out[f"{prefix}.mlp.gate.weight"] = torch.randn((experts, hidden), generator=gen, dtype=torch.float32) * 0.1234567
    if local:
        for n in ("k", "v"):
            out[f"{a}.{n}_sconv.conv1d.weight"] = rand((kv_heads * head_dim, 1, conv_width))
        out[f"{prefix}.input_layernorm.weight"] = rand((hidden,))
    else:
        for n in ("k", "v"):
            out[f"{a}.{n}_sconv.static_weight"] = rand((conv_width, kv_heads * head_dim))
            out[f"{a}.{n}_sconv.weight_proj"] = rand((kv_heads * conv_width, hidden))
        for n in ("q", "k", "v"):
            out[f"{prefix}.{n}_input_layernorm.weight"] = rand((hidden,))
    return out


def test_inkling_weight_loader_batches_layer_and_top_level_flushes(monkeypatch):
    """Verify InklingWeightLoader batches top-level and per-layer non-projection transfers."""
    shard = TensorParallelShard(1, 4)
    heads, kv_heads, head_dim, conv_width, hidden, experts = 8, 4, 16, 4, 32, 8
    q0, q1 = shard.partition(heads)
    k0, k1 = shard.partition(kv_heads)
    key_rows = (k0 * head_dim, k1 * head_dim)
    gen = torch.Generator().manual_seed(7101)

    sources = {}
    sources.update(
        _build_layer_sources(
            index=0, local=True, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            conv_width=conv_width, hidden=hidden, experts=experts, gen=gen, router_exact_bf16=True,
        )
    )
    sources.update(
        _build_layer_sources(
            index=1, local=False, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            conv_width=conv_width, hidden=hidden, experts=experts, gen=gen, router_exact_bf16=False,
        )
    )

    loader = object.__new__(inkling_weights.InklingWeightLoader)
    DirectWeightLoader.__init__(loader, SimpleNamespace(), "cpu")
    loader.shard = shard
    loader.attention_codec = None
    loader.expert_scale_compression = None
    loader.config = SimpleNamespace(
        text=SimpleNamespace(
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            relative_width=8,
            convolution_width=conv_width,
            hidden=hidden,
            loop=None,
            local=lambda idx: idx == 0,
        )
    )

    pending: list[tuple[torch.Tensor, torch.Tensor]] = []
    flush_count = 0
    temp_flags: dict[str, bool] = {}

    def _flush():
        nonlocal flush_count
        flush_count += 1
        for dst, src in pending:
            dst.copy_(src)
        pending.clear()

    def _queue_tensor(name, *, dtype=None, extent=None, temporary=False):
        src = sources[name]
        if extent is not None:
            src = src[extent]
        out_dtype = src.dtype if dtype is None else dtype
        dst = torch.empty(src.shape, dtype=out_dtype)
        temp_flags[name] = bool(temporary)
        pending.append((dst, src.to(out_dtype)))
        return dst

    loader._session = SimpleNamespace(flush=_flush)
    monkeypatch.setattr(loader, "_queue_tensor", _queue_tensor)
    monkeypatch.setattr(loader, "load_tensor", lambda name, **kw: (_ for _ in ()).throw(AssertionError(name)))
    monkeypatch.setattr(loader, "load_linear", lambda name, **kw: ("linear", name))
    monkeypatch.setattr(inkling_weights, "attention_weights", lambda placed, **kw: dict(placed))
    monkeypatch.setattr(inkling_experts, "load_experts", lambda *a, **kw: "experts")
    monkeypatch.setattr(inkling_weights, "persistent_copy", lambda t: t.clone())

    # Local layer 0: 12 non-projection tensors -> 1 flush, attention_query is None, exact FP32 router downcast to BF16.
    flush_count = 0
    layer0 = loader.load_layer(0)
    assert flush_count == 1
    p0 = f"{TEXT_PREFIX}.layers.0"
    assert layer0.attention_query is None
    assert layer0.router.dtype == torch.bfloat16
    assert torch.equal(layer0.router, sources[f"{p0}.mlp.gate.weight"].bfloat16())
    assert temp_flags[f"{p0}.mlp.gate.weight"] is True
    assert torch.equal(layer0.correction, sources[f"{p0}.mlp.gate.e_score_correction_bias"])
    assert torch.equal(layer0.attention_convolution, sources[f"{p0}.post_attention_convolution.conv1d.weight"])
    assert torch.equal(layer0.mlp_convolution, sources[f"{p0}.post_mlp_convolution.conv1d.weight"])
    assert len(layer0.input_norms) == 1
    assert torch.equal(layer0.input_norms[0], sources[f"{p0}.input_layernorm.weight"])
    assert torch.equal(layer0.mlp_norm, sources[f"{p0}.post_attention_layernorm.weight"])
    assert torch.equal(layer0.mlp_query, sources[f"{p0}.mlp_input.query"].float().reshape(-1, hidden) * hidden ** -0.5)
    assert torch.equal(layer0.attention["query_clip_scale"], sources[f"{p0}.self_attn.q_l2_clip.scale"][q0:q1])
    assert torch.equal(layer0.attention["relative_clip_scale"], sources[f"{p0}.self_attn.rel_l2_clip.scale"][q0:q1])
    assert torch.equal(layer0.attention["relative_projection"], sources[f"{p0}.self_attn.rel_logits_proj.proj"])
    assert torch.equal(layer0.attention["key_convolution"], sources[f"{p0}.self_attn.k_sconv.conv1d.weight"][slice(*key_rows)])
    assert torch.equal(layer0.attention["value_convolution"], sources[f"{p0}.self_attn.v_sconv.conv1d.weight"][slice(*key_rows)])

    # Global layer 1: 17 non-projection tensors -> 1 flush, non-exact FP32 router retained in FP32.
    flush_count = 0
    layer1 = loader.load_layer(1)
    assert flush_count == 1
    p1 = f"{TEXT_PREFIX}.layers.1"
    assert layer1.router.dtype == torch.float32
    assert torch.equal(layer1.router, sources[f"{p1}.mlp.gate.weight"])
    assert torch.equal(layer1.attention_query, sources[f"{p1}.attention_input.query"].float().reshape(-1, hidden) * hidden ** -0.5)
    assert len(layer1.input_norms) == 3
    for norm, n in zip(layer1.input_norms, ("q", "k", "v"), strict=True):
        assert torch.equal(norm, sources[f"{p1}.{n}_input_layernorm.weight"])
    for kind, n in (("key", "k"), ("value", "v")):
        assert torch.equal(
            layer1.attention[f"{kind}_convolution_static"],
            sources[f"{p1}.self_attn.{n}_sconv.static_weight"][:, slice(*key_rows)],
        )
        assert torch.equal(
            layer1.attention[f"{kind}_convolution_dynamic"],
            sources[f"{p1}.self_attn.{n}_sconv.weight_proj"][k0 * conv_width : k1 * conv_width],
        )
        assert temp_flags[f"{p1}.self_attn.{n}_sconv.weight_proj"] is True


def test_mini_weight_loader_batches_controller_and_query_flushes(monkeypatch):
    """Verify MiniWeightLoader queues all 4 stream controllers and cross-pass queries in one flush."""
    hidden, rank_c = 32, 8
    gen = torch.Generator().manual_seed(7201)
    prefix = "model.llm.layers.2.controllers"
    sources = {
        "model.llm.middle_cycle_cross_pass_queries": torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16),
        "model.llm.middle_cycle_cross_pass_kv_queries": torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16),
    }
    for stream in STREAMS:
        sources[f"{prefix}.{stream}.down_weight"] = torch.randn((rank_c, hidden), generator=gen, dtype=torch.bfloat16)
        sources[f"{prefix}.{stream}.gain_weight"] = torch.randn((hidden, rank_c), generator=gen, dtype=torch.bfloat16)
        sources[f"{prefix}.{stream}.forget_weight"] = torch.randn((hidden, rank_c), generator=gen, dtype=torch.bfloat16)

    loader = object.__new__(mini_weights.MiniWeightLoader)
    DirectWeightLoader.__init__(loader, SimpleNamespace(), "cpu")
    loader.config = SimpleNamespace(
        text=SimpleNamespace(hidden=hidden, loop=SimpleNamespace(core_start=1, core_end=4))
    )

    pending: list[tuple[torch.Tensor, torch.Tensor]] = []
    flush_count = 0
    temp_flags: dict[str, bool] = {}

    def _flush():
        nonlocal flush_count
        flush_count += 1
        for dst, src in pending:
            dst.copy_(src)
        pending.clear()

    def _queue_tensor(name, *, dtype=None, extent=None, temporary=False):
        src = sources[name]
        if extent is not None:
            src = src[extent]
        out_dtype = src.dtype if dtype is None else dtype
        dst = torch.empty(src.shape, dtype=out_dtype)
        temp_flags[name] = bool(temporary)
        pending.append((dst, src.to(out_dtype)))
        return dst

    loader._session = SimpleNamespace(flush=_flush)
    monkeypatch.setattr(loader, "_queue_tensor", _queue_tensor)
    monkeypatch.setattr(loader, "load_tensor", lambda name, **kw: (_ for _ in ()).throw(AssertionError(name)))
    monkeypatch.setattr(mini_weights, "persistent_copy", lambda t: t.clone())
    base_layer = inkling_weights.LayerWeights(
        attention="attn", experts="exp", router=torch.zeros(1), correction=torch.zeros(1),
        attention_convolution=torch.zeros(1), mlp_convolution=torch.zeros(1), input_norms=(torch.zeros(1),),
        mlp_norm=torch.zeros(1), attention_query=None, mlp_query=torch.zeros(1),
    )
    monkeypatch.setattr(inkling_weights.InklingWeightLoader, "load_layer", lambda self, idx: base_layer)

    loaded = loader.load_layer(2)
    assert flush_count == 1
    assert loaded.controllers is not None
    for stream, gate in zip(STREAMS, (loaded.controllers.q, loaded.controllers.k, loaded.controllers.v, loaded.controllers.mlp), strict=True):
        down = sources[f"{prefix}.{stream}.down_weight"]
        gain = sources[f"{prefix}.{stream}.gain_weight"]
        forget = sources[f"{prefix}.{stream}.forget_weight"]
        assert temp_flags[f"{prefix}.{stream}.down_weight"] is False
        assert temp_flags[f"{prefix}.{stream}.gain_weight"] is True
        assert temp_flags[f"{prefix}.{stream}.forget_weight"] is True
        assert torch.equal(gate.down, down)
        assert torch.equal(gate.forget_gain, torch.cat((forget, gain), dim=0).contiguous())
        assert torch.equal(gate.forget_t, forget.t().contiguous())
        assert torch.equal(gate.gain_t, gain.t().contiguous())

    q = sources["model.llm.middle_cycle_cross_pass_queries"][2:4]
    kv = sources["model.llm.middle_cycle_cross_pass_kv_queries"][2:4]
    expected_mq = torch.stack((q[0], kv[0], kv[1], q[1])).float() * hidden ** -0.5
    assert torch.equal(loaded.message_queries, expected_mq)


def test_inkling_model_weights_load_batches_vocab_and_final_tensors(monkeypatch):
    """Verify ModelWeights.load flushes embed+lm_head once and norm+embed_norm+final_query once."""
    vocab, hidden = 32, 16
    gen = torch.Generator().manual_seed(7301)
    sources = {
        f"{TEXT_PREFIX}.embed_tokens.weight": torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((vocab, hidden), generator=gen, dtype=torch.bfloat16),
        f"{TEXT_PREFIX}.norm.weight": torch.randn((hidden,), generator=gen, dtype=torch.bfloat16),
        f"{TEXT_PREFIX}.embed_norm.weight": torch.randn((hidden,), generator=gen, dtype=torch.bfloat16),
        f"{TEXT_PREFIX}.final_input.query": torch.randn((hidden,), generator=gen, dtype=torch.bfloat16),
    }
    flushes = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, progress=None, vision=True,
                     attention_codec=None, expert_scale_compression=None):
            self.config = SimpleNamespace(
                text=SimpleNamespace(layers=1, vocabulary=vocab, hidden=hidden, loop=None),
                draft=None,
            )
            self.scale_scratch = ()
            self._sources = sources
            self._pending = []
            self._session = SimpleNamespace(flush=self._flush)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _flush(self):
            flushes.append(len(self._pending))
            for dst, src in self._pending:
                dst.copy_(src)
            self._pending.clear()

        def _copy(self, dst, src):
            self._pending.append((dst, src))

        def load_layer(self, index):
            return f"layer-{index}"

        def load_tensors(self, names):
            out = []
            for name in names:
                dst = torch.empty_like(sources[name])
                self._pending.append((dst, sources[name]))
                out.append(dst)
            self._flush()
            return tuple(out)

        def load_tensor(self, name, **kw):
            raise AssertionError(f"unbatched load_tensor({name!r}) should not be called")

    monkeypatch.setattr(inkling_weights, "InklingWeightLoader", _FakeLoader)
    monkeypatch.setattr(inkling_weights, "persistent_zeros", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype))
    monkeypatch.setattr(inkling_weights, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 0)

    loaded = inkling_weights.ModelWeights.load(
        SimpleNamespace(snapshot=Path("/tmp/fake"), tensors={}),
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        drafting=False,
        vision=False,
        layers=1,
    )
    assert flushes == [2, 3]
    assert torch.equal(loaded.embedding[:vocab], sources[f"{TEXT_PREFIX}.embed_tokens.weight"])
    assert torch.equal(loaded.unembedding[:vocab], sources["lm_head.weight"])
    assert torch.equal(loaded.final_norm, sources[f"{TEXT_PREFIX}.norm.weight"])
    assert torch.equal(loaded.embedding_norm, sources[f"{TEXT_PREFIX}.embed_norm.weight"])
    assert torch.equal(loaded.output_query, sources[f"{TEXT_PREFIX}.final_input.query"].float().reshape(-1, hidden) * hidden ** -0.5)


@cuda
def test_inkling_weight_loader_batched_flushes_on_disk_cuda(tmp_path, monkeypatch):
    """Exercise real on-disk safetensors DirectWeightLoader batching in InklingWeightLoader."""
    from safetensors.torch import save_file
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    shard = TensorParallelShard(1, 4)

    raw_cfg = json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())
    text = raw_cfg["text_config"]
    heads, kv_heads, head_dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    conv_width, hidden, experts = text["sconv_kernel_size"], text["hidden_size"], text["n_routed_experts"]
    q0, q1 = shard.partition(heads)
    k0, k1 = shard.partition(kv_heads)
    key_rows = (k0 * head_dim, k1 * head_dim)

    gen = torch.Generator().manual_seed(7401)
    # Layer 0 is local (in local_layer_ids), layer 5 is global (not in local_layer_ids).
    tensors = {}
    tensors.update(
        _build_layer_sources(
            index=0, local=True, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            conv_width=conv_width, hidden=hidden, experts=experts, gen=gen, router_exact_bf16=True,
        )
    )
    tensors.update(
        _build_layer_sources(
            index=5, local=False, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            conv_width=conv_width, hidden=hidden, experts=experts, gen=gen, router_exact_bf16=False,
        )
    )
    ckpt = tmp_path / "inkling2_batched"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt / shard_name))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sorted(tensors)}})
    )
    manifest = inspect_indexed_checkpoint(ckpt)

    monkeypatch.setattr(inkling_weights, "attention_weights", lambda placed, **kw: dict(placed))
    monkeypatch.setattr(inkling_experts, "load_experts", lambda *a, **kw: "experts")

    with inkling_weights.InklingWeightLoader(manifest, device, shard=shard, vision=False) as loader:
        flushes = 0
        orig_flush = loader._session.flush

        def _counted_flush():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        loader._session.flush = _counted_flush
        monkeypatch.setattr(loader, "load_linear", lambda name, **kw: ("linear", name))

        l0 = loader.load_layer(0)
        l5 = loader.load_layer(5)
        assert flushes == 2
    torch.cuda.synchronize(device)

    p0, p5 = f"{TEXT_PREFIX}.layers.0", f"{TEXT_PREFIX}.layers.5"
    assert l0.router.dtype == torch.bfloat16
    assert torch.equal(l0.router.cpu(), tensors[f"{p0}.mlp.gate.weight"].bfloat16())
    assert torch.equal(l0.attention["key_convolution"].cpu(), tensors[f"{p0}.self_attn.k_sconv.conv1d.weight"][slice(*key_rows)])
    assert torch.equal(l0.attention["query_clip_scale"].cpu(), tensors[f"{p0}.self_attn.q_l2_clip.scale"][q0:q1])
    assert l5.router.dtype == torch.float32
    assert torch.equal(l5.router.cpu(), tensors[f"{p5}.mlp.gate.weight"])
    assert torch.equal(l5.input_norms[2].cpu(), tensors[f"{p5}.v_input_layernorm.weight"])
    assert torch.equal(
        l5.attention["value_convolution_dynamic"].cpu(),
        tensors[f"{p5}.self_attn.v_sconv.weight_proj"][k0 * conv_width : k1 * conv_width],
    )
